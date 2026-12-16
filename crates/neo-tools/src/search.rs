//! `grep`: regex content search across the workspace.
//!
//! This is the fallback after the symbol index has answered "where is it
//! defined". It walks with the same ignore rules as `ls`, skips files that look
//! binary or minified, and caps the result list instead of returning megabytes.

use std::path::PathBuf;

use neo_llm::ToolSpec;
use neo_protocol::{AgentError, Result};
use regex::RegexBuilder;
use serde_json::{Value, json};

use crate::{Tool, ToolContext, ToolPlan, ToolResult, arg_bool, arg_opt_str, arg_str, arg_usize};

/// Skip files larger than this when scanning.
const MAX_SCAN_BYTES: u64 = 2 * 1024 * 1024;

/// `grep(pattern, path?, glob?, ignore_case?, limit?)`
pub struct Grep;

impl Tool for Grep {
    fn name(&self) -> &str {
        "grep"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "grep".to_string(),
            description: "Search file contents with a regular expression. Returns \
                          `path:line: text` matches. Add a `glob` to narrow the files."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Rust/PCRE-style regex"},
                    "path": {"type": "string", "description": "Directory or file to search"},
                    "glob": {"type": "string", "description": "Only search paths matching this glob, e.g. `**/*.rs`"},
                    "ignore_case": {"type": "boolean", "default": false},
                    "files_only": {"type": "boolean", "default": false, "description": "List matching files instead of lines"},
                    "limit": {"type": "integer", "minimum": 1, "default": 100}
                },
                "required": ["pattern"],
                "additionalProperties": false
            }),
        }
    }

    fn plan(&self, args: &Value) -> Result<ToolPlan> {
        Ok(ToolPlan {
            summary: format!(
                "grep {:?}",
                arg_opt_str(args, "pattern").unwrap_or("<missing>")
            ),
            mutating: false,
            path: arg_opt_str(args, "path").map(PathBuf::from),
        })
    }

    fn run(&self, ctx: &ToolContext, args: &Value) -> Result<ToolResult> {
        let pattern = arg_str(args, "pattern")?;
        let regex = RegexBuilder::new(pattern)
            .case_insensitive(arg_bool(args, "ignore_case").unwrap_or(false))
            .build()
            .map_err(|error| AgentError::agent(format!("bad regex {pattern:?}: {error}")))?;
        let glob = match arg_opt_str(args, "glob").filter(|glob| !glob.is_empty()) {
            Some(glob) => {
                let mut matchers = vec![
                    globset::Glob::new(glob)
                        .map_err(|error| AgentError::agent(format!("bad glob {glob:?}: {error}")))?
                        .compile_matcher(),
                ];
                if let Some(rest) = glob.strip_prefix("**/") {
                    matchers.push(
                        globset::Glob::new(rest)
                            .map_err(|error| {
                                AgentError::agent(format!("bad glob {glob:?}: {error}"))
                            })?
                            .compile_matcher(),
                    );
                }
                Some(matchers)
            }
            None => None,
        };
        let start = match arg_opt_str(args, "path").filter(|path| !path.is_empty()) {
            Some(path) => ctx.resolve(path),
            None => ctx.root.clone(),
        };
        let files_only = arg_bool(args, "files_only").unwrap_or(false);
        let limit = arg_usize(args, "limit").unwrap_or(100).max(1);

        let files: Vec<PathBuf> = if start.is_file() {
            vec![start]
        } else {
            crate::fs_tools::walk(&ctx.root, &start, 64, false)?
                .into_iter()
                .filter(|entry| entry.is_file())
                .collect()
        };

        let mut hits: Vec<String> = Vec::new();
        let mut files_hit: Vec<String> = Vec::new();
        let mut more = false;
        let mut scanned = 0usize;
        for file in files {
            let relative = ctx.rel(&file);
            if let Some(globs) = &glob
                && !globs.iter().any(|glob| glob.is_match(&relative))
            {
                continue;
            }
            let Ok(meta) = std::fs::metadata(&file) else {
                continue;
            };
            if meta.len() > MAX_SCAN_BYTES {
                continue;
            }
            let Ok(bytes) = std::fs::read(&file) else {
                continue;
            };
            if neo_repomap::walker::looks_binary(&bytes) {
                continue;
            }
            let Ok(text) = std::str::from_utf8(&bytes) else {
                continue;
            };
            scanned += 1;
            let mut file_reported = false;
            for (index, line) in text.lines().enumerate() {
                if !regex.is_match(line) {
                    continue;
                }
                if files_only {
                    if !file_reported {
                        if files_hit.len() == limit {
                            more = true;
                            break;
                        }
                        files_hit.push(relative.clone());
                        file_reported = true;
                    }
                    continue;
                }
                if hits.len() == limit {
                    more = true;
                    break;
                }
                let clipped: String = line.chars().take(400).collect();
                hits.push(format!(
                    "{}:{}: {}",
                    relative,
                    index + 1,
                    clipped.trim_end()
                ));
            }
            if more {
                break;
            }
        }

        let collected = if files_only { files_hit } else { hits };
        if collected.is_empty() {
            return Ok(ToolResult::ok(format!(
                "no matches for {pattern:?} in {scanned} file(s)"
            )));
        }
        let mut out = collected.join("\n");
        out.push('\n');
        if more {
            out.push_str(&format!(
                "(stopped at the {limit} match limit; raise `limit` or narrow the search)\n"
            ));
        }
        let (content, spill) = ctx.limit("grep", out);
        Ok(ToolResult {
            content,
            truncated: more || spill.is_some(),
            spill: spill.map(|spill| spill.path),
            is_error: false,
        })
    }
}

/// Every search tool.
pub fn tools() -> Vec<Box<dyn Tool>> {
    vec![Box::new(Grep)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SandboxMode;

    fn fixture() -> (tempfile::TempDir, ToolContext) {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("src")).unwrap();
        std::fs::write(
            dir.path().join("src/lib.rs"),
            "pub fn render() {}\nfn other() {}\n",
        )
        .unwrap();
        std::fs::write(dir.path().join("src/app.py"), "def render():\n    pass\n").unwrap();
        std::fs::write(dir.path().join("notes.md"), "render the widget.\n").unwrap();
        let ctx = ToolContext::new(dir.path(), SandboxMode::WorkspaceWrite);
        (dir, ctx)
    }

    #[test]
    fn grep_reports_path_line_and_text() {
        let (_dir, ctx) = fixture();
        let result = Grep
            .run(&ctx, &json!({"pattern": "^pub fn render"}))
            .unwrap();
        assert!(result.content.contains("src/lib.rs:1: pub fn render() {}"));
        assert!(!result.content.contains("other"));
    }

    #[test]
    fn grep_glob_and_case_filters_apply() {
        let (_dir, ctx) = fixture();
        let upper = Grep
            .run(&ctx, &json!({"pattern": "render", "glob": "**/*.md"}))
            .unwrap();
        assert!(upper.content.contains("notes.md:1"));
        assert!(!upper.content.contains("lib.rs"));

        let insensitive = Grep
            .run(&ctx, &json!({"pattern": "render", "ignore_case": true}))
            .unwrap();
        assert!(insensitive.content.contains("notes.md:1"));
        assert!(insensitive.content.contains("lib.rs:1"));
    }

    #[test]
    fn grep_can_list_files_only() {
        let (_dir, ctx) = fixture();
        let result = Grep
            .run(
                &ctx,
                &json!({"pattern": "render", "files_only": true, "ignore_case": true}),
            )
            .unwrap();
        let mut lines: Vec<&str> = result.content.lines().collect();
        lines.sort();
        assert_eq!(lines, vec!["notes.md", "src/app.py", "src/lib.rs"]);
    }

    #[test]
    fn grep_honours_the_limit() {
        let (dir, ctx) = fixture();
        std::fs::write(
            dir.path().join("many.txt"),
            (0..50).map(|i| format!("hit {i}\n")).collect::<String>(),
        )
        .unwrap();
        let result = Grep
            .run(&ctx, &json!({"pattern": "hit", "limit": 5}))
            .unwrap();
        assert_eq!(
            result
                .content
                .lines()
                .filter(|line| line.contains("hit"))
                .count(),
            5
        );
        assert!(result.content.contains("5 match limit"));
        assert!(result.truncated);
    }

    #[test]
    fn grep_reports_bad_patterns_and_empty_results() {
        let (_dir, ctx) = fixture();
        let bad = Grep.run(&ctx, &json!({"pattern": "("})).unwrap_err();
        assert!(bad.message().contains("bad regex"));

        let none = Grep.run(&ctx, &json!({"pattern": "zzz-nothing"})).unwrap();
        assert!(none.content.contains("no matches"));
    }

    #[test]
    fn grep_skips_binary_files() {
        let (dir, ctx) = fixture();
        std::fs::write(dir.path().join("blob.bin"), [0u8, 1, 2, 0xff]).unwrap();
        let result = Grep.run(&ctx, &json!({"pattern": "render"})).unwrap();
        assert!(result.content.contains("src/lib.rs"));
        assert!(!result.content.contains("blob.bin"));
    }
}
