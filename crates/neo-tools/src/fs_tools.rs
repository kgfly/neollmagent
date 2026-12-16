//! File tools: `read`, `write`, `ls` and `glob`.
//!
//! Reads are always allowed; writes go through the sandbox and the checkpoint
//! store first. Directory walks use the `ignore` crate so `.gitignore` rules hold
//! and vendored trees stay out of the way.

use std::path::{Path, PathBuf};

use neo_llm::ToolSpec;
use neo_protocol::{AgentError, Result};
use serde_json::{Value, json};

use crate::{Tool, ToolContext, ToolPlan, ToolResult, arg_bool, arg_opt_str, arg_str, arg_usize};

/// Lines longer than this are clipped when reading (minified bundles, fixtures).
const MAX_LINE_CHARS: usize = 2_000;
/// Files bigger than this are refused by `read`.
const MAX_READ_BYTES: u64 = 8 * 1024 * 1024;

/// Every file tool.
pub fn tools() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(Read),
        Box::new(Write),
        Box::new(Ls),
        Box::new(Glob),
    ]
}

/// `read(path, offset?, limit?)`
pub struct Read;

impl Tool for Read {
    fn name(&self) -> &str {
        "read"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "read".to_string(),
            description: "Read a text file. Always read a file before editing it. \
                          Returns the content with 1-based line numbers; use `offset` \
                          and `limit` to page through large files."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Workspace-relative or absolute path"},
                    "offset": {"type": "integer", "minimum": 1, "description": "First line to return (1-based)"},
                    "limit": {"type": "integer", "minimum": 1, "description": "Maximum number of lines"}
                },
                "required": ["path"],
                "additionalProperties": false
            }),
        }
    }

    fn plan(&self, args: &Value) -> Result<ToolPlan> {
        Ok(ToolPlan {
            summary: format!("read {}", arg_opt_str(args, "path").unwrap_or("<missing>")),
            mutating: false,
            path: arg_opt_str(args, "path").map(PathBuf::from),
        })
    }

    fn run(&self, ctx: &ToolContext, args: &Value) -> Result<ToolResult> {
        let path = ctx.resolve(arg_str(args, "path")?);
        read_file(
            ctx,
            &path,
            arg_usize(args, "offset"),
            arg_usize(args, "limit"),
        )
    }
}

/// Shared by `read` and by tools that show a slice of a file.
pub fn read_file(
    ctx: &ToolContext,
    path: &Path,
    offset: Option<usize>,
    limit: Option<usize>,
) -> Result<ToolResult> {
    let meta = match std::fs::metadata(path) {
        Ok(meta) => meta,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(ToolResult::error(format!(
                "{} does not exist",
                path.display()
            )));
        }
        Err(error) => {
            return Err(AgentError::agent(match error.kind() {
                std::io::ErrorKind::PermissionDenied => {
                    format!("{} is not readable (permission denied)", path.display())
                }
                _ => format!("cannot stat {}: {error}", path.display()),
            }));
        }
    };
    if meta.is_dir() {
        return Ok(ToolResult::error(format!(
            "{} is a directory; use `ls` to list it",
            path.display()
        )));
    }
    if meta.len() > MAX_READ_BYTES {
        return Ok(ToolResult::error(format!(
            "{} is {} bytes, larger than the {MAX_READ_BYTES}-byte read limit; \
             use `offset`/`limit` with `bash head`/`tail` or grep for the part you need",
            path.display(),
            meta.len()
        )));
    }
    let bytes = std::fs::read(path)?;
    let text = match String::from_utf8(bytes) {
        Ok(text) => text,
        Err(error) => {
            return Ok(ToolResult::error(format!(
                "{} is not valid UTF-8 (binary file, {} bytes)",
                path.display(),
                error.as_bytes().len()
            )));
        }
    };

    let first = offset.unwrap_or(1).max(1);
    let total = text.lines().count();
    let last = match limit {
        Some(limit) => (first + limit.max(1) - 1).min(total.max(first)),
        None => total,
    };

    if total == 0 {
        return Ok(ToolResult::ok(format!(
            "{} is empty (0 lines)",
            path.display()
        )));
    }
    if first > total {
        return Ok(ToolResult::error(format!(
            "offset {first} is past the end of {} ({total} lines)",
            path.display()
        )));
    }

    let mut out = String::new();
    for (index, line) in text.lines().enumerate() {
        let number = index + 1;
        if number < first {
            continue;
        }
        if number > last {
            break;
        }
        let clipped = clip_line(line);
        out.push_str(&format!("{number:>6}| {clipped}\n"));
    }
    if last < total {
        out.push_str(&format!(
            "... {} more lines; continue with offset={}\n",
            total - last,
            last + 1
        ));
    }
    let (content, spill) = ctx.limit("read", out);
    Ok(ToolResult {
        content,
        truncated: spill.is_some(),
        spill: spill.map(|spill| spill.path),
        is_error: false,
    })
}

fn clip_line(line: &str) -> String {
    if line.chars().count() <= MAX_LINE_CHARS {
        return line.to_string();
    }
    let head: String = line.chars().take(MAX_LINE_CHARS).collect();
    format!("{head} …[line clipped]")
}

/// `write(path, content)`
pub struct Write;

impl Tool for Write {
    fn name(&self) -> &str {
        "write"
    }

    fn mutating(&self) -> bool {
        true
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "write".to_string(),
            description: "Create a file or replace its entire content. Prefer `edit` for \
                          small changes to existing files. Parent directories are created."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string", "description": "Full file content"}
                },
                "required": ["path", "content"],
                "additionalProperties": false
            }),
        }
    }

    fn plan(&self, args: &Value) -> Result<ToolPlan> {
        let path = arg_str(args, "path")?;
        Ok(ToolPlan {
            summary: format!(
                "write {path} ({} bytes)",
                arg_opt_str(args, "content").map(str::len).unwrap_or(0)
            ),
            mutating: true,
            path: Some(PathBuf::from(path)),
        })
    }

    fn run(&self, ctx: &ToolContext, args: &Value) -> Result<ToolResult> {
        let path = ctx.resolve(arg_str(args, "path")?);
        let content = arg_str(args, "content")?;
        ctx.check_write(&path)?;
        if path.is_dir() {
            return Ok(ToolResult::error(format!(
                "{} is a directory",
                path.display()
            )));
        }
        ctx.checkpoints.snapshot(&path, self.name())?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&path, content)?;
        Ok(ToolResult::ok(format!(
            "wrote {} ({} bytes, {} lines)",
            ctx.rel(&path),
            content.len(),
            content.lines().count()
        )))
    }
}

/// `ls(path?, depth?, all?)`
pub struct Ls;

impl Tool for Ls {
    fn name(&self) -> &str {
        "ls"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "ls".to_string(),
            description: "List directory entries, honouring .gitignore. Directories are \
                          suffixed with `/`."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory (default: workspace root)"},
                    "depth": {"type": "integer", "minimum": 1, "default": 1},
                    "all": {"type": "boolean", "default": false, "description": "Include ignored files"}
                },
                "additionalProperties": false
            }),
        }
    }

    fn run(&self, ctx: &ToolContext, args: &Value) -> Result<ToolResult> {
        let start = match arg_opt_str(args, "path").filter(|path| !path.is_empty()) {
            Some(path) => ctx.resolve(path),
            None => ctx.root.clone(),
        };
        if start.is_file() {
            return Ok(ToolResult::ok(format!("{}\n", ctx.rel(&start))));
        }
        if !start.is_dir() {
            return Ok(ToolResult::error(format!(
                "{} is not a directory",
                start.display()
            )));
        }
        let depth = arg_usize(args, "depth").unwrap_or(1).max(1);
        let all = arg_bool(args, "all").unwrap_or(false);
        let mut entries: Vec<String> = Vec::new();
        for entry in walk(&ctx.root, &start, depth, all)? {
            let mut name = ctx.rel(&entry);
            if start != ctx.root
                && let Ok(local) = entry.strip_prefix(&start)
            {
                name = local.to_string_lossy().replace('\\', "/");
            }
            if name.is_empty() {
                continue;
            }
            if entry.is_dir() {
                name.push('/');
            }
            entries.push(name);
        }
        entries.sort();
        if entries.is_empty() {
            return Ok(ToolResult::ok(format!(
                "{} is empty (or entirely ignored)",
                start.display()
            )));
        }
        let mut out = entries.join("\n");
        out.push('\n');
        let total = entries.len();
        let (content, spill) = ctx.limit("ls", out);
        Ok(ToolResult {
            content: if spill.is_some() {
                format!("{content}\n({total} entries)")
            } else {
                content
            },
            truncated: spill.is_some(),
            spill: spill.map(|spill| spill.path),
            is_error: false,
        })
    }
}

/// `glob(pattern, path?, limit?)`
pub struct Glob;

impl Tool for Glob {
    fn name(&self) -> &str {
        "glob"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "glob".to_string(),
            description: "Find files whose workspace-relative path matches a glob such as \
                          `src/**/*.rs` or `**/*test*`. Honours .gitignore."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string", "description": "Directory to search (default: workspace root)"},
                    "limit": {"type": "integer", "minimum": 1, "default": 200}
                },
                "required": ["pattern"],
                "additionalProperties": false
            }),
        }
    }

    fn run(&self, ctx: &ToolContext, args: &Value) -> Result<ToolResult> {
        let pattern = arg_str(args, "pattern")?;
        // `literal_separator(false)` (the default) lets `*` cross `/`, so
        // `**/*.rs` and `*.rs` both find nested files — what users expect here.
        let matcher = globset::Glob::new(pattern)
            .map_err(|error| AgentError::agent(format!("bad glob {pattern:?}: {error}")))?
            .compile_matcher();
        let start = match arg_opt_str(args, "path").filter(|path| !path.is_empty()) {
            Some(path) => ctx.resolve(path),
            None => ctx.root.clone(),
        };
        let limit = arg_usize(args, "limit").unwrap_or(200).max(1);

        let mut hits: Vec<String> = Vec::new();
        let mut more = false;
        for entry in walk(&ctx.root, &start, 64, false)? {
            if !entry.is_file() {
                continue;
            }
            let relative = ctx.rel(&entry);
            if !matcher.is_match(&relative) && !matcher.is_match(&entry) {
                continue;
            }
            if hits.len() == limit {
                more = true;
                break;
            }
            hits.push(relative);
        }
        hits.sort();
        if hits.is_empty() {
            return Ok(ToolResult::ok(format!(
                "no files match {pattern:?} under {}",
                ctx.rel(&start)
            )));
        }
        let mut out = hits.join("\n");
        out.push('\n');
        if more {
            out.push_str(&format!("(stopped at the {limit}-file limit)\n"));
        }
        let (content, spill) = ctx.limit("glob", out);
        Ok(ToolResult {
            content,
            truncated: more || spill.is_some(),
            spill: spill.map(|spill| spill.path),
            is_error: false,
        })
    }
}

/// Walk `start`, returning every entry up to `depth` levels deep.
///
/// `all` disables the ignore filters entirely (like `ls -a` in a fresh checkout).
pub fn walk(root: &Path, start: &Path, depth: usize, all: bool) -> Result<Vec<PathBuf>> {
    let mut builder = ignore::WalkBuilder::new(start);
    builder
        .max_depth(Some(depth))
        .standard_filters(!all)
        .hidden(false)
        .require_git(false)
        .follow_links(false);
    if all {
        builder
            .git_ignore(false)
            .git_global(false)
            .git_exclude(false);
    }
    let mut out = Vec::new();
    for entry in builder.build() {
        let entry = match entry {
            Ok(entry) => entry,
            // Unreadable subdirectories must not abort the listing.
            Err(_) => continue,
        };
        if entry.path() == start {
            continue;
        }
        out.push(entry.path().to_path_buf());
    }
    let _ = root;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SandboxMode;

    fn fixture() -> (tempfile::TempDir, ToolContext) {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("src/deep")).unwrap();
        std::fs::write(
            dir.path().join("src/lib.rs"),
            "fn a() {}\nfn b() {}\nfn c() {}\n",
        )
        .unwrap();
        std::fs::write(dir.path().join("src/deep/mod.rs"), "mod inner;\n").unwrap();
        std::fs::write(dir.path().join("README.md"), "# hi\n").unwrap();
        let ctx = ToolContext::new(dir.path(), SandboxMode::WorkspaceWrite);
        (dir, ctx)
    }

    #[test]
    fn read_numbers_lines_and_pages() {
        let (_dir, ctx) = fixture();
        let all = Read.run(&ctx, &json!({"path": "src/lib.rs"})).unwrap();
        assert!(all.content.contains("     1| fn a() {}"));
        assert!(all.content.contains("     3| fn c() {}"));
        assert!(!all.is_error);

        let page = Read
            .run(
                &ctx,
                &json!({"path": "src/lib.rs", "offset": 2, "limit": 1}),
            )
            .unwrap();
        assert_eq!(
            page.content,
            "     2| fn b() {}\n... 1 more lines; continue with offset=3\n"
        );
    }

    #[test]
    fn read_reports_missing_and_binary_files() {
        let (dir, ctx) = fixture();
        let missing = Read.run(&ctx, &json!({"path": "nope.txt"})).unwrap();
        assert!(missing.is_error);
        assert!(missing.content.contains("does not exist"));

        std::fs::write(dir.path().join("blob.bin"), [0xff, 0xfe, 0x00]).unwrap();
        let binary = Read.run(&ctx, &json!({"path": "blob.bin"})).unwrap();
        assert!(binary.is_error);
        assert!(binary.content.contains("not valid UTF-8"));

        let directory = Read.run(&ctx, &json!({"path": "src"})).unwrap();
        assert!(directory.is_error);
        assert!(directory.content.contains("is a directory"));
    }

    #[test]
    fn read_offset_past_end_is_an_error() {
        let (_dir, ctx) = fixture();
        let result = Read
            .run(&ctx, &json!({"path": "README.md", "offset": 9}))
            .unwrap();
        assert!(result.is_error);
        assert!(result.content.contains("past the end"));
    }

    #[test]
    fn write_creates_directories_and_records_a_checkpoint() {
        let (dir, ctx) = fixture();
        let ctx = ctx.with_checkpoints(true);
        let result = Write
            .run(
                &ctx,
                &json!({"path": "new/dir/file.txt", "content": "hello\n"}),
            )
            .unwrap();
        assert!(!result.is_error, "{}", result.content);
        assert_eq!(
            std::fs::read_to_string(dir.path().join("new/dir/file.txt")).unwrap(),
            "hello\n"
        );
        let checkpoints = ctx.checkpoints.list().unwrap();
        assert_eq!(checkpoints.len(), 1);
        assert!(checkpoints[0].snapshot.is_none(), "file was new");
    }

    #[test]
    fn write_is_refused_by_the_read_only_sandbox() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = ToolContext::new(dir.path(), SandboxMode::ReadOnly);
        let error = Write
            .run(&ctx, &json!({"path": "a.txt", "content": "x"}))
            .unwrap_err();
        assert_eq!(error.exit_code(), neo_protocol::ExitCode::ApprovalDenied);
        assert!(!dir.path().join("a.txt").exists());
    }

    #[test]
    fn ls_lists_entries_with_directory_suffix() {
        let (_dir, ctx) = fixture();
        let root = Ls.run(&ctx, &json!({})).unwrap();
        assert!(root.content.contains("src/"), "{}", root.content);
        assert!(root.content.contains("README.md"));

        let deep = Ls.run(&ctx, &json!({"path": "src", "depth": 2})).unwrap();
        assert!(deep.content.contains("lib.rs"));
        assert!(deep.content.contains("deep/"));
        assert!(
            deep.content.contains("deep/mod.rs"),
            "depth 2 descends: {}",
            deep.content
        );
    }

    #[test]
    fn glob_matches_across_directories() {
        let (_dir, ctx) = fixture();
        let rust = Glob.run(&ctx, &json!({"pattern": "**/*.rs"})).unwrap();
        assert!(rust.content.contains("src/lib.rs"));
        assert!(rust.content.contains("src/deep/mod.rs"));
        assert!(!rust.content.contains("README.md"));

        let none = Glob.run(&ctx, &json!({"pattern": "**/*.zzz"})).unwrap();
        assert!(none.content.contains("no files match"));
    }

    #[test]
    fn glob_respects_the_limit() {
        let (dir, ctx) = fixture();
        for index in 0..10 {
            std::fs::write(dir.path().join(format!("f{index}.txt")), "x").unwrap();
        }
        let result = Glob
            .run(&ctx, &json!({"pattern": "*.txt", "limit": 3}))
            .unwrap();
        assert_eq!(
            result
                .content
                .lines()
                .filter(|line| line.ends_with(".txt"))
                .count(),
            3
        );
        assert!(result.content.contains("3-file limit"));
    }

    #[test]
    fn ls_hides_gitignored_paths() {
        let (dir, ctx) = fixture();
        std::fs::write(dir.path().join(".gitignore"), "target/\n").unwrap();
        std::fs::create_dir_all(dir.path().join("target/debug")).unwrap();
        std::fs::write(dir.path().join("target/debug/x"), "x").unwrap();
        // `require_git(false)` means ignore files apply without a .git directory.
        let listing = Ls.run(&ctx, &json!({"depth": 2})).unwrap();
        assert!(!listing.content.contains("target/"), "{}", listing.content);

        let all = Ls.run(&ctx, &json!({"depth": 2, "all": true})).unwrap();
        assert!(all.content.contains("target/"));
    }
}
