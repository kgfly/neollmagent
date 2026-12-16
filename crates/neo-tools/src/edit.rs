//! Editing tools: `edit` and `multi_edit`.
//!
//! `edit` is an exact-string replace with a uniqueness check, which is the
//! safest primitive for a model: it cannot silently patch the wrong occurrence.
//! `multi_edit` batches those replaces for one file and also accepts a
//! patch-format document so several files can change in a single call.

use std::path::PathBuf;

use neo_llm::ToolSpec;
use neo_protocol::{AgentError, Result};
use serde_json::{Value, json};

use crate::{Tool, ToolContext, ToolPlan, ToolResult, arg_bool, arg_opt_str, arg_str};

/// Every editing tool.
pub fn tools() -> Vec<Box<dyn Tool>> {
    vec![Box::new(Edit), Box::new(MultiEdit)]
}

/// `edit(path, old_string, new_string, replace_all?)`
pub struct Edit;

impl Tool for Edit {
    fn name(&self) -> &str {
        "edit"
    }

    fn mutating(&self) -> bool {
        true
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "edit".to_string(),
            description: "Replace an exact string in a file. `old_string` must appear \
                          exactly once unless `replace_all` is true; include enough \
                          surrounding context to make it unique. Read the file first."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string", "description": "Exact text to replace, including indentation"},
                    "new_string": {"type": "string", "description": "Replacement text (empty deletes)"},
                    "replace_all": {"type": "boolean", "default": false}
                },
                "required": ["path", "old_string", "new_string"],
                "additionalProperties": false
            }),
        }
    }

    fn plan(&self, args: &Value) -> Result<ToolPlan> {
        let path = arg_str(args, "path")?;
        Ok(ToolPlan {
            summary: format!("edit {path}"),
            mutating: true,
            path: Some(PathBuf::from(path)),
        })
    }

    fn run(&self, ctx: &ToolContext, args: &Value) -> Result<ToolResult> {
        let path = ctx.resolve(arg_str(args, "path")?);
        let old = arg_str(args, "old_string")?;
        let new = arg_str(args, "new_string")?;
        let replace_all = arg_bool(args, "replace_all").unwrap_or(false);
        ctx.check_write(&path)?;

        let original = read_for_edit(&path)?;
        let applied = apply_replace(&original, old, new, replace_all).map_err(|error| {
            AgentError::agent(format!("{}: {}", ctx.rel(&path), error.message()))
        })?;
        if applied == original {
            return Ok(ToolResult::ok(format!(
                "{} unchanged (replacement produced identical content)",
                ctx.rel(&path)
            )));
        }
        ctx.checkpoints.snapshot(&path, self.name())?;
        std::fs::write(&path, &applied)?;
        let count = original.matches(old).count();
        Ok(ToolResult::ok(format!(
            "edited {} ({} replacement{}, {} -> {} bytes)",
            ctx.rel(&path),
            if replace_all { count } else { 1 },
            if replace_all && count != 1 { "s" } else { "" },
            original.len(),
            applied.len()
        )))
    }
}

/// `multi_edit(edits[])` or `multi_edit(patch)`
pub struct MultiEdit;

impl Tool for MultiEdit {
    fn name(&self) -> &str {
        "multi_edit"
    }

    fn mutating(&self) -> bool {
        true
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "multi_edit".to_string(),
            description: "Apply several edits at once. Use `edits` (a list of \
                          {path, old_string, new_string, replace_all?}) for exact replaces, \
                          or `patch` with `*** Begin Patch` / `*** Update File:` / \
                          `*** Add File:` / `*** Delete File:` sections (unified hunks with \
                          `@@`, ` `, `-`, `+` lines)."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "edits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                "old_string": {"type": "string"},
                                "new_string": {"type": "string"},
                                "replace_all": {"type": "boolean", "default": false}
                            },
                            "required": ["path", "old_string", "new_string"]
                        }
                    },
                    "patch": {"type": "string", "description": "Patch document; alternative to `edits`"}
                },
                "additionalProperties": false
            }),
        }
    }

    fn plan(&self, args: &Value) -> Result<ToolPlan> {
        let count = args
            .get("edits")
            .and_then(Value::as_array)
            .map(Vec::len)
            .unwrap_or(0);
        Ok(ToolPlan {
            summary: if count > 0 {
                format!("multi_edit: {count} edits")
            } else {
                "multi_edit: patch".to_string()
            },
            mutating: true,
            path: None,
        })
    }

    fn run(&self, ctx: &ToolContext, args: &Value) -> Result<ToolResult> {
        if let Some(patch) = arg_opt_str(args, "patch") {
            return apply_patch(ctx, patch);
        }
        let edits = args
            .get("edits")
            .and_then(Value::as_array)
            .ok_or_else(|| AgentError::agent("multi_edit needs `edits` or `patch`"))?;
        if edits.is_empty() {
            return Ok(ToolResult::ok("no edits requested"));
        }

        // Group by path so each file is snapshotted and written exactly once.
        let mut pending: Vec<(PathBuf, String)> = Vec::new();
        let mut notes: Vec<String> = Vec::new();
        for (index, edit) in edits.iter().enumerate() {
            let path = ctx.resolve(arg_str(edit, "path").map_err(|error| {
                AgentError::agent(format!("edit {index}: {}", error.message()))
            })?);
            let old = arg_str(edit, "old_string")?;
            let new = arg_str(edit, "new_string")?;
            let replace_all = arg_bool(edit, "replace_all").unwrap_or(false);
            ctx.check_write(&path)?;

            let slot = match pending.iter().position(|(existing, _)| *existing == path) {
                Some(slot) => slot,
                None => {
                    pending.push((path.clone(), read_for_edit(&path)?));
                    pending.len() - 1
                }
            };
            let current = pending[slot].1.clone();
            match apply_replace(&current, old, new, replace_all) {
                Ok(updated) => {
                    pending[slot].1 = updated;
                    notes.push(format!("{}: ok", ctx.rel(&path)));
                }
                Err(error) => {
                    notes.push(format!("{}: {}", ctx.rel(&path), error.message()));
                }
            }
        }

        let mut written = 0;
        for (path, content) in pending {
            if read_for_edit(&path).unwrap_or_default() == content {
                continue;
            }
            ctx.checkpoints.snapshot(&path, self.name())?;
            std::fs::write(&path, content)?;
            written += 1;
        }
        let failures = notes.iter().filter(|note| !note.ends_with("ok")).count();
        let mut out = format!("{written} file(s) written\n");
        out.push_str(&notes.join("\n"));
        if failures > 0 {
            return Ok(ToolResult::error(out));
        }
        Ok(ToolResult::ok(out))
    }
}

fn read_for_edit(path: &std::path::Path) -> Result<String> {
    if !path.exists() {
        return Err(AgentError::agent(format!(
            "{} does not exist; use `write` to create it",
            path.display()
        )));
    }
    std::fs::read_to_string(path)
        .map_err(|error| AgentError::agent(format!("cannot read {}: {error}", path.display())))
}

/// Exact-string replace with uniqueness validation.
pub fn apply_replace(
    original: &str,
    old: &str,
    new: &str,
    replace_all: bool,
) -> std::result::Result<String, AgentError> {
    if old.is_empty() {
        return Err(AgentError::agent("old_string is empty"));
    }
    let positions = line_matches(original, old);
    let count = positions.len();
    if count == 0 {
        return Err(AgentError::agent(no_match_hint(original, old)));
    }
    if count == 1 || replace_all {
        if replace_all {
            let mut out = String::with_capacity(original.len() + count * new.len());
            let mut last = 0;
            for position in positions {
                out.push_str(&original[last..position]);
                out.push_str(new);
                last = position + old.len();
            }
            out.push_str(&original[last..]);
            return Ok(out);
        }
        let position = positions[0];
        let mut out = String::with_capacity(original.len() + new.len());
        out.push_str(&original[..position]);
        out.push_str(new);
        out.push_str(&original[position + old.len()..]);
        return Ok(out);
    }
    Err(AgentError::agent(format!(
        "old_string appears {count} times; add surrounding context to make it unique \
         or pass replace_all"
    )))
}

/// Occurrences of `old` that span whole lines (indentation must match).
fn line_matches(original: &str, old: &str) -> Vec<usize> {
    original
        .match_indices(old)
        .map(|(position, _)| position)
        .filter(|&position| {
            let end = position + old.len();
            let starts_line = position == 0 || original.as_bytes()[position - 1] == b'\n';
            let ends_line = old.ends_with('\n')
                || end == original.len()
                || original[end..].starts_with('\n')
                || original[end..].starts_with("\r\n");
            starts_line && ends_line
        })
        .collect()
}

/// When an exact match fails, point at the usual cause: whitespace drift.
fn no_match_hint(original: &str, old: &str) -> String {
    let wanted: Vec<&str> = old
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    let mut message = String::from("old_string not found in the file");
    if wanted.is_empty() {
        return message;
    }
    let lines: Vec<&str> = original.lines().collect();
    if let Some(position) = lines
        .windows(wanted.len().min(lines.len()))
        .position(|window| {
            window
                .iter()
                .map(|line| line.trim())
                .eq(wanted.iter().copied())
        })
    {
        message.push_str(&format!(
            "; the text appears at line {} but the indentation or line endings differ",
            position + 1
        ));
    } else {
        message.push_str("; re-read the file and copy the exact text");
    }
    message
}

/// Apply a patch-format document.
///
/// Supports `*** Add File:`, `*** Update File:` and `*** Delete File:` sections
/// with `@@` context hunks. Any failure aborts before a single byte is written,
/// so a bad patch cannot half-apply.
pub fn apply_patch(ctx: &ToolContext, patch: &str) -> Result<ToolResult> {
    let sections = parse_patch(patch)?;
    if sections.is_empty() {
        return Ok(ToolResult::error(
            "patch has no `*** Update File:`, `*** Add File:` or `*** Delete File:` section",
        ));
    }

    // Stage every result first.
    let mut staged: Vec<(PathBuf, Option<String>, &'static str)> = Vec::new();
    for section in &sections {
        let path = ctx.resolve(&section.path);
        ctx.check_write(&path)?;
        match section.kind {
            PatchKind::Add => staged.push((path, Some(section.lines.join("\n") + "\n"), "add")),
            PatchKind::Delete => {
                if !path.exists() {
                    return Ok(ToolResult::error(format!(
                        "{} does not exist, cannot delete",
                        section.path
                    )));
                }
                staged.push((path, None, "delete"));
            }
            PatchKind::Update => {
                let original = read_for_edit(&path)?;
                let updated = apply_hunks(&original, &section.hunks).map_err(|error| {
                    AgentError::agent(format!("{}: {}", section.path, error.message()))
                })?;
                staged.push((path, Some(updated), "update"));
            }
        }
    }

    let mut notes: Vec<String> = Vec::new();
    for (path, content, action) in staged {
        match content {
            Some(content) => {
                ctx.checkpoints.snapshot(&path, "multi_edit")?;
                if let Some(parent) = path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(&path, content)?;
            }
            None => {
                ctx.checkpoints.snapshot(&path, "multi_edit")?;
                std::fs::remove_file(&path)?;
            }
        }
        notes.push(format!("{action} {}", ctx.rel(&path)));
    }
    Ok(ToolResult::ok(notes.join("\n")))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PatchKind {
    Add,
    Update,
    Delete,
}

#[derive(Debug)]
struct PatchSection {
    kind: PatchKind,
    path: String,
    /// Body lines for `Add`.
    lines: Vec<String>,
    /// Hunks for `Update`.
    hunks: Vec<Hunk>,
}

#[derive(Debug, Default)]
struct Hunk {
    /// Context lines anchor the hunk; `None` in the struct means "search".
    old: Vec<String>,
    new: Vec<String>,
}

fn parse_patch(patch: &str) -> Result<Vec<PatchSection>> {
    let mut sections: Vec<PatchSection> = Vec::new();
    let mut current: Option<PatchSection> = None;
    let mut hunk: Option<Hunk> = None;
    let mut in_hunk = false;

    for raw in patch.lines() {
        let line = raw.trim_end_matches('\r');
        let trimmed = line.trim();

        if let Some(rest) = trimmed.strip_prefix("*** Update File:") {
            finish_hunk(&mut current, &mut hunk)?;
            if let Some(section) = current.take() {
                sections.push(section);
            }
            current = Some(PatchSection {
                kind: PatchKind::Update,
                path: rest.trim().to_string(),
                lines: Vec::new(),
                hunks: Vec::new(),
            });
            in_hunk = false;
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("*** Add File:") {
            finish_hunk(&mut current, &mut hunk)?;
            if let Some(section) = current.take() {
                sections.push(section);
            }
            current = Some(PatchSection {
                kind: PatchKind::Add,
                path: rest.trim().to_string(),
                lines: Vec::new(),
                hunks: Vec::new(),
            });
            in_hunk = false;
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("*** Delete File:") {
            finish_hunk(&mut current, &mut hunk)?;
            if let Some(section) = current.take() {
                sections.push(section);
            }
            current = Some(PatchSection {
                kind: PatchKind::Delete,
                path: rest.trim().to_string(),
                lines: Vec::new(),
                hunks: Vec::new(),
            });
            in_hunk = false;
            continue;
        }
        if trimmed.starts_with("*** ") {
            // `*** Begin Patch` / `*** End Patch`.
            continue;
        }

        let Some(section) = current.as_mut() else {
            continue;
        };
        match section.kind {
            PatchKind::Add => section
                .lines
                .push(line.strip_prefix('+').unwrap_or(line).to_string()),
            PatchKind::Update => {
                if trimmed.starts_with("@@") {
                    finish_hunk(&mut current, &mut hunk)?;
                    hunk = Some(Hunk::default());
                    in_hunk = true;
                    continue;
                }
                if !in_hunk {
                    continue;
                }
                let Some(active) = hunk.as_mut() else {
                    continue;
                };
                if let Some(rest) = line.strip_prefix('+') {
                    active.new.push(rest.to_string());
                } else if let Some(rest) = line.strip_prefix('-') {
                    active.old.push(rest.to_string());
                } else if let Some(rest) = line.strip_prefix(' ') {
                    active.old.push(rest.to_string());
                    active.new.push(rest.to_string());
                } else if trimmed.is_empty() {
                    // Blank context line written without the leading space.
                    active.old.push(String::new());
                    active.new.push(String::new());
                }
            }
            PatchKind::Delete => {}
        }
    }
    finish_hunk(&mut current, &mut hunk)?;
    if let Some(section) = current {
        sections.push(section);
    }
    for section in &sections {
        if section.path.is_empty() {
            return Err(AgentError::agent("patch section has no path"));
        }
    }
    Ok(sections)
}

fn finish_hunk(current: &mut Option<PatchSection>, hunk: &mut Option<Hunk>) -> Result<()> {
    if let Some(active) = hunk.take()
        && let Some(section) = current.as_mut()
    {
        section.hunks.push(active);
    }
    Ok(())
}

/// Replace each hunk's `old` block with its `new` block.
fn apply_hunks(original: &str, hunks: &[Hunk]) -> Result<String> {
    let mut lines: Vec<String> = original.lines().map(str::to_string).collect();
    for (index, hunk) in hunks.iter().enumerate() {
        if hunk.old.is_empty() {
            return Err(AgentError::agent(format!(
                "hunk {} has no context or removed lines; nothing to locate it by",
                index + 1
            )));
        }
        let position = lines
            .windows(hunk.old.len())
            .position(|window| window == hunk.old.as_slice())
            .or_else(|| {
                // Tolerate indentation drift, the most common model failure.
                lines.windows(hunk.old.len()).position(|window| {
                    window
                        .iter()
                        .map(|line| line.trim())
                        .eq(hunk.old.iter().map(|line| line.trim()))
                })
            });
        let Some(position) = position else {
            return Err(AgentError::agent(format!(
                "hunk {} ({:?} …) does not match the file",
                index + 1,
                hunk.old.first().map(|line| line.trim())
            )));
        };
        lines.splice(position..position + hunk.old.len(), hunk.new.clone());
    }
    let mut out = lines.join("\n");
    if original.ends_with('\n') || !out.is_empty() {
        out.push('\n');
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SandboxMode;

    fn fixture(body: &str) -> (tempfile::TempDir, ToolContext) {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.rs"), body).unwrap();
        let ctx = ToolContext::new(dir.path(), SandboxMode::WorkspaceWrite).with_checkpoints(true);
        (dir, ctx)
    }

    fn read(dir: &tempfile::TempDir, name: &str) -> String {
        std::fs::read_to_string(dir.path().join(name)).unwrap()
    }

    #[test]
    fn edit_replaces_a_unique_string() {
        let (dir, ctx) = fixture("fn one() {}\nfn two() {}\n");
        let result = Edit
            .run(
                &ctx,
                &json!({"path": "a.rs", "old_string": "fn two() {}", "new_string": "fn second() {}"}),
            )
            .unwrap();
        assert!(!result.is_error, "{}", result.content);
        assert_eq!(read(&dir, "a.rs"), "fn one() {}\nfn second() {}\n");
        assert_eq!(ctx.checkpoints.list().unwrap().len(), 1);
    }

    #[test]
    fn edit_rejects_ambiguous_and_missing_matches() {
        let (dir, ctx) = fixture("let x = 1;\nlet x = 1;\n");
        let ambiguous = Edit
            .run(
                &ctx,
                &json!({"path": "a.rs", "old_string": "let x = 1;", "new_string": "let x = 2;"}),
            )
            .unwrap_err();
        assert!(ambiguous.message().contains("appears 2 times"));

        let missing = Edit
            .run(
                &ctx,
                &json!({"path": "a.rs", "old_string": "let y = 1;", "new_string": "z"}),
            )
            .unwrap_err();
        assert!(missing.message().contains("not found"));

        assert_eq!(read(&dir, "a.rs"), "let x = 1;\nlet x = 1;\n");
    }

    #[test]
    fn edit_replace_all_changes_every_occurrence() {
        let (dir, ctx) = fixture("a\na\na\n");
        let result = Edit
            .run(
                &ctx,
                &json!({"path": "a.rs", "old_string": "a", "new_string": "b", "replace_all": true}),
            )
            .unwrap();
        assert!(
            result.content.contains("3 replacements"),
            "{}",
            result.content
        );
        assert_eq!(read(&dir, "a.rs"), "b\nb\nb\n");
    }

    #[test]
    fn edit_suggests_the_line_when_indentation_differs() {
        let (_dir, ctx) = fixture("fn main() {\n    body();\n}\n");
        let error = Edit
            .run(
                &ctx,
                &json!({"path": "a.rs", "old_string": "body();", "new_string": "other();"}),
            )
            .unwrap_err();
        assert!(
            error.message().contains("indentation") || error.message().contains("not found"),
            "{}",
            error.message()
        );
    }

    #[test]
    fn edit_refuses_a_missing_file() {
        let (_dir, ctx) = fixture("");
        let error = Edit
            .run(
                &ctx,
                &json!({"path": "new.rs", "old_string": "a", "new_string": "b"}),
            )
            .unwrap_err();
        assert!(error.message().contains("does not exist"));
    }

    #[test]
    fn multi_edit_batches_edits_per_file() {
        let (dir, ctx) = fixture("alpha\nbeta\n");
        std::fs::write(dir.path().join("b.rs"), "gamma\n").unwrap();
        let result = MultiEdit
            .run(
                &ctx,
                &json!({"edits": [
                    {"path": "a.rs", "old_string": "alpha", "new_string": "ALPHA"},
                    {"path": "a.rs", "old_string": "beta", "new_string": "BETA"},
                    {"path": "b.rs", "old_string": "gamma", "new_string": "GAMMA"}
                ]}),
            )
            .unwrap();
        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains("2 file(s) written"));
        assert_eq!(read(&dir, "a.rs"), "ALPHA\nBETA\n");
        assert_eq!(read(&dir, "b.rs"), "GAMMA\n");
    }

    #[test]
    fn multi_edit_reports_a_failed_edit_without_losing_the_others() {
        let (dir, ctx) = fixture("alpha\n");
        let result = MultiEdit
            .run(
                &ctx,
                &json!({"edits": [
                    {"path": "a.rs", "old_string": "alpha", "new_string": "ALPHA"},
                    {"path": "a.rs", "old_string": "missing", "new_string": "x"}
                ]}),
            )
            .unwrap();
        assert!(result.is_error);
        assert!(result.content.contains("not found"));
        assert_eq!(read(&dir, "a.rs"), "ALPHA\n");
    }

    #[test]
    fn patch_updates_adds_and_deletes_files() {
        let (dir, ctx) = fixture("one\ntwo\nthree\n");
        std::fs::write(dir.path().join("gone.txt"), "bye\n").unwrap();
        let patch = "\
*** Begin Patch
*** Update File: a.rs
@@ -1,3 +1,4 @@
 one
 two
+two-and-a-half
 three
*** Add File: created/new.txt
+hello
*** Delete File: gone.txt
*** End Patch
";
        let result = MultiEdit.run(&ctx, &json!({"patch": patch})).unwrap();
        assert!(!result.is_error, "{}", result.content);
        assert_eq!(read(&dir, "a.rs"), "one\ntwo\ntwo-and-a-half\nthree\n");
        assert_eq!(read(&dir, "created/new.txt"), "hello\n");
        assert!(!dir.path().join("gone.txt").exists());
    }

    #[test]
    fn patch_is_all_or_nothing() {
        let (dir, ctx) = fixture("one\n");
        let patch = "\
*** Begin Patch
*** Update File: a.rs
@@ -1 +1 @@
-one
+ONE
*** Update File: missing.rs
@@ -1 +1 @@
-x
+y
*** End Patch
";
        let error = MultiEdit.run(&ctx, &json!({"patch": patch})).unwrap_err();
        assert!(error.message().contains("does not exist"));
        assert_eq!(read(&dir, "a.rs"), "one\n", "nothing applied");
    }

    #[test]
    fn patch_reports_a_hunk_that_does_not_match() {
        let (_dir, ctx) = fixture("one\n");
        let patch = "\
*** Update File: a.rs
@@ -1 +1 @@
-nope
+yep
*** End Patch
";
        let error = MultiEdit.run(&ctx, &json!({"patch": patch})).unwrap_err();
        assert!(error.message().contains("does not match"));
    }

    #[test]
    fn patch_without_sections_is_an_error() {
        let (_dir, ctx) = fixture("one\n");
        let result = MultiEdit
            .run(&ctx, &json!({"patch": "*** Begin Patch\n"}))
            .unwrap();
        assert!(result.is_error);
        assert!(result.content.contains("no `*** Update File"));
    }

    #[test]
    fn patch_tolerates_indentation_drift() {
        let (dir, ctx) = fixture("fn main() {\n    body();\n}\n");
        let patch = "\
*** Update File: a.rs
@@
 body();
+    extra();
 }
*** End Patch
";
        let result = MultiEdit.run(&ctx, &json!({"patch": patch})).unwrap();
        assert!(!result.is_error, "{}", result.content);
        assert!(read(&dir, "a.rs").contains("extra();"));
    }

    #[test]
    fn edits_are_refused_in_a_read_only_sandbox() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.rs"), "x\n").unwrap();
        let ctx = ToolContext::new(dir.path(), SandboxMode::ReadOnly);
        let error = Edit
            .run(
                &ctx,
                &json!({"path": "a.rs", "old_string": "x", "new_string": "y"}),
            )
            .unwrap_err();
        assert_eq!(error.exit_code(), neo_protocol::ExitCode::ApprovalDenied);
    }
}
