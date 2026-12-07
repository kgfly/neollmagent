//! Project file discovery.
//!
//! Walks the project root honouring `.gitignore`, `.neoignore` (gitignore
//! syntax, nested), global git excludes and user-supplied extra ignore globs.
//! The walker never descends into the state directory (`.neollmagent/`).

use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use ignore::WalkBuilder;
use ignore::overrides::OverrideBuilder;

use crate::error::{RepoMapError, Result};
use crate::languages::{self, LanguageDef};

/// Default cap on the number of files considered for one project.
pub const DEFAULT_MAX_FILES: usize = 20_000;
/// Files larger than this are not parsed (they are recorded as `skipped`).
pub const DEFAULT_MAX_FILE_SIZE: u64 = 1_000_000;

/// Tuning knobs for [`walk_project`].
#[derive(Clone, Debug)]
pub struct WalkOptions {
    pub max_files: usize,
    pub max_file_size: u64,
    /// Extra ignore globs (`.neoignore` is read from disk by the `ignore` crate).
    pub extra_ignores: Vec<String>,
}

impl Default for WalkOptions {
    fn default() -> Self {
        Self {
            max_files: DEFAULT_MAX_FILES,
            max_file_size: DEFAULT_MAX_FILE_SIZE,
            extra_ignores: Vec::new(),
        }
    }
}

/// One file discovered by the walker.
#[derive(Clone, Debug)]
pub struct WalkEntry {
    /// Absolute (or root-joined) path.
    pub path: PathBuf,
    /// Repo-relative path with `/` separators.
    pub rel: String,
    pub size: u64,
    /// Modification time in nanoseconds since the Unix epoch.
    pub mtime_ns: u64,
    /// Language definition when the file extension is recognised.
    pub language: Option<&'static LanguageDef>,
}

/// Outcome of a full walk.
#[derive(Clone, Debug, Default)]
pub struct WalkResult {
    pub entries: Vec<WalkEntry>,
    /// Files present but not listed because `max_files` was reached.
    pub skipped_for_limit: usize,
    pub truncated: bool,
}

/// Walk `root` and return every candidate file, sorted by relative path.
pub fn walk_project(root: &Path, options: &WalkOptions) -> Result<WalkResult> {
    if !root.is_dir() {
        return Err(RepoMapError::InvalidRoot(root.to_path_buf()));
    }

    let mut builder = WalkBuilder::new(root);
    builder
        .hidden(true)
        .parents(false)
        .ignore(true)
        .git_ignore(true)
        .git_global(true)
        .git_exclude(true)
        .require_git(false)
        .follow_links(false)
        .add_custom_ignore_filename(".neoignore");

    if !options.extra_ignores.is_empty() {
        let mut overrides = OverrideBuilder::new(root);
        for glob in &options.extra_ignores {
            overrides.add(&format!("!{glob}")).map_err(|err| {
                RepoMapError::other(format!("invalid ignore glob {glob:?}: {err}"))
            })?;
        }
        let overrides = overrides
            .build()
            .map_err(|err| RepoMapError::other(format!("invalid ignore globs: {err}")))?;
        builder.overrides(overrides);
    }

    let mut out = WalkResult::default();
    for result in builder.build() {
        let entry = result.map_err(|err| RepoMapError::other(format!("walk failed: {err}")))?;
        if !entry.file_type().is_some_and(|kind| kind.is_file()) {
            continue;
        }
        let path = entry.path();
        let Some(rel) = rel_path(root, path) else {
            continue;
        };
        let Ok(metadata) = entry.metadata() else {
            continue;
        };
        let size = metadata.len();
        let language = languages::for_path(path);
        if out.entries.len() >= options.max_files {
            out.skipped_for_limit += 1;
            out.truncated = true;
            continue;
        }
        out.entries.push(WalkEntry {
            path: path.to_path_buf(),
            rel,
            size,
            mtime_ns: mtime_ns(&metadata),
            language,
        });
    }

    out.entries.sort_by(|left, right| left.rel.cmp(&right.rel));
    Ok(out)
}

/// Convert an absolute path to a repo-relative, `/`-separated path.
pub fn rel_path(root: &Path, path: &Path) -> Option<String> {
    let rel = path.strip_prefix(root).ok()?;
    let text = rel.to_string_lossy().replace('\\', "/");
    if text.is_empty() { None } else { Some(text) }
}

/// Modification time in nanoseconds since the Unix epoch (0 when unavailable).
pub fn mtime_ns(metadata: &std::fs::Metadata) -> u64 {
    metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|duration| {
            duration
                .as_nanos()
                .min(u128::from(u64::MAX))
                .try_into()
                .unwrap_or(u64::MAX)
        })
        .unwrap_or(0)
}

/// Timestamp in seconds since the Unix epoch.
pub fn now_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs() as i64)
        .unwrap_or(0)
}

/// Heuristic: minified or generated files produce noise in the index.
pub fn looks_minified(source: &str) -> bool {
    let mut longest = 0usize;
    let mut lines = 0usize;
    for line in source.lines() {
        lines += 1;
        longest = longest.max(line.len());
        if lines > 50 {
            break;
        }
    }
    longest > 1_000 || (lines <= 3 && source.len() > 2_000)
}

/// Heuristic: a file that starts with a NUL byte is treated as binary.
pub fn looks_binary(bytes: &[u8]) -> bool {
    bytes.iter().take(4096).any(|byte| *byte == 0)
}

/// Read a file as UTF-8, replacing invalid sequences.
pub fn read_text(path: &Path) -> Result<String> {
    let bytes = std::fs::read(path)?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn walks_and_honours_gitignore() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(root.join("src/main.rs"), "fn main() {}\n").unwrap();
        fs::write(root.join("README.md"), "# hi\n").unwrap();
        fs::write(root.join(".gitignore"), "ignored.rs\n").unwrap();
        fs::write(root.join("ignored.rs"), "fn nope() {}\n").unwrap();
        fs::create_dir_all(root.join(".neollmagent/index")).unwrap();
        fs::write(root.join(".neollmagent/index/tags.v1.db"), "").unwrap();

        let result = walk_project(root, &WalkOptions::default()).unwrap();
        let rels: Vec<_> = result.entries.iter().map(|e| e.rel.as_str()).collect();
        assert!(rels.contains(&"src/main.rs"));
        assert!(rels.contains(&"README.md"));
        assert!(!rels.contains(&"ignored.rs"));
        assert!(!rels.iter().any(|rel| rel.starts_with(".neollmagent")));

        let main = result
            .entries
            .iter()
            .find(|entry| entry.rel == "src/main.rs")
            .unwrap();
        assert_eq!(main.language.map(|lang| lang.id), Some("rust"));
        assert!(main.mtime_ns > 0);
    }

    #[test]
    fn detects_minified_sources() {
        let minified = format!("var a = {};", "1+".repeat(1_500));
        assert!(looks_minified(&minified));
        assert!(!looks_minified("fn main() {\n    println!(\"hi\");\n}\n"));
    }

    #[test]
    fn respects_max_files() {
        let dir = tempfile::tempdir().unwrap();
        for index in 0..5 {
            fs::write(dir.path().join(format!("f{index}.rs")), "fn a() {}\n").unwrap();
        }
        let options = WalkOptions {
            max_files: 2,
            ..WalkOptions::default()
        };
        let result = walk_project(dir.path(), &options).unwrap();
        assert_eq!(result.entries.len(), 2);
        assert!(result.truncated);
        assert_eq!(result.skipped_for_limit, 3);
    }
}
