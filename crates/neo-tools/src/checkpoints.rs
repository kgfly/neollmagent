//! Snapshots taken before a tool changes a file, so edits are reversible.
//!
//! The store is deliberately dumb: it copies whole files into
//! `.neollmagent/checkpoints/` and appends one JSON line per snapshot. That is
//! enough to answer "put that file back" without a VCS, works on every platform,
//! and never rewrites the index. Disabled by default; the CLI turns it on with
//! `--checkpoints`.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use neo_protocol::Result;

/// Directory (relative to the workspace) that holds snapshots.
pub const CHECKPOINT_DIR: &str = ".neollmagent/checkpoints";
/// Index file listing every snapshot in order.
pub const CHECKPOINT_INDEX: &str = "index.jsonl";

/// One recorded snapshot.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Checkpoint {
    /// Monotonic sequence number, 1-based.
    pub seq: u64,
    /// Workspace-relative path that was changed.
    pub path: String,
    /// Copy of the file before the change; `None` when the file did not exist.
    pub snapshot: Option<String>,
    /// Tool that made the change.
    pub tool: String,
}

impl Checkpoint {
    /// Copy of the original content, if the file existed.
    pub fn content(&self, root: &Path) -> Option<String> {
        let stored = self.snapshot.as_ref()?;
        std::fs::read_to_string(Path::new(root).join(CHECKPOINT_DIR).join(stored)).ok()
    }
}

/// Snapshot storage for one workspace.
#[derive(Debug)]
pub struct CheckpointStore {
    dir: PathBuf,
    root: PathBuf,
    enabled: bool,
    seq: Mutex<u64>,
}

impl CheckpointStore {
    /// A store that records nothing.
    pub fn disabled(root: impl AsRef<Path>) -> Self {
        let root = root.as_ref().to_path_buf();
        Self {
            dir: root.join(CHECKPOINT_DIR),
            root,
            enabled: false,
            seq: Mutex::new(0),
        }
    }

    /// An enabled store under `<root>/.neollmagent/checkpoints`.
    pub fn open(root: impl AsRef<Path>) -> Self {
        Self {
            dir: root.as_ref().join(CHECKPOINT_DIR),
            root: root.as_ref().to_path_buf(),
            enabled: true,
            seq: Mutex::new(0),
        }
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Record the pre-change content of `path`. Returns the new checkpoint.
    ///
    /// Does nothing (and returns `None`) when the store is disabled.
    pub fn snapshot(&self, path: &Path, tool: &str) -> Result<Option<Checkpoint>> {
        if !self.enabled {
            return Ok(None);
        }
        std::fs::create_dir_all(&self.dir)?;
        let seq = {
            let mut guard = self.seq.lock().expect("checkpoint counter poisoned");
            *guard += 1;
            *guard
        };
        let relative = path
            .strip_prefix(&self.root)
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/");
        let flat = relative.replace('/', "__");
        let snapshot = if path.exists() {
            let name = format!("{seq:04}-{flat}");
            std::fs::copy(path, self.dir.join(&name))?;
            Some(name)
        } else {
            None
        };
        let checkpoint = Checkpoint {
            seq,
            path: relative,
            snapshot: snapshot.clone(),
            tool: tool.to_string(),
        };
        let mut index = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.dir.join(CHECKPOINT_INDEX))?;
        writeln!(index, "{}", serde_json::to_string(&checkpoint)?)?;
        Ok(Some(checkpoint))
    }

    /// Every recorded checkpoint, oldest first.
    pub fn list(&self) -> Result<Vec<Checkpoint>> {
        let path = self.dir.join(CHECKPOINT_INDEX);
        let Ok(text) = std::fs::read_to_string(&path) else {
            return Ok(Vec::new());
        };
        let mut out = Vec::new();
        for line in text.lines().filter(|line| !line.trim().is_empty()) {
            match serde_json::from_str::<Checkpoint>(line) {
                Ok(checkpoint) => out.push(checkpoint),
                // A truncated final line (killed process) must not hide the rest.
                Err(_) => continue,
            }
        }
        Ok(out)
    }

    /// Restore the newest snapshot for `path`, returning what was written.
    ///
    /// Files that did not exist before the change are removed again.
    pub fn restore_latest(&self, path: &Path) -> Result<Option<Checkpoint>> {
        let relative = path
            .strip_prefix(&self.root)
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/");
        let found = self
            .list()?
            .into_iter()
            .rev()
            .find(|checkpoint| checkpoint.path == relative);
        let Some(checkpoint) = found else {
            return Ok(None);
        };
        match checkpoint.content(&self.root) {
            Some(content) => {
                if let Some(parent) = path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(path, content)?;
            }
            None => {
                if path.exists() {
                    std::fs::remove_file(path)?;
                }
            }
        }
        Ok(Some(checkpoint))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_store_records_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let store = CheckpointStore::disabled(dir.path());
        let file = dir.path().join("a.txt");
        std::fs::write(&file, "one").unwrap();
        assert!(store.snapshot(&file, "write").unwrap().is_none());
        assert!(store.list().unwrap().is_empty());
    }

    #[test]
    fn snapshots_are_numbered_and_listed_in_order() {
        let dir = tempfile::tempdir().unwrap();
        let store = CheckpointStore::open(dir.path());
        let first = dir.path().join("a.txt");
        let second = dir.path().join("nested/b.txt");
        std::fs::write(&first, "one").unwrap();
        std::fs::create_dir_all(second.parent().unwrap()).unwrap();
        std::fs::write(&second, "two").unwrap();

        let one = store.snapshot(&first, "write").unwrap().unwrap();
        let two = store.snapshot(&second, "edit").unwrap().unwrap();
        assert_eq!((one.seq, one.path.as_str()), (1, "a.txt"));
        assert_eq!((two.seq, two.path.as_str()), (2, "nested/b.txt"));
        assert_eq!(one.content(dir.path()).as_deref(), Some("one"));

        let listed = store.list().unwrap();
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[1].tool, "edit");
    }

    #[test]
    fn restore_latest_puts_the_file_back() {
        let dir = tempfile::tempdir().unwrap();
        let store = CheckpointStore::open(dir.path());
        let file = dir.path().join("a.txt");
        std::fs::write(&file, "original").unwrap();
        store.snapshot(&file, "edit").unwrap();
        std::fs::write(&file, "modified").unwrap();
        store.snapshot(&file, "edit").unwrap();
        std::fs::write(&file, "modified again").unwrap();

        store.restore_latest(&file).unwrap().unwrap();
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "modified");
        assert!(store.restore_latest(&file).unwrap().is_some());
    }

    #[test]
    fn restoring_a_new_file_deletes_it() {
        let dir = tempfile::tempdir().unwrap();
        let store = CheckpointStore::open(dir.path());
        let file = dir.path().join("new.txt");
        let checkpoint = store.snapshot(&file, "write").unwrap().unwrap();
        assert!(checkpoint.snapshot.is_none());
        std::fs::write(&file, "created").unwrap();
        store.restore_latest(&file).unwrap();
        assert!(!file.exists());
    }

    #[test]
    fn corrupt_index_lines_are_skipped() {
        let dir = tempfile::tempdir().unwrap();
        let store = CheckpointStore::open(dir.path());
        let file = dir.path().join("a.txt");
        std::fs::write(&file, "x").unwrap();
        store.snapshot(&file, "write").unwrap();
        let index = store.dir().join(CHECKPOINT_INDEX);
        let mut text = std::fs::read_to_string(&index).unwrap();
        text.push_str("{\"seq\":2,\"pa");
        std::fs::write(&index, text).unwrap();
        assert_eq!(store.list().unwrap().len(), 1);
    }
}
