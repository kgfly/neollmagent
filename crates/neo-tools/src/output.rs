//! Output budgeting: truncate what the model sees, spill the rest to disk.
//!
//! Tool output is the main way a prompt explodes. Every tool funnels its text
//! through [`limit`], which keeps a head and a tail slice, writes the complete
//! output to a file, and tells the model where to find it. Keeping both ends
//! matters: command output is interesting at the start (what it is doing) and at
//! the end (why it failed).

use std::io::Write;
use std::path::{Path, PathBuf};

/// Output larger than this (in bytes) is truncated by default.
pub const DEFAULT_MAX_OUTPUT: usize = 30_000;

/// Marker inserted where output was removed.
pub const TRUNCATION_MARKER: &str = "\n... [output truncated] ...\n";

/// A spilled file, so the model can ask for more.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spill {
    pub path: PathBuf,
    /// Size of the complete output in bytes.
    pub bytes: usize,
    /// Number of lines in the complete output.
    pub lines: usize,
}

impl Spill {
    /// The line telling the model where the full output lives.
    pub fn hint(&self) -> String {
        format!(
            "full output ({} bytes, {} lines): {} — read it with `read` and \
             `offset`/`limit` if you need the middle",
            self.bytes,
            self.lines,
            self.path.display()
        )
    }
}

/// Truncate `text` to `limit` bytes, spilling the original when it is too big.
///
/// Returns the text for the model plus the spill record, if any. Binary-ish
/// output is summarised rather than dumped.
pub fn limit(
    tool: &str,
    text: String,
    max_bytes: usize,
    spill_dir: &Path,
) -> (String, Option<Spill>) {
    let max_bytes = max_bytes.max(256);
    if text.len() <= max_bytes {
        return (text, None);
    }

    let lines = text.lines().count();
    let spill = write_spill(tool, &text, spill_dir, lines);

    let marker_len = TRUNCATION_MARKER.len();
    let hint_len = spill
        .as_ref()
        .map(|spill| format!("({})\n", spill.hint()).len())
        .unwrap_or(0);
    let budget = max_bytes.saturating_sub(marker_len + hint_len);
    let head = budget * 3 / 5;
    let tail = budget - head;
    let head_end = floor_boundary(&text, head);
    let tail_start = ceil_boundary(&text, text.len() - tail);

    let mut out = String::with_capacity(max_bytes);
    out.push_str(&text[..head_end]);
    out.push_str(TRUNCATION_MARKER);
    if let Some(spill) = &spill {
        out.push_str(&format!("({})\n", spill.hint()));
    }
    if tail_start < text.len() && tail_start > head_end {
        out.push_str(&text[tail_start..]);
    }
    (out, spill)
}

fn write_spill(tool: &str, text: &str, spill_dir: &Path, lines: usize) -> Option<Spill> {
    if std::fs::create_dir_all(spill_dir).is_err() {
        return None;
    }
    let safe: String = tool
        .chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '_' })
        .collect();
    let path = spill_dir.join(format!("{safe}-{}.txt", monotonic_suffix()));
    let mut file = std::fs::File::create(&path).ok()?;
    file.write_all(text.as_bytes()).ok()?;
    Some(Spill {
        path,
        bytes: text.len(),
        lines,
    })
}

/// A unique-ish suffix without pulling in a uuid dependency.
fn monotonic_suffix() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let counter = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as u64)
        .unwrap_or(0);
    format!("{nanos:x}-{counter:x}")
}

/// Largest index <= `at` on a char boundary.
fn floor_boundary(text: &str, at: usize) -> usize {
    let mut at = at.min(text.len());
    while at > 0 && !text.is_char_boundary(at) {
        at -= 1;
    }
    at
}

/// Smallest index >= `at` on a char boundary.
fn ceil_boundary(text: &str, at: usize) -> usize {
    let mut at = at.min(text.len());
    while at < text.len() && !text.is_char_boundary(at) {
        at += 1;
    }
    at
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_output_passes_through_untouched() {
        let dir = tempfile::tempdir().unwrap();
        let (text, spill) = limit("read", "hello".to_string(), 1024, dir.path());
        assert_eq!(text, "hello");
        assert!(spill.is_none());
    }

    #[test]
    fn large_output_keeps_head_and_tail_and_spills() {
        let dir = tempfile::tempdir().unwrap();
        let body: String = (0..5_000).map(|line| format!("line {line}\n")).collect();
        let (text, spill) = limit("bash", body.clone(), 2_000, dir.path());

        assert!(text.len() <= 2_000, "got {} bytes", text.len());
        assert!(text.contains("line 0\n"), "head kept");
        assert!(text.contains("line 4999"), "tail kept");
        assert!(text.contains(TRUNCATION_MARKER.trim()));
        assert!(!text.contains("line 2500\n"), "middle removed");

        let spill = spill.expect("spill");
        assert_eq!(spill.bytes, body.len());
        assert_eq!(spill.lines, 5_000);
        let stored = std::fs::read_to_string(&spill.path).unwrap();
        assert_eq!(stored, body);
        assert!(text.contains(&spill.path.display().to_string()));
    }

    #[test]
    fn truncation_respects_utf8_boundaries() {
        let dir = tempfile::tempdir().unwrap();
        let body = "→".repeat(4_000);
        let (text, _) = limit("read", body, 1_001, dir.path());
        assert!(text.chars().count() > 0);
        // A valid String is guaranteed if slicing was boundary-safe (no panic).
        assert!(text.starts_with('→'));
    }

    #[test]
    fn spill_paths_are_unique() {
        let dir = tempfile::tempdir().unwrap();
        let first = limit("bash", "x".repeat(4096), 512, dir.path()).1.unwrap();
        let second = limit("bash", "x".repeat(4096), 512, dir.path()).1.unwrap();
        assert_ne!(first.path, second.path);
        assert!(first.path.exists() && second.path.exists());
        assert!(first.hint().contains("4096 bytes"));
    }

    #[test]
    fn missing_spill_directory_still_truncates() {
        // A path under a regular file can never be created as a directory,
        // on any platform (unlike `/proc/...`, which Windows silently creates).
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("not-a-dir");
        std::fs::write(&file, "x").unwrap();
        let (text, spill) = limit("bash", "y".repeat(4096), 512, &file.join("spill"));
        assert!(text.len() <= 512);
        assert!(spill.is_none());
        assert!(!text.contains("full output"));
    }
}
