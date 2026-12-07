//! Symbol-index maintenance: blocking scans and the background indexer.
//!
//! A scan walks the project, compares each file's `(mtime, size)` with the
//! index, parses only what changed, and prunes vanished files. Parsing runs on
//! the rayon pool; SQLite writes stay on the calling thread.
//!
//! The background indexer watches the project with `notify` (150 ms debounce)
//! and applies incremental updates on its own thread using its own database
//! connection, guarded by the cross-process lock file.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use rayon::prelude::*;

use crate::error::{RepoMapError, Result};
use crate::index::{FileStatus, IndexLock, SymbolIndex};
use crate::languages;
use crate::tagger::{RawTag, TagExtractor};
use crate::walker::{self, WalkOptions};

/// Debounce window for filesystem events.
pub const DEBOUNCE: Duration = Duration::from_millis(150);
/// How many files are written per transaction.
pub const WRITE_BATCH: usize = 500;

/// Indexer limits and knobs (`[repo_map]` plus `[index]`).
#[derive(Clone, Debug)]
pub struct IndexConfig {
    pub max_files: usize,
    pub max_file_size: u64,
    pub extra_ignores: Vec<String>,
    /// Stop after parsing this many files; `None` parses everything.
    pub max_parse: Option<usize>,
    /// Soft cap on the index database size, in megabytes.
    pub max_cache_mb: u64,
}

impl Default for IndexConfig {
    fn default() -> Self {
        Self {
            max_files: walker::DEFAULT_MAX_FILES,
            max_file_size: walker::DEFAULT_MAX_FILE_SIZE,
            extra_ignores: Vec::new(),
            max_parse: None,
            max_cache_mb: 256,
        }
    }
}

impl IndexConfig {
    pub fn walk_options(&self) -> WalkOptions {
        WalkOptions {
            max_files: self.max_files,
            max_file_size: self.max_file_size,
            extra_ignores: self.extra_ignores.clone(),
        }
    }
}

/// Outcome of one scan.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ScanSummary {
    pub inspected: usize,
    pub parsed: usize,
    pub unchanged: usize,
    pub unsupported: usize,
    pub removed: usize,
    pub errors: usize,
    pub duration: Duration,
}

impl ScanSummary {
    /// True when the scan changed nothing in the index.
    pub fn is_noop(&self) -> bool {
        self.parsed == 0 && self.removed == 0 && self.errors == 0
    }
}

/// What the background indexer is doing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum IndexPhase {
    #[default]
    Idle,
    Scanning,
    Indexing {
        done: usize,
        total: usize,
    },
    Error(String),
}

impl IndexPhase {
    pub fn as_str(&self) -> &str {
        match self {
            Self::Idle => "idle",
            Self::Scanning => "scanning",
            Self::Indexing { .. } => "indexing",
            Self::Error(_) => "error",
        }
    }
}

/// Snapshot of index state for `neo index status`.
#[derive(Clone, Debug, Default)]
pub struct IndexStatus {
    pub root: PathBuf,
    pub db_path: PathBuf,
    pub files: usize,
    pub definitions: usize,
    pub references: usize,
    pub size_bytes: u64,
    pub generation: u64,
    pub phase: IndexPhase,
    pub background: bool,
    pub last_scan: Option<i64>,
    pub last: Option<ScanSummary>,
}

/// A parsed file ready to be written to the index.
struct ParsedFile {
    rel: String,
    mtime_ns: u64,
    size: u64,
    lang: String,
    status: FileStatus,
    tags: Vec<RawTag>,
}

/// Walk `root` and bring the index up to date.
///
/// `priority` lists files to parse first (chat files, then mentioned files);
/// files that are already up to date are skipped entirely.
pub fn scan_blocking(
    index: &SymbolIndex,
    root: &Path,
    config: &IndexConfig,
    priority: &[String],
) -> Result<ScanSummary> {
    let walk = walker::walk_project(root, &config.walk_options())?;
    scan_with_walk(index, root, config, priority, &walk)
}

/// Bring the index up to date from an **already completed** walk.
///
/// Callers that also feed the semantic cache use this to walk the tree once and
/// hand the same snapshot to both caches, so they cannot disagree about which
/// files exist and the ignore rules are evaluated a single time.
pub fn scan_with_walk(
    index: &SymbolIndex,
    root: &Path,
    config: &IndexConfig,
    priority: &[String],
    walk: &walker::WalkResult,
) -> Result<ScanSummary> {
    let started = Instant::now();
    let extractor = TagExtractor::new();
    let priority_rank = priority_rank_map(priority);

    let mut to_parse: Vec<walker::WalkEntry> = Vec::new();
    let mut unsupported = 0usize;
    let mut unchanged = 0usize;
    let mut keep: HashSet<String> = HashSet::with_capacity(walk.entries.len());

    for entry in &walk.entries {
        keep.insert(entry.rel.clone());
        if entry.language.is_none() {
            if !matches!(index.file(&entry.rel)?, Some(record) if record.status == FileStatus::Unsupported && record.mtime_ns == entry.mtime_ns && record.size == entry.size)
            {
                index.mark_file(
                    &entry.rel,
                    entry.mtime_ns,
                    entry.size,
                    None,
                    FileStatus::Unsupported,
                )?;
            }
            unsupported += 1;
            continue;
        }
        let language = entry.language.map(|language| language.id);
        if !index.needs_parse(&entry.rel, entry.mtime_ns, entry.size, language)? {
            unchanged += 1;
            continue;
        }
        to_parse.push(entry.clone());
    }

    // Parse order: chat files, mentioned files, most recently modified, rest.
    to_parse.sort_by(|left, right| {
        let rank = |entry: &walker::WalkEntry| {
            priority_rank.get(&entry.rel).copied().unwrap_or(usize::MAX)
        };
        rank(left)
            .cmp(&rank(right))
            .then(right.mtime_ns.cmp(&left.mtime_ns))
            .then(left.rel.cmp(&right.rel))
    });
    if let Some(max_parse) = config.max_parse {
        to_parse.truncate(max_parse);
    }

    let parsed: Vec<ParsedFile> = to_parse
        .par_iter()
        .map(|entry| parse_entry(root, entry, &extractor))
        .collect();

    let mut summary = ScanSummary {
        inspected: keep.len(),
        unchanged,
        unsupported,
        ..ScanSummary::default()
    };
    for file in parsed {
        index.upsert_file(
            &file.rel,
            file.mtime_ns,
            file.size,
            Some(&file.lang),
            file.status,
            &file.tags,
        )?;
        match file.status {
            FileStatus::Ok => summary.parsed += 1,
            FileStatus::Error => summary.errors += 1,
            FileStatus::Skipped | FileStatus::Unsupported => summary.unsupported += 1,
        }
    }

    summary.removed = index.prune_missing(&keep)?;
    let cap = config.max_cache_mb.saturating_mul(1024 * 1024);
    if cap > 0 {
        index.enforce_size_cap(cap)?;
    }
    index.set_meta("last_scan", &walker::now_secs().to_string())?;
    summary.duration = started.elapsed();
    index.bump_generation()?;
    Ok(summary)
}

fn priority_rank_map(priority: &[String]) -> std::collections::HashMap<String, usize> {
    priority
        .iter()
        .enumerate()
        .map(|(rank, path)| (path.clone(), rank))
        .collect()
}

fn parse_entry(root: &Path, entry: &walker::WalkEntry, extractor: &TagExtractor) -> ParsedFile {
    let _ = root;
    let mut file = ParsedFile {
        rel: entry.rel.clone(),
        mtime_ns: entry.mtime_ns,
        size: entry.size,
        lang: entry
            .language
            .map(|language| language.id.to_string())
            .unwrap_or_default(),
        status: FileStatus::Ok,
        tags: Vec::new(),
    };
    let Some(language) = entry.language else {
        file.status = FileStatus::Unsupported;
        return file;
    };
    let source = match walker::read_text(&entry.path) {
        Ok(source) => source,
        Err(_) => {
            file.status = FileStatus::Error;
            return file;
        }
    };
    if walker::looks_binary(source.as_bytes()) || walker::looks_minified(&source) {
        file.status = FileStatus::Skipped;
        return file;
    }
    match extractor.extract(language, &source) {
        Ok(tags) => file.tags = tags,
        Err(_) => file.status = FileStatus::Error,
    }
    file
}

/// Parse a single file into the index. Returns false when the file is unknown
/// or unsupported (the caller may then treat it as removed).
pub fn index_file_on_disk(index: &SymbolIndex, root: &Path, rel: &str) -> Result<bool> {
    let abs = root.join(rel);
    let Ok(metadata) = std::fs::metadata(&abs) else {
        return Ok(false);
    };
    if metadata.is_dir() || metadata.len() > walker::DEFAULT_MAX_FILE_SIZE {
        return Ok(false);
    }
    let mtime_ns = walker::mtime_ns(&metadata);
    let size = metadata.len();
    let Some(language) = languages::for_path(&abs) else {
        index.mark_file(rel, mtime_ns, size, None, FileStatus::Unsupported)?;
        return Ok(false);
    };
    let entry = walker::WalkEntry {
        path: abs,
        rel: rel.to_string(),
        size,
        mtime_ns,
        language: Some(language),
    };
    let extractor = TagExtractor::new();
    let parsed = parse_entry(root, &entry, &extractor);
    index.upsert_file(
        &parsed.rel,
        parsed.mtime_ns,
        parsed.size,
        Some(&parsed.lang),
        parsed.status,
        &parsed.tags,
    )?;
    Ok(parsed.status == FileStatus::Ok)
}

/// Drop a file from the index (used when it is deleted or becomes ignored).
pub fn remove_file_on_disk(index: &SymbolIndex, _root: &Path, rel: &str) -> Result<bool> {
    index.remove_file(rel)
}

/// Called with each debounced batch of changed project-relative paths.
pub type ChangeHook = Box<dyn Fn(&[String]) + Send>;

/// Shared state between the background indexer thread and its owner.
#[derive(Default)]
struct SharedState {
    phase: IndexPhase,
    last: Option<ScanSummary>,
    stopped: bool,
}

/// Watches the project and keeps the symbol index fresh in the background.
pub struct BackgroundIndexer {
    root: PathBuf,
    config: IndexConfig,
    state: Arc<Mutex<SharedState>>,
    running: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    events: Option<Sender<PathBuf>>,
    worker: Option<JoinHandle<()>>,
    watcher: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for BackgroundIndexer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BackgroundIndexer")
            .field("root", &self.root)
            .field("running", &self.is_running())
            .finish()
    }
}

impl BackgroundIndexer {
    /// Start watching `root`. The initial scan is performed by the caller
    /// (`scan_blocking`) so that startup latency stays predictable.
    pub fn start(root: impl Into<PathBuf>, config: IndexConfig) -> Result<Self> {
        Self::start_with(root, config, None)
    }

    /// Start watching `root` and call `hook` with every debounced batch of
    /// changed paths.
    ///
    /// The semantic cache uses this to piggyback on the same single watcher
    /// instead of running a second one over the same tree.
    pub fn start_with(
        root: impl Into<PathBuf>,
        config: IndexConfig,
        hook: Option<ChangeHook>,
    ) -> Result<Self> {
        let root = root.into();
        let (tx, rx) = mpsc::channel::<PathBuf>();
        let state = Arc::new(Mutex::new(SharedState::default()));
        let running = Arc::new(AtomicBool::new(true));
        let stop = Arc::new(AtomicBool::new(false));

        // Worker: debounce events, then run an incremental scan.
        let worker_hook = hook;
        let worker_root = root.clone();
        let worker_state = Arc::clone(&state);
        let worker_running = Arc::clone(&running);
        let worker_stop = Arc::clone(&stop);
        let worker = std::thread::Builder::new()
            .name("neo-indexer".to_string())
            .spawn(move || {
                let index = match SymbolIndex::open(&worker_root) {
                    Ok(index) => index,
                    Err(err) => {
                        *worker_state.lock().unwrap() = SharedState {
                            phase: IndexPhase::Error(err.to_string()),
                            last: None,
                            stopped: true,
                        };
                        worker_running.store(false, Ordering::SeqCst);
                        return;
                    }
                };
                loop {
                    let first = match rx.recv_timeout(Duration::from_millis(250)) {
                        Ok(path) => Some(path),
                        Err(RecvTimeoutError::Timeout) => None,
                        Err(RecvTimeoutError::Disconnected) => break,
                    };
                    if worker_stop.load(Ordering::SeqCst) {
                        break;
                    }
                    let Some(first) = first else {
                        continue;
                    };

                    // Debounce: collect everything that arrives in the window.
                    std::thread::sleep(DEBOUNCE);
                    let mut changed: HashSet<String> = HashSet::new();
                    if let Some(rel) = walker::rel_path(&worker_root, &first) {
                        changed.insert(rel);
                    }
                    while let Ok(path) = rx.try_recv() {
                        if let Some(rel) = walker::rel_path(&worker_root, &path) {
                            changed.insert(rel);
                        }
                    }
                    if changed.is_empty() {
                        continue;
                    }

                    worker_state.lock().unwrap().phase = IndexPhase::Scanning;
                    let lock = match IndexLock::try_acquire(&index_lock_path(&worker_root)) {
                        Ok(Some(lock)) => lock,
                        Ok(None) => {
                            // Another process is writing; try again later.
                            worker_state.lock().unwrap().phase = IndexPhase::Idle;
                            continue;
                        }
                        Err(err) => {
                            worker_state.lock().unwrap().phase = IndexPhase::Error(err.to_string());
                            continue;
                        }
                    };

                    let mut summary = ScanSummary::default();
                    let started = Instant::now();
                    let mut changed: Vec<String> = changed.into_iter().collect();
                    changed.sort();
                    if let Some(hook) = &worker_hook {
                        hook(&changed);
                    }
                    let total = changed.len();
                    for (done, rel) in changed.iter().enumerate() {
                        {
                            let mut guard = worker_state.lock().unwrap();
                            guard.phase = IndexPhase::Indexing { done, total };
                        }
                        let abs = worker_root.join(rel);
                        if abs.exists() {
                            match index_file_on_disk(&index, &worker_root, rel) {
                                Ok(true) => summary.parsed += 1,
                                Ok(false) => summary.unsupported += 1,
                                Err(err) => {
                                    summary.errors += 1;
                                    let mut guard = worker_state.lock().unwrap();
                                    guard.phase = IndexPhase::Error(err.to_string());
                                }
                            }
                        } else {
                            match remove_file_on_disk(&index, &worker_root, rel) {
                                Ok(true) => summary.removed += 1,
                                Ok(_) => {}
                                Err(err) => {
                                    summary.errors += 1;
                                    let _ = err;
                                }
                            }
                        }
                    }
                    summary.inspected = total;
                    summary.duration = started.elapsed();
                    {
                        let mut guard = worker_state.lock().unwrap();
                        if matches!(guard.phase, IndexPhase::Indexing { .. }) {
                            guard.phase = IndexPhase::Idle;
                        }
                        guard.last = Some(summary);
                    }
                    drop(lock);
                }
                worker_running.store(false, Ordering::SeqCst);
                worker_state.lock().unwrap().stopped = true;
            })
            .map_err(RepoMapError::Io)?;

        // Watcher: forward raw paths to the worker.
        let watcher_root = root.clone();
        let watcher_sender = tx.clone();
        let watcher_stop = Arc::clone(&stop);
        let watcher = std::thread::Builder::new()
            .name("neo-watcher".to_string())
            .spawn(move || {
                use notify::{RecursiveMode, Watcher};
                let (event_tx, event_rx) = mpsc::channel();
                let mut watcher = match notify::recommended_watcher(move |event| {
                    let _ = event_tx.send(event);
                }) {
                    Ok(watcher) => watcher,
                    Err(_) => return,
                };
                if watcher
                    .watch(&watcher_root, RecursiveMode::Recursive)
                    .is_err()
                {
                    return;
                }
                while !watcher_stop.load(Ordering::SeqCst) {
                    match event_rx.recv_timeout(Duration::from_millis(200)) {
                        Ok(Ok(event)) => {
                            if !event.kind.is_modify()
                                && !event.kind.is_create()
                                && !event.kind.is_remove()
                            {
                                continue;
                            }
                            for path in event.paths {
                                if watcher_sender.send(path).is_err() {
                                    return;
                                }
                            }
                        }
                        Ok(Err(_)) => continue,
                        Err(RecvTimeoutError::Timeout) => continue,
                        Err(RecvTimeoutError::Disconnected) => return,
                    }
                }
            })
            .map_err(RepoMapError::Io)?;

        Ok(Self {
            root,
            config,
            state,
            running,
            stop,
            events: Some(tx),
            worker: Some(worker),
            watcher: Some(watcher),
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn config(&self) -> &IndexConfig {
        &self.config
    }

    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::SeqCst)
    }

    pub fn phase(&self) -> IndexPhase {
        self.state.lock().unwrap().phase.clone()
    }

    pub fn last_summary(&self) -> Option<ScanSummary> {
        self.state.lock().unwrap().last.clone()
    }

    /// Queue a path for incremental indexing without waiting for the watcher.
    pub fn notify_changed(&self, path: impl Into<PathBuf>) {
        if let Some(sender) = &self.events {
            let _ = sender.send(path.into());
        }
    }

    /// Stop watching and wait for the worker to exit.
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        self.events.take();
        if let Some(watcher) = self.watcher.take() {
            let _ = watcher.join();
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        self.running.store(false, Ordering::SeqCst);
    }
}

impl Drop for BackgroundIndexer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn index_lock_path(root: &Path) -> PathBuf {
    crate::index_dir(root).join("lock")
}

/// Collect the status used by `neo index status`.
pub fn status(index: &SymbolIndex, background: Option<&BackgroundIndexer>) -> Result<IndexStatus> {
    let counts = index.counts()?;
    Ok(IndexStatus {
        root: index.root().to_path_buf(),
        db_path: index.db_path().to_path_buf(),
        files: counts.files,
        definitions: counts.definitions,
        references: counts.references,
        size_bytes: index.size_bytes().unwrap_or(0),
        generation: index.generation(),
        phase: background
            .map(BackgroundIndexer::phase)
            .unwrap_or(IndexPhase::Idle),
        background: background.is_some_and(BackgroundIndexer::is_running),
        last_scan: index
            .meta("last_scan")?
            .and_then(|value| value.parse::<i64>().ok()),
        last: background.and_then(BackgroundIndexer::last_summary),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn project(files: &[(&str, &str)]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for (rel, contents) in files {
            let path = dir.path().join(rel);
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(path, contents).unwrap();
        }
        dir
    }

    #[test]
    fn scans_then_reuses_the_cache() {
        let dir = project(&[
            ("src/lib.rs", "pub fn render() -> i32 { 1 }\n"),
            ("Cargo.toml", "[package]\nname = \"x\"\n"),
        ]);
        let index = SymbolIndex::open(dir.path()).unwrap();
        let config = IndexConfig::default();

        let first = scan_blocking(&index, dir.path(), &config, &[]).unwrap();
        assert_eq!(first.parsed, 2, "{first:?}");
        assert_eq!(
            index
                .search_symbols("render", None, None, 10)
                .unwrap()
                .len(),
            1
        );

        // Second scan must not re-parse anything (acceptance criterion 12).
        let second = scan_blocking(&index, dir.path(), &config, &[]).unwrap();
        assert_eq!(second.parsed, 0, "{second:?}");
        assert!(second.is_noop());
    }

    #[test]
    fn reparses_modified_files_and_prunes_deleted_ones() {
        let dir = project(&[("a.rs", "pub fn one() {}\n"), ("b.rs", "pub fn two() {}\n")]);
        let index = SymbolIndex::open(dir.path()).unwrap();
        let config = IndexConfig::default();
        scan_blocking(&index, dir.path(), &config, &[]).unwrap();

        std::thread::sleep(Duration::from_millis(10));
        std::fs::write(dir.path().join("a.rs"), "pub fn three() {}\n").unwrap();
        std::fs::remove_file(dir.path().join("b.rs")).unwrap();

        let summary = scan_blocking(&index, dir.path(), &config, &[]).unwrap();
        assert_eq!(summary.parsed, 1, "{summary:?}");
        assert_eq!(summary.removed, 1, "{summary:?}");
        assert!(index.search_symbols("three", None, None, 5).unwrap().len() == 1);
        assert!(
            index
                .search_symbols("two", None, None, 5)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn priority_files_are_parsed_first() {
        let dir = project(&[
            ("src/a.rs", "pub fn alpha() {}\n"),
            ("src/b.rs", "pub fn beta() {}\n"),
        ]);
        let index = SymbolIndex::open(dir.path()).unwrap();
        let config = IndexConfig {
            max_parse: Some(1),
            ..IndexConfig::default()
        };
        let summary =
            scan_blocking(&index, dir.path(), &config, &["src/b.rs".to_string()]).unwrap();
        assert_eq!(summary.parsed, 1);
        assert!(
            !index
                .search_symbols("beta", None, None, 5)
                .unwrap()
                .is_empty()
        );
        assert!(
            index
                .search_symbols("alpha", None, None, 5)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn indexes_single_files_on_demand() {
        let dir = project(&[("src/a.rs", "pub fn alpha() {}\n")]);
        let index = SymbolIndex::open(dir.path()).unwrap();
        assert!(index_file_on_disk(&index, dir.path(), "src/a.rs").unwrap());
        assert_eq!(index.outline("src/a.rs").unwrap().len(), 1);
        assert!(remove_file_on_disk(&index, dir.path(), "src/a.rs").unwrap());
        assert!(index.outline("src/a.rs").unwrap().is_empty());
    }
}
