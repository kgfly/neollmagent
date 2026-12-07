//! Persistent SQLite symbol index (`<project>/.neollmagent/index/tags.v1.db`).
//!
//! The index is the on-disk "symbol cache": one record per file, validated by
//! `(mtime, size)`, holding every definition and reference extracted from that
//! file. Unchanged files are never re-parsed, across turns, sessions and
//! processes.
//!
//! Layout (see the implementation spec §4.8.1):
//!
//! ```sql
//! meta  (key, value)                       -- format_version, grammar_set_hash, generation
//! files (path, mtime_ns, size, hash, lang, parsed_at, last_used, status, defs, refs)
//!   -- hash is a fingerprint of the stored tag set (see `file_fingerprint`)
//! defs  (id, path, name, kind, line, end_line, signature)
//! refs  (id, path, name, line)
//! defs_fts (name, path)                    -- FTS5 trigram, used by symbol_search
//! ```

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use rusqlite::{Connection, OptionalExtension, params};

use crate::INDEX_FORMAT_VERSION;
use crate::error::{RepoMapError, Result};
use crate::tagger::RawTag;
use crate::walker::now_secs;

/// Validation state of one file in the index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileStatus {
    /// Parsed successfully.
    Ok,
    /// The grammar or tags query failed.
    Error,
    /// Too large, binary or minified.
    Skipped,
    /// No grammar for this extension; listed for the repo map only.
    Unsupported,
}

impl FileStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            FileStatus::Ok => "ok",
            FileStatus::Error => "error",
            FileStatus::Skipped => "skipped",
            FileStatus::Unsupported => "unsupported",
        }
    }

    pub fn parse(value: &str) -> Self {
        match value {
            "ok" => FileStatus::Ok,
            "error" => FileStatus::Error,
            "skipped" => FileStatus::Skipped,
            _ => FileStatus::Unsupported,
        }
    }

    pub fn needs_parse(self) -> bool {
        matches!(self, FileStatus::Ok | FileStatus::Error)
    }
}

/// A row of the `files` table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileRecord {
    pub path: String,
    pub mtime_ns: u64,
    pub size: u64,
    pub lang: Option<String>,
    pub parsed_at: i64,
    pub last_used: i64,
    pub status: FileStatus,
    pub defs: u32,
    pub refs: u32,
}

/// A row of the `defs` table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DefinitionRecord {
    pub path: String,
    pub name: String,
    pub kind: String,
    pub line: u32,
    pub end_line: u32,
    pub signature: String,
}

/// A reference site.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefRecord {
    pub path: String,
    pub name: String,
    pub line: u32,
}

/// A `symbol_search` hit.
#[derive(Clone, Debug, PartialEq)]
pub struct SymbolHit {
    pub path: String,
    pub name: String,
    pub kind: String,
    pub line: u32,
    pub end_line: u32,
    pub signature: String,
    pub score: f32,
}

/// Aggregate counters for `neo index status`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IndexCounts {
    pub files: usize,
    pub parsed: usize,
    pub errors: usize,
    pub skipped: usize,
    pub definitions: usize,
    pub references: usize,
    pub generation: u64,
}

/// A cross-process writer lock (`index/lock`). Dropping it releases the lock.
#[derive(Debug)]
pub struct IndexLock {
    _file: std::fs::File,
}

impl IndexLock {
    /// Try to become the single writer for this project's index.
    ///
    /// Returns `Ok(None)` when another process holds the lock.
    pub fn try_acquire(path: &Path) -> Result<Option<Self>> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(path)?;
        match file.try_lock() {
            Ok(()) => Ok(Some(Self { _file: file })),
            Err(_) => Ok(None),
        }
    }
}

/// Handle to the on-disk symbol index. Cheap to clone behind an `Arc`.
pub struct SymbolIndex {
    root: PathBuf,
    db_path: PathBuf,
    conn: Mutex<Connection>,
    generation: AtomicU64,
    in_memory: bool,
    fts: bool,
}

impl std::fmt::Debug for SymbolIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SymbolIndex")
            .field("root", &self.root)
            .field("db_path", &self.db_path)
            .field("generation", &self.generation.load(Ordering::Relaxed))
            .field("in_memory", &self.in_memory)
            .field("fts", &self.fts)
            .finish()
    }
}

impl SymbolIndex {
    /// Open (creating when needed) the index for `root`.
    ///
    /// A corrupt or unreadable database is deleted and rebuilt; if even that
    /// fails an in-memory index is used so the agent keeps working.
    pub fn open(root: &Path) -> Result<Self> {
        let dir = crate::index_dir(root);
        std::fs::create_dir_all(&dir)?;
        write_gitignore(&dir)?;
        prune_old_databases(&dir)?;

        let db_path = crate::tags_db_path(root);
        match Self::open_file(root, &db_path) {
            Ok(index) => Ok(index),
            Err(first) => {
                // Corrupt database or incompatible schema: start over.
                if db_path.exists() {
                    let _ = std::fs::remove_file(&db_path);
                    let _ = std::fs::remove_file(db_path.with_extension("db-wal"));
                    let _ = std::fs::remove_file(db_path.with_extension("db-shm"));
                    if let Ok(index) = Self::open_file(root, &db_path) {
                        return Ok(index);
                    }
                }
                let mut index = Self::open_in_memory(root)?;
                index.in_memory = true;
                let _ = first;
                Ok(index)
            }
        }
    }

    /// Open an in-memory index (used as a fallback and by tests).
    pub fn open_in_memory(root: &Path) -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        let fts = initialise(&conn)?;
        Ok(Self {
            root: root.to_path_buf(),
            db_path: PathBuf::from(":memory:"),
            conn: Mutex::new(conn),
            generation: AtomicU64::new(1),
            in_memory: true,
            fts,
        })
    }

    fn open_file(root: &Path, db_path: &Path) -> Result<Self> {
        let conn = Connection::open(db_path)?;
        // `quick_check` is much cheaper than `integrity_check` and catches the
        // corruption modes we care about (truncated/torn WAL).
        let check: String = conn
            .query_row("PRAGMA quick_check", [], |row| row.get(0))
            .unwrap_or_else(|_| "failed".to_string());
        if check != "ok" {
            return Err(RepoMapError::other(format!(
                "index database is corrupt: {check}"
            )));
        }
        let fts = initialise(&conn)?;
        let generation = conn
            .query_row(
                "SELECT value FROM meta WHERE key = 'generation'",
                [],
                |row| row.get::<_, String>(0),
            )
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .unwrap_or(1);
        Ok(Self {
            root: root.to_path_buf(),
            db_path: db_path.to_path_buf(),
            conn: Mutex::new(conn),
            generation: AtomicU64::new(generation),
            in_memory: false,
            fts,
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    /// True when the index lives in memory only (corruption fallback).
    pub fn in_memory(&self) -> bool {
        self.in_memory
    }

    /// Monotonic counter bumped on every write; the repo-map cache key uses it.
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Relaxed)
    }

    pub fn bump_generation(&self) -> Result<u64> {
        let conn = self.conn()?;
        Self::bump_generation_on(&conn, &self.generation)
    }

    /// Bump the generation through a connection the caller already holds.
    /// (`std::sync::Mutex` is not re-entrant, so writers must not call
    /// [`Self::bump_generation`] while holding the guard.)
    fn bump_generation_on(conn: &Connection, generation: &AtomicU64) -> Result<u64> {
        let generation = generation.fetch_add(1, Ordering::Relaxed) + 1;
        conn.execute(
            "INSERT INTO meta (key, value) VALUES ('generation', ?1)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![generation.to_string()],
        )?;
        conn.execute(
            "INSERT INTO meta (key, value) VALUES ('updated_at', ?1)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![now_secs().to_string()],
        )?;
        Ok(generation)
    }

    fn conn(&self) -> Result<std::sync::MutexGuard<'_, Connection>> {
        self.conn
            .lock()
            .map_err(|_| RepoMapError::other("symbol index connection poisoned"))
    }

    // --- files ---------------------------------------------------------

    /// All file records, ordered by path.
    /// Fingerprint of the tag set stored for `rel`.
    ///
    /// `(mtime, size)` decides whether a file needs re-parsing; the fingerprint
    /// records *what* was parsed, so a grammar or query change that silently
    /// alters the extracted tags can be detected after the fact.
    pub fn file_fingerprint(&self, rel: &str) -> Result<Option<u64>> {
        let conn = self.conn()?;
        let hash: Option<Vec<u8>> = conn
            .query_row(
                "SELECT hash FROM files WHERE path = ?1",
                params![rel],
                |row| row.get(0),
            )
            .ok()
            .flatten();
        Ok(hash.and_then(|bytes| {
            let array: [u8; 8] = bytes.as_slice().try_into().ok()?;
            Some(u64::from_le_bytes(array))
        }))
    }

    pub fn files(&self) -> Result<Vec<FileRecord>> {
        let conn = self.conn()?;
        let mut statement = conn.prepare(
            "SELECT path, mtime_ns, size, lang, parsed_at, last_used, status, defs, refs \
             FROM files ORDER BY path",
        )?;
        let rows = statement.query_map([], map_file_row)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// All indexed file paths, including `unsupported` ones.
    pub fn paths(&self) -> Result<Vec<String>> {
        Self::paths_of(&self.files()?)
    }

    pub fn paths_of(files: &[FileRecord]) -> Result<Vec<String>> {
        Ok(files.iter().map(|file| file.path.clone()).collect())
    }

    /// Look up a single file record.
    pub fn file(&self, rel: &str) -> Result<Option<FileRecord>> {
        let conn = self.conn()?;
        let record = conn
            .query_row(
                "SELECT path, mtime_ns, size, lang, parsed_at, last_used, status, defs, refs \
                 FROM files WHERE path = ?1",
                params![rel],
                map_file_row,
            )
            .optional()?;
        Ok(record)
    }

    /// True when `rel` must be (re-)parsed for the given `(mtime, size, lang)`.
    pub fn needs_parse(
        &self,
        rel: &str,
        mtime_ns: u64,
        size: u64,
        lang: Option<&str>,
    ) -> Result<bool> {
        let Some(record) = self.file(rel)? else {
            return Ok(true);
        };
        Ok(record.mtime_ns != mtime_ns
            || record.size != size
            || record.lang.as_deref() != lang
            || !record.status.needs_parse())
    }

    /// Insert or replace a file together with the tags extracted from it.
    pub fn upsert_file(
        &self,
        rel: &str,
        mtime_ns: u64,
        size: u64,
        lang: Option<&str>,
        status: FileStatus,
        tags: &[RawTag],
    ) -> Result<()> {
        let mut conn = self.conn()?;
        let tx = conn.transaction()?;
        delete_tags(&tx, rel, self.fts)?;

        let definitions = tags.iter().filter(|tag| tag.is_definition()).count();
        let references = tags.len() - definitions;
        let fingerprint = tags_fingerprint(rel, tags);
        tx.execute(
            "INSERT INTO files (path, mtime_ns, size, hash, lang, parsed_at, last_used, status, defs, refs) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?6, ?7, ?8, ?9)
             ON CONFLICT(path) DO UPDATE SET
                 mtime_ns = excluded.mtime_ns,
                 size = excluded.size,
                 hash = excluded.hash,
                 lang = excluded.lang,
                 parsed_at = excluded.parsed_at,
                 status = excluded.status,
                 defs = excluded.defs,
                 refs = excluded.refs",
            params![
                rel,
                mtime_ns as i64,
                size as i64,
                fingerprint.to_le_bytes().to_vec(),
                lang,
                now_secs(),
                status.as_str(),
                definitions as i64,
                references as i64
            ],
        )?;

        {
            let mut insert_def = tx.prepare(
                "INSERT INTO defs (path, name, kind, line, end_line, signature) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            )?;
            let mut insert_ref =
                tx.prepare("INSERT INTO refs (path, name, line) VALUES (?1, ?2, ?3)")?;
            let mut insert_fts = if self.fts {
                Some(tx.prepare("INSERT INTO defs_fts (rowid, name, path) VALUES (?1, ?2, ?3)")?)
            } else {
                None
            };

            for tag in tags {
                if tag.is_definition() {
                    insert_def.execute(params![
                        rel,
                        tag.name,
                        tag.kind,
                        tag.line as i64,
                        tag.end_line as i64,
                        tag.signature
                    ])?;
                    if let Some(insert_fts) = insert_fts.as_mut() {
                        let id = tx.last_insert_rowid();
                        insert_fts.execute(params![id, tag.name, rel])?;
                    }
                } else {
                    insert_ref.execute(params![rel, tag.name, tag.line as i64])?;
                }
            }
        }

        tx.commit()?;
        Self::bump_generation_on(&conn, &self.generation)?;
        Ok(())
    }

    /// Record a file without tags (unsupported, skipped or failed).
    pub fn mark_file(
        &self,
        rel: &str,
        mtime_ns: u64,
        size: u64,
        lang: Option<&str>,
        status: FileStatus,
    ) -> Result<()> {
        self.upsert_file(rel, mtime_ns, size, lang, status, &[])
    }

    /// Remove a file and its tags. Returns true when the file was present.
    pub fn remove_file(&self, rel: &str) -> Result<bool> {
        let mut conn = self.conn()?;
        let tx = conn.transaction()?;
        delete_tags(&tx, rel, self.fts)?;
        let removed = tx.execute("DELETE FROM files WHERE path = ?1", params![rel])?;
        tx.commit()?;
        Self::bump_generation_on(&conn, &self.generation)?;
        Ok(removed > 0)
    }

    /// Delete records for files that no longer exist.
    pub fn prune_missing(&self, keep: &HashSet<String>) -> Result<usize> {
        let existing = self.paths()?;
        let stale: Vec<String> = existing
            .into_iter()
            .filter(|path| !keep.contains(path))
            .collect();
        if stale.is_empty() {
            return Ok(0);
        }
        let mut conn = self.conn()?;
        let tx = conn.transaction()?;
        {
            let mut delete_file = tx.prepare("DELETE FROM files WHERE path = ?1")?;
            for path in &stale {
                delete_tags(&tx, path, self.fts)?;
                delete_file.execute(params![path])?;
            }
        }
        tx.commit()?;
        Self::bump_generation_on(&conn, &self.generation)?;
        Ok(stale.len())
    }

    /// Mark files as recently used (drives LRU eviction).
    pub fn touch(&self, paths: &[String]) -> Result<()> {
        if paths.is_empty() {
            return Ok(());
        }
        let mut conn = self.conn()?;
        let tx = conn.transaction()?;
        {
            let mut update = tx.prepare("UPDATE files SET last_used = ?1 WHERE path = ?2")?;
            let now = now_secs();
            for path in paths {
                update.execute(params![now, path])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    // --- tags ----------------------------------------------------------

    /// Every definition in the index, ordered by path then line.
    pub fn definitions(&self) -> Result<Vec<DefinitionRecord>> {
        let conn = self.conn()?;
        let mut statement = conn.prepare(
            "SELECT path, name, kind, line, end_line, signature FROM defs \
             ORDER BY path, line, name",
        )?;
        let rows = statement.query_map([], map_definition_row)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Definitions of one file (`file_outline`).
    pub fn outline(&self, rel: &str) -> Result<Vec<DefinitionRecord>> {
        let conn = self.conn()?;
        let mut statement = conn.prepare(
            "SELECT path, name, kind, line, end_line, signature FROM defs \
             WHERE path = ?1 ORDER BY line, name",
        )?;
        let rows = statement.query_map(params![rel], map_definition_row)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Definitions of `name` inside `rel` (used when rendering the map).
    pub fn definitions_for(&self, rel: &str, name: &str) -> Result<Vec<DefinitionRecord>> {
        let conn = self.conn()?;
        let mut statement = conn.prepare(
            "SELECT path, name, kind, line, end_line, signature FROM defs \
             WHERE path = ?1 AND name = ?2 ORDER BY line",
        )?;
        let rows = statement.query_map(params![rel, name], map_definition_row)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// `identifier -> files defining it` for the ranking graph.
    pub fn defines_by_ident(&self) -> Result<HashMap<String, BTreeSet<String>>> {
        let conn = self.conn()?;
        let mut statement =
            conn.prepare("SELECT name, path FROM defs GROUP BY name, path ORDER BY name, path")?;
        let mut rows = statement.query([])?;
        let mut out: HashMap<String, BTreeSet<String>> = HashMap::new();
        while let Some(row) = rows.next()? {
            let name: String = row.get(0)?;
            let path: String = row.get(1)?;
            out.entry(name).or_default().insert(path);
        }
        Ok(out)
    }

    /// `identifier -> [(file, reference count)]` for the ranking graph.
    pub fn references_by_ident(&self) -> Result<HashMap<String, Vec<(String, usize)>>> {
        let conn = self.conn()?;
        let mut statement = conn.prepare(
            "SELECT name, path, COUNT(*) FROM refs GROUP BY name, path ORDER BY name, path",
        )?;
        let mut rows = statement.query([])?;
        let mut out: HashMap<String, Vec<(String, usize)>> = HashMap::new();
        while let Some(row) = rows.next()? {
            let name: String = row.get(0)?;
            let path: String = row.get(1)?;
            let count: i64 = row.get(2)?;
            out.entry(name)
                .or_default()
                .push((path, count.max(1) as usize));
        }
        Ok(out)
    }

    /// Number of files that have at least one definition.
    pub fn paths_with_defs(&self) -> Result<BTreeSet<String>> {
        let conn = self.conn()?;
        let mut statement = conn.prepare("SELECT DISTINCT path FROM defs")?;
        let mut rows = statement.query([])?;
        let mut out = BTreeSet::new();
        while let Some(row) = rows.next()? {
            out.insert(row.get::<_, String>(0)?);
        }
        Ok(out)
    }

    /// Reference sites for `name`, optionally filtered by a path glob.
    pub fn refs_for(
        &self,
        name: &str,
        path_glob: Option<&str>,
        limit: usize,
    ) -> Result<Vec<RefRecord>> {
        let conn = self.conn()?;
        let mut statement =
            conn.prepare("SELECT path, name, line FROM refs WHERE name = ?1 ORDER BY path, line")?;
        let rows = statement.query_map(params![name], |row| {
            Ok(RefRecord {
                path: row.get(0)?,
                name: row.get(1)?,
                line: u32::try_from(row.get::<_, i64>(2)?.max(0)).unwrap_or(0),
            })
        })?;
        let matcher = compile_glob(path_glob)?;
        let mut out = Vec::new();
        for row in rows {
            let record = row?;
            if let Some(matcher) = &matcher {
                let path = Path::new(&record.path);
                if !matcher.is_match(path) {
                    continue;
                }
            }
            out.push(record);
            if out.len() >= limit {
                break;
            }
        }
        Ok(out)
    }

    /// Fuzzy symbol lookup used by the `symbol_search` tool.
    pub fn search_symbols(
        &self,
        query: &str,
        kind: Option<&str>,
        path_glob: Option<&str>,
        limit: usize,
    ) -> Result<Vec<SymbolHit>> {
        let query = query.trim();
        if query.is_empty() {
            return Ok(Vec::new());
        }
        let matcher = compile_glob(path_glob)?;

        let mut candidates: Vec<DefinitionRecord> = if self.fts && query.chars().count() >= 3 {
            self.fts_candidates(query)?
        } else {
            Vec::new()
        };
        if candidates.is_empty() {
            candidates = self.like_candidates(query)?;
        }

        let query_lower = query.to_lowercase();
        let mut hits: Vec<SymbolHit> = candidates
            .into_iter()
            .filter(|record| kind.is_none_or(|kind| kind_matches(kind, &record.kind)))
            .filter(|record| match &matcher {
                Some(matcher) => matcher.is_match(Path::new(&record.path)),
                None => true,
            })
            .filter_map(|record| {
                let score = fuzzy_score(&query_lower, &record.name.to_lowercase())?;
                Some(SymbolHit {
                    path: record.path,
                    name: record.name,
                    kind: record.kind,
                    line: record.line,
                    end_line: record.end_line,
                    signature: record.signature,
                    score,
                })
            })
            .collect();

        hits.sort_by(|left, right| {
            right
                .score
                .partial_cmp(&left.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| left.name.len().cmp(&right.name.len()))
                .then_with(|| left.path.cmp(&right.path))
                .then_with(|| left.line.cmp(&right.line))
        });
        hits.truncate(limit);
        Ok(hits)
    }

    fn fts_candidates(&self, query: &str) -> Result<Vec<DefinitionRecord>> {
        let conn = self.conn()?;
        let mut statement = conn.prepare(
            "SELECT d.path, d.name, d.kind, d.line, d.end_line, d.signature \
             FROM defs_fts f JOIN defs d ON d.id = f.rowid \
             WHERE defs_fts MATCH ?1 LIMIT 500",
        )?;
        let escaped = format!("\"{}\"", query.replace('"', "\"\""));
        let rows = statement.query_map(params![escaped], map_definition_row);
        let Ok(rows) = rows else {
            return Ok(Vec::new());
        };
        let mut out = Vec::new();
        for row in rows {
            match row {
                Ok(record) => out.push(record),
                Err(_) => return Ok(out),
            }
        }
        Ok(out)
    }

    fn like_candidates(&self, query: &str) -> Result<Vec<DefinitionRecord>> {
        let conn = self.conn()?;
        let mut statement = conn.prepare(
            "SELECT path, name, kind, line, end_line, signature FROM defs \
             WHERE name LIKE ?1 ESCAPE '\\' LIMIT 500",
        )?;
        let escaped = format!("%{}%", escape_like(query));
        let rows = statement.query_map(params![escaped], map_definition_row)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    // --- lifecycle -----------------------------------------------------

    /// Counters shown by `neo index status`.
    pub fn counts(&self) -> Result<IndexCounts> {
        let conn = self.conn()?;
        let files: i64 = conn.query_row("SELECT COUNT(*) FROM files", [], |row| row.get(0))?;
        let parsed: i64 = conn.query_row(
            "SELECT COUNT(*) FROM files WHERE status = 'ok'",
            [],
            |row| row.get(0),
        )?;
        let errors: i64 = conn.query_row(
            "SELECT COUNT(*) FROM files WHERE status = 'error'",
            [],
            |row| row.get(0),
        )?;
        let skipped: i64 = conn.query_row(
            "SELECT COUNT(*) FROM files WHERE status IN ('skipped', 'unsupported')",
            [],
            |row| row.get(0),
        )?;
        let definitions: i64 = conn.query_row("SELECT COUNT(*) FROM defs", [], |row| row.get(0))?;
        let references: i64 = conn.query_row("SELECT COUNT(*) FROM refs", [], |row| row.get(0))?;
        Ok(IndexCounts {
            files: files.max(0) as usize,
            parsed: parsed.max(0) as usize,
            errors: errors.max(0) as usize,
            skipped: skipped.max(0) as usize,
            definitions: definitions.max(0) as usize,
            references: references.max(0) as usize,
            generation: self.generation(),
        })
    }

    /// Approximate on-disk size of the database in bytes.
    pub fn size_bytes(&self) -> Result<u64> {
        if self.in_memory {
            return Ok(0);
        }
        let conn = self.conn()?;
        let page_count: i64 = conn.query_row("PRAGMA page_count", [], |row| row.get(0))?;
        let page_size: i64 = conn.query_row("PRAGMA page_size", [], |row| row.get(0))?;
        Ok((page_count.max(0) * page_size.max(0)) as u64)
    }

    /// Evict least-recently-used files until the database fits `max_bytes`.
    pub fn enforce_size_cap(&self, max_bytes: u64) -> Result<usize> {
        let mut evicted = 0;
        while self.size_bytes()? > max_bytes && evicted < 200_000 {
            let victims: Vec<String> = {
                let conn = self.conn()?;
                let mut statement = conn
                    .prepare("SELECT path FROM files ORDER BY last_used ASC, path ASC LIMIT 100")?;
                let rows = statement.query_map([], |row| row.get::<_, String>(0))?;
                let mut out = Vec::new();
                for row in rows {
                    out.push(row?);
                }
                out
            };
            if victims.is_empty() {
                break;
            }
            {
                let mut conn = self.conn()?;
                let tx = conn.transaction()?;
                for victim in &victims {
                    delete_tags(&tx, victim, self.fts)?;
                    tx.execute("DELETE FROM files WHERE path = ?1", params![victim])?;
                }
                tx.commit()?;
            }
            evicted += victims.len();
        }
        if evicted > 0 {
            let conn = self.conn()?;
            let _ = conn.execute_batch("VACUUM");
            Self::bump_generation_on(&conn, &self.generation)?;
        }
        Ok(evicted)
    }

    /// Delete every row (the schema stays).
    pub fn clear(&self) -> Result<()> {
        let conn = self.conn()?;
        conn.execute_batch(
            "DELETE FROM refs; DELETE FROM defs; DELETE FROM files; DELETE FROM defs_fts;",
        )?;
        let _ = conn.execute_batch("VACUUM");
        Self::bump_generation_on(&conn, &self.generation)?;
        Ok(())
    }

    /// Read a `meta` value.
    pub fn meta(&self, key: &str) -> Result<Option<String>> {
        let conn = self.conn()?;
        let value = conn
            .query_row(
                "SELECT value FROM meta WHERE key = ?1",
                params![key],
                |row| row.get::<_, String>(0),
            )
            .optional()?;
        Ok(value)
    }

    /// Write a `meta` value.
    pub fn set_meta(&self, key: &str, value: &str) -> Result<()> {
        let conn = self.conn()?;
        conn.execute(
            "INSERT INTO meta (key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![key, value],
        )?;
        Ok(())
    }
}

fn initialise(conn: &Connection) -> Result<bool> {
    conn.busy_timeout(std::time::Duration::from_secs(5))?;
    let _ = conn.pragma_update(None, "journal_mode", "WAL");
    let _ = conn.pragma_update(None, "synchronous", "NORMAL");
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS meta (
             key TEXT PRIMARY KEY,
             value TEXT NOT NULL
         );
         CREATE TABLE IF NOT EXISTS files (
             path TEXT PRIMARY KEY,
             mtime_ns INTEGER NOT NULL,
             size INTEGER NOT NULL,
             hash BLOB,
             lang TEXT,
             parsed_at INTEGER NOT NULL,
             last_used INTEGER NOT NULL,
             status TEXT NOT NULL,
             defs INTEGER NOT NULL DEFAULT 0,
             refs INTEGER NOT NULL DEFAULT 0
         );
         CREATE TABLE IF NOT EXISTS defs (
             id INTEGER PRIMARY KEY,
             path TEXT NOT NULL,
             name TEXT NOT NULL,
             kind TEXT NOT NULL,
             line INTEGER NOT NULL,
             end_line INTEGER NOT NULL,
             signature TEXT NOT NULL
         );
         CREATE TABLE IF NOT EXISTS refs (
             id INTEGER PRIMARY KEY,
             path TEXT NOT NULL,
             name TEXT NOT NULL,
             line INTEGER NOT NULL
         );
         CREATE INDEX IF NOT EXISTS defs_name ON defs(name);
         CREATE INDEX IF NOT EXISTS defs_path ON defs(path);
         CREATE INDEX IF NOT EXISTS refs_name ON refs(name);
         CREATE INDEX IF NOT EXISTS refs_path ON refs(path);",
    )?;

    // FTS5 is optional: some SQLite builds omit it. Degrade to LIKE search.
    let fts = conn
        .execute_batch(
            "CREATE VIRTUAL TABLE IF NOT EXISTS defs_fts USING fts5(
                 name, path UNINDEXED, tokenize = 'trigram'
             );",
        )
        .is_ok();

    // Invalidate the cache when the schema or the grammar set changes.
    let stored_version: Option<String> = conn
        .query_row(
            "SELECT value FROM meta WHERE key = 'format_version'",
            [],
            |row| row.get(0),
        )
        .optional()?;
    let stored_grammars: Option<String> = conn
        .query_row(
            "SELECT value FROM meta WHERE key = 'grammar_set_hash'",
            [],
            |row| row.get(0),
        )
        .optional()?;
    let current_version = INDEX_FORMAT_VERSION.to_string();
    let current_grammars = crate::languages::grammar_set_hash();

    let invalidate = stored_version.as_deref() != Some(current_version.as_str())
        || stored_grammars.as_deref() != Some(current_grammars.as_str());
    if invalidate {
        conn.execute_batch("DELETE FROM refs; DELETE FROM defs; DELETE FROM files;")?;
        if fts {
            conn.execute_batch("DELETE FROM defs_fts;")?;
        }
        set_meta_raw(conn, "format_version", &current_version)?;
        set_meta_raw(conn, "grammar_set_hash", &current_grammars)?;
    }
    if conn
        .query_row(
            "SELECT value FROM meta WHERE key = 'created_at'",
            [],
            |row| row.get::<_, String>(0),
        )
        .optional()?
        .is_none()
    {
        set_meta_raw(conn, "created_at", &now_secs().to_string())?;
    }
    Ok(fts)
}

fn set_meta_raw(conn: &Connection, key: &str, value: &str) -> Result<()> {
    conn.execute(
        "INSERT INTO meta (key, value) VALUES (?1, ?2)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        params![key, value],
    )?;
    Ok(())
}

/// Write `.neollmagent/index/.gitignore` containing `*` (SYM-08).
fn write_gitignore(dir: &Path) -> Result<()> {
    let path = dir.join(".gitignore");
    let expected = "*\n";
    match std::fs::read_to_string(&path) {
        Ok(existing) if existing == expected => Ok(()),
        _ => {
            std::fs::write(&path, expected)?;
            Ok(())
        }
    }
}

/// Remove `tags.v<N>.db` files written by older format versions.
fn prune_old_databases(dir: &Path) -> Result<()> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Ok(());
    };
    let expected = format!("tags.v{INDEX_FORMAT_VERSION}.db");
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        let is_tags_db = name.starts_with("tags.v") && name.ends_with(".db");
        if is_tags_db && name != expected {
            let _ = std::fs::remove_file(entry.path());
        }
    }
    Ok(())
}

fn delete_tags(tx: &rusqlite::Transaction<'_>, rel: &str, fts: bool) -> Result<()> {
    if fts {
        tx.execute(
            "DELETE FROM defs_fts WHERE rowid IN (SELECT id FROM defs WHERE path = ?1)",
            params![rel],
        )?;
    }
    tx.execute("DELETE FROM defs WHERE path = ?1", params![rel])?;
    tx.execute("DELETE FROM refs WHERE path = ?1", params![rel])?;
    Ok(())
}

/// FNV-1a over the stored tag set: path, kind, name and line of every tag.
fn tags_fingerprint(rel: &str, tags: &[RawTag]) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET;
    let mut eat = |bytes: &[u8]| {
        for byte in bytes {
            hash ^= *byte as u64;
            hash = hash.wrapping_mul(PRIME);
        }
    };
    eat(rel.as_bytes());
    for tag in tags {
        eat(tag.kind.as_bytes());
        eat(tag.name.as_bytes());
        eat(&tag.line.to_le_bytes());
        eat(&tag.end_line.to_le_bytes());
        eat(&[u8::from(tag.is_reference)]);
    }
    hash
}

fn map_file_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<FileRecord> {
    let mtime_ns: i64 = row.get(1)?;
    let size: i64 = row.get(2)?;
    let status: String = row.get(6)?;
    let defs: i64 = row.get(7)?;
    let refs: i64 = row.get(8)?;
    Ok(FileRecord {
        path: row.get(0)?,
        mtime_ns: mtime_ns.max(0) as u64,
        size: size.max(0) as u64,
        lang: row.get(3)?,
        parsed_at: row.get(4)?,
        last_used: row.get(5)?,
        status: FileStatus::parse(&status),
        defs: defs.max(0) as u32,
        refs: refs.max(0) as u32,
    })
}

fn map_definition_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<DefinitionRecord> {
    Ok(DefinitionRecord {
        path: row.get(0)?,
        name: row.get(1)?,
        kind: row.get(2)?,
        line: u32::try_from(row.get::<_, i64>(3)?.max(0)).unwrap_or(0),
        end_line: u32::try_from(row.get::<_, i64>(4)?.max(0)).unwrap_or(0),
        signature: row.get(5)?,
    })
}

/// Kind names differ per language: Rust structs are tagged `class` and traits
/// `interface`, so `--kind struct` would otherwise match nothing.
fn kind_matches(requested: &str, actual: &str) -> bool {
    let requested = requested.trim().to_ascii_lowercase();
    if requested == actual {
        return true;
    }
    let aliases: &[&str] = match requested.as_str() {
        "struct" | "enum" | "union" | "type" | "typedef" | "record" => &["class"],
        "trait" | "protocol" => &["interface", "class"],
        "fn" | "func" => &["function"],
        "mod" => &["module"],
        _ => &[],
    };
    aliases.contains(&actual)
}

#[cfg(test)]
mod kind_alias_tests {
    use super::kind_matches;

    #[test]
    fn aliases_match_language_specific_kind_names() {
        assert!(kind_matches("struct", "class"));
        assert!(kind_matches("trait", "interface"));
        assert!(kind_matches("fn", "function"));
        assert!(kind_matches("Method", "method"));
        assert!(!kind_matches("struct", "function"));
        assert!(!kind_matches("unknown-kind", "class"));
    }
}

fn compile_glob(pattern: Option<&str>) -> Result<Option<globset::GlobMatcher>> {
    let Some(pattern) = pattern else {
        return Ok(None);
    };
    let glob = globset::Glob::new(pattern)
        .map_err(|err| RepoMapError::other(format!("invalid path glob {pattern:?}: {err}")))?;
    Ok(Some(glob.compile_matcher()))
}

fn escape_like(query: &str) -> String {
    query
        .replace('\\', "\\\\")
        .replace('%', "\\%")
        .replace('_', "\\_")
}

/// Score a fuzzy match: exact > prefix > substring > subsequence.
fn fuzzy_score(query: &str, candidate: &str) -> Option<f32> {
    if query.is_empty() {
        return Some(0.0);
    }
    if candidate == query {
        return Some(100.0);
    }
    if candidate.starts_with(query) {
        let penalty = candidate.chars().count() as f32 - query.chars().count() as f32;
        return Some(90.0 - penalty.min(40.0));
    }
    if let Some(index) = candidate.find(query) {
        let penalty = index as f32 * 0.5;
        return Some(70.0 - penalty.min(30.0));
    }
    // Subsequence match (`parse_cfg` matches `parse_config`).
    let mut query_chars = query.chars().peekable();
    let mut matched = 0usize;
    for ch in candidate.chars() {
        if let Some(next) = query_chars.peek() {
            if *next == ch {
                query_chars.next();
                matched += 1;
            }
        } else {
            break;
        }
    }
    if query_chars.peek().is_none() && matched > 0 {
        let ratio = matched as f32 / candidate.chars().count().max(1) as f32;
        return Some(40.0 + ratio * 20.0);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tagger::RawTag;

    fn def(name: &str, kind: &str, line: u32) -> RawTag {
        RawTag {
            name: name.to_string(),
            kind: kind.to_string(),
            line,
            end_line: line + 3,
            signature: format!("pub fn {name}()"),
            is_reference: false,
        }
    }

    fn reference(name: &str, line: u32) -> RawTag {
        RawTag {
            name: name.to_string(),
            kind: "ref".to_string(),
            line,
            end_line: line,
            signature: String::new(),
            is_reference: true,
        }
    }

    fn index() -> SymbolIndex {
        SymbolIndex::open_in_memory(&std::env::temp_dir().join("neo-test")).unwrap()
    }

    #[test]
    fn stores_and_reads_files() {
        let index = index();
        let tags = vec![def("render", "function", 10), reference("widget", 12)];
        index
            .upsert_file("src/lib.rs", 1, 20, Some("rust"), FileStatus::Ok, &tags)
            .unwrap();

        let record = index.file("src/lib.rs").unwrap().unwrap();
        assert_eq!(record.status, FileStatus::Ok);
        assert_eq!(record.defs, 1);
        assert_eq!(record.refs, 1);
        assert_eq!(index.paths().unwrap(), vec!["src/lib.rs".to_string()]);

        let counts = index.counts().unwrap();
        assert_eq!(counts.files, 1);
        assert_eq!(counts.definitions, 1);
        assert_eq!(counts.references, 1);

        let outline = index.outline("src/lib.rs").unwrap();
        assert_eq!(outline.len(), 1);
        assert_eq!(outline[0].name, "render");
        assert_eq!(outline[0].end_line, 13);
    }

    #[test]
    fn replaces_tags_on_reparse() {
        let index = index();
        index
            .upsert_file(
                "a.rs",
                1,
                1,
                Some("rust"),
                FileStatus::Ok,
                &[def("old", "function", 1)],
            )
            .unwrap();
        index
            .upsert_file(
                "a.rs",
                2,
                2,
                Some("rust"),
                FileStatus::Ok,
                &[def("new", "function", 5)],
            )
            .unwrap();

        let definitions = index.definitions().unwrap();
        assert_eq!(definitions.len(), 1);
        assert_eq!(definitions[0].name, "new");
        assert!(
            index
                .search_symbols("old", None, None, 10)
                .unwrap()
                .is_empty()
        );
    }

    /// The `hash` column records what was parsed, so a tag-set change is visible
    /// even when the caller re-parses at the same `(mtime, size)`.
    #[test]
    fn tracks_a_fingerprint_of_the_stored_tags() {
        let index = index();
        assert_eq!(index.file_fingerprint("a.rs").unwrap(), None);
        index
            .upsert_file(
                "a.rs",
                1,
                1,
                Some("rust"),
                FileStatus::Ok,
                &[def("alpha", "function", 1)],
            )
            .unwrap();
        let first = index.file_fingerprint("a.rs").unwrap();
        assert!(first.is_some());

        // Same metadata, same tags: the fingerprint is stable.
        index
            .upsert_file(
                "a.rs",
                1,
                1,
                Some("rust"),
                FileStatus::Ok,
                &[def("alpha", "function", 1)],
            )
            .unwrap();
        assert_eq!(index.file_fingerprint("a.rs").unwrap(), first);

        // Different tags at the same (mtime, size) change the fingerprint.
        index
            .upsert_file(
                "a.rs",
                1,
                1,
                Some("rust"),
                FileStatus::Ok,
                &[def("beta", "function", 1)],
            )
            .unwrap();
        assert_ne!(index.file_fingerprint("a.rs").unwrap(), first);
    }

    #[test]
    fn detects_stale_files() {
        let index = index();
        index
            .mark_file("a.rs", 1, 10, Some("rust"), FileStatus::Ok)
            .unwrap();
        assert!(!index.needs_parse("a.rs", 1, 10, Some("rust")).unwrap());
        assert!(index.needs_parse("a.rs", 2, 10, Some("rust")).unwrap());
        assert!(index.needs_parse("a.rs", 1, 11, Some("rust")).unwrap());
        assert!(
            index
                .needs_parse("missing.rs", 1, 10, Some("rust"))
                .unwrap()
        );
    }

    #[test]
    fn prunes_deleted_files() {
        let index = index();
        index
            .mark_file("a.rs", 1, 1, Some("rust"), FileStatus::Ok)
            .unwrap();
        index
            .mark_file("b.rs", 1, 1, Some("rust"), FileStatus::Ok)
            .unwrap();
        let keep: HashSet<String> = ["a.rs".to_string()].into_iter().collect();
        assert_eq!(index.prune_missing(&keep).unwrap(), 1);
        assert_eq!(index.paths().unwrap(), vec!["a.rs".to_string()]);
    }

    #[test]
    fn searches_symbols_by_prefix_and_substring() {
        let index = index();
        let tags = vec![
            def("parse_config", "function", 1),
            def("render_map", "function", 9),
            def("Widget", "class", 20),
        ];
        index
            .upsert_file("src/a.rs", 1, 1, Some("rust"), FileStatus::Ok, &tags)
            .unwrap();

        let hits = index.search_symbols("parse", None, None, 10).unwrap();
        assert_eq!(hits[0].name, "parse_config");
        assert!(hits[0].score >= 70.0);

        let hits = index.search_symbols("map", None, None, 10).unwrap();
        assert!(hits.iter().any(|hit| hit.name == "render_map"));

        let hits = index
            .search_symbols("widg", Some("class"), None, 10)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].kind, "class");

        assert!(
            index
                .search_symbols("zzz", None, None, 10)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn builds_ranking_maps() {
        let index = index();
        index
            .upsert_file(
                "src/a.rs",
                1,
                1,
                Some("rust"),
                FileStatus::Ok,
                &[def("parse_config", "function", 1), reference("helper", 2)],
            )
            .unwrap();
        index
            .upsert_file(
                "src/b.rs",
                1,
                1,
                Some("rust"),
                FileStatus::Ok,
                &[def("helper", "function", 1), reference("helper", 4)],
            )
            .unwrap();

        let defines = index.defines_by_ident().unwrap();
        assert_eq!(defines["helper"].len(), 1);
        let references = index.references_by_ident().unwrap();
        assert_eq!(
            references["helper"],
            vec![("src/a.rs".to_string(), 1), ("src/b.rs".to_string(), 1)]
        );
        assert_eq!(index.paths_with_defs().unwrap().len(), 2);
    }

    #[test]
    fn meta_roundtrips_and_generation_advances() {
        let index = index();
        let before = index.generation();
        index
            .mark_file("a.rs", 1, 1, Some("rust"), FileStatus::Ok)
            .unwrap();
        assert!(index.generation() > before);
        index.set_meta("hello", "world").unwrap();
        assert_eq!(index.meta("hello").unwrap().as_deref(), Some("world"));
    }
}
