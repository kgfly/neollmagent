//! The persisted semantic (embedding) index.
//!
//! Layout under `<project-root>/.neollmagent/index/`:
//!
//! ```text
//! semantic.v1.db     # chunks, file metadata, embedding cache (SQLite, WAL)
//! semantic.lance/    # vectors (LanceDB)
//! ```
//!
//! Vectors are read and written through [`crate::vectors::VectorStore`], which
//! [`crate::lance::LanceVectors`] implements.
//!
//! Chunks are produced by [`crate::chunk`], embedded by an
//! [`EmbeddingProvider`](crate::embed::EmbeddingProvider), and stored with the
//! embedder id so that switching providers invalidates the cache instead of
//! silently mixing vector spaces.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rayon::prelude::*;
use rusqlite::{Connection, params};

use neo_repomap::walker::{self, WalkOptions};

use crate::chunk::{Chunk, ChunkConfig, chunk_source};
use crate::embed::EmbeddingProvider;
use crate::{Result, SemanticError};

/// Name of the semantic database file.
pub const DB_NAME: &str = "semantic.v1.db";
/// Emit progress callbacks at most this often.
const PROGRESS_INTERVAL: Duration = Duration::from_millis(250);

/// Semantic-index settings (`[semantic]` in the config file).
#[derive(Clone, Debug)]
pub struct SemanticConfig {
    /// Master switch; `false` disables the semantic cache entirely.
    pub enabled: bool,
    /// Maximum characters per chunk.
    pub max_chunk_chars: usize,
    /// Chunks smaller than this are merged into the previous one.
    pub min_chunk_chars: usize,
    /// Line overlap used by the fallback splitter.
    pub overlap_lines: usize,
    /// Soft cap on the database size, in megabytes.
    pub max_cache_mb: u64,
    /// Files embedded per write transaction.
    pub batch_size: usize,
    /// Also index files whose language has no tree-sitter grammar.
    pub include_unknown_languages: bool,
}

impl Default for SemanticConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_chunk_chars: crate::chunk::DEFAULT_MAX_CHARS,
            min_chunk_chars: crate::chunk::DEFAULT_MIN_CHARS,
            overlap_lines: crate::chunk::DEFAULT_OVERLAP_LINES,
            max_cache_mb: 512,
            batch_size: 64,
            include_unknown_languages: true,
        }
    }
}

impl SemanticConfig {
    pub fn chunk_config(&self) -> ChunkConfig {
        ChunkConfig {
            max_chars: self.max_chunk_chars,
            min_chars: self.min_chunk_chars,
            overlap_lines: self.overlap_lines,
        }
    }
}

/// A retrieval hit.
#[derive(Clone, Debug, PartialEq)]
pub struct ScoredChunk {
    pub path: String,
    pub start_line: u32,
    pub end_line: u32,
    pub kind: String,
    pub signature: String,
    pub text: String,
    pub score: f32,
}

/// Result of a semantic scan.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SemanticScan {
    pub inspected: usize,
    pub indexed: usize,
    pub unchanged: usize,
    pub skipped: usize,
    pub removed: usize,
    pub chunks: usize,
    pub errors: usize,
    pub duration: Duration,
}

/// Counters for `neo index status`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SemanticCounts {
    pub files: usize,
    pub chunks: usize,
    pub embedder: String,
    pub dim: usize,
}

/// Errors, warnings and timing reported during a scan.
#[derive(Clone, Debug, Default)]
pub struct ScanProgress {
    pub done: usize,
    pub total: usize,
}

/// The semantic index.
pub struct SemanticIndex {
    root: PathBuf,
    db_path: PathBuf,
    conn: Arc<Mutex<Connection>>,
    vectors: Box<dyn crate::vectors::VectorStore>,
    embedder: Arc<dyn EmbeddingProvider>,
    config: SemanticConfig,
}

impl std::fmt::Debug for SemanticIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SemanticIndex")
            .field("db_path", &self.db_path)
            .field("vectors", &self.vectors.name())
            .field("embedder", &self.embedder.id())
            .finish()
    }
}

/// Vectors in chunk order plus the fresh `(content key, vector)` pairs that were
/// computed and still have to be written to the embedding cache.
type EmbeddedChunks = (Vec<Vec<f32>>, Vec<(String, Vec<f32>)>);

impl SemanticIndex {
    /// Open (creating if needed) the semantic index for `root`.
    pub fn open(
        root: impl AsRef<Path>,
        embedder: Arc<dyn EmbeddingProvider>,
        config: SemanticConfig,
    ) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        let dir = root
            .join(neo_repomap::PROJECT_STATE_DIR)
            .join(neo_repomap::INDEX_DIR);
        std::fs::create_dir_all(&dir)?;
        let db_path = dir.join(DB_NAME);
        let conn = Connection::open(&db_path)?;
        let index = Self::from_connection(root, db_path, &dir, conn, embedder, config)?;
        Ok(index)
    }

    fn from_connection(
        root: PathBuf,
        db_path: PathBuf,
        index_dir: &Path,
        conn: Connection,
        embedder: Arc<dyn EmbeddingProvider>,
        config: SemanticConfig,
    ) -> Result<Self> {
        initialise(&conn)?;
        conn.busy_timeout(Duration::from_secs(5))?;
        let conn = Arc::new(Mutex::new(conn));
        let vectors = Box::new(crate::lance::LanceVectors::open(index_dir, embedder.dim())?);
        let index = Self {
            root,
            db_path,
            conn,
            vectors,
            embedder,
            config,
        };
        index.ensure_consistency()?;
        Ok(index)
    }

    /// Start clean when the embedder or its dimension changed since the
    /// database was last written: both the stored text and the vectors belong
    /// to the old embedder, so they are dropped and rebuilt.
    fn ensure_consistency(&self) -> Result<()> {
        let embedder = format!("{}|{}", self.embedder.id(), self.embedder.dim());
        let stale = {
            let conn = self.conn.lock().unwrap();
            let stored: Option<String> = conn
                .query_row("SELECT value FROM meta WHERE key = 'embedder'", [], |row| {
                    row.get(0)
                })
                .ok();
            if stored.as_deref() == Some(embedder.as_str()) {
                false
            } else {
                conn.execute_batch(
                    "DELETE FROM chunks; DELETE FROM files; DELETE FROM embedding_cache;",
                )?;
                conn.execute(
                    "INSERT INTO meta (key, value) VALUES ('embedder', ?1)
                     ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    params![embedder],
                )?;
                true
            }
        };
        if stale {
            self.vectors.clear()?;
        }
        Ok(())
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    pub fn config(&self) -> &SemanticConfig {
        &self.config
    }

    pub fn embedder(&self) -> &Arc<dyn EmbeddingProvider> {
        &self.embedder
    }

    /// Index (or re-index) a single file from `source`.
    pub fn index_source(&self, rel: &str, source: &str) -> Result<usize> {
        let chunks = chunk_source(rel, source, &self.config.chunk_config());
        self.write_chunks(rel, &chunks)
    }

    /// Embeddings for `chunks`, reusing everything already in the cache.
    ///
    /// A SQLite `embedding_cache` table of computed vectors next to the LanceDB
    /// tables means that re-indexing a file never re-embeds unchanged text. The
    /// key is the *content* of the embedded text rather than a path, so the
    /// cache also survives renames and `neo index rebuild`.
    fn vectors_for(&self, chunks: &[Chunk]) -> Result<EmbeddedChunks> {
        let keys: Vec<String> = chunks
            .iter()
            .map(|chunk| crate::embed::content_key(&chunk.embed_text))
            .collect();
        let mut vectors: Vec<Option<Vec<f32>>> = self.cached_vectors(&keys)?;
        let mut missing: Vec<usize> = Vec::new();
        for (index, slot) in vectors.iter().enumerate() {
            if slot.is_none() {
                missing.push(index);
            }
        }
        let mut fresh: Vec<(String, Vec<f32>)> = Vec::with_capacity(missing.len());
        if !missing.is_empty() {
            let texts: Vec<String> = missing
                .iter()
                .map(|index| chunks[*index].embed_text.clone())
                .collect();
            let computed = self.embedder.embed(&texts)?;
            if computed.len() != missing.len() {
                return Err(SemanticError::Config(format!(
                    "embedder {} returned {} vectors for {} chunks",
                    self.embedder.id(),
                    computed.len(),
                    missing.len()
                )));
            }
            for (index, vector) in missing.into_iter().zip(computed) {
                fresh.push((keys[index].clone(), vector.clone()));
                vectors[index] = Some(vector);
            }
        }
        let vectors = vectors
            .into_iter()
            .map(|slot| slot.unwrap_or_default())
            .collect();
        Ok((vectors, fresh))
    }

    /// Cached vectors for `keys`, in the same order.
    fn cached_vectors(&self, keys: &[String]) -> Result<Vec<Option<Vec<f32>>>> {
        let conn = self.conn.lock().unwrap();
        let mut statement = conn.prepare(
            "SELECT vec FROM embedding_cache WHERE key = ?1 AND embedder = ?2 AND dim = ?3",
        )?;
        let mut out = Vec::with_capacity(keys.len());
        for key in keys {
            let blob: Option<Vec<u8>> = statement
                .query_row(
                    params![key, self.embedder.id(), self.embedder.dim() as i64],
                    |row| row.get(0),
                )
                .ok();
            out.push(blob.map(|blob| crate::vectors::decode(&blob)));
        }
        Ok(out)
    }

    /// How many embeddings the cache holds.
    pub fn cached_embeddings(&self) -> Result<usize> {
        let conn = self.conn.lock().unwrap();
        let count: i64 =
            conn.query_row("SELECT COUNT(*) FROM embedding_cache", [], |row| row.get(0))?;
        Ok(count as usize)
    }

    fn write_chunks(&self, rel: &str, chunks: &[Chunk]) -> Result<usize> {
        let (vectors, fresh) = self.vectors_for(chunks)?;
        let (old_ids, entries) = {
            let conn = self.conn.lock().unwrap();
            let tx = conn.unchecked_transaction()?;
            let old_ids = {
                let mut statement = tx.prepare("SELECT id FROM chunks WHERE path = ?1")?;
                let rows = statement.query_map(params![rel], |row| row.get::<_, i64>(0))?;
                rows.collect::<rusqlite::Result<Vec<_>>>()?
            };
            tx.execute("DELETE FROM chunks WHERE path = ?1", params![rel])?;
            let mut entries: Vec<(i64, Vec<f32>)> = Vec::with_capacity(chunks.len());
            {
                let mut insert_chunk = tx.prepare(
                    "INSERT INTO chunks (path, start_line, end_line, kind, signature, text, embed_text)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                )?;
                for (chunk, vector) in chunks.iter().zip(vectors) {
                    insert_chunk.execute(params![
                        rel,
                        chunk.start_line,
                        chunk.end_line,
                        chunk.kind,
                        chunk.signature,
                        chunk.text,
                        chunk.embed_text
                    ])?;
                    entries.push((tx.last_insert_rowid(), vector));
                }
            }
            {
                let mut insert_cached = tx.prepare(
                    "INSERT OR REPLACE INTO embedding_cache (key, embedder, dim, vec)
                     VALUES (?1, ?2, ?3, ?4)",
                )?;
                for (key, vector) in &fresh {
                    insert_cached.execute(params![
                        key,
                        self.embedder.id(),
                        self.embedder.dim() as i64,
                        crate::vectors::encode(vector)
                    ])?;
                }
            }
            tx.commit()?;
            (old_ids, entries)
        };
        // Chunk ids are rowids that SQLite reuses, so the stale vectors must go
        // before the replacements are inserted, never after.
        self.vectors.remove(&old_ids)?;
        self.vectors.put(&entries)?;
        Ok(chunks.len())
    }

    /// Read `rel` from disk and index it; returns `false` when nothing changed.
    pub fn index_path(&self, rel: &str) -> Result<bool> {
        let abs = self.root.join(rel);
        let Ok(metadata) = std::fs::metadata(&abs) else {
            self.remove_file(rel)?;
            return Ok(false);
        };
        let mtime_ns = walker::mtime_ns(&metadata);
        let size = metadata.len();
        if !self.needs_update(rel, mtime_ns, size)? {
            return Ok(false);
        }
        let source = match walker::read_text(&abs) {
            Ok(source) => source,
            Err(_) => {
                self.remove_file(rel)?;
                return Ok(false);
            }
        };
        if walker::looks_binary(source.as_bytes()) || walker::looks_minified(&source) {
            self.remove_file(rel)?;
            return Ok(false);
        }
        let chunks = self.index_source(rel, &source)?;
        self.mark_file(rel, mtime_ns, size, chunks)?;
        Ok(true)
    }

    fn mark_file(&self, rel: &str, mtime_ns: u64, size: u64, chunks: usize) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO files (path, mtime_ns, size, embedder, chunks, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(path) DO UPDATE SET
                 mtime_ns = excluded.mtime_ns,
                 size = excluded.size,
                 embedder = excluded.embedder,
                 chunks = excluded.chunks,
                 updated_at = excluded.updated_at",
            params![
                rel,
                mtime_ns as i64,
                size as i64,
                self.embedder.id(),
                chunks as i64,
                walker::now_secs()
            ],
        )?;
        Ok(())
    }

    /// Whether `rel` needs (re-)embedding.
    pub fn needs_update(&self, rel: &str, mtime_ns: u64, size: u64) -> Result<bool> {
        let conn = self.conn.lock().unwrap();
        let row: Option<(i64, i64, String)> = conn
            .query_row(
                "SELECT mtime_ns, size, embedder FROM files WHERE path = ?1",
                params![rel],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .ok();
        Ok(match row {
            Some((stored_mtime, stored_size, embedder)) => {
                stored_mtime != mtime_ns as i64
                    || stored_size != size as i64
                    || embedder != self.embedder.id()
            }
            None => true,
        })
    }

    /// Walk the project and index everything stale.
    pub fn index_project(&self) -> Result<SemanticScan> {
        self.index_project_with(|_| {})
    }

    /// Walk the project and index everything stale, reporting progress.
    pub fn index_project_with<F: Fn(ScanProgress)>(&self, progress: F) -> Result<SemanticScan> {
        let walk = walker::walk_project(
            &self.root,
            &WalkOptions {
                extra_ignores: Vec::new(),
                ..WalkOptions::default()
            },
        )?;
        self.index_walk(&walk, progress)
    }

    /// Index everything stale from an **already completed** walk.
    ///
    /// Sharing the walk with the symbol cache means one `stat` pass and one set
    /// of ignore decisions for both caches (see `neo index rebuild`).
    pub fn index_walk<F: Fn(ScanProgress)>(
        &self,
        walk: &walker::WalkResult,
        progress: F,
    ) -> Result<SemanticScan> {
        let started = Instant::now();
        let mut scan = SemanticScan {
            inspected: walk.entries.len(),
            ..SemanticScan::default()
        };

        let mut stale: Vec<walker::WalkEntry> = Vec::new();
        // Files that must survive pruning: everything still on disk, stale or not.
        let mut keep: HashSet<String> = HashSet::with_capacity(scan.inspected);
        for entry in &walk.entries {
            let known_language = entry.language.is_some();
            if !known_language && !self.config.include_unknown_languages {
                scan.skipped += 1;
                continue;
            }
            keep.insert(entry.rel.clone());
            if self.needs_update(&entry.rel, entry.mtime_ns, entry.size)? {
                stale.push(entry.clone());
            } else {
                scan.unchanged += 1;
            }
        }

        let total = stale.len();
        let mut done = 0usize;
        let mut last_report = Instant::now();
        for batch in stale.chunks(self.config.batch_size.max(1)) {
            let results: Vec<(walker::WalkEntry, Option<Vec<Chunk>>)> = batch
                .par_iter()
                .map(|entry| {
                    let chunks = std::fs::read(&entry.path).ok().and_then(|bytes| {
                        if walker::looks_binary(&bytes) {
                            return None;
                        }
                        let source = String::from_utf8(bytes).ok()?;
                        if walker::looks_minified(&source) {
                            return None;
                        }
                        Some(chunk_source(
                            &entry.rel,
                            &source,
                            &self.config.chunk_config(),
                        ))
                    });
                    (entry.clone(), chunks)
                })
                .collect();

            for (entry, chunks) in results {
                match chunks {
                    Some(chunks) => {
                        scan.chunks += self.write_chunks(&entry.rel, &chunks)?;
                        self.mark_file(&entry.rel, entry.mtime_ns, entry.size, chunks.len())?;
                        scan.indexed += 1;
                    }
                    None => {
                        self.remove_file(&entry.rel)?;
                        scan.skipped += 1;
                    }
                }
            }
            done += batch.len();
            if last_report.elapsed() >= PROGRESS_INTERVAL {
                progress(ScanProgress { done, total });
                last_report = Instant::now();
            }
        }
        progress(ScanProgress { done: total, total });

        scan.removed = self.prune_missing(&keep)?;
        let cap = self.config.max_cache_mb.saturating_mul(1024 * 1024);
        if cap > 0 {
            self.enforce_size_cap(cap)?;
        }
        scan.duration = started.elapsed();
        Ok(scan)
    }

    /// Drop every chunk of `rel`, plus its vectors.
    ///
    /// `vectors.chunk_id` mirrors `chunks.id`, and `chunks.id` is a rowid that
    /// SQLite reuses once the row is gone; leaving the vector behind makes the
    /// next insert for the same id fail with a UNIQUE violation.
    pub fn remove_file(&self, rel: &str) -> Result<bool> {
        let (removed, ids) = {
            let conn = self.conn.lock().unwrap();
            let tx = conn.unchecked_transaction()?;
            let ids = {
                let mut statement = tx.prepare("SELECT id FROM chunks WHERE path = ?1")?;
                let rows = statement.query_map(params![rel], |row| row.get::<_, i64>(0))?;
                rows.collect::<rusqlite::Result<Vec<_>>>()?
            };
            let removed = tx.execute("DELETE FROM chunks WHERE path = ?1", params![rel])?;
            tx.execute("DELETE FROM files WHERE path = ?1", params![rel])?;
            tx.commit()?;
            (removed, ids)
        };
        self.vectors.remove(&ids)?;
        Ok(removed > 0)
    }

    /// Drop files that no longer exist.
    pub fn prune_missing(&self, keep: &HashSet<String>) -> Result<usize> {
        let paths: Vec<String> = {
            let conn = self.conn.lock().unwrap();
            let mut statement = conn.prepare("SELECT path FROM files")?;
            let rows = statement.query_map([], |row| row.get::<_, String>(0))?;
            rows.collect::<rusqlite::Result<Vec<_>>>()?
        };
        let mut removed = 0;
        for path in paths {
            if !keep.contains(&path) && self.remove_file(&path)? {
                removed += 1;
            }
        }
        Ok(removed)
    }

    /// Top-`limit` chunks closest to `query`, best first.
    pub fn search(&self, query: &str, limit: usize) -> Result<Vec<ScoredChunk>> {
        let query = query.trim();
        if query.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let query_vector = self.embedder.embed_one(query)?;

        // Pass 1: the backend ranks the vectors and returns the best ids.
        let candidates = self.vectors.search(&query_vector, limit)?;
        if candidates.is_empty() {
            return Ok(Vec::new());
        }

        // Pass 2: fetch the winning chunks.
        let conn = self.conn.lock().unwrap();
        let mut results = Vec::with_capacity(candidates.len());
        for (id, score) in candidates {
            let row = conn.query_row(
                "SELECT path, start_line, end_line, kind, signature, text FROM chunks WHERE id = ?1",
                params![id],
                |row| {
                    Ok(ScoredChunk {
                        path: row.get(0)?,
                        start_line: u32::try_from(row.get::<_, i64>(1)?.max(0)).unwrap_or(0),
                        end_line: u32::try_from(row.get::<_, i64>(2)?.max(0)).unwrap_or(0),
                        kind: row.get(3)?,
                        signature: row.get(4)?,
                        text: row.get(5)?,
                        score,
                    })
                },
            );
            if let Ok(chunk) = row {
                results.push(chunk);
            }
        }
        Ok(results)
    }

    pub fn counts(&self) -> Result<SemanticCounts> {
        let conn = self.conn.lock().unwrap();
        let files: i64 = conn.query_row("SELECT COUNT(*) FROM files", [], |row| row.get(0))?;
        let chunks: i64 = conn.query_row("SELECT COUNT(*) FROM chunks", [], |row| row.get(0))?;
        Ok(SemanticCounts {
            files: files as usize,
            chunks: chunks as usize,
            embedder: self.embedder.id().to_string(),
            dim: self.embedder.dim(),
        })
    }

    /// Cache size in bytes: the database (plus WAL) and the vector backend.
    pub fn size_bytes(&self) -> Result<u64> {
        let mut total = 0;
        for suffix in ["", "-wal", "-shm"] {
            let path = PathBuf::from(format!("{}{suffix}", self.db_path.display()));
            if let Ok(metadata) = std::fs::metadata(&path) {
                total += metadata.len();
            }
        }
        total += self.vectors.size_bytes()?;
        Ok(total)
    }

    /// Name of the active vector backend (always `lancedb`).
    pub fn backend(&self) -> &'static str {
        self.vectors.name()
    }

    /// Number of stored vectors, which reveals a desynchronised backend.
    pub fn vector_count(&self) -> Result<usize> {
        self.vectors.len()
    }

    /// Drop the oldest files until the database fits in `max_bytes`.
    pub fn enforce_size_cap(&self, max_bytes: u64) -> Result<usize> {
        if self.size_bytes()? <= max_bytes {
            return Ok(0);
        }
        let paths: Vec<String> = {
            let conn = self.conn.lock().unwrap();
            let mut statement = conn.prepare("SELECT path FROM files ORDER BY updated_at ASC")?;
            let rows = statement.query_map([], |row| row.get::<_, String>(0))?;
            rows.collect::<rusqlite::Result<Vec<_>>>()?
        };
        let mut removed = 0;
        for path in paths {
            if self.size_bytes()? <= max_bytes {
                break;
            }
            self.remove_file(&path)?;
            removed += 1;
        }
        Ok(removed)
    }

    /// Delete every chunk and vector.
    pub fn clear(&self) -> Result<()> {
        {
            let conn = self.conn.lock().unwrap();
            conn.execute_batch("DELETE FROM chunks; DELETE FROM files;")?;
        }
        self.vectors.clear()
    }
}

fn initialise(conn: &Connection) -> Result<()> {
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
             embedder TEXT NOT NULL,
             chunks INTEGER NOT NULL,
             updated_at INTEGER NOT NULL
         );
         CREATE TABLE IF NOT EXISTS chunks (
             id INTEGER PRIMARY KEY,
             path TEXT NOT NULL,
             start_line INTEGER NOT NULL,
             end_line INTEGER NOT NULL,
             kind TEXT NOT NULL,
             signature TEXT NOT NULL,
             text TEXT NOT NULL,
             embed_text TEXT NOT NULL
         );
         CREATE INDEX IF NOT EXISTS chunks_path ON chunks(path);
         CREATE TABLE IF NOT EXISTS vectors (
             chunk_id INTEGER PRIMARY KEY,
             vec BLOB NOT NULL
         );
         CREATE TABLE IF NOT EXISTS embedding_cache (
             key TEXT PRIMARY KEY,
             embedder TEXT NOT NULL,
             dim INTEGER NOT NULL,
             vec BLOB NOT NULL
         );",
    )?;
    Ok(())
}

impl ScanProgress {
    pub fn fraction(&self) -> f32 {
        if self.total == 0 {
            1.0
        } else {
            self.done as f32 / self.total as f32
        }
    }
}

/// Helper used by the CLI: open with a config, or a disabled stub.
pub fn open_or_disabled(
    root: impl AsRef<Path>,
    embedder: Arc<dyn EmbeddingProvider>,
    config: SemanticConfig,
) -> Result<Option<SemanticIndex>> {
    if !config.enabled {
        return Ok(None);
    }
    Ok(Some(SemanticIndex::open(root, embedder, config)?))
}

/// Convenience constructor that fails loudly on an unsupported provider name.
pub fn embedder_for(provider: &str, dim: usize) -> Result<Arc<dyn EmbeddingProvider>> {
    match provider.trim().to_ascii_lowercase().as_str() {
        "" | "hash" | "local-hash" => Ok(Arc::new(crate::embed::HashEmbedder::new(dim))),
        other => Err(SemanticError::Config(format!(
            "unknown embedding provider {other:?}; supported: hash"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::HashEmbedder;

    /// A fresh index in its own temporary project root; the directory has to
    /// outlive the index, so it is returned alongside it.
    fn temp_index(config: SemanticConfig) -> (SemanticIndex, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let index =
            SemanticIndex::open(dir.path(), Arc::new(HashEmbedder::default()), config).unwrap();
        (index, dir)
    }

    fn index() -> (SemanticIndex, tempfile::TempDir) {
        temp_index(SemanticConfig::default())
    }

    /// An index whose chunk budget splits even a short file into several chunks.
    fn small_chunk_index() -> (SemanticIndex, tempfile::TempDir) {
        temp_index(SemanticConfig {
            max_chunk_chars: 60,
            min_chunk_chars: 20,
            ..SemanticConfig::default()
        })
    }

    /// Wraps the hashing embedder and counts how many texts it was asked to
    /// embed, so a test can prove the cache skipped the work.
    #[derive(Debug)]
    struct CountingEmbedder {
        inner: HashEmbedder,
        calls: std::sync::atomic::AtomicUsize,
    }

    impl CountingEmbedder {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                inner: HashEmbedder::default(),
                calls: std::sync::atomic::AtomicUsize::new(0),
            })
        }

        fn embedded(&self) -> usize {
            self.calls.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    impl crate::EmbeddingProvider for CountingEmbedder {
        fn id(&self) -> &str {
            self.inner.id()
        }

        fn dim(&self) -> usize {
            self.inner.dim()
        }

        fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            self.calls
                .fetch_add(texts.len(), std::sync::atomic::Ordering::SeqCst);
            self.inner.embed(texts)
        }
    }

    #[test]
    fn reuse_the_embedding_cache_across_a_rename_and_a_rebuild() {
        let embedder = CountingEmbedder::new();
        let dir = tempfile::tempdir().unwrap();
        let index =
            SemanticIndex::open(dir.path(), embedder.clone(), SemanticConfig::default()).unwrap();
        let chunks = index.index_source("src/config.rs", SOURCE).unwrap();
        assert_eq!(embedder.embedded(), chunks);
        assert_eq!(index.cached_embeddings().unwrap(), chunks);

        // Same text under a second path: the cache is keyed by content, so
        // nothing is re-embedded.
        index.index_source("src/config_copy.rs", SOURCE).unwrap();
        assert_eq!(embedder.embedded(), chunks);

        // A full clear keeps the cache: re-indexing stays free.
        index.clear().unwrap();
        assert_eq!(index.counts().unwrap().chunks, 0);
        index.index_source("src/config.rs", SOURCE).unwrap();
        assert_eq!(embedder.embedded(), chunks);

        // New text really is embedded.
        index
            .index_source("src/config.rs", "pub fn different() {}\n")
            .unwrap();
        assert!(embedder.embedded() > chunks);
    }

    const SOURCE: &str = r#"pub fn parse_config(path: &str) -> Config {
    let text = read(path);
    parse_toml(text)
}

pub fn render_html(widget: &Widget) -> String {
    format!("<div>{}</div>", widget.name)
}
"#;

    #[test]
    fn indexes_a_source_and_finds_it_by_query() {
        let (index, _dir) = small_chunk_index();
        let chunks = index.index_source("src/config.rs", SOURCE).unwrap();
        assert!(chunks >= 2, "expected one chunk per function, got {chunks}");
        let counts = index.counts().unwrap();
        assert_eq!(counts.chunks, chunks);

        let hits = index.search("parse toml config", 5).unwrap();
        assert!(!hits.is_empty());
        assert_eq!(hits[0].path, "src/config.rs");
        assert!(hits[0].text.contains("parse_toml"), "{:?}", hits[0]);
    }

    #[test]
    fn reindexing_replaces_old_chunks() {
        let (index, _dir) = index();
        index.index_source("a.rs", "pub fn alpha() {}\n").unwrap();
        let before = index.counts().unwrap().chunks;
        index.index_source("a.rs", "pub fn beta() {}\n").unwrap();
        let after = index.counts().unwrap().chunks;
        assert_eq!(before, after);
        let hits = index.search("alpha", 5).unwrap();
        assert!(hits.is_empty(), "{hits:?}");
    }

    #[test]
    fn tracks_file_staleness_and_prunes() {
        let (index, _dir) = index();
        assert!(index.needs_update("a.rs", 1, 10).unwrap());
        index.mark_file("a.rs", 1, 10, 1).unwrap();
        assert!(!index.needs_update("a.rs", 1, 10).unwrap());
        assert!(index.needs_update("a.rs", 2, 10).unwrap());
        let keep = HashSet::new();
        assert_eq!(index.prune_missing(&keep).unwrap(), 0);
    }

    /// A second scan of an unchanged project must keep what the first one built.
    #[test]
    fn rescanning_an_unchanged_project_keeps_its_rows() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("a.rs"), "pub fn alpha() {}\n").unwrap();
        std::fs::write(root.path().join("b.rs"), "pub fn beta() {}\n").unwrap();
        let index = SemanticIndex::open(
            root.path(),
            Arc::new(HashEmbedder::default()),
            SemanticConfig::default(),
        )
        .unwrap();

        let first = index.index_project().unwrap();
        assert_eq!(first.indexed, 2);
        assert_eq!(index.counts().unwrap().files, 2);

        let second = index.index_project().unwrap();
        assert_eq!(second.indexed, 0);
        assert_eq!(second.unchanged, 2);
        assert_eq!(second.removed, 0);
        assert_eq!(index.counts().unwrap().files, 2);
        assert_eq!(index.counts().unwrap().chunks, first.chunks);
    }

    /// Removing a file must drop its vectors: `chunks.id` is a reused rowid, so
    /// a stale vector makes the next insert for the same id fail.
    #[test]
    fn removing_a_file_drops_its_vectors_and_allows_reindexing() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("a.rs");
        std::fs::write(&path, "pub fn alpha() {}\n").unwrap();
        let index = SemanticIndex::open(
            root.path(),
            Arc::new(HashEmbedder::default()),
            SemanticConfig::default(),
        )
        .unwrap();
        index.index_project().unwrap();
        let chunks = index.counts().unwrap().chunks;
        assert!(chunks > 0);

        std::fs::remove_file(&path).unwrap();
        assert_eq!(index.index_project().unwrap().removed, 1);
        assert_eq!(index.counts().unwrap().files, 0);

        // The reinstated file reuses the freed chunk ids.
        std::fs::write(&path, "pub fn alpha_again() {}\n").unwrap();
        index.index_project().unwrap();
        assert_eq!(index.counts().unwrap().chunks, chunks);
        let hits = index.search("alpha again", 5).unwrap();
        assert!(!hits.is_empty(), "{hits:?}");
    }

    #[test]
    fn switching_embedders_invalidates_vectors() {
        let root = tempfile::tempdir().unwrap();
        let config = SemanticConfig::default();
        {
            let index =
                SemanticIndex::open(root.path(), Arc::new(HashEmbedder::new(64)), config.clone())
                    .unwrap();
            index.index_source("a.rs", "pub fn alpha() {}\n").unwrap();
            assert!(index.counts().unwrap().chunks > 0);
        }
        let index =
            SemanticIndex::open(root.path(), Arc::new(HashEmbedder::new(128)), config).unwrap();
        assert_eq!(index.counts().unwrap().chunks, 0);
    }

    #[test]
    fn lancedb_backend_round_trips_through_the_index() {
        let root = tempfile::tempdir().unwrap();
        let config = SemanticConfig::default();
        let chunks = {
            let index = SemanticIndex::open(
                root.path(),
                Arc::new(HashEmbedder::default()),
                config.clone(),
            )
            .unwrap();
            assert_eq!(index.backend(), "lancedb");
            let chunks = index.index_source("src/config.rs", SOURCE).unwrap();
            assert_eq!(index.vector_count().unwrap(), chunks);
            let hits = index.search("parse toml config", 5).unwrap();
            assert_eq!(hits[0].path, "src/config.rs");
            assert!(index.size_bytes().unwrap() > 0);
            chunks
        };
        // Vectors survive a reopen; the SQLite metadata is the source of truth.
        let index = SemanticIndex::open(
            root.path(),
            Arc::new(HashEmbedder::default()),
            config.clone(),
        )
        .unwrap();
        assert_eq!(index.counts().unwrap().chunks, chunks);
        assert_eq!(index.vector_count().unwrap(), chunks);
        assert!(!index.search("render html widget", 3).unwrap().is_empty());

        // Removing and clearing keeps both sides in step.
        index.remove_file("src/config.rs").unwrap();
        assert_eq!(index.vector_count().unwrap(), 0);
        index.index_source("src/config.rs", SOURCE).unwrap();
        assert!(index.vector_count().unwrap() > 0);
        index.clear().unwrap();
        assert_eq!(index.vector_count().unwrap(), 0);
        assert_eq!(index.counts().unwrap().chunks, 0);
    }
}
