//! LanceDB vector backend for the semantic cache.
//!
//! Chunk metadata and the embedding cache live in SQLite; the vectors live in a
//! LanceDB directory next to it:
//!
//! ```text
//! .neollmagent/index/
//! ├── semantic.v1.db    # files + chunk text (SQLite)
//! └── semantic.lance/   # vectors (LanceDB)
//! ```
//!
//! LanceDB is asynchronous, so the store owns a small Tokio runtime and keeps
//! the crate's public API synchronous.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::{FixedSizeListArray, Float32Array, Int64Array, RecordBatch, RecordBatchIterator};
use arrow_schema::{ArrowError, DataType, Field, Schema};
use futures::TryStreamExt;
use lancedb::index::Index;
use lancedb::query::{ExecutableQuery, QueryBase};
use lancedb::{DistanceType, Table};

use crate::vectors::{VectorHit, VectorStore};
use crate::{Result, SemanticError};

/// Directory holding the LanceDB tables, next to `semantic.v1.db`.
pub const LANCE_DIR: &str = "semantic.lance";
/// Table holding `(id, vector)` pairs.
pub const TABLE: &str = "vectors";
/// Rows required before an ANN index is worth building.
const INDEX_THRESHOLD: usize = 1024;

/// Vectors stored in a LanceDB table.
pub struct LanceVectors {
    runtime: tokio::runtime::Runtime,
    table: Table,
    dir: PathBuf,
    dim: usize,
}

impl std::fmt::Debug for LanceVectors {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LanceVectors")
            .field("dir", &self.dir)
            .field("dim", &self.dim)
            .finish()
    }
}

impl LanceVectors {
    /// Open (creating if needed) the vector table under `index_dir`.
    pub fn open(index_dir: &Path, dim: usize) -> Result<Self> {
        let dir = index_dir.join(LANCE_DIR);
        std::fs::create_dir_all(&dir)?;
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .map_err(|error| SemanticError::Config(format!("cannot start LanceDB: {error}")))?;
        let uri = dir.to_string_lossy().to_string();
        let table = runtime.block_on(async {
            let connection = lancedb::connect(&uri)
                .execute()
                .await
                .map_err(lance_error)?;
            let existing = connection
                .table_names()
                .execute()
                .await
                .map_err(lance_error)?;
            if existing.iter().any(|name| name == TABLE) {
                let table = connection
                    .open_table(TABLE)
                    .execute()
                    .await
                    .map_err(lance_error)?;
                // A dimension change invalidates every stored vector.
                if table_schema_dim(&table).await? != Some(dim) {
                    connection
                        .drop_table(TABLE, &[])
                        .await
                        .map_err(lance_error)?;
                    create(&connection, dim).await
                } else {
                    Ok(table)
                }
            } else {
                create(&connection, dim).await
            }
        })?;
        Ok(Self {
            runtime,
            table,
            dir,
            dim,
        })
    }

    fn block_on<F: std::future::Future>(&self, future: F) -> F::Output {
        self.runtime.block_on(future)
    }

    fn batch(&self, entries: &[(i64, Vec<f32>)]) -> Result<RecordBatch> {
        let ids: Vec<i64> = entries.iter().map(|(id, _)| *id).collect();
        let mut flat: Vec<f32> = Vec::with_capacity(entries.len() * self.dim);
        for (_, vector) in entries {
            if vector.len() != self.dim {
                return Err(SemanticError::Embedding(format!(
                    "vector has {} dimensions, expected {}",
                    vector.len(),
                    self.dim
                )));
            }
            flat.extend_from_slice(vector);
        }
        let item = Arc::new(Field::new("item", DataType::Float32, true));
        let list = FixedSizeListArray::new(
            item,
            self.dim as i32,
            Arc::new(Float32Array::from(flat)),
            None,
        );
        RecordBatch::try_new(
            schema(self.dim),
            vec![Arc::new(Int64Array::from(ids)), Arc::new(list)],
        )
        .map_err(|error| SemanticError::Config(format!("cannot build a Lance batch: {error}")))
    }
}

async fn create(connection: &lancedb::Connection, dim: usize) -> Result<Table> {
    let batches: Vec<std::result::Result<RecordBatch, ArrowError>> = Vec::new();
    connection
        .create_table(TABLE, RecordBatchIterator::new(batches, schema(dim)))
        .execute()
        .await
        .map_err(lance_error)
}

async fn table_schema_dim(table: &Table) -> Result<Option<usize>> {
    let schema = table.schema().await.map_err(lance_error)?;
    Ok(schema
        .fields()
        .iter()
        .find_map(|field| match field.data_type() {
            DataType::FixedSizeList(_, size) => Some(*size as usize),
            _ => None,
        }))
}

fn schema(dim: usize) -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
            ),
            false,
        ),
    ]))
}

fn lance_error(error: lancedb::Error) -> SemanticError {
    SemanticError::Config(format!("lancedb: {error}"))
}

impl VectorStore for LanceVectors {
    fn name(&self) -> &'static str {
        "lancedb"
    }

    fn put(&self, entries: &[(i64, Vec<f32>)]) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let batch = self.batch(entries)?;
        let schema = schema(self.dim);
        self.block_on(async {
            // Upsert semantics: the ids are chunk rowids, so replace them.
            let ids = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .map(|array| {
                    array
                        .values()
                        .iter()
                        .map(i64::to_string)
                        .collect::<Vec<_>>()
                        .join(",")
                })
                .unwrap_or_default();
            if !ids.is_empty() {
                self.table
                    .delete(&format!("id IN ({ids})"))
                    .await
                    .map_err(lance_error)?;
            }
            let batches = RecordBatchIterator::new(vec![Ok(batch)], schema);
            self.table
                .add(batches)
                .execute()
                .await
                .map_err(lance_error)?;
            if self.table.count_rows(None).await.unwrap_or(0) >= INDEX_THRESHOLD {
                // Best effort: an IVF_PQ index speeds up large tables, and a
                // missing index only means a slower (exact) scan.
                let _ = self
                    .table
                    .create_index(&["vector"], Index::Auto)
                    .execute()
                    .await;
            }
            Ok(())
        })
    }

    fn remove(&self, ids: &[i64]) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let list = ids.iter().map(i64::to_string).collect::<Vec<_>>().join(",");
        self.block_on(async {
            self.table
                .delete(&format!("id IN ({list})"))
                .await
                .map_err(lance_error)
        })?;
        Ok(())
    }

    fn clear(&self) -> Result<()> {
        self.block_on(async {
            // `id` is NOT NULL, so this matches every row; an extreme integer
            // bound would be parsed as Float64 by DataFusion.
            self.table
                .delete("id IS NOT NULL")
                .await
                .map_err(lance_error)
        })?;
        Ok(())
    }

    fn search(&self, query: &[f32], limit: usize) -> Result<Vec<VectorHit>> {
        if limit == 0 || query.len() != self.dim {
            return Ok(Vec::new());
        }
        self.block_on(async {
            let mut stream = self
                .table
                .query()
                .nearest_to(query)
                .map_err(lance_error)?
                .column("vector")
                .distance_type(DistanceType::Cosine)
                .limit(limit)
                .execute()
                .await
                .map_err(lance_error)?;
            let mut hits = Vec::new();
            while let Some(batch) = stream.try_next().await.map_err(lance_error)? {
                let schema = batch.schema();
                let (Ok(id_column), Ok(distance_column)) =
                    (schema.index_of("id"), schema.index_of("_distance"))
                else {
                    continue;
                };
                let ids = batch
                    .column(id_column)
                    .as_any()
                    .downcast_ref::<Int64Array>();
                let distances = batch
                    .column(distance_column)
                    .as_any()
                    .downcast_ref::<Float32Array>();
                let (Some(ids), Some(distances)) = (ids, distances) else {
                    continue;
                };
                for index in 0..batch.num_rows() {
                    // Cosine distance in [0, 2] maps to similarity in [-1, 1].
                    let score = 1.0 - distances.value(index);
                    if score > 0.0 {
                        hits.push((ids.value(index), score));
                    }
                }
            }
            hits.sort_by(|left, right| {
                right
                    .1
                    .partial_cmp(&left.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(left.0.cmp(&right.0))
            });
            hits.truncate(limit);
            Ok(hits)
        })
    }

    fn len(&self) -> Result<usize> {
        self.block_on(async { self.table.count_rows(None).await.map_err(lance_error) })
    }

    fn size_bytes(&self) -> Result<u64> {
        Ok(directory_size(&self.dir))
    }
}

fn directory_size(dir: &Path) -> u64 {
    let mut total = 0;
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    for entry in entries.flatten() {
        let Ok(metadata) = entry.metadata() else {
            continue;
        };
        if metadata.is_dir() {
            total += directory_size(&entry.path());
        } else {
            total += metadata.len();
        }
    }
    total
}

/// Formatting helper used by tests and `neo index status`.
pub fn describe_dim(dim: usize) -> String {
    format!("{dim}-dim vectors in {LANCE_DIR}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store() -> (LanceVectors, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let store = LanceVectors::open(dir.path(), 4).unwrap();
        (store, dir)
    }

    #[test]
    fn stores_searches_and_replaces_vectors() {
        let (store, _dir) = store();
        store
            .put(&[(1, vec![1.0, 0.0, 0.0, 0.0]), (2, vec![0.0, 1.0, 0.0, 0.0])])
            .unwrap();
        assert_eq!(store.len().unwrap(), 2);
        let hits = store.search(&[1.0, 0.0, 0.0, 0.0], 5).unwrap();
        assert_eq!(hits[0].0, 1, "identical vector wins: {hits:?}");
        assert!(hits[0].1 > 0.99);

        // Same id, new vector: the row is replaced, not duplicated.
        store.put(&[(1, vec![0.0, 0.0, 0.0, 1.0])]).unwrap();
        assert_eq!(store.len().unwrap(), 2);
        let hits = store.search(&[0.0, 0.0, 0.0, 1.0], 1).unwrap();
        assert_eq!(hits[0].0, 1);
    }

    #[test]
    fn removes_and_clears() {
        let (store, _dir) = store();
        store
            .put(&[(1, vec![1.0, 0.0, 0.0, 0.0]), (2, vec![1.0, 0.0, 0.0, 0.0])])
            .unwrap();
        store.remove(&[1]).unwrap();
        assert_eq!(store.len().unwrap(), 1);
        store.clear().unwrap();
        assert_eq!(store.len().unwrap(), 0);
        assert!(store.search(&[1.0, 0.0, 0.0, 0.0], 3).unwrap().is_empty());
    }

    #[test]
    fn survives_reopen_and_dimension_changes() {
        let dir = tempfile::tempdir().unwrap();
        {
            let store = LanceVectors::open(dir.path(), 4).unwrap();
            store.put(&[(7, vec![0.0, 1.0, 0.0, 0.0])]).unwrap();
        }
        let store = LanceVectors::open(dir.path(), 4).unwrap();
        assert_eq!(store.len().unwrap(), 1);
        drop(store);
        // A different dimension wipes the table rather than mixing spaces.
        let store = LanceVectors::open(dir.path(), 8).unwrap();
        assert_eq!(store.len().unwrap(), 0);
        assert!(store.size_bytes().unwrap() > 0);
    }
}
