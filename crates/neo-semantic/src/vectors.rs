//! The vector-storage contract used by the semantic cache.
//!
//! Chunk text, file metadata and the embedding cache live in SQLite
//! (`semantic.v1.db`); the **vectors** live in LanceDB (`semantic.lance/`).
//! [`VectorStore`] is the small surface the index uses to write, drop and query
//! them, so retrieval, ranking and output formatting stay independent of the
//! storage engine.

use crate::Result;

/// A query result: the chunk id and its cosine similarity to the query.
pub type VectorHit = (i64, f32);

/// Storage for chunk embeddings.
pub trait VectorStore: Send + Sync + std::fmt::Debug {
    /// Backend name, as reported by `neo index status`.
    fn name(&self) -> &'static str;

    /// Replace the vectors for `entries` (`chunk_id`, vector).
    fn put(&self, entries: &[(i64, Vec<f32>)]) -> Result<()>;

    /// Drop the vectors for `ids`.
    fn remove(&self, ids: &[i64]) -> Result<()>;

    /// Drop every vector.
    fn clear(&self) -> Result<()>;

    /// Up to `limit` hits with `similarity > 0`, best first.
    fn search(&self, query: &[f32], limit: usize) -> Result<Vec<VectorHit>>;

    /// Number of stored vectors.
    fn len(&self) -> Result<usize>;

    /// Whether nothing is stored.
    fn is_empty(&self) -> Result<bool> {
        Ok(self.len()? == 0)
    }

    /// Bytes on disk, when the backend has a file of its own.
    fn size_bytes(&self) -> Result<u64> {
        Ok(0)
    }
}

/// Encode a vector as little-endian f32 bytes.
pub fn encode(vector: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vector.len() * 4);
    for value in vector {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

/// Decode little-endian f32 bytes, ignoring a trailing partial element.
pub fn decode(blob: &[u8]) -> Vec<f32> {
    blob.as_chunks::<4>()
        .0
        .iter()
        .map(|quad| f32::from_le_bytes(*quad))
        .collect()
}
