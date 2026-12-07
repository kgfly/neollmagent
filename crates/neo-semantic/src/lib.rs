//! Semantic (embedding) code cache for NeoLLMAgent.
//!
//! NeoLLMAgent keeps two code caches, both enabled by default and both
//! configurable from `neollmagent.toml`:
//!
//! * the **symbol cache** ([`neo_repomap`]) — tree-sitter tags and the ranked
//!   repository map;
//! * the **semantic cache** (this crate) — AST-aware chunking, embeddings, and
//!   vector retrieval.
//!
//! The semantic cache indexes the project root under
//! `<project-root>/.neollmagent/index/`: chunk text and the embedding cache in
//! `semantic.v1.db`, vectors in the LanceDB directory `semantic.lance/`. It
//! never needs a network connection — the default [`HashEmbedder`] is a
//! deterministic local embedder.

pub mod chunk;
pub mod embed;
pub mod index;
pub mod lance;
pub mod retrieval;
pub mod vectors;

pub use chunk::{Chunk, ChunkConfig, chunk_source};
pub use embed::{DEFAULT_DIM, EmbeddingProvider, HashEmbedder, cosine};
pub use index::{
    DB_NAME, ScanProgress, ScoredChunk, SemanticConfig, SemanticCounts, SemanticIndex,
    SemanticScan, embedder_for, open_or_disabled,
};
pub use retrieval::{
    DEFAULT_N_FINAL, RetrievalConfig, TOKENS_PER_SNIPPET, format_snippets, rerank, retrieve,
};
pub use vectors::{VectorHit, VectorStore};

/// Errors produced by the semantic cache.
#[derive(Debug, thiserror::Error)]
pub enum SemanticError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("symbol index error: {0}")]
    RepoMap(#[from] neo_repomap::RepoMapError),
    #[error("embedding error: {0}")]
    Embedding(String),
    #[error("configuration error: {0}")]
    Config(String),
}

impl From<SemanticError> for std::io::Error {
    fn from(error: SemanticError) -> Self {
        std::io::Error::other(error)
    }
}

/// Result alias for the crate.
pub type Result<T> = std::result::Result<T, SemanticError>;
