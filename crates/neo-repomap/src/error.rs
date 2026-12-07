use std::path::PathBuf;

/// Errors produced by the symbol index and repository map.
#[derive(Debug, thiserror::Error)]
pub enum RepoMapError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    #[error("invalid project root: {0}")]
    InvalidRoot(PathBuf),

    #[error("another neo process holds the index write lock: {0}")]
    WriteLockBusy(PathBuf),

    #[error("tree-sitter could not load the {language} grammar: {message}")]
    Grammar { language: String, message: String },

    #[error("invalid tags query for {language}: {message}")]
    Query { language: String, message: String },

    #[error("path is outside the project root: {0}")]
    OutsideRoot(PathBuf),

    #[error("{0}")]
    Other(String),
}

impl RepoMapError {
    pub fn other(message: impl Into<String>) -> Self {
        Self::Other(message.into())
    }
}

pub type Result<T> = std::result::Result<T, RepoMapError>;
