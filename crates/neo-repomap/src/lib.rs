//! Tree-sitter symbol extraction, persistent symbol index, and the ranked
//! repository map for NeoLLMAgent.
//!
//! The crate is deliberately independent of the agent runtime: it only needs a
//! project root. The CLI, agent tools, server and subagents all use [`SymbolIndex`]
//! and [`RepoMapper`] through this API.
//!
//! # On-disk layout
//!
//! ```text
//! <project-root>/.neollmagent/index/
//! ├── .gitignore      # contains "*"
//! ├── lock            # cross-process writer lock
//! └── tags.v1.db      # SQLite (WAL) symbol index
//! ```

pub mod error;
pub mod important;
pub mod index;
pub mod indexer;
pub mod languages;
pub mod mapper;
pub mod ranking;
pub mod tagger;
pub mod tokens;
pub mod tools;
pub mod tree_context;
pub mod walker;

pub use error::{RepoMapError, Result};
pub use index::{
    DefinitionRecord, FileRecord, FileStatus, IndexCounts, RefRecord, SymbolHit, SymbolIndex,
};
pub use indexer::{
    BackgroundIndexer, ChangeHook, IndexConfig, IndexPhase, IndexStatus, ScanSummary,
    index_file_on_disk, remove_file_on_disk, scan_blocking,
};
pub use mapper::{MapConfig, MapRefresh, MapRequest, RepoMapper};
pub use tagger::{RawTag, TagExtractor};
pub use tools::SymbolTools;

/// Version of the on-disk index format. Bumping this changes the database
/// filename (`tags.v<N>.db`) and invalidates every cached tag.
pub const INDEX_FORMAT_VERSION: u32 = 1;

/// Name of the project-local state directory.
pub const PROJECT_STATE_DIR: &str = ".neollmagent";

/// Name of the index subdirectory.
pub const INDEX_DIR: &str = "index";

/// Returns the index directory for `root`, creating nothing.
pub fn index_dir(root: &std::path::Path) -> std::path::PathBuf {
    root.join(PROJECT_STATE_DIR).join(INDEX_DIR)
}

/// Returns the current tags database path for `root`.
pub fn tags_db_path(root: &std::path::Path) -> std::path::PathBuf {
    index_dir(root).join(format!("tags.v{INDEX_FORMAT_VERSION}.db"))
}
