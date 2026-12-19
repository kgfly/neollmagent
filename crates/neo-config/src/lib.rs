//! Layered TOML configuration for NeoLLMAgent (CFG-01, CFG-02, CFG-03, CFG-06).
//!
//! NeoLLMAgent keeps **two** code caches and this crate is where both are
//! configured. Both are enabled by default:
//!
//! ```toml
//! [repo_map]      # symbol cache: tree-sitter tags + ranked map
//! enabled = true
//! map_tokens = 1024
//! refresh = "auto"
//!
//! [semantic]      # semantic cache: chunks + embeddings
//! enabled = true
//!
//! [embeddings]
//! provider = "hash"
//! ```
//!
//! Use [`LoadedConfig::load`] to merge the layers described in
//! [`layers`], or [`Config::default`] for the built-in defaults.

#![forbid(unsafe_code)]

pub mod expand;
pub mod layers;
pub mod schema;
pub mod settings;

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

pub use expand::{Expander, needs_expansion};
pub use layers::{
    ConfigPaths, Env, LoadOptions, LoadedConfig, PROJECT_CONFIG, PROJECT_CONFIG_ALT,
    PROJECT_CONFIG_ALT_JSON, PROJECT_CONFIG_JSON, PROJECT_STATE_DIR, env_overlay, merge,
    unknown_keys,
};
pub use schema::{JSON_SCHEMA_FILE, json_schema, schema_string};
pub use settings::{
    AUTO_PARALLEL_CORES, BuildStrategy, DEFAULT_MAP_TOKENS, DEFAULT_MULTIPLIER_NO_FILES,
    DEFAULT_REPO_MAP_CACHE_MB, DEFAULT_SEMANTIC_CACHE_MB, EmbeddingSettings, IndexSettings,
    RepoMapSettings, SemanticSettings,
};

/// The effective configuration.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Config {
    /// Symbol cache (`[repo_map]`).
    pub repo_map: RepoMapSettings,
    /// Semantic cache (`[semantic]`).
    pub semantic: SemanticSettings,
    /// Embedder selection for the semantic cache (`[embeddings]`).
    pub embeddings: EmbeddingSettings,
    /// How both caches are built together (`[index]`).
    pub index: IndexSettings,
    /// Environment variables applied before provider and tool setup (`[env]`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
}

impl Config {
    /// True when the symbol cache should be opened.
    pub fn symbol_cache_enabled(&self) -> bool {
        self.repo_map.enabled
    }

    /// True when map rendering is on (the index can still be used by the tools).
    pub fn repo_map_enabled(&self) -> bool {
        self.repo_map.enabled && !neo_repomap::mapper::MapConfig::disabled(self.repo_map.map_tokens)
    }

    /// True when the semantic cache should be opened and populated.
    pub fn semantic_cache_enabled(&self) -> bool {
        self.semantic.enabled
    }

    /// Environment variables from the `[env]` table (CFG-05).
    ///
    /// They are seeded into the lookup used for provider credentials and passed
    /// to tool subprocesses; the process environment itself is untouched.
    pub fn env_table(&self) -> &BTreeMap<String, String> {
        &self.env
    }

    /// Validate every table; errors are user-facing messages.
    pub fn validate(&self) -> Result<()> {
        self.repo_map.validate()?;
        self.semantic.validate()?;
        self.embeddings.validate()?;
        self.index.validate()?;
        Ok(())
    }

    /// Load the layered configuration for the project at `root`.
    pub fn load(root: impl AsRef<Path>, options: &LoadOptions) -> Result<LoadedConfig> {
        let paths = ConfigPaths::discover(root);
        LoadedConfig::load(&paths, options)
    }

    /// Render the effective configuration as TOML (`neo config show`).
    pub fn to_toml_string(&self) -> Result<String> {
        toml::to_string_pretty(self).map_err(|error| ConfigError::Value(error.to_string()))
    }
}

/// The template written by `neo config init`.
pub const CONFIG_TEMPLATE: &str = r#"# NeoLLMAgent configuration — https://github.com/kgfly/neollmagent
#
# Both code caches are enabled by default; comment `enabled` to keep one off.
# Precedence: CLI flags > NEO_* env > .neollmagent/config.toml > user config.

[repo_map]              # symbol cache (tree-sitter tags)
enabled = true          # index symbols into .neollmagent/index/tags.v1.db
map_tokens = 1024       # token budget for the ranked map; 0 disables the map
refresh = "auto"        # auto | always | files | manual
multiplier_no_files = 2 # larger budget when no files are in the chat
background = true       # background indexer + file watcher
max_cache_mb = 256      # soft cap on the index size
# ignore = ["vendor/**"]

[semantic]              # semantic cache (chunks + embeddings, LanceDB vectors)
enabled = true          # index chunks into .neollmagent/index/semantic.v1.db
max_chunk_chars = 1500
min_chunk_chars = 120
overlap_lines = 3
batch_size = 64
max_cache_mb = 512
include_unknown_languages = true
rerank = true
min_score = 0.0
tokens_per_snippet = 512
# n_final = 25          # snippets returned; default derives from context length
# n_retrieve = 50       # candidates before reranking

[embeddings]
provider = "hash"       # built-in offline embedder
dim = 256

[index]
# auto = build both caches concurrently on a shared directory snapshot when the
# machine has 4+ cores and the caches are mostly cold; sequential otherwise.
build = "auto"          # auto | parallel | sequential
"#;

/// Configuration errors.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("cannot read {}: {source}", path.display())]
    Io {
        path: std::path::PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid TOML in {}: {source}", path.display())]
    Toml {
        path: std::path::PathBuf,
        #[source]
        source: Box<toml::de::Error>,
    },
    #[error("{0}")]
    Value(String),
}

/// Result alias for the crate.
pub type Result<T> = std::result::Result<T, ConfigError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_enable_both_caches() {
        let config = Config::default();
        assert!(config.symbol_cache_enabled());
        assert!(config.semantic_cache_enabled());
        assert!(config.repo_map_enabled());
        config.validate().unwrap();
    }

    #[test]
    fn map_tokens_zero_disables_only_the_map() {
        let config = Config {
            repo_map: RepoMapSettings {
                map_tokens: 0,
                ..RepoMapSettings::default()
            },
            ..Config::default()
        };
        assert!(config.symbol_cache_enabled(), "index still usable by tools");
        assert!(!config.repo_map_enabled());
    }

    #[test]
    fn template_parses_and_matches_defaults() {
        let from_template: Config = toml::from_str(CONFIG_TEMPLATE).unwrap();
        assert_eq!(from_template, Config::default());
    }

    #[test]
    fn partial_tables_keep_defaults() {
        let config: Config = toml::from_str("[semantic]\nenabled = false\n").unwrap();
        assert!(!config.semantic.enabled);
        assert!(config.repo_map.enabled);
        assert_eq!(config.semantic.max_chunk_chars, 1500);
    }

    #[test]
    fn effective_config_round_trips_through_toml() {
        let config = Config::default();
        let text = config.to_toml_string().unwrap();
        let reparsed: Config = toml::from_str(&text).unwrap();
        assert_eq!(reparsed, config);
    }
}
