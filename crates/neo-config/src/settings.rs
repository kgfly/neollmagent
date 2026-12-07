//! Typed views of the `[repo_map]`, `[semantic]` and `[embeddings]` tables.
//!
//! Both code caches are **enabled by default**: NeoLLMAgent keeps the symbol
//! cache and the semantic cache side by side and lets the user turn either one
//! off from the config file.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use neo_repomap::indexer::IndexConfig;
use neo_repomap::mapper::{MapConfig, MapRefresh};
use neo_semantic::embed::EmbeddingProvider;
use neo_semantic::index::{SemanticConfig, embedder_for};
use neo_semantic::retrieval::{RetrievalConfig, TOKENS_PER_SNIPPET};

use crate::{ConfigError, Result};

/// Default token budget for the repository map.
pub const DEFAULT_MAP_TOKENS: usize = 1024;
/// Default budget multiplier when no files are in the chat.
pub const DEFAULT_MULTIPLIER_NO_FILES: usize = 2;
/// Default symbol-index size cap, in megabytes.
pub const DEFAULT_REPO_MAP_CACHE_MB: u64 = 256;
/// Default semantic-index size cap, in megabytes.
pub const DEFAULT_SEMANTIC_CACHE_MB: u64 = 512;

/// `[repo_map]` — the symbol cache (SYM-01..08).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct RepoMapSettings {
    /// Master switch for the symbol cache.
    pub enabled: bool,
    /// Token budget for the map; `0` disables map rendering.
    pub map_tokens: usize,
    /// `auto` | `always` | `files` | `manual`.
    pub refresh: String,
    /// Budget multiplier used when the chat is empty.
    pub multiplier_no_files: usize,
    /// Run the background indexer and file watcher.
    pub background: bool,
    /// Soft cap on `tags.v1.db`, in megabytes.
    pub max_cache_mb: u64,
    /// Maximum number of files considered by a scan.
    pub max_files: usize,
    /// Maximum file size parsed, in bytes.
    pub max_file_size: u64,
    /// Extra ignore globs, on top of `.gitignore` and `.neoignore`.
    pub ignore: Vec<String>,
}

impl Default for RepoMapSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            map_tokens: DEFAULT_MAP_TOKENS,
            refresh: "auto".to_string(),
            multiplier_no_files: DEFAULT_MULTIPLIER_NO_FILES,
            background: true,
            max_cache_mb: DEFAULT_REPO_MAP_CACHE_MB,
            max_files: neo_repomap::walker::DEFAULT_MAX_FILES,
            max_file_size: neo_repomap::walker::DEFAULT_MAX_FILE_SIZE,
            ignore: Vec::new(),
        }
    }
}

impl RepoMapSettings {
    /// Keys understood in `[repo_map]` (used for typo warnings).
    pub const KNOWN_KEYS: &'static [&'static str] = &[
        "enabled",
        "map_tokens",
        "refresh",
        "multiplier_no_files",
        "background",
        "max_cache_mb",
        "max_files",
        "max_file_size",
        "ignore",
    ];

    /// Parsed refresh policy; unknown values fall back to `auto`.
    pub fn refresh_mode(&self) -> MapRefresh {
        MapRefresh::parse(&self.refresh).unwrap_or_default()
    }

    /// Validate the settings, returning a message the CLI can print.
    pub fn validate(&self) -> Result<()> {
        if MapRefresh::parse(&self.refresh).is_none() {
            return Err(ConfigError::Value(format!(
                "repo_map.refresh = {:?} is not one of auto|always|files|manual",
                self.refresh
            )));
        }
        if self.multiplier_no_files == 0 {
            return Err(ConfigError::Value(
                "repo_map.multiplier_no_files must be at least 1".to_string(),
            ));
        }
        Ok(())
    }

    /// Convert to the renderer's [`MapConfig`].
    pub fn map_config(&self) -> MapConfig {
        MapConfig {
            map_tokens: self.map_tokens,
            multiplier_no_files: self.multiplier_no_files,
            max_context_window: None,
            repo_content_prefix: None,
            refresh: self.refresh_mode(),
        }
    }

    /// Convert to the indexer's [`IndexConfig`].
    pub fn index_config(&self) -> IndexConfig {
        IndexConfig {
            max_files: self.max_files,
            max_file_size: self.max_file_size,
            extra_ignores: self.ignore.clone(),
            max_parse: None,
            max_cache_mb: self.max_cache_mb,
        }
    }
}

/// `[semantic]` — the semantic cache.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct SemanticSettings {
    /// Master switch for the semantic cache.
    pub enabled: bool,
    /// Maximum characters per chunk.
    pub max_chunk_chars: usize,
    /// Chunks smaller than this are merged into a neighbour.
    pub min_chunk_chars: usize,
    /// Line overlap used by the non-AST splitter.
    pub overlap_lines: usize,
    /// Soft cap on `semantic.v1.db`, in megabytes.
    pub max_cache_mb: u64,
    /// Files embedded per write transaction.
    pub batch_size: usize,
    /// Index files whose language has no grammar (line-based chunks).
    pub include_unknown_languages: bool,
    /// Chunks returned to the model; `None` derives it from the context window.
    pub n_final: Option<usize>,
    /// Chunks fetched before reranking; `None` means `2 * n_final`.
    pub n_retrieve: Option<usize>,
    /// Token budget per returned snippet.
    pub tokens_per_snippet: usize,
    /// Blend lexical overlap into the vector score before truncating.
    pub rerank: bool,
    /// Drop chunks below this cosine similarity.
    pub min_score: f32,
}

impl Default for SemanticSettings {
    fn default() -> Self {
        let defaults = SemanticConfig::default();
        Self {
            enabled: true,
            max_chunk_chars: defaults.max_chunk_chars,
            min_chunk_chars: defaults.min_chunk_chars,
            overlap_lines: defaults.overlap_lines,
            max_cache_mb: defaults.max_cache_mb,
            batch_size: defaults.batch_size,
            include_unknown_languages: defaults.include_unknown_languages,
            n_final: None,
            n_retrieve: None,
            tokens_per_snippet: TOKENS_PER_SNIPPET,
            rerank: true,
            min_score: 0.0,
        }
    }
}

impl SemanticSettings {
    /// Keys understood in `[semantic]` (used for typo warnings).
    pub const KNOWN_KEYS: &'static [&'static str] = &[
        "enabled",
        "max_chunk_chars",
        "min_chunk_chars",
        "overlap_lines",
        "max_cache_mb",
        "batch_size",
        "include_unknown_languages",
        "n_final",
        "n_retrieve",
        "tokens_per_snippet",
        "rerank",
        "min_score",
    ];

    pub fn validate(&self) -> Result<()> {
        if self.max_chunk_chars < 64 {
            return Err(ConfigError::Value(
                "semantic.max_chunk_chars must be at least 64".to_string(),
            ));
        }
        if self.min_chunk_chars > self.max_chunk_chars {
            return Err(ConfigError::Value(
                "semantic.min_chunk_chars must not exceed max_chunk_chars".to_string(),
            ));
        }
        if self.batch_size == 0 {
            return Err(ConfigError::Value(
                "semantic.batch_size must be at least 1".to_string(),
            ));
        }
        if !(0.0..=1.0).contains(&self.min_score) {
            return Err(ConfigError::Value(
                "semantic.min_score must be between 0.0 and 1.0".to_string(),
            ));
        }
        Ok(())
    }

    /// Convert to the index's [`SemanticConfig`].
    pub fn semantic_config(&self) -> SemanticConfig {
        SemanticConfig {
            enabled: self.enabled,
            max_chunk_chars: self.max_chunk_chars,
            min_chunk_chars: self.min_chunk_chars,
            overlap_lines: self.overlap_lines,
            max_cache_mb: self.max_cache_mb,
            batch_size: self.batch_size,
            include_unknown_languages: self.include_unknown_languages,
        }
    }

    /// Convert to the retrieval [`RetrievalConfig`].
    pub fn retrieval_config(&self) -> RetrievalConfig {
        RetrievalConfig {
            n_final: self.n_final,
            n_retrieve: self.n_retrieve,
            tokens_per_snippet: self.tokens_per_snippet,
            rerank: self.rerank,
            min_score: self.min_score,
        }
    }
}

/// `[embeddings]` — which local embedder builds the vectors.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct EmbeddingSettings {
    /// `hash` (built in, offline) — neural providers plug in later.
    pub provider: String,
    /// Vector width for the `hash` provider.
    pub dim: usize,
}

impl Default for EmbeddingSettings {
    fn default() -> Self {
        Self {
            provider: "hash".to_string(),
            dim: neo_semantic::DEFAULT_DIM,
        }
    }
}

impl EmbeddingSettings {
    /// Keys understood in `[embeddings]` (used for typo warnings).
    pub const KNOWN_KEYS: &'static [&'static str] = &["provider", "dim"];

    pub fn validate(&self) -> Result<()> {
        if self.dim < 16 {
            return Err(ConfigError::Value(
                "embeddings.dim must be at least 16".to_string(),
            ));
        }
        // Surface an unknown provider here rather than at the first search.
        self.embedder()?;
        Ok(())
    }

    /// Build the embedder described by these settings.
    pub fn embedder(&self) -> Result<Arc<dyn EmbeddingProvider>> {
        embedder_for(&self.provider, self.dim)
            .map_err(|error| ConfigError::Value(error.to_string()))
    }
}

/// How the two caches are built when a command needs both.
///
/// The default, [`BuildStrategy::Auto`], runs them concurrently on a shared
/// directory snapshot when the machine has at least [`AUTO_PARALLEL_CORES`]
/// cores and the caches are mostly cold; warm runs stay sequential because the
/// walk dominates and there is nothing left to overlap.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, schemars::JsonSchema)]
pub enum BuildStrategy {
    /// Decide from cores and cache freshness (the default).
    #[default]
    Auto,
    /// Always build both caches concurrently.
    Parallel,
    /// Build the symbol cache first, then the semantic cache.
    Sequential,
}

/// Smallest core count where `auto` prefers a concurrent build.
pub const AUTO_PARALLEL_CORES: usize = 4;

impl BuildStrategy {
    /// Parse the config-file spelling of a strategy.
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "parallel" => Some(Self::Parallel),
            "sequential" => Some(Self::Sequential),
            _ => None,
        }
    }

    /// The config-file spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Parallel => "parallel",
            Self::Sequential => "sequential",
        }
    }

    /// Whether both caches should be built at the same time.
    ///
    /// `cold` is the fraction of walked files the caches have not indexed yet;
    /// `cores` is the available parallelism.
    pub fn concurrent(self, cores: usize, cold: f64) -> bool {
        match self {
            Self::Parallel => true,
            Self::Sequential => false,
            Self::Auto => cores >= AUTO_PARALLEL_CORES && cold >= 0.3,
        }
    }
}

/// `[index]` — how the two caches are built together.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct IndexSettings {
    /// `auto` | `parallel` | `sequential`.
    pub build: String,
}

impl Default for IndexSettings {
    fn default() -> Self {
        Self {
            build: "auto".to_string(),
        }
    }
}

impl IndexSettings {
    /// Keys understood in `[index]` (used for typo warnings).
    pub const KNOWN_KEYS: &'static [&'static str] = &["build"];

    /// The parsed strategy, defaulting to `auto` for unusable values.
    pub fn strategy(&self) -> BuildStrategy {
        BuildStrategy::parse(&self.build).unwrap_or_default()
    }

    /// Validate the settings, returning a message the CLI can print.
    pub fn validate(&self) -> Result<()> {
        if BuildStrategy::parse(&self.build).is_none() {
            return Err(ConfigError::Value(format!(
                "index.build = {:?} is not one of auto|parallel|sequential",
                self.build
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_caches_are_on_by_default() {
        let repo_map = RepoMapSettings::default();
        let semantic = SemanticSettings::default();
        assert!(repo_map.enabled, "symbol cache is on unless disabled");
        assert!(semantic.enabled, "semantic cache is on unless disabled");
        assert_eq!(repo_map.map_tokens, DEFAULT_MAP_TOKENS);
        assert_eq!(repo_map.refresh_mode(), MapRefresh::Auto);
        assert!(repo_map.background);
        assert!(semantic.rerank);
    }

    #[test]
    fn settings_convert_to_cache_configs() {
        let repo_map = RepoMapSettings {
            map_tokens: 512,
            refresh: "always".to_string(),
            max_cache_mb: 64,
            ..RepoMapSettings::default()
        };
        let map = repo_map.map_config();
        assert_eq!(map.map_tokens, 512);
        assert_eq!(map.refresh, MapRefresh::Always);
        assert_eq!(repo_map.index_config().max_cache_mb, 64);

        let semantic = SemanticSettings {
            max_chunk_chars: 800,
            n_final: Some(5),
            min_score: 0.2,
            ..SemanticSettings::default()
        };
        let config = semantic.semantic_config();
        assert_eq!(config.max_chunk_chars, 800);
        assert_eq!(config.chunk_config().max_chars, 800);
        let retrieval = semantic.retrieval_config();
        assert_eq!(retrieval.n_final, Some(5));
        assert_eq!(
            retrieval.n_retrieve_for(100_000),
            10,
            "rerank doubles n_retrieve"
        );
        assert_eq!(retrieval.min_score, 0.2);
    }

    #[test]
    fn build_strategy_is_parsed_and_decided() {
        assert_eq!(
            BuildStrategy::parse("Parallel"),
            Some(BuildStrategy::Parallel)
        );
        assert_eq!(BuildStrategy::parse("nope"), None);
        assert_eq!(IndexSettings::default().strategy(), BuildStrategy::Auto);
        assert!(IndexSettings::default().validate().is_ok());
        let bad = IndexSettings {
            build: "sometimes".to_string(),
        };
        assert!(bad.validate().is_err());

        // `auto` needs both cores and a mostly-cold cache.
        let auto = BuildStrategy::Auto;
        assert!(auto.concurrent(8, 0.9));
        assert!(!auto.concurrent(8, 0.05), "warm runs stay sequential");
        assert!(!auto.concurrent(2, 0.9), "too few cores to split");
        assert!(BuildStrategy::Parallel.concurrent(1, 0.0));
        assert!(!BuildStrategy::Sequential.concurrent(64, 1.0));
    }

    #[test]
    fn invalid_values_are_rejected() {
        let bad_refresh = RepoMapSettings {
            refresh: "sometimes".to_string(),
            ..RepoMapSettings::default()
        };
        assert!(bad_refresh.validate().is_err());
        let bad_chunks = SemanticSettings {
            min_chunk_chars: 4000,
            ..SemanticSettings::default()
        };
        assert!(bad_chunks.validate().is_err());
        let bad_provider = EmbeddingSettings {
            provider: "openai".to_string(),
            ..EmbeddingSettings::default()
        };
        assert!(bad_provider.validate().is_err());
        assert!(EmbeddingSettings::default().validate().is_ok());
    }
}
