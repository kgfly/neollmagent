//! Opening the project: config layers plus the two code caches.
//!
//! `neo` keeps the symbol cache and the semantic cache open at the
//! same time. Both are enabled by default and can be switched off from
//! `.neollmagent/config.toml`, from `NEO_*` env vars, or from the CLI flags
//! `--no-symbol-cache` / `--no-semantic-cache`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};

use neo_config::{Config, ConfigPaths, LoadOptions, LoadedConfig, RepoMapSettings};
use neo_repomap::index::SymbolIndex;
use neo_repomap::mapper::{MapRefresh, RepoMapper};
use neo_semantic::SemanticIndex;

/// CLI flags that override the config file (highest precedence, CFG-02).
#[derive(Clone, Debug, Default)]
pub struct Overrides {
    pub trust_project: bool,
    pub profile: Option<String>,
    pub ignore_env: bool,
    pub disable_symbol_cache: bool,
    pub disable_semantic_cache: bool,
    pub map_tokens: Option<usize>,
    pub map_refresh: Option<MapRefresh>,
    pub multiplier_no_files: Option<usize>,
    pub build: Option<neo_config::BuildStrategy>,
}

/// A project opened for a command.
pub struct Workspace {
    pub root: PathBuf,
    pub paths: ConfigPaths,
    pub config: Config,
    /// Config files that were applied, lowest precedence first.
    pub sources: Vec<PathBuf>,
    /// Warnings produced while loading config.
    pub warnings: Vec<String>,
    /// Symbol cache, when enabled.
    pub index: Option<Arc<SymbolIndex>>,
    /// Ranked repository map, when enabled.
    pub mapper: Option<Arc<RepoMapper>>,
    /// Semantic cache, when enabled.
    pub semantic: Option<SemanticIndex>,
}

impl Workspace {
    /// Open `root` (default: the current directory) using the layered config.
    pub fn open(root: Option<PathBuf>, overrides: &Overrides) -> Result<Self> {
        let root = match root {
            Some(root) => root,
            None => std::env::current_dir().context("cannot determine the current directory")?,
        };
        let root = root
            .canonicalize()
            .with_context(|| format!("cannot resolve {}", root.display()))?;
        if !root.is_dir() {
            anyhow::bail!("{} is not a directory", root.display());
        }

        let paths = ConfigPaths::discover(&root);
        let loaded = LoadedConfig::load(
            &paths,
            &LoadOptions {
                project_trusted: overrides.trust_project,
                profile: overrides.profile.clone(),
                ignore_env: overrides.ignore_env,
            },
        )
        .context("cannot load the configuration")?;

        let mut config = loaded.config;
        apply_overrides(&mut config.repo_map, overrides);
        if let Some(build) = overrides.build {
            config.index.build = build.as_str().to_string();
        }
        let mut warnings = loaded.warnings;
        if overrides.disable_symbol_cache {
            config.repo_map.enabled = false;
        }
        if overrides.disable_semantic_cache {
            config.semantic.enabled = false;
        }
        if !config.symbol_cache_enabled() && !config.semantic_cache_enabled() {
            warnings.push("both code caches are disabled; nothing will be indexed".to_string());
        }

        let index = if config.symbol_cache_enabled() {
            Some(Arc::new(SymbolIndex::open(&root).with_context(|| {
                format!("cannot open {}", root.display())
            })?))
        } else {
            None
        };

        let mapper = match &index {
            Some(index) if config.repo_map_enabled() => Some(Arc::new(RepoMapper::new(
                Arc::clone(index),
                config.repo_map.map_config(),
            ))),
            _ => None,
        };

        let semantic = if config.semantic_cache_enabled() {
            let embedder = config.embeddings.embedder()?;
            Some(
                SemanticIndex::open(&root, embedder, config.semantic.semantic_config())
                    .context("cannot open the semantic index")?,
            )
        } else {
            None
        };

        Ok(Self {
            root,
            paths,
            config,
            sources: loaded.sources,
            warnings,
            index,
            mapper,
            semantic,
        })
    }

    /// The symbol index, or an error explaining how to enable it.
    pub fn index(&self) -> Result<&Arc<SymbolIndex>> {
        self.index.as_ref().ok_or_else(|| {
            anyhow::anyhow!("the symbol cache is disabled ([repo_map] enabled = false)")
        })
    }

    /// The mapper, or an error explaining how to enable it.
    pub fn mapper(&self) -> Result<&Arc<RepoMapper>> {
        self.mapper.as_ref().ok_or_else(|| {
            anyhow::anyhow!(
                "the repository map is disabled (enable the symbol cache and set \
                 repo_map.map_tokens > 0)"
            )
        })
    }

    /// The semantic index, or an error explaining how to enable it.
    pub fn semantic(&self) -> Result<&SemanticIndex> {
        self.semantic.as_ref().ok_or_else(|| {
            anyhow::anyhow!("the semantic cache is disabled ([semantic] enabled = false)")
        })
    }

    /// How both caches should be built for this project.
    pub fn build_strategy(&self) -> neo_config::BuildStrategy {
        self.config.index.strategy()
    }

    /// Path of the symbol database.
    pub fn symbol_db(&self) -> PathBuf {
        neo_repomap::tags_db_path(&self.root)
    }

    /// Path of the semantic database.
    pub fn semantic_db(&self) -> PathBuf {
        neo_repomap::index_dir(&self.root).join(neo_semantic::DB_NAME)
    }

    /// Lazily create the project config file, returning its path.
    pub fn ensure_project_config(&self) -> Result<(PathBuf, bool)> {
        let path = self.paths.project_config();
        if path.exists() {
            return Ok((path, false));
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("cannot create {}", parent.display()))?;
        }
        std::fs::write(&path, neo_config::CONFIG_TEMPLATE)
            .with_context(|| format!("cannot write {}", path.display()))?;
        Ok((path, true))
    }

    /// True when `path` is inside the project root.
    pub fn is_inside(&self, path: &Path) -> bool {
        path.starts_with(&self.root)
    }
}

fn apply_overrides(repo_map: &mut RepoMapSettings, overrides: &Overrides) {
    if let Some(tokens) = overrides.map_tokens {
        repo_map.map_tokens = tokens;
    }
    if let Some(refresh) = overrides.map_refresh {
        repo_map.refresh = refresh_name(refresh).to_string();
    }
    if let Some(multiplier) = overrides.multiplier_no_files {
        repo_map.multiplier_no_files = multiplier;
    }
}

fn refresh_name(refresh: MapRefresh) -> &'static str {
    match refresh {
        MapRefresh::Always => "always",
        MapRefresh::Files => "files",
        MapRefresh::Auto => "auto",
        MapRefresh::Manual => "manual",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn workspace(dir: &Path) -> Workspace {
        Workspace::open(Some(dir.to_path_buf()), &Overrides::default()).unwrap()
    }

    #[test]
    fn opens_both_caches_by_default() {
        let dir = tempfile::tempdir().unwrap();
        let workspace = workspace(dir.path());
        assert!(workspace.index.is_some(), "symbol cache open");
        assert!(workspace.mapper.is_some(), "map available");
        assert!(workspace.semantic.is_some(), "semantic cache open");
        assert!(workspace.symbol_db().exists());
        assert!(workspace.semantic_db().exists());
    }

    #[test]
    fn cli_flags_disable_each_cache() {
        let dir = tempfile::tempdir().unwrap();
        let workspace = Workspace::open(
            Some(dir.path().to_path_buf()),
            &Overrides {
                disable_semantic_cache: true,
                ..Overrides::default()
            },
        )
        .unwrap();
        assert!(workspace.index.is_some());
        assert!(workspace.semantic.is_none());
        assert!(workspace.semantic().is_err());

        let workspace = Workspace::open(
            Some(dir.path().to_path_buf()),
            &Overrides {
                disable_symbol_cache: true,
                ..Overrides::default()
            },
        )
        .unwrap();
        assert!(workspace.index.is_none());
        assert!(workspace.semantic.is_some());
        assert!(workspace.index().is_err());
    }

    #[test]
    fn map_flags_override_the_config() {
        let dir = tempfile::tempdir().unwrap();
        let workspace = Workspace::open(
            Some(dir.path().to_path_buf()),
            &Overrides {
                map_tokens: Some(256),
                map_refresh: Some(MapRefresh::Always),
                multiplier_no_files: Some(3),
                ..Overrides::default()
            },
        )
        .unwrap();
        assert_eq!(workspace.config.repo_map.map_tokens, 256);
        assert_eq!(workspace.config.repo_map.refresh, "always");
        assert_eq!(workspace.config.repo_map.multiplier_no_files, 3);
        assert_eq!(workspace.mapper.unwrap().config().map_tokens, 256);
    }

    #[test]
    fn project_config_file_is_discovered_when_trusted() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join(".neollmagent")).unwrap();
        std::fs::write(
            dir.path().join(".neollmagent/config.toml"),
            "[semantic]\nenabled = false\n",
        )
        .unwrap();
        let workspace = Workspace::open(
            Some(dir.path().to_path_buf()),
            &Overrides {
                trust_project: true,
                ignore_env: true,
                ..Overrides::default()
            },
        )
        .unwrap();
        assert!(workspace.semantic.is_none());
        assert_eq!(workspace.sources.len(), 1);
    }
}
