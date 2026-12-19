//! Config file discovery, layering and env overlays (CFG-01, CFG-02, CFG-06).
//!
//! Precedence, highest first:
//!
//! 1. CLI flags (applied by `neo-cli` after loading)
//! 2. environment (`NEO_<SECTION>__<KEY>`, see [`env_overlay`])
//! 3. project `.neollmagent/config.toml` (only when the folder is trusted)
//! 4. user `$XDG_CONFIG_HOME/neo/config.toml`
//! 5. managed `/etc/neo/managed.toml` (or `$NEO_MANAGED_CONFIG`)
//! 6. built-in defaults
//!
//! Layers are merged as `toml::Value` trees: tables merge recursively, scalars
//! and arrays replace, so a project config only has to name the keys it changes.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use crate::expand::Expander;
use crate::{Config, ConfigError, Result};

/// Directory holding NeoLLMAgent state inside a project.
pub const PROJECT_STATE_DIR: &str = neo_repomap::PROJECT_STATE_DIR;
/// Project-relative path of the config file.
pub const PROJECT_CONFIG: &str = ".neollmagent/config.toml";
/// Fallback project config at the repository root.
pub const PROJECT_CONFIG_ALT: &str = "neollmagent.toml";
/// JSON project config, accepted because editors complete it well (CFG-01).
pub const PROJECT_CONFIG_JSON: &str = ".neollmagent/config.json";
/// Fallback JSON project config at the repository root.
pub const PROJECT_CONFIG_ALT_JSON: &str = "neollmagent.json";
/// Prefix for environment overrides.
pub const ENV_PREFIX: &str = "NEO_";

/// The environment, captured once so that loading is testable.
#[derive(Clone, Debug, Default)]
pub struct Env {
    vars: HashMap<String, String>,
}

impl Env {
    /// Snapshot the process environment.
    pub fn process() -> Self {
        Self {
            vars: std::env::vars().collect(),
        }
    }

    /// Build from explicit pairs (tests).
    pub fn from_pairs<I, K, V>(pairs: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        Self {
            vars: pairs
                .into_iter()
                .map(|(key, value)| (key.into(), value.into()))
                .collect(),
        }
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.vars.get(key).map(String::as_str)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.vars
            .iter()
            .map(|(key, value)| (key.as_str(), value.as_str()))
    }
}

/// Where the config layers live.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfigPaths {
    /// `$NEO_CONFIG_DIR`, `$XDG_CONFIG_HOME/neo` or `~/.config/neo`.
    pub config_dir: PathBuf,
    /// `$NEO_DATA_DIR`, `$XDG_DATA_HOME/neo` or `~/.local/share/neo`.
    pub data_dir: PathBuf,
    /// Managed, operator-controlled defaults.
    pub managed: PathBuf,
    /// Project root being configured.
    pub root: PathBuf,
    /// `<root>/.neollmagent/config.toml` when it exists.
    pub project: Option<PathBuf>,
}

impl ConfigPaths {
    /// Resolve the paths for `root` from the process environment.
    pub fn discover(root: impl AsRef<Path>) -> Self {
        Self::with_env(root, &Env::process())
    }

    /// Resolve the paths for `root` from `env`.
    ///
    /// Platform differences are resolved from the environment rather than
    /// `cfg!(windows)` so the resolution stays testable on every host: an
    /// explicit `NEO_*_DIR` wins, then the XDG variables, then the Windows
    /// `%APPDATA%`/`%LOCALAPPDATA%` variables, then the XDG defaults under
    /// `$HOME` (or `%USERPROFILE%`).
    pub fn with_env(root: impl AsRef<Path>, env: &Env) -> Self {
        let root = root.as_ref().to_path_buf();
        let home = env
            .get("HOME")
            .or_else(|| env.get("USERPROFILE"))
            .map(PathBuf::from);

        let config_dir = env
            .get("NEO_CONFIG_DIR")
            .map(PathBuf::from)
            .or_else(|| {
                env.get("XDG_CONFIG_HOME")
                    .map(|dir| PathBuf::from(dir).join("neo"))
            })
            .or_else(|| env.get("APPDATA").map(|dir| PathBuf::from(dir).join("neo")))
            .or_else(|| home.as_ref().map(|home| home.join(".config/neo")))
            .unwrap_or_else(|| PathBuf::from(".config/neo"));

        let data_dir = env
            .get("NEO_DATA_DIR")
            .map(PathBuf::from)
            .or_else(|| {
                env.get("XDG_DATA_HOME")
                    .map(|dir| PathBuf::from(dir).join("neo"))
            })
            .or_else(|| {
                env.get("LOCALAPPDATA")
                    .map(|dir| PathBuf::from(dir).join("neo"))
            })
            .or_else(|| home.as_ref().map(|home| home.join(".local/share/neo")))
            .unwrap_or_else(|| PathBuf::from(".local/share/neo"));

        let managed = env
            .get("NEO_MANAGED_CONFIG")
            .map(PathBuf::from)
            .or_else(|| {
                env.get("PROGRAMDATA")
                    .map(|dir| PathBuf::from(dir).join("neo/managed.toml"))
            })
            .unwrap_or_else(|| PathBuf::from("/etc/neo/managed.toml"));

        let project = [
            PROJECT_CONFIG,
            PROJECT_CONFIG_ALT,
            PROJECT_CONFIG_JSON,
            PROJECT_CONFIG_ALT_JSON,
        ]
        .iter()
        .map(|rel| root.join(rel))
        .find(|path| path.is_file());

        Self {
            config_dir,
            data_dir,
            managed,
            root,
            project,
        }
    }

    /// `$XDG_CONFIG_HOME/neo/config.toml`, or `config.json` when only that exists.
    pub fn user_config(&self) -> PathBuf {
        let toml = self.config_dir.join("config.toml");
        if toml.is_file() {
            return toml;
        }
        let json = self.config_dir.join("config.json");
        if json.is_file() { json } else { toml }
    }

    /// The project config path, whether or not it exists yet.
    pub fn project_config(&self) -> PathBuf {
        self.project
            .clone()
            .unwrap_or_else(|| self.root.join(PROJECT_CONFIG))
    }
}

/// Inputs that are not read from the environment.
#[derive(Clone, Debug, Default)]
pub struct LoadOptions {
    /// Apply the project layer (only when the folder is trusted).
    pub project_trusted: bool,
    /// Named profile (`[profiles.<name>]`, CFG-03).
    pub profile: Option<String>,
    /// Skip environment overrides (used by `neo config show --no-env`).
    pub ignore_env: bool,
}

/// A loaded configuration plus where it came from.
#[derive(Clone, Debug)]
pub struct LoadedConfig {
    pub config: Config,
    /// Layers that were applied, lowest first.
    pub sources: Vec<PathBuf>,
    /// Non-fatal problems: unknown keys, unreadable optional layers.
    pub warnings: Vec<String>,
}

impl LoadedConfig {
    /// Load using the process environment.
    pub fn load(paths: &ConfigPaths, options: &LoadOptions) -> Result<Self> {
        Self::load_with_env(paths, options, &Env::process())
    }

    /// Load using `env` instead of the process environment.
    pub fn load_with_env(paths: &ConfigPaths, options: &LoadOptions, env: &Env) -> Result<Self> {
        let mut merged = toml::Value::try_from(Config::default())
            .map_err(|error| ConfigError::Value(error.to_string()))?;
        let mut sources = Vec::new();
        let mut warnings = Vec::new();

        let mut stack: Vec<(PathBuf, bool)> =
            vec![(paths.managed.clone(), false), (paths.user_config(), false)];
        if let Some(project) = paths.project.clone() {
            stack.push((project, true));
        }

        for (path, is_project) in stack {
            if !path.is_file() {
                continue;
            }
            let trusted = !is_project || options.project_trusted;
            if !trusted {
                warnings.push(format!(
                    "ignoring {} (folder is not trusted; pass --trust-project)",
                    path.display()
                ));
                continue;
            }
            match read_layer(&path) {
                Ok(mut value) => {
                    let base = path.parent().unwrap_or(Path::new("."));
                    warnings.extend(Expander::new(env, trusted, base).expand_tree(&mut value));
                    merge(&mut merged, value);
                    sources.push(path);
                }
                Err(error) => warnings.push(error.to_string()),
            }
        }

        if let Some(profile) = options.profile.as_deref() {
            let table = merged
                .get("profiles")
                .and_then(|profiles| profiles.get(profile))
                .cloned();
            match table {
                Some(table) => merge(&mut merged, table),
                None => {
                    return Err(ConfigError::Value(format!(
                        "profile {profile:?} is not defined in any config file"
                    )));
                }
            }
        }

        if !options.ignore_env {
            let overlay = env_overlay(env);
            warnings.extend(unknown_keys(&overlay, true));
            merge(&mut merged, overlay);
        }

        warnings.extend(unknown_keys(&merged, false));
        let config: Config = merged.try_into().map_err(|error: toml::de::Error| {
            ConfigError::Value(format!("invalid configuration: {error}"))
        })?;
        config.validate()?;

        Ok(Self {
            config,
            sources,
            warnings,
        })
    }
}

fn read_layer(path: &Path) -> Result<toml::Value> {
    let text = std::fs::read_to_string(path).map_err(|error| ConfigError::Io {
        path: path.to_path_buf(),
        source: error,
    })?;
    let is_json = path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"));
    if is_json {
        let json: serde_json::Value = serde_json::from_str(&text).map_err(|error| {
            ConfigError::Value(format!("{}: invalid JSON: {error}", path.display()))
        })?;
        return json_to_toml(json)
            .map_err(|error| ConfigError::Value(format!("{}: {error}", path.display())));
    }
    text.parse::<toml::Value>()
        .map_err(|error| ConfigError::Toml {
            path: path.to_path_buf(),
            source: Box::new(error),
        })
}

/// Convert parsed JSON into a TOML tree so both formats share one merge path.
fn json_to_toml(value: serde_json::Value) -> std::result::Result<toml::Value, String> {
    match value {
        serde_json::Value::Null => Ok(toml::Value::String(String::new())),
        serde_json::Value::Bool(inner) => Ok(toml::Value::Boolean(inner)),
        serde_json::Value::Number(number) => {
            if let Some(int) = number.as_i64() {
                Ok(toml::Value::Integer(int))
            } else if let Some(float) = number.as_f64() {
                Ok(toml::Value::Float(float))
            } else {
                Err(format!("cannot represent JSON number {number} in TOML"))
            }
        }
        serde_json::Value::String(text) => Ok(toml::Value::String(text)),
        serde_json::Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(json_to_toml(item)?);
            }
            Ok(toml::Value::Array(out))
        }
        serde_json::Value::Object(table) => {
            let mut out = toml::map::Map::new();
            for (key, item) in table {
                out.insert(key, json_to_toml(item)?);
            }
            Ok(toml::Value::Table(out))
        }
    }
}

/// Deep-merge `overlay` into `base`: tables merge, everything else replaces.
pub fn merge(base: &mut toml::Value, overlay: toml::Value) {
    match (base, overlay) {
        (toml::Value::Table(base), toml::Value::Table(overlay)) => {
            for (key, value) in overlay {
                match base.get_mut(&key) {
                    Some(existing) => merge(existing, value),
                    None => {
                        base.insert(key, value);
                    }
                }
            }
        }
        (base, overlay) => *base = overlay,
    }
}

/// Build a layer from `NEO_<SECTION>__<KEY>` variables.
///
/// Example: `NEO_SEMANTIC__ENABLED=false`, `NEO_REPO_MAP__MAP_TOKENS=2048`.
/// Values are parsed as TOML scalars, falling back to strings, so booleans and
/// numbers behave as expected and `provider=hash` may be written bare.
pub fn env_overlay(env: &Env) -> toml::Value {
    let mut root = toml::map::Map::new();
    for (key, value) in env.iter() {
        let Some(rest) = key.strip_prefix(ENV_PREFIX) else {
            continue;
        };
        let Some((section, name)) = rest.split_once("__") else {
            continue;
        };
        let section = section.to_ascii_lowercase();
        let name = name.to_ascii_lowercase();
        if section.is_empty() || name.is_empty() {
            continue;
        }
        let parsed = parse_scalar(value);
        let table = root
            .entry(section)
            .or_insert_with(|| toml::Value::Table(toml::map::Map::new()));
        if let toml::Value::Table(table) = table {
            table.insert(name, parsed);
        }
    }
    toml::Value::Table(root)
}

/// Parse an env value as a TOML scalar: booleans and numbers stay typed,
/// everything else becomes a string.
fn parse_scalar(value: &str) -> toml::Value {
    let trimmed = value.trim();
    match trimmed {
        "true" => return toml::Value::Boolean(true),
        "false" => return toml::Value::Boolean(false),
        _ => {}
    }
    if let Ok(int) = trimmed.parse::<i64>() {
        return toml::Value::Integer(int);
    }
    if let Ok(float) = trimmed.parse::<f64>() {
        return toml::Value::Float(float);
    }
    let unquoted = trimmed
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
        .unwrap_or(trimmed);
    toml::Value::String(unquoted.to_string())
}

/// Report keys inside our tables that the loader does not understand.
pub fn unknown_keys(value: &toml::Value, from_env: bool) -> Vec<String> {
    let mut warnings = Vec::new();
    for (section, known) in [
        ("repo_map", crate::settings::RepoMapSettings::KNOWN_KEYS),
        ("semantic", crate::settings::SemanticSettings::KNOWN_KEYS),
        ("embeddings", crate::settings::EmbeddingSettings::KNOWN_KEYS),
        ("index", crate::settings::IndexSettings::KNOWN_KEYS),
    ] {
        let Some(toml::Value::Table(table)) = value.get(section) else {
            continue;
        };
        for key in table.keys() {
            if !known.contains(&key.as_str()) {
                let origin = if from_env {
                    "environment"
                } else {
                    "config file"
                };
                warnings.push(format!("unknown key {origin}: {section}.{key}"));
            }
        }
    }
    warnings
}

/// Config tables this build understands.
pub fn known_sections() -> BTreeSet<&'static str> {
    [
        "repo_map",
        "semantic",
        "embeddings",
        "index",
        "env",
        "profiles",
    ]
    .into_iter()
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty() -> Env {
        Env::default()
    }

    #[test]
    fn missing_files_fall_back_to_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let paths = ConfigPaths::with_env(dir.path(), &empty());
        let loaded =
            LoadedConfig::load_with_env(&paths, &LoadOptions::default(), &empty()).unwrap();
        assert!(loaded.config.repo_map.enabled);
        assert!(loaded.config.semantic.enabled);
        assert!(loaded.sources.is_empty());
    }

    #[test]
    fn resolves_platform_directories_from_the_environment() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("project");

        let xdg = Env::from_pairs([
            ("HOME", "/home/dev".to_string()),
            ("XDG_CONFIG_HOME", "/home/dev/.cfg".to_string()),
            ("XDG_DATA_HOME", "/home/dev/.data".to_string()),
        ]);
        let paths = ConfigPaths::with_env(&root, &xdg);
        assert_eq!(paths.config_dir, PathBuf::from("/home/dev/.cfg/neo"));
        assert_eq!(paths.data_dir, PathBuf::from("/home/dev/.data/neo"));
        assert_eq!(paths.managed, PathBuf::from("/etc/neo/managed.toml"));

        // Windows has no HOME/XDG; the roaming profile wins and PROGRAMDATA
        // supplies the operator-managed defaults.
        let windows = Env::from_pairs([
            ("USERPROFILE", r"C:\Users\dev".to_string()),
            ("APPDATA", r"C:\Users\dev\AppData\Roaming".to_string()),
            ("LOCALAPPDATA", r"C:\Users\dev\AppData\Local".to_string()),
            ("PROGRAMDATA", r"C:\ProgramData".to_string()),
        ]);
        let paths = ConfigPaths::with_env(&root, &windows);
        assert_eq!(
            paths.config_dir,
            PathBuf::from(r"C:\Users\dev\AppData\Roaming").join("neo")
        );
        assert_eq!(
            paths.data_dir,
            PathBuf::from(r"C:\Users\dev\AppData\Local").join("neo")
        );
        assert_eq!(
            paths.managed,
            PathBuf::from(r"C:\ProgramData")
                .join("neo")
                .join("managed.toml")
        );

        // `NEO_CONFIG_DIR` still wins over every platform default.
        let overridden = Env::from_pairs([
            ("APPDATA", r"C:\Users\dev\AppData\Roaming".to_string()),
            ("NEO_CONFIG_DIR", "/opt/neo".to_string()),
        ]);
        let paths = ConfigPaths::with_env(&root, &overridden);
        assert_eq!(paths.config_dir, PathBuf::from("/opt/neo"));
    }

    #[test]
    fn project_overrides_user_and_keeps_other_keys() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("home");
        let project = dir.path().join("project");
        std::fs::create_dir_all(home.join(".config/neo")).unwrap();
        std::fs::create_dir_all(project.join(".neollmagent")).unwrap();

        std::fs::write(
            home.join(".config/neo/config.toml"),
            "[repo_map]\nmap_tokens = 512\n\n[semantic]\nenabled = false\n",
        )
        .unwrap();
        std::fs::write(
            project.join(".neollmagent/config.toml"),
            "[repo_map]\nmap_tokens = 2048\n",
        )
        .unwrap();

        let env = Env::from_pairs([("HOME", home.to_string_lossy().to_string())]);
        let paths = ConfigPaths::with_env(&project, &env);
        let loaded = LoadedConfig::load_with_env(
            &paths,
            &LoadOptions {
                project_trusted: true,
                ..LoadOptions::default()
            },
            &env,
        )
        .unwrap();

        assert_eq!(loaded.config.repo_map.map_tokens, 2048, "project wins");
        assert!(!loaded.config.semantic.enabled, "user layer kept");
        assert_eq!(loaded.config.repo_map.max_cache_mb, 256, "defaults kept");
        assert_eq!(loaded.sources.len(), 2);
    }

    #[test]
    fn untrusted_projects_are_not_loaded() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join(".neollmagent")).unwrap();
        std::fs::write(
            dir.path().join(".neollmagent/config.toml"),
            "[semantic]\nenabled = false\n",
        )
        .unwrap();
        let paths = ConfigPaths::with_env(dir.path(), &empty());
        let loaded =
            LoadedConfig::load_with_env(&paths, &LoadOptions::default(), &empty()).unwrap();
        assert!(loaded.config.semantic.enabled);
        assert!(loaded.warnings.iter().any(|w| w.contains("not trusted")));
    }

    #[test]
    fn env_overrides_the_files() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join(".neollmagent")).unwrap();
        std::fs::write(
            dir.path().join(".neollmagent/config.toml"),
            "[semantic]\nenabled = true\n",
        )
        .unwrap();
        let env = Env::from_pairs([
            ("NEO_SEMANTIC__ENABLED", "false"),
            ("NEO_EMBEDDINGS__PROVIDER", "hash"),
        ]);
        let paths = ConfigPaths::with_env(dir.path(), &env);
        let loaded = LoadedConfig::load_with_env(
            &paths,
            &LoadOptions {
                project_trusted: true,
                ..LoadOptions::default()
            },
            &env,
        )
        .unwrap();
        assert!(!loaded.config.semantic.enabled, "env beats the file");
        assert_eq!(loaded.config.embeddings.provider, "hash");
    }

    #[test]
    fn env_can_be_skipped() {
        let dir = tempfile::tempdir().unwrap();
        let env = Env::from_pairs([("NEO_SEMANTIC__ENABLED", "false")]);
        let paths = ConfigPaths::with_env(dir.path(), &env);
        let loaded = LoadedConfig::load_with_env(
            &paths,
            &LoadOptions {
                ignore_env: true,
                ..LoadOptions::default()
            },
            &env,
        )
        .unwrap();
        assert!(loaded.config.semantic.enabled);
    }

    #[test]
    fn profiles_are_merged_over_the_base() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join(".neollmagent")).unwrap();
        std::fs::write(
            dir.path().join(".neollmagent/config.toml"),
            "[repo_map]\nmap_tokens = 1024\n\n[profiles.big.repo_map]\nmap_tokens = 4096\n",
        )
        .unwrap();
        let paths = ConfigPaths::with_env(dir.path(), &empty());
        let loaded = LoadedConfig::load_with_env(
            &paths,
            &LoadOptions {
                project_trusted: true,
                profile: Some("big".to_string()),
                ..LoadOptions::default()
            },
            &empty(),
        )
        .unwrap();
        assert_eq!(loaded.config.repo_map.map_tokens, 4096);
        assert!(loaded.config.semantic.enabled);
    }

    #[test]
    fn unknown_keys_are_reported() {
        let value: toml::Value = "[repo_map]\nmap_token = 1\n".parse().unwrap();
        let warnings = unknown_keys(&value, false);
        assert_eq!(
            warnings,
            vec!["unknown key config file: repo_map.map_token"]
        );
    }

    #[test]
    fn env_overlay_parses_scalars() {
        let env = Env::from_pairs([
            ("NEO_REPO_MAP__MAP_TOKENS", "2048"),
            ("NEO_SEMANTIC__ENABLED", "false"),
            ("NEO_EMBEDDINGS__PROVIDER", "hash"),
            ("UNRELATED", "1"),
        ]);
        let overlay = env_overlay(&env);
        assert_eq!(overlay["repo_map"]["map_tokens"].as_integer(), Some(2048));
        assert_eq!(overlay["semantic"]["enabled"].as_bool(), Some(false));
        assert_eq!(
            overlay["embeddings"]["provider"].as_str(),
            Some("hash"),
            "bare words become strings"
        );
        assert!(overlay.get("unrelated").is_none());
    }
}
