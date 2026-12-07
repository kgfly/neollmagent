//! Repository-map assembly: ranking, binary-search token fitting, and
//! tree-context rendering.
//!
//! The mapper owns a small in-memory cache so that repeated turns on an
//! unchanged repository do not re-rank or re-render anything.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::error::Result;
use crate::important::filter_important_files;
use crate::index::SymbolIndex;
use crate::languages;
use crate::ranking::{self, RankInputs, RankedEntry};
use crate::tokens::count_tokens;
use crate::tree_context::{TreeContext, TreeContextOptions};
use crate::walker;

/// Default map budget in tokens (`[repo_map] map_tokens`).
pub const DEFAULT_MAP_TOKENS: usize = 1024;
/// Default multiplier applied when no files are in the chat.
pub const DEFAULT_MULTIPLIER_NO_FILES: usize = 2;
/// Context-window padding kept free when growing the no-files map.
const CONTEXT_PADDING: usize = 4096;
/// Relative token error accepted when fitting the map to the budget.
const OK_ERR: f64 = 0.15;
/// Maximum length of a rendered line; guards against minified files.
const MAX_LINE_LEN: usize = 100;

/// When the repository map may be rebuilt.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MapRefresh {
    /// Rebuild on every request.
    Always,
    /// Rebuild when the symbol index changed (the default; no file mtimes are
    /// re-read here).
    Files,
    /// Reuse a cached map unless building it takes longer than a second.
    #[default]
    Auto,
    /// Only rebuild when explicitly asked to.
    Manual,
}

impl MapRefresh {
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "always" => Some(Self::Always),
            "files" | "changed" => Some(Self::Files),
            "auto" => Some(Self::Auto),
            "manual" | "never" => Some(Self::Manual),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Always => "always",
            Self::Files => "files",
            Self::Auto => "auto",
            Self::Manual => "manual",
        }
    }
}

/// Repository-map settings (`[repo_map]` in the config file).
#[derive(Clone, Debug)]
pub struct MapConfig {
    /// Token budget for the map. `0` disables the map entirely.
    pub map_tokens: usize,
    /// Budget multiplier used when the chat is empty.
    pub multiplier_no_files: usize,
    /// Model context window, used to cap the no-files budget.
    pub max_context_window: Option<usize>,
    /// Optional prefix such as `"Here are summaries of some files present in
    /// my repository. Use this as a guide...{other}\n\n"`.
    pub repo_content_prefix: Option<String>,
    /// Refresh policy.
    pub refresh: MapRefresh,
}

impl Default for MapConfig {
    fn default() -> Self {
        Self {
            map_tokens: DEFAULT_MAP_TOKENS,
            multiplier_no_files: DEFAULT_MULTIPLIER_NO_FILES,
            max_context_window: None,
            repo_content_prefix: None,
            refresh: MapRefresh::default(),
        }
    }
}

impl MapConfig {
    pub fn disabled(map_tokens: usize) -> bool {
        map_tokens == 0
    }
}

/// What the caller wants the map to focus on.
#[derive(Clone, Debug, Default)]
pub struct MapRequest {
    /// Files being edited / in the conversation.
    pub chat_files: Vec<String>,
    /// Candidate files; empty means "every file in the index".
    pub other_files: Vec<String>,
    pub mentioned_fnames: Vec<String>,
    pub mentioned_idents: Vec<String>,
    /// Bypass the cache.
    pub force_refresh: bool,
}

impl MapRequest {
    pub fn with_chat(files: impl IntoIterator<Item = String>) -> Self {
        Self {
            chat_files: files.into_iter().collect(),
            ..Self::default()
        }
    }
}

/// A rendered repository map.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RenderedMap {
    /// Map text including the configured prefix, ready for the prompt.
    pub text: String,
    /// reference token estimate for `text`.
    pub tokens: usize,
    /// Number of ranked entries the map was built from.
    pub entries: usize,
    /// Whether the budget forced part of the ranked list to be dropped.
    pub partial: bool,
    /// Whether the result came from the in-memory cache.
    pub cached: bool,
    /// Effective token budget used for this build, which is larger than
    /// `map_tokens` when the chat has no files (`multiplier_no_files`).
    pub budget: usize,
}

impl RenderedMap {
    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }
}

/// Timing/statistics for the most recent build.
#[derive(Clone, Copy, Debug, Default)]
pub struct MapStats {
    pub entries: usize,
    pub shown: usize,
    pub tokens: usize,
    pub duration: Duration,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct MapKey {
    chat: Vec<String>,
    other: Vec<String>,
    max_tokens: usize,
    generation: u64,
    mentions: Option<(Vec<String>, Vec<String>)>,
}

#[derive(Default)]
struct MapperState {
    map_cache: HashMap<MapKey, RenderedMap>,
    last_map: Option<RenderedMap>,
    last_duration: Option<Duration>,
    stats: Option<MapStats>,
    /// `rel_path -> (mtime_ns, context)`; the context is reused across renders.
    contexts: HashMap<String, (u64, TreeContext)>,
    /// `(rel_path, sorted lois, mtime_ns) -> rendered excerpt`.
    excerpts: HashMap<(String, Vec<u32>, u64), String>,
}

/// Builds repository maps from a [`SymbolIndex`].
pub struct RepoMapper {
    index: Arc<SymbolIndex>,
    config: MapConfig,
    state: Mutex<MapperState>,
}

impl std::fmt::Debug for RepoMapper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RepoMapper")
            .field("config", &self.config)
            .field("index", &self.index.db_path())
            .finish()
    }
}

impl RepoMapper {
    pub fn new(index: Arc<SymbolIndex>, config: MapConfig) -> Self {
        Self {
            index,
            config,
            state: Mutex::new(MapperState::default()),
        }
    }

    pub fn config(&self) -> &MapConfig {
        &self.config
    }

    pub fn config_mut(&mut self) -> &mut MapConfig {
        &mut self.config
    }

    pub fn index(&self) -> &Arc<SymbolIndex> {
        &self.index
    }

    pub fn set_refresh(&mut self, refresh: MapRefresh) {
        self.config.refresh = refresh;
    }

    /// Drop cached maps and rendered excerpts, e.g. after the index changed.
    pub fn invalidate(&self) {
        let mut state = self.state.lock().unwrap();
        state.map_cache.clear();
        state.excerpts.clear();
        state.contexts.clear();
    }

    /// The map rendered by the previous call, if any.
    pub fn last_map(&self) -> Option<RenderedMap> {
        self.state.lock().unwrap().last_map.clone()
    }

    pub fn stats(&self) -> Option<MapStats> {
        self.state.lock().unwrap().stats
    }

    /// Effective token budget for this request.
    pub fn budget(&self, chat_files: &[String]) -> usize {
        if self.config.map_tokens == 0 {
            return 0;
        }
        if chat_files.is_empty() {
            if let Some(window) = self.config.max_context_window {
                let target = self
                    .config
                    .map_tokens
                    .saturating_mul(self.config.multiplier_no_files)
                    .min(window.saturating_sub(CONTEXT_PADDING));
                return target;
            }
            return self
                .config
                .map_tokens
                .saturating_mul(self.config.multiplier_no_files);
        }
        self.config.map_tokens
    }

    /// Build (or reuse) the repository map for `request`.
    pub fn build(&self, request: &MapRequest) -> Result<RenderedMap> {
        let budget = self.budget(&request.chat_files);
        if budget == 0 {
            return Ok(RenderedMap::default());
        }

        let mut chat: Vec<String> = request.chat_files.clone();
        chat.sort();
        chat.dedup();
        let mut other: Vec<String> = if request.other_files.is_empty() {
            self.index.paths()?
        } else {
            request.other_files.clone()
        };
        other.sort();
        other.dedup();

        let mut mentions_fnames: Vec<String> = request.mentioned_fnames.clone();
        let mut mentions_idents: Vec<String> = request.mentioned_idents.clone();
        if mentions_idents.is_empty() && !mentions_fnames.is_empty() {
            mentions_idents = mentions_fnames
                .iter()
                .flat_map(|text| ranking::mentioned_idents(text))
                .collect();
        }
        mentions_fnames.sort();
        mentions_fnames.dedup();
        mentions_idents.sort();
        mentions_idents.dedup();

        let key = MapKey {
            chat: chat.clone(),
            other: other.clone(),
            max_tokens: budget,
            generation: self.index.generation(),
            mentions: if self.config.refresh == MapRefresh::Auto {
                Some((mentions_fnames.clone(), mentions_idents.clone()))
            } else {
                None
            },
        };

        let (usecache, manual_hit) = {
            let state = self.state.lock().unwrap();
            match self.config.refresh {
                MapRefresh::Manual => (false, state.last_map.clone()),
                MapRefresh::Always => (false, None),
                MapRefresh::Files => (true, None),
                MapRefresh::Auto => (
                    state
                        .last_duration
                        .is_some_and(|d| d > Duration::from_secs(1)),
                    None,
                ),
            }
        };
        if !request.force_refresh {
            if let Some(map) = manual_hit {
                return Ok(map);
            }
            if usecache && let Some(map) = self.state.lock().unwrap().map_cache.get(&key).cloned() {
                let mut map = map;
                map.cached = true;
                return Ok(map);
            }
        }

        let started = Instant::now();
        let TextOutcome {
            body,
            entries,
            shown,
        } = self.build_uncached(&chat, &other, budget, &mentions_fnames, &mentions_idents)?;
        let duration = started.elapsed();
        let partial = shown < entries;

        let mut text = String::new();
        if let Some(prefix) = &self.config.repo_content_prefix {
            let other_word = if chat.is_empty() { "" } else { "other " };
            text.push_str(&prefix.replace("{other}", other_word));
        }
        let body_tokens = count_tokens(&body);
        text.push_str(&body);

        let rendered = RenderedMap {
            tokens: count_tokens(&text).max(body_tokens),
            text,
            entries,
            partial,
            cached: false,
            budget,
        };

        let mut state = self.state.lock().unwrap();
        state.last_map = Some(rendered.clone());
        state.last_duration = Some(duration);
        state.stats = Some(MapStats {
            entries,
            shown,
            tokens: rendered.tokens,
            duration,
        });
        if state.map_cache.len() > 64 {
            state.map_cache.clear();
        }
        state.map_cache.insert(key, rendered.clone());
        Ok(rendered)
    }

    /// Render a map without consulting the cache.
    fn build_uncached(
        &self,
        chat: &[String],
        other: &[String],
        budget: usize,
        mentioned_fnames: &[String],
        mentioned_idents: &[String],
    ) -> Result<TextOutcome> {
        if other.is_empty() && chat.is_empty() {
            return Ok(TextOutcome::default());
        }
        let inputs = RankInputs {
            chat_files: chat.to_vec(),
            other_files: other.to_vec(),
            mentioned_fnames: mentioned_fnames.to_vec(),
            mentioned_idents: mentioned_idents.to_vec(),
            defines: self.index.defines_by_ident()?,
            references: self.index.references_by_ident()?,
        };
        let mut entries = ranking::rank_tags(&inputs);

        // Important files always lead the map when they carry no ranked tags.
        let ranked_paths: HashSet<&str> = entries.iter().map(|entry| entry.path()).collect();
        let mut other_sorted: Vec<String> = other.to_vec();
        other_sorted.sort();
        other_sorted.dedup();
        let important: Vec<RankedEntry> =
            filter_important_files(other_sorted.iter().map(String::as_str))
                .into_iter()
                .filter(|path| !ranked_paths.contains(path.as_str()))
                .map(RankedEntry::File)
                .collect();
        let entry_count = entries.len() + important.len();
        if !important.is_empty() {
            let mut combined = important;
            combined.extend(entries);
            entries = combined;
        }
        if entries.is_empty() {
            return Ok(TextOutcome::default());
        }

        {
            let mut state = self.state.lock().unwrap();
            state.excerpts.clear();
            state.contexts.clear();
        }

        let chat_set: BTreeSet<String> = chat.iter().cloned().collect();
        let num_tags = entries.len();
        let mut lower: isize = 0;
        let mut upper: isize = num_tags as isize;
        let mut best: Option<(usize, usize, String)> = None;
        let mut middle = ((budget / 25).min(num_tags)) as isize;

        while lower <= upper {
            let take = middle.clamp(0, num_tags as isize) as usize;
            let tree = self.to_tree(&entries[..take], &chat_set);
            let num_tokens = count_tokens(&tree);
            let pct_err = (num_tokens as f64 - budget as f64).abs() / budget as f64;
            let better = best
                .as_ref()
                .is_none_or(|(best_tokens, _, _)| num_tokens > *best_tokens);
            if (num_tokens <= budget && better) || pct_err < OK_ERR {
                best = Some((num_tokens, take, tree));
                if pct_err < OK_ERR {
                    break;
                }
            }
            if num_tokens < budget {
                lower = middle + 1;
            } else {
                upper = middle - 1;
            }
            middle = (lower + upper) / 2;
        }

        match best {
            Some((_, shown, tree)) => Ok(TextOutcome {
                body: tree,
                entries: entry_count,
                shown,
            }),
            None => Ok(TextOutcome {
                entries: entry_count,
                ..TextOutcome::default()
            }),
        }
    }

    /// Render the entries into the `path:\n<tree>` format.
    fn to_tree(&self, entries: &[RankedEntry], chat: &BTreeSet<String>) -> String {
        if entries.is_empty() {
            return String::new();
        }
        // Rank decides *which* tags make the map; rendering groups them by path
        // and orders them by line.
        // Grouping in rank order would interleave files and emit them twice.
        let mut grouped: BTreeMap<String, Vec<u32>> = BTreeMap::new();
        let mut bare: BTreeSet<String> = BTreeSet::new();
        for entry in entries {
            let path = entry.path();
            if chat.contains(path) {
                continue;
            }
            match entry {
                RankedEntry::File(path) => {
                    bare.insert(path.clone());
                }
                RankedEntry::Definition { name, .. } => {
                    let lines = self
                        .index
                        .definitions_for(path, name)
                        .unwrap_or_default()
                        .into_iter()
                        .map(|definition| definition.line);
                    grouped.entry(path.to_string()).or_default().extend(lines);
                }
            }
        }
        // A file with no tags renders as a bare path; one with tags renders its
        // excerpt. Both kinds sort together by path.
        let mut paths: BTreeSet<String> = bare;
        paths.extend(grouped.keys().cloned());
        let mut output = String::new();
        for path in paths {
            let mut lois = grouped.remove(&path).unwrap_or_default();
            lois.sort_unstable();
            lois.dedup();
            if lois.is_empty() {
                output.push('\n');
                output.push_str(&path);
                output.push('\n');
                continue;
            }
            output.push('\n');
            output.push_str(&path);
            output.push_str(":\n");
            match self.render_excerpt(&path, &lois) {
                Some(rendered) => output.push_str(&rendered),
                None => {
                    // Unreadable file: still list the definition lines.
                    for line in &lois {
                        output.push_str(&format!("│{line}\n"));
                    }
                }
            }
        }
        let truncated: String = output
            .split('\n')
            .map(|line| {
                if line.chars().count() > MAX_LINE_LEN {
                    line.chars().take(MAX_LINE_LEN).collect::<String>()
                } else {
                    line.to_string()
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
        let mut result = truncated.trim_end_matches('\n').to_string();
        if !result.is_empty() {
            result.push('\n');
        }
        result
    }

    /// Render one file's excerpt, caching both the parsed context and the
    /// rendered text.
    fn render_excerpt(&self, rel: &str, lois: &[u32]) -> Option<String> {
        let abs: PathBuf = self.index.root().join(rel);
        let metadata = std::fs::metadata(&abs).ok()?;
        let mtime = walker::mtime_ns(&metadata);
        let cache_key = (rel.to_string(), lois.to_vec(), mtime);

        let mut state = self.state.lock().unwrap();
        if let Some(cached) = state.excerpts.get(&cache_key) {
            return Some(cached.clone());
        }
        let stale = match state.contexts.get(rel) {
            Some((cached_mtime, _)) => *cached_mtime != mtime,
            None => true,
        };
        if stale {
            let source = walker::read_text(&abs).ok()?;
            let language = languages::for_path(&abs);
            let context = TreeContext::parse(&source, language, TreeContextOptions::for_repo_map());
            state.contexts.insert(rel.to_string(), (mtime, context));
        }
        let (_, context) = state.contexts.get_mut(rel)?;
        context.reset();
        context.add_lines_of_interest(lois);
        context.add_context();
        let rendered = context.format();
        state.excerpts.insert(cache_key, rendered.clone());
        Some(rendered)
    }

    /// Rank every identifier in the index; exposed for `neo index` debugging.
    pub fn ranked_identifiers(&self, limit: usize) -> Result<Vec<(String, String)>> {
        let inputs = RankInputs {
            other_files: self.index.paths()?,
            defines: self.index.defines_by_ident()?,
            references: self.index.references_by_ident()?,
            ..RankInputs::default()
        };
        let entries = ranking::rank_tags(&inputs);
        Ok(entries
            .into_iter()
            .filter_map(|entry| match entry {
                RankedEntry::Definition { path, name } => Some((path, name)),
                RankedEntry::File(_) => None,
            })
            .take(limit)
            .collect())
    }
}

#[derive(Default)]
struct TextOutcome {
    body: String,
    entries: usize,
    shown: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::indexer;

    /// Rank decides which tags make the map, but rendering must group them by
    /// file after slicing the ranked list.
    #[test]
    fn each_file_is_rendered_once_even_when_ranks_interleave() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("a.rs"),
            "pub struct Config { pub name: String }\n\
             pub fn load_config(path: &str) -> Config { Config { name: path.to_string() } }\n\
             fn helper() { load_config(\"x\"); }\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("b.py"),
            "class Store:\n    def add(self, item):\n        pass\n\
             def make_store():\n    return Store()\n",
        )
        .unwrap();

        let index = Arc::new(SymbolIndex::open(dir.path()).unwrap());
        indexer::scan_blocking(&index, dir.path(), &indexer::IndexConfig::default(), &[]).unwrap();

        let mapper = RepoMapper::new(Arc::clone(&index), MapConfig::default());
        let map = mapper.build(&MapRequest::default()).unwrap();
        assert_eq!(
            map.text.matches("\na.rs:").count(),
            1,
            "a.rs rendered once:\n{}",
            map.text
        );
        assert_eq!(
            map.text.matches("\nb.py:").count(),
            1,
            "b.py rendered once:\n{}",
            map.text
        );
        // Every definition survives the regrouping.
        for needle in ["Config", "load_config", "helper", "Store", "make_store"] {
            assert!(map.text.contains(needle), "{needle} missing:\n{}", map.text);
        }
        // Files are ordered by path.
        let a = map.text.find("\na.rs:").unwrap();
        let b = map.text.find("\nb.py:").unwrap();
        assert!(a < b, "a.rs before b.py:\n{}", map.text);
    }
}
