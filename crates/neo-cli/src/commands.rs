//! Implementations of the `neo` subcommands.
//!
//! Every command works against the project opened in [`crate::workspace`], so
//! the symbol cache and the semantic cache are always configured the same way.

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};

use neo_repomap::indexer::{self, ScanSummary};
use neo_repomap::mapper::{MapRequest, RepoMapper};
use neo_repomap::tools::SymbolTools;
use neo_semantic::retrieval;

use crate::workspace::Workspace;

/// Which caches a command touches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    Both,
    Symbol,
    Semantic,
}

impl Scope {
    pub fn symbol(self) -> bool {
        matches!(self, Scope::Both | Scope::Symbol)
    }

    pub fn semantic(self) -> bool {
        matches!(self, Scope::Both | Scope::Semantic)
    }
}

/// `neo index rebuild` — scan the project into both caches.
pub fn index_rebuild(
    workspace: &Workspace,
    scope: Scope,
    quiet: bool,
    limit: Option<usize>,
) -> Result<()> {
    let strategy = workspace.build_strategy();
    let report = crate::build::rebuild(workspace, scope, limit, strategy, quiet)?;
    if !quiet {
        if report.symbol.is_none() && report.semantic.is_none() {
            println!("both caches are disabled; nothing to build");
            return Ok(());
        }
        println!(
            "{} from one walk of {} files ({:.0}% stale) in {:.2}s",
            if report.concurrent {
                "built both caches concurrently"
            } else if report.symbol.is_some() && report.semantic.is_some() {
                "built the caches sequentially"
            } else {
                "built one cache"
            },
            report.walked,
            report.cold * 100.0,
            report.duration.as_secs_f64()
        );
    }
    Ok(())
}

/// `neo index status` — counts, sizes and freshness of both caches.
pub fn index_status(workspace: &Workspace, scope: Scope) -> Result<()> {
    if scope.symbol() {
        let status = match &workspace.index {
            Some(index) => indexer::status(index, None)?,
            None => {
                println!("symbol cache: disabled");
                return index_status_semantic(workspace, scope);
            }
        };
        println!("symbol cache (.neollmagent/index/tags.v1.db)");
        println!("  build       {}", workspace.build_strategy().as_str());
        println!("  root        {}", status.root.display());
        println!("  database    {}", status.db_path.display());
        println!("  enabled     {}", workspace.config.symbol_cache_enabled());
        println!("  map         {}", workspace.config.repo_map_enabled());
        println!("  files       {}", status.files);
        println!("  definitions {}", status.definitions);
        println!("  references  {}", status.references);
        println!("  size        {}", human_bytes(status.size_bytes));
        println!("  generation  {}", status.generation);
        if let Some(last) = &status.last {
            println!("  last scan   {}", summarise(last));
        }
        if let Some(mapper) = &workspace.mapper
            && let Some(stats) = mapper.stats()
        {
            println!(
                "  map         {} tokens shown from {} entries in {:.0}ms",
                stats.tokens,
                stats.shown,
                stats.duration.as_secs_f64() * 1000.0
            );
        }
    }
    index_status_semantic(workspace, scope)
}

fn index_status_semantic(workspace: &Workspace, scope: Scope) -> Result<()> {
    if !scope.semantic() {
        return Ok(());
    }
    println!("semantic cache (.neollmagent/index/semantic.v1.db)");
    println!("  root        {}", workspace.root.display());
    println!("  database    {}", workspace.semantic_db().display());
    println!(
        "  enabled     {}",
        workspace.config.semantic_cache_enabled()
    );
    match &workspace.semantic {
        Some(semantic) => {
            let counts = semantic.counts()?;
            println!("  files       {}", counts.files);
            println!("  chunks      {}", counts.chunks);
            println!("  embedder    {} ({}-dim)", counts.embedder, counts.dim);
            println!(
                "  vectors     {} ({} vectors)",
                semantic.backend(),
                semantic.vector_count()?
            );
            println!("  embeddings  {} cached", semantic.cached_embeddings()?);
            println!("  size        {}", human_bytes(semantic.size_bytes()?));
        }
        None => println!("  disabled    ([semantic] enabled = false)"),
    }
    Ok(())
}

/// `neo index clear` — drop every cached row.
pub fn index_clear(workspace: &Workspace, scope: Scope) -> Result<()> {
    if scope.symbol()
        && let Some(index) = &workspace.index
    {
        index.clear().context("cannot clear the symbol cache")?;
        println!("cleared {}", workspace.symbol_db().display());
    }
    if scope.semantic()
        && let Some(semantic) = &workspace.semantic
    {
        semantic
            .clear()
            .context("cannot clear the semantic cache")?;
        println!("cleared {}", workspace.semantic_db().display());
    }
    Ok(())
}

/// `neo index watch` — keep both caches fresh until the process is stopped.
///
/// One `notify` watcher serves both caches: the debounced batch of changed
/// paths is handed to the symbol indexer (which owns the writer lock) and to a
/// dedicated semantic thread, so the two never race over the same walk.
pub fn index_watch(workspace: &Workspace, scope: Scope, quiet: bool) -> Result<()> {
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    let root = workspace.root.clone();
    let background = if scope.symbol() && workspace.config.repo_map.background {
        let (sender, receiver) = mpsc::channel::<Vec<String>>();
        let semantic_thread = if scope.semantic() {
            Some(semantic_listener(workspace, receiver, quiet)?)
        } else {
            None
        };
        let hook: Option<neo_repomap::ChangeHook> = if semantic_thread.is_some() {
            Some(Box::new(move |batch: &[String]| {
                // A closed receiver only means the listener has stopped.
                let _ = sender.send(batch.to_vec());
            }))
        } else {
            None
        };
        let indexer = neo_repomap::BackgroundIndexer::start_with(
            root.clone(),
            workspace.config.repo_map.index_config(),
            hook,
        )
        .context("cannot start the background indexer")?;
        if !quiet {
            println!("watching {} (Ctrl-C to stop)", root.display());
        }
        Some(indexer)
    } else {
        if !quiet {
            println!(
                "no watcher started: [repo_map] background = {} for scope {scope:?}",
                workspace.config.repo_map.background
            );
        }
        None
    };

    let mut last = String::new();
    let mut ticker = Instant::now();
    loop {
        std::thread::sleep(Duration::from_millis(250));
        let Some(indexer) = background.as_ref() else {
            return Ok(());
        };
        if !indexer.is_running() {
            println!("background indexer stopped: {:?}", indexer.phase());
            return Ok(());
        }
        if ticker.elapsed() >= Duration::from_secs(5) {
            ticker = Instant::now();
            let phase = format!("{:?}", indexer.phase());
            if phase != last {
                if !quiet {
                    println!("{phase}");
                }
                last = phase;
            }
        }
    }
}

/// Spawn the thread that refreshes the semantic cache from the watcher.
fn semantic_listener(
    workspace: &Workspace,
    receiver: std::sync::mpsc::Receiver<Vec<String>>,
    quiet: bool,
) -> Result<std::thread::JoinHandle<()>> {
    let root = workspace.root.clone();
    let embedder = workspace.config.embeddings.embedder()?;
    let config = workspace.config.semantic.semantic_config();
    std::thread::Builder::new()
        .name("neo-semantic-watch".to_string())
        .spawn(move || {
            let index = match neo_semantic::SemanticIndex::open(&root, embedder, config) {
                Ok(index) => index,
                Err(error) => {
                    if !quiet {
                        eprintln!("semantic watcher disabled: {error}");
                    }
                    return;
                }
            };
            while let Ok(batch) = receiver.recv() {
                for rel in batch {
                    if root.join(&rel).exists() {
                        let _ = index.index_path(&rel);
                    } else {
                        let _ = index.remove_file(&rel);
                    }
                }
            }
        })
        .context("cannot start the semantic watcher")
}

/// Options for `neo map`.
#[derive(Clone, Debug, Default)]
pub struct MapOptions {
    pub files: Vec<String>,
    pub query: Option<String>,
    pub force: bool,
    pub show_tokens: bool,
}

/// `neo map` — print the ranked repository map.
pub fn map(workspace: &Workspace, options: &MapOptions) -> Result<()> {
    let mapper = workspace.mapper()?;
    let mut request = MapRequest {
        chat_files: options.files.clone(),
        other_files: Vec::new(),
        mentioned_fnames: options.files.clone(),
        mentioned_idents: Vec::new(),
        force_refresh: options.force,
    };
    if let Some(query) = options.query.as_deref() {
        request.mentioned_idents = neo_repomap::ranking::mentioned_idents(query);
        request.mentioned_fnames.extend(mentioned_paths(query));
        request.force_refresh = true;
    }
    let map = mapper.build(&request).context("cannot build the map")?;
    if map.is_empty() {
        anyhow::bail!(
            "the map is empty: index the project first (`neo index rebuild`) or raise \
             repo_map.map_tokens (currently {})",
            workspace.config.repo_map.map_tokens
        );
    }
    print!("{}", map.text);
    if !map.text.ends_with('\n') {
        println!();
    }
    if options.show_tokens {
        let duration = mapper.stats().map(|stats| stats.duration);
        let elapsed = match duration {
            Some(duration) => format!(", built in {:.0}ms", duration.as_secs_f64() * 1000.0),
            None => String::new(),
        };
        eprintln!(
            "map: {} of {} tokens, {} entries, partial={}, cached={}{elapsed}",
            map.tokens, map.budget, map.entries, map.partial, map.cached
        );
    }
    Ok(())
}

fn mentioned_paths(query: &str) -> Vec<String> {
    query
        .split_whitespace()
        .filter(|word| word.contains('/') || word.contains('.'))
        .map(|word| {
            word.trim_matches(|ch: char| {
                !ch.is_alphanumeric() && ch != '/' && ch != '.' && ch != '_'
            })
            .to_string()
        })
        .filter(|word| !word.is_empty())
        .collect()
}

/// Symbol tools bound to this workspace.
///
/// The map may be switched off (`map_tokens = 0`) while the index is still
/// useful: in that case a map-less mapper is supplied so the query tools work.
fn symbol_tools(workspace: &Workspace) -> Result<SymbolTools> {
    let index = workspace
        .index
        .clone()
        .ok_or_else(|| anyhow::anyhow!("the symbol cache is disabled"))?;
    let mapper = match &workspace.mapper {
        Some(mapper) => Arc::clone(mapper),
        None => Arc::new(RepoMapper::new(
            Arc::clone(&index),
            neo_repomap::mapper::MapConfig {
                map_tokens: 0,
                ..neo_repomap::mapper::MapConfig::default()
            },
        )),
    };
    Ok(SymbolTools::new(index, mapper))
}

/// `neo symbols search` — fuzzy definition lookup.
pub fn symbols_search(
    workspace: &Workspace,
    query: &str,
    kind: Option<&str>,
    path_glob: Option<&str>,
    limit: usize,
) -> Result<()> {
    let output = symbol_tools(workspace)?.symbol_search(query, kind, path_glob, limit)?;
    print!("{}", output.text);
    Ok(())
}

/// `neo symbols refs` — reference sites for a symbol.
pub fn symbols_refs(
    workspace: &Workspace,
    name: &str,
    path_glob: Option<&str>,
    limit: usize,
) -> Result<()> {
    let output = symbol_tools(workspace)?.symbol_refs(name, path_glob, limit)?;
    print!("{}", output.text);
    Ok(())
}

/// `neo symbols outline` — definitions of one file, without bodies.
pub fn symbols_outline(workspace: &Workspace, path: &str) -> Result<()> {
    let path = project_relative(workspace, path)?;
    let output = symbol_tools(workspace)?.file_outline(&path)?;
    print!("{}", output.text);
    Ok(())
}

/// Accept both `src/main.rs` and an absolute path inside the project.
fn project_relative(workspace: &Workspace, path: &str) -> Result<String> {
    let candidate = PathBuf::from(path);
    if !candidate.is_absolute() {
        let joined = workspace.root.join(&candidate);
        return Ok(if workspace.is_inside(&joined) {
            joined
                .strip_prefix(&workspace.root)
                .map(|rel| rel.to_string_lossy().replace('\\', "/"))
                .unwrap_or_else(|_| path.to_string())
        } else {
            path.to_string()
        });
    }
    let resolved = candidate
        .canonicalize()
        .with_context(|| format!("cannot resolve {path}"))?;
    let relative = resolved
        .strip_prefix(&workspace.root)
        .with_context(|| format!("{path} is outside {}", workspace.root.display()))?;
    Ok(relative.to_string_lossy().replace('\\', "/"))
}

/// `neo query` — semantic retrieval over the project.
pub fn query(workspace: &Workspace, text: &str, limit: usize, budget: usize) -> Result<()> {
    let semantic = workspace.semantic()?;
    let mut config = workspace.config.semantic.retrieval_config();
    if limit > 0 {
        config.n_final = Some(limit);
    }
    let hits = retrieval::retrieve(semantic, text, &config, budget)
        .context("semantic retrieval failed")?;
    if hits.is_empty() {
        let counts = semantic.counts()?;
        anyhow::bail!(
            "no semantic matches for {text:?} ({} chunks indexed; run `neo index rebuild`)",
            counts.chunks
        );
    }
    print!("{}", retrieval::format_snippets(&hits, &config, budget));
    Ok(())
}

/// `neo query --json`.
pub fn query_json(workspace: &Workspace, text: &str, limit: usize, budget: usize) -> Result<()> {
    let semantic = workspace.semantic()?;
    let mut config = workspace.config.semantic.retrieval_config();
    if limit > 0 {
        config.n_final = Some(limit);
    }
    let hits = retrieval::retrieve(semantic, text, &config, budget)?;
    let rows: Vec<serde_json::Value> = hits
        .iter()
        .map(|hit| {
            serde_json::json!({
                "path": hit.path,
                "start_line": hit.start_line,
                "end_line": hit.end_line,
                "kind": hit.kind,
                "signature": hit.signature,
                "score": hit.score,
                "text": hit.text,
            })
        })
        .collect();
    let stdout = std::io::stdout();
    let mut handle = stdout.lock();
    serde_json::to_writer_pretty(&mut handle, &rows)?;
    writeln!(handle)?;
    Ok(())
}

/// `neo config show` — effective configuration as TOML.
pub fn config_show(workspace: &Workspace) -> Result<()> {
    if !workspace.sources.is_empty() {
        eprintln!(
            "# config layers: {}",
            workspace
                .sources
                .iter()
                .map(|path| path.display().to_string())
                .collect::<Vec<_>>()
                .join(" -> ")
        );
    }
    print!("{}", workspace.config.to_toml_string()?);
    Ok(())
}

/// `neo config path` — where each layer lives.
pub fn config_path(workspace: &Workspace) -> Result<()> {
    let paths = &workspace.paths;
    println!("project      {}", paths.project_config().display());
    println!("user         {}", paths.user_config().display());
    println!("managed      {}", paths.managed.display());
    println!("config dir   {}", paths.config_dir.display());
    println!("data dir     {}", paths.data_dir.display());
    println!("symbol db    {}", workspace.symbol_db().display());
    println!("semantic db  {}", workspace.semantic_db().display());
    if let Some(project) = &paths.project {
        println!("active       {}", project.display());
    }
    for warning in &workspace.warnings {
        eprintln!("warning: {warning}");
    }
    Ok(())
}

/// `neo config init` — write the commented template.
pub fn config_init(workspace: &Workspace, force: bool) -> Result<()> {
    let path: PathBuf = workspace.paths.project_config();
    if path.exists() && !force {
        anyhow::bail!(
            "{} already exists (pass --force to overwrite)",
            path.display()
        );
    }
    let (path, _created) = workspace.ensure_project_config()?;
    std::fs::write(&path, neo_config::CONFIG_TEMPLATE)
        .with_context(|| format!("cannot write {}", path.display()))?;
    println!("wrote {}", path.display());
    Ok(())
}

pub(crate) fn summarise(summary: &ScanSummary) -> String {
    format!(
        "{} inspected, {} parsed, {} unchanged, {} unsupported, {} removed, {} errors in {:.2}s",
        summary.inspected,
        summary.parsed,
        summary.unchanged,
        summary.unsupported,
        summary.removed,
        summary.errors,
        summary.duration.as_secs_f64()
    )
}

fn human_bytes(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["B", "KiB", "MiB", "GiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn human_bytes_formats_units() {
        assert_eq!(human_bytes(512), "512 B");
        assert_eq!(human_bytes(2048), "2.0 KiB");
        assert_eq!(human_bytes(5 * 1024 * 1024), "5.0 MiB");
    }

    #[test]
    fn mentioned_paths_keeps_file_like_words() {
        let paths = mentioned_paths("check src/main.rs and (lib.rs)");
        assert_eq!(paths, vec!["src/main.rs", "lib.rs"]);
    }

    #[test]
    fn project_relative_accepts_inside_and_absolute_paths() {
        let dir = tempfile::tempdir().unwrap();
        let workspace =
            Workspace::open(Some(dir.path().to_path_buf()), &Default::default()).unwrap();
        std::fs::create_dir(dir.path().join("src")).unwrap();
        std::fs::write(dir.path().join("src/lib.rs"), "fn a() {}\n").unwrap();

        assert_eq!(
            project_relative(&workspace, "src/lib.rs").unwrap(),
            "src/lib.rs"
        );
        assert_eq!(
            project_relative(&workspace, "./src/lib.rs").unwrap(),
            "src/lib.rs"
        );

        let absolute = dir.path().join("src/lib.rs").canonicalize().unwrap();
        assert_eq!(
            project_relative(&workspace, absolute.to_str().unwrap()).unwrap(),
            "src/lib.rs"
        );

        let outside = tempfile::tempdir().unwrap();
        assert!(project_relative(&workspace, outside.path().to_str().unwrap()).is_err());
    }
}
