//! One coordinated build of both code caches.
//!
//! The symbol cache and the semantic cache are derived from the same directory
//! snapshot: `neo index rebuild` walks the tree **once** and
//! hands the identical [`WalkResult`] to both indexers. That halves the `stat`
//! and ignore-rule work and, more importantly, guarantees the two caches agree
//! about which files exist.
//!
//! On top of the shared walk, [`BuildStrategy`] decides whether the two
//! CPU-bound stages run at the same time:
//!
//! * the symbol cache is needed first (the repo map goes into every request, and
//!   a send must never wait more than 200 ms for it),
//! * the semantic cache is only consulted when a query runs,
//!
//! so a concurrent build gives the symbol stage three quarters of the cores and
//! runs the semantic stage on the rest, in its own `rayon` pool. Both stages
//! parse/embed the same files from separate SQLite databases (separate writer
//! locks), so there is no correctness overlap — only disk contention.

use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};

use neo_config::BuildStrategy;
use neo_repomap::indexer::{self, IndexConfig, ScanSummary};
use neo_repomap::walker::{self, WalkResult};
use neo_semantic::index::SemanticScan;

use crate::commands::{Scope, summarise};
use crate::workspace::Workspace;

/// Result of building the caches.
#[derive(Debug, Default)]
pub struct Report {
    pub symbol: Option<ScanSummary>,
    pub semantic: Option<SemanticScan>,
    /// Files discovered by the shared walk.
    pub walked: usize,
    /// Whether the two stages ran concurrently.
    pub concurrent: bool,
    /// Fraction of walked files that were stale before the build.
    pub cold: f64,
    pub duration: Duration,
}

/// Build the caches selected by `scope`.
pub fn rebuild(
    workspace: &Workspace,
    scope: Scope,
    limit: Option<usize>,
    strategy: BuildStrategy,
    quiet: bool,
) -> Result<Report> {
    let started = Instant::now();
    // A disabled cache is skipped when the scope is "everything", but asking for
    // it explicitly still fails with the error explaining how to enable it.
    let symbol = match scope {
        Scope::Semantic => None,
        Scope::Symbol => Some(workspace.index()?),
        Scope::Both => workspace.index.as_ref(),
    };
    let semantic = match scope {
        Scope::Symbol => None,
        Scope::Semantic => Some(workspace.semantic()?),
        Scope::Both => workspace.semantic.as_ref(),
    };

    let mut symbol_config = workspace.config.repo_map.index_config();
    symbol_config.max_parse = limit;
    let walk = walk_project(workspace, symbol.as_ref().map(|_| &symbol_config))?;
    let cold = cold_ratio(workspace, &walk);

    let cores = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1);
    let concurrent = symbol.is_some() && semantic.is_some() && strategy.concurrent(cores, cold);

    let (symbol_summary, semantic_scan) = if concurrent {
        run_concurrent(
            workspace,
            symbol,
            semantic,
            &walk,
            &symbol_config,
            cores,
            quiet,
        )?
    } else {
        run_sequential(workspace, symbol, semantic, &walk, &symbol_config, quiet)?
    };

    Ok(Report {
        symbol: symbol_summary,
        semantic: semantic_scan,
        walked: walk.entries.len(),
        concurrent,
        cold,
        duration: started.elapsed(),
    })
}

fn walk_project(workspace: &Workspace, symbol: Option<&IndexConfig>) -> Result<WalkResult> {
    let options = match symbol {
        Some(config) => config.walk_options(),
        None => walker::WalkOptions::default(),
    };
    walker::walk_project(&workspace.root, &options)
        .with_context(|| format!("cannot walk {}", workspace.root.display()))
}

/// Share of walked files that neither cache has indexed yet.
///
/// Symbol records are read in one query; the semantic cache only exposes its
/// file count, which is enough to tell a cold rebuild from a warm one.
fn cold_ratio(workspace: &Workspace, walk: &WalkResult) -> f64 {
    let total = walk.entries.len();
    if total == 0 {
        return 0.0;
    }
    if let Some(index) = &workspace.index {
        let Ok(records) = index.files() else {
            return 1.0;
        };
        let known: std::collections::HashMap<&str, (u64, u64)> = records
            .iter()
            .map(|record| (record.path.as_str(), (record.mtime_ns, record.size)))
            .collect();
        let fresh = walk
            .entries
            .iter()
            .filter(|entry| known.get(entry.rel.as_str()) == Some(&(entry.mtime_ns, entry.size)))
            .count();
        return 1.0 - fresh as f64 / total as f64;
    }
    match &workspace.semantic {
        Some(semantic) => match semantic.counts() {
            Ok(counts) => 1.0 - (counts.files.min(total) as f64 / total as f64),
            Err(_) => 1.0,
        },
        None => 0.0,
    }
}

fn run_sequential(
    workspace: &Workspace,
    symbol: Option<&std::sync::Arc<neo_repomap::index::SymbolIndex>>,
    semantic: Option<&neo_semantic::SemanticIndex>,
    walk: &WalkResult,
    symbol_config: &IndexConfig,
    quiet: bool,
) -> Result<(Option<ScanSummary>, Option<SemanticScan>)> {
    let mut symbol_summary = None;
    if let Some(index) = symbol {
        let summary = indexer::scan_with_walk(index, &workspace.root, symbol_config, &[], walk)
            .context("symbol index scan failed")?;
        if !quiet {
            println!("symbol cache: {}", summarise(&summary));
        }
        symbol_summary = Some(summary);
    }
    let mut semantic_scan = None;
    if let Some(semantic) = semantic {
        let scan = semantic
            .index_walk(walk, |_| {})
            .context("semantic index scan failed")?;
        if !quiet {
            println!("semantic cache: {}", summarise_semantic(&scan));
        }
        semantic_scan = Some(scan);
    }
    Ok((symbol_summary, semantic_scan))
}

/// Build both caches at once: the symbol stage keeps most cores, the semantic
/// stage runs on its own pool so neither can starve the other.
fn run_concurrent(
    workspace: &Workspace,
    symbol: Option<&std::sync::Arc<neo_repomap::index::SymbolIndex>>,
    semantic: Option<&neo_semantic::SemanticIndex>,
    walk: &WalkResult,
    symbol_config: &IndexConfig,
    cores: usize,
    quiet: bool,
) -> Result<(Option<ScanSummary>, Option<SemanticScan>)> {
    // The map goes into the next request, so it gets the larger share.
    let semantic_threads = (cores / 4).max(1);
    let symbol_threads = cores.saturating_sub(semantic_threads).max(1);
    let symbol_pool = pool("neo-symbol-index", symbol_threads)?;
    let semantic_pool = pool("neo-semantic-index", semantic_threads)?;

    let (symbol_result, semantic_result) = thread::scope(|scope| {
        let semantic_task = semantic.map(|semantic| {
            let pool = &semantic_pool;
            scope.spawn(move || {
                let scan = pool.install(|| semantic.index_walk(walk, |_| {}));
                (scan, Instant::now())
            })
        });
        let symbol_result = symbol.map(|index| {
            symbol_pool
                .install(|| {
                    indexer::scan_with_walk(index, &workspace.root, symbol_config, &[], walk)
                })
                .context("symbol index scan failed")
        });
        let semantic_result = semantic_task.map(|task| {
            task.join().unwrap_or_else(|_| {
                (
                    Err(neo_semantic::SemanticError::Config(
                        "the semantic scan panicked".to_string(),
                    )),
                    Instant::now(),
                )
            })
        });
        (symbol_result, semantic_result)
    });

    let symbol_summary = match symbol_result {
        Some(Ok(summary)) => {
            if !quiet {
                println!("symbol cache: {}", summarise(&summary));
            }
            Some(summary)
        }
        Some(Err(error)) => return Err(error),
        None => None,
    };
    let semantic_scan = match semantic_result {
        Some((Ok(scan), _)) => {
            if !quiet {
                println!("semantic cache: {}", summarise_semantic(&scan));
            }
            Some(scan)
        }
        Some((Err(error), _)) => return Err(error).context("semantic index scan failed"),
        None => None,
    };
    Ok((symbol_summary, semantic_scan))
}

fn pool(name: &str, threads: usize) -> Result<rayon::ThreadPool> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name({
            let name = name.to_string();
            move |index| format!("{name}-{index}")
        })
        .build()
        .map_err(|error| anyhow::anyhow!("cannot start the {name} pool: {error}"))
}

fn summarise_semantic(scan: &SemanticScan) -> String {
    format!(
        "{} files inspected, {} indexed, {} unchanged, {} chunks, {} errors in {:.2}s",
        scan.inspected,
        scan.indexed,
        scan.unchanged,
        scan.chunks,
        scan.errors,
        scan.duration.as_secs_f64()
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workspace::Overrides;
    use neo_config::BuildStrategy;

    fn project() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("main.rs"),
            "pub fn alpha() {}\npub fn beta() {}\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("notes.md"),
            "alpha and beta are documented here\n",
        )
        .unwrap();
        std::fs::write(dir.path().join("blob.bin"), [0u8, 159, 146, 150]).unwrap();
        dir
    }

    fn workspace(dir: &tempfile::TempDir) -> Workspace {
        Workspace::open(Some(dir.path().to_path_buf()), &Overrides::default()).unwrap()
    }

    #[test]
    fn one_walk_feeds_both_caches() {
        let dir = project();
        let workspace = workspace(&dir);
        let report = rebuild(
            &workspace,
            Scope::Both,
            None,
            BuildStrategy::Sequential,
            true,
        )
        .unwrap();
        assert_eq!(report.walked, 3, "the walk sees every file once");
        let symbol = report.symbol.as_ref().unwrap();
        assert_eq!(symbol.parsed, 2, "both text files are parsed");
        assert_eq!(symbol.unsupported, 1, "the binary file is unsupported");
        let semantic = report.semantic.as_ref().unwrap();
        assert_eq!(semantic.inspected, 3, "the semantic cache sees every file");
        assert!(!report.concurrent);
    }

    #[test]
    fn a_disabled_cache_is_skipped_when_building_everything() {
        let dir = project();
        let overrides = Overrides {
            disable_semantic_cache: true,
            ..Overrides::default()
        };
        let workspace = Workspace::open(Some(dir.path().to_path_buf()), &overrides).unwrap();
        let report = rebuild(
            &workspace,
            Scope::Both,
            None,
            BuildStrategy::Sequential,
            true,
        )
        .unwrap();
        assert!(report.symbol.is_some(), "the enabled cache is built");
        assert!(report.semantic.is_none(), "the disabled cache is skipped");
        assert!(!report.concurrent);
    }

    #[test]
    fn asking_for_a_disabled_cache_explicitly_still_fails() {
        let dir = project();
        let overrides = Overrides {
            disable_symbol_cache: true,
            ..Overrides::default()
        };
        let workspace = Workspace::open(Some(dir.path().to_path_buf()), &overrides).unwrap();
        let err = rebuild(
            &workspace,
            Scope::Symbol,
            None,
            BuildStrategy::Sequential,
            true,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("symbol cache is disabled"), "{err}");
    }

    #[test]
    fn a_warm_second_build_reports_no_stale_files() {
        let dir = project();
        let workspace = workspace(&dir);
        let first = rebuild(
            &workspace,
            Scope::Both,
            None,
            BuildStrategy::Sequential,
            true,
        )
        .unwrap();
        assert!(first.cold > 0.9, "cold first build: {}", first.cold);
        let second = rebuild(
            &workspace,
            Scope::Both,
            None,
            BuildStrategy::Sequential,
            true,
        )
        .unwrap();
        assert!(second.cold <= 0.01, "warm rebuild: {}", second.cold);
        assert_eq!(second.symbol.unwrap().parsed, 0);
        assert_eq!(second.semantic.unwrap().indexed, 0);
    }

    #[test]
    fn parallel_build_matches_the_sequential_result() {
        let dir = project();
        let sequential = workspace(&dir);
        let a = rebuild(
            &sequential,
            Scope::Both,
            None,
            BuildStrategy::Sequential,
            true,
        )
        .unwrap();
        let parallel = workspace(&dir);
        let b = rebuild(&parallel, Scope::Both, None, BuildStrategy::Parallel, true).unwrap();
        assert!(b.concurrent, "parallel was requested");
        // Same inputs, already warm: both stages must be no-ops either way.
        assert_eq!(b.symbol.unwrap().parsed, 0);
        assert_eq!(b.semantic.unwrap().indexed, 0);
        assert_eq!(a.walked, b.walked);
    }

    #[test]
    fn a_single_cache_never_builds_concurrently() {
        let dir = project();
        let workspace = workspace(&dir);
        let report = rebuild(
            &workspace,
            Scope::Symbol,
            None,
            BuildStrategy::Parallel,
            true,
        )
        .unwrap();
        assert!(!report.concurrent, "nothing to overlap with one cache");
        assert!(report.symbol.is_some());
        assert!(report.semantic.is_none());
    }

    #[test]
    fn cold_ratio_counts_modified_files_as_stale() {
        let dir = project();
        let workspace = workspace(&dir);
        rebuild(
            &workspace,
            Scope::Both,
            None,
            BuildStrategy::Sequential,
            true,
        )
        .unwrap();
        // Touch one of three files: ~33% stale.
        std::fs::write(
            dir.path().join("main.rs"),
            "pub fn alpha() {}\npub fn beta() {}\n//x\n",
        )
        .unwrap();
        let report = rebuild(
            &workspace,
            Scope::Both,
            None,
            BuildStrategy::Sequential,
            true,
        )
        .unwrap();
        let cold = report.cold;
        assert!(
            (0.32..0.35).contains(&cold),
            "one of three files is stale: {cold}"
        );
    }
}
