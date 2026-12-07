//! `neo` — the NeoLLMAgent command line.
//!
//! Today the binary exposes the two code caches the agent relies on:
//!
//! * `neo index` — build, inspect or clear the symbol cache and the semantic
//!   cache;
//! * `neo map` — print the ranked repository map the agent puts in the prompt;
//! * `neo symbols` — fuzzy symbol search, references and file outlines from the
//!   persistent index;
//! * `neo query` — semantic retrieval over the project;
//! * `neo config` — show the effective layered configuration.

mod build;
mod commands;
mod workspace;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Args, Parser, Subcommand, ValueEnum};

use neo_repomap::mapper::MapRefresh;

use commands::Scope;
use workspace::{Overrides, Workspace};

/// NeoLLMAgent: a terminal-first AI coding agent.
#[derive(Parser, Debug)]
#[command(
    name = "neo",
    version,
    about = "NeoLLMAgent — terminal-first AI coding agent",
    long_about = "NeoLLMAgent keeps two code caches: a symbol cache (tree-sitter \
                  tags + ranked repo map) and a semantic cache (chunks + \
                  embeddings). Both are on by default and configured in \
                  .neollmagent/config.toml."
)]
struct Cli {
    #[command(flatten)]
    global: GlobalArgs,
    #[command(subcommand)]
    command: Command,
}

#[derive(Args, Debug, Clone)]
struct GlobalArgs {
    /// Project root (defaults to the current directory).
    #[arg(short = 'C', long = "dir", global = true, value_name = "DIR")]
    dir: Option<PathBuf>,

    /// Apply the project `.neollmagent/config.toml`.
    #[arg(long, global = true)]
    trust_project: bool,

    /// Configuration profile (`[profiles.<name>]`).
    #[arg(long, global = true, value_name = "NAME")]
    profile: Option<String>,

    /// Ignore `NEO_*` environment overrides.
    #[arg(long, global = true)]
    no_env: bool,

    /// Disable the symbol cache.
    #[arg(long, global = true)]
    no_symbol_cache: bool,

    /// Disable the semantic cache.
    #[arg(long, global = true)]
    no_semantic_cache: bool,

    /// Suppress progress output.
    #[arg(short, long, global = true)]
    quiet: bool,

    /// Build both caches concurrently (`[index] build = "parallel"`).
    #[arg(long, global = true, conflicts_with = "sequential")]
    parallel: bool,

    /// Build the symbol cache first, then the semantic cache.
    #[arg(long, global = true)]
    sequential: bool,

    /// Print configuration warnings and extra detail.
    #[arg(long, global = true)]
    debug: bool,
}

impl GlobalArgs {
    fn overrides(&self, map: &MapArgs) -> Overrides {
        Overrides {
            trust_project: self.trust_project,
            profile: self.profile.clone(),
            ignore_env: self.no_env,
            disable_symbol_cache: self.no_symbol_cache,
            disable_semantic_cache: self.no_semantic_cache,
            map_tokens: map.map_tokens,
            map_refresh: map.map_refresh.map(Into::into),
            multiplier_no_files: map.map_multiplier_no_files,
            build: match (self.parallel, self.sequential) {
                (true, _) => Some(neo_config::BuildStrategy::Parallel),
                (_, true) => Some(neo_config::BuildStrategy::Sequential),
                _ => None,
            },
        }
    }

    fn workspace(&self, map: &MapArgs) -> Result<Workspace> {
        let workspace = Workspace::open(self.dir.clone(), &self.overrides(map))?;
        for warning in &workspace.warnings {
            if self.debug || !self.quiet {
                eprintln!("warning: {warning}");
            }
        }
        Ok(workspace)
    }
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Build, inspect or clear the code caches.
    Index {
        #[command(subcommand)]
        command: IndexCommand,
    },
    /// Print the ranked repository map.
    Map(MapArgs),
    /// Query the persistent symbol index.
    Symbols {
        #[command(subcommand)]
        command: SymbolsCommand,
    },
    /// Semantic (embedding) search over the project.
    Query(QueryArgs),
    /// Inspect or create the configuration.
    Config {
        #[command(subcommand)]
        command: ConfigCommand,
    },
}

#[derive(Args, Debug, Default, Clone)]
struct MapArgs {
    /// Token budget for the map (0 disables it).
    #[arg(long, value_name = "N")]
    map_tokens: Option<usize>,

    /// Refresh policy.
    #[arg(long, value_name = "MODE", value_enum)]
    map_refresh: Option<RefreshArg>,

    /// Budget multiplier used when no files are in the chat.
    #[arg(long, value_name = "N")]
    map_multiplier_no_files: Option<usize>,

    /// Show token and entry statistics on stderr.
    #[arg(long)]
    show_repo_map: bool,

    /// Focus the map on this query (mentioned identifiers and paths).
    #[arg(long, value_name = "TEXT")]
    query: Option<String>,

    /// Force a rebuild instead of reusing the cached map.
    #[arg(long)]
    force: bool,

    /// Files to treat as "in the chat".
    #[arg(value_name = "FILE")]
    files: Vec<String>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum RefreshArg {
    Auto,
    Always,
    Files,
    Manual,
}

impl From<RefreshArg> for MapRefresh {
    fn from(value: RefreshArg) -> Self {
        match value {
            RefreshArg::Auto => MapRefresh::Auto,
            RefreshArg::Always => MapRefresh::Always,
            RefreshArg::Files => MapRefresh::Files,
            RefreshArg::Manual => MapRefresh::Manual,
        }
    }
}

#[derive(Args, Debug, Default, Clone, Copy)]
struct ScopeArgs {
    /// Only touch the symbol cache.
    #[arg(long, conflicts_with = "semantic_only")]
    symbol_only: bool,

    /// Only touch the semantic cache.
    #[arg(long = "semantic-only", conflicts_with = "symbol_only")]
    semantic_only: bool,
}

impl ScopeArgs {
    fn scope(self) -> Scope {
        if self.symbol_only {
            Scope::Symbol
        } else if self.semantic_only {
            Scope::Semantic
        } else {
            Scope::Both
        }
    }
}

#[derive(Subcommand, Debug)]
enum IndexCommand {
    /// Print counts, sizes and freshness.
    Status {
        #[command(flatten)]
        scope: ScopeArgs,
    },
    /// Scan the project into the caches.
    Rebuild {
        #[command(flatten)]
        scope: ScopeArgs,
        /// Index at most this many files (debugging).
        #[arg(long, value_name = "N")]
        limit: Option<usize>,
    },
    /// Delete every cached row.
    Clear {
        #[command(flatten)]
        scope: ScopeArgs,
    },
    /// Keep both caches fresh with one file watcher (run until stopped).
    Watch {
        #[command(flatten)]
        scope: ScopeArgs,
    },
}

#[derive(Subcommand, Debug)]
enum SymbolsCommand {
    /// Fuzzy lookup of definitions by name.
    Search {
        /// Symbol name or fragment.
        query: String,
        /// Only return this kind (function, class, struct, ...).
        #[arg(long, value_name = "KIND")]
        kind: Option<String>,
        /// Only search paths matching this glob.
        #[arg(long, value_name = "GLOB")]
        path: Option<String>,
        /// Maximum number of results.
        #[arg(long, default_value_t = 20, value_name = "N")]
        limit: usize,
    },
    /// Reference sites for a symbol.
    Refs {
        /// Exact symbol name.
        name: String,
        /// Only search paths matching this glob.
        #[arg(long, value_name = "GLOB")]
        path: Option<String>,
        /// Maximum number of results.
        #[arg(long, default_value_t = 20, value_name = "N")]
        limit: usize,
    },
    /// Definitions of one file, without bodies.
    Outline {
        /// Project-relative path.
        path: String,
    },
}

#[derive(Args, Debug)]
struct QueryArgs {
    /// Natural-language query.
    text: String,

    /// Number of snippets to return (0 derives it from the budget).
    #[arg(long, default_value_t = 0, value_name = "N")]
    limit: usize,

    /// Token budget for the returned snippets.
    #[arg(long, default_value_t = 8_000, value_name = "TOKENS")]
    budget: usize,

    /// Emit JSON instead of fenced snippets.
    #[arg(long)]
    json: bool,
}

#[derive(Subcommand, Debug)]
enum ConfigCommand {
    /// Print the effective configuration.
    Show,
    /// Print where each config layer lives.
    Path,
    /// Write a commented `.neollmagent/config.toml`.
    Init {
        /// Overwrite an existing file.
        #[arg(long)]
        force: bool,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let no_map_args = MapArgs::default();

    match cli.command {
        Command::Index { command } => {
            let workspace = cli.global.workspace(&no_map_args)?;
            match command {
                IndexCommand::Status { scope } => {
                    commands::index_status(&workspace, scope.scope())?
                }
                IndexCommand::Rebuild { scope, limit } => {
                    commands::index_rebuild(&workspace, scope.scope(), cli.global.quiet, limit)?
                }
                IndexCommand::Clear { scope } => commands::index_clear(&workspace, scope.scope())?,
                IndexCommand::Watch { scope } => {
                    commands::index_watch(&workspace, scope.scope(), cli.global.quiet)?
                }
            }
        }
        Command::Map(map) => {
            let workspace = cli.global.workspace(&map)?;
            commands::map(
                &workspace,
                &commands::MapOptions {
                    files: map.files.clone(),
                    query: map.query.clone(),
                    force: map.force,
                    show_tokens: map.show_repo_map || !cli.global.quiet,
                },
            )?;
        }
        Command::Symbols { command } => {
            let workspace = cli.global.workspace(&no_map_args)?;
            match command {
                SymbolsCommand::Search {
                    query,
                    kind,
                    path,
                    limit,
                } => commands::symbols_search(
                    &workspace,
                    &query,
                    kind.as_deref(),
                    path.as_deref(),
                    limit,
                )?,
                SymbolsCommand::Refs { name, path, limit } => {
                    commands::symbols_refs(&workspace, &name, path.as_deref(), limit)?
                }
                SymbolsCommand::Outline { path } => commands::symbols_outline(&workspace, &path)?,
            }
        }
        Command::Query(args) => {
            let workspace = cli.global.workspace(&no_map_args)?;
            if args.json {
                commands::query_json(&workspace, &args.text, args.limit, args.budget)?;
            } else {
                commands::query(&workspace, &args.text, args.limit, args.budget)?;
            }
        }
        Command::Config { command } => {
            let workspace = cli.global.workspace(&no_map_args)?;
            match command {
                ConfigCommand::Show => commands::config_show(&workspace)?,
                ConfigCommand::Path => commands::config_path(&workspace)?,
                ConfigCommand::Init { force } => commands::config_init(&workspace, force)?,
            }
        }
    }
    Ok(())
}
