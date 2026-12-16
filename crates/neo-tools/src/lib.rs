//! Built-in tools and the context they run in.
//!
//! Every tool is a small, synchronous object with a JSON Schema the model sees,
//! a [`ToolPlan`] the router uses to decide about parallelism and approvals, and
//! a [`run`](Tool::run) method. Tools only touch what the sandbox allows, spill
//! oversized output instead of flooding the prompt, and record file mutations in
//! the checkpoint store first.
//!
//! ```
//! use neo_tools::{Catalog, SandboxMode, ToolContext};
//! use serde_json::json;
//!
//! let dir = tempfile::tempdir().unwrap();
//! std::fs::write(dir.path().join("a.txt"), "hello\n").unwrap();
//! let ctx = ToolContext::new(dir.path(), SandboxMode::WorkspaceWrite);
//! let catalog = Catalog::builtins();
//! let result = catalog.call(&ctx, "read", &json!({"path": "a.txt"})).unwrap();
//! assert!(result.content.contains("hello"));
//! ```

#![forbid(unsafe_code)]

pub mod checkpoints;
pub mod edit;
pub mod fs_tools;
pub mod misc;
pub mod output;
pub mod search;
pub mod shell;
pub mod symbol;
pub mod todo;
pub mod web;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use neo_llm::ToolSpec;
use neo_protocol::{AgentError, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub use checkpoints::{Checkpoint, CheckpointStore};
pub use output::Spill;
pub use todo::{TodoItem, TodoList};

/// How much the tools are allowed to change.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SandboxMode {
    /// Nothing may be written and no command may run.
    #[serde(alias = "read_only")]
    ReadOnly,
    /// Writes are limited to the workspace roots (the default).
    #[default]
    #[serde(alias = "workspace_write")]
    WorkspaceWrite,
    /// No path or command restrictions; only with an explicit flag.
    #[serde(alias = "danger_full_access")]
    DangerFullAccess,
}

impl SandboxMode {
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "read-only" | "readonly" | "read_only" => Some(Self::ReadOnly),
            "workspace-write" | "workspace_write" | "workspace" | "write" => {
                Some(Self::WorkspaceWrite)
            }
            "danger-full-access" | "danger_full_access" | "full" | "none" => {
                Some(Self::DangerFullAccess)
            }
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::ReadOnly => "read-only",
            Self::WorkspaceWrite => "workspace-write",
            Self::DangerFullAccess => "danger-full-access",
        }
    }

    pub fn allows_writes(&self) -> bool {
        !matches!(self, Self::ReadOnly)
    }

    pub fn allows_commands(&self) -> bool {
        !matches!(self, Self::ReadOnly)
    }
}

/// Everything a tool needs at run time.
pub struct ToolContext {
    /// Workspace root; every relative path resolves against it.
    pub root: PathBuf,
    pub sandbox: SandboxMode,
    /// Extra environment variables from the config `[env]` table.
    pub env: BTreeMap<String, String>,
    /// Output larger than this many bytes is truncated and spilled.
    pub max_output_bytes: usize,
    /// Where oversized output is written.
    pub spill_dir: PathBuf,
    /// Current task list (`todo_write` / `todo_read`).
    pub todos: Mutex<TodoList>,
    /// Snapshot store for mutations (TL-22).
    pub checkpoints: CheckpointStore,
    /// Result recorded by the `finish` tool.
    pub finished: Mutex<Option<Value>>,
}

impl ToolContext {
    /// A context for `root` with default limits and checkpointing off.
    pub fn new(root: impl AsRef<Path>, sandbox: SandboxMode) -> Self {
        let root = root.as_ref().to_path_buf();
        Self {
            checkpoints: CheckpointStore::disabled(&root),
            spill_dir: std::env::temp_dir().join("neo-spill"),
            todos: Mutex::new(TodoList::default()),
            finished: Mutex::new(None),
            env: BTreeMap::new(),
            max_output_bytes: output::DEFAULT_MAX_OUTPUT,
            sandbox,
            root,
        }
    }

    /// Enable the on-disk checkpoint store under the project state directory.
    pub fn with_checkpoints(mut self, enabled: bool) -> Self {
        if enabled {
            self.checkpoints = CheckpointStore::open(&self.root);
        }
        self
    }

    pub fn with_env(mut self, env: BTreeMap<String, String>) -> Self {
        self.env = env;
        self
    }

    pub fn with_max_output(mut self, bytes: usize) -> Self {
        self.max_output_bytes = bytes.max(1024);
        self
    }

    /// Resolve a tool argument path against the workspace root.
    pub fn resolve(&self, path: &str) -> PathBuf {
        let path = Path::new(path);
        if path.is_absolute() {
            path.to_path_buf()
        } else {
            self.root.join(path)
        }
    }

    /// Workspace-relative form of `path`, for messages and the index keys.
    pub fn rel(&self, path: &Path) -> String {
        let relative = path.strip_prefix(&self.root).unwrap_or(path);
        relative
            .to_string_lossy()
            .replace('\\', "/")
            .trim_start_matches('/')
            .to_string()
    }

    /// Reject writes the sandbox does not allow.
    pub fn check_write(&self, path: &Path) -> Result<()> {
        if !self.sandbox.allows_writes() {
            return Err(AgentError::approval(format!(
                "the {} sandbox does not allow writes; re-run with \
                 --sandbox workspace-write to edit files",
                self.sandbox.as_str()
            )));
        }
        if self.sandbox == SandboxMode::DangerFullAccess {
            return Ok(());
        }
        if self.is_inside_workspace(path) {
            return Ok(());
        }
        Err(AgentError::approval(format!(
            "{} is outside the workspace; pass --add-dir to grant it",
            path.display()
        )))
    }

    /// Reject commands the sandbox does not allow.
    pub fn check_commands(&self) -> Result<()> {
        if self.sandbox.allows_commands() {
            return Ok(());
        }
        Err(AgentError::approval(format!(
            "the {} sandbox does not allow running commands",
            self.sandbox.as_str()
        )))
    }

    fn is_inside_workspace(&self, path: &Path) -> bool {
        let absolute = if path.is_absolute() {
            path.to_path_buf()
        } else {
            self.root.join(path)
        };
        let comparable = normalize(&absolute);
        let root = normalize(&self.root);
        comparable.starts_with(&root)
    }

    /// Truncate and spill oversized output (TL-21).
    pub fn limit(&self, tool: &str, text: String) -> (String, Option<Spill>) {
        output::limit(tool, text, self.max_output_bytes, &self.spill_dir)
    }
}

/// Normalize `.`/`..` without touching the filesystem (targets may not exist).
fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::ParentDir => {
                out.pop();
            }
            std::path::Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// What the router learns about a call before running it.
#[derive(Clone, Debug, Default)]
pub struct ToolPlan {
    /// One-line description for approval prompts and logs.
    pub summary: String,
    /// True when the call changes state and must run alone.
    pub mutating: bool,
    /// Primary path the call touches, when it has one.
    pub path: Option<PathBuf>,
}

/// What a tool returns.
#[derive(Clone, Debug, Default)]
pub struct ToolResult {
    /// Text handed to the model.
    pub content: String,
    pub is_error: bool,
    /// Whether the content was shortened.
    pub truncated: bool,
    /// Path of the spilled full output, when there was one.
    pub spill: Option<PathBuf>,
}

impl ToolResult {
    pub fn ok(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            ..Self::default()
        }
    }

    pub fn error(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: true,
            ..Self::default()
        }
    }
}

/// A tool the agent can call.
pub trait Tool: Send + Sync {
    /// Name the model uses.
    fn name(&self) -> &str;

    /// JSON Schema and description advertised to the model.
    fn spec(&self) -> ToolSpec;

    /// True when the call changes files or process state.
    fn mutating(&self) -> bool {
        false
    }

    /// Describe the call without running it.
    fn plan(&self, args: &Value) -> Result<ToolPlan> {
        let path = args
            .get("path")
            .or_else(|| args.get("file"))
            .and_then(Value::as_str)
            .map(PathBuf::from);
        Ok(ToolPlan {
            summary: format!("{} {}", self.name(), args),
            mutating: self.mutating(),
            path,
        })
    }

    /// Run the call.
    fn run(&self, ctx: &ToolContext, args: &Value) -> Result<ToolResult>;
}

/// The registry of tools available to an agent.
#[derive(Default)]
pub struct Catalog {
    tools: Vec<Box<dyn Tool>>,
}

impl std::fmt::Debug for Catalog {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Catalog")
            .field("tools", &self.names())
            .finish()
    }
}

impl Catalog {
    /// An empty catalog.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a tool, replacing one with the same name.
    pub fn register(&mut self, tool: Box<dyn Tool>) -> &mut Self {
        let name = tool.name().to_string();
        self.tools.retain(|existing| existing.name() != name);
        self.tools.push(tool);
        self
    }

    /// Register several tools.
    pub fn register_all(&mut self, tools: Vec<Box<dyn Tool>>) -> &mut Self {
        for tool in tools {
            self.register(tool);
        }
        self
    }

    /// Drop tools by name (TL-20 `disabled_tools`).
    pub fn disable(&mut self, names: &[String]) -> &mut Self {
        self.tools
            .retain(|tool| !names.iter().any(|name| name == tool.name()));
        self
    }

    /// Keep only tools whose name is in `names` (TL-20 `enabled_tools`).
    pub fn retain_only(&mut self, names: &[String]) -> &mut Self {
        self.tools
            .retain(|tool| names.iter().any(|name| name == tool.name()));
        self
    }

    /// Tool names, sorted.
    pub fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .tools
            .iter()
            .map(|tool| tool.name().to_string())
            .collect();
        names.sort();
        names
    }

    pub fn get(&self, name: &str) -> Option<&dyn Tool> {
        self.tools
            .iter()
            .find(|tool| tool.name() == name)
            .map(|tool| tool.as_ref())
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    pub fn len(&self) -> usize {
        self.tools.len()
    }

    /// Schemas for every registered tool.
    pub fn specs(&self) -> Vec<ToolSpec> {
        let mut specs: Vec<ToolSpec> = self.tools.iter().map(|tool| tool.spec()).collect();
        specs.sort_by(|left, right| left.name.cmp(&right.name));
        specs
    }

    /// Run a tool by name.
    pub fn call(&self, ctx: &ToolContext, name: &str, args: &Value) -> Result<ToolResult> {
        let tool = self.get(name).ok_or_else(|| {
            AgentError::agent(format!(
                "unknown tool {name:?}; available: {}",
                self.names().join(", ")
            ))
        })?;
        tool.run(ctx, args)
    }

    /// Plan a call by name.
    pub fn plan(&self, name: &str, args: &Value) -> Result<ToolPlan> {
        let tool = self
            .get(name)
            .ok_or_else(|| AgentError::agent(format!("unknown tool {name:?}")))?;
        tool.plan(args)
    }

    /// The default set of tools for a run.
    ///
    /// `index` and `semantic` attach the code-cache tools when the caches are
    /// enabled (TL-13); without them the symbol tools are simply absent.
    pub fn builtins() -> Self {
        let mut catalog = Self::new();
        catalog.register_all(fs_tools::tools());
        catalog.register_all(edit::tools());
        catalog.register_all(search::tools());
        catalog.register_all(shell::tools());
        catalog.register_all(web::tools());
        catalog.register_all(todo::tools());
        catalog.register_all(misc::tools());
        catalog
    }

    /// Add the symbol-cache tools (TL-13).
    pub fn with_symbol_tools(
        mut self,
        index: std::sync::Arc<neo_repomap::SymbolIndex>,
        mapper: std::sync::Arc<neo_repomap::RepoMapper>,
    ) -> Self {
        for tool in symbol::symbol_tools(index, mapper) {
            self.register(tool);
        }
        self
    }

    /// Add the semantic-cache search tool.
    pub fn with_semantic_tool(
        mut self,
        index: std::sync::Arc<neo_semantic::SemanticIndex>,
    ) -> Self {
        self.register(Box::new(symbol::SemanticSearch::new(index)));
        self
    }
}

/// Read a required string argument.
pub(crate) fn arg_str<'a>(args: &'a Value, key: &str) -> Result<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| AgentError::agent(format!("missing required string argument {key:?}")))
}

/// Read an optional string argument.
pub(crate) fn arg_opt_str<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key).and_then(Value::as_str)
}

/// Read an optional integer argument.
pub(crate) fn arg_usize(args: &Value, key: &str) -> Option<usize> {
    args.get(key)
        .and_then(Value::as_u64)
        .map(|value| value as usize)
}

/// Read an optional boolean argument.
pub(crate) fn arg_bool(args: &Value, key: &str) -> Option<bool> {
    args.get(key).and_then(Value::as_bool)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sandbox_modes_parse_and_report() {
        assert_eq!(SandboxMode::parse("read-only"), Some(SandboxMode::ReadOnly));
        assert_eq!(
            SandboxMode::parse("workspace-write"),
            Some(SandboxMode::WorkspaceWrite)
        );
        assert_eq!(
            SandboxMode::parse("danger-full-access"),
            Some(SandboxMode::DangerFullAccess)
        );
        assert_eq!(SandboxMode::parse("nope"), None);
        assert!(!SandboxMode::ReadOnly.allows_writes());
        assert!(SandboxMode::WorkspaceWrite.allows_commands());
    }

    #[test]
    fn read_only_blocks_writes_and_commands() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = ToolContext::new(dir.path(), SandboxMode::ReadOnly);
        let error = ctx.check_write(&dir.path().join("a.txt")).unwrap_err();
        assert_eq!(error.exit_code(), neo_protocol::ExitCode::ApprovalDenied);
        assert!(ctx.check_commands().is_err());
    }

    #[test]
    fn workspace_write_rejects_paths_outside_the_workspace() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = ToolContext::new(dir.path(), SandboxMode::WorkspaceWrite);
        ctx.check_write(&dir.path().join("inside.txt")).unwrap();
        assert!(ctx.check_write(Path::new("/etc/passwd")).is_err());
        // `..` cannot escape either.
        assert!(ctx.check_write(&dir.path().join("../escape.txt")).is_err());
    }

    #[test]
    fn relative_paths_resolve_against_the_root() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = ToolContext::new(dir.path(), SandboxMode::WorkspaceWrite);
        assert_eq!(ctx.resolve("src/lib.rs"), dir.path().join("src/lib.rs"));
        assert_eq!(ctx.rel(&dir.path().join("src/lib.rs")), "src/lib.rs");
    }

    #[test]
    fn catalog_registers_replaces_and_filters() {
        let mut catalog = Catalog::builtins();
        let names = catalog.names();
        assert!(names.contains(&"read".to_string()));
        assert!(names.contains(&"bash".to_string()));
        assert!(names.contains(&"grep".to_string()));
        assert!(
            catalog
                .specs()
                .iter()
                .all(|spec| !spec.description.is_empty())
        );

        let count = catalog.len();
        catalog.register(Box::new(misc::Think));
        assert_eq!(catalog.len(), count, "same name replaces");

        catalog.disable(&["bash".to_string()]);
        assert!(catalog.get("bash").is_none());
        assert!(catalog.plan("bash", &serde_json::json!({})).is_err());
    }

    #[test]
    fn unknown_tools_report_the_available_ones() {
        let catalog = Catalog::builtins();
        let error = catalog
            .call(
                &ToolContext::new(".", SandboxMode::ReadOnly),
                "nope",
                &Value::Null,
            )
            .unwrap_err();
        assert!(error.message().contains("unknown tool"));
        assert!(error.message().contains("read"));
    }
}
