//! Tools backed by the two code caches: the symbol index and the semantic index.
//!
//! These are thin adapters. The interesting logic lives in
//! `neo_repomap::tools::SymbolTools` and `neo_semantic::retrieval`; all that
//! happens here is translating JSON arguments into those calls and turning the
//! output into a [`ToolResult`] with the usual truncation rules.

use std::sync::Arc;

use neo_llm::ToolSpec;
use neo_protocol::{AgentError, Result};
use neo_repomap::{RepoMapper, SymbolIndex, SymbolTools};
use neo_semantic::{RetrievalConfig, SemanticIndex, format_snippets, retrieve};
use serde_json::{Value, json};

use crate::{Tool, ToolContext, ToolPlan, ToolResult, arg_opt_str, arg_str, arg_usize};

/// Context length assumed when the model's window is unknown.
const ASSUMED_CONTEXT: usize = 128_000;
/// Token budget for one semantic search result.
const SEMANTIC_BUDGET: usize = 4_000;

/// The four symbol-index tools.
pub fn symbol_tools(index: Arc<SymbolIndex>, mapper: Arc<RepoMapper>) -> Vec<Box<dyn Tool>> {
    let tools = Arc::new(SymbolTools::new(index, mapper));
    vec![
        Box::new(SymbolSearch {
            tools: Arc::clone(&tools),
        }),
        Box::new(SymbolRefs {
            tools: Arc::clone(&tools),
        }),
        Box::new(FileOutline {
            tools: Arc::clone(&tools),
        }),
        Box::new(RepoMap { tools }),
    ]
}

/// Wrap a `Sourcegraph`-free symbol lookup in a [`ToolResult`].
fn finish(ctx: &ToolContext, name: &str, output: neo_repomap::tools::ToolOutput) -> ToolResult {
    let text = if !output.truncated {
        output.text
    } else {
        format!("{}\n(more results available; raise `limit`)", output.text)
    };
    let (content, spill) = ctx.limit(name, text);
    ToolResult {
        content,
        truncated: output.truncated || spill.is_some(),
        spill: spill.map(|spill| spill.path),
        is_error: false,
    }
}

/// `symbol_search(query, kind?, path_glob?, limit?)`
pub struct SymbolSearch {
    tools: Arc<SymbolTools>,
}

impl Tool for SymbolSearch {
    fn name(&self) -> &str {
        "symbol_search"
    }

    fn spec(&self) -> ToolSpec {
        spec_from(&SymbolTools::definitions(), "symbol_search")
    }

    fn plan(&self, args: &Value) -> Result<ToolPlan> {
        Ok(ToolPlan {
            summary: format!(
                "symbol_search {:?}",
                arg_opt_str(args, "query").unwrap_or("<missing>")
            ),
            mutating: false,
            path: None,
        })
    }

    fn run(&self, ctx: &ToolContext, args: &Value) -> Result<ToolResult> {
        let output = self
            .tools
            .dispatch(self.name(), args)
            .map_err(map_error)?;
        Ok(finish(ctx, self.name(), output))
    }
}

/// `symbol_refs(name, path_glob?, limit?)`
pub struct SymbolRefs {
    tools: Arc<SymbolTools>,
}

impl Tool for SymbolRefs {
    fn name(&self) -> &str {
        "symbol_refs"
    }

    fn spec(&self) -> ToolSpec {
        spec_from(&SymbolTools::definitions(), "symbol_refs")
    }

    fn run(&self, ctx: &ToolContext, args: &Value) -> Result<ToolResult> {
        let output = self
            .tools
            .dispatch(self.name(), args)
            .map_err(map_error)?;
        Ok(finish(ctx, self.name(), output))
    }
}

/// `file_outline(path)`
pub struct FileOutline {
    tools: Arc<SymbolTools>,
}

impl Tool for FileOutline {
    fn name(&self) -> &str {
        "file_outline"
    }

    fn spec(&self) -> ToolSpec {
        spec_from(&SymbolTools::definitions(), "file_outline")
    }

    fn run(&self, ctx: &ToolContext, args: &Value) -> Result<ToolResult> {
        let output = self
            .tools
            .dispatch(self.name(), args)
            .map_err(map_error)?;
        Ok(finish(ctx, self.name(), output))
    }
}

/// `repo_map(focus_files?, focus_symbols?, max_tokens?)`
pub struct RepoMap {
    tools: Arc<SymbolTools>,
}

impl Tool for RepoMap {
    fn name(&self) -> &str {
        "repo_map"
    }

    fn spec(&self) -> ToolSpec {
        spec_from(&SymbolTools::definitions(), "repo_map")
    }

    fn run(&self, ctx: &ToolContext, args: &Value) -> Result<ToolResult> {
        let output = self
            .tools
            .dispatch(self.name(), args)
            .map_err(map_error)?;
        Ok(finish(ctx, self.name(), output))
    }
}

/// `semantic_search(query, limit?)`
pub struct SemanticSearch {
    index: Arc<SemanticIndex>,
    config: RetrievalConfig,
}

impl SemanticSearch {
    pub fn new(index: Arc<SemanticIndex>) -> Self {
        Self {
            index,
            config: RetrievalConfig::default(),
        }
    }

    /// Use the `[semantic.retrieval]` settings from the config file.
    pub fn with_config(mut self, config: RetrievalConfig) -> Self {
        self.config = config;
        self
    }
}

impl Tool for SemanticSearch {
    fn name(&self) -> &str {
        "semantic_search"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "semantic_search".to_string(),
            description: "Find code by meaning rather than by exact name: describe what a \
                          piece of code does. Best when you do not know the identifier; use \
                          `symbol_search` or `grep` when you do."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural-language description"},
                    "limit": {"type": "integer", "minimum": 1, "description": "Maximum snippets"}
                },
                "required": ["query"],
                "additionalProperties": false
            }),
        }
    }

    fn plan(&self, args: &Value) -> Result<ToolPlan> {
        Ok(ToolPlan {
            summary: format!(
                "semantic_search {:?}",
                arg_opt_str(args, "query").unwrap_or("<missing>")
            ),
            mutating: false,
            path: None,
        })
    }

    fn run(&self, ctx: &ToolContext, args: &Value) -> Result<ToolResult> {
        let query = arg_str(args, "query")?;
        let mut config = self.config.clone();
        if let Some(limit) = arg_usize(args, "limit") {
            config.n_final = Some(limit.max(1));
        }
        let hits = retrieve(&self.index, query, &config, ASSUMED_CONTEXT).map_err(|error| {
            AgentError::agent(format!("semantic search failed: {error}"))
        })?;
        if hits.is_empty() {
            return Ok(ToolResult::ok(format!(
                "no semantic matches for {query:?}; the semantic cache may be disabled or \
                 still indexing"
            )));
        }
        let body = format_snippets(&hits, &config, SEMANTIC_BUDGET);
        let (content, spill) = ctx.limit(self.name(), body);
        Ok(ToolResult {
            content,
            truncated: spill.is_some(),
            spill: spill.map(|spill| spill.path),
            is_error: false,
        })
    }
}

fn spec_from(definitions: &[neo_repomap::tools::ToolDefinition], name: &str) -> ToolSpec {
    match definitions.iter().find(|definition| definition.name == name) {
        Some(definition) => ToolSpec {
            name: definition.name.to_string(),
            description: definition.description.to_string(),
            parameters: definition.parameters.clone(),
        },
        // The definitions table is static; a miss means the two drifted apart.
        None => ToolSpec {
            name: name.to_string(),
            description: format!("{name} (no schema registered)"),
            parameters: json!({"type": "object", "properties": {}}),
        },
    }
}

fn map_error(error: neo_repomap::RepoMapError) -> AgentError {
    AgentError::agent(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SandboxMode;
    use neo_repomap::tagger::RawTag;
    use serde_json::json;

    fn symbol_ctx(dir: &tempfile::TempDir) -> ToolContext {
        std::fs::write(
            dir.path().join("src.rs"),
            "pub fn render_map() {}\npub struct Widget;\n",
        )
        .unwrap();
        ToolContext::new(dir.path(), SandboxMode::WorkspaceWrite)
    }

    fn symbol_catalog(dir: &tempfile::TempDir) -> crate::Catalog {
        let index = Arc::new(SymbolIndex::open_in_memory(dir.path()).unwrap());
        let tags = vec![RawTag {
            name: "render_map".to_string(),
            kind: "function".to_string(),
            line: 0,
            end_line: 0,
            signature: "pub fn render_map() {}".to_string(),
            is_reference: false,
        }];
        index
            .upsert_file(
                "src.rs",
                1,
                12,
                Some("rust"),
                neo_repomap::FileStatus::Ok,
                &tags,
            )
            .expect("index the fixture");
        let map_config = neo_repomap::MapConfig::default();
        let mapper = Arc::new(RepoMapper::new(Arc::clone(&index), map_config));
        crate::Catalog::new().with_symbol_tools(index, mapper)
    }

    #[test]
    fn symbol_search_finds_definitions() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = symbol_ctx(&dir);
        let catalog = symbol_catalog(&dir);
        let result = catalog
            .call(&ctx, "symbol_search", &json!({"query": "render"}))
            .unwrap();
        assert!(!result.is_error);
        assert!(result.content.contains("src.rs:1: function"), "{}", result.content);
    }

    #[test]
    fn file_outline_and_repo_map_answer() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = symbol_ctx(&dir);
        let catalog = symbol_catalog(&dir);

        let outline = catalog
            .call(&ctx, "file_outline", &json!({"path": "src.rs"}))
            .unwrap();
        assert!(outline.content.contains("render_map"));

        let map = catalog.call(&ctx, "repo_map", &json!({})).unwrap();
        assert!(!map.is_error);
        assert!(map.content.contains("src.rs"), "{}", map.content);
    }

    #[test]
    fn symbol_tools_expose_schemas() {
        let dir = tempfile::tempdir().unwrap();
        let catalog = symbol_catalog(&dir);
        let names = catalog.names();
        for expected in ["symbol_search", "symbol_refs", "file_outline", "repo_map"] {
            assert!(names.iter().any(|name| name == expected), "{expected} missing");
        }
        let spec = catalog.get("symbol_search").unwrap().spec();
        assert_eq!(spec.parameters["required"][0], "query");
    }

    #[test]
    fn missing_symbols_are_reported_not_errors() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = symbol_ctx(&dir);
        let catalog = symbol_catalog(&dir);
        let result = catalog
            .call(&ctx, "symbol_search", &json!({"query": "zzz"}))
            .unwrap();
        assert!(!result.is_error);
        assert!(result.content.contains("no symbols"));
    }

    #[test]
    fn semantic_tool_requires_a_query() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = ToolContext::new(dir.path(), SandboxMode::ReadOnly);
        // Build a semantic index over an empty tree; the tool must still validate.
        let embedder = neo_semantic::embedder_for("hash", neo_semantic::DEFAULT_DIM)
            .expect("hash embedder");
        let index = SemanticIndex::open(
            dir.path(),
            embedder,
            neo_semantic::SemanticConfig::default(),
        )
        .expect("open semantic index");
        let tool = SemanticSearch::new(Arc::new(index));
        let error = tool.run(&ctx, &json!({})).unwrap_err();
        assert!(error.message().contains("query"));
        let spec = tool.spec();
        assert_eq!(spec.name, "semantic_search");
    }
}
