//! Read-only tools the agent model can call against the symbol index.
//!
//! These are the four tools from the implementation spec's tool table:
//! `symbol_search`, `symbol_refs`, `file_outline` and `repo_map`. None of them
//! mutate state, so they are always safe to run in parallel with editing.

use std::sync::Arc;

use serde_json::{Value, json};

use crate::error::Result;
use crate::index::SymbolIndex;
use crate::mapper::{MapConfig, MapRefresh, MapRequest, RepoMapper};

/// Text output of a tool call plus bookkeeping.
#[derive(Clone, Debug, Default)]
pub struct ToolOutput {
    /// Text handed back to the model.
    pub text: String,
    /// Number of results included.
    pub hits: usize,
    /// Whether the limit cut the result list short.
    pub truncated: bool,
}

impl ToolOutput {
    fn empty(message: impl Into<String>) -> Self {
        Self {
            text: message.into(),
            hits: 0,
            truncated: false,
        }
    }
}

/// Description of a tool, for the model's tool registry.
#[derive(Clone, Debug)]
pub struct ToolDefinition {
    pub name: &'static str,
    pub description: &'static str,
    pub parameters: Value,
}

/// Access to the symbol index and repository map as agent tools.
#[derive(Debug)]
pub struct SymbolTools {
    index: Arc<SymbolIndex>,
    mapper: Arc<RepoMapper>,
}

impl SymbolTools {
    pub fn new(index: Arc<SymbolIndex>, mapper: Arc<RepoMapper>) -> Self {
        Self { index, mapper }
    }

    pub fn index(&self) -> &Arc<SymbolIndex> {
        &self.index
    }

    pub fn mapper(&self) -> &Arc<RepoMapper> {
        &self.mapper
    }

    /// The tool definitions to advertise to the model.
    pub fn definitions() -> Vec<ToolDefinition> {
        vec![
            ToolDefinition {
                name: "symbol_search",
                description: "Find definitions by fuzzy name. Use this before grepping: \
                              it answers \"where is X defined\" in one call.",
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Symbol name or fragment"},
                        "kind": {"type": "string", "description": "Only return this kind (function, class, struct, ...)"},
                        "path_glob": {"type": "string", "description": "Only search paths matching this glob"},
                        "limit": {"type": "integer", "default": 20}
                    },
                    "required": ["query"]
                }),
            },
            ToolDefinition {
                name: "symbol_refs",
                description: "List every site that references an identifier.",
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Exact identifier"},
                        "path_glob": {"type": "string", "description": "Only search paths matching this glob"},
                        "limit": {"type": "integer", "default": 50}
                    },
                    "required": ["name"]
                }),
            },
            ToolDefinition {
                name: "file_outline",
                description: "Show a file's definitions (name, kind, line, signature).",
                parameters: json!({
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"]
                }),
            },
            ToolDefinition {
                name: "repo_map",
                description: "Show the ranked repository map, optionally focused on \
                              particular files or symbols.",
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "focus_files": {"type": "array", "items": {"type": "string"}},
                        "focus_symbols": {"type": "array", "items": {"type": "string"}},
                        "max_tokens": {"type": "integer"}
                    }
                }),
            },
        ]
    }

    /// `symbol_search(query, kind?, path_glob?, limit = 20)`.
    ///
    /// Rows are `path:line kind signature` with **1-based** line numbers, the
    /// convention editors and `grep -n` use; the index stores 0-based lines.
    pub fn symbol_search(
        &self,
        query: &str,
        kind: Option<&str>,
        path_glob: Option<&str>,
        limit: usize,
    ) -> Result<ToolOutput> {
        let limit = limit.max(1);
        let hits = self
            .index
            .search_symbols(query, kind, path_glob, limit + 1)?;
        if hits.is_empty() {
            return Ok(ToolOutput::empty(format!("no symbols matching {query:?}")));
        }
        let truncated = hits.len() > limit;
        let mut text = String::new();
        for hit in hits.iter().take(limit) {
            text.push_str(&format!(
                "{}:{}: {} {}\n",
                hit.path,
                hit.line + 1,
                hit.kind,
                hit.signature
            ));
        }
        Ok(ToolOutput {
            text,
            hits: hits.len().min(limit),
            truncated,
        })
    }

    /// `symbol_refs(name, path_glob?, limit = 50)`.
    pub fn symbol_refs(
        &self,
        name: &str,
        path_glob: Option<&str>,
        limit: usize,
    ) -> Result<ToolOutput> {
        let limit = limit.max(1);
        let refs = self.index.refs_for(name, path_glob, limit + 1)?;
        if refs.is_empty() {
            let definitions = self.index.defines_by_ident()?.get(name).cloned();
            let hint = match definitions {
                Some(paths) if !paths.is_empty() => {
                    format!(
                        " (defined in {})",
                        paths.into_iter().collect::<Vec<_>>().join(", ")
                    )
                }
                _ => String::new(),
            };
            return Ok(ToolOutput::empty(format!("no references to {name}{hint}")));
        }
        let truncated = refs.len() > limit;
        let mut text = String::new();
        for reference in refs.iter().take(limit) {
            text.push_str(&format!("{}:{}\n", reference.path, reference.line + 1));
        }
        Ok(ToolOutput {
            text,
            hits: refs.len().min(limit),
            truncated,
        })
    }

    /// `file_outline(path)`.
    pub fn file_outline(&self, path: &str) -> Result<ToolOutput> {
        let definitions = self.index.outline(path)?;
        if definitions.is_empty() {
            return Ok(ToolOutput::empty(format!(
                "no indexed definitions in {path} (unparsed, unsupported or empty)"
            )));
        }
        let mut text = String::new();
        for definition in &definitions {
            text.push_str(&format!(
                "{}-{}: {} {}\n",
                definition.line + 1,
                definition.end_line + 1,
                definition.kind,
                definition.signature
            ));
        }
        Ok(ToolOutput {
            text,
            hits: definitions.len(),
            truncated: false,
        })
    }

    /// `repo_map(focus_files?, focus_symbols?, max_tokens?)`.
    pub fn repo_map(
        &self,
        focus_files: &[String],
        focus_symbols: &[String],
        max_tokens: Option<usize>,
    ) -> Result<ToolOutput> {
        let request = MapRequest {
            chat_files: focus_files.to_vec(),
            other_files: Vec::new(),
            mentioned_fnames: focus_files.to_vec(),
            mentioned_idents: focus_symbols.to_vec(),
            force_refresh: max_tokens.is_some(),
        };
        let map = if let Some(max_tokens) = max_tokens {
            let mut config = self.mapper.config().clone();
            config.map_tokens = max_tokens;
            config.refresh = MapRefresh::Always;
            RepoMapper::new(Arc::clone(&self.index), config).build(&request)?
        } else {
            self.mapper.build(&request)?
        };
        Ok(ToolOutput {
            hits: map.entries,
            truncated: map.partial,
            text: map.text,
        })
    }

    /// Dispatch a JSON tool call.
    pub fn dispatch(&self, name: &str, arguments: &Value) -> Result<ToolOutput> {
        let string = |key: &str| arguments.get(key).and_then(Value::as_str);
        let list = |key: &str| -> Vec<String> {
            arguments
                .get(key)
                .and_then(Value::as_array)
                .map(|items| {
                    items
                        .iter()
                        .filter_map(|item| item.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default()
        };
        let limit = |key: &str, default: usize| -> usize {
            arguments
                .get(key)
                .and_then(Value::as_u64)
                .map(|value| value as usize)
                .unwrap_or(default)
        };
        match name {
            "symbol_search" => {
                let query = string("query").unwrap_or_default();
                self.symbol_search(
                    query,
                    string("kind"),
                    string("path_glob"),
                    limit("limit", 20),
                )
            }
            "symbol_refs" => {
                let name = string("name").unwrap_or_default();
                self.symbol_refs(name, string("path_glob"), limit("limit", 50))
            }
            "file_outline" => self.file_outline(string("path").unwrap_or_default()),
            "repo_map" => {
                let max_tokens = arguments
                    .get("max_tokens")
                    .and_then(Value::as_u64)
                    .map(|value| value as usize);
                self.repo_map(&list("focus_files"), &list("focus_symbols"), max_tokens)
            }
            other => Ok(ToolOutput::empty(format!("unknown tool {other:?}"))),
        }
    }

    /// Map configuration, e.g. so the caller can honour `--map-tokens`.
    pub fn map_config(&self) -> &MapConfig {
        self.mapper.config()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::FileStatus;
    use crate::tagger::RawTag;

    fn tools() -> (SymbolTools, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("src.rs"),
            "pub fn render_map() {}\npub struct Widget;\n",
        )
        .unwrap();
        let index = Arc::new(SymbolIndex::open_in_memory(dir.path()).unwrap());
        let tags = vec![
            RawTag {
                name: "render_map".to_string(),
                kind: "function".to_string(),
                line: 1,
                end_line: 1,
                signature: "pub fn render_map() {}".to_string(),
                is_reference: false,
            },
            RawTag {
                name: "Widget".to_string(),
                kind: "struct".to_string(),
                line: 2,
                end_line: 2,
                signature: "pub struct Widget;".to_string(),
                is_reference: false,
            },
        ];
        index
            .upsert_file("src.rs", 1, 40, Some("rust"), FileStatus::Ok, &tags)
            .unwrap();
        let mapper = Arc::new(RepoMapper::new(Arc::clone(&index), MapConfig::default()));
        (SymbolTools::new(index, mapper), dir)
    }

    #[test]
    fn dispatches_search_and_outline() {
        let (tools, _dir) = tools();
        let output = tools
            .dispatch("symbol_search", &json!({"query": "render"}))
            .unwrap();
        // `line: 1` in the index renders as line 2 for readers.
        assert!(
            output.text.contains("src.rs:2: function"),
            "{}",
            output.text
        );

        let output = tools
            .dispatch("file_outline", &json!({"path": "src.rs"}))
            .unwrap();
        assert_eq!(output.hits, 2);
        assert!(output.text.contains("2-2: function"), "{}", output.text);

        let output = tools
            .dispatch("file_outline", &json!({"path": "nope"}))
            .unwrap();
        assert!(output.text.contains("no indexed definitions"));
    }

    #[test]
    fn renders_repo_map_from_disk() {
        let (tools, dir) = tools();
        // The map reads file contents, so write a real file at the root.
        std::fs::write(
            dir.path().join("src.rs"),
            "pub fn render_map() {}\npub struct Widget;\n",
        )
        .unwrap();
        let output = tools.repo_map(&[], &[], None).unwrap();
        assert!(output.text.contains("src.rs"), "{}", output.text);
    }

    #[test]
    fn unknown_tools_are_reported() {
        let (tools, _dir) = tools();
        let output = tools.dispatch("nope", &json!({})).unwrap();
        assert!(output.text.contains("unknown tool"));
    }

    #[test]
    fn catalog_lists_every_dispatched_tool() {
        let (tools, _dir) = tools();
        let names: Vec<&str> = SymbolTools::definitions()
            .iter()
            .map(|definition| definition.name)
            .collect();
        assert_eq!(
            names,
            ["symbol_search", "symbol_refs", "file_outline", "repo_map"]
        );
        for name in names {
            let output = tools.dispatch(name, &json!({})).unwrap();
            assert!(
                !output.text.contains("unknown tool"),
                "{name} is advertised but not dispatched"
            );
        }
    }
}
