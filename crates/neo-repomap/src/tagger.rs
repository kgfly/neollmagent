//! Tree-sitter tags extraction, compatible with the standard `tags.scm` queries.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use tree_sitter::StreamingIterator;
use tree_sitter::{Language, Node, Parser, Query, QueryCursor};

use crate::error::{RepoMapError, Result};
use crate::languages::LanguageDef;

/// A single definition or reference extracted from a source file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawTag {
    pub name: String,
    /// Capture suffix, e.g. `function`, `class`, `method`, `reference`.
    pub kind: String,
    /// Zero-based line of the name.
    pub line: u32,
    /// Zero-based last line of the enclosing definition (equal to `line` for refs).
    pub end_line: u32,
    /// Trimmed first line of the definition (empty for references).
    pub signature: String,
    pub is_reference: bool,
}

impl RawTag {
    pub fn is_definition(&self) -> bool {
        !self.is_reference
    }
}

/// Compiles and caches tags queries, then extracts tags from source text.
///
/// The extractor is `Sync` and can be shared by the rayon parse pool.
#[derive(Default)]
pub struct TagExtractor {
    queries: Mutex<HashMap<&'static str, std::result::Result<Arc<Query>, String>>>,
}

impl TagExtractor {
    pub fn new() -> Self {
        Self::default()
    }

    /// Extract all definitions and references from `source`.
    ///
    /// Query compilation failures are returned as [`RepoMapError::Query`]; the
    /// indexer records the file as `error` and keeps going.
    pub fn extract(&self, language: &LanguageDef, source: &str) -> Result<Vec<RawTag>> {
        let grammar = (language.grammar)();
        let query = self.query_for(language, &grammar)?;

        let mut parser = Parser::new();
        parser
            .set_language(&grammar)
            .map_err(|err| RepoMapError::Grammar {
                language: language.id.to_string(),
                message: err.to_string(),
            })?;
        let tree = parser.parse(source, None).ok_or_else(|| {
            RepoMapError::other(format!("tree-sitter failed to parse {}", language.id))
        })?;

        let mut tags = Vec::new();
        let mut seen: HashSet<(String, String, u32, bool)> = HashSet::new();
        let capture_names = query.capture_names();
        let mut cursor = QueryCursor::new();

        let root = tree.root_node();
        let mut matches = cursor.matches(&query, root, source.as_bytes());
        while let Some(m) = matches.next() {
            // Find the enclosing definition node in this match, if the query
            // provides one (e.g. `@definition.function`).
            let outer = m.captures().iter().find(|capture| {
                let name = capture_names[capture.index as usize];
                name.starts_with("definition.") && !name.starts_with("definition.name")
            });

            for capture in m.captures() {
                let capture_name = capture_names[capture.index as usize];
                let Some(kind) = capture_name.strip_prefix("name.definition.") else {
                    if let Some(kind) = capture_name.strip_prefix("name.reference.") {
                        let node = capture.node;
                        let line = node.start_position().row as u32;
                        let name = node_text(source, node);
                        if name.is_empty() {
                            continue;
                        }
                        let key = (name.to_string(), kind.to_string(), line, true);
                        if seen.insert(key) {
                            tags.push(RawTag {
                                name: name.to_string(),
                                kind: kind.to_string(),
                                line,
                                end_line: line,
                                signature: line_text(source, line),
                                is_reference: true,
                            });
                        }
                    }
                    continue;
                };

                let node = capture.node;
                let name = node_text(source, node);
                if name.is_empty() {
                    continue;
                }
                let def_node = definition_node(node, outer.map(|capture| capture.node), root);
                let start = node.start_position().row as u32;
                let end = inclusive_end_line(&def_node);
                let key = (name.to_string(), kind.to_string(), start, false);
                if seen.insert(key) {
                    tags.push(RawTag {
                        name: name.to_string(),
                        kind: kind.to_string(),
                        line: start,
                        end_line: end,
                        signature: signature_for(source, start, end),
                        is_reference: false,
                    });
                }
            }
        }

        let has_definitions = tags.iter().any(|tag| tag.is_definition());
        let has_references = tags.iter().any(|tag| tag.is_reference);
        if has_definitions && !has_references {
            // Some tags queries only provide definitions (C and C++ are the
            // classic examples). References are back-filled by lexing identifier
            // tokens; we do the same, skipping comments and string literals.
            let masked = mask_comments_and_strings(source);
            for (name, line) in lexical_identifiers(&masked) {
                let key = (name.clone(), "ref".to_string(), line, true);
                if seen.insert(key) {
                    tags.push(RawTag {
                        name,
                        kind: "ref".to_string(),
                        line,
                        end_line: line,
                        signature: String::new(),
                        is_reference: true,
                    });
                }
            }
        }

        Ok(tags)
    }

    fn query_for(&self, language: &LanguageDef, grammar: &Language) -> Result<Arc<Query>> {
        let mut queries = self
            .queries
            .lock()
            .map_err(|_| RepoMapError::other("tags query cache poisoned"))?;

        if let Some(entry) = queries.get(language.id) {
            return match entry {
                Ok(query) => Ok(Arc::clone(query)),
                Err(message) => Err(RepoMapError::Query {
                    language: language.id.to_string(),
                    message: message.clone(),
                }),
            };
        }

        let compiled =
            Query::new(grammar, language.tags_query).map_err(|err| RepoMapError::Query {
                language: language.id.to_string(),
                message: err.to_string(),
            });

        match compiled {
            Ok(query) => {
                let query = Arc::new(query);
                queries.insert(language.id, Ok(Arc::clone(&query)));
                Ok(query)
            }
            Err(err) => {
                queries.insert(language.id, Err(err.to_string()));
                Err(err)
            }
        }
    }
}

fn node_text<'a>(source: &'a str, node: tree_sitter::Node<'_>) -> &'a str {
    node.utf8_text(source.as_bytes()).unwrap_or("")
}

fn line_text(source: &str, line: u32) -> String {
    source
        .lines()
        .nth(line as usize)
        .map(str::trim)
        .unwrap_or("")
        .to_string()
}

/// A definition is anchored on its `@name.definition` capture, so the tag's
/// line is the identifier's line. Some queries capture an enclosing node as
/// the definition (`(declaration_list (function_item ...)) @definition.method`),
/// whose start would point at `impl …` instead of at the function. Walk up only
/// while the ancestor starts on the identifier's line, which keeps the extent of
/// the real definition without crossing into a parent block.
fn definition_node<'tree>(
    name: Node<'tree>,
    outer: Option<Node<'tree>>,
    root: Node<'tree>,
) -> Node<'tree> {
    let line = name.start_position().row;
    let mut best = name;
    let mut current = name.parent();
    while let Some(parent) = current {
        if parent.id() == root.id() || parent.start_position().row != line {
            break;
        }
        best = parent;
        current = parent.parent();
    }
    if best.id() == name.id() {
        outer.unwrap_or(name)
    } else {
        best
    }
}

fn signature_for(source: &str, start: u32, end: u32) -> String {
    for line in start..=end {
        let text = line_text(source, line);
        if !text.is_empty() {
            return text;
        }
    }
    String::new()
}

/// Tree-sitter's end position is exclusive. Convert it to an inclusive line.
fn inclusive_end_line(node: &tree_sitter::Node<'_>) -> u32 {
    let end = node.end_position();
    let row = end.row as u32;
    if end.column == 0 && row > 0 {
        row - 1
    } else {
        row
    }
}

/// Replace comments and string literals with spaces, preserving newlines so
/// line numbers stay valid.
pub(crate) fn mask_comments_and_strings(source: &str) -> String {
    #[derive(Clone, Copy, PartialEq)]
    enum State {
        Normal,
        LineComment,
        BlockComment,
        String(char),
    }

    let bytes = source.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut state = State::Normal;
    let mut i = 0;

    while i < bytes.len() {
        let byte = bytes[i];
        let next = bytes.get(i + 1).copied();
        match state {
            State::Normal => {
                if byte == b'/' && next == Some(b'/') {
                    state = State::LineComment;
                    out.push(b' ');
                    out.push(b' ');
                    i += 2;
                } else if byte == b'/' && next == Some(b'*') {
                    state = State::BlockComment;
                    out.push(b' ');
                    out.push(b' ');
                    i += 2;
                } else if byte == b'#' {
                    state = State::LineComment;
                    out.push(b' ');
                    i += 1;
                } else if byte == b'-' && next == Some(b'-') {
                    state = State::LineComment;
                    out.push(b' ');
                    out.push(b' ');
                    i += 2;
                } else if byte == b'"' || byte == b'\'' || byte == b'`' {
                    state = State::String(byte as char);
                    out.push(b' ');
                    i += 1;
                } else {
                    out.push(byte);
                    i += 1;
                }
            }
            State::LineComment => {
                if byte == b'\n' {
                    state = State::Normal;
                    out.push(b'\n');
                } else {
                    out.push(b' ');
                }
                i += 1;
            }
            State::BlockComment => {
                if byte == b'*' && next == Some(b'/') {
                    state = State::Normal;
                    out.push(b' ');
                    out.push(b' ');
                    i += 2;
                } else {
                    out.push(if byte == b'\n' { b'\n' } else { b' ' });
                    i += 1;
                }
            }
            State::String(quote) => {
                if byte == b'\\' {
                    out.push(b' ');
                    if let Some(escaped) = next {
                        out.push(if escaped == b'\n' { b'\n' } else { b' ' });
                    }
                    i += 2;
                } else if byte == quote as u8 || (quote == '"' && byte == b'\n' && next.is_none()) {
                    state = State::Normal;
                    out.push(b' ');
                    i += 1;
                } else {
                    out.push(if byte == b'\n' { b'\n' } else { b' ' });
                    i += 1;
                }
            }
        }
    }

    String::from_utf8_lossy(&out).into_owned()
}

fn lexical_identifiers(source: &str) -> Vec<(String, u32)> {
    let mut result = Vec::new();
    for (line_index, line) in source.lines().enumerate() {
        let mut current = String::new();
        for ch in line.chars() {
            if ch.is_alphanumeric() || ch == '_' || ch == '$' {
                current.push(ch);
            } else if !current.is_empty() {
                push_identifier(&mut result, &current, line_index as u32);
                current.clear();
            }
        }
        if !current.is_empty() {
            push_identifier(&mut result, &current, line_index as u32);
        }
    }
    result
}

fn push_identifier(result: &mut Vec<(String, u32)>, identifier: &str, line: u32) {
    if identifier.is_empty()
        || identifier
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_digit())
    {
        return;
    }
    if is_keyword(identifier) {
        return;
    }
    result.push((identifier.to_string(), line));
}

fn is_keyword(identifier: &str) -> bool {
    const KEYWORDS: &[&str] = &[
        "abstract",
        "alignas",
        "alignof",
        "and",
        "as",
        "asm",
        "assert",
        "auto",
        "await",
        "become",
        "bool",
        "break",
        "case",
        "catch",
        "char",
        "class",
        "const",
        "constexpr",
        "continue",
        "crate",
        "debugger",
        "decltype",
        "default",
        "defer",
        "def",
        "deinit",
        "delete",
        "do",
        "double",
        "dyn",
        "else",
        "enum",
        "except",
        "explicit",
        "export",
        "extends",
        "extern",
        "false",
        "final",
        "finally",
        "float",
        "fn",
        "for",
        "foreach",
        "friend",
        "from",
        "func",
        "function",
        "goto",
        "if",
        "impl",
        "implements",
        "import",
        "in",
        "inline",
        "instanceof",
        "int",
        "interface",
        "is",
        "lambda",
        "let",
        "long",
        "loop",
        "match",
        "mod",
        "module",
        "move",
        "mut",
        "namespace",
        "new",
        "nil",
        "noexcept",
        "None",
        "not",
        "null",
        "nullptr",
        "object",
        "operator",
        "or",
        "override",
        "package",
        "pass",
        "private",
        "protected",
        "pub",
        "public",
        "raise",
        "readonly",
        "ref",
        "register",
        "return",
        "self",
        "short",
        "signed",
        "sizeof",
        "static",
        "static_cast",
        "struct",
        "super",
        "switch",
        "template",
        "this",
        "throw",
        "trait",
        "true",
        "try",
        "type",
        "typedef",
        "typename",
        "typeof",
        "union",
        "unsafe",
        "unsigned",
        "use",
        "using",
        "var",
        "virtual",
        "void",
        "volatile",
        "where",
        "while",
        "with",
        "yield",
    ];
    KEYWORDS
        .iter()
        .any(|keyword| keyword.eq_ignore_ascii_case(identifier))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::languages;

    #[test]
    fn extracts_rust_definitions_and_references() {
        let source = r#"
struct Widget { value: i32 }

impl Widget {
    fn render(&self) -> i32 {
        helper(self.value)
    }
}

fn helper(value: i32) -> i32 { value }
"#;
        let rust = languages::by_id("rust").expect("rust enabled");
        let tags = TagExtractor::new().extract(rust, source).unwrap();
        let defs: Vec<_> = tags.iter().filter(|tag| tag.is_definition()).collect();
        assert!(
            defs.iter()
                .any(|tag| tag.name == "Widget" && tag.kind == "class")
        );
        assert!(
            defs.iter()
                .any(|tag| tag.name == "render" && tag.kind == "method")
        );
        assert!(
            defs.iter()
                .any(|tag| tag.name == "helper" && tag.kind == "function")
        );
        assert!(
            tags.iter()
                .any(|tag| tag.is_reference && tag.name == "helper")
        );
    }

    #[test]
    fn method_tags_anchor_on_the_identifier_not_the_impl_block() {
        let source = r#"struct Registry;

impl Registry {
    pub fn new() -> Self {
        Self
    }

    pub fn insert(&mut self, name: &str) {}
}
"#;
        let rust = languages::by_id("rust").expect("rust enabled");
        let tags = TagExtractor::new().extract(rust, source).unwrap();
        let methods: Vec<_> = tags
            .iter()
            .filter(|tag| tag.is_definition() && tag.kind == "method")
            .collect();

        let new = methods
            .iter()
            .find(|tag| tag.name == "new")
            .expect("new method");
        assert_eq!(new.line, 3);
        assert_eq!(new.end_line, 5);
        assert_eq!(new.signature, "pub fn new() -> Self {");

        let insert = methods
            .iter()
            .find(|tag| tag.name == "insert")
            .expect("insert method");
        assert_eq!(insert.line, 7);
        assert!(
            insert.signature.starts_with("pub fn insert"),
            "{}",
            insert.signature
        );
        assert!(
            methods.iter().all(|tag| !tag.signature.starts_with("impl")),
            "methods must not inherit the impl block's header"
        );
    }

    #[test]
    fn c_backfills_references_lexically() {
        let source = r#"
#include <stdio.h>
// helper is mentioned in a comment and must not become a reference
struct Point { int x; };
int add(int a, int b) { return a + b; }
int main(void) { return add(1, 2); }
"#;
        let c = languages::by_id("c").expect("c enabled");
        let tags = TagExtractor::new().extract(c, source).unwrap();
        assert!(
            tags.iter()
                .any(|tag| tag.is_definition() && tag.name == "add")
        );
        let names: Vec<_> = tags
            .iter()
            .filter(|tag| tag.is_reference)
            .map(|tag| tag.name.as_str())
            .collect();
        assert!(names.contains(&"add"));
        assert!(names.contains(&"main"));
        assert!(!names.contains(&"helper"));
        assert!(!names.contains(&"return"));
    }

    #[test]
    fn definitions_are_deduplicated() {
        let source = "def one():\n    return 1\n";
        let python = languages::by_id("python").expect("python enabled");
        let tags = TagExtractor::new().extract(python, source).unwrap();
        let defs: Vec<_> = tags.iter().filter(|tag| tag.is_definition()).collect();
        assert_eq!(defs.len(), 1);
        assert_eq!(defs[0].name, "one");
    }
}
