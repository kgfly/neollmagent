//! AST-aware chunking: one chunk per top-level definition.
//!
//! Files are split at top-level definitions; function and class bodies are
//! collapsed to `{ ... }` for the *embedding* text (so a 300-line body does not
//! drown the signature) while the full text is kept for retrieval snippets.

use tree_sitter::{Node, Parser};

use neo_repomap::languages::{self, LanguageDef};

/// Largest chunk handed to the embedder, in characters.
pub const DEFAULT_MAX_CHARS: usize = 1500;
/// Chunks below this size are merged into a neighbour.
pub const DEFAULT_MIN_CHARS: usize = 120;
/// Line overlap used by the fallback, non-AST splitter.
pub const DEFAULT_OVERLAP_LINES: usize = 3;

/// Chunker knobs (`[semantic]` in the config file).
#[derive(Clone, Debug)]
pub struct ChunkConfig {
    pub max_chars: usize,
    pub min_chars: usize,
    pub overlap_lines: usize,
}

impl Default for ChunkConfig {
    fn default() -> Self {
        Self {
            max_chars: DEFAULT_MAX_CHARS,
            min_chars: DEFAULT_MIN_CHARS,
            overlap_lines: DEFAULT_OVERLAP_LINES,
        }
    }
}

/// One indexable unit of a file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chunk {
    pub path: String,
    pub start_line: u32,
    pub end_line: u32,
    /// `function`, `struct`, ... or `block` for fallback chunks.
    pub kind: String,
    /// First line of the chunk, truncated; used for display.
    pub signature: String,
    /// Full chunk text, returned to the model.
    pub text: String,
    /// Body-collapsed text that is actually embedded.
    pub embed_text: String,
}

impl Chunk {
    pub fn line_count(&self) -> usize {
        (self.end_line.saturating_sub(self.start_line) + 1) as usize
    }
}

/// Node kinds whose children are collapsed (`collapseChildren`).
const BODY_KINDS: &[&str] = &[
    "block",
    "statement_block",
    "class_body",
    "declaration_list",
    "function_body",
    "compound_statement",
    "field_declaration_list",
    "enum_body",
];

/// Split `source` into chunks.
pub fn chunk_source(path: &str, source: &str, config: &ChunkConfig) -> Vec<Chunk> {
    if source.trim().is_empty() {
        return Vec::new();
    }
    let language = languages::for_path(std::path::Path::new(path));
    match language.and_then(|language| chunk_ast(path, source, language, config)) {
        Some(chunks) if !chunks.is_empty() => chunks,
        _ => chunk_lines(path, source, config),
    }
}

fn chunk_ast(
    path: &str,
    source: &str,
    language: &LanguageDef,
    config: &ChunkConfig,
) -> Option<Vec<Chunk>> {
    let grammar = (language.grammar)();
    let mut parser = Parser::new();
    parser.set_language(&grammar).ok()?;
    let tree = parser.parse(source, None)?;

    let lines: Vec<&str> = source.lines().collect();
    if lines.is_empty() {
        return None;
    }
    let last_line = lines.len() - 1;
    let starts = line_starts(source);

    // Collect top-level definitions, keeping whole-file text when there are none.
    let mut pieces: Vec<Piece> = Vec::new();
    let root = tree.root_node();
    let mut cursor = tree.walk();
    for child in root.children(&mut cursor) {
        if !child.is_named() {
            continue;
        }
        // Node end positions are exclusive *and* some grammars (Rust's
        // `line_comment`) run to column 0 of the following row, so the row has
        // to come from the last byte the node covers rather than from
        // `end_position()`.
        let start = line_of(&starts, child.start_byte());
        let end = if child.end_byte() > child.start_byte() {
            line_of(&starts, child.end_byte() - 1)
        } else {
            start
        };
        if end < start || start > last_line {
            continue;
        }
        let end = end.min(last_line);
        let text = lines[start..=end].join("\n");
        if text.trim().is_empty() {
            continue;
        }
        pieces.push(Piece {
            start_line: start as u32,
            end_line: end as u32,
            kind: child.kind().to_string(),
            text: text.clone(),
            embed_text: collapse_body(child, source),
        });
    }
    if pieces.is_empty() {
        return None;
    }

    Some(pack(path, pieces, config))
}

/// Byte offset at which each line starts.
fn line_starts(source: &str) -> Vec<usize> {
    let mut starts = vec![0usize];
    starts.extend(
        source
            .bytes()
            .enumerate()
            .filter(|(_, byte)| *byte == b'\n')
            .map(|(index, _)| index + 1),
    );
    starts
}

/// Row containing `byte`, mirroring `str::lines`.
fn line_of(starts: &[usize], byte: usize) -> usize {
    starts
        .partition_point(|start| *start <= byte)
        .saturating_sub(1)
}

struct Piece {
    start_line: u32,
    end_line: u32,
    kind: String,
    text: String,
    embed_text: String,
}

fn pack(path: &str, pieces: Vec<Piece>, config: &ChunkConfig) -> Vec<Chunk> {
    let mut chunks: Vec<Chunk> = Vec::new();
    let mut current: Vec<Piece> = Vec::new();
    let mut current_chars = 0usize;

    let flush = |current: &mut Vec<Piece>, chunks: &mut Vec<Chunk>| {
        if current.is_empty() {
            return;
        }
        let first = &current[0];
        let last = &current[current.len() - 1];
        let text = current
            .iter()
            .map(|piece| piece.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let embed_text = current
            .iter()
            .map(|piece| piece.embed_text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let kind = if current.len() == 1 {
            first.kind.clone()
        } else {
            "block".to_string()
        };
        chunks.push(Chunk {
            path: path.to_string(),
            start_line: first.start_line,
            end_line: last.end_line,
            kind,
            signature: signature_of(&text),
            text,
            embed_text,
        });
        current.clear();
    };

    for piece in pieces {
        let piece_chars = piece.embed_text.chars().count();
        if piece_chars > config.max_chars {
            // A single huge definition (minified data, generated code): fall
            // back to the line splitter for this piece alone.
            flush(&mut current, &mut chunks);
            current_chars = 0;
            let lines: Vec<&str> = piece.text.lines().collect();
            let mut offset = 0usize;
            for piece_lines in split_line_windows(&lines, config.max_chars) {
                let start = piece.start_line as usize + offset;
                let end = start + piece_lines.len().saturating_sub(1);
                offset += piece_lines.len();
                let text = piece_lines.join("\n");
                chunks.push(Chunk {
                    path: path.to_string(),
                    start_line: start as u32,
                    end_line: end as u32,
                    kind: piece.kind.clone(),
                    signature: signature_of(&text),
                    embed_text: text.clone(),
                    text,
                });
            }
            continue;
        }
        if !current.is_empty() && current_chars + piece_chars > config.max_chars {
            flush(&mut current, &mut chunks);
            current_chars = 0;
        }
        current_chars += piece_chars;
        current.push(piece);
    }
    flush(&mut current, &mut chunks);

    // Merge trailing fragments that are too small to embed meaningfully,
    // as long as the merge keeps the result inside the chunk budget.
    if chunks.len() > 1 {
        let last = chunks.len() - 1;
        let combined = chunks[last - 1].embed_text.chars().count()
            + 1
            + chunks[last].embed_text.chars().count();
        if chunks[last].text.chars().count() < config.min_chars && combined <= config.max_chars {
            let tail = chunks.pop().unwrap();
            let previous = chunks.last_mut().unwrap();
            previous.end_line = tail.end_line;
            previous.text.push('\n');
            previous.text.push_str(&tail.text);
            previous.embed_text.push('\n');
            previous.embed_text.push_str(&tail.embed_text);
        }
    }
    chunks
}

fn chunk_lines(path: &str, source: &str, config: &ChunkConfig) -> Vec<Chunk> {
    let lines: Vec<&str> = source.lines().collect();
    let total = lines.len();
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < total {
        let mut end = start;
        let mut size = 0usize;
        while end < total {
            let line_chars = lines[end].chars().count() + 1;
            if end > start && size + line_chars > config.max_chars {
                break;
            }
            size += line_chars;
            end += 1;
        }
        let text = lines[start..end].join("\n");
        chunks.push(Chunk {
            path: path.to_string(),
            start_line: start as u32,
            end_line: (end - 1) as u32,
            kind: "block".to_string(),
            signature: signature_of(&text),
            embed_text: text.clone(),
            text,
        });
        if end >= total {
            break;
        }
        start = end.saturating_sub(config.overlap_lines).max(start + 1);
    }
    chunks
}

/// Split lines into windows of at most `max_chars`, never breaking a line
/// unless a single line exceeds the budget.
fn split_line_windows<'a>(lines: &[&'a str], max_chars: usize) -> Vec<Vec<&'a str>> {
    let mut windows: Vec<Vec<&str>> = Vec::new();
    let mut current: Vec<&str> = Vec::new();
    let mut size = 0usize;
    for line in lines {
        let line_chars = line.chars().count() + 1;
        if !current.is_empty() && size + line_chars > max_chars {
            windows.push(std::mem::take(&mut current));
            size = 0;
        }
        current.push(line);
        size += line_chars;
    }
    if !current.is_empty() {
        windows.push(current);
    }
    windows
}

fn signature_of(text: &str) -> String {
    text.lines()
        .find(|line| !line.trim().is_empty())
        .map(|line| line.trim().chars().take(200).collect())
        .unwrap_or_default()
}

/// Replace a definition's body with `{ ... }` (`collapseChildren`).
fn collapse_body(node: Node<'_>, source: &str) -> String {
    let mut cursor = node.walk();
    let body = node
        .children(&mut cursor)
        .find(|child| child.is_named() && BODY_KINDS.contains(&child.kind()));
    let Some(body) = body else {
        return source[node.start_byte()..node.end_byte()].to_string();
    };
    if body.start_byte() <= node.start_byte() {
        return source[node.start_byte()..node.end_byte()].to_string();
    }
    let head = source[node.start_byte()..body.start_byte()].trim_end();
    format!("{head} {{ ... }}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_rust_definitions_and_collapses_bodies() {
        let source = r#"use std::fmt;

pub struct Widget {
    value: i32,
}

impl Widget {
    pub fn render(&self) -> i32 {
        let mut total = 0;
        total += self.value;
        total
    }

    pub fn reset(&mut self) {
        self.value = 0;
    }
}

pub fn helper() -> i32 {
    42
}
"#;
        // A file that fits in one chunk is kept whole.
        let chunks = chunk_source("src/widget.rs", source, &ChunkConfig::default());
        assert_eq!(chunks.len(), 1, "{chunks:#?}");
        assert!(chunks[0].text.contains("total += self.value"));
        assert!(!chunks[0].embed_text.contains("total += self.value"));
        assert!(
            chunks[0].embed_text.contains("{ ... }"),
            "{:?}",
            chunks[0].embed_text
        );
        assert!(!chunks[0].signature.is_empty());

        // A chunk budget smaller than the file splits it at top-level nodes.
        let config = ChunkConfig {
            max_chars: 40,
            ..ChunkConfig::default()
        };
        let chunks = chunk_source("src/widget.rs", source, &config);
        assert!(chunks.len() >= 2, "{chunks:#?}");
        assert!(chunks.iter().all(|chunk| chunk.path == "src/widget.rs"));
        assert!(chunks.iter().any(|chunk| chunk.kind == "impl_item"));
        assert!(
            chunks
                .iter()
                .any(|chunk| chunk.embed_text.contains("{ ... }")
                    && chunk.text.contains("total += self.value")),
            "{chunks:#?}"
        );
        assert!(chunks[0].end_line >= chunks[0].start_line);
    }

    #[test]
    fn falls_back_to_line_chunks_for_unknown_languages() {
        let source = (0..200)
            .map(|index| format!("line {index}"))
            .collect::<Vec<_>>()
            .join("\n");
        let config = ChunkConfig {
            max_chars: 100,
            ..ChunkConfig::default()
        };
        let chunks = chunk_source("notes.txt", &source, &config);
        assert!(chunks.len() > 5);
        assert!(chunks.iter().all(|chunk| chunk.kind == "block"));
        assert_eq!(chunks[0].start_line, 0);
    }

    #[test]
    fn empty_files_produce_no_chunks() {
        assert!(chunk_source("a.rs", "   \n\n", &ChunkConfig::default()).is_empty());
    }

    #[test]
    fn chunk_text_matches_the_source_lines_exactly() {
        // Rust's grammar runs a `line_comment` to column 0 of the next row, so
        // an inclusive row taken from `end_position()` would repeat a line in
        // every doc comment.
        let source = "//! one\n//! two\n\n// note\npub fn run() -> i32 {\n    1\n}\n";
        let chunks = chunk_source("src/lib.rs", source, &ChunkConfig::default());
        let lines: Vec<&str> = source.lines().collect();
        assert_eq!(chunks.len(), 1, "{chunks:#?}");
        assert_eq!(chunks[0].start_line, 0);
        assert_eq!(chunks[0].end_line as usize, lines.len() - 1);
        // Pieces are joined without the blank lines between definitions, so the
        // chunk text must be an ordered subsequence of the file — and in
        // particular must not repeat the line after a comment.
        let mut cursor = 0usize;
        for line in chunks[0].text.lines() {
            let Some(offset) = lines[cursor..]
                .iter()
                .position(|candidate| *candidate == line)
            else {
                panic!(
                    "{line:?} is missing or out of order in {:#?}",
                    chunks[0].text
                );
            };
            cursor += offset + 1;
        }
    }
}
