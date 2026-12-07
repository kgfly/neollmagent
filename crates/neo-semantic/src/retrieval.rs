//! Retrieval policy: how many chunks to fetch (`nRetrieve`), how many to keep
//! (`nFinal`), and how to trim each snippet.
//!
//! Both counts derive from the model's context length, and the candidates are
//! optionally reranked before truncating, so the semantic cache behaves
//! predictably inside a bigger prompt budget.

use serde::{Deserialize, Serialize};

use neo_repomap::tokens::count_tokens;

use crate::Result;
use crate::index::{ScoredChunk, SemanticIndex};

/// Chunks returned when the context length is unknown.
pub const DEFAULT_N_FINAL: usize = 25;
/// Token budget per returned snippet.
pub const TOKENS_PER_SNIPPET: usize = 512;

/// Retrieval settings (`[semantic]` in the config file).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct RetrievalConfig {
    /// Chunks kept after truncation; `None` derives it from the context length.
    pub n_final: Option<usize>,
    /// Chunks fetched before truncation; defaults to `2 * n_final` with reranking.
    pub n_retrieve: Option<usize>,
    /// Budget per returned snippet, in tokens.
    pub tokens_per_snippet: usize,
    /// Blend in a lexical rerank score before truncating.
    pub rerank: bool,
    /// Drop chunks scoring below this cosine similarity.
    pub min_score: f32,
}

impl Default for RetrievalConfig {
    fn default() -> Self {
        Self {
            n_final: None,
            n_retrieve: None,
            tokens_per_snippet: TOKENS_PER_SNIPPET,
            rerank: false,
            min_score: 0.05,
        }
    }
}

impl RetrievalConfig {
    /// `min(DEFAULT_N_FINAL, context_length / tokens_per_snippet / 2)`.
    pub fn n_final_for(&self, context_length: usize) -> usize {
        if let Some(n_final) = self.n_final {
            return n_final.max(1);
        }
        let per_snippet = self.tokens_per_snippet.max(1);
        DEFAULT_N_FINAL.min(context_length / per_snippet / 2).max(1)
    }

    /// `useReranking ? 2 * n_final : n_final`.
    pub fn n_retrieve_for(&self, context_length: usize) -> usize {
        if let Some(n_retrieve) = self.n_retrieve {
            return n_retrieve.max(1);
        }
        let n_final = self.n_final_for(context_length);
        if self.rerank { n_final * 2 } else { n_final }
    }
}

/// Retrieve the most relevant chunks for `query`.
pub fn retrieve(
    index: &SemanticIndex,
    query: &str,
    config: &RetrievalConfig,
    context_length: usize,
) -> Result<Vec<ScoredChunk>> {
    let n_retrieve = config.n_retrieve_for(context_length);
    let n_final = config.n_final_for(context_length);
    let mut hits = index.search(query, n_retrieve)?;
    hits.retain(|hit| hit.score >= config.min_score);
    if config.rerank {
        rerank(query, &mut hits);
    }
    hits.truncate(n_final);
    Ok(hits)
}

/// Blend the vector score with lexical overlap (a cheap stand-in for a
/// cross-encoder reranker).
pub fn rerank(query: &str, hits: &mut [ScoredChunk]) {
    let query_tokens = tokens(query);
    if query_tokens.is_empty() {
        return;
    }
    for hit in hits.iter_mut() {
        let candidate = tokens(&hit.text);
        if candidate.is_empty() {
            continue;
        }
        let overlap = query_tokens
            .iter()
            .filter(|token| candidate.contains(*token))
            .count() as f32
            / query_tokens.len() as f32;
        hit.score = 0.5 * hit.score + 0.5 * overlap;
    }
    hits.sort_by(|left, right| right.score.total_cmp(&left.score));
}

fn tokens(text: &str) -> Vec<String> {
    text.split(|ch: char| !ch.is_alphanumeric() && ch != '_')
        .filter(|token| token.len() > 2)
        .map(|token| token.to_ascii_lowercase())
        .collect()
}

/// Render snippets for a prompt, respecting `tokens_per_snippet` and `budget`.
pub fn format_snippets(hits: &[ScoredChunk], config: &RetrievalConfig, budget: usize) -> String {
    let mut output = String::new();
    let mut used = 0usize;
    for hit in hits {
        // Chunks store 0-based lines; readers expect 1-based ones.
        let header = format!("{}:{}-{}", hit.path, hit.start_line + 1, hit.end_line + 1);
        let mut body = hit.text.trim_end().to_string();
        if count_tokens(&body) > config.tokens_per_snippet {
            body = truncate_tokens(&body, config.tokens_per_snippet);
            body.push_str("\n...");
        }
        let block = format!("{header}\n```\n{body}\n```\n");
        let cost = count_tokens(&block);
        if used + cost > budget && !output.is_empty() {
            break;
        }
        used += cost;
        output.push_str(&block);
    }
    output
}

fn truncate_tokens(text: &str, budget: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let mut kept: Vec<&str> = Vec::new();
    let mut used = 0usize;
    for line in lines {
        let cost = count_tokens(line) + 1;
        if used + cost > budget {
            break;
        }
        used += cost;
        kept.push(line);
    }
    kept.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use crate::embed::HashEmbedder;
    use crate::index::SemanticConfig;

    #[test]
    fn derives_counts_like_the_reference() {
        let config = RetrievalConfig::default();
        assert_eq!(config.n_final_for(1024 * 8), 8);
        assert_eq!(config.n_final_for(1_000_000), DEFAULT_N_FINAL);
        assert_eq!(config.n_final_for(100), 1);
        assert_eq!(config.n_retrieve_for(1024 * 8), 8);

        let rerank = RetrievalConfig {
            rerank: true,
            ..RetrievalConfig::default()
        };
        assert_eq!(rerank.n_retrieve_for(1024 * 8), 16);

        let fixed = RetrievalConfig {
            n_final: Some(3),
            ..RetrievalConfig::default()
        };
        assert_eq!(fixed.n_final_for(1_000_000), 3);
    }

    #[test]
    fn retrieves_and_formats_snippets() {
        let dir = tempfile::tempdir().unwrap();
        let index = crate::index::SemanticIndex::open(
            dir.path(),
            Arc::new(HashEmbedder::default()),
            SemanticConfig::default(),
        )
        .unwrap();
        index
            .index_source(
                "src/auth.rs",
                "pub fn verify_password(hash: &str, password: &str) -> bool {\n    bcrypt::verify(password, hash)\n}\n",
            )
            .unwrap();
        index
            .index_source(
                "src/render.rs",
                "pub fn render_template(name: &str) -> String {\n    format!(\"<p>{name}</p>\")\n}\n",
            )
            .unwrap();

        let config = RetrievalConfig {
            min_score: 0.0,
            ..RetrievalConfig::default()
        };
        let hits = retrieve(&index, "verify password with bcrypt", &config, 8192).unwrap();
        assert!(!hits.is_empty());
        assert_eq!(hits[0].path, "src/auth.rs");

        let text = format_snippets(&hits, &config, 4096);
        assert!(text.contains("src/auth.rs:1-3"), "{text}");
        assert!(text.contains("```"));
    }
}
