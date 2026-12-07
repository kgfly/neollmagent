//! Embedding providers.
//!
//! The default provider ([`HashEmbedder`]) is a deterministic, dependency-free
//! feature-hashing embedder: it needs no model download, works offline, and is
//! fast enough to re-embed a large repository in seconds. It is a drop-in
//! placeholder for a neural embedder — implement [`EmbeddingProvider`] (for
//! example on top of a local ONNX model or a hosted embedding API) and select
//! it in the config file.

use crate::Result;

/// Anything that can turn text into unit-length vectors.
pub trait EmbeddingProvider: Send + Sync + std::fmt::Debug {
    /// Stable identifier stored with every vector; changing it invalidates the
    /// cached embeddings.
    fn id(&self) -> &str;

    /// Vector length.
    fn dim(&self) -> usize;

    /// Embed a batch of texts. Vectors must be `dim()` long and normalised.
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;

    /// Embed a single text.
    fn embed_one(&self, text: &str) -> Result<Vec<f32>> {
        let mut vectors = self.embed(std::slice::from_ref(&text.to_string()))?;
        vectors
            .pop()
            .ok_or_else(|| crate::SemanticError::Embedding("provider returned no vector".into()))
    }
}

/// Number of hash buckets used by [`HashEmbedder`].
pub const DEFAULT_DIM: usize = 256;

/// Deterministic feature-hashing embedder (words + character trigrams).
#[derive(Clone, Debug)]
pub struct HashEmbedder {
    id: String,
    dim: usize,
}

impl Default for HashEmbedder {
    fn default() -> Self {
        Self::new(DEFAULT_DIM)
    }
}

impl HashEmbedder {
    pub fn new(dim: usize) -> Self {
        let dim = dim.max(16);
        Self {
            id: format!("hash-v1/{dim}"),
            dim,
        }
    }
}

/// Tokens that carry no discriminative signal in code search.
const STOPWORDS: &[&str] = &[
    "the", "and", "for", "with", "this", "that", "from", "use", "let", "var", "const", "return",
    "pub", "fn", "impl", "self", "mut", "new", "true", "false", "none", "null", "def", "class",
    "import", "function", "void", "int", "string", "else", "while", "if", "in", "of", "to", "is",
];

impl EmbeddingProvider for HashEmbedder {
    fn id(&self) -> &str {
        &self.id
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|text| self.embed_text(text)).collect())
    }
}

impl HashEmbedder {
    fn embed_text(&self, text: &str) -> Vec<f32> {
        let mut vector = vec![0.0f32; self.dim];
        for token in tokenize(text) {
            let lower = token.to_ascii_lowercase();
            if lower.len() < 2 || STOPWORDS.contains(&lower.as_str()) {
                continue;
            }
            // Whole-word feature, plus character trigrams so that
            // `parse_config` and `parseConfig` stay close.
            add_feature(&mut vector, &lower, 1.0, self.dim);
            let chars: Vec<char> = lower.chars().collect();
            if chars.len() >= 3 {
                for window in chars.windows(3) {
                    let gram: String = window.iter().collect();
                    add_feature(&mut vector, &gram, 0.4, self.dim);
                }
            }
        }
        normalise(&mut vector);
        vector
    }
}

fn tokenize(text: &str) -> Vec<&str> {
    text.split(|ch: char| !ch.is_alphanumeric() && ch != '_' && ch != '-')
        .filter(|token| !token.is_empty())
        .collect()
}

fn add_feature(vector: &mut [f32], feature: &str, weight: f32, dim: usize) {
    let hash = fnv1a(feature.as_bytes());
    let index = (hash % dim as u64) as usize;
    let sign = if (hash >> 63) & 1 == 0 { 1.0 } else { -1.0 };
    vector[index] += weight * sign;
}

fn normalise(vector: &mut [f32]) {
    let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm > 0.0 {
        for value in vector.iter_mut() {
            *value /= norm;
        }
    }
}

/// Stable content key for the embedding cache (the chunk text's hash).
pub(crate) fn content_key(text: &str) -> String {
    format!("{:016x}", fnv1a(text.as_bytes()))
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x1000_0000_01b3);
    }
    hash
}

/// Cosine similarity of two unit vectors.
pub fn cosine(left: &[f32], right: &[f32]) -> f32 {
    let len = left.len().min(right.len());
    (0..len).map(|index| left[index] * right[index]).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similar_text_is_closer_than_unrelated_text() {
        let embedder = HashEmbedder::default();
        let near = embedder
            .embed_one("fn parse_config(path) -> Config")
            .unwrap();
        let also_near = embedder
            .embed_one("parse_config reads the config file")
            .unwrap();
        let far = embedder.embed_one("render the html template").unwrap();
        assert!(cosine(&near, &also_near) > cosine(&near, &far));
    }

    #[test]
    fn vectors_are_normalised_and_deterministic() {
        let embedder = HashEmbedder::new(64);
        let first = embedder.embed_one("Widget render handler").unwrap();
        let second = embedder.embed_one("Widget render handler").unwrap();
        assert_eq!(first, second);
        assert_eq!(first.len(), 64);
        let norm = first.iter().map(|value| value * value).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "{norm}");
        assert_eq!(embedder.id(), "hash-v1/64");
    }

    #[test]
    fn empty_text_embeds_to_a_zero_vector() {
        let embedder = HashEmbedder::default();
        let vector = embedder.embed_one("the and for").unwrap();
        assert!(vector.iter().all(|value| *value == 0.0));
    }
}
