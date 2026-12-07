//! Token and cost accounting, and how a model is addressed.

use serde::{Deserialize, Serialize};

/// Token counts and cost for one or more provider calls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    /// Tokens served from the provider's prompt cache.
    pub cache_read_tokens: u64,
    /// Tokens written to the provider's prompt cache.
    pub cache_write_tokens: u64,
    /// Billed cost in US dollars, when pricing is known.
    pub cost_usd: f64,
}

impl Usage {
    pub fn total_tokens(&self) -> u64 {
        self.input_tokens + self.output_tokens
    }

    /// Accumulate another usage record.
    pub fn add(&mut self, other: &Usage) {
        self.input_tokens += other.input_tokens;
        self.output_tokens += other.output_tokens;
        self.cache_read_tokens += other.cache_read_tokens;
        self.cache_write_tokens += other.cache_write_tokens;
        self.cost_usd += other.cost_usd;
    }

    /// Provider-reported totals when available, otherwise an estimate.
    ///
    /// Providers that stream usually report usage only in the final chunk; when
    /// they report nothing, estimating from characters keeps `--max-cost`
    /// working instead of silently passing the limit.
    pub fn estimated_from_text(input: &str, output: &str) -> Self {
        Self {
            input_tokens: (input.len() / 4) as u64,
            output_tokens: (output.len() / 4) as u64,
            ..Self::default()
        }
    }
}

/// A provider/model pair such as `anthropic/claude-sonnet-4`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ModelRef {
    pub provider: String,
    pub model: String,
}

impl ModelRef {
    /// Parse `provider/model`, inferring the provider from the model name when
    /// no slash is present.
    pub fn parse(value: &str) -> Self {
        let value = value.trim();
        match value.split_once('/') {
            Some((provider, model)) if !provider.is_empty() && !model.is_empty() => Self {
                provider: provider.to_string(),
                model: model.to_string(),
            },
            _ => Self {
                provider: infer_provider(value),
                model: value.to_string(),
            },
        }
    }

    /// Parse `provider/model` pairs from a comma-separated list.
    pub fn parse_list(value: &str) -> Vec<Self> {
        value
            .split(',')
            .map(str::trim)
            .filter(|item| !item.is_empty())
            .map(Self::parse)
            .collect()
    }
}

/// Best-effort provider guess from a bare model name.
pub fn infer_provider(model: &str) -> String {
    let lower = model.to_ascii_lowercase();
    if lower.starts_with("claude") {
        "anthropic".into()
    } else if lower.starts_with("gemini") {
        "gemini".into()
    } else if lower.starts_with("gpt") || lower.starts_with("o1") || lower.starts_with("o3") {
        "openai".into()
    } else if lower.contains("llama") || lower.contains("qwen") || lower.contains("mistral") {
        "ollama".into()
    } else {
        "openai".into()
    }
}

impl std::fmt::Display for ModelRef {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}/{}", self.provider, self.model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usage_accumulates() {
        let mut total = Usage {
            input_tokens: 10,
            output_tokens: 5,
            cost_usd: 0.5,
            ..Usage::default()
        };
        total.add(&Usage {
            input_tokens: 1,
            output_tokens: 2,
            cost_usd: 0.25,
            ..Usage::default()
        });
        assert_eq!(total.input_tokens, 11);
        assert_eq!(total.total_tokens(), 18);
        assert!((total.cost_usd - 0.75).abs() < f64::EPSILON);
    }

    #[test]
    fn model_refs_parse_with_and_without_a_provider() {
        let model = ModelRef::parse("anthropic/claude-sonnet-4");
        assert_eq!(model.provider, "anthropic");
        assert_eq!(model.model, "claude-sonnet-4");
        assert_eq!(model.to_string(), "anthropic/claude-sonnet-4");

        assert_eq!(ModelRef::parse("gpt-5").provider, "openai");
        assert_eq!(ModelRef::parse("llama3.3").provider, "ollama");
        assert_eq!(ModelRef::parse_list("a/b, c/d ,, ").len(), 2);
    }

    #[test]
    fn estimation_uses_four_characters_per_token() {
        let usage = Usage::estimated_from_text(&"x".repeat(400), &"y".repeat(40));
        assert_eq!(usage.input_tokens, 100);
        assert_eq!(usage.output_tokens, 10);
    }
}
