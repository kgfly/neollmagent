//! Advisory pricing and context-window table.
//!
//! Prices are per million tokens in US dollars and only feed `--max-cost`
//! accounting and `/context` estimates; the provider's invoice is
//! authoritative. Unknown models cost `0.0`, so a guard never fires on stale
//! data for a model we do not know.

use neo_protocol::Usage;

/// `(match prefix, input, output, cache read, cache write, context window)`
const TABLE: &[(&str, f64, f64, f64, f64, usize)] = &[
    // OpenAI
    ("gpt-5-mini", 0.25, 2.00, 0.025, 0.0, 400_000),
    ("gpt-5", 1.25, 10.00, 0.125, 0.0, 400_000),
    ("gpt-4.1-mini", 0.40, 1.60, 0.10, 0.0, 1_047_576),
    ("gpt-4.1", 2.00, 8.00, 0.50, 0.0, 1_047_576),
    ("gpt-4o-mini", 0.15, 0.60, 0.075, 0.0, 128_000),
    ("gpt-4o", 2.50, 10.00, 1.25, 0.0, 128_000),
    ("o3", 2.00, 8.00, 0.50, 0.0, 200_000),
    ("o1", 15.00, 60.00, 7.50, 0.0, 200_000),
    // Anthropic
    ("claude-opus-4", 15.00, 75.00, 1.50, 18.75, 200_000),
    ("claude-sonnet-4", 3.00, 15.00, 0.30, 3.75, 200_000),
    ("claude-3-7-sonnet", 3.00, 15.00, 0.30, 3.75, 200_000),
    ("claude-3-5-sonnet", 3.00, 15.00, 0.30, 3.75, 200_000),
    ("claude-3-5-haiku", 0.80, 4.00, 0.08, 1.00, 200_000),
    ("claude-3-haiku", 0.25, 1.25, 0.03, 0.30, 200_000),
    // Google
    ("gemini-2.5-pro", 1.25, 10.00, 0.31, 0.0, 1_048_576),
    ("gemini-2.5-flash", 0.30, 2.50, 0.075, 0.0, 1_048_576),
    ("gemini-2.0-flash", 0.10, 0.40, 0.025, 0.0, 1_048_576),
    // OpenAI-compatible vendors
    ("deepseek-reasoner", 0.55, 2.19, 0.14, 0.0, 128_000),
    ("deepseek-chat", 0.27, 1.10, 0.07, 0.0, 128_000),
    ("mistral-large", 2.00, 6.00, 0.0, 0.0, 128_000),
    ("qwen", 0.40, 1.20, 0.0, 0.0, 128_000),
    // Local models are free.
    ("llama", 0.0, 0.0, 0.0, 0.0, 128_000),
    ("codellama", 0.0, 0.0, 0.0, 0.0, 128_000),
];

fn lookup(model: &str) -> Option<&'static (&'static str, f64, f64, f64, f64, usize)> {
    let lower = model.to_ascii_lowercase();
    TABLE
        .iter()
        .find(|(prefix, ..)| lower.contains(prefix))
        .or_else(|| TABLE.iter().find(|(prefix, ..)| lower.starts_with(prefix)))
}

/// Cost of one usage record for `model`, in US dollars.
pub fn cost_usd(model: &str, usage: &Usage) -> f64 {
    let Some((_, input, output, cache_read, cache_write, _)) = lookup(model) else {
        return 0.0;
    };
    let per_million = |tokens: u64, price: f64| tokens as f64 * price / 1_000_000.0;

    // Cached reads are billed instead of full-price input, so subtract them
    // from the input count to avoid double charging.
    let billable_input = usage.input_tokens.saturating_sub(usage.cache_read_tokens);
    per_million(billable_input, *input)
        + per_million(usage.output_tokens, *output)
        + per_million(usage.cache_read_tokens, *cache_read)
        + per_million(usage.cache_write_tokens, *cache_write)
}

/// Context window in tokens for a known model.
pub fn context_window(model: &str) -> Option<usize> {
    lookup(model).map(|(_, _, _, _, _, window)| *window)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_cost_for_a_known_model() {
        let usage = Usage {
            input_tokens: 1_000_000,
            output_tokens: 1_000_000,
            ..Usage::default()
        };
        // claude-sonnet-4: 3/M in + 15/M out.
        assert!((cost_usd("claude-sonnet-4", &usage) - 18.0).abs() < 1e-9);
    }

    #[test]
    fn cached_reads_replace_full_price_input() {
        let usage = Usage {
            input_tokens: 1_000_000,
            output_tokens: 0,
            cache_read_tokens: 1_000_000,
            ..Usage::default()
        };
        // claude-sonnet-4 cache read is 0.30/M, so the whole input is cached.
        assert!((cost_usd("claude-sonnet-4", &usage) - 0.30).abs() < 1e-9);
    }

    #[test]
    fn local_and_unknown_models_are_free() {
        let usage = Usage {
            input_tokens: 10_000,
            output_tokens: 10_000,
            ..Usage::default()
        };
        assert_eq!(cost_usd("llama3.3", &usage), 0.0);
        assert_eq!(cost_usd("some-future-model", &usage), 0.0);
    }

    #[test]
    fn context_windows_are_known_for_common_models() {
        assert_eq!(context_window("claude-sonnet-4"), Some(200_000));
        assert_eq!(context_window("gemini-2.5-pro"), Some(1_048_576));
        assert_eq!(context_window("unknown-model"), None);
    }
}
