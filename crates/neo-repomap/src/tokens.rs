//! Approximate token counting for repo map budgets.
//!
//! NeoLLMAgent does not vendor a tokenizer for the repo map. We use a
//! character-based estimate and, for large inputs, sample every *n*-th line of
//! the text. The estimate is only used to fit the map inside a token budget, so
//! monotonicity matters more than exactness.

/// Characters per token used by the fallback estimator.
const CHARS_PER_TOKEN: f64 = 3.8;

/// Below this length the whole text is measured.
const SAMPLE_THRESHOLD_CHARS: usize = 200;

/// Approximate number of tokens in `text`.
pub fn count_tokens(text: &str) -> usize {
    let len = text.len();
    if len < SAMPLE_THRESHOLD_CHARS {
        return estimate(text);
    }

    let lines: Vec<&str> = text.lines().collect();
    let num_lines = lines.len();
    if num_lines < 200 {
        return estimate(text);
    }
    let step = num_lines / 100;
    let mut sampled_len = 0usize;
    let mut sampled_tokens = 0usize;
    for line in lines.iter().step_by(step.max(1)) {
        sampled_len += line.len();
        sampled_tokens += estimate(line);
    }
    if sampled_len == 0 {
        return estimate(text);
    }
    ((sampled_tokens as f64 / sampled_len as f64) * len as f64).round() as usize
}

/// Approximate number of tokens for a whole-file listing (used for the
/// "other files" listing).
pub fn estimate(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let chars = text.chars().count() as f64;
    ((chars / CHARS_PER_TOKEN).ceil() as usize).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_input_has_no_tokens() {
        assert_eq!(count_tokens(""), 0);
        assert_eq!(estimate(""), 0);
    }

    #[test]
    fn estimates_are_monotonic() {
        let small = "let value = 1;\n";
        let large = small.repeat(50);
        assert!(count_tokens(small) <= count_tokens(&large));
        assert!(count_tokens(&large) > 0);
    }

    #[test]
    fn large_input_is_sampled_reasonably() {
        let text = "fn example(value: i32) -> i32 { value + 1 }\n".repeat(500);
        let sampled = count_tokens(&text);
        let exact = estimate(&text);
        // Sampling should stay within a factor of two of the exact estimate.
        assert!(
            sampled > exact / 2 && sampled < exact * 2,
            "{sampled} vs {exact}"
        );
    }
}
