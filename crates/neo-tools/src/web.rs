//! `web_fetch`: download a URL and turn it into readable text.
//!
//! HTML goes through a small tag stripper that keeps block structure (headings,
//! list items, code blocks) and drops scripts and styles. That is enough to read
//! documentation without dragging in a full HTML5 parser.

use std::time::Duration;

use neo_llm::ToolSpec;
use neo_protocol::{AgentError, Result};
use serde_json::{Value, json};

use crate::{Tool, ToolContext, ToolPlan, ToolResult, arg_opt_str, arg_str, arg_usize};

/// Refuse responses larger than this.
const MAX_BYTES: usize = 4 * 1024 * 1024;
/// Default request timeout.
const TIMEOUT: Duration = Duration::from_secs(30);

/// `web_fetch(url)`
pub struct WebFetch {
    client: reqwest::blocking::Client,
}

impl Default for WebFetch {
    fn default() -> Self {
        Self::new()
    }
}

impl WebFetch {
    pub fn new() -> Self {
        let client = reqwest::blocking::Client::builder()
            .timeout(TIMEOUT)
            .user_agent(concat!("NeoLLMAgent/", env!("CARGO_PKG_VERSION")))
            .build()
            .unwrap_or_else(|_| reqwest::blocking::Client::new());
        Self { client }
    }
}

impl Tool for WebFetch {
    fn name(&self) -> &str {
        "web_fetch"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "web_fetch".to_string(),
            description: "Fetch a URL and return it as text. HTML is reduced to readable \
                          text; JSON and plain text come back as-is."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "start": {"type": "integer", "minimum": 0, "description": "Skip this many characters"},
                    "max_chars": {"type": "integer", "minimum": 1, "description": "Return at most this many characters"}
                },
                "required": ["url"],
                "additionalProperties": false
            }),
        }
    }

    fn plan(&self, args: &Value) -> Result<ToolPlan> {
        Ok(ToolPlan {
            summary: format!(
                "web_fetch {}",
                arg_opt_str(args, "url").unwrap_or("<missing>")
            ),
            mutating: false,
            path: None,
        })
    }

    fn run(&self, ctx: &ToolContext, args: &Value) -> Result<ToolResult> {
        let url = arg_str(args, "url")?;
        if !(url.starts_with("http://") || url.starts_with("https://")) {
            return Ok(ToolResult::error(format!(
                "{url} is not an http(s) URL; local files should be read with `read`"
            )));
        }

        let response = self
            .client
            .get(url)
            .send()
            .map_err(|error| AgentError::agent(format!("fetching {url}: {error}")))?;
        let status = response.status();
        let content_type = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or("")
            .to_string();
        let bytes = response
            .bytes()
            .map_err(|error| AgentError::agent(format!("reading {url}: {error}")))?;
        if bytes.len() > MAX_BYTES {
            return Ok(ToolResult::error(format!(
                "{url} returned {} bytes, more than the {MAX_BYTES}-byte limit",
                bytes.len()
            )));
        }
        if !status.is_success() {
            return Ok(ToolResult::error(format!("{url} returned HTTP {status}")));
        }

        let body = String::from_utf8_lossy(&bytes).into_owned();
        let text = if content_type.contains("html") || body.trim_start().starts_with('<') {
            html_to_text(&body)
        } else {
            body
        };

        let start = arg_usize(args, "start").unwrap_or(0);
        let max_chars = arg_usize(args, "max_chars");
        let sliced = slice_chars(&text, start, max_chars);
        let (content, spill) = ctx.limit(
            self.name(),
            format!(
                "source: {url} ({content_type}, {} bytes)\n\n{sliced}",
                bytes.len()
            ),
        );
        Ok(ToolResult {
            truncated: spill.is_some(),
            spill: spill.map(|spill| spill.path),
            is_error: false,
            content,
        })
    }
}

fn slice_chars(text: &str, start: usize, max_chars: Option<usize>) -> String {
    let iter = text.chars().skip(start);
    match max_chars {
        Some(limit) => {
            let taken: String = iter.take(limit).collect();
            if text.chars().count() > start + limit {
                format!("{taken}\n…(more content; raise `start` to continue)")
            } else {
                taken
            }
        }
        None => iter.collect(),
    }
}

/// Every web tool.
pub fn tools() -> Vec<Box<dyn Tool>> {
    vec![Box::new(WebFetch::new())]
}

/// Reduce HTML to text, keeping block boundaries.
pub fn html_to_text(html: &str) -> String {
    let mut out = String::with_capacity(html.len() / 2);
    let mut chars = html.chars().peekable();
    let mut skip_depth: usize = 0;
    let mut skip_tag = String::new();

    while let Some(ch) = chars.next() {
        if ch != '<' {
            if skip_depth == 0 {
                out.push(ch);
            }
            continue;
        }
        // Collect the tag.
        let mut tag = String::new();
        for next in chars.by_ref() {
            if next == '>' {
                break;
            }
            tag.push(next);
        }
        let lowered = tag.trim().to_ascii_lowercase();
        let closing = lowered.starts_with('/');
        let name: String = lowered
            .trim_start_matches('/')
            .chars()
            .take_while(|ch| ch.is_ascii_alphanumeric() || *ch == '!')
            .collect();

        if skip_depth > 0 {
            if name == skip_tag {
                if closing {
                    skip_depth -= 1;
                } else if !lowered.ends_with('/') {
                    skip_depth += 1;
                }
            }
            continue;
        }
        match name.as_str() {
            "script" | "style" | "noscript" | "template" | "svg" => {
                if !closing && !lowered.ends_with('/') {
                    skip_depth = 1;
                    skip_tag = name;
                }
                continue;
            }
            "br" => out.push('\n'),
            "p" | "div" | "section" | "article" | "li" | "tr" | "pre" | "blockquote" | "h1"
            | "h2" | "h3" | "h4" | "h5" | "h6" | "table" | "ul" | "ol" => {
                if closing || lowered.ends_with('/') {
                    out.push('\n');
                } else {
                    if !out.is_empty() && !out.ends_with('\n') {
                        out.push('\n');
                    }
                    if name.starts_with('h') && name.len() == 2 {
                        out.push_str("# ");
                    } else if name == "li" {
                        out.push_str("- ");
                    }
                }
            }
            "td" | "th" => out.push(' '),
            _ => {
                if !closing
                    && !lowered.ends_with('/')
                    && name == "img"
                    && let Some(alt) = attribute(&tag, "alt")
                {
                    out.push_str(&format!("[{alt}]"));
                }
            }
        }
    }
    collapse(&decode_entities(&out))
}

fn attribute(tag: &str, name: &str) -> Option<String> {
    let lowered = tag.to_ascii_lowercase();
    let at = lowered.find(&format!("{name}="))?;
    let rest = &tag[at + name.len() + 1..];
    let quote = rest.chars().next()?;
    if quote == '"' || quote == '\'' {
        let inner = &rest[1..];
        return Some(inner.split(quote).next().unwrap_or_default().to_string());
    }
    Some(
        rest.split_whitespace()
            .next()
            .unwrap_or_default()
            .to_string(),
    )
}

fn decode_entities(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('&') {
        out.push_str(&rest[..at]);
        let tail = &rest[at..];
        let Some(end) = tail.find(';').filter(|end| *end <= 12) else {
            out.push('&');
            rest = &tail[1..];
            continue;
        };
        let entity = &tail[1..end];
        let decoded = match entity {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            "nbsp" => Some(' '),
            "mdash" => Some('—'),
            "ndash" => Some('–'),
            "hellip" => Some('…'),
            "copy" => Some('©'),
            other => other
                .strip_prefix('#')
                .and_then(|digits| {
                    if let Some(hex) = digits.strip_prefix('x').or(digits.strip_prefix('X')) {
                        u32::from_str_radix(hex, 16).ok()
                    } else {
                        digits.parse::<u32>().ok()
                    }
                })
                .and_then(char::from_u32),
        };
        match decoded {
            Some(ch) => {
                out.push(ch);
                rest = &tail[end + 1..];
            }
            None => {
                out.push('&');
                rest = &tail[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// Collapse runs of spaces and blank lines, and trim each line.
fn collapse(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut blank = 0;
    for line in text.lines() {
        let collapsed = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if collapsed.is_empty() {
            blank += 1;
            if blank > 1 {
                continue;
            }
        } else {
            blank = 0;
        }
        out.push_str(collapsed.trim_end());
        out.push('\n');
    }
    out.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SandboxMode;

    #[test]
    fn html_becomes_readable_text() {
        let html = r#"
            <html><head><title>t</title><style>body{color:red}</style></head>
            <body>
              <h1>Title</h1>
              <p>First   paragraph with <b>bold</b> text.</p>
              <ul><li>one</li><li>two</li></ul>
              <script>alert('x')</script>
              <pre>code();</pre>
              <p>Tail &amp; entities &lt;ok&gt;</p>
            </body></html>
        "#;
        let text = html_to_text(html);
        assert!(text.contains("# Title"));
        assert!(text.contains("First paragraph with bold text."));
        assert!(text.contains("- one"));
        assert!(text.contains("code();"));
        assert!(text.contains("Tail & entities <ok>"));
        assert!(!text.contains("alert"));
        assert!(!text.contains("color:red"));
    }

    #[test]
    fn nested_skip_tags_do_not_leak_content() {
        let text = html_to_text(
            "<div><script>hidden-a<script>hidden-b</script>hidden-c</script>visible</div>",
        );
        assert!(!text.contains("hidden-a"));
        assert!(!text.contains("hidden-b"));
        assert!(!text.contains("hidden-c"));
        assert!(text.contains("visible"));
    }

    #[test]
    fn entities_and_numeric_codes_decode() {
        assert_eq!(decode_entities("a&#65;b&#x42;c"), "aAbBc");
        assert_eq!(decode_entities("keep & alone"), "keep & alone");
        assert_eq!(decode_entities("&unknown;"), "&unknown;");
    }

    #[test]
    fn images_keep_their_alt_text() {
        let text = html_to_text("<p>see <img alt=\"diagram\"> here</p>");
        assert!(text.contains("[diagram]"));
    }

    #[test]
    fn slice_chars_reports_when_more_remains() {
        assert_eq!(
            slice_chars("abcdef", 2, Some(3)),
            "cde\n…(more content; raise `start` to continue)"
        );
        assert_eq!(slice_chars("abcdef", 2, None), "cdef");
        assert_eq!(slice_chars("abc", 0, Some(10)), "abc");
    }

    #[test]
    fn non_http_urls_are_rejected_without_a_request() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = ToolContext::new(dir.path(), SandboxMode::ReadOnly);
        let result = WebFetch::new()
            .run(&ctx, &json!({"url": "file:///etc/passwd"}))
            .unwrap();
        assert!(result.is_error);
        assert!(result.content.contains("not an http(s) URL"));
    }
}
