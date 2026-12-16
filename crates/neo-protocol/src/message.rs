//! The message model: roles, parts and a conversation transcript.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::id::{MessageId, ToolCallId};

/// Who produced a message.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    System,
    User,
    Assistant,
    /// A tool result, delivered as its own message for providers that need it.
    Tool,
}

impl Role {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

/// One piece of a message.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Part {
    /// Visible text.
    Text { text: String },
    /// Provider reasoning/thinking blocks, kept for replay.
    Reasoning { text: String },
    /// An attachment the model can see; `data` is base64 without a data URL prefix.
    Image { mime: String, data: String },
    /// The model asked to run a tool.
    ToolCall {
        id: ToolCallId,
        name: String,
        arguments: Value,
    },
    /// Output of a tool, referencing the call that produced it.
    ToolResult {
        id: ToolCallId,
        name: String,
        content: String,
        is_error: bool,
    },
}

impl Part {
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }

    pub fn is_text(&self) -> bool {
        matches!(self, Self::Text { .. })
    }

    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text { text } => Some(text),
            _ => None,
        }
    }
}

/// A single message in the conversation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Message {
    pub id: MessageId,
    pub role: Role,
    pub parts: Vec<Part>,
}

impl Message {
    /// Build a message from parts.
    pub fn new(role: Role, parts: Vec<Part>) -> Self {
        Self {
            id: MessageId::generate(),
            role,
            parts,
        }
    }

    /// A message with a single text part.
    pub fn from_text(role: Role, text: impl Into<String>) -> Self {
        Self::new(role, vec![Part::text(text)])
    }

    pub fn system(text: impl Into<String>) -> Self {
        Self::from_text(Role::System, text)
    }

    pub fn user(text: impl Into<String>) -> Self {
        Self::from_text(Role::User, text)
    }

    pub fn assistant(text: impl Into<String>) -> Self {
        Self::from_text(Role::Assistant, text)
    }

    /// Replace the identifier, used when a provider round-trips a message.
    pub fn with_id(mut self, id: MessageId) -> Self {
        self.id = id;
        self
    }

    pub fn push(&mut self, part: Part) {
        self.parts.push(part);
    }

    /// Everything the user would read, joined with newlines.
    pub fn text(&self) -> String {
        self.parts
            .iter()
            .filter_map(Part::as_text)
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Concatenated reasoning text.
    pub fn reasoning(&self) -> String {
        self.parts
            .iter()
            .filter_map(|part| match part {
                Part::Reasoning { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Tool calls the model requested, in order.
    pub fn tool_calls(&self) -> Vec<(&ToolCallId, &str, &Value)> {
        self.parts
            .iter()
            .filter_map(|part| match part {
                Part::ToolCall {
                    id,
                    name,
                    arguments,
                } => Some((id, name.as_str(), arguments)),
                _ => None,
            })
            .collect()
    }

    /// Tool results carried by this message.
    pub fn tool_results(&self) -> Vec<(&ToolCallId, &str, &str, bool)> {
        self.parts
            .iter()
            .filter_map(|part| match part {
                Part::ToolResult {
                    id,
                    name,
                    content,
                    is_error,
                } => Some((id, name.as_str(), content.as_str(), *is_error)),
                _ => None,
            })
            .collect()
    }

    /// Images attached to this message.
    pub fn images(&self) -> Vec<(&str, &str)> {
        self.parts
            .iter()
            .filter_map(|part| match part {
                Part::Image { mime, data } => Some((mime.as_str(), data.as_str())),
                _ => None,
            })
            .collect()
    }

    pub fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    /// Rough token estimate: four characters per token, plus per-part overhead.
    pub fn estimated_tokens(&self) -> usize {
        let bytes: usize = self
            .parts
            .iter()
            .map(|part| match part {
                Part::Text { text } | Part::Reasoning { text } => text.len(),
                Part::ToolCall {
                    name, arguments, ..
                } => name.len() + arguments.to_string().len(),
                Part::ToolResult { name, content, .. } => name.len() + content.len(),
                Part::Image { data, .. } => data.len() / 4,
            })
            .sum();
        bytes / 4 + self.parts.len().max(1) * 4
    }
}

/// The conversation, oldest first.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Transcript {
    messages: Vec<Message>,
}

impl Transcript {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, message: Message) {
        self.messages.push(message);
    }

    pub fn extend(&mut self, messages: impl IntoIterator<Item = Message>) {
        self.messages.extend(messages);
    }

    pub fn len(&self) -> usize {
        self.messages.len()
    }

    pub fn is_empty(&self) -> bool {
        self.messages.is_empty()
    }

    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    pub fn last(&self) -> Option<&Message> {
        self.messages.last()
    }

    /// Drop every message after the first `keep` entries.
    pub fn truncate(&mut self, keep: usize) {
        self.messages.truncate(keep);
    }

    /// Total estimated tokens.
    pub fn estimated_tokens(&self) -> usize {
        self.messages.iter().map(Message::estimated_tokens).sum()
    }

    /// Text of every tool result, keyed by call id.
    pub fn tool_output(&self, id: &ToolCallId) -> Option<&str> {
        self.messages.iter().rev().find_map(|message| {
            message
                .tool_results()
                .into_iter()
                .find(|(result_id, ..)| *result_id == id)
                .map(|(_, _, content, _)| content)
        })
    }
}

/// Shorten `text` to `max_bytes`, keeping the head and the tail.
///
/// Tool output is usually interesting at both ends: the command echo at the
/// top and the failure at the bottom.
pub fn truncate_middle(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let marker = format!("\n… [{} bytes elided] …\n", text.len() - max_bytes);
    let budget = max_bytes.saturating_sub(marker.len());
    if budget < 16 {
        return text.chars().take(max_bytes).collect();
    }
    let head_budget = budget / 2;
    let tail_budget = budget - head_budget;

    let mut head_end = head_budget.min(text.len());
    while head_end > 0 && !text.is_char_boundary(head_end) {
        head_end -= 1;
    }
    let mut tail_start = text.len().saturating_sub(tail_budget);
    while tail_start < text.len() && !text.is_char_boundary(tail_start) {
        tail_start += 1;
    }
    format!("{}{}{}", &text[..head_end], marker, &text[tail_start..])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_helpers_join_visible_parts() {
        let mut message = Message::new(
            Role::Assistant,
            vec![Part::text("first"), Part::Reasoning { text: "hmm".into() }],
        );
        message.push(Part::text("second"));
        assert_eq!(message.text(), "first\nsecond");
        assert_eq!(message.reasoning(), "hmm");
        assert!(!message.is_empty());
    }

    #[test]
    fn tool_calls_and_results_round_trip_through_json() {
        let message = Message::new(
            Role::Assistant,
            vec![Part::ToolCall {
                id: ToolCallId::new("call-1"),
                name: "read".into(),
                arguments: serde_json::json!({"path": "src/lib.rs"}),
            }],
        );
        let json = serde_json::to_string(&message).unwrap();
        assert!(json.contains("\"type\":\"tool_call\""));
        let parsed: Message = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, message);
        assert_eq!(parsed.tool_calls().len(), 1);
    }

    #[test]
    fn transcript_tracks_tool_output_and_tokens() {
        let mut transcript = Transcript::new();
        transcript.push(Message::user("hello"));
        transcript.push(Message::new(
            Role::Tool,
            vec![Part::ToolResult {
                id: ToolCallId::new("call-1"),
                name: "read".into(),
                content: "fn main() {}".into(),
                is_error: false,
            }],
        ));
        assert_eq!(transcript.len(), 2);
        assert_eq!(
            transcript.tool_output(&ToolCallId::new("call-1")),
            Some("fn main() {}")
        );
        assert!(transcript.estimated_tokens() > 0);
        transcript.truncate(1);
        assert_eq!(transcript.len(), 1);
    }

    #[test]
    fn truncation_keeps_both_ends_and_stays_utf8() {
        let text = format!("{}{}", "a".repeat(500), "é".repeat(500));
        let shortened = truncate_middle(&text, 200);
        assert!(shortened.len() < text.len());
        assert!(shortened.starts_with("aaa"));
        assert!(shortened.contains("bytes elided"));
        assert!(shortened.ends_with("éé"));
        assert_eq!(truncate_middle("short", 100), "short");
    }

    #[test]
    fn role_names_match_wire_format() {
        assert_eq!(Role::User.as_str(), "user");
        let json = serde_json::to_string(&Role::Assistant).unwrap();
        assert_eq!(json, "\"assistant\"");
    }
}
