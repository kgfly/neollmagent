//! Events emitted while an agent run executes.
//!
//! `neo exec --output-format stream-json` prints one JSON object per event,
//! which is exactly [`AgentEvent`] with its `type` tag, so pipelines can follow
//! a run without parsing prose.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::id::ToolCallId;
use crate::usage::Usage;

/// Why the model stopped producing output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    /// The model finished its answer.
    Stop,
    /// The model asked for tool calls.
    ToolCalls,
    /// The provider truncated the answer at the token limit.
    Length,
    /// A safety filter blocked the answer.
    ContentFilter,
    /// The run was cancelled.
    Cancelled,
}

impl FinishReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::ToolCalls => "tool_calls",
            Self::Length => "length",
            Self::ContentFilter => "content_filter",
            Self::Cancelled => "cancelled",
        }
    }
}

/// One step of a run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    /// A turn started; `index` counts from one.
    TurnStarted { index: u32 },
    /// Streamed assistant text.
    TextDelta { text: String },
    /// Streamed reasoning/thinking text.
    ReasoningDelta { text: String },
    /// The model asked to run a tool.
    ToolCallStarted {
        id: ToolCallId,
        name: String,
        arguments: Value,
    },
    /// A tool finished; `output` is already truncated.
    ToolCallFinished {
        id: ToolCallId,
        name: String,
        output: String,
        is_error: bool,
        duration_ms: u64,
    },
    /// The model's turn ended.
    TurnFinished {
        index: u32,
        reason: FinishReason,
        usage: Usage,
    },
    /// The model's answer is complete but tool results may still follow.
    AssistantMessage { text: String },
    /// The whole run finished.
    Completed {
        text: String,
        usage: Usage,
        turns: u32,
    },
    /// The run failed; `code` is the process exit code.
    Failed { message: String, code: i32 },
}

impl AgentEvent {
    /// The `type` tag used in NDJSON output.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::TurnStarted { .. } => "turn_started",
            Self::TextDelta { .. } => "text_delta",
            Self::ReasoningDelta { .. } => "reasoning_delta",
            Self::ToolCallStarted { .. } => "tool_call_started",
            Self::ToolCallFinished { .. } => "tool_call_finished",
            Self::TurnFinished { .. } => "turn_finished",
            Self::AssistantMessage { .. } => "assistant_message",
            Self::Completed { .. } => "completed",
            Self::Failed { .. } => "failed",
        }
    }

    /// Serialize one event as a single NDJSON line, without the trailing
    /// newline.
    pub fn to_ndjson(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|error| {
            format!(
                "{{\"type\":\"failed\",\"message\":\"cannot serialize event: {error}\",\"code\":1}}"
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_are_tagged_for_ndjson_consumers() {
        let event = AgentEvent::ToolCallStarted {
            id: ToolCallId::new("call-1"),
            name: "read".into(),
            arguments: serde_json::json!({"path": "a.txt"}),
        };
        let line = event.to_ndjson();
        assert!(!line.contains('\n'));
        let parsed: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(parsed["type"], "tool_call_started");
        assert_eq!(parsed["name"], "read");
        assert_eq!(event.kind(), "tool_call_started");
    }

    #[test]
    fn every_variant_round_trips() {
        let events = vec![
            AgentEvent::TurnStarted { index: 1 },
            AgentEvent::TextDelta { text: "hi".into() },
            AgentEvent::AssistantMessage { text: "hi".into() },
            AgentEvent::Completed {
                text: "done".into(),
                usage: Usage::default(),
                turns: 1,
            },
            AgentEvent::Failed {
                message: "boom".into(),
                code: 4,
            },
        ];
        for event in events {
            let json = serde_json::to_string(&event).unwrap();
            let parsed: AgentEvent = serde_json::from_str(&json).unwrap();
            assert_eq!(parsed, event);
        }
    }

    #[test]
    fn finish_reasons_are_snake_case() {
        let json = serde_json::to_string(&FinishReason::ToolCalls).unwrap();
        assert_eq!(json, "\"tool_calls\"");
        assert_eq!(FinishReason::Stop.as_str(), "stop");
    }
}
