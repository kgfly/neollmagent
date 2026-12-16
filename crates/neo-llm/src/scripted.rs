//! A provider that replays a fixed script.
//!
//! It keeps the agent loop testable without network access: `neo-core` tests
//! script tool calls and final answers, and `neo exec --model scripted/echo`
//! gives a deterministic smoke test for packagers.

use std::collections::VecDeque;
use std::sync::Mutex;

use neo_protocol::{AgentError, FinishReason, Result};
use serde_json::{Value, json};

use crate::{AssistantTurn, CompletionRequest, Delta, DeltaSink, Provider, ProviderKind};

/// Replays scripted turns.
pub struct ScriptedProvider {
    turns: Mutex<VecDeque<AssistantTurn>>,
    /// Answer with the last user message instead of the script.
    echo: bool,
    model: String,
}

impl ScriptedProvider {
    /// Replay `turns` in order; running out is an error.
    pub fn new(turns: Vec<AssistantTurn>) -> Self {
        Self {
            turns: Mutex::new(turns.into()),
            echo: false,
            model: "scripted".to_string(),
        }
    }

    /// Answer every request with the last user message.
    pub fn echo() -> Self {
        Self {
            echo: true,
            ..Self::new(Vec::new())
        }
    }

    /// A turn holding a text answer.
    pub fn text_turn(text: impl Into<String>) -> AssistantTurn {
        AssistantTurn {
            text: text.into(),
            finish: Some(FinishReason::Stop),
            ..AssistantTurn::default()
        }
    }

    /// A turn that asks for one tool call.
    pub fn tool_turn(name: impl Into<String>, arguments: Value) -> AssistantTurn {
        AssistantTurn {
            tool_calls: vec![crate::ToolCallRequest {
                id: "call-scripted-1".to_string(),
                name: name.into(),
                arguments,
            }],
            finish: Some(FinishReason::ToolCalls),
            ..AssistantTurn::default()
        }
    }

    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }
}

impl Provider for ScriptedProvider {
    fn name(&self) -> &str {
        "scripted"
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::OpenAi
    }

    fn default_model(&self) -> &str {
        &self.model
    }

    fn complete(&self, request: &CompletionRequest, sink: DeltaSink) -> Result<AssistantTurn> {
        if self.echo {
            let prompt = request
                .messages
                .iter()
                .rev()
                .find(|message| message.role == neo_protocol::Role::User)
                .map(|message| message.text())
                .unwrap_or_default();
            let answer = format!("scripted echo: {prompt}");
            sink(Delta::Text(answer.clone()));
            return Ok(Self::text_turn(answer));
        }

        let turn = self
            .turns
            .lock()
            .map_err(|_| AgentError::agent("scripted provider lock poisoned"))?
            .pop_front()
            .ok_or_else(|| AgentError::agent("scripted provider ran out of turns").retryable())?;

        if !turn.text.is_empty() {
            sink(Delta::Text(turn.text.clone()));
        }
        Ok(turn)
    }
}

/// The `scripted` provider advertises itself in `neo models`.
pub fn description() -> Value {
    json!({
        "provider": "scripted",
        "models": [{"id": "echo"}, {"id": "script"}],
        "note": "deterministic provider for tests and packaging smoke checks",
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(text: &str) -> CompletionRequest {
        let mut request = CompletionRequest::new("echo");
        request.messages = vec![neo_protocol::Message::user(text)];
        request
    }

    #[test]
    fn replays_turns_in_order() {
        let provider = ScriptedProvider::new(vec![
            ScriptedProvider::tool_turn("read", json!({"path": "a.txt"})),
            ScriptedProvider::text_turn("done"),
        ]);
        let mut seen = String::new();
        {
            let mut sink = |delta: Delta| {
                if let Delta::Text(text) = delta {
                    seen.push_str(&text);
                }
            };
            let first = provider.complete(&request("go"), &mut sink).unwrap();
            assert_eq!(first.tool_calls[0].name, "read");
            let second = provider.complete(&request("go"), &mut sink).unwrap();
            assert_eq!(second.text, "done");
            let error = provider.complete(&request("go"), &mut sink).unwrap_err();
            assert!(error.is_retryable());
        }
        assert_eq!(seen, "done");
    }

    #[test]
    fn echo_mode_answers_with_the_prompt() {
        let provider = ScriptedProvider::echo();
        let mut seen = String::new();
        let turn = {
            let mut sink = |delta: Delta| {
                if let Delta::Text(text) = delta {
                    seen.push_str(&text);
                }
            };
            provider.complete(&request("ping"), &mut sink).unwrap()
        };
        assert_eq!(turn.text, "scripted echo: ping");
        assert_eq!(seen, turn.text);
        assert_eq!(provider.name(), "scripted");
    }

    #[test]
    fn scripted_runs_report_no_cost() {
        let provider = ScriptedProvider::new(vec![ScriptedProvider::text_turn("x")]);
        let mut sink = |_: Delta| {};
        let turn = provider.complete(&request("go"), &mut sink).unwrap();
        assert_eq!(turn.usage.cost_usd, 0.0);
    }
}
