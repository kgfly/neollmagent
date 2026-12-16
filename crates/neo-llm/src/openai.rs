//! The `/chat/completions` wire format.
//!
//! One adapter serves OpenAI and every OpenAI-compatible endpoint (OpenRouter,
//! DeepSeek, Groq, Mistral, Together, xAI, LM Studio, vLLM) plus the local
//! Ollama daemon through its `/v1` path.

use neo_protocol::{AgentError, FinishReason, Message, Result, Role, Usage, truncate_middle};
use serde_json::{Value, json};

use crate::http::Http;
use crate::pricing::cost_usd;
use crate::{
    AssistantTurn, CompletionRequest, Delta, DeltaSink, Provider, ProviderKind, ProviderSettings,
    ToolCallRequest, join_url, require_key,
};

/// Adapter for the OpenAI chat-completions shape.
pub struct OpenAiProvider {
    settings: ProviderSettings,
    http: Http,
}

impl OpenAiProvider {
    pub fn new(settings: &ProviderSettings) -> Result<Self> {
        require_key(settings)?;
        Ok(Self {
            http: Http::new(settings.timeout, settings.retries)?,
            settings: settings.clone(),
        })
    }

    fn endpoint(&self) -> String {
        join_url(&self.settings.base_url, "/chat/completions")
    }

    fn headers(&self) -> Vec<(String, String)> {
        let mut headers = vec![("content-type".to_string(), "application/json".to_string())];
        if let Some(key) = self.settings.api_key.as_deref().map(str::trim)
            && !key.is_empty()
        {
            headers.push(("authorization".to_string(), format!("Bearer {key}")));
        }
        headers.extend(self.settings.headers.iter().cloned());
        headers
    }

    fn request_body(&self, request: &CompletionRequest) -> Value {
        let mut messages = Vec::new();
        if let Some(system) = request.system.as_deref()
            && !system.trim().is_empty()
        {
            messages.push(json!({"role": "system", "content": system}));
        }
        for message in &request.messages {
            push_message(&mut messages, message);
        }

        let mut body = json!({
            "model": request.model,
            "messages": messages,
            "stream": request.stream,
        });
        if request.stream && self.settings.kind == ProviderKind::OpenAi {
            // Ask for usage in the final chunk; strict local servers reject the
            // field, so only official-style endpoints get it.
            body["stream_options"] = json!({"include_usage": true});
        }
        if let Some(max_tokens) = request.max_tokens {
            body["max_tokens"] = json!(max_tokens);
        }
        if let Some(temperature) = request.temperature {
            body["temperature"] = json!(temperature);
        }
        if !request.tools.is_empty() {
            body["tools"] = Value::Array(
                request
                    .tools
                    .iter()
                    .map(|tool| {
                        json!({
                            "type": "function",
                            "function": {
                                "name": tool.name,
                                "description": tool.description,
                                "parameters": tool.parameters,
                            }
                        })
                    })
                    .collect(),
            );
            body["tool_choice"] = json!("auto");
        }
        body
    }
}

impl Provider for OpenAiProvider {
    fn name(&self) -> &str {
        &self.settings.name
    }

    fn kind(&self) -> ProviderKind {
        self.settings.kind
    }

    fn default_model(&self) -> &str {
        &self.settings.default_model
    }

    fn complete(&self, request: &CompletionRequest, sink: DeltaSink) -> Result<AssistantTurn> {
        let body = self.request_body(request);
        if request.stream {
            let mut stream = self
                .http
                .post_stream(&self.endpoint(), &self.headers(), &body)?;
            let mut accumulator = Accumulator::default();
            while let Some(event) = stream.next_event()? {
                if event.data.trim() == "[DONE]" {
                    break;
                }
                if event.data.trim().is_empty() {
                    continue;
                }
                let chunk: Value = serde_json::from_str(&event.data).map_err(|error| {
                    AgentError::provider(format!(
                        "provider sent an invalid stream chunk: {error}: {}",
                        truncate_middle(&event.data, 200)
                    ))
                })?;
                accumulator.absorb(&chunk, sink);
            }
            accumulator.finish(&request.model)
        } else {
            let reply = self
                .http
                .post_json(&self.endpoint(), &self.headers(), &body)?;
            let mut turn = parse_reply(&reply, &request.model)?;
            if !turn.text.is_empty() {
                sink(Delta::Text(turn.text.clone()));
            }
            if !turn.reasoning.is_empty() {
                sink(Delta::Reasoning(turn.reasoning.clone()));
            }
            let finish = turn.finish_reason();
            turn.finish.get_or_insert(finish);
            Ok(turn)
        }
    }
}

/// Append the messages for one transcript entry.
fn push_message(messages: &mut Vec<Value>, message: &Message) {
    match message.role {
        Role::System => {
            let text = message.text();
            if !text.is_empty() {
                messages.push(json!({"role": "system", "content": text}));
            }
        }
        Role::Tool => {
            for (id, name, content, is_error) in message.tool_results() {
                let mut text = content.to_string();
                if is_error {
                    text = format!("ERROR: {text}");
                }
                let _ = name;
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": id.as_str(),
                    "content": text,
                }));
            }
        }
        Role::User | Role::Assistant => {
            let text = message.text();
            let images = message.images();
            let content = if images.is_empty() {
                Value::String(text.clone())
            } else {
                let mut parts = Vec::new();
                if !text.is_empty() {
                    parts.push(json!({"type": "text", "text": text}));
                }
                for (mime, data) in images {
                    parts.push(json!({
                        "type": "image_url",
                        "image_url": {"url": format!("data:{mime};base64,{data}")},
                    }));
                }
                Value::Array(parts)
            };

            let mut entry = json!({"role": message.role.as_str(), "content": content});
            let calls = message.tool_calls();
            if !calls.is_empty() {
                entry["tool_calls"] = Value::Array(
                    calls
                        .iter()
                        .map(|(id, name, arguments)| {
                            json!({
                                "id": id.as_str(),
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": arguments.to_string(),
                                }
                            })
                        })
                        .collect(),
                );
                if text.is_empty() {
                    entry["content"] = Value::Null;
                }
            }
            messages.push(entry);
        }
    }
}

/// Parse a non-streaming reply.
fn parse_reply(reply: &Value, model: &str) -> Result<AssistantTurn> {
    let choice = reply
        .get("choices")
        .and_then(|choices| choices.get(0))
        .ok_or_else(|| {
            AgentError::provider(format!(
                "reply has no choices: {}",
                truncate_middle(&reply.to_string(), 400)
            ))
        })?;

    let message = choice.get("message").cloned().unwrap_or(Value::Null);
    let text = content_text(message.get("content"));
    let reasoning = ["reasoning_content", "reasoning"]
        .iter()
        .filter_map(|key| message.get(*key).and_then(Value::as_str))
        .collect::<Vec<_>>()
        .join("");

    let mut tool_calls = Vec::new();
    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
        for (index, call) in calls.iter().enumerate() {
            let function = call.get("function").cloned().unwrap_or(Value::Null);
            let name = function
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let arguments = parse_arguments(function.get("arguments"));
            tool_calls.push(ToolCallRequest {
                id: call
                    .get("id")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("call-{index}")),
                name,
                arguments,
            });
        }
    }

    let usage = parse_usage(reply.get("usage"), model);
    Ok(AssistantTurn {
        text,
        reasoning,
        tool_calls,
        finish: choice
            .get("finish_reason")
            .and_then(Value::as_str)
            .map(map_finish_reason),
        usage,
    })
}

fn parse_arguments(value: Option<&Value>) -> Value {
    match value {
        Some(Value::String(text)) if text.trim().is_empty() => json!({}),
        Some(Value::String(text)) => {
            serde_json::from_str(text).unwrap_or_else(|_| json!({"raw": text}))
        }
        Some(other) if other.is_object() => other.clone(),
        _ => json!({}),
    }
}

/// `content` may be a string or an array of content parts.
fn content_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|part| {
                part.get("text")
                    .and_then(Value::as_str)
                    .or_else(|| part.as_str())
            })
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

fn parse_usage(value: Option<&Value>, model: &str) -> Usage {
    let Some(value) = value.filter(|value| value.is_object()) else {
        return Usage::default();
    };
    let cached = value
        .get("prompt_tokens_details")
        .and_then(|details| details.get("cached_tokens"))
        .and_then(Value::as_u64)
        .or_else(|| value.get("cached_tokens").and_then(Value::as_u64))
        .unwrap_or(0);
    let usage = Usage {
        input_tokens: value
            .get("prompt_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        output_tokens: value
            .get("completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cache_read_tokens: cached,
        cache_write_tokens: 0,
        cost_usd: 0.0,
    };
    Usage {
        cost_usd: cost_usd(model, &usage),
        ..usage
    }
}

fn map_finish_reason(reason: &str) -> FinishReason {
    match reason {
        "length" | "max_tokens" => FinishReason::Length,
        "tool_calls" | "function_call" => FinishReason::ToolCalls,
        "content_filter" => FinishReason::ContentFilter,
        _ => FinishReason::Stop,
    }
}

/// Streaming accumulator: deltas arrive split across chunks.
#[derive(Default)]
struct Accumulator {
    text: String,
    reasoning: String,
    calls: Vec<PartialCall>,
    finish: Option<FinishReason>,
    usage: Usage,
    model: String,
}

#[derive(Default)]
struct PartialCall {
    id: String,
    name: String,
    arguments: String,
}

impl Accumulator {
    fn absorb(&mut self, chunk: &Value, sink: DeltaSink) {
        if let Some(model) = chunk.get("model").and_then(Value::as_str) {
            self.model = model.to_string();
        }
        if let Some(usage) = chunk.get("usage").filter(|usage| usage.is_object()) {
            self.usage = parse_usage(Some(usage), &self.model);
        }

        let Some(choice) = chunk.get("choices").and_then(|choices| choices.get(0)) else {
            return;
        };

        if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
            self.finish = Some(map_finish_reason(reason));
        }

        let Some(delta) = choice.get("delta") else {
            return;
        };
        let text = content_text(delta.get("content"));
        if !text.is_empty() {
            self.text.push_str(&text);
            sink(Delta::Text(text));
        }
        for key in ["reasoning_content", "reasoning"] {
            if let Some(reasoning) = delta.get(key).and_then(Value::as_str)
                && !reasoning.is_empty()
            {
                self.reasoning.push_str(reasoning);
                sink(Delta::Reasoning(reasoning.to_string()));
            }
        }

        if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
            for (position, call) in calls.iter().enumerate() {
                let index = call
                    .get("index")
                    .and_then(Value::as_u64)
                    .map(|index| index as usize)
                    .unwrap_or(position);
                while self.calls.len() <= index {
                    self.calls.push(PartialCall::default());
                }
                let slot = &mut self.calls[index];
                if let Some(id) = call.get("id").and_then(Value::as_str) {
                    slot.id = id.to_string();
                }
                if let Some(function) = call.get("function") {
                    if let Some(name) = function.get("name").and_then(Value::as_str) {
                        slot.name.push_str(name);
                    }
                    if let Some(arguments) = function.get("arguments").and_then(Value::as_str) {
                        slot.arguments.push_str(arguments);
                    }
                }
            }
        }
    }

    fn finish(mut self, model: &str) -> Result<AssistantTurn> {
        if self.usage.input_tokens == 0 && self.usage.output_tokens == 0 {
            self.usage = Usage::estimated_from_text(&self.text, &self.text);
        }
        if self.usage.cost_usd == 0.0 {
            let effective = if self.model.is_empty() {
                model
            } else {
                &self.model
            };
            self.usage.cost_usd = cost_usd(effective, &self.usage);
        }

        let tool_calls = self
            .calls
            .into_iter()
            .filter(|call| !call.name.is_empty())
            .enumerate()
            .map(|(index, call)| ToolCallRequest {
                id: if call.id.is_empty() {
                    format!("call-{index}")
                } else {
                    call.id
                },
                name: call.name,
                arguments: parse_arguments(Some(&Value::String(call.arguments))),
            })
            .collect();

        Ok(AssistantTurn {
            text: self.text,
            reasoning: self.reasoning,
            tool_calls,
            finish: self.finish,
            usage: self.usage,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neo_protocol::Part;

    fn provider() -> OpenAiProvider {
        let mut settings = ProviderSettings::new("openai", ProviderKind::OpenAi);
        settings.api_key = Some("test-key".into());
        settings.default_model = "gpt-5".into();
        OpenAiProvider::new(&settings).unwrap()
    }

    #[test]
    fn body_carries_system_tools_and_stream_options() {
        let provider = provider();
        let mut request = CompletionRequest::new("gpt-5");
        request.system = Some("be brief".into());
        request.messages = vec![Message::user("hi")];
        request.tools = vec![crate::ToolSpec::new(
            "read",
            "read a file",
            json!({"type": "object"}),
        )];
        let body = provider.request_body(&request);
        assert_eq!(body["model"], "gpt-5");
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][1]["content"], "hi");
        assert_eq!(body["tools"][0]["function"]["name"], "read");
        assert_eq!(body["stream_options"]["include_usage"], true);
        assert_eq!(body["stream"], true);
    }

    #[test]
    fn tool_results_become_their_own_messages() {
        let provider = provider();
        let mut request = CompletionRequest::new("gpt-5");
        request.messages = vec![Message::new(
            Role::Tool,
            vec![Part::ToolResult {
                id: neo_protocol::ToolCallId::new("call-1"),
                name: "read".into(),
                content: "fn main() {}".into(),
                is_error: true,
            }],
        )];
        let body = provider.request_body(&request);
        assert_eq!(body["messages"][0]["role"], "tool");
        assert_eq!(body["messages"][0]["tool_call_id"], "call-1");
        assert!(
            body["messages"][0]["content"]
                .as_str()
                .unwrap()
                .starts_with("ERROR")
        );
    }

    #[test]
    fn assistant_tool_calls_are_replayed() {
        let provider = provider();
        let mut request = CompletionRequest::new("gpt-5");
        request.messages = vec![Message::new(
            Role::Assistant,
            vec![Part::ToolCall {
                id: neo_protocol::ToolCallId::new("call-1"),
                name: "read".into(),
                arguments: json!({"path": "a.txt"}),
            }],
        )];
        let body = provider.request_body(&request);
        assert_eq!(body["messages"][0]["tool_calls"][0]["id"], "call-1");
        assert_eq!(
            body["messages"][0]["tool_calls"][0]["function"]["arguments"],
            "{\"path\":\"a.txt\"}"
        );
        assert!(body["messages"][0]["content"].is_null());
    }

    #[test]
    fn parses_a_non_streaming_reply() {
        let reply = json!({
            "model": "gpt-5",
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "content": "let me look",
                    "reasoning_content": "thinking",
                    "tool_calls": [{
                        "id": "call-9",
                        "type": "function",
                        "function": {"name": "read", "arguments": "{\"path\":\"src/lib.rs\"}"}
                    }]
                }
            }],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20}
        });
        let turn = parse_reply(&reply, "gpt-5").unwrap();
        assert_eq!(turn.text, "let me look");
        assert_eq!(turn.reasoning, "thinking");
        assert_eq!(turn.tool_calls.len(), 1);
        assert_eq!(turn.tool_calls[0].name, "read");
        assert_eq!(turn.tool_calls[0].arguments["path"], "src/lib.rs");
        assert_eq!(turn.finish_reason(), FinishReason::ToolCalls);
        assert_eq!(turn.usage.input_tokens, 100);
        assert!(turn.usage.cost_usd > 0.0);
    }

    #[test]
    fn accumulates_streamed_tool_call_fragments() {
        let mut accumulator = Accumulator::default();
        let mut text = String::new();
        let mut sink = |delta: Delta| {
            if let Delta::Text(fragment) = delta {
                text.push_str(&fragment);
            }
        };
        for chunk in [
            json!({"choices":[{"delta":{"content":"he"}}]}),
            json!({"choices":[{"delta":{"content":"llo"}}]}),
            json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-1","function":{"name":"re","arguments":"{\"pa"}}]}}]}),
            json!({"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"ad","arguments":"th\":\"a\"}"}}]},"finish_reason":"tool_calls"}]}),
            json!({"usage":{"prompt_tokens":5,"completion_tokens":2}}),
        ] {
            accumulator.absorb(&chunk, &mut sink);
        }
        let turn = accumulator.finish("gpt-5").unwrap();
        assert_eq!(text, "hello");
        assert_eq!(turn.text, "hello");
        assert_eq!(turn.tool_calls.len(), 1);
        assert_eq!(turn.tool_calls[0].name, "read");
        assert_eq!(turn.tool_calls[0].arguments["path"], "a");
        assert_eq!(turn.finish, Some(FinishReason::ToolCalls));
    }

    #[test]
    fn missing_key_is_a_config_error() {
        let mut settings = ProviderSettings::new("openai", ProviderKind::OpenAi);
        settings.api_key = None;
        let error = OpenAiProvider::new(&settings).err().unwrap();
        assert_eq!(error.exit_code(), neo_protocol::ExitCode::ConfigError);
    }
}
