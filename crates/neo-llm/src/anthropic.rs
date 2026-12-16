//! The Anthropic `/v1/messages` wire format.

use neo_protocol::{AgentError, FinishReason, Result, Role, Usage, truncate_middle};
use serde_json::{Value, json};

use crate::http::Http;
use crate::pricing::cost_usd;
use crate::{
    AssistantTurn, CompletionRequest, Delta, DeltaSink, Provider, ProviderKind, ProviderSettings,
    ToolCallRequest, join_url, require_key,
};

/// Anthropic requires `max_tokens`; use this when the caller sets nothing.
const DEFAULT_MAX_TOKENS: u32 = 8_192;
/// Pinned API version header.
const API_VERSION: &str = "2023-06-01";

/// Adapter for Anthropic's messages API.
pub struct AnthropicProvider {
    settings: ProviderSettings,
    http: Http,
}

impl AnthropicProvider {
    pub fn new(settings: &ProviderSettings) -> Result<Self> {
        require_key(settings)?;
        Ok(Self {
            http: Http::new(settings.timeout, settings.retries)?,
            settings: settings.clone(),
        })
    }

    fn endpoint(&self) -> String {
        join_url(&self.settings.base_url, "/messages")
    }

    fn headers(&self) -> Vec<(String, String)> {
        let mut headers = vec![
            ("content-type".to_string(), "application/json".to_string()),
            ("anthropic-version".to_string(), API_VERSION.to_string()),
        ];
        if let Some(key) = self.settings.api_key.as_deref().map(str::trim)
            && !key.is_empty()
        {
            headers.push(("x-api-key".to_string(), key.to_string()));
        }
        headers.extend(self.settings.headers.iter().cloned());
        headers
    }

    pub(crate) fn request_body(&self, request: &CompletionRequest) -> Value {
        let mut system_parts = Vec::new();
        if let Some(system) = request.system.as_deref()
            && !system.trim().is_empty()
        {
            system_parts.push(system.to_string());
        }

        let mut messages: Vec<Value> = Vec::new();
        for message in &request.messages {
            match message.role {
                Role::System => {
                    let text = message.text();
                    if !text.trim().is_empty() {
                        system_parts.push(text);
                    }
                }
                Role::Tool => {
                    let blocks: Vec<Value> = message
                        .tool_results()
                        .into_iter()
                        .map(|(id, _name, content, is_error)| {
                            json!({
                                "type": "tool_result",
                                "tool_use_id": id.as_str(),
                                "content": [{"type": "text", "text": content}],
                                "is_error": is_error,
                            })
                        })
                        .collect();
                    push_blocks(&mut messages, "user", blocks);
                }
                Role::User | Role::Assistant => {
                    let mut blocks = Vec::new();
                    let text = message.text();
                    if !text.is_empty() {
                        blocks.push(json!({"type": "text", "text": text}));
                    }
                    for (mime, data) in message.images() {
                        blocks.push(json!({
                            "type": "image",
                            "source": {"type": "base64", "media_type": mime, "data": data},
                        }));
                    }
                    for (id, name, arguments) in message.tool_calls() {
                        blocks.push(json!({
                            "type": "tool_use",
                            "id": id.as_str(),
                            "name": name,
                            "input": arguments,
                        }));
                    }
                    if blocks.is_empty() {
                        continue;
                    }
                    push_blocks(&mut messages, message.role.as_str(), blocks);
                }
            }
        }

        let mut body = json!({
            "model": request.model,
            "max_tokens": request.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
            "messages": messages,
            "stream": request.stream,
        });
        if !system_parts.is_empty() {
            body["system"] = json!(system_parts.join("\n\n"));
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
                            "name": tool.name,
                            "description": tool.description,
                            "input_schema": tool.parameters,
                        })
                    })
                    .collect(),
            );
        }
        body
    }
}

/// Append content blocks, merging into the previous message when the roles
/// match: Anthropic rejects two user messages in a row.
fn push_blocks(messages: &mut Vec<Value>, role: &str, blocks: Vec<Value>) {
    if blocks.is_empty() {
        return;
    }
    if let Some(last) = messages.last_mut()
        && last.get("role").and_then(Value::as_str) == Some(role)
        && let Some(content) = last.get_mut("content").and_then(Value::as_array_mut)
    {
        content.extend(blocks);
        return;
    }
    messages.push(json!({"role": role, "content": Value::Array(blocks)}));
}

impl Provider for AnthropicProvider {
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
                if event.data.trim().is_empty() {
                    continue;
                }
                let value: Value = serde_json::from_str(&event.data).map_err(|error| {
                    AgentError::provider(format!(
                        "provider sent an invalid stream event: {error}: {}",
                        truncate_middle(&event.data, 200)
                    ))
                })?;
                accumulator.absorb(&value, sink);
                if value.get("type").and_then(Value::as_str) == Some("message_stop") {
                    break;
                }
                if value.get("type").and_then(Value::as_str) == Some("error") {
                    return Err(AgentError::provider(format!(
                        "provider reported a stream error: {}",
                        truncate_middle(&value.to_string(), 400)
                    )));
                }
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

fn parse_reply(reply: &Value, model: &str) -> Result<AssistantTurn> {
    let blocks = reply
        .get("content")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            AgentError::provider(format!(
                "reply has no content blocks: {}",
                truncate_middle(&reply.to_string(), 400)
            ))
        })?;

    let mut turn = AssistantTurn {
        finish: reply
            .get("stop_reason")
            .and_then(Value::as_str)
            .map(map_stop_reason),
        usage: parse_usage(reply.get("usage"), model),
        ..AssistantTurn::default()
    };

    for (index, block) in blocks.iter().enumerate() {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => turn.text.push_str(
                block
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
            ),
            Some("thinking") => turn.reasoning.push_str(
                block
                    .get("thinking")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
            ),
            Some("tool_use") => turn.tool_calls.push(ToolCallRequest {
                id: block
                    .get("id")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("call-{index}")),
                name: block
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                arguments: block.get("input").cloned().unwrap_or(json!({})),
            }),
            _ => {}
        }
    }
    Ok(turn)
}

fn parse_usage(value: Option<&Value>, model: &str) -> Usage {
    let Some(value) = value.filter(|value| value.is_object()) else {
        return Usage::default();
    };
    let usage = Usage {
        input_tokens: value
            .get("input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        output_tokens: value
            .get("output_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cache_read_tokens: value
            .get("cache_read_input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cache_write_tokens: value
            .get("cache_creation_input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cost_usd: 0.0,
    };
    Usage {
        cost_usd: cost_usd(model, &usage),
        ..usage
    }
}

fn map_stop_reason(reason: &str) -> FinishReason {
    match reason {
        "tool_use" => FinishReason::ToolCalls,
        "max_tokens" => FinishReason::Length,
        "refusal" => FinishReason::ContentFilter,
        _ => FinishReason::Stop,
    }
}

#[derive(Default)]
struct Accumulator {
    text: String,
    reasoning: String,
    /// `(id, name, partial json)` per content block index.
    calls: Vec<(String, String, String)>,
    finish: Option<FinishReason>,
    usage: Usage,
}

impl Accumulator {
    fn absorb(&mut self, event: &Value, sink: DeltaSink) {
        match event.get("type").and_then(Value::as_str) {
            Some("message_start") => {
                if let Some(usage) = event
                    .get("message")
                    .and_then(|message| message.get("usage"))
                {
                    let parsed = parse_usage(Some(usage), "");
                    self.usage.input_tokens = parsed.input_tokens;
                    self.usage.cache_read_tokens = parsed.cache_read_tokens;
                    self.usage.cache_write_tokens = parsed.cache_write_tokens;
                }
            }
            Some("content_block_start") => {
                let index = event.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let block = event.get("content_block").cloned().unwrap_or(Value::Null);
                if block.get("type").and_then(Value::as_str) == Some("tool_use") {
                    let id = block
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    let name = block
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    while self.calls.len() <= index {
                        self.calls
                            .push((String::new(), String::new(), String::new()));
                    }
                    self.calls[index] = (id, name, String::new());
                }
            }
            Some("content_block_delta") => {
                let index = event.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let delta = event.get("delta").cloned().unwrap_or(Value::Null);
                match delta.get("type").and_then(Value::as_str) {
                    Some("text_delta") => {
                        if let Some(text) = delta.get("text").and_then(Value::as_str)
                            && !text.is_empty()
                        {
                            self.text.push_str(text);
                            sink(Delta::Text(text.to_string()));
                        }
                    }
                    Some("thinking_delta") => {
                        if let Some(text) = delta.get("thinking").and_then(Value::as_str)
                            && !text.is_empty()
                        {
                            self.reasoning.push_str(text);
                            sink(Delta::Reasoning(text.to_string()));
                        }
                    }
                    Some("input_json_delta") => {
                        if let Some(partial) = delta.get("partial_json").and_then(Value::as_str) {
                            if let Some(slot) = self.calls.get_mut(index) {
                                slot.2.push_str(partial);
                            } else {
                                self.calls.push((
                                    String::new(),
                                    String::new(),
                                    partial.to_string(),
                                ));
                            }
                        }
                    }
                    _ => {}
                }
            }
            Some("message_delta") => {
                if let Some(reason) = event
                    .get("delta")
                    .and_then(|delta| delta.get("stop_reason"))
                    .and_then(Value::as_str)
                {
                    self.finish = Some(map_stop_reason(reason));
                }
                if let Some(usage) = event.get("usage") {
                    self.usage.output_tokens = usage
                        .get("output_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(self.usage.output_tokens);
                }
            }
            _ => {}
        }
    }

    fn finish(mut self, model: &str) -> Result<AssistantTurn> {
        if self.usage.input_tokens == 0 && self.usage.output_tokens == 0 {
            self.usage = Usage::estimated_from_text(&self.text, &self.text);
        }
        self.usage.cost_usd = cost_usd(model, &self.usage);

        let tool_calls = self
            .calls
            .into_iter()
            .filter(|(_, name, _)| !name.is_empty())
            .enumerate()
            .map(|(index, (id, name, arguments))| ToolCallRequest {
                id: if id.is_empty() {
                    format!("call-{index}")
                } else {
                    id
                },
                name,
                arguments: if arguments.trim().is_empty() {
                    json!({})
                } else {
                    serde_json::from_str(&arguments).unwrap_or(json!({"raw": arguments}))
                },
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
    use neo_protocol::{Message, Part, ToolCallId};

    fn provider() -> AnthropicProvider {
        let mut settings = ProviderSettings::new("anthropic", ProviderKind::Anthropic);
        settings.api_key = Some("test-key".into());
        settings.default_model = "claude-sonnet-4".into();
        AnthropicProvider::new(&settings).unwrap()
    }

    #[test]
    fn system_prompt_moves_to_the_dedicated_field() {
        let provider = provider();
        let mut request = CompletionRequest::new("claude-sonnet-4");
        request.system = Some("be brief".into());
        request.messages = vec![Message::system("extra rules"), Message::user("hi")];
        let body = provider.request_body(&request);
        assert_eq!(body["system"], "be brief\n\nextra rules");
        assert_eq!(body["messages"].as_array().unwrap().len(), 1);
        assert_eq!(body["messages"][0]["content"][0]["text"], "hi");
        assert_eq!(body["max_tokens"], DEFAULT_MAX_TOKENS);
    }

    #[test]
    fn consecutive_user_turns_are_merged() {
        let provider = provider();
        let mut request = CompletionRequest::new("claude-sonnet-4");
        request.messages = vec![
            Message::new(
                Role::Tool,
                vec![Part::ToolResult {
                    id: ToolCallId::new("call-1"),
                    name: "read".into(),
                    content: "ok".into(),
                    is_error: false,
                }],
            ),
            Message::user("next"),
        ];
        let body = provider.request_body(&request);
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0]["content"][0]["type"], "tool_result");
        assert_eq!(messages[0]["content"][1]["text"], "next");
    }

    #[test]
    fn tool_use_blocks_are_replayed() {
        let provider = provider();
        let mut request = CompletionRequest::new("claude-sonnet-4");
        request.messages = vec![Message::new(
            Role::Assistant,
            vec![Part::ToolCall {
                id: ToolCallId::new("toolu_1"),
                name: "read".into(),
                arguments: json!({"path": "a.txt"}),
            }],
        )];
        let body = provider.request_body(&request);
        assert_eq!(body["messages"][0]["content"][0]["type"], "tool_use");
        assert_eq!(body["messages"][0]["content"][0]["input"]["path"], "a.txt");
    }

    #[test]
    fn parses_content_blocks() {
        let reply = json!({
            "content": [
                {"type": "thinking", "thinking": "hmm"},
                {"type": "text", "text": "looking"},
                {"type": "tool_use", "id": "toolu_1", "name": "read", "input": {"path": "a"}}
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 10, "output_tokens": 4}
        });
        let turn = parse_reply(&reply, "claude-sonnet-4").unwrap();
        assert_eq!(turn.text, "looking");
        assert_eq!(turn.reasoning, "hmm");
        assert_eq!(turn.tool_calls[0].name, "read");
        assert_eq!(turn.finish_reason(), FinishReason::ToolCalls);
        assert!(turn.usage.cost_usd > 0.0);
    }

    #[test]
    fn accumulates_a_streamed_run() {
        let mut accumulator = Accumulator::default();
        let mut text = String::new();
        let mut sink = |delta: Delta| {
            if let Delta::Text(fragment) = delta {
                text.push_str(&fragment);
            }
        };
        for event in [
            json!({"type": "message_start", "message": {"usage": {"input_tokens": 12}}}),
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text"}}),
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hel"}}),
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "lo"}}),
            json!({"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "read"}}),
            json!({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "{\"path\":"}}),
            json!({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "\"a\"}"}}),
            json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 7}}),
            json!({"type": "message_stop"}),
        ] {
            accumulator.absorb(&event, &mut sink);
        }
        let turn = accumulator.finish("claude-sonnet-4").unwrap();
        assert_eq!(text, "Hello");
        assert_eq!(turn.tool_calls[0].arguments["path"], "a");
        assert_eq!(turn.usage.input_tokens, 12);
        assert_eq!(turn.usage.output_tokens, 7);
        assert_eq!(turn.finish, Some(FinishReason::ToolCalls));
    }

    #[test]
    fn images_use_base64_sources() {
        let provider = provider();
        let mut request = CompletionRequest::new("claude-sonnet-4");
        request.messages = vec![Message::new(
            Role::User,
            vec![
                Part::text("what is this?"),
                Part::Image {
                    mime: "image/png".into(),
                    data: "AAAA".into(),
                },
            ],
        )];
        let body = provider.request_body(&request);
        assert_eq!(
            body["messages"][0]["content"][1]["source"]["media_type"],
            "image/png"
        );
    }
}
