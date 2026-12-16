//! The Gemini `:generateContent` wire format.

use neo_protocol::{AgentError, FinishReason, Result, Role, Usage, truncate_middle};
use serde_json::{Value, json};

use crate::http::Http;
use crate::pricing::cost_usd;
use crate::{
    AssistantTurn, CompletionRequest, Delta, DeltaSink, Provider, ProviderKind, ProviderSettings,
    ToolCallRequest, join_url, require_key,
};

/// Adapter for Google's Gemini API.
pub struct GeminiProvider {
    settings: ProviderSettings,
    http: Http,
}

impl GeminiProvider {
    pub fn new(settings: &ProviderSettings) -> Result<Self> {
        require_key(settings)?;
        Ok(Self {
            http: Http::new(settings.timeout, settings.retries)?,
            settings: settings.clone(),
        })
    }

    fn endpoint(&self, model: &str, stream: bool) -> String {
        let model = model.trim_start_matches("models/");
        if stream {
            join_url(
                &self.settings.base_url,
                &format!("/models/{model}:streamGenerateContent?alt=sse"),
            )
        } else {
            join_url(
                &self.settings.base_url,
                &format!("/models/{model}:generateContent"),
            )
        }
    }

    fn headers(&self) -> Vec<(String, String)> {
        let mut headers = vec![("content-type".to_string(), "application/json".to_string())];
        if let Some(key) = self.settings.api_key.as_deref().map(str::trim)
            && !key.is_empty()
        {
            headers.push(("x-goog-api-key".to_string(), key.to_string()));
        }
        headers.extend(self.settings.headers.iter().cloned());
        headers
    }

    pub(crate) fn request_body(&self, request: &CompletionRequest) -> Value {
        let mut system_parts = Vec::new();
        if let Some(system) = request.system.as_deref()
            && !system.trim().is_empty()
        {
            system_parts.push(json!({"text": system}));
        }

        let mut contents: Vec<Value> = Vec::new();
        for message in &request.messages {
            match message.role {
                Role::System => {
                    let text = message.text();
                    if !text.trim().is_empty() {
                        system_parts.push(json!({"text": text}));
                    }
                }
                Role::Tool => {
                    let parts: Vec<Value> = message
                        .tool_results()
                        .into_iter()
                        .map(|(_, name, content, is_error)| {
                            let payload = if is_error {
                                json!({"error": content})
                            } else {
                                json!({"result": content})
                            };
                            json!({"functionResponse": {"name": name, "response": payload}})
                        })
                        .collect();
                    push_parts(&mut contents, "user", parts);
                }
                Role::User | Role::Assistant => {
                    let role = if message.role == Role::Assistant {
                        "model"
                    } else {
                        "user"
                    };
                    let mut parts = Vec::new();
                    let text = message.text();
                    if !text.is_empty() {
                        parts.push(json!({"text": text}));
                    }
                    for (mime, data) in message.images() {
                        parts.push(json!({"inlineData": {"mimeType": mime, "data": data}}));
                    }
                    for (_, name, arguments) in message.tool_calls() {
                        parts.push(json!({"functionCall": {"name": name, "args": arguments}}));
                    }
                    push_parts(&mut contents, role, parts);
                }
            }
        }

        let mut body = json!({"contents": contents});
        if !system_parts.is_empty() {
            body["systemInstruction"] = json!({"parts": system_parts});
        }
        if !request.tools.is_empty() {
            body["tools"] = json!([{
                "functionDeclarations": request
                    .tools
                    .iter()
                    .map(|tool| {
                        json!({
                            "name": tool.name,
                            "description": tool.description,
                            "parameters": tool.parameters,
                        })
                    })
                    .collect::<Vec<_>>(),
            }]);
        }
        let mut generation = serde_json::Map::new();
        if let Some(max_tokens) = request.max_tokens {
            generation.insert("maxOutputTokens".into(), json!(max_tokens));
        }
        if let Some(temperature) = request.temperature {
            generation.insert("temperature".into(), json!(temperature));
        }
        if !generation.is_empty() {
            body["generationConfig"] = Value::Object(generation);
        }
        body
    }
}

/// Append parts, merging into the previous entry when the roles match.
fn push_parts(contents: &mut Vec<Value>, role: &str, parts: Vec<Value>) {
    if parts.is_empty() {
        return;
    }
    if let Some(last) = contents.last_mut()
        && last.get("role").and_then(Value::as_str) == Some(role)
        && let Some(existing) = last.get_mut("parts").and_then(Value::as_array_mut)
    {
        existing.extend(parts);
        return;
    }
    contents.push(json!({"role": role, "parts": Value::Array(parts)}));
}

impl Provider for GeminiProvider {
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
            let url = self.endpoint(&request.model, true);
            let mut stream = self.http.post_stream(&url, &self.headers(), &body)?;
            let mut accumulator = Accumulator::default();
            while let Some(event) = stream.next_event()? {
                if event.data.trim().is_empty() {
                    continue;
                }
                let value: Value = serde_json::from_str(&event.data).map_err(|error| {
                    AgentError::provider(format!(
                        "provider sent an invalid stream chunk: {error}: {}",
                        truncate_middle(&event.data, 200)
                    ))
                })?;
                accumulator.absorb(&value, sink);
            }
            accumulator.finish(&request.model)
        } else {
            let url = self.endpoint(&request.model, false);
            let reply = self.http.post_json(&url, &self.headers(), &body)?;
            let mut turn = parse_reply(&reply, &request.model)?;
            if !turn.text.is_empty() {
                sink(Delta::Text(turn.text.clone()));
            }
            let finish = turn.finish_reason();
            turn.finish.get_or_insert(finish);
            Ok(turn)
        }
    }
}

fn parse_reply(reply: &Value, model: &str) -> Result<AssistantTurn> {
    let candidate = reply
        .get("candidates")
        .and_then(|candidates| candidates.get(0))
        .ok_or_else(|| {
            AgentError::provider(format!(
                "reply has no candidates (blocked by a safety filter?): {}",
                truncate_middle(&reply.to_string(), 400)
            ))
        })?;

    let mut turn = AssistantTurn {
        finish: candidate
            .get("finishReason")
            .and_then(Value::as_str)
            .map(map_finish_reason),
        usage: parse_usage(reply.get("usageMetadata"), model),
        ..AssistantTurn::default()
    };

    let parts = candidate
        .get("content")
        .and_then(|content| content.get("parts"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    for (index, part) in parts.iter().enumerate() {
        if let Some(text) = part.get("text").and_then(Value::as_str) {
            turn.text.push_str(text);
        }
        if let Some(call) = part.get("functionCall") {
            turn.tool_calls.push(ToolCallRequest {
                id: format!("call-{index}"),
                name: call
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                arguments: call.get("args").cloned().unwrap_or(json!({})),
            });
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
            .get("promptTokenCount")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        output_tokens: value
            .get("candidatesTokenCount")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cache_read_tokens: value
            .get("cachedContentTokenCount")
            .and_then(Value::as_u64)
            .unwrap_or(0),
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
        "MAX_TOKENS" => FinishReason::Length,
        "SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" => FinishReason::ContentFilter,
        _ => FinishReason::Stop,
    }
}

#[derive(Default)]
struct Accumulator {
    text: String,
    tool_calls: Vec<ToolCallRequest>,
    finish: Option<FinishReason>,
    usage: Usage,
}

impl Accumulator {
    fn absorb(&mut self, chunk: &Value, sink: DeltaSink) {
        if let Some(usage) = chunk.get("usageMetadata") {
            self.usage = parse_usage(Some(usage), "");
        }
        let Some(candidate) = chunk.get("candidates").and_then(|value| value.get(0)) else {
            return;
        };
        if let Some(reason) = candidate.get("finishReason").and_then(Value::as_str) {
            self.finish = Some(map_finish_reason(reason));
        }
        let parts = candidate
            .get("content")
            .and_then(|content| content.get("parts"))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        for part in parts {
            if let Some(text) = part.get("text").and_then(Value::as_str)
                && !text.is_empty()
            {
                self.text.push_str(text);
                sink(Delta::Text(text.to_string()));
            }
            if let Some(call) = part.get("functionCall") {
                let index = self.tool_calls.len();
                self.tool_calls.push(ToolCallRequest {
                    id: format!("call-{index}"),
                    name: call
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                    arguments: call.get("args").cloned().unwrap_or(json!({})),
                });
            }
        }
    }

    fn finish(mut self, model: &str) -> Result<AssistantTurn> {
        if self.usage.input_tokens == 0 && self.usage.output_tokens == 0 {
            self.usage = Usage::estimated_from_text(&self.text, &self.text);
        }
        self.usage.cost_usd = cost_usd(model, &self.usage);
        Ok(AssistantTurn {
            text: self.text,
            reasoning: String::new(),
            tool_calls: self.tool_calls,
            finish: self.finish,
            usage: self.usage,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neo_protocol::{Message, Part, ToolCallId};

    fn provider() -> GeminiProvider {
        let mut settings = ProviderSettings::new("gemini", ProviderKind::Gemini);
        settings.api_key = Some("test-key".into());
        settings.default_model = "gemini-2.5-pro".into();
        GeminiProvider::new(&settings).unwrap()
    }

    #[test]
    fn endpoints_differ_for_streaming() {
        let provider = provider();
        assert!(
            provider
                .endpoint("gemini-2.5-pro", false)
                .ends_with("/models/gemini-2.5-pro:generateContent")
        );
        assert!(
            provider
                .endpoint("models/gemini-2.5-pro", true)
                .contains(":streamGenerateContent?alt=sse")
        );
    }

    #[test]
    fn body_uses_roles_and_system_instruction() {
        let provider = provider();
        let mut request = CompletionRequest::new("gemini-2.5-pro");
        request.system = Some("be brief".into());
        request.messages = vec![Message::user("hi"), Message::assistant("hello")];
        let body = provider.request_body(&request);
        assert_eq!(body["systemInstruction"]["parts"][0]["text"], "be brief");
        assert_eq!(body["contents"][0]["role"], "user");
        assert_eq!(body["contents"][1]["role"], "model");
    }

    #[test]
    fn tool_results_reference_the_function_name() {
        let provider = provider();
        let mut request = CompletionRequest::new("gemini-2.5-pro");
        request.messages = vec![Message::new(
            Role::Tool,
            vec![Part::ToolResult {
                id: ToolCallId::new("call-1"),
                name: "read".into(),
                content: "ok".into(),
                is_error: false,
            }],
        )];
        let body = provider.request_body(&request);
        let part = &body["contents"][0]["parts"][0];
        assert_eq!(part["functionResponse"]["name"], "read");
        assert_eq!(part["functionResponse"]["response"]["result"], "ok");
    }

    #[test]
    fn parses_text_and_function_calls() {
        let reply = json!({
            "candidates": [{
                "finishReason": "STOP",
                "content": {"parts": [
                    {"text": "hello"},
                    {"functionCall": {"name": "read", "args": {"path": "a"}}}
                ]}
            }],
            "usageMetadata": {"promptTokenCount": 30, "candidatesTokenCount": 5}
        });
        let turn = parse_reply(&reply, "gemini-2.5-pro").unwrap();
        assert_eq!(turn.text, "hello");
        assert_eq!(turn.tool_calls[0].name, "read");
        assert_eq!(turn.tool_calls[0].arguments["path"], "a");
        assert_eq!(turn.usage.input_tokens, 30);
        assert!(turn.usage.cost_usd > 0.0);
    }

    #[test]
    fn blocked_replies_are_provider_errors() {
        let error = parse_reply(&json!({"promptFeedback": {}}), "gemini-2.5-pro").unwrap_err();
        assert!(error.message().contains("safety"));
    }

    #[test]
    fn accumulates_streamed_text() {
        let mut accumulator = Accumulator::default();
        let mut text = String::new();
        let mut sink = |delta: Delta| {
            if let Delta::Text(fragment) = delta {
                text.push_str(&fragment);
            }
        };
        for chunk in [
            json!({"candidates":[{"content":{"parts":[{"text":"a"}]}}]}),
            json!({"candidates":[{"content":{"parts":[{"text":"b"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":3,"candidatesTokenCount":2}}),
        ] {
            accumulator.absorb(&chunk, &mut sink);
        }
        let turn = accumulator.finish("gemini-2.5-pro").unwrap();
        assert_eq!(text, "ab");
        assert_eq!(turn.text, "ab");
        assert_eq!(turn.finish, Some(FinishReason::Stop));
    }
}
