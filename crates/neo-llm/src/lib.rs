//! Provider adapters and the streaming interface the agent loop talks to.
//!
//! Three wire formats cover the market:
//!
//! * [`ProviderKind::OpenAi`] — the `/chat/completions` shape used by OpenAI,
//!   OpenRouter, DeepSeek, Groq, Mistral, xAI, LM Studio and vLLM.
//! * [`ProviderKind::Ollama`] — the same shape on the local daemon's `/v1` path,
//!   but without an API key.
//! * [`ProviderKind::Anthropic`] — `/v1/messages`.
//! * [`ProviderKind::Gemini`] — `:generateContent`.
//!
//! [`Provider::complete`] is blocking and reports text deltas through a
//! callback so the CLI can stream to a terminal, an NDJSON pipeline or a test
//! without an async runtime.

#![forbid(unsafe_code)]

pub mod anthropic;
pub mod gemini;
pub mod http;
pub mod openai;
pub mod pricing;
pub mod scripted;

use std::sync::Arc;
use std::time::Duration;

use neo_protocol::{AgentError, FinishReason, Message, Result, Usage};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub use http::{DEFAULT_RETRIES, DEFAULT_TIMEOUT};
pub use pricing::cost_usd;
pub use scripted::ScriptedProvider;

/// A tool advertised to the model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    /// JSON Schema for the arguments object.
    pub parameters: Value,
}

impl ToolSpec {
    pub fn new(name: impl Into<String>, description: impl Into<String>, parameters: Value) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters,
        }
    }
}

/// One completion request.
#[derive(Clone, Debug)]
pub struct CompletionRequest {
    pub model: String,
    /// System prompt, sent in the provider's dedicated field.
    pub system: Option<String>,
    pub messages: Vec<Message>,
    pub tools: Vec<ToolSpec>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    /// Ask the provider to stream. Non-streaming providers ignore it.
    pub stream: bool,
}

impl CompletionRequest {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            system: None,
            messages: Vec::new(),
            tools: Vec::new(),
            max_tokens: None,
            temperature: None,
            stream: true,
        }
    }
}

/// A tool call the model requested.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolCallRequest {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

/// A streamed fragment of the assistant's reply.
#[derive(Clone, Debug, PartialEq)]
pub enum Delta {
    Text(String),
    Reasoning(String),
}

/// Callback receiving [`Delta`]s as they arrive.
pub type DeltaSink<'a> = &'a mut dyn FnMut(Delta);

/// The assistant's reply for one turn.
#[derive(Clone, Debug, Default)]
pub struct AssistantTurn {
    pub text: String,
    pub reasoning: String,
    pub tool_calls: Vec<ToolCallRequest>,
    pub finish: Option<FinishReason>,
    pub usage: Usage,
}

impl AssistantTurn {
    pub fn finish_reason(&self) -> FinishReason {
        self.finish.unwrap_or(if self.tool_calls.is_empty() {
            FinishReason::Stop
        } else {
            FinishReason::ToolCalls
        })
    }
}

/// Supported wire formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProviderKind {
    /// OpenAI `/chat/completions` shape.
    #[serde(alias = "openai", alias = "openai_compatible")]
    OpenAi,
    /// Local Ollama daemon, OpenAI-compatible `/v1`.
    Ollama,
    /// Anthropic `/v1/messages`.
    Anthropic,
    /// Google Gemini `:generateContent`.
    Gemini,
}

impl ProviderKind {
    /// Parse a `type = "..."` value from the config file.
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "openai" | "openai-compatible" | "openai_compatible" | "compatible" => {
                Some(Self::OpenAi)
            }
            "ollama" => Some(Self::Ollama),
            "anthropic" | "claude" => Some(Self::Anthropic),
            "gemini" | "google" => Some(Self::Gemini),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::OpenAi => "openai",
            Self::Ollama => "ollama",
            Self::Anthropic => "anthropic",
            Self::Gemini => "gemini",
        }
    }

    /// Environment variable that normally holds the key.
    pub fn api_key_env(&self) -> &'static str {
        match self {
            Self::OpenAi => "OPENAI_API_KEY",
            Self::Ollama => "",
            Self::Anthropic => "ANTHROPIC_API_KEY",
            Self::Gemini => "GEMINI_API_KEY",
        }
    }

    /// Base URL used when the config does not set one.
    pub fn default_base_url(&self) -> &'static str {
        match self {
            Self::OpenAi => "https://api.openai.com/v1",
            Self::Ollama => "http://localhost:11434/v1",
            Self::Anthropic => "https://api.anthropic.com/v1",
            Self::Gemini => "https://generativelanguage.googleapis.com/v1beta",
        }
    }
}

/// A model the provider serves.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    #[serde(default)]
    pub context_window: Option<usize>,
    #[serde(default)]
    pub max_output_tokens: Option<u32>,
}

/// Everything needed to build a provider.
#[derive(Clone, Debug)]
pub struct ProviderSettings {
    pub name: String,
    pub kind: ProviderKind,
    pub base_url: String,
    pub api_key: Option<String>,
    /// Extra headers, e.g. `openai-organization`.
    pub headers: Vec<(String, String)>,
    pub default_model: String,
    pub models: Vec<ModelInfo>,
    pub timeout: Duration,
    pub retries: u32,
}

impl ProviderSettings {
    pub fn new(name: impl Into<String>, kind: ProviderKind) -> Self {
        let name = name.into();
        Self {
            default_model: String::new(),
            base_url: kind.default_base_url().to_string(),
            api_key: None,
            headers: Vec::new(),
            models: Vec::new(),
            timeout: DEFAULT_TIMEOUT,
            retries: DEFAULT_RETRIES,
            name,
            kind,
        }
    }

    /// Context window for `model`, falling back to a conservative default.
    pub fn context_window(&self, model: &str) -> usize {
        self.models
            .iter()
            .find(|candidate| candidate.id == model)
            .and_then(|candidate| candidate.context_window)
            .or_else(|| pricing::context_window(model))
            .unwrap_or(128_000)
    }
}

/// A provider the agent loop can call.
pub trait Provider: Send + Sync {
    fn name(&self) -> &str;

    fn kind(&self) -> ProviderKind;

    /// Model used when the caller does not name one.
    fn default_model(&self) -> &str;

    /// Run one completion, streaming deltas into `sink`.
    fn complete(&self, request: &CompletionRequest, sink: DeltaSink) -> Result<AssistantTurn>;
}

/// Build a provider from settings.
pub fn build(settings: &ProviderSettings) -> Result<Arc<dyn Provider>> {
    let provider: Arc<dyn Provider> = match settings.kind {
        ProviderKind::OpenAi | ProviderKind::Ollama => {
            Arc::new(openai::OpenAiProvider::new(settings)?)
        }
        ProviderKind::Anthropic => Arc::new(anthropic::AnthropicProvider::new(settings)?),
        ProviderKind::Gemini => Arc::new(gemini::GeminiProvider::new(settings)?),
    };
    Ok(provider)
}

/// Require an API key unless the provider runs locally.
pub(crate) fn require_key(settings: &ProviderSettings) -> Result<()> {
    if settings.kind == ProviderKind::Ollama {
        return Ok(());
    }
    if settings
        .api_key
        .as_deref()
        .map(str::trim)
        .is_none_or(str::is_empty)
    {
        let env = settings.kind.api_key_env();
        return Err(AgentError::config(format!(
            "provider {:?} needs an API key: set {} or `[providers.{0}] api_key` in the config",
            settings.name, env
        )));
    }
    Ok(())
}

/// Join a base URL and a path without doubling slashes.
pub(crate) fn join_url(base: &str, path: &str) -> String {
    format!(
        "{}/{}",
        base.trim_end_matches('/'),
        path.trim_start_matches('/')
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provider_kinds_parse_their_config_aliases() {
        assert_eq!(ProviderKind::parse("openai"), Some(ProviderKind::OpenAi));
        assert_eq!(
            ProviderKind::parse("OpenAI-Compatible"),
            Some(ProviderKind::OpenAi)
        );
        assert_eq!(ProviderKind::parse("claude"), Some(ProviderKind::Anthropic));
        assert_eq!(ProviderKind::parse("google"), Some(ProviderKind::Gemini));
        assert_eq!(ProviderKind::parse("nope"), None);
        assert_eq!(ProviderKind::Ollama.as_str(), "ollama");
    }

    #[test]
    fn urls_join_cleanly() {
        assert_eq!(
            join_url("https://api.openai.com/v1/", "/chat/completions"),
            "https://api.openai.com/v1/chat/completions"
        );
    }

    #[test]
    fn local_providers_need_no_key() {
        let mut settings = ProviderSettings::new("llama", ProviderKind::Ollama);
        require_key(&settings).unwrap();
        settings.kind = ProviderKind::Anthropic;
        settings.name = "anthropic".into();
        let error = require_key(&settings).unwrap_err();
        assert!(error.message().contains("ANTHROPIC_API_KEY"));
        assert_eq!(error.exit_code(), neo_protocol::ExitCode::ConfigError);
    }

    #[test]
    fn context_window_prefers_configured_models() {
        let mut settings = ProviderSettings::new("openai", ProviderKind::OpenAi);
        settings.models.push(ModelInfo {
            id: "custom".into(),
            context_window: Some(4096),
            max_output_tokens: None,
        });
        assert_eq!(settings.context_window("custom"), 4096);
        assert!(settings.context_window("unknown-model").is_none_or(|w| w > 0));
    }

    #[test]
    fn turns_default_their_finish_reason() {
        let mut turn = AssistantTurn::default();
        assert_eq!(turn.finish_reason(), FinishReason::Stop);
        turn.tool_calls.push(ToolCallRequest {
            id: "call-1".into(),
            name: "read".into(),
            arguments: Value::Null,
        });
        assert_eq!(turn.finish_reason(), FinishReason::ToolCalls);
    }
}
