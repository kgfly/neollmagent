//! Errors that carry an exit code.
//!
//! Every failure the agent can hit maps onto one of the [`ExitCode`] values, so
//! headless callers get deterministic behaviour without matching on error text.

use crate::exit::ExitCode;

/// Broad classification of a failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// Bad configuration or command-line usage.
    Config,
    /// The provider refused, was unreachable or returned garbage.
    Provider,
    /// A permission rule denied the action.
    Approval,
    /// A turn, cost or wall-clock guard tripped.
    Limit,
    /// Everything else: tool failures, IO, invalid model output.
    Agent,
}

impl ErrorKind {
    pub fn exit_code(self) -> ExitCode {
        match self {
            Self::Config => ExitCode::ConfigError,
            Self::Provider => ExitCode::ProviderError,
            Self::Approval => ExitCode::ApprovalDenied,
            Self::Limit => ExitCode::LimitExceeded,
            Self::Agent => ExitCode::AgentError,
        }
    }
}

/// The crate's error type.
#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct AgentError {
    kind: ErrorKind,
    message: String,
    /// Whether a retry could plausibly succeed.
    retryable: bool,
}

impl AgentError {
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            retryable: false,
        }
    }

    pub fn config(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Config, message)
    }

    pub fn provider(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Provider, message)
    }

    pub fn approval(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Approval, message)
    }

    pub fn limit(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Limit, message)
    }

    pub fn agent(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Agent, message)
    }

    /// Mark the error as worth retrying (rate limits, 5xx, timeouts).
    pub fn retryable(mut self) -> Self {
        self.retryable = true;
        self
    }

    pub fn kind(&self) -> ErrorKind {
        self.kind
    }

    pub fn message(&self) -> &str {
        &self.message
    }

    pub fn is_retryable(&self) -> bool {
        self.retryable
    }

    pub fn exit_code(&self) -> ExitCode {
        self.kind.exit_code()
    }
}

impl From<std::io::Error> for AgentError {
    fn from(error: std::io::Error) -> Self {
        Self::agent(error.to_string())
    }
}

impl From<serde_json::Error> for AgentError {
    fn from(error: serde_json::Error) -> Self {
        Self::agent(error.to_string())
    }
}

/// Result alias for the crate.
pub type Result<T> = std::result::Result<T, AgentError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_map_to_exit_codes() {
        assert_eq!(AgentError::config("x").exit_code(), ExitCode::ConfigError);
        assert_eq!(
            AgentError::provider("x").exit_code(),
            ExitCode::ProviderError
        );
        assert_eq!(
            AgentError::approval("x").exit_code(),
            ExitCode::ApprovalDenied
        );
        assert_eq!(AgentError::limit("x").exit_code(), ExitCode::LimitExceeded);
        assert_eq!(AgentError::agent("x").exit_code(), ExitCode::AgentError);
    }

    #[test]
    fn retryability_is_opt_in() {
        assert!(!AgentError::provider("boom").is_retryable());
        assert!(AgentError::provider("boom").retryable().is_retryable());
        assert_eq!(AgentError::provider("boom").message(), "boom");
    }
}
