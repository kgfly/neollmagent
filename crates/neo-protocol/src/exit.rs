//! Deterministic process exit codes (CLI-05).
//!
//! | Code | Meaning |
//! |---|---|
//! | 0 | success |
//! | 1 | agent error (the run failed for a non-classified reason) |
//! | 2 | configuration or usage error |
//! | 3 | approval denied or the run was aborted |
//! | 4 | provider error (auth, transport, API) |
//! | 5 | a limit was exceeded (turns, cost, time) |

use serde::{Deserialize, Serialize};

/// The exit code `neo` returns for a run.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum ExitCode {
    #[default]
    Success,
    AgentError,
    ConfigError,
    ApprovalDenied,
    ProviderError,
    LimitExceeded,
}

impl ExitCode {
    /// The numeric code shells observe.
    pub fn as_i32(self) -> i32 {
        match self {
            Self::Success => 0,
            Self::AgentError => 1,
            Self::ConfigError => 2,
            Self::ApprovalDenied => 3,
            Self::ProviderError => 4,
            Self::LimitExceeded => 5,
        }
    }

    /// A short label used in diagnostics and logs.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Success => "success",
            Self::AgentError => "agent error",
            Self::ConfigError => "config error",
            Self::ApprovalDenied => "approval denied",
            Self::ProviderError => "provider error",
            Self::LimitExceeded => "limit exceeded",
        }
    }
}

impl From<ExitCode> for i32 {
    fn from(code: ExitCode) -> Self {
        code.as_i32()
    }
}

impl std::process::Termination for ExitCode {
    fn report(self) -> std::process::ExitCode {
        std::process::ExitCode::from(self.as_i32() as u8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_are_stable() {
        assert_eq!(ExitCode::Success.as_i32(), 0);
        assert_eq!(ExitCode::AgentError.as_i32(), 1);
        assert_eq!(ExitCode::ConfigError.as_i32(), 2);
        assert_eq!(ExitCode::ApprovalDenied.as_i32(), 3);
        assert_eq!(ExitCode::ProviderError.as_i32(), 4);
        assert_eq!(ExitCode::LimitExceeded.as_i32(), 5);
        assert_eq!(ExitCode::default(), ExitCode::Success);
        assert_eq!(ExitCode::LimitExceeded.as_str(), "limit exceeded");
    }
}
