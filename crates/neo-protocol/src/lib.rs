//! Provider-neutral protocol shared by every NeoLLMAgent crate.
//!
//! The agent loop never sees a provider wire format: providers translate
//! [`Message`]s into their own JSON and translate the reply back into
//! [`AssistantTurn`] values. The CLI, the server and the tests all observe the
//! run through [`AgentEvent`]s.
//!
//! ```
//! use neo_protocol::{Message, Role};
//!
//! let message = Message::from_text(Role::User, "explain src/lib.rs");
//! assert_eq!(message.text(), "explain src/lib.rs");
//! ```

#![forbid(unsafe_code)]

pub mod error;
pub mod event;
pub mod exit;
pub mod id;
pub mod message;
pub mod usage;

pub use error::{AgentError, ErrorKind, Result};
pub use event::{AgentEvent, FinishReason};
pub use exit::ExitCode;
pub use id::{MessageId, ToolCallId, new_id};
pub use message::{Message, Part, Role, Transcript, truncate_middle};
pub use usage::{ModelRef, Usage};
