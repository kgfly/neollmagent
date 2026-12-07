//! Small tools with no side effects: `think` and `finish`.
//!
//! `think` gives the model a place to reason out loud without touching anything.
//! `finish` is how a headless run reports a structured result (TL-27): the agent
//! loop stops once it is called and the payload becomes the run's output.

use neo_llm::ToolSpec;
use neo_protocol::Result;
use serde_json::{Value, json};

use crate::{Tool, ToolContext, ToolPlan, ToolResult, arg_opt_str, arg_str};

/// Every non-side-effecting tool.
pub fn tools() -> Vec<Box<dyn Tool>> {
    vec![Box::new(Think), Box::new(Finish)]
}

/// `think(thought)`
pub struct Think;

impl Tool for Think {
    fn name(&self) -> &str {
        "think"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "think".to_string(),
            description: "Record a private note: plan, weigh two approaches, or check the \
                          problem statement. Nothing outside the transcript changes."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {"thought": {"type": "string"}},
                "required": ["thought"],
                "additionalProperties": false
            }),
        }
    }

    fn plan(&self, _args: &Value) -> Result<ToolPlan> {
        Ok(ToolPlan {
            summary: "think".to_string(),
            mutating: false,
            path: None,
        })
    }

    fn run(&self, ctx: &ToolContext, args: &Value) -> Result<ToolResult> {
        let thought = arg_str(args, "thought")?;
        let (content, spill) = ctx.limit(
            "think",
            format!("noted ({} characters):\n{thought}", thought.chars().count()),
        );
        Ok(ToolResult {
            truncated: spill.is_some(),
            spill: spill.map(|spill| spill.path),
            is_error: false,
            content,
        })
    }
}

/// `finish(summary, result?)`
pub struct Finish;

impl Tool for Finish {
    fn name(&self) -> &str {
        "finish"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "finish".to_string(),
            description: "Declare the task complete with a summary and optional structured \
                          result (JSON). The run stops after this call, so only use it when \
                          the work is genuinely done."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "What changed and why"},
                    "result": {"description": "Optional structured result (any JSON value)"}
                },
                "required": ["summary"],
                "additionalProperties": false
            }),
        }
    }

    fn plan(&self, args: &Value) -> Result<ToolPlan> {
        Ok(ToolPlan {
            summary: format!(
                "finish: {}",
                arg_opt_str(args, "summary").unwrap_or("<missing>")
            ),
            mutating: false,
            path: None,
        })
    }

    fn run(&self, ctx: &ToolContext, args: &Value) -> Result<ToolResult> {
        let summary = arg_str(args, "summary")?;
        let payload = json!({
            "summary": summary,
            "result": args.get("result").cloned().unwrap_or(Value::Null),
        });
        *ctx.finished.lock().expect("finish slot poisoned") = Some(payload);
        Ok(ToolResult::ok(format!(
            "task finished: {summary}\nThe run will now stop."
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SandboxMode;

    #[test]
    fn think_echoes_the_note_and_changes_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = ToolContext::new(dir.path(), SandboxMode::ReadOnly);
        let result = Think
            .run(&ctx, &json!({"thought": "two options, pick the smaller"}))
            .unwrap();
        assert!(result.content.contains("two options"));
        assert!(!result.is_error);
        assert!(ctx.finished.lock().unwrap().is_none());
    }

    #[test]
    fn finish_records_the_payload() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = ToolContext::new(dir.path(), SandboxMode::ReadOnly);
        Finish
            .run(
                &ctx,
                &json!({"summary": "fixed the parser", "result": {"files": 2}}),
            )
            .unwrap();
        let recorded = ctx.finished.lock().unwrap().clone().unwrap();
        assert_eq!(recorded["summary"], "fixed the parser");
        assert_eq!(recorded["result"]["files"], 2);
    }

    #[test]
    fn finish_requires_a_summary() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = ToolContext::new(dir.path(), SandboxMode::ReadOnly);
        assert!(Finish.run(&ctx, &json!({})).is_err());
    }
}
