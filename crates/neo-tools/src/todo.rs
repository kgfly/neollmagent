//! `todo_write` / `todo_read`: the agent's own task list (TL-10).
//!
//! The list lives in the session, not on disk: it is a planning aid for the
//! current run. Keeping it in [`ToolContext`](crate::ToolContext) means the UI
//! can render progress from the same state the model writes.

use neo_llm::ToolSpec;
use neo_protocol::{AgentError, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{Tool, ToolContext, ToolPlan, ToolResult, arg_opt_str, arg_str};

/// One task.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TodoItem {
    /// Stable short identifier, e.g. `fix-parser`.
    pub id: String,
    pub title: String,
    #[serde(default)]
    pub detail: String,
    #[serde(default)]
    pub status: TodoStatus,
}

/// Task state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TodoStatus {
    #[default]
    Pending,
    InProgress,
    Done,
    Blocked,
}

impl TodoStatus {
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "pending" | "todo" | "open" => Some(Self::Pending),
            "in_progress" | "inprogress" | "active" | "doing" => Some(Self::InProgress),
            "done" | "complete" | "completed" => Some(Self::Done),
            "blocked" | "stuck" => Some(Self::Blocked),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::InProgress => "in_progress",
            Self::Done => "done",
            Self::Blocked => "blocked",
        }
    }
}

/// The task list.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TodoList {
    pub items: Vec<TodoItem>,
}

impl TodoList {
    /// Insert or replace a task by id.
    pub fn upsert(&mut self, item: TodoItem) {
        match self
            .items
            .iter_mut()
            .find(|existing| existing.id == item.id)
        {
            Some(existing) => *existing = item,
            None => self.items.push(item),
        }
    }

    /// Remove a task by id; returns whether it existed.
    pub fn remove(&mut self, id: &str) -> bool {
        let before = self.items.len();
        self.items.retain(|item| item.id != id);
        self.items.len() != before
    }

    pub fn counts(&self) -> (usize, usize) {
        let done = self
            .items
            .iter()
            .filter(|item| item.status == TodoStatus::Done)
            .count();
        (done, self.items.len())
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Render for the model, with the progress summary first.
    pub fn render(&self) -> String {
        if self.items.is_empty() {
            return "the task list is empty".to_string();
        }
        let (done, total) = self.counts();
        let mut out = format!("{done}/{total} done\n");
        for item in &self.items {
            let marker = match item.status {
                TodoStatus::Done => "[x]",
                TodoStatus::InProgress => "[~]",
                TodoStatus::Blocked => "[!]",
                TodoStatus::Pending => "[ ]",
            };
            out.push_str(&format!("{marker} {} — {}\n", item.id, item.title));
            if !item.detail.is_empty() {
                out.push_str(&format!("      {}\n", item.detail));
            }
        }
        out
    }
}

/// Every todo tool.
pub fn tools() -> Vec<Box<dyn Tool>> {
    vec![Box::new(TodoWrite), Box::new(TodoRead)]
}

/// `todo_write(todos[])` — replace or merge the list.
pub struct TodoWrite;

impl Tool for TodoWrite {
    fn name(&self) -> &str {
        "todo_write"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "todo_write".to_string(),
            description: "Maintain the task list for a multi-step job. Pass the full list to \
                          replace it, or `merge: true` to only update the ids you send. Update \
                          statuses as you finish steps; this is how progress is reported."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "todos": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string", "description": "Short kebab-case id"},
                                "title": {"type": "string", "description": "Gerund title, e.g. `Fixing the parser`"},
                                "detail": {"type": "string"},
                                "status": {"type": "string", "enum": ["pending", "in_progress", "done", "blocked"]}
                            },
                            "required": ["id", "title"]
                        }
                    },
                    "merge": {"type": "boolean", "default": false}
                },
                "required": ["todos"],
                "additionalProperties": false
            }),
        }
    }

    fn plan(&self, args: &Value) -> Result<ToolPlan> {
        let count = args
            .get("todos")
            .and_then(Value::as_array)
            .map(Vec::len)
            .unwrap_or(0);
        Ok(ToolPlan {
            summary: format!("todo_write: {count} item(s)"),
            mutating: false,
            path: None,
        })
    }

    fn run(&self, ctx: &ToolContext, args: &Value) -> Result<ToolResult> {
        let todos = args
            .get("todos")
            .and_then(Value::as_array)
            .ok_or_else(|| AgentError::agent("todo_write needs a `todos` array"))?;
        let merge = args.get("merge").and_then(Value::as_bool).unwrap_or(false);

        let mut parsed = Vec::with_capacity(todos.len());
        for (index, todo) in todos.iter().enumerate() {
            let id = arg_str(todo, "id")
                .map_err(|error| AgentError::agent(format!("todo {index}: {}", error.message())))?
                .trim()
                .to_string();
            if id.is_empty() {
                return Err(AgentError::agent(format!("todo {index}: id is empty")));
            }
            let title = arg_str(todo, "title")?.trim().to_string();
            let status = match arg_opt_str(todo, "status") {
                Some(status) => TodoStatus::parse(status).ok_or_else(|| {
                    AgentError::agent(format!(
                        "todo {id}: unknown status {status:?}; use pending, in_progress, done \
                         or blocked"
                    ))
                })?,
                None => TodoStatus::Pending,
            };
            parsed.push(TodoItem {
                id,
                title,
                detail: arg_opt_str(todo, "detail").unwrap_or_default().to_string(),
                status,
            });
        }

        let mut list = ctx.todos.lock().expect("todo list poisoned");
        if merge {
            for item in parsed {
                list.upsert(item);
            }
        } else {
            list.items = parsed;
        }
        let (done, total) = list.counts();
        let rendered = list.render();
        Ok(ToolResult::ok(format!("{rendered}\n({done}/{total} done)")))
    }
}

/// `todo_read()`
pub struct TodoRead;

impl Tool for TodoRead {
    fn name(&self) -> &str {
        "todo_read"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "todo_read".to_string(),
            description: "Show the current task list.".to_string(),
            parameters: json!({"type": "object", "properties": {}, "additionalProperties": false}),
        }
    }

    fn plan(&self, _args: &Value) -> Result<ToolPlan> {
        Ok(ToolPlan {
            summary: "todo_read".to_string(),
            mutating: false,
            path: None,
        })
    }

    fn run(&self, ctx: &ToolContext, _args: &Value) -> Result<ToolResult> {
        let list = ctx.todos.lock().expect("todo list poisoned");
        Ok(ToolResult::ok(list.render()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SandboxMode;

    #[test]
    fn statuses_parse_documented_spellings() {
        assert_eq!(
            TodoStatus::parse("in_progress"),
            Some(TodoStatus::InProgress)
        );
        assert_eq!(
            TodoStatus::parse("in-progress"),
            Some(TodoStatus::InProgress)
        );
        assert_eq!(TodoStatus::parse("done"), Some(TodoStatus::Done));
        assert_eq!(TodoStatus::parse("nonsense"), None);
    }

    #[test]
    fn write_replaces_and_merge_updates_in_place() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = ToolContext::new(dir.path(), SandboxMode::WorkspaceWrite);

        TodoWrite
            .run(
                &ctx,
                &json!({"todos": [
                    {"id": "a", "title": "Doing A", "status": "in_progress", "detail": "step 1"},
                    {"id": "b", "title": "Doing B"}
                ]}),
            )
            .unwrap();
        assert_eq!(ctx.todos.lock().unwrap().items.len(), 2);

        TodoWrite
            .run(
                &ctx,
                &json!({"merge": true, "todos": [{"id": "b", "title": "Doing B", "status": "done"}]}),
            )
            .unwrap();
        let list = ctx.todos.lock().unwrap().clone();
        assert_eq!(list.items.len(), 2);
        assert_eq!(list.items[1].status, TodoStatus::Done);
        assert_eq!(list.counts(), (1, 2));
        assert_eq!(list.items[0].title, "Doing A");
    }

    #[test]
    fn write_rejects_bad_input() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = ToolContext::new(dir.path(), SandboxMode::WorkspaceWrite);
        assert!(TodoWrite.run(&ctx, &json!({})).is_err());
        assert!(
            TodoWrite
                .run(
                    &ctx,
                    &json!({"todos": [{"id": "a", "title": "x", "status": "weird"}]})
                )
                .is_err()
        );
        assert!(
            TodoWrite
                .run(&ctx, &json!({"todos": [{"id": "", "title": "x"}]}))
                .is_err()
        );
    }

    #[test]
    fn read_renders_statuses_and_progress() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = ToolContext::new(dir.path(), SandboxMode::WorkspaceWrite);
        assert!(
            TodoRead
                .run(&ctx, &json!({}))
                .unwrap()
                .content
                .contains("empty")
        );
        TodoWrite
            .run(
                &ctx,
                &json!({"todos": [
                    {"id": "a", "title": "Alpha", "status": "done"},
                    {"id": "b", "title": "Beta", "status": "blocked"}
                ]}),
            )
            .unwrap();
        let rendered = TodoRead.run(&ctx, &json!({})).unwrap().content;
        assert!(rendered.contains("1/2 done"));
        assert!(rendered.contains("[x] a — Alpha"));
        assert!(rendered.contains("[!] b — Beta"));
    }

    #[test]
    fn remove_and_reset_behave() {
        let mut list = TodoList::default();
        list.upsert(TodoItem {
            id: "a".into(),
            title: "A".into(),
            detail: String::new(),
            status: TodoStatus::Pending,
        });
        assert!(list.remove("a"));
        assert!(!list.remove("a"));
        assert!(list.is_empty());
    }
}
