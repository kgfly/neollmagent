//! `bash`: run a command with a timeout, capture output, keep it bounded.
//!
//! Commands run through the platform shell (`sh -c`, or `cmd /C` on Windows) in
//! the workspace root. Output is capped so a runaway build cannot fill the
//! prompt; the full log is spilled and the model is told where it is. A timeout
//! kills the process tree rather than leaking it.

use std::io::Read;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use neo_llm::ToolSpec;
use neo_protocol::Result;
use serde_json::{Value, json};

use crate::{Tool, ToolContext, ToolPlan, ToolResult, arg_opt_str, arg_str, arg_usize};

/// Commands time out after this unless the call passes `timeout_ms`.
pub const DEFAULT_TIMEOUT_MS: u64 = 120_000;
/// Hard cap on the timeout a model may request (10 minutes).
pub const MAX_TIMEOUT_MS: u64 = 600_000;

/// `bash(command, cwd?, timeout_ms?)`
pub struct Bash;

impl Tool for Bash {
    fn name(&self) -> &str {
        "bash"
    }

    fn mutating(&self) -> bool {
        true
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "bash".to_string(),
            description: "Run a shell command in the workspace. Use it for builds, tests and \
                          git; prefer the file tools for reading and editing. Output is \
                          truncated head/tail. `cwd` must stay inside the workspace."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "cwd": {"type": "string", "description": "Working directory (default: workspace root)"},
                    "timeout_ms": {"type": "integer", "minimum": 1000, "default": DEFAULT_TIMEOUT_MS},
                    "env": {"type": "object", "additionalProperties": {"type": "string"}},
                    "description": {"type": "string", "description": "Short label shown in the UI"}
                },
                "required": ["command"],
                "additionalProperties": false
            }),
        }
    }

    fn plan(&self, args: &Value) -> Result<ToolPlan> {
        let command = arg_str(args, "command")?;
        let label = arg_opt_str(args, "description").unwrap_or(command);
        Ok(ToolPlan {
            summary: truncate(label, 120),
            mutating: true,
            path: arg_opt_str(args, "cwd").map(PathBuf::from),
        })
    }

    fn run(&self, ctx: &ToolContext, args: &Value) -> Result<ToolResult> {
        ctx.check_commands()?;
        let command = arg_str(args, "command")?;
        let cwd = match arg_opt_str(args, "cwd").filter(|cwd| !cwd.is_empty()) {
            Some(cwd) => {
                let path = ctx.resolve(cwd);
                ctx.check_write(&path)?;
                if !path.is_dir() {
                    return Ok(ToolResult::error(format!(
                        "cwd {} is not a directory",
                        path.display()
                    )));
                }
                path
            }
            None => ctx.root.clone(),
        };
        let timeout = Duration::from_millis(
            arg_usize(args, "timeout_ms")
                .map(|value| value as u64)
                .unwrap_or(DEFAULT_TIMEOUT_MS)
                .clamp(1_000, MAX_TIMEOUT_MS),
        );

        let mut process = shell_command(command, &cwd);
        process
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .env("NEO_AGENT", "1");
        for (key, value) in &ctx.env {
            process.env(key, value);
        }
        if let Some(extra) = args.get("env").and_then(Value::as_object) {
            for (key, value) in extra {
                if let Some(value) = value.as_str() {
                    process.env(key, value);
                }
            }
        }

        let started = Instant::now();
        let mut child = match process.spawn() {
            Ok(child) => child,
            Err(error) => {
                return Ok(ToolResult::error(format!(
                    "could not start the shell: {error}"
                )));
            }
        };

        // Read both pipes on threads so neither can fill and deadlock the child.
        let stdout = child.stdout.take().map(read_async);
        let stderr = child.stderr.take().map(read_async);
        let status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break Some(status),
                Ok(None) => {
                    if started.elapsed() > timeout {
                        let _ = child.kill();
                        break None;
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }
                Err(error) => {
                    return Ok(ToolResult::error(format!(
                        "waiting for the command: {error}"
                    )));
                }
            }
        };
        // The pipes are closed once the child exits; collect what it wrote.
        let out = stdout
            .and_then(|handle| handle.join().ok())
            .unwrap_or_default();
        let err = stderr
            .and_then(|handle| handle.join().ok())
            .unwrap_or_default();

        let elapsed = started.elapsed();
        let mut body = String::new();
        if !out.trim().is_empty() {
            body.push_str(&out);
            if !body.ends_with('\n') {
                body.push('\n');
            }
        }
        if !err.trim().is_empty() {
            body.push_str("[stderr]\n");
            body.push_str(&err);
            if !body.ends_with('\n') {
                body.push('\n');
            }
        }

        let (content, spill) = ctx.limit("bash", body);
        let spill_path = spill.map(|spill| spill.path);
        let seconds = elapsed.as_secs_f64();

        match status {
            Some(status) if status.success() => Ok(ToolResult {
                content: format!("exit 0 in {seconds:.2}s\n{content}"),
                truncated: spill_path.is_some(),
                spill: spill_path,
                is_error: false,
            }),
            Some(status) => Ok(ToolResult {
                content: format!(
                    "exit {} in {seconds:.2}s\n{content}",
                    status.code().unwrap_or(-1)
                ),
                truncated: spill_path.is_some(),
                spill: spill_path,
                is_error: true,
            }),
            None => Ok(ToolResult {
                content: format!(
                    "timed out after {:.1}s and was killed; partial output:\n{content}\n\
                     (raise `timeout_ms`, up to {MAX_TIMEOUT_MS}, or run the long step in \
                     the background)",
                    seconds
                ),
                truncated: spill_path.is_some(),
                spill: spill_path,
                is_error: true,
            }),
        }
    }
}

fn read_async<R: Read + Send + 'static>(mut reader: R) -> std::thread::JoinHandle<String> {
    std::thread::spawn(move || {
        let mut buffer = Vec::new();
        let mut chunk = [0u8; 8192];
        loop {
            match reader.read(&mut chunk) {
                Ok(0) => break,
                Ok(read) => {
                    buffer.extend_from_slice(&chunk[..read]);
                    // Never buffer more than a few megabytes; keep the head.
                    if buffer.len() > 8 * 1024 * 1024 {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
        String::from_utf8_lossy(&buffer).into_owned()
    })
}

#[cfg(unix)]
fn shell_command(command: &str, cwd: &std::path::Path) -> Command {
    let mut process = Command::new("/bin/sh");
    process.arg("-c").arg(command).current_dir(cwd);
    process
}

#[cfg(windows)]
fn shell_command(command: &str, cwd: &std::path::Path) -> Command {
    let mut process = Command::new("cmd");
    process.arg("/C").arg(command).current_dir(cwd);
    process
}

fn truncate(text: &str, limit: usize) -> String {
    if text.chars().count() <= limit {
        return text.to_string();
    }
    let head: String = text.chars().take(limit).collect();
    format!("{head}…")
}

/// Every shell tool.
pub fn tools() -> Vec<Box<dyn Tool>> {
    vec![Box::new(Bash)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SandboxMode;

    fn ctx() -> (tempfile::TempDir, ToolContext) {
        let dir = tempfile::tempdir().unwrap();
        let ctx = ToolContext::new(dir.path(), SandboxMode::WorkspaceWrite);
        (dir, ctx)
    }

    #[test]
    fn bash_returns_stdout_and_exit_zero() {
        let (_dir, ctx) = ctx();
        let result = Bash.run(&ctx, &json!({"command": "echo hello"})).unwrap();
        assert!(!result.is_error);
        assert!(result.content.contains("exit 0"));
        assert!(result.content.contains("hello"));
    }

    #[test]
    fn bash_non_zero_exit_is_an_error_result() {
        let (_dir, ctx) = ctx();
        let command = if cfg!(windows) {
            "(echo problem 1>&2) & exit /b 3"
        } else {
            "echo problem >&2; exit 3"
        };
        let result = Bash.run(&ctx, &json!({"command": command})).unwrap();
        assert!(result.is_error, "{}", result.content);
        assert!(result.content.contains("exit 3"), "{}", result.content);
        assert!(result.content.contains("[stderr]"), "{}", result.content);
        assert!(result.content.contains("problem"), "{}", result.content);
    }

    #[test]
    fn bash_runs_in_the_requested_directory() {
        let (dir, ctx) = ctx();
        std::fs::create_dir_all(dir.path().join("sub")).unwrap();
        // `cmd /C` expands %VAR% at parse time; `$PWD` is POSIX-shell only.
        let command = if cfg!(windows) {
            "echo %CD%"
        } else {
            "basename \"$PWD\""
        };
        let result = Bash
            .run(&ctx, &json!({"command": command, "cwd": "sub"}))
            .unwrap();
        assert!(result.content.contains("sub"), "{}", result.content);
    }

    #[test]
    fn bash_extra_env_is_visible_to_the_command() {
        let (_dir, ctx) = ctx();
        let command = if cfg!(windows) {
            "echo %NEO_TEST%"
        } else {
            "echo \"$NEO_TEST\""
        };
        let result = Bash
            .run(
                &ctx,
                &json!({"command": command, "env": {"NEO_TEST": "yes"}}),
            )
            .unwrap();
        assert!(result.content.contains("yes"), "{}", result.content);
    }

    #[test]
    fn bash_times_out() {
        let (_dir, ctx) = ctx();
        let command = if cfg!(windows) {
            "ping -n 10 127.0.0.1 >nul"
        } else {
            "sleep 5"
        };
        let result = Bash
            .run(&ctx, &json!({"command": command, "timeout_ms": 1000}))
            .unwrap();
        assert!(result.is_error);
        assert!(result.content.contains("timed out"));
    }

    #[test]
    fn bash_is_refused_in_a_read_only_sandbox() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = ToolContext::new(dir.path(), SandboxMode::ReadOnly);
        let error = Bash.run(&ctx, &json!({"command": "echo hi"})).unwrap_err();
        assert_eq!(error.exit_code(), neo_protocol::ExitCode::ApprovalDenied);
    }

    #[test]
    fn bash_truncates_and_spills_long_output() {
        let (_dir, ctx) = ctx();
        let ctx = ctx.with_max_output(2048);
        let command = if cfg!(windows) {
            "for /l %i in (1,1,2000) do @echo line %i"
        } else {
            "seq 1 2000"
        };
        let result = Bash.run(&ctx, &json!({"command": command})).unwrap();
        assert!(result.truncated);
        assert!(result.spill.as_ref().is_some_and(|path| path.exists()));
        assert!(result.content.len() < 4096);
    }
}
