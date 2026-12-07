//! Value expansion inside config files (CFG-04).
//!
//! Supported forms:
//!
//! | Form | Meaning |
//! |---|---|
//! | `$VAR` / `${VAR}` | environment value |
//! | `${VAR:-default}` | default when unset **or** empty |
//! | `${VAR-default}` | default when unset |
//! | `$(command)` | stdout of a shell command (trusted layers only) |
//! | `{file:path}` | contents of a file, whitespace-trimmed |
//! | `$$` | a literal `$` |
//!
//! Unresolvable references are left in place and reported as warnings so a typo
//! never silently blanks out a setting. Command substitution is refused in
//! layers the user has not trusted, which keeps a checked-in
//! `.neollmagent/config.toml` from executing code on checkout.

use std::path::{Path, PathBuf};
use std::process::Command;

use crate::layers::Env;

/// Maximum nesting depth for defaults, commands and file references.
const MAX_DEPTH: usize = 8;

/// Expands references in one config layer.
#[derive(Clone, Debug)]
pub struct Expander<'a> {
    env: &'a Env,
    /// Layers the user trusts may use `$(command)`.
    trusted: bool,
    /// Directory used to resolve `{file:relative/path}` references.
    base_dir: PathBuf,
}

impl<'a> Expander<'a> {
    pub fn new(env: &'a Env, trusted: bool, base_dir: impl AsRef<Path>) -> Self {
        Self {
            env,
            trusted,
            base_dir: base_dir.as_ref().to_path_buf(),
        }
    }

    /// Expand every string in `value`, returning warnings.
    pub fn expand_tree(&self, value: &mut toml::Value) -> Vec<String> {
        let mut warnings = Vec::new();
        self.walk(value, &mut warnings);
        warnings
    }

    fn walk(&self, value: &mut toml::Value, warnings: &mut Vec<String>) {
        match value {
            toml::Value::String(text) => {
                if needs_expansion(text) {
                    let (expanded, mut inner) = self.expand(text, 0);
                    warnings.append(&mut inner);
                    *text = expanded;
                }
            }
            toml::Value::Array(items) => {
                for item in items {
                    self.walk(item, warnings);
                }
            }
            toml::Value::Table(table) => {
                for (_, item) in table.iter_mut() {
                    self.walk(item, warnings);
                }
            }
            _ => {}
        }
    }

    /// Expand a single string.
    pub fn expand(&self, text: &str, depth: usize) -> (String, Vec<String>) {
        let mut out = String::with_capacity(text.len());
        let mut warnings = Vec::new();
        if depth > MAX_DEPTH {
            warnings.push(format!("expansion of {text:?} nested too deeply"));
            return (text.to_string(), warnings);
        }

        let bytes = text.as_bytes();
        let mut index = 0;
        while index < bytes.len() {
            match bytes[index] {
                b'$' => {
                    if let Some(next) = bytes.get(index + 1) {
                        match next {
                            b'$' => {
                                out.push('$');
                                index += 2;
                                continue;
                            }
                            b'{' => {
                                if let Some(end) = find_close(bytes, index + 1, b'{', b'}') {
                                    let inner = &text[index + 2..end];
                                    let (value, mut inner_warnings) =
                                        self.expand_braced(inner, depth);
                                    out.push_str(&value);
                                    warnings.append(&mut inner_warnings);
                                    index = end + 1;
                                    continue;
                                }
                            }
                            b'(' => {
                                if let Some(end) = find_close(bytes, index + 1, b'(', b')') {
                                    let command = &text[index + 2..end];
                                    let (value, mut inner_warnings) =
                                        self.expand_command(command);
                                    out.push_str(&value);
                                    warnings.append(&mut inner_warnings);
                                    index = end + 1;
                                    continue;
                                }
                            }
                            _ => {}
                        }

                        if let Some(len) = ident_len(&text[index + 1..]) {
                            let name = &text[index + 1..index + 1 + len];
                            match self.env.get(name) {
                                Some(value) => out.push_str(value),
                                None => {
                                    warnings.push(format!(
                                        "${name} is not set; leaving the reference in place"
                                    ));
                                    out.push_str(&text[index..index + 1 + len]);
                                }
                            }
                            index += 1 + len;
                            continue;
                        }
                    }
                    out.push('$');
                    index += 1;
                }
                b'{' => {
                    if let Some(end) = find_close(bytes, index, b'{', b'}') {
                        let inner = &text[index + 1..end];
                        if let Some(rest) = inner.strip_prefix("file:") {
                            let (value, mut inner_warnings) =
                                self.expand_file(rest.trim(), depth);
                            out.push_str(&value);
                            warnings.append(&mut inner_warnings);
                            index = end + 1;
                            continue;
                        }
                    }
                    out.push('{');
                    index += 1;
                }
                _ => {
                    let ch = text[index..].chars().next().expect("in bounds");
                    out.push(ch);
                    index += ch.len_utf8();
                }
            }
        }

        (out, warnings)
    }

    fn expand_braced(&self, spec: &str, depth: usize) -> (String, Vec<String>) {
        let (name, default) = match spec.split_once(":-") {
            Some((name, default)) => (name, Some((default, true))),
            None => match spec.split_once('-') {
                Some((name, default)) => (name, Some((default, false))),
                None => (spec, None),
            },
        };

        let current = self.env.get(name.trim());
        let use_default = match (current, default.as_ref().map(|(_, colon)| *colon)) {
            (Some(value), Some((_, true))) => value.is_empty(),
            (Some(_), _) => false,
            (None, _) => true,
        };

        match (current, default) {
            (_, Some((default, _))) if use_default => self.expand(default, depth + 1),
            (Some(value), _) => (value.to_string(), Vec::new()),
            (None, None) => (
                format!("${{{spec}}}"),
                vec![format!(
                    "${} is not set; leaving the reference in place",
                    name.trim()
                )],
            ),
        }
    }

    fn expand_command(&self, command: &str) -> (String, Vec<String>) {
        if !self.trusted {
            return (
                format!("$({command})"),
                vec![format!(
                    "$({command}) is only expanded in trusted config; leaving it in place"
                )],
            );
        }
        match run_shell(command) {
            Ok(output) => (output, Vec::new()),
            Err(message) => (format!("$({command})"), vec![message]),
        }
    }

    fn expand_file(&self, spec: &str, depth: usize) -> (String, Vec<String>) {
        let path = self.resolve(spec);
        match std::fs::read_to_string(&path) {
            Ok(contents) => {
                let trimmed = contents.trim().to_string();
                if needs_expansion(&trimmed) {
                    self.expand(&trimmed, depth + 1)
                } else {
                    (trimmed, Vec::new())
                }
            }
            Err(error) => (
                format!("{{file:{spec}}}"),
                vec![format!("cannot read {}: {error}", path.display())],
            ),
        }
    }

    fn resolve(&self, spec: &str) -> PathBuf {
        if let Some(rest) = spec.strip_prefix("~/")
            && let Some(home) = self.env.get("HOME").or_else(|| self.env.get("USERPROFILE"))
        {
            return PathBuf::from(home).join(rest);
        }
        let path = Path::new(spec);
        if path.is_absolute() {
            path.to_path_buf()
        } else {
            self.base_dir.join(path)
        }
    }
}

/// True when `text` contains something the expander understands.
pub fn needs_expansion(text: &str) -> bool {
    text.contains('$') || text.contains("{file:")
}

fn ident_len(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    if bytes.is_empty() || !(bytes[0].is_ascii_alphabetic() || bytes[0] == b'_') {
        return None;
    }
    let len = bytes
        .iter()
        .position(|byte| !(byte.is_ascii_alphanumeric() || *byte == b'_'))
        .unwrap_or(bytes.len());
    Some(len)
}

fn find_close(bytes: &[u8], open_index: usize, open: u8, close: u8) -> Option<usize> {
    debug_assert_eq!(bytes.get(open_index).copied(), Some(open));
    let mut depth = 0usize;
    for (offset, byte) in bytes.iter().enumerate().skip(open_index) {
        if *byte == open {
            depth += 1;
        } else if *byte == close {
            depth -= 1;
            if depth == 0 {
                return Some(offset);
            }
        }
    }
    None
}

fn run_shell(command: &str) -> Result<String, String> {
    #[cfg(windows)]
    let mut process = {
        let mut process = Command::new("cmd");
        process.args(["/C", command]);
        process
    };
    #[cfg(not(windows))]
    let mut process = {
        let mut process = Command::new("sh");
        process.args(["-c", command]);
        process
    };

    let output = process
        .output()
        .map_err(|error| format!("$({command}) failed to start: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "$({command}) exited with {}",
            output.status.code().unwrap_or(-1)
        ));
    }
    let mut text = String::from_utf8_lossy(&output.stdout).to_string();
    while text.ends_with('\n') || text.ends_with('\r') {
        text.pop();
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env() -> Env {
        Env::from_pairs([
            ("HOME", "/home/dev"),
            ("API_KEY", "sk-123"),
            ("EMPTY", ""),
        ])
    }

    fn expand(text: &str, trusted: bool) -> (String, Vec<String>) {
        let env = env();
        let dir = std::env::temp_dir();
        Expander::new(&env, trusted, dir).expand(text, 0)
    }

    #[test]
    fn expands_environment_references() {
        assert_eq!(expand("$API_KEY", false).0, "sk-123");
        assert_eq!(expand("${API_KEY}", false).0, "sk-123");
        assert_eq!(expand("key=$API_KEY/x", false).0, "key=sk-123/x");
        assert_eq!(expand("cost is $$5", false).0, "cost is $5");
    }

    #[test]
    fn applies_defaults_and_reports_missing_variables() {
        assert_eq!(expand("${MISSING:-fallback}", false).0, "fallback");
        // `:-` also covers a variable that is set but empty.
        assert_eq!(expand("${EMPTY:-fallback}", false).0, "fallback");
        // `-` only covers unset.
        assert_eq!(expand("${EMPTY-fallback}", false).0, "");
        assert_eq!(expand("${MISSING-fallback}", false).0, "fallback");

        let (text, warnings) = expand("$MISSING", false);
        assert_eq!(text, "$MISSING");
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("MISSING"));
    }

    #[test]
    fn nested_defaults_are_expanded() {
        assert_eq!(
            expand("${MISSING:-${API_KEY}-suffix}", false).0,
            "sk-123-suffix"
        );
    }

    #[test]
    fn command_substitution_requires_a_trusted_layer() {
        let (text, warnings) = expand("$(echo hi)", false);
        assert_eq!(text, "$(echo hi)");
        assert_eq!(warnings.len(), 1);

        let (text, warnings) = expand("$(echo hi)", true);
        assert_eq!(text, "hi");
        assert!(warnings.is_empty());

        let (text, warnings) = expand("$(exit 3)", true);
        assert_eq!(text, "$(exit 3)");
        assert!(!warnings.is_empty());
    }

    #[test]
    fn file_references_are_trimmed() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("key.txt"), "  secret\n").unwrap();
        let env = env();
        let (text, warnings) = Expander::new(&env, false, dir.path()).expand("{file:key.txt}", 0);
        assert_eq!(text, "secret");
        assert!(warnings.is_empty());

        let (text, warnings) =
            Expander::new(&env, false, dir.path()).expand("{file:missing.txt}", 0);
        assert_eq!(text, "{file:missing.txt}");
        assert_eq!(warnings.len(), 1);
    }

    #[test]
    fn expands_inside_tables_and_arrays() {
        let mut value = toml::Value::Table(toml::map::Map::from_iter([(
            "list".to_string(),
            toml::Value::Array(vec![toml::Value::String("$API_KEY".into())]),
        )]));
        let env = env();
        let warnings = Expander::new(&env, false, ".").expand_tree(&mut value);
        assert!(warnings.is_empty());
        let toml::Value::Table(table) = value else {
            panic!("table");
        };
        let toml::Value::Array(items) = table.get("list").unwrap() else {
            panic!("array");
        };
        assert_eq!(items[0].as_str(), Some("sk-123"));
    }

    #[test]
    fn plain_text_is_untouched() {
        assert_eq!(expand("plain value", false).0, "plain value");
        assert!(!needs_expansion("plain value"));
        assert!(needs_expansion("{file:x}"));
    }
}
