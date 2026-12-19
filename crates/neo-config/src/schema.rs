//! Published JSON Schema for the config file (CFG-01).
//!
//! Editors use the schema to complete and validate `config.toml` and
//! `config.json`. The same document is checked in at
//! [`JSON_SCHEMA_FILE`](JSON_SCHEMA_FILE) and refreshed with
//! `neo config schema --check`.

use crate::Config;

/// Repository path of the checked-in schema.
pub const JSON_SCHEMA_FILE: &str = "schemas/config.schema.json";

/// The schema as JSON.
pub fn json_schema() -> serde_json::Value {
    let generator = schemars::generate::SchemaSettings::draft07().into_generator();
    let root = generator.into_root_schema_for::<Config>();
    serde_json::to_value(root).unwrap_or(serde_json::Value::Null)
}

/// The schema, pretty-printed with a trailing newline.
pub fn schema_string() -> String {
    let mut text = serde_json::to_string_pretty(&json_schema())
        .unwrap_or_else(|error| format!("{{\"error\":\"{error}\"}}"));
    text.push('\n');
    text
}

/// Hint lines that make editors associate the schema with our files.
pub fn schema_reference_snippet() -> String {
    format!(
        "# yaml-language-server: $schema=https://raw.githubusercontent.com/kgfly/neollmagent/main/{JSON_SCHEMA_FILE}\n"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_describes_every_top_level_table() {
        let schema = json_schema();
        let properties = schema
            .get("properties")
            .and_then(|value| value.as_object())
            .expect("object properties");
        for key in ["repo_map", "semantic", "embeddings", "index", "env"] {
            assert!(properties.contains_key(key), "missing {key}");
        }
    }

    #[test]
    fn checked_in_schema_matches_the_code() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(JSON_SCHEMA_FILE);
        let checked_in = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()))
            .replace("\r\n", "\n");
        assert_eq!(
            checked_in,
            schema_string(),
            "{} is stale; run `neo config schema > {}`",
            JSON_SCHEMA_FILE,
            JSON_SCHEMA_FILE
        );
    }
}
