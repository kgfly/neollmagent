//! Language registry: file-extension detection, tree-sitter grammar and tags
//! query lookup.
//!
//! Grammars are feature-gated. `lang-core` (the default) is the set required by
//! the NeoLLMAgent spec; `lang-all` adds the long tail. The tags queries in
//! `assets/tree-sitter-queries/` follow the GitHub `tags.scm`
//! conventions (`@name.definition.*` and `@name.reference.*`).

use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;
use tree_sitter::Language;

/// A supported source language.
#[derive(Debug)]
pub struct LanguageDef {
    /// Stable identifier used as `files.lang` in the index.
    pub id: &'static str,
    /// Human-readable name.
    pub name: &'static str,
    /// Lower-case file extensions, without the leading dot.
    pub extensions: &'static [&'static str],
    /// Grammar constructor.
    pub grammar: fn() -> Language,
    /// Tags query text (`name.definition.*` / `name.reference.*` captures).
    pub tags_query: &'static str,
}

macro_rules! def_language {
    ($languages:ident, $feature:literal, $id:literal, $name:literal, [$($ext:literal),* $(,)?], $grammar:path, $query:literal) => {
        #[cfg(feature = $feature)]
        {
            static DEF: LanguageDef = LanguageDef {
                id: $id,
                name: $name,
                extensions: &[$($ext),*],
                grammar: || $grammar.into(),
                tags_query: include_str!(concat!(
                    "../../../assets/tree-sitter-queries/",
                    $query
                )),
            };
            $languages.push(&DEF);
        }
    };
}

fn build_languages() -> Vec<&'static LanguageDef> {
    let mut languages: Vec<&'static LanguageDef> = Vec::new();

    // --- lang-core -------------------------------------------------------
    def_language!(
        languages,
        "lang-bash",
        "bash",
        "Bash",
        ["sh", "bash", "zsh", "ksh"],
        tree_sitter_bash::LANGUAGE,
        "bash-tags.scm"
    );
    def_language!(
        languages,
        "lang-c",
        "c",
        "C",
        ["c", "h"],
        tree_sitter_c::LANGUAGE,
        "c-tags.scm"
    );
    def_language!(
        languages,
        "lang-cpp",
        "cpp",
        "C++",
        ["cpp", "cc", "cxx", "hpp", "hh", "hxx", "c++"],
        tree_sitter_cpp::LANGUAGE,
        "cpp-tags.scm"
    );
    def_language!(
        languages,
        "lang-csharp",
        "c_sharp",
        "C#",
        ["cs"],
        tree_sitter_c_sharp::LANGUAGE,
        "c_sharp-tags.scm"
    );
    def_language!(
        languages,
        "lang-css",
        "css",
        "CSS",
        ["css"],
        tree_sitter_css::LANGUAGE,
        "css-tags.scm"
    );
    def_language!(
        languages,
        "lang-go",
        "go",
        "Go",
        ["go"],
        tree_sitter_go::LANGUAGE,
        "go-tags.scm"
    );
    def_language!(
        languages,
        "lang-html",
        "html",
        "HTML",
        ["html", "htm"],
        tree_sitter_html::LANGUAGE,
        "html-tags.scm"
    );
    def_language!(
        languages,
        "lang-java",
        "java",
        "Java",
        ["java"],
        tree_sitter_java::LANGUAGE,
        "java-tags.scm"
    );
    def_language!(
        languages,
        "lang-javascript",
        "javascript",
        "JavaScript",
        ["js", "mjs", "cjs", "jsx"],
        tree_sitter_javascript::LANGUAGE,
        "javascript-tags.scm"
    );
    def_language!(
        languages,
        "lang-json",
        "json",
        "JSON",
        ["json"],
        tree_sitter_json::LANGUAGE,
        "json-tags.scm"
    );
    def_language!(
        languages,
        "lang-kotlin",
        "kotlin",
        "Kotlin",
        ["kt", "kts"],
        tree_sitter_kotlin_ng::LANGUAGE,
        "kotlin-tags.scm"
    );
    def_language!(
        languages,
        "lang-markdown",
        "markdown",
        "Markdown",
        ["md", "markdown"],
        tree_sitter_md::LANGUAGE,
        "markdown-tags.scm"
    );
    def_language!(
        languages,
        "lang-php",
        "php",
        "PHP",
        ["php", "phtml"],
        tree_sitter_php::LANGUAGE_PHP,
        "php-tags.scm"
    );
    def_language!(
        languages,
        "lang-python",
        "python",
        "Python",
        ["py", "pyi", "pyw"],
        tree_sitter_python::LANGUAGE,
        "python-tags.scm"
    );
    def_language!(
        languages,
        "lang-ruby",
        "ruby",
        "Ruby",
        ["rb", "rake", "gemspec"],
        tree_sitter_ruby::LANGUAGE,
        "ruby-tags.scm"
    );
    def_language!(
        languages,
        "lang-rust",
        "rust",
        "Rust",
        ["rs"],
        tree_sitter_rust::LANGUAGE,
        "rust-tags.scm"
    );
    def_language!(
        languages,
        "lang-swift",
        "swift",
        "Swift",
        ["swift"],
        tree_sitter_swift::LANGUAGE,
        "swift-tags.scm"
    );
    def_language!(
        languages,
        "lang-toml",
        "toml",
        "TOML",
        ["toml"],
        tree_sitter_toml_ng::LANGUAGE,
        "toml-tags.scm"
    );
    def_language!(
        languages,
        "lang-typescript",
        "typescript",
        "TypeScript",
        ["ts", "mts", "cts"],
        tree_sitter_typescript::LANGUAGE_TYPESCRIPT,
        "typescript-tags.scm"
    );
    def_language!(
        languages,
        "lang-typescript",
        "tsx",
        "TSX",
        ["tsx"],
        tree_sitter_typescript::LANGUAGE_TSX,
        "typescript-tags.scm"
    );
    def_language!(
        languages,
        "lang-yaml",
        "yaml",
        "YAML",
        ["yaml", "yml"],
        tree_sitter_yaml::LANGUAGE,
        "yaml-tags.scm"
    );

    // --- lang-all --------------------------------------------------------
    def_language!(
        languages,
        "lang-dart",
        "dart",
        "Dart",
        ["dart"],
        tree_sitter_dart::LANGUAGE,
        "dart-tags.scm"
    );
    def_language!(
        languages,
        "lang-elisp",
        "elisp",
        "Emacs Lisp",
        ["el"],
        tree_sitter_elisp::LANGUAGE,
        "elisp-tags.scm"
    );
    def_language!(
        languages,
        "lang-elixir",
        "elixir",
        "Elixir",
        ["ex", "exs"],
        tree_sitter_elixir::LANGUAGE,
        "elixir-tags.scm"
    );
    def_language!(
        languages,
        "lang-elm",
        "elm",
        "Elm",
        ["elm"],
        tree_sitter_elm::LANGUAGE,
        "elm-tags.scm"
    );
    def_language!(
        languages,
        "lang-fortran",
        "fortran",
        "Fortran",
        ["f", "for", "f90", "f95", "f03", "f08"],
        tree_sitter_fortran::LANGUAGE,
        "fortran-tags.scm"
    );
    def_language!(
        languages,
        "lang-haskell",
        "haskell",
        "Haskell",
        ["hs", "lhs"],
        tree_sitter_haskell::LANGUAGE,
        "haskell-tags.scm"
    );
    def_language!(
        languages,
        "lang-hcl",
        "hcl",
        "HCL",
        ["hcl", "tf", "tfvars"],
        tree_sitter_hcl::LANGUAGE,
        "hcl-tags.scm"
    );
    def_language!(
        languages,
        "lang-julia",
        "julia",
        "Julia",
        ["jl"],
        tree_sitter_julia::LANGUAGE,
        "julia-tags.scm"
    );
    def_language!(
        languages,
        "lang-lua",
        "lua",
        "Lua",
        ["lua"],
        tree_sitter_lua::LANGUAGE,
        "lua-tags.scm"
    );
    def_language!(
        languages,
        "lang-matlab",
        "matlab",
        "MATLAB",
        ["m"],
        tree_sitter_matlab::LANGUAGE,
        "matlab-tags.scm"
    );
    def_language!(
        languages,
        "lang-ocaml",
        "ocaml",
        "OCaml",
        ["ml"],
        tree_sitter_ocaml::LANGUAGE_OCAML,
        "ocaml-tags.scm"
    );
    def_language!(
        languages,
        "lang-ocaml",
        "ocaml_interface",
        "OCaml interface",
        ["mli"],
        tree_sitter_ocaml::LANGUAGE_OCAML_INTERFACE,
        "ocaml_interface-tags.scm"
    );
    def_language!(
        languages,
        "lang-ql",
        "ql",
        "CodeQL",
        ["ql"],
        tree_sitter_ql::LANGUAGE,
        "ql-tags.scm"
    );
    def_language!(
        languages,
        "lang-scala",
        "scala",
        "Scala",
        ["scala", "sc"],
        tree_sitter_scala::LANGUAGE,
        "scala-tags.scm"
    );
    def_language!(
        languages,
        "lang-zig",
        "zig",
        "Zig",
        ["zig"],
        tree_sitter_zig::LANGUAGE,
        "zig-tags.scm"
    );

    languages.sort_by_key(|language| language.id);
    languages
}

/// All languages compiled into this build.
pub fn all() -> &'static [&'static LanguageDef] {
    static LANGUAGES: OnceLock<Vec<&'static LanguageDef>> = OnceLock::new();
    LANGUAGES.get_or_init(build_languages)
}

/// Look up a language by its stable identifier.
pub fn by_id(id: &str) -> Option<&'static LanguageDef> {
    all().iter().copied().find(|language| language.id == id)
}

/// Detect the language of `path` from its extension.
pub fn for_path(path: &Path) -> Option<&'static LanguageDef> {
    static BY_EXTENSION: OnceLock<HashMap<&'static str, &'static LanguageDef>> = OnceLock::new();
    let by_extension = BY_EXTENSION.get_or_init(|| {
        let mut map = HashMap::new();
        for language in all() {
            for extension in language.extensions {
                // First registration wins, so core languages take precedence if
                // two grammars ever claim the same extension.
                map.entry(*extension).or_insert(*language);
            }
        }
        map
    });

    let file_name = path.file_name()?.to_str()?.to_ascii_lowercase();
    let extension = file_name.rsplit_once('.')?.1;
    by_extension.get(extension).copied()
}

/// Stable hash of the enabled grammar/query set. Stored in `meta` so that
/// enabling a language or upgrading this crate forces a re-index.
pub fn grammar_set_hash() -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    let mut ids: Vec<&str> = all().iter().map(|language| language.id).collect();
    ids.sort_unstable();
    for id in ids {
        for byte in id.bytes().chain(b"\0".iter().copied()) {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    format!("{hash:016x}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_core_languages() {
        assert_eq!(
            for_path(Path::new("src/main.rs")).map(|l| l.id),
            Some("rust")
        );
        assert_eq!(for_path(Path::new("app.py")).map(|l| l.id), Some("python"));
        assert_eq!(
            for_path(Path::new("web/App.tsx")).map(|l| l.id),
            Some("tsx")
        );
        assert_eq!(
            for_path(Path::new("README.md")).map(|l| l.id),
            Some("markdown")
        );
        assert!(for_path(Path::new("no-extension")).is_none());
        assert!(for_path(Path::new("image.png")).is_none());
    }

    #[test]
    fn grammar_hash_is_stable() {
        assert_eq!(grammar_set_hash(), grammar_set_hash());
        assert_eq!(grammar_set_hash().len(), 16);
    }

    #[test]
    fn every_language_has_a_query_and_extensions() {
        for language in all() {
            assert!(!language.tags_query.trim().is_empty(), "{}", language.id);
            assert!(!language.extensions.is_empty(), "{}", language.id);
        }
    }
}
