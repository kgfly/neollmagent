//! Tree-context rendering.
//!
//! Given a file and a set of lines of interest (definition signature lines),
//! produce a compact excerpt: the interesting lines, the header lines of the
//! scopes that contain them, `⋮...` for elided regions, and `│` as the gutter.
//! This is what keeps the repository map small and readable.

use std::collections::BTreeSet;

use tree_sitter::{Node, Parser};

use crate::languages::LanguageDef;

/// Knobs mirroring `grep_ast.TreeContext.__init__`.
#[derive(Clone, Debug)]
pub struct TreeContextOptions {
    pub parent_context: bool,
    pub child_context: bool,
    pub last_line: bool,
    pub margin: usize,
    pub mark_lois: bool,
    pub header_max: usize,
    pub show_top_of_file_parent_scope: bool,
    pub loi_pad: usize,
    pub line_number: bool,
}

impl Default for TreeContextOptions {
    fn default() -> Self {
        Self {
            parent_context: true,
            child_context: true,
            last_line: true,
            margin: 3,
            mark_lois: true,
            header_max: 10,
            show_top_of_file_parent_scope: true,
            loi_pad: 1,
            line_number: false,
        }
    }
}

impl TreeContextOptions {
    /// The configuration used when rendering the repository map.
    pub fn for_repo_map() -> Self {
        Self {
            parent_context: true,
            child_context: false,
            last_line: false,
            margin: 0,
            mark_lois: false,
            header_max: 10,
            show_top_of_file_parent_scope: false,
            loi_pad: 0,
            line_number: false,
        }
    }
}

/// A parsed file prepared for excerpt rendering.
pub struct TreeContext {
    options: TreeContextOptions,
    lines: Vec<String>,
    num_lines: usize,
    /// For each line: the start lines of the scopes containing it.
    scopes: Vec<BTreeSet<usize>>,
    /// Largest `(size, start, end)` seen for the scope starting on that line.
    raw_header: Vec<(usize, usize, usize)>,
    /// Resolved `(head_start, head_end)` for the scope starting on that line.
    header: Vec<(usize, usize)>,
    /// For each line: end lines of nodes starting on that line.
    nodes: Vec<Vec<usize>>,
    show_lines: BTreeSet<usize>,
    lines_of_interest: BTreeSet<usize>,
    done_parent_scopes: BTreeSet<usize>,
}

impl TreeContext {
    /// Parse `source` with the grammar of `language` and index its scopes.
    ///
    /// Unparsable input (or a grammar failure) still yields a usable context:
    /// only the lines of interest are shown.
    pub fn parse(
        source: &str,
        language: Option<&LanguageDef>,
        options: TreeContextOptions,
    ) -> Self {
        let mut lines: Vec<String> = source.lines().map(|line| line.to_string()).collect();
        if lines.is_empty() {
            lines.push(String::new());
        }
        let num_lines = lines.len() + 1;
        let mut context = Self {
            options,
            lines,
            num_lines,
            scopes: vec![BTreeSet::new(); num_lines],
            raw_header: vec![(0, 0, 0); num_lines],
            header: vec![(0, 1); num_lines],
            nodes: vec![Vec::new(); num_lines],
            show_lines: BTreeSet::new(),
            lines_of_interest: BTreeSet::new(),
            done_parent_scopes: BTreeSet::new(),
        };

        if let Some(language) = language
            && let Some(tree) = parse_tree(source, language)
        {
            context.walk(&tree);
        }
        context.resolve_headers();
        context
    }

    fn walk(&mut self, tree: &tree_sitter::Tree) {
        let mut stack: Vec<Node<'_>> = vec![tree.root_node()];
        let mut cursor = tree.walk();
        while let Some(node) = stack.pop() {
            let start = node.start_position().row;
            let end = node.end_position().row;
            if start < self.num_lines {
                self.nodes[start].push(end.min(self.num_lines - 1));
                let size = end.saturating_sub(start);
                if size > self.raw_header[start].0 {
                    self.raw_header[start] = (size, start, end);
                }
                for line in start..=end.min(self.num_lines - 1) {
                    self.scopes[line].insert(start);
                }
            }
            let mut children: Vec<Node<'_>> = node.children(&mut cursor).collect();
            while let Some(child) = children.pop() {
                stack.push(child);
            }
        }
        // grep_ast keeps every candidate header and then picks `header[0]`
        // after sorting by size, so keeping the largest entry is equivalent.
    }

    fn resolve_headers(&mut self) {
        let header_max = self.options.header_max;
        for line in 0..self.num_lines {
            let (size, start, end) = self.raw_header[line];
            self.header[line] = if size > 0 {
                if size > header_max {
                    (start, start + header_max)
                } else {
                    (start, end.saturating_add(1))
                }
            } else {
                (line, line + 1)
            };
        }
    }

    /// Forget previously added lines of interest so the context can be reused
    /// for another render of the same file (contexts are cached per file).
    pub fn reset(&mut self) {
        self.lines_of_interest.clear();
        self.show_lines.clear();
        self.done_parent_scopes.clear();
    }

    /// Register the interesting lines (usually definition signature lines).
    pub fn add_lines_of_interest(&mut self, lines: &[u32]) {
        for line in lines {
            self.lines_of_interest.insert(*line as usize);
        }
    }

    /// Expand the lines of interest into the set of lines to print.
    pub fn add_context(&mut self) {
        if self.lines_of_interest.is_empty() {
            return;
        }
        self.done_parent_scopes.clear();
        self.show_lines = self.lines_of_interest.clone();

        if self.options.loi_pad > 0 {
            let pad = self.options.loi_pad;
            for line in self.lines_of_interest.clone() {
                let start = line.saturating_sub(pad);
                let end = (line + pad).min(self.num_lines - 1);
                for padded in start..=end {
                    self.show_lines.insert(padded);
                }
            }
        }

        if self.options.last_line && self.num_lines >= 2 {
            let bottom_line = self.num_lines - 2;
            self.show_lines.insert(bottom_line);
            self.add_parent_scopes(bottom_line);
        }

        if self.options.parent_context {
            for line in self.lines_of_interest.clone() {
                self.add_parent_scopes(line);
            }
        }

        if self.options.child_context {
            for line in self.lines_of_interest.clone() {
                self.add_child_context(line);
            }
        }

        if self.options.margin > 0 {
            for line in 0..self.options.margin.min(self.lines.len()) {
                self.show_lines.insert(line);
            }
        }

        self.close_small_gaps();
    }

    fn add_parent_scopes(&mut self, line: usize) {
        if !self.done_parent_scopes.insert(line) {
            return;
        }
        if line >= self.scopes.len() {
            return;
        }
        for scope in self.scopes[line].clone() {
            let (head_start, head_end) = self.header[scope];
            if head_start > 0 || self.options.show_top_of_file_parent_scope {
                for header_line in head_start..head_end {
                    self.show_lines.insert(header_line);
                }
            }
            if self.options.last_line {
                let last = self.last_line_of_scope(scope);
                self.add_parent_scopes(last);
            }
        }
    }

    fn add_child_context(&mut self, line: usize) {
        if self.nodes[line].is_empty() {
            return;
        }
        let last_line = self.nodes[line].iter().copied().max().unwrap_or(line);
        let size = last_line.saturating_sub(line);
        if size < 5 {
            for child_line in line..=last_line {
                self.show_lines.insert(child_line);
            }
            return;
        }
        let currently_showing = self.show_lines.len();
        let max_to_show = (size as f64 * 0.10).clamp(5.0, 25.0) as usize;
        // Without stored child nodes only the scope starts are known; showing
        // the immediate headers is enough for the map use case.
        for child in line..=last_line {
            if self.show_lines.len() > currently_showing + max_to_show {
                break;
            }
            if self.nodes[child].is_empty() {
                continue;
            }
            self.add_parent_scopes(child);
        }
    }

    fn last_line_of_scope(&self, line: usize) -> usize {
        self.nodes[line].iter().copied().max().unwrap_or(line)
    }

    fn close_small_gaps(&mut self) {
        let mut closed: BTreeSet<usize> = self.show_lines.clone();
        let sorted: Vec<usize> = self.show_lines.iter().copied().collect();
        for window in sorted.windows(2) {
            if window[1].saturating_sub(window[0]) == 2 {
                closed.insert(window[0] + 1);
            }
        }
        for (index, line) in self.lines.iter().enumerate() {
            if !closed.contains(&index) {
                continue;
            }
            if !line.trim().is_empty()
                && index + 1 < self.lines.len()
                && self.lines[index + 1].trim().is_empty()
            {
                closed.insert(index + 1);
            }
        }
        self.show_lines = closed;
    }

    /// Render the excerpt. Lines are separated by `\n` and the result ends with
    /// a newline (empty string when nothing is shown).
    pub fn format(&self) -> String {
        if self.show_lines.is_empty() {
            return String::new();
        }
        let mut output = String::new();
        let mut dots = !self.show_lines.contains(&0);
        for (index, line) in self.lines.iter().enumerate() {
            if !self.show_lines.contains(&index) {
                if dots {
                    if self.options.line_number {
                        output.push_str("...⋮...\n");
                    } else {
                        output.push_str("⋮...\n");
                    }
                    dots = false;
                }
                continue;
            }
            let spacer = if self.options.mark_lois && self.lines_of_interest.contains(&index) {
                "█"
            } else {
                "│"
            };
            if self.options.line_number {
                output.push_str(&format!("{:>3}", index + 1));
            }
            output.push_str(spacer);
            output.push_str(line);
            output.push('\n');
            dots = true;
        }
        output
    }

    pub fn lines(&self) -> &[String] {
        &self.lines
    }
}

fn parse_tree(source: &str, language: &LanguageDef) -> Option<tree_sitter::Tree> {
    let grammar = (language.grammar)();
    let mut parser = Parser::new();
    parser.set_language(&grammar).ok()?;
    parser.parse(source, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::languages;

    #[test]
    fn renders_lois_with_elisions_and_headers() {
        let source = r#"// header
struct Widget {
    value: i32,
}

impl Widget {
    fn render(&self) -> i32 {
        self.value
    }
}

fn helper() {}
"#;
        let language = languages::by_id("rust").unwrap();
        let mut context =
            TreeContext::parse(source, Some(language), TreeContextOptions::for_repo_map());
        context.add_lines_of_interest(&[1, 7, 11]);
        context.add_context();
        let rendered = context.format();
        assert!(rendered.contains("│struct Widget {"), "{rendered}");
        assert!(
            rendered.contains("│    fn render(&self) -> i32 {"),
            "{rendered}"
        );
        assert!(rendered.contains("│fn helper() {}"), "{rendered}");
        assert!(rendered.contains("⋮"), "{rendered}");
    }

    #[test]
    fn unparsable_files_still_render() {
        let mut context = TreeContext::parse(
            "line one\nline two\nline three\n",
            None,
            TreeContextOptions::for_repo_map(),
        );
        context.add_lines_of_interest(&[2]);
        context.add_context();
        assert_eq!(context.format(), "⋮...\n│line three\n");
    }

    #[test]
    fn marks_lois_when_requested() {
        let language = languages::by_id("python").unwrap();
        let mut options = TreeContextOptions::for_repo_map();
        options.mark_lois = true;
        let mut context = TreeContext::parse("def a():\n    return 1\n", Some(language), options);
        context.add_lines_of_interest(&[0]);
        context.add_context();
        assert!(context.format().starts_with('█'), "{}", context.format());
    }
}
