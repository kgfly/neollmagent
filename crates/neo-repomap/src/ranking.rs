//! Graph ranking of repository definitions.
//!
//! A graph is built over files: an edge `A -> B` exists for every identifier
//! referenced in `A` and defined in `B`, weighted by how "interesting" the
//! identifier is. Personalized PageRank then ranks `(file, identifier)` pairs,
//! which the mapper turns into the rendered repository map.
//!
//! The constants are tuned so that the ranked output matches what a
//! graph-ranked repository map should look like: definitions that many files
//! reference float to the top.

use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Damping factor used by networkx's `pagerank`.
pub const DAMPING: f64 = 0.85;
/// Convergence tolerance (networkx compares `err < N * tol`).
pub const TOLERANCE: f64 = 1e-6;
/// Maximum power-iteration steps.
pub const MAX_ITERATIONS: usize = 100;

/// Inputs for [`rank_tags`]. All paths are repo-relative and `/`-separated;
/// mentioned file names and identifiers are matched case-insensitively.
#[derive(Clone, Debug, Default)]
pub struct RankInputs {
    pub chat_files: Vec<String>,
    pub other_files: Vec<String>,
    pub mentioned_fnames: Vec<String>,
    pub mentioned_idents: Vec<String>,
    /// identifier -> files that define it.
    pub defines: HashMap<String, BTreeSet<String>>,
    /// identifier -> (file, number of reference sites).
    pub references: HashMap<String, Vec<(String, usize)>>,
}

/// One entry of the ranked tag list.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RankedEntry {
    /// A file with no ranked definitions (rendered as a bare path).
    File(String),
    /// A definition; the mapper resolves line numbers and signatures.
    Definition { path: String, name: String },
}

impl RankedEntry {
    pub fn path(&self) -> &str {
        match self {
            RankedEntry::File(path) => path,
            RankedEntry::Definition { path, .. } => path,
        }
    }
}

/// Rank definitions and files with the reference scoring.
pub fn rank_tags(input: &RankInputs) -> Vec<RankedEntry> {
    let chat_files: BTreeSet<String> = input.chat_files.iter().cloned().collect();
    let other_files: BTreeSet<String> = input.other_files.iter().cloned().collect();

    let fnames: Vec<String> = chat_files.union(&other_files).cloned().collect();
    if fnames.is_empty() {
        return Vec::new();
    }
    let personalize = 100.0 / fnames.len() as f64;

    let mentioned_fnames: BTreeSet<String> = input
        .mentioned_fnames
        .iter()
        .map(|name| name.to_lowercase())
        .collect();
    let mentioned_idents: BTreeSet<String> = input
        .mentioned_idents
        .iter()
        .map(|ident| ident.to_lowercase())
        .collect();

    let personalization = compute_personalization(
        &fnames,
        &chat_files,
        &mentioned_fnames,
        &mentioned_idents,
        personalize,
    );

    // The definition map stands in for the reference map when a file only
    // language produced no references at all, so definitions still get ranked.
    let references: HashMap<String, Vec<(String, usize)>> = if input.references.is_empty() {
        input
            .defines
            .iter()
            .map(|(ident, files)| {
                (
                    ident.clone(),
                    files.iter().map(|file| (file.clone(), 1usize)).collect(),
                )
            })
            .collect()
    } else {
        input.references.clone()
    };

    let mut idents: Vec<&String> = input
        .defines
        .keys()
        .filter(|ident| references.contains_key(*ident))
        .collect();
    idents.sort();

    // Build the multigraph. Nodes are only created by edges, which matches
    // networkx (a node with no edges does not participate in PageRank).
    let mut nodes: Vec<String> = Vec::new();
    let mut node_index: HashMap<String, usize> = HashMap::new();
    let mut edges_out: Vec<Vec<(usize, usize, f64)>> = Vec::new();
    let mut edge_idents: Vec<String> = Vec::new();
    let mut ident_index: HashMap<String, usize> = HashMap::new();

    // Self-edges keep definitions that nobody references in the graph, so they
    // can still be ranked when a grammar only emits references.
    for (ident, definers) in &input.defines {
        if references.contains_key(ident) {
            continue;
        }
        let ident_id = intern_ident(&mut ident_index, &mut edge_idents, ident);
        for definer in definers {
            let node = intern_node(definer, &mut nodes, &mut node_index, &mut edges_out);
            edges_out[node].push((node, ident_id, 0.1));
        }
    }

    for ident in idents {
        let ident_id = intern_ident(&mut ident_index, &mut edge_idents, ident);
        let definers = &input.defines[ident];
        let mul = ident_weight(ident, definers.len(), &mentioned_idents);

        for (referencer, num_refs) in &references[ident] {
            let mut use_mul = mul;
            if chat_files.contains(referencer) {
                use_mul *= 50.0;
            }
            let weight = use_mul * (*num_refs as f64).sqrt();
            for definer in definers {
                let src = intern_node(referencer, &mut nodes, &mut node_index, &mut edges_out);
                let dst = intern_node(definer, &mut nodes, &mut node_index, &mut edges_out);
                add_edge(&mut edges_out, src, dst, ident_id, weight);
            }
        }
    }

    if nodes.is_empty() {
        return fallback_entries(&other_files, &BTreeSet::new());
    }

    let pers: HashMap<usize, f64> = personalization
        .iter()
        .filter_map(|(name, value)| node_index.get(name).map(|index| (*index, *value)))
        .collect();

    let ranks = match pagerank(
        &edges_out,
        if pers.is_empty() { None } else { Some(&pers) },
        DAMPING,
        TOLERANCE,
        MAX_ITERATIONS,
    ) {
        Some(ranks) => ranks,
        None => pagerank(&edges_out, None, DAMPING, TOLERANCE, MAX_ITERATIONS)
            .unwrap_or_else(|| vec![1.0 / nodes.len() as f64; nodes.len()]),
    };

    // Distribute each source node's rank across its outgoing edges.
    let mut ranked_definitions: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    for (src, out_edges) in edges_out.iter().enumerate() {
        let total_weight: f64 = out_edges.iter().map(|(_, _, weight)| weight).sum();
        if total_weight <= 0.0 {
            continue;
        }
        let src_rank = ranks[src];
        for (dst, ident_id, weight) in out_edges {
            let contribution = src_rank * weight / total_weight;
            *ranked_definitions.entry((*dst, *ident_id)).or_insert(0.0) += contribution;
        }
    }

    let mut ordered: Vec<((usize, usize), f64)> = ranked_definitions.into_iter().collect();
    ordered.sort_by(|left, right| {
        right
            .1
            .partial_cmp(&left.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| nodes[right.0.0].cmp(&nodes[left.0.0]))
            .then_with(|| edge_idents[right.0.1].cmp(&edge_idents[left.0.1]))
    });

    let mut ranked: Vec<RankedEntry> = Vec::new();
    let mut included: BTreeSet<String> = BTreeSet::new();
    for ((dst, ident_id), _rank) in ordered {
        let path = &nodes[dst];
        if chat_files.contains(path) {
            continue;
        }
        included.insert(path.clone());
        ranked.push(RankedEntry::Definition {
            path: path.clone(),
            name: edge_idents[ident_id].clone(),
        });
    }

    let mut remaining: BTreeSet<String> = other_files;
    let mut top_rank: Vec<(f64, usize)> = ranks
        .iter()
        .copied()
        .enumerate()
        .map(|(i, r)| (r, i))
        .collect();
    top_rank.sort_by(|left, right| {
        right
            .0
            .partial_cmp(&left.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| nodes[right.1].cmp(&nodes[left.1]))
    });

    for (_rank, node) in top_rank {
        let path = &nodes[node];
        remaining.remove(path);
        if !included.contains(path) {
            ranked.push(RankedEntry::File(path.clone()));
        }
    }
    for path in remaining {
        ranked.push(RankedEntry::File(path));
    }

    ranked
}

/// Intern a file path as a graph node.
fn intern_node(
    name: &str,
    nodes: &mut Vec<String>,
    node_index: &mut HashMap<String, usize>,
    edges_out: &mut Vec<Vec<(usize, usize, f64)>>,
) -> usize {
    if let Some(index) = node_index.get(name) {
        return *index;
    }
    let index = nodes.len();
    nodes.push(name.to_string());
    node_index.insert(name.to_string(), index);
    edges_out.push(Vec::new());
    index
}

fn intern_ident(
    index: &mut HashMap<String, usize>,
    idents: &mut Vec<String>,
    ident: &str,
) -> usize {
    if let Some(existing) = index.get(ident) {
        return *existing;
    }
    let id = idents.len();
    idents.push(ident.to_string());
    index.insert(ident.to_string(), id);
    id
}

fn add_edge(
    edges_out: &mut [Vec<(usize, usize, f64)>],
    src: usize,
    dst: usize,
    ident: usize,
    weight: f64,
) {
    // networkx's MultiDiGraph keys parallel edges by (src, dst, ident), so two
    // references of the same identifier between the same files collapse.
    if let Some(existing) = edges_out[src]
        .iter_mut()
        .find(|(d, i, _)| *d == dst && *i == ident)
    {
        existing.2 = weight;
        return;
    }
    edges_out[src].push((dst, ident, weight));
}

/// Identifier weight multiplier.
fn ident_weight(ident: &str, definers: usize, mentioned: &BTreeSet<String>) -> f64 {
    let mut mul = 1.0;
    let is_snake = ident.contains('_') && ident.chars().any(|ch| ch.is_alphabetic());
    let is_kebab = ident.contains('-') && ident.chars().any(|ch| ch.is_alphabetic());
    let is_camel =
        ident.chars().any(|ch| ch.is_uppercase()) && ident.chars().any(|ch| ch.is_lowercase());
    if mentioned.contains(&ident.to_lowercase()) {
        mul *= 10.0;
    }
    if (is_snake || is_kebab || is_camel) && ident.chars().count() >= 8 {
        mul *= 10.0;
    }
    if ident.starts_with('_') {
        mul *= 0.1;
    }
    if definers > 5 {
        mul *= 0.1;
    }
    mul
}

fn compute_personalization(
    fnames: &[String],
    chat_files: &BTreeSet<String>,
    mentioned_fnames: &BTreeSet<String>,
    mentioned_idents: &BTreeSet<String>,
    personalize: f64,
) -> HashMap<String, f64> {
    let mut personalization = HashMap::new();
    for fname in fnames {
        let mut current = 0.0;
        if chat_files.contains(fname) {
            current += personalize;
        }
        if mentioned_fnames.contains(&fname.to_lowercase()) {
            current = current.max(personalize);
        }
        let path = std::path::Path::new(fname);
        let mut components: Vec<String> = path
            .components()
            .map(|component| component.as_os_str().to_string_lossy().to_lowercase())
            .collect();
        if let Some(basename) = path.file_name().and_then(|name| name.to_str()) {
            let basename = basename.to_lowercase();
            components.push(basename.clone());
            if let Some((stem, _)) = basename.rsplit_once('.') {
                components.push(stem.to_string());
            }
        }
        if components
            .iter()
            .any(|component| mentioned_idents.contains(component))
        {
            current += personalize;
        }
        if current > 0.0 {
            personalization.insert(fname.clone(), current);
        }
    }
    personalization
}

/// networkx-compatible PageRank with `personalization` and `dangling` set to the
/// same vector. Returns `None` when the power iteration does not converge.
pub fn pagerank(
    edges_out: &[Vec<(usize, usize, f64)>],
    personalization: Option<&HashMap<usize, f64>>,
    alpha: f64,
    tolerance: f64,
    max_iterations: usize,
) -> Option<Vec<f64>> {
    let n = edges_out.len();
    if n == 0 {
        return Some(Vec::new());
    }

    let out_weight: Vec<f64> = edges_out
        .iter()
        .map(|edges| edges.iter().map(|(_, _, weight)| weight).sum())
        .collect();

    let mut p = vec![0.0f64; n];
    if let Some(personalization) = personalization {
        let mut sum = 0.0;
        for (node, value) in personalization {
            if let Some(slot) = p.get_mut(*node) {
                *slot = *value;
                sum += *value;
            }
        }
        if sum <= 0.0 {
            return None;
        }
        for value in &mut p {
            *value /= sum;
        }
    } else {
        for value in &mut p {
            *value = 1.0 / n as f64;
        }
    }
    // `dangling` and `personalization` carry the same vector.
    let dangling = p.clone();

    let mut x = vec![1.0 / n as f64; n];
    for _ in 0..max_iterations {
        let mut next = vec![0.0f64; n];
        let mut dangling_sum = 0.0;
        for (src, edges) in edges_out.iter().enumerate() {
            let total = out_weight[src];
            if total <= 0.0 {
                dangling_sum += x[src];
                continue;
            }
            for (dst, _ident, weight) in edges {
                next[*dst] += x[src] * weight / total;
            }
        }
        let mut err = 0.0;
        for node in 0..n {
            next[node] =
                alpha * (next[node] + dangling_sum * dangling[node]) + (1.0 - alpha) * p[node];
            err += (next[node] - x[node]).abs();
        }
        x = next;
        if err < n as f64 * tolerance {
            return Some(x);
        }
    }
    None
}

fn fallback_entries(
    other_files: &BTreeSet<String>,
    included: &BTreeSet<String>,
) -> Vec<RankedEntry> {
    other_files
        .iter()
        .filter(|path| !included.contains(*path))
        .map(|path| RankedEntry::File(path.clone()))
        .collect()
}

/// Split source text into the "mentioned identifiers" derived from the
/// chat text (`\\w+` tokens, lowercased, at least 5 characters).
pub fn mentioned_idents(text: &str) -> Vec<String> {
    let mut out = BTreeSet::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' || ch == '-' {
            current.push(ch);
        } else if !current.is_empty() {
            push_ident(&mut out, &current);
            current.clear();
        }
    }
    if !current.is_empty() {
        push_ident(&mut out, &current);
    }
    out.into_iter().collect()
}

fn push_ident(out: &mut BTreeSet<String>, ident: &str) {
    let ident = ident.trim_matches('-');
    if ident.chars().count() < 5 {
        return;
    }
    if ident.chars().all(|ch| ch.is_ascii_digit()) {
        return;
    }
    out.insert(ident.to_lowercase());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(items: &[&str]) -> BTreeSet<String> {
        items.iter().map(|item| item.to_string()).collect()
    }

    #[test]
    fn personalized_files_rank_first() {
        let mut defines: HashMap<String, BTreeSet<String>> = HashMap::new();
        defines.insert("parse_config".into(), set(&["src/config.rs"]));
        defines.insert("render_map".into(), set(&["src/map.rs"]));
        let mut references: HashMap<String, Vec<(String, usize)>> = HashMap::new();
        references.insert("parse_config".into(), vec![("src/main.rs".into(), 3)]);
        references.insert("render_map".into(), vec![("src/main.rs".into(), 3)]);

        let inputs = RankInputs {
            chat_files: vec!["src/config.rs".into()],
            other_files: vec!["src/main.rs".into(), "src/map.rs".into()],
            mentioned_fnames: Vec::new(),
            mentioned_idents: Vec::new(),
            defines,
            references,
        };
        let ranked = rank_tags(&inputs);
        let first = ranked.first().expect("ranked entries");
        assert_eq!(
            first.path(),
            "src/map.rs",
            "chat files are excluded and the rival wins"
        );
        assert!(matches!(first, RankedEntry::Definition { name, .. } if name == "render_map"));
    }

    #[test]
    fn files_without_tags_are_appended() {
        let inputs = RankInputs {
            other_files: vec!["docs/notes.md".into(), "src/lib.rs".into()],
            ..RankInputs::default()
        };
        let ranked = rank_tags(&inputs);
        assert_eq!(
            ranked,
            vec![
                RankedEntry::File("docs/notes.md".into()),
                RankedEntry::File("src/lib.rs".into()),
            ]
        );
    }

    #[test]
    fn pagerank_matches_uniform_graph() {
        // Two nodes pointing at each other get equal rank.
        let edges = vec![vec![(1usize, 0usize, 1.0f64)], vec![(0, 0, 1.0)]];
        let ranks = pagerank(&edges, None, DAMPING, TOLERANCE, MAX_ITERATIONS).unwrap();
        assert!((ranks[0] - 0.5).abs() < 1e-6);
        assert!((ranks[1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn ident_weights_follow_the_reference() {
        let mentioned = set(&["parse_config"]);
        assert_eq!(ident_weight("parse_config", 1, &mentioned), 100.0);
        // snake_case and long -> 10x, leading underscore -> 0.1x (netted out).
        assert_eq!(ident_weight("_private", 1, &mentioned), 1.0);
        // short ident with a leading underscore -> 0.1x.
        assert_eq!(ident_weight("_ab", 1, &mentioned), 0.1);
        // defined in more than five places -> 0.1x.
        assert_eq!(ident_weight("x", 6, &mentioned), 0.1);
    }

    #[test]
    fn extracts_mentioned_idents() {
        let idents = mentioned_idents("Fix the parseConfig bug in cmd_parse_config (x)");
        assert!(idents.iter().any(|ident| ident == "parseconfig"));
        assert!(idents.iter().any(|ident| ident == "cmd_parse_config"));
        assert!(!idents.iter().any(|ident| ident == "fix"));
    }
}
