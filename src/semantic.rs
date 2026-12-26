//! Scope-aware semantic routing: negation handling, hard-negative mining,
//! per-scope gates and an identity-regularized projection, ported from
//! upstream Engramer ver.0.03 `semantic.py`.
//!
//! Documented deviations per the port law:
//! - Upstream normalizes with full NFKC + casefold. The standard library has
//!   no Unicode tables, so [`normalize`] folds full-width ASCII (U+FF01
//!   through U+FF5E, the range the tests and CJK questions exercise) and
//!   lowercases, reusing [`crate::routing::fold_width`]. Other NFKC
//!   equivalences (superscripts, ligatures) are not folded.
//! - Upstream persists to `semantic_index.safetensors`; the persistence lane
//!   lives in [`persistence`] behind the `tensors` feature with the same
//!   format string and metadata, but the bytes are written by the Rust
//!   encoder and are not byte-identical to Python output.
//! - Upstream's `match_many(gate=ConfidenceGate(...))` type error cannot
//!   occur here: [`SemanticIndex::match_many`] accepts only a
//!   [`SemanticGate`], so the mismatch is a compile error.
//! - Gate features aggregate retrieval scores in f64; upstream aggregates in
//!   float32. Affected features differ by ~1e-7 and parity assertions pin
//!   that tolerance.

mod projection;

#[cfg(feature = "tensors")]
mod persistence;

pub use projection::{SemanticProjection, mine_hard_negatives};

use crate::routing::split;
use std::collections::{BTreeMap, HashMap, HashSet};

/// Domain terms for the expected subject, property and namespace. The first
/// three fields provide soft evidence; explicit exclude terms and conflicts
/// are vetoes. Conflicts are vetoes within the requested part of a contrast.
/// This uses a small English/Japanese heuristic, not a parser.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Scope {
    entity: Vec<String>,
    relation: Vec<String>,
    namespace: Vec<String>,
    exclude: Vec<String>,
    conflicts: Vec<String>,
    mismatch_penalty: f64,
}

impl Scope {
    /// Validate and normalize a scope. Terms are folded, lowercased and
    /// deduplicated in order.
    pub fn new(
        entity: &[&str],
        relation: &[&str],
        namespace: &[&str],
        exclude: &[&str],
        conflicts: &[&str],
        mismatch_penalty: f64,
    ) -> Result<Self, String> {
        if !(0. ..=1.).contains(&mismatch_penalty) {
            return Err("mismatch_penalty must lie in [0,1]".into());
        }
        let field = |terms: &[&str]| -> Result<Vec<String>, String> {
            terms
                .iter()
                .map(|t| {
                    if t.trim().is_empty() {
                        return Err("scope fields need lists or tuples of nonempty strings".into());
                    }
                    Ok(normalize(t))
                })
                .collect()
        };
        Ok(Self {
            entity: dedup(field(entity)?),
            relation: dedup(field(relation)?),
            namespace: dedup(field(namespace)?),
            exclude: dedup(field(exclude)?),
            conflicts: dedup(field(conflicts)?),
            mismatch_penalty,
        })
    }

    pub fn mismatch_penalty(&self) -> f64 {
        self.mismatch_penalty
    }

    /// Slot presence in the full text. A missing term list reads as 0.5.
    pub fn features(&self, text: &str) -> [f64; 3] {
        let slot = |terms: &[String]| {
            if terms.is_empty() {
                0.5
            } else {
                f64::from(contains(text, terms))
            }
        };
        [
            slot(&self.entity),
            slot(&self.relation),
            slot(&self.namespace),
        ]
    }

    /// Describe slot presence of the focused part, not the answer or the
    /// identity of the positive row.
    pub fn signature(&self, text: &str) -> [f64; 4] {
        let focus = focus(text);
        let [a, b, c] = self.features(&focus);
        [a, b, c, f64::from(contains(&focus, &self.conflicts))]
    }
}

fn dedup(terms: Vec<String>) -> Vec<String> {
    let mut seen = HashSet::new();
    terms
        .into_iter()
        .filter(|t| seen.insert(t.clone()))
        .collect()
}

/// NFKC casefold approximation: full-width ASCII fold, lowercase, and a
/// single-space join. See the module docs for the covered range.
pub fn normalize(text: &str) -> String {
    crate::routing::fold_width(text)
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Terms a query must not carry for the gate to treat it as a statement of
/// the requested fact. Includes Japanese negation morphology.
pub const NEGATION: [&str; 17] = [
    "not",
    "no",
    "never",
    "except",
    "without",
    "instead of",
    "other than",
    "excluding",
    "isn't",
    "don't",
    "ではなく",
    "じゃなく",
    "以外",
    "を除",
    "ではない",
    "でない",
    "ないで",
];

/// Substring search with Latin word-boundary guards: a term starting or
/// ending with an ASCII letter must not match inside a word, e.g. `rent` in
/// `current`.
fn contains_term(text: &str, term: &str) -> bool {
    if term.is_empty() {
        return false;
    }
    let guard_first = term.starts_with(|c: char| c.is_ascii_lowercase());
    let guard_last = term.ends_with(|c: char| c.is_ascii_lowercase());
    let mut start = 0;
    while let Some(pos) = text[start..].find(term) {
        let at = start + pos;
        let end = at + term.len();
        let before_ok = !guard_first || !text[..at].ends_with(|c: char| c.is_ascii_lowercase());
        let after_ok = !guard_last || !text[end..].starts_with(|c: char| c.is_ascii_lowercase());
        if before_ok && after_ok {
            return true;
        }
        start = at + text[at..].chars().next().map_or(1, char::len_utf8);
    }
    false
}

fn contains<T: AsRef<str>>(text: &str, terms: &[T]) -> bool {
    !terms.is_empty() && terms.iter().any(|term| contains_term(text, term.as_ref()))
}

/// Whether the text negates. "No. 42" and "No: 42" number something, while an
/// unpunctuated "no 42" is ambiguous and still counts. Takes the original
/// text because routing removes the digits.
fn negates(text: &str) -> bool {
    let text = normalize(text);
    let mut kept = String::with_capacity(text.len());
    let mut rest = text.as_str();
    while let Some(pos) = rest.find("no") {
        let (before, after) = (&rest[..pos], &rest[pos + 2..]);
        kept.push_str(before);
        let numbering = !kept.ends_with(|c: char| c.is_ascii_lowercase())
            && after
                .strip_prefix(['.', ':'])
                .is_some_and(|tail| tail.trim_start().starts_with(|c: char| c.is_ascii_digit()));
        kept.push_str(if numbering { "number" } else { "no" });
        rest = after;
    }
    kept.push_str(rest);
    contains(&kept, &NEGATION)
}

/// Conservative split for common contrasts. The complete input is still
/// embedded.
pub fn focus(text: &str) -> String {
    let tail = cut_japanese(cut_contrast(strip_dismissal(text)));
    tail.trim().to_string()
}

/// Remove a leading `not …,` / `ignore …:` style dismissal clause.
fn strip_dismissal(text: &str) -> &str {
    for word in ["not", "ignore", "skip", "disregard"] {
        let Some(rest) = text.strip_prefix(word) else {
            continue;
        };
        if !word_boundary(rest) {
            continue;
        }
        if let Some(pos) = rest.find([',', ':', ';', '.']) {
            return &rest[pos + 1..];
        }
    }
    text
}

fn word_boundary(rest: &str) -> bool {
    match rest.chars().next() {
        None => true,
        Some(c) => !(c.is_alphanumeric() || c == '_'),
    }
}

/// Cut at the first `, not` / `; rather than` / `, instead of` contrast.
fn cut_contrast(text: &str) -> &str {
    for (pos, c) in text.char_indices() {
        if c != ',' && c != ';' {
            continue;
        }
        let after = &text[pos + 1..];
        let mut offsets = vec![0usize];
        let mut idx = 0;
        while let Some(len) = after[idx..]
            .chars()
            .next()
            .filter(|c| c.is_whitespace())
            .map(char::len_utf8)
        {
            idx += len;
            offsets.push(idx);
        }
        for skip in offsets.iter().rev() {
            let candidate = &after[*skip..];
            if ["not", "rather than", "instead of"]
                .iter()
                .any(|w| candidate.strip_prefix(w).is_some_and(word_boundary))
            {
                return &text[..pos];
            }
        }
    }
    text
}

/// Keep the part after the first Japanese negation pivot.
fn cut_japanese(text: &str) -> &str {
    for (pos, _) in text.char_indices() {
        let rest = &text[pos..];
        for lit in [
            "ではなくて",
            "ではなく",
            "じゃなくて",
            "じゃなく",
            "でなく",
            "を除いて",
        ] {
            if let Some(after) = rest.strip_prefix(lit) {
                return after.trim_start_matches(['、', ',', ' ']);
            }
        }
    }
    text
}

/// Spaces and punctuation do not carry lexical evidence. Each shingle packs
/// up to two alphanumeric characters; a lone character forms its own shingle.
fn shingles(text: &str) -> HashSet<u32> {
    let s: Vec<char> = text.chars().filter(|c| c.is_alphanumeric()).collect();
    if s.is_empty() {
        return HashSet::new();
    }
    let count = s.len().saturating_sub(1).max(1);
    (0..count)
        .map(|i| match s.get(i + 1) {
            Some(&b) => (u32::from(s[i]) << 16) | u32::from(b),
            None => u32::from(s[i]),
        })
        .collect()
}

fn overlap(left: &HashSet<u32>, right: &HashSet<u32>) -> f64 {
    2. * left.intersection(right).count() as f64 / (left.len() + right.len()).max(1) as f64
}

/// Embeddings for whole questions. One row per text, unit-normalized.
pub trait TextEncoder {
    fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, String>;
    /// Identity of the embedding function, checked on reload.
    fn fingerprint(&self) -> &str {
        "custom"
    }
}

impl<F> TextEncoder for F
where
    F: Fn(&[&str]) -> Result<Vec<Vec<f32>>, String>,
{
    fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, String> {
        self(texts)
    }
}

fn vectors_from(encoder: &dyn TextEncoder, texts: &[&str]) -> Result<Vec<Vec<f32>>, String> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    let rows = encoder.embed(texts)?;
    if rows.len() != texts.len()
        || rows.iter().any(|r| r.is_empty())
        || rows.windows(2).any(|w| w[0].len() != w[1].len())
    {
        return Err("encoder must return a matrix with one row per text".into());
    }
    rows.into_iter()
        .map(|row| {
            let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            if !norm.is_finite() {
                return Err("non-finite embeddings".into());
            }
            let inv = 1. / norm.max(1e-12);
            Ok(row.into_iter().map(|x| x * inv).collect())
        })
        .collect()
}

pub const SEMANTIC_FIELDS: [&str; 14] = [
    "intercept",
    "similarity",
    "raw_cosine",
    "owner_gap",
    "negative_cosine",
    "negative_gap",
    "log_prototypes",
    "lexical_dice",
    "prototype_variance",
    "entity",
    "relation",
    "namespace",
    "negation",
    "has_negative",
];

pub type SemanticFeatures = [f64; 14];

fn dot(a: SemanticFeatures, b: &[f64; 14]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn sigmoid(z: f64) -> f64 {
    1. / (1. + (-z).exp())
}

/// L2-regularized logistic regression over interpretable retrieval features.
#[derive(Clone, Debug)]
pub struct SemanticGate {
    weights: [f64; 14],
    threshold: f64,
}

impl SemanticGate {
    pub const SIZE: usize = 14;

    pub fn new(weights: [f64; 14], threshold: f64) -> Result<Self, String> {
        if weights.iter().any(|x| !x.is_finite()) || !(threshold > 0. && threshold < 1.) {
            return Err("invalid gate weights or threshold".into());
        }
        Ok(Self { weights, threshold })
    }

    pub fn weights(&self) -> &[f64; 14] {
        &self.weights
    }

    pub fn threshold(&self) -> f64 {
        self.threshold
    }

    pub fn probability(&self, features: &SemanticFeatures) -> f64 {
        sigmoid(dot(*features, &self.weights))
    }

    pub fn accepts(&self, features: &SemanticFeatures) -> bool {
        self.probability(features) >= self.threshold
    }

    /// Fit on held-out eligible candidates paired with expected owners.
    /// None marks out-of-scope queries.
    pub fn fit(
        index: &SemanticIndex,
        texts: &[&str],
        owners: &[Option<usize>],
        ridge: f64,
        threshold: f64,
    ) -> Result<Self, String> {
        if !ridge.is_finite() || ridge <= 0. {
            return Err("ridge must be finite and positive".into());
        }
        let pairs = index.candidates(texts)?;
        if pairs.len() != owners.len()
            || owners
                .iter()
                .any(|o| o.is_some_and(|o| o >= index.canonical_count()))
        {
            return Err("expected one canonical index or None per query".into());
        }
        let usable: Vec<(SemanticFeatures, f64)> = pairs
            .iter()
            .zip(owners)
            .filter_map(|(pair, o)| {
                let (winner, features) = pair.as_ref()?;
                Some((*features, f64::from(*o == Some(*winner))))
            })
            .collect();
        let n = usable.len();
        if n == 0 || usable.iter().all(|(_, y)| *y == 1.) || usable.iter().all(|(_, y)| *y == 0.) {
            return Err("gate needs both correct and incorrect eligible routes".into());
        }
        let mut w = [0f64; 14];
        let objective = |v: &[f64; 14]| -> f64 {
            usable
                .iter()
                .map(|(x, y)| {
                    let z = dot(*x, v);
                    z.max(0.) + (-z.abs()).exp().ln_1p() - y * z
                })
                .sum::<f64>()
                / n as f64
                + ridge * dot(*v, v) / 2.
        };
        for _ in 0..100 {
            let mut grad = [0f64; 14];
            let mut h = [[0f64; 14]; 14];
            for (x, y) in &usable {
                let p = sigmoid(dot(*x, &w));
                let residual = p - y;
                for i in 0..14 {
                    grad[i] += x[i] * residual / n as f64;
                    for (j, slot) in h[i].iter_mut().enumerate() {
                        *slot += x[i] * x[j] * p * (1. - p) / n as f64;
                    }
                }
            }
            for i in 0..14 {
                grad[i] += ridge * w[i];
                h[i][i] += ridge;
            }
            if grad.iter().map(|g| g * g).sum::<f64>().sqrt() < 1e-9 {
                break;
            }
            let step = solve_14(&h, &grad)?;
            let old = objective(&w);
            let mut scale = 1.;
            while scale > 1e-8 && objective(&std::array::from_fn(|i| w[i] - scale * step[i])) > old
            {
                scale *= 0.5;
            }
            for (slot, step) in w.iter_mut().zip(step) {
                *slot -= scale * step;
            }
        }
        Self::new(w, threshold)
    }

    /// Return a copy with a threshold chosen on a separate calibration set.
    /// Maximize correct-owner recall subject to a budget on out-of-scope
    /// accepts. `None` for `max_fpr` maximizes balanced accuracy. Ties prefer
    /// fewer false routes and then the widest distance to nearby scores.
    /// Numeric misses and hard vetoes stay in the denominator.
    pub fn calibrated(
        &self,
        index: &SemanticIndex,
        texts: &[&str],
        owners: &[Option<usize>],
        max_fpr: Option<f64>,
    ) -> Result<Self, String> {
        let pairs = index.candidates(texts)?;
        if max_fpr.is_some_and(|budget| !(0. ..=1.).contains(&budget))
            || pairs.len() != owners.len()
            || owners
                .iter()
                .any(|o| o.is_some_and(|o| o >= index.canonical_count()))
        {
            return Err("invalid calibration labels or max_fpr".into());
        }
        let n_neg = owners.iter().filter(|o| o.is_none()).count();
        if n_neg == 0 || n_neg == owners.len() {
            return Err("calibration needs positive and negative examples".into());
        }
        // Group equal scores before computing cutoffs, never split ties.
        let mut scores: BTreeMap<u64, [i64; 3]> = BTreeMap::new();
        for ((text, pair), expected) in texts.iter().zip(&pairs).zip(owners) {
            let Some((winner, features)) = pair.as_ref() else {
                continue;
            };
            let score = if index.trusted(text, *winner) {
                1.
            } else {
                self.probability(features)
            };
            let slot = if *expected == Some(*winner) {
                0
            } else {
                // Out-of-scope false accept (1) vs a wrong route (2).
                1 + usize::from(expected.is_some())
            };
            scores.entry(score.to_bits()).or_default()[slot] += 1;
        }
        let mut boundaries: Vec<f64> = scores.keys().map(|b| f64::from_bits(*b)).collect();
        boundaries.push(0.);
        boundaries.push(1.);
        boundaries.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let mut total = [0i64; 3];
        let mut best: Option<(i64, i64, i64, f64, f64)> = None;
        for window in boundaries.windows(2) {
            let (upper, lower) = (window[0], window[1]);
            if let Some(counts) = scores.get(&upper.to_bits()) {
                for (slot, count) in total.iter_mut().zip(counts) {
                    *slot += count;
                }
            }
            let (correct, fp, wrong) = (total[0], total[1], total[2]);
            if max_fpr.is_some_and(|budget| fp as f64 > budget * n_neg as f64) {
                break;
            }
            let cutoff = (upper + lower) / 2.;
            if !(lower < cutoff && cutoff < 1.) {
                continue;
            }
            let utility = if max_fpr.is_none() {
                correct * n_neg as i64 - fp * (owners.len() - n_neg) as i64
            } else {
                correct
            };
            let candidate = (utility, -fp, -wrong, upper - lower, cutoff);
            if best.is_none_or(|old| candidate > old) {
                best = Some(candidate);
            }
        }
        let Some((_, _, _, _, cutoff)) = best else {
            return Err("no feasible probability threshold".into());
        };
        Self::new(self.weights, cutoff)
    }
}

/// Gauss-Jordan solve for a fixed 14 x 14 symmetric positive definite system.
fn solve_14(h: &[[f64; 14]; 14], g: &[f64; 14]) -> Result<[f64; 14], String> {
    let mut a = *h;
    let mut b = *g;
    for k in 0..14 {
        let pivot = a[k][k];
        if pivot <= 0. || !pivot.is_finite() {
            return Err("singular gate fit".into());
        }
        for slot in &mut a[k] {
            *slot /= pivot;
        }
        b[k] /= pivot;
        let pivot_row = a[k];
        for i in 0..14 {
            if i == k {
                continue;
            }
            let scale = a[i][k];
            for (a_ij, p) in a[i].iter_mut().zip(pivot_row) {
                *a_ij -= scale * p;
            }
            b[i] -= scale * b[k];
        }
    }
    Ok(b)
}

struct SchemaBucket {
    scope: usize,
    signatures: Vec<[f32; 4]>,
}

/// PromptIndex-compatible guarded router with a shared ridge projection.
/// Explicit negatives are always retained; mining operates independently
/// inside each numeric bucket.
pub struct SemanticIndex<'e> {
    encoder: &'e dyn TextEncoder,
    canonical_count: usize,
    // Read by the tensors-feature persistence lane; kept always so the
    // in-memory layout does not depend on features.
    #[cfg_attr(not(feature = "tensors"), allow(dead_code))]
    row_keys: Vec<Vec<String>>,
    canonical: Option<Vec<String>>,
    scopes: Vec<Scope>,
    buckets: HashMap<Vec<String>, Vec<usize>>,
    bucket_order: Vec<Vec<String>>,
    owner_of: Vec<i64>,
    vectors: Vec<Vec<f32>>,
    projected: Vec<Vec<f32>>,
    forms: Vec<String>,
    lex: Vec<HashSet<u32>>,
    projection: Option<SemanticProjection>,
    schema: HashMap<Vec<String>, SchemaBucket>,
    #[cfg_attr(not(feature = "tensors"), allow(dead_code))]
    dim: usize,
}

/// Fit options mirroring upstream `SemanticIndex.fit` keyword arguments.
#[derive(Clone)]
pub struct SemanticFitOptions {
    /// (owner, alias wordings). Aliases must preserve the owner's numeric
    /// identifiers.
    pub aliases: Vec<(usize, Vec<String>)>,
    /// Negative queries that always stay registered.
    pub negatives: Vec<String>,
    /// Extra negatives eligible for per-bucket hard mining.
    pub negative_pool: Vec<String>,
    /// Hard negatives mined per numeric bucket.
    pub hard_k: usize,
    /// Explicit projection supervision as (text, owner) pairs. When `None`,
    /// aliases supervise the projection.
    pub projection_pairs: Option<Vec<(String, usize)>>,
    /// Ridge penalty of the projection fit.
    pub ridge: f64,
    pub project: bool,
    /// Let an unambiguous exact normalized registration bypass the learned
    /// threshold. Explicit vetoes still take precedence.
    pub preserve_canonical: bool,
}

impl Default for SemanticFitOptions {
    fn default() -> Self {
        Self {
            aliases: Vec::new(),
            negatives: Vec::new(),
            negative_pool: Vec::new(),
            hard_k: 8,
            projection_pairs: None,
            ridge: 0.1,
            project: true,
            preserve_canonical: false,
        }
    }
}

struct BaseRow {
    key: Vec<String>,
    words: String,
    owner: i64,
}

impl<'e> SemanticIndex<'e> {
    /// Index canonical prompts with scopes, aliases, negatives and mined hard
    /// negatives. Projection supervision is a sequence of (text, owner)
    /// pairs, separate from the classifier and calibration sets; when
    /// omitted, aliases supervise it.
    pub fn fit(
        prompts: &[&str],
        scopes: &[Scope],
        encoder: &'e dyn TextEncoder,
        options: SemanticFitOptions,
    ) -> Result<Self, String> {
        if prompts.is_empty() || options.aliases.iter().any(|(i, _)| *i >= prompts.len()) {
            return Err("supply prompts and valid alias indices".into());
        }
        if scopes.len() != prompts.len() {
            return Err("supply one Scope per prompt".into());
        }
        let mut rows: Vec<BaseRow> = Vec::new();
        for (i, prompt) in prompts.iter().enumerate() {
            let key = split(prompt).0;
            let mut variants = vec![(*prompt).to_string()];
            if let Some((_, group)) = options.aliases.iter().find(|(owner, _)| *owner == i) {
                variants.extend(group.iter().cloned());
            }
            for variant in variants {
                let (numbers, words) = split(&variant);
                if numbers != key || words.is_empty() {
                    return Err("each prompt needs words and aliases must preserve numbers".into());
                }
                rows.push(BaseRow {
                    key: key.clone(),
                    words,
                    owner: i as i64,
                });
            }
        }
        for negative in &options.negatives {
            let (numbers, words) = split(negative);
            if words.is_empty() {
                return Err("each negative example needs words".into());
            }
            rows.push(BaseRow {
                key: numbers,
                words,
                owner: -1,
            });
        }
        let mandatory = rows.len();
        let mut seen: HashSet<&String> = options.negatives.iter().collect();
        for text in &options.negative_pool {
            if seen.insert(text) {
                let (numbers, words) = split(text);
                rows.push(BaseRow {
                    key: numbers,
                    words,
                    owner: -1,
                });
            }
        }
        // Embed every distinct wording once.
        let forms: Vec<String> = rows.iter().map(|r| r.words.clone()).collect();
        let mut unique: Vec<String> = Vec::new();
        let mut unique_index: HashMap<&str, usize> = HashMap::new();
        for form in &forms {
            let next = unique.len();
            if *unique_index.entry(form.as_str()).or_insert(next) == next {
                unique.push(form.clone());
            }
        }
        let refs: Vec<&str> = unique.iter().map(String::as_str).collect();
        let unique_vecs = vectors_from(encoder, &refs)?;
        let vectors: Vec<Vec<f32>> = forms
            .iter()
            .map(|f| unique_vecs[unique_index[f.as_str()]].clone())
            .collect();

        // Row selection: originals plus mandatory negatives, then mined pool.
        let mut selected: Vec<usize> = (0..mandatory).collect();
        if options.hard_k > 0 {
            let mut bucket_rows: HashMap<Vec<String>, Vec<usize>> = HashMap::new();
            let mut order: Vec<Vec<String>> = Vec::new();
            for (i, row) in rows.iter().enumerate() {
                if !bucket_rows.contains_key(&row.key) {
                    order.push(row.key.clone());
                    bucket_rows.insert(row.key.clone(), Vec::new());
                }
                bucket_rows.get_mut(&row.key).unwrap().push(i);
            }
            for key in &order {
                let Some(rows_in_bucket) = bucket_rows.get(key) else {
                    continue;
                };
                let pos: Vec<usize> = rows_in_bucket
                    .iter()
                    .copied()
                    .filter(|r| rows[*r].owner >= 0)
                    .collect();
                let neg: Vec<usize> = rows_in_bucket
                    .iter()
                    .copied()
                    .filter(|r| *r >= mandatory)
                    .collect();
                if pos.is_empty() || neg.is_empty() {
                    continue;
                }
                let widen = |set: &[usize]| -> Vec<Vec<f64>> {
                    set.iter()
                        .map(|&r| vectors[r].iter().map(|&v| f64::from(v)).collect())
                        .collect()
                };
                let ranked = mine_hard_negatives(&widen(&pos), &widen(&neg), options.hard_k)?;
                selected.extend(
                    neg.iter()
                        .enumerate()
                        .filter_map(|(i, r)| ranked.contains(&i).then_some(*r)),
                );
            }
        }

        // Projection supervision. De-duplicate masked templates so repeating a
        // sentence for many IDs does not multiply its statistical weight.
        let projection = if options.project {
            let pairs: Vec<(String, usize)> = match &options.projection_pairs {
                Some(pairs) => pairs.clone(),
                None => options
                    .aliases
                    .iter()
                    .flat_map(|(i, group)| group.iter().map(move |a| (a.clone(), *i)))
                    .collect(),
            };
            let mut dedup: Vec<(String, String)> = Vec::new();
            let mut seen: HashSet<(String, String)> = HashSet::new();
            for (text, owner) in pairs {
                if owner >= prompts.len() {
                    return Err("invalid owner in projection_pairs".into());
                }
                let (key, words) = split(&text);
                let (target_key, target) = split(prompts[owner]);
                if key != target_key || words.is_empty() {
                    return Err("projection pairs must preserve numeric identifiers".into());
                }
                if seen.insert((words.clone(), target.clone())) {
                    dedup.push((words, target));
                }
            }
            if dedup.is_empty() {
                None
            } else {
                let sources: Vec<&str> = dedup.iter().map(|(a, _)| a.as_str()).collect();
                let targets: Vec<&str> = dedup.iter().map(|(_, b)| b.as_str()).collect();
                let widen = |rows: Vec<Vec<f32>>| -> Vec<Vec<f64>> {
                    rows.into_iter()
                        .map(|r| r.into_iter().map(f64::from).collect())
                        .collect()
                };
                Some(SemanticProjection::fit(
                    &widen(vectors_from(encoder, &sources)?),
                    &widen(vectors_from(encoder, &targets)?),
                    options.ridge,
                )?)
            }
        } else {
            None
        };

        let selected_vectors: Vec<Vec<f32>> =
            selected.iter().map(|&r| vectors[r].clone()).collect();
        let projected = match &projection {
            Some(p) => {
                let wide: Vec<Vec<f64>> = selected_vectors
                    .iter()
                    .map(|r| r.iter().map(|&v| f64::from(v)).collect())
                    .collect();
                p.apply(&wide)?
            }
            None => selected_vectors.clone(),
        };

        let mut index = Self {
            encoder,
            canonical_count: prompts.len(),
            row_keys: selected.iter().map(|&r| rows[r].key.clone()).collect(),
            canonical: options
                .preserve_canonical
                .then(|| prompts.iter().map(|p| normalize(p)).collect()),
            scopes: scopes.to_vec(),
            buckets: HashMap::new(),
            bucket_order: Vec::new(),
            owner_of: selected.iter().map(|&r| rows[r].owner).collect(),
            vectors: selected_vectors,
            projected,
            forms: selected.iter().map(|&r| forms[r].clone()).collect(),
            lex: Vec::new(),
            projection,
            schema: HashMap::new(),
            dim: vectors.first().map_or(0, Vec::len),
        };
        index.lex = index.forms.iter().map(|f| shingles(f)).collect();
        for (i, row) in selected.iter().enumerate() {
            let key = &rows[*row].key;
            if !index.buckets.contains_key(key) {
                index.bucket_order.push(key.clone());
                index.buckets.insert(key.clone(), Vec::new());
            }
            index.buckets.get_mut(key).unwrap().push(i);
        }
        index.build_schema();
        Ok(index)
    }

    /// Only compare signatures where all eligible records share one schema.
    /// Mixed schemas cannot compare a negative against a single reference.
    fn build_schema(&mut self) {
        if !self.scopes.iter().any(|s| s.mismatch_penalty > 0.) {
            return;
        }
        for key in self.bucket_order.clone() {
            let Some(rows) = self.buckets.get(&key) else {
                continue;
            };
            let mut schema_scope: Option<usize> = None;
            let mut mixed = false;
            for &row in rows {
                if self.owner_of[row] >= 0 {
                    let scope = self.owner_of[row] as usize;
                    if schema_scope.is_some_and(|s| s != scope) {
                        mixed = true;
                        break;
                    }
                    schema_scope = Some(scope);
                }
            }
            if mixed {
                continue;
            }
            let Some(scope) = schema_scope else {
                continue;
            };
            if self.scopes[scope].mismatch_penalty > 0. {
                let signatures = rows
                    .iter()
                    .map(|&row| {
                        self.scopes[scope]
                            .signature(&self.forms[row])
                            .map(|v| v as f32)
                    })
                    .collect();
                self.schema.insert(key, SchemaBucket { scope, signatures });
            }
        }
    }

    pub fn canonical_count(&self) -> usize {
        self.canonical_count
    }

    pub fn scopes(&self) -> &[Scope] {
        &self.scopes
    }

    pub fn projection(&self) -> Option<&SemanticProjection> {
        self.projection.as_ref()
    }

    /// An unambiguous exact normalized registration may bypass the learned
    /// threshold. Explicit vetoes still take precedence.
    pub fn trusted(&self, text: &str, owner: usize) -> bool {
        self.canonical
            .as_ref()
            .is_some_and(|c| c.get(owner) == Some(&normalize(text)))
    }

    /// Return eligible owner and semantic gate features per query. A veto
    /// cannot be overridden.
    pub fn candidates(
        &self,
        texts: &[&str],
    ) -> Result<Vec<Option<(usize, SemanticFeatures)>>, String> {
        let queries: Vec<(Vec<String>, String)> = texts.iter().map(|t| split(t)).collect();
        let mut unique: Vec<&str> = Vec::new();
        let mut encoded: HashMap<&str, usize> = HashMap::new();
        for (key, words) in &queries {
            if self.buckets.contains_key(key) && !words.is_empty() {
                let next = unique.len();
                if *encoded.entry(words.as_str()).or_insert(next) == next {
                    unique.push(words.as_str());
                }
            }
        }
        if unique.is_empty() {
            return Ok(vec![None; queries.len()]);
        }
        let raw = vectors_from(self.encoder, &unique)?;
        let projected = match &self.projection {
            Some(p) => {
                let wide: Vec<Vec<f64>> = raw
                    .iter()
                    .map(|r| r.iter().map(|&v| f64::from(v)).collect())
                    .collect();
                p.apply(&wide)?
            }
            None => raw.clone(),
        };
        let mut result = Vec::with_capacity(queries.len());
        for (text, (key, words)) in texts.iter().zip(&queries) {
            let Some(rows) = self.buckets.get(key) else {
                result.push(None);
                continue;
            };
            if words.is_empty() {
                result.push(None);
                continue;
            }
            let qi = encoded[words.as_str()];
            let (query_raw, query_proj) = (&raw[qi], &projected[qi]);
            let mut scores = Vec::with_capacity(rows.len());
            let mut cosines = Vec::with_capacity(rows.len());
            for &row in rows {
                let cos = clamp_dot(&self.vectors[row], query_raw);
                let proj = clamp_dot(&self.projected[row], query_proj);
                cosines.push(cos);
                scores.push(0.25 * f64::from(cos) + 0.75 * f64::from(proj));
            }
            if let Some(rule) = self.schema.get(key) {
                let signature: [f32; 4] =
                    self.scopes[rule.scope].signature(words).map(|v| v as f32);
                let penalty = self.scopes[rule.scope].mismatch_penalty;
                for (score, stored) in scores.iter_mut().zip(&rule.signatures) {
                    let errors: f32 = stored
                        .iter()
                        .zip(signature)
                        .map(|(&a, b)| (a - b).abs())
                        .sum();
                    *score = (*score - penalty * f64::from(errors)).max(-1.);
                }
            }
            let mut best = 0usize;
            for (i, &score) in scores.iter().enumerate() {
                if score > scores[best] {
                    best = i;
                }
            }
            let owner = self.owner_of[rows[best]];
            let top = scores[best];
            let other = rows
                .iter()
                .zip(&scores)
                .filter(|&(row, _)| self.owner_of[*row] != owner)
                .map(|(_, score)| *score)
                .fold(-1f64, f64::max);
            let gap = top - other;
            if owner < 0 || top <= 0. || gap <= 1e-7 {
                result.push(None);
                continue;
            }
            let scope = &self.scopes[owner as usize];
            if contains(words, &scope.exclude) || contains(&focus(words), &scope.conflicts) {
                result.push(None);
                continue;
            }
            let neg_top = rows
                .iter()
                .zip(&scores)
                .filter(|&(row, _)| self.owner_of[*row] < 0)
                .map(|(_, score)| *score)
                .fold(-1f64, f64::max);
            let has_negative = rows.iter().any(|&row| self.owner_of[row] < 0);
            let query_lex = shingles(words);
            let mut overlap_best = 0f64;
            let mut mine_scores = Vec::new();
            for (i, &row) in rows.iter().enumerate() {
                if self.owner_of[row] == owner {
                    overlap_best = overlap_best.max(overlap(&query_lex, &self.lex[row]));
                    mine_scores.push(scores[i]);
                }
            }
            let mean = mine_scores.iter().sum::<f64>() / mine_scores.len() as f64;
            let variance = mine_scores
                .iter()
                .map(|s| (s - mean) * (s - mean))
                .sum::<f64>()
                / mine_scores.len() as f64;
            let [entity, relation, namespace] = scope.features(words);
            result.push(Some((
                owner as usize,
                [
                    1.,
                    top,
                    f64::from(cosines[best]),
                    gap,
                    neg_top,
                    top - neg_top,
                    (rows.len() as f64).ln_1p(),
                    overlap_best,
                    variance,
                    entity,
                    relation,
                    namespace,
                    f64::from(negates(text)),
                    f64::from(has_negative),
                ],
            )));
        }
        Ok(result)
    }

    /// Return a canonical prompt index or None for each query.
    pub fn match_many(
        &self,
        texts: &[&str],
        threshold: f64,
        margin: f64,
        gate: Option<&SemanticGate>,
    ) -> Result<Vec<Option<usize>>, String> {
        if !(0. ..=1.).contains(&threshold) || !(0. ..=2.).contains(&margin) {
            return Err("invalid threshold or margin".into());
        }
        let pairs = self.candidates(texts)?;
        Ok(pairs
            .into_iter()
            .zip(texts)
            .map(|(pair, text)| match pair {
                None => None,
                Some((owner, features)) => {
                    if self.trusted(text, owner) {
                        return Some(owner);
                    }
                    let accept = gate
                        .map_or(features[1] >= threshold && features[3] > margin, |gate| {
                            gate.accepts(&features)
                        });
                    accept.then_some(owner)
                }
            })
            .collect())
    }

    pub fn match_one(
        &self,
        text: &str,
        threshold: f64,
        margin: f64,
        gate: Option<&SemanticGate>,
    ) -> Result<Option<usize>, String> {
        Ok(self.match_many(&[text], threshold, margin, gate)?.remove(0))
    }
}

fn clamp_dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| x * y)
        .sum::<f32>()
        .clamp(-1., 1.)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_tools_match_upstream_semantics() {
        assert_eq!(normalize("ＢＡＤＧＥ ００７"), "badge 007");
        // 'rent' must not match inside 'current'.
        let scope = Scope::new(&[], &[], &[], &["rent", "lab"], &[], 0.).unwrap();
        assert!(!contains("current badge 007", &scope.exclude));
        assert!(contains("pay the rent", &scope.exclude));
        assert_eq!(focus("badge color, not door color"), "badge color");
        assert_eq!(focus("007 ドアではなくバッジの色"), "バッジの色");
        assert_eq!(focus("not the badge color room 007, is it"), "is it");
        assert_eq!(focus("007 バッジではなくドアの色"), "ドアの色");
        let s = shingles("ab c");
        assert_eq!(s.len(), 2);
        let lone = shingles("x");
        assert_eq!(lone.len(), 1);
        assert_eq!(Scope::default().features("unseen"), [0.5, 0.5, 0.5]);
        assert!(Scope::new(&[], &[], &[], &[], &[], f64::NAN).is_err());
        assert!(Scope::new(&["ok", " "], &[], &[], &[], &[], 0.).is_err());
    }
}
