//! First-token routing. Keep canonical token sequences in insertion order.
//! Supply NFKC case-folded text and a frozen embedding of the words returned
//! by `split`. Apply the selected canonical suffix once, then resume generation.

use std::collections::HashMap;

type Checked<T> = Result<T, &'static str>;
type Features = [f64; 5];

/// Fold full-width ASCII (U+FF01 through U+FF5E) to its ASCII equivalent.
/// The shared text fold behind `split` and `semantic::normalize`.
pub(crate) fn fold_width(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            '！'..='～' => char::from_u32(c as u32 - 0xfee0).unwrap(),
            _ => c,
        })
        .collect()
}

/// Split ordered ASCII decimal identifiers (leading zeros matter) and words.
/// Full-width ASCII is folded here. Transliterate other decimal scripts first.
pub fn split(text: &str) -> (Vec<String>, String) {
    let text = fold_width(text).to_lowercase();
    let mut numbers = Vec::new();
    let mut words = String::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if !c.is_ascii_digit() {
            words.push(c);
            continue;
        }
        let mut n = String::from(c);
        while let Some(&d) = chars.peek() {
            if d.is_ascii_digit()
                || (matches!(d, '.' | ',')
                    && chars.clone().nth(1).is_some_and(|x| x.is_ascii_digit()))
            {
                n.push(d);
                chars.next();
            } else {
                break;
            }
        }
        numbers.push(n);
        words.push(' ');
    }
    (
        numbers,
        words.split_whitespace().collect::<Vec<_>>().join(" "),
    )
}

struct Prototype {
    owner: Option<usize>,
    vector: Vec<f32>,
}

#[derive(Default)]
pub struct PromptIndex {
    keys: Vec<Vec<String>>,
    buckets: HashMap<Vec<String>, Vec<Prototype>>,
    dim: Option<usize>,
}

#[derive(Clone, Copy, Debug)]
pub struct Candidate {
    pub owner: usize,
    features: Features,
    has_competitor: bool,
}

impl Candidate {
    pub fn features(&self) -> Features {
        self.features
    }
    pub fn select(&self, threshold: f64, margin: f64) -> Checked<Option<usize>> {
        if !(0.0..=1.0).contains(&threshold) || !(0.0..=2.0).contains(&margin) {
            return Err("invalid threshold or margin");
        }
        Ok(
            (self.features[1] >= threshold && (!self.has_competitor || self.features[2] > margin))
                .then_some(self.owner),
        )
    }
}

impl PromptIndex {
    fn norm(&self, v: &[f32]) -> Checked<f32> {
        if v.is_empty() || self.dim.is_some_and(|n| n != v.len()) {
            return Err("invalid embedding dimension");
        }
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if !norm.is_finite() {
            return Err("nonfinite embedding norm");
        }
        Ok(norm.max(1e-12))
    }

    fn insert(
        &mut self,
        key: Vec<String>,
        words: &str,
        owner: Option<usize>,
        v: &[f32],
    ) -> Checked<()> {
        if words.is_empty() {
            return Err("prompt needs words");
        }
        let norm = self.norm(v)?;
        self.dim = Some(v.len());
        self.buckets.entry(key).or_default().push(Prototype {
            owner,
            vector: v.iter().map(|x| x / norm).collect(),
        });
        Ok(())
    }

    pub fn add(&mut self, text: &str, v: &[f32]) -> Checked<usize> {
        let (key, words) = split(text);
        let owner = self.keys.len();
        self.insert(key.clone(), &words, Some(owner), v)?;
        self.keys.push(key);
        Ok(owner)
    }

    pub fn alias(&mut self, owner: usize, text: &str, v: &[f32]) -> Checked<()> {
        let (key, words) = split(text);
        if self.keys.get(owner) != Some(&key) {
            return Err("invalid owner or changed identifiers");
        }
        self.insert(key, &words, Some(owner), v)
    }

    pub fn negative(&mut self, text: &str, v: &[f32]) -> Checked<()> {
        let (key, words) = split(text);
        self.insert(key, &words, None, v)
    }

    fn search(&self, text: &str, v: &[f32]) -> Checked<Option<Candidate>> {
        let (key, words) = split(text);
        let Some(rows) = self.buckets.get(&key) else {
            return Ok(None);
        };
        if words.is_empty() {
            return Ok(None);
        }
        let norm = self.norm(v)?;
        // Keep the best score from a distinct owner even when an alias wins.
        let mut best = f64::NEG_INFINITY;
        let mut other = f64::NEG_INFINITY;
        let mut winner = None;
        for row in rows {
            let score = row
                .vector
                .iter()
                .zip(v)
                .map(|(a, b)| a * (b / norm))
                .sum::<f32>()
                .clamp(-1., 1.) as f64;
            if score > best {
                if row.owner != winner {
                    other = best
                }
                winner = row.owner;
                best = score;
            } else if row.owner != winner {
                other = other.max(score)
            }
        }
        let competitor = other.max(-1.);
        Ok(winner.filter(|_| best > 0.).map(|owner| Candidate {
            owner,
            features: [
                1.,
                best,
                best - competitor,
                competitor,
                (rows.len() as f64).ln_1p(),
            ],
            has_competitor: other.is_finite(),
        }))
    }

    pub fn candidate(&self, text: &str, v: &[f32]) -> Checked<Option<Candidate>> {
        Ok(self.search(text, v)?.filter(|c| c.features[2] > 1e-7))
    }

    pub fn route(&self, text: &str, v: &[f32]) -> Checked<Option<usize>> {
        self.route_with(text, v, 0.73, 0.05)
    }

    pub fn route_with(
        &self,
        text: &str,
        v: &[f32],
        threshold: f64,
        margin: f64,
    ) -> Checked<Option<usize>> {
        match self.search(text, v)? {
            Some(c) => c.select(threshold, margin),
            None => Ok(None),
        }
    }
}

fn dot(a: Features, b: Features) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}
fn sigmoid(z: f64) -> f64 {
    1. / (1. + (-z).exp())
}

pub struct ConfidenceGate {
    weights: Features,
    threshold: f64,
}

impl ConfidenceGate {
    pub fn new(weights: Features, threshold: f64) -> Checked<Self> {
        if !weights.iter().all(|x| x.is_finite()) || !(threshold > 0. && threshold < 1.) {
            return Err("invalid gate");
        }
        Ok(Self { weights, threshold })
    }

    pub fn weights(&self) -> Features {
        self.weights
    }
    pub fn probability(&self, c: &Candidate) -> f64 {
        sigmoid(dot(c.features, self.weights))
    }
    pub fn select(&self, c: &Candidate) -> Option<usize> {
        (self.probability(c) >= self.threshold).then_some(c.owner)
    }

    /// Use held-out eligible candidates paired with expected owners.
    /// None marks out-of-scope queries. Upstream defaults are 0.01 and 0.5.
    pub fn fit(
        samples: &[(Candidate, Option<usize>)],
        ridge: f64,
        threshold: f64,
    ) -> Checked<Self> {
        if !ridge.is_finite() || ridge <= 0. {
            return Err("invalid ridge");
        }
        let correct = samples.iter().filter(|(c, y)| Some(c.owner) == *y).count();
        if correct == 0 || correct == samples.len() {
            return Err("need correct and incorrect routes");
        }
        let n = samples.len() as f64;
        let loss = |w: Features| {
            samples
                .iter()
                .map(|(c, y)| {
                    let z = dot(c.features, w) * if Some(c.owner) == *y { -1. } else { 1. };
                    z.max(0.) + (-z.abs()).exp().ln_1p()
                })
                .sum::<f64>()
                / n
                + 0.5 * ridge * dot(w, w)
        };
        let mut w = [0.; 5];
        for _ in 0..100 {
            let mut g = w.map(|x| x * ridge);
            let mut h = [[0.; 5]; 5];
            for (i, row) in h.iter_mut().enumerate() {
                row[i] = ridge
            }
            for (c, y) in samples {
                let x = c.features;
                let p = sigmoid(dot(x, w));
                let residual = p - f64::from(Some(c.owner) == *y);
                for (i, row) in h.iter_mut().enumerate() {
                    g[i] += x[i] * residual / n;
                    for (a, b) in row.iter_mut().zip(x) {
                        *a += x[i] * b * p * (1. - p) / n
                    }
                }
            }
            if dot(g, g) < 1e-18 {
                break;
            }
            // Positive ridge makes the Hessian positive definite.
            for k in 0..5 {
                let pivot = h[k][k];
                if pivot <= 0. || !pivot.is_finite() {
                    return Err("singular gate fit");
                }
                h[k] = h[k].map(|a| a / pivot);
                g[k] /= pivot;
                let pivot_row = h[k];
                for (i, row) in h.iter_mut().enumerate() {
                    if i == k {
                        continue;
                    }
                    let scale = row[k];
                    g[i] -= scale * g[k];
                    for (a, b) in row.iter_mut().zip(pivot_row) {
                        *a -= scale * b
                    }
                }
            }
            let old = loss(w);
            let mut scale = 1.;
            loop {
                let next = std::array::from_fn(|i| w[i] - scale * g[i]);
                if loss(next) <= old || scale <= 1e-8 {
                    w = next;
                    break;
                }
                scale *= 0.5;
            }
        }
        Self::new(w, threshold)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn aliases_and_rejections() {
        let mut idx = PromptIndex::default();
        let a = &[1., 0.];
        let b = &[0., 1.];
        idx.add("badge 007", a).unwrap();
        idx.alias(0, "pass 007", a).unwrap();
        assert!(idx.alias(0, "pass 7", a).is_err());
        idx.negative("rent 007", b).unwrap();
        assert_eq!(idx.route("card ００７", a), Ok(Some(0)));
        assert_eq!(idx.route("rent 007", b), Ok(None));
        assert_eq!(idx.route("pass 7", a), Ok(None));
        assert_eq!(idx.route("007", a), Ok(None));
        assert!(idx.route("pass 007", &[f32::NAN, 0.]).is_err());
        idx.add("color 007", a).unwrap();
        assert_eq!(idx.route("pass 007", a), Ok(None));
        assert_eq!(split("A1,002.3 B04").0, ["1,002.3", "04"]);
    }
    #[test]
    fn calibrated_rejection() {
        let mut idx = PromptIndex::default();
        idx.add("a", &[1., 0.]).unwrap();
        let a = idx.candidate("a", &[1., 0.]).unwrap().unwrap();
        let b = idx.candidate("b", &[0.1, 1.]).unwrap().unwrap();
        assert!(ConfidenceGate::fit(&[(a, None)], 0.01, 0.5).is_err());
        let gate = ConfidenceGate::fit(&[(a, Some(0)), (b, None)], 0.01, 0.5).unwrap();
        assert_eq!(gate.select(&a), Some(0));
        assert_eq!(gate.select(&b), None);
    }
}

#[cfg(feature = "tensors")]
mod persistence;
