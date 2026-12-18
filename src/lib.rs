#![doc = include_str!("../README.md")]
//! Sparse additive next-token memory. Token IDs are local to one vocabulary.
use std::collections::HashMap;
type Row = Vec<(u32, f32)>;
type Counts = HashMap<Vec<u32>, HashMap<u32, u64>>;
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub vocab: u32,
    pub min: usize,
    pub max: usize,
    pub l1: f64,
    pub min_count: u64,
}
impl Config {
    fn validate(self) -> Result<(), String> {
        if !(2..=i32::MAX as u32).contains(&self.vocab)
            || self.min == 0
            || self.min > self.max
            || self.min_count == 0
            || !(self.l1 / (self.vocab as f64) > 0. && self.l1 < 1.)
        {
            return Err("invalid vocabulary, suffix orders, count or penalty".into());
        }
        Ok(())
    }
}
pub struct Memory {
    config: Config,
    rows: HashMap<Vec<u32>, Row>,
}
/// Retain counts for incremental updates. Each document starts with an empty prefix.
pub struct Online {
    config: Config,
    counts: Counts,
}
impl Online {
    pub fn new(config: Config) -> Result<Self, String> {
        config.validate()?;
        Ok(Self {
            config,
            counts: Counts::new(),
        })
    }
    pub fn update(&mut self, docs: &[Vec<u32>]) -> Result<(), String> {
        let c = self.config;
        if docs.iter().flatten().any(|&id| id >= c.vocab) {
            return Err("token outside vocabulary".into());
        }
        for doc in docs {
            for end in c.min..doc.len() {
                for n in c.min..=end.min(c.max) {
                    let key = &doc[end - n..end];
                    let row = match self.counts.get_mut(key) {
                        Some(r) => r,
                        None => self.counts.entry(key.to_vec()).or_default(),
                    };
                    *row.entry(doc[end]).or_default() += 1;
                }
            }
        }
        Ok(())
    }
    pub fn snapshot(&self) -> Result<Memory, String> {
        self.build(|_, _| Ok(None))
    }
    /// Score each retained suffix in isolation with a frozen model.
    pub fn with_reference(
        &self,
        mut score: impl FnMut(&[u32]) -> Result<Vec<f64>, String>,
    ) -> Result<Memory, String> {
        self.build(|k, _| score(k).map(Some))
    }
    fn build(
        &self,
        mut score: impl FnMut(&[u32], usize) -> Result<Option<Vec<f64>>, String>,
    ) -> Result<Memory, String> {
        let c = self.config;
        let mut rows = HashMap::with_capacity(self.counts.len());
        let mut any = false;
        for (key, hist) in &self.counts {
            let total: u64 = hist.values().sum();
            if total < c.min_count {
                continue;
            }
            any = true;
            let mut f: Vec<_> = hist
                .iter()
                .map(|(&t, &v)| (t, v as f64 / total as f64))
                .collect();
            f.sort_unstable_by_key(|p| p.0);
            let row = match score(key, f.len())? {
                None => uniform(&f, c),
                Some(z) => residual(&f, c, z)?,
            };
            if !row.is_empty() {
                rows.insert(key.clone(), row);
            }
        }
        if !any {
            return Err("no contexts survived".into());
        }
        Ok(Memory { config: c, rows })
    }
}
impl Memory {
    pub fn fit(
        docs: &[Vec<u32>],
        vocab: u32,
        min: usize,
        max: usize,
        l1: f64,
    ) -> Result<Self, String> {
        let mut online = Online::new(Config {
            vocab,
            min,
            max,
            l1,
            min_count: 1,
        })?;
        online.update(docs)?;
        online.snapshot()
    }
    pub fn len(&self) -> usize {
        self.rows.len()
    }
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
    pub fn nnz(&self) -> usize {
        self.rows.values().map(Vec::len).sum()
    }
    pub fn lookup(&self, ids: &[u32]) -> &[(u32, f32)] {
        for n in (self.config.min..=ids.len().min(self.config.max)).rev() {
            if let Some(row) = self.rows.get(&ids[ids.len() - n..]) {
                return row;
            }
        }
        &[]
    }
    pub fn apply(&self, ids: &[u32], scores: &mut [f32], strength: f32) -> Result<(), String> {
        if scores.len() < self.config.vocab as usize || !strength.is_finite() || strength < 0. {
            return Err("invalid vocabulary or strength".into());
        }
        scatter(self.lookup(ids), scores, strength);
        Ok(())
    }
}
fn uniform(f: &[(u32, f64)], c: Config) -> Row {
    let l = c.l1;
    let v = c.vocab as usize;
    // Try the active set with every positive lower bound tight.
    let free = v - f.iter().filter(|p| p.1 > l).count();
    let mut a = f.iter().map(|p| p.1.min(l)).sum::<f64>() / free.max(1) as f64;
    if free == 0 || f.iter().any(|&(_, x)| (x > l && x - l < a) || x + l < a) {
        let (mut lo, mut hi) = (l / v as f64, 1.0_f64);
        for _ in 0..52 {
            let m = lo.sqrt() * hi.sqrt();
            let mass = (v - f.len()) as f64 * m
                + f.iter().map(|&(_, x)| m.clamp(x - l, x + l)).sum::<f64>();
            if mass < 1. { lo = m } else { hi = m }
        }
        a = hi;
    }
    f.iter()
        .filter_map(|&(t, x)| {
            let w = a.clamp(x - l, x + l).ln() - a.ln();
            (w.abs() >= 1e-12).then_some((t, w as f32))
        })
        .collect()
}
fn residual(f: &[(u32, f64)], c: Config, mut z: Vec<f64>) -> Result<Row, String> {
    if z.len() != c.vocab as usize || z.iter().any(|x| !x.is_finite()) {
        return Err("invalid reference".into());
    }
    let peak = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for x in &mut z {
        *x -= peak;
    }
    let mut hi = 40. - z.iter().copied().fold(0., f64::min);
    let mut lo = -40. - (z.len() as f64).ln();
    let bounds: Vec<_> = f
        .iter()
        .map(|&(t, x)| {
            let b = std::mem::replace(&mut z[t as usize], f64::NEG_INFINITY);
            (t, b, (x - c.l1).max(0.).ln(), (x + c.l1).ln())
        })
        .collect();
    let outside = z.into_iter().fold(f64::NEG_INFINITY, |a, b| {
        if b == f64::NEG_INFINITY {
            a
        } else {
            a.max(b) + (-(a - b).abs()).exp().ln_1p()
        }
    });
    for _ in 0..64 {
        let m = lo.midpoint(hi);
        let mass = (outside + m).exp()
            + bounds
                .iter()
                .map(|&(_, b, l, u)| (b + m).clamp(l, u).exp())
                .sum::<f64>();
        if mass < 1. { lo = m } else { hi = m }
    }
    let shift = lo.midpoint(hi);
    let mut row = Vec::new();
    for (t, b, l, u) in bounds {
        let w = (b + shift).clamp(l, u) - (b + shift);
        if !(w as f32).is_finite() {
            return Err("reference range too large".into());
        }
        if w.abs() >= 1e-10 {
            row.push((t, w as f32))
        }
    }
    Ok(row)
}

#[cfg(feature = "lora")]
pub mod lora;
pub mod routing;

#[cfg(feature = "disk")]
pub mod disk;
#[cfg(feature = "tensors")]
pub mod tensors;

pub mod generation;
fn scatter(row: &[(u32, f32)], scores: &mut [f32], strength: f32) {
    for &(t, w) in row {
        scores[t as usize] += strength * w;
    }
}
