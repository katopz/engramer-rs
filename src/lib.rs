#![doc = include_str!("../README.md")]
//! Sparse additive next-token memory. Token IDs are local to one vocabulary.
use std::collections::HashMap;
type Row = Vec<(u32, f32)>;
type Counts = HashMap<Vec<u32>, Histogram>;

// Most suffixes have one distinct continuation, even after many observations.
// Allocate a hash table only when a second distinct target arrives.
enum Histogram {
    One(u32, u64),
    #[expect(
        clippy::box_collection,
        reason = "keep the singleton variant compact in the outer hash table"
    )]
    Many(Box<HashMap<u32, u64>>),
}
impl Histogram {
    fn add_count(&mut self, token: u32, n: u64) {
        match self {
            Self::One(id, count) if *id == token => *count += n,
            Self::One(id, count) => {
                *self = Self::Many(Box::new(HashMap::from([(*id, *count), (token, n)])))
            }
            Self::Many(counts) => *counts.entry(token).or_default() += n,
        }
    }
    fn entries(&self) -> impl Iterator<Item = (u32, u64)> + '_ {
        let (single, many) = match self {
            Self::One(id, n) => (Some((*id, *n)), None),
            Self::Many(map) => (None, Some(map.iter())),
        };
        single
            .into_iter()
            .chain(many.into_iter().flatten().map(|(&t, &n)| (t, n)))
    }
    fn total(&self) -> u64 {
        match self {
            Self::One(_, n) => *n,
            Self::Many(map) => map.values().sum(),
        }
    }
}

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
    tables: Tables,
}

enum Tables {
    Orders(Vec<Table>),
    #[cfg(feature = "turso-refresh")]
    Shared(turso_store::Shards),
}
impl Tables {
    fn iter(&self) -> impl Iterator<Item = &Table> {
        let len = match self {
            Self::Orders(v) => v.len(),
            #[cfg(feature = "turso-refresh")]
            Self::Shared(v) => v.len(),
        };
        (0..len).map(|i| match self {
            Self::Orders(v) => &v[i],
            #[cfg(feature = "turso-refresh")]
            Self::Shared(v) => &*v[i],
        })
    }
}
// Each table owns a contiguous correction buffer. The index stores only
// nonempty ranges, preserving fallback through uninformative contexts.
struct Table {
    #[cfg(any(feature = "ram-short", feature = "turso-short"))]
    short: short::ShortIndex,
    index: HashMap<Vec<u32>, std::ops::Range<usize>>,
    values: Row,
}
impl Table {
    fn with_capacity(n: usize) -> Self {
        Self {
            #[cfg(any(feature = "ram-short", feature = "turso-short"))]
            short: Default::default(),
            index: HashMap::with_capacity(n),
            values: Vec::with_capacity(n),
        }
    }
}
impl Memory {
    #[cfg(any(feature = "disk", feature = "tensors"))]
    fn rows(&self) -> impl Iterator<Item = (&Vec<u32>, &[(u32, f32)])> {
        self.tables
            .iter()
            .flat_map(|t| t.index.iter().map(|(k, r)| (k, &t.values[r.clone()])))
    }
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
                    match self.counts.get_mut(key) {
                        Some(row) => row.add_count(doc[end], 1),
                        None => {
                            self.counts
                                .insert(key.to_vec(), Histogram::One(doc[end], 1));
                        }
                    }
                }
            }
        }
        Ok(())
    }
    pub fn snapshot(&self) -> Result<Memory, String> {
        self.build(|_| Ok(None))
    }
    /// Score each retained suffix in isolation with a frozen model.
    pub fn with_reference(
        &self,
        mut score: impl FnMut(&[u32]) -> Result<Vec<f64>, String>,
    ) -> Result<Memory, String> {
        self.build(|k| score(k).map(Some))
    }
    fn build(
        &self,
        score: impl FnMut(&[u32]) -> Result<Option<Vec<f64>>, String>,
    ) -> Result<Memory, String> {
        let table = compile(
            self.config,
            self.counts.iter().map(|(key, h)| (key.as_slice(), h)),
            score,
        )?;
        Ok(Memory {
            config: self.config,
            tables: Tables::Orders(vec![table]),
        })
    }
}

fn compile<K: Into<Vec<u32>> + AsRef<[u32]>, H: std::borrow::Borrow<Histogram>>(
    c: Config,
    counts: impl ExactSizeIterator<Item = (K, H)>,
    mut score: impl FnMut(&[u32]) -> Result<Option<Vec<f64>>, String>,
) -> Result<Table, String> {
    let mut table = Table::with_capacity(counts.len());
    let mut any = false;
    // Evaluate once using the general solver, including high-penalty zero filtering.
    let weight = uniform(&[(0, 1.0)], c).first().map(|p| p.1);
    let mut f = Vec::new();
    for (key, h) in counts {
        let hist = h.borrow();
        let total = hist.total();
        if total < c.min_count {
            continue;
        }
        any = true;
        let start = table.values.len();
        match (hist, score(key.as_ref())?) {
            (Histogram::One(token, _), None) => {
                if let Some(w) = weight {
                    table.values.push((*token, w))
                }
            }
            (_, reference) => {
                f.clear();
                f.extend(hist.entries().map(|(t, n)| (t, n as f64 / total as f64)));
                f.sort_unstable_by_key(|p| p.0);
                match reference {
                    None => uniform_into(&f, c, &mut table.values),
                    Some(z) => table.values.extend(residual(&f, c, z)?),
                }
            }
        }
        if table.values.len() > start {
            table.index.insert(key.into(), start..table.values.len());
        }
    }
    if !any {
        return Err("no contexts survived".into());
    }
    Ok(table)
}
fn fit_table(docs: &[Vec<u32>], config: Config) -> Result<Table, String> {
    let mut online = Online::new(config)?;
    let estimate = docs
        .iter()
        .map(|d| d.len().saturating_sub(config.min))
        .sum::<usize>();
    online.counts.reserve(estimate.min(65536));
    online.update(docs)?;
    compile(config, online.counts.into_iter(), |_| Ok(None))
}
impl Memory {
    pub fn fit(
        docs: &[Vec<u32>],
        vocab: u32,
        min: usize,
        max: usize,
        l1: f64,
    ) -> Result<Self, String> {
        Self::fit_with(docs, vocab, min, max, l1, 1)
    }
    /// The mass-balance fit at a caller-chosen count floor (`fit` is this
    /// with `min_count = 1`). Additive for the reflex i146 corrections
    /// lane: singleton contexts compile to a constant uniform-weight row,
    /// which is prior noise, not a correction.
    pub fn fit_with(
        docs: &[Vec<u32>],
        vocab: u32,
        min: usize,
        max: usize,
        l1: f64,
        min_count: u64,
    ) -> Result<Self, String> {
        let config = Config {
            vocab,
            min,
            max,
            l1,
            min_count,
        };
        config.validate()?;
        #[cfg(feature = "parallel-fit")]
        if (1..=3).contains(&(max - min))
            && docs
                .iter()
                .map(|doc| doc.len().saturating_sub(max))
                .sum::<usize>()
                >= 8192
            && std::thread::available_parallelism().is_ok_and(|n| n.get() > max - min)
        {
            // Every suffix length is independent. Collect in ascending order
            // so lookup needs no merge, locks, or thread-dependent reductions.
            let tables = std::thread::scope(|scope| -> Result<Vec<Table>, String> {
                let mut handles = Vec::with_capacity(max - min);
                for order in min + 1..=max {
                    handles.push(
                        std::thread::Builder::new()
                            .spawn_scoped(scope, move || {
                                fit_table(
                                    docs,
                                    Config {
                                        min: order,
                                        max: order,
                                        ..config
                                    },
                                )
                            })
                            .map_err(|e| e.to_string())?,
                    );
                }
                let mut tables = Vec::with_capacity(max - min + 1);
                tables.push(fit_table(docs, Config { max: min, ..config })?);
                for handle in handles {
                    tables.push(handle.join().map_err(|_| "fit worker panicked")??);
                }
                Ok(tables)
            })?;
            return Ok(Self {
                config,
                tables: Tables::Orders(tables),
            });
        }
        let tables = vec![fit_table(docs, config)?];
        Ok(Self {
            config,
            tables: Tables::Orders(tables),
        })
    }
    pub fn len(&self) -> usize {
        self.tables.iter().map(|t| t.index.len()).sum()
    }
    pub fn is_empty(&self) -> bool {
        self.tables.iter().all(|t| t.index.is_empty())
    }
    pub fn nnz(&self) -> usize {
        self.tables.iter().map(|t| t.values.len()).sum()
    }
    pub fn lookup(&self, ids: &[u32]) -> &[(u32, f32)] {
        #[cfg(feature = "ram-short")]
        if let Tables::Orders(tables) = &self.tables
            && let [table] = tables.as_slice()
            && let Some(row) = table.short_lookup(ids)
        {
            return row;
        }
        #[cfg(feature = "turso-short")]
        if let Tables::Shared(shards) = &self.tables {
            if ids.is_empty() {
                return &[];
            }
            let table = &shards[turso_store::shard(ids)];
            if let Some(row) = table.short_lookup(ids) {
                return row;
            }
        }
        for n in (self.config.min..=ids.len().min(self.config.max)).rev() {
            let key = &ids[ids.len() - n..];
            let table = match &self.tables {
                Tables::Orders(v) => &v[if v.len() == 1 { 0 } else { n - self.config.min }],
                #[cfg(feature = "turso-refresh")]
                Tables::Shared(v) => &*v[turso_store::shard(key)],
            };
            if let Some(range) = table.index.get(key) {
                return &table.values[range.clone()];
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
    let mut out = Vec::new();
    uniform_into(f, c, &mut out);
    out
}
fn uniform_into(f: &[(u32, f64)], c: Config, out: &mut Row) {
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
    out.extend(f.iter().filter_map(|&(t, x)| {
        let w = a.clamp(x - l, x + l).ln() - a.ln();
        (w.abs() >= 1e-12).then_some((t, w as f32))
    }));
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
pub mod semantic;
#[cfg(any(feature = "ram-short", feature = "turso-short"))]
mod short;

#[cfg(feature = "disk")]
pub mod disk;
#[cfg(feature = "tensors")]
pub mod tensors;

#[cfg(feature = "turso")]
pub mod turso_store;

pub mod generation;
fn scatter(row: &[(u32, f32)], scores: &mut [f32], strength: f32) {
    for &(t, w) in row {
        let base = scores[t as usize];
        let adjusted = base + strength * w;
        // Stay additive even when a very large residual overflows. Never
        // turn an existing -inf mask into a NaN or introduce an infinite
        // score.
        scores[t as usize] = if adjusted.is_finite() { adjusted } else { base };
    }
}
