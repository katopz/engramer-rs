//! Writer-local tracking. A cold load scans in storage order. A small
//! refresh reads only touched histograms and rebuilds their immutable shards.
use super::{Config, Counts, Histogram, Memory, Result, Table, TursoStore};
use crate::{Tables, uniform, uniform_into};
use std::{collections::HashSet, sync::Arc};

const SHARDS: usize = 256;
pub(crate) type Shards = Box<[Arc<Table>]>;

pub(crate) fn shard(key: &[u32]) -> usize {
    // A suffix and all its shorter backoffs use the same final token.
    let last = key[key.len() - 1];
    (last.wrapping_mul(0x9e37_79b9) >> 24) as usize
}

#[cfg(feature = "turso-short")]
#[derive(Clone)]
struct History {
    reversed: [u32; 3],
    ends: [[u32; 2]; 3],
}
#[cfg(feature = "turso-short")]
impl History {
    const EMPTY: Self = Self {
        reversed: [u32::MAX; 3],
        ends: [[0; 2]; 3],
    };
    fn slot(last: u32, len: usize) -> usize {
        (last.wrapping_mul(0x9e37_79b9) >> (24 - len.ilog2())) as usize & (len - 1)
    }
    fn build(table: &Table) -> Option<Box<[Self]>> {
        let len = table.index.len().min(128).next_power_of_two();
        let mut lanes = vec![Self::EMPTY; len];
        for (key, r) in &table.index {
            let lane = &mut lanes[Self::slot(key[key.len() - 1], len)];
            for (slot, &id) in lane.reversed.iter_mut().zip(key.iter().rev()) {
                if *slot != u32::MAX && *slot != id {
                    return None;
                }
                *slot = id;
            }
            lane.ends[key.len() - 1] = [r.start as u32, r.end as u32];
        }
        Some(lanes.into_boxed_slice())
    }
    fn lookup(&self, ids: &[u32]) -> std::ops::Range<usize> {
        let mut result = [0, 0];
        for (i, (&a, &b)) in self.reversed.iter().zip(ids.iter().rev()).enumerate() {
            if a != b {
                break;
            }
            if self.ends[i][1] != 0 {
                result = self.ends[i];
            }
        }
        result[0] as usize..result[1] as usize
    }
}

#[cfg(feature = "turso-short")]
#[derive(Default)]
pub(crate) struct ShortIndex(Option<Index>);

#[cfg(feature = "turso-short")]
enum Index {
    Direct(Box<[History]>),
    Packed(Box<[Packed]>),
}
#[cfg(feature = "turso-short")]
impl ShortIndex {
    fn build(table: &Table) -> Self {
        if table.index.is_empty()
            || table.values.len() > u32::MAX as usize
            || table.index.keys().any(|k| k.len() > 3)
        {
            return Self::default();
        }
        if let Some(rows) = History::build(table) {
            return Self(Some(Index::Direct(rows)));
        }
        Self(Packed::build(table).map(Index::Packed))
    }
}

// Three 21-bit nonzero digits encode the exact suffix including its length.
// Zero is reserved for an unused slot. A full probe window falls back to
// the authoritative table, including for keys omitted during construction.
#[cfg(feature = "turso-short")]
#[derive(Clone, Copy, Default)]
struct Packed {
    key: u64,
    start: u32,
    end: u32,
}
#[cfg(feature = "turso-short")]
impl Packed {
    const MAX_SLOTS: usize = 1024;
    fn pack(ids: &[u32]) -> Option<u64> {
        let mut key = 0u64;
        for &id in ids {
            if id >= (1 << 21) - 1 {
                return None;
            }
            key = (key << 21) | (u64::from(id) + 1);
        }
        Some(key)
    }
    fn probes(key: u64, len: usize) -> impl Iterator<Item = usize> {
        let hash = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let start = (hash >> (64 - len.ilog2())) as usize;
        (0..6.min(len)).map(move |i| (start + i) & (len - 1))
    }
    fn build(table: &Table) -> Option<Box<[Self]>> {
        let n = table.index.len();
        if n > Self::MAX_SLOTS {
            return None;
        }
        let len = (2 * n).next_power_of_two().min(Self::MAX_SLOTS);
        let mut lanes = vec![Self::default(); len];
        for (ids, r) in &table.index {
            let key = Self::pack(ids)?;
            for i in Self::probes(key, len) {
                if lanes[i].key == 0 {
                    lanes[i] = Self {
                        key,
                        start: r.start as u32,
                        end: r.end as u32,
                    };
                    break;
                }
            }
        }
        Some(lanes.into_boxed_slice())
    }
}

#[cfg(feature = "turso-short")]
impl Table {
    pub(crate) fn short_lookup(&self, ids: &[u32]) -> Option<&[(u32, f32)]> {
        let lanes = match self.short.0.as_ref()? {
            Index::Direct(rows) => {
                let row = &rows[History::slot(*ids.last()?, rows.len())];
                return Some(&self.values[row.lookup(ids)]);
            }
            Index::Packed(rows) => rows,
        };
        let ids = &ids[ids.len().saturating_sub(3)..];
        let key = Packed::pack(ids)?;
        'orders: for n in (1..=ids.len()).rev() {
            let suffix = key & ((1u64 << (21 * n)) - 1);
            for i in Packed::probes(suffix, lanes.len()) {
                let row = &lanes[i];
                if row.key == suffix {
                    return Some(&self.values[row.start as usize..row.end as usize]);
                }
                if row.key == 0 {
                    continue 'orders;
                }
            }
            return None;
        }
        Some(&[])
    }
}
fn publish(table: Table) -> Arc<Table> {
    #[cfg(feature = "turso-short")]
    let table = Table {
        short: ShortIndex::build(&table),
        ..table
    };
    Arc::new(table)
}

pub(super) struct Cache {
    published: Arc<Memory>,
    dirty: HashSet<Vec<u32>>,
}

impl Cache {
    pub(super) fn track(&mut self, counts: Counts) -> bool {
        // Cap the change set even if callers never ask for another refresh.
        for key in counts.into_keys() {
            self.dirty.insert(key);
            if self.dirty.len() > 1024 {
                return false;
            }
        }
        true
    }
}

struct Fit {
    config: Config,
    singleton: Option<f32>,
    freq: Vec<(u32, f64)>,
}
impl Fit {
    fn new(config: Config) -> Self {
        let singleton = uniform(&[(0, 1.)], config).first().map(|p| p.1);
        Self {
            config,
            singleton,
            freq: Vec::new(),
        }
    }
    fn append(&mut self, hist: &Histogram, values: &mut crate::Row) -> Result<()> {
        let total = hist
            .entries()
            .try_fold(0u64, |sum, (_, n)| sum.checked_add(n))
            .ok_or("stored count overflow")?;
        if total < self.config.min_count {
            return Ok(());
        }
        match hist {
            Histogram::One(token, _) => {
                if let Some(w) = self.singleton {
                    values.push((*token, w));
                }
            }
            Histogram::Many(_) => {
                self.freq.clear();
                self.freq
                    .extend(hist.entries().map(|(t, n)| (t, n as f64 / total as f64)));
                self.freq.sort_unstable_by_key(|p| p.0);
                uniform_into(&self.freq, self.config, values);
            }
        }
        Ok(())
    }
}

impl TursoStore {
    /// Refresh through the single writer that owns the cache. Independent
    /// writers are unsupported. Reopen or invalidate after external changes.
    pub async fn refresh(&mut self) -> Result<Arc<Memory>> {
        let shards = match &self.cache {
            Some(c) if c.dirty.is_empty() => return Ok(Arc::clone(&c.published)),
            Some(c) => self.patch(c).await?,
            None => self.stream().await?,
        };
        let published = Arc::new(Memory {
            config: self.config,
            tables: Tables::Shared(shards),
        });
        self.cache = Some(Cache {
            published: Arc::clone(&published),
            dirty: HashSet::new(),
        });
        Ok(published)
    }

    /// Release the writer's reference. Existing readers keep their snapshot.
    pub fn invalidate(&mut self) {
        self.cache = None;
    }

    async fn stream(&self) -> Result<Shards> {
        let mut tables: Vec<_> = (0..SHARDS).map(|_| Table::with_capacity(0)).collect();
        // Before publication each range.start is an ordinal in scratch.
        // Reuse the final key index instead of building a second hash map.
        let mut scratch = Vec::new();
        self.scan(|key, id, n| {
            let table = &mut tables[shard(key)];
            match table.index.entry(std::mem::take(key)) {
                std::collections::hash_map::Entry::Vacant(slot) => {
                    let i = scratch.len();
                    slot.insert(i..i);
                    scratch.push(Histogram::One(id, n));
                }
                std::collections::hash_map::Entry::Occupied(slot) => {
                    scratch[slot.get().start].add_count(id, n);
                }
            }
        })
        .await?;
        let mut fit = Fit::new(self.config);
        for table in &mut tables {
            table.values.reserve(table.index.len());
            for range in table.index.values_mut() {
                let start = table.values.len();
                fit.append(&scratch[range.start], &mut table.values)?;
                *range = start..table.values.len();
            }
            table.index.retain(|_, range| range.start < range.end);
        }
        Ok(tables.into_iter().map(publish).collect())
    }

    async fn patch(&self, cache: &Cache) -> Result<Shards> {
        let Tables::Shared(old) = &cache.published.tables else {
            unreachable!("only shared tables enter cache")
        };
        let mut next = old.clone();
        let mut changed: Vec<Vec<&[u32]>> = (0..SHARDS).map(|_| Vec::new()).collect();
        for key in &cache.dirty {
            changed[shard(key)].push(key);
        }
        let mut stmt = self
            .conn
            .prepare_cached("SELECT token,n FROM counts WHERE key=?")
            .await?;
        let mut fit = Fit::new(self.config);
        let mut bytes = Vec::new();
        for (i, keys) in changed.into_iter().enumerate() {
            if keys.is_empty() {
                continue;
            }
            let mut table = Table::with_capacity(old[i].index.len() + keys.len());
            for (key, range) in &old[i].index {
                if !cache.dirty.contains(key) {
                    let start = table.values.len();
                    table
                        .values
                        .extend_from_slice(&old[i].values[range.clone()]);
                    table.index.insert(key.clone(), start..table.values.len());
                }
            }
            for key in keys {
                bytes.clear();
                bytes.extend(key.iter().flat_map(|id| id.to_le_bytes()));
                let mut rows = stmt.query([bytes.as_slice()]).await?;
                let mut hist: Option<Histogram> = None;
                while let Some(row) = rows.next().await? {
                    let id = u32::try_from(row.get::<i64>(0)?)?;
                    let n = u64::try_from(row.get::<i64>(1)?)?;
                    if id >= self.config.vocab || n == 0 {
                        return Err("invalid stored transition".into());
                    }
                    match &mut hist {
                        Some(h) => h.add_count(id, n),
                        None => hist = Some(Histogram::One(id, n)),
                    }
                }
                let start = table.values.len();
                fit.append(&hist.ok_or("missing updated suffix")?, &mut table.values)?;
                if table.values.len() > start {
                    table.index.insert(key.to_vec(), start..table.values.len());
                }
            }
            next[i] = publish(table);
        }
        Ok(next)
    }
}

#[cfg(all(test, feature = "turso-short"))]
mod tests {
    use super::*;

    #[test]
    fn slot_bounds_and_conflicting_histories() {
        let mut table = Table::with_capacity(1024);
        assert!(ShortIndex::build(&table).0.is_none());
        for id in 0..1023 {
            table.index.insert(vec![id, 17], 0..1);
        }
        table.index.insert(vec![17], 0..1);
        table.values.push((1, 0.5));
        table.short = ShortIndex::build(&table);
        assert!(matches!(&table.short.0, Some(Index::Packed(rows)) if rows.len()==1024));
        assert_eq!(std::mem::size_of::<Packed>(), 16);
        for id in 0..1023 {
            if let Some(row) = table.short_lookup(&[id, 17]) {
                assert_eq!(row, table.values);
            }
        }
        table.index.insert(vec![2, 3, 5], 0..1);
        assert!(ShortIndex::build(&table).0.is_none());
        table.index.clear();
        table.index.insert(vec![2, 3, 4, 5], 0..1);
        assert!(ShortIndex::build(&table).0.is_none());
    }

    #[test]
    fn saturated_window_cannot_hide_a_longer_match() {
        let mut table = Table::with_capacity(8);
        let keys: Vec<_> = (0..1000u32)
            .map(|i| vec![i, 1])
            .filter(|ids| Packed::probes(Packed::pack(ids).unwrap(), 16).next() == Some(0))
            .take(7)
            .collect();
        assert_eq!(keys.len(), 7);
        for (i, key) in keys.iter().enumerate() {
            table.index.insert(key.clone(), i..i + 1);
            table.values.push((i as u32, 1.0));
        }
        table.index.insert(vec![1], 7..8);
        table.values.push((99, 0.5));
        table.short = ShortIndex::build(&table);
        let mut misses = 0;
        for (i, key) in keys.iter().enumerate() {
            match table.short_lookup(key) {
                Some(row) => assert_eq!(row, &table.values[i..i + 1]),
                None => misses += 1,
            }
        }
        assert!(misses > 0);
        assert!(table.short_lookup(&[u32::MAX, 1]).is_none());
        assert_eq!(Packed::pack(&[(1 << 21) - 2; 3]), Some(i64::MAX as u64));
        assert!(Packed::pack(&[(1 << 21) - 1]).is_none());
    }

    #[test]
    fn missing_intermediate_order_and_empty_slot() {
        let mut table = Table::with_capacity(2);
        table.index.insert(vec![1, 2, 3], 0..1);
        table.index.insert(vec![3], 1..2);
        table.values.extend([(11, 0.4), (12, 0.6)]);
        table.short = ShortIndex::build(&table);
        assert_eq!(table.short_lookup(&[0, 1, 2, 3]), Some(&table.values[..1]));
        assert_eq!(table.short_lookup(&[9, 2, 3]), Some(&table.values[1..]));
        assert_eq!(table.short_lookup(&[1, 2, 4]), Some(&[][..]));
    }
}
