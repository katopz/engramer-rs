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

// A slot is exact only if every indexed key in it is a suffix of one
// history. Conflicting histories always take the ordinary hash path.
#[cfg(feature = "turso-short")]
#[derive(Clone)]
pub(crate) struct Lane {
    reversed: [u32; 3],
    ends: [[u32; 2]; 3],
}
#[cfg(feature = "turso-short")]
impl Lane {
    const EMPTY: Self = Self {
        reversed: [u32::MAX; 3],
        ends: [[0; 2]; 3],
    };
    fn slot(last: u32, len: usize) -> usize {
        (last.wrapping_mul(0x9e37_79b9) >> (24 - len.ilog2())) as usize & (len - 1)
    }
    fn build(table: &Table) -> Box<[Self]> {
        if table.index.is_empty()
            || table.values.len() > u32::MAX as usize
            || table.index.keys().any(|k| k.len() > 3)
        {
            return Box::default();
        }
        let len = table.index.len().min(128).next_power_of_two();
        let mut lanes = vec![Self::EMPTY; len];
        for (key, r) in &table.index {
            let lane = &mut lanes[Self::slot(key[key.len() - 1], len)];
            for (slot, &id) in lane.reversed.iter_mut().zip(key.iter().rev()) {
                if *slot != u32::MAX && *slot != id {
                    // A reversed range cannot be a published correction.
                    lane.ends[0] = [1, 0];
                    break;
                }
                *slot = id;
            }
            if lane.ends[0] != [1, 0] {
                lane.ends[key.len() - 1] = [r.start as u32, r.end as u32];
            }
        }
        lanes.into_boxed_slice()
    }
}

#[cfg(feature = "turso-short")]
impl Table {
    pub(crate) fn short_lookup(&self, last: u32, ids: &[u32]) -> Option<&[(u32, f32)]> {
        if self.lanes.is_empty() {
            return None;
        }
        let lane = &self.lanes[Lane::slot(last, self.lanes.len())];
        if lane.ends[0] == [1, 0] {
            return None;
        }
        let mut result = [0, 0];
        for (i, (&a, &b)) in lane.reversed.iter().zip(ids.iter().rev()).enumerate() {
            if a != b {
                break;
            }
            if lane.ends[i][1] != 0 {
                result = lane.ends[i];
            }
        }
        Some(&self.values[result[0] as usize..result[1] as usize])
    }
}
fn publish(table: Table) -> Arc<Table> {
    #[cfg(feature = "turso-short")]
    let table = Table {
        lanes: Lane::build(&table),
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
        assert!(Lane::build(&table).is_empty());
        for id in 0..1024 {
            table.index.insert(vec![id, 17], 0..1);
        }
        table.index.insert(vec![17], 0..1);
        table.values.push((1, 0.5));
        table.lanes = Lane::build(&table);
        assert_eq!(table.lanes.len(), 128);
        assert_eq!(std::mem::size_of::<Lane>(), 36);
        assert!(table.short_lookup(17, &[1, 17]).is_none());
        table.index.insert(vec![2, 3, 4, 5], 0..1);
        assert!(Lane::build(&table).is_empty());
    }

    #[test]
    fn missing_intermediate_order_and_empty_slot() {
        let mut table = Table::with_capacity(2);
        table.index.insert(vec![1, 2, 3], 0..1);
        table.index.insert(vec![3], 1..2);
        table.values.extend([(11, 0.4), (12, 0.6)]);
        table.lanes = Lane::build(&table);
        assert_eq!(
            table.short_lookup(3, &[0, 1, 2, 3]),
            Some(&table.values[..1])
        );
        assert_eq!(table.short_lookup(3, &[9, 2, 3]), Some(&table.values[1..]));
        assert_eq!(table.short_lookup(4, &[1, 2, 4]), Some(&[][..]));
    }
}
