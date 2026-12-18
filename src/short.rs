//! Exact optional lookup indexes. Correction buffers remain owned by the table.
use super::Table;

#[derive(Clone)]
struct History {
    reversed: [u32; 3],
    ends: [[u32; 2]; 3],
}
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
            if !(1..=3).contains(&key.len()) {
                return None;
            }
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

#[derive(Default)]
pub(crate) struct ShortIndex(Option<Index>);

enum Index {
    Direct(Box<[History]>),
    Packed(Box<[Packed]>),
}
impl ShortIndex {
    pub(crate) fn build(table: &Table, max_slots: usize) -> Self {
        if table.index.is_empty() || table.values.len() > u32::MAX as usize {
            return Self::default();
        }
        if table.index.len() <= 3 * 128
            && let Some(rows) = History::build(table)
        {
            return Self(Some(Index::Direct(rows)));
        }
        Self(Packed::build(table, max_slots).map(Index::Packed))
    }
}

// Three 21-bit nonzero digits encode the exact suffix including its length.
// Zero is reserved for an unused slot. A full probe window falls back to
// the authoritative table, including for keys omitted during construction.
#[derive(Clone, Copy, Default)]
struct Packed {
    key: u64,
    start: u32,
    end: u32,
}
impl Packed {
    fn pack(ids: &[u32]) -> Option<u64> {
        // Validate as we fill the index. Each ID needs a nonzero 21-bit
        // digit. Checking the maximum also catches the reserved top value.
        const MAX: u32 = (1 << 21) - 2;
        let digit = |id: u32| u64::from(id) + 1;
        match *ids {
            [a, b, c] if a.max(b).max(c) <= MAX => {
                Some((digit(a) << 42) | (digit(b) << 21) | digit(c))
            }
            [a, b] if a.max(b) <= MAX => Some((digit(a) << 21) | digit(b)),
            [a] if a <= MAX => Some(digit(a)),
            _ => None,
        }
    }
    fn probes(key: u64, len: usize) -> impl Iterator<Item = usize> {
        let hash = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let start = (hash >> (64 - len.ilog2())) as usize;
        (0..6.min(len)).map(move |i| (start + i) & (len - 1))
    }
    fn build(table: &Table, max_slots: usize) -> Option<Box<[Self]>> {
        let n = table.index.len();
        if n > max_slots {
            return None;
        }
        let len = (2 * n).next_power_of_two().min(max_slots);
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
#[cfg(feature = "ram-short")]
impl super::Memory {
    /// Index a single frozen RAM table for repeated short-context lookups.
    ///
    /// Returns true if an index is present. Repeated calls reuse it. Multi-order
    /// split tables, long keys and oversized inputs retain ordinary lookup.
    /// Extra slot storage is bounded by 4 MiB. Fitting and export are unchanged.
    pub fn prepare_short_index(&mut self) -> bool {
        let table = match &mut self.tables {
            super::Tables::Orders(tables) if tables.len() == 1 => &mut tables[0],
            _ => return false,
        };
        if table.short.0.is_none() {
            table.short = ShortIndex::build(table, 1 << 18);
        }
        table.short.0.is_some()
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_bounds_and_conflicting_histories() {
        let mut table = Table::with_capacity(1024);
        assert!(ShortIndex::build(&table, 1024).0.is_none());
        for id in 0..1023 {
            table.index.insert(vec![id, 17], 0..1);
        }
        table.index.insert(vec![17], 0..1);
        table.values.push((1, 0.5));
        table.short = ShortIndex::build(&table, 1024);
        assert!(matches!(&table.short.0, Some(Index::Packed(rows)) if rows.len()==1024));
        assert_eq!(std::mem::size_of::<Packed>(), 16);
        for id in 0..1023 {
            if let Some(row) = table.short_lookup(&[id, 17]) {
                assert_eq!(row, table.values);
            }
        }
        table.index.insert(vec![2, 3, 5], 0..1);
        assert!(ShortIndex::build(&table, 1024).0.is_none());
        table.index.clear();
        table.index.insert(vec![2, 3, 4, 5], 0..1);
        assert!(ShortIndex::build(&table, 1024).0.is_none());
    }

    #[test]
    fn invalid_width_never_publishes_a_partial_index() {
        for n in [1, 400] {
            for bad in [vec![], vec![1, 2, 3, 4]] {
                let mut table = Table::with_capacity(n);
                for i in 0..n {
                    table.index.insert(vec![i as u32], 0..1);
                }
                table.index.insert(bad, 0..1);
                assert!(ShortIndex::build(&table, 1024).0.is_none());
            }
        }
        let reserved = (1 << 21) - 1;
        for ids in [
            [reserved, 0, 0],
            [0, reserved, 0],
            [0, 0, reserved],
            [0, u32::MAX, 0],
        ] {
            assert!(Packed::pack(&ids).is_none());
        }
        assert_eq!(Packed::pack(&[0, 1, 2]), Some((1 << 42) | (2 << 21) | 3));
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
        table.short = ShortIndex::build(&table, 1024);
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
        table.short = ShortIndex::build(&table, 1024);
        assert_eq!(table.short_lookup(&[0, 1, 2, 3]), Some(&table.values[..1]));
        assert_eq!(table.short_lookup(&[9, 2, 3]), Some(&table.values[1..]));
        assert_eq!(table.short_lookup(&[1, 2, 4]), Some(&[][..]));
    }

    #[cfg(feature = "ram-short")]
    #[test]
    fn ram_index_reuses_values_and_rejects_long_keys() {
        let docs = [vec![1, 2, 3, 4, 1, 2, 3, 5]];
        let mut memory = crate::Memory::fit(&docs, 8, 1, 3, 0.001).unwrap();
        let key = [1, 2, 3];
        let ptr = memory.lookup(&key).as_ptr();
        let expected = memory.lookup(&key).to_vec();
        assert!(!expected.is_empty());
        for _ in 0..2 {
            assert!(memory.prepare_short_index());
            assert_eq!(memory.lookup(&key), expected);
            assert_eq!(memory.lookup(&key).as_ptr(), ptr);
            assert_eq!(memory.lookup(&[u32::MAX, 1, 2, 3]), expected);
            assert!(memory.lookup(&[]).is_empty());
        }
        let mut long = crate::Memory::fit(&docs, 8, 1, 4, 0.001).unwrap();
        let before = long.lookup(&[1, 2, 3, 4]).to_vec();
        assert!(!long.prepare_short_index());
        assert_eq!(long.lookup(&[1, 2, 3, 4]), before);
    }
}
