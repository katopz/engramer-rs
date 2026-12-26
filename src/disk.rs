//! Static and incremental Engramer SQLite snapshots. Use trusted directories and one reader per worker.
use super::*;
use rusqlite::{Connection, OpenFlags, OptionalExtension, params};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

type DiskResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;
const FILE: &str = "engramer.sqlite3";
const BUSY_TIMEOUT: Duration = Duration::from_secs(30);

fn sidecars(file: &Path) -> impl Iterator<Item = PathBuf> + '_ {
    ["-wal", "-shm", "-journal"].into_iter().map(move |suffix| {
        let mut name = file.as_os_str().to_owned();
        name.push(suffix);
        name.into()
    })
}
/// A leftover sidecar may belong to an earlier database at this path. SQLite
/// would attach it to the new one.
fn reject_sidecars(file: &Path) -> DiskResult<()> {
    match sidecars(file).find(|p| fs::symlink_metadata(p).is_ok()) {
        Some(found) => Err(format!("existing SQLite sidecar: {}", found.display()).into()),
        None => Ok(()),
    }
}
/// Readers and the writer block each other in a rollback journal, so never
/// fall back to one silently.
fn require_wal(conn: &Connection) -> DiskResult<()> {
    let mode: String = conn.query_row("PRAGMA journal_mode=WAL", [], |r| r.get(0))?;
    if !mode.eq_ignore_ascii_case("wal") {
        return Err("online memory requires SQLite WAL mode".into());
    }
    Ok(())
}
fn encode(ids: &[u32]) -> Vec<u8> {
    ids.iter().flat_map(|id| id.to_le_bytes()).collect()
}

fn initialize(tx: &Connection, c: Config, contexts: usize, nnz: usize) -> DiskResult<()> {
    tx.execute_batch("CREATE TABLE memory(key BLOB PRIMARY KEY, tokens BLOB NOT NULL, weights BLOB NOT NULL) WITHOUT ROWID;
            CREATE TABLE metadata(config TEXT, contexts INTEGER, nnz INTEGER);")?;

    let config = serde_json::json!({"vocab_size":c.vocab,"min_order":c.min,"max_order":c.max,"l1":c.l1,"min_count":c.min_count,"vocab_hash": null});
    tx.execute(
        "INSERT INTO metadata VALUES(?,?,?)",
        params![config.to_string(), contexts, nnz],
    )?;
    Ok(())
}
impl Memory {
    /// Atomically publish a new static snapshot. An existing database is never
    /// replaced, because it may hold live counts. To export again,
    /// first remove it along with any `-wal` and `-shm` files.
    /// The token-only format stores no tokenizer fingerprint.
    pub fn save_ssd(&self, dir: impl AsRef<Path>) -> DiskResult<()> {
        let dir = dir.as_ref();
        fs::create_dir_all(dir)?;
        let target = dir.join(FILE);
        if fs::symlink_metadata(&target).is_ok() {
            return Err(format!("SQLite memory already exists: {}", target.display()).into());
        }
        reject_sidecars(&target)?;
        let tmp = dir.join(format!(".engramer-{}.tmp", std::process::id()));
        fs::File::create_new(&tmp)?;
        let result = (|| -> DiskResult<()> {
            let mut conn = Connection::open_with_flags(&tmp, OpenFlags::SQLITE_OPEN_READ_WRITE)?;
            let tx = conn.transaction()?;
            initialize(&tx, self.config, self.len(), self.nnz())?;
            {
                let mut insert = tx.prepare("INSERT INTO memory VALUES(?,?,?)")?;
                for (key, row) in self.rows() {
                    let tokens: Vec<u8> = row.iter().flat_map(|(t, _)| t.to_le_bytes()).collect();
                    let weights: Vec<u8> = row.iter().flat_map(|(_, w)| w.to_le_bytes()).collect();
                    insert.execute(params![encode(key), tokens, weights])?;
                }
            }
            tx.commit()?;
            drop(conn);
            // Unlike a rename, linking fails if a database appeared meanwhile.
            fs::hard_link(&tmp, &target)?;
            Ok(())
        })();
        let _ = fs::remove_file(tmp);
        result
    }
}

pub struct SsdMemory {
    conn: Connection,
    config: Config,
    vocab_hash: Option<String>,
}
impl SsdMemory {
    /// Open read-only with an 8 MiB SQLite page-cache target.
    pub fn open(dir: impl AsRef<Path>) -> DiskResult<Self> {
        Self::connect(dir.as_ref(), OpenFlags::SQLITE_OPEN_READ_ONLY)
    }
    fn connect(dir: &Path, flags: OpenFlags) -> DiskResult<Self> {
        let conn = Connection::open_with_flags(dir.join(FILE), flags)?;
        conn.busy_timeout(BUSY_TIMEOUT)?;
        conn.execute_batch(
            "PRAGMA trusted_schema=OFF; PRAGMA cache_size=-8192; PRAGMA mmap_size=0;",
        )?;
        let raw: String = conn.query_row("SELECT config FROM metadata", [], |r| r.get(0))?;
        let c: serde_json::Value = serde_json::from_str(&raw)?;
        let int = |k: &str| c[k].as_u64().ok_or("invalid integer metadata");
        let config = Config {
            vocab: int("vocab_size")?.try_into()?,
            min: int("min_order")?.try_into()?,
            max: int("max_order")?.try_into()?,
            min_count: int("min_count")?,
            l1: c["l1"].as_f64().ok_or("invalid l1")?,
        };
        config.validate()?;
        let vocab_hash =
            serde_json::from_value(c.get("vocab_hash").ok_or("missing vocab_hash")?.clone())?;
        Ok(Self {
            conn,
            config,
            vocab_hash,
        })
    }

    pub fn config(&self) -> Config {
        self.config
    }
    pub fn vocab_hash(&self) -> Option<&str> {
        self.vocab_hash.as_deref()
    }

    pub fn lookup(&self, ids: &[u32]) -> DiskResult<Row> {
        let c = self.config;
        let tail = &ids[ids.len().saturating_sub(c.max)..];
        // No stored key contains an out-of-vocabulary ID. All suffixes
        // crossing the last such ID can be discarded in a single pass.
        let valid = tail.rsplit(|&id| id >= c.vocab).next().unwrap_or_default();
        if valid.len() < c.min {
            return Ok(Vec::new());
        }
        // One read snapshot covers the whole backoff chain.
        let tx = self.conn.unchecked_transaction()?;
        let row = self.lookup_snapshot(valid)?;
        tx.commit()?;
        Ok(row)
    }
    fn lookup_snapshot(&self, ids: &[u32]) -> DiskResult<Row> {
        let c = self.config;
        // Keep common keys on the stack without restricting supported orders.
        let mut local = [[0u8; 4]; 16];
        let owned;
        let key = if let Some(slots) = local.get_mut(..ids.len()) {
            for (slot, id) in slots.iter_mut().zip(ids) {
                *slot = id.to_le_bytes();
            }
            slots.as_flattened()
        } else {
            owned = encode(ids);
            owned.as_slice()
        };
        let mut stmt = self
            .conn
            .prepare_cached("SELECT tokens,weights FROM memory WHERE key=?")?;
        for n in (c.min..=ids.len()).rev() {
            let mut rows = stmt.query([&key[key.len() - 4 * n..]])?;
            if let Some(hit) = rows.next()? {
                // Decode while SQLite still owns both blobs. Only the result escapes.
                let ts = hit.get_ref(0)?.as_blob()?;
                let ws = hit.get_ref(1)?.as_blob()?;
                if ts.is_empty()
                    || ts.len() != ws.len()
                    || !ts.len().is_multiple_of(4)
                    || ts.len() / 4 > c.vocab as usize
                {
                    return Err("invalid row size".into());
                }
                let mut row = Row::with_capacity(ts.len() / 4);
                for (t, w) in ts.as_chunks::<4>().0.iter().zip(ws.as_chunks::<4>().0) {
                    let t = u32::from_le_bytes(*t);
                    let w = f32::from_le_bytes(*w);
                    if t >= c.vocab || !w.is_finite() {
                        return Err("invalid token or weight".into());
                    }
                    row.push((t, w));
                }
                return Ok(row);
            }
        }
        Ok(Vec::new())
    }
}

/// One writer per database. Other workers open independent SsdMemory readers,
/// which keep reading the last commit during an update. The write-ahead log
/// needs a local filesystem.
pub struct OnlineMemory(SsdMemory);
impl OnlineMemory {
    /// Exclusively create a token-ID database. Existing files are never replaced.
    pub fn create(dir: impl AsRef<Path>, config: Config) -> DiskResult<Self> {
        config.validate()?;
        let dir = dir.as_ref();
        fs::create_dir_all(dir)?;
        let path = dir.join(FILE);
        reject_sidecars(&path)?;
        fs::File::create_new(&path)?;
        let result = (|| {
            let mut conn = Connection::open_with_flags(&path, OpenFlags::SQLITE_OPEN_READ_WRITE)?;
            conn.busy_timeout(BUSY_TIMEOUT)?;
            require_wal(&conn)?;
            let tx = conn.transaction()?;
            initialize(&tx, config, 0, 0)?;
            tx.execute_batch("CREATE TABLE counts(key BLOB, token INTEGER, count INTEGER NOT NULL, PRIMARY KEY(key,token)) WITHOUT ROWID")?;
            tx.commit()?;
            drop(conn);
            Self::open(dir)
        })();
        if result.is_err() {
            for file in sidecars(&path).chain([path.clone()]) {
                let _ = fs::remove_file(file);
            }
        }
        result
    }
    /// Open for writing. A database from before WAL mode is migrated, which
    /// needs every other connection to it closed.
    pub fn open(dir: impl AsRef<Path>) -> DiskResult<Self> {
        let db = SsdMemory::connect(dir.as_ref(), OpenFlags::SQLITE_OPEN_READ_WRITE)?;
        db.conn
            .prepare("SELECT key,token,count FROM counts LIMIT 1")?;
        require_wal(&db.conn)?;
        Ok(Self(db))
    }
    pub fn reader(&self) -> &SsdMemory {
        &self.0
    }
    /// Each batch is atomic. Returns the committed context and coefficient counts.
    pub fn update(&mut self, docs: &[Vec<u32>]) -> DiskResult<(usize, usize)> {
        let c = self.0.config;
        let mut batch = Online::new(c)?;
        batch.update(docs)?;
        let tx = self
            .0
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let (mut contexts, mut nnz): (usize, usize) =
            tx.query_row("SELECT contexts,nnz FROM metadata", [], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })?;
        {
            let mut add=tx.prepare_cached("INSERT INTO counts VALUES(?,?,?) ON CONFLICT(key,token) DO UPDATE SET count=count+excluded.count")?;
            let mut counts =
                tx.prepare_cached("SELECT token,count FROM counts WHERE key=? ORDER BY token")?;
            let mut remove =
                tx.prepare_cached("DELETE FROM memory WHERE key=? RETURNING length(tokens)/4")?;
            let mut insert = tx.prepare_cached("INSERT INTO memory VALUES(?,?,?)")?;
            let mut freq = Vec::new();
            let mut tokens = Vec::new();
            let mut weights = Vec::new();
            for (key, changes) in batch.counts {
                let blob = encode(&key);
                for (t, n) in changes.entries() {
                    add.execute(params![blob, t, n])?;
                }
                freq.clear();
                let mut sum = 0u64;
                let mut rows = counts.query([&blob])?;
                while let Some(row) = rows.next()? {
                    let token: u32 = row.get(0)?;
                    let n: u64 = row.get(1)?;
                    if token >= c.vocab || n == 0 {
                        return Err("invalid stored count".into());
                    }
                    sum = sum.checked_add(n).ok_or("count overflow")?;
                    freq.push((token, n as f64));
                }
                if let Some(n) = remove
                    .query_row([&blob], |r| r.get::<_, usize>(0))
                    .optional()?
                {
                    contexts = contexts.checked_sub(1).ok_or("invalid context count")?;
                    nnz = nnz.checked_sub(n).ok_or("invalid coefficient count")?;
                }
                if sum < c.min_count {
                    continue;
                }
                for (_, x) in &mut freq {
                    *x /= sum as f64;
                }
                let row = uniform(&freq, c);
                if row.is_empty() {
                    continue;
                }
                tokens.clear();
                weights.clear();
                for &(t, w) in &row {
                    tokens.extend_from_slice(&t.to_le_bytes());
                    weights.extend_from_slice(&w.to_le_bytes());
                }
                insert.execute(params![blob, tokens, weights])?;
                contexts = contexts.checked_add(1).ok_or("context overflow")?;
                nnz = nnz.checked_add(row.len()).ok_or("coefficient overflow")?;
            }
        }
        if tx.execute(
            "UPDATE metadata SET contexts=?,nnz=?",
            params![contexts, nnz],
        )? != 1
        {
            return Err("invalid metadata".into());
        }
        tx.commit()?;
        Ok((contexts, nnz))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn snapshot_and_corrupt_row() -> DiskResult<()> {
        let dir = std::env::temp_dir().join(format!("engramer-ssd-{}", std::process::id()));
        fs::create_dir(&dir)?;
        let memory = Memory::fit(&[vec![1, 2, 3, 4]], 8, 1, 2, 0.05)?;
        memory.save_ssd(&dir)?;
        let disk = SsdMemory::open(&dir)?;
        for prefix in [&[1, 2], &[9, 2], &[0, 0]] {
            assert_eq!(disk.lookup(prefix)?, memory.lookup(prefix))
        }
        drop(disk);
        Connection::open(dir.join(FILE))?.execute("UPDATE memory SET weights=X'0000C07F'", [])?;
        assert!(SsdMemory::open(&dir)?.lookup(&[1, 2]).is_err());
        fs::remove_dir_all(dir)?;
        Ok(())
    }
}
