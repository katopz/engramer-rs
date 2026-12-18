//! Static Engramer SQLite snapshots. Use trusted directories and one reader per worker.
use super::*;
use rusqlite::{Connection, OpenFlags, OptionalExtension, params};
use std::{fs, path::Path};

type DiskResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;
const FILE: &str = "engramer.sqlite3";
fn encode(ids: &[u32]) -> Vec<u8> {
    ids.iter().flat_map(|id| id.to_le_bytes()).collect()
}

impl Memory {
    /// Atomically replace a static snapshot. Do not target a live writer.
    /// The token-only format stores no tokenizer fingerprint.
    pub fn save_ssd(&self, dir: impl AsRef<Path>) -> DiskResult<()> {
        let dir = dir.as_ref();
        fs::create_dir_all(dir)?;
        let tmp = dir.join(format!(".engramer-{}.tmp", std::process::id()));
        fs::File::create_new(&tmp)?;
        let result = (|| -> DiskResult<()> {
            let mut conn = Connection::open_with_flags(&tmp, OpenFlags::SQLITE_OPEN_READ_WRITE)?;
            let tx = conn.transaction()?;
            tx.execute_batch("CREATE TABLE memory(key BLOB PRIMARY KEY, tokens BLOB NOT NULL, weights BLOB NOT NULL) WITHOUT ROWID;
            CREATE TABLE metadata(config TEXT, contexts INTEGER, nnz INTEGER);")?;
            let c = self.config;
            let config = serde_json::json!({"vocab_size":c.vocab,"min_order":c.min,"max_order":c.max,"l1":c.l1,"min_count":c.min_count,"vocab_hash": null});
            tx.execute(
                "INSERT INTO metadata VALUES(?,?,?)",
                params![config.to_string(), self.len(), self.nnz()],
            )?;
            {
                let mut insert = tx.prepare("INSERT INTO memory VALUES(?,?,?)")?;
                for (key, row) in &self.rows {
                    let tokens: Vec<u8> = row.iter().flat_map(|(t, _)| t.to_le_bytes()).collect();
                    let weights: Vec<u8> = row.iter().flat_map(|(_, w)| w.to_le_bytes()).collect();
                    insert.execute(params![encode(key), tokens, weights])?;
                }
            }
            tx.commit()?;
            drop(conn);
            fs::rename(&tmp, dir.join(FILE))?;
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(tmp);
        }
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
        let conn =
            Connection::open_with_flags(dir.as_ref().join(FILE), OpenFlags::SQLITE_OPEN_READ_ONLY)?;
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
        let key = encode(&ids[ids.len().saturating_sub(c.max)..]);
        let mut stmt = self
            .conn
            .prepare_cached("SELECT tokens,weights FROM memory WHERE key=?")?;
        for n in (c.min..=ids.len().min(c.max)).rev() {
            let suffix = &ids[ids.len() - n..];
            if suffix.iter().any(|&t| t >= c.vocab) {
                continue;
            }
            let hit = stmt
                .query_row([&key[key.len() - 4 * n..]], |r| {
                    Ok((r.get::<_, Vec<u8>>(0)?, r.get::<_, Vec<u8>>(1)?))
                })
                .optional()?;
            if let Some((ts, ws)) = hit {
                if ts.len() != ws.len() || ts.len() % 4 != 0 || ts.len() / 4 > c.vocab as usize {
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
