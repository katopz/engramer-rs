//! Native Turso persistence for uniform memory. SQL is off the decode path.
//! Keep one writer per local database. Publish snapshots only after successful loads.
use super::{Config, Counts, Histogram, Memory, Online, Table, compile};
use std::{fs, path::Path};
use turso::{Builder, Connection, transaction::TransactionBehavior};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
#[cfg(feature = "turso-refresh")]
mod refresh;
#[cfg(feature = "turso-refresh")]
pub(super) use refresh::{Shards, shard};

#[cfg(feature = "turso-short")]
pub(super) use refresh::ShortIndex;

const FILE: &str = "engramer.turso";
const SCHEMA: &str = "
CREATE TABLE engramer_config (
    version INTEGER PRIMARY KEY, vocab INTEGER NOT NULL, lo INTEGER NOT NULL,
    hi INTEGER NOT NULL, penalty_bits INTEGER NOT NULL, min_count INTEGER NOT NULL
);
CREATE TABLE counts (
    key BLOB NOT NULL, token INTEGER NOT NULL,
    n INTEGER NOT NULL CHECK(typeof(n) = 'integer' AND n > 0),
    PRIMARY KEY(key,token)
);";

/// A separate, versioned rowid database. Existing SQLite files are never migrated.
pub struct TursoStore {
    conn: Connection,
    config: Config,
    #[cfg(feature = "turso-refresh")]
    cache: Option<refresh::Cache>,
}

impl TursoStore {
    async fn connect(path: &Path) -> Result<Connection> {
        let db = Builder::new_local(path.to_str().ok_or("non-UTF8 database path")?)
            .build()
            .await?;
        Ok(db.connect()?)
    }

    /// Reserve a new database in a trusted directory. Refuse to replace a store.
    pub async fn create(dir: impl AsRef<Path>, config: Config) -> Result<Self> {
        config.validate()?;
        let args = (
            i64::from(config.vocab),
            i64::try_from(config.min)?,
            i64::try_from(config.max)?,
            config.l1.to_bits() as i64,
            i64::try_from(config.min_count)?,
        );
        let dir = dir.as_ref();
        fs::create_dir_all(dir)?;
        let path = dir.join(FILE);
        fs::File::create_new(&path)?;
        let mut conn = Self::connect(&path).await?;
        let tx = conn.transaction().await?;
        tx.execute_batch(SCHEMA).await?;
        tx.execute("INSERT INTO engramer_config VALUES(1,?,?,?,?,?)", args)
            .await?;
        tx.commit().await?;
        Ok(Self {
            conn,
            config,
            #[cfg(feature = "turso-refresh")]
            cache: None,
        })
    }

    pub async fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let path = dir.as_ref().join(FILE);
        if !path.is_file() {
            return Err("missing Turso store".into());
        }
        let conn = Self::connect(&path).await?;
        let mut rows = conn
            .query(
                "SELECT version,vocab,lo,hi,penalty_bits,min_count FROM engramer_config",
                (),
            )
            .await?;
        let row = rows.next().await?.ok_or("missing config")?;
        if row.get::<i64>(0)? != 1 || rows.next().await?.is_some() {
            return Err("unsupported or ambiguous Turso config".into());
        }
        let config = Config {
            vocab: row.get::<i64>(1)?.try_into()?,
            min: row.get::<i64>(2)?.try_into()?,
            max: row.get::<i64>(3)?.try_into()?,
            l1: f64::from_bits(row.get::<i64>(4)? as u64),
            min_count: row.get::<i64>(5)?.try_into()?,
        };
        config.validate()?;
        Ok(Self {
            conn,
            config,
            #[cfg(feature = "turso-refresh")]
            cache: None,
        })
    }

    pub fn config(&self) -> Config {
        self.config
    }

    /// Atomically add independent documents. Published snapshots remain unchanged.
    pub async fn update(&mut self, docs: &[Vec<u32>]) -> Result<()> {
        let mut batch = Online::new(self.config)?;
        batch.update(docs)?;
        if batch.counts.is_empty() {
            return Ok(());
        }
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .await?;
        {
            let mut add = tx.prepare("INSERT INTO counts VALUES(?,?,?) ON CONFLICT(key,token) DO UPDATE SET n=n+excluded.n").await?;
            let mut bytes = Vec::new();
            for (key, hist) in &batch.counts {
                bytes.clear();
                bytes.extend(key.iter().flat_map(|id| id.to_le_bytes()));
                for (token, count) in hist.entries() {
                    add.execute((bytes.as_slice(), i64::from(token), i64::try_from(count)?))
                        .await?;
                }
            }
        }
        // Mark before awaiting commit. Cancellation or a failed commit can
        // cause a redundant read, but can never hide a committed update.
        #[cfg(feature = "turso-refresh")]
        if let Some(cache) = &mut self.cache
            && !cache.track(batch.counts)
        {
            self.cache = None;
        }
        tx.commit().await?;
        Ok(())
    }

    /// Load one consistent SELECT into a frozen, shareable score index.
    /// Counts below min_count stay on disk and can become active on later updates.
    pub async fn snapshot(&self) -> Result<Memory> {
        let c = self.config;
        let mut counts = Counts::new();
        self.scan(|key, id, n| match counts.get_mut(key.as_slice()) {
            None => {
                counts.insert(std::mem::take(key), Histogram::One(id, n));
            }
            Some(hist) => hist.add_count(id, n),
        })
        .await?;
        let mut eligible = false;
        for hist in counts.values() {
            let total = hist
                .entries()
                .try_fold(0u64, |sum, (_, n)| sum.checked_add(n))
                .ok_or("stored count overflow")?;
            eligible |= total >= c.min_count;
        }
        let table = if eligible {
            compile(c, counts.into_iter(), |_| Ok(None))?
        } else {
            Table::with_capacity(0)
        };
        Ok(Memory {
            config: c,
            tables: super::Tables::Orders(vec![table]),
        })
    }

    async fn scan(&self, mut visit: impl FnMut(&mut Vec<u32>, u32, u64)) -> Result<()> {
        let c = self.config;
        let mut rows = self
            .conn
            .query("SELECT key, token, n FROM counts", ())
            .await?;
        let mut key = Vec::new();
        while let Some(row) = rows.next().await? {
            let bytes = row.get::<Vec<u8>>(0)?;
            let (chunks, tail) = bytes.as_chunks::<4>();
            if !tail.is_empty() || !(c.min..=c.max).contains(&chunks.len()) {
                return Err("invalid stored suffix length".into());
            }
            key.clear();
            key.extend(chunks.iter().copied().map(u32::from_le_bytes));
            let id = u32::try_from(row.get::<i64>(1)?)?;
            let n = u64::try_from(row.get::<i64>(2)?)?;
            if n == 0 || id >= c.vocab || key.iter().any(|&t| t >= c.vocab) {
                return Err("invalid stored transition".into());
            }
            visit(&mut key, id, n);
        }
        Ok(())
    }
}
