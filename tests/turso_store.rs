use engramer::{Config, Memory, generation::Processor, turso_store::TursoStore};
use std::{fs, path::PathBuf};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

struct Fixture(PathBuf);
impl Fixture {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("engramer-{name}-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}
fn config() -> Config {
    Config {
        vocab: 128,
        min: 1,
        max: 5,
        l1: 0.001,
        min_count: 1,
    }
}

#[tokio::test]
async fn snapshot_reopen_and_parallel_scatter() -> Result<()> {
    let dir = Fixture::new("turso");
    assert!(TursoStore::open(&dir.0).await.is_err());
    let mut store = TursoStore::create(&dir.0, config()).await?;
    assert!(TursoStore::create(&dir.0, config()).await.is_err());
    assert!(store.snapshot().await?.is_empty());
    let docs: Vec<_> = (1..=64).map(|t| vec![1, 2, 3, 4, 5, t]).collect();
    store.update(&docs[..32]).await?;
    let old = store.snapshot().await?;
    let before = old.lookup(&[1, 2, 3, 4, 5]);
    assert_eq!(before.len(), 32);
    store.update(&docs[32..]).await?;
    assert!(store.update(&[vec![1, 2], vec![128]]).await.is_err());
    drop(store);
    let store = TursoStore::open(&dir.0).await?;
    assert_eq!(store.config().l1.to_bits(), config().l1.to_bits());
    let frozen = store.snapshot().await?;
    drop(store);
    let expected = Memory::fit(&docs, 128, 1, 5, 0.001)?;
    assert_eq!(
        (expected.len(), expected.nnz()),
        (frozen.len(), frozen.nnz())
    );
    for doc in &docs {
        for i in 0..doc.len() {
            for j in i + 1..=doc.len() {
                assert_eq!(frozen.lookup(&doc[i..j]), expected.lookup(&doc[i..j]));
            }
        }
    }
    assert_eq!(old.lookup(&[1, 2, 3, 4, 5]).len(), 32);
    let p = Processor::suffix(&frozen, 0.75)?;
    let queries = [[1, 2, 3, 4, 5], [9, 9, 9, 9, 5], [9; 5], [999; 5]].repeat(512);
    let hit = frozen.lookup(&queries[0]);
    assert_eq!(hit.len(), 64);
    assert!(std::ptr::eq(
        p.corrections(&queries[1]),
        frozen.lookup(&queries[1])
    ));
    let ptr = hit.as_ptr() as usize;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
    pool.broadcast(|_| assert_eq!(p.corrections(&queries[0]).as_ptr() as usize, ptr));
    let mut serial = vec![0.25; queries.len() * 132];
    let mut parallel = serial.clone();
    let original = parallel.as_ptr();
    assert!(
        p.apply_batch_parallel(&queries, &mut parallel, 131)
            .is_err()
    );
    assert_eq!(serial, parallel);
    Processor::suffix(&expected, 0.75)?.apply_batch(&queries, &mut serial, 132)?;
    pool.install(|| p.apply_batch_parallel(&queries, &mut parallel, 132))?;
    assert_eq!(original, parallel.as_ptr());
    assert!(
        serial
            .iter()
            .zip(parallel.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    Ok(())
}

#[tokio::test]
async fn support_threshold_and_zero_row() -> Result<()> {
    let dir = Fixture::new("turso-count");
    let mut store = TursoStore::create(
        &dir.0,
        Config {
            vocab: 2,
            max: 1,
            min_count: 2,
            ..config()
        },
    )
    .await?;
    store.update(&[vec![0, 1]]).await?;
    assert!(store.snapshot().await?.is_empty());
    store.update(&[vec![0, 1]]).await?;
    let first = store.snapshot().await?;
    assert_eq!(first.lookup(&[0]).len(), 1);
    store.update(&[vec![0, 0], vec![0, 0]]).await?;
    assert!(store.snapshot().await?.is_empty());
    assert_eq!(first.lookup(&[0]).len(), 1);
    Ok(())
}

#[tokio::test]
async fn failed_write_rolls_back_entire_batch() -> Result<()> {
    let dir = Fixture::new("turso-atomic");
    let mut store = TursoStore::create(&dir.0, Config { max: 1, ..config() }).await?;
    store.update(&[vec![1, 2]]).await?;
    drop(store);
    let db = turso::Builder::new_local(dir.0.join("engramer.turso").to_str().unwrap())
        .build()
        .await?;
    let conn = db.connect()?;
    conn.execute("UPDATE counts SET n=9223372036854775807", ())
        .await?;
    drop((conn, db));
    let mut store = TursoStore::open(&dir.0).await?;
    #[cfg(feature = "turso-refresh")]
    let old = store.refresh().await?;
    assert!(store.update(&[vec![3, 4], vec![1, 2]]).await.is_err());
    store.update(&[vec![5, 6]]).await?;
    let memory = store.snapshot().await?;
    #[cfg(feature = "turso-refresh")]
    {
        let current = store.refresh().await?;
        assert!(current.lookup(&[3]).is_empty());
        assert_eq!(current.lookup(&[5]), memory.lookup(&[5]));
        assert!(old.lookup(&[5]).is_empty());
    }
    assert!(memory.lookup(&[3]).is_empty());
    assert_eq!(memory.lookup(&[5]).len(), 1);
    Ok(())
}

#[tokio::test]
async fn serving_snapshot_stays_frozen_during_commit() -> Result<()> {
    use std::sync::{Arc, Barrier};
    let dir = Fixture::new("turso-publication");
    let mut writer = TursoStore::create(&dir.0, config()).await?;
    writer.update(&[vec![1, 2]]).await?;
    let current = Arc::new(writer.snapshot().await?);
    let rendezvous = Arc::new(Barrier::new(3));
    let workers = [0, 1].map(|_| {
        let snapshot = Arc::clone(&current);
        let barrier = Arc::clone(&rendezvous);
        std::thread::spawn(move || {
            let row = snapshot.lookup(&[1]);
            barrier.wait();
            barrier.wait();
            assert_eq!(row.len(), 1);
            assert_eq!(row[0].0, 2);
            assert!(std::ptr::eq(row, snapshot.lookup(&[1])));
        })
    });
    rendezvous.wait();
    let write = writer.update(&[vec![1, 3]]).await;
    rendezvous.wait();
    for worker in workers {
        worker.join().unwrap();
    }
    write?;
    let next = writer.snapshot().await?;
    assert_eq!(next.lookup(&[1]).len(), 2);
    assert_eq!(current.lookup(&[1]).len(), 1);
    Ok(())
}

#[tokio::test]
async fn malformed_suffix_is_not_published() -> Result<()> {
    let dir = Fixture::new("turso-invalid");
    let store = TursoStore::create(&dir.0, config()).await?;
    drop(store);
    let db = turso::Builder::new_local(dir.0.join("engramer.turso").to_str().unwrap())
        .build()
        .await?;
    let conn = db.connect()?;
    conn.execute("INSERT INTO counts VALUES(X'00',1,1)", ())
        .await?;
    drop((conn, db));
    #[cfg(feature = "turso-refresh")]
    assert!(TursoStore::open(&dir.0).await?.refresh().await.is_err());
    assert!(TursoStore::open(&dir.0).await?.snapshot().await.is_err());
    Ok(())
}

#[cfg(feature = "turso-refresh")]
#[tokio::test]
async fn refresh_preserves_fallback_and_shares_unmodified_rows() -> Result<()> {
    use std::sync::Arc;
    let dir = Fixture::new("refresh");
    let mut db = TursoStore::create(
        &dir.0,
        Config {
            vocab: 2,
            min_count: 2,
            max: 2,
            l1: 0.05,
            ..config()
        },
    )
    .await?;
    let empty = db.refresh().await?;
    assert!(empty.is_empty());
    assert!(Arc::ptr_eq(&empty, &db.refresh().await?));
    db.update(&[vec![1, 0, 1]]).await?;
    assert!(db.refresh().await?.is_empty());
    db.update(&[vec![1, 0, 1], vec![0, 1], vec![0, 1]]).await?;
    let old = db.refresh().await?;
    assert_eq!(old.lookup(&[1, 0]).len(), 1);
    assert!(!old.lookup(&[1]).is_empty());
    db.update(&[vec![1, 0, 0], vec![1, 0, 0]]).await?;
    let new = db.refresh().await?;
    let full = db.snapshot().await?;
    assert_eq!((new.len(), new.nnz()), (full.len(), full.nnz()));
    assert!(std::ptr::eq(new.lookup(&[0]), new.lookup(&[1, 0])));
    assert!(!new.lookup(&[0]).is_empty());
    assert_ne!(new.lookup(&[0]), old.lookup(&[1, 0]));
    assert_eq!(new.lookup(&[1, 0]), full.lookup(&[1, 0]));
    assert!(Arc::ptr_eq(&new, &db.refresh().await?));
    db.invalidate();
    let reloaded = db.refresh().await?;
    assert!(!Arc::ptr_eq(&new, &reloaded));
    assert_eq!(new.lookup(&[1, 0]), reloaded.lookup(&[1, 0]));
    Ok(())
}

#[cfg(feature = "turso-refresh")]
#[tokio::test]
async fn incremental_rebuild_matches_full_across_commits() -> Result<()> {
    let dir = Fixture::new("refresh-parity");
    let mut db = TursoStore::create(
        &dir.0,
        Config {
            vocab: 2048,
            max: 3,
            ..config()
        },
    )
    .await?;
    let first = vec![(0..1500u32).collect::<Vec<_>>()];
    db.refresh().await?;
    db.update(&first).await?;
    let baseline = db.refresh().await?;
    assert_eq!(baseline.len(), 4494);
    let untouched = baseline.lookup(&[1000]);
    assert_eq!(untouched.len(), 1);
    for i in 0..8 {
        db.update(&[vec![1, 2, 3, 100 + i]]).await?;
        db.update(&[vec![1, 2, 3, 100 + i]]).await?;
        let refreshed = db.refresh().await?;
        let full = db.snapshot().await?;
        assert!(std::ptr::eq(untouched, refreshed.lookup(&[1000])));
        assert_eq!((refreshed.len(), refreshed.nnz()), (full.len(), full.nnz()));
        for end in 1..1500 {
            for n in 1..=end.min(3) {
                let key = &first[0][end - n..end];
                assert_eq!(refreshed.lookup(key), full.lookup(key));
            }
        }
        #[cfg(feature = "tensors")]
        {
            use safetensors::SafeTensors;
            let a = refreshed.to_safetensors(None)?;
            let b = full.to_safetensors(None)?;
            let a = SafeTensors::deserialize(&a)?;
            let b = SafeTensors::deserialize(&b)?;
            assert_eq!(a.len(), b.len());
            for (name, t) in b.tensors() {
                let other = a.tensor(&name)?;
                assert_eq!(other.shape(), t.shape());
                assert_eq!(other.dtype(), t.dtype());
                assert_eq!(other.data(), t.data());
            }
        }
    }
    assert_eq!(baseline.lookup(&[1, 2, 3]).len(), 1);
    let expected = db.snapshot().await?;
    drop(db);
    let mut db = TursoStore::open(&dir.0).await?;
    assert_eq!(
        db.refresh().await?.lookup(&[1, 2, 3]),
        expected.lookup(&[1, 2, 3])
    );
    Ok(())
}

#[cfg(feature = "turso-short")]
#[tokio::test]
async fn conflicting_histories_and_long_keys_use_exact_backoff() -> Result<()> {
    for max in [3, 4] {
        let dir = Fixture::new("short-conflict");
        let mut db = TursoStore::create(
            &dir.0,
            Config {
                vocab: 32,
                max,
                ..config()
            },
        )
        .await?;
        db.update(&[vec![1, 2, 3, 4, 5]]).await?;
        let old = db.refresh().await?;
        db.update(&[vec![6, 7, 3, 4, 8], vec![9, 10, 11, 4, 12]])
            .await?;
        let full = db.snapshot().await?;
        let current = db.refresh().await?;
        assert_ne!(old.lookup(&[4]), current.lookup(&[4]));
        for a in [1, 6, 9, u32::MAX] {
            for b in [2, 7, 10, u32::MAX] {
                for c in [3, 11, u32::MAX] {
                    let ids = [a, b, c, 4];
                    for start in 0..=ids.len() {
                        assert_eq!(current.lookup(&ids[start..]), full.lookup(&ids[start..]));
                    }
                }
            }
        }
    }
    Ok(())
}
