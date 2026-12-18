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
    assert!(store.update(&[vec![3, 4], vec![1, 2]]).await.is_err());
    store.update(&[vec![5, 6]]).await?;
    let memory = store.snapshot().await?;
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
    assert!(TursoStore::open(&dir.0).await?.snapshot().await.is_err());
    Ok(())
}
