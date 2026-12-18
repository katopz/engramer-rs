#![cfg(feature = "disk")]
use engramer::{
    Config,
    disk::{OnlineMemory, SsdMemory},
};
use std::fs;
#[test]
fn transaction_and_reopen() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let dir = std::env::temp_dir().join(format!("engramer-live-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let cfg = Config {
        vocab: 2,
        min: 1,
        max: 1,
        l1: 0.1,
        min_count: 2,
    };
    let mut w = OnlineMemory::create(&dir, cfg)?;
    assert!(OnlineMemory::create(&dir, cfg).is_err());
    let r = SsdMemory::open(&dir)?;
    assert_eq!(w.update(&[vec![0, 1]])?, (0, 0));
    drop(w);
    let mut w = OnlineMemory::open(&dir)?;
    assert_eq!(w.update(&[vec![0, 1]])?, (1, 1));
    let before = r.lookup(&[0])?;
    assert_eq!(before.len(), 1);
    let db = rusqlite::Connection::open(dir.join("engramer.sqlite3"))?;
    db.execute_batch(
        "CREATE TRIGGER fail BEFORE UPDATE ON metadata BEGIN SELECT RAISE(ABORT,'rollback'); END;",
    )?;
    assert!(w.update(&[vec![0, 0]]).is_err());
    assert_eq!(r.lookup(&[0])?, before);
    db.execute_batch("DROP TRIGGER fail")?;
    assert_eq!(w.update(&[vec![0, 0], vec![0, 0]])?, (0, 0));
    assert!(r.lookup(&[0])?.is_empty());
    drop((db, r, w));
    fs::remove_dir_all(dir)?;
    Ok(())
}
