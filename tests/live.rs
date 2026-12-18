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

#[test]
fn disk_suffix_boundaries_and_corruption() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let dir = std::env::temp_dir().join(format!("engramer-backoff-{}", std::process::id()));
    let doc: Vec<u32> = (0..20).collect();
    let memory = engramer::Memory::fit(std::slice::from_ref(&doc), 32, 2, 18, 0.05)?;
    memory.save_ssd(&dir)?;
    let reader = SsdMemory::open(&dir)?;
    for n in [0, 1, 2, 15, 16, 17, 18, 19] {
        let prefix = &doc[..n];
        assert_eq!(reader.lookup(prefix)?, memory.lookup(prefix));
        let mut ids = vec![31, u32::MAX];
        ids.extend_from_slice(prefix);
        assert_eq!(reader.lookup(&ids)?, memory.lookup(&ids));
        ids.push(32);
        assert!(reader.lookup(&ids)?.is_empty());
    }
    let db = rusqlite::Connection::open(dir.join("engramer.sqlite3"))?;
    for bad in ["X'00'", "X'0000C07F'", "'text'"] {
        db.execute(
            &format!("UPDATE memory SET weights={bad} WHERE length(key)=72"),
            [],
        )?;
        assert!(reader.lookup(&doc[..18]).is_err());
        assert_eq!(reader.lookup(&doc[..2])?, memory.lookup(&doc[..2]));
    }
    drop((db, reader));
    fs::remove_dir_all(dir)?;
    Ok(())
}
