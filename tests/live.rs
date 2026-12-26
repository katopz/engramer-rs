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

type Outcome = Result<(), Box<dyn std::error::Error + Send + Sync>>;
const DB: &str = "engramer.sqlite3";

fn scratch(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("engramer-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    dir
}
fn config(vocab: u32) -> Config {
    Config {
        vocab,
        min: 1,
        max: 2,
        l1: 0.05,
        min_count: 1,
    }
}
fn journal(db: &rusqlite::Connection) -> rusqlite::Result<String> {
    db.query_row("PRAGMA journal_mode", [], |r| r.get(0))
}

#[test]
fn a_reader_mid_transaction_does_not_block_a_commit() -> Outcome {
    let dir = scratch("wal");
    let mut writer = OnlineMemory::create(&dir, config(10))?;
    writer.update(&[vec![1, 2, 3]])?;
    let reader = SsdMemory::open(&dir)?;
    let before = reader.lookup(&[1, 2])?;
    // Pin a snapshot in another connection, as a slow reader would.
    let slow = rusqlite::Connection::open(dir.join(DB))?;
    slow.execute_batch("BEGIN; SELECT count(*) FROM memory;")?;
    let pinned: i64 = slow.query_row("SELECT count(*) FROM memory", [], |r| r.get(0))?;
    let started = std::time::Instant::now();
    writer.update(&[vec![1, 2, 4], vec![5, 6, 7]])?;
    assert!(started.elapsed() < std::time::Duration::from_secs(3));
    assert_eq!(
        slow.query_row("SELECT count(*) FROM memory", [], |r| r.get::<_, i64>(0))?,
        pinned
    );
    assert_ne!(reader.lookup(&[1, 2])?, before);
    drop((slow, reader, writer));
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn a_legacy_writer_migrates_and_keeps_its_counts() -> Outcome {
    let dir = scratch("migrate");
    let mut writer = OnlineMemory::create(&dir, config(10))?;
    writer.update(&[vec![1, 2, 3]])?;
    drop(writer);
    let db = rusqlite::Connection::open(dir.join(DB))?;
    db.execute_batch("PRAGMA journal_mode=DELETE;")?;
    assert_eq!(journal(&db)?, "delete");
    drop(db);
    let mut writer = OnlineMemory::open(&dir)?;
    assert_eq!(journal(&rusqlite::Connection::open(dir.join(DB))?)?, "wal");
    writer.update(&[vec![1, 2, 4]])?;
    let both = engramer::Memory::fit(&[vec![1, 2, 3], vec![1, 2, 4]], 10, 1, 2, 0.05)?;
    assert_eq!(writer.reader().lookup(&[1, 2])?, both.lookup(&[1, 2]));
    drop(writer);
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn a_static_export_never_replaces_a_database() -> Outcome {
    let dir = scratch("replace");
    let other = engramer::Memory::fit(&[vec![1, 2, 4]], 10, 1, 2, 0.05)?;
    let mut writer = OnlineMemory::create(&dir, config(10))?;
    writer.update(&[vec![1, 2, 3]])?;
    let before = writer.reader().lookup(&[1, 2])?;
    assert!(other.save_ssd(&dir).is_err());
    drop(writer);
    // Still refused once the writer has gone, and the counts survive.
    assert!(other.save_ssd(&dir).is_err());
    let writer = OnlineMemory::open(&dir)?;
    assert_eq!(writer.reader().lookup(&[1, 2])?, before);
    drop(writer);
    // Apple's SQLite keeps an empty WAL after closing, so allow the sidecars.
    for entry in fs::read_dir(&dir)? {
        let name = entry?.file_name();
        assert!(name.to_string_lossy().starts_with(DB), "leftover {name:?}");
    }
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn leftover_sidecars_are_refused_and_untouched() -> Outcome {
    let memory = engramer::Memory::fit(&[vec![1, 2, 4]], 10, 1, 2, 0.05)?;
    for suffix in ["-wal", "-shm", "-journal"] {
        let dir = scratch("sidecar");
        fs::create_dir(&dir)?;
        let sidecar = dir.join(format!("{DB}{suffix}"));
        fs::write(&sidecar, b"from another database")?;
        assert!(memory.save_ssd(&dir).is_err());
        assert!(OnlineMemory::create(&dir, config(10)).is_err());
        assert_eq!(fs::read(&sidecar)?, b"from another database");
        assert!(!dir.join(DB).exists());
        fs::remove_dir_all(dir)?;
    }
    Ok(())
}
