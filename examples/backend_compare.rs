//! Interleaved live-store comparison, including the cost of making writes visible.
use engramer::{Config, Memory, Online, disk::OnlineMemory, turso_store::TursoStore};
use std::{error::Error, fs, hint::black_box, time::Instant};
type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let c = Config {
        vocab: 8192,
        min: 1,
        max: 3,
        l1: 0.001,
        min_count: 1,
    };
    let docs = vec![(0..4096).collect::<Vec<u32>>()];
    let delta = [vec![1, 2, 3, 5000]];
    let queries: Vec<_> = (0..4096u32)
        .map(|i| {
            let x = i * 7919 % 4093;
            match i % 4 {
                0 => [x, x + 1, x + 2],
                1 => [8000, x + 1, x + 2],
                2 => [8000, 8001, x + 2],
                _ => [8000, 8001, 8002],
            }
        })
        .collect();
    let mut samples = Vec::with_capacity(15);
    for round in 0..15 {
        let path =
            std::env::temp_dir().join(format!("engramer-compare-{}-{round}", std::process::id()));
        fs::create_dir(&path)?;
        let mut ram = Online::new(c)?;
        let mut sql = OnlineMemory::create(&path, c)?;
        let mut turso = TursoStore::create(&path, c).await?;
        let mut times = [[0u128; 3]; 3];
        let mut counts = (0, 0);
        for (step, batch) in [docs.as_slice(), delta.as_slice()].into_iter().enumerate() {
            let mut a = None;
            let mut b = None;
            for i in 0..3 {
                let arm = (round + i) % 3;
                let start = Instant::now();
                match arm {
                    0 => {
                        ram.update(batch)?;
                        a = Some(ram.snapshot()?);
                    }
                    1 => counts = sql.update(batch)?,
                    _ => {
                        turso.update(batch).await?;
                        b = Some(turso.refresh().await?);
                    }
                }
                times[arm][step] = start.elapsed().as_nanos();
            }
            let a = a.unwrap();
            let b = b.unwrap();
            assert_eq!(counts, (a.len(), a.nnz()));
            assert_eq!(counts, (b.len(), b.nnz()));
            if step == 1 {
                for i in 0..3 {
                    let arm = (round + i) % 3;
                    let start = Instant::now();
                    for q in &queries {
                        let key = black_box(q.as_slice());
                        match arm {
                            0 => {
                                black_box(a.lookup(key));
                            }
                            1 => {
                                black_box(sql.reader().lookup(key)?);
                            }
                            _ => {
                                black_box(b.lookup(key));
                            }
                        }
                    }
                    times[arm][2] = start.elapsed().as_nanos();
                }
            }
            for end in 1..docs[0].len() {
                for n in 1..=end.min(c.max) {
                    let key = &docs[0][end - n..end];
                    assert_eq!(a.lookup(key), b.lookup(key));
                    assert_eq!(a.lookup(key), sql.reader().lookup(key)?);
                }
            }
            if step == 1 {
                for q in &queries {
                    assert_eq!(a.lookup(q), b.lookup(q));
                    assert_eq!(a.lookup(q), sql.reader().lookup(q)?);
                }
            }
        }
        let start = Instant::now();
        let fitted = Memory::fit(black_box(&docs), c.vocab, c.min, c.max, c.l1)?;
        let fit = start.elapsed().as_nanos();
        assert_eq!(black_box(fitted).len(), 12282);
        assert!(times.iter().flatten().all(|&t| t > 0) && fit > 0);
        drop((sql, turso));
        fs::remove_dir_all(path)?;
        if round >= 3 {
            samples.push((fit, times));
        }
    }
    println!(
        "fit_ns ram_load ram_delta ram_reads sqlite_load sqlite_delta sqlite_reads turso_load turso_delta turso_reads"
    );
    for (fit, times) in samples {
        print!("{fit}");
        for t in times.iter().flatten() {
            print!(" {t}");
        }
        println!();
    }
    Ok(())
}
