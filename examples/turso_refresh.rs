//! Compare cold construction, a small committed delta, and a cached read.
use engramer::{Config, Memory, turso_store::TursoStore};
use std::{error::Error, fs, hint::black_box, sync::Arc, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
const PAIRS: usize = 16;
fn median(mut a: [f64; PAIRS]) -> f64 {
    a.sort_unstable_by(f64::total_cmp);
    (a[PAIRS / 2 - 1] + a[PAIRS / 2]) * 0.5
}
fn lookup(m: &Memory, queries: &[[u32; 3]]) -> f64 {
    let now = Instant::now();
    let mut hits = 0;
    for q in queries {
        hits += black_box(m.lookup(black_box(q))).len();
    }
    let ns = now.elapsed().as_nanos();
    assert!(hits > 0 && ns > 0);
    ns as f64 / queries.len() as f64
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let path = std::env::temp_dir().join(format!("engramer-refresh-{}", std::process::id()));
    fs::create_dir(&path)?;
    let mut db = TursoStore::create(
        &path,
        Config {
            vocab: 8192,
            min: 1,
            max: 3,
            l1: 0.001,
            min_count: 1,
        },
    )
    .await?;
    let doc: Vec<u32> = (0..4096).collect();
    db.update(std::slice::from_ref(&doc)).await?;
    let queries: Vec<_> = (0..16384u32)
        .map(|i| {
            let x = i.wrapping_mul(7919) % 4093;
            [x, x + 1, x + 2]
        })
        .collect();
    for mode in ["load", "delta"] {
        let mut times = [[0.; 5]; PAIRS];
        for round in 0..PAIRS + 2 {
            if mode == "load" {
                db.invalidate();
            } else {
                db.update(&[vec![1, 2, 3, 5000 + round as u32]]).await?;
            }
            let mut full = None;
            let mut refreshed = None;
            let mut t = [0.; 5];
            for arm in [round % 2, 1 - round % 2] {
                let start = Instant::now();
                if arm == 0 {
                    full = Some(db.snapshot().await?);
                } else {
                    refreshed = Some(db.refresh().await?);
                }
                t[arm] = start.elapsed().as_nanos() as f64;
            }
            let full = full.unwrap();
            let refreshed = refreshed.unwrap();
            assert_eq!((full.len(), full.nnz()), (refreshed.len(), refreshed.nnz()));
            assert_eq!(full.len(), 12282);
            for end in 1..doc.len() {
                for start in end.saturating_sub(3)..end {
                    let q = &doc[..end];
                    assert_eq!(full.lookup(&q[start..]), refreshed.lookup(&q[start..]));
                }
            }
            assert!(Arc::ptr_eq(&refreshed, &db.refresh().await?));
            let start = Instant::now();
            for _ in 0..10_000 {
                black_box(db.refresh().await?);
            }
            t[2] = start.elapsed().as_nanos() as f64 / 10_000.;
            for arm in [round % 2, 1 - round % 2] {
                t[3 + arm] = lookup(if arm == 0 { &full } else { &refreshed }, &queries);
            }
            assert!(t.iter().all(|&v| v > 0.));
            if round >= 2 {
                times[round - 2] = t;
            }
        }
        for t in times {
            println!(
                "pair_ns {mode} {} {} {} {} {}",
                t[0], t[1], t[2], t[3], t[4]
            );
        }
        println!(
            "median_ns {mode} {:?} ratio {:.3} wins {}/16",
            [0, 1, 2, 3, 4].map(|i| median(times.map(|row| row[i]))),
            median(times.map(|row| row[0] / row[1])),
            times.iter().filter(|row| row[0] > row[1]).count()
        );
    }
    drop(db);
    fs::remove_dir_all(path)?;
    Ok(())
}
