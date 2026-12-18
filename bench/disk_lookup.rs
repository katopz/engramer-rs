//! Paired public API comparison. Build instructions in bench/README.md.
use std::{error::Error, hint::black_box, path::Path, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
const CALLS: usize = 10_000;
const PAIRS: usize = 16;

fn measure(mut lookup: impl FnMut() -> Result<Vec<(u32, f32)>>) -> Result<f64> {
    let start = Instant::now();
    for _ in 0..CALLS {
        black_box(lookup()?);
    }
    let elapsed = start.elapsed().as_nanos();
    assert!(elapsed > 0);
    Ok(elapsed as f64 / CALLS as f64)
}

fn median(mut values: [f64; PAIRS]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    (values[PAIRS / 2 - 1] + values[PAIRS / 2]) / 2.0
}

fn main() -> Result<()> {
    let dir = std::env::args_os()
        .nth(1)
        .ok_or("expected fresh directory")?;
    let dir = Path::new(&dir);
    std::fs::create_dir(dir)?;
    let docs = (1..=64).map(|t| vec![1, 2, 3, 4, 5, t]).collect::<Vec<_>>();
    let memory = engramer::Memory::fit(&docs, 128, 1, 5, 0.001)?;
    memory.save_ssd(dir)?;
    let base = baseline::disk::SsdMemory::open(dir)?;
    let trial = engramer::disk::SsdMemory::open(dir)?;
    for (name, query, size) in [
        ("hit", &[1, 2, 3, 4, 5][..], 64),
        ("backoff", &[9, 9, 9, 9, 5], 64),
        ("miss", &[9; 5], 0),
        ("invalid", &[999; 5], 0),
        ("singleton", &[1, 2], 1),
    ] {
        let expected = memory.lookup(query);
        assert_eq!(expected.len(), size);
        let old = || base.lookup(black_box(query));
        let new = || trial.lookup(black_box(query));
        for _ in 0..128 {
            assert_eq!(old()?, expected);
            assert_eq!(new()?, expected);
        }
        let mut a = [0.0; PAIRS];
        let mut b = [0.0; PAIRS];
        let mut ratios = [0.0; PAIRS];
        for i in 0..PAIRS {
            if i % 2 == 0 {
                a[i] = measure(old)?;
                b[i] = measure(new)?;
            } else {
                b[i] = measure(new)?;
                a[i] = measure(old)?;
            }
            ratios[i] = a[i] / b[i];
            println!("pair {name} {i} {:.3} {:.3}", a[i], b[i]);
        }
        let wins = ratios.iter().filter(|&&r| r > 1.0).count();
        println!(
            "median_ns {name} {:.2} {:.2} {:.4} {wins}/{PAIRS}",
            median(a),
            median(b),
            median(ratios)
        );
    }
    Ok(())
}
