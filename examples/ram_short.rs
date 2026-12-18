//! Compare repeated reads on two RAM snapshots of the same counts.
mod common;
use engramer::{Config, Memory, Online};
use std::{error::Error, fs, hint::black_box, time::Instant};
type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

fn read(memory: &Memory, queries: &[[u32; 3]]) -> u128 {
    let start = Instant::now();
    for key in queries {
        black_box(memory.lookup(black_box(key)));
    }
    start.elapsed().as_nanos()
}

fn main() -> Result<()> {
    let mut paths = std::env::args_os().skip(1).peekable();
    if paths.peek().is_none() {
        return Err("expected at least one corpus fixture".into());
    }
    println!("fixture prepare_ns ordinary_ns indexed_ns first_ordinary_ns prepare_and_first_ns");
    for path in paths {
        let path = std::path::Path::new(&path);
        let (vocab, docs, change, queries) = common::parse_fixture(&fs::read(path)?)?;
        let mut model = Online::new(Config {
            vocab,
            min: 1,
            max: 3,
            l1: 0.001,
            min_count: 1,
        })?;
        model.update(&docs)?;
        model.update(std::slice::from_ref(&change))?;
        let mut samples = Vec::with_capacity(32);
        for i in 0..36 {
            let mut a = model.snapshot()?;
            let mut b = model.snapshot()?;
            if i / 2 % 2 == 1 {
                std::mem::swap(&mut a, &mut b);
            }
            // Neither snapshot has been queried yet. Balance read order
            // independently of which snapshot was constructed first.
            let mut first = [0; 2];
            let mut prepare = 0;
            for arm in [i % 2, 1 - i % 2] {
                let start = Instant::now();
                if arm == 1 {
                    assert!(b.prepare_short_index());
                    prepare = start.elapsed().as_nanos();
                }
                let elapsed = read(if arm == 0 { &a } else { &b }, &queries);
                assert!(elapsed > 0);
                first[arm] = start.elapsed().as_nanos();
            }
            if i == 0 {
                eprintln!(
                    "{} rows={} corrections={} slot_bytes={}",
                    path.display(),
                    b.len(),
                    b.nnz(),
                    b.short_index_bytes()
                );
            }
            for doc in docs.iter().chain([&change]) {
                for end in 1..doc.len() {
                    for n in 1..=3.min(end) {
                        let k = &doc[end - n..end];
                        assert_eq!(a.lookup(k), b.lookup(k));
                    }
                }
            }
            for q in &queries {
                assert_eq!(a.lookup(q), b.lookup(q));
            }
            let mut times = [0; 2];
            for arm in [i % 2, 1 - i % 2] {
                times[arm] = read(if arm == 0 { &a } else { &b }, &queries);
            }
            assert!(prepare > 0 && times.iter().all(|&t| t > 0));
            if i >= 4 {
                samples.push((prepare, times, first));
            }
        }
        let name = path.file_stem().ok_or("fixture name")?.to_string_lossy();
        for (prepare, [a, b], [c, d]) in samples {
            println!("{name} {prepare} {a} {b} {c} {d}");
        }
    }
    Ok(())
}
