use engramer::Memory;
use std::{
    hint::black_box,
    io::{self, BufRead, Write},
    time::Instant,
};

fn main() {
    let data: Vec<Vec<u32>> = io::stdin()
        .lock()
        .lines()
        .map(|l| {
            l.unwrap()
                .split_whitespace()
                .map(|s| s.parse().unwrap())
                .collect()
        })
        .collect();
    let (docs, queries) = data.split_at(256);
    let start = Instant::now();
    let memory = Memory::fit(black_box(docs), 512, 2, 5, 0.05).unwrap();
    let fit = start.elapsed();
    let start = Instant::now();
    let total: usize = queries
        .iter()
        .map(|q| black_box(memory.lookup(black_box(q))).len())
        .sum();
    let lookup = start.elapsed();
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "{} {} {} {} {}",
        fit.as_secs_f64(),
        lookup.as_secs_f64(),
        memory.len(),
        memory.nnz(),
        total
    )
    .unwrap();
    for q in queries {
        for &(k, v) in memory.lookup(q) {
            write!(out, "{k}:{v} ").unwrap();
        }
        writeln!(out).unwrap();
    }
}
