use engramer::Memory;
use std::{
    hint::black_box,
    io::{self, BufRead, Write},
    time::Instant,
};

fn main() {
    if std::env::args().nth(1).as_deref() == Some("--mode") {
        let workers = if cfg!(feature = "parallel-fit")
            && std::thread::available_parallelism().is_ok_and(|n| n.get() >= 4)
        {
            4
        } else {
            1
        };
        println!("Rust fit workers {workers} · single-thread lookup");
        return;
    }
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
    let exact = std::env::args().nth(1).as_deref() == Some("--exact");
    let mut emit = |q: &[u32]| {
        for &(k, v) in memory.lookup(q) {
            if exact {
                write!(out, "{k}:{} ", v.to_bits()).unwrap();
            } else {
                write!(out, "{k}:{v} ").unwrap();
            }
        }
        writeln!(out).unwrap();
    };
    for q in queries {
        emit(q);
    }
    if exact {
        for doc in docs {
            for end in 2..doc.len() {
                for n in 2..=end.min(5) {
                    emit(&doc[end - n..end]);
                }
            }
        }
    }
}
