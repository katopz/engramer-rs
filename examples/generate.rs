//! Persistent sparse lookup worker for bench/generation.py.
//! First line is the vocabulary size, second the training sequence, then one query per line.
use engramer::Memory;
use std::io::{self, BufRead, Write};

fn parse(line: &str) -> Result<Vec<u32>, std::num::ParseIntError> {
    line.split_whitespace().map(str::parse).collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut lines = io::stdin().lock().lines();
    let vocab = lines.next().ok_or("missing vocabulary size")??.parse()?;
    let doc = parse(&lines.next().ok_or("missing document")??)?;
    let memory = Memory::fit(&[doc], vocab, 2, 5, 0.05)?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(out, "{} {}", memory.len(), memory.nnz())?;
    out.flush()?;
    for line in lines {
        for &(key, delta) in memory.lookup(&parse(&line?)?) {
            write!(out, "{key}:{delta} ")?;
        }
        writeln!(out)?;
        out.flush()?;
    }
    Ok(())
}
