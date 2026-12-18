//! Interleaved live-store comparison, including the cost of making writes visible.
use engramer::{Config, Memory, Online, disk::OnlineMemory, turso_store::TursoStore};
use std::{error::Error, fs, hint::black_box, time::Instant};
type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let fixture = args.next();
    if args.next().is_some() {
        return Err("expected at most one fixture path".into());
    }
    let (vocab, docs, change, queries) = match fixture {
        Some(path) => parse_fixture(&fs::read(path)?)?,
        None => synthetic(),
    };
    let c = Config {
        vocab,
        min: 1,
        max: 3,
        l1: 0.001,
        min_count: 1,
    };
    let delta = [change];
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
        let mut initial = (0, 0);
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
            if step == 0 {
                initial = counts;
            } else {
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
            for doc in docs.iter().chain(delta.iter().take(step)) {
                for end in 1..doc.len() {
                    for n in 1..=end.min(c.max) {
                        let key = &doc[end - n..end];
                        assert_eq!(a.lookup(key), b.lookup(key));
                        assert_eq!(a.lookup(key), sql.reader().lookup(key)?);
                    }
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
        assert_eq!((black_box(&fitted).len(), fitted.nnz()), initial);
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

type Docs = Vec<Vec<u32>>;
type Fixture = (u32, Docs, Vec<u32>, Vec<[u32; 3]>);

fn parse_fixture(bytes: &[u8]) -> Result<Fixture> {
    // Retain the original single-stream format for the technical corpora.
    let (vocab, train, change, test) =
        match serde_json::from_slice::<(u32, Docs, Vec<u32>, Docs)>(bytes) {
            Ok(split) => split,
            Err(_) => {
                let (v, a, b, c): (u32, Vec<u32>, Vec<u32>, Vec<u32>) =
                    serde_json::from_slice(bytes)?;
                (v, vec![a], b, vec![c])
            }
        };
    if train.iter().map(Vec::len).sum::<usize>() != 4096
        || change.len() != 4
        || test.iter().any(|doc| doc.len() < 4)
        || test.iter().map(|doc| doc.len() - 3).sum::<usize>() != 4096
        || train
            .iter()
            .chain(&test)
            .chain([&change])
            .flatten()
            .any(|&id| id >= vocab)
    {
        return Err("invalid corpus fixture".into());
    }
    let queries = test
        .iter()
        .flat_map(|doc| doc.windows(4))
        .map(|w| [w[0], w[1], w[2]])
        .collect();
    Ok((vocab, train, change, queries))
}

fn synthetic() -> Fixture {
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
    (
        8192,
        vec![(0..4096).collect()],
        vec![1, 2, 3, 5000],
        queries,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn never_query_across_documents() -> Result<()> {
        let train = vec![vec![0; 2048], vec![1; 2048]];
        let delta = [0; 4];
        let test = vec![vec![1; 2051], vec![2; 2051]];
        let bytes = serde_json::to_vec(&(3, &train, delta, test))?;
        let (_, docs, _, queries) = parse_fixture(&bytes)?;
        assert_eq!(docs, train);
        assert_eq!(queries.len(), 4096);
        assert_eq!(queries[2047], [1; 3]);
        assert_eq!(queries[2048], [2; 3]);
        for bad in [
            vec![vec![0; 4098]],
            vec![vec![0; 4099], vec![]],
            vec![vec![3; 4099]],
        ] {
            assert!(parse_fixture(&serde_json::to_vec(&(3, &train, delta, bad))?).is_err());
        }
        let single = serde_json::to_vec(&(3, vec![1; 4096], delta, vec![2; 4099]))?;
        assert_eq!(parse_fixture(&single)?.3.len(), 4096);
        Ok(())
    }
}
