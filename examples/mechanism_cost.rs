//! ver.0.03 mechanism costs. Interleaved arms, medians of 15 pairs after two
//! warmups, release posture. Prints one JSON object.
use engramer::Memory;
use engramer::generation::Processor;
use engramer::semantic::{Scope, SemanticFitOptions, SemanticGate, SemanticIndex, TextEncoder};
use std::hint::black_box;
use std::time::Instant;

struct Encoder;
impl TextEncoder for Encoder {
    fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, String> {
        Ok(texts
            .iter()
            .map(|t| {
                let mut v = vec![0f32; 64];
                for (i, word) in t.split_whitespace().enumerate() {
                    let h = word.bytes().fold(2166136261u32, |a, b| {
                        (a ^ u32::from(b)).wrapping_mul(16777619)
                    });
                    v[i % 64] = f32::from_bits((h & 0x007f_ffff) | 0x3f80_0000) - 1.;
                }
                v
            })
            .collect())
    }
}

struct Timer {
    samples: Vec<f64>,
}

impl Timer {
    fn new() -> Self {
        Self {
            samples: Vec::new(),
        }
    }
    fn measure(&mut self, f: impl FnOnce()) {
        let start = Instant::now();
        f();
        self.samples.push(start.elapsed().as_secs_f64());
    }
    fn median_ms(&self) -> f64 {
        let mut s = self.samples.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        s[s.len() / 2] * 1000.
    }
}

fn main() {
    static E: Encoder = Encoder;
    // A realistic registration set: 200 canonical prompts over 40 numeric
    // buckets, 3 aliases each, 40 negatives, 120 pool rows.
    let prompts: Vec<String> = (0..200)
        .map(|i| {
            format!(
                "topic {} item {} detail",
                ["alpha", "beta", "gamma", "delta"][i % 4],
                i
            )
        })
        .collect();
    let prompts: Vec<&str> = prompts.iter().map(String::as_str).collect();
    let scopes: Vec<Scope> = (0..prompts.len())
        .map(|_| Scope::new(&["topic"], &[], &[], &["foreign"], &[], 0.).unwrap())
        .collect();
    let aliases: Vec<(usize, Vec<String>)> = (0..prompts.len())
        .map(|i| {
            (
                i,
                vec![
                    format!("alias {} item {}", ["one", "two", "three"][i % 3], i),
                    format!("alt {} item", i),
                ],
            )
        })
        .collect();
    let negatives: Vec<String> = (0..40).map(|i| format!("reject item {i}")).collect();
    let pool: Vec<String> = (40..160).map(|i| format!("pool item {i}")).collect();
    let opts = SemanticFitOptions {
        aliases,
        negatives,
        negative_pool: pool,
        hard_k: 8,
        ..Default::default()
    };

    let mut fit_t = Timer::new();
    let mut index = None;
    for round in 0..17 {
        if round == 2 {
            fit_t = Timer::new();
        }
        if round >= 2 {
            fit_t.measure(|| {
                index = Some(SemanticIndex::fit(&prompts, &scopes, &E, opts.clone()).expect("fit"));
            });
        } else {
            let _ = SemanticIndex::fit(&prompts, &scopes, &E, opts.clone());
        }
    }
    let index = index.expect("fitted");

    // Route lookup: 2,048 queries against the index.
    let queries: Vec<String> = (0..2048)
        .map(|i| {
            format!(
                "alias {} item {} extra words to make the query realistic {}",
                ["one", "two", "three"][i % 3],
                i % 200,
                i
            )
        })
        .collect();
    let query_refs: Vec<&str> = queries.iter().map(String::as_str).collect();
    let gate = SemanticGate::new([0.; SemanticGate::SIZE], 0.5).unwrap();
    let mut route_t = Timer::new();
    for round in 0..17 {
        if round == 2 {
            route_t = Timer::new();
        }
        if round >= 2 {
            route_t.measure(|| {
                let _ = black_box(index.candidates(&query_refs).expect("candidates"));
            });
        } else {
            let _ = black_box(index.candidates(&query_refs).expect("candidates"));
        }
    }

    // Calibrated sweep over a realistic calibration set.
    let cal: Vec<&str> = queries[..512].iter().map(String::as_str).collect();
    let labels: Vec<Option<usize>> = (0..512)
        .map(|i| if i % 5 == 4 { None } else { Some(i % 200) })
        .collect();
    let mut cal_t = Timer::new();
    for round in 0..17 {
        if round == 2 {
            cal_t = Timer::new();
        }
        if round >= 2 {
            cal_t.measure(|| {
                let _ = black_box(
                    gate.calibrated(&index, &cal, &labels, Some(0.05))
                        .expect("cal"),
                );
            });
        } else {
            let _ = black_box(
                gate.calibrated(&index, &cal, &labels, Some(0.05))
                    .expect("cal"),
            );
        }
    }

    // Continuation guard vs the single-token processor: 256 rows, 4 steps.
    let vocab = 512u32;
    let docs: Vec<Vec<u32>> = (0..256)
        .map(|i| {
            let base = (i * 7) as u32;
            (0..8)
                .map(|j| (base + j * 13) % vocab)
                .chain((i as u32 * 3..).map(|t| t % vocab).take(4))
                .collect()
        })
        .collect();
    let memory = Memory::fit(&docs, vocab, 2, 5, 0.05).expect("memory");
    let rows: Vec<Vec<u32>> = docs.iter().map(|d| d[..8].to_vec()).collect();
    let routes: Vec<Option<usize>> = (0..256).map(|i| Some(i % 256)).collect();
    let answers: Vec<Vec<u32>> = (0..256).map(|i| docs[i][8..].to_vec()).collect();
    let cont = Processor::continuation(&memory, &rows, &routes, &docs, &answers, 1.).unwrap();
    let first = Processor::first(
        &memory,
        &rows,
        &routes
            .iter()
            .map(|r| r.map(|o| docs[o].as_slice()))
            .collect::<Vec<_>>(),
        1.,
    )
    .unwrap();
    let mut prefixes: Vec<Vec<u32>> = rows.clone();
    for p in &mut prefixes {
        p.extend_from_slice(&answers[0][..2]);
    }
    let stride = vocab as usize;
    let mut scores = vec![0f32; 256 * stride];
    let mut cont_t = Timer::new();
    let mut first_t = Timer::new();
    for round in 0..17 {
        if round == 2 {
            cont_t = Timer::new();
            first_t = Timer::new();
        }
        if round >= 2 {
            for (t, f) in [(&mut cont_t, 0u8), (&mut first_t, 1)] {
                if f == 0 {
                    t.measure(|| cont.apply_batch(&prefixes, &mut scores, stride).unwrap());
                } else {
                    t.measure(|| first.apply_batch(&rows, &mut scores, stride).unwrap());
                }
            }
        } else {
            cont.apply_batch(&prefixes, &mut scores, stride).unwrap();
            first.apply_batch(&rows, &mut scores, stride).unwrap();
        }
    }

    println!(
        "{{\"semantic_index_fit_ms\": {:.3}, \"semantic_route_lookup_ms_per_2048\": {:.3}, \"semantic_route_lookup_us_per_query\": {:.3}, \"calibrated_sweep_ms_512\": {:.3}, \"continuation_apply_ms_256x4\": {:.3}, \"first_token_apply_ms_256\": {:.3}, \"arms\": 15, \"warmups\": 2}}",
        fit_t.median_ms(),
        route_t.median_ms(),
        route_t.median_ms() * 1000. / 2048.,
        cal_t.median_ms(),
        cont_t.median_ms(),
        first_t.median_ms(),
    );
}
