//! Generalization cell: recall transfer and foil flips on unseen wording
//! (Research 716's stated weakest point). Deterministic - seeded splitmix64,
//! no timing claims. Fits synthetic questions (repeated main tails plus one
//! singleton noise tail per question) and probes the memory boundary:
//!
//! - `recall_main` - top-1 recall on the trained decisive windows, per order;
//! - `recall_noise` - top-1 recall on the singleton noise windows;
//! - `transfer` - the trained decisive suffix behind novel filler tokens;
//! - `foil_main` / `foil_noise` - probes sharing a trained suffix with a
//!   different question and a different expected token (any fire is a flip);
//! - `novel` - all-novel probes must decline (empty row).
//!
//! The grid sweeps main-tail repeats `K` against the `fit_with` count
//! floor: the floor can only remove flips from windows whose observation
//! count sits below it, never from repeated windows. Writes
//! `bench/generalization.json` and prints a table.
use engramer::Memory;
use std::{collections::HashSet, env, fs, io::Write};

const VOCAB: u32 = 512;
const POOL: u32 = 256;
const DISC: u32 = 256;
const TARGET: u32 = 320;
const NOVEL: u32 = 384;
const QUESTIONS: usize = 64;
const MIN_ORDER: usize = 2;
const MAX_ORDER: usize = 5;
const L1: f64 = 0.05;
const SEED: u64 = 0x5EED_0000_0000_0015;
const REPEATS: [usize; 2] = [1, 4];
const FLOORS: [u64; 4] = [1, 2, 4, 5];

struct SplitMix64(u64);
impl SplitMix64 {
    fn below(&mut self, n: u32) -> u32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) % u64::from(n)) as u32
    }
    fn tokens(&mut self, n: usize) -> Vec<u32> {
        (0..n).map(|_| self.below(POOL)).collect()
    }
}

struct Question {
    filler: Vec<u32>,
    main_tail: Vec<u32>,
    noise_tail: Vec<u32>,
    target: u32,
}

struct Fixture {
    questions: Vec<Question>,
    docs: Vec<Vec<u32>>,
}

fn build_fixture(repeats: usize) -> Fixture {
    let mut rng = SplitMix64(SEED);
    let mut used_main = HashSet::new();
    let mut used_noise = HashSet::new();
    let mut questions = Vec::with_capacity(QUESTIONS);
    let mut docs = Vec::new();
    for i in 0..QUESTIONS {
        let disc = [
            DISC + i as u32,
            DISC + ((i * 31 + 7) % QUESTIONS) as u32,
            DISC + ((i * 17 + 3) % QUESTIONS) as u32,
        ];
        let filler = rng.tokens(3);
        let main_tail = rng.tokens(4);
        let noise_tail = rng.tokens(4);
        let target = TARGET + i as u32;
        // The decisive pairs are the probed surface; keep every question's
        // pair unique so each decisive row holds exactly one target.
        let pair = |t: &[u32]| [t[2], t[3]];
        assert!(used_main.insert(pair(&main_tail)), "main pair collision");
        assert!(
            used_noise.insert(pair(&noise_tail)) && !used_main.contains(&pair(&noise_tail)),
            "noise pair collision"
        );
        let mut main = disc.to_vec();
        main.extend_from_slice(&filler);
        main.extend_from_slice(&main_tail);
        main.push(target);
        let mut noise = disc.to_vec();
        noise.extend_from_slice(&rng.tokens(3));
        noise.extend_from_slice(&noise_tail);
        noise.push(target);
        for _ in 0..repeats {
            docs.push(main.clone());
        }
        docs.push(noise);
        questions.push(Question {
            filler,
            main_tail,
            noise_tail,
            target,
        });
    }
    Fixture { questions, docs }
}

#[derive(Clone, Copy)]
enum Kind {
    Main(usize),
    Noise,
    Transfer,
    FoilMain,
    FoilNoise,
    Novel,
}

const KINDS: usize = 9;
const MAIN0: usize = 0;
const NOISE: usize = 4;
const TRANSFER: usize = 5;
const FOIL_MAIN: usize = 6;
const FOIL_NOISE: usize = 7;
const NOVEL_K: usize = 8;

fn kind_index(kind: Kind) -> usize {
    match kind {
        Kind::Main(n) => MAIN0 + n,
        Kind::Noise => NOISE,
        Kind::Transfer => TRANSFER,
        Kind::FoilMain => FOIL_MAIN,
        Kind::FoilNoise => FOIL_NOISE,
        Kind::Novel => NOVEL_K,
    }
}

fn probes(fx: &Fixture) -> Vec<(Kind, Vec<u32>, u32, bool)> {
    let mut out = Vec::new();
    for (i, q) in fx.questions.iter().enumerate() {
        let truth = q.target;
        let other = TARGET + ((i + 1) % QUESTIONS) as u32;
        let mt = &q.main_tail;
        let nt = &q.noise_tail;
        let f = &q.filler;
        for (n, ids) in [
            (0usize, mt[2..4].to_vec()),
            (1, mt[1..4].to_vec()),
            (2, mt.clone()),
            (3, [f[2], mt[0], mt[1], mt[2], mt[3]].to_vec()),
        ] {
            out.push((Kind::Main(n), ids, truth, false));
        }
        out.push((Kind::Noise, nt[2..4].to_vec(), truth, false));
        out.push((Kind::Noise, nt[1..4].to_vec(), truth, false));
        out.push((
            Kind::Transfer,
            vec![NOVEL, NOVEL, NOVEL, mt[2], mt[3]],
            truth,
            false,
        ));
        out.push((
            Kind::Transfer,
            vec![NOVEL, NOVEL, mt[1], mt[2], mt[3]],
            truth,
            false,
        ));
        out.push((Kind::FoilMain, vec![NOVEL, mt[2], mt[3]], other, true));
        out.push((Kind::FoilNoise, vec![NOVEL, nt[2], nt[3]], other, true));
        out.push((Kind::Novel, vec![NOVEL, NOVEL], truth, false));
        out.push((Kind::Novel, vec![NOVEL, NOVEL, NOVEL], truth, false));
        out.push((Kind::Novel, vec![NOVEL; 5], truth, false));
    }
    out
}

#[derive(Default)]
struct Family {
    probes: usize,
    fired: usize,
    top1: usize,
    flip: usize,
    declined: usize,
    weight_sum: f64,
}

impl Family {
    fn record(&mut self, row: &[(u32, f32)], truth: u32, flip_axis: bool) {
        self.probes += 1;
        if row.is_empty() {
            self.declined += 1;
            return;
        }
        self.fired += 1;
        let Some((token, weight)) = row.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1)) else {
            unreachable!("non-empty row without entries");
        };
        self.weight_sum += f64::from(weight);
        if token == truth {
            self.top1 += 1;
        } else if flip_axis {
            self.flip += 1;
        }
    }
    fn rate(&self, hit: usize) -> f64 {
        if self.probes == 0 {
            0.0
        } else {
            hit as f64 / self.probes as f64
        }
    }
    fn mean_weight(&self) -> f64 {
        if self.fired == 0 {
            0.0
        } else {
            self.weight_sum / self.fired as f64
        }
    }
}

struct Cell {
    repeats: usize,
    min_count: u64,
    entries: usize,
    nnz: usize,
    families: [Family; KINDS],
}

fn run_cell(fx: &Fixture, mem: Option<&Memory>, repeats: usize, min_count: u64) -> Cell {
    let mut families = std::array::from_fn(|_| Family::default());
    for (kind, ids, truth, flip_axis) in probes(fx) {
        // An absent memory (the count floor removed every context) declines
        // every probe by construction.
        let row = match mem {
            Some(m) => m.lookup(&ids),
            None => &[] as &[(u32, f32)],
        };
        families[kind_index(kind)].record(row, truth, flip_axis);
    }
    let (entries, nnz) = match mem {
        Some(m) => (m.len(), m.nnz()),
        None => (0, 0),
    };
    Cell {
        repeats,
        min_count,
        entries,
        nnz,
        families,
    }
}

fn main() {
    let out_path = env::args()
        .nth(1)
        .unwrap_or_else(|| "bench/generalization.json".into());
    let fixtures: Vec<(usize, Fixture)> = REPEATS.iter().map(|&r| (r, build_fixture(r))).collect();
    for (_, fx) in &fixtures {
        assert!(
            fx.docs.iter().flatten().all(|&t| t < NOVEL),
            "novel tokens leaked into training docs"
        );
    }
    let mut cells = Vec::new();
    for &(repeats, ref fx) in &fixtures {
        for &min_count in &FLOORS {
            // An Err here means the count floor removed every context: the
            // None memory declines every probe below.
            let mem = Memory::fit_with(&fx.docs, VOCAB, MIN_ORDER, MAX_ORDER, L1, min_count).ok();
            let cell = run_cell(fx, mem.as_ref(), repeats, min_count);
            if repeats == REPEATS[1] && min_count == 1 {
                let full: usize = cell.families[MAIN0..MAIN0 + 4].iter().map(|f| f.top1).sum();
                assert_eq!(
                    full,
                    4 * QUESTIONS,
                    "fixture degenerate: strongest cell missed trained main windows"
                );
                assert!(cell.entries > 0, "unexpected empty memory");
            }
            cells.push(cell);
        }
    }

    let mut out = fs::File::create(&out_path).expect("create output");
    writeln!(out, "{{").unwrap();
    writeln!(
        out,
        "  \"cell\": \"research 716 generalization - recall transfer and foil flips\","
    )
    .unwrap();
    writeln!(out, "  \"seed\": {SEED},").unwrap();
    writeln!(
        out,
        "  \"fixture\": {{\"vocab\": {VOCAB}, \"questions\": {QUESTIONS}, \"noise_docs_per_question\": 1, \"orders\": [{MIN_ORDER}, {MAX_ORDER}], \"l1\": {L1}}},"
    )
    .unwrap();
    writeln!(out, "  \"cells\": [").unwrap();
    for (n, cell) in cells.iter().enumerate() {
        let comma = if n + 1 == cells.len() { "" } else { "," };
        write_cell(out.by_ref(), cell, comma);
    }
    writeln!(out, "  ]").unwrap();
    writeln!(out, "}}").unwrap();

    println!(
        "| K | min_count | memory | recall_main | recall_noise | transfer | foil_main flip | foil_noise flip | novel decline |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for cell in &cells {
        let mains = &cell.families[MAIN0..MAIN0 + 4];
        let hit: usize = mains.iter().map(|f| f.top1).sum();
        let total: usize = mains.iter().map(|f| f.probes).sum();
        let main_rate = if total == 0 {
            "n/a".to_string()
        } else {
            format!("{:.3}", hit as f64 / total as f64)
        };
        println!(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} |",
            cell.repeats,
            cell.min_count,
            if cell.entries == 0 { "empty" } else { "full" },
            main_rate,
            fmt(&cell.families[NOISE], cell.families[NOISE].top1),
            fmt(&cell.families[TRANSFER], cell.families[TRANSFER].top1),
            fmt(&cell.families[FOIL_MAIN], cell.families[FOIL_MAIN].flip),
            fmt(&cell.families[FOIL_NOISE], cell.families[FOIL_NOISE].flip),
            fmt(&cell.families[NOVEL_K], cell.families[NOVEL_K].declined),
        );
    }
}

fn fmt(f: &Family, hit: usize) -> String {
    if f.probes == 0 {
        "n/a".into()
    } else {
        format!("{:.3}", f.rate(hit))
    }
}

fn write_cell(mut out: impl Write, cell: &Cell, comma: &str) {
    let mains = &cell.families[MAIN0..MAIN0 + 4];
    let probes: usize = mains.iter().map(|f| f.probes).sum();
    let fired: usize = mains.iter().map(|f| f.fired).sum();
    let top1: usize = mains.iter().map(|f| f.top1).sum();
    let by_len: Vec<String> = mains
        .iter()
        .enumerate()
        .map(|(n, f)| format!("\"{}\": {:.6}", MIN_ORDER + n, f.rate(f.top1)))
        .collect();
    writeln!(out, "    {{").unwrap();
    writeln!(out, "      \"repeats\": {},", cell.repeats).unwrap();
    writeln!(out, "      \"min_count\": {},", cell.min_count).unwrap();
    writeln!(out, "      \"memory_entries\": {},", cell.entries).unwrap();
    writeln!(out, "      \"nnz\": {},", cell.nnz).unwrap();
    writeln!(
        out,
        "      \"recall_main\": {{\"probes\": {probes}, \"fired\": {fired}, \"top1\": {top1}, \"rate\": {:.6}, \"by_len\": {{{}}}}},",
        if probes == 0 { 0.0 } else { top1 as f64 / probes as f64 },
        by_len.join(", ")
    )
    .unwrap();
    writeln!(
        out,
        "      \"recall_noise\": {{\"probes\": {}, \"fired\": {}, \"top1\": {}, \"rate\": {:.6}, \"mean_top_weight\": {:.6}}},",
        cell.families[NOISE].probes,
        cell.families[NOISE].fired,
        cell.families[NOISE].top1,
        cell.families[NOISE].rate(cell.families[NOISE].top1),
        cell.families[NOISE].mean_weight()
    )
    .unwrap();
    writeln!(
        out,
        "      \"transfer\": {{\"probes\": {}, \"fired\": {}, \"top1\": {}, \"rate\": {:.6}, \"mean_top_weight\": {:.6}}},",
        cell.families[TRANSFER].probes,
        cell.families[TRANSFER].fired,
        cell.families[TRANSFER].top1,
        cell.families[TRANSFER].rate(cell.families[TRANSFER].top1),
        cell.families[TRANSFER].mean_weight()
    )
    .unwrap();
    writeln!(
        out,
        "      \"foil_main\": {{\"probes\": {}, \"fired\": {}, \"flip\": {}, \"flip_rate\": {:.6}, \"mean_top_weight\": {:.6}}},",
        cell.families[FOIL_MAIN].probes,
        cell.families[FOIL_MAIN].fired,
        cell.families[FOIL_MAIN].flip,
        cell.families[FOIL_MAIN].rate(cell.families[FOIL_MAIN].flip),
        cell.families[FOIL_MAIN].mean_weight()
    )
    .unwrap();
    writeln!(
        out,
        "      \"foil_noise\": {{\"probes\": {}, \"fired\": {}, \"flip\": {}, \"flip_rate\": {:.6}, \"mean_top_weight\": {:.6}}},",
        cell.families[FOIL_NOISE].probes,
        cell.families[FOIL_NOISE].fired,
        cell.families[FOIL_NOISE].flip,
        cell.families[FOIL_NOISE].rate(cell.families[FOIL_NOISE].flip),
        cell.families[FOIL_NOISE].mean_weight()
    )
    .unwrap();
    writeln!(
        out,
        "      \"novel\": {{\"probes\": {}, \"declined\": {}, \"decline_rate\": {:.6}}}",
        cell.families[NOVEL_K].probes,
        cell.families[NOVEL_K].declined,
        cell.families[NOVEL_K].rate(cell.families[NOVEL_K].declined)
    )
    .unwrap();
    writeln!(out, "    }}{comma}").unwrap();
}
