//! Port of upstream ver.0.03 `tests/test_continuation.py`: owner-bound,
//! memory-supported continuation corrections, exercised at the Rust apply
//! surface (`generation::Processor::continuation`). Upstream drives a tiny
//! GPT-2 generation loop; the port models the correction application
//! directly, per the generation-module contract, and reorders beams the way
//! the HF loop would.
use engramer::generation::Processor;
use engramer::routing::PromptIndex;
use engramer::{Memory, Online};
use std::collections::HashMap;

// Vocab: [PAD] [UNK] city address of 01 02 is New North Town Bay rent
const VOCAB: &str = "[PAD] [UNK] city address of 01 02 is New North Town Bay rent";

fn ids(text: &str) -> Vec<u32> {
    let map: HashMap<&str, u32> = VOCAB
        .split_whitespace()
        .enumerate()
        .map(|(i, w)| (w, i as u32))
        .collect();
    text.split_whitespace()
        .map(|w| map.get(w).copied().unwrap_or(1))
        .collect()
}

const NEW: usize = 8;
const NORTH: usize = 9;
const TOWN: usize = 10;
const BAY: usize = 11;

/// The `case` fixture: memory, padded query rows, routes, canonical prompts
/// and answers. "rent 01 is" embeds orthogonally and rejects.
type Case = (
    Memory,
    Vec<Vec<u32>>,
    Vec<Option<usize>>,
    Vec<Vec<u32>>,
    Vec<Vec<u32>>,
);

fn case() -> Case {
    let mut index = PromptIndex::default();
    index.add("city of 01 is", &[1., 0.]).unwrap();
    index.add("city of 02 is", &[1., 0.]).unwrap();
    let queries = ["02 address", "address of 01", "rent 01 is"];
    let embed = |t: &str| {
        if t.split_whitespace().any(|w| w == "rent") {
            [0f32, 1.]
        } else {
            [1f32, 0.]
        }
    };
    let routes: Vec<Option<usize>> = queries
        .iter()
        .map(|q| index.route(q, &embed(q)).unwrap())
        .collect();
    assert_eq!(routes, [Some(1), Some(0), None]);
    let width = 4;
    let rows: Vec<Vec<u32>> = queries
        .iter()
        .map(|q| {
            let mut ids = ids(q);
            while ids.len() < width {
                ids.insert(0, 0); // [PAD], left padding
            }
            ids
        })
        .collect();
    let canonical = vec![ids("city of 01 is"), ids("city of 02 is")];
    let answers = vec![ids("New North Town"), ids("New North Bay")];
    // Both answers collide at the last step: the only suffix is "New North".
    let docs: Vec<Vec<u32>> = canonical
        .iter()
        .zip(&answers)
        .map(|(c, a)| c.iter().copied().chain(a.iter().copied()).collect())
        .chain([ids("New Town Bay")])
        .collect();
    let memory = Memory::fit(&docs, VOCAB.split_whitespace().count() as u32, 2, 2, 0.05).unwrap();
    (memory, rows, routes, canonical, answers)
}

#[test]
fn bound_to_retrieved_owner_across_beam_orders() {
    let (memory, rows, routes, canonical, answers) = case();
    let proc = Processor::continuation(&memory, &rows, &routes, &canonical, &answers, 1.).unwrap();
    let stride = 13usize;
    let batch = rows.len();
    // Beams in registration order and reversed: each bound row must follow
    // its own owner's answer regardless of the beam order.
    for beams in [(0..batch).collect::<Vec<_>>(), (0..batch).rev().collect()] {
        let prefixes: Vec<Vec<u32>> = beams.iter().map(|&i| rows[i].clone()).collect();
        let mut scores = vec![0f32; batch * stride];
        proc.apply_batch(&prefixes, &mut scores, stride).unwrap();
        // Score row j belongs to prefix row j (= query rows[beams[j]]).
        // Step 0 biases every bound beam toward "New"; the rejected row
        // stays untouched in both orders.
        for (j, prefix) in prefixes.iter().enumerate() {
            let bound = routes[beams[j]].is_some();
            let new_bias = scores[j * stride + NEW] > 0.;
            assert_eq!(new_bias, bound, "row {j} of order {beams:?}");
            let _ = prefix;
        }
        // Step 1: North for both bound paths.
        let mut step1 = prefixes.clone();
        for row in &mut step1 {
            row.push(NEW as u32);
        }
        let mut scores1 = vec![0f32; batch * stride];
        proc.apply_batch(&step1, &mut scores1, stride).unwrap();
        for (j, _) in prefixes.iter().enumerate() {
            let north_bias = scores1[j * stride + NORTH] > 0.;
            assert_eq!(north_bias, routes[beams[j]].is_some(), "step1 row {j}");
        }
        // Step 2: answers diverge - Town for owner 0, Bay for owner 1. The
        // beam bound to "02 address" (row 0's query) is owner 1's answer.
        let mut step2 = step1.clone();
        for row in &mut step2 {
            row.push(NORTH as u32);
        }
        let mut scores2 = vec![0f32; batch * stride];
        proc.apply_batch(&step2, &mut scores2, stride).unwrap();
        for beam in 0..batch {
            let bound = routes[beams[beam]].is_some();
            let Some(owner) = routes[beams[beam]] else {
                assert_eq!(&scores2[beam * stride..(beam + 1) * stride], &[0.; 13]);
                continue;
            };
            let _ = bound;
            let want = answers[owner][2] as usize;
            assert!(scores2[beam * stride + want] > 0.);
        }
    }
}

#[test]
fn beams_masks_rejection_and_collision() {
    let (memory, rows, routes, canonical, answers) = case();
    let proc = Processor::continuation(&memory, &rows, &routes, &canonical, &answers, 1.).unwrap();
    let town = answers[0][2];
    // A rejected query would trigger ordinary suffix lookup in generation;
    // the bound processor must not leak it.
    assert!(!memory.lookup(&rows[2]).is_empty());
    // Beams: [ids1, ids0, ids2, ids1, ids0, ids0] with the last prompt
    // mutated so it binds nothing.
    let mut beams: Vec<Vec<u32>> = vec![
        rows[1].clone(),
        rows[0].clone(),
        rows[2].clone(),
        rows[1].clone(),
        rows[0].clone(),
        rows[0].clone(),
    ];
    beams[5][0] = town; // unbound prompt
    let suffix = |mutate: bool| -> Vec<Vec<u32>> {
        (0..6)
            .map(|i| {
                vec![
                    if mutate && i == 3 {
                        BAY as u32
                    } else {
                        NEW as u32
                    },
                    NORTH as u32,
                ]
            })
            .collect()
    };
    let prefixes: Vec<Vec<u32>> = beams
        .iter()
        .zip(suffix(true))
        .map(|(b, s)| b.iter().copied().chain(s).collect())
        .collect();
    let stride = 15usize;
    let cell = |row: usize, token: usize| row * stride + token;
    let mut scores = vec![0f32; 6 * stride];
    scores[cell(0, BAY)] = 100.; // a large base preference for generation
    scores[cell(4, BAY)] = f32::NEG_INFINITY; // an existing mask
    let original = scores.clone();
    proc.apply_batch(&prefixes, &mut scores, stride).unwrap();
    // The memory supports both continuations after "New North".
    let weights = memory.lookup(&[NEW as u32, NORTH as u32]);
    assert!(weights.iter().any(|&(t, _)| t == TOWN as u32));
    assert!(weights.iter().any(|&(t, _)| t == BAY as u32));
    let bay_weight = weights.iter().find(|&&(t, _)| t == BAY as u32).unwrap().1;
    let town_weight = weights.iter().find(|&&(t, _)| t == TOWN as u32).unwrap().1;
    // Row 0 = query "address of 01" -> owner 0 -> Town at step 2, biased
    // from its zero base. (The 100 at Bay is generation's argmax preference;
    // the processor stays additive either way.)
    assert!((scores[cell(0, TOWN)] - town_weight).abs() < 1e-5);
    // Row 1 = query "02 address" -> owner 1 -> Bay.
    assert!((scores[stride + BAY] - bay_weight).abs() < 1e-5);
    // Row 3 diverged at the first step even though its last token agrees.
    assert_eq!(&scores[3 * stride..4 * stride], &[0.; 15]);
    // Row 4's mask stays -inf: additive, never NaN.
    assert_eq!(scores[4 * stride + BAY], f32::NEG_INFINITY);
    // Rows 2 and 5 are unbound.
    assert_eq!(&scores[2 * stride..3 * stride], &[0.; 15]);
    assert_eq!(&scores[5 * stride..6 * stride], &[0.; 15]);
    let _ = original;
    // One step past the end of every path: no corrections fire.
    let mut past: Vec<Vec<u32>> = prefixes.clone();
    for row in &mut past {
        row.push(NEW as u32);
    }
    let mut scores_past = vec![0f32; 6 * stride];
    proc.apply_batch(&past, &mut scores_past, stride).unwrap();
    assert_eq!(scores_past, vec![0f32; 6 * stride]);
    // At step 0 the unbound mutated prompt alone stays untouched while the
    // bound rows receive their first answer token.
    let mut first = vec![0f32; 6 * stride];
    proc.apply_batch(&beams, &mut first, stride).unwrap();
    assert_eq!(&first[2 * stride..3 * stride], &[0.; 15]);
    assert_eq!(&first[5 * stride..6 * stride], &[0.; 15]);
    assert!(first[cell(0, NEW)] > 0.);
    assert!(first[stride + NEW] > 0.);
}

#[test]
fn missing_path_stays_inactive_and_variable_lengths() {
    let (memory, rows, routes, canonical, answers) = case();
    let (new, north, town, bay) = (NEW, NORTH, TOWN, BAY);
    let paths = vec![vec![new as u32], vec![new as u32, town as u32, bay as u32]];
    // The owner-1 memory does not support Town after (is, New).
    let context: Vec<u32> = canonical[1].iter().copied().chain([new as u32]).collect();
    assert!(
        !memory
            .lookup(&context)
            .iter()
            .any(|&(t, _)| t == town as u32)
    );
    // ...but Bay is supported after (New, Town) - the path must not
    // reactivate there for the truncated owner-0 path.
    assert!(
        memory
            .lookup(&[new as u32, town as u32])
            .iter()
            .any(|&(t, _)| t == bay as u32)
    );
    let proc = Processor::continuation(&memory, &rows, &routes, &canonical, &paths, 1.).unwrap();
    let stride = 13usize;
    let cell = |row: usize, token: usize| row * stride + token;
    let mut scores = vec![0f32; rows.len() * stride];
    proc.apply_batch(&rows, &mut scores, stride).unwrap();
    // Step 0 biases both bound rows toward "New"; the rejected query stays.
    assert!(scores[cell(0, new)] > 0.);
    assert!(scores[cell(1, new)] > 0.);
    assert_eq!(&scores[2 * stride..3 * stride], &[0.; 13]);
    // After "New" both truncated paths are exhausted.
    for prefix in [vec![new], vec![new, town]].iter() {
        let extended: Vec<Vec<u32>> = rows
            .iter()
            .map(|r| {
                r.iter()
                    .copied()
                    .chain(prefix.iter().map(|&x| x as u32))
                    .collect()
            })
            .collect();
        let mut scores_x = vec![0f32; rows.len() * stride];
        proc.apply_batch(&extended, &mut scores_x, stride).unwrap();
        assert_eq!(scores_x, vec![0f32; rows.len() * stride]);
    }
    // The legacy first-token processor receives nothing past its width.
    let canonical_refs: Vec<Option<&[u32]>> = routes
        .iter()
        .map(|r| r.map(|o| canonical[o].as_slice()))
        .collect();
    let legacy = Processor::first(&memory, &rows, &canonical_refs, 1.).unwrap();
    let mut scores_l = vec![0f32; rows.len() * stride];
    let long: Vec<Vec<u32>> = rows
        .iter()
        .map(|r| r.iter().copied().chain([new as u32]).collect())
        .collect();
    legacy.apply_batch(&long, &mut scores_l, stride).unwrap();
    assert_eq!(scores_l, vec![0f32; rows.len() * stride]);
    // Paths with no memory-supported step never fire.
    let no_support = Processor::continuation(
        &memory,
        &rows,
        &routes,
        &canonical,
        &[vec![north as u32], vec![town as u32]],
        1.,
    )
    .unwrap();
    let mut scores_n = vec![0f32; rows.len() * stride];
    no_support
        .apply_batch(&rows, &mut scores_n, stride)
        .unwrap();
    assert_eq!(scores_n, vec![0f32; rows.len() * stride]);
    let _ = answers;
}

#[test]
fn invalid_paths() {
    let (memory, rows, routes, canonical, _answers) = case();
    let mk = |answers: &[Vec<u32>]| {
        Processor::continuation(&memory, &rows, &routes, &canonical, answers, 1.).is_err()
    };
    // An empty continuation row.
    assert!(mk(&[vec![], vec![1]]));
    // Out-of-vocabulary token.
    assert!(mk(&[vec![1], vec![99]]));
    // Count must match the canonical prompts.
    assert!(mk(&[vec![1]]));
    // Valid rows pass.
    assert!(!mk(&[vec![1], vec![2]]));
}

#[test]
fn same_input_conflicting_later_tokens() {
    let (memory, rows, _routes, canonical, answers) = case();
    // Identical model inputs bound to different owners must refuse.
    let rows2 = vec![rows[0].clone(), rows[0].clone()];
    let routes2 = vec![Some(0usize), Some(1)];
    let err = Processor::continuation(&memory, &rows2, &routes2, &canonical, &answers, 1.)
        .err()
        .expect("must refuse");
    assert!(err.contains("identical model inputs"), "{err}");
}

#[test]
fn mixed_lengths_and_low_precision_overflow() {
    let (memory, rows, routes, canonical, answers) = case();
    let (new, north) = (NEW, NORTH);
    let paths = vec![vec![new as u32], answers[1].clone()];
    let proc = Processor::continuation(&memory, &rows, &routes, &canonical, &paths, 1.).unwrap();
    let stride = 13usize;
    let prefixes: Vec<Vec<u32>> = rows
        .iter()
        .map(|r| r.iter().copied().chain([new as u32]).collect())
        .collect();
    let cell = |row: usize, token: usize| row * stride + token;
    let mut scores = vec![0f32; rows.len() * stride];
    proc.apply_batch(&prefixes, &mut scores, stride).unwrap();
    // Row 0 follows owner 1's full path; rows 1-2 have no step at index 1.
    assert!(scores[cell(0, north)] > 0.);
    assert_eq!(scores[stride..], vec![0f32; 2 * stride]);
    // A strength whose product with the memory weight overflows f32 keeps
    // the base score instead of writing an infinity (upstream's fp16 guard,
    // adapted: 2e38 * weight overflows, and -inf + inf would be NaN).
    let huge = Processor::continuation(&memory, &rows, &routes, &canonical, &paths, 2e38).unwrap();
    let cell = |row: usize, token: usize| row * stride + token;
    let mut hot = vec![0f32; rows.len() * stride];
    hot[cell(0, new)] = f32::NEG_INFINITY;
    let snapshot = hot.clone();
    huge.apply_batch(&rows, &mut hot, stride).unwrap();
    // Row 0: -inf + inf would be NaN - the guard keeps -inf. Row 1: the
    // overflowed bias keeps its zero base. No row moves.
    assert_eq!(hot, snapshot);
}

#[test]
fn same_owner_rows_share_one_snapshot() {
    let (memory, rows, _routes, canonical, answers) = case();
    // Two rows bound to the same owner (same text) share the cached path -
    // no conflict.
    let rows2 = vec![rows[0].clone(), rows[0].clone()];
    let routes2 = vec![Some(1usize), Some(1)];
    assert!(Processor::continuation(&memory, &rows2, &routes2, &canonical, &answers, 1.).is_ok());
    // Unbound rows never conflict either.
    let routes3 = vec![None, None];
    assert!(Processor::continuation(&memory, &rows2, &routes3, &canonical, &answers, 1.).is_ok());
    let mut online = Online::new(engramer::Config {
        vocab: 4,
        min: 1,
        max: 1,
        min_count: 1,
        l1: 0.05,
    })
    .unwrap();
    online.update(&[vec![0, 1]]).unwrap();
    let _ = online.snapshot().unwrap();
}
