//! Port of upstream ver.0.03 `tests/test_semantic.py`: selective semantic
//! routing and its generation boundary. Scenario-level parity: the Rust
//! surface is exercised with the same fixtures, scopes and queries, and the
//! few scalar assertions carry Python-computed goldens (noted inline,
//! generated against the pinned oracle via `bench/golden003.py`).

use engramer::generation::Processor;
use engramer::semantic::{
    NEGATION, Scope, SemanticFitOptions, SemanticGate, SemanticIndex, TextEncoder, normalize,
};
use std::collections::HashMap;

/// A deliberately imperfect encoder that confuses attributes of a badge.
struct Encode;
impl TextEncoder for Encode {
    fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, String> {
        Ok(texts
            .iter()
            .map(|t| {
                for (word, vec) in [
                    ("rent", [0., 0., 1.]),
                    ("date", [0., 1., 0.]),
                    ("case", [0.8, 0., 0.6]),
                    ("pass", [0.8, 0.6, 0.]),
                    ("ambiguous", [1., 1., 0.]),
                ] {
                    if t.split_whitespace().any(|w| w == word) {
                        return vec.to_vec();
                    }
                }
                vec![1., 0., 0.]
            })
            .collect())
    }
    fn fingerprint(&self) -> &str {
        "offline-test-encoder"
    }
}

fn scope() -> Scope {
    Scope::new(
        &["BADGE", "pass", "バッジ"],
        &["color", "色"],
        &["room", "号室"],
        &["lab", "rent", "研究室"],
        &[],
        0.,
    )
    .unwrap()
}

#[test]
fn features_and_non_overridable_veto() {
    static ENCODER: Encode = Encode;
    let idx = SemanticIndex::fit(
        &["badge color room 007"],
        &[scope()],
        &ENCODER,
        SemanticFitOptions {
            negatives: vec!["case 007".into()],
            ..Default::default()
        },
    )
    .unwrap();
    // Accept every candidate.
    let gate = SemanticGate::new([0.; SemanticGate::SIZE], 0.1).unwrap();
    let probes = [
        "not the badge color room 007",
        "００７号室のバッジの色ではなく",
        "LAB badge 007",
        "００７研究室のバッジの色",
        "case 007",
        "badge 007 008",
        "badge 7",
        "007",
        "current badge 007", // 'rent' is just a substring here.
    ];
    let candidates = idx.candidates(&probes).unwrap();
    for (owner, features) in candidates[..2].iter().flatten() {
        assert_eq!(*owner, 0);
        for key in [9, 10, 11, 12, 13] {
            // entity, relation, namespace, negation, has_negative.
            assert_eq!(
                features[key],
                1.,
                "{}",
                engramer::semantic::SEMANTIC_FIELDS[key]
            );
        }
        assert!((features[4] - 0.8).abs() < 1e-6); // negative_cosine
        assert!((features[5] - 0.2).abs() < 1e-6); // negative_gap
    }
    assert!(candidates[2..8].iter().all(|c| c.is_none()));
    assert_eq!(
        idx.match_many(&probes, 0.73, 0.05, Some(&gate)).unwrap(),
        [
            Some(0),
            Some(0),
            None,
            None,
            None,
            None,
            None,
            None,
            Some(0)
        ]
    );
    // A base ConfidenceGate is a compile-time mismatch for match_many, so the
    // upstream TypeError has no runtime equivalent here.
}

#[test]
fn same_id_other_owner_and_tied_scores() {
    static ENCODER: Encode = Encode;
    let idx = SemanticIndex::fit(
        &["badge color room 007", "badge date room 007"],
        &[Scope::default(), Scope::default()],
        &ENCODER,
        SemanticFitOptions {
            aliases: vec![(0, vec!["color badge 007".into()])],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        idx.match_many(
            &["007 badge", "badge date 007", "ambiguous 007"],
            0.73,
            0.05,
            None
        )
        .unwrap(),
        [Some(0), Some(1), None]
    );
    assert_eq!(idx.match_one("pass 007", 0.73, 0.1, None).unwrap(), Some(0));
    assert_eq!(idx.match_one("pass 007", 0.73, 0.3, None).unwrap(), None);
    assert_eq!(idx.match_one("pass 007", 0.9, 0.05, None).unwrap(), None);
    assert_eq!(idx.match_one("date 0007", 0.73, 0.05, None).unwrap(), None);
    assert_eq!(
        idx.match_one("date ００７", 0.73, 0.05, None).unwrap(),
        Some(1)
    );
}

#[test]
fn numeric_masked_alias_projection_is_not_reweighted_by_ids() {
    static ENCODER: Encode = Encode;
    let one = SemanticIndex::fit(
        &["badge room 007 is"],
        &[Scope::default()],
        &ENCODER,
        SemanticFitOptions {
            aliases: vec![(0, vec!["pass 007".into()])],
            ..Default::default()
        },
    )
    .unwrap();
    let two = SemanticIndex::fit(
        &["badge room 007 is", "badge room 008 is"],
        &[Scope::default(), Scope::default()],
        &ENCODER,
        SemanticFitOptions {
            aliases: vec![(0, vec!["pass 007".into()]), (1, vec!["pass 008".into()])],
            ..Default::default()
        },
    )
    .unwrap();
    let (one_m, two_m) = (
        one.projection().unwrap().matrix(),
        two.projection().unwrap().matrix(),
    );
    // Repeating a sentence per ID must not multiply its statistical weight.
    assert!(!close(&one_m, &identity(3), 1e-9));
    assert!(close(&one_m, &two_m, 1e-12));
    assert_eq!(
        two.match_many(
            &["pass 007", "pass 008", "pass 8", "pass"],
            0.73,
            0.05,
            None
        )
        .unwrap(),
        [Some(0), Some(1), None, None]
    );
    let err = SemanticIndex::fit(
        &["badge room 007 is", "badge room 008 is"],
        &[Scope::default(), Scope::default()],
        &ENCODER,
        SemanticFitOptions {
            projection_pairs: Some(vec![("pass 8".into(), 1)]),
            ..Default::default()
        },
    )
    .map(|_| ())
    .unwrap_err();
    assert!(err.contains("numeric"), "{err}");
}

fn close(a: &[Vec<f64>], b: &[Vec<f64>], atol: f64) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.len() == y.len() && x.iter().zip(y).all(|(&u, &v)| (u - v).abs() <= atol)
        })
}

fn identity(d: usize) -> Vec<Vec<f64>> {
    (0..d)
        .map(|i| (0..d).map(|j| usize::eq(&i, &j) as u32 as f64).collect())
        .collect()
}

#[test]
fn mining_matches_with_and_without_hard_negatives() {
    static ENCODER: Encode = Encode;
    let build = |k: usize| {
        // Upstream asserts the retained rows directly; the port checks the
        // same retained set through routing: mined bucket negatives now
        // compete and tie the winner out, while explicit negatives stay.
        SemanticIndex::fit(
            &["badge 007", "badge 008"],
            &[Scope::default(), Scope::default()],
            &ENCODER,
            SemanticFitOptions {
                negatives: vec!["rent 007".into()],
                negative_pool: vec![
                    "rent 007".into(),
                    "date 007".into(),
                    "case 007".into(),
                    "case 007".into(),
                    "pass 008".into(),
                    "case 009".into(),
                ],
                hard_k: k,
                ..Default::default()
            },
        )
        .unwrap()
    };
    let with_mining = build(1);
    let without = build(0);
    // With mining, per-bucket hard negatives tie the winner out.
    assert_eq!(
        with_mining.match_one("case 007", 0.73, 0.05, None).unwrap(),
        None
    );
    assert_eq!(
        with_mining.match_one("pass 008", 0.73, 0.05, None).unwrap(),
        None
    );
    // The unmined bucket-009 pool row never registers a positive competitor.
    assert_eq!(
        with_mining.match_one("case 009", 0.73, 0.05, None).unwrap(),
        None
    );
    // Without mining the bucket negative is absent, so the positive wins.
    assert_eq!(
        without.match_one("case 007", 0.73, 0.05, None).unwrap(),
        Some(0)
    );
    assert_eq!(
        without.match_one("pass 008", 0.73, 0.05, None).unwrap(),
        Some(1)
    );
    assert_eq!(
        without.match_one("case 009", 0.73, 0.05, None).unwrap(),
        None
    );
}

#[test]
fn non_numeric_owner_abstains_on_tied_negative() {
    static ENCODER: Encode = Encode;
    let idx = SemanticIndex::fit(
        &["badge color", "rent"],
        &[Scope::default(), Scope::default()],
        &ENCODER,
        SemanticFitOptions {
            negatives: vec!["another badge".into()],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        idx.match_many(&["badge", "rent", "rent 007", ""], 0.73, 0.05, None)
            .unwrap(),
        [None, Some(1), None, None]
    );
    assert!(idx.match_many(&[], 0.73, 0.05, None).unwrap().is_empty());
    assert_eq!(Scope::default().features("unseen"), [0.5, 0.5, 0.5]);
}

/// The fitted gate from upstream `test_gate_fit_calibration_and_roundtrip`.
/// Weights are a Python-computed golden; threshold parity gates the fit.
fn fit_example_gate(idx: &SemanticIndex) -> SemanticGate {
    let train = [
        "tell the badge color room 007",
        "007号室のバッジの色",
        "not the badge room 007",
        "007号室のバッジ以外",
    ];
    SemanticGate::fit(idx, &train, &[Some(0), Some(0), None, None], 0.01, 0.5).unwrap()
}

#[test]
fn gate_fit_matches_upstream_newton_solution() {
    static ENCODER: Encode = Encode;
    let idx = SemanticIndex::fit(
        &["badge color room 007"],
        &[scope()],
        &ENCODER,
        SemanticFitOptions {
            aliases: vec![(0, vec!["pass color 007".into()])],
            negatives: vec!["rent room 007".into()],
            ..Default::default()
        },
    )
    .unwrap();
    let gate = fit_example_gate(&idx);
    assert_eq!(gate.threshold(), 0.5);
    // Python-computed golden weights (rounded to 1e-9); the Rust fit must
    // reproduce the convex optimum.
    let golden = [
        -0.007182863382,
        -0.007182863382,
        -0.007182863382,
        -0.007182863382,
        0.0,
        -0.007182863382,
        -0.009957563003,
        0.236700222043,
        -2.3758096e-05,
        -0.007182863382,
        2.804827085033,
        -0.007182863382,
        -2.812009948415,
        -0.007182863382,
    ];
    for (got, want) in gate.weights().iter().zip(golden) {
        assert!((got - want).abs() < 1e-6, "got {got} want {want}");
    }
    let cal = [
        "color of badge room 007",
        "instead of badge room 007",
        "lab 007",
    ];
    let gate2 = gate
        .calibrated(&idx, &cal, &[Some(0), None, None], Some(0.))
        .unwrap();
    // Python-computed golden cutoff.
    assert!((gate2.threshold() - 0.5040797700072412).abs() < 1e-9);
    assert_eq!(
        idx.match_many(&cal, 0.73, 0.05, Some(&gate2)).unwrap(),
        [Some(0), None, None]
    );
    let probes = [
        "room 007 badge color please",
        "room 007 without badge",
        "lab 007",
        "badge 7",
    ];
    assert_eq!(
        idx.match_many(&probes, 0.73, 0.05, Some(&gate2)).unwrap(),
        [Some(0), None, None, None]
    );
}

#[test]
fn gate_fit_rejects_single_class_and_bad_labels() {
    static ENCODER: Encode = Encode;
    let idx = SemanticIndex::fit(
        &["badge 007"],
        &[Scope::default()],
        &ENCODER,
        Default::default(),
    )
    .unwrap();
    assert!(
        SemanticGate::fit(
            &idx,
            &["badge 007", "badge 008"],
            &[Some(0), None],
            0.01,
            0.5
        )
        .is_err()
    );
    assert!(SemanticGate::fit(&idx, &["badge 007"], &[Some(0)], 0.01, 0.5).is_err());
    assert!(SemanticGate::fit(&idx, &["badge 007"], &[Some(0), Some(9)], 0.01, 0.5).is_err());
    assert!(SemanticGate::fit(&idx, &["badge 007"], &[Some(0), None], 0., 0.5).is_err());
}

#[cfg(feature = "tensors")]
mod roundtrip {
    use super::*;

    fn save_dir(tag: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("engramer_semantic_{}_{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn index_and_gate_roundtrip() {
        static ENCODER: Encode = Encode;
        let idx = SemanticIndex::fit(
            &["badge color room 007"],
            &[scope()],
            &ENCODER,
            SemanticFitOptions {
                aliases: vec![(0, vec!["pass color 007".into()])],
                negatives: vec!["rent room 007".into()],
                ..Default::default()
            },
        )
        .unwrap();
        let gate = fit_example_gate(&idx);
        let cal = [
            "color of badge room 007",
            "instead of badge room 007",
            "lab 007",
        ];
        let gate2 = gate
            .calibrated(&idx, &cal, &[Some(0), None, None], Some(0.))
            .unwrap();
        let dir = save_dir("ok");
        let tokens = vec![vec![2u32, 3, 4, 5, 6]];
        let bytes = idx
            .to_safetensors(&tokens, 16, "vh", ENCODER.fingerprint())
            .unwrap();
        let gate_json = gate2.to_json().unwrap();
        let (loaded, table) = SemanticIndex::from_safetensors(&bytes, 16, "vh", &ENCODER).unwrap();
        let reloaded = SemanticGate::from_json(&gate_json).unwrap();
        assert_eq!(table, tokens);
        assert_eq!(loaded.scopes(), idx.scopes());
        assert_eq!(reloaded.threshold(), gate2.threshold());
        assert!(close(
            &loaded.projection().unwrap().matrix(),
            &idx.projection().unwrap().matrix(),
            1e-12
        ));
        let probes = [
            "room 007 badge color please",
            "room 007 without badge",
            "lab 007",
            "badge 7",
        ];
        assert_eq!(
            loaded
                .match_many(&probes, 0.73, 0.05, Some(&reloaded))
                .unwrap(),
            [Some(0), None, None, None]
        );
        // Wrong encoder fingerprint refuses.
        struct Other;
        impl TextEncoder for Other {
            fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, String> {
                Ok(texts.iter().map(|_| vec![1., 0., 0.]).collect())
            }
            fn fingerprint(&self) -> &str {
                "different"
            }
        }
        assert!(SemanticIndex::from_safetensors(&bytes, 16, "vh", &Other).is_err());
        // A grown vocabulary refuses (upstream: added tokens).
        assert!(SemanticIndex::from_safetensors(&bytes, 5, "vh", &ENCODER).is_err());
        assert!(SemanticIndex::from_safetensors(&bytes, 16, "other", &ENCODER).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn reject_corrupt_owner_key() {
        static ENCODER: Encode = Encode;
        let idx = SemanticIndex::fit(
            &["badge 007"],
            &[Scope::default()],
            &ENCODER,
            SemanticFitOptions {
                aliases: vec![(0, vec!["pass 007".into()])],
                ..Default::default()
            },
        )
        .unwrap();
        let tokens = vec![vec![2u32, 3]];
        let bytes = idx
            .to_safetensors(&tokens, 16, "vh", ENCODER.fingerprint())
            .unwrap();
        // Flip one digit of the alias row key inside the header JSON: the
        // second row's [\"007\"] becomes [\"009\"], breaking per-owner key
        // consistency without changing the byte length.
        let marker: &[u8] = b"[[\\\"007\\\"],[\\\"007\\\"]]";
        let pos = bytes
            .windows(marker.len())
            .position(|w| w == marker)
            .expect("row key bytes");
        let mut corrupt = bytes.clone();
        corrupt[pos + marker.len() - 5] = b'9';
        let err = SemanticIndex::from_safetensors(&corrupt, 16, "vh", &ENCODER)
            .map(|_| ())
            .unwrap_err();
        assert!(err.to_string().contains("inconsistent numeric"), "{err}");
    }
}

#[test]
fn calibration_groups_ties_and_counts_hard_misses() {
    static ENCODER: Encode = Encode;
    let idx = SemanticIndex::fit(
        &["badge 007"],
        &[Scope::default()],
        &ENCODER,
        Default::default(),
    )
    .unwrap();
    let gate = SemanticGate::new([0.; SemanticGate::SIZE], 0.5).unwrap();
    let queries = ["card 007", "unrelated 007", "badge 7"];
    let labels = [Some(0usize), None, None];
    let strict = gate
        .calibrated(&idx, &queries, &labels, Some(0.49))
        .unwrap();
    let permissive = gate.calibrated(&idx, &queries, &labels, Some(0.5)).unwrap();
    assert!((strict.threshold() - 0.75).abs() < 1e-12);
    assert!((permissive.threshold() - 0.25).abs() < 1e-12);
    assert_eq!(
        idx.match_many(&queries, 0.73, 0.05, Some(&strict)).unwrap(),
        [None, None, None]
    );
    assert_eq!(
        idx.match_many(&queries, 0.73, 0.05, Some(&permissive))
            .unwrap(),
        [Some(0), Some(0), None]
    );
    assert!(
        gate.calibrated(&idx, &queries, &labels, Some(-0.1))
            .is_err()
    );
    assert!(
        gate.calibrated(&idx, &queries, &[None, None, None], Some(0.5))
            .is_err()
    );
}

/// The multitoken generation scenario at the Rust apply surface: routes gate
/// which answer path a beam follows, and the vetoed colliding prompt stays
/// untouched. (Upstream runs this through a tiny GPT-2; the port models the
/// correction application directly, per the generation-module contract.)
#[test]
fn multitoken_semantic_generation_and_rejected_colliding_prompt() {
    static ENCODER: Encode = Encode;
    let scopes = [scope(), scope()];
    let idx = SemanticIndex::fit(
        &["badge room 007 is", "badge room 008 is"],
        &scopes,
        &ENCODER,
        SemanticFitOptions {
            aliases: vec![(0, vec!["pass 007".into()]), (1, vec!["pass 008".into()])],
            ..Default::default()
        },
    )
    .unwrap();
    // Vocab: [PAD] [UNK] badge color pass room 007 008 date rent is amber red pale blue lab
    let ids = |text: &str| -> Vec<u32> {
        let words =
            "[PAD] [UNK] badge color pass room 007 008 date rent is amber red pale blue lab";
        let map: HashMap<&str, u32> = words
            .split_whitespace()
            .enumerate()
            .map(|(i, w)| (w, i as u32))
            .collect();
        text.split_whitespace()
            .map(|w| map.get(w).copied().unwrap_or(1))
            .collect()
    };
    let answers = [ids("pale red"), ids("pale blue")];
    let canonical = [ids("badge room 007 is"), ids("badge room 008 is")];
    let docs: Vec<Vec<u32>> = canonical
        .iter()
        .zip(&answers)
        .map(|(c, a)| c.iter().copied().chain(a.iter().copied()).collect())
        .collect();
    let memory = engramer::Memory::fit(&docs, 16, 2, 5, 0.05).unwrap();
    let prompts = vec![vec![0, 0, 4, 7], vec![0, 0, 4, 6], vec![15, 5, 6, 10]];
    // Would fire if suffix fallback leaked through the rejected query.
    assert!(!memory.lookup(&prompts[2]).is_empty());
    let gate = SemanticGate::new([0.; SemanticGate::SIZE], 0.2).unwrap();
    let queries = ["pass 008", "pass 007", "lab room 007 is"];
    let routes = idx.match_many(&queries, 0.73, 0.05, Some(&gate)).unwrap();
    assert_eq!(routes, [Some(1), Some(0), None]);
    let proc =
        Processor::continuation(&memory, &prompts, &routes, &canonical, &answers, 1.).unwrap();

    let stride = 16usize;
    let cell = |row: usize, token: usize| row * stride + token;
    let mut scores = vec![0f32; prompts.len() * stride];
    proc.apply_batch(&prompts, &mut scores, stride).unwrap();
    // Step 0 biases both accepted beams toward "pale".
    assert!(scores[cell(0, 13)] > 0.);
    assert!(scores[stride + 13] > 0.);
    assert!(scores[2 * stride..3 * stride].iter().all(|&s| s == 0.));
    // Step 1 follows each owner's own answer.
    let mut step1: Vec<Vec<u32>> = prompts.clone();
    for row in &mut step1 {
        row.push(13);
    }
    let mut scores1 = vec![0f32; prompts.len() * stride];
    proc.apply_batch(&step1, &mut scores1, stride).unwrap();
    assert!(scores1[cell(0, 14)] > 0.); // blue for owner 1
    assert!(scores1[stride + 12] > 0.); // red for owner 0
    assert!(scores1[2 * stride..3 * stride].iter().all(|&s| s == 0.));
}

#[test]
fn scope_focus_and_penalty() {
    static ENCODER: Encode = Encode;
    let schema = Scope::new(
        &["badge", "バッジ"],
        &["color", "色"],
        &[],
        &[],
        &["door", "ドア"],
        0.2,
    )
    .unwrap();
    let idx = SemanticIndex::fit(
        &["badge color 007"],
        &[schema],
        &ENCODER,
        SemanticFitOptions {
            negatives: vec!["door color 007".into()],
            ..Default::default()
        },
    )
    .unwrap();
    // Identical dense vectors can be distinguished by the supplied schema.
    assert_eq!(
        idx.match_one("badge color 007", 0.73, 0.05, None).unwrap(),
        Some(0)
    );
    assert_eq!(
        idx.match_one("door color 007", 0.73, 0.05, None).unwrap(),
        None
    );
    assert_eq!(
        idx.match_one("badge color 007, not door color", 0.73, 0.05, None)
            .unwrap(),
        Some(0)
    );
    assert_eq!(
        idx.match_one("007 ドアではなくバッジの色", 0.73, 0.05, None)
            .unwrap(),
        Some(0)
    );
    assert_eq!(
        idx.match_one("007 バッジではなくドアの色", 0.73, 0.05, None)
            .unwrap(),
        None
    );
    assert!(Scope::new(&[], &[], &[], &[], &[], f64::NAN).is_err());
}

#[test]
fn preserve_canonical_never_overrides_ambiguity_or_veto() {
    static ENCODER: Encode = Encode;
    let gate = SemanticGate::new([0.; SemanticGate::SIZE], 0.999).unwrap();
    let idx = SemanticIndex::fit(
        &["badge 007"],
        &[Scope::default()],
        &ENCODER,
        SemanticFitOptions {
            preserve_canonical: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(idx.trusted("BADGE ００７", 0));
    assert_eq!(normalize("BADGE ００７"), "badge 007");
    assert_eq!(
        idx.match_one("BADGE ００７", 0.73, 0.05, Some(&gate))
            .unwrap(),
        Some(0)
    );
    assert_eq!(
        idx.match_one("007 badge", 0.73, 0.05, Some(&gate)).unwrap(),
        None
    );
    // Vetoes still take precedence over a trusted replay.
    let veto = SemanticIndex::fit(
        &["badge 007"],
        &[Scope::new(&[], &[], &[], &["badge"], &[], 0.).unwrap()],
        &ENCODER,
        SemanticFitOptions {
            preserve_canonical: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        veto.match_one("badge 007", 0.73, 0.05, Some(&gate))
            .unwrap(),
        None
    );
    let veto = SemanticIndex::fit(
        &["badge 007"],
        &[Scope::default()],
        &ENCODER,
        SemanticFitOptions {
            preserve_canonical: true,
            negatives: vec!["badge 007".into()],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        veto.match_one("badge 007", 0.73, 0.05, Some(&gate))
            .unwrap(),
        None
    );
    // A trusted false positive consumes the whole zero-FPR budget.
    let err = gate
        .calibrated(
            &idx,
            &["badge 007", "badge 007 please"],
            &[None, Some(0)],
            Some(0.),
        )
        .unwrap_err();
    assert!(err.contains("no feasible"), "{err}");
}

#[test]
fn balanced_threshold_keeps_tied_predictions_together() {
    static ENCODER: Encode = Encode;
    let idx = SemanticIndex::fit(
        &["badge 007"],
        &[Scope::default()],
        &ENCODER,
        Default::default(),
    )
    .unwrap();
    let gate = SemanticGate::new([0.; SemanticGate::SIZE], 0.5).unwrap();
    let queries = ["badge 007", "pass 007", "rent 008", "card 007"];
    let labels = [Some(0usize), Some(0), None, None];
    let result = gate.calibrated(&idx, &queries, &labels, None).unwrap();
    // Python-computed golden: the balanced sweep picks cutoff 0.25.
    assert!((result.threshold() - 0.25).abs() < 1e-12);
    assert_eq!(
        idx.match_many(&queries, 0.73, 0.05, Some(&result)).unwrap(),
        [Some(0), Some(0), None, Some(0)]
    );
}

#[test]
fn numbering_abbreviations_are_not_negation() {
    static ENCODER: Encode = Encode;
    let idx = SemanticIndex::fit(
        &["badge color 42"],
        &[Scope::default()],
        &ENCODER,
        SemanticFitOptions::default(),
    )
    .unwrap();
    let negation = |text: &str| idx.candidates(&[text]).unwrap()[0].unwrap().1[12];
    for text in [
        "badge color No. 42",
        "badge color No: 42",
        "badge color Ｎｏ．42",
    ] {
        assert_eq!(negation(text), 0., "{text}");
    }
    for text in [
        "badge color no 42",
        "badge color 42, no.",
        "not badge color No. 42",
        "no badge color No. 42",
    ] {
        assert_eq!(negation(text), 1., "{text}");
    }
}

#[test]
fn negation_list_matches_upstream() {
    assert_eq!(NEGATION.len(), 17);
    assert!(NEGATION.contains(&"ではなく"));
    assert!(NEGATION.contains(&"以外"));
}
