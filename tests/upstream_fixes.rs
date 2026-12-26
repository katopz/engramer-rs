//! Regressions for defects upstream fixed after ver.0.03 (`54d201f`, `3c3af2c`).
//! Expected weights follow from the KKT conditions, not from Python output.
use engramer::{Config, Memory, Online};

const L1: f64 = 0.05;

/// Fit the single context `[1]` with one observation of each target.
fn fit(vocab: u32, l1: f64, targets: &[u32], z: Vec<f64>) -> Result<Vec<(u32, f32)>, String> {
    let mut online = Online::new(Config {
        vocab,
        min: 1,
        max: 1,
        l1,
        min_count: 1,
    })?;
    let docs: Vec<_> = targets.iter().map(|&t| vec![1, t]).collect();
    online.update(&docs)?;
    Ok(online
        .with_reference(|_| Ok(z.clone()))?
        .lookup(&[1])
        .to_vec())
}

fn assert_weight(row: &[(u32, f32)], token: u32, expected: f64) {
    assert_eq!(row.len(), 1, "{row:?}");
    assert_eq!(row[0].0, token);
    assert!(
        (f64::from(row[0].1) - expected).abs() < 1e-5,
        "{row:?} vs {expected}"
    );
}

#[test]
fn masked_reference_logits_do_not_move_the_solution() {
    // The target is pinned at 0.95 and token 1 holds the other 0.05.
    for mask in [-60., -1e6, f64::from(f32::MIN), f64::MIN, f64::NEG_INFINITY] {
        let row = fit(3, L1, &[0], vec![0., 0., mask]).unwrap();
        assert_weight(&row, 0, 19f64.ln());
    }
}

#[test]
fn padded_output_columns_count_toward_the_mass() {
    let mut z = vec![0.; 32];
    z[20..].fill(2.);
    let others = 19. + 12. * 2f64.exp();
    let row = fit(20, L1, &[5], z).unwrap();
    assert_weight(&row, 5, (19. * others).ln());
    assert!(fit(20, L1, &[5], vec![0.; 19]).is_err());
}

#[test]
fn impossible_reference_support_is_an_error() {
    let inf = f64::INFINITY;
    // The observed target needs mass but the reference forbids it.
    assert!(fit(2, L1, &[0], vec![-inf, 0.]).is_err());
    assert!(fit(2, L1, &[0], vec![-inf, -inf]).is_err());
    assert!(fit(2, L1, &[0], vec![inf, 0.]).is_err());
    // Upper bounds of 1/3 + 0.4 on one reachable target cannot sum to one.
    assert!(fit(4, 0.4, &[0, 1, 2], vec![0., -inf, -inf, -inf]).is_err());
    // Upper bounds of 1/4 + 0.25 on two reachable targets sum to exactly one.
    let row = fit(4, 0.25, &[0, 1, 2, 3], vec![2., 0., -inf, -inf]).unwrap();
    let weight = |t| row.iter().find(|p| p.0 == t).map_or(0., |p| f64::from(p.1));
    assert!((weight(1) - weight(0) - 2.).abs() < 1e-5, "{row:?}");
    // The only reachable token already holds all of the mass.
    assert!(fit(2, L1, &[0], vec![0., -inf]).unwrap().is_empty());
}

#[test]
fn fit_rejects_an_unresolvable_penalty() {
    let docs = [vec![0, 1, 0], vec![0, 1, 1]];
    for l1 in [1e-20, 1e-16, 9e-13] {
        assert!(Memory::fit(&docs, 2, 1, 1, l1).is_err(), "{l1}");
    }
    assert!(Memory::fit(&docs, 2, 1, 1, 1e-12).is_ok());
}

#[cfg(feature = "tensors")]
mod checkpoint {
    use engramer::Memory;
    use safetensors::tensor::{Dtype, TensorView, serialize};
    use std::collections::HashMap;

    fn bytes(l1: f64, rows: &[(i32, f32)]) -> Vec<u8> {
        let le = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let n = rows.len();
        let contexts = le(&[1, 2]);
        let offsets: Vec<u8> = [0, n as i64].iter().flat_map(|x| x.to_le_bytes()).collect();
        let tokens = le(&rows.iter().map(|r| r.0).collect::<Vec<_>>());
        let weights: Vec<u8> = rows.iter().flat_map(|r| r.1.to_le_bytes()).collect();
        let config = serde_json::json!({"vocab_size": 6, "min_order": 2, "max_order": 2,
            "l1": l1, "min_count": 1, "vocab_hash": null});
        let meta = HashMap::from([
            ("format".to_string(), "engramer-v1".to_string()),
            ("config".to_string(), config.to_string()),
        ]);
        let view = |dtype, shape, data| TensorView::new(dtype, shape, data).unwrap();
        serialize(
            [
                ("contexts", view(Dtype::I32, vec![1, 2], &contexts)),
                ("offsets", view(Dtype::I64, vec![2], &offsets)),
                ("tokens", view(Dtype::I32, vec![n], &tokens)),
                ("weights", view(Dtype::F32, vec![n], &weights)),
            ],
            &Some(meta),
        )
        .unwrap()
    }

    #[test]
    fn rejects_duplicate_and_zero_corrections() {
        let load = |l1, rows: &[(i32, f32)]| Memory::from_safetensors(&bytes(l1, rows), None);
        assert!(load(0.05, &[(3, 1.), (3, 2.)]).is_err());
        assert!(load(0.05, &[(3, 1.), (4, 0.)]).is_err());
        assert!(load(0.05, &[(4, 1.), (3, 2.)]).is_ok());
        // Files written before the penalty floor must still load.
        let old = load(1e-15, &[(3, 1.5)]).unwrap();
        assert_eq!(old.lookup(&[1, 2]), [(3, 1.5)]);
    }
}
