use engramer::{Config, Memory, Online};

#[test]
fn suffix_backoff_and_boundaries() {
    let m = Memory::fit(&[vec![0, 1, 2], vec![3, 1, 0]], 4, 1, 2, 0.05).unwrap();
    assert_eq!(m.lookup(&[3, 0, 1]).len(), 1);
    assert_eq!(m.lookup(&[0, 1])[0].0, 2);
    assert_eq!(m.lookup(&[2, 1]).len(), 2);
    assert!(m.lookup(&[2]).is_empty());
    let mut scores = [1.; 4];
    m.apply(&[0, 1], &mut scores, 2.).unwrap();
    assert!((scores[2] - 1. - 2. * 57f32.ln()).abs() < 1e-5);
    assert_eq!(scores[0], 1.);
    assert!(m.apply(&[], &mut scores, -1.).is_err());
}

#[test]
fn empty_long_row_falls_through() {
    let m = Memory::fit(&[vec![0, 1, 0], vec![0, 1, 1], vec![1, 1, 1]], 2, 1, 2, 0.1).unwrap();
    assert!(!m.lookup(&[1]).is_empty());
    assert_eq!(m.lookup(&[0, 1]), m.lookup(&[1]));
}

#[test]
fn online_and_frozen() {
    let mut o = Online::new(Config {
        vocab: 3,
        min: 1,
        max: 1,
        min_count: 2,
        l1: 0.1,
    })
    .unwrap();
    o.update(&[vec![0, 1]]).unwrap();
    assert!(o.update(&[vec![0, 2], vec![3]]).is_err());
    assert!(o.snapshot().is_err());
    o.update(&[vec![0, 1]]).unwrap();
    let m = o.snapshot().unwrap();
    let flat = o.with_reference(|_| Ok(vec![0.; 3])).unwrap();
    assert_eq!(m.lookup(&[0]), flat.lookup(&[0]));
    let matched = o.with_reference(|_| Ok(vec![0., 10., 0.])).unwrap();
    assert!(matched.is_empty());
    let rare = o.with_reference(|_| Ok(vec![0., -1000., 0.])).unwrap();
    assert!(rare.lookup(&[0])[0].1 > 1000.);
    assert!(o.with_reference(|_| Ok(vec![f64::NAN; 3])).is_err());
}

#[test]
fn rejects_bad_fit() {
    for l in [0., 1., f64::NAN] {
        assert!(Memory::fit(&[vec![0, 1]], 2, 1, 1, l).is_err())
    }
    assert!(Memory::fit(&[vec![0, 1]], 2, 2, 1, 0.1).is_err());
    assert!(Memory::fit(&[vec![0, 1]], 2, 2, 3, 0.1).is_err());
}
