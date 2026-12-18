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

#[test]
fn reordered_beams_and_first_step() {
    use engramer::generation::Processor;
    let m = Memory::fit(&[vec![0, 1, 2], vec![3, 1, 0]], 4, 1, 2, 0.05).unwrap();
    let batch = [vec![2, 2], vec![3, 3]];
    let routes = Processor::first(&m, &batch, &[Some(&[0, 1]), None], 2.).unwrap();
    let mut scores = [0.; 15];
    routes
        .apply_batch(&[&batch[1], &batch[0], &batch[0]], &mut scores, 5)
        .unwrap();
    assert!(scores[7] > 0. && scores[7] == scores[12]);
    assert_eq!(&scores[..5], &[0.; 5]);
    assert!(routes.corrections(&[2, 2, 1]).is_empty());
    assert!(routes.corrections(&[0, 1]).is_empty());
    let suffix = Processor::suffix(&m, 1.).unwrap();
    let before = scores;
    assert!(suffix.apply_batch(&batch, &mut scores, 5).is_err());
    assert_eq!(scores, before);
    suffix
        .apply_batch(&[[3, 1], [0, 1]], &mut scores[..10], 5)
        .unwrap();
    assert!(scores[0] > 0. && scores[7] > before[7]);
}

#[test]
fn singleton_promotion_and_reference() {
    let mut online = Online::new(Config {
        vocab: 4,
        min: 1,
        max: 1,
        min_count: 2,
        l1: 0.05,
    })
    .unwrap();
    online.update(&[vec![0, 1], vec![0, 1]]).unwrap();
    let before = online.snapshot().unwrap();
    let frozen = online
        .with_reference(|_| Ok(vec![0., 100., 0., 0.]))
        .unwrap();
    assert!(frozen.lookup(&[0]).is_empty());
    online.update(&[vec![0, 2]]).unwrap();
    let after = online.snapshot().unwrap();
    assert_eq!(before.lookup(&[0]).len(), 1);
    assert_eq!(after.lookup(&[0]).len(), 2);
    assert!(after.lookup(&[0])[0].1 > after.lookup(&[0])[1].1);
    let empty = Memory::fit(&[vec![0, 1]], 2, 1, 1, 0.9).unwrap();
    assert!(empty.is_empty());
}

#[test]
fn batch_matches_online_across_orders() {
    let docs: Vec<_> = (0..256)
        .map(|i| (0..64).map(|j| ((i * 7 + j * j) % 31) as u32).collect())
        .collect();
    for (min, max) in [(1, 1), (2, 5), (1, 6)] {
        let mut online = Online::new(Config {
            vocab: 31,
            min,
            max,
            min_count: 1,
            l1: 0.05,
        })
        .unwrap();
        online.update(&docs).unwrap();
        let oracle = online.snapshot().unwrap();
        let batch = Memory::fit(&docs, 31, min, max, 0.05).unwrap();
        assert_eq!((batch.len(), batch.nnz()), (oracle.len(), oracle.nnz()));
        for doc in &docs[..31] {
            for end in min..doc.len() {
                for n in min..=max.min(end) {
                    let key = &doc[end - n..end];
                    assert_eq!(batch.lookup(key), oracle.lookup(key));
                }
            }
        }
        #[cfg(feature = "tensors")]
        {
            let bytes = batch.to_safetensors(None).unwrap();
            let loaded = Memory::from_safetensors(&bytes, None).unwrap();
            assert_eq!((loaded.len(), loaded.nnz()), (batch.len(), batch.nnz()));
            for doc in &docs[..31] {
                for end in min..doc.len() {
                    assert_eq!(loaded.lookup(&doc[..end]), oracle.lookup(&doc[..end]));
                }
            }
        }
    }
}
