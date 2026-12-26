use engramer::{
    Config, Online,
    generation::Processor,
    guarded::{MAX_STRENGTH, verify},
};

#[test]
fn guarded_settings_ignore_short_and_single_evidence() {
    let mut online = Online::new(Config::guarded(16)).unwrap();
    online.update(&[vec![1, 2, 3, 4, 5]]).unwrap();
    assert!(online.snapshot().is_err(), "one observation is not enough");
    online.update(&[vec![1, 2, 3, 4, 5]]).unwrap();
    let memory = online.snapshot().unwrap();
    assert_eq!(memory.lookup(&[1, 2, 3, 4])[0].0, 5);
    assert!(memory.lookup(&[2, 3, 4]).is_empty());

    assert!(Processor::guarded(&memory, MAX_STRENGTH).is_ok());
    for strength in [0.31, 1., -0.1, f32::NAN] {
        assert!(Processor::guarded(&memory, strength).is_err(), "{strength}");
    }
}

#[test]
fn only_verified_documents_pass() {
    let docs = [vec![1, 2, 3], vec![9], vec![1, 2, 4]];
    let check = |doc: &[u32]| Ok::<_, &str>(doc[0] == 1);
    let (approved, rejected) = verify(docs.clone(), check).unwrap();
    assert_eq!(approved, [vec![1, 2, 3], vec![1, 2, 4]]);
    assert_eq!(rejected, 1);

    let failing = |doc: &[u32]| {
        if doc[0] == 9 {
            Err("offline")
        } else {
            Ok(true)
        }
    };
    assert_eq!(verify(docs, failing), Err("offline"));
}
