//! Rust half of bench/prompts.py. Run the Python script to generate inputs.
fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use engramer::routing::{ConfidenceGate, PromptIndex};
    use std::{env, fs, path::PathBuf};
    let mut args = env::args().skip(1);
    let input = PathBuf::from(args.next().ok_or("missing input")?);
    let output = PathBuf::from(args.next().ok_or("missing output")?);
    let hash = args.next().ok_or("missing fingerprint")?;
    let file = "prompt_index.safetensors";
    let gate_file = "confidence_gate.json";
    let (index, tokens) =
        PromptIndex::from_safetensors(&fs::read(input.join(file))?, 4, &hash, "custom")?;
    assert_eq!(tokens, [vec![0, 1], vec![0, 2]]);
    let gate = ConfidenceGate::from_json(&fs::read_to_string(input.join(gate_file))?)?;
    let badge = [1., 0., 0.];
    let pass = [0., 1., 0.];
    let rent = [0., 0., 1.];
    let weak = [0.1, 0., -1.];
    for (text, v, want, calibrated) in [
        ("badge 09", badge, Some(1), None),
        ("pass 007", pass, Some(0), Some(0)),
        ("rent 007", rent, None, None),
        ("pass 7", pass, None, None),
        ("weak 007", weak, None, None),
    ] {
        assert_eq!(index.route(text, &v)?, want);
        assert_eq!(
            index.candidate(text, &v)?.and_then(|c| gate.select(&c)),
            calibrated
        );
    }
    let mut rust = PromptIndex::default();
    rust.add("badge 007", &badge)?;
    rust.add("badge 09", &badge)?;
    rust.alias(0, "pass 007", &pass)?;
    rust.negative("rent 007", &rent)?;
    let samples = [
        (rust.candidate("pass 007", &pass)?.unwrap(), Some(0)),
        (rust.candidate("weak 007", &weak)?.unwrap(), None),
    ];
    let fitted = ConfidenceGate::fit(&samples, 0.01, 0.5)?;
    for (a, b) in gate.weights().into_iter().zip(fitted.weights()) {
        assert!((a - b).abs() < 1e-6, "coefficient mismatch {a} vs {b}");
    }
    fs::create_dir(&output)?;
    fs::write(
        output.join(file),
        rust.to_safetensors(&tokens, 4, &hash, "custom")?,
    )?;
    fs::write(output.join(gate_file), fitted.to_json()?)?;
    Ok(())
}
