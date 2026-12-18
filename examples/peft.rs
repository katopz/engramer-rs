//! Fit an output-head LoRA for the local GPT-2 fixture in bench/peft.py.
fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use engramer::{
        Memory,
        lora::{DMatrix, fit},
    };
    use std::{env, fs, path::PathBuf};
    let mut args = env::args().skip(1);
    let out = PathBuf::from(args.next().ok_or("expected a new output directory")?);
    let values = args
        .map(|s| s.parse::<f64>())
        .collect::<Result<Vec<_>, _>>()?;
    if values.len() != 24 {
        return Err("expected two 12-dimensional hidden states".into());
    }
    let x = DMatrix::from_row_slice(2, 12, &values);
    let memory = Memory::fit(&[vec![1, 2, 8], vec![3, 4, 9]], 16, 1, 2, 0.01)?;
    let mut y = DMatrix::zeros(2, 2);
    for (i, prompt) in [[1, 2], [3, 4]].iter().enumerate() {
        for &(id, w) in memory.lookup(prompt) {
            y[(i, (id - 8) as usize)] = f64::from(w);
        }
    }
    let adapter = fit(&x, &y, 2, 1e-3, None)?.to_peft(None, "lm_head", 16, &[8, 9])?;
    fs::create_dir(&out)?;
    fs::write(out.join("adapter_config.json"), adapter.config_json)?;
    fs::write(
        out.join("adapter_model.safetensors"),
        adapter.model_safetensors,
    )?;
    Ok(())
}
