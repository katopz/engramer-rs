//! Frozen Metal generation benchmark. No tokenizer, Python host or IPC in the timer.
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::llama::{Cache, Llama, LlamaConfig};
use engramer::{Memory, generation::Processor};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{env, fs, path::PathBuf, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
#[derive(Deserialize)]
struct Fixture {
    prompt: Vec<u32>,
    doc: Vec<u32>,
}
#[derive(Deserialize)]
struct Reference {
    model: String,
    revision: String,
    corrected_ids: Vec<u32>,
}
#[derive(Clone, Copy)]
enum Arm {
    Base,
    Metal,
    Host,
}
impl Arm {
    fn name(self) -> &'static str {
        match self {
            Self::Base => "base",
            Self::Metal => "metal",
            Self::Host => "host",
        }
    }
}
struct Decoder<'a> {
    device: Device,
    model: Llama,
    empty: Cache,
    hook: Processor<'a>,
}
impl Decoder<'_> {
    fn generate(&self, prompt: &[u32], steps: usize, arm: Arm) -> Result<(Vec<u32>, f64)> {
        let d = &self.device;
        let mut ids = Vec::with_capacity(prompt.len() + steps);
        ids.extend_from_slice(prompt);
        let mut keys = Vec::with_capacity(steps);
        let mut weights = Vec::with_capacity(steps);
        let mut offset = 0;
        d.synchronize()?;
        let start = Instant::now();
        let mut cache = self.empty.clone();
        for _ in 0..steps {
            let x = Tensor::new(&ids[offset..], d)?.unsqueeze(0)?;
            let logits = self.model.forward(&x, offset, &mut cache)?.squeeze(0)?;
            offset = ids.len();
            let token = match arm {
                Arm::Host => {
                    let mut scores = logits.to_vec1::<f32>()?;
                    let stride = scores.len();
                    self.hook
                        .apply_batch(&[ids.as_slice()], &mut scores, stride)?;
                    let mut best = 0;
                    for (i, &value) in scores.iter().enumerate() {
                        if value > scores[best] {
                            best = i;
                        }
                    }
                    best as u32
                }
                Arm::Base | Arm::Metal => {
                    let mut adjusted = logits;
                    if matches!(arm, Arm::Metal) {
                        let row = self.hook.corrections(&ids);
                        if !row.is_empty() {
                            keys.clear();
                            weights.clear();
                            for &(id, w) in row {
                                keys.push(id);
                                weights.push(w * self.hook.strength());
                            }
                            adjusted = adjusted.index_add(
                                &Tensor::new(keys.as_slice(), d)?,
                                &Tensor::new(weights.as_slice(), d)?,
                                0,
                            )?;
                        }
                    }
                    adjusted.argmax(0)?.to_scalar::<u32>()?
                }
            };
            ids.push(token);
        }
        d.synchronize()?;
        let seconds = start.elapsed().as_secs_f64();
        Ok((ids.split_off(prompt.len()), seconds))
    }
}
fn main() -> Result<()> {
    let dir = PathBuf::from(env::args_os().nth(1).ok_or("supply prepared directory")?);
    let reference: Reference = serde_json::from_str(include_str!("../../generation.json"))?;
    let fixture: Fixture = serde_json::from_slice(&fs::read(dir.join("fixture.json"))?)?;
    let raw: LlamaConfig = serde_json::from_slice(&fs::read(dir.join("config.json"))?)?;
    let cfg = raw.into_config(false);
    let steps = reference.corrected_ids.len();
    if fixture.prompt.is_empty()
        || steps != 12
        || !fixture.doc.starts_with(&fixture.prompt)
        || fixture.doc[fixture.prompt.len()..].get(..steps)
            != Some(reference.corrected_ids.as_slice())
        || fixture.prompt.len() + steps > cfg.max_position_embeddings
        || cfg.vocab_size != 49152
    {
        return Err("fixture does not match the pinned generation case".into());
    }
    let memory = Memory::fit(&[fixture.doc], cfg.vocab_size.try_into()?, 2, 5, 0.05)?;
    let device = Device::new_metal(0)?;
    let dtype = DType::F16;
    let vb = VarBuilder::from_buffered_safetensors(
        fs::read(dir.join("model.safetensors"))?,
        dtype,
        &device,
    )?;
    let decoder = Decoder {
        model: Llama::load(vb, &cfg)?,
        empty: Cache::new(true, dtype, &cfg, &device)?,
        hook: Processor::suffix(&memory, 3.)?,
        device,
    };
    let mut rounds = Vec::with_capacity(7 + 1);
    let mut base = None;
    let mut order = [Arm::Base, Arm::Metal, Arm::Host];
    for i in 0..=7 {
        let mut times = json!({});
        for arm in order {
            let (ids, t) = decoder.generate(&fixture.prompt, steps, arm)?;
            match arm {
                Arm::Base => {
                    if ids == reference.corrected_ids
                        || base.as_ref().is_some_and(|prev| prev != &ids)
                    {
                        return Err("base control failed".into());
                    }
                    base = Some(ids)
                }
                _ if ids != reference.corrected_ids => {
                    return Err(format!("{} mismatch {ids:?}", arm.name()).into());
                }
                _ => {}
            }
            times[arm.name()] = json!(t);
        }
        if i > 0 {
            rounds.push(times)
        }
        order.rotate_left(1);
    }
    let median = |arm: &str| {
        let mut samples: Vec<_> = rounds
            .iter()
            .map(|r: &Value| r[arm].as_f64().unwrap())
            .collect();
        samples.sort_by(f64::total_cmp);
        samples[samples.len() / 2]
    };
    let medians = json!({"metal":median("metal"),"host":median("host"),"base":median("base")});
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"model":reference.model,"revision":reference.revision,"base_ids":base,"corrected_ids":reference.corrected_ids,"prompt":fixture.prompt,"round_seconds":rounds,"median_seconds":medians})
        )?
    );
    Ok(())
}
