use super::Factors;
use safetensors::tensor::{Dtype, TensorView, serialize};
use serde_json::json;
use std::collections::{HashMap, HashSet};

/// An output-head LoRA ready for deployment. Save both files in the same directory.
pub struct PeftAdapter {
    /// Contents of `adapter_config.json`.
    pub config_json: Vec<u8>,
    /// Contents of `adapter_model.safetensors`.
    pub model_safetensors: Vec<u8>,
}

type Error = Box<dyn std::error::Error + Send + Sync>;

impl Factors {
    /// Package a fitted correction for a decoder-only model with a linear output head.
    ///
    /// Supply the head's fully qualified module name (e.g. `lm_head`), its actual
    /// output width, and the unique token IDs in the same order as the columns
    /// of the calibration targets. Budget for a dense vocabulary-by-rank B matrix.
    pub fn to_peft(
        &self,
        base_model: Option<&str>,
        head: &str,
        vocab: u32,
        tokens: &[u32],
    ) -> Result<PeftAdapter, Error> {
        let rank = self.a.nrows();
        if self.a.is_empty()
            || self.b.is_empty()
            || self.b.shape() != (tokens.len(), rank)
            || self.a.iter().chain(self.b.iter()).any(|v| !v.is_finite())
        {
            return Err("invalid LoRA factors".into());
        }
        if head
            .split('.')
            .any(|part| part.is_empty() || part.chars().any(|c| !c.is_alphanumeric() && c != '_'))
        {
            return Err("expected a dotted output module name".into());
        }
        let mut seen = HashSet::with_capacity(tokens.len());
        if tokens.iter().any(|&id| id >= vocab || !seen.insert(id)) {
            return Err("invalid or duplicate output token".into());
        }

        let config_json = serde_json::to_vec_pretty(&json!({
            "peft_type": "LORA",
            "base_model_name_or_path": base_model.filter(|s| !s.is_empty()),
            "task_type": "CAUSAL_LM",
            "inference_mode": true,
            "target_modules": [head],
            "r": rank,
            "lora_alpha": rank,
            "bias": "none"
        }))?;

        // nalgebra uses column-major storage. Safetensors expects contiguous rows.
        let mut a = Vec::with_capacity(self.a.len() * 4);
        for row in self.a.row_iter() {
            a.extend(row.iter().flat_map(|x| x.to_le_bytes()));
        }
        let stride = rank.checked_mul(4).ok_or("rank overflow")?;
        let size = stride
            .checked_mul(vocab as usize)
            .ok_or("output size overflow")?;
        let mut b = Vec::new();
        b.try_reserve_exact(size)?;
        b.resize(size, 0);
        for (&id, row) in tokens.iter().zip(self.b.row_iter()) {
            let start = id as usize * stride;
            for (dest, value) in b[start..start + stride]
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(row.iter())
            {
                dest.copy_from_slice(&value.to_le_bytes());
            }
        }
        let prefix = format!("base_model.model.{head}");
        let model_safetensors = serialize(
            [
                (
                    format!("{prefix}.lora_A.weight"),
                    TensorView::new(Dtype::F32, vec![rank, self.a.ncols()], &a)?,
                ),
                (
                    format!("{prefix}.lora_B.weight"),
                    TensorView::new(Dtype::F32, vec![vocab as usize, rank], &b)?,
                ),
            ],
            &Some(HashMap::from([("format".to_owned(), "pt".to_owned())])),
        )?;
        Ok(PeftAdapter {
            config_json,
            model_safetensors,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lora::DMatrix;
    use safetensors::SafeTensors;

    #[test]
    fn peft_scatter_and_layout() {
        let factors = Factors {
            a: DMatrix::from_row_slice(2, 3, &[1., 2., 3., 4., 5., 6.]),
            b: DMatrix::from_row_slice(2, 2, &[7., 8., 9., 10.]),
            relative_error: 0.,
        };
        let adapter = factors
            .to_peft(Some("demo"), "lm_head", 4, &[3, 1])
            .unwrap();
        let cfg: serde_json::Value = serde_json::from_slice(&adapter.config_json).unwrap();
        assert_eq!(cfg["target_modules"], json!(["lm_head"]));
        assert_eq!(cfg["r"], 2);
        assert_eq!(cfg["lora_alpha"], 2);
        assert_eq!(cfg["peft_type"], "LORA");
        let bytes = adapter.model_safetensors;
        let (_, header) = SafeTensors::read_metadata(&bytes).unwrap();
        assert_eq!(header.metadata().as_ref().unwrap()["format"], "pt");
        let data = SafeTensors::deserialize(&bytes).unwrap();
        let check = |name: &str, shape: [usize; 2], expected: &[f32]| {
            let tensor = data
                .tensor(&format!("base_model.model.lm_head.lora_{name}.weight"))
                .unwrap();
            assert_eq!(tensor.shape(), shape);
            assert_eq!(tensor.dtype(), Dtype::F32);
            let values: Vec<_> = tensor
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_le_bytes(*v))
                .collect();
            assert_eq!(values, expected);
        };
        check("A", [2, 3], &[1., 2., 3., 4., 5., 6.]);
        check("B", [4, 2], &[0., 0., 9., 10., 0., 0., 7., 8.]);
        for bad in [&[1, 1][..], &[0, 4], &[0]] {
            assert!(factors.to_peft(None, "lm_head", 4, bad).is_err());
        }
    }
}
