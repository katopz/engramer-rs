//! Python-compatible engramer-v1 adapter bytes.
use super::*;
use safetensors::tensor::{Dtype, SafeTensors, TensorView, serialize};
use serde_json::{Value, json};

type Error = Box<dyn std::error::Error + Send + Sync>;

impl Memory {
    /// Serialize to the contents of engramer.safetensors. Pass the tokenizer's
    /// upstream vocabulary fingerprint for text-trained checkpoints.
    pub fn to_safetensors(&self, vocab_hash: Option<&str>) -> Result<Vec<u8>, Error> {
        let c = self.config;
        let config = json!({"vocab_size":c.vocab,"min_order":c.min,"max_order":c.max,
            "l1":c.l1,"min_count":c.min_count,"vocab_hash":vocab_hash});
        let meta = HashMap::from([
            ("config".into(), config.to_string()),
            ("format".into(), "engramer-v1".into()),
        ]);
        let mut contexts = Vec::new();
        let width = c.max.checked_mul(4).ok_or("context width overflow")?;
        contexts.try_reserve_exact(
            self.len()
                .checked_mul(width)
                .ok_or("context size overflow")?,
        )?;
        let mut offsets = 0i64.to_le_bytes().to_vec();
        let mut tokens = Vec::new();
        let mut weights = Vec::new();
        let mut ordered: Vec<_> = self.rows().collect();
        ordered.sort_unstable_by_key(|p| p.0);
        for (key, row) in ordered {
            contexts.resize(contexts.len() + width - key.len() * 4, 0xff);
            contexts.extend(key.iter().flat_map(|v| v.to_le_bytes()));
            for &(token, w) in row {
                tokens.extend(token.to_le_bytes());
                weights.extend(w.to_le_bytes());
            }
            offsets.extend(i64::try_from(tokens.len() / 4)?.to_le_bytes());
        }
        let n = tokens.len() / 4;
        Ok(serialize(
            [
                (
                    "contexts",
                    TensorView::new(Dtype::I32, vec![self.len(), c.max], &contexts)?,
                ),
                (
                    "offsets",
                    TensorView::new(Dtype::I64, vec![self.len() + 1], &offsets)?,
                ),
                ("tokens", TensorView::new(Dtype::I32, vec![n], &tokens)?),
                ("weights", TensorView::new(Dtype::F32, vec![n], &weights)?),
            ],
            &Some(meta),
        )?)
    }

    /// Decode an engramer-v1 file. Require the same hash (including None)
    /// to avoid silently using a different token mapping.
    pub fn from_safetensors(bytes: &[u8], vocab_hash: Option<&str>) -> Result<Self, Error> {
        let (_, header) = SafeTensors::read_metadata(bytes)?;
        let meta = header.metadata().as_ref().ok_or("missing metadata")?;
        if meta.get("format").map(String::as_str) != Some("engramer-v1") {
            return Err("unsupported format".into());
        }
        let cfg: Value = serde_json::from_str(meta.get("config").ok_or("missing config")?)?;
        if cfg.get("vocab_hash") != Some(&json!(vocab_hash)) {
            return Err("vocabulary hash mismatch".into());
        }
        let number = |field: &str| cfg[field].as_u64().ok_or("missing integer");
        let config = Config {
            vocab: number("vocab_size")?.try_into()?,
            min: number("min_order")?.try_into()?,
            max: number("max_order")?.try_into()?,
            min_count: number("min_count")?,
            l1: cfg["l1"].as_f64().ok_or("missing penalty")?,
        };
        config.validate()?;
        let data = SafeTensors::deserialize(bytes)?;
        let keys = data.tensor("contexts")?;
        let offsets = data.tensor("offsets")?;
        let tokens = data.tensor("tokens")?;
        let weights = data.tensor("weights")?;
        let n = keys
            .shape()
            .first()
            .copied()
            .ok_or("missing contexts dimension")?;
        let nnz = tokens.data().len() / 4;
        if keys.dtype() != Dtype::I32
            || keys.shape() != [n, config.max]
            || offsets.dtype() != Dtype::I64
            || offsets.shape() != [n.checked_add(1).ok_or("too many contexts")?]
            || tokens.dtype() != Dtype::I32
            || tokens.shape() != [nnz]
            || weights.dtype() != Dtype::F32
            || weights.shape() != [nnz]
        {
            return Err("invalid tensor layout".into());
        }
        let mut ends = offsets
            .data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b));
        if ends.next() != Some(0) {
            return Err("invalid initial offset".into());
        }
        let mut table = Table::with_capacity(n);
        let mut start = 0;
        let mut seen = std::collections::HashSet::new();
        let width = config.max.checked_mul(4).ok_or("context width overflow")?;
        for (buf, end) in keys.data().chunks_exact(width).zip(ends) {
            let end = usize::try_from(end)?;
            if end <= start || end > nnz {
                return Err("invalid offset".into());
            }
            let key: Vec<_> = buf
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .skip_while(|&id| id == u32::MAX)
                .collect();
            if key.len() < config.min || key.iter().any(|&id| id >= config.vocab) {
                return Err("invalid context".into());
            }

            seen.clear();
            for i in start..end {
                let id = u32::from_le_bytes(tokens.data()[4 * i..4 * i + 4].try_into()?);
                let w = f32::from_le_bytes(weights.data()[4 * i..4 * i + 4].try_into()?);
                if id >= config.vocab || !w.is_finite() || w == 0. || !seen.insert(id) {
                    return Err("invalid correction".into());
                }
                table.values.push((id, w));
            }
            if table.index.insert(key, start..end).is_some() {
                return Err("duplicate context".into());
            }
            start = end;
        }
        if start != nnz {
            return Err("unreferenced corrections".into());
        }
        Ok(Self {
            config,
            tables: super::Tables::Orders(vec![table]),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip() {
        let m = Memory::fit(&[vec![1, 2, 3, 2, 1]], 6, 1, 3, 0.01).unwrap();
        let bytes = m.to_safetensors(Some("abc")).unwrap();
        assert!(Memory::from_safetensors(&bytes, None).is_err());
        assert!(Memory::from_safetensors(&bytes[..bytes.len() - 1], Some("abc")).is_err());
        let loaded = Memory::from_safetensors(&bytes, Some("abc")).unwrap();
        assert_eq!((loaded.len(), loaded.nnz()), (m.len(), m.nnz()));
        for (k, v) in m.rows() {
            assert_eq!(loaded.lookup(k), v);
        }
    }
}
