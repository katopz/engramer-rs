use super::*;
use safetensors::tensor::{Dtype, SafeTensors, TensorView, serialize};
use serde_json::{Value, json};

type Error = Box<dyn std::error::Error + Send + Sync>;
type Tokens = Vec<Vec<u32>>;
const FORMAT: &str = "engramer-prompts-v1";

fn validate(tokens: &[Vec<u32>], vocab_size: u32, vocab_hash: &str, encoder: &str) -> Checked<()> {
    if tokens.is_empty()
        || tokens
            .iter()
            .any(|ids| ids.is_empty() || ids.iter().any(|&t| t >= vocab_size))
    {
        return Err("invalid canonical prompt tokens");
    }
    if vocab_hash.is_empty() || encoder.is_empty() {
        return Err("missing vocabulary or encoder fingerprint");
    }
    Ok(())
}

impl PromptIndex {
    /// Encode `prompt_index.safetensors`. Supply one token sequence per
    /// canonical owner in insertion order, excluding aliases and negatives.
    pub fn to_safetensors(
        &self,
        tokens: &[Vec<u32>],
        vocab_size: u32,
        vocab_hash: &str,
        encoder: &str,
    ) -> Result<Vec<u8>, Error> {
        validate(tokens, vocab_size, vocab_hash, encoder)?;
        if tokens.len() != self.keys.len() {
            return Err("expected one sequence per canonical owner".into());
        }
        let dim = self.dim.ok_or("empty index")?;
        let mut buckets: Vec<_> = self.buckets.iter().collect();
        buckets.sort_unstable_by_key(|(key, _)| *key);
        let mut keys = Vec::new();
        let mut owners = Vec::new();
        let mut vectors = Vec::new();
        for (key, rows) in buckets {
            for row in rows {
                keys.push(key);
                let owner = row.owner.map(i64::try_from).transpose()?.unwrap_or(-1);
                owners.extend(owner.to_le_bytes());
                vectors.extend(row.vector.iter().flat_map(|x| x.to_le_bytes()));
            }
        }
        let meta = HashMap::from([
            ("format".into(), FORMAT.into()),
            ("tokens".into(), serde_json::to_string(tokens)?),
            ("keys".into(), serde_json::to_string(&keys)?),
            ("vocab_hash".into(), vocab_hash.into()),
            ("encoder".into(), encoder.into()),
        ]);
        Ok(serialize(
            [
                (
                    "owners",
                    TensorView::new(Dtype::I64, vec![keys.len()], &owners)?,
                ),
                (
                    "vectors",
                    TensorView::new(Dtype::F32, vec![keys.len(), dim], &vectors)?,
                ),
            ],
            &Some(meta),
        )?)
    }

    /// Decode `prompt_index.safetensors` and return the canonical token table.
    /// Both expected fingerprints are caller supplied. No model is loaded.
    pub fn from_safetensors(
        bytes: &[u8],
        vocab_size: u32,
        vocab_hash: &str,
        encoder: &str,
    ) -> Result<(Self, Tokens), Error> {
        let (_, header) = SafeTensors::read_metadata(bytes)?;
        let meta = header
            .metadata()
            .as_ref()
            .ok_or("missing prompt metadata")?;
        for (key, value) in [
            ("format", FORMAT),
            ("vocab_hash", vocab_hash),
            ("encoder", encoder),
        ] {
            if meta.get(key).map(String::as_str) != Some(value) {
                return Err(format!("prompt index {key} mismatch").into());
            }
        }
        let tokens: Tokens = serde_json::from_str(meta.get("tokens").ok_or("missing tokens")?)?;
        validate(&tokens, vocab_size, vocab_hash, encoder)?;
        let keys: Vec<Vec<String>> = serde_json::from_str(meta.get("keys").ok_or("missing keys")?)?;
        let data = SafeTensors::deserialize(bytes)?;
        let owners = data.tensor("owners")?;
        let vectors = data.tensor("vectors")?;
        let n = keys.len();
        let &[rows, dim] = vectors.shape() else {
            return Err("expected vector matrix".into());
        };
        if n < tokens.len()
            || rows != n
            || dim == 0
            || owners.shape() != [n]
            || owners.dtype() != Dtype::I64
            || vectors.dtype() != Dtype::F32
        {
            return Err("invalid prompt tensors".into());
        }
        let width = dim.checked_mul(4).ok_or("vector width overflow")?;
        let mut canonical = vec![None; tokens.len()];
        let mut buckets: HashMap<_, Vec<_>> = HashMap::new();
        let ids = owners
            .data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b));
        for ((key, id), buf) in keys
            .into_iter()
            .zip(ids)
            .zip(vectors.data().chunks_exact(width))
        {
            let owner = if id == -1 {
                None
            } else {
                let i = usize::try_from(id)?;
                let slot = canonical.get_mut(i).ok_or("invalid owner")?;
                if slot.get_or_insert_with(|| key.clone()) != &key {
                    return Err("alias changes identifiers".into());
                }
                Some(i)
            };
            let vector: Vec<_> = buf
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            if !vector.iter().all(|x| x.is_finite())
                || vector.iter().map(|x| x * x).sum::<f32>() > 1.0001
            {
                return Err("invalid normalized embedding".into());
            }
            buckets
                .entry(key)
                .or_default()
                .push(Prototype { owner, vector });
        }
        let keys = canonical
            .into_iter()
            .collect::<Option<_>>()
            .ok_or("missing canonical prototype")?;
        Ok((
            Self {
                keys,
                buckets,
                dim: Some(dim),
            },
            tokens,
        ))
    }
}

impl ConfidenceGate {
    /// Contents of Python's `confidence_gate.json`.
    pub fn to_json(&self) -> Result<String, Error> {
        Ok(serde_json::to_string(
            &json!({"format":"engramer-gate-1","weights":self.weights,"threshold":self.threshold}),
        )?)
    }
    pub fn from_json(text: &str) -> Result<Self, Error> {
        let v: Value = serde_json::from_str(text)?;
        if v["format"] != "engramer-gate-1" {
            return Err("unknown gate format".into());
        }
        Ok(Self::new(
            serde_json::from_value(v["weights"].clone())?,
            v["threshold"].as_f64().ok_or("missing threshold")?,
        )?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prompt_exchange() -> Result<(), Error> {
        let mut idx = PromptIndex::default();
        idx.add("a 9", &[1., 0.])?;
        idx.add("a 04", &[0., 1.])?;
        idx.alias(0, "b 9", &[0., 1.])?;
        idx.negative("c 9", &[-1., 0.])?;
        let ids = vec![vec![1, 2], vec![3]];
        let bytes = idx.to_safetensors(&ids, 4, "vh", "custom")?;
        let load = |v, h, e| PromptIndex::from_safetensors(&bytes, v, h, e);
        let (mut copy, table) = load(4, "vh", "custom")?;
        assert_eq!(table, ids);
        assert_eq!(copy.route("b 9", &[0., 1.])?, Some(0));
        assert_eq!(copy.route("c 9", &[-1., 0.])?, None);
        assert_eq!(copy.route("a 04", &[0., 1.])?, Some(1));
        copy.alias(0, "d 9", &[1., 0.])?;
        assert!(load(3, "vh", "custom").is_err());
        assert!(load(4, "bad", "custom").is_err());
        assert!(load(4, "vh", "bad").is_err());
        let mut corrupt = bytes;
        let n = corrupt.len();
        corrupt[n - 4..].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(PromptIndex::from_safetensors(&corrupt, 4, "vh", "custom").is_err());
        Ok(())
    }
    #[test]
    fn gate_exchange() -> Result<(), Error> {
        let gate = ConfidenceGate::new([1., 2., 3., 4., 5.], 0.75)?;
        let json = gate.to_json()?;
        let copy = ConfidenceGate::from_json(&json)?;
        assert_eq!(copy.weights(), gate.weights());
        assert_eq!(copy.threshold, gate.threshold);
        assert!(ConfidenceGate::from_json(&json.replace("0.75", "1.2")).is_err());
        Ok(())
    }
}
