//! Semantic index and gate exchange. Format strings mirror upstream
//! ver.0.03 (`engramer-semantic-1`, `engramer-semantic-gate-1`); bytes are
//! written by the Rust encoder and are not byte-identical to Python output.

use super::*;
use safetensors::tensor::{Dtype, SafeTensors, TensorView, serialize};
use serde_json::{Value, json};

type Error = Box<dyn std::error::Error + Send + Sync>;
type Tokens = Vec<Vec<u32>>;
const FORMAT: &str = "engramer-semantic-1";
const GATE_FORMAT: &str = "engramer-semantic-gate-1";
const PROJECTION_FORMAT: &str = "engramer-semantic-projection-v1";

fn scope_to_json(scope: &Scope) -> Value {
    json!({
        "entity": scope.entity,
        "relation": scope.relation,
        "namespace": scope.namespace,
        "exclude": scope.exclude,
        "conflicts": scope.conflicts,
        "mismatch_penalty": scope.mismatch_penalty,
    })
}

fn scope_from_json(value: &Value) -> Result<Scope, String> {
    let field = |name: &str| -> Result<Vec<String>, String> {
        serde_json::from_value(value[name].clone()).map_err(|_| "invalid scope field".into())
    };
    Ok(Scope {
        entity: dedup(field("entity")?),
        relation: dedup(field("relation")?),
        namespace: dedup(field("namespace")?),
        exclude: dedup(field("exclude")?),
        conflicts: dedup(field("conflicts")?),
        mismatch_penalty: value["mismatch_penalty"]
            .as_f64()
            .ok_or("invalid scope field")?,
    })
}

impl<'e> SemanticIndex<'e> {
    /// Encode `semantic_index.safetensors`. Supply one token sequence per
    /// canonical owner in registration order, excluding aliases and
    /// negatives, plus the tokenizer fingerprint.
    pub fn to_safetensors(
        &self,
        tokens: &[Vec<u32>],
        vocab_size: u32,
        vocab_hash: &str,
        encoder: &str,
    ) -> Result<Vec<u8>, Error> {
        if tokens.len() != self.canonical_count
            || tokens
                .iter()
                .any(|ids| ids.is_empty() || ids.iter().any(|&t| t >= vocab_size))
        {
            return Err("expected one valid sequence per canonical owner".into());
        }
        if vocab_hash.is_empty() || encoder.is_empty() {
            return Err("missing vocabulary or encoder fingerprint".into());
        }
        let mut owners = Vec::with_capacity(self.owner_of.len() * 8);
        let mut vectors = Vec::with_capacity(self.owner_of.len() * self.dim * 4);
        for (owner, vector) in self.owner_of.iter().zip(&self.vectors) {
            owners.extend(owner.to_le_bytes());
            for v in vector {
                vectors.extend(v.to_le_bytes());
            }
        }
        let mut tensors: Vec<(&str, TensorView)> = vec![
            (
                "owners",
                TensorView::new(Dtype::I64, vec![self.owner_of.len()], &owners)?,
            ),
            (
                "vectors",
                TensorView::new(Dtype::F32, vec![self.owner_of.len(), self.dim], &vectors)?,
            ),
        ];
        let mut matrix = Vec::with_capacity(if self.projection.is_some() {
            self.dim * self.dim * 4
        } else {
            0
        });
        if let Some(p) = &self.projection {
            for row in p.matrix() {
                for v in row {
                    matrix.extend((v as f32).to_le_bytes());
                }
            }
            tensors.push((
                "projection",
                TensorView::new(Dtype::F32, vec![self.dim, self.dim], &matrix)?,
            ));
        }
        let meta = HashMap::from([
            ("format".to_string(), FORMAT.to_string()),
            ("tokens".to_string(), serde_json::to_string(tokens)?),
            ("keys".to_string(), serde_json::to_string(&self.row_keys)?),
            ("vocab_hash".to_string(), vocab_hash.to_string()),
            ("encoder".to_string(), encoder.to_string()),
            ("forms".to_string(), serde_json::to_string(&self.forms)?),
            (
                "canonical".to_string(),
                serde_json::to_string(&self.canonical)?,
            ),
            (
                "scopes".to_string(),
                serde_json::to_string(&self.scopes.iter().map(scope_to_json).collect::<Vec<_>>())?,
            ),
        ]);
        Ok(serialize(tensors, &Some(meta))?)
    }

    /// Decode `semantic_index.safetensors` and return the canonical token
    /// table. The encoder is checked against its fingerprint, never executed.
    pub fn from_safetensors(
        bytes: &[u8],
        vocab_size: u32,
        vocab_hash: &str,
        encoder: &'e dyn TextEncoder,
    ) -> Result<(Self, Tokens), Error> {
        let (_, header) = SafeTensors::read_metadata(bytes)?;
        let meta = header
            .metadata()
            .as_ref()
            .ok_or("missing semantic metadata")?;
        if meta.get("format").map(String::as_str) != Some(FORMAT) {
            return Err("invalid semantic index".into());
        }
        if meta.get("encoder").map(String::as_str) != Some(encoder.fingerprint()) {
            return Err("index requires the same encoder".into());
        }
        if meta.get("vocab_hash").map(String::as_str) != Some(vocab_hash) {
            return Err("semantic index vocab_hash mismatch".into());
        }
        let ids: Tokens = serde_json::from_str(meta.get("tokens").ok_or("missing tokens")?)?;
        let row_keys: Vec<Vec<String>> =
            serde_json::from_str(meta.get("keys").ok_or("missing keys")?)?;
        let forms: Vec<String> = serde_json::from_str(meta.get("forms").ok_or("missing forms")?)?;
        let canonical: Option<Vec<String>> =
            serde_json::from_str(meta.get("canonical").ok_or("missing canonical")?)?;
        let scopes: Vec<Scope> =
            serde_json::from_str::<Vec<Value>>(meta.get("scopes").ok_or("missing scopes")?)?
                .iter()
                .map(scope_from_json)
                .collect::<Result<_, _>>()?;
        let data = SafeTensors::deserialize(bytes)?;
        let owners = data.tensor("owners")?;
        let vectors = data.tensor("vectors")?;
        let n = row_keys.len();
        let &[rows, dim] = vectors.shape() else {
            return Err("expected vector matrix".into());
        };
        let invalid = || "invalid semantic index data";
        if ids.is_empty()
            || row_keys.is_empty()
            || forms.len() != n
            || scopes.len() != ids.len()
            || forms.iter().any(String::is_empty)
            || row_keys.iter().flatten().any(String::is_empty)
            || rows != n
            || dim == 0
            || owners.dtype() != Dtype::I64
            || owners.shape() != [n]
            || vectors.dtype() != Dtype::F32
        {
            return Err(invalid().into());
        }
        let owner_values: Vec<i64> = owners
            .data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b))
            .collect();
        if owner_values
            .iter()
            .any(|&o| o < -1 || o >= ids.len() as i64)
        {
            return Err(invalid().into());
        }
        let width = dim.checked_mul(4).ok_or("vector width overflow")?;
        let mut vector_rows = Vec::with_capacity(n);
        for buf in vectors.data().chunks_exact(width) {
            let row: Vec<f32> = buf
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            if row.iter().any(|x| !x.is_finite()) {
                return Err(invalid().into());
            }
            vector_rows.push(row);
        }
        let mut by_owner: HashMap<i64, &Vec<String>> = HashMap::new();
        for (owner, key) in owner_values.iter().zip(&row_keys) {
            if *owner >= 0 && by_owner.insert(*owner, key).is_some_and(|old| old != key) {
                return Err("inconsistent numeric keys for owner".into());
            }
        }
        let mut sorted: Vec<i64> = owner_values.iter().copied().filter(|o| *o >= 0).collect();
        sorted.sort_unstable();
        sorted.dedup();
        if sorted != (0..ids.len() as i64).collect::<Vec<_>>() {
            return Err(invalid().into());
        }
        if ids
            .iter()
            .any(|row| row.is_empty() || row.iter().any(|&t| t >= vocab_size))
        {
            return Err(invalid().into());
        }
        if let Some(canonical) = &canonical
            && (canonical.len() != ids.len()
                || canonical.iter().enumerate().any(|(i, text)| {
                    Some(split(text).0.as_slice())
                        != by_owner.get(&(i as i64)).map(|v| v.as_slice())
                }))
        {
            return Err("invalid canonical prompts".into());
        }
        let projection = if data
            .names()
            .iter()
            .any(|name| name.as_str() == "projection")
        {
            let tensor = data.tensor("projection")?;
            let &[a, b] = tensor.shape() else {
                return Err("expected projection matrix".into());
            };
            if a != b || a != dim || tensor.dtype() != Dtype::F32 {
                return Err("expected projection matrix".into());
            }
            let matrix: Vec<Vec<f64>> = tensor
                .data()
                .chunks_exact(width)
                .map(|buf| {
                    buf.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| f64::from(f32::from_le_bytes(*b)))
                        .collect()
                })
                .collect();
            Some(SemanticProjection::new(&matrix)?)
        } else {
            None
        };
        let projected = match &projection {
            Some(p) => p.apply(
                &vector_rows
                    .iter()
                    .map(|r| r.iter().map(|&v| f64::from(v)).collect())
                    .collect::<Vec<_>>(),
            )?,
            None => vector_rows.clone(),
        };
        let mut index = Self {
            encoder,
            canonical_count: ids.len(),
            row_keys,
            canonical,
            scopes,
            buckets: HashMap::new(),
            bucket_order: Vec::new(),
            owner_of: owner_values,
            vectors: vector_rows,
            projected,
            forms,
            lex: Vec::new(),
            projection,
            schema: HashMap::new(),
            dim,
        };
        index.lex = index.forms.iter().map(|f| shingles(f)).collect();
        for (i, key) in index.row_keys.iter().enumerate() {
            if !index.buckets.contains_key(key) {
                index.bucket_order.push(key.clone());
                index.buckets.insert(key.clone(), Vec::new());
            }
            index.buckets.get_mut(key).unwrap().push(i);
        }
        index.build_schema();
        Ok((index, ids))
    }
}

impl SemanticGate {
    /// Contents of Python's `semantic_gate.json`.
    pub fn to_json(&self) -> Result<String, Error> {
        Ok(serde_json::to_string(&json!({
            "format": GATE_FORMAT,
            "weights": self.weights,
            "threshold": self.threshold,
        }))?)
    }

    pub fn from_json(text: &str) -> Result<Self, Error> {
        let v: Value = serde_json::from_str(text)?;
        if v["format"] != GATE_FORMAT {
            return Err("unknown gate format".into());
        }
        let weights: [f64; 14] = serde_json::from_value(v["weights"].clone())?;
        Ok(Self::new(
            weights,
            v["threshold"].as_f64().ok_or("missing threshold")?,
        )?)
    }
}

impl SemanticProjection {
    /// Contents of Python's `semantic_projection.safetensors`.
    pub fn to_safetensors_bytes(&self) -> Result<Vec<u8>, Error> {
        let d = self.dim();
        let mut matrix = Vec::with_capacity(d * d * 4);
        for row in self.matrix() {
            for v in row {
                matrix.extend((v as f32).to_le_bytes());
            }
        }
        let meta = HashMap::from([("format".to_string(), PROJECTION_FORMAT.to_string())]);
        Ok(serialize(
            [("matrix", TensorView::new(Dtype::F32, vec![d, d], &matrix)?)],
            &Some(meta),
        )?)
    }

    pub fn from_safetensors_bytes(bytes: &[u8]) -> Result<Self, Error> {
        let (_, header) = SafeTensors::read_metadata(bytes)?;
        let meta = header.metadata().as_ref().ok_or("missing metadata")?;
        if meta.get("format").map(String::as_str) != Some(PROJECTION_FORMAT) {
            return Err("unrecognized semantic projection".into());
        }
        let data = SafeTensors::deserialize(bytes)?;
        if data.names().len() != 1 || data.names()[0].as_str() != "matrix" {
            return Err("unrecognized semantic projection".into());
        }
        let tensor = data.tensor("matrix")?;
        let &[a, b] = tensor.shape() else {
            return Err("expected projection matrix".into());
        };
        if a != b || a == 0 || tensor.dtype() != Dtype::F32 {
            return Err("expected projection matrix".into());
        }
        let width = a.checked_mul(4).ok_or("vector width overflow")?;
        let matrix: Vec<Vec<f64>> = tensor
            .data()
            .chunks_exact(width)
            .map(|buf| {
                buf.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f64::from(f32::from_le_bytes(*b)))
                    .collect()
            })
            .collect();
        Ok(SemanticProjection::new(&matrix)?)
    }
}
