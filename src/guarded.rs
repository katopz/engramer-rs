//! Conservative settings for broad corpora and model-written text. They work
//! with every store. They reduce interference and do not check facts.
//!
//! Feeding a model's own output back into its memory can lock it onto the
//! first token it samples. Lower strength slows that down. Only an independent
//! check of each document prevents it, so pass new documents through
//! [`verify`] before `update`.
use crate::{Config, Memory, generation::Processor};

/// The highest strength [`Processor::guarded`] accepts.
pub const MAX_STRENGTH: f32 = 0.3;

impl Config {
    /// Match only four- and five-token suffixes seen at least twice.
    pub const fn guarded(vocab: u32) -> Self {
        Self {
            vocab,
            min: 4,
            max: 5,
            l1: 0.05,
            min_count: 2,
        }
    }
}

impl<'m> Processor<'m> {
    /// Suffix correction with a strength of at most [`MAX_STRENGTH`].
    pub fn guarded(memory: &'m Memory, strength: f32) -> Result<Self, &'static str> {
        if strength > MAX_STRENGTH {
            return Err("guarded strength must not exceed 0.3");
        }
        Self::suffix(memory, strength)
    }
}

/// Keep the documents an independent verifier approves, in order, and count
/// the rejected ones. If the verifier fails on any document, nothing is
/// returned and so nothing can be stored.
pub fn verify<E>(
    docs: impl IntoIterator<Item = Vec<u32>>,
    mut verifier: impl FnMut(&[u32]) -> Result<bool, E>,
) -> Result<(Vec<Vec<u32>>, usize), E> {
    let mut approved = Vec::new();
    let mut rejected = 0;
    for doc in docs {
        if verifier(&doc)? {
            approved.push(doc);
        } else {
            rejected += 1;
        }
    }
    Ok((approved, rejected))
}
