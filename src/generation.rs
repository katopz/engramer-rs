//! Stateless score hooks for generation. The host supplies current beam prefixes
//! and a mutable, row-major [batch, vocabulary] score buffer on each step.
use super::Memory;
use std::collections::HashMap;

enum Mode<'m> {
    Suffix(&'m Memory),
    First {
        width: usize,
        updates: HashMap<Vec<u32>, &'m [(u32, f32)]>,
    },
}

pub struct Processor<'m> {
    mode: Mode<'m>,
    strength: f32,
    vocab: usize,
}

impl<'m> Processor<'m> {
    fn new(memory: &'m Memory, strength: f32, mode: Mode<'m>) -> Result<Self, &'static str> {
        if !strength.is_finite() || strength < 0. {
            return Err("invalid strength");
        }
        Ok(Self {
            mode,
            strength,
            vocab: memory.config.vocab as usize,
        })
    }
    pub fn suffix(memory: &'m Memory, strength: f32) -> Result<Self, &'static str> {
        Self::new(memory, strength, Mode::Suffix(memory))
    }
    /// Bind padded prompts to accepted canonical token sequences once.
    /// A rejected route (None) always leaves its scores unchanged.
    pub fn first(
        memory: &'m Memory,
        prompts: &[Vec<u32>],
        canonical: &[Option<&[u32]>],
        strength: f32,
    ) -> Result<Self, &'static str> {
        let width = prompts.first().ok_or("empty batch")?.len();
        if width == 0 || prompts.len() != canonical.len() {
            return Err("invalid route batch");
        }
        let mut updates = HashMap::with_capacity(prompts.len());
        for (prompt, route) in prompts.iter().zip(canonical) {
            if prompt.len() != width
                || prompt
                    .iter()
                    .chain(route.iter().flat_map(|ids| ids.iter()))
                    .any(|&t| t >= memory.config.vocab)
            {
                return Err("invalid prompt shape or vocabulary");
            }
            let correction = route.map_or(&[][..], |ids| memory.lookup(ids));
            if updates
                .insert(prompt.clone(), correction)
                .is_some_and(|old| old != correction)
            {
                return Err("conflicting routes for identical input");
            }
        }
        Self::new(memory, strength, Mode::First { width, updates })
    }
    /// A borrowed row for sparse device scatter. Scale once by strength().
    pub fn corrections(&self, ids: &[u32]) -> &'m [(u32, f32)] {
        match &self.mode {
            Mode::Suffix(memory) => memory.lookup(ids),
            Mode::First { width, updates } if ids.len() == *width => {
                updates.get(ids).copied().unwrap_or_default()
            }
            Mode::First { .. } => &[],
        }
    }
    pub fn strength(&self) -> f32 {
        self.strength
    }
    /// The output stride can exceed the memory vocabulary for padded heads.
    pub fn apply_batch(
        &self,
        prefixes: &[impl AsRef<[u32]>],
        scores: &mut [f32],
        stride: usize,
    ) -> Result<(), &'static str> {
        self.check_shape(prefixes.len(), scores.len(), stride)?;
        if self.strength != 0. {
            for (ids, row) in prefixes.iter().zip(scores.chunks_exact_mut(stride)) {
                super::scatter(self.corrections(ids.as_ref()), row, self.strength);
            }
        }
        Ok(())
    }

    fn check_shape(&self, batch: usize, len: usize, stride: usize) -> Result<(), &'static str> {
        if stride < self.vocab || batch.checked_mul(stride) != Some(len) {
            return Err("invalid score shape");
        }
        Ok(())
    }

    /// Uses the current Rayon pool and disjoint score rows for 1,024+ requests.
    /// Run the outer decode loop inside pool.install to amortize dispatch.
    /// Prefer apply_batch for single requests and already parallel hosts.
    #[cfg(feature = "parallel-apply")]
    pub fn apply_batch_parallel(
        &self,
        prefixes: &[impl AsRef<[u32]> + Sync],
        scores: &mut [f32],
        stride: usize,
    ) -> Result<(), &'static str> {
        use rayon::prelude::*;
        // The paired fixture lost at 8 and 128 rows, and won at 1024 and 4096.
        if prefixes.len() < 1024 || rayon::current_num_threads() == 1 {
            return self.apply_batch(prefixes, scores, stride);
        }
        self.check_shape(prefixes.len(), scores.len(), stride)?;
        if self.strength == 0. {
            return Ok(());
        }
        prefixes
            .par_iter()
            .zip(scores.par_chunks_exact_mut(stride))
            .with_min_len(128)
            .for_each(|(ids, row)| {
                super::scatter(self.corrections(ids.as_ref()), row, self.strength)
            });
        Ok(())
    }
}
