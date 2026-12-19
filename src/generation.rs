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
    Continuation {
        width: usize,
        paths: HashMap<Vec<u32>, Vec<(u32, f32)>>,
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
    /// Bind a sparse answer path to each accepted prompt without mutating
    /// per-beam state. For multi-token answers supply one nonempty, unpadded
    /// sequence of continuation IDs per canonical prompt in registration
    /// order: the exact suffixes used when fitting the memory, including any
    /// leading-space tokenization. Only positive, memory-supported steps on a
    /// matching path are biased. Divergence, a missing step or the end of the
    /// path stops correction. Rebind after updates to the memory or routes.
    pub fn continuation(
        memory: &'m Memory,
        prompts: &[Vec<u32>],
        routes: &[Option<usize>],
        canonical: &[Vec<u32>],
        answers: &[Vec<u32>],
        strength: f32,
    ) -> Result<Self, &'static str> {
        let width = prompts.first().ok_or("empty batch")?.len();
        if width == 0 || prompts.len() != routes.len() {
            return Err("invalid route batch");
        }
        if answers.len() != canonical.len() {
            return Err("answer_ids needs one row per canonical prompt");
        }
        if answers
            .iter()
            .any(|row| row.is_empty() || row.iter().any(|&t| t >= memory.config.vocab))
        {
            return Err("answer_ids must contain nonempty rows of valid token IDs");
        }
        if canonical
            .iter()
            .any(|ids| ids.iter().any(|&t| t >= memory.config.vocab))
            || prompts
                .iter()
                .any(|row| row.len() != width || row.iter().any(|&t| t >= memory.config.vocab))
        {
            return Err("invalid prompt shape or vocabulary");
        }
        if routes
            .iter()
            .any(|route| route.is_some_and(|owner| owner >= canonical.len()))
        {
            return Err("invalid route owner");
        }
        // Snapshot only coefficients supported by the fitted memory. At a
        // suffix collision, alternative continuations belong to other facts.
        let mut by_owner: HashMap<usize, Vec<(u32, f32)>> = HashMap::new();
        let mut paths: HashMap<Vec<u32>, Vec<(u32, f32)>> = HashMap::with_capacity(prompts.len());
        let mut max_steps = 0usize;
        for (prompt, route) in prompts.iter().zip(routes) {
            let path = route.map_or_else(Vec::new, |owner| {
                by_owner
                    .entry(owner)
                    .or_insert_with(|| {
                        let mut context = canonical[owner].clone();
                        let mut path = Vec::new();
                        for &token in &answers[owner] {
                            let weight = memory
                                .lookup(&context)
                                .iter()
                                .find(|(t, _)| *t == token)
                                .map_or(0., |&(_, w)| w);
                            if weight <= 0. || !weight.is_finite() {
                                break;
                            }
                            path.push((token, weight));
                            context.push(token);
                        }
                        path
                    })
                    .clone()
            });
            match paths.entry(prompt.clone()) {
                std::collections::hash_map::Entry::Occupied(entry) => {
                    if entry.get() != &path {
                        return Err("identical model inputs must route to the same correction");
                    }
                }
                std::collections::hash_map::Entry::Vacant(entry) => {
                    max_steps = max_steps.max(path.len());
                    entry.insert(path);
                }
            }
        }
        Self::new(memory, strength, Mode::Continuation { width, paths })
    }
    /// A borrowed row for sparse device scatter. Scale once by strength().
    /// A rejected route or a divergent or finished continuation is empty.
    pub fn corrections(&self, ids: &[u32]) -> &[(u32, f32)] {
        match &self.mode {
            Mode::Suffix(memory) => memory.lookup(ids),
            Mode::First { width, updates } if ids.len() == *width => {
                updates.get(ids).copied().unwrap_or_default()
            }
            Mode::First { .. } => &[],
            Mode::Continuation { width, paths } => {
                if ids.len() < *width {
                    return &[];
                }
                let step = ids.len() - *width;
                let Some(path) = paths.get(&ids[..*width].to_vec()) else {
                    return &[];
                };
                // Check the entire generated prefix so a divergent beam cannot
                // reactivate merely because its last tokens collide.
                if step >= path.len()
                    || ids[*width..]
                        .iter()
                        .zip(&path[..step])
                        .any(|(&id, &(token, _))| id != token)
                {
                    return &[];
                }
                &path[step..step + 1]
            }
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
