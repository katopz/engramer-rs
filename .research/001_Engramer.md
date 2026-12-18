# Engramer ver.0.02 · sparse corrections
**Verdict** Engineering gain on the measured CPU workload. No novelty or language quality claim.

[Upstream](https://github.com/Summer110622/Engramer/tree/5fa9ef421521936881c7a5ce3aa2789ae7b97ec2) @ 5fa9ef421521936881c7a5ce3aa2789ae7b97ec2 (MIT, see LICENSE.upstream).

[Paper README](https://raw.githubusercontent.com/Summer110622/Engramer/refs/heads/main/paper/README.md) · [Manuscript](https://github.com/Summer110622/Engramer/blob/5fa9ef421521936881c7a5ce3aa2789ae7b97ec2/paper/engramer.tex) · [KatGPT Research 716](https://github.com/katopz/katgpt-rs/blob/develop/.research/716_Engramer_Sparse_Residual_Memory.md)

The 18 December 2026 draft reports high recall alongside frequent foil flips. The companion note separates those author results from our Rust measurements.

## What transfers

The model uses the longest informative suffix to select sparse additive output corrections. [Compressed suffix trees](https://arxiv.org/abs/1608.04465) also use suffixes, but predict from counts. [Engram](https://arxiv.org/abs/2601.07372) adds internal memory. Here the output correction is independently fitted per suffix.

| Component | Signal and decision |
|---|---|
| Uniform fit | Clip a shared probability to each empirical frequency ± L1. Try the active set, bisect if infeasible. Drop zero rows before lookup. |
| Incremental | Merge counts within document boundaries and rebuild a snapshot. History changes counts, decoding keeps weights fixed. |
| Frozen model | Condition the reference on the isolated suffix. Solve for a common log shift before clipping observed columns. Full-prefix equivalence is unproven. |
| Routing | Numeric identifiers constrain cosine matching. Negative examples compete with aliases. An optional supervised sigmoid gate learns acceptance from labeled examples. |
| Model projection | Fit low-rank ridge factors from supplied activations and output deltas. Hidden injection is approximate through later layers. No base-model optimizer required. |

## Fusion and distillation

A numeric prompt match can select a canonical suffix once, then allow literal matching on later steps. Test false accepts separately from continuation accuracy. A trajectory index could use ordered suffixes to retrieve proposals, but frequency gives no evidence of successful repairs. A fixed escalation policy has no mutable counts. A routing interface can carry abstentions without learning, and a calibrated decision engine needs held-out labels before trusting match scores. No downstream adoption claimed.

The active-set shortcut requires the specific normalization constraint and the fallback rule requires zero to mean no evidence. Neither is a safe generic Rust rewrite. No automatic lint or GPU kernel rule recommended. The useful procedure is differential testing of keys and sparse coefficients before measuring the two APIs. See bench/results.json and tests/memory.rs. Synthetic lookup throughput says nothing about generation latency or task quality.

Review protocol uses a generic subagent.
