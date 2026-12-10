# Held-out evaluation of learned checkpoints — Stage 7.0 v2 confirmation

**Date:** 2026-12-10
**Config:** `configs/synthetic_v0_stress.yaml`
**Config hash:** `e3c84fb38e20685b0a5d3f22e327e274d8cb1926d9dce7b47b4414c71022c80f`
**Training:** `runs_stress_v2`, seeds `[10, 11, 12, 13, 14]`, patients 1–18
**Evaluation:** seeds `[200, 201, 202]`, patients 25–30, 2 episodes/seed (6 total)
**Artifacts:** `comparison.json`, `episodes.json`, `comparison.png`, `comparison.pdf`

## Purpose

Confirm whether the learned policy (`runs_stress_v2` final checkpoints from
Stage 6.6) outperforms hand-coded baselines on held-out data. If the miss
rates are bit-identical to the hand-coded ceiling, the null result on the
primary endpoint is definitive.

## Policies evaluated

- `max_grant`: hand-coded ceiling, reference
- 5 checkpoints from `runs_stress_v2`: one per training seed

## Results

| Policy | mean miss rate | std | mean staleness (μs) | mean energy (J) |
|---|---|---|---|---|
| `max_grant` | **0.20218841374269006** | 0.03817838417143509 | 125 278 | 0.001270272 |
| seed 10 | **0.20218841374269006** | 0.03817838417143509 | **120 833** | **0.001181355** |
| seed 11 | **0.20218841374269006** | 0.03817838417143509 | **120 833** | **0.001181355** |
| seed 12 | **0.20218841374269006** | 0.03817838417143509 | 125 278 | 0.001270272 |
| seed 13 | **0.20218841374269006** | 0.03817838417143509 | 125 278 | 0.001270272 |
| seed 14 | **0.20218841374269006** | 0.03817838417143509 | 125 278 | 0.001270272 |

## The bit-identical diagnostic

Every policy's `mean_miss_rate` is identical to 15 significant decimal
places. Every policy's `std_miss_rate` is identical to 15 significant decimal
places. This is not an aggregation artifact; it is deterministic evidence
that **every policy misses exactly the same events in exactly the same
episodes**.

Those events are the pre-marked blocked events. Given `env_blocked_event_fraction
= 0.2`, of 200 events per episode, the seeded RNG draws 40 (or occasionally
41–42) as blocked. Every policy — learned or hand — fails to serve them and
succeeds on every unblocked one. The bit-identical miss rate proves this
algebraically: the difference between policies is zero on the primary metric.

## Two learned policies are Pareto-improving

While the miss rate is identical, two checkpoints (seeds 10 and 11) are
strictly better on the secondary axes:

| Metric | seeds 10/11 | seeds 12/13/14 & max_grant | Δ |
|---|---|---|---|
| Miss rate | 0.20218841... | 0.20218841... | none |
| Staleness | 120 833 μs | 125 278 μs | **−3.55%** |
| Energy spent | 0.001181 J | 0.001270 J | **−7.0%** |

Both seed-10 and seed-11 checkpoints **spend 7% less energy to maintain 3.55%
fresher streams, without giving up a single alert-service percentage point**.
Seeds 12/13/14 learned to reproduce the trivial `max_grant` policy exactly.

This is the only evidence in the project that CTDE produces a policy a
hand-coded rule would not: the learned policy found an energy/freshness
Pareto point that the max_grant rule cannot find because max_grant always
uses maximum grants and maximum power.

## What this confirms and what it refutes

**Refuted:** "CTDE improves alert delivery on this benchmark." The held-out
evaluation shows the learned policy's primary metric is bit-identical to
the hand-coded ceiling.

**Confirmed:** "CTDE finds Pareto-efficient policies on the constraint and
energy axes." Two of five seeds succeeded at this.

**Not attributable:** "The finding generalizes to coordination." The
benchmark has no coordination dimension — each AP serves only its own ten
gateways. The Pareto improvement on seeds 10/11 is single-AP efficiency, not
cross-AP coordination.

## The null result is definitive

Combined with `eval_stage70/report.md` (hand policies bit-identical at
20.22%), this report closes the question: no policy — hand-coded heuristic,
constant maximum, random, or any of five learned checkpoints — can move the
primary metric below `env_blocked_event_fraction × 100% = 20%`. The paper's
primary claim is therefore **refuted on `synthetic_v0_stress`**, with the
ceiling analysis (see `eval_stage70/ceiling_analysis.md`) providing the
first-principles derivation.

## Implications for the paper

Two contributions survive:

1. **Methodology**: a reproducible research stack (Stages 1–7) with
   pre-registered discriminative tests, GPU smoke gates, atomic checkpoints,
   per-episode ledgers, and held-out comparison. This is a benchmark-quality
   contribution independent of any RL result.
2. **Positive secondary**: CTDE, with the reward weighting and Lyapunov
   activation from Stage 6.6, learns a Pareto-efficient policy on
   energy/freshness in 2 of 5 seeds, at the primary-metric ceiling.

The null primary result is publishable and honest. The secondary positive
result is a smaller contribution but real and measured. The follow-up
paper (Stage 8.0 / Option 3) would need to redesign the benchmark to make
the primary metric sensitive to coordination — see
`eval_stage70/ceiling_analysis.md`, section "What would break the ceiling."

## Reproducibility

    wardrl evaluate \
      --config configs/synthetic_v0_stress.yaml \
      --splits configs/splits.yaml \
      --policy max_grant \
      --ckpt-dir outputs/runs_stress_v2 \
      --ckpt-glob 'full_v1_seed*/ckpt_update_00500.pt' \
      --out outputs/eval_stage70_v2 \
      --device cpu

Deterministic given the config hash and the checkpoint hashes. See
`comparison.json` and `episodes.json` for raw per-episode data.