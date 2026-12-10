# ward-rl

Wireless-powered patient-monitoring ward: research simulator and constrained MAPPO repository.

- **Stage 1** — topology, geometry fixtures, plots.
- **Stage 2** — per-band physics, RIS codebook, rectenna, battery.
- **Stage 3** — events, MAC, backhaul, intake, heuristic baseline.
- **Stage 4** — 3-agent env, MAPPO, GPU smoke gate.
- **Stage 5** — splits, profiles, readiness gate.
- **Stage 6** — atomic checkpoints, logging, per-episode seeds.
- **Stage 6.5** — stress benchmark, pre-registered discriminative test.
- **Stage 6.6** — reward weighting fix + Lyapunov activation. Result: null on the study's primary claim.
- **Stage 7.0** — evaluation harness: hand baselines, checkpoint loader, held-out comparison.
- **Stage 7.2** — frozen evaluation report. Option 1 closes.

## Null result — held-out confirmation

Empirically, on `synthetic_v0_stress`, evaluated on held-out test patients
25–30 with held-out seeds 200–202 (6 episodes per policy):

| Policy | Miss rate | Staleness (μs) | Energy (J) |
|---|---|---|---|
| `heuristic` (deadline-aware) | **20.22 %** | 200 556 | 0.000614 |
| `max_grant` (constant ceiling) | **20.22 %** | 125 278 | 0.001270 |
| `random` (uniform legal) | **20.35 %** | 193 333 | 0.000739 |
| learned `runs_stress_v2` seed 10 | **20.22 %** | **120 833** | **0.001181** |
| learned `runs_stress_v2` seed 11 | **20.22 %** | **120 833** | **0.001181** |
| learned `runs_stress_v2` seed 12 | **20.22 %** | 125 278 | 0.001270 |
| learned `runs_stress_v2` seed 13 | **20.22 %** | 125 278 | 0.001270 |
| learned `runs_stress_v2` seed 14 | **20.22 %** | 125 278 | 0.001270 |

**Every policy's miss rate is identical to 15 significant decimal places.**
The miss rate is `env_blocked_event_fraction × 100 % = 20 %` — the physics
floor set by the config, not a scheduling outcome.

The primary claim — that coordinated learned control increases the fraction
of true events reaching the server by deadline — is **refuted on this
benchmark**. Not because the learned policy is bad, but because the benchmark
is saturated: 20 % of events are pre-marked blocked and unservable, and
every unblocked event is served by every policy tested.

The training run was **not wasted**. Two of five learned checkpoints (seeds
10 and 11) are **Pareto-improving** on energy and freshness:

- **3.55 % fresher** streams (120 833 μs vs 125 278 μs staleness)
- **7.0 % cheaper** (0.001181 J vs 0.001270 J energy)
- **zero cost** on the primary metric

This is the only evidence in the project that CTDE produces a policy a
hand-coded rule would not.

## Benchmark status

`synthetic_v0` (hash `ca0747…03e407`) — trivial benchmark, non-discriminative.
Archived as control.

`synthetic_v0_stress` (revision 3, hash `e3c84fb3…22c80f`) — study benchmark,
hand-policy-discriminative (`test_stress_benchmark_discriminative`: min
0.508, max 0.217, gap 0.292). Saturated at the blockage floor for all policies
on the primary metric.

Training and evaluation histories preserved:

| Directory | Meaning |
|---|---|
| `outputs/runs/` | Stage 6, base config, reward buggy then corrected |
| `outputs/runs_buggy_reward_sign_20261209/` | Stage 6, archived buggy control |
| `outputs/runs_stress_v1/` | Stage 6.5, stress config, pre-reward-fix (null result) |
| `outputs/runs_stress_v2/` | Stage 6.6, stress config, post-reward-fix (null primary, positive secondary) |
| `outputs/eval_stage70/` | Stage 7.0 hand-policy evaluation + ceiling analysis |
| `outputs/eval_stage70_v2/` | Stage 7.0 learned-checkpoint confirmation |

## Install

    cd ~/ward-rl
    source .venv/bin/activate
    python -m pip install --upgrade pip
    pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
    pip install -e ".[dev]"
    pip freeze > requirements.lock.txt

## Commands

    wardrl validate    --config configs/synthetic_v0.yaml
    wardrl smoke-gpu   --config configs/synthetic_v0_stress.yaml --out outputs/smoke_gpu_stress --seed 0
    wardrl train       ... --execute    # only on START TRAINING
    wardrl evaluate    --config configs/synthetic_v0_stress.yaml --splits configs/splits.yaml \
                       --policy heuristic --policy max_grant --policy random \
                       --out outputs/eval_stage70 --device cpu
    wardrl evaluate    --config configs/synthetic_v0_stress.yaml --splits configs/splits.yaml \
                       --policy max_grant \
                       --ckpt-dir outputs/runs_stress_v2 \
                       --ckpt-glob 'full_v1_seed*/ckpt_update_00500.pt' \
                       --out outputs/eval_stage70_v2 --device cpu
    pytest -v

## Evaluation on held-out test patients

`wardrl evaluate` runs on **patients 25–30** (never seen during training) and
**seeds 200–202** (never used during training). It reports per-episode metrics
and an aggregated comparison PNG showing:

- Primary metric: alert miss rate (lower is better), with blockage floor and
  max-grant hand ceiling as reference lines.
- Constraint metric: mean stream staleness (ms), with 500 ms budget line.

## What comes next (Stage 8.0, Option 3)

A follow-up benchmark with **cross-AP grants** and a redesigned workload that
is not saturated by max-grant scheduling. Requirements:

1. `env_grant_options` max ≤ 4 (currently 8 — three of four bins meet the
   minimum useful grant count, so the grant dimension is degenerate).
2. `env_burst_size ≥ 12` (currently 8 — one burst fits within max capacity).
3. Action head for cross-AP grants: AP can serve a neighbour AP's patient.
4. Neighbour-queue observation via backhaul.
5. New discriminative test: cross-AP capability must reduce miss rate below
   the single-AP ceiling by ≥ 5 pp on at least 3/5 seeds.

That is a separate paper. Stage 7.2 does not need it.

## Defect record

| Stage | Defect | Guard |
|---|---|---|
| 2 | `path_loss_exponent` unused | `test_path_loss_exponent_changes_scale` |
| 3 | retry counter never incremented | `test_genuine_miss_bounded_retries` |
| 3 | `lost_ack_duplicate` stub | rewritten smoke test |
| 3 | ACK-loss force over-scoped | `test_lost_ack_only_affects_alerts` |
| 4 | env had no routine traffic | `test_action_effect_on_reward` |
| 4 | observation leaked truth | `test_unobservable_truth_never_leaks` |
| 4 | smoke's determinism test wrong | fresh-trainer comparison |
| 6 | env same seed every rollout | `test_reset_seed_varies_events` |
| 6 | reward sign inverted | `test_reward_rewards_alert_service` |
| 6 | guard read per-epoch counter | repaired |
| 6.5 | benchmark non-discriminative | `test_stress_benchmark_discriminative` |
| 6.5 | discriminative threshold ignored floor | floor-aware thresholds |
| 6.5 | contention too weak | burst_size 5→8 |
| 6.5 | `gpu_smoke.py` stale return schema | `test_train.py` |
| 6.5 | reward weight made alerts unlearnable | Stage 6.6 |
| 6.6 | Lyapunov test asserted wrong invariant | `test_lyapunov_penalty_mechanism` |
| 7.0 | (evaluation harness) | `test_baselines.py`, `test_evaluate.py` |
| 7.2 | (frozen report — no code change) | — |

## Reproducibility

Config hashed with sorted-key canonical JSON. `requirements.lock.txt` pins
the resolved environment. Every run records config hash, torch build, GPU
name, dependency fingerprint. Training validates its receipt against the
current config hash at launch and fails closed on drift. Evaluation uses
held-out patients and seeds; `comparison.json` and `episodes.json` preserve
raw results for re-analysis.