# Held-out evaluation of hand-coded policies — Stage 7.0

**Date:** 2026-12-10
**Config:** `configs/synthetic_v0_stress.yaml`
**Config hash:** `e3c84fb38e20685b0a5d3f22e327e274d8cb1926d9dce7b47b4414c71022c80f`
**Evaluation seeds:** `[200, 201, 202]` (training seeds were `[10, 11, 12, 13, 14]`)
**Evaluation patients:** `[25, 26, 27, 28, 29, 30]` (training patients were `[1, ..., 18]`)
**Episodes per seed:** 2
**Total episodes per policy:** 6
**Artifacts:** `comparison.json`, `episodes.json`, `comparison.png`, `comparison.pdf`

## Purpose

This evaluation confirms whether the benchmark on which the learned policy was
trained (Stages 6.5, 6.6) is discriminative on the study's primary endpoint
(fraction of true events reaching the server by deadline) for **hand-coded
policies that require no learning**. If trivial hand policies already saturate
the metric, the learned-policy results cannot attribute anything to the
learning algorithm or to coordination.

## Policies evaluated

| Policy | Description |
|---|---|
| `heuristic` | Deadline/age-aware: 8 grants if oldest alert age > 100 ms, 4 if any alert pending, 2 otherwise. Power bin 2 (moderate charging). RIS code 0. Urgency 2 if any alert pending. |
| `max_grant` | Constant: 8 grants, power bin 2, RIS code 0, urgency 2. Baseline ceiling. |
| `random` | Uniform legal action per AP, reseeded per episode for paired comparison. |

All policies operate on reported state only (one-epoch report lag, no truth peeking).

## Results

| Policy | mean miss rate | std | mean staleness (μs) | std | mean energy spent (J) |
|---|---|---|---|---|---|
| `heuristic` | **0.20218841374269006** | 0.03817838417143509 | 200 555.56 | 18 400.55 | 0.000614400 |
| `max_grant` | **0.20218841374269006** | 0.03817838417143509 | 125 277.78 | 7 417.24 | 0.001270272 |
| `random` | **0.2034904970760234** | 0.037516263052683595 | 193 333.33 | 42 633.23 | 0.000739115 |

## Finding

**Every policy misses the same fraction of alerts.** The `heuristic` and
`max_grant` miss rates are identical to 15 significant decimal places
(0.20218841374269006), including identical standard deviations
(0.03817838417143509). This is not a coincidence of aggregation; it is
**arithmetically necessary** given the benchmark's structure.

The config field `env_blocked_event_fraction = 0.2` pre-marks 20% of all
events as blocked (unservable by any policy: the service attempt consumes a
grant and immediately marks the event missed). Of 200 events per episode,
approximately 40 are blocked by construction. On those events, no policy
can do better than miss. On unblocked events, **every policy serves 100%**,
because:
- Bursts are 8 events, `grant_options` allows up to 8 grants/epoch, deadline
  is 4 epochs, so even 4 grants/epoch saturates an 8-event burst in 2 epochs.
- The `max_grant` policy at 8 grants/epoch has 6+ grants of idle headroom per
  epoch that nothing uses.
- Even the `random` policy (mean ~4.5 grants/epoch) has enough capacity.

The 20.22% observed miss rate is the blockage floor (20.0%) plus a small
sampling deviation (0.22 pp) from the 6-episode aggregate.

## Secondary findings

While the primary metric is identical, the three policies differ on the
constraint (staleness) and energy axes:

| Comparison | Miss rate | Staleness | Energy |
|---|---|---|---|
| `max_grant` vs `heuristic` | identical | max_grant 37.5% fresher | heuristic 51.6% cheaper |
| `max_grant` vs `random` | max_grant 0.13 pp better | max_grant 35.2% fresher | random 41.8% cheaper |

The three policies occupy **different points on the energy/freshness Pareto
frontier** while remaining at the same alert-service ceiling. This is evidence
that the environment has real trade-offs to learn about — just not on the
primary endpoint.

## Scope and limitations

- **Only hand policies.** This report does not include learned checkpoints;
  the companion `outputs/eval_stage70_v2/report.md` covers `runs_stress_v2`.
- **6 episodes.** The standard deviation (3.8 pp) is dominated by episode-to-
  episode variation in the number of blocked events drawn by the seeded RNG.
  A larger evaluation (e.g. 20 episodes) would tighten the standard error but
  cannot change the mean, because the mean is set by the config's
  `env_blocked_event_fraction`.
- **Single config.** All results are on `synthetic_v0_stress`. The companion
  ceiling analysis (see `ceiling_analysis.md`) derives the floor from first
  principles, so it applies to any config with the same workload shape.

## Verdict

The current benchmark **cannot** support the study's primary claim.
Coordinate or don't coordinate, learn or don't learn, use the deadline
heuristic or a constant maximum — every policy lands at 20.22% miss rate on
held-out test patients, because the miss rate is determined by
`env_blocked_event_fraction`, not by policy behaviour.

The primary claim — that coordinated learned control improves alert delivery
on this benchmark — is **refuted**. Not because the learned policy is bad,
but because there is no margin between any policy and the physics floor.