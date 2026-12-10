# Synthetic ward study protocol

The source/configuration fingerprint for the research kernel and all learner paths is
`5a9c0dd9f997aef5a1fd532de7961e01b60038be322b9cf51fa09c29aa75ad8b`.
The machine-readable schedule is in `configs/study_candidate.json`. The CPU and
CUDA smoke use the same training entry point. Full training requires fresh authorization.

## Design and budgets

A and B have direct paths. C and D enable both quantized panels under rotating ownership.
B and D deliver timestamped 16-byte intended-airtime payloads to each peer with a 1 ms delay.
All arms use shared actor weights within each arm and a centralized critic. Train each
arm separately with its runtime observations, masks, same grant/PSD/power caps and
paired exogenous traces. Each 400 ms episode includes all devices. Four abstract
5 MHz resource units span 20 MHz. The per-patient width takes 1, 2 or 4 contiguous
units. The policy uses lower-edge RUs for the main comparison. Full-band announcements,
controls and ACKs share the medium. Routine access can overlap an announcement.
The synthetic gateway may capture follow-up samples on request for 100 ms after
local detection; charge each capture to the battery.

Use 5 initialization seeds (5100–5104) × 4 arms × 500 updates × 8 epochs, yielding
80,000 simulated decision epochs and 40,000 minibatch optimizer steps.
Use two PPO passes with ordered chunks of four. Limit each job to one GPU hour
(20 GPU-hours total); retain a budget failure in the denominator of attempted jobs.
This cap is an allocation, not a runtime prediction. No search or early selection.
The prespecified final checkpoint is the only primary model. Evaluate all five
seeds and report missing jobs. Train/validation/test patient counts are 18/6/6
with 6/2/2 per AP. One event per AP and a common onset are deliberate stress
conditions. Training episode seed = initialization seed × 1000 + update index.
Validation uses 6100–6115; test uses previously unexecuted 990000–990199.
Record every episode including zero harvest and deadline failures.

## Estimands

Primary outcome is the fraction of true events first received by deadline.
Pool events within each trace; average matched trace outcomes within each model
seed, then weight model seeds equally. Report each arm and B−A, C−A, D−C, D−B,
D−B−C+A. Draw 10,000 bootstrap replicates (seed 81723), independently resampling
training seeds and test trace IDs with replacement. Apply identical sampled seed
and trace indices across all four arms and keep a trace's three events together.
Report percentile 95% intervals, per-seed values, counts and lost/gained paired
events. Use complete four-arm seed sets for the primary paired analysis, state
omissions explicitly and report every available individual arm. Baselines are
deterministic given trace and use trace-only paired intervals. No threshold
for comparative learning success.

Compare four-grant, eight-grant and deadline baselines within every arm. Their
enabled panels use fixed code 0. Keep the separate calibrated fixed-panel
comparison for adaptive-control interpretation. The main four-arm factorial
does not identify the increment of learning over a separately trained strongest
fixed-panel policy. Report routine integrated AoI and worst-patient mean, outages,
AP energy and gateway spend, gateway DC, interference, airtime, bandwidth and
coordination bytes. Report simulation-only charging assumptions and the original
patient-8 null. The predefined noise mixture is synthetic and lacks hospital
prevalence calibration. The development deadline baseline had identical primary
outcomes across arms; report a null if it persists.

## Commands after authorization

Run from the repository root. Train sequentially to preserve the GPU budget.

```bash
for seed in 5100 5101 5102 5103 5104; do
  for arm in A B C D; do
    timeout 1h .venv/bin/python -m wardrl.research.study --mode train --device cuda --arm "$arm" --seed "$seed"
  done
done
```

For each emitted final checkpoint, set ARM and CHECKPOINT to its arm and path.
Run both evaluation splits, then run all three hand policies per arm and split.

```bash
for split in validation test; do
  PYTHONPATH=. .venv/bin/python scripts/evaluate_study.py --split "$split" --arm "$ARM" --checkpoint "$CHECKPOINT"
done
for split in validation test; do
  for arm in A B C D; do
    for policy in four eight deadline; do
      PYTHONPATH=. .venv/bin/python scripts/evaluate_study.py --split "$split" --arm "$arm" --policy "$policy"
    done
  done
done
```
