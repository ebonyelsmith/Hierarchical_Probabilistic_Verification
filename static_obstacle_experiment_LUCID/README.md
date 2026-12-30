# Column + wind reach-avoid (single agent)

Single-agent experiment, separate from the multi-agent drone-racing code in `../experiment_script/`.
Uses this repo's LCRL package and `../experiment_script/run_training_ddpg_twin.py`. Training relies on one LCRL
change: `LCRL/policy/modelfree/BasePolicy_Time_Discounted_Reach_Avoid.py` uses the `info["terminal_value"]` this env
reports when the drone leaves the box (other envs are unaffected).

### Setup

From the repo root: `pip install -e .` (or `conda env create -f environment.yml`), then run scripts and notebooks from
this folder. The epoch-390 checkpoint used for evaluation and verification is included under `logs/columns_wind_g098/`;
the other epochs are not (too large), so the notebooks' across-checkpoint sections only see epoch 390 unless you retrain.
Retraining with the default `--logdir` writes into that same folder; pass another `--logdir` to keep the provided checkpoint.

## Summary

A drone flies from the start of a track to a gate at the top, avoiding up to 3 columns, in a constant wind. A learned
reach-avoid policy (epoch 390) flies it; a verifier certifies its states; when a state is not certified, an MPPI
controller takes over.

### State (17 numbers)

| Index | Name | Meaning |
|---|---|---|
| 0, 1 | x, vx | sideways position and velocity (m, m/s); positive = right |
| 2, 3 | y, vy | forward position and velocity; y runs from −4.2 (start) to 0 (top) |
| 4, 5 | z, vz | height position and velocity |
| 6–14 | c1x, c1y, c1r, …, c3x, c3y, c3r | columns 1–3: centre (x, y) and radius, sorted by y |
| 15, 16 | wx, wy | wind: a constant push (m/s²) sideways and forward |

Only the first 6 numbers change during a run. The columns and the wind are fixed for the run but are part of the state,
so the policy sees them. Columns are infinitely tall, so only (x, y) matters; unused column slots are parked behind the
start (y = −5.2), out of reach.

### Wind

- A constant horizontal push, drawn once per run: each part uniform in [−0.2, 0.2] m/s². It does not change during the
  run, does not act on height, and there are no gusts.
- The drone's own thrust is at most 0.5 m/s² per direction, so the wind can take up about 40% of it. A headwind (wy < 0)
  slows the approach to the gate; a crosswind pushes the drone toward or away from columns.
- The policy sees the wind, so one policy handles every wind.
- The verifier treats the wind as known exactly. The certificate covers only the wind in the state, not a different or
  changing wind. The wind changes which states are certified (through the simulated trajectories), but not the safety
  margin Δ_t: that compares two trajectories under the same wind, so the wind cancels and Δ_t is the same for every wind.
- MPPI predicts with the same exact wind.

### Verification and control

- Global set: a coarse grid of start positions (x, y; rest of the state fixed), each checked with a safety margin from
  how far nearby trajectories can drift apart (estimated from sampled scenarios).
- Local disc: only when the drone is outside the global set; a disc anchored on the global set's boundary, tested with
  158 sampled points and shrunk until it passes.
- Certify-once: the first certified state covers the rest of the run (deterministic dynamics, known wind and columns).
- Controller: the policy flies when certified; otherwise MPPI steers toward the disc, else the global set, else only
  avoids violations. On 300 start-line races (ε_x 0.037, 6-D deviation ball) it reached the gate in 98.0% vs 97.7% for
  the policy alone: 1 race rescued, none made worse.

Not covered: a time-varying or wrongly measured wind, or uncertain column positions. These would need a non-zero
parameter tolerance.

## Setup

- Ego: double integrator, dt = 0.1 s, acceleration = 0.5·u + wind, u ∈ [−1, 1]³. No gusts (`gust_gain` = 0).
- Parameters, fixed per episode and known: up to 3 infinitely tall columns (cx, cy, radius) and a horizontal wind (wx, wy).
- 0, 1, 2 or 3 active columns per episode with probability 0.1 / 0.3 / 0.3 / 0.3 (`count_probs`). Unused slots are parked at
  (0, −5.2) with the smallest radius, behind the start, where the ego can never get near them. Sorting by cy puts
  parked slots first. At deployment, `pad_columns(list_of_columns)` fills the empty slots the same way.
- State (17): `[x, vx, y, vy, z, vz, c1x, c1y, c1r, c2x, c2y, c2r, c3x, c3y, c3r, wx, wy]`, in physical units.
- Target: gate zone, y ≥ −0.3 and |x|, |z| ≤ 0.3.
- Constraint: 0.1 m clearance from every column surface (measured from the drone's center), vy ≤ 1, funnel walls.
- Resets:
  - ego as in race v2;
  - radius 0.05–0.30 m;
  - 60% of columns placed between the ego and the gate;
  - keep-out rings never overlap each other or the gate zone;
  - wind uniform in ±0.2 m/s² per axis;
  - columns sorted by cy (parked slots first).

## Files

| File | What it does |
|---|---|
| `columns_env.py` | Parameters, `columns_step` (numpy or torch, single or batch), the gym env `ra_columns_wind-v0` |
| `train.py` | Runs LCRL's `run_training_ddpg_twin.py` on this env; logs to `logs/` |
| `check_env.py` | Sanity checks: numpy/torch match, sampling rules, wind, reward and constraint signs |
| `plot_scenes.py` | Draws sampled resets to `figures/sampled_scenes.png` |
| `eval_utils.py` | Checkpoint loading, batched rollouts, exact value along a rollout, value slices, test sets, drawing |
| `eval_columns_wind.ipynb` | Checkpoint evaluation: summary table, trajectories, reachable sets, effect of wind / columns / speed, V vs rollout disagreements, all checkpoints, trajectory video |
| `verify/` | Hierarchical verification, ported from `intent_race_handoff/intent_ra/verification.py`: `config.py` (settings, epoch 390), `sim.py` (batched rollouts, open-loop replay), `margins.py` (`ra_value`, Δ_t per scene, margins, Lipschitz check), `verifier.py` (global set, local disc, `certify`), `check_verify.py` (sanity checks) |
| `verify/controller.py`, `verify/mppi.py` | Hierarchical controller with MPPI fallback, ported from `intent_race_handoff/intent_ra/controller.py` and `mppi.py`; `play` runs many races at once |
| `verify_columns_wind.ipynb` | Verification results: Lipschitz check, Δ_t and margins, global sets, local discs with fresh-start checks, certification along trajectories, timing, grid size and disc anchor comparisons, hierarchical controller, videos |

## Train

```
python train.py --epoch 10 --total-episodes 40
```

Defaults: γ 0.98, 512×4 networks, policy noise 0. Any flag of `run_training_ddpg_twin.py` can be passed.

## Verify

```
python verify/check_verify.py
```

Same algorithm as the intent controller, with the column and wind parameters known exactly. Leaving the state box counts
as a violation (`BOX_IN_CONSTRAINT`). The local disc is anchored to the global boundary (`LOCAL_SEED`: the nearest boundary cell ahead of the ego, or nearest in any direction); the ego is certified
in the global set or inside a passing disc; the disc is computed only when the ego is outside the global set.
`Verifier.certify_along(states, rng, once=True)` certifies a run until its first certified state and keeps that certificate
(`CERTIFY_ONCE`): with deterministic dynamics and known parameters it covers the rest of the run.
`verify/controller.py` (`HierarchicalController`, `play`, `play_policy`) and `verify/mppi.py` port the intent controller:
the policy flies when the ego is certified; otherwise MPPI (horizon 20, 512 samples, violating samples rejected,
warm-started from the policy) steers toward the disc, else the global set, else only avoids violations. Notebook Section 11
compares it with the policy alone and renders a race video; Section 12 saves a batch of videos (trajectory only). Δ_t uses open-loop replay; with these linear dynamics it is the same in every scene.
`PERTURB_DIMS` picks the deviation ball: `"ego"` (all 6 ego states, as the intent code; default) or `"xy"` (only the grid's
x and y, which keeps Δ_t = ε_x and allows a coarser grid). In the notebook, set `EPSILON_X` and `PERTURB` in Section 1;
Section 8 compares the grid sizes in `GRID_SIZES` for both balls, Section 9 the disc anchors, and Section 10 saves a
verification video to `videos/` (the learned-V trajectory video is in `eval_columns_wind.ipynb`, Section 8).
