# Static obstacle experiment (single agent)

A drone flies from a start line to a gate while avoiding up to 3 columns in a constant wind. A learned
reach-avoid policy flies it, a hierarchical verifier certifies its states (a global set computed on a grid,
plus a local disc when the drone is outside that set), and an MPPI controller takes over when a state is
not certified.

This folder is separate from the multi-agent drone-racing code in `../experiment_script/`.

## Setup

1. From the repo root: `pip install -e .` (or `conda env create -f environment.yml`).
2. Install `ffmpeg` if you want videos.
3. Run everything from this folder.

The trained policy (epoch 390) is included under `logs/columns_wind_g098/`. Scripts use the GPU when one is
available; add `--device cpu` to force the CPU.

## Problem

- **Dynamics:** 3-D double integrator, dt = 0.1 s, acceleration = 0.5·u + wind, u ∈ [−1, 1]³.
- **State (17 numbers):** `[x, vx, y, vy, z, vz, c1x, c1y, c1r, c2x, c2y, c2r, c3x, c3y, c3r, wx, wy]`.
  Only the first 6 change during a run. Columns and wind are fixed per episode and known exactly by the
  policy, the verifier and MPPI.
- **Track:** the drone starts near y = −4 and the gate is at y = 0; x runs from about −0.9 to 0.9 (m).
- **Columns:** 0–3 per episode, infinitely tall, radius 0.05–0.30 m.
- **Wind:** horizontal, each component in [−0.2, 0.2] m/s², no gusts.
- **Target:** gate zone, y ≥ −0.3 and |x|, |z| ≤ 0.3.
- **Constraints:** 0.1 m clearance from every column, vy ≤ 1, track walls. Leaving the box counts as a failure.

## Running scenarios

`run_scenario.py` runs the hierarchical controller and, for comparison, the learned policy alone, from the
start states you give it. It prints the outcome of each (reach, violation or timeout) and how many steps
the policy and the MPPI fallback each flew.

```
python run_scenario.py --list-scenes                                     # named example scenes
python run_scenario.py --scene "gap between two" --ego -0.6 0 -4 0.5 0 0  # named scene, your ego start
python run_scenario.py --column -0.4 -3.0 0.2 --column 0.4 -2.0 0.2 --wind 0 -0.15 --ego 0.3 0 -4 0.5 0 0
python run_scenario.py --random 50 --seed 0 --save runs.npz              # random starts from the training distribution
```

- `--column CX CY R`: a column centre and radius in metres; repeat it for up to 3 columns.
- `--wind WX WY`: wind in m/s² (default 0 0).
- `--ego X VX Y VY Z VZ`: the drone's start (default `0 0 -4 0.5 0 0`: centre of the start line, 0.5 m/s forward).
- `--save FILE.npz`: saves the start states, both controllers' trajectories, the controller used at each step, and the outcomes.
- `--epsilon-x` (default 0.037) and `--perturb ego|xy` change the verifier; see `verify/config.py`.

### Videos

Add `--video` to any command above to save videos to `videos/` (change with `--out-dir`):

```
python run_scenario.py --scene "staggered columns, headwind" --ego 0.3 0 -4 0.5 0 0 --video
python run_scenario.py --column 0 -2 0.3 --wind 0.2 0 --video controller
```

| Kind | Shows |
|---|---|
| `verify` | The learned policy's run, the global set and local disc at each step, and whether the drone is certified |
| `controller` | The hierarchical controller's run, colored by who flies (policy or MPPI fallback), with MPPI's goal |
| `value` | The learned policy's run with the learned value V over the track, and V vs the true value over time |

`--video` alone saves all three; name the kinds to pick (`--video verify controller`). `--fps 10` plays in
real time; use a lower value to slow it down. `--name` sets the file-name prefix.

### From Python

```python
import torch
import scenes, videos
from verify.verifier import load
from verify.controller import HierarchicalController, play, play_policy

device = "cuda" if torch.cuda.is_available() else "cpu"
policy, sim, ver = load(device)                        # epoch-390 policy, simulator, verifier

x0 = scenes.make_state(columns=[[-0.4, -3.0, 0.2], [0.4, -2.0, 0.2]], wind=[0.0, -0.15],
                       ego=[0.3, 0.0, -4.0, 0.5, 0.0, 0.0])
out = play(HierarchicalController(sim, ver, device), x0[None])   # starts are rows; stack several to run them together
print(out["outcome"], out["modes"][0])                 # outcome, and who flew at each step
base = play_policy(sim, x0[None])                      # the learned policy alone

videos.controller_video(sim, ver, device, x0)          # also verification_video(sim, ver, x0) and value_video(...)
```

## Other commands

```
python check_env.py                     # environment sanity checks
python verify/check_verify.py           # verifier sanity checks
python plot_scenes.py                   # plot of sampled scenes -> figures/sampled_scenes.png
python train.py --logdir logs/my_run    # retrain (defaults: γ 0.98, 512×4 networks)
```

`train.py` accepts any flag of `../experiment_script/run_training_ddpg_twin.py`. Training relies on the
`terminal_value` handling in `LCRL/policy/modelfree/BasePolicy_Time_Discounted_Reach_Avoid.py` (included in this repo).

## Files

| File | Purpose |
|---|---|
| `run_scenario.py` | Run your own start states, print outcomes, save videos |
| `scenes.py` | Named example scenes and `make_state` |
| `videos.py` | The three videos |
| `columns_env.py` | Environment `ra_columns_wind-v0` and its dynamics |
| `verify/` | Verifier (`verifier.py`), safety margins (`margins.py`), MPPI fallback (`mppi.py`, `controller.py`), settings (`config.py`) |
| `eval_utils.py` | Loading the policy, batched rollouts, drawing helpers |
| `train.py` | Training wrapper |

## Not covered

Time-varying or wrongly measured wind, and uncertain column positions.
