"""
Example: script your own runs. Copy this file and edit it.

Builds start states, runs the hierarchical controller (learned policy + verifier + MPPI fallback) and the learned
policy alone, prints the outcomes, and saves a video. Run from this folder:  python example.py
"""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

import scenes
import videos
from verify.controller import HierarchicalController, play, play_policy
from verify.verifier import load

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load the trained policy (epoch 390), the simulator and the verifier.
# load(device, epsilon_x=0.05, perturb="xy") changes the verifier's grid spacing and deviation ball.
policy, sim, ver = load(device)

# --- Start states ---
# A start state has 17 numbers: ego [x, vx, y, vy, z, vz], up to 3 columns [cx, cy, radius] (metres)
# and the wind [wx, wy] (m/s^2). The drone starts near y = -4; the gate is at y = 0.
x_custom = scenes.make_state(columns=[[-0.4, -3.0, 0.2], [0.4, -2.0, 0.2]],
                             wind=[0.0, -0.15],
                             ego=[0.3, 0.0, -4.0, 0.5, 0.0, 0.0])
x_named = scenes.get("gap between two", ego=[-0.6, 0.0, -4.0, 0.5, 0.0, 0.0])   # see scenes.SCENE_SPECS

# Sweep the start position across the start line in the same scene.
x_sweep = [scenes.make_state([[0.0, -2.0, 0.3]], [0.1, 0.0], ego=[x, 0.0, -4.0, 0.5, 0.0, 0.0])
           for x in np.linspace(-0.6, 0.6, 5)]

X0 = np.stack([x_custom, x_named] + x_sweep)       # one start per row; all rows run together

# --- Run ---
out = play(HierarchicalController(sim, ver, device), X0)   # hierarchical controller
base = play_policy(sim, X0)                                # learned policy alone

# out["outcome"][i]: "reach", "violation" or "timeout"
# out["reach"][i] / out["viol"][i]: step it reached the gate / violated a constraint (-1 if never)
# out["states"][i]: trajectory, steps x 17 (the state stays frozen after the run ends)
# out["modes"][i]: who flew at each step ("policy ...", "MPPI ..."; "" after the run ends)
for i, x0 in enumerate(X0):
    modes = out["modes"][i].astype(str)
    n_mppi = np.char.startswith(modes, "MPPI").sum()
    print(f"start {i}: ego ({x0[0]:+.2f}, {x0[2]:+.2f}) -> controller {out['outcome'][i]} "
          f"(MPPI flew {n_mppi} steps), policy alone {base['outcome'][i]}")

# --- Videos (saved to videos/, need ffmpeg) ---
videos.controller_video(sim, ver, device, x_custom, title="my scene", name="controller_my_scene")
# videos.verification_video(sim, ver, x_custom, title="my scene", name="verify_my_scene")
# import eval_utils as eu
# videos.value_video(eu.Evaluator(policy, device, 0.98), x_custom, name="value_my_scene")
