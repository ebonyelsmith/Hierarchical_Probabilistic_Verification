import gymnasium as gym
import numpy as np
import torch

import columns_env as ce

P = ce.PARAMS
env = gym.make(ce.ENV_ID)
rng = np.random.default_rng(0)

S = np.stack([env.reset(seed=i)[0] for i in range(2000)])
A = rng.uniform(-1, 1, (len(S), 6)).astype(np.float32)
assert S.shape == (2000, ce.STATE_DIM)

n_np, r_np, c_np = ce.columns_step(S, A, P, np)
n_t, r_t, c_t = ce.columns_step(torch.tensor(S), torch.tensor(A), P, torch)
assert np.allclose(n_np, n_t.numpy(), atol=1e-6) and np.allclose(r_np, r_t.numpy(), atol=1e-5) \
    and np.allclose(c_np, c_t.numpy(), atol=1e-5)
print("numpy and torch steps match")

ego, cols, wind = ce.split_state(S)
n = ce.n_active(S)
active = cols[:, :, 1] > P["park_y"] + 1e-3
print("active columns at reset (0/1/2/3):", np.bincount(n, minlength=4) / len(n))
assert np.all(np.diff(cols[:, :, 1], axis=1) >= 0), "columns not sorted by y"
assert np.all(active == (np.arange(3) >= 3 - n[:, None])), "parked slots must come first"
assert np.all((cols[:, :, 1] + cols[:, :, 2] + P["clearance"] <= P["y_goal"] + 1e-6)[active]), "keep-out overlaps the gate"
assert np.all((np.abs(cols[:, :, 0]) <= ce.track_half_width(cols[:, :, 1]) + 1e-6)[active]), "column center off the track"
assert np.all(np.abs(wind) <= P["wind_max"])
overlap = 0
for i in range(3):
    for j in range(i + 1, 3):
        d = np.hypot(*(cols[:, i, :2] - cols[:, j, :2]).T)
        both = active[:, i] & active[:, j]
        overlap += np.sum(both & (d < cols[:, i, 2] + cols[:, j, 2] + 2 * P["clearance"] - 1e-6))
print(f"keep-out ring overlaps after sampling: {overlap} of {len(S)} scenes")

box = rng.uniform(env.unwrapped.low[[0, 2]], env.unwrapped.high[[0, 2]], (100000, 2))
gap = np.hypot(box[:, 0], box[:, 1] - P["park_y"]) - P["r_min"] - P["clearance"]
assert gap.min() > 0
print(f"parked column: closest keep-out gap from anywhere in the box {gap.min():.2f} m")

one = ce.make_state([0.1, 0, -2.0, 0.5, 0, 0], ce.pad_columns([[0.0, -2.0, 0.1]]), [0, 0])
ref = ce.columns_step(ce.make_state([0.1, 0, -2.0, 0.5, 0, 0], [[0.0, -2.0, 0.1]] * 3, [0, 0]), np.zeros(6), P)[2]
assert np.isclose(ce.columns_step(one, np.zeros(6), P)[2], ref)
print("one column + two parked gives the same constraint as the column alone")

Sb = np.stack([env.reset(seed=10000 + i)[0] for i in range(4000)]).astype(np.float32)
nb, alive, steps = ce.n_active(Sb), np.ones(len(Sb), bool), np.zeros(4)
lo, hi = env.unwrapped.low[[0, 2, 4]], env.unwrapped.high[[0, 2, 4]]
for t in range(200):
    steps += np.bincount(nb[alive], minlength=4)
    a = rng.uniform(-1, 1, (len(Sb), 6)).astype(np.float32)
    Sb = ce.columns_step(Sb, a, P)[0]
    alive &= np.all((Sb[:, [0, 2, 4]] >= lo) & (Sb[:, [0, 2, 4]] <= hi), 1)
print("share of random-action transitions by active columns (0/1/2/3):", np.round(steps / steps.sum(), 3))

ahead = (cols[:, :, 1] > ego[:, None, 2])[active].mean()
print(f"active columns ahead of the ego: {100 * ahead:.0f}%   ego starts in violation: {100 * (c_np < 0).mean():.0f}%")

s = ce.make_state([0, 0, -1, 0.5, 0, 0], [[0.5, -3, 0.1]] * 3, [0.2, -0.1])
nxt, _, _ = ce.columns_step(s, np.zeros(6), P)
assert np.allclose(nxt[[1, 3, 5]], [0.02, 0.49, 0.0]), nxt[[1, 3, 5]]
print("zero action: velocity changes by dt * wind")

in_gate = ce.make_state([0, 0, -0.1, 0.5, 0, 0], ce.pad_columns([]), [0, 0])
out_gate = ce.make_state([0.5, 0, -0.1, 0.5, 0, 0], [[0.5, -3, 0.1]] * 3, [0, 0])
assert ce.columns_step(in_gate, np.zeros(6), P)[1] > 0 > ce.columns_step(out_gate, np.zeros(6), P)[1]

col = [[0.0, -2.0, 0.1], [0.8, -3.5, 0.05], [-0.8, -3.5, 0.05]]
for dx, sign in [(0.15, -1), (0.25, 1)]:
    c = ce.columns_step(ce.make_state([dx, 0, -2.0, 0.5, 0, 0], col, [0, 0]), np.zeros(6), P)[2]
    assert np.sign(c) == sign, (dx, c)
print("reward and column constraint signs OK")

env.reset(seed=1)
steps, done = 0, False
while not done and steps < 300:
    _, _, done, trunc, info = env.step(np.zeros(6, np.float32))
    done, steps = done or trunc, steps + 1
print(f"zero-action episode: {steps} steps, terminal_value {info['terminal_value']:.3f}")
