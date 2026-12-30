from functools import reduce
from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# State (17): [x, vx, y, vy, z, vz, c1x, c1y, c1r, c2x, c2y, c2r, c3x, c3y, c3r, wx, wy]
# Columns are infinitely tall cylinders (m), sorted by cy; wind (wx, wy) is an acceleration (m/s^2).
# Unused column slots are parked behind the start (cy = park_y), where they can never be reached.

PARAMS = {
    "dt": 0.1,
    "control_gain": 0.5,
    "gust_gain": 0.0,
    "n_columns": 3,
    "count_probs": (0.1, 0.3, 0.3, 0.3),         # probability of 0, 1, 2, 3 active columns per episode
    "park_y": -5.2,
    "r_min": 0.05,
    "r_max": 0.30,
    "clearance": 0.1,
    "min_gap": 0.0,       # extra gap required between keep-out rings when sampling
    "wind_max": 0.2,
    "p_ahead": 0.6,       # share of columns placed between the ego and the gate at reset
    "y_goal": -0.3,
    "y_low": -4.2,
    "gate_half": 0.3,
    "gate_width": 0.1,
    "vy_max": 1.0,
    "func_scale": 10.0,
}

EGO, N_THETA = 6, 3 * PARAMS["n_columns"] + 2
STATE_DIM = EGO + N_THETA


def columns_step(state, act, p, xp=np):
    """One step for a state (17,) or batch (N, 17); act = [control (3), gust (3)]. Works with np or torch."""
    s = lambda i: state[..., i]
    a = lambda i: act[..., i]
    dt, cg, gg = p["dt"], p["control_gain"], p["gust_gain"]
    K = p["n_columns"]
    wx, wy = s(EGO + 3 * K), s(EGO + 3 * K + 1)

    next_state = xp.stack([
        s(0) + dt * s(1),
        s(1) + dt * (cg * a(0) + wx + gg * a(3)),
        s(2) + dt * s(3),
        s(3) + dt * (cg * a(1) + wy + gg * a(4)),
        s(4) + dt * s(5),
        s(5) + dt * (cg * a(2) + gg * a(5)),
        *[s(i) for i in range(EGO, EGO + 3 * K + 2)],
    ], -1)

    gh = p["gate_half"]
    reward = p["func_scale"] * reduce(xp.minimum, [
        s(2) - p["y_goal"], s(0) + gh, gh - s(0), s(4) + gh, gh - s(4),
    ])

    gw = p["gate_width"]
    terms = [
        p["vy_max"] - s(3),
        (s(0) + gw / 2) - s(2),
        (-s(0) + gw / 2) - s(2),
        (-s(2) + gw / 2) - s(4),
        s(4) - (s(2) - gw / 2),
    ]
    for k in range(K):
        cx, cy, r = s(EGO + 3 * k), s(EGO + 3 * k + 1), s(EGO + 3 * k + 2)
        terms.append(xp.sqrt((s(0) - cx) ** 2 + (s(2) - cy) ** 2) - r - p["clearance"])
    constraint = p["func_scale"] * reduce(xp.minimum, terms)
    return next_state, reward, constraint


def track_half_width(y, p=PARAMS):
    return np.minimum(1.0, p["gate_width"] / 2 - y)


def parked_column(p=PARAMS):
    return (0.0, p["park_y"], p["r_min"])


def pad_columns(cols, p=PARAMS):
    cols = [tuple(c) for c in np.asarray(cols, float).reshape(-1, 3)]
    cols += [parked_column(p)] * (p["n_columns"] - len(cols))
    return np.array(sorted(cols, key=lambda c: c[1]))


def n_active(state, p=PARAMS):
    return (split_state(state, p)[1][..., 1] > p["park_y"] + 1e-3).sum(-1)


def sample_columns(rng, ego_y, p=PARAMS, n=None, tries=200):
    if n is None:
        n = rng.choice(len(p["count_probs"]), p=p["count_probs"])
    cols = []
    for _ in range(n):
        for _ in range(tries):
            r = rng.uniform(p["r_min"], p["r_max"])
            y_top = p["y_goal"] - r - p["clearance"]
            if rng.uniform() < p["p_ahead"] and ego_y + 0.2 < y_top:
                cy = rng.uniform(ego_y + 0.2, y_top)
            else:
                cy = rng.uniform(p["y_low"], y_top)
            h = track_half_width(cy, p)
            cx = rng.uniform(-h, h)
            if all(np.hypot(cx - c[0], cy - c[1]) >= r + c[2] + 2 * p["clearance"] + p["min_gap"] for c in cols):
                break
        cols.append((cx, cy, r))
    return pad_columns(cols, p)


def sample_wind(rng, p=PARAMS):
    return rng.uniform(-p["wind_max"], p["wind_max"], 2)


def make_state(ego, columns, wind):
    return np.concatenate([np.asarray(ego, float), np.asarray(columns, float).ravel(), np.asarray(wind, float)])


def split_state(state, p=PARAMS):
    K = p["n_columns"]
    state = np.asarray(state)
    return state[..., :EGO], state[..., EGO:EGO + 3 * K].reshape(*state.shape[:-1], K, 3), state[..., EGO + 3 * K:]


class ColumnsWindEnv(gym.Env):
    metadata = {"render_modes": [], "render_fps": 10}

    def __init__(self, params=None):
        self.params = dict(PARAMS, **(params or {}))
        p, K = self.params, self.params["n_columns"]
        ego_low = [-1, -1, p["y_low"], 0.1, -1, -1]
        ego_high = [1, 1, 0, 1.0, 1, 1]
        col_low, col_high = [-1, p["park_y"], p["r_min"]] * K, [1, 0, p["r_max"]] * K
        w = p["wind_max"]
        self.low = np.array(ego_low + col_low + [-w, -w], dtype=np.float32)
        self.high = np.array(ego_high + col_high + [w, w], dtype=np.float32)
        self.observation_space = spaces.Box(low=self.low, high=self.high, dtype=np.float32)
        self.action1_space = spaces.Box(low=-1, high=1, shape=(3,), dtype=np.float32)
        self.action2_space = spaces.Box(low=-1, high=1, shape=(3,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1, high=1, shape=(6,), dtype=np.float32)

    def step(self, act, evaluate_state=None):
        state = self.state if evaluate_state is None else evaluate_state
        next_state, reward, const = columns_step(
            np.asarray(state, dtype=np.float32), np.asarray(act, dtype=np.float32), self.params, np
        )
        pos, lo, hi = next_state[[0, 2, 4]], self.low[[0, 2, 4]], self.high[[0, 2, 4]]
        done = bool(np.any(pos < lo) or np.any(pos > hi) or np.any(np.abs(next_state[[1, 3, 5]]) > 30))
        terminal_value = self.params["func_scale"] * min(np.min(pos - lo), np.min(hi - pos), 0.0)
        if evaluate_state is None:
            self.state = next_state.astype(np.float32)
        return next_state.astype(np.float32), np.float32(reward), done, False, \
            {"constraint": np.float32(const), "terminal_value": np.float32(terminal_value)}

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        options = options or {}
        rng = self.np_random
        if "initial_state" in options and len(options["initial_state"]) == STATE_DIM:
            state = np.asarray(options["initial_state"], dtype=np.float32)
        else:
            ego = np.asarray(options["initial_state"], float) if "initial_state" in options \
                else rng.uniform(self.low[:EGO], self.high[:EGO])
            cols = pad_columns(options["columns"], self.params) if "columns" in options \
                else sample_columns(rng, ego[2], self.params, n=options.get("n_columns"))
            wind = np.asarray(options["wind"], float) if "wind" in options else sample_wind(rng, self.params)
            state = make_state(ego, cols, wind)
        self.state = state.astype(np.float32)
        return self.state.copy(), {}

    def render(self):
        return {}


ENV_ID = "ra_columns_wind-v0"
if ENV_ID not in gym.registry:
    gym.register(id=ENV_ID, entry_point=ColumnsWindEnv, max_episode_steps=200, reward_threshold=1e8)
