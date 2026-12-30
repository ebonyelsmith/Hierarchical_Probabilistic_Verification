import gymnasium as gym
import numpy as np

import columns_env as ce

from . import config

P = ce.PARAMS
L_R = P["func_scale"] * 1.0             # every reward term depends on one coordinate
L_C = P["func_scale"] * np.sqrt(2.0)    # funnel walls (x and y, or y and z); every other term has norm 1
_env = gym.make(ce.ENV_ID).unwrapped
EGO_LOW, EGO_HIGH = _env.low[:ce.EGO], _env.high[:ce.EGO]


def ra_value(rew, con, gamma, alphaR=None, alphaC=None):
    # > 0: the rollout reaches the target before violating (with margins α: certified)
    H = rew.shape[1]
    g = gamma ** np.arange(H)
    aR = np.zeros(H) if alphaR is None else np.asarray(alphaR)[:H]
    aC = np.zeros(H) if alphaC is None else np.asarray(alphaC)[:H]
    cmin = np.minimum.accumulate(g * con - aC, axis=1)
    return np.max(np.minimum(g * rew - aR, cmin), axis=1)


def compute_min_scenarios(eps, delta):
    return int((2 / eps) * (np.log(1 / delta) + 1))


def sample_ball(n, dim, radius, rng):
    x = rng.normal(size=(n, dim))
    return x / np.linalg.norm(x, axis=1, keepdims=True) * radius * rng.random((n, 1)) ** (1.0 / dim)


def sample_disc(center, radius, n, rng):
    ang, r = rng.uniform(0, 2 * np.pi, n), radius * np.sqrt(rng.random(n))
    return np.column_stack([center[0] + r * np.cos(ang), center[1] + r * np.sin(ang)])


def deviation_bound(sim, scene_state, n_scen, rng, horizon=config.HORIZON, epsilon_x=config.EPSILON_X,
                    perturb=config.PERTURB_DIMS):
    # Δ_t (H+1,) for one scene, plus the per-scenario deviations (n_scen, H+1). Open loop: the deviated
    # copy replays the nominal ego actions.
    params = np.asarray(scene_state, np.float32)[ce.EGO:]
    X0 = rng.uniform(EGO_LOW, EGO_HIGH, (n_scen, ce.EGO))
    X0_dev = X0.copy()
    if perturb == "ego":
        X0_dev += sample_ball(n_scen, ce.EGO, epsilon_x, rng)
    else:
        X0_dev[:, [0, 2]] += sample_ball(n_scen, 2, epsilon_x, rng)
    S_nom = np.hstack([X0, np.tile(params, (n_scen, 1))]).astype(np.float32)
    S_dev = np.hstack([X0_dev, np.tile(params, (n_scen, 1))]).astype(np.float32)
    nom = sim.run(S_nom, horizon)
    dev = sim.run(S_dev, horizon, ego_actions=nom["acts"])
    idx = config.USED_DIMS
    diffs = np.linalg.norm(dev["trajs"][:, :, idx] - nom["trajs"][:, :, idx], axis=2)
    return diffs.max(0), diffs


def margins(radius, horizon=config.HORIZON, gamma=config.GAMMA):
    betas = radius[:horizon] * gamma ** np.arange(horizon)
    return L_R * betas, L_C * betas


def scene_margins(sim, scene_state, seed=config.SEED, n_scen=config.N_SCEN, epsilon_x=config.EPSILON_X,
                  perturb=config.PERTURB_DIMS):
    radius, diffs = deviation_bound(sim, scene_state, n_scen, np.random.default_rng(seed), epsilon_x=epsilon_x,
                                    perturb=perturb)
    aR, aC = margins(radius)
    return dict(radius=radius, diffs=diffs, alphaR=aR, alphaC=aC)


def lipschitz_check(sim, n=200000, seed=0):
    # largest observed |r(A) - r(B)| / |A - B| and the same for c, over random states and scenes
    import torch
    rng = np.random.default_rng(seed)
    env = _env
    A = np.stack([env.reset(seed=int(s))[0] for s in rng.integers(0, 2**31, 2000)])
    A = A[rng.integers(0, len(A), n)].copy()
    A[:, :ce.EGO] = rng.uniform(EGO_LOW, EGO_HIGH, (n, ce.EGO))
    B = A.copy()
    B[:, :ce.EGO] += rng.normal(scale=1e-3, size=(n, ce.EGO))
    z = np.zeros((n, 6), np.float32)
    out = []
    for S in (A, B):
        St = torch.as_tensor(S.astype(np.float32), device=sim.device)
        _, r, c = ce.columns_step(St, torch.as_tensor(z, device=sim.device), P, xp=torch)
        out.append((r.cpu().numpy().astype(np.float64), sim.box_constraint(St, c).cpu().numpy().astype(np.float64)))
    (rA, cA), (rB, cB) = out
    dx = np.linalg.norm((A - B)[:, config.USED_DIMS], axis=1)
    return np.max(np.abs(rA - rB) / dx), np.max(np.abs(cA - cB) / dx)
