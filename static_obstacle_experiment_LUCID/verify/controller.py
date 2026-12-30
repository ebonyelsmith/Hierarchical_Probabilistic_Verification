import time

import numpy as np
import torch

import columns_env as ce

from . import config
from .mppi import MPPI


class HierarchicalController:
    # port of intent_ra/controller.py: policy when certified, else MPPI toward the disc, the global set or (safe only) the gate
    def __init__(self, sim, ver, device, seed=config.SEED, once=config.CERTIFY_ONCE, mppi_kw=config.MPPI):
        self.sim, self.ver, self.device, self.once = sim, ver, device, once
        self.mppi = MPPI(sim, device=device, seed=seed, **mppi_kw)
        self.rng = np.random.default_rng(seed)

    def step(self, X, kept):
        # X (B, 17) current states; kept (B,) certificate kept from an earlier step. Returns u (B, 3), kept, info
        X = np.asarray(X, np.float32)
        B, t0 = len(X), time.perf_counter()
        with torch.no_grad():
            u = self.sim.act(torch.as_tensor(X, device=self.device)).cpu().numpy().astype(np.float64)
        mode = np.where(kept, "policy (kept)", "").astype(object)
        idx = np.flatnonzero(~kept)
        res = self.ver.certify([X[i] for i in idx], self.rng) if len(idx) else []
        t_cert = time.perf_counter() - t0
        need, goals, kinds, results = [], [], [], [None] * B
        for i, r in zip(idx, res):
            results[i] = r
            if r["cert"]:
                mode[i] = "policy"
            else:
                g, k = self.goal(X[i], r)
                need.append(i); goals.append(g); kinds.append(k)
        plans = [None] * B
        t1 = time.perf_counter()
        if need:
            kinds = np.array(kinds)
            u_m, info = self.mppi.solve(X[need], np.stack(goals), np.zeros(len(need), bool), safe_only=kinds == "gate")
            u[need] = u_m
            for j, i in enumerate(need):
                mode[i] = {"disc": "MPPI disc", "guide": "MPPI guide", "gate": "MPPI safe"}[kinds[j]]
                plans[i] = info["ego_plan"][j]
        t_mppi = time.perf_counter() - t1
        cert_now = np.array([r is not None and r["cert"] for r in results])
        new_kept = kept | (cert_now if self.once else False)
        goal_of = [None] * B
        for j, i in enumerate(need):
            goal_of[i] = goals[j]
        return u, new_kept, dict(mode=mode, results=results, goal=goal_of, plan=plans,
                                 time=dict(certify=t_cert, mppi=t_mppi, total=time.perf_counter() - t0))

    def goal(self, x, r):
        # MPPI goal: toward the disc, else the deepest global cell ahead (or its boundary), else the gate (safe only)
        ego = np.array([x[0], x[2]])
        if r["rad"] > 0:
            d = ego - r["seed"]
            nd = np.linalg.norm(d)
            return r["seed"] + (d / nd * min(nd, 0.5 * r["rad"]) if nd > 1e-9 else 0.0), "disc"
        V, X, Y = r["V_glob"], self.ver.X, self.ver.Y
        if (V > 0).any():
            if r["in_global"]:
                near = (V > 0) & ((X - ego[0]) ** 2 + (Y - ego[1]) ** 2 <= config.GOAL_LOOK ** 2) & (Y >= ego[1] + 0.1)
                if near.any():
                    k = np.argmax(np.where(near, V, -np.inf))
                    return np.array([X.flat[k], Y.flat[k]]), "guide"
            b = self.ver.boundary_seed(x, V)
            if b is not None:
                return np.asarray(b, dtype=float), "guide"
        return config.GATE_GOAL.copy(), "gate"


def play(ctrl, X0, T=config.MAX_STEPS, verbose=False, log=False):
    # races from every row of X0 together; each ends at its first violation (c < 0) or reach (r > 0), as intent_ra/race.py.
    # log: per race and step, the certify result, MPPI goal and plan (for drawing; keep B small)
    S = np.asarray(X0, np.float64).copy()
    B = len(S)
    live, kept = np.ones(B, bool), np.zeros(B, bool)
    reach, viol = np.full(B, -1), np.full(B, -1)
    states, modes, times = [S.copy()], [], []
    logs = [[] for _ in range(B)] if log else None
    P = ctrl.sim.P
    for t in range(T):
        St = torch.as_tensor(S.astype(np.float32), device=ctrl.device)
        _, r, c = ce.columns_step(St, torch.zeros((B, 6), device=ctrl.device), P, xp=torch)
        c = ctrl.sim.box_constraint(St, c).cpu().numpy()
        r = r.cpu().numpy()
        newly_v = live & (c < 0)
        viol[newly_v] = t
        live &= ~newly_v
        newly_r = live & (r > 0)
        reach[newly_r] = t
        live &= ~newly_r
        m = np.full(B, "", dtype=object)
        if not live.any():
            modes.append(m); break
        idx = np.flatnonzero(live)
        u, kept_l, info = ctrl.step(S[idx], kept[idx])
        kept[idx] = kept_l
        m[idx] = info["mode"]
        if log:
            for j, i in enumerate(idx):
                logs[i].append(dict(t=t, mode=info["mode"][j], result=info["results"][j], goal=info["goal"][j],
                                    plan=info["plan"][j]))
        modes.append(m); times.append(info["time"])
        S[idx] = ce.columns_step(S[idx], np.hstack([u, np.zeros((len(idx), 3))]), P, np)[0]
        states.append(S.copy())
        if verbose:
            print(f"t = {t:3d}: {len(idx)} live, " + ", ".join(f"{k} {np.sum(info['mode'] == k)}" for k in np.unique(info["mode"])), flush=True)
    outcome = np.where(reach >= 0, "reach", np.where(viol >= 0, "violation", "timeout"))
    return dict(states=np.stack(states, 1), modes=np.stack(modes, 1), reach=reach, viol=viol, outcome=outcome,
                times=times, kept=kept, logs=logs)


def play_policy(sim, X0, T=config.MAX_STEPS):
    # the learned policy alone, same ending rule
    out = sim.run(np.asarray(X0, np.float32), T)
    rew, con = out["rew"], out["con"]
    first = lambda m: np.where(m.any(1), m.argmax(1), T + 1)
    tv, tr = first(con < 0), first(rew > 0)
    reach = np.where(tr < tv, tr, -1)
    viol = np.where(tv <= tr, np.where(tv <= T, tv, -1), -1)
    outcome = np.where(reach >= 0, "reach", np.where(viol >= 0, "violation", "timeout"))
    return dict(states=out["trajs"], reach=reach, viol=viol, outcome=outcome)
