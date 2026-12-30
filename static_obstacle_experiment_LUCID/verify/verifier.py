import time

import numpy as np
from scipy.ndimage import binary_erosion

import columns_env as ce

from . import config
from .margins import ra_value, sample_disc, scene_margins


class Verifier:
    def __init__(self, sim, epsilon_x=config.EPSILON_X, local_seed=config.LOCAL_SEED, perturb=config.PERTURB_DIMS):
        self.sim, P = sim, sim.P
        self.epsilon_x, self.local_seed, self.perturb = epsilon_x, local_seed, perturb
        self.xs = np.arange(-0.9, 0.9, epsilon_x)
        self.ys = np.arange(P["y_low"], 0.0, epsilon_x)
        self.X, self.Y = np.meshgrid(self.xs, self.ys)
        self.global_group = max(1, (4 * config.MAX_BATCH) // self.X.size)
        self._margins = {}

    def margins(self, x_t):
        # Δ_t and α per scene (columns and wind), computed once and cached
        key = tuple(np.round(np.asarray(x_t[ce.EGO:], float), 6))
        if key not in self._margins:
            self._margins[key] = scene_margins(self.sim, x_t, epsilon_x=self.epsilon_x, perturb=self.perturb)
        return self._margins[key]

    def grid_states(self, x_t):
        S = np.tile(np.asarray(x_t, np.float32), (self.X.size, 1))
        S[:, 0], S[:, 2] = self.X.ravel(), self.Y.ravel()
        return S

    def global_slices(self, x_list):
        # certified value on the (x, y) grid through each x_t, with the scene's margins
        V, n = [], self.X.size
        for g in range(0, len(x_list), self.global_group):
            xg = x_list[g:g + self.global_group]
            out = self.sim.run(np.concatenate([self.grid_states(x) for x in xg]), config.HORIZON)
            for k, x in enumerate(xg):
                sl, m = slice(k * n, (k + 1) * n), self.margins(x)
                V.append(ra_value(out["rew"][sl], out["con"][sl], config.GAMMA, m["alphaR"], m["alphaC"])
                         .reshape(self.X.shape))
        return np.stack(V)

    def local_round(self, jobs, rng):
        # one sample-and-shrink round for every job
        S_all, owner_all, job_of, meta = [], [], [], []
        for j, job in enumerate(jobs):
            pts = sample_disc(job["seed"], job["rad"], config.N_LOCAL, rng)
            S = np.tile(np.asarray(job["x_t"], np.float32), (config.N_LOCAL, 1))
            S[:, 0], S[:, 2] = pts[:, 0], pts[:, 1]
            meta.append(pts)
            S_all.append(S)
            owner_all.append(np.arange(config.N_LOCAL)); job_of.append(np.full(config.N_LOCAL, j))
        S_all, owner_all, job_of = np.concatenate(S_all), np.concatenate(owner_all), np.concatenate(job_of)
        out = self.sim.run(S_all, config.HORIZON)
        val = ra_value(out["rew"], out["con"], config.GAMMA)
        return [(pts, np.unique(owner_all[(job_of == j) & (val <= 0)])) for j, pts in enumerate(meta)]

    def ego_cell(self, x_t):
        h = self.epsilon_x / 2
        if not (self.xs[0] - h <= x_t[0] <= self.xs[-1] + h and self.ys[0] - h <= x_t[2] <= self.ys[-1] + h):
            return None
        return np.abs(self.ys - x_t[2]).argmin(), np.abs(self.xs - x_t[0]).argmin()

    def boundary_seed(self, x_t, V_glob):
        # boundary cell of the global set closest to the ego, ahead of it along its velocity ("boundary_nearest": in any direction)
        safe = V_glob >= 0
        edge = safe ^ binary_erosion(safe, structure=np.ones((3, 3)))
        cells = np.stack([self.X[edge], self.Y[edge]], -1)
        if len(cells) == 0:
            return None
        p, vel = np.array([x_t[0], x_t[2]]), np.array([x_t[1], x_t[3]])
        if self.local_seed == "boundary_nearest":
            return cells[np.argmin(np.linalg.norm(cells - p, axis=1))]
        dirn = vel / (np.linalg.norm(vel) + 1e-6)
        cand = cells[(cells - p) @ dirn > 0]
        cand = cand if len(cand) else cells
        cos = ((cand - p) @ dirn) / (np.linalg.norm(cand - p, axis=1) + 1e-6)
        cand = cand[cos > 0.9] if np.any(cos > 0.9) else cand
        return cand[np.argmin(np.linalg.norm(cand - p, axis=1))]

    def certify(self, states, rng):
        # states: list of x_t (17,). Returns per state the global set, the local disc and whether the ego is certified
        t0 = time.perf_counter()
        for x_t in states:
            self.margins(x_t)
        t_margins = time.perf_counter() - t0
        V_all = self.global_slices(states)
        t_global = time.perf_counter() - t0 - t_margins

        jobs = []
        for x_t, V_glob in zip(states, V_all):
            cell = self.ego_cell(x_t)
            in_global = cell is not None and V_glob[cell] > 0
            ego_xy = np.array([x_t[0], x_t[2]])
            if self.local_seed == "option_a" and in_global:
                seed = ego_xy
            elif in_global:
                seed = None                      # already certified by the global set: no local step
            else:
                seed = self.boundary_seed(x_t, V_glob)
                if seed is None and self.local_seed == "option_a":
                    seed = ego_xy                # global set empty: disc around the ego
            jobs.append(dict(x_t=x_t, seed=seed, rad=config.MAX_RADIUS if seed is not None else 0.0,
                             in_global=in_global, ego_xy=ego_xy, rounds=0, done=seed is None))

        for _ in range(config.MAX_ITERS):
            active = [j for j in jobs if not j["done"]]
            if not active:
                break
            for job, (pts, bad) in zip(active, self.local_round(active, rng)):
                job["rounds"] += 1
                if len(bad) == 0:
                    job["done"] = True
                else:
                    job["rad"] = np.linalg.norm(pts[bad] - job["seed"], axis=1).min()
        t_local = time.perf_counter() - t0 - t_margins - t_global

        results = []
        for job, x_t, V_glob in zip(jobs, states, V_all):
            rad = job["rad"] if job["done"] and job["seed"] is not None else 0.0
            in_disc = rad > 0 and np.linalg.norm(job["ego_xy"] - job["seed"]) <= rad
            cert = in_disc or (self.local_seed != "option_a" and job["in_global"])
            results.append(dict(V_glob=V_glob, margins=self.margins(x_t), in_global=job["in_global"], seed=job["seed"],
                                rad=rad, rounds=job["rounds"], in_disc=bool(in_disc), cert=bool(cert),
                                t_margins=t_margins, t_global=t_global, t_local=t_local))
        return results

    def certify_along(self, states, rng, once=config.CERTIFY_ONCE):
        # the states of one run, in order. once: certify until the first certified state, then keep that certificate
        # (deterministic dynamics and known parameters: it covers the rest of the run); kept steps are not recomputed
        out, since = [], None
        for k, x_t in enumerate(states):
            if since is not None:
                out.append(dict(V_glob=None, margins=None, in_global=False, in_disc=False, seed=None, rad=0.0, rounds=0,
                                cert=True, kept_from=since, t_margins=0.0, t_global=0.0, t_local=0.0))
                continue
            r = self.certify([x_t], rng)[0]
            r["kept_from"] = None
            out.append(r)
            if once and r["cert"]:
                since = k
        return out


def load(device, epoch=config.EPOCH, **kw):
    import eval_utils as eu
    from .sim import Sim, ego_actor
    run = eu.find_runs()[0]
    policy = eu.load_policy(eu.find_checkpoints(run)[epoch], device, eu.net_of(run), eu.gamma_of(run))
    sim = Sim(ego_actor(policy), device)
    return policy, sim, Verifier(sim, **kw)
