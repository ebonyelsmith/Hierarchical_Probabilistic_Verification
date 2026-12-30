import numpy as np
import torch

import columns_env as ce


class MPPI:
    # port of intent_ra/mppi.py (IntentMPPI): same costs, weights, warm start and rejection; no opponent
    def __init__(self, sim, horizon=20, n_samples=512, sigma=0.4, temp_frac=0.1, w_goal=5.0, w_z=2.0, w_u=0.05,
                 w_con=1000.0, w_target=50.0, w_terminal=5.0, w_track=1.0, reject=False, device="cuda", seed=0):
        self.sim, self.P, self.act = sim, sim.P, sim.act
        self.H, self.K, self.sigma, self.temp_frac = horizon, n_samples, sigma, temp_frac
        self.w = dict(goal=w_goal, z=w_z, u=w_u, con=w_con, target=w_target, terminal=w_terminal, track=w_track)
        self.reject = reject
        self.device = device
        self.gen = torch.Generator(device=device).manual_seed(seed)

    def step_fn(self, s, u):
        nxt, r, c = ce.columns_step(s, torch.cat([u, torch.zeros_like(u)], 1), self.P, xp=torch)
        return nxt, r, self.sim.box_constraint(s, c)

    @torch.no_grad()
    def warm_start(self, S):
        # (B, 17) -> (B, H, 3): the policy's actions along its own rollout
        U = torch.empty((S.shape[0], self.H, 3), device=self.device)
        s = S.clone()
        for k in range(self.H):
            U[:, k] = self.act(s)
            s, _, _ = self.step_fn(s, U[:, k])
        return U

    @torch.no_grad()
    def rollout(self, S, U):
        # S (B, 17), U (B, M, H, 3) -> trajs (B, M, H+1, 17), rew and con (B, M, H+1) of every state on the path
        B, M = U.shape[:2]
        n = S.shape[1]
        s = S[:, None].expand(B, M, n).reshape(B * M, n)
        trajs = torch.empty((B * M, self.H + 1, n), device=self.device)
        rew = torch.empty((B * M, self.H + 1), device=self.device)
        con = torch.empty((B * M, self.H + 1), device=self.device)
        trajs[:, 0] = s
        u = U.reshape(B * M, self.H, 3)
        for k in range(self.H):
            s, rew[:, k], con[:, k] = self.step_fn(s, u[:, k])
            trajs[:, k + 1] = s
        _, rew[:, self.H], con[:, self.H] = self.step_fn(s, u[:, -1])
        return trajs.reshape(B, M, self.H + 1, n), rew.reshape(B, M, self.H + 1), con.reshape(B, M, self.H + 1)

    def cost(self, trajs, rew, con, U, goal, keep_target, safe=None, U0=None):
        w, fs = self.w, self.P["func_scale"]
        step_w = torch.ones(self.H + 1, device=self.device)
        step_w[-1] = w["terminal"]
        p = trajs[..., [0, 2]]
        track = ((p - goal[:, None, None, :]) ** 2).sum(-1)
        in_target = torch.relu(-rew / fs) ** 2
        stage = torch.where(keep_target[:, None, None], w["target"] * in_target, w["goal"] * track)
        if safe is not None:
            stage = torch.where(safe[:, None, None], torch.zeros_like(stage), stage)
        stage = stage + w["z"] * trajs[..., 4] ** 2
        viol = torch.relu(-con / fs)
        broken = torch.cummax((con < 0).float(), dim=-1).values     # after a violation, charge every later step
        stage = stage + w["con"] * (viol + 0.1 * broken)
        out = (stage * step_w).sum(-1) + w["u"] * (U ** 2).sum((-1, -2))
        if safe is not None and U0 is not None:
            out = out + torch.where(safe[:, None], w["track"] * ((U - U0[:, None]) ** 2).sum((-1, -2)), torch.zeros_like(out))
        return out

    @torch.no_grad()
    def solve(self, S, goal_xy, keep_target, safe_only=None):
        # S (B, 17), goal_xy (B, 2), keep_target (B,), safe_only (B,): no goal, stay near the policy's plan
        S = torch.as_tensor(np.asarray(S, dtype=np.float32), device=self.device)
        goal = torch.as_tensor(np.asarray(goal_xy, dtype=np.float32), device=self.device)
        keep = torch.as_tensor(np.asarray(keep_target, dtype=bool), device=self.device)
        B = S.shape[0]
        safe = None if safe_only is None else torch.as_tensor(np.asarray(safe_only, dtype=bool), device=self.device)
        U0 = self.warm_start(S)
        noise = torch.randn((B, self.K, self.H, 3), generator=self.gen, device=self.device) * self.sigma
        noise[:, 0] = 0.0                                            # sample 0 = the warm start itself
        U = torch.clamp(U0[:, None] + noise, -1.0, 1.0)
        trajs, rew, con = self.rollout(S, U)
        c = self.cost(trajs, rew, con, U, goal, keep, safe, U0)
        ok = torch.ones_like(c, dtype=torch.bool)
        if self.reject:
            bad = (con < 0).any(-1)
            ok = ~bad | bad.all(1, keepdim=True)                     # every sample violates: keep them all
        c_ok = torch.where(ok, c, torch.full_like(c, float("nan")))
        cmin = torch.nan_to_num(c_ok, nan=float("inf")).min(1, keepdim=True).values
        lam = self.temp_frac * (c_ok.nanmedian(1, keepdim=True).values - cmin) + 1e-6
        wts = torch.softmax(torch.where(ok, -(c - cmin) / lam, torch.full_like(c, -float("inf"))), dim=1)
        U_star = torch.clamp((wts[..., None, None] * U).sum(1), -1.0, 1.0)
        plan, prew, pcon = self.rollout(S, U_star[:, None])
        if self.reject:
            safe_exists = ~(con < 0).any(-1).all(1)                  # the average of safe samples can be unsafe
            swap = (pcon[:, 0] < 0).any(1) & safe_exists
            if swap.any():
                best = torch.where(ok, c, torch.full_like(c, float("inf"))).argmin(1)
                b = torch.arange(B, device=self.device)
                U_star = torch.where(swap[:, None, None], U[b, best], U_star)
                plan, prew, pcon = self.rollout(S, U_star[:, None])
        info = dict(ego_plan=plan[:, 0, :, [0, 2]].cpu().numpy(),
                    plan_violates=(pcon[:, 0] < 0).any(1).cpu().numpy(),
                    all_violate=(con < 0).any(-1).all(1).cpu().numpy(),
                    warm_plan=trajs[:, 0, :, [0, 2]].cpu().numpy(),
                    cost_plan=self.cost(plan, prew, pcon, U_star[:, None], goal, keep, safe, U0)[:, 0].cpu().numpy(),
                    cost_warm=c[:, 0].cpu().numpy())
        return U_star[:, 0].cpu().numpy(), info
