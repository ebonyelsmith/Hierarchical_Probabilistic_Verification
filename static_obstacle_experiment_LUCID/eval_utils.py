import glob
import os
import re

import gymnasium as gym
import numpy as np
import torch
from matplotlib.patches import Circle, Polygon

from LCRL.exploration import GaussianNoise
from LCRL.utils.net.common import Net
from LCRL.utils.net.continuous import Actor, Critic
from LCRL.policy.modelfree.ddpg_reach_avoid_game_twin import reach_avoid_game_TwinDDPGPolicy

import columns_env as ce

HERE = os.path.dirname(os.path.abspath(__file__))
P = ce.PARAMS
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
COL, GATE, EGO = "#f47230", "#257de0", "#6a4ce2"
OUTCOME_COLORS = {"reach": "#257de0", "violation": "#ec4647", "exit": "#f2a600", "timeout": "#9c9c9c"}


def find_runs(logdir=os.path.join(HERE, "logs")):
    return sorted({os.path.dirname(os.path.dirname(p)) for p in glob.glob(os.path.join(logdir, "**", "epoch_id_*", "policy.pth"),
                                                          recursive=True)})


def find_checkpoints(run_dir):
    out = {}
    for p in glob.glob(os.path.join(run_dir, "epoch_id_*", "policy.pth")):
        out[int(re.search(r"epoch_id_(\d+)", p).group(1))] = p
    return dict(sorted(out.items()))


def gamma_of(run_dir, default=0.98):
    m = re.search(r"gamma_([0-9.]+)", run_dir)
    return float(m.group(1).rstrip(".")) if m else default


def net_of(run_dir, default=(512, 4)):
    m = re.search(r"c_net_(\d+)_(\d+)", run_dir)
    return [int(m.group(1))] * int(m.group(2)) if m else [default[0]] * default[1]


def load_policy(path, device, net=(512,) * 4, gamma=0.98):
    env = gym.make(ce.ENV_ID)
    sshape, ashape = env.observation_space.shape, env.action_space.shape
    critic = lambda: Critic(Net(sshape, ashape, hidden_sizes=list(net), activation=torch.nn.ReLU, concat=True,
                                device=device), device=device).to(device)
    actor = lambda: Actor(Net(sshape, hidden_sizes=list(net), activation=torch.nn.ReLU, device=device),
                          env.unwrapped.action1_space.shape, max_action=1.0, device=device).to(device)
    c1, c2, a1, a2 = critic(), critic(), actor(), actor()
    opt = lambda m: torch.optim.Adam(m.parameters(), lr=1e-3)
    policy = reach_avoid_game_TwinDDPGPolicy(
        c1, opt(c1), c2, opt(c2), policy_noise=0.0, noise_clip=0.5, update_actor_freq=2, tau=0.005, gamma=gamma,
        exploration_noise=GaussianNoise(sigma=0.1), reward_normalization=False, estimation_step=1,
        action_space=env.action_space, actor1=a1, actor1_optim=opt(a1), actor2=a2, actor2_optim=opt(a2),
        actor_gradient_steps=1)
    policy.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    policy.eval()
    return policy


class Evaluator:
    def __init__(self, policy, device, gamma=0.98, max_batch=50000):
        self.policy, self.device, self.gamma, self.max_batch = policy, device, gamma, max_batch
        env = gym.make(ce.ENV_ID).unwrapped
        self.pos_low, self.pos_high = env.low[[0, 2, 4]], env.high[[0, 2, 4]]

    def _t(self, S):
        return torch.as_tensor(np.asarray(S, dtype=np.float32), device=self.device)

    @torch.no_grad()
    def act(self, S):
        return self.policy.actor1_old(self._t(S))[0].cpu().numpy()

    @torch.no_grad()
    def value(self, S):
        S = np.asarray(S, dtype=np.float32)
        out = [self.policy.value(self._t(S[i:i + self.max_batch])).squeeze(-1).cpu().numpy()
               for i in range(0, len(S), self.max_batch)]
        return np.concatenate(out) if out else np.zeros(0)

    @torch.no_grad()
    def rollout(self, S0, horizon=120, keep_states=False, controller=None):
        """Closed loop from each row of S0. Returns rewards and constraints of s_0..s_H, the step after which
        the ego left the box (or H), the terminal value at the exit, the outcome and the exact discounted value."""
        S0 = np.asarray(S0, dtype=np.float32)
        parts = [self._rollout(S0[i:i + self.max_batch], horizon, keep_states, controller)
                 for i in range(0, len(S0), self.max_batch)]
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    def _rollout(self, S0, H, keep_states, controller):
        s = self._t(S0)
        n = len(s)
        lo, hi = self._t(self.pos_low), self._t(self.pos_high)
        rew, con = torch.empty((n, H + 1), device=self.device), torch.empty((n, H + 1), device=self.device)
        acts = torch.zeros((n, H, 3), device=self.device)
        last = torch.full((n,), H, dtype=torch.long, device=self.device)
        tv = torch.zeros(n, device=self.device)
        alive = torch.ones(n, dtype=torch.bool, device=self.device)
        states = [s] if keep_states else None
        zeros = torch.zeros((n, 3), device=self.device)
        for t in range(H):
            a = self.policy.actor1_old(s)[0] if controller is None else self._t(controller(s.cpu().numpy(), t))
            acts[:, t] = a
            nxt, rew[:, t], con[:, t] = ce.columns_step(s, torch.cat([a, zeros], 1), P, xp=torch)
            pos = nxt[:, [0, 2, 4]]
            out = ((pos < lo) | (pos > hi)).any(1) & alive
            margin = torch.minimum((pos - lo).min(1).values, (hi - pos).min(1).values)
            tv = torch.where(out, P["func_scale"] * torch.clamp(margin, max=0.0), tv)
            last = torch.where(out, torch.full_like(last, t), last)
            alive &= ~out
            s = torch.where(alive[:, None], nxt, s)
            if keep_states:
                states.append(nxt)
        _, rew[:, H], con[:, H] = ce.columns_step(s, torch.zeros((n, 6), device=self.device), P, xp=torch)
        out = dict(rew=rew.cpu().numpy(), con=con.cpu().numpy(), last=last.cpu().numpy(), tv=tv.cpu().numpy(),
                   exited=(last < H).cpu().numpy())
        if keep_states:
            out["states"] = torch.stack(states, 1).cpu().numpy()
            out["acts"] = acts.cpu().numpy()
        out.update(outcomes(out, H), exact_value=exact_value(out, H, self.gamma))
        return out


def outcomes(r, H):
    rew, con, last = r["rew"], r["con"], r["last"]
    k = np.arange(H + 1)
    valid = k[None] <= np.where(r["exited"], last, H)[:, None]
    cmin = np.minimum.accumulate(np.where(valid, con, np.inf), 1)
    reach_ok = valid & (rew > 0) & (cmin > 0)
    viol = valid & (con <= 0)
    t_reach = np.where(reach_ok.any(1), reach_ok.argmax(1), H + 1)
    t_viol = np.where(viol.any(1), viol.argmax(1), H + 1)
    kind = np.where(t_reach <= H, "reach", np.where(t_viol <= H, "violation", np.where(r["exited"], "exit", "timeout")))
    return dict(success=t_reach <= H, outcome=kind, t_reach=t_reach, t_viol=t_viol)


def exact_value(r, H, gamma, all_steps=False):
    """Reach-avoid value along the rollout: V_k = min(c_k, max(r_k, γ V_{k+1})); at an exit V_{k+1} is the env's
    terminal value; at the horizon V_H = min(c_H, r_H). With all_steps, V_k for every k (nan after an exit)."""
    rew, con, last, ex = r["rew"], r["con"], r["last"], r["exited"]
    V = np.where(ex, np.nan, np.minimum(con[:, H], rew[:, H]))
    Vs = [V]
    for k in range(H - 1, -1, -1):
        nxt = np.where(ex & (last == k), r["tv"], V)
        Vk = np.minimum(con[:, k], np.maximum(rew[:, k], gamma * nxt))
        V = np.where(ex & (last < k), np.nan, Vk)
        Vs.append(V)
    return np.stack(Vs[::-1], 1) if all_steps else V


def grid_states(scene, xs, ys, vx=0.0, vy=0.5, z=0.0, vz=0.0):
    X, Y = np.meshgrid(xs, ys)
    S = np.tile(np.asarray(scene, np.float32), (X.size, 1))
    S[:, 0], S[:, 2] = X.ravel(), Y.ravel()
    S[:, 1], S[:, 3], S[:, 4], S[:, 5] = vx, vy, z, vz
    return S, X, Y


GRID_XS = np.arange(-1.0, 1.0 + 1e-9, 0.02)
GRID_YS = np.arange(P["y_low"], 0.0 + 1e-9, 0.02)


def value_slice(ev, scene_state, H=120, xs=GRID_XS, ys=GRID_YS, **vel):
    """Learned V and closed-loop success over the ego's (x, y), everything else fixed."""
    S, X, Y = grid_states(scene_state, xs, ys, **vel)
    r = ev.rollout(S, H)
    return dict(X=X, Y=Y, V=ev.value(S).reshape(X.shape), success=r["success"].reshape(X.shape),
                exact=r["exact_value"].reshape(X.shape), inside=inside_track(X, Y))


def inside_track(X, Y):
    return (np.abs(X) <= ce.track_half_width(Y)) & (Y >= P["y_low"]) & (Y <= 0)


def slice_agreement(sl):
    m = sl["inside"]
    pos, ok = sl["V"][m] > 0, sl["success"][m]
    return dict(learned_area=pos.mean(), rollout_area=ok.mean(),
                precision=ok[pos].mean() if pos.any() else np.nan, recall=pos[ok].mean() if ok.any() else np.nan)


def start_line_states(n, seed=0, p=P):
    """Ego near the start of the track with a moderate forward speed, scenes from the training distribution.
    Starts already inside a keep-out ring or outside the track are redrawn."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        y = rng.uniform(p["y_low"], p["y_low"] + 0.6)
        ego = [rng.uniform(-0.8, 0.8), rng.uniform(-0.2, 0.2), y, rng.uniform(0.2, 0.8),
               rng.uniform(-0.2, 0.2), rng.uniform(-0.1, 0.1)]
        s = ce.make_state(ego, ce.sample_columns(rng, y, p), ce.sample_wind(rng, p))
        if ce.columns_step(s, np.zeros(6), p)[2] > 0:
            out.append(s)
    return np.array(out, np.float32)


def random_box_states(n, seed=0):
    env = gym.make(ce.ENV_ID)
    return np.stack([env.reset(seed=seed * 1000003 + i)[0] for i in range(n)]).astype(np.float32)


def summarize(ev, S, H=120, label=""):
    r, V, n = ev.rollout(S, H), ev.value(S), ce.n_active(S)
    rows = []
    for name, m in [("all", np.ones(len(S), bool))] + [(f"{k} columns", n == k) for k in range(4)]:
        if not m.any():
            continue
        ok, pos = r["success"][m], V[m] > 0
        rows.append({"test set": label, "scenes": name, "starts": int(m.sum()),
                     "success %": 100 * ok.mean(),
                     **{f"{k} %": 100 * (r["outcome"][m] == k).mean() for k in ("violation", "exit", "timeout")},
                     "V>0 %": 100 * pos.mean(),
                     "success | V>0 %": 100 * ok[pos].mean() if pos.any() else np.nan,
                     "V>0 | success %": 100 * pos[ok].mean() if ok.any() else np.nan,
                     "median V - exact": float(np.median(V[m] - r["exact_value"][m]))})
    return rows, r, V


def scene(columns, wind, ego=(0.0, 0.0, -4.0, 0.5, 0.0, 0.0)):
    return ce.make_state(ego, ce.pad_columns(columns), wind).astype(np.float32)


def track_polygon():
    y = np.linspace(P["y_low"], P["gate_width"] / 2, 400)
    h = ce.track_half_width(y)
    return np.r_[np.c_[h, y], np.c_[-h[::-1], y[::-1]]]


def draw_track(ax, fill=True):
    ax.add_patch(Polygon(track_polygon(), closed=True, fc="#f3f3f3" if fill else "none", ec=INK2, lw=1.2, zorder=0.5))
    g, yg = P["gate_half"], P["y_goal"]
    ax.add_patch(Polygon([(-g, yg), (g, yg), (g, -0.25), (0.05, 0), (-0.05, 0), (-g, -0.25)],
                         closed=True, fc=GATE, alpha=0.25, ec=GATE, lw=1.2, zorder=0.6))


def draw_columns(ax, state, rings=True):
    for cx, cy, r in ce.split_state(state)[1]:
        if cy <= P["park_y"] + 1e-3:
            continue
        if rings:
            ax.add_patch(Circle((cx, cy), r + P["clearance"], fill=False, ec=COL, lw=1, ls="--", zorder=3))
        ax.add_patch(Circle((cx, cy), r, fc=COL, ec="white", lw=0.8, zorder=3))


def draw_wind(ax, state, at=(0.7, -3.9), scale=2.0):
    wx, wy = ce.split_state(state)[2]
    ax.annotate("", (at[0] + scale * wx, at[1] + scale * wy), at,
                arrowprops=dict(arrowstyle="->", color=INK, lw=1.3), zorder=4)


def style(ax, full=True):
    if full:
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(P["y_low"] - 0.15, 0.15)
    ax.set_aspect("equal")
    ax.tick_params(colors=INK2, labelsize=7)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def scene_title(state):
    wx, wy = ce.split_state(state)[2]
    return f"{int(ce.n_active(state))} col, wind ({wx:+.2f}, {wy:+.2f})"
