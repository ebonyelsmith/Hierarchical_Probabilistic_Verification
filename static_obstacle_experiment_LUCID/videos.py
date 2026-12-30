"""
Videos of a single run from a start state x0 (17 numbers, see scenes.make_state). Saved as mp4 (needs ffmpeg).

- verification_video: the learned policy's run, with the global set, the local disc and whether each step is certified
- controller_video:   the hierarchical controller's run (policy when certified, MPPI fallback otherwise)
- value_video:        the learned policy's run with the learned value V over the track and V vs the exact value over time
"""
import os

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as manimation
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch

import columns_env as ce
import eval_utils as eu
from verify import config
from verify.controller import HierarchicalController, play

P = ce.PARAMS
VIDEO_DIR = os.path.join(eu.HERE, "videos")
FPS = 10                                # 10 = real time (dt = 0.1 s)

NOT_CERT = "#ec4647"
FALLBACK = "#0072B2"                    # MPPI fallback path
GLOBAL_COLOR, GLOBAL_ALPHA = "#F3A2AF", 0.6
LOCAL_COLOR = "#88CCEE"
TARGET_COLOR = "#2E8B57"
TARGET_FILL = "#CBE2D5"                 # opaque, so the global set does not tint the target
VIDEO_SET_CMAP = ListedColormap([(0, 0, 0, 0), GLOBAL_COLOR])
CAT = ["#257de0", "#f47230"]
_G = P["gate_half"]
TARGET_XY = [(-_G, P["y_goal"]), (_G, P["y_goal"]), (_G, -0.25), (0.05, 0), (-0.05, 0), (-_G, -0.25)]


# ---------- drawing helpers ----------

def draw_video_track(ax):
    ax.add_patch(plt.Polygon(eu.track_polygon(), closed=True, fc="#f3f3f3", ec=eu.INK2, lw=1.2, zorder=0.5))


def draw_target(ax):
    ax.add_patch(plt.Polygon(TARGET_XY, closed=True, fc=TARGET_FILL, ec=TARGET_COLOR, lw=1.2, zorder=2))


def draw_disc(ax, seed, rad):
    ax.add_patch(Circle(seed, rad, fc=LOCAL_COLOR, ec="none", zorder=0.9))


def heading(s0):
    """Direction of the velocity, degrees from straight ahead (+y); positive = to the right."""
    return float(np.degrees(np.arctan2(s0[1], s0[3])))


def draw_start(ax, s0, scale=0.5):
    """Hollow marker at the start; arrow = initial velocity."""
    ax.plot(s0[0], s0[2], "o", mfc="white", mec=eu.INK, mew=1.5, ms=7, zorder=5.5)
    ax.annotate("", (s0[0] + scale * s0[1], s0[2] + scale * s0[3]), (s0[0], s0[2]),
                arrowprops=dict(arrowstyle="-|>", color=eu.INK, lw=1.5, mutation_scale=10), zorder=7)


def start_label(s0):
    return f"start ({s0[0]:.2f}, {s0[2]:.2f}), v0 ({s0[1]:.2f}, {s0[3]:.2f}), heading {heading(s0):+.0f}°"


def scene_legend():
    return [Line2D([], [], marker="o", ls="", mfc=eu.COL, mec=eu.COL, ms=8, label="obstacle (column)"),
            Line2D([], [], color=eu.COL, ls="--", lw=1, label="safety ring (keep out)"),
            Patch(fc=TARGET_FILL, ec=TARGET_COLOR, lw=1.2, label="target set (gate)"),
            Patch(fc=GLOBAL_COLOR, alpha=GLOBAL_ALPHA, label="global set (certified)"),
            Patch(fc=LOCAL_COLOR, label="local set (disc)"),
            Line2D([], [], marker="o", ls="", mfc="white", mec=eu.INK, mew=1.5, ms=7, label="start (arrow: initial velocity)"),
            Line2D([], [], marker=r"$\rightarrow$", ls="", color=eu.INK, ms=10, label="wind (arrow, lower right)")]


def _grid_extent(ver):
    h = ver.epsilon_x / 2
    return [ver.xs[0] - h, ver.xs[-1] + h, ver.ys[0] - h, ver.ys[-1] + h]


def _suffix(ver, once, epoch):
    return f"_eps{ver.epsilon_x:g}_{ver.perturb}_{ver.local_seed}{'_once' if once else ''}_epoch{epoch}.mp4"


def _save(fig, frame, n, path, fps):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    anim = manimation.FuncAnimation(fig, frame, frames=n)
    anim.save(path, writer=manimation.FFMpegWriter(fps=fps))
    plt.close(fig)


# ---------- videos ----------

def verification_video(sim, ver, x0, title=None, name="verify", fps=FPS, horizon=config.HORIZON,
                       once=config.CERTIFY_ONCE, epoch=config.EPOCH, video_dir=VIDEO_DIR):
    """The learned policy's run from x0, certified along the way. Returns the video path."""
    x0 = np.asarray(x0, np.float32)
    title = title or eu.scene_title(x0)
    o = sim.run(x0[None], horizon)
    rc, vc = np.flatnonzero(o["rew"][0] > 0), np.flatnonzero(o["con"][0] <= 0)
    end = min(int(rc[0]) if len(rc) else horizon, int(vc[0]) if len(vc) else horizon)
    traj = o["trajs"][0, :end + 1]
    res = ver.certify_along(list(traj), np.random.default_rng(config.SEED), once=once)
    ext = _grid_extent(ver)

    fig = plt.figure(figsize=(4.6, 7.6))
    ax = fig.add_axes([0.13, 0.2, 0.84, 0.66])
    fig.legend(handles=scene_legend() + [
        Line2D([], [], marker="o", ls="", color=eu.EGO, mec="white", ms=7, label="ego, certified"),
        Line2D([], [], marker="o", ls="", color=NOT_CERT, mec="white", ms=7, label="ego, not certified"),
        Line2D([], [], marker="+", ls="", color=eu.EGO, ms=9, mew=1.8, label="disc anchor")],
        loc="lower center", ncol=2, frameon=False, fontsize=7.5)
    cert = np.array([r["cert"] for r in res])

    def frame(k):
        r, x_t = res[k], traj[k]
        ax.clear()
        draw_video_track(ax)
        if r["V_glob"] is not None:
            ax.imshow(r["V_glob"] > 0, origin="lower", extent=ext, cmap=VIDEO_SET_CMAP, vmin=0, vmax=1,
                      alpha=GLOBAL_ALPHA, zorder=1)
        eu.draw_columns(ax, x_t); eu.draw_wind(ax, x_t)
        if r["seed"] is not None:
            if r["rad"] > 0:
                draw_disc(ax, r["seed"], r["rad"])
            ax.plot(*r["seed"], "+", color=eu.EGO, ms=9, mew=1.8, zorder=5)
        draw_target(ax)
        ax.plot(traj[:k + 1, 0], traj[:k + 1, 2], color=eu.INK2, lw=1.2, zorder=5)
        draw_start(ax, traj[0])
        col = eu.EGO if r["cert"] else NOT_CERT
        ax.plot(x_t[0], x_t[2], "o", color=col, mec="white", ms=7, zorder=6)
        ax.annotate("", (x_t[0] + 0.4 * x_t[1], x_t[2] + 0.4 * x_t[3]), (x_t[0], x_t[2]),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.2), zorder=6)
        eu.style(ax)
        how = (f"certified (kept from step {r['kept_from']})" if r["kept_from"] is not None else
               "in global set" if r["in_global"] else "in disc" if r["in_disc"] else "not certified")
        ax.set_title(f"{title}\nε_x {ver.epsilon_x}, ball {ver.perturb}, anchor {ver.local_seed}\n{start_label(traj[0])}\n"
                     f"step {k}, t = {k * P['dt']:.1f} s: {how}", fontsize=8, loc="left")

    path = os.path.join(video_dir, name + _suffix(ver, once, epoch))
    _save(fig, frame, len(traj), path, fps)
    print(f"verification video: {len(traj)} steps, certified at {cert.mean():.0%} of them, "
          f"{sum(r['kept_from'] is None for r in res)} computed -> {path}")
    return path


def _video_mode(m):
    return "policy" if m.startswith("policy") else "MPPI fallback"


def controller_video(sim, ver, device, x0, title=None, name="controller", fps=FPS, once=config.CERTIFY_ONCE,
                     epoch=config.EPOCH, video_dir=VIDEO_DIR):
    """The hierarchical controller's run from x0. Returns the video path."""
    x0 = np.asarray(x0, np.float32)
    title = title or eu.scene_title(x0)
    ctrl = HierarchicalController(sim, ver, device, once=once)
    o = play(ctrl, x0[None], log=True)
    lg, traj = o["logs"][0], o["states"][0]
    n = len(lg)
    modes = [_video_mode(l["mode"]) for l in lg]
    colors = {"policy": eu.EGO, "MPPI fallback": FALLBACK}
    ext = _grid_extent(ver)
    fig = plt.figure(figsize=(4.6, 8.0))
    ax = fig.add_axes([0.13, 0.25, 0.84, 0.64])
    fig.legend(handles=scene_legend() + [Line2D([], [], color=c, lw=2, label=f"path: {k}") for k, c in colors.items()] +
               [Line2D([], [], marker="x", ls="", color=FALLBACK, ms=8, mew=2, label="MPPI goal")],
               loc="lower center", ncol=2, frameon=False, fontsize=7.5)

    def frame(k):
        l, x_t = lg[k], traj[k]
        r = l["result"]
        ax.clear()
        draw_video_track(ax)
        if r is not None:
            ax.imshow(r["V_glob"] > 0, origin="lower", extent=ext, cmap=VIDEO_SET_CMAP, vmin=0, vmax=1,
                      alpha=GLOBAL_ALPHA, zorder=1)
            if r["seed"] is not None and r["rad"] > 0:
                draw_disc(ax, r["seed"], r["rad"])
        eu.draw_columns(ax, x_t); eu.draw_wind(ax, x_t)
        draw_target(ax)
        for t in range(k):
            ax.plot(traj[t:t + 2, 0], traj[t:t + 2, 2], color=colors[modes[t]], lw=2, zorder=5)
        if l["goal"] is not None:
            ax.plot(*l["goal"], "x", color=FALLBACK, ms=9, mew=2, zorder=6)
        draw_start(ax, traj[0])
        ax.plot(x_t[0], x_t[2], "o", color=colors[modes[k]], mec="white", ms=7, zorder=7)
        eu.style(ax)
        ax.set_title(f"{title} ({o['outcome'][0]}); ε_x {ver.epsilon_x}, ball {ver.perturb}\n{start_label(traj[0])}\n"
                     f"step {k}, t = {k * P['dt']:.1f} s: {modes[k]}", fontsize=8, loc="left")

    path = os.path.join(video_dir, name + _suffix(ver, once, epoch))
    _save(fig, frame, n, path, fps)
    print(f"controller video: {o['outcome'][0]} after {n} steps; " +
          ", ".join(f"{k} {modes.count(k)} steps" for k in colors) + f" -> {path}")
    return path


def value_video(ev, x0, name="value", fps=FPS, horizon=config.MAX_STEPS, gamma=config.GAMMA,
                epoch=config.EPOCH, video_dir=VIDEO_DIR):
    """The learned policy's run from x0, with the learned value V over the track (left) and V vs the exact value
    along the run (right). ev: eval_utils.Evaluator. Returns the video path."""
    x0 = np.asarray(x0, np.float32)
    H = horizon
    r = ev.rollout(x0[None], H, keep_states=True)
    end = r["last"][0] + 1 if r["exited"][0] else H
    traj = r["states"][0, :end + 1]
    V_along = ev.value(traj)
    exact_along = eu.exact_value(r, H, gamma, all_steps=True)[0, :len(traj)]
    xs, ys = np.arange(-1, 1.0001, 0.04), np.arange(P["y_low"], 1e-9, 0.04)

    fig = plt.figure(figsize=(8, 6.4))
    ax = fig.add_axes([0.06, 0.08, 0.38, 0.86])
    axv = fig.add_axes([0.55, 0.55, 0.42, 0.35])
    t = np.arange(len(traj)) * P["dt"]

    def frame(k):
        ax.clear()
        S, X, Y = eu.grid_states(traj[k], xs, ys, vx=traj[k, 1], vy=traj[k, 3], z=traj[k, 4], vz=traj[k, 5])
        V = ev.value(S).reshape(X.shape)
        V = np.where(eu.inside_track(X, Y), V, np.nan)
        lim = max(np.nanmax(np.abs(V)), 1e-3)
        ax.pcolormesh(X, Y, V, cmap="RdBu", norm=TwoSlopeNorm(0, -lim, lim), shading="auto", zorder=1)
        ax.contour(X, Y, np.nan_to_num(V, nan=-1), [0], colors=eu.INK, linewidths=1.2, zorder=4)
        eu.draw_track(ax, fill=False); eu.draw_columns(ax, x0); eu.draw_wind(ax, x0)
        ax.plot(traj[:k + 1, 0], traj[:k + 1, 2], color=eu.EGO, lw=1.8, zorder=6)
        ax.plot(traj[k, 0], traj[k, 2], "o", color=eu.EGO, ms=6, mec="white", zorder=7)
        eu.style(ax)
        ax.set_title(f"t = {t[k]:.1f} s, v = ({traj[k, 1]:+.2f}, {traj[k, 3]:+.2f})", fontsize=9, loc="left")
        axv.clear()
        axv.plot(t[:k + 1], V_along[:k + 1], color=CAT[0], lw=1.8, label="learned V")
        axv.plot(t[:k + 1], exact_along[:k + 1], color=CAT[1], lw=1.8, label="exact value")
        axv.axhline(0, color=eu.GRID, lw=1)
        axv.set_xlim(0, t[-1] + 0.1)
        lo = np.nanmin([V_along.min(), np.nanmin(exact_along)])
        hi = np.nanmax([V_along.max(), np.nanmax(exact_along)])
        axv.set_ylim(lo - 0.1 * (hi - lo + 1e-3), hi + 0.1 * (hi - lo + 1e-3))
        axv.legend(fontsize=8, frameon=False)
        axv.set_xlabel("time (s)", fontsize=8)
        axv.tick_params(labelsize=7)
        axv.set_title(f"{eu.scene_title(x0)} — {r['outcome'][0]}", fontsize=9, loc="left")

    path = os.path.join(video_dir, name + f"_epoch{epoch}.mp4")
    _save(fig, frame, len(traj), path, fps)
    print(f"value video: {r['outcome'][0]}, {len(traj)} frames (the run is shown until the drone leaves the box) -> {path}")
    return path
