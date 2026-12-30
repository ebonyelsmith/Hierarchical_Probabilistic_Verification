import sys
from pathlib import Path

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon

import columns_env as ce

INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
COL, GATE, EGO = "#f47230", "#257de0", "#6a4ce2"
P = ce.PARAMS


def track_polygon():
    y = np.linspace(P["y_low"], P["gate_width"] / 2, 400)
    h = ce.track_half_width(y)
    return np.r_[np.c_[h, y], np.c_[-h[::-1], y[::-1]]]


def draw_scene(ax, state):
    ego, cols, wind = ce.split_state(state)
    ax.add_patch(Polygon(track_polygon(), closed=True, fc="#f3f3f3", ec=INK2, lw=1.2))
    g, yg = P["gate_half"], P["y_goal"]
    ax.add_patch(Polygon([(-g, yg), (g, yg), (g, -0.25), (0.05, 0), (-0.05, 0), (-g, -0.25)],
                         closed=True, fc=GATE, alpha=0.25, ec=GATE, lw=1.2))
    for cx, cy, r in cols:
        ax.add_patch(Circle((cx, cy), r + P["clearance"], fill=False, ec=COL, lw=1, ls="--"))
        ax.add_patch(Circle((cx, cy), r, fc=COL, ec="white", lw=0.8))
    ax.add_patch(Circle((ego[0], ego[2]), 0.05, fc=EGO, ec="white", lw=0.8))
    ax.annotate("", (ego[0] + 0.4 * ego[1], ego[2] + 0.4 * ego[3]), (ego[0], ego[2]),
                arrowprops=dict(arrowstyle="->", color=EGO, lw=1))
    ax.annotate("", (0.75 + 2 * wind[0], -3.9 + 2 * wind[1]), (0.75, -3.9),
                arrowprops=dict(arrowstyle="->", color=INK, lw=1.2))
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(P["y_low"] - 0.3, 0.15)
    ax.set_aspect("equal")
    ax.tick_params(colors=INK2, labelsize=7)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    env = gym.make(ce.ENV_ID)
    fig, axes = plt.subplots(1, n, figsize=(2.2 * n, 5.6), sharey=True)
    for i, ax in enumerate(axes):
        state = env.reset(seed=i)[0]
        draw_scene(ax, state)
        wx, wy = ce.split_state(state)[2]
        ax.set_title(f"seed {i}\nwind ({wx:+.2f}, {wy:+.2f})", fontsize=9, color=INK, loc="left")
    axes[0].set_ylabel("y, forward (m)", color=INK2)
    fig.text(0.01, 0.01, "Sampled resets. Purple: ego and its velocity (0.4 s). Black arrow: wind, 2 m per m/s². "
             "Dashed: keep-out ring for the drone's center.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = Path(__file__).resolve().parent / "figures" / "sampled_scenes.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(out)
