"""
Run the hierarchical controller (learned policy + verifier + MPPI fallback) and the learned policy alone from
your own start states, print the outcomes, and optionally save videos and trajectories.

Examples
  python run_scenario.py --list-scenes
  python run_scenario.py --scene "gap between two" --ego -0.6 0 -4 0.5 0 0 --video
  python run_scenario.py --column -0.4 -3.0 0.2 --column 0.4 -2.0 0.2 --wind 0 -0.15 --ego 0.3 0 -4 0.5 0 0
  python run_scenario.py --random 20 --seed 0 --save runs.npz
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

import eval_utils as eu
import scenes
import videos
from verify import config
from verify.controller import HierarchicalController, play, play_policy
from verify.verifier import load

VIDEO_KINDS = ["verify", "controller", "value"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = p.add_argument_group("start state (pick one way)")
    where.add_argument("--scene", help="a named scene (see --list-scenes)")
    where.add_argument("--column", nargs=3, type=float, action="append", metavar=("CX", "CY", "R"),
                       help="a column centre and radius in metres; repeat for up to 3 columns")
    where.add_argument("--wind", nargs=2, type=float, metavar=("WX", "WY"), default=[0.0, 0.0],
                       help="wind in m/s^2, each in [-0.2, 0.2] (default: 0 0)")
    where.add_argument("--random", type=int, metavar="N", help="N random start-line states from the training distribution")
    where.add_argument("--seed", type=int, default=0, help="seed for --random (default: 0)")
    where.add_argument("--ego", nargs=6, type=float, metavar=("X", "VX", "Y", "VY", "Z", "VZ"),
                       default=scenes.DEFAULT_EGO, help=f"ego start (default: {' '.join(map(str, scenes.DEFAULT_EGO))})")
    where.add_argument("--list-scenes", action="store_true", help="print the named scenes and exit")

    ver = p.add_argument_group("verifier")
    ver.add_argument("--epsilon-x", type=float, default=config.EPSILON_X,
                     help=f"grid spacing of the global set = radius of the deviation ball, m (default: {config.EPSILON_X})")
    ver.add_argument("--perturb", choices=["ego", "xy"], default=config.PERTURB_DIMS,
                     help="deviation ball over all 6 ego states or only x, y (default: %(default)s)")

    out = p.add_argument_group("output")
    out.add_argument("--video", nargs="*", choices=VIDEO_KINDS, metavar="KIND",
                     help=f"save videos for each start: any of {', '.join(VIDEO_KINDS)} (no value = all three)")
    out.add_argument("--fps", type=int, default=videos.FPS, help="video frame rate; 10 = real time (default: 10)")
    out.add_argument("--name", default=None, help="title shown in the videos and prefix for their file names "
                                                   "(default: the scene name, 'custom' or 'random<seed>_<i>')")
    out.add_argument("--out-dir", default=videos.VIDEO_DIR, help="folder for videos (default: videos/)")
    out.add_argument("--save", metavar="FILE.npz", help="save start states, trajectories and outcomes")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def start_states(a):
    """Returns (stacked start states, a label per start)."""
    if a.random is not None:
        X0 = eu.start_line_states(a.random, seed=a.seed)
        return X0, [f"random{a.seed}_{i}" for i in range(len(X0))]
    if a.scene is not None:
        if a.scene not in scenes.SCENE_SPECS:
            raise SystemExit(f"unknown scene {a.scene!r}; see --list-scenes")
        return scenes.get(a.scene, a.ego)[None], [a.scene]
    columns = a.column or []
    if len(columns) > 3:
        raise SystemExit("at most 3 columns")
    return scenes.make_state(columns, a.wind, a.ego)[None], ["custom"]


def tag(label):
    return label.replace(", ", "_").replace(" ", "_")


def describe(i, x0, label):
    return (f"[{i}] {label}: {eu.scene_title(x0)}, ego start ({x0[0]:.2f}, {x0[2]:.2f}), "
            f"v0 ({x0[1]:.2f}, {x0[3]:.2f}, {x0[5]:.2f})")


def ended_at(out, i):
    step = out["reach"][i] if out["outcome"][i] == "reach" else out["viol"][i]
    return f"{out['outcome'][i]}" + (f" at step {step} (t = {step * 0.1:.1f} s)" if step >= 0 else "")


def main():
    a = parse_args()
    if a.list_scenes:
        for name, (cols, wind) in scenes.SCENE_SPECS.items():
            print(f"{name!r}: columns {cols}, wind {wind}")
        return

    X0, labels = start_states(a)
    policy, sim, ver = load(a.device, config.EPOCH, epsilon_x=a.epsilon_x, perturb=a.perturb)
    print(f"epoch {config.EPOCH}, device {a.device}, ε_x {a.epsilon_x}, ball over {a.perturb}, {len(X0)} start(s)\n")

    hc = play(HierarchicalController(sim, ver, a.device), X0)      # policy + verifier + MPPI fallback
    po = play_policy(sim, X0)                                       # learned policy alone

    for i, (x0, label) in enumerate(zip(X0, labels)):
        modes = hc["modes"][i].astype(str)
        n_pol, n_mppi = np.char.startswith(modes, "policy").sum(), np.char.startswith(modes, "MPPI").sum()
        print(describe(i, x0, label))
        print(f"    hierarchical controller: {ended_at(hc, i)}; policy {n_pol} steps, MPPI fallback {n_mppi} steps")
        print(f"    policy alone:            {ended_at(po, i)}")
    if len(X0) > 1:
        for k, o in [("hierarchical controller", hc), ("policy alone", po)]:
            print(f"{k}: reach {100 * np.mean(o['outcome'] == 'reach'):.1f}%, "
                  f"violation {100 * np.mean(o['outcome'] == 'violation'):.1f}%, "
                  f"timeout {100 * np.mean(o['outcome'] == 'timeout'):.1f}%")

    if a.save:
        np.savez(a.save, start_states=X0, labels=np.array(labels),
                 controller_states=hc["states"], controller_modes=hc["modes"].astype(str),
                 controller_outcome=hc["outcome"], policy_states=po["states"], policy_outcome=po["outcome"])
        print(f"\nsaved to {a.save}")

    if a.video is not None:
        kinds = a.video or VIDEO_KINDS
        ev = eu.Evaluator(policy, a.device, config.GAMMA)
        print()
        for i, (x0, label) in enumerate(zip(X0, labels)):
            name = tag(a.name) + (f"_{i}" if len(X0) > 1 else "") if a.name else tag(label)
            title = a.name or label
            if "verify" in kinds:
                videos.verification_video(sim, ver, x0, title=title, name=f"verify_{name}", fps=a.fps, video_dir=a.out_dir)
            if "controller" in kinds:
                videos.controller_video(sim, ver, a.device, x0, title=title, name=f"controller_{name}", fps=a.fps,
                                        video_dir=a.out_dir)
            if "value" in kinds:
                videos.value_video(ev, x0, name=f"value_{name}", fps=a.fps, video_dir=a.out_dir)


if __name__ == "__main__":
    main()
