"""
Named example scenes and a helper to build a start state.

A start state has 17 numbers: ego [x, vx, y, vy, z, vz], up to 3 columns [cx, cy, radius] (sorted by cy,
unused slots parked behind the start) and the wind [wx, wy].
"""
import numpy as np

import eval_utils as eu

DEFAULT_EGO = [0.0, 0.0, -4.0, 0.5, 0.0, 0.0]   # centre of the start line, flying forward at 0.5 m/s


def make_state(columns=(), wind=(0.0, 0.0), ego=DEFAULT_EGO):
    """columns: list of [cx, cy, radius] (at most 3, metres); wind: [wx, wy] (m/s^2); ego: [x, vx, y, vy, z, vz]."""
    return eu.scene(columns, wind, ego)


# (columns, wind)
SCENE_SPECS = {
    "empty, calm": ([], [0, 0]),
    "one big column, calm": ([[0.0, -2.0, 0.3]], [0, 0]),
    "one big column, wind +x": ([[0.0, -2.0, 0.3]], [0.2, 0]),
    "gap between two": ([[-0.45, -2.2, 0.2], [0.45, -2.2, 0.2]], [0, 0]),
    "staggered columns, headwind": ([[-0.4, -3.0, 0.2], [0.4, -2.0, 0.2], [-0.1, -1.0, 0.15]], [0, -0.15]),
    "column near the gate": ([[0.0, -0.8, 0.15]], [0, 0]),
}


def get(name, ego=DEFAULT_EGO):
    """Start state for a named scene, with the ego start `ego`."""
    columns, wind = SCENE_SPECS[name]
    return make_state(columns, wind, ego)


SCENES = {name: get(name) for name in SCENE_SPECS}
