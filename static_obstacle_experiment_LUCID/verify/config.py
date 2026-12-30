import numpy as np

EPOCH = 390
GAMMA = 0.98
NET = [512, 512, 512, 512]

HORIZON = 60
EPSILON_X = 0.037           # grid spacing of the global set and radius of the deviation ball (m); intent paper: 0.0185
EPS, DELTA = 0.1, 1e-3
N_SCEN = int((2 / EPS) * (np.log(1 / DELTA) + 1))      # 158 deviation scenarios per scene
N_LOCAL = N_SCEN                                        # 158 disc points per round
MAX_RADIUS, MAX_ITERS = 0.5, 4
CERTIFY_ONCE = True         # along a run: stop at the first certified state and keep its certificate
LOCAL_SEED = "boundary"     # disc anchor: "boundary" (nearest global boundary cell ahead along the velocity, Section 7 of the drift notebook)
                            # | "boundary_nearest" (nearest global boundary cell in any direction)
                            # | "option_a" (around the ego when it is in the global set, the intent controller)

PERTURB_DIMS = "ego"        # deviation ball over "ego" (all 6 ego states, as the intent code) | "xy" (only the grid coordinates)
USED_DIMS = [0, 2, 3, 4]    # x, y, vy, z: the coordinates r and c depend on
BOX_IN_CONSTRAINT = True    # leaving the state box counts as a violation, as in training

# MPPI fallback and the switching logic (as intent_ra/config.py)
MPPI = dict(horizon=20, n_samples=512, reject=True)
GOAL_LOOK = 0.6             # m
GATE_GOAL = np.array([0.0, -0.15])
MAX_STEPS = 120             # length of a run (12 s)

MAX_BATCH = 70000
SEED = 2041
