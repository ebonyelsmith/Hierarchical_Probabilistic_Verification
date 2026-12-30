"""
Train the twin-critic reach-avoid policy on the column + wind env with LCRL's unchanged
experiment_script/run_training_ddpg_twin.py. Logs go to static_obstacle_experiment_LUCID/logs/ unless --logdir is given.

CUDA_VISIBLE_DEVICES=1 python train.py --epoch 10 --total-episodes 40
"""
import os
import runpy
import sys
from pathlib import Path

import columns_env

HERE = Path(__file__).resolve().parent
TWIN_SCRIPT = HERE.parent / "experiment_script" / "run_training_ddpg_twin.py"

defaults = {
    "--task": [columns_env.ENV_ID],
    "--policy-noise": ["0"],
    "--gamma": ["0.98"],
    "--control-net": ["512"] * 4,
    "--disturbance-net": ["512"] * 4,
    "--critic-net": ["512"] * 4,
    "--logdir": [str(HERE / "logs" / "columns_wind_g098")],
}
for flag, val in defaults.items():
    if flag not in sys.argv:
        sys.argv += [flag, *val]

os.chdir(HERE)
runpy.run_path(str(TWIN_SCRIPT), run_name="__main__")
