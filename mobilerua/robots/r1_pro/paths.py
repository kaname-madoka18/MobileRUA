"""R1Pro resource selection with explicit environment override."""
import os
from mobilerua.config.b1k.paths import repo_path
from mobilerua.envs.b1k.profile import ROBOT_URDF

def robot_urdf():
    return repo_path(os.environ.get("HARNESS_ROBOT_URDF", ROBOT_URDF))
