"""Partial gravity compensation with velocity damping, an example law for the reachability reference.

Seventy percent of the gravitational torque plus 15 Nm s/rad of damping, before the platform's
+/-50 Nm device limit. Memoryless and time-invariant, as python -m src reach requires.
"""

import numpy as np


def partial_gc_damping(time_s, angle_rad, velocity_rad_s, reset, observation):
    stiffness = observation["profile"]["stiffness_nm"]
    torque = -0.7 * stiffness * np.sin(angle_rad) - 15.0 * np.asarray(velocity_rad_s)
    return torque / len(angle_rad), "Nm"
