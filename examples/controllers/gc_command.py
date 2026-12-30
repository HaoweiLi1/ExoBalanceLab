"""Gravity compensation for reach. The simulator applies the motor limits.
"""

import numpy as np


def gc_command(time_s, angle_rad, velocity_rad_s, reset, observation):
    stiffness = observation["profile"]["stiffness_nm"]
    return -stiffness * np.sin(angle_rad) / len(angle_rad), "Nm"
