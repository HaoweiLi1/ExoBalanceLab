"""Gravity compensation for the observed human profile, shared across the observed ankles."""

import numpy as np


def gravity_compensation(time_s, angle_rad, velocity_rad_s, reset, observation):
    # The profile gives bilateral stiffness. Each ankle supplies half in the articulated model.
    stiffness = observation["profile"]["stiffness_nm"]
    torque = np.clip(-stiffness * np.sin(angle_rad), -50, 50) / len(angle_rad)
    return torque, "Nm"
