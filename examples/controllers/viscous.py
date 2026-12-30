"""Damp each observed channel independently with 8 Nm·s/rad."""


def viscous(time_s, angle_rad, velocity_rad_s, reset):
    """Oppose each ankle’s velocity. The simulator applies torque limits."""
    return -8.0 * velocity_rad_s, "Nm"
