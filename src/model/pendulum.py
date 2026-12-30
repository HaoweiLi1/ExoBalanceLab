"""Raz et al. (2024), Eq. (3), Table I and foot constraints in SI units.

q = theta - pi/2; q>0 leans forward (world x>0), positive torque is dorsiflexion.
The paper's torque and angular velocity signs are unchanged by this angle offset.
"""

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Profile:
    """Table I anthropometry and bilateral MT/MRTD limits; negative PF, positive DF."""

    name: str
    mass_kg: float
    height_m: float
    torque_min_nm: float
    torque_max_nm: float
    rate_min_nm_s: float
    rate_max_nm_s: float
    damping_nm_s: float = 0.001
    friction: float = 1.0
    gravity_m_s2: float = 9.81

    @property
    def body_mass_kg(self) -> float:
        return self.mass_kg * (1 - 2 * 0.0145)

    @property
    def length_m(self) -> float:
        return 0.575 * self.height_m

    @property
    def inertia_kg_m2(self) -> float:
        return self.body_mass_kg * self.length_m**2

    @property
    def stiffness_nm(self) -> float:
        return self.body_mass_kg * self.gravity_m_s2 * self.length_m

    @property
    def foot_length_m(self) -> float:
        return 0.152 * self.height_m


PROFILES = {
    "YF": Profile("YF", 59.4, 1.65, -130, 28, -608, 219),
    "OF": Profile("OF", 60.0, 1.59, -88, 22, -389, 148),
    "YM": Profile("YM", 72.9, 1.77, -181, 43, -957, 309),
    "OM": Profile("OM", 74.5, 1.74, -137, 37, -681, 232),
    "wOF": Profile("wOF", 60.0, 1.59, -78, 21, -303, 130),
}

# Original Models/*_model.mat at AnkleExoBRS 517ab41; retain printed Table I separately.
AUTHORS_PROFILES = {
    name: replace(p, height_m={"OF": 1.58, "YF": 1.653}.get(name, p.height_m), gravity_m_s2=9.8)
    for name, p in PROFILES.items()
}
PROFILE_SETS = {"table_i": PROFILES, "authors": AUTHORS_PROFILES}


def scale_strength(profile: Profile, mt_scale: float = 1, mrtd_scale: float = 1) -> Profile:
    """Scale torque and torque-rate limits independently, without changing mechanics."""
    if not all(np.isfinite(x) and 0 < x <= 1 for x in (mt_scale, mrtd_scale)):
        raise ValueError("MT and MRTD scales must be finite and in (0,1]")
    return replace(
        profile,
        torque_min_nm=profile.torque_min_nm * mt_scale,
        torque_max_nm=profile.torque_max_nm * mt_scale,
        rate_min_nm_s=profile.rate_min_nm_s * mrtd_scale,
        rate_max_nm_s=profile.rate_max_nm_s * mrtd_scale,
    )


def exo_torque(
    q: float, velocity: float, profile: Profile, mode: str, *, limit_nm: float = 50, length_ratio: float = 1
) -> float:
    """Bilateral GC or restoring PD, defaulting to +/-50 Nm (25 Nm/ankle).

    PD follows journal Eq. 13 and dynamics.m. Preprint v3 Eq. 16 reverses
    the signs. See docs/MODEL.md for the gravity compensation convention.
    """
    kp = profile.stiffness_nm
    if mode == "none":
        return 0.0
    if mode == "gc":
        raw = -kp * length_ratio * np.sin(q)
    elif mode == "pd":
        kd = 0.3 * np.sqrt(profile.inertia_kg_m2 * kp)
        raw = -kp * q - kd * velocity
    else:
        raise ValueError(f"Unknown exoskeleton mode: {mode}")
    return float(np.clip(raw, -limit_nm, limit_nm))


def acceleration(q: float, velocity: float, torque: float, profile: Profile) -> float:
    """Eq. (3) angular acceleration, rad/s^2, given TOTAL human + device torque."""
    return (
        profile.stiffness_nm * np.sin(q) - profile.damping_nm_s * velocity + torque
    ) / profile.inertia_kg_m2


def author_gc_torque(theta: float, profile: Profile, motor_limit_nm: float = 50) -> float:
    """Source GC smoothing with the dynamics sign corrected to match source CoP.

    Unlike the exact clip in exo_torque, retain the author's smooth saturation.
    saturatedCosVal returns -cos(theta); negate it for restoring compensation.
    """
    bound = motor_limit_nm / profile.stiffness_nm
    lower, upper = np.arccos(bound), np.arccos(-bound)
    cosine = np.cos(theta)
    value = (
        bound
        + 0.5 * (cosine - bound) * (1 - np.tanh((theta - lower) / 0.01))
        + 0.5 * (-bound - cosine) * (1 - np.tanh((theta - upper) / 0.01))
    )
    return float(np.clip(-profile.stiffness_nm * value, -motor_limit_nm, motor_limit_nm))


def ground_reaction(q: float, velocity: float, torque: float, profile: Profile) -> dict[str, float]:
    """Flat, stationary foot inverse dynamics: C3-C5 and CoP in world metres.

    These are required reactions, not measured MuJoCo contact forces. If a constraint
    fails, the fixed-foot assumption has failed even if the pendulum remains upright.
    """
    qdd = acceleration(q, velocity, torque, profile)
    mass, length = profile.body_mass_kg, profile.length_m
    fx = mass * length * (np.cos(q) * qdd - np.sin(q) * velocity**2)
    fz = profile.mass_kg * profile.gravity_m_s2 - mass * length * (np.sin(q) * qdd + np.cos(q) * velocity**2)
    foot_mass = profile.mass_kg - mass
    foot_com = (0.5 - 0.19) * profile.foot_length_m
    ankle_height = 0.039 * profile.height_m
    moment = (
        -torque
        + profile.damping_nm_s * velocity
        + foot_mass * profile.gravity_m_s2 * foot_com
        - ankle_height * fx
    )
    cop = moment / fz if fz > 0 else float("nan")
    heel, toe = -0.19 * profile.foot_length_m, 0.81 * profile.foot_length_m
    return {
        "normal_n": float(fz),
        "friction_n": float(fx),
        "cop_m": float(cop),
        "cop_margin_m": float(min(cop - heel, toe - cop)) if fz > 0 else -1.0,
        "friction_margin_n": float(profile.friction * fz - abs(fx)),
    }


def limit_human(raw: float, previous: float, dt: float, profile: Profile) -> float:
    """Apply C1 and C2 once, preserving the actually applied torque as the state."""
    lower = max(profile.torque_min_nm, previous + profile.rate_min_nm_s * dt)
    upper = min(profile.torque_max_nm, previous + profile.rate_max_nm_s * dt)
    return float(np.clip(raw, lower, upper))
