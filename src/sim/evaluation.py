"""Outcome criteria of a completed MuJoCo episode, computed from its recorded signals only.

Standing recovery is the platform's own criterion. The Daphna score tests the terminal
state against the source's ankle and toe boxes; neither score implies the other.
"""

import numpy as np

from src.model.pendulum import ground_reaction

# Key infix of the half-widths and key of the centre, for each terminal box in the source.
TARGET_BOXES = (("Ank", "ankleEq"), ("Toe", "toeEq"))


def _half_widths(target: dict, label: str) -> list:
    """Half-widths in angle (rad), speed (rad/s) and human torque (Nm)."""
    return [target[f"{axis}{label}Range"] for axis in ("theta", "thetaDot", "torque")]


def standing_contact_criteria(arrays: dict) -> dict[str, np.ndarray]:
    """Only pressure and friction margins permit equality at the boundary."""
    return {
        "normal_n": arrays["normal_n"] > 0,
        "cop_margin_m": arrays["cop_margin_m"] >= 0,
        "friction_margin_n": arrays["friction_margin_n"] >= 0,
        "foot_pitch_rad": arrays["foot_pitch_rad"] < 0.035,
        "foot_slide_m": arrays["foot_slide_m"] < 0.02,
    }


def standing_recovery(arrays: dict, duration_s: float, model: str) -> dict:
    """Score lean and speed over the final second, and contact over the entire trace."""
    contact_valid = np.logical_and.reduce(list(standing_contact_criteria(arrays).values()))
    final = arrays["time_s"] >= duration_s - min(1, duration_s)
    stable = bool(
        np.all(abs(arrays["lean_rad"][final]) < 0.05) and np.all(abs(arrays["velocity_rad_s"][final]) < 0.05)
    )
    # Only the articulated body can collapse at the knees while its root stays upright.
    height_valid = model != "human" or bool(np.min(arrays["com_z_m"]) > 0.6 * arrays["com_z_m"][0])
    violations_s = arrays["time_s"][~contact_valid]
    return {
        "recovered": bool(stable and height_valid and contact_valid.all()),
        "stable_final_window": stable,
        "first_contact_violation_s": float(violations_s[0]) if violations_s.size else None,
        "contact_valid_fraction": float(np.mean(contact_valid)),
    }


def paired_outcome(off_recovered: bool, device_recovered: bool) -> str:
    """Category of one initial state run with the device powered off and with a device law."""
    return {(True, True): "both", (False, True): "device_only", (True, False): "off_only"}.get(
        (off_recovered, device_recovered), "neither"
    )


def validate_target(target: dict) -> None:
    """Reject incomplete or broadcastable boxes before simulating."""
    for label, center in TARGET_BOXES:
        origin = np.asarray(target[center], dtype=float)
        widths = np.asarray(_half_widths(target, label), dtype=float)
        if (
            origin.shape != (3,)
            or widths.shape != (3,)
            or not np.isfinite([origin, widths]).all()
            or (widths < 0).any()
        ):
            raise ValueError(
                "Each Daphna target box needs three finite coordinates and nonnegative half-widths"
            )


def target_membership(states: np.ndarray, target: dict) -> dict[str, np.ndarray]:
    """Test rows of absolute angle, speed and human torque against each inclusive target."""
    return {
        label: np.all(np.abs(states - target[center]) <= _half_widths(target, label), axis=-1)
        for label, center in TARGET_BOXES
    }


def in_target(state, target: dict) -> bool:
    """Membership in either inclusive source box in absolute theta, speed and human torque."""
    return any(target_membership(np.asarray(state), target).values())


def daphna_recovery(metrics: dict, target: dict, profile) -> dict:
    """Score the post-step terminal state and the fixed-foot contact history.

    The recorded history ends one step before the terminal state, so its contact is
    evaluated here from the inverse dynamics.
    """
    lean = metrics["final_lean_rad"]
    speed = metrics["final_velocity_rad_s"]
    torque = metrics["final_human_torque_nm"]
    final = [lean + np.pi / 2, speed, torque]
    reaction = ground_reaction(lean, speed, torque + metrics["final_exo_torque_nm"], profile)
    valid = metrics["contact_valid_fraction"] == 1 and all(
        reaction[key] >= 0 for key in ("normal_n", "cop_margin_m", "friction_margin_n")
    )
    reached = in_target(final, target)
    return dict(
        final_state=final,
        target_reached=reached,
        contact_valid=bool(valid),
        valid_target_reach=bool(valid and reached),
    )
