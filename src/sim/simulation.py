"""Run MuJoCo episodes and replay saved controllers.

Each row records the state and applied torques before the physics step.
Controller and device commands are held between updates.
"""

import json
import platform
import subprocess
from collections import deque
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.optimize import root

from src.control.bridge import MatlabController, Trajectory
from src.control.exoskeleton import DeviceController, open_device
from src.sim.evaluation import daphna_recovery, standing_recovery, validate_target
from src.model.mjcf import compile_model, human_xml, paper_xml
from src.model.pendulum import (
    PROFILE_SETS,
    PROFILES,
    Profile,
    exo_torque,
    ground_reaction,
    limit_human,
    scale_strength,
)
from src.control.hjb_policy import TIME_TOLERANCE_S, HJBPolicy

HIP_KNEE_RATE_NM_S = 500.0
# Human channels of the articulated model: left hip, knee, ankle, then right hip, knee, ankle.
PROXIMAL, ANKLES = [0, 1, 3, 4], [2, 5]


@dataclass
class RunConfig:
    """Simulation settings in SI units. The physics and control clocks can differ."""

    model: str = "paper"
    profile: str = "OF"
    parameters: str = "table_i"
    exo: str = "none"
    duration_s: float = 6.0
    timestep_s: float = 0.001
    control_period_s: float = 0.001
    lean_rad: float = -0.03
    velocity_rad_s: float = 0.15
    initial_torque_nm: float = 0.0
    device_mass_kg: float | None = None
    push_n: float = 0.0
    push_start_s: float = 1.0
    push_duration_s: float = 0.15
    human_strength: float = 1.0
    mt_scale: float = 1.0
    mrtd_scale: float = 1.0
    command_delay_s: float = 0.0
    human_feedback: str = "fixed"
    initial_posture: str = "root"
    device_delay_s: float | None = None
    device_period_s: float | None = None
    bilateral_device_limit_nm: float = 25.0
    # Participant anthropometry for the articulated model; strength limits stay those of the profile.
    mass_kg: float | None = None
    height_m: float | None = None
    # Forward lean of the articulated model's reference posture about the ankles (rad).
    stance_lean_rad: float = 0.0
    # Per leg, hip/knee/ankle stiffness (Nm/rad) followed by damping (Nm s/rad).
    # Springs are unloaded at the reference posture.
    joint_impedance: tuple[float, float, float, float, float, float] | None = None
    proximal_activation_s: float = 0.0  # first-order active hip/knee torque response (s)
    proximal_extra_ticks: int = 0  # Additional hip and knee transport delay for supplied stance gains.

    # Equivalent ankle and controller estimate for the fixed-foot pendulum.
    fixed_device_limit_nm: float = 50.0
    gc_length_ratio: float = 1.0
    gc_first_order: bool = False
    ankle_extra_ticks: int = 0  # One additional bilateral ankle tick for direct stance feedback.

    def __post_init__(self) -> None:
        if self.model == "human" and self.device_mass_kg is None:
            self.device_mass_kg = 2.0
        if self.human_feedback == "default":
            self.human_feedback = "fixed"

    @property
    def device_delay(self) -> float:
        """Device delay in seconds; the human command delay unless set separately."""
        return self.command_delay_s if self.device_delay_s is None else self.device_delay_s

    @property
    def device_period(self) -> float:
        """Device sample period in seconds; the human control period unless set separately."""
        return self.control_period_s if self.device_period_s is None else self.device_period_s

    def validate(self) -> None:
        """Reject unknown, non-finite or inconsistent settings; clocks must be whole physics steps."""
        if self.model not in {"paper", "contact", "human"} or self.profile not in PROFILES:
            raise ValueError("Unknown model or Table I profile")
        if self.parameters not in PROFILE_SETS:
            raise ValueError("Parameters must be table_i or authors")
        if self.exo not in {"none", "gc", "pd", "external"}:
            raise ValueError("Exoskeleton must be none, gc, pd or external")
        if self.human_feedback not in {"fixed", "readapted"}:
            raise ValueError("Human feedback must be fixed or readapted")
        if self.fixed_device_limit_nm <= 0 or (self.model != "paper" and self.fixed_device_limit_nm != 50):
            raise ValueError("A custom equivalent device limit requires the fixed foot and a positive limit")
        if self.gc_length_ratio <= 0 or (
            (self.gc_length_ratio != 1 or self.gc_first_order)
            and (self.model != "paper" or self.exo != "gc" or self.human_feedback != "fixed")
        ):
            raise ValueError("GC estimates require fixed-foot fixed feedback and a positive length ratio")
        if self.bilateral_device_limit_nm <= 0 or (
            self.model != "human" and self.bilateral_device_limit_nm != 25
        ):
            raise ValueError(
                "A custom per-ankle device limit requires the bilateral model and a positive limit"
            )
        if self.initial_posture not in {"root", "flat_feet"}:
            raise ValueError("Initial posture must be root or flat_feet")
        if self.initial_posture == "flat_feet" and self.model != "human":
            raise ValueError("Flat-feet initialization is for the articulated model")
        values = [v for v in asdict(self).values() if isinstance(v, (int, float))]
        if not np.isfinite(values).all() or min(self.duration_s, self.timestep_s, self.control_period_s) <= 0:
            raise ValueError("Configuration numbers must be finite and times positive")
        if self.device_delay < 0:
            raise ValueError("Device delay must be nonnegative")
        if self.device_period < self.timestep_s:
            raise ValueError("Device period must cover at least one physics step")
        if (
            self.model == "human"
            and self.human_feedback == "readapted"
            and self.device_period != self.control_period_s
        ):
            raise ValueError("Readapted articulated LQR design assumes equal control periods")
        for period in [
            self.duration_s,
            self.control_period_s,
            self.command_delay_s,
            self.device_delay,
            self.device_period,
        ]:
            if not np.isclose(period / self.timestep_s, round(period / self.timestep_s), atol=1e-9, rtol=0):
                raise ValueError("Duration, control period and delay must be integer physics-step multiples")
        if self.control_period_s < self.timestep_s or not 0 < self.human_strength <= 1:
            raise ValueError("Control period must cover a physics step; human_strength must be in (0,1]")
        p = PROFILE_SETS[self.parameters][self.profile]
        p = scale_strength(p, self.mt_scale, self.mrtd_scale)
        if not (
            p.torque_min_nm * self.human_strength
            <= self.initial_torque_nm
            <= p.torque_max_nm * self.human_strength
        ):
            raise ValueError("Initial human torque exceeds strength-scaled Table I limits")
        if self.model != "human" and self.device_mass_kg is not None:
            raise ValueError("Device mass requires the articulated human model")
        if min(self.device_mass_kg or 0, self.push_duration_s, self.push_start_s, self.command_delay_s) < 0:
            raise ValueError("Device mass and push timing must be nonnegative")
        if self.model != "human" and self.push_n != 0:
            raise ValueError("External chest pushes are supported by the articulated human model")
        if (self.mass_kg is None) != (self.height_m is None) or (
            self.mass_kg is not None and (self.model != "human" or min(self.mass_kg, self.height_m) <= 0)
        ):
            raise ValueError("Give positive mass and height together, for the articulated model only")
        if (
            not np.isfinite(self.proximal_activation_s)
            or self.proximal_activation_s < 0
            or (self.proximal_activation_s and self.model != "human")
        ):
            raise ValueError("Proximal activation requires a nonnegative time constant and the human model")
        if self.joint_impedance is not None and (
            self.model != "human"
            or len(self.joint_impedance) != 6
            or not all(np.isfinite(x) and x >= 0 for x in self.joint_impedance)
        ):
            raise ValueError("Joint impedance is six nonnegative numbers for the articulated model")
        if self.stance_lean_rad and (self.model != "human" or abs(self.stance_lean_rad) > 0.15):
            raise ValueError("A leaning reference posture is for the articulated model, within 0.15 rad")


@dataclass
class Episode:
    """Dense pre-step observations, summary and self-contained model/configuration."""

    config: RunConfig
    xml: str
    arrays: dict[str, np.ndarray]
    metrics: dict
    controller_samples: dict[str, np.ndarray] | None = None
    device_source_bytes: bytes | None = None
    matlab_source_bytes: bytes | None = None

    def save(self, directory: str | Path) -> None:
        """Save the model, controller and signals in a new directory."""
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=False)
        (path / "model.xml").write_text(self.xml)
        (path / "config.json").write_text(json.dumps(asdict(self.config), indent=2) + "\n")
        (path / "metrics.json").write_text(json.dumps(self.metrics, indent=2, allow_nan=False) + "\n")
        np.savez_compressed(path / "episode.npz", **self.arrays)
        if self.controller_samples is not None:
            np.savez_compressed(path / "controller_samples.npz", **self.controller_samples)
        if self.device_source_bytes is not None:
            (path / "device").mkdir()
            (path / "device" / self.metrics["device_source"]["file"]).write_bytes(self.device_source_bytes)
        if self.matlab_source_bytes is not None:
            (path / "human").mkdir()
            (path / "human" / self.metrics["human_source"]["file"]).write_bytes(self.matlab_source_bytes)
        columns = [name for name, value in self.arrays.items() if value.ndim == 1]
        np.savetxt(
            path / "signals.csv",
            np.column_stack([self.arrays[name] for name in columns]),
            delimiter=",",
            header=",".join(columns),
            comments="",
        )
        provenance = {
            "python": platform.python_version(),
            "matlab_release": self.metrics.get("matlab_release"),
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
        }
        provenance.update(_git_state(Path(__file__).resolve().parents[2]))
        (path / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


def _git_state(root: Path) -> dict:
    """Commit and dirty flag of the checkout at root, or None for each that cannot be read."""
    state = {"git_commit": None, "working_tree_dirty": None}
    # Ignore parent repositories when running from an installed package.
    if not (root / ".git").exists():
        return state
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
        status = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True)
    except FileNotFoundError:
        return state
    if head.returncode == 0:
        state["git_commit"] = head.stdout.strip()
    if status.returncode == 0:
        state["working_tree_dirty"] = bool(status.stdout.strip())
    return state


# Diagonal state cost (nine positions then nine velocities: root x, z, pitch and per leg
# hip, knee, ankle) and per-joint torque cost of the default stance controller.
STANCE_STATE_WEIGHTS = np.r_[[1200.0, 1200.0, 1600.0] + [180.0] * 6, [80.0, 80.0, 100.0] + [12.0] * 6]
STANCE_TORQUE_WEIGHT = 0.015


def _lean_on_flat_feet(model, data, lean_rad, velocity_rad_s=0.0):
    """Rotate the straight body about the supporting feet, keeping sole pose and velocity unchanged."""
    feet = [model.geom(side + "_sole").id for side in ["left", "right"]]
    mujoco.mj_forward(model, data)
    settled_feet = data.geom_xpos[feet].mean(axis=0).copy()
    data.qpos[2] += lean_rad
    data.qvel[2] = velocity_rad_s
    # A root-only rotation tilts the feet; the ankles take the same angle back.
    for side in ["left", "right"]:
        joint = model.joint(side + "_ankle").id
        data.qpos[model.jnt_qposadr[joint]] += lean_rad
        data.qvel[model.jnt_dofadr[joint]] = velocity_rad_s
    mujoco.mj_forward(model, data)
    displacement = settled_feet - data.geom_xpos[feet].mean(axis=0)
    data.qpos[0] += displacement[0]
    data.qpos[1] += displacement[2]
    mujoco.mj_forward(model, data)
    jacobian = np.zeros((3, model.nv))
    angular = np.zeros_like(jacobian)
    foot_velocity = np.zeros(3)
    for foot in feet:
        mujoco.mj_jacGeom(model, data, jacobian, angular, foot)
        foot_velocity += jacobian @ data.qvel / len(feet)
    data.qvel[0] -= foot_velocity[0]
    data.qvel[1] -= foot_velocity[2]


def _leaning_equilibrium(model, data, lean_rad) -> np.ndarray:
    """Lean the settled body about its feet and solve for the static equilibrium there.

    The unknowns are the root height and pitch, which set the sole contact, and the symmetric
    hip, knee and ankle torques; the conditions are zero acceleration of those five coordinates.
    Leaves the equilibrium posture in data and returns the six holding torques.
    """
    _lean_on_flat_feet(model, data, lean_rad)
    start = data.qpos.copy()

    def acceleration(u):
        data.qpos[:] = start
        data.qpos[1:3] += u[:2] * [1e-4, 1e-3]
        data.qvel[:] = 0
        data.ctrl[:] = 0
        data.ctrl[:6] = np.tile(10 * u[2:], 2)
        mujoco.mj_forward(model, data)
        return data.qacc[1:6].copy()

    solution = root(acceleration, np.zeros(5), tol=1e-10)
    if not solution.success or np.abs(acceleration(solution.x)).max() > 1e-6:
        raise RuntimeError("No static equilibrium found for the leaning reference posture")
    return data.ctrl[:6].copy()


def _design_steps(config: RunConfig) -> int:
    """Physics steps of at most 1 ms per control period, for settling and controller design."""
    return max(1, int(np.ceil(config.control_period_s / 0.001)))


def _stance_linearization(model, data, config) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Settle contact at the reference posture, then linearize the MuJoCo plant over one control period.

    Returns the reference posture, the transition matrices and the joint torques that hold the
    posture (zero for the upright reference). Settling and controller design use a fixed <=1 ms
    step independent of the rollout step, so a physics refinement cannot silently retune the
    controller.
    """
    physics_step = model.opt.timestep
    design_steps = _design_steps(config)
    model.opt.timestep = config.control_period_s / design_steps
    # Symmetric vertical settling establishes supporting contacts without pose teleporting.
    for _ in range(round(0.7 / model.opt.timestep)):
        data.ctrl[:] = 0
        for i in range(6):
            joint = model.actuator_trnid[i, 0]
            qidx, vidx = model.jnt_qposadr[joint], model.jnt_dofadr[joint]
            data.ctrl[i] = -600 * data.qpos[qidx] - 40 * data.qvel[vidx]
        mujoco.mj_step(model, data)
    hold = np.zeros(6)
    if config.stance_lean_rad:
        hold = _leaning_equilibrium(model, data, config.stance_lean_rad)
    reference = data.qpos.copy()
    if config.joint_impedance is not None:
        # Intrinsic springs rest at the reference posture, so the holding torques are unchanged.
        stiffness, damping = config.joint_impedance[:3], config.joint_impedance[3:]
        for side in ["left", "right"]:
            for k, name in enumerate(["hip", "knee", "ankle"]):
                joint = model.joint(f"{side}_{name}").id
                model.jnt_stiffness[joint] = stiffness[k]
                model.qpos_spring[model.jnt_qposadr[joint]] = reference[model.jnt_qposadr[joint]]
                model.dof_damping[model.jnt_dofadr[joint]] = damping[k]
    data.qvel[:] = 0
    data.ctrl[:] = 0
    data.ctrl[:6] = hold
    data.time = 0
    mujoco.mj_forward(model, data)
    n = 2 * model.nv
    a, b = np.empty((n, n)), np.empty((n, model.nu))
    mujoco.mjd_transitionFD(model, data, 1e-6, True, a, b, None, None)
    # Lift the physics transition to the actual zero-order-hold controller period.
    ac, bc = np.eye(n), np.zeros_like(b)
    for _ in range(design_steps):
        bc = a @ bc + b
        ac = a @ ac
    model.opt.timestep = physics_step
    mujoco.mj_forward(model, data)
    return reference, ac, bc, hold


def stance_gain(
    ac, bc, state_weights=STANCE_STATE_WEIGHTS, torque_weights=STANCE_TORQUE_WEIGHT, delay_periods=0
):
    """Discrete LQR gain of the human joint torques for diagonal state and torque costs.

    Without delay the gain is 6 by 18. With a command delay of d control periods the design
    state appends the d commands already sent but not yet applied, oldest first, as deviations
    from the holding torques; the gain is then 6 by (18 + 6d) and the controller compensates the
    delay it was designed for.
    """
    r = np.eye(6) * torque_weights
    n, d = ac.shape[0], int(delay_periods)
    if d < 0:
        raise ValueError("The design delay is a nonnegative number of control periods")
    a, b = ac, bc[:, :6]
    q = np.diag(state_weights)
    if d:
        size = n + 6 * d
        a = np.zeros((size, size))
        a[:n, :n], a[:n, n : n + 6] = ac, bc[:, :6]
        a[n : size - 6, n + 6 :] = np.eye(6 * (d - 1))
        b = np.zeros((size, 6))
        b[size - 6 :] = np.eye(6)
        q = np.zeros((size, size))
        q[:n, :n] = np.diag(state_weights)
    return regulator_solution(a, b, q, r)[1]


class GainSolveError(np.linalg.LinAlgError):
    """The gain system failed after the Riccati equation was solved."""


def regulator_solution(
    a: np.ndarray, b: np.ndarray, q: np.ndarray, r: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the discrete infinite-horizon value matrix and the undelayed feedback gain."""
    p = solve_discrete_are(a, b, q, r)
    try:
        k = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
    except np.linalg.LinAlgError as exc:
        raise GainSolveError(str(exc)) from exc
    return p, k


def predictive_gain(
    ac: np.ndarray, bc: np.ndarray, weights: np.ndarray, costs: np.ndarray, ticks: int,
    extra: int, jacobian: np.ndarray | None,
) -> np.ndarray:
    """Map observations and issued torque history to feedback after the common delay."""
    size = 18 + 4 * extra
    a, b = np.zeros((size, size)), np.zeros((size, 6))
    a[:18, :18] = ac
    b[:18] = bc[:, :6]
    if extra:
        a[:18, 18:22] = b[:18, PROXIMAL]
        b[:18, PROXIMAL] = 0
        a[18:-4, 22:] = np.eye(4 * (extra - 1))
        b[-4:, PROXIMAL] = np.eye(4)
    _, gain = regulator_solution(a, b, np.diag(np.pad(weights, (0, size - 18))), np.diag(costs))
    return predict_stance(ac, bc, gain, ticks, extra, jacobian)


def predict_stance(
    ac: np.ndarray, bc: np.ndarray, gain: np.ndarray, ticks: int, extra: int, jacobian: np.ndarray | None,
) -> np.ndarray:
    """Compose a solved stance gain with the delayed observation and pending command map."""
    size = gain.shape[1]
    # Predict the body from pending commands only. At arrival the last extra
    # proximal requests are still in flight and enter the reduced LQR directly.
    history = np.arange(18, 18 + 6 * (ticks + extra)).reshape(-1, 6)
    predict = np.eye(size, 18 + history.size)
    predict[18:] = 0
    if jacobian is not None:
        for start in (0, 9):
            predict[start:start + 2] = -jacobian @ predict[start + 2:start + 9]
    for j in range(ticks):
        predict[:18] = ac @ predict[:18]
        predict[:18, history[j, PROXIMAL]] += bc[:, PROXIMAL]
        predict[:18, history[j + extra, ANKLES]] += bc[:, ANKLES]
    if extra:
        predict[np.arange(18, size), history[ticks:, PROXIMAL].ravel()] = 1
    return gain @ predict


def stance_geometry(config: RunConfig) -> tuple[float, np.ndarray]:
    """Return gravitational stiffness and mean sole translation per angular displacement."""
    model, data = compile_model(_articulated_xml(_profile(config), config))
    _stance_linearization(model, data, config)
    jac = np.empty((2, 3, 9))
    heights = []
    for i, side in enumerate(("left", "right")):
        mujoco.mj_jacGeom(model, data, jac[i], None, model.geom(side + "_sole").id)
        heights.append(data.xanchor[model.joint(side + "_ankle").id, 2])
    height = data.subtree_com[0, 2] - np.mean(heights)
    stiffness = -model.opt.gravity[2] * model.body_subtreemass[0] * height
    return float(stiffness), jac.mean(axis=0)[[0, 2], 2:]


def stance_design(config: RunConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reference posture, control-period linearization (A, B) and holding torques of the unassisted model."""
    config.validate()
    if config.model != "human":
        raise ValueError("The stance design exists for the articulated model")
    return _stance_linearization(*compile_model(_articulated_xml(_profile(config), config)), config)


def _articulated_xml(profile: Profile, config: RunConfig) -> str:
    """Nine-DoF model of the resolved participant wearing the device."""
    return human_xml(profile, config.timestep_s, config.device_mass_kg, config.bilateral_device_limit_nm)


def _profile(config: RunConfig) -> Profile:
    """Resolve strength scales and participant size; strength limits do not follow body mass."""
    p = PROFILE_SETS[config.parameters][config.profile]
    p = scale_strength(p, config.human_strength * config.mt_scale, config.human_strength * config.mrtd_scale)
    if config.mass_kg is not None:
        p = replace(p, mass_kg=config.mass_kg, height_m=config.height_m)
    return p


def _ankle_torque(config: RunConfig, profile: Profile, angle: float, speed: float) -> float:
    """The pendulum law gives total torque. Each articulated ankle supplies half."""
    if config.model == "human":
        return 0.5 * exo_torque(angle, speed, profile, config.exo, limit_nm=2 * config.bilateral_device_limit_nm)
    return exo_torque(angle, speed, profile, config.exo, limit_nm=config.fixed_device_limit_nm,
                      length_ratio=config.gc_length_ratio)


def _human_feedback(model, data, profile, config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Linearize the settled MuJoCo plant for stance LQR.

    Fixed feedback uses the unassisted plant. Readaptation adds the device
    torque and its local derivatives at the same reference pose.
    """
    reference, ac, bc, feedforward = _stance_linearization(model, data, config)
    n = 2 * model.nv
    if config.human_feedback == "readapted":
        derivative = np.zeros((2, n))
        for i, side in enumerate(["left", "right"]):
            joint = model.joint(side + "_ankle").id
            qi, vi = model.jnt_qposadr[joint], model.jnt_dofadr[joint]
            q = reference[qi]
            feedforward[ANKLES[i]] -= _ankle_torque(config, profile, q, 0)
            for axis, dq, dv in [(qi, 1e-6, 0), (model.nv + vi, 0, 1e-6)]:
                derivative[i, axis] = (
                    _ankle_torque(config, profile, q + dq, dv)
                    - _ankle_torque(config, profile, q - dq, -dv)
                ) / 2e-6
        ac += bc[:, 6:] @ derivative
    return reference, stance_gain(ac, bc), feedforward


def _contact_signals(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[float, float, float]:
    """Measured floor contact normal/friction sums and load-weighted world CoP."""
    force = np.zeros(6)
    total = np.zeros(3)
    weighted_x = 0.0
    floor = model.geom("ground").id
    for i in range(data.ncon):
        contact = data.contact[i]
        if floor not in (contact.geom1, contact.geom2):
            continue
        mujoco.mj_contactForce(model, data, i, force)
        world = contact.frame.reshape(3, 3).T @ force[:3]
        if contact.geom2 == floor:
            world = -world
        total += world
        weighted_x += contact.pos[0] * world[2]
    return float(total[2]), float(total[0]), float(weighted_x / total[2]) if total[2] > 1e-6 else np.nan


def _measured_support(model, data, foot_ids: list[int], friction: float) -> dict[str, float]:
    """Contact signals and margins against the current world x extent of both soles.

    Keys match ground_reaction. An unloaded support has no CoP and scores a -1 m margin.
    """
    normal, tangential, cop = _contact_signals(model, data)
    corners = []
    for geom in foot_ids:
        extent = abs(data.geom_xmat[geom].reshape(3, 3)[0]) @ model.geom_size[geom]
        corners += [data.geom_xpos[geom, 0] - extent, data.geom_xpos[geom, 0] + extent]
    return {
        "normal_n": normal,
        "friction_n": tangential,
        "cop_m": cop,
        "cop_margin_m": min(cop - min(corners), max(corners) - cop) if normal > 1e-6 else -1.0,
        "friction_margin_n": friction * normal - abs(tangential),
    }


def _settling_rate(q: float, velocity: float, torque: float, reference: float, profile: Profile) -> float:
    """Track a slow return velocity after HJB feedback ends, with a 5 ms torque response."""
    speed = np.clip(-4 * (q - reference), -0.008, 0.008)
    desired = -profile.stiffness_nm * np.sin(q) - 25 * profile.inertia_kg_m2 * (velocity - speed)
    return float(np.clip((desired - torque) / 0.005, profile.rate_min_nm_s, profile.rate_max_nm_s))


def _check_supplied_stance(
    config: RunConfig,
    gain: np.ndarray | None,
    preload_nm: float,
    device: DeviceController | None,
    *,
    other_controller: bool,
) -> np.ndarray | None:
    """Check a supplied stance gain, its extra delays and the device preload; return the gain as floats.

    A delay-compensating gain feeds back the d commands still in flight, so its width fixes
    the delay it was designed for. A mismatch would run without error on the wrong history.
    """
    if preload_nm and (
        not np.isfinite(preload_nm) or gain is None or device is None
        or config.device_delay or not config.stance_lean_rad
    ):
        raise ValueError("Preload requires a supplied leaning stance and undelayed external torque")
    proximal_extra, ankle_extra = config.proximal_extra_ticks, config.ankle_extra_ticks
    if proximal_extra and (gain is None or not isinstance(proximal_extra, int) or proximal_extra < 0):
        raise ValueError("Extra proximal delay requires a supplied gain and nonnegative tick count")
    if type(ankle_extra) is not int or ankle_extra not in (0, 1) or (
        ankle_extra and (gain is None or proximal_extra)
    ):
        raise ValueError("One extra ankle tick requires a supplied gain and no extra proximal delay")
    if gain is None:
        return None
    gain = np.asarray(gain, dtype=float)
    if (
        config.model != "human"
        or config.human_feedback != "fixed"
        or other_controller
        or gain.ndim != 2
        or gain.shape[0] != 6
        or gain.shape[1] < 18
        or (gain.shape[1] - 18) % 6
        or not np.isfinite(gain).all()
    ):
        raise ValueError("Supply a finite 6 by (18 + 6d) gain for the fixed bilateral human controller")
    pending_periods, extra = (gain.shape[1] - 18) // 6, proximal_extra + ankle_extra
    if (pending_periods or extra) and not np.isclose(
        config.command_delay_s, (pending_periods - extra) * config.control_period_s, atol=1e-9, rtol=0
    ):
        raise ValueError("The gain's pending-command columns must match the command delay")
    return gain


def run(
    config: RunConfig,
    trajectory: Trajectory | None = None,
    matlab: MatlabController | None = None,
    hjb: HJBPolicy | None = None,
    *,
    device: DeviceController | None = None,
    daphna_target: dict | None = None,
    hjb_switch_s: float | None = None,
    support_accel_m_s2: np.ndarray | None = None,
    fixed_stance_gain: np.ndarray | None = None,
    stance_device_nm: float = 0.0,
) -> Episode:
    """Run an episode with bounded human feedback, offline replay or MATLAB feedback.

    A signed per-ankle static device preload offsets the initial human command for supplied gains.
    Replay and MATLAB outputs specify desired HUMAN ankle torque, not total torque.
    For the human model they require six channels: L hip/knee/ankle, R hip/knee/ankle.
    Human C1/C2 limits are applied after the external controller and logged separately.
    HJB specifies a held torque rate, integrated once per physics step. With hjb_switch_s,
    count down to the switch and then settle near one target without resetting the plant.
    """
    config.validate()
    if support_accel_m_s2 is not None:
        support_accel_m_s2 = np.asarray(support_accel_m_s2, dtype=float)
        steps = round(config.duration_s / config.timestep_s)
        if (
            config.model != "human"
            or support_accel_m_s2.shape != (steps,)
            or not np.isfinite(support_accel_m_s2).all()
        ):
            raise ValueError("Supply one finite anterior support acceleration per bilateral physics step")
    fixed_stance_gain = _check_supplied_stance(
        config, fixed_stance_gain, stance_device_nm, device,
        other_controller=any(item is not None for item in (trajectory, matlab, hjb)),
    )
    proximal_extra, ankle_extra = config.proximal_extra_ticks, config.ankle_extra_ticks
    extra = proximal_extra + ankle_extra
    if daphna_target is not None:
        if config.model != "paper":
            raise ValueError("Daphna target evaluation requires the fixed-foot paper model")
        validate_target(daphna_target)
    if (device is not None) != (config.exo == "external"):
        raise ValueError("External device feedback requires exo='external' and a device controller")
    if device is not None and hjb is not None:
        raise ValueError("HJB policies require a built-in exoskeleton")
    if (
        device is not None
        and config.human_feedback == "readapted"
        and (config.model == "human" or trajectory is not None or matlab is not None)
    ):
        raise ValueError("External torque compensation requires the built-in scalar human PD")
    human_source = None
    if matlab is not None and device is not None:
        source = Path(matlab.engine.which(matlab.function))
        if source.is_file() and source.suffix == ".m":
            human_source = source.read_bytes()
    if sum(item is not None for item in [trajectory, matlab, hjb]) > 1:
        raise ValueError("Choose one external human controller")
    feedback_s = config.duration_s if hjb_switch_s is None else hjb_switch_s
    switch_step = round(feedback_s / config.timestep_s)
    if hjb_switch_s is not None and (
        hjb is None
        or daphna_target is None
        or config.exo != "none"
        or config.command_delay_s != 0
        or not 0 < feedback_s < config.duration_s
        or abs(switch_step * config.timestep_s - feedback_s) > TIME_TOLERANCE_S
        or config.control_period_s != config.timestep_s
    ):
        raise ValueError("Switching requires undelayed, stepwise unassisted HJB and an interior target time")
    if hjb is not None:
        if (
            config.model != "paper"
            or feedback_s - hjb.horizon_s > TIME_TOLERANCE_S
            or hjb.minimum_horizon_s > TIME_TOLERANCE_S
        ):
            raise ValueError(
                "HJB requires the paper model and time coverage from zero through the feedback horizon"
            )
    p = _profile(config)
    if hjb is not None:
        if config.fixed_device_limit_nm != 50 or config.gc_length_ratio != 1 or config.gc_first_order:
            raise ValueError("The HJB contract requires the original device law")
        hjb.validate_plant(p, config.exo)
    xml = (
        _articulated_xml(p, config)
        if config.model == "human"
        else paper_xml(
            p, config.timestep_s, contact=config.model == "contact",
            device_limit_nm=config.fixed_device_limit_nm,
        )
    )
    model, data = compile_model(xml)
    human = config.model == "human"
    channels = 6 if human else 1
    if trajectory is not None:
        if trajectory.values.shape[1] != channels:
            raise ValueError(f"Expected {channels} human torque channels")
        trajectory.sample(0)
        trajectory.sample(config.duration_s - config.timestep_s)
    if human:
        if config.initial_torque_nm != 0:
            raise ValueError("Scalar initial torque is supported only by the paper/contact model")
        if fixed_stance_gain is None:
            reference, gain, feedforward = _human_feedback(model, data, p, config)
        else:
            reference, _, _, feedforward = _stance_linearization(model, data, config)
            if stance_device_nm:
                feedforward[ANKLES] -= stance_device_nm
            gain = fixed_stance_gain
        # Commands sent but not yet applied, as deviations from the holding torques, oldest first.
        sent = deque([np.zeros(6)] * ((gain.shape[1] - 18) // 6))
        if config.initial_posture == "flat_feet":
            _lean_on_flat_feet(model, data, config.lean_rad, config.velocity_rad_s)
        else:
            data.qpos[2] += config.lean_rad
            data.qvel[2] = config.velocity_rad_s
        # A leaning reference starts with the torques that hold it.
        previous = feedforward.copy() if config.stance_lean_rad else np.zeros(6)
        response = (
            -np.expm1(-config.timestep_s / config.proximal_activation_s)
            if config.proximal_activation_s
            else 1.0
        )
        lower, upper = model.actuator_ctrlrange[:6].T.copy()
        # The model's ankle ranges already carry the scaled strength of the profile.
        lower[PROXIMAL] *= config.human_strength * config.mt_scale
        upper[PROXIMAL] *= config.human_strength * config.mt_scale
        if stance_device_nm and (np.any(previous < lower) or np.any(previous > upper)):
            raise ValueError("Preloaded human command exceeds the actuator limits")
        proximal_rate = HIP_KNEE_RATE_NM_S * config.human_strength * config.mrtd_scale
        # Profile limits are bilateral; each ankle takes half.
        rates_lo = np.tile([-proximal_rate, -proximal_rate, p.rate_min_nm_s / 2], 2)
        rates_hi = np.tile([proximal_rate, proximal_rate, p.rate_max_nm_s / 2], 2)
        ankle_joints = [model.joint(f"{side}_ankle").id for side in ["left", "right"]]
    else:
        if config.model == "contact":
            for _ in range(round(0.7 / model.opt.timestep)):
                data.ctrl[:] = 0
                mujoco.mj_step(model, data)
            data.qvel[:] = 0
            data.time = 0
        ankle = model.joint("ankle").id
        qi, vi = model.jnt_qposadr[ankle], model.jnt_dofadr[ankle]
        ankle_joints = [ankle]
        data.qpos[qi], data.qvel[vi] = config.lean_rad, config.velocity_rad_s
        previous = np.array([config.initial_torque_nm], dtype=float)
    mujoco.mj_forward(model, data)
    foot_names = ["left_sole", "right_sole"] if human else ["foot_-1", "foot_1"]
    foot_ids = [model.geom(name).id for name in foot_names]
    body_id = model.body("pelvis" if human else "human").id
    initial_foot_x = data.geom_xpos[foot_ids, 0]  # list indexing copies, so this stays at t=0
    steps = round(config.duration_s / config.timestep_s)
    stride = round(config.control_period_s / config.timestep_s)
    device_stride = round(config.device_period / config.timestep_s)
    raw, applied_exo = previous.copy(), np.zeros(2 if human else 1)
    held_rate = 0.0
    pending_commands = deque()
    delay_steps = round(config.command_delay_s / config.timestep_s)
    if ankle_extra:
        # Track the source of the ankle slots even when consecutive requests equal the static torque.
        sent_steps = deque([-1] * len(sent), maxlen=len(sent))
        ankle_source = np.full(steps, -1, dtype=int)
    device_delay_steps = round(config.device_delay / config.timestep_s)
    # The approximation samples at actuation, with no second transport delay.
    first_sample = device_delay_steps if config.gc_first_order else 0
    transport_steps = device_delay_steps - first_sample
    device_queue = deque()
    q_indices = model.jnt_qposadr[ankle_joints]
    v_indices = model.jnt_dofadr[ankle_joints]
    device_lo, device_hi = model.actuator_ctrlrange[channels:].T
    requested_exo = applied_exo.copy()
    device_sample_time = device_request_time = -1.0
    sample_time = -1.0
    initial_state = np.r_[data.qpos, data.qvel].copy()
    records: dict[str, list] = {
        name: []
        for name in [
            "time_s",
            "qpos",
            "qvel",
            "human_raw_nm",
            "human_applied_nm",
            "exo_applied_nm",
            "exo_requested_nm",
            "device_request_time_s",
            "device_sample_time_s",
            "lean_rad",
            "velocity_rad_s",
            "human_torque_nm",
            "exo_torque_nm",
            "com_x_m",
            "com_z_m",
            "normal_n",
            "friction_n",
            "cop_m",
            "cop_margin_m",
            "friction_margin_n",
            "push_n",
            "foot_pitch_rad",
            "foot_slide_m",
            "command_sample_time_s",
            "command_age_s",
        ]
    }
    if hjb is not None:
        records["human_rate_command_nm_s"] = []
        records["human_rate_applied_nm_s"] = []
    latencies = []
    device_latencies = []
    profile_fields = dict(asdict(p), stiffness_nm=p.stiffness_nm)
    start = perf_counter()
    for step in range(steps):
        q, velocity = (data.qpos[2], data.qvel[2]) if human else (data.qpos[qi], data.qvel[vi])
        time_s = step * config.timestep_s
        if step >= first_sample and (step - first_sample) % device_stride == 0:
            tick = perf_counter()
            angles, speeds = data.qpos[q_indices], data.qvel[v_indices]
            if device is None:
                if config.gc_first_order:
                    angles = angles - config.device_delay * speeds
                requested_exo = np.array([
                    _ankle_torque(config, p, angle, speed)
                    for angle, speed in zip(angles, speeds, strict=True)
                ])
            else:
                observation = None
                if device.with_observation:
                    # Forces are from the previous recorded step, before this request can affect them.
                    observation = dict(
                        profile=profile_fields.copy(),
                        human_ankle_nm=previous[ANKLES] if human else previous.copy(),
                        contact_time_s=records["time_s"][-1] if step else -1.0,
                        normal_n=records["normal_n"][-1] if step else np.nan,
                        friction_n=records["friction_n"][-1] if step else np.nan,
                        cop_m=records["cop_m"][-1] if step else np.nan,
                    )
                requested_exo = device.torque(time_s, angles, speeds, step == 0, observation)
            device_request_time = time_s
            device_queue.append(
                (step + transport_steps, time_s, np.clip(requested_exo, device_lo, device_hi))
            )
            device_latencies.append(perf_counter() - tick)
        if step % stride == 0:
            tick = perf_counter()
            if hjb is not None:
                if step < switch_step:
                    requested_rate = hjb.rate(feedback_s - time_s, q, velocity, previous[0], p)
                else:
                    if step == switch_step:
                        toe = daphna_target["toeEq"][0]
                        width = daphna_target["thetaToeRange"]
                        near_toe = abs(q + np.pi / 2 - toe) <= width
                        settling_q = toe - np.pi / 2 - width / 2 if near_toe else 0.0
                    requested_rate = _settling_rate(q, velocity, previous[0], settling_q, p)
            elif trajectory is not None:
                requested = trajectory.sample(time_s)
            elif matlab is not None:
                state = np.r_[data.qpos, data.qvel, previous] if human else np.r_[q, velocity, previous]
                requested = matlab.sample(time_s, state)
            elif human:
                requested = feedforward - gain @ np.concatenate([data.qpos - reference, data.qvel, *sent])
                if sent:
                    # Limit each new request against its predecessor before mixing the two transport delays.
                    last = sent[-1] + feedforward
                    requested = np.clip(
                        requested,
                        np.maximum(lower, last + rates_lo * config.control_period_s),
                        np.minimum(upper, last + rates_hi * config.control_period_s),
                    )
                    issued = requested - feedforward
                    if proximal_extra:
                        requested[PROXIMAL] = feedforward[PROXIMAL] + sent[-extra][PROXIMAL]
                    elif ankle_extra:
                        requested[ANKLES] = feedforward[ANKLES] + sent[-extra][ANKLES]
                        arrival = step + delay_steps
                        ankle_source[arrival:arrival + stride] = sent_steps[-extra]
                        sent_steps.append(step)
                    sent.popleft()
                    sent.append(issued)
            else:
                # Compensate the latest request, which may still be in the delay queue.
                total_desired = (
                    -1.8 * p.stiffness_nm * q - 0.8 * np.sqrt(p.inertia_kg_m2 * p.stiffness_nm) * velocity
                )
                compensation = (
                    0
                    if config.human_feedback == "fixed"
                    else float(np.clip(requested_exo, device_lo, device_hi)[0])
                )
                requested = np.array([total_desired - compensation])
            pending_commands.append(
                (step + delay_steps, time_s, requested_rate if hjb is not None else requested.copy())
            )
            latencies.append(perf_counter() - tick)
        while pending_commands and pending_commands[0][0] <= step:
            _, sample_time, command = pending_commands.popleft()
            if hjb is not None:
                held_rate = command
            else:
                raw = command
        while device_queue and device_queue[0][0] <= step:
            _, device_sample_time, applied_exo = device_queue.popleft()
        if step == 0 and stance_device_nm and not np.all(applied_exo == stance_device_nm):
            raise ValueError("Initial device torque disagrees with the static preload")
        if hjb is None:
            if human:
                target = raw
                if config.proximal_activation_s:
                    target = raw.copy()
                    target[PROXIMAL] = previous[PROXIMAL] + response * (raw[PROXIMAL] - previous[PROXIMAL])
                previous = np.clip(
                    target,
                    np.maximum(lower, previous + rates_lo * config.timestep_s),
                    np.minimum(upper, previous + rates_hi * config.timestep_s),
                )
            else:
                previous[0] = limit_human(float(raw[0]), previous[0], config.timestep_s, p)
        if human:
            data.ctrl[:6], data.ctrl[6:] = previous, applied_exo
        else:
            data.ctrl[:] = [previous[0], applied_exo[0]]
        if hjb is not None:
            # Torque is a state: tau(t) is applied above, then advanced with the held rate.
            next_raw = previous[0] + held_rate * config.timestep_s
            next_torque = limit_human(next_raw, previous[0], config.timestep_s, p)
        data.xfrc_applied[:] = 0
        push = 0.0
        if support_accel_m_s2 is not None:
            # Translating, nonrotating platform frame: inertial load acts at each body COM.
            data.xfrc_applied[:, 0] = -model.body_mass * support_accel_m_s2[step]
        if human and config.push_start_s <= time_s < config.push_start_s + config.push_duration_s:
            push = config.push_n
            data.xfrc_applied[model.body("trunk").id, 0] += push
        mujoco.mj_forward(model, data)
        if config.model == "paper":
            grf = ground_reaction(q, velocity, float(previous.sum() + applied_exo.sum()), p)
        else:
            grf = _measured_support(model, data, foot_ids, p.friction)
        com = data.subtree_com[body_id]
        foot_rotations = data.geom_xmat[foot_ids].reshape(-1, 3, 3)
        foot_pitch = max(abs(np.arctan2(rotation[0, 2], rotation[2, 2])) for rotation in foot_rotations)
        foot_slide = max(abs(data.geom_xpos[foot_ids, 0] - initial_foot_x))
        row = dict(
            foot_pitch_rad=foot_pitch,
            foot_slide_m=foot_slide,
            time_s=time_s,
            command_sample_time_s=sample_time,
            command_age_s=time_s - sample_time if sample_time >= 0 else 0,
            qpos=data.qpos.copy(),
            qvel=data.qvel.copy(),
            human_raw_nm=raw.copy(),
            human_applied_nm=previous.copy(),
            exo_applied_nm=data.actuator_force[channels:].copy(),
            exo_requested_nm=requested_exo.copy(),
            device_request_time_s=device_request_time,
            device_sample_time_s=device_sample_time,
            lean_rad=q,
            velocity_rad_s=velocity,
            human_torque_nm=float(previous[ANKLES].sum() if human else previous[0]),
            exo_torque_nm=float(applied_exo.sum()),
            com_x_m=com[0],
            com_z_m=com[2],
            push_n=push,
            **grf,
        )
        if hjb is not None:
            row["human_rate_command_nm_s"] = held_rate
            row["human_rate_applied_nm_s"] = (next_torque - previous[0]) / config.timestep_s
        for name in records:
            records[name].append(row[name])
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all() or np.any(data.warning.number):
            raise RuntimeError(f"MuJoCo numerical failure at step {step}")
        if hjb is not None:
            raw[0], previous[0] = next_raw, next_torque
    elapsed = perf_counter() - start
    arrays = {key: np.asarray(value) for key, value in records.items()}
    controller_source = None
    if hjb is not None:
        controller = "hjb"
        controller_source = {"file": str(hjb.path)}
    elif matlab is not None:
        controller = "matlab"
        controller_source = {"function": matlab.function, "directory": str(matlab.directory)}
    elif trajectory is not None:
        controller = "replay"
        controller_source = {"interpolation": trajectory.interpolation, "outside": trajectory.outside}
    elif human:
        controller = "stance_lqr"
    else:
        controller = "fixed_pd" if config.human_feedback == "fixed" else "adaptive_pd"
    metrics = {
        "model": config.model,
        "profile": p.name,
        "exo": config.exo,
        "controller": controller,
        **standing_recovery(arrays, config.duration_s, config.model),
        "device_source": device.identity() if device else None,
        "device_channels": ["left", "right"] if human else ["equivalent"],
        "device_delay_s": config.device_delay,
        "device_period_s": config.device_period,
        "device_calls": len(device_latencies),
        "device_max_us": max(device_latencies) * 1e6 if device_latencies else None,
        "device_deadline_misses": int(np.sum(np.asarray(device_latencies) > config.device_period)),
        "matlab_release": matlab.release if matlab is not None else device.matlab_release if device else None,
        "max_abs_lean_rad": float(max(abs(arrays["lean_rad"]))),
        "final_lean_rad": float(data.qpos[2] if human else data.qpos[qi]),
        "final_velocity_rad_s": float(data.qvel[2] if human else data.qvel[vi]),
        "final_human_torque_nm": float(previous[ANKLES].sum() if human else previous[0]),
        # Device torque held over the last step, before the next controller update.
        "final_exo_torque_nm": float(applied_exo.sum()),
        "human_torque_rms_nm": float(np.sqrt(np.mean(arrays["human_applied_nm"] ** 2))),
        "control_calls": len(latencies),
        "control_p50_us": float(np.median(latencies) * 1e6),
        "control_p99_us": float(np.percentile(latencies, 99) * 1e6),
        "control_max_us": float(np.max(latencies) * 1e6),
        "control_deadline_misses": int(np.sum(np.asarray(latencies) > config.control_period_s)),
        # Zero-based control-call index and duration of the slowest calls, to locate any misses.
        "control_slowest_calls_us": [
            [int(i), float(latencies[i] * 1e6)] for i in np.argsort(latencies)[::-1][:5]
        ],
        "wall_s": elapsed,
        "simulated_s_per_wall_s": config.duration_s / elapsed,
        "physics_hz": 1 / config.timestep_s,
        "control_hz": 1 / config.control_period_s,
        "command_delay_s": config.command_delay_s,
        "control_deadline_miss_fraction": float(np.mean(np.asarray(latencies) > config.control_period_s)),
        "initial_state": initial_state.tolist(),
        "human_feedback": config.human_feedback,
        "feedback_gain": gain.tolist() if human and not (trajectory or matlab) else None,
        "feedback_reference": reference.tolist() if human else None,
        "feedback_design_timestep_s": config.control_period_s / _design_steps(config) if human else None,
        "max_foot_pitch_rad": float(max(arrays["foot_pitch_rad"])),
        "max_foot_slide_m": float(max(arrays["foot_slide_m"])),
        "human_clipped_fraction": float(
            np.mean(np.any(abs(arrays["human_raw_nm"] - arrays["human_applied_nm"]) > 1e-9, axis=1))
        ),
        "total_mass_kg": float(sum(model.body_mass)),
        "effective_profile": asdict(p),
        "controller_source": controller_source,
        "scope": "controller-specific rollout; not an HJB stabilizable region",
    }
    if support_accel_m_s2 is not None:
        arrays["support_accel_m_s2"] = support_accel_m_s2.copy()
        metrics["frame"] = "translating_support"
    if hjb_switch_s is not None:
        metrics.update(hjb_switch_s=hjb_switch_s, settling_lean_rad=settling_q)
    if fixed_stance_gain is not None:
        metrics["supplied_stance_gain"] = True
        if stance_device_nm:
            metrics["stance_device_nm"] = stance_device_nm
    if ankle_extra:
        metrics["controller"] = "direct_ankle_hip"
        metrics["proximal_delay_s"] = config.command_delay_s
        metrics["ankle_delay_s"] = config.command_delay_s + config.control_period_s
        arrays["ankle_source_step"] = ankle_source
    if daphna_target is not None:
        metrics["daphna"] = dict(target=daphna_target, **daphna_recovery(metrics, daphna_target, p))
    samples = {"time_s": trajectory.time_s, "torque_nm": trajectory.values} if trajectory else None
    if human_source is not None:
        metrics["human_source"] = {"file": source.name}
    return Episode(
        config, xml, arrays, metrics, samples, device.source_bytes if device else None, human_source
    )


def replay(directory: Path, *, atol: float = 1e-10, rtol: float = 0.0) -> bool:
    """Re-execute a saved external-device episode with its saved controller source and compare the signals."""
    if not (0 <= atol < np.inf and 0 <= rtol < np.inf):
        raise ValueError("Replay tolerances must be finite and nonnegative")
    settings = json.loads((directory / "config.json").read_text())
    # Earlier recordings stored a mass for pendulums even though the model never used it.
    if settings["model"] != "human":
        settings.pop("device_mass_kg", None)
    config = RunConfig(**settings)
    metrics = json.loads((directory / "metrics.json").read_text())
    identity = metrics["device_source"]
    if not identity or config.exo != "external":
        raise ValueError("Choose the saved external device episode")
    source = directory / "device" / Path(identity["file"]).name
    human = nullcontext()
    if metrics["controller"] == "matlab":
        if "human_source" not in metrics:
            raise ValueError("This episode needs its original online MATLAB human controller")
        human_id = metrics["human_source"]
        human_path = directory / "human" / Path(human_id["file"]).name
        human = MatlabController(human_path.stem, human_path.parent, 6 if config.model == "human" else 1)
    trajectory = None
    if metrics["controller"] == "replay":
        with np.load(directory / "controller_samples.npz") as samples:
            trajectory = Trajectory(samples["time_s"], samples["torque_nm"], **metrics["controller_source"])
    with np.load(directory / "episode.npz") as saved:
        support = saved.get("support_accel_m_s2")
    with open_device(source) as device, human as human_controller:
        episode = run(
            config,
            trajectory,
            matlab=human_controller,
            device=device,
            support_accel_m_s2=support,
            stance_device_nm=metrics.get("stance_device_nm", 0.0),
            fixed_stance_gain=metrics["feedback_gain"] if metrics.get("supplied_stance_gain") else None,
            daphna_target=metrics.get("daphna", {}).get("target"),
        )
    with np.load(directory / "episode.npz") as expected:
        # A match covers every signal, so an incomplete recording cannot pass on the ones it still has.
        if unmatched := set(expected.files) ^ set(episode.arrays):
            raise ValueError(f"Saved and replayed signal sets differ: {sorted(unmatched)}")
        for name in expected.files:
            if name == "time_s" or name.endswith(("_time_s", "_age_s")):
                np.testing.assert_array_equal(episode.arrays[name], expected[name], err_msg=name)
            else:
                np.testing.assert_allclose(
                    episode.arrays[name], expected[name], rtol=rtol, atol=atol, err_msg=name
                )
    for key in ("recovered", "stable_final_window", "first_contact_violation_s"):
        if episode.metrics[key] != metrics[key]:
            raise AssertionError(f"Replay outcome changed: {key}")
    if "daphna" in metrics:
        for key in ("target_reached", "contact_valid", "valid_target_reach"):
            if episode.metrics["daphna"][key] != metrics["daphna"][key]:
                raise AssertionError(f"Daphna outcome changed: {key}")
    return episode.metrics["recovered"]
