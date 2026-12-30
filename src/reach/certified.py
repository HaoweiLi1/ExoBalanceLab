"""Certified fixed-time reachability of the lifted ankle pendulum, without HJB.

A state (theta, speed) is certified when a quintic B-spline theta(t) reaches a target
equilibrium at exactly T with every model constraint satisfied in continuous time.
Human torque and torque rate follow from inverse dynamics, so the human starts at
whatever admissible torque the trajectory needs (the published regions are projected
over initial torque in the same way). Certified states are a subset of the true
fixed-endpoint backward reachable set; an uncertified state is undecided.
"""

from dataclasses import dataclass, replace
from math import comb

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import BSpline, PPoly
from scipy.io import loadmat
from scipy.linalg import null_space
from scipy.optimize import brentq, minimize

G, DAMP = 9.8, 0.001
THETA_RANGE, SPEED_RANGE = (0.65, 1.8), (-0.5, 2.85)  # positive-velocity computation domain
# Angle and speed domains of the published half-grids; the scanned speeds lie on the named side of zero.
DOMAINS = {"forward": (THETA_RANGE, SPEED_RANGE), "backward": ((1.51, 2.56), (-2.85, 0.5))}
INTERIOR_KNOTS = (0.07, 0.16, 0.28, 0.43, 0.62, 0.85, 1.1, 1.4, 1.6)
DEGREE = 5


class DeviceLaw:
    """A memoryless, time-invariant device torque f(theta, speed), before the device saturates.

    theta is the certifier's absolute ankle angle (pi/2 upright, larger toward the toes) and speed
    its rate. f is the equivalent bilateral ankle torque in Nm with the platform's sign, so
    f(theta, speed) is what a platform device requests at lean theta - pi/2. The device applies
    f clipped to +/- limit. The certificate also needs bounds over the case domain on |f_q|,
    |f_v|, |f_qq|, |f_qv| and |f_vv| (q the angle, v the speed). Analytic bounds keep every
    certificate rigorous; sampled bounds (bounds_source says which) make it conditional on them.
    """

    name = "device"
    limit = 50.0
    bounds = (0.0, 0.0, 0.0, 0.0, 0.0)
    bounds_source = "analytic"

    def torque(self, q, v):
        raise NotImplementedError

    def gradient(self, q, v):
        """(df/dtheta, df/dspeed), broadcast to the shape of the inputs."""
        raise NotImplementedError

    def describe(self):
        return dict(
            name=self.name,
            limit_nm=float(self.limit),
            derivative_bounds=dict(zip(("f_q", "f_v", "f_qq", "f_qv", "f_vv"), map(float, self.bounds))),
            bounds_source=self.bounds_source,
        )


class GravityLaw(DeviceLaw):
    """Gravity compensation through the general device-law path; the built-in path is case.pd == ()."""

    def __init__(self, mgl, limit=50.0):
        self.name, self.mgl, self.limit = "gravity compensation", float(mgl), float(limit)
        self.bounds = (self.mgl, 0.0, self.mgl, 0.0, 0.0)

    def torque(self, q, v):
        return self.mgl * np.cos(q) + 0.0 * np.asarray(v)

    def gradient(self, q, v):
        q, v = np.broadcast_arrays(np.asarray(q, float), np.asarray(v, float))
        return -self.mgl * np.sin(q), np.zeros_like(v)


class PDLaw(DeviceLaw):
    """Saturated PD about upright through the general device-law path."""

    def __init__(self, kp, kd, limit=50.0):
        self.name, self.kp, self.kd, self.limit = "PD", float(kp), float(kd), float(limit)
        self.bounds = (abs(self.kp), abs(self.kd), 0.0, 0.0, 0.0)

    def torque(self, q, v):
        return self.kp * (np.pi / 2 - np.asarray(q)) - self.kd * np.asarray(v)

    def gradient(self, q, v):
        q, v = np.broadcast_arrays(np.asarray(q, float), np.asarray(v, float))
        return np.full(q.shape, -self.kp), np.full(v.shape, -self.kd)


class TabulatedLaw(DeviceLaw):
    """A device law sampled on a grid and interpolated by a bicubic spline.

    Any memoryless device function, Python or MATLAB, enters the certifier this way: the
    certificate then holds for the interpolant, whose derivative bounds are sampled on a grid
    three times finer than the table and enlarged by SAFETY. The interpolation error against the
    original function is the caller's to measure and report.
    """

    SAFETY = 1.25

    def __init__(self, name, thetas, speeds, values, limit=50.0, source="table"):
        from scipy.interpolate import RectBivariateSpline

        self.name, self.limit, self.source = name, float(limit), source
        self.thetas, self.speeds = np.asarray(thetas, float), np.asarray(speeds, float)
        self.values = np.asarray(values, float)
        self.spline = RectBivariateSpline(self.thetas, self.speeds, self.values, kx=3, ky=3, s=0)
        fine_q = np.linspace(self.thetas[0], self.thetas[-1], 3 * len(self.thetas))
        fine_v = np.linspace(self.speeds[0], self.speeds[-1], 3 * len(self.speeds))
        peaks = [
            float(np.max(abs(self.spline(fine_q, fine_v, dx=dx, dy=dy))))
            for dx, dy in ((1, 0), (0, 1), (2, 0), (1, 1), (0, 2))
        ]
        self.bounds = tuple(self.SAFETY * p for p in peaks)
        self.bounds_source = f"sampled from the interpolant, x{self.SAFETY}"

    def covers(self, theta_range, speed_range):
        return (
            self.thetas[0] <= theta_range[0]
            and theta_range[1] <= self.thetas[-1]
            and self.speeds[0] <= speed_range[0]
            and speed_range[1] <= self.speeds[-1]
        )

    def torque(self, q, v):
        q, v = np.broadcast_arrays(np.asarray(q, float), np.asarray(v, float))
        return self.spline.ev(q, v)

    def gradient(self, q, v):
        q, v = np.broadcast_arrays(np.asarray(q, float), np.asarray(v, float))
        return self.spline.ev(q, v, dx=1), self.spline.ev(q, v, dy=1)

    def describe(self):
        return dict(
            super().describe(),
            source=self.source,
            table=dict(
                theta_rad=[float(self.thetas[0]), float(self.thetas[-1]), len(self.thetas)],
                speed_rad_s=[float(self.speeds[0]), float(self.speeds[-1]), len(self.speeds)],
            ),
        )


@dataclass(frozen=True)
class Case:
    """One population and assistance condition in the authors' parameterization."""

    mass: float
    height: float
    tau: tuple
    rate: tuple
    motor_limit: float  # 0 without assistance; otherwise the device's torque saturation
    targets: tuple  # (theta, torque, theta half-width, speed half-width, torque half-width)
    horizon: float = 1.8
    theta_range: tuple = THETA_RANGE
    speed_range: tuple = SPEED_RANGE
    pd: tuple = ()  # (Kp, Kd) of a saturated PD device; empty selects gravity compensation
    law: object = None  # a DeviceLaw; when set it replaces gravity compensation and PD

    def with_law(self, law, targets):
        """The same human and domain under a general device law with the given terminal boxes."""
        return replace(self, motor_limit=float(law.limit), pd=(), law=law, targets=targets)

    @classmethod
    def load(cls, solve_dir, horizon=1.8, direction="forward"):
        model = loadmat(f"{solve_dir}/source_model.mat", simplify_cells=True)["model"]
        params = loadmat(f"{solve_dir}/source_target.mat", simplify_cells=True)["problemParams"]
        exo, sets = params["exoParams"], params["targetSets"]
        assert params["alphaMT"] == params["alphaRTD"] == 1
        pd = (float(exo["Kp"]), float(exo["Kd"])) if exo["Kp"] else ()
        assert exo["muGrav"] in (0, 1) and not (pd and exo["muGrav"]) and (pd or exo["Kd"] == 0)
        assisted = exo["muGrav"] == 1 or bool(pd)
        # The released assisted entry overrides the ankle torque half-width with 1 Nm.
        ankle_torque = 1.0 if assisted else float(sets["torqueAnkRange"])
        targets = (
            (
                float(sets["ankleEq"][0]),
                float(sets["ankleEq"][2]),
                float(sets["thetaAnkRange"]),
                0.01,
                ankle_torque,
            ),
            (
                float(sets["toeEq"][0]),
                float(sets["toeEq"][2]),
                float(sets["thetaToeRange"]),
                0.01,
                float(sets["torqueToeRange"]),
            ),
        )
        return cls(
            float(model["m"]),
            float(model["h"]),
            (float(model["tauMin"]), float(model["tauMax"])),
            (float(model["uMin"]), float(model["uMax"])),
            float(exo["motorLim"]) if assisted else 0.0,
            targets,
            horizon,
            *DOMAINS[direction],
            pd,
        )

    @property
    def geometry(self):
        length, foot = 0.575 * self.height, 0.152 * self.height
        foot_mass = 2 * 0.0145 * self.mass
        body = self.mass - foot_mass
        ankle = 0.19 * foot
        return dict(
            length=length,
            foot=foot,
            foot_mass=foot_mass,
            body=body,
            ankle=ankle,
            height=0.039 * self.height,
            offset=foot / 2 - ankle,
            inertia=body * length**2,
            mgl=body * G * length,
        )


def law_targets(reference, law):
    """Terminal boxes for a device law: an assisted reference's widths around the law's equilibria.

    The centres follow the authors' generator for assisted targets (upright, and the reference's
    toe angle), each with the human torque that holds the pendulum at rest against the clipped
    device. Widths, including the assisted entry's 1 Nm ankle torque width, are the reference's.
    """
    mgl = reference.geometry["mgl"]
    boxes = []
    for theta, _, width, speed, torque in reference.targets:
        held = mgl * np.cos(theta) - float(np.clip(law.torque(theta, 0.0), -law.limit, law.limit))
        if not reference.tau[0] < held < reference.tau[1]:
            raise ValueError(f"the human cannot hold {theta:.4f} rad against this device ({held:.1f} Nm)")
        boxes.append((theta, held, width, speed, torque))
    return tuple(boxes)


def spline_space(horizon, interior=INTERIOR_KNOTS, multiplicity=1):
    """Quintic splines; multiplicity 3 keeps acceleration continuous and lets jerk jump at each knot.

    Torque rate is the model's control input, so it may be discontinuous. Simple knots
    force a continuous jerk, which excludes rate jumps where the device saturates.
    """
    inner = np.repeat(np.asarray(interior) * horizon / 1.8, multiplicity)
    knots = np.r_[np.zeros(DEGREE + 1), inner, np.full(DEGREE + 1, horizon)]
    basis = BSpline(knots, np.eye(len(knots) - DEGREE - 1), DEGREE)
    end = np.stack([basis(0), basis(0, nu=1), basis(horizon), basis(horizon, nu=1), basis(horizon, nu=2)])
    return knots, basis, end, null_space(end)


def command(case, q, v):
    """Device torque before saturation: a general law, gravity compensation, or PD about upright."""
    if case.law is not None:
        return case.law.torque(q, v)
    if case.pd:
        return case.pd[0] * (np.pi / 2 - q) - case.pd[1] * v
    return case.geometry["mgl"] * np.cos(q)


def signals(case, state):
    """Human torque, both candidate torque rates, the assistance switch function and margins."""
    q, v, a, j = state
    geo = case.geometry
    gravity = geo["mgl"] * np.cos(q)
    total = geo["inertia"] * a + gravity + DAMP * v  # ankle torque from human plus device
    wanted = command(case, q, v)
    device = np.clip(wanted, -case.motor_limit, case.motor_limit)
    tau = total - device
    rate_saturated = geo["inertia"] * j - geo["mgl"] * np.sin(q) * v + DAMP * a
    if case.law is not None:  # the unsaturated device torque changes at f_q*v + f_v*a
        f_q, f_v = case.law.gradient(q, v)
        rate_linear = rate_saturated - f_q * v - f_v * a
    elif case.pd:  # the unsaturated device torque changes at -Kp*v - Kd*a
        rate_linear = rate_saturated + case.pd[0] * v + case.pd[1] * a
    else:
        rate_linear = geo["inertia"] * j + DAMP * a  # device exactly cancels gravity
    switch = abs(wanted) - case.motor_limit  # positive where the device is saturated
    effective = total - DAMP * v
    acc = (effective - gravity) / geo["inertia"]
    fx = -geo["body"] * geo["length"] * (np.sin(q) * acc + np.cos(q) * v**2)
    fz = case.mass * G + geo["body"] * geo["length"] * (np.cos(q) * acc - np.sin(q) * v**2)
    foot_weight = geo["offset"] * geo["foot_mass"] * G
    heel = geo["ankle"] * fz + geo["height"] * fx + foot_weight - effective
    toe = effective + (geo["foot"] - geo["ankle"]) * fz - foot_weight - geo["height"] * fx
    weight = geo["body"] * G
    fixed = np.array(
        [
            q - case.theta_range[0],
            case.theta_range[1] - q,
            v - case.speed_range[0],
            case.speed_range[1] - v,
            (tau - case.tau[0]) / 200,
            (case.tau[1] - tau) / 200,
            np.minimum(heel, toe) / 100,
            fz / weight,
            np.minimum(fz + fx, fz - fx) / weight,
        ]
    )

    def rate_margins(rate):
        return np.array([(rate - case.rate[0]) / 1000, (case.rate[1] - rate) / 1000])

    return tau, rate_saturated, rate_linear, switch, fixed, rate_margins


def margins(case, state):
    """Pointwise margins using the torque-rate branch that applies at each sample."""
    _, saturated, linear, switch, fixed, rate_margins = signals(case, state)
    rate = np.where(switch >= 0, saturated, linear) if case.motor_limit else saturated
    return np.vstack([fixed, rate_margins(rate)])


def derivative_bounds(coefficients, knots):
    """Upper bounds on |theta'|, |theta''|, |theta'''| and |theta''''| over [0, T]."""
    pieces = PPoly.from_spline((knots, coefficients, DEGREE))
    span = np.diff(pieces.x)

    def bound(order):
        # Bernstein coefficients on each polynomial piece enclose its values (convex hull).
        ascending = pieces.derivative(order).c[::-1]
        degree = ascending.shape[0] - 1
        scaled = ascending * span[None, :] ** np.arange(degree + 1)[:, None]
        convert = np.array(
            [
                [comb(m, k) / comb(degree, k) if k <= m else 0.0 for k in range(degree + 1)]
                for m in range(degree + 1)
            ]
        )
        return float(np.max(abs(convert @ scaled)[:, span > 0]))

    return tuple(bound(n) for n in (1, 2, 3, 4))


def lipschitz(case, coefficients, knots):
    """Bounds on the time derivative of every margin from spline control coefficients."""
    geo = case.geometry
    v, a, j, snap = derivative_bounds(coefficients, knots)
    tau = geo["inertia"] * j + geo["mgl"] * v + DAMP * a
    rate = geo["inertia"] * snap + geo["mgl"] * (v * v + a) + DAMP * j
    force = geo["body"] * geo["length"] * (v**3 + 3 * v * a + j)
    cop = (max(geo["ankle"], geo["foot"] - geo["ankle"]) + geo["height"]) * force + tau
    weight = geo["body"] * G
    switch, switch_slope = geo["mgl"] * v, geo["mgl"] * (v * v + a)
    if case.law is not None:
        f_q, f_v, f_qq, f_qv, f_vv = case.law.bounds
        curvature = f_qq * v * v + 2 * f_qv * v * a + f_vv * a * a  # bounds |d2f/dt2| with the next terms
        tau += f_q * v + f_v * a
        rate += curvature + f_q * a + f_v * j
        switch, switch_slope = f_q * v + f_v * a, curvature + f_q * a + f_v * j
    elif case.pd:
        kp, kd = case.pd
        tau += kp * v + kd * a  # the human torque also follows the unsaturated PD torque
        rate += kp * a + kd * j
        switch, switch_slope = kp * v + kd * a, kp * a + kd * j
    fixed = np.array([v, v, a, a, tau / 200, tau / 200, cop / 100, force / weight, 2 * force / weight])
    return fixed, rate / 1000, switch, switch_slope


SWITCH_WINDOW = 1e-9  # s; the largest gap allowed between a switching knot and the true crossing


def switch_penalty(case, coefficients, knots, crossings, lower):
    """Margin lost because the device switches near, not exactly at, each switching knot.

    In floating point the command at a switching knot misses the limit by some |s0| > 0. The true
    crossing then lies within eta = |s0| / m of the knot, where m bounds the switch function's
    slope from below. Outside these windows the branch that certificate() checks is the one
    the device actually takes. Inside them, the torque rate that the spline needs belongs to the
    other branch and may exceed its limits. The human instead uses that rate clipped to its
    limits inside the windows. Afterwards the human closes the torque gap at rho Nm/s, a
    thousandth of the certified rate slack, so every rate stays admissible. The torque gap is
    at most dtau, and it lasts at most sum(2 eta) + dtau / rho. Gronwall's inequality in
    the norm max(lambda |dq|, |dv|) bounds the state deviation that results. That deviation is
    taken off every pointwise margin through Lipschitz bounds of the margins in (q, v, tau).
    Returns (penalty in margin units, bound on |dq|, |dv| and |dtau|), or None when some
    window is not established.
    """
    geo = case.geometry
    s = BSpline(knots, coefficients, DEGREE)
    v_max, a_max, j_max, _ = derivative_bounds(coefficients, knots)
    _, _, _, slope_lip = lipschitz(case, coefficients, knots)
    general = case.law is not None
    # Device Lipschitz constants in q and v.
    kp, kd = case.law.bounds[:2] if general else case.pd if case.pd else (geo["mgl"], 0.0)
    inertia, mgl = geo["inertia"], geo["mgl"]
    # Either branch of the needed rate, bounded over the whole trajectory.
    device_rate = kp * v_max + kd * a_max if case.pd or general else 0.0
    needed = inertia * j_max + mgl * v_max + DAMP * a_max + device_rate
    excess = needed + max(abs(r) for r in case.rate)
    widths = []
    for t in crossings:
        q, v, a = (float(s(t, nu=n)) for n in range(3))
        s0 = abs(abs(command(case, q, v)) - case.motor_limit)
        if general:
            f_q, f_v = case.law.gradient(q, v)
            slope = abs(float(f_q) * v + float(f_v) * a)
        else:
            slope = abs(case.pd[0] * v + case.pd[1] * a) if case.pd else abs(mgl * np.sin(q) * v)
        floor = slope - slope_lip * SWITCH_WINDOW
        if floor <= 0 or s0 > floor * SWITCH_WINDOW:
            return None
        widths.append(2 * s0 / floor)
    gap = excess * sum(widths)  # Nm
    rho = lower  # Nm/s: 1e-3 of the rate slack, since rate margins are in units of 1000 Nm/s
    duration = min(case.horizon, sum(widths) + gap / rho)
    lq, lv = (mgl + kp) / inertia, (DAMP + kd) / inertia
    lam = np.sqrt(lq)
    norm = np.exp((lam + lv) * case.horizon) * gap * duration / inertia
    dq, dv, dtau = norm / lam, norm, gap
    dacc = (dtau + (mgl + kp) * dq + (DAMP + kd) * dv) / inertia
    dforce = (
        geo["body"] * geo["length"] * ((a_max + dacc + (v_max + dv) ** 2) * dq + dacc + 2 * (v_max + dv) * dv)
    )
    deffective = dtau + kp * dq + (kd + DAMP) * dv
    lever = max(geo["ankle"], geo["foot"] - geo["ankle"]) + geo["height"]
    weight = geo["body"] * G
    penalty = max(dq, dv, dtau / 200, (lever * dforce + deffective) / 100, 2 * dforce / weight)
    return penalty, max(dq, dv, dtau)


def certificate(case, coefficients, knots):
    """Positive lower bound of all margins over [0, T], or -1 when it cannot be established."""
    fixed_lip, rate_lip, switch_lip, slope_lip = lipschitz(case, coefficients, knots)
    s = BSpline(knots, coefficients, DEGREE)
    # A triple interior knot lets the jerk jump. Where the device command sits on its limit at
    # such a knot (to 1e-9 Nm) the trajectory is treated as switching branch there; the small
    # remaining mismatch is bounded and charged against the margins by switch_penalty().
    values, counts = np.unique(knots, return_counts=True)
    crossings = np.array(
        [
            t
            for t, count in zip(values, counts, strict=True)
            if count >= 3
            and 0 < t < case.horizon
            and abs(abs(command(case, s(t), s(t, nu=1))) - case.motor_limit) <= 1e-9
        ]
    )

    def settle(lower):
        if not crossings.size:
            return lower
        charged = switch_penalty(case, coefficients, knots, crossings, lower)
        if charged is None or charged[1] > 1e-6:
            return -1.0
        lower = min(0.999 * lower, lower - charged[0])
        return lower if lower > 1e-8 else -1.0

    # Start from intervals that never straddle a knot, so every signal is smooth inside each one.
    breaks = np.unique(knots)
    grid = np.concatenate(
        [
            np.linspace(a, b, int(np.ceil((b - a) * 512 / case.horizon)) + 1)[:-1]
            for a, b in zip(breaks[:-1], breaks[1:], strict=True)
        ]
        + [breaks[-1:]]
    )
    half = np.diff(grid) / 2
    centers = grid[:-1] + half
    lower = np.inf
    for _ in range(22):
        state = np.array([s(centers, nu=n) for n in range(4)])
        _, saturated, linear, switch, fixed, rate_margins = signals(case, state)
        both = np.minimum(rate_margins(saturated), rate_margins(linear))
        if case.motor_limit:
            # The branch is known on an interval only when the switch cannot change sign inside it.
            # Elsewhere both branches must hold; such intervals are refined until they are pure or
            # shrink onto the switching instant, where both one-sided rates really apply.
            pure = abs(switch) > switch_lip * half
            if crossings.size:
                # Next to a switching knot the switch function starts at zero. If its slope keeps
                # one sign over the interval, the interval lies wholly on one side of the limit.
                slope = np.sign(command(case, state[0], state[1])) * (saturated - linear)
                offset = centers[:, None] - crossings[None, :]
                touching = abs(abs(offset) - half[:, None]) <= 1e-13
                side = np.sum(np.where(touching, np.sign(offset), 0.0), axis=1)
                # The command moves by less than the limit across the interval, so it keeps the
                # sign it has at the knot and the slope above is that of the switch function.
                steady = (abs(slope) > slope_lip * half) & (2 * switch_lip * half < case.motor_limit)
                pure |= touching.any(axis=1) & steady & (np.sign(switch) == side * np.sign(slope))
            branch = rate_margins(np.where(switch >= 0, saturated, linear))
            rate = np.where(pure, branch, both)
            violated = np.min(fixed) <= 1e-8 or np.any(pure & (np.min(branch, axis=0) <= 1e-8))
        else:
            rate = rate_margins(saturated)
            violated = min(np.min(fixed), np.min(rate)) <= 1e-8
        if violated:
            return -1.0
        margin = np.vstack([fixed, rate])
        bound = np.min(margin - np.r_[fixed_lip, rate_lip, rate_lip][:, None] * half[None, :], axis=0)
        done = bound > 1e-8
        if np.any(done):
            lower = min(lower, float(np.min(bound[done])))
        if np.all(done):
            return settle(lower)
        half = np.tile(half[~done] / 2, 2)
        active = centers[~done]
        centers = np.r_[active - half[: active.size], active + half[: active.size]]
    return -1.0


def replay_error(case, coefficients, knots, q0, v0):
    """Integrate the authors' forward dynamics under the spline's torque rate; return final state error."""
    geo = case.geometry
    s = BSpline(knots, coefficients, DEGREE)

    def device(q, v):
        return np.clip(command(case, q, v), -case.motor_limit, case.motor_limit)

    def rate(t):
        state = np.array([s(t, nu=n) for n in range(4)])
        _, saturated, linear, switch, _, _ = signals(case, state)
        return float(saturated if switch >= 0 or not case.motor_limit else linear)

    def rhs(t, y):
        q, v, tau = y
        return [v, (tau + device(q, v) - geo["mgl"] * np.cos(q) - DAMP * v) / geo["inertia"], rate(t)]

    start = np.array([s(0, nu=n) for n in range(4)])
    tau0 = signals(case, start)[0]
    # The PD device feeds the replayed speed back through a stiff gain; looser tolerances left
    # errors of 1e-7 to 1e-4 on the same trajectory depending on the last digits of the start.
    ode = solve_ivp(
        rhs, [0, case.horizon], [q0, v0, float(tau0)], method="DOP853", rtol=1e-12, atol=1e-13, max_step=0.01
    )
    if not ode.success or ode.t[-1] != case.horizon or not np.isfinite(ode.y).all():
        raise RuntimeError(f"Edge replay incomplete at {ode.t[-1]} s: {ode.message}")
    end = np.array([s(case.horizon, nu=n) for n in range(4)])
    planned = np.array([end[0], end[1], signals(case, end)[0]])
    return ode.y[:, -1], float(np.max(abs(ode.y[:, -1] - planned)))


def solve(case, q0, v0, target, space, nodes=151, start=None, *, initial_torque=None):
    """Maximize the smallest sampled margin over splines with the required end conditions."""
    knots, basis, end, null = space
    boundary = [q0, v0, target[0], 0, 0]
    if initial_torque is not None:
        device = np.clip(command(case, q0, v0), -case.motor_limit, case.motor_limit)
        acceleration = (
            initial_torque + device - case.geometry["mgl"] * np.cos(q0) - DAMP * v0
        ) / case.geometry["inertia"]
        end = np.vstack((end, basis(0, nu=2)))
        null = null_space(end)
        boundary.append(acceleration)
    offset = np.linalg.lstsq(end, boundary, rcond=None)[0]
    times = np.linspace(0, case.horizon, nodes)
    B = np.stack([basis(times, nu=n) for n in range(4)])
    if start is None:
        guess = target[0] + (q0 - target[0] + (v0 + 4 * (q0 - target[0])) * times) * np.exp(-4 * times)
        start = np.linalg.lstsq(B[0] @ null, guess - B[0] @ offset, rcond=None)[0]

    def slack(z):
        return (margins(case, B @ (offset + null @ z[:-1])) - z[-1]).ravel()

    result = minimize(
        lambda z: -z[-1],
        np.r_[start, -1.0],
        method="SLSQP",
        constraints=[{"type": "ineq", "fun": slack}],
        options={"ftol": 2e-9, "maxiter": 160},
    )
    return offset + null @ result.x[:-1], result.x[:-1]


def certify(case, q0, v0, space, start=None):
    """Return a certified trajectory record for (theta, speed), or None when undecided."""
    knots = space[0]
    for nodes in (151, 451):
        for target in case.targets:
            coefficients, free = solve(case, q0, v0, target, space, nodes, start)
            if (
                np.min(
                    margins(
                        case,
                        np.array(
                            [
                                BSpline(knots, coefficients, DEGREE)(np.linspace(0, case.horizon, 601), nu=n)
                                for n in range(4)
                            ]
                        ),
                    )
                )
                <= 1e-6
            ):
                continue
            margin = certificate(case, coefficients, knots)
            if margin <= 1e-8:
                continue
            final, error = replay_error(case, coefficients, knots, q0, v0)
            inside = abs(final - [target[0], 0, target[1]]) < [target[2], target[3], target[4]]
            if error < 1e-5 and inside.all():
                return dict(
                    coefficients=coefficients, free=free, target=target[0], margin=margin, replay_error=error
                )
    return None


def switch_crossings(case, coefficients, knots, samples=3601):
    """Times at which a planned trajectory crosses the device's saturation limit, and the limit crossed."""
    s = BSpline(knots, coefficients, DEGREE)

    def wanted(t):
        return command(case, s(t), s(t, nu=1))

    def switch(t):
        return float(abs(wanted(t)) - case.motor_limit)

    times = np.linspace(0, case.horizon, samples)
    values = abs(wanted(times)) - case.motor_limit
    roots = [
        brentq(switch, a, b, xtol=1e-13)
        for a, b, fa, fb in zip(times[:-1], times[1:], values[:-1], values[1:], strict=True)
        if fa * fb < 0
    ]
    return roots, [float(np.sign(wanted(t)) * case.motor_limit) for t in roots]


def switched_knots(horizon, times, counts, multiplicity=1):
    """Knots with a triple knot at each switching time and counts[k] equal intervals in phase k."""
    edges = np.r_[0.0, times, horizon]
    inner = []
    for k, count in enumerate(counts):
        inside = edges[k] + (edges[k + 1] - edges[k]) * np.arange(1, count) / count
        inner += list(np.repeat(inside, multiplicity))
        if k < len(times):
            inner += [edges[k + 1]] * 3
    return np.r_[np.zeros(DEGREE + 1), inner, np.full(DEGREE + 1, horizon)]


def certify_switched(
    case, q0, v0, seed_knots, seed_coefficients, target, spacing=0.18, multiplicity=1, shortest=2e-3
):
    """Certified trajectory whose jerk jumps where the device command crosses its limit, or None.

    A smooth spline has a continuous jerk, so at such a crossing the human torque rate has to
    absorb the jump in the device's torque rate. The model does not require that: the torque
    rate is its control input. Here every crossing of the seed trajectory becomes a triple
    knot whose time is optimized, with the command held on the limit at that knot.
    """
    crossings, levels = switch_crossings(case, seed_coefficients, seed_knots)
    if not 0 < len(crossings) <= 4:
        return None
    seed = BSpline(seed_knots, seed_coefficients, DEGREE)
    horizon, count = case.horizon, len(crossings)
    edges = np.r_[0.0, crossings, horizon]
    middle = (edges[:-1] + edges[1:]) / 2
    saturated_phase = abs(command(case, seed(middle), seed(middle, nu=1))) > case.motor_limit
    counts = [max(1, int(round(d / spacing))) for d in np.diff(edges)]
    size = DEGREE + 1 + multiplicity * sum(c - 1 for c in counts) + 3 * count
    # Constraints tend to be active at the ends of a knot interval, so both ends are sampled
    # from inside; the jerk differs on the two sides of a triple knot.
    fractions = np.r_[1e-6, np.linspace(0, 1, 13)[1:-1], 1 - 1e-6]

    def ordered(times):
        # The optimizer may step outside the ordering its constraints ask for.
        kept, earliest = [], shortest / 2
        for t in times:
            kept.append(min(max(t, earliest), horizon - shortest / 2))
            earliest = kept[-1] + shortest / 2
        return np.array(kept)

    def spline(x):
        knots = switched_knots(horizon, ordered(x[size : size + count]), counts, multiplicity)
        return BSpline(knots, x[:size], DEGREE)

    def inequalities(x):
        times = ordered(x[size : size + count])
        s = spline(x)
        bounds = np.r_[0.0, times, horizon]
        left = np.concatenate(
            [bounds[k] + (bounds[k + 1] - bounds[k]) * np.arange(c) / c for k, c in enumerate(counts)]
        )
        width = np.repeat(np.diff(bounds) / counts, counts)
        nodes = (left[:, None] + width[:, None] * fractions[None, :]).ravel()
        state = np.array([s(nodes, nu=n) for n in range(4)])
        _, saturated, linear, switch, fixed, rate_margins = signals(case, state)
        regime = saturated_phase[np.searchsorted(times, nodes)]
        rate = rate_margins(np.where(regime, saturated, linear))
        durations = np.diff(np.r_[0.0, x[size : size + count], horizon]) - shortest
        # Each phase stays on its side of the limit; the certificate needs no margin there.
        return np.r_[
            (np.vstack([fixed, rate]) - x[-1]).ravel(), np.where(regime, switch, -switch) / 1000, durations
        ]

    def equalities(x):
        s = spline(x)
        times = ordered(x[size : size + count])
        ends = [s(0.0) - q0, s(0.0, nu=1) - v0, s(horizon) - target[0], s(horizon, nu=1), s(horizon, nu=2)]
        return np.r_[ends, (command(case, s(times), s(times, nu=1)) - levels) / 100]

    times = np.maximum.accumulate(np.maximum(crossings, shortest * (1 + np.arange(count))))
    knots = switched_knots(horizon, times, counts, multiplicity)
    basis = BSpline(knots, np.eye(size), DEGREE)
    samples = np.linspace(0, horizon, 721)
    start = np.linalg.lstsq(basis(samples), seed(samples), rcond=None)[0]
    result = minimize(
        lambda x: -x[-1],
        np.r_[start, times, -1.0],
        method="SLSQP",
        constraints=[{"type": "ineq", "fun": inequalities}, {"type": "eq", "fun": equalities}],
        options={"ftol": 2e-9, "maxiter": 200},
    )
    times = ordered(result.x[size : size + count])
    if np.min(np.diff(np.r_[0.0, times, horizon])) < shortest * 0.75:
        return None  # a phase collapsed: this crossing pattern does not fit the state
    knots = switched_knots(horizon, times, counts, multiplicity)
    basis = BSpline(knots, np.eye(size), DEGREE)
    # With the knots fixed, the end conditions and the crossings are linear in the coefficients;
    # remove what the optimizer left of them.
    ends = [basis(0.0), basis(0.0, nu=1), basis(horizon), basis(horizon, nu=1), basis(horizon, nu=2)]
    if case.law is not None:
        # A general law is nonlinear in the state: Newton steps on its linearization at the knots.
        coefficients = result.x[:size]
        for _ in range(8):
            s = BSpline(knots, coefficients, DEGREE)
            q, v = s(times), s(times, nu=1)
            f_q, f_v = case.law.gradient(q, v)
            cross = f_q[:, None] * basis(times) + f_v[:, None] * basis(times, nu=1)
            level = np.asarray(levels) - case.law.torque(q, v) + f_q * q + f_v * v
            rows = np.vstack([*ends, cross])
            wanted = np.r_[q0, v0, target[0], 0.0, 0.0, level]
            coefficients = coefficients + np.linalg.lstsq(rows, wanted - rows @ coefficients, rcond=None)[0]
            s = BSpline(knots, coefficients, DEGREE)
            if np.max(abs(case.law.torque(s(times), s(times, nu=1)) - np.asarray(levels))) <= 1e-12:
                break
    else:
        if case.pd:
            cross = -case.pd[0] * basis(times) - case.pd[1] * basis(times, nu=1)
            level = np.asarray(levels) - case.pd[0] * np.pi / 2
        else:
            cross, level = basis(times), np.arccos(np.asarray(levels) / case.geometry["mgl"])
        rows = np.vstack([*ends, cross])
        wanted = np.r_[q0, v0, target[0], 0.0, 0.0, level]
        coefficients = result.x[:size] + np.linalg.lstsq(rows, wanted - rows @ result.x[:size], rcond=None)[0]
    margin = certificate(case, coefficients, knots)
    if margin <= 1e-8:
        return None
    final, error = replay_error(case, coefficients, knots, q0, v0)
    inside = abs(final - [target[0], 0, target[1]]) < [target[2], target[3], target[4]]
    if error < 1e-5 and inside.all():
        return dict(
            coefficients=coefficients, knots=knots, target=target[0], margin=margin, replay_error=error
        )
    return None
