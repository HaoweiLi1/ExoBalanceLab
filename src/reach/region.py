"""Estimate the fixed-foot recovery region for one profile and direction of motion.

At each starting angle, search for speeds that allow a trajectory to reach an
ankle or toe target at 1.8 s while maintaining contact.

- Inner bound: states with a certified quintic-spline trajectory (src.reach.certified),
  found column by column and bisected to TOLERANCE; the assisted arms' fast edges are then pushed
  out with trajectories whose jerk jumps where the device saturates.
- Outer bound: phase-plane barriers under the strongest admissible braking and pushing.

Three arms share the human, the domain and the method: no device, the authors' gravity
compensation (GC), and the given device law. The device law must be memoryless and
time-invariant: a function of ankle angle and speed alone. Platform device files (.py or .m)
enter through a table and a bicubic interpolant; the report gives the interpolation error,
the sampled derivative bounds the certificate relies on, and MuJoCo executions of edge
trajectories under the original device function.

    python -m src reach --controller examples/controllers/partial_gc_damping.py --population OF --out logs/reach-of
"""

import argparse
import json
import sys
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from src.reach import certified as R
from src.model.pendulum import AUTHORS_PROFILES as R_PROFILES

REPOSITORY = Path(__file__).resolve().parents[2]
TARGETS = Path(__file__).with_name("targets.json")
POPULATIONS = ("YM", "YF", "OM", "OF", "wOF")
SPEED_STEP = 5e-4  # outer bound: speed resolution of each column
SCAN_LIMIT = 2.85  # the edge search covers speeds up to this magnitude
SCAN_STEP = 0.05  # inner bound: spacing of the first scan, rad/s
TOLERANCE = 1e-3  # inner bound: bisection width of every edge, rad/s
TABLE_THETA = (0.60, 2.61)  # covers both directions' angle domains
TABLE_SPEED = (-2.9, 2.9)



def acceleration_interval(case, q, v, mask=True):
    """Lowest and highest acceleration admitted at angle q and speeds v; NaN where none is.

    Without the mask the raw bounds are returned; they cross where no acceleration is admitted.
    """
    v = np.asarray(v, float)
    q = np.asarray(q, float) + np.zeros_like(v)
    geo = case.geometry
    gravity = geo["mgl"] * np.cos(q)
    device = np.clip(R.command(case, q, v), -case.motor_limit, case.motor_limit)
    reach = geo["body"] * geo["length"]
    foot_weight = geo["offset"] * geo["foot_mass"] * R.G

    def rows(a):
        effective = geo["inertia"] * a + gravity
        tau = effective + R.DAMP * v - device
        fx = -reach * (np.sin(q) * a + np.cos(q) * v**2)
        fz = case.mass * R.G + reach * (np.cos(q) * a - np.sin(q) * v**2)
        heel = geo["ankle"] * fz + geo["height"] * fx + foot_weight - effective
        toe = effective + (geo["foot"] - geo["ankle"]) * fz - foot_weight - geo["height"] * fx
        return np.array([tau - case.tau[0], case.tau[1] - tau, heel, toe, fz, fz + fx, fz - fx])

    base = rows(np.zeros_like(v))
    slope = rows(np.ones_like(v)) - base  # depends on the angle only
    with np.errstate(divide="ignore", invalid="ignore"):
        crossing = -base / slope
    low = np.max(np.where(slope > 0, crossing, -np.inf), axis=0)
    high = np.min(np.where(slope < 0, crossing, np.inf), axis=0)
    # At upright, normal force is independent of acceleration. Constant rows
    # either impose no bound or make the entire interval empty.
    infeasible = np.any((slope == 0) & (base < 0), axis=0)
    low = np.where(infeasible, np.inf, low)
    high = np.where(infeasible, -np.inf, high)
    if not mask:
        return low, high
    return np.where(low > high, np.nan, low), np.where(low > high, np.nan, high)


def barrier(case, sign, braking, thetas):
    """Speed magnitude of one barrier at each angle; NaN where the barrier does not apply.

    sign is the direction of motion (+1 forward row, -1 backward row). The braking barrier
    ends where the pendulum can last be held, the pushing barrier where it can first be held.
    """
    lower, upper = case.theta_range
    index = 0 if (sign > 0) == braking else 1  # lowest acceleration brakes forward motion

    def rest(q):
        return float(acceleration_interval(case, q, [0.0])[index][0])

    ahead, behind = (upper, lower) if sign > 0 else (lower, upper)
    # Walk from the bound the motion heads to (braking) or comes from (pushing) to the first angle
    # where the extremal acceleration at rest changes from being unable to hold to holding.
    grid = np.linspace(ahead if braking else behind, behind if braking else ahead, 2001)
    at_rest = np.array([rest(q) for q in grid])
    # With no admissible acceleration at rest the pendulum cannot be held there either.
    holds = at_rest * sign < 0 if braking else at_rest * sign >= 0
    first = int(np.argmax(holds))
    assert holds[first], "no angle at which the pendulum can be held"
    if first == 0:
        end = float(grid[0])  # braking holds at the bound itself; or nothing limits slow states
        if not braking:
            return dict(end=end, reached=end, speed=np.full(len(thetas), np.nan), sealed=False)
    elif np.isnan(at_rest[first - 1]):
        end = float(grid[first - 1] if not braking else grid[first])
    else:
        end = brentq(rest, grid[first - 1], grid[first], xtol=1e-13)
    # Between that bound and the end angle the extremal acceleration keeps its sign at every
    # admitted speed: a state arriving at the end angle still moving (braking), or stopping
    # short of it (pushing), cannot recover.
    speeds = sign * np.linspace(0, 3.0, 301) * (1 if braking else -1)
    for q in np.linspace(end, grid[0], 200)[1:]:
        values = acceleration_interval(case, q, speeds)[index]
        ok = values * sign > 0 if braking else values * sign < 0
        if not np.all(ok | np.isnan(values)):
            # A speed-dependent device can reverse the acceleration away from
            # rest. The sign argument then gives no exclusion on this side.
            return None

    def bounds(q, w):
        return [
            x[0] for x in acceleration_interval(case, q, [sign * np.sqrt(max(2 * w[0], 0.0))], mask=False)
        ]

    def rhs(q, w):
        return [bounds(q, w)[index]]  # d(speed^2 / 2)/d(angle) equals the acceleration

    def admitted(q, w):
        low, high = bounds(q, w)
        return high - low  # negative once the curve leaves the admitted speeds

    admitted.terminal = True
    curve = solve_ivp(
        rhs, [end, behind], [0.0], dense_output=True, rtol=1e-11, atol=1e-13, max_step=1e-3, events=admitted
    )
    reached = float(curve.t[-1])
    out = np.full(len(thetas), np.nan)
    for i, q in enumerate(thetas):
        if min(end, reached) - 1e-12 <= q <= max(end, reached) + 1e-12:
            out[i] = np.sqrt(max(2 * curve.sol(np.clip(q, min(end, reached), max(end, reached)))[0], 0.0))
    # A pushing curve that leaves the admitted speeds through their fastest value seals every
    # angle behind that point: all motion from there crosses this angle at or below the curve.
    sealed = False
    if not braking and curve.status == 1:
        speeds = np.arange(0, 3.0, SPEED_STEP)
        open_speeds = speeds[~np.isnan(acceleration_interval(case, reached, sign * speeds)[0])]
        top = np.sqrt(2 * curve.y[0, -1])
        sealed = bool(open_speeds.size == 0 or open_speeds[-1] <= top + 2 * SPEED_STEP)
    return dict(end=float(end), reached=reached, speed=out, sealed=sealed)


def braking_torque(case, sign, q, speed):
    """Most braking human torque admitted at angles q and speed magnitudes, ignoring whether any is."""
    geo = case.geometry
    v = sign * speed
    a = acceleration_interval(case, q, v, mask=False)[0 if sign > 0 else 1]
    device = np.clip(R.command(case, q, v), -case.motor_limit, case.motor_limit)
    return geo["inertia"] * a + geo["mgl"] * np.cos(q) + R.DAMP * v - device


def rate_limited_braking(case, sign, thetas, end, steps=3000, rounds=22, passes=6):
    """Fastest speed at each angle from which rate-limited strongest braking stops before `end`.

    The braking trajectory is a lower envelope: its speed and its braking torque bound those of
    every admissible trajectory from the same state. Three things hold the envelope's torque
    back. It builds up no faster than the rate limit. It stays within what the torque and
    contact limits admit. And because torque can be released only at the opposite rate limit,
    it must already be low enough to meet every admitted value ahead of it in time; this last
    floor is computed from the previous pass of the envelope, which every admissible
    trajectory outruns, so each pass is itself a valid bound.

    The comparison needs the most braking admitted torque to tighten as speed grows. That is
    checked on a grid; at angles where it fails (extreme leans, where friction and normal
    force govern) only the human torque limit is kept, which loosens the bound there.
    """
    inertia, mgl = case.geometry["inertia"], case.geometry["mgl"]
    index = 0 if sign > 0 else 1
    build = sign * case.rate[index]  # change of braking torque (sign * human torque), negative
    release = sign * case.rate[1 - index]  # fastest release of braking torque, positive
    q0 = np.asarray(thetas, float)
    distance = sign * (end - q0)
    active = distance > 1e-9
    step = np.where(active, distance, 0.0) / steps
    path = q0[:, None] + sign * step[:, None] * np.arange(steps + 1)[None, :]
    angles = np.linspace(*case.theta_range, 801)
    grid_q, grid_v = np.meshgrid(angles, np.linspace(0, 3.0, 301), indexing="ij")
    tightens = np.all(np.diff(sign * braking_torque(case, sign, grid_q, grid_v), axis=1) > -1e-9, axis=1)
    # An angle counts only if both grid neighbours on each side pass as well.
    tightens = np.convolve(tightens, np.ones(5), mode="same") == 5

    def admitted(q, speed):
        """Lowest admitted sign * human torque."""
        cell = np.clip(np.searchsorted(angles, q), 1, len(angles) - 1)
        return sign * np.where(
            tightens[cell - 1] & tightens[cell], braking_torque(case, sign, q, speed), case.tau[index]
        )

    def slope(q, w, rho):
        speed = np.sqrt(np.clip(2 * w, 1e-6, 10.0))
        v = sign * speed
        device = np.clip(R.command(case, q, v), -case.motor_limit, case.motor_limit)
        a = (sign * rho + device - mgl * np.cos(q) - R.DAMP * v) / inertia
        return sign * a, build / speed

    def envelope(speed, ahead):
        """One pass over the path: whether it stopped, the admitted torque and the time at each node."""
        w = speed**2 / 2
        rho = np.maximum(admitted(q0, speed), ahead[:, 0])
        stopped = ~active | (w <= 1e-6)
        floors = np.full(path.shape, -np.inf)  # stays -inf from the node where the envelope stops
        times = np.zeros(path.shape)
        floors[:, 0] = np.where(stopped, -np.inf, rho)
        for n in range(steps):
            q = path[:, n]
            k1 = slope(q, w, rho)
            k2 = slope(q + sign * step / 2, w + step / 2 * k1[0], rho + step / 2 * k1[1])
            k3 = slope(q + sign * step / 2, w + step / 2 * k2[0], rho + step / 2 * k2[1])
            k4 = slope(q + sign * step, w + step * k3[0], rho + step * k3[1])
            before = np.sqrt(np.clip(2 * w, 1e-6, 10.0))
            # Above the scanned speeds the envelope has left the domain; every admissible
            # trajectory is at least as fast, so the column is held there as not stopping.
            held = stopped | (before > SCAN_LIMIT + 0.15)
            w = np.where(held, w, w + step / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]))
            rho = rho + step / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            stopped |= w <= 1e-6
            after = np.sqrt(np.clip(2 * w, 1e-6, 10.0))
            # The slower end of the step bounds the time every admissible trajectory needs for it.
            times[:, n + 1] = times[:, n] + step / np.minimum(before, after)
            floor = admitted(path[:, n + 1], after)
            rho = np.maximum(rho, np.maximum(floor, ahead[:, n + 1]))
            floors[:, n + 1] = np.where(stopped, -np.inf, floor)
            if stopped.all():
                break
        return stopped, floors, times

    def stops(speed):
        ahead = np.full(path.shape, -np.inf)
        for _ in range(passes):
            stopped, floors, times = envelope(speed, ahead)
            # Largest admitted torque at any node ahead, less what can be released on the way there.
            reach = floors - release * times
            previous, ahead = ahead, np.maximum.accumulate(reach[:, ::-1], axis=1)[:, ::-1] + release * times
            # A column that stops now may not stop once the floor ahead is known, so only a settled
            # floor ends the passes. Ending when every column stops would tie a bound to its companions.
            if np.array_equal(ahead, previous):
                break
        return stopped

    low, high = np.zeros(len(q0)), np.full(len(q0), 3.0)
    for _ in range(rounds):
        middle = (low + high) / 2
        ok = stops(middle)
        low, high = np.where(ok, middle, low), np.where(ok, high, middle)
    # A column whose every scanned speed stops is not limited by this barrier.
    return np.where(active & (high < 3.0 - 1e-9), high, np.nan)


def outer_columns(case, sign, thetas):
    far, near = barrier(case, sign, True, thetas), barrier(case, sign, False, thetas)
    omitted = []
    if far is None:
        omitted.append("braking")
        far = dict(end=None, speed=np.full(len(thetas), np.nan))
        limited = far["speed"]
    else:
        limited = rate_limited_braking(case, sign, thetas, far["end"])
    if near is None:
        omitted.append("pushing")
        near = dict(end=None, speed=np.full(len(thetas), np.nan), sealed=False)
    far_unlimited = far["speed"]
    far = dict(far, speed=np.fmin(far["speed"], limited))
    speeds = np.arange(0, SCAN_LIMIT + SPEED_STEP / 2, SPEED_STEP)
    columns = []
    for q, fast, free, slow in zip(thetas, far["speed"], far_unlimited, near["speed"], strict=True):
        inside = ~np.isnan(acceleration_interval(case, q, sign * speeds)[0])
        # Where a barrier is not defined it sets no limit, with two exceptions: past the angle
        # where braking can last hold, and behind a sealed pushing curve, nothing is stabilizable.
        inside &= speeds <= (fast if np.isfinite(fast) else np.inf) + 1e-12
        inside &= speeds >= (slow if np.isfinite(slow) else 0.0) - 1e-12
        beyond_stop = far["end"] is not None and sign * (q - far["end"]) > 1e-12
        if beyond_stop or (near["sealed"] and sign * (near["reached"] - q) > 1e-12):
            inside[:] = False
        # The scan and barriers use magnitudes. Export ordered, signed speeds like _scan.
        found = speeds[inside] if sign > 0 else -speeds[inside][::-1]
        columns.append(
            dict(
                theta=q,
                far_barrier=None if np.isnan(fast) else float(fast),
                far_barrier_without_rate_limit=None if np.isnan(free) else float(free),
                near_barrier=None if np.isnan(slow) else float(slow),
                interval=[float(found[0]), float(found[-1])] if found.size else None,
                width=float(found.size * SPEED_STEP),
            )
        )
    return dict(
        omitted_barriers=omitted,
        far_end_theta=far["end"],
        near_end_theta=near["end"],
        near_sealed_behind_theta=near["reached"] if near["sealed"] else None,
        columns=columns,
    )


# Inner bound. One case per worker process, set by _setup.
_CASE = _SPACE = None
_SIGN = 1


def _setup(case):
    global _CASE, _SPACE, _SIGN
    _CASE, _SPACE = case, R.spline_space(case.horizon)
    _SIGN = 1 if case.speed_range[1] > -case.speed_range[0] else -1


def _record(q, v, found, knots):
    return dict(
        theta=float(q),
        speed=float(v),
        target=float(found["target"]),
        margin=float(found["margin"]),
        replay_error=float(found["replay_error"]),
        knots=np.asarray(knots).tolist(),
        coefficients=np.asarray(found["coefficients"]).tolist(),
    )


def _attempt(q, v, seed=None):
    """Cold start first; a certified neighbour's free coordinates give a second starting point."""
    found = R.certify(_CASE, q, v, _SPACE)
    if found is None and seed is not None:
        found = R.certify(_CASE, q, v, _SPACE, start=seed)
    return found


def _refine(q, inside, outside, found):
    while abs(inside - outside) > TOLERANCE:
        middle = 0.5 * (inside + outside)
        trial = _attempt(q, middle, found["free"])
        if trial is None:
            outside = middle
        else:
            inside, found = middle, trial
    return inside, found


def _scan(q):
    """Certified speed intervals of one column: a coarse scan, then bisection of every edge."""
    speeds = np.sort(_SIGN * np.arange(0, SCAN_LIMIT + 1e-9, SCAN_STEP))
    found = [_attempt(q, v) for v in speeds]
    for _ in range(2):  # retry isolated misses from a certified neighbour
        for i, record in enumerate(found):
            if record is None:
                near = [found[j] for j in (i - 1, i + 1) if 0 <= j < len(found) and found[j] is not None]
                if near:
                    found[i] = _attempt(q, speeds[i], near[0]["free"])
    intervals, edges, start = [], [], None
    inside = [r is not None for r in found]
    for i, flag in enumerate(inside):
        if flag and start is None:
            start = i
        if start is not None and (not flag or i == len(inside) - 1):
            last = i if flag else i - 1
            low = (
                _refine(q, speeds[start], speeds[start - 1], found[start]) if start else (speeds[0], found[0])
            )
            high = (
                _refine(q, speeds[last], speeds[last + 1], found[last])
                if last + 1 < len(speeds)
                else (speeds[-1], found[-1])
            )
            intervals.append([float(low[0]), float(high[0])])
            edges += [_record(q, v, r, _SPACE[0]) for v, r in (low, high)]
            start = None
    return dict(theta=float(q), intervals=intervals, edges=edges)


def _push(args):
    """Move the fast edge out with trajectories that switch branch where the device saturates."""
    column, cap = args
    if not column["intervals"] or cap is None:
        return column
    fast = -1 if _SIGN > 0 else 0  # the fastest interval and, within it, its fast end
    side = 1 if _SIGN > 0 else 0
    q, edge = column["theta"], column["edges"][2 * (len(column["intervals"]) - 1) + 1 if _SIGN > 0 else 0]
    inside = column["intervals"][fast][side]
    outside = _SIGN * (cap + 10 * TOLERANCE)
    if _SIGN * (outside - inside) <= TOLERANCE:
        return column
    seed = edge
    while abs(outside - inside) > TOLERANCE:
        middle = 0.5 * (inside + outside)
        target = min(_CASE.targets, key=lambda t: abs(t[0] - seed["target"]))
        found = None
        for spacing, multiplicity in ((0.18, 1), (0.09, 3)):
            found = R.certify_switched(
                _CASE,
                q,
                middle,
                np.asarray(seed["knots"]),
                np.asarray(seed["coefficients"]),
                target,
                spacing=spacing,
                multiplicity=multiplicity,
            )
            if found is not None:
                break
        if found is None:
            outside = middle
        else:
            inside, seed = middle, _record(q, middle, found, found["knots"])
    if seed is edge:
        return column
    intervals = [list(i) for i in column["intervals"]]
    intervals[fast][side] = float(inside)
    edges = list(column["edges"])
    edges[2 * (len(intervals) - 1) + 1 if _SIGN > 0 else 0] = seed
    return dict(column, intervals=intervals, edges=edges, pushed=True)


def bracket(case, thetas, workers=None):
    """Inner and outer bounds of one case on the given angle columns."""
    sign = 1 if case.speed_range[1] > -case.speed_range[0] else -1
    outer = outer_columns(case, sign, thetas)
    with Pool(workers, _setup, (case,)) as pool:
        columns = pool.map(_scan, thetas, chunksize=1)
        if case.motor_limit:
            caps = [max(map(abs, c["interval"])) if c["interval"] else None for c in outer["columns"]]
            columns = pool.map(_push, list(zip(columns, caps, strict=True)), chunksize=1)
    widths, excess = [], 0.0
    for found, bound in zip(columns, outer["columns"], strict=True):
        widths.append(sum(b - a for a, b in found["intervals"]))
        if bound["interval"] is None:
            if found["intervals"]:
                raise ValueError(f"No outer interval at theta={found['theta']} despite a feasible trajectory")
            continue
        low, high = bound["interval"]
        for a, b in found["intervals"]:
            excess = max(excess, low - a, b - high)  # a certified state outside would refute the bound
    return dict(
        inner_area=float(np.trapezoid(widths, thetas)),
        outer_area=float(np.trapezoid([c["width"] for c in outer["columns"]], thetas)),
        omitted_barriers=outer["omitted_barriers"],
        certified_beyond_outer_rad_s=float(excess),
        columns=[
            dict(
                theta=float(q),
                inner=f["intervals"],
                outer=o["interval"],
                outer_width=o["width"],
                edges=f["edges"],
            )
            for q, f, o in zip(thetas, columns, outer["columns"], strict=True)
        ],
    )


# Device laws from platform device files.


def _observation(population):
    profile = R_PROFILES[population]
    return dict(
        profile=dict(asdict(profile), stiffness_nm=profile.stiffness_nm),
        human_ankle_nm=np.array([np.nan]),
        contact_time_s=-1.0,
        normal_n=np.nan,
        friction_n=np.nan,
        cop_m=np.nan,
    )


def device_function(controller, population):
    """f(theta, speed) of a platform device, checked to be memoryless and time-invariant."""
    observation = _observation(population)

    def f(theta, speed, time_s=0.0):
        try:
            value = controller.torque(
                time_s, np.array([theta - np.pi / 2]), np.array([speed]), False, observation
            )
        except ValueError as error:
            raise ValueError(
                f"{error}; the reachability reference needs a torque from ankle angle and speed alone"
            ) from error
        return float(value[0])

    controller.torque(0.0, np.array([0.0]), np.array([0.0]), True, observation)
    rng = np.random.default_rng(0)
    states = np.c_[rng.uniform(*TABLE_THETA, 64), rng.uniform(*TABLE_SPEED, 64)]
    first = np.array([f(q, v) for q, v in states])
    again = np.array([f(q, v, 0.37) for q, v in states[::-1]])[::-1]
    if not np.allclose(first, again, rtol=0, atol=1e-12):
        raise ValueError("the device keeps state or depends on time; the reference needs f(angle, speed)")
    return f


def tabulate(f, name, source, theta_step=0.005, speed_step=0.01, limit=50.0, check_points=2000):
    """A TabulatedLaw of f and the largest interpolation error at random off-grid states."""
    thetas = np.linspace(*TABLE_THETA, round((TABLE_THETA[1] - TABLE_THETA[0]) / theta_step) + 1)
    speeds = np.linspace(*TABLE_SPEED, round((TABLE_SPEED[1] - TABLE_SPEED[0]) / speed_step) + 1)
    values = np.array([[f(q, v) for v in speeds] for q in thetas])
    law = R.TabulatedLaw(name, thetas, speeds, values, limit, source)
    rng = np.random.default_rng(1)
    points = np.c_[rng.uniform(*TABLE_THETA, check_points), rng.uniform(*TABLE_SPEED, check_points)]
    error = max(abs(float(law.torque(q, v)) - f(q, v)) for q, v in points)
    return law, float(error)


def saturates_inside(law, share=0.01):
    """Whether a tabulated law stays within its limit and sits on it at more than `share` of the nodes."""
    values = abs(law.values)
    return bool(values.max() <= law.limit + 1e-9 and np.mean(values >= law.limit - 1e-9) > share)


# MuJoCo execution of edge trajectories under the original device.


def execute(case, edge, population, controller, timestep=1e-5):
    """Open-loop human torque of a certified edge with the device in the loop, in the platform."""
    from scipy.interpolate import BSpline

    from src.control.bridge import Trajectory
    from src.sim.simulation import RunConfig, run

    spline = BSpline(np.asarray(edge["knots"]), np.asarray(edge["coefficients"]), R.DEGREE)

    def human(t):
        return R.signals(case, np.array([spline(t, nu=n) for n in range(4)]))[0]

    steps = round(case.horizon / timestep)
    times = np.arange(steps + 1) * timestep
    held = human(np.minimum(times + timestep / 2, case.horizon))
    ankle, toe = case.targets
    boxes = dict(
        ankleEq=[ankle[0], 0.0, ankle[1]],
        toeEq=[toe[0], 0.0, toe[1]],
        thetaAnkRange=ankle[2],
        thetaDotAnkRange=ankle[3],
        torqueAnkRange=ankle[4],
        thetaToeRange=toe[2],
        thetaDotToeRange=toe[3],
        torqueToeRange=toe[4],
    )
    config = RunConfig(
        model="paper",
        profile=population,
        parameters="authors",
        exo="external" if controller is not None else ("gc" if case.motor_limit else "none"),
        human_feedback="fixed",
        duration_s=case.horizon,
        timestep_s=timestep,
        control_period_s=timestep,
        lean_rad=float(spline(0) - np.pi / 2),
        velocity_rad_s=float(spline(0, nu=1)),
        initial_torque_nm=float(human(0.0)),
    )
    episode = run(
        config, Trajectory(times, held, interpolation="zoh"), device=controller, daphna_target=boxes
    )
    score = episode.metrics["daphna"]
    return dict(
        theta_rad=edge["theta"],
        speed_rad_s=edge["speed"],
        timestep_s=timestep,
        target_reached=score["target_reached"],
        contact_valid=score["contact_valid"],
        valid_target_reach=score["valid_target_reach"],
        min_cop_margin_m=float(episode.arrays["cop_margin_m"].min()),
        max_angle_error_rad=float(
            np.max(abs(episode.arrays["lean_rad"] + np.pi / 2 - spline(episode.arrays["time_s"])))
        ),
    )


def reference_case(population: str, direction: str, mode: str) -> R.Case:
    """Load one archived 1.8 s terminal condition without requiring MATLAB solve directories."""
    profile = R_PROFILES[population]
    # Each row holds equilibrium angle and torque, then half-widths in rad, rad/s and Nm.
    boxes = json.loads(TARGETS.read_text())[population][mode]
    return R.Case(
        mass=profile.mass_kg,
        height=profile.height_m,
        tau=(profile.torque_min_nm, profile.torque_max_nm),
        rate=(profile.rate_min_nm_s, profile.rate_max_nm_s),
        motor_limit=50.0 if mode == "gc" else 0.0,
        targets=tuple(tuple(row) for row in boxes),
        theta_range=R.DOMAINS[direction][0],
        speed_range=R.DOMAINS[direction][1],
    )


def device_case(none, gc, law):
    """Pure damping has the same static equilibria as power off, including the toe target."""
    # Check the full angle table at rest, allowing for spline roundoff.
    at_rest = law.torque(law.thetas if isinstance(law, R.TabulatedLaw) else np.linspace(*TABLE_THETA, 401), 0.0)
    if np.all(np.abs(at_rest) < 1e-10):
        return none.with_law(law, none.targets)
    return gc.with_law(law, R.law_targets(gc, law))


def net_change(arm, base):
    """Percent area change against the unassisted arm; None where the unassisted area is zero."""

    def percent(area, reference):
        return None if reference == 0 else 100 * (area / reference - 1)

    return dict(
        lowest=percent(arm["inner_area"], base["outer_area"]),
        inner_estimate=percent(arm["inner_area"], base["inner_area"]),
        highest=percent(arm["outer_area"], base["inner_area"]),
    )


def quadrature_sensitivity(arms):
    """Largest shift of either end of each net-change interval when every other column is dropped.

    The bracket integrates column widths by the trapezoid rule, so it holds for that quadrature;
    this shift shows how much the column spacing itself moves the result. It is None when an end
    is undefined on the full or a thinned grid: the largest shift is then unknown.
    """
    count = len(arms["none"]["columns"])

    def areas(arm, keep):
        thetas = np.array([c["theta"] for c in arm["columns"]])[keep]
        inner = np.array([sum(b - a for a, b in c["inner"]) for c in arm["columns"]])[keep]
        outer = np.array([c["outer_width"] for c in arm["columns"]])[keep]
        return dict(inner_area=np.trapezoid(inner, thetas), outer_area=np.trapezoid(outer, thetas))

    shifts = {}
    for name in ("gc", "device"):
        full = net_change(arms[name], arms["none"])
        pairs = []
        for offset in (0, 1):
            keep = np.unique(np.r_[0, np.arange(offset, count, 2), count - 1])
            thinned = net_change(areas(arms[name], keep), areas(arms["none"], keep))
            pairs += [(thinned[k], full[k]) for k in ("lowest", "highest")]
        undefined = any(value is None for pair in pairs for value in pair)
        shifts[name] = None if undefined else float(max(abs(a - b) for a, b in pairs))
    return shifts


def reference(population, direction, law, theta_step=0.05, workers=None, log=print):
    """Inner and outer bounds of the three arms, and each assisted arm's change against no device."""
    none = reference_case(population, direction, "none")
    gc = reference_case(population, direction, "gc")
    device = device_case(none, gc, law)
    if isinstance(law, R.TabulatedLaw) and not law.covers(device.theta_range, device.speed_range):
        raise ValueError("the device table does not cover the domain")
    low, high = R.DOMAINS[direction][0]
    thetas = [float(x) for x in np.round(np.arange(low, high + 1e-9, theta_step), 10)]
    if thetas[-1] < high - 1e-9:
        thetas.append(float(high))
    arms = {}
    for name, case in (("none", none), ("gc", gc), ("device", device)):
        log(f"{population} {direction} {name}: {len(thetas)} columns")
        arms[name] = dict(targets=[list(t) for t in case.targets], **bracket(case, thetas, workers))
        if arms[name]["omitted_barriers"]:
            log(f"  relaxed outer bound, omitted barriers: {arms[name]['omitted_barriers']}")
            log("  A wider outer bound need not mean that more starts recover.")
        log(f"  inner {arms[name]['inner_area']:.4f}  outer {arms[name]['outer_area']:.4f} rad^2/s")
    return dict(
        population=population,
        direction=direction,
        theta_step_rad=theta_step,
        scan_step_rad_s=SCAN_STEP,
        edge_tolerance_rad_s=TOLERANCE,
        outer_speed_step_rad_s=SPEED_STEP,
        horizon_s=gc.horizon,
        device=law.describe(),
        net_change_pct={name: net_change(arms[name], arms["none"]) for name in ("gc", "device")},
        quadrature_sensitivity_pct_points=quadrature_sensitivity(arms),
        arms=arms,
    )


def change_line(direction, name, change):
    """Console line of one arm's net change; an undefined percentage is named as such."""
    lowest, inner, highest = (
        "undefined" if change[key] is None else f"{change[key]:+.2f}"
        for key in ("lowest", "inner_estimate", "highest")
    )
    return f"{direction} {name}: {lowest} ... {highest} % (inner estimate {inner} %)"


def plot(report, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4.5))
    colours = dict(none="#666666", gc="#1f77b4", device="#d62728")
    for name, arm in report["arms"].items():
        thetas = [c["theta"] for c in arm["columns"]]
        for key, style in (("inner", "-"), ("outer", ":")):
            for end in (0, 1):
                values = []
                for c in arm["columns"]:
                    found = c[key] if key == "outer" else (c[key][-1 if end else 0] if c[key] else None)
                    values.append(np.nan if not found else found[end])
                relaxed = key == "outer" and arm.get("omitted_barriers")
                label = f"{name} {key}" if end == 1 else None
                if label and relaxed:
                    label += " (relaxed)"
                axis.plot(thetas, values, style, color=colours[name], label=label)
    axis.set_xlabel("ankle angle theta (rad, pi/2 upright)")
    axis.set_ylabel("initial speed (rad/s)")
    axis.set_title(
        f"{report['population']} {report['direction']}: feasible (solid) and outer (dotted) edges"
    )
    axis.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def main(argv=None):
    from src.control.exoskeleton import add_controller_argument, open_device
    from src.sim.simulation import _git_state

    parser = argparse.ArgumentParser(
        prog="python -m src reach", description=__doc__.split("\n\n")[0]
    )
    add_controller_argument(parser, required=True)
    parser.add_argument("--population", choices=POPULATIONS, default="OF")
    parser.add_argument("--direction", choices=["forward", "backward", "both"], default="both")
    parser.add_argument("--theta-step", type=float, default=0.05, help="angle spacing of the columns, rad")
    parser.add_argument("--table-theta-step", type=float, default=0.005)
    parser.add_argument("--table-speed-step", type=float, default=0.01)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--no-mujoco", action="store_true", help="skip MuJoCo execution of edge trajectories")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args(argv)
    if not all(np.isfinite(v) and v > 0 for v in (args.theta_step, args.table_theta_step, args.table_speed_step)):
        parser.error("Angle and speed steps must be finite and positive")
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be positive")
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    directions = ["forward", "backward"] if args.direction == "both" else [args.direction]
    with open_device(args.device) as controller:
        f = device_function(controller, args.population)
        print(f"tabulating {args.device.name} on {TABLE_THETA} rad x {TABLE_SPEED} rad/s")
        law, error = tabulate(
            f, args.device.stem, str(args.device), args.table_theta_step, args.table_speed_step
        )
        print(
            f"  interpolation error {error:.2e} Nm; derivative bounds {law.describe()['derivative_bounds']}"
        )
        if saturates_inside(law):
            print(
                "  warning: the function seems to clip its own output. Return the command before "
                "saturation (the platform applies the device limit); the kink inflates the curvature "
                "bound the certificate relies on and shrinks the inner bound."
            )
        args.out.mkdir(parents=True)
        reports = []
        for direction in directions:
            report = reference(args.population, direction, law, args.theta_step, args.workers)
            report["device"].update(
                file=controller.identity(),
                interpolation_error_nm=error,
                matlab_release=controller.matlab_release,
            )
            if not args.no_mujoco:
                gc = reference_case(args.population, direction, "gc")
                case = device_case(reference_case(args.population, direction, "none"), gc, law)
                angle = 1.2 if direction == "forward" else 1.9
                column = min(report["arms"]["device"]["columns"], key=lambda c: abs(c["theta"] - angle))
                edges = (column["edges"][0], column["edges"][-1]) if column["edges"] else ()
                report["mujoco_device_edges"] = [execute(case, e, args.population, controller) for e in edges]
            state = _git_state(REPOSITORY)
            report["provenance"] = dict(commit=state["git_commit"], working_tree_dirty=state["working_tree_dirty"],
                                        python=sys.version.split()[0], numpy=np.__version__)
            text = json.dumps(report, indent=1, allow_nan=False) + "\n"
            (args.out / f"reach_{direction}.json").write_text(text)
            plot(report, args.out / f"reach_{direction}.png")
            reports.append(report)
            for name, change in report["net_change_pct"].items():
                print(change_line(direction, name, change))
    return reports


if __name__ == "__main__":
    main()
