"""Evaluate frozen Wang controllers on short windows or uninterrupted platform motion."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.signal import sosfiltfilt

from studies.wang_recordings import BODIES, DEFAULT_DATA, DEVELOPMENT, FS, LOWPASS, STARTS, check_data, trial
from src.sim.simulation import (
    STANCE_STATE_WEIGHTS, STANCE_TORQUE_WEIGHT, RunConfig, run, stance_design, stance_gain, stance_geometry,
)

PARAMETERS = json.loads(Path(__file__).with_name("data").joinpath("wang.json").read_text())
FITS = PARAMETERS["scaled"]
BASE = RunConfig(model="human", profile="YM", device_mass_kg=0, control_period_s=0.01,
                 lean_rad=0, velocity_rad_s=0, stance_lean_rad=0.044)
CHANNELS = ("hip", "knee", "ankle", "horizontal_force")


def transfer_feedback(body: RunConfig, fit: dict) -> tuple[RunConfig, np.ndarray, np.ndarray]:
    """Scale one frozen ankle/hip law to the target mass and height."""
    angle = body.mass_kg * body.height_m / (70 * 1.75)
    rate = angle * np.sqrt(body.height_m / 1.75)
    params = fit["params"]
    gains = np.array([[891.07, 286.42, 151.48, 19.09], [251.41, 175.03, 50.70, 28.00]])
    for i, joint in enumerate(("ankle", "hip")):
        names = ("ankle", "hip", "ankle_rate", "hip_rate")
        gains[i] *= [angle, angle, rate, rate]
        gains[i] *= [params[f"{joint}_from_{name}"] for name in names]
    springs = [angle * 10 ** params[f"log10_stiffness_{j}"] for j in ("hip", "knee")]
    springs.append(0.4 * stance_geometry(body)[0])
    dampers = [rate * 10 ** params[f"log10_damping_{j}"] for j in ("hip", "knee", "ankle")]
    impedance = tuple(round(float(v), 6) for v in springs + dampers)
    config = replace(body, command_delay_s=0.08, joint_impedance=impedance, ankle_extra_ticks=1)
    # Average the two sides for feedback and split the resulting torque equally.
    observe = np.zeros((4, 18))
    observe[0, [5, 8]] = 0.5
    observe[1, [3, 6]] = -0.5
    observe[2:, 9:] = observe[:2, :9]
    assign = np.tile([[0, -0.5], [0, 0], [0.5, 0]], (2, 1))
    gain = np.zeros((6, 72))  # 18 states and nine pending six-joint commands.
    gain[:, :18] = assign @ gains @ observe
    return config, gain, stance_design(config)[3]


def held_out_feedback(body):
    """Design the original LQR for participants 07 and 08 using the frozen training costs."""
    frozen = PARAMETERS["held_out"]
    params = frozen["params"]
    weights = STANCE_STATE_WEIGHTS.copy()
    for name, indices in zip(("x", "z", "pitch", "hip", "knee", "ankle"),
                             ([0], [1], [2], [3, 6], [4, 7], [5, 8]), strict=True):
        weights[indices] *= 10.0 ** params[f"position_{name}"]
        weights[np.array(indices) + 9] *= 10.0 ** params[f"velocity_{name}"]
    costs = STANCE_TORQUE_WEIGHT * np.tile([1, 10 ** params["torque_knee"], 10 ** params["torque_ankle"]], 2)
    config = replace(body, command_delay_s=frozen["delay_s"], joint_impedance=tuple(frozen["joint_impedance"]))
    _, a, b, _ = stance_design(config)
    return config, stance_gain(a, b, weights, costs, round(config.command_delay_s / config.control_period_s))


def simulate(data, config, gain, start, continuous):
    """Use a two-second warm-up, with no resets between continuous windows."""
    time, accel, observed = data
    duration = 138 if continuous else 23
    first = (start - 2) * FS
    times = time[first] + np.arange(duration * 1000) * 0.001
    support = np.interp(times, time, accel)
    # The half-millisecond check held each archived input for two physics steps.
    repeat = 2 if continuous else 1
    episode = run(replace(config, duration_s=duration, timestep_s=0.001 / repeat),
                  support_accel_m_s2=np.repeat(support, repeat), fixed_stance_gain=gain)
    arrays = episode.arrays
    height = arrays["com_z_m"] / arrays["com_z_m"][0]
    lost = np.flatnonzero(height <= 0.6)
    row = dict(simulation_start_s=start - 2, standing=not len(lost), minimum_height_ratio=float(height.min()),
               contact_fraction=episode.metrics["contact_valid_fraction"],
               loss_elapsed_s=float(arrays["time_s"][lost[0]]) if len(lost) else None)
    if continuous:
        return row

    q = arrays["qpos"][::10] - episode.metrics["feedback_reference"]
    # The original held-out controller normalized force by initial measured load.
    weight = config.mass_kg * 9.81 if config.ankle_extra_ticks else arrays["normal_n"][:500].mean()
    motion = np.column_stack((-q[:, [3, 6]].mean(1), -q[:, [4, 7]].mean(1),
                              q[:, [5, 8]].mean(1), arrays["friction_n"][::10] / weight))
    predicted = sosfiltfilt(LOWPASS, motion, axis=0)[2 * FS:]
    target = observed[start * FS:(start + 21) * FS]
    centered = target - target.mean(0)
    power = (centered ** 2).sum(0)
    error = ((predicted - predicted.mean(0) - centered) ** 2).sum(0)
    return dict(row, power=power.tolist(), error=(10 * power if len(lost) else error).tolist())


def summarize(rows, mode):
    result = dict(windows=len(rows), standing=sum(r["standing"] for r in rows),
                  mean_contact_fraction=float(np.mean([r["contact_fraction"] for r in rows])))
    if mode == "continuous":
        result["loss_elapsed_s"] = [r["loss_elapsed_s"] for r in rows if not r["standing"]]
        return result
    # Pool energy within a trial, then weight each trial equally.
    ratios = []
    for key in sorted({(r["person"], r["trial"]) for r in rows}):
        group = [r for r in rows if (r["person"], r["trial"]) == key]
        ratios.append(np.sum([r["error"] for r in group], 0) / np.sum([r["power"] for r in group], 0))
    mean = np.mean(ratios, axis=0)
    result["ratios"] = dict(zip(CHANNELS, mean.tolist()))
    if mode == "held-out":
        result["passed"] = (result["standing"] == 24 and result["mean_contact_fraction"] >= 0.99
                            and bool(np.all(mean[[0, 2, 3]] < 1)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("scaled", "continuous", "held-out"))
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", action="store_true", help="check for required trial files and exit")
    args = parser.parse_args()
    people = (7, 8) if args.mode == "held-out" else DEVELOPMENT
    check_data(args.data, people)
    if args.check:
        return
    out = args.out or Path("logs/wang") / args.mode
    out.mkdir(parents=True, exist_ok=False)
    continuous = args.mode == "continuous"
    rows = []
    with ZipFile(args.data) as archive, (out / "windows.jsonl").open("x") as stream:
        for person in people:
            mass, height = BODIES[person]
            body = replace(BASE, mass_kg=mass, height_m=height)
            if args.mode == "held-out":
                config, gain = held_out_feedback(body)
            else:
                fit = next(f for f in FITS if f["fold"] == person)
                config, gain, _ = transfer_feedback(body, fit)
            for number in (2, 3):
                data = trial(archive, person, number)
                for start in STARTS[:1] if continuous else STARTS:
                    row = simulate(data, config, gain, start, continuous)
                    rows.append(dict(person=person, trial=number, **row))
                    print(json.dumps(rows[-1], allow_nan=False), file=stream, flush=True)
    report = json.dumps(summarize(rows, args.mode), indent=2, allow_nan=False)
    (out / "summary.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
