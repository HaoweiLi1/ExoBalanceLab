"""Compare off, gravity compensation and an external controller on the fixed-foot OF model.

Save four replayable starts per feedback law. The optional grid adds all 169 paired starts
per feedback, with contact, timing and actuator diagnostics in grid.csv.
"""

import argparse
import csv
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.simulation_commands import main as run_simulation_command
from src.control.exoskeleton import add_controller_argument, open_device
from src.sim.evaluation import paired_outcome, standing_contact_criteria
from src.sim.simulation import Episode, RunConfig, run

STARTS = [
    ("small", -0.03, 0.15),
    ("large", 0.22, 0.60),
    ("backward_return", -0.05, 1 / 3),
    ("forward_rest", 0.10, 0.0),
]
FEEDBACKS = ("fixed", "readapted")
ARMS = ("none", "gc", "external")
OUTCOMES = ("recovered", "stable_final_window", "first_contact_violation_s")
DETAILS = (
    "completed", "contact_valid", "violations", "first_normal_n", "first_cop_margin_m",
    "first_friction_margin_n", "first_pitch_margin_rad", "first_slide_margin_m",
    "human_effort_nm2_s", "device_work_j", "first_command_s", "first_torque_s",
)
GRID = [(float(q), float(v)) for q in np.linspace(-0.3, 0.3, 13) for v in np.linspace(-1, 1, 13)]
PROTOCOL = RunConfig(model="paper", parameters="table_i", profile="OF", duration_s=6, control_period_s=0.01)


def episode_record(episode: Episode) -> dict:
    """Measure first simultaneous violations and whole-episode integrals at physics resolution."""
    data = episode.arrays
    dt = episode.config.timestep_s
    size = round(episode.config.duration_s / dt)
    np.testing.assert_array_equal(data["time_s"], np.arange(size) * dt)
    applied = data["exo_applied_nm"][:, 0]
    np.testing.assert_allclose(applied, data["exo_torque_nm"], atol=1e-10, rtol=0)
    metrics = episode.metrics
    row = {key: metrics[key] for key in OUTCOMES}
    row.update(
        completed=True, contact_valid=metrics["first_contact_violation_s"] is None,
        human_effort_nm2_s=float(dt * np.sum(data["human_torque_nm"] ** 2)),
        device_work_j=float(dt * np.sum(applied * data["velocity_rad_s"])),
    )
    for key, mask in (
        ("first_command_s", data["device_sample_time_s"] >= 0),
        ("first_torque_s", applied != 0),
    ):
        row[key] = float(data["time_s"][mask.argmax()]) if mask.any() else None
    if not row["contact_valid"]:
        i = round(metrics["first_contact_violation_s"] / dt)
        flags = standing_contact_criteria(data)
        row.update(
            violations="+".join(key for key, valid in flags.items() if not valid[i]),
            first_normal_n=data["normal_n"][i], first_cop_margin_m=data["cop_margin_m"][i],
            first_friction_margin_n=data["friction_margin_n"][i],
            first_pitch_margin_rad=0.035 - data["foot_pitch_rad"][i],
            first_slide_margin_m=0.02 - data["foot_slide_m"][i],
        )
        assert row["violations"]
    return row


def saved_starts(device: Path, output: Path) -> list[dict]:
    """Keep full episodes for the four cross-language starts with both feedback laws."""
    cases = []
    for feedback in FEEDBACKS:
        for name, lean, speed in STARTS:
            case_dir = output / feedback / name
            arguments = {
                "--model": PROTOCOL.model,
                "--parameters": PROTOCOL.parameters,
                "--profile": PROTOCOL.profile,
                "--duration": PROTOCOL.duration_s,
                "--control-period": PROTOCOL.control_period_s,
                "--lean": lean,
                "--velocity": speed,
                "--human-feedback": feedback,
                "--controller": device,
                "--out": case_dir,
            }
            run_simulation_command(["compare", *(f"{flag}={value}" for flag, value in arguments.items())])
            cases.append(dict(json.loads((case_dir / "paired.json").read_text()), case=name))
    return cases


def score_grid(device: Path, output: Path, states=GRID) -> dict:
    """Score three arms at every grid state, preserving the original comparison columns."""
    summary = {}
    with open_device(device) as controller, (output / "grid.csv").open("x", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            ["human_feedback", "lean_rad", "speed_rad_s", "gc_vs_off", "external_vs_off"]
            + [f"{arm}_{key}" for keys in (OUTCOMES, DETAILS) for arm in ARMS for key in keys]
        )
        for feedback in FEEDBACKS:
            recovered, pairs = Counter(), {"gc": Counter(), "external": Counter()}
            for lean, speed in states:
                config = replace(PROTOCOL, human_feedback=feedback, lean_rad=lean, velocity_rad_s=speed)
                arms = {
                    arm: episode_record(run(
                        replace(config, exo=arm), device=controller if arm == "external" else None
                    ))
                    for arm in ARMS
                }
                recovered.update(arm for arm in ARMS if arms[arm]["recovered"])
                categories = [
                    paired_outcome(arms["none"]["recovered"], arms[arm]["recovered"]) for arm in pairs
                ]
                for arm, category in zip(pairs, categories, strict=True):
                    pairs[arm][category] += 1
                writer.writerow(
                    [feedback, lean, speed, *categories]
                    + [arms[arm].get(key) for keys in (OUTCOMES, DETAILS) for arm in ARMS for key in keys]
                )
                file.flush()
            summary[feedback] = {
                "states": len(states),
                "recovered": {arm: recovered[arm] for arm in ARMS},
                "gc_vs_off": dict(pairs["gc"]),
                "external_vs_off": dict(pairs["external"]),
            }
    return summary


def benchmark(device: Path, output: Path, *, grid: bool = False) -> dict:
    """Run named starts and optionally score the full OF review grid."""
    output.mkdir(parents=True, exist_ok=False)
    cases = saved_starts(device, output)
    result = {
        "protocol": "standing-device-v2",
        "duration_s": PROTOCOL.duration_s,
        "cases": cases,
        "external_vs_off": {
            feedback: dict(Counter(row["external"] for row in cases if row["human_feedback"] == feedback))
            for feedback in FEEDBACKS
        },
    }
    if grid:
        result["grid"] = score_grid(device, output)
    (output / "benchmark.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", nargs="?", choices=["benchmark"], default="benchmark")
    add_controller_argument(parser, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--grid", action="store_true", help="also score the 13 by 13 grid")
    args = parser.parse_args()
    print(json.dumps(benchmark(args.device, args.out, grid=args.grid), indent=2))
