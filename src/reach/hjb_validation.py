"""Validate a MATLAB paper-model HJB prediction with MuJoCo rollouts and compare validation runs.

Select inside/outside/boundary grid states before observing rollout results. Retain
the protocol, every outcome and successful episode records; errors are not recovery.
Coordinates are absolute theta [rad], speed [rad/s], and human torque [Nm]. `compare` reads
validation directories (protocol.json, outcomes.json) and writes per-case CSV, aggregate JSON
and a PNG/PDF outcome matrix without dropping failures or changing targets.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from src.model.pendulum import AUTHORS_PROFILES, exo_torque, ground_reaction, scale_strength
from src.control.hjb_policy import HJBPolicy, PolicyCoverageError
from src.sim.simulation import RunConfig, run


def validate(
    run_dir: Path,
    output: Path,
    count: int = 3,
    seed: int = 240805418,
    protocol_path: Path | None = None,
    timestep_s: float = 0.001,
    control_period_s: float = 0.001,
    gradient_cache: Path | None = None,
    command_delay_s: float = 0.0,
) -> dict:
    """Run stratified states, or reuse an earlier protocol without selecting new states."""
    import h5py

    if count < 1:
        raise ValueError("Count must be positive")
    source = json.loads((run_dir / "summary.json").read_text())
    mt, mrtd = source.get("mt_scale", 1), source.get("mrtd_scale", 1)
    profile = scale_strength(AUTHORS_PROFILES[source["profile"]], mt, mrtd)
    assistance = source.get("exo", "none")
    policy = HJBPolicy(run_dir / "policy.mat", gradient_cache=gradient_cache)
    policy.validate_plant(profile, assistance)
    with h5py.File(policy.path) as f:
        axes = [np.asarray(f[key]).ravel() for key in ["theta_rad", "velocity_rad_s", "human_torque_nm"]]
        value = np.asarray(f["value"][-1]).T
    selected = []
    if protocol_path is None:
        rng = np.random.default_rng(seed)
        pools = {
            "inside": np.flatnonzero(value < 0),
            "outside": np.flatnonzero(value > 0),
            "boundary": np.argsort(abs(value).ravel())[: min(2000, value.size)],
        }
        selected, seen = [], set()
        for group, pool in pools.items():
            added = 0
            for index in rng.permutation(pool):
                if int(index) in seen:
                    continue
                indices = np.unravel_index(index, value.shape)
                theta, speed, torque = [float(axis[i]) for axis, i in zip(axes, indices, strict=True)]
                if not profile.torque_min_nm <= torque <= profile.torque_max_nm:
                    continue
                lean = theta - np.pi / 2
                reaction = ground_reaction(
                    lean, speed, torque + exo_torque(lean, speed, profile, assistance), profile
                )
                if min(reaction["normal_n"], reaction["cop_margin_m"], reaction["friction_margin_n"]) <= 0:
                    continue
                selected.append(
                    {"group": group, "state": [theta, speed, torque], "value": float(value[indices])}
                )
                seen.add(int(index))
                added += 1
                if added == count:
                    break
    selection = None
    if protocol_path is not None:
        selection = json.loads(protocol_path.read_text())
        selected = []
        interpolator = RegularGridInterpolator(tuple(axes), value, bounds_error=True)
        for case in selection["states"]:
            selected.append(
                dict(case, value=float(interpolator(case["state"]).item()), selection_value=case["value"])
            )
    output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "source": source,
        "policy_file": str(policy.path),
        "seed": seed,
        "requested_per_group": count,
        "states": selected,
        "rollout": {
            "timestep_s": timestep_s,
            "control_period_s": control_period_s,
            "command_delay_s": command_delay_s,
        },
    }
    if selection is not None:
        protocol["selection_protocol"] = str(protocol_path)
        protocol["seed"] = selection["seed"]
        protocol["requested_per_group"] = selection["requested_per_group"]
    else:
        protocol["selection_constraints"] = {
            "human_torque_nm": [profile.torque_min_nm, profile.torque_max_nm],
            "positive_contact_margins": True,
        }
    if gradient_cache is not None:
        protocol["gradient_cache"] = json.loads((gradient_cache / "metadata.json").read_text())
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    outcomes = []
    for index, case in enumerate(selected):
        theta, speed, torque = case["state"]
        config = RunConfig(
            profile=profile.name,
            parameters="authors",
            exo=assistance,
            timestep_s=timestep_s,
            control_period_s=control_period_s,
            duration_s=round(policy.horizon_s, 12),
            lean_rad=theta - np.pi / 2,
            velocity_rad_s=speed,
            initial_torque_nm=torque,
            mt_scale=mt,
            mrtd_scale=mrtd,
            command_delay_s=command_delay_s,
        )
        result = dict(case, predicted_inside=case["value"] <= 0)
        try:
            episode = run(config, hjb=policy, daphna_target=source["target"])
        except (ValueError, RuntimeError) as error:
            result.update(status="rollout_error", error=str(error))
            if isinstance(error, PolicyCoverageError):
                result.update(
                    failed_query=error.query,
                    policy_bounds=error.bounds,
                    elapsed_s=config.duration_s - error.query["remaining_s"],
                )
        else:
            episode.save(output / f"episode_{index:02d}")
            score = episode.metrics["daphna"]
            result.update(
                status="completed",
                **{
                    key: score[key]
                    for key in ("final_state", "target_reached", "contact_valid", "valid_target_reach")
                },
            )
        outcomes.append(result)
        # Keep completed cases if a later episode or external interruption fails.
        (output / "outcomes.json").write_text(json.dumps(outcomes, indent=2, allow_nan=False) + "\n")
    import matplotlib.pyplot as plt

    projection = value.min(axis=2)
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.pcolormesh(
        axes[0] - np.pi / 2, axes[1], (projection <= 0).T, shading="nearest", cmap="Blues", vmin=0, vmax=1
    )
    for group, marker in [("inside", "o"), ("outside", "x"), ("boundary", "+"), ("boundary_inside", "^")]:
        points = np.array([case["state"] for case in selected if case["group"] == group])
        if len(points):
            axis.scatter(
                points[:, 0] - np.pi / 2,
                points[:, 1],
                marker=marker,
                label=f"Original {group}" if selection is not None else group,
                color="darkorange",
            )
    axis.set(
        xlabel="Forward lean q (rad)",
        ylabel="Angular velocity (rad/s)",
        title=(
            f"{profile.name} / {assistance}: HJB projection and preselected states\n"
            f"Grid {' x '.join(map(str, value.shape))}"
        ),
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "projection.png", dpi=160)
    plt.close(figure)
    return {"selected": len(selected), "outcomes": outcomes}


def compare(runs: dict[str, Path], output: Path) -> list[dict]:
    """Write paired outcomes; reject changed cohorts, plants, targets or missing cases."""
    if len(runs) < 2:
        raise ValueError("Provide at least two validation runs")
    reference = None
    rows, summaries, matrix = [], [], []
    for label, directory in runs.items():
        protocol_path = directory / "protocol.json"
        outcomes_path = directory / "outcomes.json"
        protocol = json.loads(protocol_path.read_text())
        outcomes = json.loads(outcomes_path.read_text())
        states = [(case["group"], case["state"]) for case in protocol["states"]]
        source = protocol["source"]
        signature = (
            states,
            source["profile"],
            source["source_model"],
            source["gravity_m_s2"],
            source["exo"],
            source["target"],
            source["duration_s"],
            source.get("mt_scale", 1),
            source.get("mrtd_scale", 1),
        )
        if reference is None:
            reference = signature
        if signature != reference:
            raise ValueError("Paired comparison requires identical states, plant, targets and horizon")
        if [(case["group"], case["state"]) for case in outcomes] != states:
            raise ValueError("Outcomes must contain every protocol state in its original order")
        statuses = []
        for index, case in enumerate(outcomes):
            if case["status"] == "rollout_error":
                category = "policy_error"
            elif case["status"] == "completed":
                category = "valid_target" if case["valid_target_reach"] else "completed_miss"
            else:
                raise ValueError(f"Unknown rollout status: {case['status']}")
            statuses.append(category)
            final = case.get("final_state", [None, None, None])
            rows.append(
                {
                    "run": label,
                    "case": index,
                    "original_group": case["group"],
                    "theta_rad": case["state"][0],
                    "velocity_rad_s": case["state"][1],
                    "human_torque_nm": case["state"][2],
                    "predicted_inside": case["predicted_inside"],
                    "value": case["value"],
                    "outcome": category,
                    "final_theta_rad": final[0],
                    "final_velocity_rad_s": final[1],
                    "final_human_torque_nm": final[2],
                    "error": case.get("error", ""),
                }
            )
        summaries.append(
            {
                "label": label,
                "source": source,
                "rollout": protocol.get("rollout"),
                "run_directory": str(directory),
                "total": len(outcomes),
                "predicted_inside": sum(case["predicted_inside"] for case in outcomes),
                "predicted_inside_reached": sum(
                    case["predicted_inside"] and status == "valid_target"
                    for case, status in zip(outcomes, statuses, strict=True)
                ),
                **{key: statuses.count(key) for key in ["valid_target", "completed_miss", "policy_error"]},
            }
        )
        matrix.append(statuses)
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    with (output / "cases.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    title = f"{source['profile']} / {source['exo']} assistance / {source['duration_s']:.3g} s"
    _plot(matrix, list(runs), [case[0] for case in reference[0]], title, output)
    return summaries


def _plot(matrix: list[list[str]], labels: list[str], groups: list[str], title: str, output: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    categories = ["valid_target", "completed_miss", "policy_error"]
    colors = ["#3b9986", "#e6b65a", "#9aa6b2"]
    names = ["Target reached + contact valid", "Completed; acceptance failed", "Rollout error"]
    values = np.array([[categories.index(status) for status in row] for row in matrix])
    figure, axis = plt.subplots(figsize=(10, 2.1 + 0.65 * len(labels)), layout="constrained")
    axis.imshow(values, cmap=ListedColormap(colors), vmin=-0.5, vmax=2.5, aspect="auto")
    axis.set_xticks(range(len(groups)), [f"{i:02d}\n{group}" for i, group in enumerate(groups)])
    axis.set_yticks(range(len(labels)), labels)
    axis.set_xticks(np.arange(-0.5, len(groups), 1), minor=True)
    axis.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=3)
    axis.tick_params(which="minor", bottom=False, left=False)
    axis.set_title("Same initial states and terminal targets · " + title, pad=16)
    axis.set_xlabel("Case and original selection group")
    axis.legend(
        handles=[Patch(facecolor=color, label=name) for color, name in zip(colors, names, strict=True)],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.28),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    for extension in ["png", "pdf"]:
        figure.savefig(output / f"outcomes.{extension}", dpi=180)
    plt.close(figure)


def main() -> None:
    """Validate one solve_hjb output directory, or compare validation runs of one frozen cohort."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("validate", help="roll out selected states of one HJB run")
    one.add_argument("--run-dir", type=Path, required=True)
    one.add_argument("--out", type=Path, required=True)
    one.add_argument("--count", type=int, default=3)
    one.add_argument("--seed", type=int, default=240805418)
    one.add_argument("--protocol", type=Path, help="Reuse this protocol's states and groups")
    one.add_argument("--dt", type=float, default=0.001, help="MuJoCo physics timestep in seconds")
    one.add_argument("--control-period", type=float, default=0.001, help="Feedback period in seconds")
    one.add_argument("--command-delay", type=float, default=0.0)
    one.add_argument(
        "--gradient-cache", type=Path, help="Create/reuse a disk gradient cache for repeated rollouts"
    )
    several = commands.add_parser("compare", help="compare validation directories of one frozen cohort")
    several.add_argument("--run", action="append", required=True, help="LABEL=validation directory")
    several.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "validate":
        result = validate(
            args.run_dir,
            args.out,
            args.count,
            args.seed,
            args.protocol,
            args.dt,
            args.control_period,
            args.gradient_cache,
            args.command_delay,
        )
        print(json.dumps(result, indent=2))
        return
    runs = {}
    for item in args.run:
        label, separator, directory = item.partition("=")
        if not separator or not label or not directory or label in runs:
            parser.error("Each --run needs a unique LABEL=DIRECTORY")
        runs[label] = Path(directory)
    summaries = compare(runs, args.out)
    keys = ["label", "total", "valid_target", "policy_error"]
    print(json.dumps([{key: row[key] for key in keys} for row in summaries], indent=2))


if __name__ == "__main__":
    main()
