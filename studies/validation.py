"""Replay 192 fixed MATLAB inputs in MuJoCo, or rerun both closed loops with MATLAB."""

import argparse
import json
from contextlib import nullcontext
from dataclasses import asdict
from itertools import product
from pathlib import Path

import h5py
import mujoco
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.io import loadmat

from src.model.mjcf import paper_xml
from src.model.pendulum import AUTHORS_PROFILES, exo_torque, ground_reaction
from src.reach.region import reference_case

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "studies/data/validation.npz"
DT, STEPS = 0.001, 1400
CONDITIONS = tuple(product(("OF", "YM", "YF", "OM"), ("none", "gc"), ("forward", "backward")))
TOLERANCE = np.array([1e-7, 1e-7, 1e-9])  # angle, speed, human torque
PRECISION = np.array([1e10, 1e10, 1e12])


def pack(root, destination):
    """Compact the final MATLAB recordings. Third differences compress smooth state histories."""
    arrays = {}
    for group, mode, direction in CONDITIONS:
        folder = root / group / f"{mode}_{direction}" / "replay"
        protocol = json.loads((folder / "protocol.json").read_text())
        priority = "forward" if group == "OF" else "primary"
        if protocol["lookup"] != priority or protocol["gradient_method"] != "central":
            raise ValueError(f"Unexpected feedback in {folder}")
        starts = np.array([case["state"] for case in protocol["states"]])
        rates = np.full((12, STEPS), np.nan)
        states = np.zeros((12, STEPS + 1, 3), dtype=np.int64)
        for index, start in enumerate(starts):
            with np.load(folder / f"case_{index:02d}.npz") as record:
                trace, rate = record["matlab_state"], record["matlab_rate"]
                np.testing.assert_array_equal(trace[0], start)
                rates[index, :len(rate)] = rate
                states[index, :len(trace)] = np.rint(trace * PRECISION)
        key = f"{group}_{mode}_{direction}"
        arrays[key + "_start"] = starts
        arrays[key + "_rate"] = rates
        arrays[key + "_delta"] = np.diff(states, n=3, axis=1, prepend=np.zeros((12, 3, 3), dtype=np.int64))
    np.savez_compressed(destination, **arrays)


def score(states, profile, mode, targets):
    """Require the full horizon, a terminal box and valid contact at every state."""
    angle, speed, torque = states[-1]
    complete = len(states) == STEPS + 1
    reached = complete and any(
        abs(angle - q) <= dq and abs(speed) <= dv and abs(torque - t) <= dt
        for q, t, dq, dv, dt in targets
    )
    for theta, velocity, human in states:
        lean = theta - np.pi / 2
        total = human + exo_torque(lean, velocity, profile, mode)
        force = ground_reaction(lean, velocity, total, profile)
        if force["normal_n"] <= 0 or min(force["cop_margin_m"], force["friction_margin_n"]) < 0:
            return complete, reached, False
    return complete, reached, True


def simulate(model, start, profile, mode, rates, engine=None, horizon=1.4):
    """Hold torque through each physics step. The next human torque integrates its bounded rate."""
    data = mujoco.MjData(model)
    data.qpos[0], data.qvel[0], torque = start - [np.pi / 2, 0, 0]
    states = [start]
    for i in range(STEPS):
        if engine is None:
            if np.isnan(rates[i]):  # The MATLAB controller left the policy domain.
                break
            rate = rates[i]
            device = exo_torque(data.qpos[0], data.qvel[0], profile, mode)
        else:
            import matlab.engine

            query = [*states[-1], horizon - i * DT]
            try:
                rate, device = engine.author_hjb_feedback(matlab.double([query]), nargout=2)
            except matlab.engine.MatlabExecutionError as error:
                if "ExoBalance:PolicyDomain" not in str(error) and "State/time outside exported domains" not in str(error):
                    raise
                break
        if not profile.rate_min_nm_s <= rate <= profile.rate_max_nm_s:
            raise ValueError("Torque rate outside model limits")
        data.ctrl[:] = [torque, device]
        mujoco.mj_step(model, data)
        torque += DT * rate
        states.append([data.qpos[0] + np.pi / 2, data.qvel[0], torque])
    return np.asarray(states)


def resolution(group, mode):
    # The original OF baseline used a finer angle grid. GC needs 53 torque nodes in YM and OM.
    angles = 101 if group == "OF" and mode == "none" else 51
    torques = 53 if mode == "gc" and group in ("YM", "OM") else 51
    return angles, torques


def check_policy(root, group, mode, direction, starts):
    """Reject a mismatched solve before running the frozen cohort in MATLAB."""
    folder = root / group / f"{mode}_{direction}/solve"
    for file in ("source/@LiftedInvPendExo/dynamics.m", "source/@LiftedInvPendExo/optCtrl.m"):
        if not (folder / file).is_file():
            raise FileNotFoundError(folder / file)
    summary = json.loads((folder / "summary.json").read_text())
    angles, torques = resolution(group, mode)
    shape = [angles, 289 if direction == "forward" else 225, torques]
    if (summary["profile"], summary["exo"], summary["direction"], summary["resolution"]) != (
        group, mode, direction, shape
    ):
        raise ValueError(f"Unexpected model or grid in {folder}")
    model = loadmat(folder / "source_model.mat", simplify_cells=True)["model"]
    params = loadmat(folder / "source_target.mat", simplify_cells=True)["problemParams"]
    case = reference_case(group, direction, mode)
    np.testing.assert_allclose([model[k] for k in ("m", "h", "tauMin", "tauMax", "uMin", "uMax")],
                               [case.mass, case.height, *case.tau, *case.rate], rtol=0, atol=1e-12)
    with h5py.File(folder / "policy.mat") as file:
        contract = json.loads("".join(map(chr, file["contract_json"][:].ravel())))
        if (file["value"].shape != (141, *shape[::-1]) or contract["exo"] != summary["source_assistance"]
                or contract["assistance_law"] != "paper-gc-exact-v2"
                or contract["torque_boundary"] != "admissible-rate-v1"):
            raise ValueError(f"Unexpected policy history or control contract in {folder}")
        for name, expected in asdict(AUTHORS_PROFILES[group]).items():
            if name != "name":
                np.testing.assert_allclose(contract["profile"][name], expected, atol=1e-12, rtol=0)
        np.testing.assert_allclose(file["time_to_go_s"][:].ravel(), np.linspace(0, 1.4, 141), atol=1e-12, rtol=0)
        axes = tuple(file[k][:].ravel() for k in ("theta_rad", "velocity_rad_s", "human_torque_nm"))
        prediction = RegularGridInterpolator(axes, file["value"][-1].T)(starts)
        np.testing.assert_array_equal(prediction <= 0, np.arange(12) < 8)
    for key, expected in contract["target"].items():
        np.testing.assert_allclose(params["targetSets"][key], expected, rtol=0, atol=1e-12)
    for eq, tag, box in zip(("ankle", "toe"), ("Ank", "Toe"), case.targets):
        target = contract["target"]
        widths = [target[axis + tag + "Range"] for axis in ("theta", "thetaDot", "torque")]
        np.testing.assert_allclose([*target[eq + "Eq"], *widths], [box[0], 0, *box[1:]], rtol=0, atol=1e-12)


def solve_policies(out, deps):
    """Regenerate the original 16 paired lookup grids in separate MATLAB sessions."""
    import matlab.engine

    for group, mode, direction in CONDITIONS:
        angles, torques = resolution(group, mode)
        folder = out / group / f"{mode}_{direction}"
        folder.mkdir(parents=True)
        with matlab.engine.start_matlab("-nodesktop -nosplash") as engine:
            engine.addpath(str(ROOT / "src/matlab/upstream"), nargout=0)
            engine.solve_author_case(
                str(deps / "AnkleExoBRS"), str(deps), str(folder / "solve"),
                "profile", group, "exo", mode, "direction", direction,
                "resolution", matlab.double([[angles], [225], [torques]]),
                "lower_velocity_padding", 64.0 if direction == "forward" else 0.0, nargout=0,
            )


def closed_loop(engine, root, deps, folder, group, mode, direction, starts):
    """Initialize MATLAB's feedback once and keep it active for the MuJoCo queries."""
    import matlab

    peer = "backward" if direction == "forward" else "forward"
    primary = root / group / f"{mode}_{direction}/solve/policy.mat"
    other = root / group / f"{mode}_{peer}/solve/policy.mat"
    path = folder / "matlab_reference.mat"
    engine.addpath(str(ROOT / "src/matlab/upstream"), nargout=0)
    engine.author_reference(
        str(primary), str(deps / "AnkleExoBRS"), str(deps), matlab.double(starts.tolist()),
        str(path), DT, str(other), "central", "forward" if group == "OF" else "primary",
        "bounded", 1.0, nargout=0,
    )
    states = loadmat(path, variable_names=["state"])["state"]
    with h5py.File(primary) as policy:
        horizon = float(policy["time_to_go_s"][:].ravel()[-1])
    return states.reshape(STEPS + 1, 3, len(starts)).transpose(2, 0, 1), horizon


def run(out, deps, policies):
    results = []
    with np.load(DATA) as recorded:
        for group, mode, direction in CONDITIONS:
            key = f"{group}_{mode}_{direction}"
            profile = AUTHORS_PROFILES[group]
            model = mujoco.MjModel.from_xml_string(paper_xml(profile, DT))
            targets = reference_case(group, direction, mode).targets
            starts = recorded[key + "_start"]
            rates = recorded[key + "_rate"]
            folder = out / key
            folder.mkdir()
            session = nullcontext()
            if policies:
                import matlab.engine

                session = matlab.engine.start_matlab("-nodesktop -nosplash")
            with session as engine:
                if engine is not None:
                    traces, horizon = closed_loop(engine, policies, deps, folder, group, mode, direction, starts)
                else:
                    horizon = STEPS * DT
                    traces = recorded[key + "_delta"]
                    for _ in range(3):
                        traces = traces.cumsum(axis=1)
                    traces = traces / PRECISION
                for index, start in enumerate(starts):
                    expected = traces[index]
                    if engine is not None:
                        expected = expected[np.isfinite(expected).all(axis=1)]
                    else:
                        expected = expected[:np.isfinite(rates[index]).sum() + 1]
                    actual = simulate(model, start, profile, mode, rates[index], engine, horizon)
                    n = min(len(actual), len(expected))
                    error = np.max(abs(actual[:n] - expected[:n]), axis=0)
                    reference = score(expected, profile, mode, targets)
                    outcome = score(actual, profile, mode, targets)
                    matched = len(actual) == len(expected) and outcome == reference and np.all(error <= TOLERANCE)
                    results.append(dict(
                        condition=key, case=index, stratum=("inside", "boundary_inside", "outside")[index // 4],
                        steps=len(actual) - 1, matched=bool(matched), completed=outcome[0],
                        recovered=all(outcome), max_error=error.tolist(),
                    ))
                    np.savez_compressed(folder / f"case_{index:02d}.npz", matlab_state=expected, mujoco_state=actual)
    summary = dict(
        mode="closed_loop" if policies else "recorded_matlab_rates",
        cases=len(results), matched=sum(r["matched"] for r in results),
        completed=sum(r["completed"] for r in results), recovered=sum(r["recovered"] for r in results),
        inside_recovered=sum(r["recovered"] and r["case"] < 8 for r in results),
        outside_recovered=sum(r["recovered"] and r["case"] >= 8 for r in results),
    )
    (out / "cases.json").write_text(json.dumps(results, indent=2) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
    if summary["matched"] != 192:
        raise SystemExit("Recorded state or outcome mismatch. See cases.json.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check selected inputs and exit")
    parser.add_argument("--out", type=Path, default=Path("logs/validation"))
    parser.add_argument("--deps", type=Path, default=ROOT / "external/daphna")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--solve", action="store_true", help="generate policies and rerun MATLAB feedback")
    modes.add_argument("--policies", type=Path, help="reuse PROFILE/MODE_DIRECTION/solve directories")
    args = parser.parse_args()
    deps = args.deps.resolve()
    with np.load(DATA) as data:
        for group, mode, direction in CONDITIONS:
            key = f"{group}_{mode}_{direction}"
            if data[key + "_start"].shape != (12, 3) or data[key + "_rate"].shape != (12, STEPS):
                parser.error(f"Invalid recording for {key}")
            if data[key + "_delta"].shape != (12, STEPS + 1, 3):
                parser.error(f"Incomplete reference for {key}")
            if args.policies:
                check_policy(args.policies, group, mode, direction, data[key + "_start"])
    if args.solve or args.policies:
        import matlab.engine
        for name in ("AnkleExoBRS", "helperOC", "ToolboxLS/ToolboxLS/Kernel"):
            if not (deps / name).is_dir():
                parser.error(f"Missing {deps / name}")
    if args.check:
        print("Validated 16 conditions and 192 starts.")
        return
    out = args.out.resolve()
    out.mkdir(parents=True)
    if args.solve:
        solve_policies(out, deps)
        with np.load(DATA) as data:
            for group, mode, direction in CONDITIONS:
                check_policy(out, group, mode, direction, data[f"{group}_{mode}_{direction}_start"])
    run(out, deps, out if args.solve else args.policies and args.policies.resolve())


if __name__ == "__main__":
    main()
