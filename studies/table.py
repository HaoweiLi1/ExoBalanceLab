"""Recompute the twenty Table II comparisons at fixed terminal times of 1.4 and 1.8 s."""

import argparse
import csv
import json
from collections import Counter
from dataclasses import replace
from decimal import Decimal, ROUND_HALF_UP
from itertools import product
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

from src.reach.region import POPULATIONS, bracket, net_change, reference_case

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "studies/data/table.npz"
TIMES = (1.4, 1.8)
DIRECTIONS = ("forward", "backward")
MODES = ("none", "gc", "pd")
CELLS = tuple(product(POPULATIONS, DIRECTIONS, MODES[1:]))
PLATFORM = tuple(f"{p}_{mode}_{d}" for p, mode, d in product(POPULATIONS, MODES, DIRECTIONS))
CONTROLS = ("upstream_YF_none_forward", "upstream_YF_gc_forward")


def contour(field):
    """Keep all four vertices of cells touching zero. Other bilinear cells need only their sign."""
    cells = np.lib.stride_tricks.sliding_window_view(field, (2, 2))
    crosses = (cells.min(axis=(2, 3)) <= 0) & (cells.max(axis=(2, 3)) >= 0)
    keep = np.zeros_like(field, dtype=bool)
    for i, j in product(range(2), repeat=2):
        keep[i:i + crosses.shape[0], j:j + crosses.shape[1]] |= crosses
    return np.where(keep, field, np.sign(field))


def pack(root, destination):
    """Build the compact inputs from results/daphna. No area or verdict is stored."""
    record = root / "balance_hjb/record"
    targets = json.loads((record / "targets.json").read_text())
    values = {}
    with (root / "publication_crosscheck/table_ii.csv").open() as stream:
        for row in csv.DictReader(stream):
            p, direction, mode = row["population"], row["direction"], row["device"].lower()
            prefix = ("pd_" if mode == "pd" else "") + f"{p.lower()}_{direction}"
            path = root / "certified_regions" / prefix
            edges = np.genfromtxt(f"{path}_edges.csv", delimiter=",", skip_header=1)
            outer = json.loads(Path(f"{path}_outer.json").read_text())
            widths = [edges[:, 0]]
            for i, arm in enumerate(("none", "gc")):
                widths.append(np.nan_to_num(edges[:, 2 + 2*i] - edges[:, 1 + 2*i]))
                widths.append([c["width"] for c in outer[arm]["columns"]])
            values[f"{p}_{mode}_{direction}_widths"] = np.array(widths)
            values[f"{p}_{mode}_{direction}_paper"] = float(row["paper_pct"])
    for name in PLATFORM + CONTROLS:
        with np.load(record / f"{name}.npz") as data:
            np.testing.assert_allclose(data["time_s"], TIMES)
            values[name] = np.stack([contour(field) for field in data["projected_value"]])
            values[name + "_theta"] = data["theta_rad"]
            values[name + "_speed"] = data["velocity_rad_s"]
        if name in PLATFORM:
            key = name.rsplit("_", 1)[0]
            values[key + "_target"] = json.dumps(targets[key]["target"])
    np.savez_compressed(destination, **values)


def area(theta, velocity, field, direction):
    """Integrate the nonpositive bilinear region with 64 Gauss nodes per angle interval."""
    # The sign split is at zero speed, usually between grid points.
    i = np.searchsorted(velocity, 0)
    zero = field[:, i - 1] + (-velocity[i - 1] / (velocity[i] - velocity[i - 1])) * (field[:, i] - field[:, i - 1])
    if direction == "forward":
        velocity, field = np.r_[0, velocity[i:]], np.column_stack((zero, field[:, i:]))
    else:
        velocity, field = np.r_[velocity[:i], 0], np.column_stack((field[:, :i], zero))
    nodes, weights = np.polynomial.legendre.leggauss(64)
    widths = np.zeros(len(theta) - 1)
    for node, weight in zip(nodes, weights):
        v = field[:-1] + (node + 1) / 2 * (field[1:] - field[:-1])
        left, right = v[:, :-1], v[:, 1:]
        crossing = np.divide(left, left - right, out=np.zeros_like(left), where=left != right)
        fraction = np.where(left <= 0, np.where(right <= 0, 1, crossing), np.where(right <= 0, 1 - crossing, 0))
        widths += weight * (fraction @ np.diff(velocity))
    return float(widths @ np.diff(theta) / 2)


def solve(group, mode, direction, deps, folder, target):
    """Compute the two fixed-time projections with the archived HJB target, including PD widths."""
    import matlab.engine

    folder.parent.mkdir(exist_ok=True)
    frozen = folder.with_suffix(".mat")
    savemat(frozen, {"target": target, "target_diagnostics": {"frozen": True}}, oned_as="column")
    with matlab.engine.start_matlab("-nodesktop -nosplash") as engine:
        engine.addpath(str(ROOT / "src/matlab/platform"), nargout=0)
        engine.solve_hjb(
            str(deps / "AnkleExoBRS"), str(deps), str(folder),
            "profile", group, "exo", mode, "direction", direction,
            "resolution", matlab.double([[225], [225], [225]]), "duration_s", 1.8,
            "output_step_s", 0.01, "projection_s", 1.4, "velocity_buffer_rad_s", 0.5,
            "method", "none", "target_definition", "recomputed", "frozen_target_file", str(frozen),
            "torque_grid", True, "stream", "area", "quiet", True, nargout=0,
        )
    fields = []
    for time, filename in zip(TIMES, ("intermediate.mat", "projection.mat")):
        data = loadmat(folder / filename, simplify_cells=True)
        np.testing.assert_allclose(data["time_s"], time)
        fields.append(data["projected_value"])
    return data["theta_rad"], data["velocity_rad_s"], fields


def search(group, mode, direction, angles, workers, out):
    """Run the current spline search. The historical PD trajectory search reused the GC boxes."""
    case = reference_case(group, direction, "gc" if mode == "pd" else mode)
    if mode == "pd":
        kp = case.geometry["mgl"]
        case = replace(case, pd=(kp, 0.3 * np.sqrt(case.geometry["inertia"] * kp)))
    result = bracket(case, angles, workers=workers)
    (out / f"{group}_{mode}_{direction}.json").write_text(json.dumps(result))
    return result


def compare(data, args):
    """Each change uses the matching model's own power-off area as denominator."""
    areas, fresh = {}, {}
    for key in PLATFORM + CONTROLS:
        group, mode, direction = key.rsplit("_", 2)
        if key in PLATFORM and args.solve:
            target = json.loads(str(data[f"{group}_{mode}_target"]))
            grid = solve(group, mode, direction, args.deps.resolve(), args.out.resolve() / "hjb" / key, target)
        else:
            grid = data[key + "_theta"], data[key + "_speed"], data[key]
        theta, speed, fields = grid
        if np.shape(fields) != (2, 225, 225) or not np.isfinite(fields).all():
            raise ValueError(f"Invalid HJB projections for {key}")
        areas[key] = [area(theta, speed, field, direction) for field in fields]
        if key in PLATFORM and args.search:
            angles = data[f"{group}_gc_{direction}_widths"][0]
            fresh[key] = search(group, mode, direction, angles, args.workers, args.out)
    upstream = areas["upstream_YF_gc_forward"][-1] - areas["upstream_YF_none_forward"][-1]
    for group, direction, mode in CELLS:
        key, off = f"{group}_{mode}_{direction}", f"{group}_none_{direction}"
        paper = float(data[key + "_paper"])
        if args.search:
            change = net_change(fresh[key], fresh[off])
        else:
            angles, *widths = data[key + "_widths"]
            a, b, c, d = np.trapezoid(widths, angles, axis=1)
            change = net_change(dict(inner_area=c, outer_area=d), dict(inner_area=a, outer_area=b))
        lo, point, hi = change["lowest"], change["inner_estimate"], change["highest"]
        uncertain = lo <= 0 <= hi
        trajectory = "undetermined" if uncertain else "same" if point * paper > 0 else "opposite"
        for index, time in enumerate(TIMES):
            net = 100 * (areas[key][index] / areas[off][index] - 1)
            reasons = []
            if abs(net) < 2:
                reasons.append("small_effect")
            if uncertain:
                reasons.append("interval_contains_zero")
            elif net * lo < 0:
                reasons.append("trajectory_conflict")
            if key == "YF_gc_forward" and net * upstream <= 0:
                reasons.append("upstream_conflict")
            verdict = "undetermined" if reasons else "same" if net * paper > 0 else "opposite"
            yield dict(
                population=group, direction=direction, device=mode, time_s=time, paper_pct=paper,
                off_area=areas[off][index], assisted_area=areas[key][index], hjb_pct=net,
                lower_pct=lo, inner_pct=point, upper_pct=hi,
                trajectory_verdict=trajectory if time == 1.8 else "",
                hjb_verdict=verdict if time == 1.8 else "", reasons=",".join(reasons) if time == 1.8 else "",
                printed_match=Decimal(str(net)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP) == Decimal(str(paper)),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("logs/table"))
    parser.add_argument("--check", action="store_true", help="check the requested inputs and exit")
    parser.add_argument("--solve", action="store_true", help="run the 30 platform MATLAB HJB solves")
    parser.add_argument("--deps", type=Path, default=ROOT / "external/daphna")
    parser.add_argument("--search", action="store_true", help="rerun the platform spline and barrier search")
    parser.add_argument("--workers", type=int, default=1, help="worker count for --search")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.solve:
        import matlab.engine
        for name in ("AnkleExoBRS", "helperOC", "ToolboxLS/ToolboxLS/Kernel"):
            if not (args.deps / name).is_dir():
                parser.error(f"Missing {args.deps / name}")
    with np.load(DATA) as data:
        if args.check:
            for key in PLATFORM + CONTROLS:
                field = data[key]
                if field.shape != (2, 225, 225) or not np.isfinite(field).all():
                    parser.error(f"Invalid HJB fields for {key}")
                for axis in ("theta", "speed"):
                    grid = data[f"{key}_{axis}"]
                    if grid.shape != (225,) or not (np.diff(grid) > 0).all():
                        parser.error(f"Invalid {axis} axis for {key}")
                if key in PLATFORM:
                    json.loads(str(data[key.rsplit("_", 1)[0] + "_target"]))
            for p, d, mode in CELLS:
                if data[f"{p}_{mode}_{d}_widths"].shape[0] != 5:
                    parser.error(f"Missing widths for {p} {mode} {d}")
            print("Checked 32 HJB fields at two horizons and trajectory columns for 20 cells.")
            return
        args.out.mkdir(parents=True)
        rows = list(compare(data, args))
    with (args.out / "table_ii.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    primary = [r for r in rows if r["time_s"] == 1.8]
    summary = dict(
        hjb_source="platform_solve" if args.solve else "archived_contours",
        trajectory_source="platform_search" if args.search else "archived_edges",
        upstream_control="archived_YF_forward", time_s=1.8,
        trajectory=Counter(r["trajectory_verdict"] for r in primary),
        hjb=Counter(r["hjb_verdict"] for r in primary),
        printed_matches=sum(r["printed_match"] for r in primary),
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
