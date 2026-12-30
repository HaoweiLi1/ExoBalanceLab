"""Compare 13 non-ideal gravity-compensation settings with power off on the weak OF grid."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from examples.benchmark import GRID, PROTOCOL, episode_record
from src.model.pendulum import PROFILES
from src.sim.simulation import run

REFERENCE = replace(PROTOCOL, profile="wOF", human_feedback="fixed", exo="gc", fixed_device_limit_nm=34)
CONDITIONS = {
    "off": replace(REFERENCE, exo="none"),
    "reference": REFERENCE,
    "limit10": replace(REFERENCE, fixed_device_limit_nm=10),
    "limit80": replace(REFERENCE, fixed_device_limit_nm=80),
    "short": replace(REFERENCE, gc_length_ratio=0.8),
    "long": replace(REFERENCE, gc_length_ratio=1.2),
    **{
        f"{mode}{ms}": replace(REFERENCE, device_delay_s=ms / 1000, gc_first_order=mode == "approx")
        for mode in ("queue", "approx") for ms in (64, 129, 193, 257)
    },
}
FACTORS = {
    "limit": ("limit10", "reference", "limit80"),
    "length": ("short", "reference", "long"),
    "delay": ("reference", *[k for k in CONDITIONS if k.startswith(("queue", "approx"))]),
}


def check_torque(episode):
    """Independently reconstruct the delayed command at every physics step."""
    cfg, data = episode.config, episode.arrays
    shift = round(cfg.device_delay / cfg.timestep_s)
    stride = round(cfg.device_period / cfg.timestep_s)
    steps = np.arange(len(data["time_s"]))
    ticks = steps[::stride]
    updates = ticks[ticks + shift < len(steps)] + shift
    samples = updates if cfg.gc_first_order else ticks
    angle = data["lean_rad"][samples]
    if cfg.gc_first_order:
        angle = angle - cfg.device_delay * data["velocity_rad_s"][samples]
    stiffness = PROFILES[cfg.profile].stiffness_nm * cfg.gc_length_ratio
    raw = -stiffness * np.sin(angle) if cfg.exo == "gc" else np.zeros_like(angle)
    clipped = np.clip(raw, -cfg.fixed_device_limit_nm, cfg.fixed_device_limit_nm)
    for key, times in (("requested", samples), ("applied", updates)):
        held = np.searchsorted(times, steps, side="right")
        np.testing.assert_allclose(data[f"exo_{key}_nm"][:, 0], np.r_[0, clipped][held], atol=1e-10, rtol=0)
    return dict(requests=len(samples), updates=len(updates), saturated=int(sum(abs(raw) > cfg.fixed_device_limit_nm)))


def evaluate(index):
    lean, speed = GRID[index]
    rows = {}
    for name, condition in CONDITIONS.items():
        config = replace(condition, lean_rad=lean, velocity_rad_s=speed)
        episode = run(config)
        rows[name] = dict(index=index, case=name, lean_rad=lean, speed_rad_s=speed,
                          limit_nm=config.fixed_device_limit_nm, length_ratio=config.gc_length_ratio,
                          delay_ms=round(config.device_delay * 1000), approximation=config.gc_first_order,
                          **episode_record(episode), **check_torque(episode))
        if name == "reference":
            # Zero delay must give identical traces under both implementations.
            other = run(replace(config, gc_first_order=True))
            for key, signal in episode.arrays.items():
                np.testing.assert_array_equal(signal, other.arrays[key], err_msg=key)
    return rows


def summarize(grid):
    def contrast(states, names):
        off = {s["off"]["index"] for s in states if s["off"]["recovered"]}
        result = {"starts": len(states), "off": len(off)}
        for name in names:
            on = {s[name]["index"] for s in states if s[name]["recovered"]}
            result[name] = dict(recovered=len(on), gained=sorted(on - off), lost=sorted(off - on))
        return result

    report = {"all": contrast(grid, list(CONDITIONS)[1:])}
    for factor, names in FACTORS.items():
        # Each sensitivity comparison must use a common set of initially valid starts.
        valid = [s for s in grid if all(s[k]["first_contact_violation_s"] != 0 for k in ("off", *names))]
        report[factor] = contrast(valid, names)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("logs/limits"))
    parser.add_argument("--check", action="store_true", help="validate the protocol without executing trials")
    args = parser.parse_args()
    for config in CONDITIONS.values():
        config.validate()
    if args.check:
        return
    args.out.mkdir(parents=True, exist_ok=False)
    grid = []
    with ProcessPoolExecutor(args.workers) as pool, (args.out / "limits.csv").open("x", newline="") as stream:
        for rows in pool.map(evaluate, range(len(GRID))):
            if not grid:
                writer = csv.DictWriter(stream, fieldnames=rows["off"].keys())
                writer.writeheader()
            writer.writerows(rows.values())
            grid.append(rows)
            stream.flush()
    report = json.dumps(summarize(grid), indent=2)
    (args.out / "summary.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
