"""Transfer the frozen Wang feedback to Beck Off trials at a 0.5 ms physics step."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import butter, sosfiltfilt

from src.control.exoskeleton import DeviceController
from src.sim.simulation import run
from studies import transfer, transfer_inputs
from studies.wang import FITS

ONSET = {"Fast": .068, "Slow": .171}
END = {"cop_cm": 400, "lab_peak_m_s": 750}  # Inclusive samples from the -250 ms controller start.
TOLERANCES = {"cop_cm": 1.5, "lab_peak_m_s": .05}  # Only for treatment effects.


def assistance(arm):
    """The baseline applies 1 Nm per ankle. Assisted conditions use only the pulse."""
    pulse = PchipInterpolator([0, .05, .2], [0, -30, 0])

    def feedback(time_s, angle_rad, velocity_rad_s, reset):
        torque = -1. if arm == "Off" else 0.
        if arm != "Off":
            elapsed = time_s - .25 - ONSET[arm]
            if 0 <= elapsed <= .2:
                torque = pulse(elapsed)
        return np.full_like(angle_rad, torque), "Nm"

    return DeviceController(feedback, Path(__file__))


def simulate(person, fit, arm, name, speed, measured, steps):
    """Hold the 1 kHz acceleration over each physics interval and score on the recorded clock."""
    cfg, gain, hold = transfer.body(
        person, fit, exo="external", device_mass_kg=2, bilateral_device_limit_nm=30,
        device_period_s=.005, device_delay_s=0., duration_s=.76, timestep_s=.001 / steps,
    )
    support = sosfiltfilt(butter(4, 20, fs=1000, output="sos"), speed)[:760]
    episode = run(
        cfg, device=assistance(arm), fixed_stance_gain=gain, stance_device_nm=-1. if arm == "Off" else 0.,
        support_accel_m_s2=np.repeat(np.gradient(support, .001), steps),
    )
    a = {k: v[::steps] for k, v in episode.arrays.items()}
    total = a["human_applied_nm"][0].copy()
    total[[2, 5]] += a["exo_applied_nm"][0]
    np.testing.assert_allclose(total, hold, atol=1e-12, rtol=0)
    ticks = np.arange(760) // 5 * 5
    np.testing.assert_allclose(a["device_sample_time_s"], ticks * .001, atol=1e-14, rtol=0)
    expected = np.full(760, -1. if arm == "Off" else 0.)
    if arm != "Off":
        elapsed = ticks - 250 - round(ONSET[arm] * 1000)
        active = (elapsed >= 0) & (elapsed <= 200)
        expected[active] = PchipInterpolator([0, 50, 200], [0, -30, 0])(elapsed[active])
    np.testing.assert_allclose(a["exo_applied_nm"], np.repeat(expected[:, None], 2, axis=1), atol=1e-12, rtol=0)
    cop = np.where(a["normal_n"] > 1e-6, a["cop_m"], np.nan)
    values = transfer_inputs.endpoints(cop, np.gradient(a["com_x_m"], .001), support)
    row = dict(
        subject=person["subject"], trial=name, fold=fit["fold"], arm=arm,
        first_nm_ms=transfer.first(abs(a["exo_applied_nm"][:, 0]) > 0) - 250,
        violations_ms={k: t - 250 for k, t in transfer.violations(a).items()},
        values={k: float(v) if np.isfinite(v) else None for k, v in values.items()},
    )
    if steps == 2:
        indices = [270, 330, 400]  # 20, 80 and 150 ms after the platform starts.
        row["error_cm"] = (100 * (cop[indices] - cop[250]) - measured[indices] + measured[250]).tolist()
    return row


def _admissible(record, name):
    """Require a finite endpoint and uninterrupted standing through the requested sample."""
    return record["values"][name] is not None and all(
        ms > END[name] - 250 for ms in record["violations_ms"].values()
    )


def _scores(index, pairs, fold, treatment):
    """Score within-dose repeats before weighting people equally for one frozen fold."""
    people = []
    for p in pairs:
        name, person = p["endpoint"], p["subject"]
        trials = [r["trial"] for r in p["off"]]
        off = [index[person, t, fold, "Off"] for t in trials]
        selected = [index[person, t, fold, p["arm"]] for t in trials] if treatment else off
        values = [r["values"][name] for r in selected]
        row = dict(subject=person, n=len(off), valid=all(_admissible(r, name) for r in selected))
        row["mean"] = mean(values) if None not in values else None
        if treatment:
            base = mean(r["values"][name] for r in off)
            row["delta"] = row["mean"] - base if row["mean"] is not None else None
        elif len(off) > 1:
            obs = [r["value"] for r in p["off"]]
            residual = [v - mean(obs[:i] + obs[i+1:]) for i, v in enumerate(obs)]
            row["repeat_msq"] = mean(r*r for r in residual)
            row["model_msq"] = mean(
                (v - o)**2 for v, o in zip(values, obs, strict=True)
            ) if None not in values else None
        people.append(row)
    score = dict(fold=fold, people=people, compliant=all(r["valid"] for r in people))
    if treatment:
        if score["compliant"]:
            score["delta"] = mean(r["delta"] for r in people)
    else:
        repeat = [r for r in people if r["n"] > 1]
        score["repeat_rmse"] = mean(r["repeat_msq"] for r in repeat)**.5
        model = [r["model_msq"] for r in repeat]
        error = mean(model)**.5 if None not in model else None
        score["model_rmse"] = error
        score["passed"] = (
            score["compliant"] and len(repeat) >= 2 and error is not None and error < score["repeat_rmse"]
        )
    return score


def _inputs(pairs, gates=None):
    """Use unique Off inputs and enable pulses only for eligible comparisons."""
    inputs = {}
    for p in pairs:
        arm, name = p["arm"], p["endpoint"]
        if gates is None:
            arm = "Off"
        elif not gates[arm][name]["passed"] or (arm == "Slow" and name == "cop_cm"):
            continue
        for t in p["off"]:
            inputs[p["subject"], t["trial"], arm] = p
    return inputs


def report(records, pairs, timing, simulate=None):
    """Apply the baseline gates before enabling or reading any pulse contrasts."""
    groups = {
        (arm, name): [p for p in pairs if p["arm"] == arm and p["endpoint"] == name]
        for arm in ("Fast", "Slow") for name in END
    }
    sizes = [(len({p["subject"] for p in group}), sum(len(p["off"]) for p in group))
             for group in groups.values()]
    if sizes != [(6, 20), (4, 16), (5, 21), (3, 13)]:
        raise ValueError("Unexpected subject counts or repeated trials in the four Beck comparisons")
    summary = {"Fast": {}, "Slow": {}}
    folds = [f["fold"] for f in FITS]
    expected = set()
    for treatment in ((False, True) if timing else (False,)):
        inputs = _inputs(pairs, summary if treatment else None)
        if simulate and inputs:
            records.extend(simulate(inputs))
        expected.update((p, t, f, a) for p, t, a in inputs for f in folds)
        index = {(r["subject"], r["trial"], r["fold"], r["arm"]): r for r in records}
        if len(index) != len(records) or not expected.issubset(index):
            raise ValueError("Duplicate or missing Beck trials")
        for (arm, name), group in groups.items():
            if treatment and not (summary[arm][name]["passed"] and (arm != "Slow" or name != "cop_cm")):
                continue
            scores = [_scores(index, group, f, treatment) for f in folds]
            if not treatment:
                summary[arm][name] = dict(baseline=scores, passed=all(s["passed"] for s in scores))
                continue
            item = summary[arm][name]
            item["pulse"] = scores
            if all(s["compliant"] for s in scores):
                delta = mean(s["delta"] for s in scores)
                observed = mean(p["on_minus_off"]["value"] for p in group)
                item.update(
                    delta=delta, observed=observed, error=delta - observed,
                    same_sign=bool(np.sign(delta) == np.sign(observed)),
                    within=abs(delta - observed) <= TOLERANCES[name],
                    zero_error=abs(observed), descriptive=abs(observed) <= TOLERANCES[name],
                )
    if set(index) != expected:
        raise ValueError("Unexpected trials outside the baseline-gated comparison")
    return summary


def evaluate(args, timing=False):
    """Timing uses the original 1 ms simulation. Cross-validation never runs assisted arms."""
    source = args.source
    if source and (source / "pairs.json").exists():
        pairs = json.loads((source / "pairs.json").read_text())["pairs"]
    else:
        workbook = args.workbook or Path("external/beck/data_file_S1.xlsx")
        pairs, raw = transfer_inputs.timing(workbook, args.flat)
    inputs = _inputs(pairs)
    if len(inputs) != 25 or len(pairs) != 18:
        raise ValueError("Expected 25 unique Off inputs in 18 matched comparisons")
    records = []
    if source:
        if not timing and (source / "timing.json").exists():
            data = json.loads((source / "timing.json").read_text())
            records = [dict(r, arm="Off") for r in data if r["arm"] == "step_500us"]
        else:
            records = json.loads((source / "trials.json").read_text())
            if any(("error_cm" in row) == timing for row in records):
                raise ValueError("Use 1 ms records for timing and 0.5 ms records for cross-validation")
    else:
        keys = list(zip(raw["Subject"], raw["Trial"], strict=True))
        indices = {(s, t): keys.index((s, t)) for s, t, _ in inputs}
        if any(raw["exo"][i] != 1 for i in indices.values()):
            raise ValueError("Every transfer input must come from an Off trial")

    def batch(jobs):
        rows = []
        for (subject, trial, arm), person in jobs.items():
            i = indices[subject, trial]
            speed = raw["Velocity_X"][i, 250:1500] / 100
            measured = raw["COP_X"][i, 250:1010] / 10
            for fit in FITS:
                rows.append(simulate(person, fit, arm, trial, speed, measured, 1 if timing else 2))
        return rows

    reports = {"pairs": {"pairs": pairs}}
    if not timing and args.joint_data:
        from studies.beck_selection import rescore

        reports["selection"] = rescore(args.joint_data, pairs)
    if args.check and not source:
        print("Beck S1 and series matched 25 unique Off inputs in 18 comparisons")
        return
    summary = report(records, pairs, timing, None if source else batch)
    passed = sum(row["passed"] for arm in summary.values() for item in arm.values() for row in item["baseline"])
    print(f"Beck baseline passes {passed}/16, pulse trials {sum(r['arm'] != 'Off' for r in records)}")
    if not args.check:
        transfer.save(args.out, trials=records, summary=summary, **reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    transfer.options(parser)
    parser.add_argument("--joint-data", type=Path, help="also rescore the eight-candidate joint_data.json archive")
    args = parser.parse_args()
    args.out = args.out or Path("logs/beck")
    if not args.check and args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    evaluate(args)


if __name__ == "__main__":
    main()
