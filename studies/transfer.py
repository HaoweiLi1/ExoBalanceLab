"""Evaluate the age threshold or the baseline-gated assistance timing study."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import mean

import mujoco
import numpy as np

from src.model.mjcf import compile_model
from src.sim.evaluation import standing_contact_criteria
from src.sim.simulation import run
from studies import transfer_inputs
from studies.wang import BASE, FITS, transfer_feedback


def body(person, fit, **settings):
    """Apply one frozen fold without fitting the target participant's responses."""
    config = replace(BASE, mass_kg=person["mass_kg"], height_m=person["height_m"], **settings)
    return transfer_feedback(config, fit)


def first(mask):
    return int(mask.argmax()) if mask.any() else None


def violations(arrays):
    rules = standing_contact_criteria(arrays)
    rules["height"] = arrays["com_z_m"] > .6 * arrays["com_z_m"][0]
    return {key: first(~ok) for key, ok in rules.items() if not ok.all()}


def triangle(cm):
    """Reconstructed triangular velocity, normalized to its displacement at 1 ms."""
    duration_ms = 265 + 5 * cm
    shape = np.maximum(0., 1 - abs(2 * np.arange(901) / duration_ms - 1))
    velocity = -10 * cm * shape / shape.sum()
    return np.diff(velocity, append=0.) * 1000


def progress(episode, height):
    """Track the center of mass relative to the moving ankles and forefoot landmarks."""
    model, data = compile_model(episode.xml)
    feet = [model.body(side + "_foot").id for side in ("left", "right")]
    # Fifth metatarsal relative to the lateral malleolus, as a fraction of height.
    offset = np.array([.06198154574472619, 0., -.039]) * height
    com = episode.arrays["com_x_m"]
    ankles, front = np.empty_like(com), np.empty_like(com)
    for i, q in enumerate(episode.arrays["qpos"]):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        ankles[i] = data.xpos[feet, 0].mean()
        front[i] = ankles[i] + data.xmat[feet, :3].mean(axis=0) @ offset
    return front - com, com - ankles


def threshold(person, fit):
    """Stop at the first anterior crossing or the 25 cm apparatus limit."""
    profile = person["group"][0] + person["sex"][0].upper()
    cfg, gain, hold = body(person, fit, profile=profile, duration_s=.901)
    rows = []
    for cm in range(2, 26):
        episode = run(cfg, fixed_stance_gain=gain, support_accel_m_s2=triangle(cm))
        arrays = episode.arrays
        np.testing.assert_allclose(arrays["human_applied_nm"][0], hold, atol=1e-12, rtol=0)
        margin, relative = progress(episode, cfg.height_m)
        breaks = np.flatnonzero(np.r_[True, np.diff(relative) >= 0, True])
        crossed = first(margin < 0)
        rows.append(dict(
            cm=cm, extrapolated=not 11 <= cm <= 19, crossing_ms=crossed,
            backward_ms=int(np.diff(breaks).max()) - 1, margin_m=float(margin.min()),
            violations_ms=violations(arrays),
        ))
        if crossed is not None:
            break
    return dict(subject=person["subject"], group=person["group"], fold=fit["fold"], trials=rows)


def _limit(rows):
    """Keep nonmonotone outcomes distinct from one-sided threshold observations."""
    crossing = rows[-1]["crossing_ms"] is not None
    boundary = rows[-1]["cm"] - 1 if crossing else None
    state = "right" if not crossing else "left" if boundary == 1 else "observed"
    bound = dict(state=state, cm=boundary if state == "observed" else None)
    success = [r["crossing_ms"] is None and r["backward_ms"] >= 500 for r in rows]
    failure = next((i for i, ok in enumerate(success) if not ok), None)
    primary = bound
    if failure is not None and rows[failure]["crossing_ms"] is None:
        if any(success[failure:]) or not any(success):
            primary = dict(state="reversed" if any(success) else "no_success", cm=None)
        else:
            primary = dict(state="observed", cm=rows[failure]["cm"] - 1)
    return dict(primary=primary, anterior=bound)


def _threshold_report(records):
    """Summarize complete thresholds and one-sided or unresolved cases without imputation."""
    people = []
    for r in records:
        rows = r["trials"]
        if not rows or len(rows) > 24 or any(t["cm"] != cm for cm, t in enumerate(rows, 2)):
            raise ValueError("Expected consecutive threshold doses from 2 cm through at most 25 cm")
        if any(t["crossing_ms"] is not None for t in rows[:-1]) or (
            rows[-1]["crossing_ms"] is None and rows[-1]["cm"] != 25
        ):
            raise ValueError("Dose sequence must stop at the first anterior crossing or 25 cm")
        people.append(dict(
            subject=r["subject"], fold=r["fold"], group=r["group"], **_limit(rows),
        ))
    summary = {}
    for rule in ("primary", "anterior"):
        estimates = []
        for fold in range(3, 7):
            means = {}
            for group, n in (("Young", 5), ("Old", 6)):
                cells = [p[rule] for p in people if p["fold"] == fold and p["group"] == group]
                if len(cells) != n:
                    raise ValueError(f"Incomplete {group} group for fold {fold}")
                means[group] = _threshold_mean(cells)
            estimates.append(dict(fold=fold, **_contrast(means)))
        summary[rule] = dict(folds=estimates, pooled=_contrast({
            g: _combine([e[g] for e in estimates]) for g in ("Young", "Old")
        }))
    return dict(people=people, **summary)


def _threshold_mean(cells):
    """Bound nonnegative left-censored thresholds and leave missing upper limits open."""
    if any(c["state"] in ("reversed", "no_success") for c in cells):
        return None
    lows = [c["cm"] if c["cm"] is not None else 25 if c["state"] == "right" else 0 for c in cells]
    highs = [c["cm"] if c["cm"] is not None else 2 for c in cells]
    return [mean(lows), None if any(c["state"] == "right" for c in cells) else mean(highs)]


def _combine(bounds):
    """Average the four sets of bounds with equal fold weights."""
    if None in bounds:
        return None
    return [mean(v) if None not in v else None for v in zip(*bounds, strict=True)]


def _contrast(means):
    """Compare a full group contrast to the rounded 4.4 cm reference."""
    young, old = means["Young"], means["Old"]
    result = dict(means)
    if young is not None and old is not None:
        result["difference_cm"] = [
            None if old[1] is None else young[0] - old[1],
            None if young[1] is None else young[1] - old[0],
        ]
        if young[0] == young[1] and old[0] == old[1]:
            result.update(error_cm=young[0] - old[0] - 4.4, older_lower=young[0] > old[0])
    return result


def age_study(args):
    source = args.source
    if source:
        reference = json.loads((source / "reference.json").read_text())
        records = json.loads((source / "trials.json").read_text())
    else:
        reference = transfer_inputs.threshold(args.workbook or Path("external/koushyar/S2.xlsx"))
    people = reference["people"]
    expected = {(p["subject"], p["group"], f["fold"]) for p in people for f in FITS}
    if len(expected) != 44:
        raise ValueError("Expected eleven participants and four frozen folds")
    if args.check and not source:
        print("Koushyar S2 and four frozen folds available")
        return
    if not source:
        records = [threshold(p, f) for p in people for f in FITS]
    if len(records) != 44 or {(r["subject"], r["group"], r["fold"]) for r in records} != expected:
        raise ValueError("Incomplete set of participant and fold combinations")
    summary = _threshold_report(records)
    reversed_count = sum(p["primary"]["state"] == "reversed" for p in summary["people"])
    doses = [t for r in records for t in r["trials"]]
    print(f"Observed gap {reference['young_minus_old_cm']:.3f} cm, reversals {reversed_count}/44, "
          f"extrapolated {sum(t['extrapolated'] for t in doses)}/{len(doses)}")
    if not args.check:
        save(args.out, reference=reference, trials=records, summary=summary)


def save(out: Path, **reports):
    out.mkdir(parents=True, exist_ok=False)
    for name, data in reports.items():
        (out / f"{name}.json").write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")


def options(parser):
    parser.add_argument("--workbook", type=Path, help="Koushyar S2.xlsx or Beck data_file_S1.xlsx")
    parser.add_argument("--flat", type=Path, default=Path("external/beck/beck_flat.mat"),
                        help="Beck series converted by studies/export_beck_series.m")
    parser.add_argument("--out", type=Path, help="new output directory")
    parser.add_argument("--source", type=Path, help="rescore a previous study directory without simulation")
    parser.add_argument("--check", action="store_true", help="verify inputs without running simulations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["threshold", "timing"])
    options(parser)
    args = parser.parse_args()
    args.out = args.out or Path("logs") / args.study
    if not args.check and args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    if args.study == "threshold":
        age_study(args)
    else:
        from studies.beck import evaluate

        evaluate(args, timing=True)


if __name__ == "__main__":
    main()
