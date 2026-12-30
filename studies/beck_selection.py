"""Rescore frozen Wang/Beck calibration trials, including held-out choices and fallback rules."""

import json
from pathlib import Path

import numpy as np

from studies.beck import report
from studies.wang_recordings import DEVELOPMENT, STARTS


def pressure(row):
    return np.array([20. if value is None else value for value in row["error_cm"]])


def training_terms(rows, name, fold, held, trials):
    """Exclude the held Wang fold and all trials of the held Beck participant."""
    people = [p for p in DEVELOPMENT if p != fold]
    windows = [rows["fit", name, fold, p, t, 72, 10] for p in people for t in (2, 3)]
    ratios = [np.divide(w["error"], w["power"])[[0, 2, 3]] for w in windows]
    invalid = [not w["standing"] or w["full_height_ratio"] <= .6 or w["valid_fraction"] != 1 for w in windows]
    modes = [rows["modes", name, fold, p]["modes"] for p in people]
    errors, violations = [], []
    for person, names in trials.items():
        if person == held:
            continue
        records = [rows["beck", name, fold, person, t] for t in names]
        errors.append(np.mean([pressure(r) ** 2 for r in records]))
        for r in records:
            earliest = min(r["violations_ms"].values(), default=np.inf)
            violations.extend([earliest <= 150, earliest <= 500])
    return dict(wang=np.mean(ratios), beck=np.sqrt(np.mean(errors)), penalty=np.mean(invalid) + np.mean(violations),
                modulus=max(m[0]["modulus"] if m else np.inf for m in modes))


def held_wang(rows, name, fold):
    """Pool error and power within each held trial before averaging their ratios."""
    ratios, valid = [], 0
    for trial in (2, 3):
        windows = [rows["held", name, fold, fold, trial, start, 21] for start in STARTS]
        error, power = (np.sum([w[key] for w in windows], axis=0) for key in ("error", "power"))
        ratios.append(error / power)
        valid += sum(w["standing"] and w["full_height_ratio"] > .6 for w in windows)
    return np.mean(ratios, axis=0), valid


def rescore(path: Path, pairs: list) -> dict:
    """Choose from archived training trials first, then score selected held trials."""
    with path.open() as stream:
        header = json.loads(next(stream))["header"]
        rows = {}
        for line in stream:
            entry = json.loads(line)
            if entry["key"] != "selection":
                key = tuple(json.loads(entry["key"]))
                if key in rows:
                    raise ValueError(f"Repeated calibration result {key}")
                rows[key] = entry["row"]
    grid = header["grid"]
    limits = {"primary": 1., "strict": .995}
    if (len(grid) != 8 or header["limits"] != limits or header["fit_span"] != [72, 10]
            or header["substeps"] != 2 or header["weights"] != [.5, .5] or header["failed_cm"] != 20):
        raise ValueError("Expected the eight-candidate Wang and Beck calibration study")
    trials = {}
    for pair in pairs:
        trials.setdefault(pair["subject"], set()).update(r["trial"] for r in pair["off"])
    trials = {person: sorted(names) for person, names in sorted(trials.items())}
    selected = {}
    for fold in DEVELOPMENT:
        for held in trials:
            terms = {n: training_terms(rows, n, fold, held, trials) for n in grid}
            base = terms["unchanged"]
            scores = {n: .5 * (t["wang"] / base["wang"] + t["beck"] / base["beck"]) + t["penalty"]
                      for n, t in terms.items()}
            cell = dict(fold=fold, held=held, unchanged="unchanged")
            for rule, limit in limits.items():
                eligible = [n for n in grid if terms[n]["modulus"] < limit]
                cell[rule + "_fallback"] = not eligible
                # With no stable candidate the protocol selects the smallest training modulus.
                cell[rule] = min(eligible, key=scores.get) if eligible else min(grid, key=lambda n: terms[n]["modulus"])
            selected[fold, held] = cell

    result = {"selection": list(selected.values())}
    for rule in ("unchanged", *limits):
        records, pressures, ratios, successes = [], [], [], []
        for held, names in trials.items():
            count = 0
            for fold in DEVELOPMENT:
                name = selected[fold, held][rule]
                ratio, valid = held_wang(rows, name, fold)
                count += valid
                ratios.append(ratio)
                group = [rows["beck", name, fold, held, t] for t in names]
                pressures.append(np.mean([pressure(r) for r in group], axis=0))
                records.extend(dict(r, arm="Off") for r in group)
            successes.append(count)
        gates = report(records, pairs, False)
        result[rule] = dict(
            beck_passes=sum(s["passed"] for arm in gates.values() for e in arm.values() for s in e["baseline"]),
            signed_pressure_error_cm=np.mean(pressures, axis=0).tolist(),
            wang_ratios=np.mean(ratios, axis=0).tolist(),
            height_valid_of_48=[min(successes), max(successes)],
        )
    return result
