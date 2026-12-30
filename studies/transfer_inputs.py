"""Read the Koushyar and Beck supplements and match measured stimuli before simulation."""

from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat


# Correspondence between the two sets of text labels inside Data File S1.
LABELS = {"Baseline": "Off", "ArtFast": "Fast", "PhyDelay": "Slow"}
FIELDS = {"cop_cm": "CoP150_cm", "lab_peak_m_s": "CoMVelMax_mms"}


def _sheet(book, index, name):
    """Read the shared strings and stored cell values in a named source worksheet."""
    xml = ElementTree.fromstring
    sheets = xml(book.read("xl/workbook.xml")).findall(".//{*}sheet")
    if sheets[index - 1].get("name") != name:
        raise ValueError(f"Expected worksheet {name} at index {index}")
    strings = ["".join(s.itertext()) for s in xml(book.read("xl/sharedStrings.xml"))]
    data = xml(book.read(f"xl/worksheets/sheet{index}.xml"))
    rows = []
    for row in data.findall(".//{*}row"):
        values = {}
        for cell in row.findall("{*}c"):
            value = cell.findtext("{*}v")
            if value is not None:
                assert cell.get("t") in (None, "s")
                column = cell.get("r").rstrip("0123456789")
                values[column] = strings[int(value)] if cell.get("t") == "s" else float(value)
        if values:
            rows.append(values)
    header, *records = rows
    if name == "SRMData":
        assert "E" not in header and header["A"] == "ExoCond"
        header["E"] = "label"
    return [{header[k]: v for k, v in record.items()} for record in records]


def threshold(source: Path) -> dict:
    """Calculate age-group means and sample SDs from the eleven backward thresholds."""
    with ZipFile(source) as book:
        data = _sheet(book, 1, "Sheet1")
    people = [dict(
        subject=int(r["Subject Number"]), group=r["Age Group"], age_years=int(r["age (years)"]),
        sex=r["gender"], mass_kg=r["body mass (kg)"], height_m=r["height (cm)"] / 100,
        displacement_cm=r["Maximal_backward_platform displacement (cm)"],
    ) for r in data]
    if len(people) != 11 or len({r["subject"] for r in people}) != 11:
        raise ValueError("Expected eleven distinct Koushyar participants")
    groups = {}
    for name, size in (("Young", 5), ("Old", 6)):
        values = [r["displacement_cm"] for r in people if r["group"] == name]
        if len(values) != size or not all(0 < d <= 25 for d in values):
            raise ValueError(f"Invalid S2 group or displacement in {name}")
        groups[name] = dict(n=size, mean_cm=mean(values), sample_sd_cm=stdev(values))
    difference = groups["Young"]["mean_cm"] - groups["Old"]["mean_cm"]
    return dict(
        source="10.1371/journal.pone.0210049.s002", people=people, groups=groups,
        young_minus_old_cm=difference, reduction_percent=100 * difference / groups["Young"]["mean_cm"],
    )


def endpoints(cop, relative_v, platform_v):
    """Time zero is sample 250. Convert support-relative velocity to the laboratory frame."""
    lab = relative_v + platform_v
    return dict(cop_cm=100 * (cop[400] - cop[250]), lab_peak_m_s=lab[250:751].max() - lab[:250].mean())


def timing(source: Path, flat: Path):
    """Use S1 for arm labels and endpoint eligibility. Estimate effects from the time series."""
    with ZipFile(source) as book:
        people = _sheet(book, 1, "BalanceThresh")
        responses = _sheet(book, 2, "NeuromechData")
        codes = _sheet(book, 3, "SRMData")
    labels = {int(row["ExoCond"]): LABELS[row["label"]] for row in codes}
    if labels != {1: "Off", 2: "Fast", 3: "Slow"} or any(
        labels[r["ExoCond"]] != LABELS[r["label"]] for r in codes
    ):
        raise ValueError("Unexpected Beck condition labels in SRMData")
    sizes = {r["Participant"]: (r["mass_kg"], r["Ht_m"]) for r in people}
    if (len(codes), len(people), len(responses), len(sizes)) != (115, 27, 33, 9):
        raise ValueError("Expected the original Beck Data File S1")
    if any(sizes[r["Participant"]] != (r["mass_kg"], r["Ht_m"]) for r in people + responses):
        raise ValueError("Participant dimensions differ between worksheets")
    speeds = defaultdict(list)
    available = defaultdict(set)
    for row in responses:
        subject, dose = row["Participant"], int(row["Disp_cm"])
        arm = row["Cond"].split("_")[0]
        speeds[dose].append(-row["Vel_cms"])
        for name, field in FIELDS.items():
            if np.isfinite(row.get(field, np.nan)):
                available[subject, arm, dose].add(name)
    # Assign the nominal dose by input speed alone. Pair trials at the same measured excursion.
    centers = {k: median(v) for k, v in sorted(speeds.items())}
    radius = min(np.diff(list(centers.values()))) / 2
    if list(centers) != list(range(19, 29)) or any(
        abs(speed - centers[dose]) >= radius for dose in speeds for speed in speeds[dose]
    ):
        raise ValueError("Nominal Beck stimulus speeds overlap")
    data = loadmat(flat, simplify_cells=True)
    keys = list(zip(data["Subject"], data["Trial"], strict=True))
    if len(keys) != 157 or len(set(keys)) != 157 or np.any(data["step"]):
        raise ValueError("Expected 157 unique nonstepping trials from Beck v1")
    for position, frame in (("COMPosminusLVDT_X", 0), ("COMPos_X", 1)):
        velocity = data["COMVelo_X"][:, 500:1001]
        lab = velocity + data["Velocity_X"][:, 500:1001]
        derivative = np.gradient(data[position][:, 500:1001], .001, axis=1)
        use = np.isfinite(velocity + lab + derivative).all(axis=1)
        errors = [np.linalg.norm((derivative - v)[use], axis=1) for v in (velocity, lab)]
        if not use.any() or np.any(errors[frame] >= errors[1 - frame]):
            raise ValueError(f"Velocity frame does not match {position}")

    cells = defaultdict(lambda: defaultdict(list))
    anchors = defaultdict(set)
    for i, (person, trial) in enumerate(keys):
        arm = labels[data["exo"][i]]
        x, v = (data[k][i, 250:1500] for k in ("LVDT_X", "Velocity_X"))
        np.testing.assert_allclose(data["time"][i, 250:1500], np.arange(1250) / 1000 - .25, atol=1e-9)
        if not np.isfinite(x).all() or not np.isfinite(v).all():
            raise ValueError(f"Incomplete platform input for {person} {trial}")
        distance = float(np.median(x[:250]) - np.median(x[1000:]))
        speed = -float(v[250:751].min())
        dose = min(centers, key=lambda key: abs(centers[key] - speed))
        if abs(centers[dose] - speed) >= radius:
            continue
        anchors[person, dose].add(arm)
        observed = endpoints(data["COP_X"][i, 250:1500] / 1000, data["COMVelo_X"][i, 250:1500] / 100, v / 100)
        for name, value in observed.items():
            if name in available.get((person, arm, dose), ()) and np.isfinite(value):
                cells[name, person, round(distance)][arm].append(dict(
                    trial=trial, nominal_cm=dose, distance_cm=distance, speed_cm_s=speed, value=float(value),
                ))
    unique = {arm for p, arm, dose in available if anchors[p, dose] == {arm}}
    if unique != set(labels.values()) or any(arm not in anchors[p, dose] for p, arm, dose in available):
        raise ValueError("Stimulus matches do not support the S1 condition labels")
    pairs = []
    for name in FIELDS:
        for arm in ("Fast", "Slow"):
            for (endpoint, person, cm), trials in sorted(cells.items()):
                if endpoint != name or not {"Off", arm} <= trials.keys():
                    continue
                off, on = trials["Off"], trials[arm]
                delta = {k: mean(r[k] for r in on) - mean(r[k] for r in off)
                         for k in ("distance_cm", "speed_cm_s", "value")}
                mass, height = sizes[person]
                pairs.append(dict(
                    subject=person, mass_kg=mass, height_m=height, measured_cm=cm, endpoint=name, arm=arm,
                    off=off, on=on, on_minus_off=delta,
                ))
    return pairs, data
