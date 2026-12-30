"""Reproduce the equal-training-time comparison from Wang's Processed_Data.zip."""

import argparse
import csv
from itertools import permutations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.linalg import solve

from studies.wang_recordings import DEFAULT_DATA, DEVELOPMENT, FS, LAGS, STARTS, check_data, trial


def history(archive, person, number):
    _, accel, response = trial(archive, person, number)
    return sliding_window_view(accel, LAGS)[:, ::-1], response[LAGS - 1:]


def windows(data, starts, seconds):
    """Index by the time of the last sample in each acceleration history."""
    histories, responses = data
    for start in starts:
        first = start * FS - (LAGS - 1)
        span = slice(first, first + seconds * FS)
        x, y = histories[span], responses[span]
        yield x, x - x.mean(axis=0), y - y.mean(axis=0)


def fit(blocks):
    """Fit one ridge filter from fourteen ten-second blocks."""
    grams, crosses = zip(*blocks)
    gram = sum(grams)
    penalty = 0.01 * np.trace(gram) / LAGS
    return solve(gram + penalty * np.eye(LAGS), sum(crosses), assume_a="pos")


def normalized(rows):
    centered = rows - rows.mean(axis=1, keepdims=True)
    return centered / np.linalg.norm(centered, axis=1, keepdims=True)


def similarity(histories, references):
    """Maximum absolute correlation with any training history, in bounded batches."""
    query = normalized(histories)
    best = np.zeros(len(query))
    for ref in references:
        for i in range(0, len(query), 384):
            batch = slice(i, i + 384)
            scores = np.abs(query[batch] @ ref.T).max(axis=1)
            best[batch] = np.maximum(best[batch], scores)
    return best


def evaluate(archive):
    """Compare personal, single-donor and mixed-donor fits on the same trial 3 windows."""
    bank, references = {}, []
    for person in DEVELOPMENT:
        train = history(archive, person, 2)
        blocks = list(windows(train, range(12, 152, 10), 10))
        bank[person] = [(x.T @ x, x.T @ y) for _, x, y in blocks]
        references.append(normalized(np.vstack([raw for raw, _, _ in blocks])))
    personal = {p: fit(blocks) for p, blocks in bank.items()}

    for person in DEVELOPMENT:
        test = windows(history(archive, person, 3), STARTS, 21)
        histories, x, y = (np.vstack(column) for column in zip(*test))
        best = similarity(histories, references)
        donors = [p for p in DEVELOPMENT if p != person]
        # Cycle through all six donor orders, keeping the same 140 s training budget.
        mixed = [fit(bank[order[i % 3]][i] for i in range(14)) for order in permutations(donors)]
        groups = {"personal": [personal[person]], "single": [personal[p] for p in donors], "mixed": mixed}
        for name, kernels in groups.items():
            # Average errors across donor fits, never their predictions.
            error = np.mean([(x @ kernel - y) ** 2 for kernel in kernels], axis=0)
            for label, mask in (("all", slice(None)), ("less similar", best < 0.80)):
                ratio = error[mask].sum(axis=0) / (y[mask] ** 2).sum(axis=0)
                yield person, label, name, len(y[mask]), ratio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Wang Processed_Data.zip")
    parser.add_argument("--out", type=Path, default=Path("logs/prediction"))
    parser.add_argument("--check", action="store_true", help="check for required trial files and exit")
    args = parser.parse_args()
    check_data(args.data)
    if args.check:
        return
    args.out.mkdir(parents=True, exist_ok=False)
    scores = {}
    with ZipFile(args.data) as archive, (args.out / "participants.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["person", "inputs", "training", "samples", "hip", "knee", "ankle", "horizontal_force"])
        for person, label, source, count, ratio in evaluate(archive):
            writer.writerow([person, label, source, count, *ratio])
            scores.setdefault((label, source), []).append((count, ratio))
    lines = ["inputs,training,samples,hip,knee,ankle,horizontal_force"]
    for (label, source), rows in scores.items():
        counts, ratios = zip(*rows)
        means = ",".join(f"{value:.3f}" for value in np.mean(ratios, axis=0))
        lines.append(f"{label},{source},{sum(counts)},{means}")
    result = "\n".join(lines) + "\n"
    (args.out / "prediction.csv").write_text(result)
    print(result, end="")


if __name__ == "__main__":
    main()
