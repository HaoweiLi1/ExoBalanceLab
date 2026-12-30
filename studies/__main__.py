"""Check study inputs or reproduce selected results from the repository root."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

STAGES = {
    "validation": ["validation"],
    "table": ["table"],
    "limits": ["limits"],
    "held-out": ["wang", "held-out"],
    "scaled": ["wang", "scaled"],
    "continuous": ["wang", "continuous"],
    "beck": ["beck"],
    "threshold": ["transfer", "threshold"],
    "timing": ["transfer", "timing"],
    "prediction": ["prediction"],
}


def command(name, workers):
    module, *options = STAGES[name]
    if name == "limits":
        options.extend(["--workers", str(workers)])
    return [sys.executable, "-m", f"studies.{module}", *options]


def main():
    parser = argparse.ArgumentParser(prog="python -m studies", description=__doc__)
    parser.add_argument("stages", nargs="+", choices=["all", *STAGES], metavar="STAGE",
                        help="all or any of " + ", ".join(STAGES))
    parser.add_argument("--check", action="store_true", help="check inputs only")
    parser.add_argument("--out", type=Path, default=Path("logs/studies"), help="new run directory")
    parser.add_argument("--workers", type=int, default=1, help="parallel grid workers for limits")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    names = list(STAGES) if "all" in args.stages else list(dict.fromkeys(args.stages))
    if not args.check and args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    # Each stage has its own process so large simulations release their memory on exit.
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    failed = []
    for name in names:
        print(f"Checking {name}", flush=True)
        result = subprocess.run([*command(name, args.workers), "--check"], env=env,
                                stderr=subprocess.PIPE, text=True)
        if result.returncode:
            failed.append(name)
            print(result.stderr.strip().splitlines()[-1] if result.stderr.strip() else "Check failed",
                  file=sys.stderr)
    if failed:
        parser.error("Missing or invalid inputs for " + ", ".join(failed) + ". See docs/MODEL.md.")
    if args.check:
        return

    args.out.mkdir(parents=True)
    with (args.out / "runs.jsonl").open("x") as log:
        for name in names:
            cmd = [*command(name, args.workers), "--out", str(args.out / name)]
            print(f"Running {name}", flush=True)
            result = subprocess.run(cmd, env=env)
            # Process completion is independent of the study's scientific verdict.
            print(json.dumps(dict(stage=name, args=cmd[1:], exit_code=result.returncode)), file=log, flush=True)
            if result.returncode:
                raise SystemExit(f"{name} stopped. Completed stages are in {args.out}.")


if __name__ == "__main__":
    main()
