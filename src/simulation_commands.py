"""Parse simulation settings and dispatch run, compare, reach and replay."""

import argparse
import json
import sys
from contextlib import nullcontext
from dataclasses import fields, replace
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from src.control.bridge import MatlabController, Trajectory
from src.control.exoskeleton import add_controller_argument, open_device
from src.control.hjb_policy import HJBPolicy
from src.model.pendulum import PROFILES
from src.sim.evaluation import paired_outcome
from src.sim.simulation import Episode, RunConfig, replay, run

EXAMPLES = """other commands:
  python -m src reach --help     estimate recovery bounds for an ankle controller
  python -m src replay EPISODE   replay a saved controller episode

example:
  python -m src compare --controller examples/controllers/viscous.py --out logs/demo
"""


def replay_episode(argv: list[str]) -> None:
    """Rerun a saved controller episode and check every recorded signal."""
    parser = argparse.ArgumentParser(prog="python -m src replay", description=replay_episode.__doc__)
    parser.add_argument("episode", type=Path, help="saved arm directory, e.g. <out>/external")
    parser.add_argument("--atol", type=float, default=1e-10, help="absolute tolerance (default %(default)s)")
    parser.add_argument("--rtol", type=float, default=0, help="relative tolerance (default %(default)s)")
    args = parser.parse_args(argv)
    recovered = replay(args.episode, atol=args.atol, rtol=args.rtol)
    print(json.dumps(dict(matched=True, recovered=recovered, atol=args.atol, rtol=args.rtol)))


def _parser() -> argparse.ArgumentParser:
    """Shared options for run and compare. Argument names map to RunConfig fields."""
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description="ExoBalanceLab: compare ankle controllers in MuJoCo.",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("command", choices=["run", "compare"],
                        help="run one assistance mode or compare three from the same start")

    plant = parser.add_argument_group("model and initial state")
    plant.add_argument(
        "--model", choices=["paper", "contact", "human"], default="paper",
        help="fixed foot, free foot or articulated body (default %(default)s)",
    )
    plant.add_argument(
        "--profile", choices=PROFILES, default="OF", help="Table I population (default %(default)s)"
    )
    plant.add_argument(
        "--parameters", choices=["table_i", "authors"], default="table_i",
        help="printed or released body parameters (default %(default)s)",
    )
    plant.add_argument(
        "--lean", dest="lean_rad", type=float, default=-0.03,
        help="q=theta-pi/2, rad; positive is forward (default %(default)s)",
    )
    plant.add_argument(
        "--velocity", dest="velocity_rad_s", type=float, default=0.15,
        help="rad/s; positive is forward (default %(default)s)",
    )
    plant.add_argument(
        "--initial-torque", dest="initial_torque_nm", type=float, default=0,
        help="initial human ankle torque, Nm (default %(default)s)",
    )
    plant.add_argument(
        "--initial-posture", choices=["root", "flat_feet"], default="root",
        help="lean the whole body or keep the feet flat, flat_feet for human only (default %(default)s)",
    )
    plant.add_argument(
        "--push", dest="push_n", type=float, default=0, help="anterior chest force N, human model only"
    )

    device = parser.add_argument_group("assistance")
    device.add_argument(
        "--exo", choices=["none", "gc", "pd"], default="none",
        help="built-in assistance for run only (default %(default)s)",
    )
    add_controller_argument(device)
    device.add_argument(
        "--device-period", dest="device_period_s", type=float,
        help="device sample period in seconds (defaults to human period)",
    )
    device.add_argument(
        "--device-delay", dest="device_delay_s", type=float,
        help="device-only command delay, seconds (defaults to --command-delay)",
    )
    device.add_argument(
        "--device-mass", dest="device_mass_kg", type=float,
        help="total bilateral mass in kg, human only (default 2)",
    )

    human = parser.add_argument_group("human control")
    human.add_argument(
        "--human-feedback", choices=["default", "fixed", "readapted"], default="fixed",
        help="fixed for all models by default",
    )
    human.add_argument(
        "--strength", dest="human_strength", type=float, default=1,
        help="human MT and MRTD multiplier in (0,1]",
    )
    human.add_argument("--mt-scale", type=float, default=1, help="independent human torque multiplier")
    human.add_argument("--mrtd-scale", type=float, default=1, help="independent torque-rate multiplier")
    human.add_argument(
        "--command-delay", dest="command_delay_s", type=float, default=0,
        help="sample-to-actuation delay, seconds",
    )
    human.add_argument("--trajectory", type=Path, help="CSV or MAT desired human torque samples")
    human.add_argument(
        "--interpolation", choices=["linear", "zoh"], default="linear",
        help="between trajectory samples (default %(default)s)",
    )
    human.add_argument("--hjb-policy", type=Path, help="MATLAB/helperOC time-dependent value history")
    human.add_argument("--matlab-function", help="persistent Engine feedback function")
    human.add_argument("--matlab-directory", type=Path, help="folder that holds --matlab-function")

    timing = parser.add_argument_group("timing")
    timing.add_argument(
        "--duration", dest="duration_s", type=float, default=6, help="seconds (default %(default)s)"
    )
    timing.add_argument(
        "--dt", dest="timestep_s", type=float, default=0.001,
        help="physics step, seconds (default %(default)s)",
    )
    timing.add_argument(
        "--control-period", dest="control_period_s", type=float, default=0.001,
        help="human sample period, seconds (default %(default)s)",
    )

    record = parser.add_argument_group("scoring and output")
    record.add_argument(
        "--daphna-target", type=Path, help="source target boxes or solver summary JSON (fixed foot)"
    )
    record.add_argument("--video", action="store_true", help="also render an MP4, a poster and a GIF")
    record.add_argument("--out", type=Path, help="new output directory (default logs/<Singapore time>)")
    return parser


def _check_combinations(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Reject options that contradict each other before any file is read or MATLAB is started."""
    if args.device_mass_kg is not None and args.model != "human":
        parser.error("--device-mass requires --model human")
    if args.device and not args.device.is_file():
        parser.error(f"Controller not found: {args.device}")
    if args.device and args.device.suffix not in {".py", ".m"}:
        parser.error(f"Controller must be a .py or .m source file: {args.device}")
    if args.device and (args.hjb_policy or args.exo != "none"):
        parser.error("--controller cannot be combined with --hjb-policy or a built-in exoskeleton")
    if (
        args.device
        and args.human_feedback == "readapted"
        and (args.model == "human" or args.matlab_function or args.trajectory)
    ):
        parser.error("External torque compensation requires the built-in scalar human PD")
    if args.matlab_function and args.matlab_directory is None:
        parser.error("--matlab-function requires --matlab-directory")
    if sum(bool(item) for item in [args.trajectory, args.matlab_function, args.hjb_policy]) > 1:
        parser.error("Choose one of trajectory, MATLAB feedback, or HJB policy")
    if args.daphna_target and args.model != "paper":
        parser.error("--daphna-target requires the paper model")
    if args.hjb_policy and args.command == "compare":
        parser.error("HJB policies are mode-specific; run each with its matching --exo")


def _paired_report(episodes: list[Episode]) -> dict:
    """Score gravity compensation and the external device against the same device-off episode."""
    off, gc, external = (episode.metrics["recovered"] for episode in episodes)
    return {
        "baseline": "none",
        "gc": paired_outcome(off, gc),
        "external": paired_outcome(off, external),
        "initial_state": episodes[0].metrics["initial_state"],
        "pairs_per_comparison": 1,
        "human_feedback": episodes[0].config.human_feedback,
        "arms": {
            episode.config.exo: {
                key: episode.metrics[key]
                for key in ("recovered", "stable_final_window", "first_contact_violation_s")
            }
            for episode in episodes
        },
    }


def main(argv: list[str] | None = None) -> None:
    """Dispatch reach and replay, or simulate and save the arms of run or compare."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["replay"]:
        replay_episode(argv[1:])
        return
    if argv[:1] == ["reach"]:
        from src.reach.region import main as reach

        reach(argv[1:])
        return

    parser = _parser()
    args = parser.parse_args(argv)
    _check_combinations(parser, args)
    hjb = HJBPolicy(args.hjb_policy) if args.hjb_policy else None
    output = args.out or Path("logs") / datetime.now(ZoneInfo("Asia/Singapore")).strftime("%m%d_%H%M%S_%f")
    if output.exists():
        parser.error(f"Output already exists: {output}")
    config = RunConfig(**{f.name: getattr(args, f.name) for f in fields(RunConfig) if f.name in args})
    try:
        config.validate()
    except ValueError as error:
        parser.error(str(error))
    target = None
    if args.daphna_target:
        document = json.loads(args.daphna_target.read_text())
        target = document.get("target", document)
    trajectory = Trajectory.load(args.trajectory, args.interpolation) if args.trajectory else None

    own_mode = "external" if args.device else args.exo
    modes = ["none", "gc", "external" if args.device else "pd"] if args.command == "compare" else [own_mode]
    output.mkdir(parents=True, exist_ok=False)
    episodes = []
    for mode in modes:
        # Controllers are reopened for each arm, so no state carries over between arms.
        human = (
            MatlabController(args.matlab_function, args.matlab_directory, 6 if args.model == "human" else 1)
            if args.matlab_function
            else nullcontext()
        )
        assistance = open_device(args.device) if mode == "external" else nullcontext()
        with human as controller, hjb if hjb is not None else nullcontext(), assistance as device:
            episode = run(
                replace(config, exo=mode), trajectory, controller, hjb, device=device, daphna_target=target
            )
        episode.save(output / mode)
        episodes.append(episode)
        print(json.dumps(episode.metrics, indent=2))
    if args.device and args.command == "compare":
        (output / "paired.json").write_text(json.dumps(_paired_report(episodes), indent=2) + "\n")

    from src.sim.rendering import comparison_video, plot_comparison

    plot_comparison(episodes, output / "comparison.png")
    if args.video:
        comparison_video(episodes, output / "comparison.mp4")
    print(f"Saved {output.resolve()}")


if __name__ == "__main__":
    main()
