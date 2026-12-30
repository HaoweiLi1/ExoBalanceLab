"""Check the Python environment, MuJoCo and optional MATLAB integration."""

import argparse
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import mujoco
import numpy as np
import yaml

from src.control.bridge import MatlabController
from src.control.exoskeleton import open_device
from src.model.mjcf import compile_model, human_xml
from src.model.pendulum import PROFILES
from src.sim.simulation import RunConfig, run

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "AnkleExoBRS": "517ab41b7767c5ab0e856a8885b118bd739a5011",
    "helperOC": "4ff68174c616d8aa4dccbee9ebf36665999c90f1",
}


def check_packages() -> None:
    """Compare the installed package versions with the pins of install/environment.yml."""
    dependencies = yaml.safe_load((ROOT / "install/environment.yml").read_text())["dependencies"]
    expected_python = next(s.removeprefix("python=") for s in dependencies if str(s).startswith("python="))
    actual_python = platform.python_version()
    if actual_python != expected_python:
        raise RuntimeError(f"Python {actual_python} installed, {expected_python} pinned")
    pins = next(item["pip"] for item in dependencies if isinstance(item, dict))
    for pin in pins:
        name, expected = pin.split("==")
        actual = version(name)
        if actual != expected:
            raise RuntimeError(f"{name} {actual} installed, {expected} pinned")
    print(f"ok   Python {actual_python}, {len(pins)} pinned packages")


def check_mujoco() -> None:
    """Compile the articulated model, render one offscreen frame and step one short episode."""
    model, data = compile_model(human_xml(PROFILES["OF"]))
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, 120, 160) as renderer:
        renderer.update_scene(data)
        frame = renderer.render()
    if not frame.any():
        raise RuntimeError("Offscreen rendering returned an empty frame")
    episode = run(RunConfig(duration_s=0.05))
    np.asarray_chkfinite(episode.arrays["lean_rad"])
    print(f"ok   MuJoCo {mujoco.__version__}: compile, offscreen render, 0.05 s episode")


def check_solvers() -> None:
    """Verify the optional upstream checkouts for reproducing the reference solve."""
    for name, revision in SOURCES.items():
        source = ROOT / "external/daphna" / name
        actual = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if actual != revision:
            raise RuntimeError(f"{source} is at {actual}, expected {revision}")
    kernel = ROOT / "external/daphna/ToolboxLS/ToolboxLS/Kernel"
    if not kernel.is_dir():
        raise FileNotFoundError(kernel)
    print("ok   AnkleExoBRS and helperOC revisions, ToolboxLS kernel")


def check_matlab() -> None:
    """Run MATLAB feedback and compare device torques across both languages."""
    with MatlabController("standing_pd", ROOT / "src/matlab") as controller:
        engine = controller.engine
        engine.addpath(engine.genpath(str(ROOT / "src/matlab")), nargout=0)
        for function in ("solve_author_case", "solve_hjb", "export_controller"):
            if engine.exist(function) != 2:
                raise RuntimeError(f"{function} is missing from the MATLAB path")
        episode = run(RunConfig(duration_s=0.05, control_period_s=0.01), matlab=controller)
        np.asarray_chkfinite(episode.arrays["human_torque_nm"])

    device_dir = ROOT / "examples/controllers"
    with open_device(device_dir / "viscous.py") as py, open_device(device_dir / "viscous.m") as mat:
        for model in ("paper", "human"):
            config = RunConfig(model=model, exo="external", human_feedback="fixed",
                               duration_s=0.05, control_period_s=0.01)
            reference = run(config, device=py)
            actual = run(config, device=mat)
            np.testing.assert_allclose(actual.arrays["exo_applied_nm"], reference.arrays["exo_applied_nm"],
                                       atol=1e-10, rtol=0, err_msg=model)
    print(f"ok   MATLAB R{controller.release}: standing_pd and Python/MATLAB viscous torques")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--matlab", action="store_true", help="check online feedback and Python/MATLAB torque agreement")
    parser.add_argument("--solvers", action="store_true", help="also check external solver sources and Engine")
    arguments = parser.parse_args()
    check_packages()
    check_mujoco()
    if arguments.solvers:
        check_solvers()
    if arguments.matlab or arguments.solvers:
        check_matlab()
