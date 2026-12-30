"""Regression checks for the documented examples and their failure semantics."""

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from src.simulation_commands import main
from src.control.bridge import Trajectory
from src.control.exoskeleton import open_device
from src.control.hjb_policy import HJBPolicy
from src.reach import region
from src.reach.region import POPULATIONS, net_change, reference_case
from src.sim.simulation import RunConfig, replay, run


class PlatformTest(unittest.TestCase):
    def test_boundary_replay(self):
        """A stable final second cannot erase the earlier loss of support."""
        config = RunConfig(
            exo="external", human_feedback="fixed", lean_rad=-0.05,
            velocity_rad_s=1 / 3, control_period_s=0.01, duration_s=6,
        )
        for name, recovered in (("viscous", True), ("gravity_compensation", False)):
            with self.subTest(controller=name), tempfile.TemporaryDirectory() as tmp:
                with open_device(Path(f"examples/controllers/{name}.py")) as device:
                    episode = run(config, device=device)
                self.assertTrue(episode.metrics["stable_final_window"])
                self.assertEqual(episode.metrics["recovered"], recovered)
                self.assertEqual(episode.metrics["first_contact_violation_s"], None if recovered else 1.04)
                if not recovered:
                    self.assertEqual(np.count_nonzero(episode.arrays["cop_margin_m"] < 0), 130)
                path = Path(tmp) / "external"
                episode.save(path)
                self.assertEqual(replay(path), recovered)
                with self.assertRaises(FileExistsError):
                    episode.save(path)
                (path / "device" / f"{name}.py").write_text(
                    f"def {name}(time_s, angle, speed, reset):\n    return 0 * angle, 'Nm'\n"
                )
                with self.assertRaises(AssertionError):
                    replay(path)

    def test_opening_pair(self):
        """The same flat-foot release recovers only with assistance in the opening example."""
        settings = dict(model="human", profile="OF", initial_posture="flat_feet", lean_rad=0.08,
                        velocity_rad_s=0, duration_s=3, timestep_s=0.0005, control_period_s=0.01,
                        human_feedback="fixed")
        off, assisted = (run(RunConfig(exo=mode, **settings)) for mode in ("none", "gc"))
        np.testing.assert_array_equal(off.metrics["initial_state"], assisted.metrics["initial_state"])
        self.assertFalse(off.metrics["recovered"])
        self.assertLess(off.arrays["com_z_m"].min(), 0.6 * off.arrays["com_z_m"][0])
        self.assertTrue(assisted.metrics["recovered"])

    def test_per_ankle_limit(self):
        settings = RunConfig(model="human", initial_posture="flat_feet", exo="gc",
                             lean_rad=0.2, velocity_rad_s=0, duration_s=0.01,
                             bilateral_device_limit_nm=40)
        np.testing.assert_allclose(run(settings).arrays["exo_applied_nm"][0], [-40, -40])

    def test_delay_spans_episode(self):
        episode = run(RunConfig(exo="gc", human_feedback="fixed", gc_first_order=True,
                                duration_s=0.1, device_delay_s=0.1))
        self.assertEqual(episode.metrics["device_calls"], 0)
        self.assertIsNone(episode.metrics["device_max_us"])
        np.testing.assert_array_equal(episode.arrays["exo_applied_nm"], 0)

    def test_replay_tolerance(self):
        for value in (-1, np.inf, np.nan):
            with self.assertRaisesRegex(ValueError, "tolerances"):
                replay(Path("unused"), atol=value)

    def test_streamed_policy(self):
        """An unwritten layer and a layer of real zeros must be distinguishable."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.mat"
            with h5py.File(path, "w") as f:
                for key in ("theta_rad", "velocity_rad_s", "human_torque_nm", "time_to_go_s"):
                    f[key] = np.arange(3)
                f.create_dataset("value", (3, 3, 3, 3), chunks=(1, 3, 3, 3))[0] = 1
            with self.assertRaisesRegex(ValueError, "Incomplete HJB"):
                HJBPolicy(path)
            with h5py.File(path, "a") as f:
                f["value"][1:] = 0
            cache = Path(tmp) / "gradient"
            with HJBPolicy(path, gradient_cache=cache) as policy:
                self.assertEqual(policy.horizon_s, 2)
            with HJBPolicy(path, gradient_cache=cache):
                pass
            with self.assertRaisesRegex(ValueError, "outdated"):
                other = Path(tmp) / "other.mat"
                other.write_bytes(path.read_bytes())
                HJBPolicy(other, gradient_cache=cache)

    def test_cli_feedback_defaults(self):
        """A standalone GC run must record which feedback law produced its verdict."""
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            for name, flags, feedback, recovered in (
                ("auto", [], "fixed", False),
                ("compensating", ["--human-feedback", "readapted"], "readapted", True),
                ("fixed", ["--human-feedback", "fixed"], "fixed", False),
            ):
                out = Path(tmp) / name
                main(["run", "--exo", "gc", "--lean=-0.05", "--velocity", str(1 / 3),
                      "--control-period", "0.01", "--out", str(out), *flags])
                config = json.loads((out / "gc/config.json").read_text())
                metrics = json.loads((out / "gc/metrics.json").read_text())
                self.assertEqual(config["human_feedback"], feedback)
                self.assertEqual(metrics["recovered"], recovered)

    def test_legacy_controller_path(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            main(["run", "--device", "scripts/device/ankle_assist.py",
                  "--duration", "0.08", "--out", str(Path(tmp) / "trial")])
            saved = Path(tmp) / "trial/external/device/gravity_compensation.py"
            self.assertEqual(saved.read_bytes(), Path("examples/controllers/gravity_compensation.py").read_bytes())

    def test_input_errors(self):
        """Invalid options are explained before any output is created."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            for options, message in (
                (["--device-mass", "2"], "--device-mass requires --model human"),
                (["--controller", f"{tmp}/absent.py"], "Controller not found"),
                (["--control-period", "0.0015"], "integer physics-step multiples"),
            ):
                with self.subTest(options=options), redirect_stderr(StringIO()) as stderr:
                    with self.assertRaises(SystemExit):
                        main(["compare", *options, "--out", str(out)])
                    self.assertIn(message, stderr.getvalue())
                    self.assertFalse(out.exists())
            renamed = Path(tmp) / "renamed.py"
            renamed.write_text("def original(time_s, angle, velocity, reset):\n    return 0 * angle, 'Nm'\n")
            with self.assertRaisesRegex(ValueError, "function named renamed"):
                with open_device(renamed):
                    pass

    def test_hold_at_control_tick(self):
        trajectory = Trajectory([0, 0.0015, 0.003, 0.0045], [0, 1, 2, 3], "zoh")
        config = RunConfig(duration_s=0.0045, timestep_s=0.0003, control_period_s=0.0015)
        episode = run(config, trajectory)
        np.testing.assert_array_equal(episode.arrays["human_raw_nm"][::5, 0], [0, 1, 2])
        self.assertEqual(trajectory.sample(0.0015 - 1e-12)[0], 0)

    def test_trajectory_files(self):
        """MAT and CSV must preserve bilateral channel order and sample times."""
        from scipy.io import savemat

        with tempfile.TemporaryDirectory() as tmp:
            csv, mat = Path(tmp) / "input.csv", Path(tmp) / "input.mat"
            csv.write_text("time_s,left,right\n0,1,2\n1,3,4\n")
            savemat(mat, dict(time_s=[0, 1], torque_nm=[[1, 2], [3, 4]]))
            for path in (csv, mat):
                data = Trajectory.load(path)
                np.testing.assert_array_equal(data.time_s, [0, 1])
                np.testing.assert_array_equal(data.values, [[1, 2], [3, 4]])

    def test_backward_interval(self):
        """Isolate the signed output convention from the two expensive braking solves."""
        case = reference_case("OF", "backward", "none")
        far = dict(speed=np.array([0.2]), end=1.0)
        near = dict(speed=np.array([0.1]), end=2.0, sealed=False)
        with patch.object(region, "barrier", side_effect=[far, near]), patch.object(
            region, "rate_limited_braking", return_value=far["speed"]
        ):
            result = region.outer_columns(case, -1, [np.pi / 2])
        np.testing.assert_allclose(result["columns"][0]["interval"], [-0.2, -0.1])

    def test_damping_targets(self):
        """Pure damping cannot hold a toe equilibrium that requires static assistance."""
        for profile in ("OF", "wOF"):
            with open_device(Path("examples/controllers/viscous.py")) as device:
                law, _ = region.tabulate(region.device_function(device, profile), "viscous",
                                         "test", 0.1, 0.2, check_points=10)
            off, gc = (reference_case(profile, "backward", mode) for mode in ("none", "gc"))
            case = region.device_case(off, gc, law)
            self.assertEqual(case.targets, off.targets)
            self.assertEqual(case.motor_limit, law.limit)
            self.assertAlmostEqual(float(region.R.command(case, 1.7, -1.0)), 8.0)
            if profile == "OF":
                # Damping reverses the acceleration sign used by both barriers.
                outer = region.outer_columns(case, -1, [1.91])
                self.assertEqual(outer["omitted_barriers"], ["braking", "pushing"])
                self.assertEqual(outer["columns"][0]["interval"], [-region.SCAN_LIMIT, 0])

    def test_reach_inputs(self):
        """All fixed-foot cases work from the checkout alone."""
        for profile in POPULATIONS:
            for direction in ("forward", "backward"):
                off, gc = (reference_case(profile, direction, mode) for mode in ("none", "gc"))
                self.assertEqual((off.motor_limit, gc.motor_limit), (0, 50))
                self.assertEqual((len(off.targets), len(gc.targets)), (2, 2))
                self.assertEqual(gc.targets[0][-1], 1)
                self.assertEqual(off.mass, gc.mass)
        areas = {"inner_area": 0, "outer_area": 1}
        change = net_change(areas, areas)
        self.assertIsNone(change["highest"])
        self.assertIsNone(change["inner_estimate"])
        json.dumps(change, allow_nan=False)
