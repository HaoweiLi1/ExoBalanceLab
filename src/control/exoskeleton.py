"""Load Python and MATLAB exoskeleton controllers. Torque channels follow the ankle order."""

import inspect
import runpy
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.control.bridge import MatlabController


def add_controller_argument(parser, *, required=False):
    parser.add_argument(
        "--controller", "--device", dest="device", metavar="FILE", type=controller_path,
        required=required, help="ankle exoskeleton controller (.py or .m)",
    )


def controller_path(value: str) -> Path:
    """Resolve the old bundled examples while giving user files priority."""
    path = Path(value)
    if path.parent == Path("scripts/device") and not path.exists():
        name = "gravity_compensation" if path.stem == "ankle_assist" else path.stem
        return Path("examples/controllers") / (name + path.suffix)
    return path


@dataclass
class DeviceController:
    """The first sample of each episode requests a controller state reset."""

    feedback: Callable
    source: Path
    with_observation: bool | None = None
    matlab_release: str | None = None
    source_bytes: bytes = field(init=False, repr=False)

    def __post_init__(self):
        self.source_bytes = self.source.read_bytes()
        if self.with_observation is None:
            parameters = inspect.signature(self.feedback).parameters.values()
            self.with_observation = (
                sum(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in parameters) == 5
            )

    def torque(self, time_s, angle_rad, velocity_rad_s, reset, observation=None):
        """Return one torque per input channel in Nm, before actuator saturation."""
        args = (time_s, angle_rad, velocity_rad_s, reset)
        values, unit = self.feedback(*args, observation) if self.with_observation else self.feedback(*args)
        if unit != "Nm":
            raise ValueError("Device output must declare torque in Nm")
        values = np.asarray(values)
        if values.shape != angle_rad.shape or values.dtype.kind not in "fiu" or not np.isfinite(values).all():
            raise ValueError("Device must return one finite real torque per ankle channel")
        return values.astype(float, copy=True)

    def identity(self):
        return {"file": self.source.name}


@contextmanager
def open_device(path: Path):
    """Load a trusted standalone Python or MATLAB function with the same name as its file."""
    path = path.resolve(strict=True)
    if not path.stem.isidentifier():
        raise ValueError("Use a valid function name as the device filename")
    if path.suffix == ".py":
        feedback = runpy.run_path(str(path)).get(path.stem)
        if not callable(feedback):
            raise ValueError(f"{path.name} must define a function named {path.stem}")
        yield DeviceController(feedback, path)
    elif path.suffix == ".m":
        import matlab

        # MatlabController verifies on entry that MATLAB resolves the function to this file.
        with MatlabController(path.stem, path.parent) as transport:
            engine = transport.engine
            extended = transport.input_count == 5

            def feedback(time_s, angle, velocity, reset, observation=None):
                angles = matlab.double(angle.reshape(-1, 1).tolist())
                speeds = matlab.double(velocity.reshape(-1, 1).tolist())
                extra = ()
                if extended:
                    context = dict(observation)
                    context["human_ankle_nm"] = matlab.double(
                        context["human_ankle_nm"].reshape(-1, 1).tolist()
                    )
                    extra = (context,)
                values, unit = engine.feval(path.stem, time_s, angles, speeds, reset, *extra, nargout=2)
                result = np.asarray(values)
                if result.ndim > 2 or (result.ndim == 2 and result.shape[1] != 1):
                    raise ValueError("MATLAB device output must be a column vector")
                return result.reshape(-1), unit

            yield DeviceController(feedback, path, extended, transport.release)
    else:
        raise ValueError("Device controller must be a .py or .m source file")
