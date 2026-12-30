"""Wang platform data shared by the simulator and offline prediction study."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.signal import butter, sosfiltfilt

BODIES = {3: (79.12, 1.80), 4: (63.10, 1.78), 5: (70.56, 1.79), 6: (58.24, 1.65),
          7: (68.75, 1.75), 8: (60.33, 1.63)}
DEVELOPMENT = range(3, 7)
STARTS = range(162, 300, 23)
DEFAULT_DATA = Path("external/wang/Processed_Data.zip")
FS = 100
LAGS = 2 * FS + 1  # Current acceleration and two seconds of history.
LOWPASS = butter(4, 6, fs=FS, output="sos")


def trial(archive, person, number):
    """Read platform motion, three joint angles and horizontal force in body weights."""
    folder = f"Processed_Data/Subj{person:02d}"
    with archive.open(f"{folder}/Mocap{number:04d}.txt") as stream:
        names = stream.readline().decode().split()
        columns = [names.index(f"T{i}.PosX") for i in range(1, 6)] + [names.index("FP1.ForX")]
        mocap = np.loadtxt(stream, usecols=columns)
    with archive.open(f"{folder}/Motion{number:04d}.txt") as stream:
        motion = np.loadtxt(stream, skiprows=1, usecols=(0, 1, 2, 3))
    n = min(len(mocap), len(motion))
    # The sagittal convention reverses laboratory X for both markers and force.
    position = sosfiltfilt(LOWPASS, -mocap[:n, :5].mean(axis=1))
    accel = np.gradient(np.gradient(position, 1 / FS), 1 / FS)
    force = -mocap[:n, 5] / (BODIES[person][0] * 9.81)
    force -= force[:8 * FS].mean()
    response = sosfiltfilt(LOWPASS, np.column_stack((motion[:n, 1:], force)), axis=0)
    return motion[:n, 0], accel, response


def check_data(path, people=DEVELOPMENT):
    """Check that the selected trials are available without loading the recordings."""
    with ZipFile(path) as archive:
        for person in people:
            for number in (2, 3):
                for signal in ("Motion", "Mocap"):
                    archive.getinfo(f"Processed_Data/Subj{person:02d}/{signal}{number:04d}.txt")
