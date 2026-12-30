# Controller guide

[Quick start](../README.md#quick-start) · [Model equations and results](MODEL.md)

## Exoskeleton controller

Pass a Python or MATLAB file to `--controller`. The function name must match the filename.
The controller receives the current ankle state and returns assistance torque. Human feedback
is configured separately with `--human-feedback`. The older `--device` flag remains available.

The [Python](../examples/controllers/viscous.py)
and [MATLAB](../examples/controllers/viscous.m) examples implement the same law. At simulation time
zero, `reset` is true. Clear any persistent state before producing the first command.

| Model | Ankle inputs in radians and rad/s | Output in Nm |
|---|---|---|
| `paper` | One forward-positive lean relative to the fixed foot | One bilateral torque, ±50 Nm |
| `contact` | One ankle relative to the moving foot | One bilateral torque, ±50 Nm |
| `human` | Joint coordinates in left, right order | Two torques, ±25 Nm each |

Return a finite 1-D Python vector or MATLAB column vector and the exact tag `Nm`. MATLAB
also accepts a scalar for a single channel. A positive motor input acts along the positive joint axis.

An optional fifth argument supplies an observation dictionary or MATLAB struct.
[Gravity compensation](../examples/controllers/gravity_compensation.py) reads `profile.stiffness_nm`.
`human_ankle_nm` holds the most recently applied human torque. `normal_n`, `friction_n`
and `cop_m` describe the previous physics sample. On reset they are NaN and `contact_time_s` is −1.

## Sampling and feedback

- `--dt` defaults to 0.001 s. Set the human and device clocks with `--control-period` and
  `--device-period`. Each period must span a whole number of physics steps.
- `--command-delay` and `--device-delay` are in simulated seconds. Device timing defaults to
  the human settings. At a shared tick the device samples first. Commands are held between updates.
- The simulation commands and Python API use `fixed` human feedback for every model by default.
  Adding a controller file leaves this choice unchanged. Each arm saves the choice in
  `config.json`. For the earlier scalar default without a controller file, pass
  `--human-feedback readapted` or set `RunConfig(human_feedback="readapted")`.
- In scalar models, `--human-feedback readapted`
  subtracts the limited device request before applying human strength and rate limits.
  With a device delay, compensation can start before the torque reaches the ankle.
- `--strength` scales human torque and rate limits together. Use `--mt-scale` and `--mrtd-scale`
  to vary them separately. The [RunConfig](../src/sim/simulation.py) API also exposes fixed-foot
  motor limits, gravity compensation length error and a first-order delay approximation.
  Set `bilateral_device_limit_nm` per ankle for the articulated model (default 25 Nm).

## Run and inspect

Use paths outside the repository for your own functions if desired. The working directory
for commands is the repository root. Add `--video` to also render an MP4, a poster and a GIF.

```bash
python -m src compare --model human --initial-posture flat_feet \
    --controller examples/controllers/viscous.py --duration 2 --control-period 0.01 --out logs/bilateral
python -m src replay logs/bilateral/external
```

| Output | What to look for |
|---|---|
| `paired.json` | External comparisons classify each pair as `both`, `device_only`, `off_only` or `neither` |
| `comparison.png` | State, torque and contact traces for each arm |
| `external/metrics.json` | Recovery, final stability and first contact violation |
| `external/episode.npz` | Pre-step arrays of requested and applied torques, state and sample times |
| `external/signals.csv` | Scalar signals for plotting |
| `external/device/`, `config.json`, `model.xml`, `provenance.json` | Saved source, settings, model and runtime identity within the arm directory |

In `episode.npz`, `human_raw_nm` is the simulated human torque command before the
actuator limits. `human_applied_nm` is the torque sent to the model. Both are in Nm.

Replay reads the `external/` folder of a saved trial and executes the controller code stored there. Default absolute tolerance
is 1e−10 with zero relative tolerance. Install any additional controller dependencies separately.
To reproduce the failed arm from the fixed-foot quick start, run the external gravity law at the same start.

```bash
python -m src compare --controller examples/controllers/gravity_compensation.py \
    --lean=-0.05 --velocity 0.3333333333333333 --control-period 0.01 --out logs/gc
python -m src replay logs/gc/external
```

Expect `matched=true` and `recovered=false`. For a batch, the benchmark saves four example
starts for each feedback law. Add `--grid` for the 13 × 13 grid and `grid.csv`.

```bash
python -m examples.benchmark --controller examples/controllers/viscous.py --out logs/bench
```

### Recovery grid

```bash
python -m examples.benchmark --controller examples/controllers/gravity_compensation.py --grid --out logs/grid
```

This runs 169 fixed-foot OF starts under each human feedback law. In
`logs/grid/benchmark.json`, read `grid.fixed.gc_vs_off` and `grid.readapted.gc_vs_off`.
For the README table, `device_only` counts gains and `off_only` counts losses.
A missing category has zero cases. The external gravity law provides a cross-check. Each row of `grid.csv` gives the
initial lean, speed and outcomes for all three arms.

## MATLAB Engine

Set `MATLAB_ROOT` to your Linux installation. The environment check runs `standing_pd`
and compares Python and MATLAB damping torques for one and two ankle channels.

```bash
export MATLAB_ROOT=/path/to/MATLAB
python -m pip install "$MATLAB_ROOT/extern/engines/python"
export LD_LIBRARY_PATH="$MATLAB_ROOT/sys/os/glnxa64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m install.check_environment --matlab
python -m src compare --controller examples/controllers/viscous.m \
    --lean=-0.05 --velocity 0.3333333333333333 --control-period 0.01 --out logs/matlab
```

The Engine runs synchronously. Simulated sample periods do not guarantee wall-clock deadlines.

## Human torque and policy inputs

Choose one source of human torque. The exoskeleton controller supplies its own torque separately.
`examples.replay` generates example CSV and MAT files. Use `run --trajectory` to apply those
torques or `replay` to verify a previously saved controller episode.

- CSV files contain time in seconds followed by torque channels. MAT files contain
  `time_s` and `torque_nm` with one row per sample. Cover the entire run with strictly increasing
  times. Interpolation is linear by default, with `--interpolation zoh` available.
- Online MATLAB human feedback uses `[torque, unit] = f(time_s, state, reset)`.
  For one ankle the state contains lean, speed and applied human torque. The articulated state
  contains qpos, qvel and six torques, ordered left hip, knee, ankle, then right hip, knee, ankle.
  [standing_pd](../src/matlab/standing_pd.m) uses the fixed-foot OF model without assistance.
- A fixed-foot `--hjb-policy` supplies human torque **rate** in Nm/s. Use `run` with the matching
  body, horizon and device mode. [Solver requirements](MODEL.md#optional-solvers).

```bash
python -m src run --model paper --profile OF --exo none --matlab-function standing_pd \
    --matlab-directory src/matlab --out logs/standing
python -m examples.replay --out logs/input
python -m src run --trajectory logs/input/torque.csv --duration 1 --out logs/csv
python -m src run --trajectory logs/input/torque.mat --duration 1 --out logs/mat
```
