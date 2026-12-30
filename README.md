<div align="center">

# ExoBalanceLab

**A MuJoCo Simulation Platform for Human Standing Balance and Ankle Exoskeleton Control**

[Quick Start](#quick-start) · [Results](#simulation-results) · [Reproduce](#reproduce-the-studies) · [Development](#development) · [Controller Guide](docs/CONTROLLERS.md) · [Models](docs/MODEL.md)

[![Power off versus gravity compensation across starting leans and four body models, followed by published recovery regions](docs/assets/pairs.gif)](docs/MODEL.md#paired-animation)

*Blue · power off &nbsp; / &nbsp; Orange · gravity compensation* &nbsp; · &nbsp; [Watch MP4 · 20 s](docs/assets/pairs.mp4) &nbsp; · &nbsp; [Reproduce the trials](docs/MODEL.md#reproduce-the-motion)

</div>

## Overview

**ExoBalanceLab** compares standing balance with and without ankle exoskeleton
assistance in MuJoCo. Start each trial from the same posture and velocity, then compare
ankle torque, joint motion and foot contact with power off, gravity compensation
or a custom Python or MATLAB controller.

This project was developed under the guidance of [Dr. Daphna Raz](https://robotics.umich.edu/people/students/#:~:text=Daphna%20Raz)
in the [Ozay Lab](https://web.eecs.umich.edu/~necmiye/group.html) at the University of Michigan.
[Prof. Necmiye Ozay](https://web.eecs.umich.edu/~necmiye/) leads the lab.

### Key Features

- **Human models** let you vary foot contact, joint configuration, body size and strength.
- **Controller comparison** runs the same initial state across three assistance conditions.
- **Episode replay** reruns a saved controller and checks its signals against the original simulation.
- **Reachability analysis** estimates which fixed-foot starting states can reach a standing target.

## Quick Start

Start with Git and Conda on Linux. The Python demo needs no MATLAB installation or participant recordings.

```bash
git clone --depth 1 https://github.com/HaoweiLi1/ExoBalanceLab.git
cd ExoBalanceLab
```

Create the environment once. If you already have an `exobalancelab` environment,
skip this step and activate it below.

```bash
conda env create -f install/environment.yml
```

Activate the environment, check the installation and run the demo.

```bash
conda activate exobalancelab
export MUJOCO_GL=egl  # headless Linux with EGL
python -m install.check_environment
python -m src compare --video --out logs/first
```

Open `logs/first/comparison.mp4` to see power off, gravity compensation and PD
assistance from the same start. The plots are in `logs/first/comparison.png`.

To reproduce the figure below, replace the PD controller with the viscous example.

```bash
python -m src compare --controller examples/controllers/viscous.py --human-feedback fixed \
    --lean=-0.05 --velocity 0.3333333333333333 --control-period 0.01 --out logs/demo
python -m src replay logs/demo/external
```

Open `logs/demo/comparison.png` and `logs/demo/paired.json`. Add `--video` to `compare` for an
MP4 and GIF. Each run needs a new output directory.

### Reading the Results

![Lean, ankle torques and pressure margin for the same starting state](docs/assets/signals.png)

This example uses the fixed-foot model. All three arms use the same human feedback
gains. Choose [compensating feedback](docs/CONTROLLERS.md#sampling-and-feedback)
with `--human-feedback readapted` to study how the outcome changes.

**All three runs settle. Only two recover.** With gravity compensation, the required
center of pressure moves outside the foot for 130 ms.

| Arm | Settled in the final second | First contact violation | Recovered |
|---|:---:|:---:|:---:|
| Power off | Yes | — | Yes |
| Gravity compensation | Yes | 1.040 s | No |
| Viscous assistance | Yes | — | Yes |

Replay runs the saved controller source and checks every recorded signal. Only run controllers
and episodes you trust.

## Human Models

| `--model` | Mechanics | Use it to study |
|---|---|---|
| `paper` | Fixed foot and single pendulum | Ankle strategies and feasible ground reactions |
| `contact` | Moving foot and single pendulum | Foot rotation, sliding and loss of support |
| `human` | Two feet with hip, knee and ankle joints | Whole-body recovery and bilateral assistance |

Choose `--profile YF`, `YM`, `OF` or `OM` for the young and older female and male
models. `wOF` uses reduced strength. See [model parameters and equations](docs/MODEL.md#coordinates-and-mechanics).

## Simulation Results

### When does assistance help?

At **0.08 rad of forward lean**, three of the four models in the animation recovered
only with gravity compensation. The young male model recovered either way.
At **0.10 rad**, the older female model fell in both runs.

The animation uses synthetic feedback and shows four of 16 starting leans for the older
female model. All [14 runs](docs/assets/pairs.csv) kept the same outcome at six seconds.
The last chart shows a different measure. In the fixed-foot study, gravity compensation
reduced the recoverable area for backward motion in all four models. The percentages
come from [Table II](docs/MODEL.md#what-the-final-chart-measures). Our solver estimates
differed from the published values.

### How does human feedback change the outcome?

The opening animation uses an articulated model with moving feet. Here we fix
the foot and compare power off with gravity compensation at **169 starting states**
of the older female model. Each mark represents one paired trial.

![Two recovery maps. Fixed feedback loses twelve starts. Compensating feedback loses seven and gains four.](docs/assets/recovery.png)

| Human feedback | Power off | Assisted | Gained | Lost |
|---|---:|---:|---:|---:|
| Fixed | 14 | 2 | 0 | 12 |
| Compensating | 14 | 11 | 4 | 7 |

With compensating feedback, the net loss of three hides eleven changes in outcome.
All seven losses violated the pressure limit at startup. The result depends on the
model, the grid and how assistance starts.
[See three matched examples at one starting speed](docs/MODEL.md#three-outcomes-at-one-speed).

### Do MATLAB and MuJoCo produce the same trajectories?

**192 of 192** trajectory pairs agreed within tolerance over the recorded samples.
One pair stopped early when the controller left its policy domain.
Of the **191** completed pairs, **167** met the recovery criteria.
Recovery succeeded in **111/128** starts classified inside and **56/64** just outside.

![MATLAB and MuJoCo traces of angle, speed and human torque for four preselected starts](docs/assets/trajectories.png)

Each row shows one preselected forward start without assistance. The angle, speed
and torque traces overlap even in the third row, where the model failed to recover.
[Case counts by model](docs/MODEL.md#matlab-and-mujoco-replay).

![Forward and backward regions for the older-female model with power off and gravity compensation](docs/assets/regions.png)

The outlines show the regions computed for the older female model. They
depend on the solver and its assumptions. A point inside can still fail in rollout.

### Does the model stay upright without resets?

The body-scaled model stayed upright in all **48 short windows** of 23 seconds.
When we replayed the same eight trials for 138 seconds without resets, **four** lost
standing height. The [continuous trial animation](docs/assets/standing.gif) shows the first loss around 99 seconds.
These failures occurred in simulation. No human falls were observed in the recordings.

### Does personal calibration improve offline prediction?

We fitted each filter to 140 seconds of responses. On a separate trial, personal filters
reduced knee and ankle errors for **all four participants** compared with both single
and mixed donors. The figure compares personal and mixed training. A ratio of 1
means the predictor tied a constant set to the window mean.

![Knee and ankle error ratios were lower with personal calibration on all inputs and on less similar inputs](docs/assets/prediction.png)

Hip and horizontal force improvements varied across participants. With four people,
even four improvements give a two-sided sign-flip p-value of 0.125.
Only 11.4% of test instants met the lower-similarity criterion. The two trials repeated
nearly the same platform motion, and the filters used future samples. Transfer to a new
perturbation sequence and benefit from live assistance remain untested.

[Prediction protocol and results](docs/MODEL.md#equal-training-time-on-less-similar-inputs)

## Reproduce the Studies

Run the 192 MuJoCo replays and recalculate Table II from the included MATLAB traces,
contours and trajectory bounds. Both commands work in the Python environment from
[Quick Start](#quick-start).

```bash
python -m studies validation table --out logs/reference
python -m studies limits --workers 4 --out logs/sweep
```

The second command runs 13 assistance settings and power off at 169 starts for
the weaker older female model. See the [study guide](docs/MODEL.md#reproducing-the-results)
for fresh MATLAB solves. To run the human-response studies, follow the
[data setup](docs/MODEL.md#data-setup), then run `python -m studies all --check`.

## Development

### Implement a Controller

Save the function below as `my_controller.py` in the repository root. You can also
start from the [Python](examples/controllers/viscous.py) or [MATLAB](examples/controllers/viscous.m)
example. The filename and function name must match.

```python
def my_controller(time_s, angle_rad, velocity_rad_s, reset):
    """Apply a restoring torque to each ankle using its angle and speed."""
    kp = 30.0  # Nm/rad
    kd = 8.0   # Nm·s/rad
    return -kp * angle_rad - kd * velocity_rad_s, "Nm"
```

The simulator calls the function at every controller update. Clear any stored state
when `reset` is true. Return one torque for `paper` and `contact`, or two in left-to-right
order for `human`. The simulator applies motor limits and delays.

Run one controller, compare it with the two baselines, then replay its saved episode.

```bash
python -m src run --controller my_controller.py --out logs/single
python -m src compare --controller my_controller.py --video --out logs/comparison
python -m src replay logs/comparison/external
```

### Configure a Trial

The following command starts the articulated model at the same forward lean as
the opening animation and adds your controller as a third condition.

```bash
python -m src compare --controller my_controller.py --model human --profile OF \
    --initial-posture flat_feet --lean 0.08 --velocity 0 --device-mass 2 \
    --human-feedback fixed --duration 3 --dt 0.0005 --control-period 0.01 \
    --out logs/articulated
```

| Option | Meaning |
|---|---|
| `--lean`, `--velocity` | Initial lean (rad) and angular velocity (rad/s), positive forward |
| `--duration`, `--dt` | Trial length and physics step (s) |
| `--device-mass` | Total mass worn on both legs, including with power off (`human` only, default 2 kg) |
| `--control-period`, `--device-period` | Human and exoskeleton update periods (s) |
| `--command-delay`, `--device-delay` | Human and exoskeleton actuation delays (s) |
| `--human-feedback` | Keep the same human feedback gains or account for assistance |
| `--video` | Render the comparison as an MP4, GIF and poster |

Use `python -m src compare --help` for all options. The [controller guide](docs/CONTROLLERS.md)
covers MATLAB setup, timing and additional observations.

### Inspect the Output

`compare` saves each condition in its own folder. With a custom controller, these
are `none/` (power off), `gc/` (gravity compensation) and `external/` (your controller).

| File under `logs/comparison/` | Contents |
|---|---|
| `comparison.png`, `comparison.mp4` | Synchronized signals and video |
| `paired.json` | Recovery outcomes relative to power off |
| `external/config.json`, `external/metrics.json` | Run settings, contact violations and recovery outcome |
| `external/signals.csv`, `external/episode.npz` | Scalar traces and full simulation arrays |

For multiple starts, use the [benchmark](examples/benchmark.py). For a fixed-foot
recovery region, see the [reachability example](docs/MODEL.md#recovery-and-reachability).

### Project Structure

| Path | Purpose |
|---|---|
| [examples/controllers](examples/controllers/) | Python and MATLAB assistance laws |
| [examples](examples/) | Paired benchmarks, sample torque files and contact checks |
| [studies](studies/) | Study protocols, reference inputs and scoring |
| [src/simulation_commands.py](src/simulation_commands.py) | Options for `run`, `compare`, `reach` and `replay` |
| [src/model](src/model/) | Body parameters, joint mechanics and MuJoCo models |
| [src/control](src/control/) | Exoskeleton interface, MATLAB bridge and HJB feedback |
| [src/sim](src/sim/) | Simulation, recovery scoring and rendering |
| [src/reach](src/reach/) | Trajectory search and recovery regions |
| [src/matlab](src/matlab/) | MATLAB feedback and optional HJB solvers |
| [install](install/) | Environment and dependency checks |
| [tests](tests/) | Regression tests |

### Testing

```bash
python -m unittest discover -s tests
```

Tested on Linux with Python 3.11.17, MuJoCo 3.3.7 and optional MATLAB R2026b.

## Reference

Daphna Raz, Varun Joshi, Brian R. Umberger and Necmiye Ozay.
[Ankle Exoskeletons May Hinder Standing Balance in Simple Models of Older and Younger Adults](https://doi.org/10.1109/TNSRE.2025.3549641).
*IEEE Transactions on Neural Systems and Rehabilitation Engineering*, 2025.
