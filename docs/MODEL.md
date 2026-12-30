# Models and evidence

[Controller guide](CONTROLLERS.md) · [Study results](#study-results) · [Solver setup](#optional-solvers)

## Coordinates and mechanics

World x points forward, y left and z up. In the scalar models, lean
`q = theta − π/2` is zero at upright. Forward lean and dorsiflexion torque are positive.
The fixed-foot model follows [Raz et al.](https://doi.org/10.1109/TNSRE.2025.3549641).
For body mass m excluding both feet and pendulum length l, the plant and assistance laws are

```text
I    = m l²
q̈    = (m g l sin(q) − b q̇ + human torque + device torque) / I
GC   = clip(−m g l sin(q), −50, 50) Nm
PD   = clip(−Kp q − Kd q̇, −50, 50) Nm
Kp   = m g l
Kd   = 0.3 sqrt(I Kp)
```

The restoring PD signs follow journal Eq. 13. [Preprint v3](https://arxiv.org/html/2408.05418v3)
Eq. 16 has opposite signs. The released GC implementation also differs in smoothing and signs.
Keep the source baseline and platform equations separate when comparing outcomes.

| Flag | Foot and body | Contact |
|---|---|---|
| `--model paper` | Fixed foot, point-mass pendulum | Required reactions reconstructed from dynamics |
| `--model contact` | Moving foot, single pendulum | MuJoCo floor contacts |
| `--model human` | Nine degrees of freedom with hip, knee and ankle joints | Two moving feet, distributed inertia |

The [profiles](../src/model/pendulum.py) cover young and older female and male models
(YF, YM, OF, OM) and a weaker OF profile (wOF). The default `table_i` uses printed values
and g = 9.81 m/s². `--parameters authors` uses the source values and g = 9.8 m/s².
The source YF and OF heights are 1.653 and 1.58 m. Printed heights are 1.65 and 1.59 m.

## Recovery and reachability

[Standing recovery](../src/sim/evaluation.py) requires positive normal force, nonnegative
pressure-center and friction margins, foot pitch below 0.035 rad and slide below 0.02 m
throughout. Absolute lean and speed must stay below 0.05 rad and 0.05 rad/s for the last
second, or the whole run if shorter. The articulated center of mass must stay above 60%
of its initial height. Check time resolution for fast moving-foot perturbations. In one
transfer study, contact failures at 1 ms disappeared at 0.5 and 0.25 ms, while prediction
errors persisted.

The optional `--daphna-target` tests the terminal state against ankle and toe boxes,
including endpoint contact. The endpoint uses the final state and the device torque
held over the last step, before the next controller update. Reaching a terminal box does not establish indefinite balance.
A time-dependent HJB policy controls human torque rate in Nm/s.

[Reachability](../src/reach/region.py) asks whether some admissible human torque history
can reach a target at 1.8 s. Initial human torque may vary. The solver uses a spline search
and braking bounds, with bundled [terminal boxes](../src/reach/targets.json) from the source
models. Each of five profiles shares its target boxes across directions. Backward
intervals use negative angular velocities. A device with zero torque at rest across
the angle table uses the unpowered targets. Other devices shift the gravity-compensation
target torques to match static equilibrium, retaining the archived widths (1 Nm ankle
half-width). The solver checks the centers against torque limits. It does not recompute
a device-specific invariant set. The identical YM and OF assisted toe widths come
from the two upstream parameter files. Their equilibrium torques differ.

```bash
python -m src reach --controller examples/controllers/partial_gc_damping.py --population OF \
    --direction forward --out logs/reach
```

Use a time-invariant function of angle and speed with a fixed profile. Return the unsaturated
command and let the plant apply its limit. Delays, contact feedback and internal controller
state are outside this calculation. The area estimates integrate sampled velocity intervals across
angle columns. Accuracy depends on interpolation, sampled derivative bounds and grid
spacing. Check each arm’s `omitted_barriers` in the JSON.
If the acceleration changes sign where the method requires a fixed sign, the solver
drops the affected outer bound. For example, with pure damping in backward motion
both barriers can drop out, leaving only instantaneous feasibility on the speed grid.
A wide interval may then give no answer about benefit. A failed trajectory search
alone cannot prove infeasibility.

## Paired animation

The [opening animation](assets/pairs.gif) starts with the articulated older female (OF)
model, both feet flat. Within each pair, the two models have identical joint positions at release,
velocities, device mass and human feedback gains. Only the ankle assistance changes.
Both start with zero human torque before the first control update. The first recorded
sample at t = 0 already includes the commands applied for the first physics step.
For OF at 0.08 rad, the device supplies 0 Nm with power off and −41.55 Nm across
both ankles with gravity compensation. The synthetic linear quadratic regulator uses
gains computed without assistance. The blue device supplies zero torque. The orange device compensates for gravity.

| Initial forward lean | Power off | Gravity compensation |
|---|---|---|
| 0.04 rad | Recovered | Recovered |
| 0.06 rad | Fell | Recovered |
| 0.08 rad | Fell | Recovered |
| 0.10 rad | Fell | Fell |

The second matrix holds the requested lean at 0.08 rad with zero starting speed.
It uses the four standard [Table I profiles](../src/model/pendulum.py). Height, mass,
strength and torque-rate limits vary together. A difference between profiles cannot
be attributed to age or sex alone.

| Articulated model | Power off | Gravity compensation |
|---|---|---|
| Young female (YF) | Fell | Recovered |
| Young male (YM) | Recovered | Recovered |
| Older female (OF) | Fell | Recovered |
| Older male (OM) | Fell | Recovered |

The curves show center of mass height relative to the start (dashed line at 60%)
and total device torque across both ankles. The four OF leans were selected from
16 illustrative starts. These three-second MuJoCo trials do not estimate recovery
thresholds or benefits in people. The [paired results](assets/pairs.csv) include minimum
relative height, first contact violation and recovery at three and six seconds. To
repeat the longer check, change both `--duration` and the output folder below.

### What the final chart measures

[Raz et al., Table II](https://arxiv.org/html/2408.05418v3#S5.T2) reports the percentage
change in **stabilizable region area** relative to no exoskeleton. The chart uses the
published gravity compensation columns. The fixed-foot study varies initial angle and
angular velocity and asks whether an admissible torque history can reach the target.
The two columns separate positive and negative initial velocities. The animations above
start at zero velocity and use one feedback law with a 2 kg device in both arms.

The paper reports a smaller region for negative velocities in all four standard profiles.
Those percentages are published values. Our [independent solver checks](#study-results)
did not reproduce the printed percentages at their reported precision.

### Reproduce the motion

Run these commands in Bash from the repository root. Seven unique pairs cover both
matrices because OF at 0.08 rad appears in both. Each mode subfolder contains the pose
history in `episode.npz` and the verdict in `metrics.json`. The GIF draws silhouettes
from recorded joint poses. Despite the initial forward lean, the unpowered OF model
at 0.08 rad rotates back past upright and falls backward under this feedback law.

```bash
for case in OF/0.04 OF/0.06 OF/0.08 OF/0.10 YF/0.08 YM/0.08 OM/0.08; do
  for mode in none gc; do
    python -m src run --model human --profile "${case%/*}" --initial-posture flat_feet \
      --lean "${case#*/}" --velocity 0 --device-mass 2 --human-feedback fixed \
      --exo "$mode" --duration 3 --dt 0.0005 --control-period 0.01 \
      --out "logs/pairs/$case/$mode"
  done
done
```

## Three outcomes at one speed

Hold the initial angular velocity at +1/3 rad/s. Vary only the lean within the
older female fixed-foot model, with compensating human feedback in all six runs.
Each trace ends at its first contact violation or at six seconds.

![Pressure margin for three starts. Assistance loses, preserves or gains a recovery.](assets/outcomes.png)

| Initial lean | Power off | Gravity compensation | What changes |
|---|---|---|---|
| −0.10 rad | Pass | Fail | The assisted trial starts outside the support boundary. |
| −0.05 rad | Pass | Pass | Both stay inside it. The quick start uses fixed feedback at this same start. |
| 0.00 rad | Fail | Pass | With power off, the required center of pressure leaves the foot at 3.799 s. |

These examples illustrate three outcomes in the 169-start grid. The remaining
category is failure in both arms. A contact violation in this fixed-foot model
does not show a person falling. To reproduce one pair, change `--lean` as needed.

```bash
for mode in none gc; do
  python -m src run --model paper --profile OF --human-feedback readapted \
    --lean=-0.10 --velocity 0.3333333333333333 --control-period 0.01 --exo "$mode"
done
```

## Reproducing the results

Use the [Quick Start environment](../README.md#quick-start) from the repository root.
Choose one or more stages. Each writes a separate folder under a new output directory.
`runs.jsonl` records command completion. The scientific outcomes are in the stage reports.

| Stage | Input | Result |
|---|---|---|
| `validation` | Recorded MATLAB starts, rates and states | 192 MuJoCo rollouts, sample errors and recovery in `cases.json` |
| `table` | HJB contours, trajectory bounds and published percentages | `table_ii.csv` at 1.4 and 1.8 s, with direction tests at 1.8 s |
| `limits` | Fixed human feedback, wOF model | `limits.csv` with 2,366 runs and `summary.json` with gains and losses |
| `held-out` | Wang 07–08, original fitted feedback | 24 windows and the held-out decision |
| `scaled` | Wang 03–06, one frozen fit per excluded person | 48 windows and trial-averaged errors |
| `continuous` | Same eight trials, no resets between windows | Height losses measured in seconds from the start of each 138 s run |
| `beck` | Beck baseline trials, 0.5 ms step | Four folds for each of four baseline comparisons |
| `threshold` | Koushyar S2, reconstructed platform motion | 44 participant–fold combinations, including reversals |
| `timing` | Beck measurements, 1 ms step | Baseline checks before any assisted simulation |
| `prediction` | Wang 03–06, trials 2 and 3 | `prediction.csv` with equal-duration fits and `participants.csv` for individual comparisons |

The [animation trials](#reproduce-the-motion) and [169-start OF comparison](CONTROLLERS.md#recovery-grid)
also run separately. For the wOF sweep, the reference cap is 34 Nm. Change the cap to
10 or 80 Nm, the estimated length to 0.8 or 1.2 times the model length, or the delay
to 64, 129, 193 or 257 ms using either a queue or a first-order approximation.
The full grid counts initial contact violations. Each factor also has a comparison
restricted to starts with valid initial contact at every level.

### Data setup

Download only the files needed for your study. From the repository root, create
the data folders and save each download at the path shown below.

```bash
mkdir -p external/wang external/koushyar external/beck
```

| Save as | Download |
|---|---|
| `external/wang/Processed_Data.zip` | [Wang, Zenodo v1](https://zenodo.org/records/3819630). Keep the archive zipped. |
| `external/koushyar/S2.xlsx` | [Koushyar et al., S2](https://doi.org/10.1371/journal.pone.0210049.s002) |
| `external/beck/data_file_S1.xlsx` | [Beck et al., Data File S1](https://www.ebi.ac.uk/biostudies/files/S-EPMC10169237/NIHMS1887597-supplement-data_file_S1.xlsx) |
| `external/beck/ExoBalance_Series.mat` | [Beck et al., Figshare v1](https://doi.org/10.6084/m9.figshare.21231104.v1) |

For Beck, run this once in MATLAB from the repository root. It converts the
time series to `beck_flat.mat` for Python.

```matlab
addpath('studies')
export_beck_series('external/beck/ExoBalance_Series.mat', 'external/beck/beck_flat.mat')
```

Check the selected inputs before a long run. These examples run the Wang stages alone
or the full set of ten stages.

```bash
python -m studies held-out scaled continuous prediction --out logs/responses
python -m studies all --check
python -m studies all --workers 4 --out logs/reproduction
```

The Wang simulations use the [frozen controller parameters](../studies/data/wang.json).
The scaled model transfers each fit to Beck and Koushyar without fitting their responses.
The separate prediction study trains its own filters from the recording.
The main commands reproduce the specified evaluations. The original controller search,
force reconstruction, two-second age sensitivity analysis and additional calibration
searches were separate studies. To rescore the eight calibration candidates from an
existing archive, use `python -m studies.beck --joint-data PATH/TO/joint_data.json --out logs/selection`
with the Beck inputs above.

### Rebuilding solver inputs

By default `validation` integrates the saved MATLAB torque rates in MuJoCo.
`table` recomputes areas and comparisons from the included projected grids and
trajectory widths. To regenerate policies or recompute trajectories, install the
[optional solvers](#optional-solvers) and use the individual modules. These jobs
can take hours and require substantial disk space.

```bash
python -m studies.validation --solve --out logs/closed_loop
python -m studies.table --solve --search --workers 4 --out logs/fresh_table
```

For another closed-loop run, use `python -m studies.validation --policies logs/closed_loop --out logs/recheck`.
The Table II solver uses frozen target boxes. The YF forward sign check retains
the archived upstream comparison. Recomputing a comparison can still give a
different result from the published percentage.

## Study results

![Continuous standing and simulated loss of height near 99 seconds](assets/standing.gif)

These studies evaluate simulated controllers. Their results do not establish whether
assistance improves balance in people. See [reproduction inputs](#reproducing-the-results) for each stage.

| Study | Finding | Limits |
|---|---|---|
| Fixed foot, [Raz et al.](https://doi.org/10.1109/TNSRE.2025.3549641) | Trajectory intervals agreed with 16 of 20 published directions, disagreed with one and spanned zero in three. HJB counts were 14, 1 and 5. | YF forward PD reversed sign. No HJB area change matched printed precision. Feasible trajectories contradicted 2,442 of 2,450 selected exclusions. |
| Paired recovery | In 169 OF starts, gravity compensation changed fixed PD recoveries from 14 to 2, with no gains. Compensating PD went from 14 to 11, gaining 4 and losing 7. | Depends on the grid and startup. All seven compensating losses began at startup and persisted when requested torques were preset in an exploratory check. |
| Assistance limits | In wOF, power off recovered 12 of 169. Each of 13 assisted settings recovered 1–4, with no new recoveries. | The low counts limit comparisons between delays, motor limits and length estimates. |
| Held-out responses, [Wang](https://zenodo.org/records/3819630) | The original controller stood in 24 of 24 windows from two held-out people. Error ratios were 1.55 hip, 0.86 ankle and 0.62 force. | Failed the joint criterion. This was a different model from the body-scaled one below. |
| Body scaling, [Wang](https://zenodo.org/records/3819630) | 48 of 48 windows passed the standing check. Hip, ankle and horizontal force error ratios were 0.942, 0.936 and 0.527. | Four previously studied people, eight trials. Ankle error improved for only two people. Retiming cut squared force mismatch by 55–91%, yet 0 of 8 trials met motion-based agreement at 6 Hz. |
| Continuous standing | Run for 138 s without restarting, 4 of the same 8 trials lost standing height, the first after about 99 s. | These are simulated failures. The recordings do not show people falling. |
| [Age thresholds](https://doi.org/10.1371/journal.pone.0210049) | Observed young–older gap 4.421 cm. Simulated failure was followed by success in 28 of 44 participant–fold combinations. | No interpretable simulated threshold. 378 of 383 inputs required extrapolation. |
| [Assistance timing](https://doi.org/10.1126/scirobotics.adf1080) | All four baseline comparisons failed across 25 trials and four folds. | The protocol stopped before simulating pulses, so the effect of timing was not tested. |

In the body-scaling and filter comparisons, an error ratio is squared prediction error relative
to a constant at each window's mean, averaged equally over trials. Below 1 beats the constant. Body-scaling windows lasted 23 s,
with two seconds of warm-up. Standing height was lost when the center of mass fell to 60% of
its starting height or lower.

### MATLAB and MuJoCo replay

Each model contributed 48 starts across two directions and two device settings
(power off and gravity compensation). Each set of 12 included four interior starts,
four just inside the predicted boundary and four just outside. Both simulators used
MATLAB feedback with 1 ms control updates over a 1.4 s horizon.

| Model | Matched | Completed | Recovered inside | Recovered outside |
|---|---:|---:|---:|---:|
| Older female | 48/48 | 48/48 | 32/32 | 16/16 |
| Young male | 48/48 | 48/48 | 28/32 | 13/16 |
| Young female | 48/48 | 47/48 | 26/32 | 14/16 |
| Older male | 48/48 | 48/48 | 25/32 | 13/16 |
| **Total** | **192/192** | **191/192** | **111/128** | **56/64** |

One young female backward trial lost contact at 0.666 s and left the policy domain
at 1.383 s. Its two executions matched until termination. It counts as a failed
recovery. These selected starts test the boundary and cannot estimate population rates.

### Follow-up checks

These exploratory checks reused previously studied participants and leave the results above unchanged.

| Question | Result |
|---|---|
| Can one calibration fit both Wang and [Beck](https://doi.org/10.6084/m9.figshare.21231104.v1)? | No. Eight damping, stiffness and feedback settings reduced mean signed pressure-center error at 80 ms from +3.31 to +1.90 cm, but Wang standing passes fell from 48 to 47 and hip and ankle ratios rose above 1. All 16 Beck baseline comparisons failed. No candidate met the stricter stability margin in any of 28 selections. |
| Does processing explain the discrepancy? | Not on its own. Two Beck platform filters failed all 16 comparisons. A different Wang mass model raised force agreement at 6 Hz from 0 to 1 of 8 trials. |
| Can the model recover the age gap? | No. At 0.5 ms with a two-second contact, height and forefoot criterion, all 44 person–model combinations gave a threshold, but the gap was 0.45 cm against 4.421 cm measured. Requiring a stable final second left 18 interpretable thresholds. |

### Equal training time on less similar inputs

Does a filter trained on one person predict that person better than a filter trained on others?
Each linear filter used two seconds of platform acceleration, the same ridge setting and
**140 seconds of training responses** from trial 2. Tests used six 21-second windows per
person from trial 3, at least eight seconds away from the training timeline. The single-donor
control averages errors over one filter per other person. The mixed control trains one filter
on alternating 10-second blocks from the other three people, averaged over all six orders.

| Test inputs | Training source | Hip | Knee | Ankle | Horizontal force |
|---|---|---:|---:|---:|---:|
| All | Personal | 0.740 | 0.736 | 0.787 | 0.297 |
| All | Single donor, averaged | 2.748 | 3.318 | 2.305 | 0.355 |
| All | Mixed donors | 2.291 | 1.995 | 1.522 | 0.318 |
| Less similar | Personal | 0.856 | 0.716 | 0.720 | 0.252 |
| Less similar | Single donor, averaged | 2.819 | 3.040 | 2.442 | 0.295 |
| Less similar | Mixed donors | 2.325 | 1.793 | 1.559 | 0.260 |

More than half of the test instants (26,572 of 50,400) had a two-second input history matching
some training history at |r| ≥ 0.95. The less similar rows keep the 5,735 instants (11.4%)
where every match had |r| < 0.80.

Personal calibration reduced knee and ankle error for all four people against both controls,
including on less similar inputs. Hip and force gains were inconsistent. Against the mixed
control on less similar inputs they held for three and two people. In an earlier comparison
with unequal training time, one person produced the mean hip and force gains, and removing
that person reversed both.

**Limits.** With four people, even four consistent improvements give a two-sided exact
sign-flip p-value of 0.125. The donors are shared, and the test windows had been examined
before. Each person's two trials repeated nearly the same platform motion (r = 0.995–0.998),
so transfer to a new sequence is untested. Zero-phase filtering and window centering use future samples, so
this is offline prediction. The difference may reflect individual control, calibration, body
scale or the repeated sequence.

Across people, the body-scaled model predicted joint motion better than a linear filter over
eight trials (hip 0.942 against 1.399, ankle 0.936 against 1.257). The filter tracked
horizontal force better (0.309 against 0.527).

### What remains unknown

The public records lack individual failed attempts for the age study, and synchronized
delivered torque and foot orientation for the assistance study. The work ended without a
validated estimate of human ankle damping or a prediction of how much assistance helps a person.

## Optional solvers

The [MATLAB tree](../src/matlab/) contains the online example, platform solver
(`platform/solve_hjb.m`), upstream comparison code and optional CUDA spatial operator.
In MATLAB, use `addpath(genpath('src/matlab'))` from the repository root.
Use the [Engine setup](CONTROLLERS.md#matlab-engine) for online feedback.

The original HJB workflow expects these separate checkouts and the ToolboxLS kernel.

```bash
git clone https://github.com/Raquelometer/AnkleExoBRS.git external/daphna/AnkleExoBRS
git -C external/daphna/AnkleExoBRS checkout 517ab41b7767c5ab0e856a8885b118bd739a5011
git clone https://github.com/HJReachability/helperOC.git external/daphna/helperOC
git -C external/daphna/helperOC checkout 4ff68174c616d8aa4dccbee9ebf36665999c90f1
unzip -n /path/to/toolboxLS-1.1.1.zip -d external/daphna/ToolboxLS
python -m install.check_environment --solvers
```

For the optional Linux CUDA operator, set `MATLAB_ROOT` to the MATLAB installation,
`EXO_CUDA_INCLUDE` to the CUDA header directory and `EXO_NVRTC` to the full path of
`libnvrtc.so`. Run `bash src/matlab/spatial/build.sh "$PWD/logs/spatial"` with g++ and
the CUDA driver library available. The PTX build targets `compute_80`.

Download [ToolboxLS](https://www.cs.ubc.ca/~mitchell/ToolboxLS/) for the kernel.
Recomputing targets also uses YALMIP, SeDuMi and polyhedra utilities.
`stream="policy"` saves all time layers to a v7.3 MAT file. `stream="area"` retains a
projection only. [HJB feedback](../src/control/hjb_policy.py) needs the full value history.
