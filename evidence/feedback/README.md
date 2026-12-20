# S1 feedback · 20 December 2026

[Archived encounter replay](Feedback.mp4) · [Failures and decisions](../../journey/2026-12-20/feedback/README.md) · [Protocol](../../journey/2026-12-20/feedback/plan.md) · [Research checklist](../../CHECKLIST.md)

![Archived failure 126](Feedback.png)

The upper graph shows projected path along the target direction. The lower graph magnifies the two feedback controllers. Ticks mark impulses. The velocity totals cover all five periods. The numerical accuracy comparison excludes the first period. This study uses the [two-spacecraft orbit](../stari/README.md).

## Published basis

- [Rizza, Foss, Monnier, Cutler and D’Amico, sections 3 and 5](https://slab.stanford.edu/sites/g/files/sbiybj25201/files/media/file/ieee_stari_trajectory_design-17.pdf) supply the S1 formation and motivate condition-based station keeping. We take the 5% magnitude and 60 arcsecond directional error scales from Table 4. Here the latter is applied independently on each tangent axis. Their element-space control boxes differ from our projected path trigger.
- [Relative navigation from line of sight and range](https://www.sciencedirect.com/science/article/pii/S1270963815003235) informs the inertial geometry. [Fraser and Ulrich, 2021](https://doi.org/10.1016/j.actaastro.2020.10.016) motivate testing filter behavior with inaccurate noise assumptions. We use a conventional measurement update and an independently designed alarm.
- [NASA TM 2012-217586](https://ntrs.nasa.gov/api/citations/20120011947/downloads/20120011947.pdf) discusses augmented states for sensor bias and observability. The two bearing offsets here are synthetic. We have no calibrated flight sensor or hardware data.

## Experimental choices

All methods share the same nonlinear J2 RK4 truth solver and a synthetic inertial target. The 100 m S1 geometry is independent of the eight-craft safety experiment. Initial position and chief orbit are known. Deputy velocity dispersion is 0.1 mm/s per inertial axis. J2, initial orientation and observation timing are known exactly. No drag, attitude dynamics, outages, exhaust plume, finite burn duration or communication loss is modeled.

Every four integration steps (31.54 s), range, range rate and two tangent components of the unit line of sight are measured. The tangent basis follows the predicted line of sight. Errors are independent Gaussian with assumed standard deviations 1 cm, 0.1 mm/s and 100 microradians per component. The noisy condition triples all three scales, including their assumed values. An independent condition adds 300 microradians in one channel without telling the estimator. The filter propagates the deputy nonlinearly. It uses a discrete transition matrix differentiated along the nominal trajectory, a local observation Jacobian, Joseph covariance update and a covariance increment for each commanded impulse. It knows the command but never receives the realized impulse. Timing is defined by integration index times PERIOD/720, starting at zero.

At each sixth of an orbit, predict the next half orbit at 60 nodes using the linearized response to one inertial impulse delayed by two steps (15.77 s). Minimize the sum of squared projected paths plus 0.15² times squared three-dimensional displacement from reference, plus (150 s)² times squared impulse velocity. Round magnitude to 0.01 mm/s increments, cap at 0.30 mm/s and perturb execution. Triggered feedback skips the command when predicted peak absolute offset without it is below 0.18 m. These are project assumptions. Quantization and saturation follow the unconstrained solve. There is no collision avoidance constraint. An ideal initial trim is retained unchanged as a historical comparator. No trim is applied before feedback.

## Results on 128 matched releases

[trials.csv](trials.csv) includes all five controllers under three conditions. The following table uses nominal noise. Values are medians except the last column, which is a mean per release. Integrated delta-v includes the initial trim when applicable.

| Controller | RMS path (cm) | Delta-v (mm/s) | Impulses | Usable windows of 75 if burns interrupt |
|---|---:|---:|---:|---:|
| Coast | 196.58 | 0 | 0 | 5.57 |
| Initial trim | 193.56 | 0.124 | 1 | 5.00 |
| Perfect-state periodic | 2.48 | 2.777 | 30 | 51.00 |
| Estimated periodic | 2.51 | 2.904 | 30 | 51.00 |
| Estimated triggered | 5.01 | 2.352 | 14 | 65.08 |

A window spans 300 seconds. We score complete, consecutive windows in periods 2–5. Endpoints use linear interpolation and interior extrema use the integration samples. A window fails the geometric test at absolute single-arm offset ≥0.25 m. The second rule also rejects any window containing a burn. These are proxy counts, independent of actual starlight availability. Across 9,600 windows, geometry alone rejected one for periodic feedback and two for triggered feedback.

Paired release bootstrap, 10,000 resamples, seed 67000. Triggered minus periodic mean differences and 95% percentile intervals were +2.44 cm RMS [+2.24, +2.63], −0.596 mm/s [−0.662, −0.529] and +14.08 usable windows [+13.60, +14.55] under interruption. Intervals describe these simulated draws only. Minimum sampled separation reached 99.10 m with triggered control. The trigger saturated 174 commands versus 98 periodic. This is a reason to investigate actuator limits.

## Navigation diagnostics

[bias.csv](bias.csv) compares six-state and eight-state estimation under constant or reversing offsets. [change.csv](change.csv) tests unannounced changes on a separate cohort. Coverage is the fraction of individual position and velocity components inside their predicted marginal 95% intervals, averaged over samples in periods 2–5. NIS is the normalized innovation squared for four measurements. NEES is the normalized estimation error squared on the six physical states. Their reference means are four and six under the assumed calibrated model.

The augmented filter estimates two constant offsets with 300 microradian prior standard deviation. Our detector sums four successive pre-update NIS values. Above the upper 0.00001 tail of a chi-square variable with 16 degrees of freedom, it increases the two bias variances by (600 microradians)², repeats the current update from its prior and clears the history. Overlapping windows, nonlinearity and model errors preclude treating that tail probability as an operational alarm rate.

![Coverage with missed changes circled](Misses.png)

The triggered policy detected 59 of 64 changes. Median time to first alarm among detections was 31.54 s. No early alarms or alarms in the 64 matched constant controls were observed. Coverage rose from 51.46% to 93.83% after enabling the detector, averaged over the evaluation span including prechange samples. We count any first alarm after the change through simulation end. This can overstate timely detection. A zero delay means the first affected sample triggered the detector.

## Reproduction

From the repository root with dependencies and FFmpeg on PATH, run in order. New outputs go to runs/feedback.

```sh
python feedback_study.py
python bias_study.py
python change_study.py
python compare_feedback.py
python feedback_plot.py
python -m unittest discover -v
```

Seed 63000 trial 126 and stream 63001 are development only. Main release and sensor/execution streams use 64000 and 64001. Bias study uses 65000–65002 for release, sensor/execution and offsets. Change study uses 66000–66004 for those three, replacement offsets and change epochs. Matched policies share noise draws. Velocity and position columns use SI unless marked. Scenarios and policies are paired and do not multiply the number of independent releases.
