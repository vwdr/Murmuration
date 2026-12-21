# Can each telescope use its own observations to steer?

[Replay](AdaptiveFlight.mp4) · [Decision protocol](../../journey/2026-12-20/adaptive/plan.md) · [Engineering journal](../../journey/2026-12-20/adaptive/README.md)

## What changed

The [previous local controller](../local/README.md) flew with a fixed set of ten equally weighted sky models. Now each station can change those weights once, after 48 minutes, using only completed measurements with its three closest available neighbors within 1,450 m. A missing or burning partner contributes no sample. There is no exchange of weights, vote on a fleet position, assigned geometry or centralized command. The common clock, target direction, library of ten models and burn schedule are provided in advance.

In the video the gold circles show where each station would have been under unchanged weights. Gold lines connect the two versions of each station. Each row on the right represents one telescope. The ten columns combine five candidate radii with two width multipliers. Brighter cells receive more weight. The camera follows the adaptive centroid. Positions are simulated, vehicle dimensions are enlarged 17 times and the Earth and stars are illustrative. The flight shown is the first held start, 73000, with a wider source.

## Initial experiment

[Individual fits](fits.csv) · [Paired effects](effects.csv) · [Eight local weight histories at the update](stations.csv) · [Additional noise draws](repeat.csv)

![Uncertainty intervals by observation span](Effects.png)

128 fresh initial formations, seeds 73000–73127. No changes to earlier checkpoints. The primary endpoint is the mean absolute error of the fitted Einstein radius in milliarcseconds (mas), using only the final 72 minutes, for a source 35% wider than the nominal template. The true radius is 0.731 arcsec. Fit flux, width and radius together. Compare adaptive minus static on matched starts. The interval is the 2.5th and 97.5th percentiles of 10,000 paired bootstrap means (seed 79000).

| Case | Adaptive | Static | Difference and interval |
|---|---:|---:|---:|
| Wider, last 72 min | 7.819 | 8.163 | −0.345 [−1.225, 0.524] |
| Wider, full flight | 5.607 | 5.809 | −0.201 [−0.670, 0.244] |
| Nominal, last 72 min | 5.569 | 5.561 | +0.009 [−0.637, 0.676] |
| Nominal, full flight | 4.070 | 3.979 | +0.092 [−0.253, 0.429] |

The primary interval includes zero. Ordinary flocking scored 7.415 mas on the same primary endpoint. Only 62 of 128 adaptive runs beat static on this draw. The full-flight comparison reuses information that affected steering and is secondary. All fleets consumed 8.81035 g. The minimum audited separation was 174.58 m. Both science policies accepted exactly the same pairs. The adaptive policy changed 74.25% of subsequent scheduled commands for the wide source, measured by a command-vector difference greater than 1e−6. Mean final displacement from the static trajectory was 71.28 m.

### What the spacecraft know

The two-hour experiment inherits the J2 dynamics, changing mass, local emergency response, nominal state packet errors, thrust limits, station phase residuals and thermal model in the previous study. Each telescope receives 69–72 accepted complex pair measurements before the update. The software simulates all measurements, then routes only incident pairs and their noisy projected baselines. The simulator uses the actual source to generate signals. The policy never receives that source label. A prefix-only replay regenerated all weights, and a test perturbs other pairs to verify M01 cannot use them.

For each template v and accepted visibility vector z, the local score is max(0, Re(vᴴz))² / (2σ²‖v‖²). This profiles a nonnegative flux. A softmax over scores reweights the same finite-difference radius sensitivity tables used by the static controller. No data gives equal weights. These are heuristic relative likelihood weights. Residual station errors correlate pair phases, while the score treats noise as independent. The local decision uses midpoint baselines and the fleet truth signal integrates over each exposure. No model of correlator link throughput or latency is included.

Offline fitting searches 0.40–0.90 arcsec in 0.01 steps and width multipliers 0.6–1.8 in 0.1 steps. Flux is profiled analytically. Local parabolic refinement follows the radius ridge across widths. Boundary and refinement flags stay in the estimates and CSVs. The fixed-width comparator uses width 1.0. There is no new RL training here. This is an analytical update for a possible future imitation teacher.

### Conditional repeat check

With the original trajectories fixed, 16 additional noise draws per start favored adaptation on the wide source, 7.833 versus 8.378 mas. Expanding the width search to 0.4–2.2 reduced flagged fits from 218 to 53 for adaptive and from 183 to 41 for static, each out of 2,048. The expanded comparison gave 7.953 versus 8.503 mas. This repeats the measurement process on the original maneuvers and does not replace the first endpoint.

## Fresh test · Does the target itself matter?

[Target-swap data](swap.csv) · [Paired intervals](swap_effects.csv) · [Protocol amendment](../../journey/2026-12-20/adaptive/plan.md)

![Paired errors for all 128 fresh starts](Swap.png)

Each point is one start. Below the diagonal, receiving the correct local data reduced error. The labeled example, 74087, is the worst regression against static guidance. Its error rose from 7.61 to 11.86 mas.

This follow-up uses new starts 74000–74127, two true radii (0.547 and 0.731 arcsec) and width multiplier 1.35. For each start and radius, compare these choices under the same actuator budget and measurement noise.

1. **Correct target.** Steer from each agent's actual first-stage measurements.
2. **Static.** Keep all ten models equally weighted.
3. **Swapped.** Replay each agent's guidance from its own counterfactual observation of the other ring. Measure the original ring along that trajectory.

The paired swap holds the first-stage noise variates fixed while changing the source. It requires a counterfactual simulation and is used only as an experimental control. New noise for the final 72 minutes is paired across all arms. Average over 16 noise draws per radius, then average the two radii before resampling whole starts. Width search spans 0.4–2.2. No first-stage observations enter the scored fits.

| Steering | Mean absolute error | Correct minus comparator (mas) | Starts improved |
|---|---:|---:|---:|
| Correct target | 7.393 mas | — | — |
| Static | 7.928 mas | −0.535 [−0.733, −0.329] | 93/128 |
| Swapped | 7.938 mas | −0.545 [−0.758, −0.321] | 90/128 |

Each of the two contrasts uses a 97.5% paired percentile bootstrap interval (10,000 draws, seed 79100) for a Bonferroni familywise target of 95%. The intervals describe variation across simulated starts with these two specified skies. All policies spent 8.81035 g and retained all 1,008 scheduled post-update pair samples per flight. The closest pair reached 176.24 m. Correct, static and swapped retained respectively 87, 70 and 51 flagged fits out of 4,096 each. The extra flags in the correct condition warrant investigation.

The two contrasts pass the follow-up rule. This supports a benefit from target-specific data within this synthetic family. It does not resolve the original one-draw endpoint, prove a teleodynamic equilibrium or establish transfer beyond the simulated instrument. In particular the initial and follow-up studies differ in targets, fitting grid, noise replication and flight seeds. No real telescope data, hardware flight test or STK comparison is included.

## Reproduction

From the repository root, use the existing Python environment. FFmpeg is required for the replay. Raw trajectories and full-resolution media are generated under runs/adaptive. The Git repository retains results and a compact preview.

```sh
python adaptive_study.py --pilot
python adaptive_study.py
python adaptive_report.py
python adaptive_audit.py
python adaptive_repeat.py
python adaptive_swap.py
python validate_swap.py
python swap_plot.py
python adaptive_movie.py
python -m unittest discover -v
```

Seed suffixes are 800 for navigation, 741 for initial station residuals, 930 for thermal noise and 941 for paired repeats. All multipliers are dimensionless. The CSV value held denotes the final 72 minutes. Rows marked common intersect available baselines between static and adaptive flights. In stations.csv each r..._w... field holds one normalized local model weight. There is one row per vehicle, start and source width.
