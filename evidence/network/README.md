# Can one telescope use its neighbors' observations during outages?

20 December 2026 · [Study plan](../../journey/2026-12-20/network/plan.md) · [Journal](../../journey/2026-12-20/network/README.md) · [M05 replay](Outage.mp4)

Sharing helped 10 of 16 independent starting configurations under burst loss. The primary change in radius mean absolute error was **−0.0337 mas** (95% paired interval −0.1091 to +0.0396). Preserve the local Fisher reference. The pilot did not establish a scientific benefit for sharing or mixed-outage RL.

| Controller | Clean MAE, mas | Burst MAE, mas |
|---|---:|---:|
| Local Fisher with isolation coast | 6.093 | 5.947 |
| Availability weighted | 6.027 | 5.971 |
| Availability plus one-hop records | 5.975 | 5.937 |
| Imitation | 5.937 | 5.914 |
| Clean fine-tuning | 5.998 | 5.893 |
| Mixed-outage fine-tuning | 6.017 | 5.899 |

## Paired experiment

We ran 1,152 flights and 9,216 post-survey fits. The independent units are 16 releases, 88000–88015. Each includes four skies, clean and burst cases, three analytical policies and three learned policies with two training seeds each. Each sky combines one of two radii (0.573 and 0.707 arcsec) and orientations (0° and 90°). The width factor is 1.15 and the source has 0.15 Jy total flux. Average eight common noise draws, the four skies and applicable training seeds within release. Keep all flags. The percentile interval uses 20,000 whole-release resamples and conditions on these trained models. Only the burst sharing comparison was primary.

All policies use the same 48-minute survey and coast at a scheduled burn when no neighbor is heard. A missing link also hides that neighbor from avoidance. The minimum across 5 s replays was 206.60 m, no emergency overrides occurred and all 1,008 post-survey pairs remained available to the archive on every flight. Both primary arms averaged 8.6202 g of fleet propellant and 3.45 isolated scheduled decisions. Coasting changes the fuel used across other comparisons. Safety in dense encounters and recovery during uncontrolled drift remain open.

## Availability and complementary measurements

Directed links evolve every 90 s. In the stress case a working link fails with probability 0.08 and a failed link recovers with probability 0.24. One receiver (start modulo eight, zero-based) also loses all inbound packets from mission minute 72 to 84. The chain keeps evolving behind the forced interruption. These are synthetic parameters inspired by the [Gilbert–Elliott model](https://www.its.ntia.gov/publications/details?pub=3298). The model assumes the receiver knows the IDs of the three nearest eligible partners for heartbeat accounting. It sees no missing state vector.

Each telescope tracks consecutive scheduled opportunities by partner ID. Independent Beta(1,1) transition priors produce forecasts for the next three exposures, conditional on the currently heard partners. We scale expected pair Fisher contributions by those probabilities before marginalizing over width and flux. This is an expected matrix approximation. It omits recovered partners that are currently absent. The unweighted Fisher reference assumes current links persist. The local bird terms and 10-direction burn menu remain unchanged.

In collective mode a received packet also carries the preceding block's observed pair records, including midpoint baseline and integrated voltage. Only the lower ID endpoint sends a given pair. The receiver excludes observations involving itself. No record is forwarded or retransmitted. Thus the same exposure contributes once at most to a receiver. When the lower endpoint missed a pair it cannot contribute that record. Each agent computes the extra curvature at its own survey template. The next maneuver is valued conditional on both local and received history. Reports change design precision only. The controller never receives the final array fit. Burst flights averaged 472 accepted records summed across receivers, compared with 861 clean. Packet size, latency, retransmission and contention remain unmodeled.

## Learning

A shared edge network sees local geometry and dynamics features, incremental precision and mean delivery probability. Imitation uses 9,026 executed expert labels. Agreement on 3,013 held decisions was 93.3% and 93.1% for seeds 11 and 22. Both RL branches start from the same weights for each seed and run 16 updates, with three replicas of six releases per update. Clean fine-tuning uses working links. Mixed training exposes three of the six releases to failures on each update. Both use local log precision increments plus predicted flock utility. The imitation data already contains outages in both branches.

Training varies radius, width (0.85 or 1.35) and orientation across flights. Morphology stays fixed during each flight. The test uses unseen parameter combinations within the same family. Mixed minus clean fine-tuning under burst loss was +0.0065 mas [−0.0228, +0.0418]. Two seeds do not establish generalization across training runs.

## Pointing and independent orbit check

Post-survey attitude starts at zero error. For principal-axis small rotations the PD model uses angular acceleration equal to applied torque divided by inertia minus 2ζω times angular rate minus ω² times angle. Inertias are 24, 30 and 20 kg m². Damping ratio is 0.8 and natural frequency 0.027 rad/s. A 0.25, −0.12, 0.18 mm lever arm produces torque from the actual command. Each axis also receives an independent 0.8 µN m RMS disturbance held for 90 s. Matrix exponentials integrate this linear system. This approximation omits actuator saturation, wheel momentum, nonlinear axis coupling and feedback into thrust direction.

For a hypothetical 2 m aperture we take the Gaussian power FWHM as 1.15 wavelengths divided by diameter in radians. Six midpoint samples average the product of both stations' voltage responses, exp(−2 ln(2) times squared pointing offset in beam widths). The direction-independent response multiplies the simulated signal and weights completed local information. The fit assumes ideal beams. The first survey and the steering forecast still assume perfect pointing. Mean per-flight RMS was 11.63 arcsec and mean pair voltage response was 0.9851. No no-jitter control was run. [NRAO pointing context](https://science.nrao.edu/facilities/vla/docs/manuals/obsguide/modes/calibration) motivates the effect. The component settings are engineering assumptions.

An independent force implementation and adaptive SciPy DOP853 replayed the closest-pass flight per radius, link case and policy checkpoint, 36 total. The same initial state, constants, inertial commands, J2 and mass flow were used. Integration restarts at every 90 s boundary. At saved epochs the largest position discrepancy was 0.3294 mm and largest relative baseline discrepancy was 0.118 µm. Common orbital error cancels in differences. This checks numerics only. It cannot establish submicrometer physical accuracy, validate against STK or quantify omitted perturbations.

## Follow-up on fresh starts

[Protocol](../../journey/2026-12-20/network/pooling.md) · [Paired measurements](pooling.csv)

A separate 128-flight diagnostic used 32 fresh starts at 0.707 arcsec and 90°. Compare three forecasts on identical per-ID trajectories for currently heard links. The metric scores future channel state, excluding changes of geometry or scheduling. Lower Brier scores are better.

| Method | Clean | Burst |
|---|---:|---:|
| Current link persists | 0 | 0.1291 |
| Per-sender history | 0.0297 | 0.1379 |
| Pool histories within the receiver | 0.0222 | 0.1301 |

Pooling minus persistence was +0.00105 [−0.00148, +0.00343] on burst starts. The gain over per-sender estimation did not establish a gain over persistence. Changing steering to pooled forecasts changed burst MAE by +0.0176 mas [−0.0733, +0.1150]. On clean starts it changed MAE by −0.0651 mas [−0.1206, −0.0102]. That secondary single-sky result deserves replication.

## Reproduction

~~~sh
python network_train.py
python network_study.py
python orbit_check.py
python network_report.py
python link_followup.py
python network_movie.py
python -m unittest discover -v
~~~

[Training trace](training.csv) · [Weights](actors.npz) · [Per flight](trials.csv) · [Fits in trial order](fits.npz) · [Means](summary.csv) · [Contrasts](contrasts.csv) · [Orbit residuals](orbit.csv)

The 1600 × 900 movie and regenerable states are in runs/network. Meshes are enlarged 16×. Gold identifies M05. Lines represent currently received packets. Pointing traces show measured simulation errors over completed intervals. Mesh orientation is illustrative.
