# 20 December 2026 · Can the array coast safely?

[Original plan](plan.md) · [Changes after failures](extension.md) · [Reproduction and data](../../../evidence/guidance/README.md) · [27-second failure replay](../../../evidence/guidance/Coast.mp4)

![M04 and M05 after shutdown](../../../evidence/guidance/encounter.png)

## 15:26–15:29 Eastern · The policy can hide a closing trajectory

The original expert uses a separation potential and velocity matching. I froze both the imitation-initialized RL actors and their scratch controls to isolate what a supervisor adds. The learned action uses up to three neighbors. The supervisor sees all eight true states. Improvement with this extra information cannot be attributed to decentralized learning.

[Morgan, Chung and Hadaegh (2014)](https://doi.org/10.2514/1.G000218) use receding-horizon spacecraft planning with sequential convex programming. I borrowed replanning and linearized pair constraints. Here only the next burn is adjustable. There is one linearization about the proposed trajectory, no distributed negotiation and no fuel-optimal trajectory solve. [STK passive safety](https://help.agi.com/stk/content/gator/rpo_passivesafety.htm) suggested removing subsequent maneuvers after each burn. [STK radial approach](https://help.agi.com/stk/content/gator/rpo_rbarapproach.htm) motivates tracking relative motion in the orbital frame. Physical docking would end at contact, which would violate the array's keep-out rule.

In guidance.py the rotating frame follows the centroid. Relative velocity subtracts frame rotation. The Hill–Clohessy–Wiltshire predictor uses a constant circular rate at 42,164 km and a 90 s local acceleration followed by free drift. See [NASA navigation guidance, §6.5.1](https://soma.larc.nasa.gov/lws/pdf_files/14%20NASA_TP-2018-219822%2C%20Navigation%20Filter%20Best%20Practices.pdf) for the limits of local linearization. Each pair must project at least 125 m onto its predicted separation direction at 90 s nodes, allowing a shared nonnegative shortfall. SLSQP minimizes half the squared change in normalized commands plus five times that shortfall in meters under 12 mN per craft. This weight and the extra 25 m are experimental choices.

Flight uses inertially held forces, changing mass and nonlinear Earth gravity with J2. The fault audit independently propagates coasts with RK4 and checks closest points on relative chords. Normal screening uses 5 s steps, the first fault studies use 15 s. No branch starts before the first completed command. A breach means center separation under the chosen 100 m threshold. It does not imply impact.

* 066–067. On scratch33 / 40020 the change raised clearance from 55.99 to 130.96 m. Fuel rose from 1.81 to 2.15 g and dirty-map cosine fell from 0.392 to 0.345. On 60000–60015 scratch nominal breaches fell from 3 to 0 in 48 flights. Warm policies had zero nominal breaches but nine fleet coast breaches and one solo breach. The short predictor cleared all three checks in this cohort.
* [069 failed](069-refine.cast). I unpacked two indices from a three-axis solo loss result. Retaining the batch dimension explicitly fixed the diagnostic. [071 replay](071-recheck.cast) gave 100.721916 m with 1 s steps from launch for M03 failing after command 60. Job scheduling also emitted a nice permission warning during background work. The jobs completed without a priority change.
* 072. M04 and M05 were still closing at the 30-minute cutoff on survey22 / 60015, command 67. Extending the same shutdown produced 93.83 m at 46 min 55 s. Across the original warm cohort all 48 short-planner flights had some fleet shutdown below 100 m within an hour. The longer predictor yielded 125.01 m in the illustrated case.

## 15:30 · New starts 61000–61015

[073 results](073-fresh.cast). Each row combines three training seeds and the same 16 starts. Counts are flights with at least one breach. The normal trajectories all cleared 100 m. Fleet loss runs through the full horizon. Solo loss compares one drifting vehicle with seven peers following recorded plans until the horizon or mission end. The observations share starts and policies, so the fractions do not estimate mission failure probabilities.

| Predictor | Fleet 30 min | Solo 30 min | Fleet 60 min | Solo 60 min | Mean fuel g | Mean map cosine |
|---|---:|---:|---:|---:|---:|---:|
| None | 7 | 3 | 45 | 39 | 13.92 | .35087 |
| 30 min | 0 | 0 | 45 | 39 | 13.90 | .35090 |
| 60 min | 0 | 0 | 0 | 22 | 13.57 | .35023 |

Three long-planner runs already needed slack at the first burn, up to 27.23 m. The optimizer returned a relaxed solution. Its slack alone cannot establish physical infeasibility. Mean saturation was 2.725% of commands. The longer horizon left a serious asymmetric failure mode.

## 15:31–15:36 · Emergency response on 62000–62015

[077 sweep](077-matched-response.cast) and [080 comparison](080-summary.cast). Every flight with the long predictor branches at each of 80 boundaries for each possible failed craft. The others follow their logged plan until the indicated delay or planned mission end and then coast. All 28 pairs count over the full hour, including time beyond mission end. This changes the endpoint rule from the prior experiment. The 30 s screen uses cubic Hermite positions for powered peers. The optimized implementation matched every shared row of the slower run.

| Peer shutdown delay | Affected flights out of 48 | Smallest separation |
|---|---:|---:|
| Immediate | 0 | 124.632 m |
| 90 s | 0 | 112.199 m |
| 180 s | 0 | 100.246 m |
| 360 s | 5 | 80.337 m |
| No response | 25 | 48.857 m |

[081 direct integration](081-direct.cast) replayed the worst cases with 1 s steps from launch. M07 lost thrust at 90 s on long-survey11 / 62002. Delaying shutdown by 180 s gave 100.246094 m. Waiting 360 s gave 80.337384 m, yet continuing the plan gave 109.392149 m on that same branch. Timing can change which trajectories intersect. A single universal response deadline cannot be inferred. Navigation error could easily consume the smallest margin. Shutdown also sacrifices future observations, which this audit does not score.

## Interferometry and the display

[Shlentsova et al. (2024), pp. 5–6](https://www.aanda.org/articles/aa/pdf/2024/06/aa47214-23.pdf) relate integration length to moving projected baselines and field extent. [NRAO](https://science.nrao.edu/facilities/vla/docs/manuals/oss2020B/performance/fov/) distinguishes time and bandwidth averaging. In [068](068-smearing.cast) I used five Gauss–Legendre nodes in each dimension to average the complex visibility of a flat-spectrum lensed source across 2 GHz at 1.3 mm. The diagnostic integrates frequency analytically with a sinc factor at eight position angles per radius. The same 15 s thermal draws feed both cadences. Phase-center tracking is exact. This offline study is separate from the movie's midpoint samples.

On survey22 over 16 starts, shortening the integration from 90 to 15 s reduced the largest sampled amplitude loss from 24.98% to 7.30% at 4 arcsec and from 0.694% to 0.190% at the Einstein radius. Mean map cosine changed from .381754 to .381855. Keep guidance cadence independent of correlator cadence. Actual clock drift, pointing, full antenna response and finite delay tracking still need measurement models.

074–079. Removed the top banner, colored interface and wave graphics. The tracker plots signed differential arrival time. Atlas views use enlarged vehicles where labeled. The Earth and camera are illustrative. 083–086 verified 28 tests, offscreen desktop rendering, both full movies and matching checkpoints. Native macOS window registration remains unverified here. [STK format example](https://help.agi.com/odtk/content/stk/example_ephemeris2.htm) informed the 24 files exported in 082. STK was unavailable.

## Next experiments in order

1. Cross-check the command-67 free coast with independent propagation. Align axes, time, force constants and integration tolerances. Log position and range residuals at 90 s intervals. Extend to a full orbit and include pre-burn and mid-burn faults.
2. Inject ranging bias, latency, dropout, thrust error and attitude limits. Trigger shutdown from estimated state and missed heartbeats. Compare against the perfect-information case on matched starts. Record false aborts, time without observations and post-recovery propellant.
3. Compare a distributed multi-burn planner with the centralized filter. Give each agent identical message and thrust limits. Use successful interventions for imitation, then compare RL refinement with frozen imitation and scratch policies on withheld geometries. Track local utility, connectivity, command corrections and failed branches alongside visibility coverage and fitted radius error.
4. Add station clock drift and metrology residuals before optimizing observing schedules. Reuse the time-tagged flight export for a future Unity camera only after reproducing the Python baselines and signed delays.
