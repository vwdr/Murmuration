# 20 December 2026 · Session 5 · STARI and the orbital replay

[Experiment plan](plan.md) · [References, equations and data](../../../evidence/stari/README.md) · [Open work](../../../CHECKLIST.md)

## 15:44 Eastern · What went wrong with the visuals

I had removed color from the spacecraft and Earth when the distracting part was the written commentary. Restored reflective gold, blue arrays, the star field and a signed color scale. The tracker now keeps its physical delay graph. The full-resolution film retains six viewpoints and includes a second exterior pass. During [087](087-preview.cast) a missing font glyph rendered a box between IDs. [The failed frame sheet](087-glyph.png) preserves it. Replaced the arrow with a slash and checked the rendered video. Removed star points from the Fourier chart area to avoid mistaking them for observations. Earth, illumination and camera motion are illustrative. Spacecraft pointing is prescribed. The camera pass is not an attitude maneuver.

## 15:45 · Replication and extension

The direct arXiv PDF fetch failed. The mission description was accessible in a mirrored copy and the trajectory paper was accessible at Stanford. [089](089-geometry.cast) reproduces the two-body range extrema for all five published configurations. Nonlinear J2 propagation changes the projected path. The numerical check compares RK4 at 720 intervals per period with a separate Cartesian force implementation and adaptive DOP853. Across five S1 periods the maximum projection discrepancy stayed under 0.5 micrometers. Shared constants and initial states mean both implementations can still share model error.

Our extension uses a standard differential correction. Perturb each of three inertial velocity components by 10 micrometers per second. Stack the first orbit's projected path sensitivities and solve one unregularized least-squares problem for a deputy impulse. Propagate the corrected vehicle for five periods. No observations from periods 2–5 enter the fit. Later periods share the same trajectory and are not independent trials. The largest formation required an ideal 0.12362 mm/s correction. Its later RMS fell 22.6%, but the peak single-arm offset still reached 41.2 cm. No claim of research priority or reproduction of the paper's station-keeping algorithm.

## 15:45–15:46 · Falsification attempt

[090](090-dispersion.cast) holds the correction fixed. Seed 63000 produces 128 standard normal triples reused across the following per-axis standard deviations. These are illustrative errors in achieved initial velocity, separate from onboard measurement errors.

| σ in mm/s | Lower RMS with trim | Median untrimmed RMS in m | Median trimmed RMS in m |
|---:|---:|---:|---:|
| .001 | 125/128 | .261 | .202 |
| .010 | 81/128 | .317 | .251 |
| .030 | 67/128 | .629 | .530 |
| .100 | 63/128 | 1.729 | 1.680 |

At 0.1 mm/s the median improved while a majority of individual cases did worse. Trial 126 increased RMS by 0.223 m. Preserve it as a development failure. The next estimator should be evaluated on fresh errors, with no access to true future states.

![Failure and nominal comparison](../../../evidence/stari/Alignment.png)

## 15:46–15:47 · Delivery checks

091 decoded the movie for the small preview. 092 produced the matched comparison. 093 and 097 passed 32 tests. 094 checked 1,560 frames at 30 fps, 1600 × 900. The combined ephemeris archive failed a remote blob hash check, so it was excluded from the commit and split by run. [095](095-check.cast) confirms all four extracted files match the originals byte for byte. 096 checked automatic view selection across all film times after sharing camera cuts with the desktop player. Live native window verification remains open. No STK execution or flight validation.
