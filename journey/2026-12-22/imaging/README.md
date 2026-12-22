# 2026-12-22 · Freeze guidance and audit the image

All times Eastern. [Methods, assumptions and comparisons](../../../evidence/imaging/README.md).

| Failure or observation | Change and reason | Verification and decision |
|---|---|---|
| The previous pair-aware bids did not consistently improve images. | Freeze the trajectories and vary the measurement pipeline in isolation. Record a digest of state, executed thrust and pointing gains. | [269](269-pilot.cast), [270](270-held.cast), [276](276-contrasts.cast). Legacy scores replicated. No controller changes. |
| Uniform radii looked much better but doubled mean RMS signal. | Restrict radii to the original annulus and match correlated RMS independently. This tests redistribution without gaining a new minimum baseline or extra total signal. | [272](272-coverage.cast). Error remained 0.1552 lower. Keep this as a synthetic diagnostic only. |
| Normalization hid a 1.55 Jy pilot absolute flux error on 0.15 Jy skies. | Track unnormalized flux and predict a common grid of visibilities. Try ridge fractions 0.01, 0.1, 1 and 10 plus three linear penalties. Select on pilot morphology only. | [271](271-penalties.cast), [273](273-inverse.cast). Changing the ridge fraction to 1 improved noisy held images, yet worsened clean ones. Preserve both settings. |
| The simulator averages moving baselines and applies pointing gains while the inverse model fits midpoints. | Integrate the Gaussian forward matrix at the same three times and apply the recorded gains. | [273](273-inverse.cast). Negligible morphology change in this regime. Keep the simpler midpoint for comparison. |
| Even clean visibility data failed to reproduce the ring. | Project truth directly into the restored Gaussian basis, then recover a synthetic sky exactly in that basis from noiseless samples. | [274](274-floor.cast). Mean error 0.474 persists in the matched inverse problem. A finer grid alone is unlikely to resolve the failure. |
| 06:55 · The plotting script asked for paired.csv.csv and aborted. | Pass the filename stem to the reader. No measurements changed. | [280](280-figure.cast) → [281](281-figure.cast). [Terminal frame](Figure-error.png) and [replay](Figure-error.mp4) render the recorded transcripts with four-second holds. |

[275](275-film.cast) selected release 113012 on the smaller sky for its largest three-draw short-program flux error. In the [recording](../../../evidence/imaging/Imaging.mp4) draw zero recovered 2.672 Jy under the original fit and 0.283 Jy under stronger regularization. The [final frame](../../../evidence/imaging/Imaging.png) displays normalized morphology. Panel numbers are dimensionless ridge fractions. Both noisy panels receive exactly the same visibilities. Meshes enlarged 13×. The renderer checked framing and all final maps. [277](277-decode.cast) decoded the full-resolution movie.

[279](279-suite.cast) passed 109 tests. [283](283-lint.cast) checked all new imaging scripts and the modified replay helper. Next test an independently noisy total-flux measurement and a data-driven penalty on new sources. Do not feed exact brightness into the solver.
