# When does a longer baseline help?

21 December 2026 · Eight collectors · 1.3 mm · 0.15 Jy

The controller can change the projected aperture from a common release. When allowed to choose between two bands on training images, it picked short for both targets. We have yet to demonstrate spontaneous specialization.

![Transition histories and matched errors](Transitions.png)

Left shows the mean across 12 releases of the instantaneous median over all 28 baselines. Right shows 24 new releases per source. Points above equality favor short baselines. The time series includes maneuvers. The table and contrasts below use quiet measurements only.

## Matched experiment

After a common 2,880 s survey, fly two 2,160 s legs. Each leg observes a point-lensed Gaussian. Target 0 has Einstein radius 0.707 arcsec and source width multiplier 1.55. Target 1 uses 0.420 arcsec and 0.65. Both share one line of sight. A switch at MET 5,040 s changes brightness morphology and requested band, with no slew. The orbital and attitude state continues. Each image starts with an empty measurement set. The study checks bitwise equality of the flight prefix between switch and stay trials. A switch changes the sky, so comparing errors across those rows alone cannot identify a steering benefit.

The band cue is a design prior. No formation coordinates are supplied. A vehicle predicts its own finite burn against up to three coasting neighbors. It scores projected length with Gaussian windows centered at 140 and 720 m with widths 210 and 340 m. Each weighted baseline contributes to six angular sectors in proportion to cos⁶ of angular offset. Opposite baselines carry conjugate information. Summing log(1 + occupancy) rewards angular diversity within the band. This score has no accumulated Fourier history and is a proxy for information. Action scores are standardized within vehicle with a 1e-10 scale floor. The teacher weights radial, diversity and flock terms by 1, 2 and 0.15.

A shared three-weight policy clones the teacher for 80 Adam steps. Twelve REINFORCE updates use three stochastic flights per training condition with a leave-one-out baseline. First-leg actions receive both negative image errors. Second-leg actions receive only the second. Truth enters offline scoring. One optimizer seed limits generalization. Training uses 94000–94011. Evaluation crosses five policies, four orders and 95000–95011 for 240 flights. The actual noisy 0.10 arcsec Gaussian-restored unit-L2 image distance is minimized. The inverse model uses nonnegative Gaussian components with ridge regularization. Absolute photometry is lost in normalization.

| Policy | Second-leg error (unitless) | Fleet fuel (g) | Min post-survey separation (m) |
|---|---:|---:|---:|
| Radial + flock | 0.96328 | 8.636 | 161.3 |
| Diversity teacher | 0.96762 | 8.643 | 162.0 |
| Imitation | 0.96798 | 8.644 | 156.8 |
| Image reward | 0.96774 | 8.643 | 162.0 |
| Joint search | 0.94091 | 8.641 | 164.6 |

[Paired contrasts](paired.csv) use percentile 95% intervals with 10,000 resamples of releases. Average over orders within each release first. No multiplicity correction. RL minus imitation was −0.00025 [−0.00123, 0.00061]. Diversity minus radial was +0.00434 [−0.00108, 0.00996]. Neither gain is established.

The centralized planner samples 32 joint burn sequences per round for three rounds, retaining six elites with 20% uniform exploration. It looks up to 1,440 s ahead and executes the first block. It uses the current cue throughout the forecast, all pairs and raw coverage scores. It rejects predicted block-end gaps under 100 m, with flock fallback and a separate execution guard. Predictions neglect tides, future link changes and overrides. Flight uses J2, finite thrust, coupled rigid dynamics, burst outages and independent proximity sensing. The central advantage of 0.02682 [0.00605, 0.04793] includes different objectives, state access and search. It is neither a global optimum nor a pure estimate of decentralization cost.

## What changed when the target switched?

For RL, staying long versus staying short changed the second-leg median by +86.06 m [58.44, 112.03]. Switching short to long versus staying short gave +11.66 m [0.82, 22.59]. The reverse gave −11.46 m [−19.93, −3.92]. The early commands still mattered after the cue changed.

## Counterfactual control

Freeze the learned steering law. Enumerate both sustained band choices for each target on the training releases and minimize mean second-leg error. Both select short. Replay both choices on 96000–96023 under the same phase and thermal draws within each release. These are 48 physical trajectories scored on both skies. The short policy wins 19/24 for target 0 and 24/24 for target 1. Mean errors are 0.824 vs 0.900 and 0.880 vs 1.078. The sign survives restoring sigma 0, 0.05, 0.10 and 0.20 arcsec. This sensitivity check keeps the dictionary and regularization fixed.

Before thermal noise, mean RMS correlated flux favors short by 4.75 mJy and 2.97 mJy respectively. Sampling density, visibility amplitude and the inverse model can all affect image quality. Next compare a mixed aperture against both extremes at matched signal level, then vary the source family and dictionary scale on fresh releases.

[Flight 96013](Reversal.mp4) shows the worst small-source reversal, deliberately selected after scoring. The camera follows long-band flight. Maps accumulate only after MET 5,040 s. Both final reconstructions were checked against the saved errors to 1e-9. The dirty map is a backprojection. Meshes are enlarged 13×.

## Reproduce

Run in order from the checkout, with the existing raster library built for the movie.

    python aperture_study.py
    python aperture_choice.py
    python aperture_audit.py
    python aperture_signal.py
    python aperture_plot.py
    python aperture_movie.py
    python stk_compare.py
    python -m unittest discover

## External propagation still pending

The two CSV coast histories are simulator outputs. For an independent STK run, set Earth J2000, epoch 21 Dec 2026 00:00:00 UTC, elapsed time 0–7200 s at 90 s cadence. Initialize from the first row only. Use SI, Earth GM 398600441800000 m³/s². Start with TwoBody. For the second case use numerical integration with only central gravity and J2 = 0.00108262668, equatorial radius 6378137 m and a matched fixed polar axis. Document any frame or gravity differences. Do not use averaged secular elements. Disable third bodies, drag, radiation and thrust.

Export Cartesian states matching the header of two_body.csv. Run `python stk_compare.py --external exported.csv --gravity two_body` or use `--gravity j2`. Archive the original report, scenario, build and settings before claiming agreement. Gates are 1 µs epoch, 1 cm position, 10 µm/s velocity. With 90 s RK4 the independent circular solution and DOP853 J2 check gave 0.3294 mm peak position differences. DOP853 uses rtol 2e-13, atol 1e-12. These checks exclude powered flight.

[Engineering journal](../../journey/2026-12-21/aperture/README.md)
