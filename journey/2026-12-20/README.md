# 20 December 2026 · Can imitation help us measure a lens?

**Experiment 02** · Eastern time · [Protocol recorded before comparison](protocol.md) · [Replay](encounter.mp4) · [Data](../../evidence/round2)

## 14:56 · What was missing

The original pilot compared a survey policy trained with demonstrations to a cold policy trained for formation control. That changed both the initial weights and the reward. The original six-method table was descriptive. It could not tell us whether imitation helped with surveying.

I added a randomly initialized survey actor. It gets the same 30 updates, 12 starts per update, four stochastic replicas per start and 80 control intervals as the warm survey actor. Each gets 115,200 simulated agent-group steps per training seed. The warm actor also gets a behavioral cloning stage. This comparison controls RL experience, not the cost of demonstrations. Both actors see only three nearest neighbors inside 1.45 km. No scientific measurements enter their deployed policy.

I also implemented a centralized rotating reference. Each vehicle tracks its initial offset rotated around the viewing axis at 0.00018 radians/s. The controller uses differential gravity compensation, centripetal acceleration and critically damped feedback. A perfect tracking vehicle would sweep about 74° in two hours. Actual motion is thrust limited. The reference knows the fleet centroid and viewing axis. The learned controllers have less information.

**Evidence** · 020 records the three new training runs. 021 records all flights. Each terminal file has an Eastern timestamp and a Unix timestamp. The old files 001–019 belong to the previous session on this same date.

## 14:57 · Compare motion before looking at the images

| Method | Flights | Closest approach | Below 100 m | Mean fleet fuel | Map cosine |
| --- | ---: | ---: | ---: | ---: | ---: |
| Drift | 32 | 43.13 m | 1 | 0.00 g | 0.2951 |
| Rotate | 32 | 190.98 m | 0 | 20.62 g | 0.3609 |
| Cold survey | 96 | 55.98 m | 3 | 3.42 g | 0.2602 |
| Warm survey | 96 | 119.64 m | 0 | 13.22 g | 0.3616 |

All 256 flights were reintegrated at five-second intervals under their original force commands with linear closest-point checks between snapshots. No collision avoidance guarantee follows. The threshold is an experimental design choice. The second pass refines motion, without increasing the controller's decision frequency.

The warm improvement in cosine was +0.0723, +0.1491 and +0.0827 for seeds 11, 22 and 33. It won 28, 32 and 28 starts. The comparison with rotation is more demanding. The warm policy saved 35.9% of the propellant but its mean cosine advantage was only 0.00064. The paired interval spans zero. Rotation preserved the larger minimum gap.

## 14:58 · Failure recording

![Closest encounter, five-second sampling](encounter.png)

Start 40020, policy seed 33. The initialization used eight vehicles. Vehicles 6 and 7 in the cold run reached 55.98 m at approximately 88 minutes 25 seconds. The matched warm run stayed above 188 m. The vehicle labels here are one-based. The video is a rendering of the deterministic rerun. Each moving frame advances 30 seconds. The PNG uses the closest five-second sample. No desktop screen capture was needed.

**Recorder mistake.** I piped the FFmpeg version check to head. The viewer closed stdout after three lines, causing BrokenPipeError and truncating recording 023. I reproduced it with the old recorder under a second recorder in 024 (exit 120). I changed the recorder to continue writing to disk when the viewer disconnects. The identical pipe completed in 025, including the inner exit status. Records 026–027 show the video run and decoded frame count. The H.264 file contains 301 frames at 12 fps.

## 14:59–15:01 · Does the image score mean better astronomy?

Each of 256 flights supplied 28 simultaneous baselines over 80 exposures. I injected three angular Einstein radii (0.523, approximately 0.638 and 0.757 arcseconds). One case uses thermal noise alone. The other adds an independent 100 µm RMS residual path at each spacecraft each integration. A baseline sees the difference of two station errors. Shared stations create correlations between baselines. The station phases cancel around a closed triangle, which is one of the regression tests.

The synthetic data use Simpson averaging across a linearly moving baseline. The fitted model uses the midpoint. This is an approximation to finite integration, not a clock or full bandwidth model. For each candidate radius I profile out a nonnegative flux amplitude by least squares on the complex visibilities. The best discrete point is refined by a local parabola. The ordinary map comparison still uses the previous snapshot model.

| Method | Mean absolute radius error, ideal phase | 100 µm residual | True source 10% wider, ideal phase |
| --- | ---: | ---: | ---: |
| Drift | 0.489 mas | 0.716 mas | 0.772 mas |
| Rotate | 0.524 mas | 0.760 mas | 0.942 mas |
| Cold survey | 0.529 mas | 0.740 mas | 0.794 mas |
| Warm survey | 0.456 mas | 0.648 mas | 1.235 mas |

A mas is one milliarcsecond. These small errors assume a bright source and nearly known sky model. Radius and noise cases reuse trajectories. They are repeated measurements, not additional independent flights.

**Numerical check.** The first search stepped by 10 mas and reported sub-mas errors after refinement. I repeated it with 1 mas spacing. The median absolute change was 0.037 mas and the largest was 0.342 mas. Use the finer results above. No boundary or curvature flag fired. The nominal warm-minus-cold difference was −0.073 mas with a 95% paired bootstrap interval of [−0.172, +0.030]. The source-width mismatch reversed it to +0.441 mas [+0.303, +0.582]. The bootstrap averages policies and targets within each start, then resamples 32 starts 10,000 times. It conditions on these trained networks and does not measure uncertainty across future training seeds.

**Evidence** · 022 is the first radius fit. 028 and 034 are the test suites. 029–031 show the initial grid and width diagnostic. 033 supersedes 031 with the finer grid for both source widths.

## 15:01–15:04 · Repair the width assumption

The source-width stress test was exploratory. To check whether the bias could be reduced without changing spacecraft control, I added source width as an unknown alongside radius and flux. This comparison uses matched 10 mas radius grids throughout and a separate off-grid width of 1.075, so it should not be combined with the earlier 1 mas table as though the estimators were identical.

**Failed method** · Record 032. I approximated the two-dimensional likelihood peak by its local curvature matrix. The code flagged 199 of 4,608 estimates for edge, curvature or displacement checks. Only 19 had a peak at the outer width boundary. Widening that boundary alone would not address all flags. The original values, including the grid fallbacks, are preserved in joint-first.csv.

**Revised method** · Record 035. I searched width scales 0.70–1.35 in increments of 0.05. At each width I fitted radius separately, profiled over these radius maxima and interpolated the radius along the resulting curve. This and the wider search were simultaneous changes. Their contributions are not isolated. Flags fell to zero, which does not in itself establish unbiased inference. Record 036 includes a regression test with a coupled quadratic and a flat surface. All 15 tests passed.

**Audit error** · Record 037. I had archived the first output in evidence but had not placed it under its new name in runs. The comparison stopped. I restored that same CSV as joint-first.csv without recomputing the failed fit. Record 038 checks all 4,608 keys, the shared fixed-width estimates and both flag totals. Future runs use separate output names.

![Source-width stress test](../../evidence/round2/width.png)

| True source width | Fixed-width fit | Estimated width |
| --- | ---: | ---: |
| Nominal | 0.554 mas | 0.616 mas |
| 7.5% wider | 0.977 mas | 0.643 mas |
| 10% wider | 1.260 mas | 0.653 mas |

Warm survey, averaged over both path conditions, three policy seeds, 32 starts and three radii. The additional freedom costs precision under a correct prior but reduces sensitivity to the wrong width. This result is exploratory, because the estimator was designed after seeing the mismatch. We need unseen morphologies before treating this as robust.

## Notebook entry · A flock can stabilize too well

Draw three spacecraft in the sky plane. Draw arrows between each pair and translate those arrows to a common origin. Divide each vector by the observing wavelength. These points are the Fourier measurements. Now translate the whole fleet by the same amount. Every difference stays fixed. Rotating the formation, however, rotates every sampled vector. That is why a high collective speed or alignment score can be irrelevant to the observation.

**Check by hand.** For a projected baseline of 650 m at 1.3 mm, 650 / 0.0013 = 500,000 wavelengths. Doubling the baseline doubles that spatial frequency. Ask what happens to the low-frequency information if every pair spreads apart. Compare the rotating reference and warm survey in flight.csv. More cells did not produce a clear map-score advantage.

**Next decision.** Retain warm survey as a candidate and rotation as an explicit baseline. The closest warm clearance margin was only 19.64 m. Next test stale or noisy neighbor information with the policies frozen. Evaluate 3D clearance and recovered lens parameters separately. Keep the 40000-series cases for regression, then reserve new starts for evaluation. Do not use an image score alone to declare a controller successful.
