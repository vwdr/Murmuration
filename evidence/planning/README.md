# Which maneuvers help the whole aperture?

21 December 2026 · [Protocol](../../journey/2026-12-21/planning/plan.md) · [Journal](../../journey/2026-12-21/planning/README.md) · [Flight replay](Aperture.mp4)

**Keep the one-burn reference.** The two-burn controller reduced its mean local model uncertainty from 14.55 to 14.35 mas. The clean radius error increased by 0.044 mas with a paired 95% interval of −0.239 to +0.303. Six of twelve starts improved. The extra lookahead did not meet the advancement criterion.

| Policy | Clean radius MAE (mas) | Burst MAE (mas) | Clean image error (unitless) | Burst image error (unitless) |
|---|---:|---:|---:|---:|
| One burn | 6.274 | 6.402 | 0.919 | 0.921 |
| Two burns | 6.317 | 6.369 | 0.918 | 0.919 |
| Central search | 6.657 | 6.704 | 0.947 | 0.942 |

288 flights, 2,304 fits and 288 images. The 12 independent starts share four skies, two communication conditions and three policies. We average eight noise draws per radius estimate and four skies per start. Imaging uses the first draw. Bootstrap 20,000 whole starts. Retain all flags (2 one-burn, 8 two-burn, 1 central). All policies spent 8.81035 g per clean flight. Burst coasting produced up to 0.1101 g difference between matched flights. Every post-survey flight retained 1,008 pair samples. Minimum post-survey separation was 213.78 m.

## Why a better score can give a worse measurement

One-burn enumerates ten headings. Two-burn enumerates 100 sequences, predicts six exposure midpoints over 720 s and replans after 360 s. Only the first maneuver is executed. Both use the same first-action bird terms, linear neighbor coast, self acceleration and frozen survey template. Longer predictions assume neighbors neither burn nor disconnect. The final block has one burn.

Central search initializes at the current local one-burn choices, then optimizes one spacecraft at a time over all ten options for up to four sweeps. It sees every noisy state and all 28 pairs. It uses the highest mean survey weight as its common sky template, counts each pair once and predicts joint motion. Coasting eligibility and the independent guard remain matched. The central score combines marginal precision gain with the sum of the same per-agent flock utilities. It is a local optimum candidate, with no global optimality certificate. A two-vehicle restricted test checks the objective against exhaustive enumeration.

Every accepted search passed a nondecrease check. The central benchmark still produced higher average clean error than one-burn guidance (+0.384 mas, interval −0.306 to +1.079). This comparison cannot establish a cost of decentralization. The optimizer can improve a short-term model and still lose long-term sensitivity. It also differs in sky aggregation and planning information.

## Imaging and deployment

We fit 289 nonnegative Gaussian components to complex visibilities, with 0.065 arcsec component sigma, 0.143 arcsec spacing and ridge penalty 1% of mean normal diagonal. No ring shape is imposed. All images and truth receive the same additional 0.10 arcsec Gaussian smoothing and fixed crop, then unit L2 normalization. Error is the L2 distance of these normalized maps. It measures shape, discarding absolute flux. The clean one-burn dirty map scored 1.205 versus 0.919 after reconstruction. [Replay frame](Aperture.png) shows the first start and 0.707 arcsec sky. Mesh orientations use quaternion interpolation. Only completed exposures enter each panel.

[Spacing diagnostic](Spacing.png) · [Physical deployment comparison](Deployment.png) · [Follow-up design](../../journey/2026-12-21/planning/compact.md)

After seeing weak images we replaced alternate pair vectors with 35% length samples at unchanged count. This diagnostic violates triangle closure and cannot be flown directly. Under the same first noise draw the original error was 0.919 versus 0.691 with those synthetic short samples. Removing thermal noise, phase errors and pointing loss gave 0.619 and 0.249 respectively.

The separate follow-up flew 64 complete trajectories from 16 fresh starts with both radii at zero rotation. The alternate deployment scaled initial planar offsets to 45% and added alternating ±140 m cross-track offsets. Velocities were unchanged. Both arms used one-burn guidance. The fraction of projected baselines below 250 m rose from 0.96% to 14.93%.

| Metric | Original | Compact | Paired change and 95% interval |
|---|---:|---:|---:|
| Image error | 0.928 | 0.629 | −0.299 [−0.360, −0.239] |
| Radius MAE (mas) | 6.265 | 5.351 | −0.914 [−1.648, −0.171] |
| Closest approach (m) | 212.67 | 169.89 | Minimum over all flights |
| Mean full-flight pair samples | 1,680 | 1,677.56 | −2.44 [−6.50, 0] |

All lost exposures occurred in the survey. Both used 8.81035 g per flight. Deployment was prescribed and its insertion cost excluded. This changes other properties besides projected spacing, including neighbor geometry. The result motivates testing whether autonomous guidance can reach useful mixtures of short and long baselines from identical releases.

## Dynamics and safety

The shared 48-minute survey retains the prior translational model. Thereafter a scalar-first body-to-inertial quaternion rotates held body thrust. Euler rotation includes gyroscopic coupling, offset thrust torque, disturbance and ideal PD control. RK4 steps are 9 s with normalization after each step. The integrator rejects quaternion norm drift above 1e−7. Reducing steps to 4.5 s for one replay changed position by at most 1.80e−7 m and attitude by 6.75e−9 rad. The midpoint voltage quadrature uses ten samples. This check measures numerical convergence only. The inertia is fixed. Wheels, saturation, propellant slosh and external perturbations beyond J2 remain absent.

A simulated independent relative-state sensor operates within 400 m with 5 cm and 0.5 mm/s Cartesian noise per axis. Clearance uses closest chord approaches. All 144 burst flights heard a partner at the first opportunity after forced outage. A separate 1,350 s no-link encounter reached 84.77 m in blind coast versus 125.11 m with the guard, at 1.615 g additional propellant. [Encounter plot](Encounter.png). This single case does not certify safety. Long reacquisition delays and persistent range loss require additional tests.

## Reproduce from repository root

~~~sh
python planning_study.py
python planning_images.py
python planning_report.py
python planning_checks.py
python spacing_check.py
python compact_study.py
python deployment_figure.py
python planning_movie.py
python -m unittest discover -v
~~~

[Flight metrics](trials.csv) · [Radius fits](fits.npz) · [Images](images.csv) · [Bootstrap contrasts](contrasts.csv) · [Fresh deployments](deployment.csv)
