# Can local decisions improve a lens measurement?

[Flight film](LocalFlight.mp4) · [Plan and amendments](../../journey/2026-12-20/local/plan.md) · [Failure journal](../../journey/2026-12-20/local/README.md) · [Paired estimates](confirm_effects.csv)

## Result · 20 December 2026

With equal fuel, the eight telescopes reduced mean absolute Einstein radius error from 3.971 to 3.873 milliarcseconds over 128 fresh initial conditions. The result depends on the source family. At the largest simulated ring radius, the benefit reversed when the source was wider than the fit assumed.

![Paired change in measurement error](Radius.png)

Points show ensemble minus flocking alone. Bars are pointwise 95% percentile intervals from 10,000 paired resamples of entire starts (seed 79000). The primary replication endpoint averages the three matched-width targets equally within each start. Individual radii and changed widths are diagnostic comparisons. The 24 noise draws per target improve measurement precision within a start and do not increase the 128 independent starts. The intervals exclude uncertainty about the sky population and dynamics model.

| Source width | Flock MAE (mas) | Ensemble MAE (mas) | Change (mas) | 95% interval | Starts improved |
|---|---:|---:|---:|---:|---:|
| Matched | 3.971 | 3.873 | −0.098 | [−0.160, −0.034] | 81/128 |
| 35% wider | 6.322 | 6.273 | −0.050 | [−0.145, +0.044] | 66/128 |

Mean distinct Fourier cells rose from 291.1 to 322.7. The improvement in radius measurement is much smaller. Both fleets used 8.81035 g of propellant over two hours. Neither breached 100 m in the 5 s chord audit. The minimum was 159.27 m. The local override cost 91 out of 215,040 potential pair integrations for flocking and 78 for the ensemble. [Requiring identical availability](common.csv) gave −0.098 mas [−0.160, −0.034].

## Transfer from the bird project

[Sivaram and Venkatasubramanian](https://arxiv.org/abs/2207.13743) motivate the local utility approach. The implementation follows the original Reactive Flocking RL project's env/reward.py defaults and adapts the per-agent alternative moves in env/utility_probe.py. The original project remains unchanged. The survey checkpoints are frozen comparisons. The new decision rule is analytical and has no trained weights.

For each candidate maneuver, n counts self and up to three currently observed neighbors predicted inside 1,450 m. Local alignment l averages exp(−‖Δv‖² / (2 × 0.1²)) including self, with velocities in m/s. Comparing relative motion avoids the common orbital velocity dominating alignment. The bird term is 0.2n − 0.1n² + nl − log n. This adaptation makes no claim of an equilibrium or global optimum.

Each telescope sees its mass, relative measurements, a target prior and the schedule. It scores its own alternatives with peers assumed to coast. All choose simultaneously. There is no formation template or global Fourier map in the controller. Candidate headings include eight sky-plane directions and ±Z. Optional-thrust versions also allow coasting and an existing flock steering command. The equal-cost comparison mandates one direction at 75% thrust every fourth interval. It tests direction choice separately from spending more fuel.

The forecast uses relative inertial drift and one finite burn at constant mass, sampled at 540, 1080 and 1620 seconds, capped at mission end. The score combines 0.18 times bird utility, the inherited 520 m pair potential, a quadratic penalty inside 210 m, a line-of-sight drift penalty, 0.14 times the summed science score and an action cost. See [local_flock.py](../../local_flock.py) for exact weights. A separate local override checks linear closest approach over 900 s every 90 s and can spend the remaining budget moving away from the most threatened neighbor. It lacks a safety guarantee.

The original science score uses the squared radius derivative of a Gaussian-smoothed circular ring visibility. The circular Fourier relation follows [Johnson et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7080443/). Only the Fourier mathematics is shared. Our source is a synthetic point-lens image. The ensemble variant averages squared complex derivatives over radii 0.54–0.74 arcsec in 0.05 steps and width factors 1 and 1.3. We use symmetric 0.002 arcsec finite differences on padded Fourier grids. A single prior table is shared before flight. This sensitivity proxy ignores nuisance flux and correlations between pairs. Its coefficient is a project choice.

## Physics and observation limits

Truth uses inertial J2 gravity, RK4, held force, changing mass, a 12 mN limit and a 1.10129 g allowance per spacecraft. Each packet has independent Gaussian position and velocity errors of 1 cm and 0.1 mm/s per axis. The noise is hypothetical. This eight-craft experiment uses a simplified packet model rather than the separate two-craft navigation estimator. The correlator assumes known baselines with 50 µm residual station path RMS shared across pairs. Actuator errors, settling, occlusion, sensor drift and missed messages remain open.

For each of 60 scheduled science slots, omit baselines incident on any firing vehicle. Sample the static 0.15 Jy lensed source over 90 s using Simpson weights and linear baseline interpolation. Feed thermal noise and station phase errors into a flux-profiled fit on 0.45–0.82 arcsec templates at 0.01 arcsec spacing with local parabolic refinement. All repeated confirmation fits were interior. The source width stress changes both source axes and keeps the template fixed. The visible ring in the dirty image is not used as a direct radius measurement.

## Reproduction

Run from the repository root in order. The movie requires FFmpeg. Generated histories stay under runs/local. Archived CSVs here are the reference records.

```sh
python local_study.py
python local_prior.py
python local_repeat.py
python -c 'from local_study import run; run(["fixed_flock","fixed_ensemble"],range(70000,70064),"stress",100.)'
python local_stats.py
python local_confirm.py
python local_mask.py
python local_figures.py
python local_movie.py
python -m unittest discover -v
```

- [Initial cohort](paired.csv) covers 68000-series development follow-up on fresh starts 69000–69047. Wrong uses a 0.40 arcsec prior. Unaligned and unspaced retain the safety override.
- [Revised cohort](prior.csv), [noise repeats](repeat.csv), [navigation stress](stress.csv) and [exploratory effects](effects.csv) cover 70000–70063.
- [Replication flights](confirm.csv), [matched](confirm_matched.csv) and [wider source](confirm_wide.csv) cover 71000–71127. Flight files report the first single draw. The confirm_effects table uses separate repeats seeded by [start, 920]. Packet noise uses [start, 800]. Distinct cells count conjugates once. Gain is forecast utility relative to coasting before safety intervention. Proxy is the original analytic score for every policy.
- The film is illustrative start 70000 with the fixed ensemble rule. Gold lines show the three nearest neighbors of M01 from interpolated truth, separate from the noisy discrete decisions. The graph uses completed samples. The 0.638 arcsec dirty map is divided by input flux for display. Vehicles are enlarged 17 times in the formation camera. The three-dimensional trajectory is simulated, while Earth and spacecraft appearance are illustrative.
