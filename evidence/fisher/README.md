# Which measurements are worth making?

20 December 2026 · [Protocol](../../journey/2026-12-20/fisher/plan.md) · [Journal](../../journey/2026-12-20/fisher/README.md) · [Adverse replay](Fisher.mp4)

The Fisher controller improved 15 of 24 nominal starts. Mean absolute radius error fell 2.98% from 5.726 to 5.555 mas. The paired change was −0.171 mas with 95% interval [−0.442, +0.103]. **Retain the original adaptive controller as the reference.** A matched short-horizon derivative controller reached 5.571 mas. Fisher minus this control was −0.016 mas [−0.226, +0.194]. Much of the observed difference from the original could be due to the changed horizon or sky approximation.

![First maneuver ranking and postflight error](Results.png)

Left shows the first-burn local precision test, including ties. Right shows Fisher minus raw absolute radius error with paired 95% bootstrap intervals. Negative favors Fisher. Only nominal Fisher versus raw was primary.

| Guidance | Nominal | 25% packet loss | 10× nav noise | Both |
|---|---:|---:|---:|---:|
| Raw local update | 5.726 | 5.612 | 5.724 | 5.603 |
| Fourier memory | 5.707 | 5.569 | 5.697 | 5.617 |
| Fixed flux and width derivative | 5.571 | 5.502 | 5.559 | 5.526 |
| Joint Fisher | 5.555 | 5.436 | 5.535 | 5.466 |
| Imitation | 5.560 | 5.521 | 5.557 | 5.511 |
| Imitation + RL | 5.751 | 5.718 | 5.742 | 5.701 |

All entries are postflight radius MAE in milliarcseconds. The same 24 starts span four skies, four operating conditions and six policies, yielding 2,304 trajectories. Eight paired draws per flight yield 18,432 fits. All flags remain. Resample the 24 starts 20,000 times after averaging noise and sky within each start. Intervals condition on this single learner seed and synthetic sky set. Lower errors in some loss rows are not evidence that dropping packets helps.

## Scientific utility

The method follows the visibility Fisher information approach in [Trott, Fundamental limits of radio interferometers](https://pos.sissa.it/163/043/pdf). The controller, priors and stress levels are experimental choices in this repository.

Each agent chooses its highest-weight radius and source-width template from its own 48-minute survey. Flux is linearized at a nominal 0.15 Jy. For each available local pair, the complex visibility Jacobian J has three columns, radius in arcsec, flux in Jy and dimensionless width. Central differences use ±0.001 arcsec and ±0.01 width. Flux has an analytic derivative. The regularized precision matrix is

$$F = \mathrm{diag}(0.1^{-2},0.1^{-2},0.5^{-2})+\sum_k \mathrm{Re}(J_k^H J_k)/\sigma^2.$$

Here σ is thermal noise per real component. With nuisance indices n for flux and width, radius precision is

$$P(F)=F_{rr}-F_{rn}F_{nn}^{-1}F_{nr},\qquad s_r=1000/\sqrt{P(F)}\ \mathrm{mas}.$$

After each 90 s burn the three forecast exposure midpoints are 135, 225 and 315 s from ignition. The telescope predicts relative coast with finite self acceleration and calculates a joint matrix increment across neighbors and exposures. The gain is the increase in P scaled by (σ/0.15)²/3 to match the derivative utility units. The fixed-nuisance control uses the radius diagonal increment on the same forecast. Both keep the existing bird count, alignment, spacing, drift, hazard and thrust terms with their original longer forecast times. Each telescope selects independently from ten directions.

Only actual completed, received local pairs update F. The linearization and survey weights stay fixed. Predicted paths neglect neighbor thrust, tides and changes in connectivity. The simulator propagates mass and Earth J2 using RK4. Fisher curvature omits correlated phase errors, source orientation ambiguity and the possibility of another likelihood peak. Width represents one morphology degree of freedom. True flux and width were held constant across test skies. The local uncertainty is a model estimate, not a calibrated interval on the fleet fit.

## What the first-burn replay tests

After the primary protocol was frozen, we separately varied the first post-survey command of one vehicle while holding the other seven trajectories fixed. Each of 3,072 agent cases has ten alternatives. The flown choice reproduces the archived local uncertainty. The 96.5% nominal agreement compares the pure information ranking to the best realized local model uncertainty after three exposures. With 25% packet loss agreement fell to 49.3%. Navigation stress alone gave 96.0%, both gave 50.7%. Ties count as successes. The realized metric shares the same Fisher model and no fleet fit is used in ranking.

The advantage is small. Under nominal conditions the best predicted command reduced modeled SD by 0.0212 mas over the mean alternative. The command actually flown after flock terms gained 0.0131 mas. Across all decisions, the average absolute difference between predicted and updated local SD was 0.0081 mas nominal and 0.263 mas with loss. Mean final local SD under Fisher was 14.55 mas versus 14.39 raw. Success on the first move therefore says little about the entire mission.

## Learning and robustness

A shared edge network sees five local forecast features and the individual neighbor's precision gain. It must approximate joint contributions, which need not add. Training used 6,130 executed demonstrations from 64 releases at radii 0.547 and 0.731 with width 1.35. On 1,534 validation actions agreement fell from 92.7% to 64.9% after 16 local policy gradient updates. Reward is the log ratio of updated to previous precision plus the chosen predicted flock utility. The leave-one-replica-out baseline uses three samples per start. Nominal warm RL minus imitation was +0.191 mas [0.026, 0.358], exploratory with one seed.

The survey is shared. At minute 48 each incoming slot among the three nearest neighbors may be lost independently per tick. The same slot mask gates guidance, emergency avoidance and exposure history for that interval. This models directed packet erasures, not persistent outages. Gaussian navigation standard deviations change from 1 cm and 0.1 mm/s per axis to 10 cm and 1 mm/s. The correlator archive remains intact. The postflight estimator knows sky orientation and true baseline geometry. The stress test therefore isolates guidance effects. These assumptions do not model metrology failure at the correlator.

All flights retained 1,008 post-survey pairs and spent 8.81035 g per fleet. Minimum 5 s replay separation was 142.93 m against the 100 m limit. No post-survey emergency interventions occurred. Full blackout is tested for zero information gain only. The fixed burn menu can still command a maneuver when every link is absent. Safety under sustained loss remains open.

## Reproduce

~~~sh
python fisher_train.py
python fisher_study.py
python fisher_counterfactual.py
python fisher_report.py
python fisher_movie.py
python -m unittest discover -v
~~~

[Training](training.csv) · [Network weights](actors.npz) · [Trials](trials.csv) · [Fits](fits.npz) · [Alternatives](alternatives.csv) · [Summary](summary.csv)

Fits follow trials.csv row order. The regenerated forecasts.npy in runs/fisher has axes flight, decision, telescope and quantity (initial, predicted, updated SD in mas). The full-resolution replay uses gold for the raw reference and blue for Fisher. Meshes are 15× scale. The curves average local estimates across eight agents for display only.
