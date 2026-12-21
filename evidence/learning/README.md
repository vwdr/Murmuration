# Does local reinforcement learning improve astronomical inference?

20 December 2026 · [Locked comparison](../../journey/2026-12-20/learning/plan.md) · [Recorded failures](../../journey/2026-12-20/learning/README.md) · [Adverse flight](77025.mp4)

**Keep the analytical adaptive controller as the reference.** Imitation had the lowest observed mean. The primary comparison gave a warm RL minus imitation difference of +0.089 mas (95% paired bootstrap −0.014 to +0.210). Warm RL improved 20 of 48 starts. Its average error increased for each of the three training seeds. The interval allows a small benefit. These results concern this particular reward, training budget and target.

| Controller | Mean absolute radius error (mas) | Flagged fits | Training seed means (mas) |
|---|---:|---:|---|
| Static prior | 8.013 | 6/384 | — |
| Raw local update | 7.550 | 15/384 | — |
| Entropy tempered | 7.568 | 8/384 | — |
| Imitation | 7.442 | 20/1152 | 7.430, 7.485, 7.409 |
| Imitation + RL | 7.531 | 18/1152 | 7.523, 7.557, 7.513 |
| Scratch RL | 7.712 | 14/1152 | 7.756, 7.656, 7.722 |

![Paired differences](Pilot.png)

Negative values favor the first policy. All secondary contrasts are exploratory. Each interval resamples 48 whole releases 20,000 times after averaging eight matched noise draws and then training seeds. This conditions on the trained networks. Repeated noise draws and the 576 simulated flights do not represent 576 independent releases. Keep all 4,608 fits including flags. The single target was in training. Only starts and measurement noise were held out.

## What each telescope knows

Eight vehicles share the same initial 48 minutes of fixed-prior guidance. At minute 48 each estimates a ten-template mixture from completed local pair measurements. The tempered variant interpolates from uniform to this mixture with coefficient one minus normalized entropy of the five radius weights. No further sky updates occur. A static prior still permits maneuvering.

The expert uses three forecast times. The learned policy evaluates one forecast up to 1,080 s ahead for each of ten possible burns. It receives centered edge features for sensitivity, spacing, velocity similarity, boresight drift and close approach from at most three neighbors. A shared 5–16–1 network sums edge messages for each candidate. An absent neighbor contributes zero. Every vehicle selects independently. This is a physics-informed policy with an analytical forward model. The training process shares parameters across vehicles.

12,264 executed expert commands survived the intervention and fuel filter. The filter checks command agreement only. It gives no trajectory safety certificate. Imitation uses 400 Adam steps of 192 examples. Agreement on 1,536 held decisions was 77.7%, 76.4% and 78.1%. Both RL arms use 16 updates of six releases with three independent action samples per release. The stochastic policy uses temperature 2.5. Evaluation is greedy. Returns sum local utility measured from noisy packets at 270 s after each scheduled burn starts, including subsequent blocks. The baseline is the mean return of the other two replicas for that vehicle. The bird utility rewards alignment and neighbor count. Radius sensitivity rewards local measurement opportunity. Repeated sampling of similar Fourier coordinates can increase that proxy without adding independent information. That is a hypothesis to test.

## Constraints and inference

Each vehicle has 20 scheduled 90 s burns at 75% of 12 mN, 12 after the split. Commands pass through local avoidance and a propellant limit. J2 and mass flow are integrated at 90 s. A separate 5 s replay checks closest approach along each chord. All runs used 8.81035 g per fleet, retained 1,008 post-update pair exposures and stayed at least 179.69 m apart against a 100 m limit. No post-update avoidance fired. The shared minimum gives little evidence about behavior near the limit.

The 1.3 mm instrument observes a 0.731 arcsec Einstein radius with source width factor 1.35. Simulated visibilities use three samples per exposure, thermal noise and 50 µm station path errors. Postflight inference profiles flux, width and radius with midpoint templates. The source family and gravitational model are shared. No STK cross-validation, hardware pointing or communication dropout test was performed here.

## Confidence check after the pilot

On 320 additional releases (79000–79319) draw one of ten exact templates uniformly per release. Across 2,560 correlated station estimates, the top radius was correct 73.63% of the time. Mean confidence was already low at 68.25%. Tempering reduced it to 50.47%. The multiclass Brier score (sum of squared probability errors) worsened from 0.379 to 0.468. The paired increase was 0.0896 [0.0824, 0.0969] across 10,000 release bootstraps. This is an on-grid diagnostic. It does not calibrate continuous radii or establish what caused the RL result.

## Reproduction

Run from the repository root with requirements.txt installed and ffmpeg for video.

~~~sh
python adverse.py
python adverse_plot.py
cp runs/learning/adverse.csv runs/learning/Failure.png evidence/learning/
python train_flock.py
python evaluate_flock.py
python pilot_report.py
python pilot_movie.py
python weight_check.py
python -m unittest discover -v
~~~

[Training](training.csv) · [Weights](actors.npz) · [Per release](pilot.csv) · [Per draw](fits.npz) · [Reliability bins](reliability.csv) · [Local mixtures](local_weights.npz)

The first dimension of fits.npz follows pilot.csv in file order. The second indexes noise draws. The replay uses release 77025 and seed 11. Gold circles mark imitation and blue trails track warm RL in a moving frame. Meshes are enlarged 15×. Bars show the final eight absolute errors throughout playback. The full-resolution render and regenerable demonstrations are under runs/learning.
