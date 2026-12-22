# Murmuration • distributed telescope flight

> **Can a collection of independently acting spacecraft, each optimizing its own local scientific utility, collectively construct an adaptive astronomical instrument without centralized formation guidance?**

This Python research simulator flies eight independent spacecraft for two hours. Each acts on nearby relative positions and velocities. A synthetic 1.3 mm interferometer observes an extended source behind a point lens. The experiment compares a flocking expert, imitation learning, RL and a change to the training objective. The first browser demo is preserved in archive/browser. Its transient search is outside the current physics model.

[Research checklist](CHECKLIST.md) · [Latest engineering journal](journey/2026-12-22/reliability/README.md)

## Which baselines matter? · 21 December 2026

[Planning study](evidence/planning/README.md) · [3D aperture replay](evidence/planning/Aperture.mp4) · [Deployment images](evidence/planning/Deployment.png)

Two-burn guidance gave no clear radius improvement. A separate prescribed compact deployment reduced normalized image error by 32% on 16 fresh starts with reduced clearance. The next test is whether independent telescopes can create useful short baselines from the same initial conditions.

## Science sharing during outages · 20 December 2026

[Study and follow-up](evidence/network/README.md) · [M05 replay](evidence/network/Outage.mp4) · [Orbit residuals](evidence/network/orbit.csv)

An eight-telescope fleet now exchanges completed baseline records and coasts during isolation. Under burst loss, sharing changed radius error by −0.034 mas [−0.109, +0.040]. The trial includes two learned policy seeds, an attitude-dependent voltage response and a separate DOP853 orbit check. Keep the simpler guidance reference until the benefit replicates.

## Local Fisher information · 20 December 2026

[Results and method](evidence/fisher/README.md) · [Adverse flight](evidence/fisher/Fisher.mp4) · [First-burn diagnostics](evidence/fisher/Results.png)

Each telescope estimates the additional radius precision available from its next burn while allowing source width and brightness to vary in the fit. The nominal radius error change was −0.171 mas [−0.442, +0.103]. Packet loss sharply reduced first-burn ranking accuracy. Retain the original adaptive controller as reference.

## Local observing history · 20 December 2026

[Experiment and constraints](evidence/memory/README.md) · [Flight 80051](evidence/memory/80051.mp4) · [All paired starts](evidence/memory/Coverage.png)

With only local records of past baselines the fleet sampled 8.3% more distinct Fourier cells. Mean absolute radius error changed by −0.016 mas with a paired 95% interval from −0.184 to +0.147. The raw local update remains the reference.

## Learning from local science · 20 December 2026

[Paired experiment](evidence/learning/README.md) · [Adverse flight replay](evidence/learning/77025.mp4) · [Engineering journal](journey/2026-12-20/learning/README.md)

Across 48 new releases, imitation achieved 7.442 mas mean absolute radius error. Local RL fine-tuning yielded 7.531 mas. The paired difference is uncertain. Keep the raw adaptive expert as the reference while testing whether repeated observations provide independent information.

## Adaptive flight · 20 December 2026

[3D replay](evidence/adaptive/AdaptiveFlight.mp4) · [Target-swap experiment](evidence/adaptive/README.md) · [Every paired start](evidence/adaptive/Swap.png)

After 48 minutes each telescope updates its own science priorities using nearby measurements. The initial comparison was inconclusive. In a fresh two-target experiment, using the correct local data reduced mean radius error by 6.7% against unchanged weights and 6.9% against swapped observations. This is an analytical controller. The original RL checkpoints remain available for comparison.

## Local decisions and the Einstein radius

[New 3D flight](evidence/local/LocalFlight.mp4) · [Replication and limitations](evidence/local/README.md) · [Close approach](evidence/local/Approach.png)

A shared local rule chose burn directions with three neighbors and a common prior. At equal propellant use the array reduced mean absolute radius error by 2.47% on 128 new starts. The gain depended on the assumed source width.

## Flight replay · 20 December 2026

[Watch the six-view flight](evidence/stari/preview.mp4) · [Controls and data](evidence/flight/README.md) · [Failure journal](journey/2026-12-20/guidance/README.md)

![Murmuration in orbit](evidence/stari/Orbit.png)

Launch.command now starts the orbital replay. Diagnostics.command retains the original two-controller comparison. The new renderer follows a measured trajectory through spacecraft, formation, tracking and instrument views. The calibration experiment estimates station phases from a noisy point reference.

## When should a telescope maneuver?

[Feedback study](evidence/feedback/README.md) · [Failure replay](evidence/feedback/Feedback.mp4) · [Missed calibration changes](evidence/feedback/Misses.png)

Across 128 matched releases, triggering a maneuver on predicted misalignment cut the median count from 30 to 14 but doubled median path RMS. The observing advantage depended on whether a burn interrupted the exposure.

## Two-spacecraft optical geometry

[Study and data](evidence/stari/README.md) · [Path errors](evidence/stari/Alignment.png)

A separate low Earth orbit benchmark implements the five science formations from the STARI trajectory paper. An initial velocity correction reduces the nominal projected path error but loses its advantage in many perturbed releases. These optical geometry tests use a different orbit and instrument concept from the eight-vehicle movie.

## What if one telescope stops thrusting?

[Encounter film](evidence/guidance/Coast.mp4) · [Data and reproduction](evidence/guidance/README.md) · [Research, failures and next experiments](journey/2026-12-20/guidance/README.md)

An hour of predicted coasting protected against joint thrust loss in one matched test. A single failure with seven craft continuing planned commands still led to close passes. A separate trial measured how much time the other craft could wait before cutting thrust. The default movie follows the original local controller. The encounter film compares that architecture with two centralized guidance variants.

## 20 December 2026 · New survey comparison

[Engineering journal](journey/2026-12-20/README.md) · [25-second encounter video](journey/2026-12-20/encounter.mp4) · [Reproduction and data](evidence/round2/README.md)

I compared a survey policy initialized by imitation with one trained from scratch under the same reward. The warm start improved map cosine on 88 of 96 matched trials. A centralized rotating formation produced a similar mean image score using more propellant and keeping a larger minimum separation. Source assumptions changed which controller measured the ring most accurately.

![Measurement and propellant comparison](evidence/round2/measurement.png)

## First experiment

![Two trained controllers on start 30000](evidence/comparison.png)

The top flock learns to hold formation. The bottom flock receives an additional training reward for visiting new spatial frequencies. Both use the same initial states, thermal noise and imitation weights. The right panel reports the closest pair in 3D. The left is a centered projection, so apparent overlaps there can be misleading.

## Run the experiment

Use a local Python environment with NumPy, SciPy, PyTorch, Matplotlib and Pillow. Tested on macOS arm64 with Python 3.14.2, NumPy 2.4.6, SciPy 1.17.1, Torch 2.12.0, Matplotlib 3.10.9 and Pillow 12.2.0.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python test_sim.py
python replay.py --models warm11 survey11 --seed 30000
```

On the original Mac, Diagnostics.command also recognizes the existing bird project Python environment. It launches a native Matplotlib replay with a slider and play/pause. It records terminal output locally. Use --out runs/flight.gif or --out runs/frame.png for headless output after making the runs directory. Change models or start seed to run the simulation again. Available controllers are drift, expert, and bc, cold, warm or survey followed by 11, 22 or 33. Included checkpoints require no training. Newly trained files in runs take precedence.

```sh
python learn.py       # generate expert data, train BC, warm and cold policies
python survey.py      # restart at BC with a coverage bonus
python evaluate.py    # score on 32 common initial states
python bounds.py      # audit interferometer sampling
python refine.py      # replay the published closest cases at finer resolution
```

Raw reference outcomes are in [evidence/validation.csv](evidence/validation.csv). The [engineering journal](journey/README.md) contains failures, recorded terminal sessions and the earlier pilot. The pilot motivated the reward change. Its starts are excluded from validation.

## Matched comparison

32 fresh starts (30000–30031). Each learned method uses three independently initialized policies evaluated on those same starts. Deterministic mean actions at evaluation. The 96 evaluations per learned method are correlated by start and policy. Higher cosine means closer agreement of the signed dirty map with the noiseless brightness distribution. This metric depends on the beam and does not estimate a physical lens parameter.

| Method | Mean map cosine | Mean sampled cells | Fleet fuel, g | Runs below 100 m |
| --- | ---: | ---: | ---: | ---: |
| Unpowered | 0.275 | 972 | 0.00 | 2/32 |
| Local expert | 0.177 | 438 | 7.10 | 0/32 |
| Imitation | 0.177 | 438 | 7.09 | 0/96 |
| RL from scratch | 0.204 | 635 | 3.68 | 3/96 |
| Imitation + formation RL | 0.155 | 352 | 7.21 | 0/96 |
| Imitation + survey RL | 0.369 | 1,028 | 13.48 | 0/96 |

Survey RL had higher average cosine at each training seed than formation RL. Its closest encounter was 125 m. The reward change costs fuel and clearance. The first experiment alone cannot isolate whether imitation helps the survey objective. Round 2 above adds both a cold-start survey control and a prescribed rotating formation.

## Transfer from bird flocking

The original bird study highlighted a gap between alignment and spacing. Here a single local actor runs independently on every vehicle. No bird weights, proprietary simulator code, trajectories or team files were imported. The analytical expert is new. Its normalized pair potential for x = separation / 520 m is

    V(x) = 0.6 (x − 1)² + 0.14 (x + 1/x − 2)

Each spacecraft ascends negative potential and matches velocity with at most three neighbors inside 1,450 m. The expert averages commands and limits thrust. This transfers individual utility and local coordination. No equilibrium theorem or convergence claim is assumed.

The two-layer edge network computes scalar coefficients from distance, relative speed and radial velocity. It combines unit relative position and relative velocity vectors and averages visible messages. This preserves rotational equivariance and ignores ordering. Imitation fits 81,920 agent examples from 128 two-hour expert runs. RL uses 30 Monte Carlo policy-gradient updates with 12 starts and four stochastic replicas each, a leave-one-out baseline, discount 0.98 and Gaussian standard deviation 0.16 before thrust saturation. The training reward includes spacing, velocity agreement, projected baseline diversity, effort and close approaches. Survey adds twice the fraction of newly occupied independent Fourier cells at each step. The team reward is available only during training. No ground-truth map enters the actor. The actor has no sky direction input, so the learned behavior cannot explicitly retarget a new sky direction.

## Physics and limits

- Full inertial point-mass translation with Earth monopole and J2. Nominal equatorial radius 42,164 km. Individual mass 150 kg, dry mass 145 kg, 12 mN vector thrust, 1,500 s specific impulse. RK4 holds force for 90 s. Pair-clearance checks use straight chords, with a separate 5 s check for the worst cases. The 100 m threshold is experimental. The controller cannot guarantee it.
- Observer looks along inertial +Z. A 1.1 × 10¹¹ solar mass point lens with angular diameter distances 1.1, 1.7 and 0.85 Gpc yields a 0.638 arcsecond Einstein radius. Backward ray tracing conserves surface brightness of an offset Gaussian source, then sets total lensed flux to 1 Jy. This is one synthetic sky.
- 28 simultaneous baselines. Flat-sky Fourier sampling at 90 s midpoint approximations, 224 pixels across 8 arcseconds, fourfold padding, bilinear interpolation and its gridding adjoint. Natural weighting, no deconvolution. SEFD 25,000 Jy, bandwidth 2 GHz, efficiency 0.88 give about 47 mJy thermal noise per real or imaginary component. These instrument parameters are assumptions.
- The model assumes ideal coherent delay compensation and noiseless navigation. It omits attitude dynamics, power constraints, finite bandwidth/time smearing, clock and optical path errors, solar radiation pressure, lunar and solar gravity, eclipses, communication latency and fault recovery. Numerical agreement with a second solver validates integration under these assumptions. It does not establish flight feasibility.

## References

[Earth constants and J2](https://ai-solutions.com/wp-content/uploads/2023/04/FreeFlyerUniversityGuide.pdf) · [Point lens geometry](https://www.physics.uwyo.edu/~mpierce/A5465/Lecture_18.pdf) · [NRAO baseline sensitivity](https://science.nrao.edu/facilities/vlba/docs/manuals/oss2013a/baseline-sensitivity) · [NRAO interferometry](https://www.aoc.nrao.edu/events/synthesis/2024/Perley-Geometry2024.pdf) · [Statistical teleodynamics](https://www.santafe.edu/events/arbitrage-equilibrium-and-the-invisible-hand-in-the-self-organizing-dynamics-of-ants-birds-and-people)

[Matched aperture study and flight replay](evidence/aperture/README.md) · 21 December 2026

[Per-telescope credit and mixed roles](evidence/roles/README.md) · 21 December 2026

[One-hop role negotiation and noise repeats](evidence/bids/README.md) · 21 December 2026

[Uncertainty-aware bidding and replication](evidence/risk/README.md) · 21 December 2026

[Local visibility power and noise sensitivity](evidence/visibility/README.md) · 21 December 2026

[Pair identity and survey noise](evidence/pairs/README.md) · 21 December 2026

[Frozen-flight reconstruction audit](evidence/imaging/README.md) · 22 December 2026
