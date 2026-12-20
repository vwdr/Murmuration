# Murmuration

What if a telescope could fly like a flock of birds?

Murmuration is a small, offline simulation of an observatory whose members steer individually while pursuing a shared observing goal. The two experiments separate **where spacecraft fly** from **where they look**.

## Run it

Download the repository as a ZIP, extract it and open **index.html** in a modern browser. Keep the JavaScript files alongside it. There is no server, package installation, telemetry or API key.

1. Start with **Einstein ring**, 12 telescopes and seed 42. Run **RL · Coverage** to step 96. Record the number of Fourier cells and the image error.
2. Repeat with **RL · Image quality** and **Compact**. Does filling more cells always make a better image?
3. Select **Kilonova** with the same seed. Pause and scrub around step 11. Look for the first detection, the gap before both bands are measured and the slower decay of the red component.

## What drives the flock?

Every step, each agent observes other agents within 12 normalized units. For pair distance d and preferred gap g, its spacing utility is

    U(d) = -0.019 (d - g)^2 - 0.42 / d

The code takes a gradient toward better spacing, softens repulsion at short range, adds velocity alignment, and averages over neighbors. A shared radial and tangential steering field encourages contraction, expansion or circulation. Damping and a 0.35 acceleration cap limit motion. Updates are simultaneous. Coast retains local forces and damping. This is a utility-based model inspired by statistical teleodynamics. It does not establish arbitrage equilibrium or reproduce a specific bird model.

### Einstein ring

A static 64 × 64 synthetic brightness distribution represents an uneven ring. Every projected telescope separation samples a rounded Fourier coordinate and its conjugate. Measurements accumulate in a binary mask. An inverse discrete Fourier transform with zero-filled missing cells and known total flux gives a dirty image. RMSE compares the signed image to the input before display clipping. Angles, wavelengths and baselines are normalized. This omits lens ray tracing, orbital dynamics, noise, phase control, finite exposures and actual instrument limits.

A shared tabular Q-learning supervisor picks one of four maneuvers every six steps. Individual steering is decentralized, maneuver selection is centralized. State combines four time bins and three mean-radius bins. Two policies train for 1,200 episodes each on seeds 10000–11199 with learning rate 0.08 and discount 0.94.

- **Coverage** earns half the number of new mirrored cells.
- **Image quality** earns 5,000 times the reduction in RMSE, computed from residual Fourier power. Training has privileged access to the synthetic sky. The deployed table only reads time and radius.
- Both subtract 1.5 times summed acceleration magnitude and 5 per pair-step below one unit. These are soft penalties. Control effort is a proxy, with no physical fuel calibration.

### Kilonova

Positions now denote pointing centers in a synthetic sky patch. A hidden point source is drawn uniformly in a square. Each telescope has a circular field of radius 3 and a fixed blue or red filter. The first overlap instantly broadcasts the source position. A scripted follow-up law takes over. The two analytic curves represent relative flux, sampled only when covered. Detection is idealized and independent of flux. The glow is illustrative. This mode uses no trained policy, merger localization map or physical ejecta model.

## First experiment

Mean final values over 50 paired seeds (1–50), 12 telescopes, 96 steps. See results.csv for individual runs. The same source is used throughout.

| Controller | Fourier cells | RMSE ↓ | Effort ↓ |
| --- | ---: | ---: | ---: |
| RL · Image quality | 391 | 0.08889 | 14.3 |
| Compact | 391 | 0.08933 | 13.6 |
| RL · Coverage | 2,830 | 0.09955 | 133.3 |
| Coast | 388 | 0.11521 | 5.5 |
| Cyclic sweep | 2,438 | 0.11746 | 202.0 |
| Orbit | 2,559 | 0.14350 | 143.3 |
| Spread | 2,157 | 0.18146 | 28.4 |

Coverage alone rewards many weak high-frequency samples. Compact configurations capture much of this ring's power at low frequencies. The quality policy's advantage over Compact is small. These runs test initial conditions only. Generalization to new skies and fleet sizes is open.

## Reproduce and extend

With Node.js 22+ in this directory, run:

    node test.js
    node experiment.js

The first command checks transform accuracy, mask symmetry, seeded learning, detection and playback logic with a mock canvas. The second retrains both policies and overwrites policy.js and results.csv. Model and UI code live in model.js and view.js respectively.

A useful next experiment is to vary ring width and radius during training, reserve unseen sources for evaluation, then compare image error at matched control effort. For transient search, compare detection delay and paired epochs under uncertainty in the alert location.

## Background

- [Venkatasubramanian, statistical teleodynamics and flocking](https://www.santafe.edu/events/arbitrage-equilibrium-and-the-invisible-hand-in-the-self-organizing-dynamics-of-ants-birds-and-people)
- [NRAO, Principles of Interferometry](https://www.aoc.nrao.edu/events/synthesis/2024/Perley-Geometry2024.pdf)
- [NRAO, Imaging and Deconvolution](https://science.nrao.edu/facilities/alma/naasc-workshops/nrao-cd-ru17/Intro_CASA_Imaging_Rice.pdf)
