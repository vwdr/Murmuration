# What limits reconstruction on frozen flights?

22 December 2026 · Eight collectors · 1.3 mm · 0.15 Jy

**Decision.** Keep guidance, learned weights and the historical reward unchanged. Retain the stronger ridge fit for noisy-image evaluation alongside the original. It improves held-out noisy reconstructions but degrades clean reconstructions. Report integrated flux and prediction outside the fitted samples alongside morphology.

![One fixed release and paired comparisons](Comparison.png)

## Experimental unit

Eight short-role pilot releases (112000–112007) selected the penalty. The validation set comprises 24 new releases (113000–113023), each flown under the existing short and long programs. Each of the 48 trajectories is reused for both synthetic skies, Einstein radii 0.707 and 0.420 arcsec. The state, commands and pair gains have a [digest per flight](paths-113000.csv). No optimization occurs between exposures. The frozen flight cache can be regenerated with the scripts below. Different numerical platforms may have different digests.

Use only quiet pairs in MET 5040–7200 s. Simulate lensed brightness on the existing 224×224 grid and interpolate the padded FFT at the start, midpoint and end of each 90 s integration with Simpson weights. The baseline model uses endpoint averages for midpoints. Average three common phase and thermal draws within each condition, then average both skies and programs within each release. [Paired 95% intervals](paired.csv) use 10,000 release bootstrap draws. These are exploratory, without multiplicity adjustment. Comparisons share paths and cannot be added into a percentage budget.

## Sampling geometry

| Sampling | Ideal error | Full error | Mean RMS correlated signal (mJy) |
|---|---:|---:|---:|
| Flown | 0.68534 | 0.95751 | 19.54 |
| Uniform angle | 0.36694 | 0.81203 | 19.37 |
| Uniform radius | 0.09619 | 0.54370 | 39.76 |
| Both | 0.08624 | 0.52008 | 39.71 |

Errors are L2 distances between unit-norm crops after restoration with a Gaussian of sigma 0.10 arcsec. Ideal removes pointing loss, phase and thermal errors. Uniform angle uses shuffled bins over half a turn. Uniform radius uses shuffled bins from zero to the flown maximum. These diagnostics replace projected midpoints while preserving sample count, within-integration offsets, gain, dates and noise draws. They need not satisfy station geometry, triangle closure or flight constraints. No synthetic layout is a trajectory proposal.

Uniform radius also increases total correlated power. To separate that effect, the [additional comparisons](controls.csv) rescale the noiseless signal after pointing attenuation to match each flown realization's RMS. The radial error rises to 0.80725. Restricting the synthetic radii to the original min–max annulus gives 0.79503 before matching and 0.80229 after matching, a change of −0.15522 [−0.17402, −0.13703] versus flight. Rescaling is a sensitivity analysis that changes effective source brightness. It leaves per-sample signal and spatial structure unequal.

## Instrument effects

The same flown samples with the same original estimator give the following [factorial results](held.csv). All four conditions retain the same pointing gains.

| Phase residual | Thermal noise | Mean error |
|---|---|---:|
| Off | Off | 0.68545 |
| On | Off | 0.74834 |
| Off | On | 0.95386 |
| On | On | 0.95751 |

The simulated path residual is 50 µm RMS per station per exposure, shared across its pairs. Independent Gaussian noise per real and imaginary quadrature uses SEFD 25,000 Jy, efficiency 0.88 and bandwidth 2 GHz. Thermal noise alone adds 0.26841 [0.23917, 0.29728]. Phase alone adds 0.06290 [0.05449, 0.07113]. Given thermal noise, adding phase contributes only 0.00365. The interaction is −0.05925. Phase becomes relatively more important as the thermal floor falls.

## The inverse problem

The [pilot](penalties.csv) compared four ridge fractions and three additional nonnegative linear penalties. For visibility vector v and real nonnegative component fluxes x in Jy, the objective is

    0.5 ||Ax − v||² + 0.5 λ ||x||² + τᵀx
    λ = f mean(diag(Re(AᴴA)))
    τⱼ = c σ ||Aⱼ||

The selected fraction f = 1.00, c = 0 minimized pilot mean noisy morphology error. The historical fraction is 0.01. This remains a nonnegative Gaussian fit. The algorithm changed the strength of regularization. It did not use the true flux as a constraint. Cholesky compression and a triangular solve precede NNLS. The original reconstruction remains the default.

| Held-out mean on flown samples | Original | Stronger |
|---|---:|---:|
| Noisy morphology error | 0.95751 | 0.86110 |
| Clean morphology error | 0.68545 | 0.72797 |
| Recovered flux (Jy), truth 0.15 | 1.86865 | 0.23708 |
| Absolute flux error (Jy) | 1.71865 | 0.08708 |
| Visibility prediction RMS (mJy) | 368.61 | 31.86 |

The [noisy error change](inverse.csv) is −0.09641 [−0.10993, −0.08329]. Clean error changes by +0.04252 [0.02432, 0.06261]. Fitting known gain and exposure motion instead of the midpoint shifts noisy legacy error by +0.00006 [−0.00002, +0.00014]. Prediction uses a common noiseless polar grid of 768 Fourier locations at radii 25–1175 m with equal weight per radius. This is a synthetic prediction metric, not independent telescope observations. Large flux errors remain visible because these predictions are not normalized.

A [truth-space projection](floor.csv) directly fits the restored image using the 289 nonnegative components. The best representable normalized errors are 0.02538 and 0.12917. These are dictionary-specific bounds using inaccessible truth. For synthetic noiseless data generated from those exact coefficients using the same midpoint matrix, the original estimator still misses the projected image by 0.47363 on average. That residual combines coverage and regularization even with model mismatch removed.

## Reproduce

Run from the repository root in order. The existing raster library and FFmpeg are needed only for the replay. The analysis checks legacy scores to 1e−9 absolute tolerance and verifies flight digests.

    python imaging_audit.py
    python imaging_solver.py
    python imaging_held.py
    python imaging_controls.py
    python imaging_validation.py
    python imaging_floor.py
    python imaging_report.py
    python imaging_movie.py
    python imaging_figure.py
    python -m unittest discover

[Failure log and engineering decisions](../../journey/2026-12-22/imaging/README.md) · [Flight replay](Imaging.mp4)
