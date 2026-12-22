# 22 December 2026 · Which missing samples matter?

16:53 ET onward. Frozen controllers and archived flights from the [reliability study](../reliability/README.md). [Scores and visual evidence](../../../evidence/missing/). The synthetic skies and release seeds have been studied before. All comparisons are exploratory.

## Noise, bias and invisible structure

[315](315-entropy.cast) · [Map](../../../evidence/missing/Bias.png). Eight releases × two deployments × three skies × 16 independent instrument draws = 768 entropy reconstructions. Each draw includes 50 μm station path RMS and 0.05 log-voltage RMS with 450 s correlation, thermal noise and a 7.5 mJy independent flux observation. Geometry and pointing gains are held fixed. Use the 1.3 mm instrument and 90 s Simpson integration. The fit uses midpoint baselines. All scores use a 71 × 71 crop smoothed at 0.10 arcsec Gaussian sigma. No normalization by image norm in this analysis.

For the first draw of each case, approximate conditional coefficient covariance by C = [G + α diag(1/f)]⁻¹ with α = 50 Jy⁻¹, observed positive coefficients f and thermal plus photometry information G. Scale by sqrt(f/α) before Cholesky. For smoothed dictionary R the variance map is diag(R C Rᵀ). This local Gaussian approximation conditions on the prior scale, excludes station covariance and ignores representation bias. Nominal 90% intervals covered 87.7% of the crop but only 43.0% of pixels above 10% of peak truth. Coverage uses 48 first draws.

With M=16 and sample variance s², subtract s²/M from squared mean error to estimate squared bias. The code checks that corrected bias² + s² equals empirical MSE for every pixel. Averaging in (μJy/pixel)² gave 1,795.18 bias² and 437.64 variance, 80.4% bias share. This includes smoothing, regularization, calibration, incomplete sampling and forward-model mismatch. No causal attribution of the entire share to missing frequencies.

[317](317-modes.cast) · [318](318-diagnose.cast) · [319](319-reproject.cast). On a 43 × 43 grid with two-pixel spacing, project a Gaussian template off the row space of the stacked real, imaginary and total-flux responses. The first residual was only 2.47e−8 of the template norm. Scaling its positive and negative parts to 150 mJy amplified rounding errors. Reproject before scaling. All 16 constructed pairs passed the original 1e−12 Jy tolerance, maximum discrepancy 7.67e−17 Jy. They are adversarial discrete examples. They do not establish that the smooth halo itself is invisible. Alternate deployment separability varied widely, median 1.70 in thermal noise units.

[Movie](../../../evidence/missing/Ambiguity.mp4) · [326](326-replay.cast). Release 115005, original layout, selected for the strongest alternate separation (11.86 thermal noise units, ideal independent quadratures). Top tiles show two constructed skies and bottom tiles their noiseless entropy fits. The top-right reference appears with the first exposure. Models use nominal likelihood weights. Every prefix agreed to 1e−9 in normalized intensity. All eight spacecraft use 13× meshes.

## Independent restoration check

[321](321-components.cast) · [322](322-restore.cast) · [323](323-beam.cast) · [324](324-center.cast). Keep the same multiscale component lists. Rebuild predictions and residuals with DUCC, convolve with Astropy Gaussian2D and convolve_fft, and integrate the PSF with 128 azimuths and 48 Gaussian quadrature nodes instead of the Bessel formula. The first compact arc differed by 22.81%. The kernel agreed to 1.11e−16, isolating a one-pixel crop offset. On an even 224 grid with an odd 65 crop, use 112−32=80 instead of floor((224−65)/2)=79. All six relative image errors fell below 9e−14 without changing the 1e−6 gate. This verifies restoration given identical components and beam conventions. Independent deconvolution, physical beam suitability and CASA parity remain open. [Terminal replay](Errors.mp4) renders failure logs with the checkout prefix removed.

## One spacecraft, one burn

[316 pilot](316-burns.cast) used one forecast against four averaged draws in the compact layout. [320 paired rerun](320-paired.cast) forecasts each draw separately in both deployments. At MET 5,760 s replace vehicle seed modulo eight's command by coast or ±body X/Y at 75% thrust for 90 s. Keep every subsequent archived command and torque disturbance fixed through MET 7,200 s. Verify the recorded command reproduces positions, attitude and gains, and require identical quiet masks, 100 m clearance and the existing propellant budget. Minimum future separation 161.04 m original and 155.78 m compact. Each burn consumed 0.0551 g more than coast.

The prior uses completed final-leg observations before the burn. Freeze the entropy curvature there and add proposed visibility information. Rank by minimum trace(R C Rᵀ) per pixel. Forecasts use exact simulated future geometry and the fleet archive. No future measured visibilities enter the score. This is a centralized offline diagnostic with optimistic trajectory knowledge. It cannot yet serve as a decentralized utility. Gains are reductions in mean squared image error relative to coast. No fuel penalty was included.

| Layout | Rank correlation | Predicted gain | Realized gain [95% interval] | Coast MSE | Worse than coast |
|---|---:|---:|---:|---:|---:|
| Original | .409 | 3.60 | 29.57 [16.37, 44.22] | 3596.24 | 78/288 |
| Compact | .268 | 1.92 | 7.03 [4.02, 10.69] | 1497.82 | 106/288 |

Units for gains and MSE are (μJy/pixel)². Bootstrap whole paired releases 10,000 times after averaging three targets and four draws within each of 24 releases. Mean within-case Spearman correlations compare the five candidate rankings. All 576 decisions chose a burn.

[325](325-flat.cast). Replacing the measured prior shape with uniform brightness at the same measured flux tests whether morphology matters. Conditioned minus uniform benefit was 2.08 [−5.59, 9.95] original and 1.79 [0.41, 3.55] compact. Gains over coast are small and the compact morphology result needs independent replication. Next test a cost for fuel and a no-burn margin using only local histories and uncertain neighbor forecasts. Keep RL frozen.

## Reproduction

From the project root run reliability.py and scale_clean.py if the flight and reference caches are missing. Run missing_entropy.py, missing_modes.py, missing_burns.py, missing_flat.py, missing_restore.py, validate_restoration.py, missing_movie.py and missing_plot.py. The validator uses Astropy and ducc0 0.42.0 in a separate environment. The movie requires FFmpeg. The pilot CSVs preserve the superseded first-draw forecast. [119 tests](327-suite.cast) passed.
