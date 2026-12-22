# 22 December 2026 · Reconstruction before guidance

Controller weights, action logic and RL training remain frozen. The [prior audit](../imaging/README.md) motivated this experiment. All numbers below are from simulated observations. The earlier sky pair and releases have changed, so do not compare headline scores across runs.

## What failed and what changed

| Observation | Engineering decision | Paired verification |
|---|---|---|
| The earlier idealized coverage study moved Fourier samples independently. Those samples need not come from eight common spacecraft positions. | Propagate original and compact deployments using the same fixed short-band policy and 24 new seeds, 114000–114023. Retain only quiet final-leg integrations. | [Flight audit](../../../evidence/inverse/flights.csv). Minimum modeled distances were 151.06 and 142.04 m against a 100 m keep-out. Baselines under 250 m rose from 5.38% to 19.46% on average. Mean sample counts were 495.1 and 494.0. Deployment and transfer feasibility remain open. |
| Bilinear gridding is approximate. | Compare against direct Fourier sums and DUCC 0.42.0, then use direct sums for the truth and 768 prediction probes. | [External check](287-ducc.cast). Relative L2 discrepancies against direct sums were 0.001644 forward and 0.042635 adjoint for bilinear interpolation, 1.14e-13 and 8.03e-12 for DUCC. One asymmetric sky on release 114000. This checks orientation, signs and normalization on a flat field, leaving calibration and deconvolution unvalidated. |
| The normalized shape score hid severe flux errors. | Add an independent synthetic photometer with 7.5 mJy Gaussian uncertainty. Penalize squared total-flux residual divided by its variance. Compute ridge strength before inserting this extra row. | Original geometry at nominal noise, mean absolute flux error fell from 73.55 to 7.18 mJy. Shape error fell only from 0.7595 to 0.7456. Score both quantities. |
| Strong fixed ridge hurt clean images in the previous study. | Scale the ridge fraction by the squared ratio of thermal standard deviations, holding geometry fixed. | At quarter thermal noise the fraction drops from 1 to 1/16. Compact shape error fell from 0.4134 to 0.3197. At nominal noise these settings coincide by construction. |
| A single inverse method might drive the apparent failure. | Compare positive point CLEAN with Gaussian ridge and relative entropy. | Nominal positive CLEAN produced 0.8774 and 0.6776 mean error on the original and compact layouts. Release 114007, extended target, draw 0 reached 1.2783 with 26.65 mJy recovered from 120 mJy. This component-only implementation omitted residual restoration and independent photometry. Avoid generalizing to all CLEAN variants. |
| Mean entropy improvements concealed opposite signs across sources. | Keep both estimators. Cross brightness with morphology and add identical photometry to CLEAN before selecting an estimator. | Original geometry, entropy vs constrained ridge gave 0.8045 vs 0.7842 on the extended sky and 0.6628 vs 0.7070 on the smaller one. Flux and morphology were confounded. |

## Initial experiment

Two point-lens skies (Einstein angle in arcsec, width scale, flux in Jy) were (0.66, 1.35, 0.12) and (0.47, 0.80, 0.19). Each layout used three paired noise draws, two thermal sensitivities, five estimator settings and 24 releases. This yields 2,880 scores including identical nominal ridge settings. Resample whole paired releases after averaging targets and draws. The intervals describe release variability for these two skies only.

| Nominal mean shape error, dimensionless | Original | Compact |
|---|---:|---:|
| Ridge | 0.7595 | 0.5475 |
| Ridge with flux | 0.7456 | 0.5249 |
| Relative entropy with flux | 0.7336 | 0.5069 |
| Positive CLEAN | 0.8774 | 0.6776 |

For entropy, compact minus original was −0.2267 with a paired 95% bootstrap interval of [−0.2647, −0.1903]. This is a deployment contrast. It includes differences in pointing, signal and sample availability. It cannot establish that a particular baseline threshold alone caused the improvement.

## Numerical conventions

Use a 224 × 224 discrete flat sky spanning 8 arcsec at 1.3 mm. Simpson-average three baseline positions per 90 s exposure. Apply simulated voltage gains, 50 μm station path draws and Gaussian thermal noise (47.35 mJy per quadrature nominal). Fit with midpoint coordinates and no phase correction. Compare unit-L2 crops after a common 0.10 arcsec Gaussian sigma. Prediction RMS uses unnormalized complex visibilities on a synthetic polar grid.

Ridge and entropy use 289 positive Gaussian components, sigma 0.065 arcsec. Relative entropy adds 50 Jy⁻¹ times the sum of f log(f/m) − f + m to half chi-square, with m equal to measured flux divided by 289. The photometer sets the prior scale as well as the likelihood. Newton solves in log flux to maximum stationarity residual below 1e−6 Jy⁻¹. Positive Högbom CLEAN uses gain 0.1, a 2σ dirty peak threshold and a 2,000 component limit. DUCC requested tolerance 1e−10 and comparison limit 1e−8.

References: [NRAO CLEAN](https://www.cv.nrao.edu/~abridle/deconvol/node8.html), [CASA synthesis imaging](https://casadocs.readthedocs.io/en/v6.6.4/notebooks/synthesis_imaging.html), [Thiébaut, Principles of Image Reconstruction in Interferometry](https://www.cambridge.org/core/journals/european-astronomical-society-publications-series/article/abs/principles-of-image-reconstruction-in-interferometry/22A17B37ECCD4F89D336857A59659F08).

## Run record and interruption

[Setup](284-ducc.cast) · [Flights](285-tracks.cast) · [Reference export](286-reference.cast) · [DUCC](287-ducc.cast) · [Rounded means](../../../evidence/inverse/summary.csv)

The initial study completed with exit status 0 at 2,880 rows. The host then disconnected during staging. The Python study was restored from the issued command and the table transcribed to five decimals from printed output. Flux MAE and probe RMS columns refer to nominal thermal noise. Raw trials, bootstrap tables and the study cast were in the temporary checkout when contact was lost. Their persistence is unknown. No screen capture or movie was recovered. The chart below is a plot of the printed means.

![Original and compact deployments at nominal sensitivity](../../../evidence/inverse/nominal.svg)

Reproduce from the repository root in the scientific environment with ducc0 0.42.0 installed for the external check.

```sh
python inverse_flights.py
python inverse_bench.py
python validate_ducc.py
python inverse_study.py
```

Check regenerated means against the rounded table before using this run for training. The next experiment must hold morphology fixed while swapping only total brightness and preserve the noise draws. Test the zero-spacing term in CLEAN by adding its inverse-variance weighted constant to both the beam and dirty map before normalizing the beam peak. Compare to a standard restored CLEAN implementation using identical weights, masks, beams and residual units. Guidance stays frozen.

## 15:34–15:37 ET · Recovery and follow-up

The temporary Murmuration checkout survived. After the default workspace failed to launch, I selected the Mac's supported zsh shell and opened the existing checkout directly. Its study source matched the repository. [Recovery](290-archive.cast) checked all 2,880 unique trial keys and all 40 published means to absolute tolerance 5.001e−6. [Original run](288-bench.cast) · [Raw trials](../../../evidence/inverse/trials.csv) · [Intervals](../../../evidence/inverse/intervals.csv).

### Why the experiment changed

1. The first CLEAN comparison omitted the separate flux measurement. Give its dirty image a constant term wF and its beam a constant w, where w = (σvis/σF)². Start with unnormalized sums and divide both by N+w. Stop at 2σvis/√(N+w). A point-source regression test compares this update with four explicit zero spacings at a noise ratio of two. This remains positive component-only CLEAN.
2. Brightness and morphology were coupled. Multiply the noise-free signal by the new flux ratio, shift photometry by the flux difference and reuse the original gain, phase, thermal noise and photometer residual. Cross 120 and 190 mJy with each morphology. Reproduce all 864 overlapping original solver scores to 1e−9. The Einstein angle and Gaussian width still change together.
3. Repeated baselines in an integration share station errors. Hold out three contiguous blocks in turn, assigning a complete integration to one fold. For each candidate fit on the other blocks plus photometry and predict measured complex visibilities at the withheld midpoint coordinates. Minimize pooled complex squared residual in Jy². Only after selection, look up full-observation image scores. The choice uses no reference image. This is retrospective evaluation on familiar releases.

### Mean normalized shape errors

[Brightness swap](291-swap.cast) · [Draws](../../../evidence/inverse/cross.csv) · [Paired 95% intervals](../../../evidence/inverse/cross_intervals.csv). Ridge and entropy include photometry.

| Release | Einstein angle (arcsec) | Flux (mJy) | Ridge | Entropy | CLEAN + flux | CLEAN |
|---|---:|---:|---:|---:|---:|---:|
| Original | 0.66 | 120 | .7842 | .8045 | .9165 | 1.0129 |
| Original | 0.66 | 190 | .6987 | .7139 | .8126 | .9153 |
| Original | 0.47 | 120 | .7800 | .7689 | .8446 | .8657 |
| Original | 0.47 | 190 | .7070 | .6628 | .7105 | .7418 |
| Compact | 0.66 | 120 | .5890 | .6105 | .7283 | .8678 |
| Compact | 0.66 | 190 | .4987 | .4924 | .5818 | .7122 |
| Compact | 0.47 | 120 | .5220 | .5057 | .5623 | .6317 |
| Compact | 0.47 | 190 | .4608 | .4034 | .4270 | .4874 |

The original deployment favored ridge for the extended morphology at both fluxes. Entropy won on the smaller morphology at both fluxes in both deployments. On the compact bright extended sky, entropy minus ridge was −0.0063 with interval [−0.0150, +0.0027]. Do not use a hard size threshold. Photometry helped CLEAN in all eight cell means.

[Selection run](292-blocks.cast) · [Predictions](../../../evidence/inverse/selection.csv) · [Release bootstrap](../../../evidence/inverse/selection_intervals.csv). Across 576 choices the selector picked the better image 360 times versus 309 for fixed entropy. Mean errors were 0.63006 for fixed ridge, 0.62024 for fixed entropy, 0.61921 for selection and 0.60801 for a truth-assisted choice. Selected minus fixed entropy was −0.00104, 95% paired interval [−0.00406, +0.00195]. Resample the 24 releases together across all paired conditions, 10,000 replicates. No clear gain over fixed entropy. Keep RL frozen. Test with fresh geometries, independent skies and explicit calibration uncertainty before relying on selection.

### Evidence and failures

- [Replay](../../../evidence/inverse/Inverse.mp4) · [Frame](../../../evidence/inverse/Inverse.png) · [Checks](289-replay.cast). Release 114007, draw 0, 504 samples. This intentionally shows the original unconstrained CLEAN failure. The two Gaussian estimators use photometry. Mesh scale ×13. All final tiles were checked against recomputed maps.
- [Failed suite](293-suite.cast) · [Terminal frame](Fixtures.png) · [Transcript replay](Fixtures.mp4) · [Corrected suite](294-suite.cast). Two new fixtures passed None in place of a command array and a visibility vector. The calls failed before reaching the checks. Supply shaped arrays, leaving estimator logic unchanged. All 113 tests passed. The terminal images were rendered from the recorded output, with the checkout prefix shortened.
- Reproduction after the initial run uses inverse_recovery.py, inverse_movie.py, inverse_cross.py, inverse_select.py in that order, then python -m unittest discover. The replay requires FFmpeg.
