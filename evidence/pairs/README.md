# Does it matter which baseline measured the power?

21 December 2026 · 1.3 mm · Eight spacecraft

**Decision.** Keep the all-short controller as the imaging reference. Pair identity is useful for measurement bookkeeping. The tested summary of pair power has no demonstrated benefit over scrambling those associations. Freeze the role predictor while testing reconstruction limits.

## Flight experiment

The packet router now optionally returns the canonical ID of the two spacecraft producing a visibility. An invalid packet has ID −1. Each receiver groups its completed survey measurements by ID even as neighbor rankings change. A pair must have two exposures to contribute. The role decision occurs once at MET 2880 s. The source class is known and the prior maneuver policy remains frozen.

For each pair, average signed |V|² − 2σ² in Jy². Approximate the variance of this mean by 4σ²[max(mean, 0) + σ²]/n, with n exposures and independent equal-variance Gaussian thermal quadratures. This plug-in approximates the uncertainty of thermal power only. The estimator uses the same noisy power to set the weights, so it can bias the contrasts. It does not model uncertainty in the baseline or source class.

Append three inverse-variance-weighted covariances to the pooled features. They relate pair power to projected length in units of 400,000 wavelengths and to cos(2φ) and sin(2φ) in the projected inertial sky plane. The double angle makes reversal of a baseline immaterial. These moments discard detailed visibility phase and time evolution. Fit the same ridge model on 32 previous releases with six-draw science rewards. No vehicle ID serves as a numerical feature.

The negative control cyclically shifts valid powers among pairs within each receiver and exposure, retaining the pooled power, times, baselines and packet mask. One seeded permutation per release is a diagnostic, not an operational measurement. The same pair model scores both inputs.

| Einstein radius (arcsec) | All short | Pooled power | Pair power | Scrambled |
|---|---:|---:|---:|---:|
| 0.707 | 0.83457 | 0.83723 | 0.83920 | 0.84322 |
| 0.420 | 0.92030 | 0.93323 | 0.93105 | 0.93232 |

Lower normalized image L2 error is better. Average three paired science noise draws per release over MET 5040–7200 s. On 109000–109095 the pair-minus-scrambled differences were −0.00402 [−0.01087, 0.00276] and −0.00127 [−0.00471, 0.00200]. Intervals are 95% percentile intervals over 10,000 paired release resamples, without multiplicity adjustment. The smaller-source advantage over pooling appeared on the initial sample but disappeared on fresh releases.

## Follow-up after survey instability

Train on eight thermal and phase draws per original survey, giving each release the same total weight as before. Preserve the original labels and scale the ridge penalty by eight. These copies do not increase the number of independent initial geometries. On 111000–111095, repeat the survey once per release with a new noise seed while holding geometry and links fixed. A changed assignment means at least one role changed across the fleet.

| Radius (arcsec) | All short | Pooled | Pair | Augmented pair | Changed releases, pair → augmented |
|---|---:|---:|---:|---:|---:|
| 0.707 | 0.83185 | 0.83443 | 0.83497 | 0.83589 | 61 → 31 |
| 0.420 | 0.94874 | 0.95197 | 0.95251 | 0.95352 | 12 → 21 |

The larger-source controller also selected fewer long roles, 86 → 47. More stable decisions alone provide no evidence of improved imaging. Augmented minus original pair errors were +0.00092 [−0.00435, 0.00616] and +0.00101 [−0.00285, 0.00577].

[Initial contrasts](paired.csv) · [Fresh releases](repeat_paired.csv) · [Adverse replay](Pairs.mp4) · [Engineering journal](../../journey/2026-12-21/pairs/README.md)

    python pair_credit.py
    python pair_study.py
    python pair_repeat.py
    python pair_movie.py
    python -m unittest discover
