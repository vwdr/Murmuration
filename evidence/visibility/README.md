# Can a collector tell when a longer baseline will help?

21 December 2026 · Eight telescopes · 1.3 mm

**Decision.** Keep the short-band controller as the imaging reference. Average correlated power changed role selection without establishing a reconstruction advantage. Requiring agreement between interleaved observations reduced sensitivity to noise on the larger ring only.

## Method

Use the two synthetic lensed sources from the [aperture study](../aperture/README.md) throughout the survey and science legs. Reuse the six-draw switch rewards from [risk training](../risk/README.md) on 97000–97031. The survey steering law is fixed and the training replay checked the same initial local geometry. Each source class has its own ridge fit with penalty 4. The source class is assumed known. The steering network weights remain frozen.

Each collector receives completed quiet integrations for up to three nearby partners. At MET 2880 s, compute mean and standard deviation of projected length in meters and mean of |V|² − 2σ² in Jy² over valid packets. Subtract the two thermal quadrature variances and preserve negative estimates. This simulated measurement has phase errors and thermal noise. The survey assumes ideal pointing. The subsequent rigid-body flight includes pointing losses. No second-leg observations enter role selection.

- Position uses the existing current neighborhood features, including range rates.
- History adds the mean and spread of projected lengths.
- Signal adds the noise-corrected power to history.
- Shuffled cyclically reassigns just the power feature across vehicles using a nonzero offset. This diagnostic uses fleet access.
- All short still maneuvers. All learned policies use the same one-hop vote and default to short with fewer than two packets or no current contacts.

## First comparison

96 releases, 105000–105095. Mean unitless second-leg reconstruction error, lower is better. Each score averages three paired noise realizations. Identical flight commands from identical choices share a trajectory.

| Einstein radius (arcsec) | All short | Position | History | Signal | Shuffled |
|---|---:|---:|---:|---:|---:|
| 0.707 | 0.82786 | 0.83015 | 0.82942 | 0.83244 | 0.83117 |
| 0.420 | 0.92932 | 0.93361 | 0.93345 | 0.93412 | 0.93376 |

Signal minus history was +0.00302 [−0.00108, +0.00727] and +0.00067 [−0.00364, +0.00406]. Intervals are 95% percentile intervals with 10,000 paired release resamples, unadjusted for multiple comparisons. Rescoring the fixed trajectories with draws 3–8 produced +0.00134 and −0.000005 respectively. Replacing only the survey noise changed the final assignment on 42 and 9 releases respectively. The geometry decisions stayed fixed.

To isolate prediction from voting, fly all eight individual switches and the short reference on 40 additional releases (106000–106039) per sky. Average absolute prediction error across vehicles before resampling. Adding power changed this error by −0.00013 and −0.00018. Both intervals include zero. See [individual switches](offers.csv) and [uncertainty](prediction.csv).

## Follow-up after the noise failure

On 107000–107095, divide each vehicle's completed integrations into alternating groups. Reuse the full baseline geometry, replacing only the power estimate in each half. When the two halves and full survey disagree on the sign of a bid, fall back to history before voting. This is a consistency check, with shared geometry and correlated measurements.

| Radius (arcsec) | All short | History | Signal | Fallback | Releases changed by survey noise, signal → fallback |
|---|---:|---:|---:|---:|---:|
| 0.707 | 0.83531 | 0.83709 | 0.83816 | 0.83796 | 47 → 32 of 96 |
| 0.420 | 0.93697 | 0.94578 | 0.94123 | 0.94182 | 10 → 10 of 96 |

Fallback minus signal was −0.00020 [−0.00381, +0.00269] and +0.00060 [−0.00075, +0.00245]. The smaller source did improve against history alone, but the comparison with all-short did not show a benefit. Feature compression discards which projected baseline supplied each measurement. Next test that association directly.

[Initial contrasts](paired.csv) · [Noise replay](repeat.csv) · [Follow-up contrasts](consensus_paired.csv) · [Flight](Visibility.mp4) · [Journal](../../journey/2026-12-21/visibility/README.md)

## Reproduce

    python visibility_credit.py
    python visibility_study.py
    python visibility_audit.py
    python visibility_repeat.py
    python visibility_consensus.py
    python visibility_movie.py
    python -m unittest discover
