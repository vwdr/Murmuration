# Engineering journal · 20 December 2026

Eastern time · [Protocol](plan.md) · [Results](../../../evidence/fisher/README.md)

## 20:44–20:46 · 158–161

Validated the three-channel trace, trained on 6,130 labels, and launched the crossed study. All 67 tests passed. Checks include independent visibility interpolation, direct inversion, raw and memory trajectory equivalence, packet causality, local isolation and zero information during blackout.

## 20:47 · 162–163 · Counterfactual propagation failed

[Timed failure recording](162-alternatives.cast) · [Corrected run](163-repeat.cast)

The state carried one action slot while the command carried ten. Acceleration broadcast across all ten, but the derivative concatenation retained a single velocity slot. Explicitly repeated the initial state across all candidates. Kept the production propagator unchanged. The corrected replay verifies that selecting the executed action matches the archived first-block local uncertainty in all 3,072 cases. The original flight study ran separately and needed no changes.

## 20:48–20:49 · 164–167 · Negative result and incorrect video label

The largest nominal setback averaged over skies occurred on 84016 (+1.221 mas). The selected 0.707 arcsec, zero-degree case went from 3.181 to 7.449 mas with no flagged fits. This was selected after analysis. [First render](wrong-label.png) showed 84007 because the mesh loop reused the start index after selecting the correct trace. Renamed the loop variable and checked the [corrected frame](../../../evidence/fisher/Fisher.png) against trials.csv. The displayed final local estimates are 14.61 and 15.01 mas. The [movie](../../../evidence/fisher/Fisher.mp4) passed decoding.

Next isolate expected connectivity from current connectivity, include a coast option during outages and compare the same maneuver across independent visibility noise. Preserve this cohort for development. Freeze new test starts before tuning.
