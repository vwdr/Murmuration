# 20 December 2026 · Session 8 · Does local observation change the next burn?

The previous controller was target-aware but never learned from observed photons. This experiment tests whether each agent can revise its own science objective from noisy measurements with its neighbors, holding guidance authority local.

## Before running

- Preserve the previous wide-source failure at 0.731 arcsec. Pilot only on 72000–72003. Use new starts 73000–73127 for evaluation, with the same noise across controllers. Simulate a width multiplier of 1.35 and a matched control at 1.0. Hold flux at 0.15 Jy for generation, unknown to inference.
- Use the fixed-throttle ensemble for the first 32 intervals. Lock in one update from each telescope's own available incident visibilities with up to three nearby partners. Each update reweights the ten existing sensitivity templates. No consensus, central map, access to the target label or sharing posterior weights.
- Compare static and adapted guidance with the same burn schedule, emergency override, budget and initial trajectory. Include the earlier flock-only control for the full two hours. Measure the fraction of changed actions and pair availability. Keep failures.
- Primary endpoint is adapted minus static absolute Einstein radius error on wide sources, with flux and width profiled out and only second-stage observations used. Average paired differences by start and report 10,000 bootstrap resamples. Retain edge fits and report their frequency. Secondary checks use the old fixed-width fit, matched sources, full-flight scoring and geometry. A gain must survive a matched availability check and cannot justify a general claim from a single lens.
- The whole array may be used in the offline estimator after flight. It must never send anything back to the policy. These are analytical pilots, with no changes to earlier learned weights.

## Amendment after 132 · Diagnostic only

The first held comparison was inconclusive and 13 of 128 adaptive wide-source fits were flagged. Keep that endpoint intact. Hold the trajectories and the first-stage noise fixed. On the 1.35 case only, compare static and adaptive post-update fits on 16 additional paired measurement streams per start. Enlarge the width grid to 0.4–2.2. Do not exclude any flags. This examines conditional measurement noise on the same trajectories, not independent controller validation.

## After 133–135 · New target-swap experiment

Sixteen new noise draws on the old paths favor the local update. Require replication with entirely fresh initial states and first-stage measurements. Use 74000–74127 and two equally weighted targets at 0.547 and 0.731 arcsec, width 1.35, one first-stage stream per target and 16 new matched held-stage draws. Preserve the same prior, actuator and guidance weights. Fit widths 0.4–2.2. Use the same first-stage random variates across the two targets to isolate sky effects.

For each release, steer with the correct target, steer with that same agent's evidence from the other target in a counterfactual run, or leave weights unchanged. Score all three on the same true held-stage target. Average the two target errors before paired resampling by start. Require both adaptive-minus-static and adaptive-minus-swapped intervals to exclude zero on the negative side before calling the update target-specific evidence. Use Bonferroni 97.5% two-sided intervals for these two contrasts. Retain flags. Do not retune. The swap is a negative control, never an onboard input.
