# Murmuration research checklist

Updated 22 December 2026. A check means the listed experiment ran and has evidence. Keep failed runs under journey. For each new result record the prior reference, proposed change, units, assumptions, baseline, held-out test and a counterexample. Describe a method as new to this project until a literature review establishes priority.

## Next planning experiment

- [x] [Compare one burn, two burns and centralized coordinate search](evidence/planning/README.md). Integrate post-survey rigid-body motion. Check independent proximity sensing and image error.
- [ ] Test whether local policies can create short projected baselines from identical releases. Account for maneuver cost, clearance, survey losses and delay.
- [ ] Compare longer centralized horizons, persistent link recovery and an independently validated attitude model.

## Completed measurements

- [x] [Flocking and learning](evidence/round2/README.md) · Compare a local utility-gradient expert, imitation, warm-start RL, scratch RL and rotating geometry on matched starts. Preserve close passes.
- [x] [Eight-spacecraft sensor model](evidence/flight/README.md) · Project 28 pairs, estimate lens radius and measure phase recovery with a simulated reference.
- [x] [Finite integration](evidence/guidance/integration.csv) · Compare 15 and 90 s windows at matched thermal noise.
- [x] [Guidance](journey/2026-12-20/guidance/README.md) · Test thrust loss after each command and delayed group shutdown. Preserve the 30-minute predictor failure.
- [x] [STARI design benchmark](evidence/stari/README.md) · Check five analytical baseline envelopes and compare two independent numerical implementations.
- [x] [Velocity sensitivity](evidence/stari/dispersion.csv) · Fit one orbit and score four later orbits. Save the largest adverse case.
- [x] [Replay](evidence/stari/preview.mp4) · Six views with time, physical units and signed image intensities. Separate actual flight geometry from illustrative meshes.

## S1 feedback · [Measurements and limitations](evidence/feedback/README.md)

- [x] Freeze the open-loop S1 results. Reproduce trial 126 at 0.1 mm/s before selecting controller gains. Keep this trial for development only.
- [x] Implement relative navigation with timestamped range, range rate and bearing measurements. Derive noise from a named sensor study or label a sweep hypothetical. Measure bias, normalized errors and filter consistency against hidden truth.
- [x] Compare no trim, one trim, perfect-state feedback and estimated-state feedback on new draws. Include minimum impulse, thrust direction, actuation delay and saturation. Score path RMS, threshold time, separation, impulse cost and missed observing windows. Publish all seeds.
- [x] [Detect unannounced calibration changes](evidence/feedback/change.csv) and record missed changes. Treat impulses as ideal velocity jumps with a quantized magnitude, directional errors and a delay.

## Next experiment · Do fewer maneuvers produce more usable data?

- [ ] Model finite burns, attitude settling and partial exposure loss. Vary the timing of the first exposure. Compare equal delta-v budgets and score integrated usable time and path error together.
- [ ] Test slow drift, dropout and alert deadlines on fresh trajectories. Report coverage restricted to the period after the fault. Reserve the five missed changes for development only.
- [ ] Cross-check STK. First match the two-body reference and J2-only runs from identical initial states. Save STK version, coordinate convention, constants, step controls and residuals. Then add perturbations individually. Compare against the Python solver envelopes before drawing conclusions.
- [ ] Reconcile mean versus osculating elements with the paper. Validate the equivalent-delay convention and implement Sun, Earth limb and target availability gates before estimating optical observation time.

## Instrument and flock research

- [ ] Add spacecraft attitude, optical pointing jitter, beacon acquisition, fast steering and single-mode fiber coupling. Verify against optical limits and measured component curves. Keep optical beam transfer separate from millimeter-wave correlation.
- [ ] Test a multi-burn distributed planner against the centralized safety filter with identical constraints. Evaluate single-fault escape at arbitrary times over an orbit. Include message loss.
- [x] [Test local radius sensitivity](evidence/local/README.md) with the bird utility, drift penalty and maneuver cost. Compare geometry, science, spacing and alignment variants. Replicate the equal-fuel comparison and check common visibility masks.
- [x] [Local evidence update](evidence/adaptive/README.md) · Fit width and flux with radius. Enforce the time boundary, run a swapped-target control and preserve the inconclusive first comparison.
- [x] [Replay 74087](journey/2026-12-20/learning/README.md) and test entropy fallback and on-grid calibration on independent starts.
- [x] [Learn local science steering](evidence/learning/README.md) with imitation, warm RL and scratch RL on matched starts. Keep the adverse 77025 replay.
- [ ] Separate raw and tempered learner inputs with a matched reward. Challenge the controller with unseen source shapes, offsets, orientations and correlated sensor error.
- [x] [Compare local Fourier memory with raw, frozen and rotated controls](evidence/memory/README.md). Measure grid sensitivity and radius recovery.
- [x] [Local Fisher study](evidence/fisher/README.md) · Cross radius, orientation, navigation noise and packet loss. Compare matched derivatives, raw, Fourier memory, imitation and local RL.
- [x] [Communication and pointing pilot](evidence/network/README.md) · Predict link persistence, coast under receiver outage, share one-hop records, compare mixed-outage RL, integrate small-angle pointing and cross-check J2 with DOP853.
- [ ] Test recovery and range changes, independent proximity sensing, unseen link dynamics and full attitude coupling. Include an ideal-pointing control. Validate maneuver value against independent postflight noise and vary flux, morphology and orientation jointly. Preserve the wide-source reversal at 0.731 arcsec. Track executed utility after overrides and connectivity over time.
- [ ] Extend the matched comparison of imitation, warm-start RL, scratch RL and classical planning on withheld targets. Count unsafe attempts and supervisor interventions. Report uncertainty across starts and training seeds.
- [ ] Fit asymmetric lensed sources and mismatched profiles. Test radius bias and reconstruction residuals against a fixed array. Treat kilonova photometry as a separate target model requiring its own passbands and validation.
- [ ] Verify the live macOS window. For Unity, verify coordinate handedness, baseline and signed delay on every exported frame before adding an independent camera.

## Aperture study · 2026-12-21

- [x] [Test conjugate-aware Fourier diversity against radial steering](evidence/aperture/README.md).
- [x] Train with reconstruction returns and compare against imitation on common releases.
- [x] Compare both directions of a target switch against staying on target.
- [x] Implement receding-horizon centralized search over four joint burns.
- [ ] Demonstrate autonomous specialization. Both sources selected short in the first experiment.
- [ ] Compare mixed baselines at controlled signal level and test independent learner seeds.
- [ ] Run independent STK exports through stk_compare.py. Analytic and DOP853 checks passed.

## Role selection · 2026-12-21

- [x] [Test individual credit, role shuffling, mixed apertures and equal RMS correlated signal](evidence/roles/README.md).
- [x] [Test one-hop gain exchange, all-short fallback and bid blackout on fresh releases](evidence/bids/README.md).

- [x] [Repeat training observations and compare uncertainty gating with count-matched random selection](evidence/risk/README.md).
- [x] [Test measured local visibility power and interleaved consistency on fresh releases](evidence/visibility/README.md).
- [x] [Track physical pairs and permute power within each receiver and integration](evidence/pairs/README.md).
- [x] [Freeze flights and isolate sampling, noise and inverse-model error](evidence/imaging/README.md).
- [x] [Test independent synthetic photometry and noise-scaled ridge on fresh skies](journey/2026-12-22/inverse/README.md).
- [x] Compare positive CLEAN, relative entropy and ridge on two propagated deployments. Check Fourier operators against DUCC.
- [x] Recover or regenerate the trial archive, record the CLEAN failure and check the rounded means.
- [x] Cross brightness with morphology and supply the same photometry to CLEAN.
- [ ] Check end-to-end external deconvolution and verify release feasibility before resuming guidance.
- [x] [Compare time-block selection with fixed ridge and entropy](journey/2026-12-22/inverse/README.md). No clear improvement over fixed entropy.
- [x] Repeat on unseen morphologies with calibration uncertainty before considering a new scientific reward.
- [x] [Compare arcs, binary and jet skies under correlated station errors](journey/2026-12-22/reliability/README.md). Test multiscale restoration and bootstrap coverage. Cross-check entropy against eht-imaging operators.
- [ ] Test entropy uncertainty and model bias from missing frequencies on independent sky families. Keep controller weights frozen.
- [x] [Measure entropy bias and variance, construct invisible sky pairs and check restoration](journey/2026-12-22/missing/README.md).
- [x] Compare single-vehicle counterfactual forecasts with realized MSE, coast and a uniform prior.
- [x] Test local-only forecasts, fuel penalties and a coast margin on fresh releases before training.
- [x] [Audit one-hop overlap, scientific thresholds, collective error and bid convergence](journey/2026-12-22/utility/README.md).
- [ ] Compare science and overlap under matched propellant, update links within rounds, and estimate marginal peer value. Keep learned weights frozen.
