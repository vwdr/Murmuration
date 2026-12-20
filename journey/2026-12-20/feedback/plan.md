# 20 December 2026 · S1 feedback protocol

098 reproduces the old failure. Reserve seed 63000 trial 126 for development. No controller sees future errors. Compare coast, initial trim, periodic perfect-state feedback, periodic navigation feedback and navigation feedback triggered by predicted single-arm offset reaching 0.18 m. Use identical velocity releases (0.1 mm/s one sigma per axis) for the replay and seed 64000 with 128 fresh draws. Run a second set with 3x sensor noise and a third with an unmodeled bearing bias. Compare paired single-arm RMS over periods 2–5. Also record cumulative delta-v, smallest sampled separation, lost 5-minute windows under a 0.25 m single-arm threshold, innovation consistency, state errors and coverage. The threshold is a geometry proxy. The estimator receives known chief motion, commanded impulses, range, range rate and two LOS components. Use J2 throughout. Verify control timing, covariance, limits, reference drift and seed matching. Do not tune on the fresh draws.

## Before the fresh sweep

099 development result motivated tracking command count and windows. Freeze the controller as implemented. Compare all three sensor conditions on the same 128 fresh draws, with sensor and execution stream 64001. Bias condition adds 300 microradians to the first tangent channel at nominal noise. A 300 s window passes if its sampled or interpolated absolute projection stays below 0.25 m. Also charge every commanded impulse within a window as a lost window in a separate statistic. This is a conservative operational assumption. Report the effects of both definitions.

## Amendment after 100

Coverage near 20% with constant bias is unacceptable even though geometry remains good. Fit both tangent channel offsets with two static states. Use 64 new release vectors (65000), independently drawn two-component biases with 300 microradian standard deviation (65002), matched noise stream 65001. Compare both filters with constant bias and after reversing both offsets halfway through orbit 3. No online reset or knowledge of the reversal. Keep the same controller. Evaluate six-state marginal coverage and NEES for comparability.

## After 101 · Change detection test

Use a rolling sum of four pre-update normalized innovations squared. Under independent calibrated Gaussian residuals, compare against the 0.99999 quantile with 16 degrees of freedom. This is a heuristic under model mismatch. On crossing, inflate the offset block by (600 microradians)^2 and clear the window. Compare static augmentation and detection on a new set of 64 matched draws (66000 release, 66001 measurement/execution, 66002 initial offsets). Use either constant bias or an independent replacement from 66003 at a per-trial random measurement epoch in periods 2–4 (66004). Score coverage, alarms before change, time to first detection, missed changes and path RMS. The detector receives no change time.
