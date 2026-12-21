# 20 December 2026 · Session 7 · Local science utility

Question. Can one shared rule, using only local measurements and a common target prior, form a better instrument than the same flock without the science term?

Use the archived bird project utility and unilateral action stencil as design references. Do not change bird code or checkpoints. Use 68000–68007 for development, 69000–69047 for the paired experiment. Freeze before evaluation. Same 8 initial craft, 20 optional 90 s burn slots, 60 guaranteed 90 s science exposures and per-vehicle impulse allowance. All policies receive the same simulated navigation disturbances. Hold out new radii across a declared prior and score absolute fitted radius error under shared visibility noise. Compare a wrong target, removal of the scientific term, loss of alignment, loss of separation and a frozen imitation-to-RL survey checkpoint. Check separation, cost, isolation, baseline diversity and information separately. No global physical safety guarantee. If geometry changes but the science result does not improve, retain the negative result and test a more faithful source model on new starts.

## After 109–111 · freeze before testing

Development start 68000 breached 100 m. Add the same local emergency override to every active policy. Emergency thrust can consume observing slots. Mask each baseline incident to a burning station. Keep a completely uncontrolled coast as a diagnostic. Add two matched fixed-throttle runs that must select a direction on all planned slots. No preset formation, no centralized intervention. Exclude a scientifically promising controller from promotion if it breaches 100 m. Count all outcomes, including unsafe trials.

Primary comparison is science versus flock on paired starts. Measure absolute Einstein radius error with three hidden radii (0.547, 0.638, 0.731 arcsec), unknown flux 0.15 Jy, 50 micrometer residual station path RMS and matched thermal noise. Average over radii within start. Secondary robustness test scales source widths by 1.35 without refitting width. Controllers see a common nominal 0.64 arcsec radius or a deliberately bad 0.40 reference. Report paired uncertainty by start. The matched cost controls use a restricted candidate set. Check cost equality directly as emergency burns could differ. Audit continuous separation by substep chords. Gains measure proposed action before any override.

## After 112 · source prior amendment

The one-radius objective increased its own score while hurting the actual fit, even under equal fuel. Replace it with expected squared visibility derivative under five candidate radii and two widths using the finite lens renderer. This is a sensitivity proxy. It omits nuisance-parameter projection and correlated phase errors. Freeze the original actuator, flock and scoring model. Compare on starts 70000–70063 against geometry, the original rule, three survey policies and fixed-cost counterparts. Primary endpoint is fixed ensemble minus fixed flock, absolute radius error averaged over three radii then paired by start. Report wide-source degradation separately. The second set has fresh initial states and noise, but shares the benchmark sky family. No deployment claim.

## After 113 · precision check

Retain the failed fixed-cost comparison. On the same 64 starts, draw 24 new thermal and station noise histories for the three matched-profile targets on all three fixed policies. Treat starts as the independent units. This is a measurement-noise sensitivity analysis on existing trajectories. Make no additional controller changes on this cohort. Compare estimated radius errors against Fourier coverage. For a navigation sensitivity test, repeat fixed flock and fixed ensemble with 100 times the nominal position and velocity error, keeping all other streams fixed.

## After 117 · independent replication

The 24-repeat analysis suggested target specialization and a small mean gain for the ensemble. Because this was observed after the initial unfavorable endpoint, freeze a replication. Use 128 new releases 71000–71127, fixed flock versus fixed ensemble, 24 matched thermal and phase draws per target. Primary endpoint is equal-target mean absolute error, paired over releases. Report the original three radii with width 1.0 and a separate 1.35 mismatch stress. Do not combine this set with the earlier cohort or retune the controller. Audit fuel and every pair.
