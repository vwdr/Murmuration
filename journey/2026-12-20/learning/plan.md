# Session 9 · 20 December 2026

1. Reproduce archived 74087 per noise draw. Test whether the harm is spread across the draws, whether local model preferences point to the wrong radius and whether fresh noise reproduces the harm. Keep development separate.
2. Compare static, adaptive and uncertainty-tempered analytical steering. Test a shared neighbor network trained by imitation, then local policy gradients with and without imitation. Use fixed burn opportunities, actuator cap, local emergency and identical first 48 minutes. A learning failure remains evidence.
3. Evaluate on new starts using matched held-stage measurements and the existing interferometric joint fit. Report per-start results, controller seeds, flags, fuel, interventions and separation. Do not select the winner on an imitation metric.

## After 139 · Locked learning comparison

The archived wide-ring mean was dominated by an edge fit. Keep every failure. Test an analytical fallback that shrinks weights toward uniform by the normalized entropy of the five radius probabilities. It is a heuristic, not calibrated risk. Learn that expert with a shared message network, then fine-tune via per-telescope stochastic policy gradients. Include scratch RL. Do not use fitted accuracy, hidden labels or fleet reward in the actor.

Training starts 75000–75127, alternating 0.547 and 0.731 arcsec, width 1.35. Evaluate imitation agreement on 76000–76015. Freeze learner seeds 11,22,33. Primary endpoint on 77000–77047 is warm RL minus imitation-only absolute radius error for the 0.731 arcsec source with 1.35 width, after the update, averaging eight new noise draws and the three policy seeds inside each start. Secondary comparisons include static, untempered, tempered and scratch. Use the 0.4–2.2 width grid. Bootstrap complete starts. Require no safety breaches and equal fuel for promotion. This is a small pilot with shared physics and a known target family.
