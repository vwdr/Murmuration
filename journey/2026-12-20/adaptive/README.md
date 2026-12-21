# 20 December 2026 · Session 8 · Local scientific feedback

[Protocol and follow-ups](plan.md) · [Results and reproduction](../../../evidence/adaptive/README.md) · [3D flight](../../../evidence/adaptive/AdaptiveFlight.mp4)

## 20:05 Eastern · Failure at the information boundary

[124](124-route.cast) failed when a 32-interval history met the existing 80-interval observation schedule. Slice the schedule to the length of the supplied prefix. The rerun in 125 delivered 72 local measurements per agent in the four pilot starts. The cutoff concerns what each agent can know at a decision time. Filling the missing history with future measurements would invalidate the comparison.

## 20:06–20:07 · Test failure and correction

[127](127-tests.cast) showed seven mismatches after I injected an M01 burn and compared the modified schedule with an unmodified reference. All seven incident pairs should be unavailable. I corrected the test to verify both the unchanged prefix and exactly seven masked pairs. 128 passed. 131 passed all 51 tests, including checks that changes to nonincident pairs and later observations do not alter local weights.

## 20:08–20:09 · The first result was inconclusive

129–132 recorded the flight, movie, tests and primary analysis. A 71 m mean trajectory change on the wider source did not establish improved sensing. Only 62 of 128 trials improved. Fitting width jointly reduced error on the wider source but increased it on nominal sources. I retained all edge fits. 133 enlarged the width grid and repeated the measurement noise on existing trajectories. The improved average warrants fresh testing, not replacing the primary result. 134 decoded the full video for a compact preview. 135 independently regenerated all weights using prefix-only trajectories. The mean weight on the larger width moved only from 0.500 to 0.521 across the two widths. Do not interpret the weights as reliable width measurements.

## 20:10–20:12 · What changed when the sky was swapped?

136 used new releases and changed the first-stage sky while holding the onboard rule fixed. Correct-target steering beat both planned controls in the mean. 137 verified all 768 start–target–policy rows, fuel accounting and sample counts. Direct scalar scoring on the first start matched both target errors under large-ring steering to within 2 × 10⁻¹³ mas. This checks the vectorized calculation using the same forward model. It is not an independent physical validation.

[138](138-plot.cast) identifies 74087 as a counterexample. The next experiment should first reproduce its failure, compare actual local weights and assess whether frequent edge fits predict harm. Tune only on prior cohorts. New targets should change orientation, source offset and width, and include correlated navigation errors. Compare the best analytical policy with a distilled policy only after defining a fallback for weak evidence.

![Where correct evidence hurt](../../../evidence/adaptive/Swap.png)
