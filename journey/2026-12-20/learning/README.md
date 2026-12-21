# Engineering journal · 20 December 2026

All times Eastern. The numbered .cast files are timed terminal recordings. Replay with asciinema play. [Experiment report](../../../evidence/learning/README.md)

## 20:21–20:23 · 139–140 · Radius fit at the grid limit

Reproduced the four archived means from release 74087. At 0.731 arcsec the eight local expected radii ranged from 0.656 to 0.732. In the adaptive flight the third of sixteen draws hit 0.900 arcsec. That one draw accounts for 10.56 mas of the 16.77 mas mean. Median error was 4.55 mas against 6.35 static. Repeating the measurement 256 times on those same paths gave 8.90 adaptive against 9.73 static. Keep the edge fit and label this a conditional diagnostic. We have no evidence for deleting a trial. The smaller source also reversed ordering on the fresh draws.

![Archived errors](../../../evidence/learning/Failure.png)

## 20:25–20:27 · 141–145 · Learning and a reporting failure

Trained three matched seeds. Replayed the three analytical branches bit for bit in tests. All 55 tests passed. The first reporting process aborted with status −6 before buffered output appeared. Recording 144 preserves the failure. Setting the noninteractive Agg backend and running unbuffered completed the same analysis in 145. There was no traceback to establish the cause. No trajectories were rerun or excluded.

## 20:28 · 146–147 · Largest RL setback

Release 77025 had the largest warm minus imitation error averaged over policies, +1.774 mas. Seed 11 increased from 11.575 to 13.564 mas. The fifth draw rose from 31.43 to 43.08 mas, while the seventh fell from 12.52 to 8.46 mas. The mean final distance between corresponding vehicles was 38.0 m. This example was selected after evaluation. The [replay](../../../evidence/learning/77025.mp4) decoded successfully.

![Final frame](../../../evidence/learning/77025.png)

## 20:28 · 148 · Fallback went in the wrong direction

On exact templates, mixing with uniform probabilities made already conservative predictions less informative. Keep the raw analytical reference. Next isolate the reward from the inference rule by comparing raw and tempered inputs under the same training schedules, then compare local sensitivity against incremental information given past exposures. Freeze new starts and unseen source shapes first.
