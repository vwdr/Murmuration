# Engineering journal · 20 December 2026

Eastern time · [Experiment](../../../evidence/memory/README.md) · [Frozen plan](plan.md)

## 20:37–20:38 · Recordings 149–152

The new rule increased coverage at all three grid scales. It failed the radius accuracy criterion. The adverse start was 80051, selected by maximum two-sky mean error increase. For the smaller source the fleet went from 361 to 385 cells and from 4.196 to 5.723 mas error. For the rotated larger source it went from 349 to 381 cells and from 7.406 to 8.634 mas. Neither comparison includes a flagged fit. Check the sensitivity remaining after estimating source width and flux before using coverage as an RL reward.

During staging a shell pattern with a single number in braces failed to expand. The fallback staged the report and the explicit recording paths were added separately. Verified the commit file list. The shell message was outside the experiment recorder.

## 20:39–20:40 · Recordings 153–157

[First frame capture with missing glyph](missing-unit.png) · [Corrected final frame](../../../evidence/memory/80051.png) · [Adverse replay](../../../evidence/memory/80051.mp4)

The first render decoded successfully but the typeface displayed a box in place of the arcsecond symbol. Spelled out the unit, regenerated both videos and inspected the final frame. Cell totals 361 and 385 match the archived row. The full suite passed 60 tests including projection of real nuisance directions in complex data. The .cast files preserve timed terminal output.
