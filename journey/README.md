# Engineering journal · 20 December 2026

[20 December 2026 · Session 8 — local scientific feedback and the target-swap test](2026-12-20/adaptive/README.md)

[20 December 2026 · Session 7 — local science utility and replication](2026-12-20/local/README.md)

[20 December 2026 · Session 6 — noisy feedback and missed sensor changes](2026-12-20/feedback/README.md)

[20 December 2026 · Session 5 — STARI geometry, velocity sensitivity and orbital replay](2026-12-20/stari/README.md)

[20 December 2026 · Session 4 — thrust loss, guidance, signal averaging and replay](2026-12-20/guidance/README.md)

[20 December 2026 · Session 3 — flight views, phase recovery and native window failure](2026-12-20/flight/README.md)

[20 December 2026 · Session 2 — matched RL, failed close approach, lens measurement and model mismatch](2026-12-20/README.md)

## Session 1 · Initial simulator

Keep failures here, separate from validated results. For future work, run a named command with e.g. `python record.py 019-name python -u test_sim.py`. Each .cast is a timestamped terminal output recording (asciicast v2). Read as text or use asciinema play. Preserve the failed run before rerunning. Include the model, seed, symptom, mechanism, change and verification. Use a saved simulation frame or trajectory replay for behavior failures. Avoid capturing unrelated windows, credentials or private team materials.

## 00 · Wrong first deliverable

The original browser demo used a shared maneuver table, normalized motion and an invented ring. Archived the demo intact in archive/browser. The old and new scores are incommensurate. The original CLI could not reach GitHub, root-level Git initialization was denied and browser preview was blocked. Those events predate recording. The nested checkout and authenticated connector enabled private synchronization.

## 01 · Environment confusion

Early discovery probes found no Tk bindings in system Python, no NumPy in Python 3.12, and no environment under the guessed env/bin path. The bird project lived directly in Documents. Some shell glob and directory probes missed, and the first font scan reported an unwritable cache. These initial probes were unrecorded. Recordings 001–003 show the dependency failures and recovery. The first subprocess used system Python, then another interpreter without Torch because invoking the recorder with a particular Python does not set PATH for its child. Exported the existing scientific environment's bin path, disabled bytecode writes there and redirected plotting caches. No changes were made to the bird project.

## 02 · Mask mistaken for velocity

004 passed a dynamics-only smoke check. 005 failed on the first imitation update. The observation had seven entries. Slicing from index 3 to the end included the visibility mask. Changed the velocity slice to 3:6 and added shape, rotation, permutation and missing-neighbor tests. 006 completed all six RL runs. 008 and 018 show numerical checks.

## 03 · Better formation, worse observation

007 records the 16-start pilot. Imitation plus formation RL reduced movement enough to suppress new measurements. Average map cosine was 0.148 against drift's 0.289. Drift passed inside the experimental keep-out distance on start 20004. The image below shows the time history. Red marks the threshold. A threshold crossing does not imply physical contact.

![Pilot clearance incident](clearance.png)

Recreate the time recording with `python replay.py --seed 20004 --models expert drift --out runs/incident.gif`. 011 was the first replay, 014 and 017 use the corrected grid. The original pilot used 160 pixels. The flight is unchanged.

## 04 · Failed validation grid

009 trained with a coverage bonus. 010 stopped before scoring the new comparison. Drift start 30000 exceeded the image grid's spatial Nyquist limit. 012 checks every model and finds a 2,804 m projected component requiring at least 170 pixels under the guard. Raised the common resolution from 160 to 224, preserving field and sampling-cell size. No starts were discarded. 013 covers the complete comparison. 015 rechecks closest passes at 5 seconds. 016 renders the paired view.

## 05 · Remaining defect

Cold RL violated the 100 m threshold on start 30012 for all three seeds. Drift violated it on two starts. The survey reward improved images at higher fuel cost and lower margins. The closest survey run was survey22, start 30024 (recording 015). No safety guarantee follows. Before promoting a controller, test noisy sensing, actuator constraints, held-out skies and stronger analytical surveying baselines. Do not judge success from cumulative utility alone.

## 29 December 2026 · Can the highest bid pick the most useful burn?

Run `python utility_top_bid.py` from the project root with NumPy and Matplotlib.
It writes ranking.csv and figure4.png in the working directory. This is a retrospective
analysis of [archived commands](../evidence/utility/), with no controller changes.

The first eligibility check failed. One scene offered just one positive bid.
It belongs in the count of 259 harmful proposals out of 700, but provides no ranking
choice. Requiring two or more leaves 143 scenes. The corrected table matches all
143 archived comparisons. Top bids picked a best burn in 25.2% of these scenes
versus 22.9% for a uniform draw. Tied top scores share credit.

For the image error contrasts, average scenes within each of 24 releases before
resampling releases. Withdrawing the top bid cost 1.37 (μJy/pixel)² more on average
than withdrawing a uniform positive bid (95% interval −4.66 to 7.26). The interval
includes zero. The withdrawal includes the guard response. In 21 of the 33 losses
against coasting, the guided flight had no override. Test the information available
to each bidder on identical candidate plans before attributing failures to the guard.
