# Reproduce the survey experiment

Use the environment in the project README. Run from the repository root. All analysis is local. A clean checkout uses the frozen checkpoints. During development, locally trained weights under runs take precedence. To retrain the cold survey actor from scratch use python cold_survey.py. The matching warm training sequence is python learn.py followed by python survey.py. These commands replace the corresponding local training outputs.

## Commands in order

```sh
python -m unittest discover -v
python round2.py
python radius.py
python sensitivity.py
python stress.py
python analysis.py
python joint.py --first
python joint.py
python compare_fits.py
```

The first flight run writes trajectories to runs/round2. All subsequent analysis reads that directory. The checked-in CSVs here record the reference runs. Run python replay.py --models scratch33 survey33 --seed 40020 for interactive playback. For the 3D recording, install FFmpeg with libx264 on PATH and run python incident.py. Find the output under runs/encounter.mp4. To record terminal activity, prefix a command with python record.py and a new unique session name. Use only nonsecret arguments. The recorder captures stdout and stderr and refuses to overwrite previous recordings.

## File guide

| File | Row unit | Use |
| --- | --- | --- |
| flight.csv | Controller × start | Map score, combined fuel in grams, five-second and 90-second clearance checks |
| radius.csv | Flight × radius × phase condition | First fixed-width fit at 10 mas spacing |
| sensitivity.csv | Same | Nominal fit at 1 mas, shift from coarse grid and initial wide-source stress test |
| stress.csv | Same | 10% wider source at 1 mas spacing, while fitting fixed nominal width |
| joint-first.csv | Same × true source width | First joint fit with flags preserved |
| joint.csv | Same × true source width | Profiled fit and matched fixed-width control on the 10 mas grid |

Radius in arcseconds, signed error in milliarcseconds (mas), path standard deviation in micrometers. Width scales multiply both source-plane Gaussian axes. Each row uses the same independent thermal noise draws as its paired counterpart for each start and radius. The phase screen is shared across radii. These are not independent replications. The group statistics take absolute values before averaging errors.

The field of view, normalized lensed flux, source center, orientation, axis ratio and lens family are fixed. The observation test is intentionally narrow. The actor does not see elevation, phase residuals or visibilities and cannot change its actions in response to a poor observation. This experiment tests the consequences of its geometry. It does not yet demonstrate autonomous scientific retargeting.
