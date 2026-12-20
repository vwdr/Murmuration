# Changing baselines · 20 December 2026

[Six views](observatory.mp4) · [Fault replay](Coast.mp4) · [Lab record](../../journey/2026-12-20/guidance/README.md) · [STK export](STK-trajectories.zip)

From the project root with its Python dependencies installed, use the committed checkpoints. Files in runs with matching weight names take priority. The movies require FFmpeg.

```sh
mkdir -p runs/guidance
python -m unittest discover -v
python guidance_study.py
python coast_case.py
python horizon.py
python extension_study.py
python contingency.py
python verify_response.py
python correlator.py
python coast_film.py
python flight.py --movie runs/guidance/Observatory.mp4
for name in survey22 guard-survey22 long-survey22
do
    python ephemeris.py --seed 60015 --policy "$name" --out "runs/guidance/trajectories/$name"
done
```

The CSVs in this folder preserve the run. New runs write to runs/guidance. A start is an initial state seed. The suffix on a policy is a training seed. All distances are meters. Guard and long apply 30 and 60 minutes of predicted coasting respectively.

| File | What a row measures |
|---|---|
| [coast.csv](coast.csv) | Normal flight and 30-minute fault minima on starts 60000–60015 |
| [extension.csv](extension.csv) | Same controllers and starts, longer fault assessment |
| [fresh.csv](fresh.csv) | New starts 61000–61015, both horizons. Slack measures shortfall from the linearized 125 m planning constraint. Fuel is total fleet grams. Saturation is the fraction of vehicle commands above 99.99% of the limit. |
| [all_response.csv](all_response.csv) | Starts 62000–62015. Each row summarizes 640 failure branches. The failed ID and cut number identify the worst branch, indexed from one. Multiply cut by 90 for elapsed seconds. A delay of 3600 means no early shutdown. |
| [integration.csv](integration.csv) | Integration window per controller and start. Loss values are fractional reductions in point-source amplitude. |

The ZIP contains three nominal trajectories for start 60015, eight files apiece. Each has 81 Earth-centered states in meters and meters per second at 90 s intervals. We assign the ideal inertial axes to J2000 and use a synthetic epoch of 20 December 2026 at 12:00 UTC. These files carry no thrust history or mass. To reproduce the depicted coast, start from row 68 (elapsed 6030 s) and propagate separately with Earth point gravity and J2 only. Interpolating the remainder follows the powered plan. The Python numeric round trip was tested. Import and independent propagation in STK remain open.
