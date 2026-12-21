# Does local observing history help recover the Einstein radius?

20 December 2026 · [Frozen plan](../../journey/2026-12-20/memory/plan.md) · [Replay](80051.mp4) · [Engineering journal](../../journey/2026-12-20/memory/README.md)

**Keep raw local steering as the reference.** Online memory increased distinct Fourier cells by 28.73 per flight (8.30%, paired 95% interval for the count change 25.67 to 31.82). The primary change in mean absolute radius error was −0.016 mas (−0.184 to +0.147). Exactly 32 of 64 starts improved after averaging the two targets. There is no clear gain in radius recovery.

| History used in steering | Distinct cells | Error at 0.573 arcsec (mas) | Error at 0.707 arcsec (mas) | Combined (mas) | Flags / 1024 |
|---|---:|---:|---:|---:|---:|
| Raw adaptive reference | 346.31 | 5.436 | 6.400 | 5.918 | 7 |
| Frozen after survey | 353.05 | 5.441 | 6.425 | 5.933 | 5 |
| Online | 375.05 | 5.453 | 6.350 | 5.902 | 1 |
| Online with rotated history | 346.92 | 5.438 | 6.401 | 5.919 | 4 |

![Each point represents a release. Positive vertical change means higher error.](Coverage.png)

## How guidance works

The raw controller already uses local science data. The only new steering input is how often each telescope has observed nearby spatial frequencies. Each telescope receives its three nearest partners within 1,450 m. The simulator routes a pair only if both endpoints coast through a scheduled exposure. Start-of-exposure neighbors and noisy endpoint positions determine the midpoint baseline. Memory receives the completed sample at the next navigation tick.

At wavelength 1.3 mm and field width 8 arcsec, one cell spans about 33.5 m of projected baseline. Bilinear weights distribute each sample and its mirrored counterpart across nearby cells. For predicted local density d the telescope multiplies its existing radius sensitivity by 0.5 + 0.5/(1+d). Repeated measurements retain at least half their weight. This is a sampling heuristic. Reducing redundancy can also give up useful signal averaging.

The frozen control stops writing at 48 minutes. The rotated control writes a 90° rotation of every sample. Online and rotated use identical memory algorithms. The raw controller has no density penalty. None receives a fleet map. All four retain the same bird utility, navigation stream, avoidance rules, forecast horizons and fixed burn schedule. The update acts only after the common survey. Tests verify exact survey trajectories and agreement of frozen memory with survey packet routing.

## Measurement and limitations

64 starts × two skies × four policies produced 512 flights. We used width factor 1.15 and rotated only the larger sky by 90°. Steering retains the original template orientation. Postflight fitting knows orientation. These cases deliberately differ in both radius and orientation, so a difference between them cannot isolate rotation. Both still belong to the simulator's point-lens family.

Coverage uses the full flight, true midpoint baselines, nearest cells and one count per conjugate pair. Radius fits use only the post-update stage. Eight matched visibility noise draws per flight include thermal noise and station path residuals. We retain all 4,096 profile fits. The paired bootstrap resamples whole starts 20,000 times. All contrasts beyond online minus raw radius error are exploratory.

Every flight spent 8.81035 g across eight spacecraft. The minimum 5 s replay separation was 161.43 m. Some common survey legs lost exposures, yielding 1,641–1,680 pair measurements over the flight. Every post-update arm retained 1,008 of 1,008. The primary interval failed the advancement criterion regardless of exposure accounting.

## Why count alone may miss useful measurements

Halving the grid spacing gave +50.31 cells and doubling it gave +12.09. Both paired intervals excluded zero. As an independent diagnostic, we stacked the real and imaginary midpoint visibility derivatives and removed the components explained by changes in flux and source width. The remaining radius derivative norm changed by −0.147 (−0.365 to +0.068) in unit-flux model units per arcsecond. This uses true sky parameters after flight and ignores correlated noise. It measures local linear sensitivity. The next test should estimate this quantity from each telescope's own model mixture and accumulated measurements.

## Reproduce

~~~sh
python memory_study.py
python memory_report.py
python memory_diagnostics.py
python memory_movie.py
python -m unittest discover -v
~~~

[All flights](trials.csv) · [All fits in flight row order](fits.npz) · [Bootstrap intervals](contrasts.csv) · [Grid and derivative checks](diagnostics.csv)

The simulation writes trajectories and the 1600 × 900 render under runs/memory. The smaller committed movie uses the same frames. Gold represents raw steering. Blue shows memory. The spacecraft meshes are enlarged 15×. The Fourier plot includes mirrored points and uses kilowavelengths. Cell totals count each mirror pair once.
