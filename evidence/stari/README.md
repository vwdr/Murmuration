# STARI geometry benchmark · 20 December 2026

[Journal and failures](../../journey/2026-12-20/stari/README.md) · [Checklist](../../CHECKLIST.md) · [Full measurements](geometry.csv) · [S1 time history](S1.csv) · [Perturbed releases](dispersion.csv)

![Single-arm offset for nominal and adverse releases](Alignment.png)

The shaded orbit is used to design one velocity change on the nominal release. Both cases use that same change. The lower graph shows the largest increase in RMS across the sweep. Note the different vertical scales.

## Sources and scope

[Rizza, Foss, Monnier, Cutler and D’Amico, Space Interferometry Formation Design using Relative Orbital Elements](https://slab.stanford.edu/sites/g/files/sbiybj25201/files/media/file/ieee_stari_trajectory_design-17.pdf), equations 2 and 9 and Tables 2–3, provide the reference geometry. The [Michigan and Stanford team description](https://slab.stanford.edu/projects/stari) describes the division of work. The [2026 optical mission preprint](https://arxiv.org/abs/2611.13072) describes beam relay and fiber injection. This benchmark follows the trajectory paper's configuration. No flight telemetry is used.

We choose inertial node and chief argument of latitude zero, a circular 6,878 km semimajor axis, inclination 97.402°, and a fixed synthetic target halfway between initial along-track and normal. The deputy has equal semimajor axis and inclination. For length L we set ΔΩ = L/(a sin i) and Δu = L/a − ΔΩ cos i. These are **osculating** initial elements. The paper also treats mean-element effects. That distinction matters under J2.

In the linear circular limit, the relative position in rotating coordinates is (0, L, −L cos u). Its projection along the chosen inertial target vanishes. Thus the range sweeps from L to √2 L. The paper's quoted 120.71 m for S1 is the midpoint of those extrema. The code measures extrema directly.

| Case | Two-body extrema (m) | J2 RMS (cm) | Trimmed RMS (cm) |
|---|---:|---:|---:|
| S1 | 100–141.42 | 26.10 | 20.19 |
| S2 | 70–98.99 | 18.27 | 14.14 |
| S3 | 50–70.71 | 13.04 | 10.10 |
| S4 | 30–42.43 | 7.82 | 6.06 |
| S5 | 10–14.14 | 2.61 | 2.02 |

RMS is over periods 2–5 for the signed single-arm path p = (r_deputy − r_chief) · star. The extra column in geometry.csv checks |2p| < 0.5 m for a hypothetical mirror-symmetric third vehicle. It is a diagnostic only. The two-body orbital equations, scalar path proxy and sample fraction cannot establish fiber coupling, phase lock or observing duty cycle. The eight-spacecraft 100 m keep-out criterion is specific to that other array.

## Reproduce

From the project root with requirements installed, run the following in order.

```sh
python stari.py
python dispersion.py
python stari_plot.py
python -m unittest discover -v
python flight.py --movie runs/stari/Murmuration.mp4
```

The final command renders the separate eight-spacecraft millimeter-wave experiment. The first three write the optical benchmark under runs/stari. The 150 kg mass entry is an unused state slot during coast. No STARI bus mass, finite thrust or propellant inference is made.

## Independent orbit checks

[Untrimmed J2](J2.zip) · [With trim](trim.zip) · [STK format reference](https://help.agi.com/odtk/content/stk/example_ephemeris2.htm)

Each archive contains M01 (chief) and M02 (deputy), 3,601 time-tagged states each. Positions are meters, velocities m/s, epoch synthetic 20 Dec 2026 12:00 UTC, ideal fixed inertial axes assigned J2000. For a propagation check initialize from the first row only. Set μ = 3.986004418 × 10¹⁴ m³/s², reference radius 6,378,137 m, J2 = 0.00108262668, fixed polar axis and no other forces. Compare at the supplied elapsed seconds. Importing all samples for playback alone cannot cross-validate dynamics. STK has not been run.
