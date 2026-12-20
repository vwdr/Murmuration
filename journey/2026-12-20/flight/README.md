# 20 December 2026 · Session 3 · Observing as one array

**15:10–15:19 Eastern** · [Flight preview](../../../evidence/flight/preview.mp4) · [Replay guide](../../../evidence/flight/README.md)

## 15:10 · Scope and architecture

Keep the existing Python solver and trained survey checkpoints frozen. An external viewer must never steer the flight or fabricate the target. I chose one two-hour run (survey11, start 40000) and made every view read the same trajectory. Between control steps I interpolate the endpoints with their inertial velocities. The midpoint and both endpoints feed a Simpson average for each measurement. That midpoint uses a cubic trajectory, a small difference from the earlier straight-line exposure approximation.

A processor query via sysctl was denied. Recording 039 captures the portable Python alternative. No Blender, Unity or .NET executable was found in the checked locations. I used a procedural mesh and Python camera transforms with an optional depth rasterizer. Recordings 040–045 show telemetry, sphere and vehicle checks. No new dependencies were installed.

## 15:14 · First visual failure

![First composition before fixes](first-render.png)

Recording 046 shows successful rendering, but inspection revealed two problems. The fleet projection put a vehicle against the lower information strip and an unavailable font glyph obscured the angular unit. The first automated bounds test (047) also found a solar wing at y=825 when the footer starts at 792. I reduced camera roll, changed framing and used plain arcsec labels. Checks 048–049 projected every model vertex at every exposure time for the three default cameras. These bounds do not constrain manual zoom. The initial five-view movie was 46 seconds (050–051).

## 15:16 · Demonstrate loss and recovery

A lost signal and a corrected signal should use the same noisy science data. In calibration.py, the off-diagonal reference visibility of a pair is proportional to the product of one complex gain and the conjugate of the other. I fill a Hermitian matrix, recover the dominant eigenvector and normalize each entry to unit magnitude. The common phase is unobservable but cancels in every pair. The estimator receives only reference measurements. The ground truth is reserved for simulation and evaluation.

**Stress test** · Record 053. Frozen survey11, survey22 and survey33 each flew 16 new starts (50000–50015). There are 48 flights but only 16 distinct initial states. Each flight yielded three matched measurement conditions.

| Measurement condition | Residual phase coherence | Map cosine |
| --- | ---: | ---: |
| 50 µm residual RMS | 94.36% | 0.3668 |
| 500 µm residual RMS | 1.67% | −0.0013 |
| 500 µm, corrected from reference | 99.32% | 0.3691 |

Map cosine improved in 48 of 48 paired comparisons against the high-error case. This is a controlled recovery result. It assumes a simultaneous point reference with the same station phases, stable offsets over each 90-second exposure, a complete pair graph, equal noise and no signal loss within an exposure. It does not solve reference acquisition, independent clock drift, within-exposure decorrelation or practical phase transfer. The revised 52-second movie contains 1,040 decoded frames (052 and 054). The preview and desktop render share the same science data.

## 15:17 · Viewer and interchange

Records 055–059 cover automated control tests, encoding, the coordinate transform, 22 passing tests and a byte-identical JSON export through the launcher. The CSV retains pair distances and maps +Z to +Y for a future left-handed viewer. No Unity build was attempted.

## 15:18 · Window registration failure

Recording 060 ended with signal 6 while trying to create the native window. A minimal empty macOS figure in 061 failed during AppKit application registration. The failure persisted without any telescope code. I added offline frame export. The first fallback failed because status is a read-only zsh variable (062). Renaming it player_rc fixed the launcher (065). I checked the result against the saved recovery image byte for byte. An offscreen player render succeeded (063), and the full suite passed again (064). Interactive use in a live desktop window is still unverified.

## Notebook exercise

At 1.3 mm wavelength, 0.5 mm of path error is about 138° of phase. Two stations contribute to one baseline. With independent Gaussian station errors, the baseline variance doubles. The expected residual phasor magnitude in the infinite-sample limit is exp[−(2πσ/λ)²]. Compare its value for 50 and 500 µm with the finite-sample table above. A nearly random finite set of phasors can have a nonzero average. This is why the measured high-error percentage is not exactly zero.
