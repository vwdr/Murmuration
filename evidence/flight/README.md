# Flight replay · 20 December 2026

[Watch the 52-second preview](preview.mp4) · [Journal](../../journey/2026-12-20/flight/README.md) · [Flight samples](positions.csv) · [Calibration trials](calibration.csv)

![Orbital view](view1.png)

## On a Mac

Use Launch.command in the project root. The previous diagnostic comparison is still available in Diagnostics.command. Use the environment instructions in the main README on a new computer. The launcher uses a local Python environment if present. On the original computer it can use the scientific environment from the flock project. If the compiler is available, it builds a small optional C++ depth buffer for opaque triangles. Python owns the scientific model, flight solver, cameras, instrument and controls. Without the helper the renderer uses approximate face sorting.

If macOS cannot open the desktop window, the launcher exports six PNGs in runs/render and writes runs/flight.json. This fallback has been verified. The local test session aborted during AppKit registration even for a blank Matplotlib window. The playback controls were tested offscreen.

| Control | Function |
| --- | --- |
| 1 through 6 | Select one view and turn off automatic camera switching |
| Space | Pause or play |
| Arrow keys | Move one 90-second exposure |
| Drag the mint timeline | Seek to any time |
| Drag in Orbit or Fleet | Rotate the camera |
| Scroll | Zoom the first three views |
| L / N | Toggle pair lines in Fleet / select another exterior spacecraft |
| S / R | Save a PNG under runs / reset |
| Auto / speed button | Toggle automatic switching / cycle time multipliers |

## Reproduce from the root

```sh
python flight.py --model survey11 --seed 40000
python flight.py --frames --export runs/flight.json
python flight.py --movie runs/Murmuration-Flight.mp4
python calibration_study.py
python transfer.py evidence/flight/flight.json.gz runs/positions.csv
python -m unittest discover -v
```

The movie requires FFmpeg with libx264 on PATH. The preview is a smaller encode of the 1600 × 900 master at 20 fps. The movie uses a variable time multiplier and holds the last image. The desktop replay defaults to 120×. Both cover the same two hours. Changing the controller or seed regenerates flight and measurements together. The cameras were framed for the default mission. The numerical field guard rejects baselines outside the Fourier grid.

## Which parts carry physical scale?

1. **Earth orbit.** The Earth direction and nominal angular radius follow the propagated position. The spherical projection, stars, lighting, weather and 3 m dish geometry are illustrations. No ephemeris, attitude controller or deployed hardware specification is implied.
2. **Fleet.** Perspective view of the centered positions, with camera distance following fleet extent. Spacecraft meshes are enlarged 16×. Reported distances are always unscaled 3D values. Mint trails show recent relative motion. The 28 lines represent correlations, not control links or literal beams. The actor uses at most three neighbors.
3. **Tracker.** Virtual zoom camera at M01 tracking M04. It is separate from the +Z science boresight. For equal incident wavefronts from +Z, the arrival time at M04 minus that at M01 is (z01 − z04)/c. Displayed packets are schematic. The simulator assumes nominal geometric delay tracking.
4. **Aperture synthesis.** The 3 arcsecond panels show the point-lens simulation and a signed dirty image, not a deconvolved photograph. East-right and north-up follow the model X and Y axes. The synthetic sky is brightness normalized. Map colors clip outside −0.06 to +0.085 Jy/beam. The radius fit uses only completed low-residual exposures with a fixed source profile and free flux. This is separate from the joint-fit sensitivity study.
5. **Phase comparison.** Hold trajectories and thermal noise fixed. Change only station path RMS from 50 to 500 µm. Thermal noise is independent across pairs. Pair phase errors sharing a station are correlated.
6. **Recovery.** Estimate the phase products from a separate noisy unresolved 0.20 Jy reference, then rotate the same high-error target measurements. The circle shows the latest 28 simulated phase residuals and mean vectors. The percentages accumulate across completed exposures. The radial positions separate colors and do not encode amplitude. Coherence here is the magnitude of the mean residual unit phasor. It is a simulator diagnostic that depends on known injected errors, not an estimate of the probability that the image is correct.

![Phase recovery](view6.png)

## External renderer contract

flight.json.gz contains the compressed JSON export, including 81 state frames, 80 exposure records, 8 spacecraft and 28 pairs. The frame origin is the fleet centroid in Earth-centered inertial meters. Positions and velocities are offsets from the moving centroid. Commands act forward, exposures describe the preceding interval. Pairs are zero-based. Complex samples are [real, imaginary] in Jy, grouped by visibility mode then pair. The line of sight is inertial +Z. Cubic Hermite interpolation uses endpoint position and velocity with 90 s between knots.

positions.csv is a compact derivative for a future Unity scene. The vehicle index is one-based. X, Y, Z are mapped to X, Z, Y in a left-handed, Y-up frame with one distance unit per meter. The target is +Y. Use the offset positions close to the scene origin to preserve precision. Interpolate velocities in the same convention. Do not add the approximately 42 million meter origin in single precision. The data conversion was tested, but no Unity runtime or project was installed.
