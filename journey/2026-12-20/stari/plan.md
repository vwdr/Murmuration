# 20 December 2026 · Orbit design experiment

Freeze the eight-vehicle policy. Reproduce Rizza et al. Eq. 9 and Table 3 in a separate two-vehicle orbit. Check two-body extrema and projected path. Then include J2. Test whether one initial differential velocity fitted to the first orbital period reduces RMS path error over the next four periods, with no further thrust. Compare the same five starts. Report baseline excursions and the cost of the trim even if it performs poorly. Use both the single-arm projection and twice that for a hypothetical reflected symmetric arm. Independently re-integrate the largest formation. No optical throughput or full mission duty-cycle claim.

## Follow-up after 089

Use the S1 solution without retuning. Inject paired zero-mean Gaussian inertial velocity errors on the deputy after the nominal or trimmed initialization. Use 128 common vectors with per-axis scales 0.001, 0.01, 0.03 and 0.1 mm/s, chosen as a sensitivity sweep. Count wins on RMS path, and retain the worst regression. These are hypothetical injection dispersions. They are distinct from STARI navigation or actuator specifications.
