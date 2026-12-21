# Engineering journal · 21 December 2026

[Results](../../../evidence/planning/README.md) · [Plan](plan.md) · [Deployment follow-up](compact.md)

## Workspace

The previous project directory no longer existed. Located the moved Murmuration checkout at fc487c0 and verified the private origin. A journal directory creation failed with Operation not permitted. The shell errors preceded the recorder. Worked in an isolated clone of that checkout and left the user's source tree intact.

## 179–187 · Planning and imaging

The prediction horizon doubled without a clear radius benefit. Central coordinate ascent improved its score but yielded less accurate reconstructions. A blind coast violated 100 m in the encounter test. [Clearance record](../../../evidence/planning/Encounter.png). The replay verified every projected mesh vertex stayed in the viewport and all three final reconstructions matched the saved maps. FFmpeg decoded the preview.

## 188–190 · Weak images

[Initial reconstruction](../../../evidence/planning/Aperture.png) barely resolved the larger ring despite a useful template radius fit. The [diagnostic](../../../evidence/planning/Spacing.png) showed contributions from both noise and sampling geometry. A new paired deployment test reduced normalized image error, with less clearance and some lost survey samples. [First fresh start](../../../evidence/planning/Deployment.png). Retain the failure. No candidate was selected using these images.

## 191–194 · Code checks

[Lint recording](191-lint.cast) identified 11 references or assignments in existing loops whose values crossed iterations. Made the previous position and pending forecast explicit. [Second lint pass](193-lint.cast) succeeded. The [final suite](194-suite.cast) passed 81 tests. Preserve the original failed check alongside the clean rerun.
