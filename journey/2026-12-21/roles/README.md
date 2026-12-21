# 2026-12-21 · Credit assignment

- 16:29 ET · [215](215-roles.cast) failed on the first conversion from meters to wavelengths. I missed the instrument import. Added it, passed [216](216-lint.cast) and reran from the initial releases. [Frame](Import.png) and [video](Import.mp4) are renderings of the recorded terminal transcript with extended holds.
- 16:30 · [217](217-flight.cast) and [219](219-audit.cast) showed mixed roles, with worse average reconstruction than all short. No detectable advantage over shuffled assignments. The experiment used one frozen steering checkpoint.
- 16:31 · [221](221-reference.cast) found better assignments with hindsight. On release 98016 for the 0.420 arcsec source, the local policy chose vehicle 1. The hindsight reference chose vehicle 5. Its rescore uses separate noise from its selection step. [Simulated flight](../../../evidence/roles/Roles.mp4) · [Frame](../../../evidence/roles/Roles.png).
- [224](224-suite.cast) passed 89 tests including uniform-role equivalence, missing packets and noise draw indexing. [225](225-video.cast) decoded the master and [226](226-lint.cast) checked the new scripts.
- The first workspace lookup used an expired helper. Restored the correct Murmuration checkout before flight recording began. No source changes came from that lookup.
