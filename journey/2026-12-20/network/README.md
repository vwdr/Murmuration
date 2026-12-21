# Engineering journal · 20 December 2026

Eastern time · [Protocol](plan.md) · [Evidence](../../../evidence/network/README.md)

## 20:55 · 168–169 · Wrong neighbor indexing

The [failed smoke run](168-smoke.cast) tried to index a three-entry neighbor slot axis using spacecraft ID 7. The summary must first select the sender by batch and spacecraft ID, then iterate that sender's slots. Corrected all four packet fields. [Retry](169-index.cast) produced 501, 487 and 580 accepted records. Added regression coverage for ID 7, duplicate endpoint reports and returning a telescope's own data.

## 20:56–20:58 · 170–174 · Two negative results

Sharing changed burst MAE by −0.034 mas with an interval spanning zero. Mixed outage training did not beat clean fine-tuning conclusively. The per-link availability forecasts scored worse than persistence. Retain the simpler reference. DOP853 replay on 36 close-pass records found a maximum 0.3294 mm position discrepancy. The first suite passed 73 tests.

## 20:59–21:00 · 175–178 · Pooled transition check and outage replay

[Separate follow-up](pooling.md) improved burst Brier score over per-ID history but remained close to persistence. On release 88012, the largest average burst setback from sharing, the 0.573 arcsec rotated case worsened from 4.469 to 5.201 mas. No fits were flagged. This adverse example was chosen after evaluation. [Replay](../../../evidence/network/Outage.mp4) asserts M05 received zero packets and executed no thrust over the full 12-minute forced interruption. The video decoded and the recorded frame shows the outage. The final suite passed 74 tests.

![M05 at mission minute 80](../../../evidence/network/Outage.png)

Next compare persistent-link assumptions with a predictor that includes recovery, range changes and noisy ranging during packet loss. Hold out transition rates and fault durations. Test independent collision sensing and full attitude dynamics before making stronger safety claims.
