# Session 6 · 20 December 2026 · Feedback and calibration faults

[Protocol and amendments](plan.md) · [Methods, references and measurements](../../../evidence/feedback/README.md) · [Replay](../../../evidence/feedback/Feedback.mp4)

**15:53–15:54 Eastern · Reproduction.** 098 matched archived trial 126 before controller design. The one-time trim increased RMS from 2.081 to 2.304 m. In 099, periodic noisy feedback reached 2.49 cm while waiting for predicted misalignment reached 5.92 cm. The triggered case still crossed the geometric threshold during acquisition. The film shows all periods, including the transient omitted from the steady-state score.

**15:55 · A good path can hide bad navigation.** 100 used fresh releases. Median path errors remained small under biased measurements, but periodic filter coverage fell to 19.8% and median delta-v rose to 5.21 mm/s. Under nominal noise its mean NIS was 4.01 and NEES 5.95. The biased NEES exceeded 1,350. Logging the image or trajectory alone would have missed this.

**15:55 · Estimating static bias.** 101 used new random two-axis offsets. With periodic feedback, coverage rose from 14.37% to 95.25% after adding two offset states. Reversing the offsets halfway through the third orbit reduced augmented coverage to 43.62%. A highly confident estimate of yesterday's offset can make the next correction worse.

**15:56 · Hidden change times.** 102 tested a rolling innovation alarm without revealing the change time to the filter. Triggered feedback missed trials 27, 34, 43, 51 and 55. The largest missed step was 221 microradians. Periodic control missed six changes. Keep these cases for development only. The next test needs a bounded detection deadline and slow sensor drift in addition to abrupt changes.

![Missed alarms](../../../evidence/feedback/Misses.png)

**15:56–15:57 · Visual error and verification.** The [first render](103-overflow.png) used ±0.25 m on the lower graph, but the initial excursion reached 0.3294 m. The line ran into the tick area. 104 expanded the graph to ±0.4 m and moved the label. 105 decoded the full film. 106 bootstrapped matched releases, showing that the benefit depends on whether a burn costs the full observing window. 107 passed 38 tests. 108 reran the initial two studies after adding detection and matched both CSVs byte for byte. The detector is a research prototype. STK, optical throughput, attitude settling and physical minimum impulse bit remain unverified.
