# 2026-12-21 · Physical pair tracking

- 23:37 ET · [259](259-fit.cast) fitted the pair features. [260](260-flights.cast) recorded 64 of 96 assignments changing on the larger source under a survey noise repeat, versus 42 with pooled power. [261](261-tests.cast) checked signed powers, physical IDs, pair reversal and the scramble control.
- 23:38 · [262](262-augment.cast) tested the change prompted by that instability. Eight survey draws per training release improved repeatability on one sky and hurt it on the other. Neither mean image error fell. Keep all-short as the benchmark.
- [263](263-replay.cast) replayed the largest pair-versus-pooled penalty, selected after scoring. Release 109042 sent vehicle 1 long. Error rose from 0.77848 to 0.86701. Holding that trajectory fixed, six fresh science draws still showed 0.78091 versus 0.86067. The [recording](../../../evidence/pairs/Pairs.mp4) and [frame](../../../evidence/pairs/Pairs.png) show draw 0 with the camera following the pair controller. Mesh scale is 13×. All meshes and final image scores passed checks.
- 23:39–23:40 · Unified the evaluator for both experiments. [265](265-reproduction.cast) re-flew both sets with saved weights. [268](268-compare.cast) compared shared fields before and after the refactor. All 1,536 policy rows and 12 contrasts matched. [266](266-video.cast) decoded the master. [267](267-suite.cast) passed 105 tests.

[Methods and results](../../../evidence/pairs/README.md)
