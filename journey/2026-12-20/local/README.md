# 20 December 2026 · Session 7 · Flocking for science

[Protocol and amendments](plan.md) · [Methods and data](../../../evidence/local/README.md) · [Flight](../../../evidence/local/LocalFlight.mp4)

## 16:26 Eastern · Lost separation

The original scheduler allowed one move every six minutes. On development start 68000, M05 and M06 crossed 100 m. I kept the [old controller](109-before.txt) and records 109–111. An emergency exception now checks every 90 seconds. It can use a science integration but always draws on the same allowance. Replay 121 at 5 s steps found the minimum changed from 97.596 m at 725 s to 120.855 m at 495 s.

![Archived close approach](../../../evidence/local/Approach.png)

## 16:27 · A higher score hid worse inference

112. On 48 fresh releases, the single-radius rule raised mean sensitivity from 2.57 to 3.31, used 7.22 versus 2.51 g and increased mean absolute error from 4.09 to 4.41 mas. Matching fuel did not reverse the direction. No claim of a statistically resolved difference from this single draw. Uncontrolled drift breached the separation limit three times. The survey RL comparison uses the new burn schedule, outside its original training conditions.

113. I replaced a single thin-ring prior with derivatives of ten finite source templates. On 64 fresh starts at equal cost, distinct cells rose from 288 to 324 but error rose from 3.745 to 4.002 mas. The paired interval crossed zero. Retain this unsuccessful endpoint.

## 19:50–19:53 · Noise sensitivity and replication

114–117. Repeating measurements 24 times exposed specialization. The original rule improved error near its assumed 0.64 arcsec radius by 0.337 mas but worsened the two other radii by 0.401 and 0.589 mas. The ensemble reduced average error by 0.088 mas. The 100× navigation stress single draw remained inconclusive. I froze a new replication before opening the next 128 starts.

118. The ensemble reduced mean error by 2.47% with matched width. At 0.731 arcsec the change was −0.255 mas. For a 35% wider source that same radius instead worsened by 0.280 mas. This is evidence against treating the policy as a general upgrade. The next experiment should estimate width and flux jointly and vary morphology outside this benchmark family.

116 and 119–120. The [first video frame](116-dim.png) used a display scale inherited from a 1 Jy source, obscuring the 0.15 Jy signal. Normalized the display by flux and decoded the new film. No numerical samples changed. 122. Restricting both policies to the intersection of accepted observations left the result nearly unchanged. 123. All 44 tests passed. The matched-cost design establishes a narrow directional comparison. It cannot demonstrate lower fuel consumption or readiness for flight.
