# Do nearby telescopes agree on who should move?

21 December 2026 · Eight collectors · 1.3 mm

A one-hop exchange helped relative to independent decisions on the smaller source. Keeping all roles short still gave the lowest mean error on both. The advantage of ranking by predicted gain over using random priorities remains unproven.

## Protocol

Use the frozen [credit predictor](../roles/README.md) and the same steering policy across 96 new releases (101000–101095) and two synthetic lensed sources. At MET 2880 s each collector predicts its reduction in second-leg image error if it alone adopts the long role. A vehicle with no contacts or a nonpositive prediction stays short. A positive bidder backs down if it receives a higher bid from one of its three nearest eligible neighbors. Lower spacecraft ID breaks ties. Bids are simultaneous. A neighbor can veto even if it later backs down. Directed links do not guarantee consensus.

Test six policies under paired flight disturbances. Independent ignores bids. Exchange uses the available directed navigation links. Random uses a uniform random priority among positive bidders, with one priority draw per release. Partial retains each available bid packet with probability 0.5. Blackout drops all bid packets. Navigation, collision supervision and the existing burst outage schedule remain in place. The blackout is confined to the negotiation channel and reproduces independent selection exactly.

For each sky, identical release and role combinations reuse a single trajectory. The 1,152 policy evaluations required 380 distinct simulations counted within targets. Sky comparisons share releases. Average three paired phase and thermal noise draws per flight before resampling releases. Scores use quiet exposures over MET 5040–7200 s, normalized image L2 distance, lower is better. Intervals are paired 95% percentile bootstrap intervals with 10,000 draws, without multiplicity correction.

| Einstein radius (arcsec) | Short | Independent | Exchange | Random | Partial | Blackout |
|---|---:|---:|---:|---:|---:|---:|
| 0.707 | 0.83783 | 0.83874 | 0.84017 | 0.83817 | 0.83952 | 0.83874 |
| 0.420 | 0.93525 | 0.95455 | 0.94915 | 0.95062 | 0.95204 | 0.95455 |

For 0.707 arcsec the exchange changed 14 assignments, helping five, hurting eight and tying once. Mean error changed by +0.00143 [−0.00003, +0.00327]. For 0.420 arcsec it changed 25 assignments, helping 19, hurting five and tying once. Mean error changed by −0.00540 [−0.00976, −0.00166]. Against all short the smaller source still lost +0.01390 [+0.00404, +0.02530]. The total number of long assignments fell from 72 to 54 and 124 to 85 respectively.

## What the bids predict

Replay every positive bidder as the only long vehicle. On releases with multiple contenders, compare the highest predicted bidder's realized gain against the exact mean over individual contenders. This diagnostic uses all candidates in the fleet. The actual exchange is local. Highest bid was best on 9/19 and 13/34 releases. Mean gains above uniform choice were −0.00195 [−0.00764, +0.00339] and +0.00426 [−0.00537, +0.01331]. Fewer simultaneous switches could explain the smaller-source improvement.

Repeat scoring on draws 3–5 instead of 0–2. Exchange minus independent was +0.00048 [−0.00118, +0.00245] and −0.00387 [−0.00795, −0.00052]. Only changed assignments required new integrations. Identical trajectories contribute zero difference. These are fresh noise realizations on the same releases.

[Flight 101022](Bids.mp4) was selected for the largest observed exchange penalty. On fresh noise the sign reversed. The movie shows draw 0, with 13× spacecraft mesh scale, and verifies all final image errors against an independent scoring path. See the [journal](../../journey/2026-12-21/bids/README.md).

[Trials](trials.csv) · [Contrasts](paired.csv) · [Individual switches](switches.csv) · [Rankings](rankings.csv) · [Noise repeats](repeat.csv)

Run in sequence from the checkout. The movie needs the existing raster library.

    python bid_study.py
    python bid_audit.py
    python bid_repeat.py
    python bid_movie.py
    python -m unittest discover
