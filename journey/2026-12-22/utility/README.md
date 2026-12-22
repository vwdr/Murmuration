# 22 December 2026 · When a local win hurts the fleet

17:18 ET onward. Learned weights stayed frozen. [Prior benchmark](../missing/README.md) · [Evidence](../../../evidence/utility/) · [Tradeoff plot](../../../evidence/utility/Tradeoff.png).

## What changed

The previous fleet-wide predictor burned in 576 of 576 decisions. Test a single simultaneous decision at MET 5,760 s on [fresh flights](329-flights.cast). Four pilot seeds 116000–116003 informed score scaling. Held-out seeds 116100–116123 each supplied two deployments and three familiar skies, one instrument draw per case. The unit of replication is one release. Average six related cases before 10,000 paired bootstrap resamples. Conditions within a release share thermal and calibration draws. No training or policy updates.

Each receiver uses its own completed quiet baselines since MET 5,040 s when the other endpoint was heard. Only the nearest three eligible within 1,450 m can send over the directed link. Assume a common noisy photometric reading and one-hop packets with navigation, attitude, mass, previous baseline coordinates and proposed actions. No peer visibility values, global image, future commands or future visibilities enter bidding. A single process constructs all packet masks and evaluates per-agent tables. The graph stays fixed during replies. Message latency, packet size limits and dropout between rounds are unmodeled.

## Utility and flight

- Fit positive relative entropy on 49 Gaussian coefficients, 0.28 arcsec grid pitch and 0.12 arcsec sigma. For each neighbor and candidate action pair, sum log Cholesky diagonals of I + A C Aᵀ. C is local inverse entropy curvature and A stacks whitened real and imaginary visibility responses at four future exposure midpoints. Average four antithetic trajectory samples. Pairwise information is added, so cross-peer correlations can overstate benefits.
- ECI relative gravity uses a frozen tidal tensor over 1,440 s, initial body axes for one 90 s burn and then coast. Navigation noise is 0.01 m and 0.0001 m/s per component. Forecast perturbations are 0.05 m and 0.0005 m/s. Candidate commands are coast and ±body X/Y at 75% throttle.
- Subtract 2 nat per m/s of proposed Δv, 0.25 nat per unit of summed neighbor warning probability, 0.4 nat per unit of overlap and a 0.01 nat activation cost. Risk takes the fraction of scenarios crossing 150 m at sampled endpoints. It is a local warning proxy, not a calibrated fleet collision probability. The overlap is the average Gaussian similarity to the nearest previous nonlocal baseline advertised by that peer, including conjugates. Width is λ/(2π × 0.65 arcsec in radians). Ignore missing packets. With no history, the fuel-aware rule coasts absent guard intervention.
- [Pilot](332-scale.cast) median absolute action contrasts summed across neighbors versus coast were 0.0140 nat for science and 0.0115 for overlap. The warning contrast was zero. Weights are engineering assumptions. In held-out scenarios risk varied with own action in only 12 of 144 games. Avoid treating the risk term as validated.
- Independent verification propagates coupled attitude and orbit with ten RK4 substeps per 90 s and an independent 400 m proximity guard. Later scheduled thrust is zero, while safety thrust remains enabled. Every tested outcome cleared 100 m and met the existing propellant budget. Minimum separation was 142.40 m. Fuel includes overrides from the decision to MET 7,200 s. Images use the 289-component entropy fit, 0.10 arcsec Gaussian smoothing and unnormalized MSE over the central 71 × 71 pixels.

## Outcomes

[Paired study](334-guard.cast) · [Report](335-report.cast) · [Intervals](../../../evidence/utility/intervals.csv). Positive gain means lower MSE than coast. Units are (μJy/pixel)².

| Proposal rule | Mean burns / 8 | Fuel (g) | MSE reduction |
|---|---:|---:|---:|
| Coast with guard | 0 | 0.0704 | 0 |
| Random directions for the same proposed burners | 4.868 | 0.3236 | 18.01 |
| Science and risk only | 7.938 | 0.4906 | 95.89 |
| Fuel and margin, no overlap | 4.319 | 0.3007 | 66.76 |
| Full synchronous | 4.868 | 0.3257 | 79.63 |
| Full sequential | 4.868 | 0.3257 | 80.12 |
| Sequential plus pure science floor | 4.806 | 0.3227 | 79.62 |

Full synchronous gain against coast was 79.63 [53.41, 108.12] and against matched random 61.62 [33.20, 93.19]. Adding the overlap penalty gained 12.87 [3.03, 25.52] while spending another 0.0250 g. Science-first still gained 16.26 more [3.00, 30.14] at an extra 0.1649 g. No equal-fuel comparison between those policies yet.

Remove each individual full synchronous proposal, retain teammates' proposals, rerun the guard and fit the whole image again. Of 701 proposed burns, 700 had positive net utility over coast and 259 of those hurt the image. Spearman correlation across active proposals was 0.00089. This descriptive correlation mixes releases and deployments. The counterfactual includes safety interventions, so it measures the effect of a proposal rather than the isolated actuator.

## Failure ledger

1. [330](330-pilot.cast) used an identity sized for the 289-component image instead of the local 49-component fit. [331](331-scale.cast) still referenced the deleted constant in the solve. Construct one identity from flux length for both calls. [332](332-scale.cast) passed. The revised pilot used noisy visibility histories.
2. [333](333-games.cast) assumed equal observation windows after zeroing future commands. Archived safety maneuvers can remove integrations. Recompute guard commands and masks per branch and index noise by time and pair, checking exact agreement of the past. [334](334-guard.cast) completed.
3. [Synchronous replies](../../../evidence/utility/cycles.csv) cycled on compact binaries 116114 and 116123. Report the first repeated profile for those two, without claiming convergence. Other 142 games had no unilateral gain above 1e−10 nat. Sequential replies fixed all 144. [2,304 order trials](338-orders.cast) with eight permutations per start type per game all fixed. Terminal actions differed from the synchronous reference in 16 coasting-start and 38 randomized-start trials. These are repeated solver checks on a fixed graph.
4. Median synchronous utility range was 1.342 nat. All 144 games violated symmetry of pairwise mixed payoff differences, ruling out an exact potential for these payoffs. Different link counts and payoff offsets affect cross-agent utility comparisons. No evidence of equal-utility arbitrage equilibrium in the sense of [Sivaram and Venkatasubramanian](https://arxiv.org/abs/2207.13743). A fixed bid profile says little about long-run orbital equilibrium.
5. [Worst loss](336-replay.cast) on release 116106 collected 484 pairs versus 465 for coasting but increased MSE from 2676.55 to 3034.70. Science-first duplicated the full image. [Revised movie](../../../evidence/utility/Utility.mp4) labels the local pair count and replaces the duplicate with the no-overlap policy. [337](337-label.cast) verifies the rendered fits against stored MSE. Tiles share a unit-L2 display scale, spacecraft meshes are enlarged 13×.
6. [339](339-suite.cast) supplied scalar penalties in a mock packet. Use action-pair arrays. [341](341-suite.cast) passed 124 tests including unseen visibility isolation. [Terminal recording](Errors.mp4) renders the saved transcripts with the checkout prefix removed.
7. A positive net gain could reflect risk or redundancy alone. [340](340-floor.cast) adds a 0.01 nat raw information floor after serial replies. Withdraw proposals until every remaining one clears both tests. Nine withdrawals. MSE improvement versus serial was −0.50 [−2.19, 0.87]. Withdrawal does not guarantee a new equilibrium.

## Reproduce

Run utility_releases.py, utility_pilot.py, utility_eval.py, utility_report.py, utility_order.py, utility_floor.py, utility_replay.py and utility_plot.py in that order. Run python -m unittest discover. The next comparison should fix the propellant budget, vary packet loss within bargaining, and estimate the scientific value lost when removing a single peer measurement. Keep RL frozen.
