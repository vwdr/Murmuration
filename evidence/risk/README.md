# When should a winning telescope decline a switch?

21 December 2026 · 1.3 mm · Eight collectors

**Decision.** Keep all-short as the imaging reference for these skies. Retain the cautious gate as an experimental policy. The replication showed improvement over unfiltered negotiation, but the benefit of choosing particular winners remains unresolved.

## Why change training?

The [previous experiment](../bids/README.md) reversed a role ranking on fresh measurement noise. We replayed the original 32 training releases (97000–97031) with all-short and each of eight single-vehicle switches. For each flight and sky, draw 0 reproduced the stored image error to absolute tolerance 1e-9. Across six paired phase and thermal draws, the same switch both helped and hurt in 188/256 vehicle examples on the 0.707 arcsec sky and 169/256 on the 0.420 arcsec sky. These examples share releases.

Training averages the six reductions in normalized image L2 error. The shared ridge predictor retains six local features, penalty 4 and the same target classes. The earlier RL steering weights stay frozen. Separately, resample all 32 training releases with replacement 512 times and refit the predictor including feature normalization. The standard deviation of predicted gains estimates sensitivity to the training releases. It omits model bias and is not a calibrated probability of improvement.

At MET 2880 s each positive bidder competes with audible neighbors. A tentative winner takes the long role only if predicted improvement exceeds one bootstrap standard deviation. There is no second round to fill a declined role. The uniform control averages every subset of the same size among the tentative winners on that release. This offline comparison cannot run locally. All-short uses the short-band steering policy on every spacecraft. It still maneuvers.

## Paired flights

Evaluate both skies on 103000–103095, then replicate on 104000–104191 for the only sky on which the gate approved switches. The second set was chosen after inspecting the first. The gate and weights stayed fixed. Common phase and thermal draws 0–2 score quiet observations over MET 5040–7200 s. Each release contributes one mean error per policy. Lower is better.

| Einstein radius (arcsec) | Releases | Original | Six draws | Cautious | Uniform | All short |
|---|---:|---:|---:|---:|---:|---:|
| 0.707 | 96 | 0.83639 | 0.83507 | 0.83290 | 0.83290 | 0.83290 |
| 0.420 | 96 | 0.95358 | 0.95246 | 0.94591 | 0.94783 | 0.94630 |
| 0.420 | 192 | 0.96420 | 0.96178 | 0.95724 | 0.95770 | 0.95277 |

![Small-source paired contrasts](Risk-contrasts.png)

Bars show paired 95% percentile intervals from 10,000 resamples of releases, without multiplicity adjustment. Left of zero favors the cautious rule.

- Larger source. The gate rejected 32/32 tentative assignments. Agreement with all-short was automatic.
- Smaller source. The gate kept 34/66 assignments initially and 67/121 in replication. The replication difference against unfiltered six-draw bidding was −0.00455 [−0.00794, −0.00168]. Against all-short it was +0.00447 [+0.00104, +0.00819]. The gate beat all-short 20 times, lost 39 times and tied 133 times.
- Against the uniform control the replication difference was −0.00046 [−0.00186, +0.00083]. Only eight releases admitted more than one subset of the chosen size. This comparison provides little evidence for ranking ability.
- On the original smaller-source trajectories, rescoring with six new draws (3–8) gave −0.00629 against unfiltered six-draw bidding but only −0.00073 against all-short. Repeated noise cannot replace new starting geometry.

## Reproduce

    python risk_credit.py
    python risk_study.py
    python risk_repeat.py
    python risk_confirm.py
    python risk_plot.py
    python risk_movie.py
    python -m unittest discover

[Initial contrasts](paired.csv) · [Noise repeats](repeat.csv) · [Replication](confirmation/paired.csv) · [Recorded failure](Risk.mp4) · [Engineering journal](../../journey/2026-12-21/risk/README.md)
