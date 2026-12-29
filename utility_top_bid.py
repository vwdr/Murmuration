"""Reproduce Figure 4 from archived utility replays. Run python utility_top_bid.py."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

EVIDENCE = Path(__file__).resolve().parent / "evidence" / "utility"
BOOTSTRAP_SEED = 20261228
RESAMPLES = 10_000
MSE_UNIT = "(μJy/pixel)²"


def case_key(row):
    return int(row["seed"]), row["layout"], row["target"]


def compare_bids(proposals):
    """Return top and uniform withdrawal costs and hit rates, averaging tied bids."""
    bids, costs = np.asarray(proposals, dtype=float).T
    assert np.isfinite(bids).all() and np.isfinite(costs).all()
    top = bids == bids.max()
    best = costs == costs.max()
    return costs[top].mean(), costs.mean(), best[top].mean(), best.mean()


def release_means(contrasts):
    """Weight independent releases equally even when a scene has no choice."""
    by_seed = defaultdict(list)
    for key in sorted(contrasts):
        by_seed[key[0]].append(contrasts[key])
    assert len(by_seed) == 24
    return np.array([np.mean(group, axis=0) for group in by_seed.values()])


def main():
    scores = defaultdict(dict)
    with (EVIDENCE / "scores.csv").open() as stream:
        for row in csv.DictReader(stream):
            policies = scores[case_key(row)]
            assert row["policy"] not in policies
            policies[row["policy"]] = row
    assert len(scores) == 144
    proposals = defaultdict(list)
    seen = set()
    with (EVIDENCE / "agents.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = case_key(row)
            vehicle = key, int(row["vehicle"])
            assert vehicle not in seen and key in scores
            seen.add(vehicle)
            bid = float(row["utility_nat"])
            assert np.isfinite(bid)
            if int(row["action"]) and bid > 0:
                proposals[key].append((bid, float(row["gain_ujy2"])))
    assert len(seen) == 8 * len(scores)
    rankings = {key: compare_bids(group) for key, group in proposals.items() if len(group) >= 2}
    assert len(rankings) == 143
    with Path("ranking.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "layout", "target", "eligible", "top", "uniform",
                         "top_best", "uniform_best"])
        for key in sorted(rankings):
            writer.writerow([*key, len(proposals[key]), *rankings[key]])
    costs = [cost for group in proposals.values() for _, cost in group]
    print("Harmful positive bids", sum(c < 0 for c in costs), "of", len(costs))
    print("Top and uniform best fractions", np.mean(list(rankings.values()), axis=0)[2:])
    gain = {}
    for key, policies in scores.items():
        gain[key] = [float(policies[policy]["mse_ujy2"]) - float(policies["full"]["mse_ujy2"])
                     for policy in ("coast", "science", "random")]
    losses = [key for key in scores if gain[key][0] < 0]
    print("Losses without full-policy overrides", sum(int(scores[k]["full"]["overrides"]) == 0
                                                       for k in losses), "of", len(losses))
    for policy in ("coast", "full", "science"):
        print(policy, "mean MSE, fuel (g)", np.mean([[float(p[policy][field]) for field in
              ("mse_ujy2", "fuel_g")] for p in scores.values()], axis=0))
    top, uniform = release_means(rankings).T[:2]
    contrasts = [*release_means(gain).T, top - uniform]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    intervals = []
    # Draw in the original audit order to reproduce the published percentile endpoints.
    for label, contrast in zip(("full vs coast", "full vs science", "full vs random", "top minus uniform"), contrasts):
        means = rng.choice(contrast, (RESAMPLES, len(contrast))).mean(axis=1)
        lo, hi = np.percentile(means, [2.5, 97.5])
        intervals.append((lo, hi))
        print(label, MSE_UNIT, contrast.mean(), lo, hi, "release SD", contrast.std(ddof=1))
    draw_figure(contrasts, intervals)


def draw_figure(contrasts, intervals):
    """Plot paired release means with 95% release bootstrap intervals."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.5), layout="constrained")
    for ax, index, title in zip(axes, (0, 3), ("Fleet gain over coast", "Top bid over random bid")):
        gains = contrasts[index]
        lo, hi = intervals[index]
        ax.axvline(0, color="0.45", ls="--", lw=1)
        ax.scatter(gains, np.arange(len(gains)) % 5, marker="|", s=70, color="#134260")
        ax.errorbar(gains.mean(), -2, xerr=[[gains.mean()-lo], [hi-gains.mean()]],
                    fmt="D", capsize=5, color="#a03b17")
        ax.set(yticks=[], ylim=(-3, 5), xlabel="MSE gain " + MSE_UNIT, title=title)
        ax.spines[["left", "right", "top"]].set_visible(False)
    fig.savefig("figure4.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
