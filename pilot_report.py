"""Paired releases, conditional on the frozen training seeds."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path('evidence/learning')


def summarize():
    with open(ROOT/'pilot.csv') as f:
        rows = list(csv.DictReader(f))
    values = {}
    for name in dict.fromkeys(row['policy'] for row in rows):
        subset = [row for row in rows if row['policy']==name]
        def read(key):
            return np.array([float(row[key]) for row in subset]).reshape(-1, 48)
        np.testing.assert_array_equal(read('start'), np.tile(np.arange(77000, 77048), (len(subset)//48, 1)))
        values[name] = read('mae_mas').mean(0)
        print(name, values[name].mean(), read('mae_mas').mean(1), 'flags', read('flags').sum(),
              'range', read('gap_m').min(), 'g', read('fuel_g').min(), read('fuel_g').max(),
              'overrides', read('overrides').sum(), 'exposures', read('exposures').min())
    idx = np.random.default_rng(920).integers(48, size=(20000, 48))
    fig, ax = plt.subplots(figsize=(8, 3.55))
    ax.axvline(0, color='.65', lw=.9)
    labels = []
    for y, (a, b) in enumerate([('warm','bc'), ('warm','scratch'), ('warm','tempered'),
                                   ('bc','tempered'), ('tempered','raw'), ('raw','static')]):
        delta = values[a]-values[b]
        lo, hi = np.quantile(delta[idx].mean(1), [.025, .975])
        print(a, b, delta.mean(), lo, hi, 'wins', sum(delta<0), 'worst', 77000+delta.argmax(), delta.max())
        ax.plot([lo, hi], [y, y], color='#195886', lw=2)
        ax.scatter(delta.mean(), y, color='#195886', s=36)
        labels.append(f'{a} − {b}')
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.margins(y=.13)
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('Difference in mean absolute radius error (mas)  ·  95% paired bootstrap')
    fig.tight_layout()
    fig.savefig(ROOT/'Pilot.png', dpi=180)


if __name__ == '__main__':
    summarize()
