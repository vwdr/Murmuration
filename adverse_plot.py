"""Keep the outlier visible and show why the ranking changed."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from adverse import OUT

with (OUT/'adverse.csv').open() as f:
    rows = [r for r in csv.DictReader(f) if float(r['radius'])==.731]
fig,ax = plt.subplots(figsize=(9,4.2),layout='constrained')
for key,label,color,offset in [('static','Static','#8c7b68',-.12),('correct','Adaptive','#235e86',.12)]:
    data = [r for r in rows if r['policy']==key][:16]
    a = np.array([abs(float(r['error_mas'])) for r in data])
    print(label,'mean, median, peak, draw',a.mean(),np.median(a),a.max(),a.argmax(),data[a.argmax()])
    ax.vlines(np.arange(16)+offset,0,a,color=color,lw=2)
    ax.scatter(np.arange(16)+offset,a,color=color,label=label,s=24)
    if key=='correct':
        ax.annotate('0.900″ grid boundary',(a.argmax()+offset,a.max()),xytext=(12,-6),textcoords='offset points')
ax.set_xticks(range(16))
ax.set(xlabel='Archived noise draw',ylabel='Absolute radius error (mas)',ylim=(0,189))
ax.spines[['right','top']].set_visible(False)
ax.legend(frameon=False,loc='upper left')
fig.savefig(OUT/'Failure.png',dpi=160)
