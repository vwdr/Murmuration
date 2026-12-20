"""Matched noisy reference study. All policy weights frozen."""
from pathlib import Path
import csv
import numpy as np
from mission import Mission
import dynamics as D


def run():
    rows = []
    for model in ('survey11','survey22','survey33'):
        for seed in range(50000,50016):
            m = Mission(model,seed)
            row = dict(model=model,seed=seed)
            for mode,name in enumerate(['low','high','recovered']):
                img = m.image(D.STEPS,mode)
                row[name+'_coherence'] = m.coherence[mode,-1]
                row[name+'_cosine'] = np.sum(img*m.sky)/np.sqrt((img*img).sum()*(m.sky*m.sky).sum())
            rows.append(row)
        print(model,'complete',flush=True)
    path = Path('runs/calibration.csv')
    with path.open('w') as f:
        out = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
    for k in list(rows[0])[2:]:
        print(k,np.mean([r[k] for r in rows]))
    print('Improved maps',sum(r['recovered_cosine']>r['high_cosine'] for r in rows),'of',len(rows))


if __name__=='__main__':
    run()
