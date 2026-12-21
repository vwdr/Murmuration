"""Counterfactual training of the target-to-band decision under matched noise."""
import numpy as np
from aperture_study import ROOT, TRAIN, TEST, prepare, fly, images, write, CACHE

CONFIRM = np.arange(96000,96024)


def compare(seeds,save=False):
    batch = prepare(seeds,.64,False,1.15)
    weights = np.load(ROOT/'weights.npz')['reward']
    trials = []
    for cue in range(2):
        scores,metrics,flight = fly(batch,seeds,[str(cue)*2]*len(seeds),'reward',weights)
        if save:
            np.savez(CACHE/f'choice-{cue}.npz',paths=flight[0],commands=flight[1],gains=flight[2])
        for j,seed in enumerate(seeds):
            for target in range(2):
                legs = scores[j] if target==cue else list(images(*(field[j] for field in flight),
                                                               seed,str(target)*2))
                trials.append(dict(start=seed,target=target,cue=cue,error=legs[1]['error'],
                                   median_m=legs[1]['median_m'],gap_m=metrics['gap_m'][j]))
    return trials


def run():
    assert not set(CONFIRM).intersection(set(TRAIN)|set(TEST))
    training = compare(TRAIN)
    write(ROOT/'choice_train.csv',training)
    for target in range(2):
        errors = [np.mean([row['error'] for row in training if row['target']==target and
                           row['cue']==cue]) for cue in range(2)]
        print('Target',target,'training errors',errors,'selected band',np.argmin(errors))
    held = compare(CONFIRM,True)
    write(ROOT/'choice_test.csv',held)
    for target in range(2):
        compact,extended = np.array([row['error'] for row in held if row['target']==target]).reshape(2,-1)
        print('Target',target,'mean errors',compact.mean(),extended.mean(),
              'short wins',sum(compact<extended),'of',len(CONFIRM))
        print('Worst long band penalty',CONFIRM[np.argmax(extended-compact)],max(extended-compact))


if __name__=='__main__':
    run()
