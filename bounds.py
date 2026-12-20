from evaluate import simulate, STARTS
import dynamics as D
import instrument as inst
import numpy as np
for model in ['drift','expert']+[p+str(i) for p in ('bc','cold','warm','survey') for i in (11,22,33)]:
    y = simulate(model,STARTS)[0]
    span = np.abs(D.baselines(y)[...,:2]).max(axis=(1,2,3))
    print(model, 'worst seed', STARTS[span.argmax()], 'max projected component (m)', round(span.max(),2),
          'minimum pixels', int(np.ceil(2*span.max()*inst.FIELD/inst.WAVE))+2)
