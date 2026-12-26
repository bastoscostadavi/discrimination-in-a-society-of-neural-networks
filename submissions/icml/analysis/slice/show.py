"""Summarize model-only fixed-horizon experiments, including the initialization control."""
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parent
for name in ('replicates', 'trust'):
    data = np.genfromtxt(root/f'{name}.csv',delimiter=',',names=True)
    print(name)
    if name=='trust':
        init=np.unique(data['initial_h_mu'])
    else:
        init = [None]
    for i in init:
        d = data if i is None else data[data['initial_h_mu']==i]
        for x in np.unique(d['a']):
            row = d[d['a']==x]
            print(i, round(x,4),end=' ')
            for t in (5,10,500):
                pt=row[row['exchanges_per_pair']==t]
                print(t,len(pt),*(round(pt[k].mean(),4) for k in ('mean_majority','mean_trust','consensus')),end=' | ')
            print()
