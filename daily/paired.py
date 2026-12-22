from pathlib import Path
import numpy as np,pandas as pd
p=Path(__file__).resolve().parent
def index(z,y):
    order=np.argsort(-z,kind='stable')
    stop=np.flatnonzero(np.r_[z[order][:-1]!=z[order][1:],True])
    pos=np.flatnonzero(y[order])
    end=stop[np.searchsorted(stop,pos)]
    last=np.searchsorted(pos,end,'right')-1
    def score(w):
        counts=w[order]
        den=np.cumsum(counts)[end]
        hit=counts[pos]
        return np.sum(hit*np.cumsum(hit)[last]/np.maximum(den,1))/hit.sum()
    return score
pairs=[('SDL_adaptive',k) for k in ['wide_D','D','SD_adaptive','DDD_mean','DDD_adaptive','SSS_mean','GCCA','DGCCA','gated','concat']]+[('embSDL',k) for k in ['embSD','embDL','embSL','embD','DDD_mean']]+[('embSD','embDD'),('embSDL','embDDD'),('embSD','embD'),('SDL_fixed','DDD_fixed')]
pairs.extend([('embDL','embD'),('embDL','embDD'),('embSL','embS'),('embSD','embS'),('embDL','embL')])
a={**np.load(p/'weak_scores.npz'),**np.load(p/'ablation_scores.npz'),**np.load(p/'same_width.npz')}
rows=[]
df=pd.read_csv(p/'weak.csv')
for split in range(12152026,12152030):
    seeds=[42,43,44] if split==12152026 else [42]
    models=sorted({m for pair in pairs for m in pair})
    forms={}
    for m in models:
        forms[m]=[]
        for seed in seeds:
            key=f'{split}_{seed}_'
            y=a[key+'y']
            forms[m].append(index(a[key+m],y))
    rng=np.random.default_rng(12172026)
    draws=[]
    for i in range(1001):
        w=np.ones(len(y),dtype=int) if i==0 else np.bincount(rng.integers(len(y),size=len(y)),minlength=len(y))
        draws.append([sum(fn(w) for fn in forms[m])/len(seeds) for m in models])
    scores=pd.DataFrame(draws,columns=models)
    for m in models:np.testing.assert_allclose(scores[m][0],df[(df.split==split)&(df.model==m)].AP.mean())
    for m,b in pairs:
        d=scores[m]-scores[b]
        rows.append([split,m,b,d[0],*np.quantile(d[1:],[.025,.975])])
d=pd.DataFrame(rows,columns=['partition','model','control','delta','low','high'])
d.to_csv(p/'paired.csv',index=False)
print(d.round(5).to_string(index=False))
