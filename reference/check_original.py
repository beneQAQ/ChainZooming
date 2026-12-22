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
from sklearn.metrics import average_precision_score as ap
a=dict(np.load(p/'original.npz'))
rows=[];pvals=[]
pairs=[('orSTL','or'+s) for s in ['S','ST','SL','TL']]+[('reprSL','reprS'),('reprSL','reprSU'),('reprSTL','reprSL'),('reprSTL','reprSUV'),('reprSTL','reprS'),('orSTL','sss')]
for part in range(12152026,12152030):
 seeds=[42,43,44] if part==12152026 else [42]
 y=a[str(part)+'_y']
 assert len(y)==15120
 models=[k.split('_',2)[2] for k in a if k.startswith(f'{part}_42_')]
 funcs={}
 for m in models:
  line=[a[f'{part}_{seed}_{m}'] for seed in seeds]
  score=[ap(y,x) for x in line]
  rows.append([part,m,np.mean(score),np.std(score,ddof=1) if len(seeds)>1 else np.nan])
  if m in {k for pair in pairs for k in pair}:
   funcs[m]=[index(x,y) for x in line]
   np.testing.assert_allclose([f(np.ones(len(y),dtype=int)) for f in funcs[m]],score)
 rng=np.random.default_rng(12172026)
 draws=[]
 for b in range(1001):
  w=np.bincount(rng.integers(len(y),size=len(y)),minlength=len(y)) if b else np.ones(len(y),int)
  draws.append({m:sum(f(w) for f in fs)/len(fs) for m,fs in funcs.items()})
 df=pd.DataFrame(draws)
 for m,n in pairs:
  v=df[m]-df[n]
  pvals.append([part,m,n,v.iloc[0],*np.quantile(v.iloc[1:],[.025,.975])])
r=pd.DataFrame(rows,columns=['partition','model','AP','sd'])
d=pd.DataFrame(pvals,columns=['partition','model','control','delta','lo','hi'])
for f,table in [('AP',r),('intervals',d)]:
 if (p/(f+'.csv')).exists():pd.testing.assert_frame_equal(table,pd.read_csv(p/(f+'.csv')))
 else:table.to_csv(p/(f+'.csv'),index=False)
print(r.pivot(index='model',columns='partition',values='AP').round(5))
print(d.round(5).to_string(index=False))

