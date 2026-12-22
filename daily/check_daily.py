"""Reconstruct both auxiliary daily controls tables from address-free scores and verify their TeX cells."""
from pathlib import Path
import numpy as np,pandas as pd,subprocess,sys
from scipy.special import expit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap
from threadpoolctl import threadpool_limits
p=Path(__file__).resolve().parent
for script in ['verify.py','paired.py']:
 subprocess.run([sys.executable,str(p/script)],check=True,cwd=p,stdout=subprocess.DEVNULL)
weak=pd.read_csv(p/'weak.csv')
d=pd.read_csv(p/'external.csv')
for mod,counts in {'D':[0,0,0,4,3,2],'SDL_adaptive':[0,0,0,4,2,2],'DDD_mean':[0,0,0,2,4,3],'SDL_fixed':[1,1,0,2,2,2]}.items():
 assert d[d.model==mod].sort_values(['period','seed']).h500.tolist()==counts
b=pd.read_csv(p/'paired.csv')
for m,n,hits in [('embSD','embD',4),('embDL','embD',4),('embSDL','embSD',0),('embSD','embDD',3),('embDL','embDD',1)]:
 t=b[(b.model==m)&(b.control==n)]
 assert len(t)==4 and (t.low>0).sum()==hits
np.testing.assert_allclose(b[['delta','low','high']],pd.read_csv(p/'intervals.csv')[['delta','low','high']],atol=1e-9)
j=pd.read_parquet(p.parent/'checks/joint_subsets.parquet')
a=np.load(p/'reference.npz')
subsets=['S','T','L','ST','SL','TL','STL']
def fmt(x):return '%.4f'%(np.mean(x),)
def both(x):return '$'+fmt(x)+r'\pm'+fmt([np.std(x,ddof=1)])+'$'
cells=(p/'tables.txt').read_text(encoding='utf8').splitlines()
out=[]
for s in subsets:
 f=[];g=[]
 for seed in [42,43,44]:
  key=str(seed)+'_'
  f.append(ap(a['y'],sum(np.logaddexp(0,a[key+k]) for k in s)))
  g.append(ap(j.label,j[f'{s}_{seed}']))
 em=weak[(weak.split==12152026)&(weak.model=='emb'+s.replace('T','D'))].AP
 out.append([both(f),both(g),both(em)])
for m,value in [('D','0.8235'),('P','0.8223'),('B','0.8320')]:
 assert fmt([ap(a['y'],a[str(seed)+'_'+m]) for seed in (42,43,44)])==value
extra=[]
with np.load(p/'stack.npz') as z,threadpool_limits(limits=1):
 for k in z.files:
  if k.startswith('cal'):continue
  test=z[k];cal=z['cal_'+k];q=expit(test[:,2:5])
  model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=500,tol=1e-8))
  model.fit(expit(cal[:,1:4]),cal[:,0])
  for name,score in [('maximum',q.max(1)),('prob_stack',model.decision_function(q))]:
   extra.append([int(k.split('_')[0]),name,ap(test[:,0],score)])
u=pd.concat([weak,pd.DataFrame(extra,columns=['split','model','AP'])])
for m in 'D wide_D DDD_mean SSS_mean SDL_mean maximum SDL_fixed prob_stack SDL_adaptive SD_adaptive GCCA DGCCA gated embDD embSD embDDD embSDL'.split():
 t=u[u.model==m]
 assert len(t)==6
 out.append([both(t[t.split==12152026].AP),fmt(t[t.split!=12152026].AP)])
assert len(cells)==len(out)==24
for row,nums in zip(cells,out):
 assert row.rstrip('\\').split(' & ')[1:]==nums,(row,nums)
print('auxiliary daily controls verified: 24 table rows, 96 paired comparisons, daily controls and issuer counts.')

