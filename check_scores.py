"""Run inside the extracted review archive with Python and installed dependencies."""
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc,f1_score
p=Path(__file__).resolve().parent/'checks'
d=pd.read_parquet(p/'scores.parquet')
y=d.label.values
assert len(y)==15120 and y.sum()==397
results=pd.read_csv(p/'per_seed.csv',float_precision='round_trip')
assert len(results)==75
for r in results.itertuples():
    z=d[f'{r.method}_{r.seed}'].values
    np.testing.assert_allclose([ap(y,z),auc(y,z),f1_score(y,z>=r.threshold)],[r.ap,r.auc,r.f1])
    for k in [50,100,200,500]:
        h=y[np.argsort(-z,kind='stable')[:k]].sum()
        np.testing.assert_allclose([h/k,h/y.sum()],[getattr(r,f'p{k}'),getattr(r,f'r{k}')])
for r in pd.read_csv(p/'joint.csv').itertuples():
    np.testing.assert_allclose(ap(y,d[f'joint_{r.seed}']),r.AP)

t=pd.read_csv(p/'table2.csv').set_index('method')
assert set(t.index)==set(results.method)
for name,g in results.groupby('method'):
    assert sorted(g.seed)==[42,43,44]
    for metric in ['auc','ap','f1','p50','r50','p100','r100','p200','r200','p500','r500']:
        np.testing.assert_allclose([g[metric].mean(),g[metric].std(ddof=1)],t.loc[name,[metric+'_mean',metric+'_std']].values,atol=1e-12)
print("Verified weak-test scores and aggregates for 25 methods and three seeds.")
