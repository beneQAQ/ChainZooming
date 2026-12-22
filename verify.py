if not __debug__:
    raise SystemExit("Use Python without optimization flags")
from pathlib import Path
import numpy as np,pandas as pd, hashlib
from sklearn.metrics import average_precision_score
from subprocess import run
import sys
p=Path(__file__).resolve().parent
for line in (p/'SHA256SUMS.txt').read_text().splitlines():
    h,f=line.split('  ',1)
    assert hashlib.sha256((p/f).read_bytes()).hexdigest()==h,f
run([sys.executable,str(p/'check_scores.py')],check=True)
d=p/'checks'
def read(k):return pd.read_csv(d/(k+'.csv'),float_precision="round_trip")
j=pd.read_parquet(d/'joint_subsets.parquet')
for row in read('followup_joint_ablation').itertuples():
    z=j[f'{row.subset}_{row.seed}'].values
    np.testing.assert_allclose(average_precision_score(j.label,z),row.AP)
    for k in [50,100,200,500]:assert j.label.values[np.argsort(-z,kind='stable')[:k]].sum()==getattr(row,'h'+str(k))
z=np.load(d/'temporal_scores.npz')
for row in read('temporal_test').itertuples():
    scores=z[row.model]
    aps=[average_precision_score(z['label'],v) for v in scores]
    np.testing.assert_allclose([np.mean(aps),np.std(aps,ddof=1)],[row.AP,row.sd])
    for k in [50,100,200,500]:
        tops=np.argsort(-scores,kind='stable')[:,:k]
        ov=np.mean([len(set(tops[i])&set(tops[l]))/k for i,l in [(0,1),(0,2),(1,2)]])
        np.testing.assert_allclose([ov,z['label'][tops].sum(1).mean()],[getattr(row,'overlap'+str(k)),getattr(row,'h'+str(k))])
h=read('fidelity_history')
for row in read('fidelity_static').itertuples():
    a=h[(h.name==row.name)&(h.seed==row.seed)]
    assert a.loc[a.val_ap.idxmax(),'epoch']==row.extended_epoch
    assert a[a.epoch<=row.stop].val_ap.idxmax()==a[a.epoch==row.epoch].index[0]
f=read('fidelity_summary')
assert np.allclose(f.selected-f.uniform,f.difference)
print('Checked joint fits, weekly scores, static fit diagnostics and attribution.')


run([sys.executable,str(p/'check_cases.py')],check=True)


run([sys.executable,str(p/'daily/check_daily.py')],check=True)

run([sys.executable,str(p/'reference/check_original.py')],check=True)
run([sys.executable,str(p/'reference/check_evidence.py')],check=True)
print("All packaged checks passed.")
