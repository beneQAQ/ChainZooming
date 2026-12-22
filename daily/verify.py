import numpy as np,pandas as pd
from pathlib import Path
from sklearn.metrics import average_precision_score as ap
p=Path(__file__).resolve().parent
def main():
    rows=[]
    with np.load(p/'weak_scores.npz') as base,np.load(p/'ablation_scores.npz') as extra:
        a={**base,**extra,**np.load(p/'same_width.npz')}
        for k in a:
            split,seed,name=k.split('_',2)
            if name in ['w','y']:continue
            y=a[f'{split}_{seed}_y']
            keep=~((a[f'{split}_{seed}_w']==1)&(y==1))
            v=a[k];order=np.argsort(-v,kind='stable')
            assert len(y)==15120 and np.isfinite(v).all()
            rows.append([int(split),int(seed),name,ap(y,v),ap(y[keep],v[keep]),*[int(y[order[:b]].sum()) for b in [50,100,200,500]]])
    d=pd.DataFrame(rows,columns='split seed model AP no_anchor_AP h50 h100 h200 h500'.split())
    d.to_csv(p/'weak.csv',index=False)
    print(d.groupby(['model',d.split==12152026])[['AP','no_anchor_AP','h500']].mean().unstack().round(5).to_string())
    r=pd.concat([pd.read_csv(p/f) for f in ['ranks.csv','ablation_ranks.csv']])
    rows=[]
    for (phase,name,seed),t in r.groupby(['period','model','seed']):
        assert len(t)==t.case.nunique()==(26 if phase=='initial' else 94)
        ranks=t['rank'].values
        last=t['last'].values
        assert (t['first']<=ranks).all() and (ranks<=last).all()
        observed=np.mean(np.searchsorted(np.sort(ranks),last,side='right')/last)
        rows.append([phase,name,seed,observed,*[(ranks<=b).sum() for b in [50,100,200,500]]])
    e=pd.DataFrame(rows,columns='period model seed AP h50 h100 h200 h500'.split())
    e.to_csv(p/'external.csv',index=False)
    print(e.groupby(['model','period']).agg({'AP':'mean','h200':list,'h500':list}).unstack().round(6).to_string())
    assert len(d)==174 and len(e)==162
if __name__=='__main__':main()

