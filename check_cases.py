"""Audit both Figure 6 cases and write the four review budgets for each ranking."""
from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parent
r=pd.read_csv(p/'reference/issuer_ranks.csv')
fig=pd.read_csv(p/'Figure6_ranks.csv')
assert len(fig)==8
for case,period,key in [(1,'initial',24),(2,'later',36)]:
    for view,m in zip(['Structural','Temporal','Long-range','Fusion'],['S','T','L','STL']):
        z=r[(r.period==period)&(r.case==key)&(r.method==m)].sort_values('seed')
        assert list(z.seed)==[42,43,44]
        assert list(z['rank'])==fig[(fig.case==case)&(fig.view==view)].iloc[0,2:].tolist()
rows=[]
for (period,method,seed),d in r.groupby(['period','method','seed']):
    for k in [50,100,200,500]:
        h=int((d['rank']<=k).sum())
        rows.append([period,method,seed,k,h,h/k,h/len(d)])
pd.DataFrame(rows,columns=['period','method','seed','budget','hits','observed_precision','known_recall']).to_csv(p/'review_budgets.csv',index=False)
for seed in [42,43,44]:
    def hits(m,k):
        return set(r.loc[(r.period=='later')&(r.method==m)&(r.seed.isin([seed,0]))&(r['rank']<=k),'case'])
    assert len(hits('points',500))==3 and not hits('points',500)&hits('STL',500)
    if seed in [42,43]:
        assert len(hits('TL',200))==2 and not hits('TL',200)&hits('STL',200)
print("Verified Figure 6 and later listing overlap. Wrote review_budgets.csv.")
