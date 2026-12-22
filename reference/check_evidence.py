"""Verify S2-S4 and review-budget claims against archived predictions and tied rank intervals."""
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score
p=Path(__file__).resolve().parent
x=pd.read_csv(p/'issuer_ranks.csv')
sup=(p/'supplement.tex').read_text(encoding='utf8')
def same_case(q):return set(q['case'].tolist())
for phase,P,N in [('initial',26,1157332),('later',94,1157306)]:
 d=x[x.period==phase]
 assert len(d)==23*P
 for m,q in d.groupby('method'):
  hits=[];aps=[]
  for seed,z in q.groupby('seed'):
   assert set(z.case)==set(range(P))
   assert len(z)==P and z['rank'].nunique()==P
   assert ((z['first']<=z['rank'])&(z['last']>=z['rank'])&(z['last']<=N)).all()
   num=np.searchsorted(np.sort(z['rank']),z['last'],'right')
   aps.append((num/z['last']).mean())
   hits.append([str((z['rank']<=K).sum()) for K in [50,100,200,500]])
  row=[{'points':'Five rules','logistic':'Rule-trained logistic','STL':'STL (reference)'}.get(m,m),format(np.mean(aps)*1000,'.4f')]+['/'.join(h) for h in zip(*hits)]
  assert ' & '.join(row)+r'\\' in sup,row
 for seed in [42,43,44]:
  def inside(m,k):return same_case(d[(d.method==m)&(d.seed.isin([seed,0]))&(d['rank']<=k)])
  for k in [50,100,200,500]:
   gain=inside('STL',k)-inside('S',k)-inside('T',k)-inside('L',k)
   assert gain==({36} if phase=='later' and k==200 else set())
   if phase=='initial':
    assert (inside('T',k)|inside('S',k)|inside('L',k))-inside('STL',k)
    if k<=200:assert 24 in inside('L',k)-inside('STL',k)
    if seed==43 and k==500:assert inside('T',k)-inside('STL',k)=={1}
  if phase=='later':
   assert inside('STL',500)==inside('S',500)=={15,36}
   assert inside('S',200)==inside('logistic',200)=={15}
   assert inside('STL',201)=={15,36}
   assert not inside('points',500)&inside('STL',500)
  else:assert inside('logistic',500)=={24} and inside('STL',500)<={24}
rules=x[(x.period=='later')&(x.method=='points')]
group=rules[rules['first']<=500]
assert len(group)==3 and (group['first']==138).all() and (group['last']==594).all()
assert rules[rules.case==36]['first'].item()==3593
assert x[(x.period=='later')&(x.method=='logistic')&(x.case==36)]['rank'].item()==546
a=pd.read_csv(p/'AP.csv')
orig=a[a.partition==12152026].set_index('model')
other=a[a.partition!=12152026].groupby('model').AP.mean()
j=pd.read_csv(p.parent/'checks/followup_joint_ablation.csv')
def fmt(m):return '$'+format(orig.loc[m,'AP'],'.4f')+r'\pm'+format(orig.loc[m,'sd'],'.4f')+'$'
for m in ['S','T','L','ST','SL','TL','STL']:
 z=j[j.subset==m].AP
 joint='$'+format(z.mean(),'.4f')+r'\pm'+format(z.std(),'.4f')+'$'
 assert ' & '.join([m,fmt('or'+m),joint,fmt('repr'+m)])+r'\\' in sup,m
for m in ('mean','maximum','stack','orSTL','sss','GCCA','DGCCA','gated','reprSTL','reprSUV'):
 assert ' & '.join([fmt(m),format(other[m],'.4f')])+r'\\' in sup
q=a.pivot(index='partition',columns='model',values='AP')
assert (q.orSTL<q.orSL).all() and (q.orSTL<q.sss).all()
y=np.load(p/'original.npz')
for k,counts in [(50,[50,50,50]),(100,[90,97,96]),(200,[160,169,164]),(500,[281,286,277])]:
 assert [y['12152026_y'][np.argsort(-y['12152026_'+str(i)+'_orSTL'],kind='stable')[:k]].sum() for i in [42,43,44]]==counts
print('Verified Tables S2-S4, budget counts, tie bounds, case overlap and seed order.')

