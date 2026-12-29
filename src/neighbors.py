from pathlib import Path
import sys
import pandas as pd
import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
r=Path(__file__).resolve().parents[1]
out=r/'results/analysis'
from style import plt,teal,colors,key,ox,Image,output
props=['Den','You','Tg','Tl']
sym=['ρ','E',r'$T_{g}$',r'$T_{l}$']
src=r/'results/ml'
ref=pd.read_csv(r/'data/reference/L1_L2_Table4.csv').set_index('Sample').loc[['L1','L2'],ox]
def norm(z):
 return z*100/z.sum(axis=1,keepdims=True)
centers=norm(ref.to_numpy())
split=pd.read_csv(r/'data/Split_assignments.csv')
best=pd.read_csv(src/'Selected_by_CV.csv').set_index('prop').model
details=[];summary=[]
for p in props:
 m=best[p]
 d=pd.read_csv(r/'data/cleaned'/('GA '+p+'1.csv'))
 assert d.columns[:15].tolist()==ox
 z=norm(d[ox].to_numpy())
 y=d.iloc[:,-1].to_numpy()
 v=pd.read_csv(src/'predictions'/f'{p}_{m}_pred.csv',float_precision='round_trip').set_index('source_index')
 te=split[(split.prop==p)&(split.set=='test')].source_index.to_numpy()
 assert set(te)==set(v[v.subset=='test'].index) and np.allclose(v.loc[te,'y'],y[te])
 ds=cdist(z,centers)
 dist=ds.min(axis=1)
 ix=te[np.lexsort((te,dist[te]))[:20]]
 alt=cKDTree(centers).query(z[te])[0]
 assert np.array_equal(ix,te[np.lexsort((te,alt))[:20]])
 assert len(np.unique(z[ix],axis=0))==20
 assert np.sum(dist[te]<=dist[ix[-1]]+1e-10)==20
 pairs=cKDTree(z).query_pairs(1+1e-10,output_type='ndarray')
 graph=coo_matrix((np.ones(len(pairs)),(pairs[:,0],pairs[:,1])),shape=(len(z),len(z)))
 _,groups=connected_components(graph,directed=False)
 pred=v.loc[ix,'pred'].to_numpy()
 e=100*(pred-y[ix])/y[ix]
 assert np.allclose(e,v.loc[ix,'error']/y[ix]*100)
 details.append(pd.concat([pd.DataFrame(dict(prop=p,model=m,rank=np.arange(1,21),source_index=ix,subset='test',group=groups[ix],distance_molpct=dist[ix],observed=y[ix],predicted=pred,RE_pct=e)),pd.DataFrame(z[ix],columns=ox)],axis=1))
 summary.append(dict(prop=p,model=m,n=len(e),groups=len(np.unique(groups[ix])),min_distance=dist[ix].min(),max_distance=dist[ix].max(),MAPE=np.abs(e).mean(),median_RE=np.median(e),min_RE=min(e),max_RE=max(e),within_5pct=(np.abs(e)<=5).sum()))
 print(p,np.bincount(ds[ix].argmin(axis=1),minlength=2))
df=pd.concat(details,ignore_index=True)
s=pd.DataFrame(summary)
print(s.round(4).to_string(index=False))
df.to_csv(out/'local_details.csv',index=False,encoding='utf-8-sig')
s.to_csv(out/'local_summary.csv',index=False,encoding='utf-8-sig')
file='S05_L1_L2_Original_fit'
fig,a=plt.subplots(figsize=(4.45,3.8))
fig.subplots_adjust(left=.18,right=.935,bottom=.20,top=.88)
for i,p in enumerate(props):
 e=df[df.prop==p].sort_values('source_index').RE_pct.values
 box=a.boxplot([e],positions=[i],widths=.55,showfliers=False,patch_artist=True,manage_ticks=False,medianprops=dict(color='black',lw=1.8),boxprops=dict(lw=1.3),whiskerprops=dict(lw=1.3),capprops=dict(lw=1.3))
 box['boxes'][0].set_facecolor(colors[i])
 # Resolve overlapping markers horizontally without changing the error values.
 rng=np.random.default_rng(42+i)
 offsets=rng.uniform(-.21,.21,len(e))
 chosen=[]
 for j in np.argsort([np.sum(abs(e-v)<2) for v in e])[::-1]:
  def gap(dx):
   return min((np.hypot((dx-offsets[l])*4.45*.755/4.1,(e[j]-e[l])*3.8*.68/37) for l in chosen),default=1)
  if gap(offsets[j])<.068:
   offsets[j]=max(np.linspace(-.24,.24,129),key=gap)
  chosen.append(j)
 a.scatter(i+offsets,e,fc=teal,ec='black',s=20,lw=.5,zorder=3)
key(a,'Original fit');a.axhline(0,ls='--',color='0.3',lw=1,zorder=0)
a.set(xticks=range(len(props)),xticklabels=sym,xlim=(-.55,3.55),ylim=(-15,22),yticks=np.arange(-15,21,5),ylabel='Relative error (%)',xlabel='Property')
a.tick_params(axis='x',labelsize=13)
assert df.RE_pct.between(-15,22).all() and sum(len(c.get_offsets()) for c in a.collections)==80
output(fig,file)
