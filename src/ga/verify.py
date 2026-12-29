"""Audit grid enumeration, counters, GA log and stopping conditions from disk."""
from pathlib import Path
import numpy as np,pandas as pd
base=Path(__file__).resolve().parents[2]/'results/ga'
def read(n):
    return pd.read_csv(base/n,float_precision='round_trip')
g=read('grid.csv')
stats=read('grid_summary.csv').iloc[0]
log=read('grid_calls.csv')
h=read('history.csv')
r=read('runs.csv')
s=read('summary.csv')
initial=read('initial.csv')
names=list(initial.columns)
assert len(initial)==50 and not initial.duplicated().any()
assert len(g)==86471 and not g.duplicated(names).any()
assert np.allclose(g[names]*2,np.rint(g[names]*2))
assert len(r)==20 and set(r.seed)==set(range(42,62)) and set(r['mode'])=={'GA'}
calls=['E_calls','rho_calls','Tg_calls','Tl_calls']
assert log.rows.sum()==86471 and (log[calls].values==log.rows.to_numpy()[:,None]).all()
assert (log[calls].sum()==86471).all() and log[calls].values.sum()==stats.predict_calls==345884
assert np.allclose(stats[calls].to_numpy(float),log[calls].sum())
for d in [initial,g,h,r]:
    x=d[names].values
    assert np.allclose(x.sum(1),100,rtol=0,atol=1e-8)
    assert (x>=[40-1e-9,0,0,0,0]).all() and (x<=[65+1e-9,20+1e-9,5+1e-9,20+1e-9,10+1e-9]).all()
    if d is initial: continue
    E=d.E_GPa
    rho=d.rho
    ratio=d.Tg_K/d.Tl_K
    assert np.allclose(ratio,d.Trg) and np.allclose(d.specific,E/rho)
    assert np.allclose(d.b,100*np.clip(.60-ratio,0,None))
    assert np.array_equal(d.c,100*((d.a>0)|(ratio<.60)))
    assert np.allclose(d.F,((E-95)**2+900*(rho-2.60)**2)**.5+d.a+d.b+d.c)
    assert np.array_equal(d.hit,(d.F<1)&(ratio>=.6)&(abs(E/rho-36.54)<=.3654)&(d.a==0))
assert g.hit.sum()==stats.hits and np.isclose(g.F.min(),stats.F)
assert h.loc[h.generation==0,'F'].nunique()==1
assert len(h.groupby('seed'))==20
for seed,d in h.groupby('seed'):
    assert np.array_equal(d.generation,range(len(d)))
    assert np.all(np.diff(d.F)<=1e-9)
    assert np.allclose(d.total,50+99*d.generation+d.reject_mut)
    assert (d.unique<=d.total).all() and (d.predict_calls==d.total*4).all()
    assert (d[calls].values==d.total.to_numpy()[:,None]).all()
    diff=abs(np.diff(d.F))/np.maximum(d.F.values[:-1],1e-12)
    assert np.allclose(diff,d.rel_change.values[1:])
    stop=(pd.Series(diff<.01).rolling(5).sum().values==5)&(d.hit.values[1:]==1)
    assert not stop[:-1].any() and (stop[-1] or d.generation.iloc[-1]==200)
    tail=r[r.seed==seed].iloc[0]
    for k in ['F','total','unique','predict_calls','generation']:
        assert tail[k]==d[k].iloc[-1]
    assert tail.converged==int(stop[-1])
for _,a in s.iterrows():
    z=r[a.metric]
    assert np.isclose(a['mean'],z.mean()) and np.isclose(a.sd,z.std(ddof=1))
print('PASS:',len(g),'grid points,',stats.predict_calls,'grid calls,',len(r),'GA runs,',len(h),'population checkpoints.')

