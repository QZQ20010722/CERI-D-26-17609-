"""Efficiency experiment only. Run from any directory with Python, then run figures.py."""
import os, argparse
from concurrent.futures import ProcessPoolExecutor
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
from pathlib import Path
import random, hashlib, platform, importlib.metadata as meta
import numpy as np
import pandas as pd
import joblib
from operators import Operators

ROOT=Path(__file__).resolve().parents[2]
inputs=ROOT/'models'
out=ROOT/'results/ga'
out.mkdir(parents=True,exist_ok=True)
SEEDS=range(42,62)
INITIAL_SEED=2026
N=50
MAX_GEN=200
active=['SiO2','Al2O3','Li2O','MgO','CaO']
bounds=np.array([[40,65],[0,20],[0,5],[0,20],[0,10]],float)
limits=pd.read_csv(inputs/'limits.csv',float_precision='round_trip')
cols=limits.oxide.unique().tolist()
idx=[cols.index(o) for o in active]
off=[k for k in range(15) if k not in idx]
ga=Operators(cols,dict(zip(active,bounds)))
models=[]
ranges=[]
for name in ['You_GBM','Den_GBM','Tg_XGB','Tl_XGB']:
    file=inputs/(name+'.joblib')
    rows=limits.loc[limits.file==file.name]
    assert rows.oxide.tolist()==cols and hashlib.sha256(file.read_bytes()).hexdigest()==rows.sha256.iloc[0]
    ranges.append(rows[['lo','hi']].values)
    model=joblib.load(file)
    if name.endswith('XGB'): model.set_params(n_jobs=1)
    assert model.n_features_in_==15
    models.append(model)

def save(d,name):
    pd.DataFrame(d).to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')

def full(mol):
    x=np.zeros((len(mol),15))
    x[:,idx]=np.asarray(mol)/100
    return x

def valid(x):
    return (np.isfinite(x).all(1)&(abs(x.sum(1)-1)<1e-10)&
            (x[:,idx]>=bounds[:,0]/100-1e-12).all(1)&
            (x[:,idx]<=bounds[:,1]/100+1e-12).all(1)&(x[:,off]==0).all(1))

fields=['E_GPa','rho','Tg_K','Tl_K','Trg','specific','a','b','c','F','hit']
def predict_each(x):
    """Four real predict calls per composition, including repeated compositions."""
    values=np.empty((len(x),4))
    count=np.zeros(4,dtype=np.int64)
    for i in range(len(x)):
        one=x[i:i+1]
        for j,model in enumerate(models):
            values[i,j]=model.predict(one)[0]
            count[j]+=1
    assert (count==len(x)).all()
    return values,count

def evaluate(x):
    assert valid(x).all()
    values,counts=predict_each(x)
    e,r,g,l=values.T
    assert np.isfinite([e,r,g,l]).all() and min(e.min(),g.min(),l.min(),r.min())>0
    a=np.zeros(len(x))
    for rr in ranges:
        a+=(100*(np.maximum(0,rr[:,0]-x)+np.maximum(0,x-rr[:,1])).sum(1))**2
    b=100*np.maximum(0,.60-g/l)
    c=100.*((a>0)|(b>0))
    F=np.hypot(e-95,30*(r-2.60))+a+b+c
    hit=(F<1)&(np.abs(e/r/36.54-1)<=.01)&(g/l>=.60)&(a==0)
    return np.column_stack([e,r,g,l,g/l,e/r,a,b,c,F,hit]),counts

def frame(x,v):
    return pd.DataFrame(np.column_stack([x[:,idx]*100,v]),columns=active+fields)

def grid(pool):
    z=np.indices((41,11,41,21)).reshape(4,-1).T
    s=np.column_stack([200-z.sum(1),z])/2
    x=full(s[(s[:,0]>=40)&(s[:,0]<=65)])
    assert len(x)==86471 and len(np.unique(x,axis=0))==len(x)
    pieces=[]
    counter=np.zeros(4,dtype=np.int64)
    log=[]
    for j,(part,n) in enumerate(pool.map(evaluate,np.array_split(x,90)),1):
        pieces.append(part)
        counter+=n
        log.append(dict(chunk=j,rows=len(part),E_calls=n[0],rho_calls=n[1],Tg_calls=n[2],Tl_calls=n[3]))
        if j%10==0: print("Grid rows:",counter[0],"calls:",counter.sum(),flush=True)
    assert (counter==86471).all() and counter.sum()==345884
    save(log,'grid_calls')
    v=np.vstack(pieces)
    table=frame(x,v)
    table.to_csv(out/'grid.csv',index=False)
    save([dict(total=len(x),unique=len(x),hits=int(v[:,-1].sum()),E_calls=counter[0],rho_calls=counter[1],Tg_calls=counter[2],Tl_calls=counter[3],
               predict_calls=counter.sum(),**table.loc[table.F.idxmin()].to_dict())],'grid_summary')
    print('Grid:',len(x),int(v[:,-1].sum()),v[:,-2].min(),flush=True)
    return table

def run(seed,initial):
    random.seed(seed)
    np.random.seed(seed)
    mode="GA"
    pop=initial.copy()
    seen=set()
    trace=[]
    intermediate=calls=reject_cross=reject_mut=streak=0
    observed=np.inf
    def score(x):
        nonlocal calls,observed
        v,counts=evaluate(x)
        calls+=int(counts.sum())
        seen.update(map(tuple,np.round(x[:,idx]*100,10)))
        observed=min(observed,v[:,-2].min())
        return v
    for gen in range(MAX_GEN+1):
        assert pop.shape==(N,15)
        v=score(pop)
        f=v[:,-2]
        j=f.argmin()
        best=f[j]
        delta=abs(best-prev)/max(abs(prev),1e-12) if gen else np.nan
        if gen: assert best<=prev+1e-9
        prev=best
        streak=streak+1 if gen and delta<.01 else 0
        total=(gen+1)*N+intermediate
        assert calls==total*4
        row=dict(mode=mode,seed=seed,generation=gen,total=total,unique=len(seen),
                 population_rows=(gen+1)*N,intermediate=intermediate,E_calls=total,rho_calls=total,Tg_calls=total,Tl_calls=total,
                 predict_calls=calls,reject_cross=reject_cross,reject_mut=reject_mut,
                 rel_change=delta,stable=streak,**dict(zip(active,pop[j,idx]*100)),
                 **dict(zip(fields,v[j])),any_hit=int(v[:,-1].any()),best_all_scored=observed)
        trace.append(row)
        converged=bool(v[j,-1] and streak>=5)
        if converged or gen==MAX_GEN: break
        prob=f.max()-f+1.e-6
        prob/=prob.sum()
        new=[pop[j].tolist()]
        attempts=0
        while len(new)<N:
            attempts+=1
            if attempts>1000: raise RuntimeError('Failed to fill population')
            k=N-len(new)
            parents=np.random.choice(N,size=((k+1)//2,2),p=prob)
            raw=[]
            for p,q in parents:
                p1,p2=pop[p].tolist(),pop[q].tolist()
                raw.extend(ga.crossover(p1,p2) if random.random()<.8 else [p1,p2])
            raw=np.asarray(raw[:k])
            mask=valid(raw)
            reject_cross+=int((~mask).sum())
            raw=raw[mask]
            if not len(raw): continue
            temp=score(raw)[:,-2]
            intermediate+=len(raw)
            child=np.asarray([ga.mutate(r.tolist(),ga.adaptive_mutation_rate(fit,best,f.max(),.05,.30))
                              for r,fit in zip(raw,temp)])
            mask=valid(child)
            reject_mut+=int((~mask).sum())
            child=child[mask]
            new.extend(child.tolist())
        pop=np.array(new)
    assert intermediate==gen*(N-1)+reject_mut
    result=dict(**row,converged=int(converged))
    for col in ['generation','total','unique','predict_calls']:
        result['first_hit_'+col]=next((r[col] for r in trace if r['any_hit']),np.nan)
    return result,trace

def main():
    versions=['numpy','pandas','scikit-learn','joblib','xgboost','scipy','matplotlib']
    (out/'versions.txt').write_text('# Python '+platform.python_version()+'\n'+'\n'.join(
        k+'=='+meta.version(k) for k in versions),encoding='utf8')
    random.seed(INITIAL_SEED)
    np.random.seed(INITIAL_SEED)
    initial=np.asarray(ga.generate_population_uniform(N))
    assert valid(initial).all() and len(np.unique(initial,axis=0))==N
    save(pd.DataFrame(initial[:,idx]*100,columns=active),'initial')
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--part',choices=('all','ga','grid'),default='all')
    args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.part!='ga':
            grid(pool)
        if args.part=='grid': return
        history=[]
        runs=[]
        for r,h in pool.map(run,SEEDS,[initial]*len(SEEDS)):
            history.extend(h)
            runs.append(r)
            print('GA',r['seed'],r['generation'],r['total'],r['F'],r['converged'],flush=True)
            save(runs,'runs')
            save(history,'history')
    metrics=['generation','total','unique','population_rows','intermediate',
             'predict_calls','reject_cross','reject_mut','F','specific','Trg','first_hit_total','best_all_scored']
    summary=[]
    for mode,d in pd.DataFrame(runs).groupby('mode'):
        for k in metrics:
            summary.append(dict(mode=mode,metric=k,n=d[k].count(),mean=d[k].mean(),sd=d[k].std(ddof=1),
                                median=d[k].median(),minimum=d[k].min(),maximum=d[k].max(),
                                converged=d.converged.sum(),hit=d.hit.sum()))
    save(summary,'summary')
    print("Completed",len(runs),"GA runs")
if __name__=='__main__': main()

