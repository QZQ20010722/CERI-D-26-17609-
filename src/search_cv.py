"""Training-only search. Run from any working directory. Existing trial files are replayed deterministically."""
from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[k]='1'
from concurrent.futures import ThreadPoolExecutor, as_completed
import json,sys,ast,datetime,time,traceback,hashlib
import pandas as pd, numpy as np
from hyperopt import hp,fmin,tpe,anneal,Trials,space_eval
from sklearn.model_selection import train_test_split,KFold
from sklearn.ensemble import GradientBoostingRegressor,RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor
import sklearn,xgboost,hyperopt
root=Path(__file__).resolve().parents[1]
inp=root/'data'; out=root/'results/search'; data=root/'results/ml'
for folder in [out,data,root/'models']:folder.mkdir(parents=True,exist_ok=True)
models={'GBM':GradientBoostingRegressor,'KNN':KNeighborsRegressor,'RF':RandomForestRegressor,'XGB':XGBRegressor}
props=['Den','You','Tg','Tl','Tx']
targets=['Density293K','YoungModulus','Tg','Tl','Tx']
oxides='SiO2 B2O3 Al2O3 Li2O Na2O K2O MgO CaO SrO BaO ZnO Fe2O3 TiO2 Y2O3 La2O3'.split()
foldcols=['fold'+str(i) for i in range(1,6)]
def log(*args):
    print(' '.join(map(str,[datetime.datetime.now().isoformat(timespec='seconds'),*args])),flush=True)
def atomic(path,content):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(content,encoding='utf8',newline='')
    for _ in range(30):
        try: os.replace(tmp,path); return
        except PermissionError: time.sleep(1)
    os.replace(tmp,path)
def dump(path,info):
    atomic(path,json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False))
def source(p):
    a=pd.read_csv(inp/'cleaned'/('GA '+p+'1.csv'))
    assert list(a.columns)==oxides+[targets[props.index(p)]]
    assert np.isfinite(a.values).all() and not a.duplicated(oxides).any()
    tr,te=train_test_split(np.arange(len(a)),test_size=.2,random_state=42)
    s=pd.read_csv(inp/'Split_assignments.csv')
    s=s[s.prop==p].sort_values('source_index')
    assert np.array_equal(s.source_index,np.arange(len(a)))
    assert np.array_equal(s[s.set=='test'].source_index,np.sort(te))
    assert np.array_equal(s[s.set=='train'].source_index,np.sort(tr))
    for k,(u,v) in enumerate(KFold(5).split(tr),1):
        assert np.array_equal(s[s.fold==k].source_index,np.sort(tr[v]))
        assert not np.intersect1d(tr[u],te).size and not np.intersect1d(tr[v],te).size
    return a,tr,te
def only_train(p):
    a,tr,_=source(p)
    return a.values[tr,:15],a.values[tr,15]
def space_for(m):
    tree=ast.parse((root/'config/search_spaces'/(m+'.py')).read_text(encoding='utf-8-sig'))
    src=next(e.value for e in tree.body if isinstance(e,ast.Assign) and getattr(e.targets[0],'id','')=='space')
    space={}
    for name,p in zip(src.keys,src.values):
        assert p.func.value.id=='hp' and p.func.attr in ('randint','uniform','quniform','loguniform','choice')
        space[name.value]=getattr(hp,p.func.attr)(*[ast.literal_eval(arg) for arg in p.args])
    return space
def clean(p,m):
    d={k:(int(v) if k in ['n_estimators','min_samples_split','max_depth','min_samples_leaf','n_neighbors','leaf_size','p'] else float(v) if isinstance(v,(np.floating,float)) else v) for k,v in p.items()}
    if m!='KNN':d['random_state']=42
    if m in ('RF','XGB'):d['n_jobs']=1
    return d
def evaluate(m,d,x,y,u,v):
    cl=models[m](**d)
    pred=cl.fit(x[u],y[u]).predict(x[v])
    return float(np.mean((y[v]-pred)**2))
def read_trials(key):
    return pd.read_csv(out/(key+'.csv'),float_precision='round_trip')
def search(key):
    p,m=key.split('_')
    x,y=only_train(p)
    path=out/(key+'.csv'); bestfile=out/(key+'.json')
    if '--fresh' not in sys.argv and bestfile.exists() and path.exists() and len(read_trials(key))==100:
        log(key,'already done');return
    rows=read_trials(key).to_dict('records') if path.exists() and '--fresh' not in sys.argv else []
    count=0
    log(key,'start',len(rows),len(x))
    space=space_for(m)
    splits=list(KFold(5,shuffle=False).split(x))
    with ThreadPoolExecutor(max_workers=5) as pool:
        def objective(params):
            nonlocal count
            d=clean(params,m)
            count+=1
            if count<=len(rows):
                row=rows[count-1]
                assert row['trial']==count and all(row[k]==v or (v is None and pd.isna(row[k])) for k,v in d.items()),(key,count,row,d)
                assert np.isclose(row['MSE'],np.mean([row[c] for c in foldcols]))
                return row['MSE']
            tic=time.perf_counter()
            tasks=[pool.submit(evaluate,m,d,x,y,u,v) for u,v in splits]
            scores=[t.result() for t in tasks]
            loss=float(np.mean(scores))
            assert np.isfinite(loss)
            rows.append(dict(trial=count,MSE=loss,**dict(zip(foldcols,scores)),**d,seconds=round(time.perf_counter()-tic,3)))
            atomic(path,pd.DataFrame(rows).to_csv(index=False))
            if count<=3 or count%5==0:log(key,count,'min',min(q['MSE'] for q in rows),'sec',rows[-1]['seconds'])
            return loss
        best=fmin(fn=objective,space=space,algo=anneal.suggest if m=='XGB' else tpe.suggest,max_evals=100,trials=Trials(),rstate=np.random.default_rng(42),show_progressbar=False,verbose=False)
        par=clean(space_eval(space,best),m)
        assert count==len(rows)==100
        dump(bestfile,par)
        log(key,'done')
def main():
    (root/'logs').mkdir(parents=True,exist_ok=True)
    lock=(root/'logs'/'active.lock').open('a+b');lock.seek(0)
    if os.name=='nt':
        import msvcrt
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    else:
        import fcntl
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    signature={f.relative_to(inp).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((inp/'cleaned').glob('*.csv'))}
    signature.update(python=sys.version,sklearn=sklearn.__version__,xgboost=xgboost.__version__,numpy=np.__version__,pandas=pd.__version__,hyperopt=hyperopt.__version__)
    fp=root/'logs/input_snapshot.json'
    if fp.exists():assert signature==json.loads(fp.read_text(encoding='utf8'))
    else:dump(fp,signature)
    for p in props:
        a,tr,te=source(p)
        log(p,len(a),len(tr),len(te))
    jobs=[arg for arg in sys.argv[1:] if arg!='--fresh'] or ['Den_XGB','You_XGB','Tg_XGB','Tl_XGB','Den_RF','Tl_RF','Tg_RF','Den_GBM','Tl_GBM','Tg_GBM','You_RF','You_GBM','Den_KNN','Tl_KNN','Tg_KNN','You_KNN']+['Tx_'+m for m in models]
    failures=[]
    with ThreadPoolExecutor(max_workers=int(os.environ.get('SEARCH_LANES','2'))) as pool:
        tasks={pool.submit(search,key):key for key in jobs}
        for f in as_completed(tasks):
            try:f.result()
            except Exception:
                traceback.print_exc();failures.append(tasks[f])
    lock.close()
    if failures:raise RuntimeError(failures)
    log('Search complete')
if __name__=='__main__':main()
