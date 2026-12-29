"""Fixed-parameter learning curves."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from sklearn.model_selection import KFold,train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from xgboost import XGBRegressor
root=Path(__file__).resolve().parents[1]
out=root/'results/analysis'
out.mkdir(parents=True,exist_ok=True)
data=root/'results/ml'
detail=data/'predictions'
params=json.loads((root/'results/ml/parameters.json').read_text(encoding='utf-8-sig'))
winner=dict(zip(*pd.read_csv(data/'Selected_by_CV.csv')[['prop','model']].values.T))
def save(x,name):pd.DataFrame(x).to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
def rmse(e):return np.mean(e**2)**.5
def run(arg):
    p,fold=arg
    m=winner[p]
    key=p+'_'+m
    model=lambda:({'GBM':GradientBoostingRegressor,'XGB':XGBRegressor}[m])(**params[key])
    d=pd.read_csv(root/'data/cleaned'/('GA '+p+'1.csv'))
    X=d.values[:,:15];y=d.values[:,15]
    tr,te=train_test_split(np.arange(len(X)),test_size=.2,random_state=42)
    split=pd.read_csv(root/'data/Split_assignments.csv')
    split=split[split.prop==p].sort_values('source_index')
    assert np.array_equal(split[split.set=='test'].source_index,np.sort(te))
    if fold:
        u,v=list(KFold(5).split(tr))[fold-1]
        train=tr[u];val=tr[v]
        assert np.array_equal(np.sort(val),split[split.fold==fold].source_index)
        logs=[]
        for pct in [20,40,60,80,100]:
            sub=train[:len(train)*pct//100]
            cl=model().fit(X[sub],y[sub])
            e=cl.predict(X[val]).astype(float)-y[val]
            logs.append(dict(prop=p,model=m,fold=fold,percent=pct,n_train=len(sub),n_val=len(val),
                train_RMSE=rmse(cl.predict(X[sub]).astype(float)-y[sub]),val_RMSE=rmse(e)))
        ref=pd.read_csv(data/'CV_folds.csv').set_index(['prop','model','fold']).loc[(p,m,fold)]
        assert np.isclose(logs[-1]['val_RMSE'],ref.RMSE,rtol=1e-8) and np.isclose(logs[-1]['train_RMSE'],ref.train_RMSE,rtol=1e-8)
        return logs
if __name__=='__main__':
    jobs=[(p,i) for i in range(1,6) for p in ['Tg','Tl','Den','You','Tx']]
    curves=[]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for j,a in zip(jobs,pool.map(run,jobs)):
            curves.extend(a);print('done',j,flush=True)
    df=pd.DataFrame(curves)
    save(df,'learning_folds')
    s=df.groupby(['prop','model','percent'],as_index=False).agg(n_train=('n_train','mean'),train_RMSE=('train_RMSE','mean'),train_sd=('train_RMSE','std'),val_RMSE=('val_RMSE','mean'),val_sd=('val_RMSE','std'))
    save(s,'learning_summary')
