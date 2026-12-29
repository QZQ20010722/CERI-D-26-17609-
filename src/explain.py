from pathlib import Path
import os,sys
os.environ['OMP_NUM_THREADS']='4'
import numpy as np, pandas as pd, joblib, shap,hashlib,sklearn,xgboost
from sklearn.model_selection import train_test_split
base=Path(__file__).resolve().parent
r=base.parent; data=base.parent/'results/shap';data.mkdir(parents=True,exist_ok=True)
sel=pd.read_csv(r/'results/ml/Selected_by_CV.csv').set_index('prop')
audit=pd.read_csv(r/'results/ml/Audit.csv').set_index(['prop','model'])
splits=pd.read_csv(r/'data/Split_assignments.csv')
props=['Den','You','Tg','Tl','Tx']
checks=[];ranges=[];rank=[]
for p in props:
    m=sel.loc[p,'model']
    a=pd.read_csv(r/f'data/cleaned/GA {p}1.csv')
    tr,te=train_test_split(np.arange(len(a)),test_size=.2,random_state=42)
    assert np.array_equal(np.sort(te),splits.query("prop==@p and set=='test'").source_index.to_numpy())
    assert np.array_equal(np.sort(tr),splits.query("prop==@p and set=='train'").source_index.to_numpy())
    if p!='Tx':
        for f in a.columns[:15]:
            v=a[f].iloc[tr]*100; pos=v[v>0]
            ranges.append(dict(prop=p,oxide=f,n_train=len(v),n_positive=len(pos),low=v.min(),high=v.max(),P10=pos.quantile(.1),P90=pos.quantile(.9)))
    w=r/f'models/{p}_{m}.joblib'
    sha=hashlib.sha256(w.read_bytes()).hexdigest()
    assert sha==audit.loc[(p,m),'weight_sha256']
    model=joblib.load(w)
    x=a.iloc[te,:15].copy()
    assert x.shape[1]==15
    y=model.predict(x.to_numpy()).astype(float)
    saved=pd.read_csv(r/f'results/ml/predictions/{p}_{m}_pred.csv').query("subset=='test'").set_index('source_index')
    np.testing.assert_allclose(saved.loc[te,'pred'],y,atol=1e-6)
    print(p,m,len(te),'begin',flush=True)
    ex=shap.TreeExplainer(model,feature_perturbation='tree_path_dependent')
    sv=np.asarray(ex.shap_values(x.to_numpy()),dtype=float)
    ev=float(np.ravel(ex.expected_value)[0]);res=np.abs(y-sv.sum(axis=1)-ev)
    assert np.isfinite(sv).all() and sv.shape==x.shape
    np.testing.assert_allclose(sv.sum(axis=1)+ev,y,atol=1e-4,rtol=2e-5)
    checks.append(dict(prop=p,model=m,test_n=len(te),expected=ev,max_additivity_error=res.max(),sha256=sha,shap=shap.__version__,sklearn=sklearn.__version__,xgb=xgboost.__version__))
    z=x.copy();z.insert(0,'source_index',te);z['pred']=y;z['base']=ev
    for j,f in enumerate(x.columns):z['shap_'+f]=sv[:,j]
    z.to_csv(data/f'SHAP_{p}.csv',index=False,encoding='utf-8-sig')
    vals=np.mean(np.abs(sv),axis=0)
    for j,k in enumerate(np.argsort(-vals,kind='stable')):
        rank.append(dict(prop=p,model=m,rank=j+1,oxide=x.columns[k],mean_abs_SHAP=vals[k],n=len(x)))
    print(p,vals.max(),vals.min(),res.max(),flush=True)
    if p=='Tl':
        df=pd.DataFrame(ranges);assert len(df)==60
        df.to_csv(data/'Training_ranges_4.csv',index=False,encoding='utf-8-sig')
        c=df.groupby('oxide',sort=False).agg(low=('low','max'),high=('high','min'),P10_max=('P10','max'),P90_min=('P90','min'))
        c['P10_P90_overlap']=c.P10_max<=c.P90_min
        assert (c.low<=c.high).all()
        c.to_csv(data/'Intersection_molpct.csv',encoding='utf-8-sig')
        print(c.to_string(),flush=True)
pd.DataFrame(rank).to_csv(data/'SHAP_rank.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(checks).to_csv(data/'Checks.csv',index=False,encoding='utf-8-sig')

