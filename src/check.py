"""Release checks. Only --predict deserializes the five selected estimators."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold

root=Path(__file__).resolve().parents[1]
def read(name):
    return pd.read_csv(root/name,float_precision='round_trip')

def digest(name):
    return hashlib.sha256((root/name).read_bytes()).hexdigest()

def close(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-10)

tab=read('results/ml/Table1_all20.csv')
winners=read('results/ml/Selected_by_CV.csv').set_index('prop')
folds=read('results/ml/CV_folds.csv')
split=read('data/Split_assignments.csv')
audit=read('results/ml/Audit.csv').set_index(['prop','model'])
params=json.loads((root/'results/ml/parameters.json').read_text(encoding='utf-8-sig'))
files=read('data/provenance/property_files.csv')
assert len(tab)==len(params)==20 and len(folds)==100 and len(winners)==len(files)==5
assert len(split)==54778 and not split.duplicated(['prop','source_index']).any()
assert winners.model.to_dict()=={'Den':'GBM','You':'GBM','Tg':'XGB','Tl':'XGB','Tx':'GBM'}
metrics=['MSE','RMSE','R2','MAE','MedAE']
for meta in files.itertuples():
    p=meta.prop
    name='data/cleaned/'+meta.filename
    assert digest(name)==meta.sha256, name
    frame=pd.read_csv(root/name)
    assert meta.rows==len(frame) and frame.columns[-1]==meta.target and frame.shape[1]==16
    assert not frame.duplicated(list(frame.columns[:15])).any()
    x,y=frame.values[:,:15],frame.values[:,15]
    s=split[split.prop==p].sort_values('source_index')
    tr,te=train_test_split(np.arange(len(s)),test_size=.2,random_state=42)
    assert np.array_equal(s.source_index,np.arange(len(frame)))
    assert np.array_equal(np.sort(te),s[s.set=='test'].source_index)
    assert np.array_equal(np.sort(tr),s[s.set=='train'].source_index)
    assert s.loc[s.set=='test','fold'].eq(0).all()
    for i,(_,v) in enumerate(KFold(5).split(tr),1):
        assert np.array_equal(s[s.fold==i].source_index,np.sort(tr[v]))
    group=tab[tab.prop==p].sort_values('MSE_CV')
    assert set(group.model)=={'GBM','KNN','RF','XGB'} and group.iloc[0].model==winners.loc[p,'model']
    for row in group.itertuples():
        m=row.model
        key=f'{p}_{m}'
        trials=read(f'results/search/{key}.csv')
        assert np.array_equal(trials.trial,np.arange(1,101))
        close(trials.MSE,trials[[f'fold{i}' for i in range(1,6)]].mean(axis=1))
        close(trials.MSE.min(),row.MSE_CV)
        win=trials.loc[trials.MSE.idxmin()]
        assert win.trial==row.best_trial
        assert json.loads((root/f'results/search/{key}.json').read_text())==params[key]
        for k,value in params[key].items():
            assert (value is None and pd.isna(win[k])) or win[k]==value,(key,k)
        g=folds[(folds.prop==p)&(folds.model==m)].sort_values('fold')
        assert list(g.fold)==[1,2,3,4,5] and g.n.sum()==row.train_n==len(tr)
        for k in metrics:
            close(g[k].mean(),getattr(row,k+'_CV'))
        z=read(f'results/ml/predictions/{key}_pred.csv').sort_values('source_index')
        oo=read(f'results/ml/predictions/{key}_OOF.csv').sort_values('source_index')
        assert np.array_equal(z.source_index,s.source_index) and np.array_equal(z.subset,s.set)
        assert np.array_equal(oo.source_index,np.sort(tr))
        assert np.array_equal(oo.fold,s[s.set=='train'].fold)
        close(z.y,y)
        close(oo.y,y[oo.source_index])
        close((oo.OOF-oo.y).pow(2).groupby(oo.fold).mean(),g.MSE)
        for subset,ix in [('train',tr),('test',te)]:
            delta=z.pred.to_numpy()[ix]-y[ix]
            mse=np.mean(delta**2)
            close([mse,np.sqrt(mse),1-mse/np.var(y[ix]),np.mean(abs(delta)),np.median(abs(delta))],
                  [getattr(row,k+'_'+subset) for k in metrics])
        if m==winners.loc[p,'model']:
            path=f'models/{key}.joblib'
            assert digest(path)==audit.loc[(p,m),'weight_sha256']
            if '--predict' in sys.argv:
                import joblib
                cl=joblib.load(root/path)
                close(cl.predict(x),z.pred)
                print('Reproduced',key,'on',len(frame),'rows',flush=True)
print('PASS: 54,778 rows, 20 models, 2,000 trials, five-fold assignments, test scores and selected model hashes.')
cur=read('results/analysis/learning_folds.csv')
assert len(cur)==125
for row in cur[cur.percent==100].itertuples():
    g=folds[(folds.prop==row.prop)&(folds.model==row.model)&(folds.fold==row.fold)].iloc[0]
    close([row.train_RMSE,row.val_RMSE],[g.train_RMSE,g.RMSE])
loc=read('results/analysis/local_details.csv')
summ=read('results/analysis/local_summary.csv')
assert set(loc.prop)=={'Den','You','Tg','Tl'} and len(loc)==80 and len(summ)==4
for row in summ.itertuples():
    g=loc[loc.prop==row.prop]
    assert g.source_index.nunique()==row.n==20
    assert set(g.source_index)<=set(split[(split.prop==row.prop)&(split.set=='test')].source_index)
    close(100*abs(g.predicted/g.observed-1).mean(),row.MAPE)
labels=read('results/analysis/ternary_69.csv')
si=read('results/analysis/SI_summary.csv')
assert len(labels)==69 and labels.keep.sum()==64 and si.plotted.sum()==2951
assert read('results/analysis/Ternary_grid_summary.csv').retained.sum()==67308
assert read('results/analysis/paired_summary.csv').n.eq(79).all()
for row in read('results/tables/thresholds.csv').itertuples():
    glass,hit=labels.label==1,labels.pred_Trg>=row.threshold
    assert row.FP==sum(~glass&hit) and row.FN==sum(glass&~hit)
exp=read('results/tables/table5_experiments.csv')
assert len(exp)==8 and set(exp.property)=={'E','rho','E/rho','Tg'}
close(100*abs(exp.predicted/exp.measured-1),exp.APE_pct)
for _,g in exp.groupby('sample'):
    vals=g.set_index('property')
    for k in ['predicted','measured']:
        close(vals.loc['E/rho',k],vals.loc['E',k]/vals.loc['rho',k])
    close(vals.loc['E','SD'],np.hypot(vals.loc['rho','SD']*vals.loc['E/rho','measured'],
                                      vals.loc['E/rho','SD']*vals.loc['rho','measured']))
print('PASS: learning curves, pooled L1/L2 neighbors, ternary screening, thresholds and specific modulus.')

