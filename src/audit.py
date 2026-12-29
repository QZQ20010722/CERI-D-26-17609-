"""Verify all twenty fits against their cleaned-table row indices."""
from refit import *
import hashlib
def verify_group(p,m):
    key=p+'_'+m
    a,tr,te=source(p)
    y=a.values[:,15]
    trials,par,win=trialinfo(key)
    vt=read(detail/(key+'_OOF.csv'))
    f=read(detail/(key+'_folds.csv'))
    assert np.array_equal(vt.source_index,tr)
    np.testing.assert_allclose(vt.y,y[tr])
    for i,(_,v) in enumerate(KFold(5).split(tr),1):
        z=vt[vt.fold==i]
        assert np.array_equal(z.source_index,tr[v]) and not set(te).intersection(z.source_index)
        for name,val in metrics(z.y.to_numpy(),z.OOF.to_numpy()).items():
            np.testing.assert_allclose(val,f[f.fold==i][name].item(),rtol=1e-9)
    saved=read(detail/(key+'_pred.csv'))
    tab=read(data/'Table1_all20.csv').query('prop==@p and model==@m').iloc[0]
    assert int(tab.best_trial)==int(win.trial)
    np.testing.assert_allclose(tab.MSE_CV,trials.MSE.min(),rtol=1e-9)
    cl=joblib.load(weights/(key+'.joblib'))
    assert all(cl.get_params()[k]==v for k,v in par.items())
    for subset,ix in [('train',tr),('test',te)]:
        g=saved[saved.subset==subset]
        assert np.array_equal(g.source_index,ix)
        np.testing.assert_allclose(g.y,y[ix])
        np.testing.assert_allclose(cl.predict(a.values[ix,:15]),g.pred,rtol=1e-9,atol=1e-9)
        for name,val in metrics(g.y.to_numpy(),g.pred.to_numpy()).items():
            col='train_n' if subset=='train' and name=='n' else name+'_'+subset
            np.testing.assert_allclose(val,tab[col],rtol=1e-9)
    return dict(prop=p,model=m,n_train=len(tr),n_test=len(te),n_trials=len(trials),n_OOF=len(vt),test_in_CV=len(set(vt.source_index).intersection(te)),verified=True,weight_sha256=hashlib.sha256((weights/(key+'.joblib')).read_bytes()).hexdigest())
if __name__=='__main__':
    checks=[]
    for p in props:
        for m in models:
            checks.append(verify_group(p,m))
            log('audit',p,m)
            gc.collect()
    save(checks,data/'Audit.csv')
    log('PASS')

