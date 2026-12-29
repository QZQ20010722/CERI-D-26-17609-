"""Reproduce winning trials, freeze CV decisions, then evaluate the holdout."""
from search_cv import *
import joblib,gc
from sklearn.metrics import r2_score
weights=root/'models'
detail=data/'predictions'
detail.mkdir(parents=True,exist_ok=True)
keys=[p+'_'+m for p in props for m in models]
def save(df,path):
    atomic(path,'\ufeff'+pd.DataFrame(df).to_csv(index=False,lineterminator='\n'))
def read(path):return pd.read_csv(path,float_precision='round_trip')
def trialinfo(key):
    df=read_trials(key)
    assert len(df)==100 and list(df.trial)==list(range(1,101)) and np.isfinite(df[foldcols]).all().all()
    np.testing.assert_allclose(df[foldcols].mean(axis=1),df.MSE,rtol=1e-12)
    par=json.loads((out/(key+'.json')).read_text())
    win=df.loc[df.MSE.idxmin()]
    for k,v in par.items():
        assert (v is None and pd.isna(win[k])) or win[k]==v,(key,k,win[k],v)
    return df,par,win
def metrics(y,p):
    e=p.astype(float)-y
    return dict(n=len(y),MSE=float(np.mean(e**2)),RMSE=float(np.mean(e**2)**.5),R2=float(r2_score(y,p)),MAE=float(np.mean(abs(e))),MedAE=float(np.median(abs(e))))
def verify(key):
    p,m=key.split('_')
    df,par,win=trialinfo(key)
    a,tr,te=source(p)
    x=a.values[tr,:15];y=a.values[tr,15]
    def fold(i,u,v):
        cl=models[m](**par).fit(x[u],y[u])
        pred=cl.predict(x[v]).astype(float)
        met=metrics(y[v],pred)
        np.testing.assert_allclose(met['MSE'],win['fold'+str(i)],rtol=1e-9,atol=1e-12)
        row=dict(prop=p,model=m,trial=int(win.trial),fold=i,ntrain=len(u),train_RMSE=metrics(y[u],cl.predict(x[u]))['RMSE'],**met)
        return row,pd.DataFrame(dict(prop=p,model=m,source_index=tr[v],fold=i,y=y[v],OOF=pred,error=pred-y[v]))
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=[pool.submit(fold,i,u,v) for i,(u,v) in enumerate(KFold(5).split(x),1)]
        rows,oof=zip(*(r.result() for r in results))
    pred=pd.concat(oof,ignore_index=True)
    assert np.array_equal(pred.source_index,tr)
    save(pred,detail/(key+'_OOF.csv'))
    save(rows,detail/(key+'_folds.csv'))
    log('verified',key,win.MSE)
def freeze():
    folds=[];searchrows=[];pars={};trials=[]
    for key in keys:
        p,m=key.split('_');df,par,win=trialinfo(key)
        raw=out/(key+'.csv')
        if b'\r\r\n' in raw.read_bytes():
            atomic(raw,raw.read_bytes().replace(b'\r\r\n',b'\r\n').decode())
        folds.append(read(detail/(key+'_folds.csv')))
        np.testing.assert_allclose(folds[-1].MSE,win[foldcols].values.astype(float),rtol=1e-9)
        pars[key]=par
        trials.append(df.drop(columns="MSE").assign(prop=p,model=m).melt(id_vars=['prop','model','trial'],value_vars=foldcols,var_name='fold',value_name='MSE'))
        searchrows.append(dict(prop=p,model=m,algorithm=('anneal' if m=='XGB' else 'TPE'),trials=len(df),best_trial=int(win.trial),best_MSE=win.MSE,**par))
    alltrials=pd.concat(trials,ignore_index=True)
    alltrials['fold']=alltrials.fold.str[4:].astype(int)
    assert len(alltrials)==10000 and not alltrials.duplicated(['prop','model','trial','fold']).any()
    save(alltrials.sort_values(['prop','model','trial','fold']),data/'Search_10000_folds.csv')
    f=pd.concat(folds,ignore_index=True)
    assert len(f)==100 and not f.duplicated(['prop','model','fold']).any()
    s=f.groupby(['prop','model']).agg(train_n=('n','sum'),MSE=('MSE','mean'),MSE_sd=('MSE','std'),R2=('R2','mean'),RMSE=('RMSE','mean'),MAE=('MAE','mean'),MedAE=('MedAE','mean'),best_trial=('trial','first')).reset_index()
    s['rank_MSE']=s.groupby('prop').MSE.rank(method='min').astype(int)
    s=s.sort_values(['prop','rank_MSE'])
    assert len(s)==20 and len(s.query('rank_MSE==1'))==5
    save(f,data/'CV_folds.csv');save(s,data/'CV_summary.csv')
    save(searchrows,data/'Best_parameters.csv')
    save(s.query('rank_MSE==1'),data/'Selected_by_CV.csv')
    dump(data/'parameters.json',pars)
    log('CV selection frozen',s.query('rank_MSE==1')[['prop','model']].values.tolist())
    return s,pars
def refit(key,par):
    p,m=key.split('_')
    a,tr,te=source(p)
    x=a.values[:,:15];y=a.values[:,15]
    cl=models[m](**par).fit(x[tr],y[tr])
    dest=weights/(key+'.joblib')
    joblib.dump(cl,dest,compress=3)
    pred=cl.predict(x[te]);del cl;gc.collect()
    cl=joblib.load(dest)
    np.testing.assert_allclose(pred,cl.predict(x[te]),rtol=1e-12)
    rows=[];frames=[]
    for subset,ix in [('train',tr),('test',te)]:
        v=cl.predict(x[ix]).astype(float)
        met=metrics(y[ix],v)
        np.testing.assert_allclose(met['MSE']/(1-met['R2']),np.var(y[ix]),rtol=1e-8)
        rows.append(dict(prop=p,model=m,subset=subset,**met))
        frames.append(pd.DataFrame(dict(prop=p,model=m,source_index=ix,subset=subset,y=y[ix],pred=v,error=v-y[ix])))
    save(pd.concat(frames),detail/(key+'_pred.csv'))
    save(rows,detail/(key+'_scores.csv'))
    log('refitted',key)
def finish(s):
    scores=pd.concat([read(detail/(k+'_scores.csv')) for k in keys],ignore_index=True)
    save(scores,data/'Train_test_scores.csv')
    tabs=s.rename(columns={c:c+'_CV' for c in ['MSE','RMSE','R2','MAE','MedAE']})
    for subset in ['test','train']:
        z=scores[scores.subset==subset].drop(columns='subset')
        tabs=tabs.merge(z.rename(columns={c:c+'_'+subset for c in z.columns[2:]}),on=['prop','model'],validate='one_to_one')
    assert len(tabs)==20 and (tabs.n_train==tabs.train_n).all()
    tabs=tabs.drop(columns='n_train')
    save(tabs,data/'Table1_all20.csv')
    log('Verified 20 groups and 10000 search folds')
def main():
    todo=keys.copy()
    while todo:
        for key in todo[:]:
            if not (out/(key+'.json')).exists():continue
            if '--force' in sys.argv or not (detail/(key+'_folds.csv')).exists():verify(key)
            todo.remove(key)
        if todo:
            if '--watch' not in sys.argv:raise RuntimeError('Pending '+str(todo))
            time.sleep(20)
    s,pars=freeze()
    for key in keys:
        if '--force' in sys.argv or not ((detail/(key+'_scores.csv')).exists() and (weights/(key+'.joblib')).exists()):
            refit(key,pars[key]);gc.collect()
    finish(s)
if __name__=='__main__':main()
