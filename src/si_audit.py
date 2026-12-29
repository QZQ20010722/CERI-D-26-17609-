"""Audit intersected training ranges, error contributions and SI scatter eligibility."""
from pathlib import Path
import numpy as np,pandas as pd
import openpyxl
from scipy.spatial import cKDTree
from scipy.stats import linregress
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import joblib,hashlib
root=Path(__file__).resolve().parents[1]
out=root/'results/analysis'
out.mkdir(parents=True,exist_ok=True)
def save(df,name):pd.DataFrame(df).to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
spl=pd.read_csv(root/'data/Split_assignments.csv')
tab=pd.read_csv(root/'results/ml/Table1_all20.csv').query('rank_MSE==1').set_index('prop')
models={};data={};tr={};trees={};ranges=[];tails=[];tests=[];ols=[];predstats=[]
for p in ['Den','You','Tg','Tl','Tx']:
    d=pd.read_csv(root/'data/cleaned'/('GA '+p+'1.csv'))
    ox=list(d.columns[:15]);data[p]=d
    s=spl[spl.prop==p].sort_values('source_index')
    u,v=train_test_split(np.arange(len(d)),test_size=.2,random_state=42)
    tr[p]=s[s.set=='train'].source_index.values
    assert np.array_equal(np.sort(u),tr[p]) and np.array_equal(np.sort(v),s[s.set=='test'].source_index.values)
    assert not np.intersect1d(u,v).size and np.array_equal(np.arange(len(d)),s.source_index)
    f=d.iloc[tr[p]][ox]
    if p!='Tx':
        for scope,a in [('training',f),('full',d[ox])]:
            for c in ox:
                vals=a[c]*100;pos=vals[vals>0]
                ranges.append(dict(prop=p,scope=scope,oxide=c,n_train=len(a),n_positive=len(pos),low=vals.min(),high=vals.max(),P10=pos.quantile(.1),P90=pos.quantile(.9)))
    model=tab.loc[p,'model']
    if p in ['Tg','Tl']:
        trees[p]=cKDTree(f.div(f.sum(axis=1),axis=0).to_numpy()*100)
        path=root/'models'/f'{p}_{model}.joblib'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==pd.read_csv(root/'results/ml/Audit.csv').set_index(['prop','model']).loc[(p,model),'weight_sha256']
        models[p]=joblib.load(path);models[p].set_params(n_jobs=1)
    z=pd.read_csv(root/'results/ml/predictions'/f'{p}_{model}_pred.csv').query("subset=='test'").sort_values('source_index')
    assert np.array_equal(z.source_index,np.sort(v))
    y=z.y.to_numpy();x=z.pred.to_numpy()
    np.testing.assert_allclose(y,d.iloc[np.sort(v),15])
    n=len(y);e=x-y;ss=e@e;sst=((y-y.mean())**2).sum()
    assert np.isclose(ss/n,tab.loc[p,'MSE_test']) and np.isclose(1-ss/sst,tab.loc[p,'R2_test'])
    predstats.append(dict(prop=p,model=model,n=n,MSE=ss/n,R2=1-ss/sst,variance_y_ddof0=sst/n,implied_variance=(ss/n)/(1-(1-ss/sst)),residual_variance_ddof0=e.var(),bias=e.mean(),bias_squared=e.mean()**2))
    assert np.isclose(ss/n,e.var()+e.mean()**2)
    order=np.argsort(-abs(e),kind='stable');r=e[order]
    row=dict(prop=p,model=model,n=n,RMSE=(ss/n)**.5,MedAE=np.median(abs(e)),SSE=ss)
    for q in [1,5]:
        k=int(np.ceil(n*q/100))
        row.update({f'top{q}_n':k,f'top{q}_SSE_pct':100*np.sum(r[:k]**2)/ss,f'remaining{100-q}_RMSE':np.mean(r[k:]**2)**.5})
    tails.append(row)
    fit=linregress(x,y)
    res=y-fit.intercept-fit.slope*x
    SSE=res@res;SSR=sst-SSE;F=SSR/(SSE/(n-2))
    for term,df,a in [('Regression',1,SSR),('Residual',n-2,SSE),('Total',n-1,sst)]:
        ols.append(dict(prop=p,model=model,term=term,df=df,SS=a,MS=a/df if term!='Total' else None,F=F if term=='Regression' else None,p_value=('<0.001' if fit.pvalue<.001 else str(fit.pvalue)) if term=='Regression' else None,intercept=fit.intercept if term=='Regression' else None,slope=fit.slope if term=='Regression' else None,OLS_R2=fit.rvalue**2 if term=='Regression' else None))
    if p in ['Tg','Tl','Tx']:
        tests.append(pd.DataFrame(dict(prop=p,source_index=z.source_index.values[order],observed=y[order],predicted=x[order],error=r,error_sq=r*r,rank=np.arange(n)+1,cumulative_share_pct=100*np.cumsum(r*r)/ss)))
save(tails,'R1_2_error_contribution');save(ols,'R1_2_regression_ANOVA');save(predstats,'R1_2_variance');save(pd.concat(tests),'R1_2_residuals')
print(pd.DataFrame(tails).round(4).to_string(index=False),flush=True)
ranges=pd.DataFrame(ranges)
train=ranges[ranges.scope=='training'].drop(columns='scope').set_index(['prop','oxide']).sort_index()
prior=pd.read_csv(root/'results/shap/Training_ranges_4.csv').set_index(['prop','oxide']).sort_index()
np.testing.assert_allclose(train,prior.loc[train.index,train.columns],rtol=1e-10,atol=1e-11)
save(ranges,'ranges_training_vs_full')
def intersect(scope):
    return ranges[ranges.scope==scope].groupby('oxide',sort=False).agg(low=('low','max'),high=('high','min'),P10_max=('P10','max'),P90_min=('P90','min'))
a=intersect('training');b=intersect('full')
orig=pd.read_csv(root/'results/shap/Intersection_molpct.csv').set_index('oxide')
np.testing.assert_allclose(a,orig.loc[a.index,a.columns],atol=1e-11)
audit=a.add_prefix('train_').join(b.add_prefix('full_'))
audit['max_change']=abs(a-b).max(axis=1)
save(audit.reset_index(),'intersection_check')
print(audit.round(4).to_string(),flush=True)
TOL=.1
lim=pd.read_csv(out/'Ternary_limits.csv',index_col='oxide').loc[ox]
def in_range(z):
    return (z[ox].ge(lim.low-1e-9) & z[ox].le(lim.high+1e-9)).all(axis=1)
def match(z):
    X=z[ox].to_numpy(dtype=float)
    X=100*X/X.sum(axis=1,keepdims=True)
    for p in ['Tg','Tl']:
        dist,ix=trees[p].query(X,p=np.inf)
        z['d_'+p]=dist;z['nearest_'+p]=tr[p][ix]
        z['overlap_'+p]=dist<=TOL+1e-9
        z['exact_'+p]=dist<1e-9
    z['keep']=~(z.overlap_Tg|z.overlap_Tl)
    assert (z.loc[z.keep,['d_Tg','d_Tl']].min(axis=1)>.1).all()
    return z
def predict(z):
    X=z[ox].to_numpy(dtype=float)
    for p in ['Tg','Tl']:z['pred_'+p]=models[p].predict(X/100).astype(float)
    z['Trg']=z.pred_Tg/z.pred_Tl
    return z
lab=pd.read_csv(root/'data/reference/Ternary_69.csv')
lab[ox]=lab[ox].div(lab[ox].sum(axis=1),axis=0)*100
lab=predict(match(lab))
old=pd.read_csv(out/'ternary_69.csv')
assert np.array_equal(lab.keep,old.keep)
np.testing.assert_allclose(lab.Trg,old.pred_Trg,atol=1e-7)
lab['status']=np.where(lab.label==1,'Glass','Non-glass')
lab['plotted']=True
lab['within_limits']=in_range(lab)
assert lab.within_limits.all()
lab['primary_evaluation']=True
lab['strict_evaluation']=lab.keep & (lab.strict!='uncertain')
save(lab,'SI_labeled_audit')
counts=[];allbg=[];allpts=[];allrows=[]
ref=root/'data/reference'
raw_source=all((ref/'SI_S2'/(name+'.xlsx')).is_file() for name in ('SAC','SAM','SAL','SAY'))
source=pd.read_csv(ref/'ternary_eligible.csv',float_precision='round_trip')
export_counts=pd.read_csv(ref/'export_counts.csv').set_index('system').export_rows
for syst,mo in zip(['SAC','SAM','SAL','SAY'],['CaO','MgO','Li2O','Y2O3']):
    if raw_source:
        w=openpyxl.load_workbook(root/'data/reference/SI_S2'/(syst+'.xlsx'),read_only=True,data_only=True)
        records=w.active.iter_rows(min_row=5,values_only=True);heads=next(records)
        assert heads[-1]==mo+' (mol%)'
        df=pd.DataFrame(records,columns=['table_id','glass_no','year','SiO2','Al2O3',mo])
        w.close()
        df['system']=syst;df['sheet_row']=df.index+6
        n_export=len(df)
    else:
        # The public input starts after the ternary eligibility filter.
        df=source.loc[source.system==syst,['table_id','glass_no','year','SiO2','Al2O3',mo,'system','sheet_row']].copy()
        n_export=int(export_counts.loc[syst])
    cs=['SiO2','Al2O3',mo]
    g=df[cs].apply(pd.to_numeric,errors='coerce')
    df['total_molpct']=g.sum(axis=1,min_count=3)
    ok=(g>0).all(axis=1)&(abs(df.total_molpct-100)<=.1+1e-9)
    if not raw_source:assert ok.all()
    df['eligible']=ok
    allrows.append(df)
    good=df[ok].copy()
    good[cs]=g.loc[ok].div(g.loc[ok].sum(axis=1),axis=0)*100
    for k in ox:
        if k not in cs:good[k]=0.
    good=match(good)
    keep=good[good.keep].copy()
    keys=keep[cs].round(8)
    uniq=keep.loc[~keys.duplicated()].copy()
    uniq['records']=keys.groupby(cs,sort=False)['SiO2'].transform('size').loc[uniq.index]
    uniq['within_limits']=in_range(uniq)
    eligible=uniq.loc[uniq.within_limits].copy()
    eligible=predict(eligible)
    for key in ['pred_Tg','pred_Tl','Trg']:uniq[key]=eligible[key]
    good['within_limits']=in_range(good)
    good['unique_after_overlap']=good.index.isin(uniq.index)
    good['plotted']=good.index.isin(eligible.index)
    labels=lab[lab.system==syst]
    valid=labels[labels.keep]
    allbg.append(good);allpts.append(eligible)
    row=dict(system=syst,export_rows=n_export,eligible=len(good),excluded_nonternary=n_export-len(good),exact_any=(good.exact_Tg|good.exact_Tl).sum(),overlap_Tg=good.overlap_Tg.sum(),overlap_Tl=good.overlap_Tl.sum(),overlap_both=(good.overlap_Tg&good.overlap_Tl).sum(),excluded_overlap=(~good.keep).sum(),retained_rows=len(keep),duplicates_removed=len(keep)-len(uniq),plotted=len(eligible),min_d_Tg=eligible.d_Tg.min(),min_d_Tl=eligible.d_Tl.min(),covered_060=(uniq.Trg>=.60).sum(),covered_050=(uniq.Trg>=.50).sum(),label_input=len(labels),label_plotted=len(labels),label_glass=(labels.label==1).sum(),label_negative=(labels.label!=1).sum(),label_overlap=(~labels.keep).sum(),label_nonoverlap=len(valid),strict_n=(valid.strict!='uncertain').sum())
    assert row['excluded_overlap']==row['overlap_Tg']+row['overlap_Tl']-row['overlap_both']
    row['label_primary_n']=len(labels)
    row['unique_before_screen']=len(good[cs].round(8).drop_duplicates())
    row['unique_overlap']=row['unique_before_screen']-len(uniq)
    row['background_in_range']=len(eligible)
    row['background_outside']=len(uniq)-len(eligible)
    counts.append(row)
    print(row,flush=True)
save(counts,'SI_summary')
save(pd.concat(allbg),'SI_background_audit');save(pd.concat(allpts),'SI_background_points')
if raw_source:save(pd.concat(allrows),'SI_export_rows')
print('openpyxl',openpyxl.__version__)
