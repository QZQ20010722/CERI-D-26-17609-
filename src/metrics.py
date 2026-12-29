"""Recheck holdouts, matched ratios, ternary rates, SHAP, and threshold counts."""
from pathlib import Path
import numpy as np,pandas as pd,joblib
from scipy.spatial import cKDTree
src=Path(__file__).resolve().parents[1]
out=src/'results/analysis'
old=src/'data/reference'
def save(d,name):
    pd.DataFrame(d).to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
def data(p):
    return pd.read_csv(src/'data'/'cleaned'/f'GA {p}1.csv')
t=pd.read_csv(src/'results/ml/Table1_all20.csv')
split=pd.read_csv(src/'data/Split_assignments.csv')
occ=pd.read_csv(out/'Fig02_occurrence.csv')
t['test_var']=t.MSE_test/(1-t.R2_test)
tx=[]
stats=[]
paired={}
shstats=[]
db=pd.read_csv(old/'Ternary_69.csv')
ox=list(db.columns[:15])
tern=db[ox+['system','file_row','Kod','RefIDs','SLeg','label','strict']].copy()
for p,m in zip(t.prop,t.model):
    d=data(p)
    assert list(d.columns[:15])==ox
    z=pd.read_csv(src/'results/ml/predictions'/f'{p}_{m}_pred.csv').query("subset=='test'").sort_values('source_index')
    assert np.array_equal(z.source_index,split.query("prop==@p and set=='test'").source_index.sort_values())
    assert np.allclose(z.y,d.iloc[z.source_index,15])
    e=np.sort((z.pred-z.y).values**2)[::-1]
    r=t.query('prop==@p and model==@m').iloc[0]
    assert np.isclose(e.mean(),r.MSE_test) and np.isclose(z.y.var(ddof=0),r.test_var)
    if p=='Tx':tx.append(dict(model=m,n=len(z),MSE=r.MSE_test,R2=r.R2_test,implied_variance=r.test_var,actual_variance=z.y.var(ddof=0)))
    if r.rank_MSE!=1:continue
    o=occ[occ.prop==p].set_index('oxide').loc[ox]
    assert (o.total==len(d)).all() and np.array_equal(o.positive_n,(d[ox]>0).sum().values)
    stats.append(dict(prop=p,model=m,n=len(d),n_test=len(z),RMSE_test=np.sqrt(e.mean()),MedAE_test=np.median(np.sqrt(e)),
                top1_n=int(np.ceil(.01*len(e))),top1_SSE_pct=e[:int(np.ceil(.01*len(e)))].sum()/e.sum()*100,
                top5_n=int(np.ceil(.05*len(e))),top5_SSE_pct=e[:int(np.ceil(.05*len(e)))].sum()/e.sum()*100))
    sh=pd.read_csv(src/'results/shap'/f'SHAP_{p}.csv').sort_values('source_index')
    assert np.allclose(sh.pred,z.pred)
    for f in ox:
        q=sh[sh[f]>0]
        shap='shap_'+f
        shstats.append(dict(prop=p,oxide=f,nonzero=len(q),mean_abs_all=sh[shap].abs().mean(),
            median_present=q[shap].median(),positive_pct=100*(q[shap]>0).mean(),
            spearman_all=sh[f].corr(sh[shap],method='spearman'),spearman_present=q[f].corr(q[shap],method='spearman')))
    if p in ['Tg','Tl']:
        w=d.iloc[z.source_index][ox].copy()
        w[p]=z.y.values
        w['pred_'+p]=z.pred.values
        paired[p]=w
        train=d.iloc[split.query("prop==@p and set=='train'").source_index][ox]
        dist=cKDTree(train.div(train.sum(axis=1),axis=0).values*100).query(db[ox].values*100,p=np.inf)[0]
        assert np.isfinite(dist).all()
        tern['d_'+p]=dist
        model=joblib.load(src/'models'/f'{p}_{m}.joblib')
        model.set_params(n_jobs=1)
        tern['pred_'+p]=model.predict(db[ox].values).astype(float)
save(tx,'Tx_check')
save(shstats,'SHAP_trends')
save(stats,'selected_test_errors')
w=paired['Tg'].merge(paired['Tl'],on=ox,validate='one_to_one')
w['obs']=w.Tg/w.Tl
w['pred']=w.pred_Tg/w.pred_Tl
w['error']=w.pred-w.obs
w['cross']=(w.obs>=.6)!=(w.pred>=.6)
save(w,'paired_T_rg')
bs=np.random.default_rng(42).choice(w.error.values,(20000,len(w)))
ci=[]
for name,fn in [('MedAE',lambda v:np.median(np.abs(v),axis=-1)),('RMSE',lambda v:np.mean(v**2,axis=-1)**.5)]:
    lo,hi=np.quantile(fn(bs),[.025,.975])
    ci.append(dict(metric=name,n=len(w),estimate=fn(w.error.values),lower95=lo,upper95=hi,cross=int(w.cross.sum()),
                   pred_only=int(((w.pred>=.6)&(w.obs<.6)).sum()),obs_only=int(((w.pred<.6)&(w.obs>=.6)).sum())))
save(ci,'paired_summary')
tern['d_min']=tern[['d_Tg','d_Tl']].min(axis=1)
tern['keep']=tern.d_min>.1+1e-9
assert tern.keep.sum()==64
tern['pred_Trg']=tern.pred_Tg/tern.pred_Tl
tern['pass060']=tern.pred_Trg>=.60
tern['primary_evaluation']=True
assert len(tern)==69 and tern.label.isin([1,2,3]).all()
for cutoff in [.50,.55,.58,.60,.62,.63,.67]:
    pos=tern.label.eq(1)
    pred=tern.pred_Trg.ge(cutoff)
    tern[f'outcome_{round(100*cutoff):03d}']=np.where(pos,np.where(pred,'TP','FN'),np.where(pred,'FP','TN'))
save(tern,'ternary_69')
res=[]
for th in [.50,.55,.58,.60,.62,.63,.67]:
    for s in ['SAY','SAC','SAM','SAL','All']:
        for group in ['all69','nonoverlap','strict']:
            z=tern if group=='all69' else tern[tern.keep]
            if s!='All':z=z[z.system==s]
            if group=='strict':z=z[z.strict!='uncertain']
            g=z.label==1
            hit=z.pred_Trg>=th
            fp=(hit&~g).sum()
            fn=(~hit&g).sum()
            res.append(dict(threshold=th,system=s,group=group,n=len(z),positive=g.sum(),negative=(~g).sum(),TP=(hit&g).sum(),TN=(~hit&~g).sum(),FP=fp,FN=fn,FPR_pct=100*fp/(~g).sum() if (~g).sum() else np.nan,FNR_pct=100*fn/g.sum() if g.sum() else np.nan))
save(res,'ternary_rates')
print(pd.DataFrame(stats).round(4).to_string(index=False))
print(pd.DataFrame(ci).round(5).to_string(index=False))
print(pd.DataFrame(res).query('threshold==0.60').to_string(index=False))
print(pd.DataFrame(tx).to_string(index=False))
print(pd.DataFrame(shstats).query("oxide=='Li2O'").to_string(index=False))

grid=pd.read_csv(src/'results/ga/grid.csv')
base=grid[(np.hypot(grid.E_GPa-95,30*(grid.rho-2.60))<1)&(abs(grid.specific/36.54-1)<=.01)&(grid.a==0)]
save([dict(threshold=t,base=len(base),accepted=int((base.Trg>=t).sum()),rejected=int((base.Trg<t).sum()),
    **{'within_'+i['metric']:int((abs(base.Trg-t)<=i['estimate']).sum()) for i in ci})
    for t in [.50,.55,.58,.60,.62,.63,.67]],'grid_sensitivity')
g=pd.read_csv(src/'data/reference/gamma_onset.csv')
assert len(g)==35
gg=pd.read_csv(out/'Fig06_onset35.csv')
assert np.allclose(g.CrystallizationOnset/(g.Tg+g.Tliquidus),gg.gamma)
assert np.allclose(g.Tg/g.Tliquidus,gg.Trg)
ref=pd.read_csv(old/'Fig06_Trg1511.csv')
assert len(ref)==1511 and ref.n_records.sum()==1674
np.testing.assert_allclose(ref.Trg,ref.Tg/ref.Tliquidus)
save([dict(series=k,n=len(v),p10=v.quantile(.1),median=v.median(),p90=v.quantile(.9),passing=int((v>=t).sum()),threshold=t)
    for k,v,t in [('gamma35',gg.gamma,.4),('Trg35',gg.Trg,.6),('Trg1511',ref.Trg,.6)]],'criterion_scope')

