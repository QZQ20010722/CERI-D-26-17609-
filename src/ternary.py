"""Screen each 0.5 mol% ternary lattice before using either temperature model."""
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split
root=Path(__file__).resolve().parents[1]
out=root/'results/analysis'
out.mkdir(parents=True,exist_ok=True)
spl=pd.read_csv(root/'data/Split_assignments.csv')
bounds=[]
for p in ['Tg','Tl']:
    d=pd.read_csv(root/'data/cleaned'/f'GA {p}1.csv')
    train=spl.loc[(spl.prop==p)&(spl.set=='train'),'source_index'].to_numpy()
    own,_=train_test_split(np.arange(len(d)),test_size=.2,random_state=42)
    np.testing.assert_array_equal(np.sort(train),np.sort(own))
    t=d.iloc[train,:15]*100
    bounds.append(pd.DataFrame({p+'_min':t.min(),p+'_max':t.max()}))
limits=pd.concat(bounds,axis=1)
limits['low']=limits[['Tg_min','Tl_min']].max(axis=1)
limits['high']=limits[['Tg_max','Tl_max']].min(axis=1)
limits.to_csv(out/'Ternary_limits.csv',index_label='oxide',encoding='utf-8-sig')
cols=list(limits.index)
assert (limits.low==0).all()
a,b=np.triu_indices(201)
simplex=np.column_stack([a,b-a,200-b])/2
systems={'SAY':'Y2O3','SAC':'CaO','SAM':'MgO','SAL':'Li2O'}
rows=[]
for system,oxide in systems.items():
    d=pd.DataFrame(simplex,columns=['SiO2','Al2O3','MO'])
    d['system']=system
    d[oxide]=d.MO
    rows.append(d)
z=pd.concat(rows,ignore_index=True)
x=z.reindex(columns=cols,fill_value=0).fillna(0)
assert np.allclose(x.sum(axis=1),100) and len(z)==81204
keep=(x.ge(limits.low-1e-9)&x.le(limits.high+1e-9)).all(axis=1)
z=z.loc[keep].copy()
x=x.loc[keep].to_numpy()/100
for p in ['Tg','Tl']:
    model=joblib.load(root/'models'/(p+'_XGB.joblib'))
    model.set_params(n_jobs=2)
    z[p]=model.predict(x).astype(float)
z['Trg']=z.Tg/z.Tl
z[['system','SiO2','Al2O3','MO','Tg','Tl','Trg']].to_csv(out/'Ternary_grid.csv',index=False)
stats=[]
for name,mo in systems.items():
    g=z[z.system==name]
    row=dict(system=name,third_oxide=mo,full=len(simplex),removed=len(simplex)-len(g),retained=len(g),SiO2_limit=limits.high.SiO2,Al2O3_limit=limits.high.Al2O3,MO_limit=limits.high[mo],SiO2_grid_max=g.SiO2.max(),Al2O3_grid_max=g.Al2O3.max(),MO_grid_max=g.MO.max(),min_Trg=g.Trg.min(),max_Trg=g.Trg.max(),below_color_scale=(g.Trg<.35).sum(),above_color_scale=(g.Trg>.72).sum())
    for th in [.5,.55,.58,.60,.62,.63,.67]:
        row[f'pass_{round(100*th):03}']=(g.Trg>=th).sum()
    stats.append(row)
pd.DataFrame(stats).to_csv(out/'Ternary_grid_summary.csv',index=False,encoding='utf-8-sig')
print(pd.DataFrame(stats).to_string(index=False))

# Sample the exact training limits for plotting only. Keep the uniform-grid denominator unchanged.
edges=[]
for system,oxide in systems.items():
    names=['SiO2','Al2O3',oxide]
    hi=limits.loc[names,'high'].to_numpy()
    assert min(hi[0]+hi[1],hi[1]+hi[2],hi[0]+hi[2])>100
    for i,cap in enumerate(hi):
        if abs(cap*2-round(cap*2))<1e-8: continue
        span=100-cap
        u=np.linspace(0,span,int(np.ceil(span*2))+1)
        xyz=np.zeros((len(u),3))
        xyz[:,i]=cap
        xyz[:,(i+1)%3]=u
        xyz[:,(i+2)%3]=span-u
        assert np.all(xyz<=hi+1e-9) and np.all(xyz>=0)
        fr=pd.DataFrame(xyz,columns=['SiO2','Al2O3','MO'])
        fr['system']=system
        fr['limit_oxide']=names[i]
        fr[oxide]=fr.MO
        edges.append(fr)
edge=pd.concat(edges,ignore_index=True)
xx=edge.reindex(columns=cols,fill_value=0).fillna(0).to_numpy()/100
for p in ['Tg','Tl']:
    model=joblib.load(root/'models'/(p+'_XGB.joblib'))
    model.set_params(n_jobs=2)
    edge[p]=model.predict(xx).astype(float)
edge['Trg']=edge.Tg/edge.Tl
edge[['system','SiO2','Al2O3','MO','Tg','Tl','Trg','limit_oxide']].to_csv(out/'Ternary_boundary_display.csv',index=False)
