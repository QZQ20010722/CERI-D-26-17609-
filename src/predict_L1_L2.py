from pathlib import Path
import pandas as pd,numpy as np,hashlib,joblib
root=Path(__file__).resolve().parents[1]
spec=pd.read_csv(root/'data/reference/L1_L2_Table4.csv')
audit=pd.read_csv(root/'results/ml/Audit.csv').set_index(['prop','model'])
sel=pd.read_csv(root/'results/ml/Selected_by_CV.csv').set_index('prop')
assert list(spec.Sample)==['L1','L2']
raw=spec.drop(columns='Sample')
np.testing.assert_allclose(raw.sum(axis=1),1.0001,atol=1e-12)
both=pd.concat([raw.div(raw.sum(axis=1),axis=0),raw],ignore_index=True)
res=pd.DataFrame({'sample':list(spec.Sample)*2,'input':['normalized']*2+['as_printed']*2})
res['sum_mol_pct']=both.sum(axis=1)*100
for p,m,name in [('Den','GBM','rho_g_cm3'),('You','GBM','E_GPa'),('Tg','XGB','Tg_K'),('Tl','XGB','Tl_K')]:
    assert sel.loc[p,'model']==m
    path=root/'models'/f'{p}_{m}.joblib'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==audit.loc[(p,m),'weight_sha256']
    cols=pd.read_csv(root/'data/cleaned'/f'GA {p}1.csv',nrows=0).columns[:-1]
    assert list(cols)==list(both.columns)
    x=both[cols].to_numpy()
    cl=joblib.load(path)
    assert cl.n_features_in_==15
    y=cl.predict(x).astype(float)
    np.testing.assert_allclose(y,[cl.predict(row[None,:])[0] for row in x],rtol=1e-8)
    res[name]=y
res['Trg']=res.Tg_K/res.Tl_K
res['Trg_ge_0.60']=res.Trg>=.6
res['Tg_C']=res.Tg_K-273.15
res['Tl_C']=res.Tl_K-273.15
res['E_over_rho_MJ_kg']=res.E_GPa/res.rho_g_cm3
res.to_csv(root/'results/ml/L1_L2_predictions.csv',index=False,encoding='utf-8-sig')
print(res.to_string(index=False))