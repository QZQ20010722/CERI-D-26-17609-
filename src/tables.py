"""Build manuscript-facing CSV files from numeric outputs, without rounding."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / 'results/tables'
out.mkdir(parents=True, exist_ok=True)

def load(name):
    return pd.read_csv(ROOT / 'results' / name, float_precision='round_trip')

def save(df, name):
    df.to_csv(out / (name + '.csv'), index=False)
    print(f'{name}: {len(df)} rows')

models = load('ml/Table1_all20.csv')
keys = ['prop','model']
save(models[keys+['train_n','rank_MSE','best_trial','MSE_CV','MSE_sd','RMSE_CV','R2_CV','MAE_CV','MedAE_CV']], 'table1_cv')
save(models[keys+['n_test','MSE_test','RMSE_test','R2_test','MAE_test','MedAE_test']], 'tableS2_test')
var = models[keys+['n_test','MSE_test','R2_test']].copy()
var['implied_variance'] = var.MSE_test / (1-var.R2_test)
splits = pd.read_csv(ROOT/'data/Split_assignments.csv')
observed = {}
for prop, group in splits.query("set=='test'").groupby('prop'):
    frame = pd.read_csv(ROOT/f'data/cleaned/GA {prop}1.csv')
    observed[prop] = frame.iloc[group.source_index, -1].var(ddof=0)
var['observed_variance'] = var.prop.map(observed)
np.testing.assert_allclose(var.implied_variance, var.observed_variance, rtol=1e-8)
save(var, 'test_variance')

pr = load('ml/L1_L2_predictions.csv').query("input=='normalized'").set_index('sample')
ac = load('analysis/acoustic_check.csv').set_index('sample')
exp = pd.read_csv(ROOT/'data/reference/measurement_summary.csv').set_index('sample')
ac['Tg_K'] = exp.Tg_K
rows = []
for prop, unit, model, pred, obs, sd, method in [
    ('E','GPa','GBM','E_GPa','E_GPa','propagated_sd','first-order propagated SD'),
    ('rho','g/cm3','GBM','rho_g_cm3','rho','rho_sd','three specimens'),
    ('E/rho','MJ/kg','derived','E_over_rho_MJ_kg','specific_MJ_kg','specific_sd','three positions'),
    ('Tg','K','XGB','Tg_K','Tg_K',None,'SD unavailable')]:
    for sample in ('L1','L2'):
        a, b = pr.loc[sample,pred], ac.loc[sample,obs]
        rows.append([prop,unit,model,sample,a,b,ac.loc[sample,sd] if sd else None,method,100*abs(a/b-1)])
save(pd.DataFrame(rows,columns=['property','unit','model','sample','predicted','measured','SD','basis','APE_pct']), 'table5_experiments')
labels = load('analysis/ternary_rates.csv')
grid = load('analysis/grid_sensitivity.csv')
focus = labels.query("group=='all69' and system=='All' and threshold in [0.58,0.60,0.63,0.67]").copy()
focus['accuracy_pct'] = 100*(focus.TP+focus.TN)/focus.n
focus = focus.merge(grid[['threshold','base','accepted','rejected']],on='threshold',validate='one_to_one')
focus = focus.rename(columns={c:'grid_'+c for c in ['base','accepted','rejected']})
assert len(focus)==4 and focus.n.eq(69).all()
save(focus.sort_values('threshold', ascending=False), 'thresholds')
runs = load('ga/runs.csv')
grid = load('ga/grid_summary.csv').iloc[0]
rows = []
for k in ['total','unique','predict_calls']:
    rows.append([k,int(grid[k]),len(runs),runs[k].mean(),runs[k].std(),100*runs[k].mean()/grid[k]])
save(pd.DataFrame(rows,columns=['measure','grid','GA_runs','GA_mean','GA_SD','GA_pct_of_grid']), 'ga_cost')

