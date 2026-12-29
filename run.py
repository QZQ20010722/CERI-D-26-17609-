"""Study commands. Run from the release root, or supply the path to this file."""
from pathlib import Path
import argparse
import hashlib
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.path.insert(0,str(ROOT/'src'))

def run(name,*args):
    print('Running',name,*args,flush=True)
    subprocess.run([sys.executable,'-B','-X','utf8','src/'+name+'.py',*args],check=True)

def integrity():
    lines = Path('SHA256SUMS.txt').read_text(encoding='utf-8-sig').splitlines()
    failures = []
    for line in lines:
        digest, name = line.split('  ',1)
        path = Path(name)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            failures.append(name)
    if failures:
        raise SystemExit('Missing or changed since packaging:\n'+'\n'.join(failures))
    print(f'PASS: {len(lines)} release file hashes.')

def prepare_ga():
    import pandas as pd
    winners = pd.read_csv('results/ml/Selected_by_CV.csv').set_index('prop')
    audit = pd.read_csv('results/ml/Audit.csv').set_index(['prop','model'])
    split = pd.read_csv('data/Split_assignments.csv')
    rows = []
    for prop,model in [('You','GBM'),('Den','GBM'),('Tg','XGB'),('Tl','XGB')]:
        assert winners.loc[prop,'model']==model
        path = Path(f'models/{prop}_{model}.joblib')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest==audit.loc[(prop,model),'weight_sha256']
        ix = split.loc[(split.prop==prop)&(split['set']=='train'),'source_index']
        x = pd.read_csv(f'data/cleaned/GA {prop}1.csv').iloc[ix,:15]
        for c in x:
            rows.append([path.name,digest,len(x),c,x[c].min(),x[c].max()])
    pd.DataFrame(rows,columns=['file','sha256','n_train','oxide','lo','hi']).to_csv('models/limits.csv',index=False)

def main():
    modes = ['integrity','check','verify','replay','predict','tables','figures','screen','ga','search','fit','learning','explain','rebuild']
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=modes)
    parser.add_argument('--workers',type=int,default=4,help='GA worker processes')
    parser.add_argument('--fresh',action='store_true',help='restart all search logs or force all fits in this working copy')
    args = parser.parse_args()
    if not __debug__ or os.environ.get('PYTHONOPTIMIZE'):
        parser.error('Validation requires assertions. Disable Python optimization.')
    m=args.mode
    if args.fresh and m not in ('search','fit'):
        parser.error('--fresh applies to search or fit only')
    if args.workers < 1:
        parser.error('--workers must be positive')
    if m=='integrity':
        integrity()
    if m in ('check','verify'):
        run('check',*(['--predict'] if m=='verify' else []))
        run('ga/verify')
    if m=='replay':
        run('replay')
    if m=='search':
        run('search_cv',*(['--fresh'] if args.fresh else []))
    if m=='fit':
        run('refit',*(['--force'] if args.fresh else []))
        run('audit')
        prepare_ga()
    if m in ('ga','rebuild'):
        prepare_ga()
        run('ga/benchmark','--workers',str(args.workers))
        run('ga/verify')
        run('ga/figures')
    if m in ('learning','rebuild'):
        run('validate')
    if m in ('explain','rebuild'):
        run('explain')
    if m in ('predict','rebuild'):
        run('predict_L1_L2')
    if m in ('screen','rebuild'):
        for script in ['distributions','metrics','ternary','si_audit']:
            run(script)
    if m in ('figures','rebuild'):
        if m=='figures':
            run('distributions')
            run('ga/figures')
        for script in ['manuscript_criteria','plots','ternary_plot','si_figures','plot_shap']:
            run(script)
    if m in ('predict','figures','rebuild'):
        run('neighbors')
        run('experiments')
    if m in ('tables','ga','screen','predict','rebuild'):
        if m=='ga':
            run('metrics')
        run('tables')
    if m=='rebuild':
        run('check','--predict')

if __name__=='__main__':
    main()

