"""Reconstruct the optimizer trajectories from saved validation losses without fitting or testing."""
from search_cv import *
def replay(key):
    p,m=key.split('_')
    s=space_for(m)
    df=read_trials(key)
    assert len(df)==100
    # Compare the proposed parameters with the archived ones before returning each stored loss.
    sequence=iter(df.to_dict('records'))
    def objective(params):
        r=next(sequence)
        for k,v in clean(params,m).items():
            assert (v is None and pd.isna(r[k])) or r[k]==v,(key,r['trial'],k,r[k],v)
        return r['MSE']
    best=fmin(fn=objective,space=s,algo=anneal.suggest if m=='XGB' else tpe.suggest,max_evals=100,trials=Trials(),rstate=np.random.default_rng(42),show_progressbar=False,verbose=False)
    assert next(sequence,None) is None
    assert clean(space_eval(s,best),m)==json.loads((out/(key+'.json')).read_text())
    log(key,'100 proposals confirmed')
if __name__=='__main__':
    for p in props:
        for m in models:
            replay(p+'_'+m)
    log('PASS')

