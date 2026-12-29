from style import *
import json
P=root/'results/ml'
tables=read('Table1_all20',P)
wins=read('Selected_by_CV',P).set_index('prop').model
pars=json.loads((root/'results/ml/parameters.json').read_text(encoding='utf-8-sig'))
shade=['#803d93','#008d8c']
def curve():
 d=read('learning_summary')
 fig,A=five(w=4.52,h=3.36,l=.19)
 steps=[]
 for i,(p,a) in enumerate(zip(props,A)):
  m=wins[p];s=d[d.prop==p].sort_values('percent');cfg=pars[p+'_'+m]
  for k,col,mark,lab in zip(['train','val'],shade,['s','o'],['Training','Validation']):
   x=s.percent.to_numpy();y=s[k+'_RMSE'].to_numpy();sd=s[k+'_sd'].to_numpy()
   a.fill_between(x,y-sd,y+sd,color=col,alpha=.17,lw=0)
   a.plot(x,y,mark+'-',lw=1.9,color=col,label=lab,ms=5.7,mec='black',mew=.5)
  a.set(xlim=(14,106),xticks=x,ylim=(0,max(s.val_RMSE+s.val_sd)*1.42),xlabel='Training fraction per fold (%)',ylabel='RMSE ('+units[i]+')')
  a.text(.045,.94,sym[i]+' / '+m,transform=a.transAxes,va='top',size=13)
  a.legend(labelspacing=.15,handlelength=1.6)
  steps.append(dict(prop=p,model=m,learning_rate=cfg['learning_rate'],boosting_rounds=cfg['n_estimators'],schedule='constant'))
 output(fig,'S03_learning');save(steps,'learning_rates')
 fig,a=plt.subplots(figsize=(6.3,3.75))
 for i,row in enumerate(steps):
  a.plot([1,row['boosting_rounds']],[row['learning_rate']]*2,color=['#2459a9','#bd4939','#813e96','#008983','#a76b0d'][i],marker='o',lw=2,ms=5,label=sym[i]+' / '+row['model']+'   '+format(row['learning_rate'],'.5f'))
 a.set(xlabel='Boosting round',ylabel='Learning rate',ylim=(0,.091),xlim=(-40,1510));a.legend(labelspacing=.2)
 output(fig,'S03_fixed_learning_rates')
from manuscript_scatter import parity
def errors():
 fig,A=five(w=4.5,h=3.45,l=.185);hist=[]
 for i,(a,p) in enumerate(zip(A,props)):
  z=read(p+'_'+wins[p]+'_pred',P/'predictions');q=z[z.subset=='test'];e=abs(q.error).to_numpy()
  idx=np.argsort(-e);r=np.arange(1,len(e)+1)/len(e)*100
  a.plot(r,np.cumsum(e[idx]**2)/np.sum(e**2)*100,color=teal,lw=2.1)
  a.plot([0,100],[0,100],ls='--',color='gray',lw=1)
  for x,c in [(1,'#cc5744'),(5,purple)]:
   k=int(np.ceil(x*len(e)/100));y=(e[idx[:k]]**2).sum()/(e**2).sum()*100
   a.scatter(r[k-1],y,color=c,s=40,ec='black',lw=.7,zorder=4,label=f'Top {x}%  ({y:.1f}%)')
  a.set(xlim=(-3,103),ylim=(-3,143),yticks=range(0,101,25),xlabel='Largest errors first (% of test set)',ylabel='Cumulative SSE (%)')
  a.text(.045,.94,sym[i],size=14,transform=a.transAxes,va='top');a.legend(labelspacing=.15,handlelength=1)
 output(fig,'S04_error_concentration')
 fig,A=five(w=4.5,h=3.45,l=.19)
 for i,(a,p) in enumerate(zip(A,props)):
  z=read(p+'_'+wins[p]+'_pred',P/'predictions');q=z[z.subset=='test'];e=q.error.to_numpy()
  n,b,_=a.hist(e,bins=41,color=colors[i],edgecolor='black',lw=.8)
  a.axvline(0,color=teal,ls='--',lw=1.5);key(a,sym[i]+' / '+wins[p])
  a.set(xlabel='Prediction error ('+units[i]+')',ylabel='Test samples',ylim=(0,n.max()*1.26))
  hist.extend(dict(prop=p,left=x,right=y,count=int(c)) for x,y,c in zip(b,b[1:],n))
 save(hist,'test_histograms');output(fig,'S04_error_distribution')
def thresholds():
 z=read('paired_T_rg');fig,(a,b)=pair(h=3.65,w=4.5)
 a.plot([.28,.86],[.28,.86],'k--',lw=1.2)
 for x in [a.axvline,a.axhline]:x(.6,color='0.4',ls=':',lw=1.35)
 for flag,c,l in [(False,aqua,'Same side'),(True,'#ff7256','Crossing')]:
  v=z[z.cross==flag];a.scatter(v.obs,v.pred,c=c,s=30,ec='black',lw=.7,label=l+' ('+str(len(v))+')',zorder=3)
 a.set(xlim=(.27,.87),ylim=(.27,1.04),xlabel='Measured '+trg,ylabel='Predicted '+trg);a.legend(handlelength=1,labelspacing=.15)
 n,_,_=b.hist(z.error,bins=25,ec='black',color=colors[2]);b.axvline(0,color=teal,lw=1.5,ls='--')
 b.set(ylim=(0,n.max()*1.4),xlabel=trg+' prediction error',ylabel='Paired tests')
 key(b,'MedAE = %.4f\nRMSE = %.4f'%(z.error.abs().median(),np.mean(z.error**2)**.5),size=11)
 output(fig,'S04_Trg_errors')
 threshold_errors()
 grid_count()
def threshold_errors():
 z=read('ternary_rates');fig,A=pair(w=4.55,h=3.8)
 for a,g in zip(A,['All','SAL']):
  x=z[(z.group=='all69')&(z.system==g)&z.threshold.isin([.58,.60,.63,.67])]
  assert len(x)==4 and x.n.eq(69 if g=='All' else 13).all()
  for k,c,m,label in [('FPR_pct',purple,'s','False acceptance'),('FNR_pct',teal,'o','False rejection')]:
   a.plot(x.threshold,x[k],m+'-',color=c,ms=6,lw=2,mec='black',mew=.7,label=label)
  a.set(xticks=x.threshold,xlim=(.57,.68),ylim=(-6,143),yticks=range(0,101,25),xlabel=trg+' threshold',ylabel='Error rate (%)')
  a.text(.04,.94,g,size=13,transform=a.transAxes,va='top');a.legend(labelspacing=.15)
 output(fig,'S06_threshold_errors')
def grid_count():
 z=read('grid_sensitivity').query('threshold in [0.58, 0.60, 0.63, 0.67]');fig,a=plt.subplots(figsize=(5.4,3.6))
 for j,v in enumerate(z.itertuples()):
  grad(a,j-.32,j+.32,0,v.accepted,colors[j]);a.text(j,v.accepted+90,f'{v.accepted:,}',ha='center')
 a.set(xticks=range(len(z)),xticklabels=[f'{x:.2f}' for x in z.threshold],xlim=(-.6,len(z)-.4),ylim=(0,5450),xlabel=trg+' threshold',ylabel='Qualifying grid points')
 key(a,'Before screening   4,149',size=11);output(fig,'S10_GA_threshold')
def scheme():
 fig,a=plt.subplots(figsize=(8.4,3.45));a.axis('off');a.set(xlim=(-1.3,6.5),ylim=(-.25,6.1))
 for i in range(5):
  y=4-i
  a.text(-.13,y+.36,'Fold '+str(i+1),ha='right',va='center',size=12)
  for j in range(5):
   a.add_patch(Rectangle((j,y),.94,.73,fc='#ffae87' if i==j else '#a8dfd9',lw=1.6,ec='black'))
   a.text(j+.47,y+.36,'Validate' if i==j else 'Fit',ha='center',va='center')
 a.add_patch(Rectangle((5.1,0),1.24,4.73,ec='black',fc='#c7d5f9',lw=1.8))
 a.text(5.72,2.365,'Test set\n\nHeld out\nfrom CV',ha='center',va='center',size=12)
 for x,t in [(2.47,'Training pool (80%)'),(5.72,'Test (20%)')]:a.text(x,5.25,t,ha='center',size=14)
 output(fig,'S02_fivefold')
if __name__=='__main__':
 curve();parity();errors();thresholds();scheme()
