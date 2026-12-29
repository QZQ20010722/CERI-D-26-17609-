from style import *
from scipy.stats import norm
aa=read('gamma_onset',work)
assert len(aa)==35 and aa.notna().all().all() and not aa.duplicated().any()
aa['gamma']=aa.CrystallizationOnset/(aa.Tg+aa.Tliquidus)
aa['Trg']=aa.Tg/aa.Tliquidus
aa['gamma_ge_040']=aa.gamma>=.4;aa['Trg_ge_060']=aa.Trg>=.6
aa['Rc_K_s']=(8e27)**(1-aa.gamma/.421)
save(aa,'Fig06_onset35')
from manuscript_criteria import load_trg
bb=load_trg()
save(bb,'Fig06_Trg1511')
rows=[]
for label,v,c in [('Trg1511',bb.Trg,.60),('Trg35',aa.Trg,.60),('gamma35',aa.gamma,.4)]:
 rows.append(dict(series=label,n=len(v),mean=v.mean(),sd=v.std(),**{'P'+str(k):v.quantile(k/100) for k in [0,2.5,5,10,25,50,75,90,95,97.5,100]},threshold=c,ge=int(sum(v>=c))))
save(rows,'Fig06_percentiles')
for paired in [True]:
 fig,a=plt.subplots(figsize=(5.4,4.35))
 a.set(xlim=(.5,2.5),ylim=(.25,.90 if paired else .85),xticks=[1,2],xticklabels=[trg+'\n'+('n = 35' if paired else 'n = 1511'),'γ\nn = 35'],ylabel='Value')
 a.tick_params(axis='x',labelsize=13);a.tick_params(axis='y',labelsize=12)
 a.yaxis.set_minor_locator(mt.MultipleLocator(.05));a.yaxis.set_major_locator(mt.MultipleLocator(.1))
 for j,(v,col,line) in enumerate(zip([aa.Trg if paired else bb.Trg,aa.gamma],['#fbb36e','#49bbcd'],['#b05b09','#288593']),1):
  lo,b,m,t,hi=v.quantile([.025,.1,.5,.9,.975])
  a.vlines(j,lo,hi,color=line,lw=1.1,zorder=0)
  a.hlines([lo,hi],j-.064,j+.064,color=line,lw=1.1)
  grad(a,j-.12,j+.12,b,t,col,line,1.25,rev=j==2,light=.42)
  a.hlines(m,j-.12,j+.12,color=line,lw=1)
  a.scatter(j,v.mean(),marker='s',s=18,ec='white',fc='none',lw=1.2,zorder=3)
  y=np.linspace(v.mean()-3.25*v.std(),v.mean()+3.25*v.std(),250)
  a.plot(j+.12*np.exp(-.5*((y-v.mean())/v.std())**2),y,color=line,lw=1.2)
  for val in [b,m,t]:a.text(j+.145,val,f'{val:.3f}',va='center',size=11)
 output(fig,'Fig06_paired35' if paired else 'Fig06_Trg_gamma')
fig,axes=five(3.5,4.5,.175,.225,.955,.91)
hist,hs=five(3.5,4.5,.17,.19,.945,.91)
counts=[];bins=[];ranges=[];dist=[]
for i,(a,h,p,col) in enumerate(zip(axes,hs,props,colors)):
 z=source(p);v=z.iloc[:,-1]
 train=z.iloc[np.random.RandomState(42).permutation(len(z))[int(np.ceil(.2*len(z))):]]
 c=(z[ox]>0).sum().sort_values(ascending=False)
 for j,(el,num) in enumerate(c.items()):
  pct=num*100/len(z)
  counts.append(dict(prop=p,oxide=el,positive_n=num,total=len(z),percent=pct))
  grad(a,j-.395,j+.395,0,pct,col)
  q=train[el]*100;pos=q[q>0]
  ranges.append(dict(prop=p,oxide=el,train_n=len(q),positive_n=len(pos),min_all=q.min(),min_positive=pos.min(),p10_positive=pos.quantile(.1),median_positive=pos.median(),p90_positive=pos.quantile(.9),max_all=q.max()))
 a.set(xticks=range(15),xticklabels=list(map(chem,c.index)),ylim=(0,100),xlim=(-.5,14.5),ylabel='Occurrence (%)',xlabel=names[i])
 plt.setp(a.get_xticklabels(),rotation=45,ha='right',rotation_mode='anchor',size=9.6)
 a.tick_params(axis='x',pad=2)
 key(a,f'n = {len(z):,}')
 a.yaxis.set_minor_locator(mt.MultipleLocator(10))
 lo,hi,step,xt=[(1,5,.25,.5),(0,160,10,20),(400,1500,55,200),(500,3200,135,500),(500,1900,87.5,200)][i]
 edges=np.arange(lo,hi+step/2,step);n,e=np.histogram(v,bins=edges)
 assert sum(n)==len(v)
 for k,num in enumerate(n):
  bins.append(dict(prop=p,left=e[k],right=e[k+1],count=num))
  grad(h,e[k],e[k+1],0,num,col)
 dist.append(dict(prop=p,total=len(z),train=len(train),test=len(z)-len(train),mean=v.mean(),sd=v.std(),median=v.median(),min=v.min(),max=v.max()))
 xx=np.linspace(lo,hi,550);y=norm.pdf(xx,v.mean(),v.std())*len(v)*step
 h.plot(xx,y,color=np.array(to_rgb(col))*.69,lw=1.25,zorder=3)
 h.set(xlim=(lo,hi),ylim=(0,1.14*max(n.max(),y.max())),ylabel='Count',xlabel=f'{names[i]} ({units[i]})')
 h.xaxis.set_major_locator(mt.MultipleLocator(xt));h.yaxis.set_major_locator(mt.MaxNLocator(nbins=7,integer=True))
save(counts,'Fig02_occurrence');save(ranges,'Training_ranges_molpct');save(bins,'Fig03_histogram');save(dist,'Datasets')
output(fig,'Fig02_occurrence');output(hist,'Fig03_distribution')
