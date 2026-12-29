from study_fonts import FAMILY
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from PIL import Image
import sys
base=Path(__file__).resolve().parent
data=base.parent/'results/shap'
figs=base.parent/'figures/shap';single=figs/'rank';pairs=figs/'pairs';prev=base.parent/'preview/shap'
for folder in [figs,single,pairs,prev]:folder.mkdir(parents=True,exist_ok=True)
mpl.rcParams.update({'font.family':FAMILY,'font.size':12,'axes.linewidth':.8,'axes.unicode_minus':True,'xtick.major.width':.7,'ytick.major.width':.7,'xtick.major.size':3,'ytick.major.size':3,'xtick.direction':'in','ytick.direction':'in','mathtext.fontset':'stix','mathtext.default':'regular','pdf.fonttype':42,'ps.fonttype':42,'legend.frameon':False,'savefig.facecolor':'white','pdf.compression':7})
# Shared manuscript style
mpl.rcParams.update({"font.weight":"bold","axes.labelweight":"bold","axes.linewidth":1.85,"xtick.major.width":1.5,"ytick.major.width":1.5,"xtick.direction":"out","ytick.direction":"out","mathtext.fontset":"custom","mathtext.rm":FAMILY+':bold',"mathtext.it":FAMILY+':bold',"mathtext.default":"rm"})
blue='#5476B7'
def chem(s):
    import re
    return s.translate(str.maketrans('0123456789','₀₁₂₃₄₅₆₇₈₉'))
    # \d+)',lambda m:'$_{'+m.group(1)+'}$',s)
def save(fig,folder,name):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for ax in fig.axes:
        labels=[t for t in (*ax.texts,*ax.get_xticklabels(),*ax.get_yticklabels(),ax.xaxis.label) if t.get_visible() and t.get_text()]
        for t in labels:
            bb=t.get_window_extent(renderer)
            assert bb.x0>=-0.1 and bb.y0>=-0.1 and bb.x1<=fig.bbox.x1+.1 and bb.y1<=fig.bbox.y1+.1,(name,t.get_text(),bb)
        for j,t in enumerate(ax.texts):
            for q in ax.texts[:j]:
                assert not t.get_window_extent(renderer).overlaps(q.get_window_extent(renderer)),(name,t.get_text(),q.get_text())
    fig.savefig(prev/(name+'.png'),dpi=115)
    if '--preview' not in sys.argv:
        fig.savefig(folder/(name+'.pdf'),dpi=400)
        fig.savefig(folder/(name+'.png'),dpi=600)
    plt.close(fig)
    print(name,flush=True)
def axes(fig,x,y,w,h):
    a,b=fig.get_size_inches()
    return fig.add_axes([x/a,y/b,w/a,h/b])
def draw_range():
    from matplotlib.patches import Rectangle, Patch
    from matplotlib.colors import to_rgb
    from matplotlib.ticker import MultipleLocator
    t=pd.read_csv(data/'Intersection_molpct.csv')
    src=pd.read_csv(data/'Training_ranges_4.csv')
    assert set(src.prop)=={'Den','You','Tg','Tl'} and not src.duplicated(['prop','oxide']).any()
    assert t.P10_P90_overlap.all() and len(t)==15 and len(src)==60
    t=t.sort_values('high',ascending=False,kind='stable').reset_index(drop=True)
    check=src.groupby('oxide').agg(low=('low','max'),high=('high','min'),P10_max=('P10','max'),P90_min=('P90','min'))
    np.testing.assert_allclose(t[check.columns].values,check.loc[t.oxide].values,atol=1e-12)
    with mpl.rc_context({'font.family':FAMILY,'font.weight':'bold','axes.labelweight':'bold','axes.linewidth':2.15,
                         'xtick.direction':'out','xtick.major.width':1.9,'xtick.major.size':6,'xtick.minor.width':1.55,'xtick.minor.size':3.3}):
        fig=plt.figure(figsize=(10.6,8.8),dpi=115)
        a=axes(fig,1.04,.81,9.40,7.38)
        a.set_xlim(-4.2,107.6);a.set_ylim(14.68,-.68)
        a.set_yticks(range(15),[k.translate(str.maketrans('0123456789','₀₁₂₃₄₅₆₇₈₉')) for k in t.oxide],fontsize=17)
        a.set_xticks(np.arange(0,101,10))
        a.xaxis.set_minor_locator(MultipleLocator(5))
        a.tick_params(axis='y',length=0,pad=8)
        a.tick_params(axis='x',pad=5,labelsize=16)
        a.set_xlabel('Oxide content (mol%)',fontsize=20,labelpad=7)
        outer='#abc6ef'; inner='#f9b177'
        def rect(x,end,y,h,c,lw,zorder):
            rgb=np.array(to_rgb(c))
            grad=np.linspace(rgb+(1-rgb)*.54,rgb,128)[:,None,:]
            a.imshow(grad,extent=[x,end,y-h/2,y+h/2],aspect='auto',origin='upper',interpolation='bilinear',zorder=zorder)
            a.add_patch(Rectangle((x,y-h/2),end-x,h,fc='none',edgecolor='black',lw=lw,zorder=zorder+.2))
        def fmt(n):return f'{n:.2f}'.rstrip('0').rstrip('.')
        def number(x,y,s,sign,dist):
            return a.annotate(s,(x,y),xytext=(sign*dist,-1.0),textcoords='offset points',ha=('left' if sign==1 else 'right'),
                         va='center',fontsize=15.2,weight='bold',color='black',zorder=6)
        for i,z in t.iterrows():
            lo,hi,l,h=z.low,z.high,z.P10_max,z.P90_min
            assert lo<=l<h<=hi
            rect(lo,hi,i,.80,outer,1.45,1)
            rect(l,h,i,.556,inner,1.15,2)
            number(lo,i,fmt(lo),-1,5)
            number(hi,i,fmt(hi),1,5)
            if h-l<3:
                number(h,i,fmt(l)+'–'+fmt(h),1,5)
            else:
                number(l,i,fmt(l),1,4)
                if (h-l)*6.05>=sum(7.6 if ch!='.' else 3.8 for ch in fmt(l)+fmt(h))+17:
                    number(h,i,fmt(h),-1,4)
                else:
                    number(h,i,fmt(h),1,4)
        assert len(a.patches)==30
        leg=fig.legend(handles=[Patch(facecolor=outer,edgecolor='black',lw=1.5,label='Common training range'),
                          Patch(facecolor=inner,edgecolor='black',lw=1.5,label='Common P10–P90 (nonzero)')],
                     loc='upper right',bbox_to_anchor=(.985,.992),fontsize=16.5,ncol=2,columnspacing=2,handlelength=1.95,
                     borderaxespad=0,handletextpad=.55)
        save(fig,figs,'S01_Oxide_intersection')
props=['Den','You','Tg','Tl','Tx']
sym=['ρ','E',r'$T_{g}$',r'$T_{l}$',r'$T_{x}$']
units=['g/cm³','GPa','K','K','K']
tags=['Density','Young_modulus','Tg','Tl','Tx']
cmap=LinearSegmentedColormap.from_list('bees',['#0a225d','#2147a6','#068fbf','#00dac9','#00f4cf'])
def fetch():
    r=pd.read_csv(data/'SHAP_rank.csv')
    assert len(r)==75
    items=[]
    for i,p in enumerate(props):
        z=pd.read_csv(data/('SHAP_'+p+'.csv'))
        f=r[r.prop==p].sort_values('rank')
        o=f.oxide.tolist();v=f.mean_abs_SHAP.to_numpy()
        assert len(set(o))==15 and (np.diff(v)<=0).all() and z.source_index.is_unique
        np.testing.assert_allclose(v,[abs(z['shap_'+k]).mean() for k in o],rtol=1e-11)
        items.append((i,z,o,v))
    return items
def deco(a,o):
    a.set_ylim(len(o)+.18,-1.18)
    a.set_yticks(range(len(o)),[chem(k) for k in o])
    a.tick_params(axis='y',pad=6,labelsize=12)
    a.tick_params(axis='x',pad=4.5,labelsize=11.6)
def rankplot(a,item,caption=False):
    i,z,o,v=item
    deco(a,o)
    a.barh(range(len(o)),v,color=blue,height=.795,linewidth=0)
    dec=[4,2,2,2,2][i]
    step=[.02,.5,5,10,10][i]
    bound=v[0]*(1.265 if i==0 else 1.235)
    a.set_xlim(0,bound)
    if len(o)==5: a.xaxis.set_major_locator(mt.MaxNLocator(6,prune="upper"))
    else: a.set_xticks(np.arange(0,bound*.966,step))
    a.xaxis.set_major_formatter(mt.FormatStrFormatter(['%.2f','%.1f','%.0f','%.0f','%.0f'][i]))
    for k,x in enumerate(v):
        a.annotate(f'{x:.{dec}f}',(x,k),xytext=(6,0),textcoords='offset points',ha='left',va='center',fontsize=12,clip_on=False)
    if caption:a.set_xlabel('Mean |SHAP value| ('+units[i]+')',fontsize=12,labelpad=4)
def bee(a,item):
    i,z,o,v=item;deco(a,o)
    rng=np.random.default_rng(42+i)
    a.axvline(0,color='#939393',lw=.95,zorder=0)
    a.tick_params(axis='y',length=3)

    for j,k in enumerate(o):
        a.axhline(j,lw=.48,color='#e6e6e6',ls='--',zorder=0)
        x=z['shap_'+k].to_numpy();val=z[k].to_numpy()
        lo,hi=np.percentile(val,[5,95])
        if lo==hi:lo,hi=val.min(),val.max()
        c=np.clip((val-lo)/(hi-lo+1e-14),0,1)
        bins=np.round(100*(x-x.min())/(np.ptp(x)+1e-10))
        perm=np.argsort(bins+rng.normal(0,.0001,len(x)))
        num=0;last=None;y=np.zeros(len(x))
        for idx in perm:
            if bins[idx]!=last:num=0
            y[idx]=((-1)**num)*((num+1)//2);last=bins[idx];num+=1
        y*=.407/max(abs(y).max(),1)
        ix=rng.permutation(len(x))
        a.scatter(x[ix],j+y[ix],s=6.6,c=c[ix],cmap=cmap,vmin=0,vmax=1,lw=0,rasterized=True)
    a.tick_params(axis='y',length=0)
    a.xaxis.set_major_locator(mt.MaxNLocator(5,prune='both'))
    a.set_xlabel('SHAP value ('+units[i]+')',fontsize=12,labelpad=4)
    ca=a.inset_axes([1.045,.01,.011,.98]);cb=a.figure.colorbar(mpl.cm.ScalarMappable(norm=Normalize(0,1),cmap=cmap),cax=ca,ticks=[0,1])
    cb.ax.set_yticklabels(['Low','High']);cb.ax.tick_params(length=0,labelsize=9,pad=3);cb.outline.set_visible(False)
    cb.set_label('Feature value',size=10,labelpad=-8)
def label(fig,i,x,y):
    w,h=fig.get_size_inches()
    fig.text(x/w,y/h,'('+chr(97+i)+')  '+sym[i],ha='left',va='center',fontsize=15,fontweight='bold')
def ranks(items):
    for item in items:
        i=item[0]
        fig=plt.figure(figsize=(5.6,3.85))
        rankplot(axes(fig,.93,.27,4.28,3.555),item)
        save(fig,single,f'SHAP_{tags[i]}')
    for mode in ('rank','bee'):
        fig=plt.figure(figsize=(10.9,13.55))
        for item in items:
            i=item[0];x=(i%2)*5.45 if i<4 else 2.725;y=4.48*(2-i//2)
            label(fig,i,x+.12,y+4.31)
            a=axes(fig,x+.87,y+.58,4.34 if mode=='rank' else 3.87,3.52)
            if mode=='rank':rankplot(a,item,True)
            else:bee(a,item)
        save(fig,figs,'S09_SHAP_rank' if mode=='rank' else 'Fig05_SHAP_beeswarm')
def compare(items):
    for item in items:
        i=item[0]
        fig=plt.figure(figsize=(10.97,4.55))
        label(fig,i,.12,4.34)
        a=axes(fig,.89,.6,3.9,3.53)
        b=axes(fig,6.42,.6,4.37,3.53)
        bee(a,item);rankplot(b,item,True)
        assert [l.get_text() for l in a.get_yticklabels()]==[l.get_text() for l in b.get_yticklabels()]
        np.testing.assert_allclose(a.transData.transform(np.column_stack([np.zeros(15),np.arange(15)]))[:,1],b.transData.transform(np.column_stack([np.zeros(15),np.arange(15)]))[:,1])
        save(fig,pairs,f'Pair_{tags[i]}')
def targeted(items):
    fig=plt.figure(figsize=(11.2,12.5))
    rows=[]
    for i,z,o,v in items:
        ix=[k for k,f in enumerate(o) if f in ('SiO2','Al2O3','Li2O','MgO','CaO')]
        assert len(ix)==5
        part=(i,z,[o[k] for k in ix],v[ix])
        y=2.49*(4-i)
        label(fig,i,.14,y+2.33)
        a=axes(fig,.88,y+.55,3.96,1.56)
        b=axes(fig,6.49,y+.55,4.41,1.56)
        bee(a,part);rankplot(b,part,True)
        for ax in (a,b):ax.set_ylim(4.65,-.65)
        assert [l.get_text() for l in a.get_yticklabels()]==[l.get_text() for l in b.get_yticklabels()]
        for k in ix:rows.append(dict(prop=props[i],oxide=o[k],overall_rank=k+1,mean_abs_SHAP=v[k],n_all_test=len(z)))
    pd.DataFrame(rows).to_csv(data/'SALMC_features.csv',index=False)
    save(fig,figs,'S09_SALMC_features')
if __name__=='__main__':
    draw_range()
    if '--range' not in sys.argv:
        items=fetch()
        targeted(items)
        if '--target' not in sys.argv:
            ranks(items)
            compare(items)

