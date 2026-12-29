"""Draw only the continuous GA and fixed exhaustive grid, using saved output."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker as mt,font_manager
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap
import sys
base=Path(__file__).resolve().parents[2]
out=base/'figures/ga'
out.mkdir(parents=True,exist_ok=True)
def read(s): return pd.read_csv(base/'results/ga'/(s+'.csv'))
r=read('runs').sort_values('seed')
h=read('history')
g=read('grid_summary').iloc[0]
assert len(r)==20 and g.total==86471 and g.predict_calls==345884
mpl.rcParams.update({'font.family':'Times New Roman','font.weight':'bold','font.size':14,
    'axes.labelweight':'bold','axes.labelsize':17,'axes.linewidth':1.85,'axes.labelpad':6,
    'xtick.major.width':1.7,'ytick.major.width':1.7,'xtick.major.size':5,'ytick.major.size':5,
    'xtick.minor.width':1.1,'ytick.minor.width':1.1,'legend.frameon':False,
    'legend.loc':'upper right','legend.fontsize':14,'legend.borderaxespad':.55,
    'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})
try:
    font_manager.findfont(font_manager.FontProperties(family='Times New Roman',weight='bold'),fallback_to_default=False)
except ValueError:
    mpl.rcParams['font.family']='DejaVu Serif'
    print('Times New Roman Bold unavailable. Layout may differ.')
def save(fig,name):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for a in fig.axes:
        b=a.get_tightbbox(renderer)
        assert b.x0>=0 and b.y0>=0 and b.x1<=fig.bbox.x1 and b.y1<=fig.bbox.y1,(name,b)
        legend=a.get_legend()
        if legend:
            box=legend.get_window_extent(renderer)
            assert box.x0>a.bbox.x0 and box.y0>a.bbox.y0 and box.x1<=a.bbox.x1 and box.y1<=a.bbox.y1
            assert not any(box.overlaps(t.get_window_extent(renderer)) for t in a.texts)
    fig.savefig(out/(name+'_preview.png'),dpi=125)
    fig.savefig(out/(name+'.pdf'))
    fig.savefig(out/(name+'.png'),dpi=600)
    plt.close(fig)
blue='#1E7FAB'
# All three bands have the same physical scale and the same 2,000-unit tick interval.
bands=[(342500,349500),(83000,88500),(0,8700)]
fig,axes=plt.subplots(3,1,figsize=(8.4,6.15),sharex=True,
                     gridspec_kw={'height_ratios':[hi-lo for lo,hi in bands]})
fig.subplots_adjust(left=.154,right=.975,bottom=.147,top=.964,hspace=.086)
for t,(ax,(lo,hi)) in enumerate(zip(axes,bands)):
    ax.set(yscale='linear',ylim=(lo,hi),xlim=(-.52,2.52))
    ax.set_yticks(np.arange(int(np.ceil(lo/2000))*2000,hi+1,2000))
    ax.yaxis.set_major_formatter(mt.StrMethodFormatter('{x:,.0f}'))
    if t: ax.spines['top'].set_visible(False)
    if t<2:
        ax.spines['bottom'].set_visible(False)
        ax.tick_params(axis='x',bottom=False,labelbottom=False)
    for pos in ([0] if t==0 else [0,1] if t==1 else [1]):
        ax.plot([0,1],[pos,pos],transform=ax.transAxes,clip_on=False,
                marker=[(-1,-.52),(1,.52)],markersize=10,linestyle='none',
                color='black',mec='black',mew=1.8,zorder=6)
axes[-1].set_xticks([0,1,2],['All evaluations','Distinct\ncompositions','Model calls'])
fig.text(.034,.555,'Count',rotation=90,ha='center',va='center',size=17)
keys=['total','unique','predict_calls']
handles=[]
def visible(val):
    return sum(max(0.,min(val,hi)-lo) for lo,hi in bands)
for j,(color,lab) in enumerate([('#9DBFEF','GA'),('#FFC38A','Grid search')]):
    handles.append(Patch(facecolor=color,edgecolor='black',lw=1.15,label=lab))
    cmap=LinearSegmentedColormap.from_list('fill',['#FAFAFA',color])
    for i,k in enumerate(keys):
        x=i+(j-.5)*.365
        val=r[k].mean() if j==0 else g[k]
        err=r[k].std(ddof=1) if j==0 else 0.
        assert any(lo<=val-err<=val+err<=hi for lo,hi in bands)
        for ax,(lo,hi) in zip(axes,bands):
            if val<=lo: continue
            end=min(val,hi)
            grad=np.linspace(visible(lo)/visible(val),visible(end)/visible(val),256)[:,None]
            ax.imshow(grad,extent=(x-.157,x+.157,lo,end),origin='lower',
                      cmap=cmap,vmin=0,vmax=1,aspect='auto',interpolation='bilinear',zorder=1)
            ax.vlines([x-.157,x+.157],lo,end,color='black',lw=1.2,zorder=2)
            if val>hi: continue
            ax.hlines(val,x-.157,x+.157,color='black',lw=1.2,zorder=2)
            if j==0:
                ax.errorbar(x,val,yerr=err,fmt='none',ecolor='k',capsize=5,capthick=1.4,lw=1.5,zorder=3)
            ax.annotate(f'{val:,.1f}' if j==0 else f'{val:,.0f}',(x,val+err),xytext=(0,4),
                        textcoords='offset points',ha='center',va='bottom',size=13.5)
axes[0].legend(handles=handles,loc='upper right',handlelength=1.45,handletextpad=.5,columnspacing=1.1,ncol=2)
fig.canvas.draw()
assert np.ptp([a.bbox.height/(hi-lo) for a,(lo,hi) in zip(axes,bands)])<1e-10
save(fig,'GA_vs_grid')
if '--comparison-only' in sys.argv:
    raise SystemExit
fig,axs=plt.subplots(2,2,figsize=(11.85,8.7))
fig.subplots_adjust(left=.108,right=.978,bottom=.093,top=.94,wspace=.34,hspace=.41)
for i,(a,k,lab) in enumerate(zip(axs.flat,['generation','total','unique','F'],
              ['Stopping generation','All evaluations','Distinct compositions','Minimum fitness'])):
    a.text(-.225,1.043,'('+chr(97+i)+')',transform=a.transAxes,size=20)
    a.plot(r.seed,r[k],'-o',c=blue,lw=1.55,ms=6.6,label='GA')
    a.set(xlim=(41,62),xticks=range(42,62,2),ylim=(0,1.33*r[k].max()),xlabel='Random seed',ylabel=lab)
    a.xaxis.set_minor_locator(mt.MultipleLocator(1))
    a.yaxis.set_major_locator(mt.MaxNLocator(nbins=6,integer=(k!='F')))
    if k in ['total','unique']:a.yaxis.set_major_formatter(mt.StrMethodFormatter('{x:,.0f}'))
    a.legend(loc='upper right',handlelength=1.7,handletextpad=.5)
save(fig,'GA_seeds')

