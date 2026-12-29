"""Reproduce the two source color bars with the original band colors and major ticks."""
from style import *
from matplotlib.tri import Triangulation

from matplotlib.patches import Polygon
from scipy.spatial import ConvexHull
# Hatch only compositions exceeding the continuous joint limits. The 0.5 mol% lattice
# alone would overstate the excluded area by up to one grid step.
def exclusion(ax,xy,frame,pt):
    caps=frame[['SiO2','Al2O3','MO']].max().to_numpy()
    assert all(caps[i]+caps[(i+1)%3]>100 for i in range(3))
    for i,cap in enumerate(caps):
        if cap>=100:continue
        ends=np.zeros((3,3))
        ends[:,i]=[100,cap,cap]
        ends[1,(i+1)%3]=100-cap
        ends[2,(i+2)%3]=100-cap
        points=np.column_stack(xy(ends[:,0],ends[:,1]))
        ax.add_patch(Polygon(points,closed=True,facecolor='#eef0f2',edgecolor='#828993',
                       hatch='////',linewidth=.95*pt,zorder=2.5))
def hatch_key(ax,x,y,pt,fs):
    w,h=fs*1.04,fs*.76
    ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,fc='#eef0f2',ec='#828993',hatch='////',lw=pt,zorder=11))
    ax.text(x+fs*.80,y,'Out of range',ha='left',va='center',fontsize=fs*pt,zorder=12)
mpl.rcParams['hatch.linewidth']=.58

def inputs():
    g=read('Ternary_grid')
    summary=read('Ternary_grid_summary').set_index('system')
    assert len(g)==summary.retained.sum()
    assert not g.duplicated(['system','SiO2','Al2O3']).any()
    for s,t in g.groupby('system'):
        r=summary.loc[s]
        assert len(t)==r.retained
        assert np.all(t[['SiO2','Al2O3','MO']].values<=[r.SiO2_limit,r.Al2O3_limit,r.MO_limit])
        assert np.allclose(t.SiO2+t.Al2O3+t.MO,100)
        assert np.allclose(t.Trg,t.Tg/t.Tl)
    boundary=read('Ternary_boundary_display')
    all_points=pd.concat([g,boundary[g.columns]],ignore_index=True)
    for name,h in all_points.groupby('system'):
        r=summary.loc[name]
        np.testing.assert_allclose(h[['SiO2','Al2O3','MO']].max(),[r.SiO2_limit,r.Al2O3_limit,r.MO_limit],atol=1e-9)
    return all_points

def lattice(x,y,L):
    mesh=Triangulation(x,y)
    # Allow oblique edges in the last partial strip. Reject long, degenerate boundary facets.
    p=mesh.triangles
    lengths=np.hypot(x[p]-x[np.roll(p,1,axis=1)],y[p]-y[np.roll(p,1,axis=1)])
    
    ux,uy=x[p[:,1]]-x[p[:,0]],y[p[:,1]]-y[p[:,0]]
    vx,vy=x[p[:,2]]-x[p[:,0]],y[p[:,2]]-y[p[:,0]]
    mesh.set_mask((np.abs(ux*vy-uy*vx)<1e-9)|(lengths.max(axis=1)>L*.0067))
    assert len(np.unique(mesh.get_masked_triangles()))==len(x)
    points=np.column_stack([x,y])
    triangles=points[mesh.get_masked_triangles()]
    u,v=triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]
    area=np.abs(u[:,0]*v[:,1]-u[:,1]*v[:,0]).sum()/2
    assert np.isclose(area,ConvexHull(points).volume,atol=1e-6,rtol=1e-9)
    return mesh

def draw(level,main=True):
    grid=inputs()
    lab=read('ternary_69')
    assert len(lab)==69 and lab.primary_evaluation.all()
    palette=pd.read_csv(data/'Ternary_palette.csv',dtype={'tick':str},keep_default_na=False)
    pal=palette[palette.source==('main' if main else 'si')].reset_index(drop=True)
    levels=np.r_[pal.lower.to_numpy(),pal.upper.iloc[-1]]
    ticks=pal.index[pal.tick!=''].to_list()+[len(pal)]
    ticklabels=pal.loc[pal.tick!='','tick'].tolist()+['0.720']
    assert len(pal)==(49 if main else 48)
    W,H=1100,(835 if main else 915)
    D=153 if main else 165
    pt=72/D
    fig=plt.figure(figsize=(W/D,H/D),dpi=D,facecolor='white')
    ax=fig.add_axes([0,0,1,1]);ax.set_axis_off();ax.set(xlim=(0,W),ylim=(H,0))
    def txt(x,y,s,h,rot=0,align='center',color='black'):
        ax.text(x,y,s,fontsize=h*pt,ha=align,va='center',rotation=rot,zorder=12,color=color)
    def line(x,y,lw,c='black',z=5):
        ax.plot(x,y,lw=lw*pt,color=c,zorder=z,solid_capstyle='butt')
    order=['SAY','SAC','SAM','SAL'] if main else ['SAC','SAM','SAL','SAY']
    oxide=dict(SAC='CaO',SAM='MgO',SAL='Li2O',SAY='Y2O3')
    for i,s in enumerate(order):
        if main: left,bot,L=185+466*(i%2),346+413*(i//2),334
        else: left,bot,L=207+502*(i%2),375+457*(i//2),363
        height=L*np.sqrt(3)/2
        top=bot-height
        sc=L/334
        def xy(si,al):
            return left+L*(si+.5*al)/100,bot-height*al/100
        g=grid[grid.system==s]
        x,y=xy(g.SiO2.to_numpy(),g.Al2O3.to_numpy())
        q=g.Trg.to_numpy()
        mesh=lattice(x,y,L)
        exclusion(ax,xy,g,pt)
        # Only the displayed end bands saturate. Contours and counts use the unmodified ratio.
        ax.tricontourf(mesh,q,levels=np.r_[min(q.min()-.001,.35),levels[1:-1],max(q.max()+.001,.72)],colors=pal.rgb.tolist(),antialiased=False,zorder=1)
        if q.min()<level<q.max():
            ln=ax.tricontour(mesh,q,[level],colors=['#ff0000'],linewidths=1.9*pt,zorder=4)
            if (q>=level).sum()<=10:
                ax.scatter(x[q>=level],y[q>=level],color='#ff0000',s=(5.3*pt)**2,zorder=5)
        line([left,left+L,left+.5*L,left],[bot,bot,top,bot],2.2*sc)
        for n in np.arange(0,101,12.5):
            major=n%25==0
            length=(5 if major else 3.2)*sc
            for (u,w),dx,dy in [(xy(n,0),-.50,.866),(xy(0,100-n),-.50,-.866),(xy(100-n,n),1.,0.)]:
                line([u,u+dx*length],[w,w+dy*length],(1.82 if major else 1.25)*sc)
            if major:
                u,w=xy(n,0);txt(u-2*sc,w+17*sc,str(int(n)),15.7*sc)
                u,w=xy(0,100-n);txt(u-9*sc,w-16*sc,str(int(n)),15.7*sc)
                u,w=xy(100-n,n);txt(u+10.4*sc,w,str(int(n)),15.7*sc,align='left')
        txt(left+.5*L,bot+46.8*sc,chem('SiO2'),20*sc)
        txt(left+.088*L,bot-.577*height,chem(oxide[s]),20*sc,60)
        txt(left+.879*L,bot-.573*height,chem('Al2O3'),20*sc,-60)
        txt(left+(54 if main else -64),top-(9 if main else 34),'('+chr(97+i)+')'+('.' if main else ''),33 if main else 24)
        h=lab[lab.system==s]
        for k,label in enumerate(['Clear Glass','Non-Glass']):
            sub=h[h.label.eq(1) if k==0 else h.label.ne(1)]
            px,py=xy(sub.SiO2.values*100,sub.Al2O3.values*100)
            def marks(x1,y1,legend=False):
                dia=(10.6 if legend else 9)*sc
                ax.scatter(x1,y1,marker='x' if k else 'o',s=(dia*pt)**2,c='#000000' if k else '#a52a2a',lw=(2.05 if legend else 2.55)*sc*pt if k else 0,zorder=9+k)
            marks(px,py)
            u,w=left+.673*L,top-7+27*k*sc
            marks(u,w,True)
            txt(u+14*sc,w,label,20.5*sc,align='left')
        hatch_key(ax,left+.679*L,top-7+54*sc,pt,19.8*sc)
    bx,by,bw,bh=(19,53,25,289) if main else (18,56,28,314)
    bar=fig.add_axes([bx/W,1-(by+bh)/H,bw/W,bh/H])
    # Match the equal-height color steps of the embedded reference, including the extra labeled ticks.
    for j,c in enumerate(pal.rgb):bar.add_patch(Rectangle((0,j),1,1,fc=c,ec='none',antialiased=False))
    bar.set(ylim=(0,len(pal)),xlim=(0,1),xticks=[],yticks=ticks,yticklabels=ticklabels)
    bar.yaxis.tick_right();bar.tick_params(labelsize=(12.1 if main else 13.1)*pt,width=1.55*pt,length=6*pt,pad=5*pt)
    for sp in bar.spines.values():sp.set_linewidth(1.6*pt)
    bar.set_title(trg,pad=10*pt,fontsize=(20 if main else 22)*pt)
    if not main or level!=.60:
        line([bx,bx+26],[by+bh+35]*2,2.1,'#ff0000',9)
        txt(bx+33,by+bh+35,f'{level:.3f}',16,align='left',color='#e80000')
    name=('Fig07_060' if level==.60 else 'S07_'+f'{round(level*100):03}') if main else ('FigS2_3_058' if level==.58 else 'FigS2_4_062')
    fig.savefig(small/(name+'.png'),dpi=D)
    fig.savefig(figs/(name+'.png'),dpi=600)
    fig.savefig(figs/(name+'.pdf'),dpi=600)
    plt.close(fig)
    print(name,flush=True)
if __name__=='__main__':
    for t in [.60,.58,.62,.50]:draw(t)
