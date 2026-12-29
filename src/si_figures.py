"""Figures S2.1 and S2.2 using the archived manuscript geometry and screened overlays."""
from style import *
from ternary_plot import inputs, lattice, draw as color_map
from ternary_plot import exclusion,hatch_key
from scipy.spatial.distance import cdist
bg=read('SI_background_points')
assert bg.within_limits.all()
lab=read('SI_labeled_audit')
assert len(lab)==69 and lab.keep.sum()==64 and lab.plotted.all()
g=inputs()
S=read('SI_summary').set_index('system')
ox3={'SAC':'CaO','SAM':'MgO','SAL':'Li2O','SAY':'Y2O3'}
# Verify the actual plotted rows with a second implementation (all pairs, no tree).
s=read('Split_assignments',src)
for p in ['Tg','Tl']:
    raw=source(p)
    t=raw.iloc[s[(s.prop==p)&(s.set=='train')].source_index][ox].to_numpy()
    t=100*t/t.sum(axis=1,keepdims=True)
    for frame in [bg,lab]:
        X=frame[ox].to_numpy()
        assert np.allclose(X.sum(axis=1),100) and np.isfinite(X).all()
        nearest=np.concatenate([cdist(x,t,'chebyshev').min(1) for x in np.array_split(X,1+len(X)//100)])
        np.testing.assert_allclose(nearest,frame['d_'+p],atol=1e-9)
        if frame is bg: assert np.all(nearest>.1+1e-9)
        else: np.testing.assert_array_equal(nearest<=.1+1e-9,frame['overlap_'+p])
        print(p,len(nearest),float(min(nearest)),flush=True)
def draw(single=False):
    level=.50 if single else .60
    W,H,D=(840,643,215) if single else (818,790,122)
    pt=72/D
    fig=plt.figure(figsize=(W/D,H/D),dpi=D,facecolor='white')
    a=fig.add_axes([0,0,1,1]);a.set_axis_off();a.set(xlim=(0,W),ylim=(H,0))
    def text(x,y,s,h,rotation=0,align='center'):
        a.text(x,y,s,fontsize=h*pt,ha=align,va='center',rotation=rotation,zorder=10)
    def line(x,y,lw,c='black',z=5):
        a.plot(x,y,lw=lw*pt,color=c,zorder=z,solid_capstyle='butt')
    for i,system in enumerate(['SAL'] if single else list(ox3)):
        baseX,baseY,L=(155.5,527.3,509.5) if single else (37.7+413.5*(i%2),323.6+399.5*(i//2),335.7)
        delta=L*np.sqrt(3)/2
        scale=L/335.7
        def xy(si,al):
            return baseX+L*(si+.5*al)/100,baseY-delta*al/100
        def seg(si,al,lw,c='black',z=5):
            line(*xy(np.array(si),np.array(al)),lw*scale,c,z)
        for n in np.arange(12.5,100,12.5):
            col='#d5d5d5' if n%25==0 else '#efefef'
            for si,al in [([0,100-n],[n,n]),([n,n],[0,100-n]),([100-n,0],[0,100-n])]:
                seg(si,al,.47,col,0)
        part=g[g.system==system]
        gx,gy=xy(part.SiO2.values,part.Al2O3.values)
        mesh=lattice(gx,gy,L)
        exclusion(a,xy,part,pt)
        if part.Trg.max()>=level:
            a.tricontourf(mesh,part.Trg.to_numpy(),[level,1],colors=['#dbe6ee'],zorder=1)
            a.tricontour(mesh,part.Trg.to_numpy(),[level],colors=['#292929'],linewidths=1.78*scale*pt,zorder=3)
        seg([0,100,0,0],[0,0,100,0],1.87)
        for n in np.arange(0,101,12.5):
            major=n%25==0
            ll=(5.2 if major else 3.1)*scale
            for (x,y),dx,dy in [(xy(n,0),-.50,.866),(xy(0,100-n),-.50,-.866),(xy(100-n,n),1.,0.)]:
                line([x,x+dx*ll],[y,y+dy*ll],(1.51 if major else 1.03)*scale)
            if major:
                x,y=xy(n,0);text(x-1.5*scale,y+17.5*scale,str(int(n)),15.5*scale)
                x,y=xy(0,100-n);text(x-8*scale,y-16*scale,str(int(n)),15.5*scale)
                x,y=xy(100-n,n);text(x+10.8*scale,y,str(int(n)),15.5*scale,align='left')
        text(baseX+.5*L,baseY+46.6*scale,chem('SiO2'),20.5*scale)
        text(baseX+.088*L,baseY-.577*delta,chem(ox3[system]),20.5*scale,60)
        text(baseX+.879*L,baseY-.573*delta,chem('Al2O3'),20.5*scale,-60)
        if not single:text(baseX-21.8,baseY-delta-19,'('+chr(97+i)+')',17.4)
        b=bg[bg.system==system];c=lab[lab.system==system]
        assert len(b)==S.loc[system,'plotted'] and len(c)==S.loc[system,'label_plotted']
        def dots(x,y,k,legend=False):
            color=['#8e9fb2','#a72b28','#000000'][k]
            dia=([6.9,11.1,10] if single else [5.4,8.9,8.6])[k] if legend else ([3.6,13.1,13.5] if single else [2.45,8.9,9.0])[k]
            a.scatter(x,y,marker='x' if k==2 else 'o',s=(dia*pt)**2,c=color,linewidths=((1.52 if legend else 2.17)*scale*pt if k==2 else 0),zorder=[2,6,7][k])
        for k,item in enumerate([b,c[c.label==1],c[c.label!=1]]):
            dots(*xy(item.SiO2.values,item.Al2O3.values),k)
        labels=['SciGlass','Glass','Non-Glass']
        counts=[len(b),int((c.label==1).sum()),int((c.label!=1).sum())]
        labels=[f'{label} ({count})' for label,count in zip(labels,counts)]
        for k,label in enumerate(labels):
            x=526.6 if single else baseX+225.0
            y=(85+27.6*k) if single else baseY-delta-11+20.5*k
            dots(x,y,k,True);text(x+(14 if single else 11.6),y,label,20.4 if single else 17.1,align='left')
        hatch_key(a,531 if single else baseX+228,168 if single else baseY-delta+50.5,pt,20.4 if single else 17.1)
    name='FigS2_2_SAL_050' if single else 'FigS2_1_060'
    fig.savefig(small/(name+'.png'),dpi=D)
    fig.savefig(figs/(name+'.png'),dpi=600)
    fig.savefig(figs/(name+'.pdf'),dpi=600)
    plt.close(fig)
draw();draw(True);color_map(.58,False);color_map(.62,False)
