"""Main Figure 6. One ratio per composition and a separate onset-based gamma series."""
from style import *

def load_trg():
    u=read('Fig06_Trg1511',work)
    assert list(u.columns)==ox+['Tg','Tliquidus','n_records','Trg']
    assert len(u)==1511 and not u.duplicated(ox).any()
    assert u.n_records.ge(1).all() and u.n_records.sum()==1674
    assert np.isfinite(u.values).all() and (u.Tliquidus>u.Tg).all() and (u.Tg>0).all()
    np.testing.assert_allclose(u.Trg,u.Tg/u.Tliquidus,rtol=1e-12)
    u['Trg']=u.Tg/u.Tliquidus
    return u

def draw():
    u=load_trg()
    v=read('gamma_onset',work)
    x=u.Trg
    y=v.CrystallizationOnset/(v.Tg+v.Tliquidus)
    assert len(v)==35 and np.isfinite(y).all()
    assert x.quantile([.1,.5,.9]).round(3).tolist()==[.582,.657,.726]
    assert y.quantile([.1,.5,.9]).round(3).tolist()==[.405,.443,.507]
    assert x.round(2).mode().tolist()==[.69]
    name='Fig06_Trg1511_gamma35'
    W,H=855,654
    D=217.17
    pt=72/D
    fig=plt.figure(figsize=(W/D,H/D),dpi=D,facecolor='white')
    a=fig.add_axes([153/W,109/H,583.5/W,469/H])
    a.set(xlim=(.5,2.5),ylim=(.25,.95),xticks=[1,2],yticks=np.arange(.3,.91,.1))
    a.tick_params(which='major',direction='out',length=9*pt,width=3*pt,labelbottom=False,labelleft=False)
    a.yaxis.set_minor_locator(mt.MultipleLocator(.05))
    a.tick_params(which='minor',direction='out',length=4.5*pt,width=2.8*pt)
    for s in a.spines.values():s.set_linewidth(3.45*pt)
    def textat(X,Y,content,px,align='center',rotation=0,va='baseline'):
        fig.text(X/W,1-Y/H,content,size=px*pt,ha=align,va=va,rotation=rotation,fontfamily=FAMILY,weight='bold')
    for tick in np.arange(.3,.91,.1):
        textat(137.7,545-(tick-.25)*469/.7+7.5,f'{tick:.1f}',24,'right')
    textat(79,310,'Value',39,rotation=90,va='center')
    textat(289.7,585,'T',29)
    textat(299.8,593,'rg',19.7,'left')
    textat(590.6,583.5,'γ',29)
    info=[]
    for j,(label,z,col,line) in enumerate(zip(['Trg','gamma'],[x,y],['#fbb36e','#49bbcd'],['#b05b09','#288593']),1):
        b,q1,m,q3,t=z.quantile([.1,.25,.5,.75,.9])
        # Whiskers reconstructed from the reference layout using Tukey fences on the IQR.
        low=z[z>=q1-1.5*(q3-q1)].min()
        high=z[z<=q3+1.5*(q3-q1)].max()
        assert low<=b<m<t<=high
        bins=z.round(2).value_counts()
        info.append(dict(minimum=z.min(),maximum=z.max(),P25=q1,P75=q3,mode_2dp='|'.join(f'{v:.2f}' for v in sorted(bins[bins==bins.max()].index)),mode_count=bins.max(),below_whisker=int((z<low).sum()),above_whisker=int((z>high).sum()),criterion=label,n=len(z),mean=z.mean(),SD=z.std(),lower_whisker=low,P10=b,P50=m,P90=t,upper_whisker=high,whisker_rule='observations within Q1 - 1.5 IQR and Q3 + 1.5 IQR',side_curve='normal density, peak scaled to half-box width'))
        a.vlines(j,low,high,color=line,lw=2.15*pt,zorder=0)
        a.hlines([low,high],j-.064,j+.064,color=line,lw=2.15*pt)
        grad(a,j-.12,j+.12,b,t,col,line,2.1*pt,rev=j==2,light=.42)
        a.scatter(j,z.mean(),marker='s',s=(7.1*pt)**2,ec='white',fc='none',lw=2.1*pt,zorder=3)
        a.hlines(m,j-.12,j+.12,color=line,lw=2.0*pt,zorder=4)
        h=np.linspace(z.mean()-3.25*z.std(),z.mean()+3.25*z.std(),400)
        a.plot(j+.12*np.exp(-.5*((h-z.mean())/z.std())**2),h,color=line,lw=2.05*pt,zorder=4)
        for val in [b,m,t]:
            a.text(j+.134,val-.0006,f'{val:.3f}',ha='left',va='center',size=19.65*pt)

    save(info,'Fig06_statistics')
    fig.savefig(figs/(name+'.png'),dpi=600)
    fig.savefig(figs/(name+'.pdf'),dpi=600)
    fig.savefig(small/(name+'.png'),dpi=D)
    plt.close(fig)

if __name__=='__main__':
    draw()
