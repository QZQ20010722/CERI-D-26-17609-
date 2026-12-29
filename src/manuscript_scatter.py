"""Manuscript Fig. 4 layout. Coordinates in the embedded image's 918 x 1352 reference frame."""
from style import *
from sklearn.metrics import r2_score

def parity():
    D=220
    pt=72/D
    W=918
    width,height=312,302
    table=read('Table1_all20',root/'results/ml')
    wins=read('Selected_by_CV',root/'results/ml').set_index('prop').model
    areas=[(104,80.6),(551.8,80.6),(104,527.5),(551.8,526.4),(319.4,975.2)]
    tags=[(21.4,47),(467.5,47),(21.4,494),(467.5,494),(280.2,944)]
    bounds=[(1,5.5,.5),(0,160,20),(400,1500,200),(250,3500,500),(600,1900,200)]
    fills=['#01746d','#25c6b7']
    records=[]
    for tx in [False,True]:
        H=906 if tx else 1352
        fig=plt.figure(figsize=(W/D,H/D),dpi=D,facecolor='white')
        def txt(x,y,string,px=15.2,ha='left',va='baseline',rot=0):
            return fig.text(x/W,1-y/H,string,fontfamily='Times New Roman',weight='bold',size=px*pt,ha=ha,va=va,rotation=rot,linespacing=1.0)
        for j,(left,top) in enumerate(areas[:4 if tx else 5]):
            idx=4 if tx else j
            p=props[idx];m=models[j] if tx else wins[p]
            ref=table[(table.prop==p)&(table.model==m)].iloc[0]
            assert tx or ref.rank_MSE==1
            points=read(p+'_'+m+'_pred',root/'results/ml/predictions')
            lo,hi,inc=bounds[idx]
            assert points[['pred','y']].min().min()>=lo and points[['pred','y']].max().max()<=hi
            ticks=np.arange(np.ceil(lo/inc)*inc,hi+inc*.0001,inc)
            bottom=top+height
            a=fig.add_axes([left/W,(H-bottom)/H,width/W,height/H])
            a.set(xlim=(lo,hi),ylim=(lo,hi),xticks=ticks,yticks=ticks)
            a.tick_params(top=False,right=False,length=5.2*pt,width=1.86*pt,direction='in',labelbottom=False,labelleft=False)
            for sp in a.spines.values():sp.set_linewidth(1.86*pt)
            for t in ticks:
                fraction=(t-lo)/(hi-lo)
                label=f'{t:.1f}' if idx==0 else str(int(t))
                txt(left+fraction*width,bottom+17.6,label,15.2,ha='center')
                txt(left-5.8,bottom-height*fraction+4.95,label,15.2,ha='right')
            xx=left+width/2
            yy=top+height/2
            u=['g/cm³','GPa','K','K','K'][idx]
            txt(xx,bottom+(50.2 if idx==0 else 47.4),'Predict values('+u+')',22.7,ha='center')
            txt(left-[50.4,53.9,61.8,61.8,61.8][idx],yy,'True values('+u+')',22.7,ha='center',va='center',rot=90)
            txt(*tags[j],'('+chr(97+j)+')',36.3)
            label_x=left+(25 if idx==0 else 19)
            label_y=top+(25.2 if idx==0 else 29.1)
            if idx<2:
                txt(label_x,label_y,('ρ' if idx==0 else 'E')+'_'+m,22.6)
            else:
                txt(label_x,label_y,'T',22.6)
                sub=['g','l','x'][idx-2]
                txt(label_x+15,label_y+5.4,sub,15.7)
                txt(label_x+(19 if sub=='l' else 22.6),label_y,'_'+m,22.6)
            indent=-13 if tx and m=='KNN' else 0
            for k,(subset,col,lab) in enumerate(zip(['train','test'],fills,['Train','Test'])):
                d=points[points.subset==subset]
                assert len(d)==int(ref['train_n' if k==0 else 'n_test'])
                value=r2_score(d.y,d.pred)
                np.testing.assert_allclose(value,ref['R2_'+subset],atol=1e-10)
                a.scatter(d.pred,d.y,s=(6.45*pt)**2,color=col,linewidths=0,edgecolors='none',zorder=1+k)
                y=top+44+k*20.7-(5 if idx==0 else 0)
                a.plot([(29.6+indent)/width],[1-(y-top)/height],transform=a.transAxes,marker='o',ms=6.45*pt,color=col,mew=0,zorder=5)
                txt(left+45.3+indent,y+5.2,lab+'(R²='+format(value,'.3f')+')',15.25)
                records.append(dict(figure='S02' if tx else 'Fig04',panel=chr(97+j),property=p,model=m,subset=subset,n=len(d),R2=value,axis_min=lo,axis_max=hi,x='pred',y='y',outside=0))
            a.plot([lo,hi],[lo,hi],color='black',lw=1.27*pt,ls=(0,(5.35,5.35)),dash_capstyle='butt',zorder=3.5)
        name='S02_Tx_models' if tx else 'Fig04_prediction'
        fig.savefig(small/(name+'.png'),dpi=D)
        fig.savefig(figs/(name+'.pdf'),dpi=600)
        fig.savefig(figs/(name+'.png'),dpi=600)
        plt.close(fig)
    save(records,'scatter_check')
if __name__=='__main__':parity()
