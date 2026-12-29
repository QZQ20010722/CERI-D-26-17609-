from style import *
rows=[]
if not (work/'Density_specimens.csv').exists():
 # Published summary values are sufficient for the table and comparison plot.
 z=read('measurement_summary',work)
else:
 v=read('Acoustics_positions',work)
 m=read('Density_specimens',work)
 for sample in ['L1','L2']:
  d=m[m['sample']==sample];u=v[(v['sample']==sample)&(v.factor_to_m_s==1)]
  assert len(d)==len(u)==3
  rho=(.9982065-.0012)*d.m_air_g/(d.m_air_g-d.m_water_g)+.0012
  np.testing.assert_allclose(rho,d.rho_g_cm3)
  l,t=u.VL_raw,u.VT_raw
  q=t**2*(3*l**2-4*t**2)/(l**2-t**2)
  # Raw values are treated as km/s. Confirm against the instrument export.
  factor=1000
  spec=q*factor**2/1e6
  E=rho.mean()*spec.mean()
  spread=np.hypot(spec.mean()*rho.std(),rho.mean()*spec.std())
  rows.append(dict(sample=sample,rho=rho.mean(),rho_sd=rho.std(),scale_used=factor,VL_m_s=l.mean()*factor,VT_m_s=t.mean()*factor,E_GPa=E,propagated_sd=spread,specific_MJ_kg=spec.mean(),specific_sd=spec.std(),melts=1))
 z=pd.DataFrame(rows)
 check=read('Experimental_summary',work)
 np.testing.assert_allclose(z[['rho','E_GPa','propagated_sd','specific_MJ_kg']],check[['rho_mean','E_GPa','propagated_sd_GPa','specific_MJ_kg']])
save(z,'acoustic_check');print(z.to_string(index=False))
p=read('L1_L2_predictions',root/'results/ml').query("input=='normalized'")
fig,A=pair(h=3.55,w=4.55)
for a,col,pc,sd,label,lim in zip(A,['rho','E_GPa'],['rho_g_cm3','E_GPa'],['rho_sd','propagated_sd'],['Density (g/cm³)','Young’s modulus (GPa)'],[(2.55,2.675),(91.7,97.2)]):
 x=np.arange(2)
 a.errorbar(x-.08,z[col],yerr=z[sd],fmt='o',capsize=5,elinewidth=1.8,capthick=1.6,ms=8,mfc=aqua,mec='black',color=teal,label='Experiment')
 a.scatter(x+.08,p[pc],marker='s',s=63,ec='black',fc=colors[4],label='Prediction')
 a.set(xlim=(-.5,1.5),ylim=lim,ylabel=label,xticks=x,xticklabels=['L1','L2'])
 a.legend(labelspacing=.18,handletextpad=.25,handlelength=1.2)
output(fig,'S08_experiments')
if not all((work/f'{sample}_XRD_10-80_color.png').exists() for sample in ['L1','L2']):
 print('Source XRD images are local only. Skipped XRD layout.')
 raise SystemExit(0)
fig,A=pair(w=4.65,h=3.48)
for a,s in zip(A,['L1','L2']):
 im=np.array(Image.open(work/(s+'_XRD_10-80_color.png')).convert('RGB'))
 assert im.shape[:2]==(1417,2007)
 # Only crop original axes. Replace the black sample label above the trace, retaining every colored trace pixel.
 r=im[74:1132,354:1916].copy()
 patch=r[14:240,1300:]
 assert patch.min()>10 or np.max(np.ptp(patch,axis=2))<=2
 assert np.max(np.ptp(patch,axis=2))<=2
 patch[:]=255
 a.imshow(r,extent=[10+3*70/1567,80-2*70/1567,2*1000/1013,1060*1000/1013],aspect='auto',origin='upper',interpolation='none')
 a.set(xlim=(10,80),ylim=(0,1050),xticks=range(10,81,10),xlabel='2θ (°)',ylabel='Intensity (counts)')
 key(a,s)
output(fig,'S08_XRD')
