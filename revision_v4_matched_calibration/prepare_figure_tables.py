from pathlib import Path
import sys,importlib.util,itertools,json
import numpy as np,pandas as pd
from scipy import stats
P=Path(__file__).resolve().parent; OLD=P.parent
sp=importlib.util.spec_from_file_location('workflow',OLD/'workflow.py'); w=importlib.util.module_from_spec(sp); sp.loader.exec_module(w)
legacy=pd.read_csv(P/'statistical_results.csv'); legacy=legacy[~legacy.family.isin(['unvalidated_J_benchmarks','T_vs_zero'])]; legacy.to_csv(P/'statistical_results.csv',index=False)
d=pd.read_csv(P/'roi_source.csv'); h=pd.read_csv(P/'jacobian_histograms_roi.csv'); groups=[('Cumulative',['D1_to_D2','D1_to_D3','D1_to_D4']),('Consecutive',['D1_to_D2','D2_to_D3','D3_to_D4'])]
metrics=[('Compression','illustrative_compression_percent',2.5),('Expansion','illustrative_expansion_percent',2.5),('Total outside limits','illustrative_outside_percent',5)]
rows=[]; b=[]; n=[]; means=[]; densities=[]
for label,pairs in groups:
 for outcome,col in [('Displacement','displacement_um_median')]+[(a,c) for a,c,_ in metrics]:
  wide=d.pivot(index='roi_id',columns='comparison',values=col)[pairs].dropna(); r=stats.friedmanchisquare(*wide.to_numpy().T); rows.append(dict(group=label,outcome=outcome,n_rois=len(wide),n_mice=5,statistic=r.statistic,p_raw=r.pvalue,family='displacement_interval' if outcome=='Displacement' else 'J_interval'))
 for out,col,null in metrics:
  records=[]
  for pair in pairs:
   vals=d[d.comparison==pair][col]; q=vals.quantile([.25,.5,.75]); records.append(dict(group=label,outcome=out,column=col,comparison=pair,benchmark_percent=null,n_rois=len(vals),n_mice=5,median_percent=q.loc[.5],q25_percent=q.loc[.25],q75_percent=q.loc[.75],p_raw=w.test(vals.to_numpy()-null)))
  adjusted=w.holm([v['p_raw'] for v in records])
  for rec,adj in zip(records,adjusted): rec['p_holm']=adj; b.append(rec)
 for pair in pairs:
  vals=d[d.comparison==pair].jacobian_mean; means.append(dict(series=label,comparison=pair,n_rois=len(vals),n_mice=5,group_mean_J=vals.mean(),between_roi_SD=vals.std(ddof=1)))
  g=h[h.comparison==pair].copy(); g['density']=g['count']/g.valid_n/(g.right-g.left); av=g.groupby(['left','right'],as_index=False).density.mean(); densities.extend(dict(series=label,comparison=pair,left=r.left,right=r.right,equal_roi_density=r.density) for r in av.itertuples())
  n.append(dict(series=label,comparison=pair,n_rois=8,median_no_detectable_change_percent=d[d.comparison==pair].illustrative_middle_percent.median()))
r=pd.DataFrame(rows); r['p_holm']=r.groupby('family').p_raw.transform(lambda p:w.holm(p)); r.to_csv(P/'styled_interval_statistics.csv',index=False); pd.DataFrame(b).to_csv(P/'figure5_benchmark_statistics.csv',index=False); pd.DataFrame(n).to_csv(P/'no_detectable_change_annotation_source.csv',index=False)
jm=d[['mouse','roi','roi_id','comparison','jacobian_n','jacobian_mean','jacobian_median']].rename(columns={'jacobian_n':'n','jacobian_mean':'mean_J','jacobian_median':'median_J'}); jm.to_csv(P/'jacobian_distribution_qc.csv',index=False); pd.DataFrame(means).to_csv(P/'jacobian_mean_over_time.csv',index=False); pd.DataFrame(densities).to_csv(P/'jacobian_histograms_equal_roi.csv',index=False)
selected=h[h.roi_id=='window1_01753_14438__ROI_2'].copy(); assert selected.comparison.nunique()==5; selected['density']=selected['count']/selected.valid_n/(selected.right-selected.left); selected.to_csv(P/'selected_ROI_histograms.csv',index=False)
print('Prepared all updated figure tables; selected window1 ROI2 histograms.')
