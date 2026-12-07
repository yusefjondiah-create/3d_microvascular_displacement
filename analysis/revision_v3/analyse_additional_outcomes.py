from pathlib import Path
import itertools,importlib.util
import numpy as np,pandas as pd
from scipy import stats
P=Path(__file__).resolve().parent; OLD=P.parent
sp=importlib.util.spec_from_file_location('workflow',OLD/'workflow.py'); w=importlib.util.module_from_spec(sp); sp.loader.exec_module(w)
RESULTS=[]
def estimate(values):
 x=np.asarray(values,float); n=len(x); mean=x.mean(); sd=x.std(ddof=1); se=sd/np.sqrt(n); half=stats.t.ppf(.975,n-1)*se; return dict(n=n,effect_mean=mean,effect_median=np.median(x),sd=sd,ci95_mean_low=mean-half,ci95_mean_high=mean+half)
def addpaired(wide,scope,family,contrasts):
 for a,b in contrasts:
  part=wide[[a,b]].dropna(); x=(part[b]-part[a]).to_numpy(); RESULTS.append(dict(scope=scope,family=family,contrast=str(b)+' minus '+str(a),test='two-sided exact signed-rank',p_raw=w.test(x),**estimate(x)))
def addoverall(wide,scope,family,contrast):
 part=wide.dropna(); r=stats.friedmanchisquare(*part.to_numpy().T); RESULTS.append(dict(scope=scope,family=family,contrast=contrast,test='Friedman asymptotic repeated measures',n=len(part),statistic=r.statistic,p_raw=r.pvalue))
def studies(data,index,value,columns,tag):
 for scope,part,key in [('ROI_exploratory',data,index),('mouse_sensitivity',data.groupby(['mouse','session'],as_index=False)[value].median(),'mouse')]:
  wide=part.pivot(index=key,columns='session',values=value)[columns]; addoverall(wide,scope,tag+'_overall','four sessions'); addpaired(wide,scope,tag+'_day_pairs',list(itertools.combinations(columns,2)))
# Dice and both T summaries can be analysed without voxel recomputation.
dice=pd.read_csv(P/'combined_figure_dice_roi_source.csv')
for scope,data in [('ROI_exploratory',dice),('mouse_sensitivity',dice.groupby('mouse',as_index=False)[['before','rigid','combined']].median())]:
 wide=data[['before','rigid','combined']]; addoverall(wide,scope,'Dice_overall','three registration stages'); addpaired(wide,scope,'Dice_stage_pairs',list(itertools.combinations(['before','rigid','combined'],2)))
t=pd.read_csv(P/'T_roi_source.csv'); tdesc=[]
for scope,data in [('ROI_exploratory',t),('mouse_sensitivity',t.groupby('mouse',as_index=False)[['T_um_mean','T_um_median']].median())]:
 for outcome in ['T_um_mean','T_um_median']:
  x=data[outcome].to_numpy(); RESULTS.append(dict(scope=scope,family='T_mean_and_median_vs_zero',contrast=outcome,test='two-sided exact signed-rank',p_raw=w.test(x),**estimate(x))); tdesc.append(dict(scope=scope,outcome=outcome,n=len(x),group_mean=np.mean(x),group_median=np.median(x),q25=np.quantile(x,.25),q75=np.quantile(x,.75),sd=np.std(x,ddof=1)))
for outcome in ['T_um_mean','T_um_median']:
 x=t.set_index(['mouse','roi_id'])[outcome]; sums=x.groupby(level='mouse').sum().to_numpy(); obs=abs(x.mean()); perm=np.array([abs(np.dot(signs,sums)/len(x)) for signs in itertools.product([-1,1],repeat=len(sums))]); RESULTS.append(dict(scope='mouse_cluster_sign_flip',family='T_mean_and_median_vs_zero',contrast=outcome,test='two-sided exact mouse-cluster sign flip',p_raw=float(np.mean(perm>=obs-1e-12)),**estimate(x)))
pd.DataFrame(tdesc).to_csv(P/'T_mean_median_descriptives.csv',index=False)
if (P/'segmented_vessel_volume_source.csv').exists():
 for filename,value,tag in [('segmented_vessel_volume_source.csv','vessel_volume_um3','segmented_vessel_volume'),('tracked_domain_volume_source.csv','volume_ratio_to_D1','tracked_domain_volume')]:
  data=pd.read_csv(P/filename); studies(data,'roi_id',value,['D1','D2','D3','D4'],tag)
  # Percent changes between unique day pairs, on a consistent measurement per session.
  records=[]
  for rid,part in data.groupby('roi_id'):
   values=part.set_index('session')[value]
   for a,b in [('D1','D2'),('D1','D3'),('D1','D4'),('D2','D3'),('D3','D4')]: records.append(dict(mouse=part.mouse.iloc[0],roi_id=rid,comparison=a+'_to_'+b,percent_change=(values[b]/values[a]-1)*100))
  changes=pd.DataFrame(records); changes.to_csv(P/(tag+'_interval_changes.csv'),index=False)
  for scope,part,key in [('ROI_exploratory',changes,'roi_id'),('mouse_sensitivity',changes.groupby(['mouse','comparison'],as_index=False).percent_change.median(),'mouse')]:
   for comparison,g in part.groupby('comparison'):
    x=g.percent_change.to_numpy(); RESULTS.append(dict(scope=scope,family=tag+'_change_vs_zero',contrast=comparison,test='two-sided exact signed-rank',p_raw=w.test(x),**estimate(x)))
   wide=part.pivot(index=key,columns='comparison',values='percent_change')
   contrasts=set(itertools.combinations(['D1_to_D2','D1_to_D3','D1_to_D4'],2))|set(itertools.combinations(['D1_to_D2','D2_to_D3','D3_to_D4'],2)); addpaired(wide,scope,tag+'_interval_contrasts',sorted(contrasts))
 d=pd.read_csv(P/'roi_source.csv')
 for scope,data,key in [('ROI_exploratory',d,'roi_id'),('mouse_sensitivity',d.groupby(['mouse','comparison'],as_index=False).jacobian_mean.median(),'mouse')]:
  wide=data.pivot(index=key,columns='comparison',values='jacobian_mean'); groups=[('Cumulative',['D1_to_D2','D1_to_D3','D1_to_D4']),('Consecutive',['D1_to_D2','D2_to_D3','D3_to_D4'])]
  for label,pairs in groups: addoverall(wide[pairs],scope,'mean_J_interval_overall',label)
  contrasts=set(itertools.combinations(groups[0][1],2))|set(itertools.combinations(groups[1][1],2)); addpaired(wide,scope,'mean_J_interval_contrasts',sorted(contrasts))
r=pd.DataFrame(RESULTS); r['p_holm']=r.groupby(['scope','family']).p_raw.transform(lambda x:w.holm(x)); r.to_csv(P/'additional_statistical_results.csv',index=False)
print(r[['scope','family','contrast','n','p_raw','p_holm']].to_string(index=False))
