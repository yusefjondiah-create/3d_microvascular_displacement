from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
P=Path(__file__).resolve().parent; S=pd.read_csv(P/'additional_statistical_results.csv'); navy='#192f49'; gray='#a3afbb'; teal='#4399a3'; purple='#9683b6'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
fig,axs=plt.subplots(2,2,figsize=(13,9)); fig.subplots_adjust(left=.08,right=.98,bottom=.16,top=.81,wspace=.3,hspace=.65); summary=[]
def draw(ax,wide,c):
 for _,v in wide.iterrows(): ax.plot(range(len(wide.columns)),v,'o-',color=gray,lw=.8,ms=4,mfc='white',alpha=.6)
 q=wide.quantile([.25,.5,.75]).to_numpy(); ax.fill_between(range(len(wide.columns)),q[0],q[2],color=c,alpha=.18); ax.plot(range(len(wide.columns)),q[1],'D-',color=navy,lw=2,ms=5); ax.grid(axis='y',color='#e5e9ee'); return q
for row,(file,value,tag,label,c) in enumerate([('segmented_vessel_volume_source.csv','vessel_volume_um3','segmented_vessel_volume','Segmented vessel volume',teal),('tracked_domain_volume_source.csv','volume_change_percent','tracked_domain_volume','Tracked-region mapped volume',purple)]):
 d=pd.read_csv(P/file); wide=d.pivot(index='roi_id',columns='session',values=value)[['D1','D2','D3','D4']]
 if row==0: wide=wide/1e6
 ax=axs[row,0]; q=draw(ax,wide,c); r=S[(S.scope=='ROI_exploratory')&(S.family==tag+'_overall')].iloc[0]; ax.set(xticks=range(4),xticklabels=wide.columns,ylabel='Vessel volume (10⁶ µm³)' if row==0 else 'Mapped volume change from D1 (%)',title=f'{chr(97+2*row)}  {label}'); ax.text(0,1.05,f'Day effect: p = {r.p_raw:.3f}',transform=ax.transAxes,fontsize=10)
 if row: ax.axhline(0,color=gray,ls='--',lw=1)
 for col,day in enumerate(wide.columns): summary.append(dict(outcome=tag,session=day,median=q[1,col],q25=q[0,col],q75=q[2,col],units='1e6 um3' if row==0 else 'percent'))
 changes=pd.read_csv(P/(tag+'_interval_changes.csv')); pairs=['D1_to_D2','D1_to_D3','D1_to_D4','D2_to_D3','D3_to_D4']; wide=changes.pivot(index='roi_id',columns='comparison',values='percent_change')[pairs]; ax=axs[row,1]; draw(ax,wide,c); ax.axhline(0,color=gray,ls='--',lw=1); ax.set(xticks=range(5),xticklabels=[v.replace('_to_',' → ') for v in pairs],ylabel='Volume change per interval (%)',title=f'{chr(98+2*row)}  {label}: interval changes'); ax.tick_params(axis='x',labelsize=9)
 tests=S[(S.scope=='ROI_exploratory')&(S.family==tag+'_change_vs_zero')]; ax.text(0,1.05,f'Vs zero: all Holm-adjusted p ≥ {tests.p_holm.min():.3f}',transform=ax.transAxes,fontsize=10)
for axis in axs.flat:
 title=axis.get_title(); axis.set_title(''); axis.set_title(title,loc='left',pad=32,fontsize=11,fontweight='bold')
fig.suptitle('Supplementary volume analyses across days and sessions\nn = 8 ROIs | two distinct volume measurements',fontsize=17,color=navy)
fig.legend(handles=[Line2D([0],[0],color=gray,marker='o',mfc='white',label='Individual ROI'),Line2D([0],[0],color=navy,marker='D',label='Median across ROIs'),Line2D([0],[0],color=gray,lw=8,alpha=.3,label='Between-ROI IQR')],loc='lower center',bbox_to_anchor=(.5,.075),ncol=3,frameon=False)
fig.text(.5,.025,'Top: total segmented vessel volume within the acquired ROI. Bottom: Jacobian-integrated volume of one common tracked D1 domain.\nThese are not whole-brain or whole-tissue volumes. Consecutive tracked-domain changes are derived from the same D1-referenced volumes.\nROI tests are exploratory; full paired contrasts and five-mouse sensitivities are in the source statistics.',ha='center',fontsize=9,color=navy)
for ext,dpi in [('svg',None),('png',600)]: fig.savefig(P/('supplement_volume.'+ext),dpi=dpi,bbox_inches='tight')
fig.savefig(P/'supplement_volume_preview.png',dpi=110,bbox_inches='tight'); plt.close(fig); pd.DataFrame(summary).to_csv(P/'volume_figure_descriptives.csv',index=False)
(P/'supplement_volume_caption.md').write_text('''Volume across sessions. (a) Total segmented vessel volume from saved baseline/target mask volumes, reconciled to one input and one value per ROI/day. (b) Percent differences between unique session pairs. This outcome reflects vascular segmentation within the acquired image and can change with anatomy, signal or segmentation. (c) Volume change of a common D1 vessel-support/interior domain, integrated using matched sigma22 full-field Jacobians over locations valid in all three cumulative moving fields. The same domain is used for D1-D4. This estimates mapped domain volume assuming appropriate one-to-one spatial correspondence; it is not whole-tissue/whole-brain volume. (d) Percent changes between volumes of that same tracked domain; independently registered consecutive support masks are not substituted. Open points/gray lines show ROIs; navy diamonds and shading show group median/IQR. Friedman day tests are shown; signed-rank interval-vs-zero tests use Holm correction across five unique intervals. Six paired day and interval contrasts and mouse-level sensitivity are reported in additional_statistical_results.csv. Sources: segmented_vessel_volume_source.csv, tracked_domain_volume_source.csv, *_interval_changes.csv and volume_figure_descriptives.csv. Rerun: Python plot_volume_outcomes.py.
''',encoding='utf-8')
print('Saved volume_across_days figure.')
