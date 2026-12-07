from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
P=Path(__file__).resolve().parent
D=pd.read_csv(P/'roi_source.csv'); B=pd.read_csv(P/'figure5_benchmark_statistics.csv'); S=pd.read_csv(P/'styled_interval_statistics.csv'); T=pd.read_csv(P/'T_roi_source.csv'); H=pd.read_csv(P/'T_histograms.csv'); JH=pd.read_csv(P/'jacobian_histograms_equal_roi.csv'); JM=pd.read_csv(P/'jacobian_distribution_qc.csv'); ST=pd.read_csv(P/'statistical_results.csv'); manifest=pd.read_csv(P/'input_manifest.csv'); E=pd.read_csv(P/'additional_statistical_results.csv'); CAL=json.loads((P/'analysis_settings.json').read_text()); lower=CAL['limits']['compression_limit_J']; upper=CAL['limits']['expansion_limit_J']; SELECTED=pd.read_csv(P/'selected_ROI_histograms.csv')
navy='#192f49'; gray='#a4b0bc'; teal='#4399a3'; coral='#e4927d'; purple='#9683b6'; timecolors=[teal,purple,coral]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'axes.labelsize':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8793a0','svg.fonttype':'none'})
groups=[('Cumulative',['D1_to_D2','D1_to_D3','D1_to_D4']),('Consecutive',['D1_to_D2','D2_to_D3','D3_to_D4'])]
fig=plt.figure(figsize=(16,21)); gs=fig.add_gridspec(6,6,left=.065,right=.98,top=.90,bottom=.08,hspace=.72,wspace=.9,height_ratios=[1,1.1,1.1,1,1,1.1])
def axstyle(ax): ax.grid(axis='y',color='#e2e7ed',lw=.65); ax.set_axisbelow(True)
def labelpairs(ax,pairs): ax.set_xticks(range(3),[p.replace('_to_',' → ') for p in pairs]); axstyle(ax)
def ptxt(p): return '<0.001' if p<.001 else f'{p:.3f}'
def star(p): return '***' if p<.001 else '**' if p<.01 else '*' if p<.05 else 'ns'
def trace(ax,pairs,col,c):
 wide=D.pivot(index='roi_id',columns='comparison',values=col)[pairs]
 for _,vals in wide.iterrows(): ax.plot(range(3),vals,'o-',color=c,lw=.7,ms=3.5,mfc='white',alpha=.45)
 q=wide.quantile([.25,.5,.75]).to_numpy(); ax.fill_between(range(3),q[0],q[2],color=c,alpha=.18); ax.plot(range(3),q[1],'D-',color=navy,lw=2,ms=4); labelpairs(ax,pairs)
# Dice: one row per unique registration, sourced directly from metadata.
records=[]
for r in manifest.itertuples():
 m=json.loads((Path(r.filepath)/'summary.json').read_text()); records.append(dict(mouse=r.mouse,roi=r.roi,roi_id=r.roi_id,comparison=r.comparison,before=m['dice_before'],rigid=m['dice_after_rigid'],combined=m['dice_after']))
dice=pd.DataFrame(records); dice.to_csv(P/'combined_figure_dice_registration_source.csv',index=False); dm=dice.groupby(['mouse','roi','roi_id'])[['before','rigid','combined']].median().reset_index(); dm.to_csv(P/'combined_figure_dice_roi_source.csv',index=False)
ax=fig.add_subplot(gs[0,:2])
for r in dice.itertuples(): ax.plot(range(3),[r.before,r.rigid,r.combined],color=gray,alpha=.22,lw=.6)
q=dm[['before','rigid','combined']].quantile([.25,.5,.75]).to_numpy(); ax.errorbar(range(3),q[1],yerr=[q[1]-q[0],q[2]-q[1]],color=navy,marker='D',lw=2,capsize=4); ax.set(xticks=range(3),xticklabels=['Before','After rigid','After combined'],ylim=(0,1),ylabel='Dice coefficient',title='a  Registration overlap'); ax.text(.02,.98,'n = 8 ROIs; 40 registrations',transform=ax.transAxes,va='top',fontsize=8); axstyle(ax)
r=E[(E.scope=='ROI_exploratory')&(E.family=='Dice_overall')].iloc[0]; ax.text(0,1.04,f'Stage effect: p_adj {"< 0.001" if r.p_holm<.001 else "= "+ptxt(r.p_holm)}',transform=ax.transAxes,fontsize=9)
ax.text(.98,.04,'All paired stage p_adj = 0.023',transform=ax.transAxes,ha='right',fontsize=8,color=navy,bbox=dict(facecolor='white',edgecolor='none',alpha=.8))
for k,(name,pairs) in enumerate(groups):
 ax=fig.add_subplot(gs[0,2+k*2:4+k*2]); trace(ax,pairs,'displacement_um_median',gray); r=S[(S.group==name)&(S.outcome=='Displacement')].iloc[0]; ax.set(title=f'{chr(98+k)}  {name} displacement',ylabel='ROI median displacement (µm)'); ax.text(0,1.04,f'Interval: {star(r.p_holm)}, p_adj = {ptxt(r.p_holm)}',transform=ax.transAxes,fontsize=9); ax.text(.98,.97,'vs zero: p_adj = 0.020*',ha='right',va='top',transform=ax.transAxes,fontsize=8); ax.margins(y=.23)
for row,(name,pairs) in enumerate(groups):
 ax=fig.add_subplot(gs[row+1,:3])
 for pair,c in zip(pairs,timecolors):
  g=SELECTED[SELECTED.comparison==pair]; center=(g.left+g.right)/2; mean=JM[(JM.comparison==pair)&(JM.roi_id=='window1_01753_14438__ROI_2')].mean_J.iloc[0]; ax.plot(center,g.density,color=c,lw=1.6,label=f'{pair.replace("_to_"," → ")}; mean = {mean:.3f}'); ax.fill_between(center,0,g.density,color=c,alpha=.10); ax.axvline(mean,color=c,ls=':',lw=.8)
 ax.axvspan(lower,upper,color='#9eabb8',alpha=.18,zorder=-1)
 ax.text(.98,.97,'Shaded region:\nNo detectable change',transform=ax.transAxes,ha='right',va='top',fontsize=8,color=navy,bbox=dict(facecolor='white',edgecolor='none',alpha=.85))
 ax.axvline(1,color=navy,ls='--',lw=.9); ax.set(xlim=(.5,1.5),xlabel='Jacobian determinant J',ylabel='Selected-ROI voxel density',title=f'{chr(100+row*2)}  {name}: window 1, ROI 2'); ax.legend(frameon=False,fontsize=8,loc='upper left'); axstyle(ax)
 ax=fig.add_subplot(gs[row+1,3:]); wide=JM.pivot(index='roi_id',columns='comparison',values='mean_J')[pairs]
 for _,v in wide.iterrows(): ax.plot(range(3),v,'o-',color=gray,alpha=.55,lw=.8,ms=3.5,mfc='white')
 ax.errorbar(range(3),wide.mean(),yerr=wide.std(ddof=1),color=navy,marker='D',lw=2,capsize=4,ms=4); ax.axhline(1,color=navy,ls='--',lw=.9); ax.set(title=f'{chr(101+row*2)}  {name}: mean Jacobian',ylabel='ROI mean Jacobian J'); labelpairs(ax,pairs)
 r=E[(E.scope=='ROI_exploratory')&(E.family=='mean_J_interval_overall')&(E.contrast==name)].iloc[0]; ax.text(0,1.04,f'Interval: {star(r.p_holm)}, p_adj = {ptxt(r.p_holm)}',transform=ax.transAxes,fontsize=9)
metrics=[('Compression','illustrative_compression_percent',teal,2.5),('Expansion','illustrative_expansion_percent',coral,2.5),('Total outside limits','illustrative_outside_percent',purple,5)]
for row,(name,pairs) in enumerate(groups):
 for k,(out,col,c,null) in enumerate(metrics):
  ax=fig.add_subplot(gs[3+row,k*2:k*2+2]); trace(ax,pairs,col,c); ax.axhline(null,color=gray,ls='--',lw=1); r=S[(S.group==name)&(S.outcome==out)].iloc[0]; ax.set(title=f'{chr(104+row*3+k)}  {name}: {out.lower()}',ylabel='Supported finite voxels (%)',ylim=(0,100 if k!=1 else max(25,float(D[col].max())*1.25))); ax.text(0,1.04,f'Interval: {star(r.p_holm)}, p_adj = {ptxt(r.p_holm)}',transform=ax.transAxes,fontsize=9)
  for x,pair in enumerate(pairs):
   b=B[(B.group==name)&(B.column==col)&(B.comparison==pair)].iloc[0]; mark=star(b.p_holm)+((' ↑' if b.median_percent>null else ' ↓') if b.p_holm<.05 else ''); ax.text([.25,1,1.75][x],.98,f'{mark}\np_adj = {ptxt(b.p_holm)}',transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=8,color=c)
  if k==2:
   ax.text(.5,-.17,'No detectable change (median)',transform=ax.transAxes,ha='center',va='top',fontsize=8,color=navy)
   for xpos,pair in enumerate(pairs):
    middle=D[D.comparison==pair].illustrative_middle_percent.median()
    ax.text(xpos,-.26,f'{middle:.1f}%',transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=8,color=navy)
ax=fig.add_subplot(gs[5,:3])
for rid,g in H.groupby('roi_id'):
 center=(g.left+g.right)/2; density=g['count']/g['count'].sum()/(g.right-g.left); ax.plot(center,density,color=gray,alpha=.7,lw=1)
ax.axvline(0,color=navy,ls='--',lw=1); ax.set(title='n  T distributions within the eight ROIs',xlabel='Mapped T (µm)',ylabel='Voxel probability density'); axstyle(ax)
ax=fig.add_subplot(gs[5,3:]); values=T.T_um_mean.to_numpy(); mean=values.mean(); sd=values.std(ddof=1)
ax.bar(0,mean,width=.5,color='#c9d9e6',ec=navy,lw=1.3); ax.errorbar(0,mean,yerr=sd,fmt='none',ecolor=navy,capsize=6,lw=2)
ax.scatter(np.linspace(-.15,.15,len(values)),values,edgecolors=gray,facecolors='white',s=25,zorder=4); ax.axhline(0,color=gray,ls='--'); ax.set(xlim=(-.6,.6),ylim=(values.min()-2,8),xticks=[0],xticklabels=['Mean across ROI mean T values ± SD'],ylabel='ROI mean mapped T (µm)',title='o  Mean root-sum-square comparison')
r=E[(E.scope=='ROI_exploratory')&(E.family=='T_mean_and_median_vs_zero')&(E.contrast=='T_um_mean')].iloc[0]; m=E[(E.scope=='mouse_sensitivity')&(E.family=='T_mean_and_median_vs_zero')&(E.contrast=='T_um_mean')].iloc[0]; ax.text(.02,.97,f'ROI p_adj = {ptxt(r.p_holm)}\nMouse p_adj = {ptxt(m.p_holm)}',transform=ax.transAxes,ha='left',va='top',fontsize=9); axstyle(ax)
for axis in [*fig.axes[:3],fig.axes[4],fig.axes[6],*fig.axes[7:13]]:
 title=axis.get_title(); axis.set_title(''); axis.set_title(title,loc='left',pad=30,fontweight='bold',fontsize=11)
fig.suptitle('Longitudinal registration, displacement and local deformation\nn = 8 ROIs | σ = 22 µm on displacement components',fontsize=20,color=navy,y=.985)
legend=[Line2D([0],[0],color=gray,marker='o',mfc='white',lw=.8,label='Individual ROI / registration trace'),Line2D([0],[0],color=navy,marker='D',lw=2,label='Group summary'),Line2D([0],[0],color=gray,ls='--',label='Reference / nominal benchmark')]
fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.036),ncol=3,frameon=False,fontsize=10)
fig.text(.5,.008,'Dice, displacement and categories: median/IQR. T and mean-J: mean/SD. Histograms d/f: window 1, ROI 2.\np_adj = Holm-adjusted p; benchmark adjustment spans three intervals within each outcome and series. ROI tests are exploratory.\nPositive displacement does not establish movement above noise. Old category limits use different calibration processing. T does not establish directional persistence.',ha='center',fontsize=9,color=navy)
fig.savefig(P/'figure5_main.svg',bbox_inches='tight'); fig.savefig(P/'figure5_main_preview.png',dpi=100,bbox_inches='tight'); fig.savefig(P/'figure5_main.png',dpi=600,bbox_inches='tight'); plt.close(fig)
summary=dm[['before','rigid','combined']].quantile([.25,.5,.75]); summary.to_csv(P/'combined_figure_dice_summary.csv'); print(summary.to_string()); print('Saved combined_figure_with_dice SVG and 600-dpi PNG.')
(P/'figure5_main_caption.md').write_text('''Main Figure 5. (a-c) Dice registration overlap and cumulative/consecutive residual displacement, unchanged from the preceding figure. (d,f) Selected single-ROI Jacobian distributions for window1_01753_14438 ROI_2; (e,g) group mean-Jacobian trajectories across all eight ROIs. (h-m) Cumulative/consecutive compression, expansion and total outside-limit percentages with no detectable change median percentages. (n) Descriptive ROI T distributions; (o) mean T with between-ROI SD, eight ROI points and existing adjusted ROI/mouse tests. Main panel order corresponds exactly to former A-C, P-S, H-M, N-O, renumbered a-o. Former D-G volume panels are saved separately as supplement_volume.svg/png and are not included in this main figure. Data, percentages and statistical tests are unchanged. Sigma22 displacement-component smoothing and old exact limits 0.9694639801979065/1.1318370819091796 remain as requested; the old threshold-processing difference remains documented. ROI-level inference and nominal benchmark interpretation are exploratory. No detectable change denotes category membership, not proof of zero biological change. T does not establish randomness or directional persistence. Sources: the same CSVs and analysis_settings.json in revision_v3; only plot arrangement changed.
''',encoding='utf-8')
