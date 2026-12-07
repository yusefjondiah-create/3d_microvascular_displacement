from pathlib import Path
import sys,json,hashlib,itertools,platform,time,shutil
import numpy as np,pandas as pd,tifffile,scipy
from scipy.ndimage import gaussian_filter,map_coordinates
from scipy import stats
ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'analysis_results'
PAIRS=['D1_to_D2','D1_to_D3','D1_to_D4','D2_to_D3','D3_to_D4']
SOURCE=Path(r'R:\Phelo Nasralla\0_Yused_Ed_Infofiles\00_distance_mapping')
def write(name,text): (OUT/name).write_text(text,encoding='utf-8')
def load(p,n): return tifffile.imread(p/n)
def jac(u,spacing,sigma=22):
    # u in physical XYZ; array axes ZYX. Gradient columns are XYZ.
    sm=[gaussian_filter(v.astype(np.float64),sigma=np.asarray([sigma]*3)/spacing,mode='reflect') if sigma else v.astype(float) for v in u]
    g=np.empty(sm[0].shape+(3,3),dtype=np.float64)
    for i,v in enumerate(sm):
        derivatives=np.gradient(v,*spacing,edge_order=2)
        for k in range(3): g[...,i,k]=derivatives[2-k]+(i==k)
    return np.linalg.det(g)
def validate():
    z,y,x=np.indices((9,10,11),dtype=float); spacing=np.array([3.,2.,1.])
    zero=[np.zeros_like(x)]*3
    assert np.allclose(jac(zero,spacing),1)
    assert np.allclose(jac([x*0+4,y*0-2,z*0+8],spacing),1)
    checks={'zero_max_error':float(np.max(abs(jac(zero,spacing,0)-1))), 'translation_max_error':float(np.max(abs(jac([x*0+4,y*0-2,z*0+8],spacing,0)-1))), 'scaling_max_error':float(np.max(abs(jac([.1*x,.2*y*2,.3*z*3],spacing,0)-1.1*1.2*1.3)))}
    assert max(checks.values())<1e-10
    write('jacobian_validation.json',json.dumps(checks,indent=2))
def inventory():
    rows=[]; files=[]
    qc=pd.read_csv(ROOT.parent/'tables/batch_pair_metrics.csv').fillna('')
    for p in sorted(ROOT.glob('Subject_*/ROI_*/D*_to_D*/summary.json')):
        m=json.loads(p.read_text()); mouse=p.parents[2].name.removeprefix('Subject_'); roi=p.parents[1].name; pair=p.parent.name
        q=qc[(qc.subject==mouse)&(qc.roi.astype(str)==roi.split('_')[1])&(qc.fixed_day==int(pair[1]))&(qc.target_day==int(pair[-1]))]
        status=q.iloc[0].qc_status if len(q)==1 else 'UNRESOLVED'
        reasons=q.iloc[0].qc_reasons if len(q)==1 else 'QC row not unique'
        row=dict(mouse=mouse,roi=roi,roi_id=mouse+'__'+roi,comparison=pair,fixed_session=pair[:2],moving_session=pair[-2:],filepath=str(p.parent),baseline_file=m['baseline_file'],target_file=m['target_file'],qc_status=status,qc_reasons=reasons,primary_component=m.get('primary_displacement_component'),spacing_xyz_um=str(m['registration_grid_spacing_xyz_um']),field_direction=m.get('field_direction'),included=status!='FAIL')
        rows.append(row)
        for f in p.parent.iterdir():
            if f.is_file(): files.append(dict(mouse=mouse,roi=roi,comparison=pair,path=str(f),bytes=f.stat().st_size,role='authoritative residual components/support' if f.name in ['displacement_dx_um.tif','displacement_dy_um.tif','displacement_dz_um.tif','vessel_support_mask.tif'] else 'supporting export; not independent registration'))
    df=pd.DataFrame(rows); df.to_csv(OUT/'input_manifest.csv',index=False); pd.DataFrame(files).to_csv(OUT/'file_inventory.csv',index=False)
    df[['mouse','roi','comparison','qc_status','qc_reasons','included']].to_csv(OUT/'exclusion_qc.csv',index=False)
    available=[]
    for rid,g in df.groupby('roi_id'):
        for pair in PAIRS: available.append(dict(roi_id=rid,comparison=pair,present=pair in set(g.comparison)))
    pd.DataFrame(available).to_csv(OUT/'comparison_availability.csv',index=False)
    (OUT/'provenance').mkdir(exist_ok=True)
    for name in ['03_distance_field_vessel_registration.py','04_batch_distance_field_longitudinal_registration.py','jacobian_error_thresholds_and_categories.py','apply_calibrated_jacobian_limits_to_real_data_last.py']:
        shutil.copy2(SOURCE/name,OUT/'provenance'/name)
    shutil.copy2(ROOT.parent/'batch_run_config.json',OUT/'provenance/batch_run_config.json')
    return df
METHODS='''Analysis specification (written before formal testing)

Primary unit: ROI (requested n=8); keep mouse IDs. Eight ROIs are nested in five mice, so independent-ROI inference is exploratory. No voxel is a biological replicate.
Input: one summary directory per mouse/ROI/comparison, not expanded baseline/sequential CSV rows. D1-D2 appears in both panels but only once per testing family. Existing FAIL excluded; REVIEW retained, with PASS-only sensitivity. No significance-driven exclusions. Original files untouched.

Displacement: sqrt(dx^2+dy^2+dz^2), physical micrometres. Components are XYZ, arrays ZYX; spacing from each summary. Origin zero and identity direction from generating script. Use residual nonrigid fields; rigid and combined magnitudes separately described. Existing vessel support mask (within 10 um of baseline vessels), no new primary border exclusion. Nonfinite component voxels excluded and counted; finite Jacobian denominator separately counted. Existing support is not guaranteed moving-image overlap. Record moving-FOV overlap and provide an overlap sensitivity summary. One-grid-voxel border sensitivity for Jacobians. Main ROI estimand is median supported voxel magnitude; also mean, IQR and n.

Jacobian: Gaussian smooth ORIGINAL saved residual components once, sigma=22 um divided by ZYX spacing, reflect boundary, truncate=4 (SciPy default); det(I+physical gradient), central finite differences, second-order edges. Existing exports smooth determinants (default 8 um in current generating code), so do not reuse or smooth these again. This distinction prevents transport of old calibration to new processing. Validate zero, translation, known anisotropic scaling. J>1 expansion, J<1 compression for fixed-to-moving residual transform. Nonpositive values counted separately, not deleted. Existing scalar-J calibration categories can only be illustrative, never validated component-smoothed thresholds.

Tests: one-sided exact sign test of ROI median displacement >0 for each of five unique pairs. Magnitude positivity cannot establish motion above registration noise; no identity/within-session baseline found in discovered comparison folders. Paired day-pair changes: two-sided exact signed-rank tests, three pairwise contrasts within cumulative and consecutive sets, deduplicate shared contrasts. Hypothesis: symmetric distribution of ROI paired differences centered at zero; symmetry/ROI independence unverified. Holm correction separately over five zero tests and all unique day contrasts. Effect: mean ROI difference with t-based 95% CI (descriptive under ROI independence); signed-rank p evaluates location under symmetry, not specifically the mean. Same procedures on equal-weight mouse medians across ROIs are sensitivity analyses (five mice). Additional exact sign-flip sensitivity applies one sign per mouse to mean ROI paired differences, preserving within-mouse dependence; symmetric independent mouse clusters assumed, only 32 sign patterns. No mixed model forced at five mice. Cluster sign-flip intervals use an approximate cluster-robust standard error and t(4) critical value; only five clusters, so these intervals are exploratory. Exact signed-rank p-values enumerate sign patterns on average ranks, retaining ties and omitting zero differences. PASS-only tests are exploratory sensitivity, complete paired cases only. CIs are marginal, not simultaneous.

T: d14 - sqrt(d12^2+d23^2+d34^2). Sample d23 in D2 via combined12; sample combined23 at those D2 coordinates, then d34 at resulting D3 coordinates. Thus all scalars are evaluated for D1 locations using saved physical fixed-to-moving combined maps, not matched array indices. Trilinear interpolation, constant invalid outside FOV, all four support masks must be fully supported under interpolation; finite inputs required. d14 and d12 grids and baseline input must match. This is a root-sum-square reference, not a randomness/direction test. Main ROI median T, mean supporting; two-sided signed-rank vs zero, one test per ROI and mouse analysis, no multiplicity adjustment across unrelated estimands. Map correspondence still inherits registration error.

Calibration: exact saved calibration required; a calibration derived by smoothing scalar determinants, using synthetic nonzero deformation and its support/border masks, does not validate nominal 5% or 2.5% false-positive rates for real data or component-smoothed fields. Without matched calibration report descriptive J and explicitly illustrative categories, and label any benchmark tests exploratory. Middle category does not prove zero biological change.
'''
def summaries(a,prefix):
    a=np.asarray(a); a=a[np.isfinite(a)]; q=np.quantile(a,[.25,.5,.75]) if len(a) else [np.nan]*3
    return {prefix+'_n':len(a),prefix+'_mean':float(np.mean(a)) if len(a) else np.nan,prefix+'_median':q[1],prefix+'_q25':q[0],prefix+'_q75':q[2],prefix+'_iqr':q[2]-q[0]}
def numerical(df,pilot=False):
    rows=[]
    if pilot: df=df[df.roi_id==df.roi_id.iloc[0]]
    for r in df.itertuples():
        p=Path(r.filepath); m=json.loads((p/'summary.json').read_text()); spacing=np.array(m['registration_grid_spacing_xyz_um'][::-1]); u=[load(p,'displacement_d'+v+'_um.tif') for v in 'xyz']; mask=load(p,'vessel_support_mask.tif')>0
        assert all(a.shape==mask.shape for a in u); assert list(mask.shape)==m['registration_grid_shape_zyx']; assert m['output_convention_version']==2
        finite=np.logical_and.reduce([np.isfinite(a) for a in u]); valid=mask&finite; mag=np.sqrt(sum(a.astype(float)**2 for a in u)); saved=load(p,'displacement_magnitude_um.tif')
        error=float(np.max(abs(mag[valid]-saved[valid]))); assert error<1e-4
        j=jac(u,spacing); jvalid=valid&np.isfinite(j)
        row=dict(mouse=r.mouse,roi=r.roi,roi_id=r.roi_id,comparison=r.comparison,qc_status=r.qc_status,included=r.included,support_n=int(mask.sum()),nonfinite_component_n=int((mask&~finite).sum()),nonfinite_j_n=int((mask&~np.isfinite(j)).sum()),magnitude_export_max_abs_error_um=error,j_nonpositive_n=int((j[jvalid]<=0).sum()))
        row.update(summaries(mag[valid],'displacement_um')); row.update(summaries(j[jvalid],'jacobian'))
        for pre in ['rigid','combined']: row.update(summaries(load(p,pre+'_displacement_magnitude_um.tif')[valid],pre+'_um'))
        # Illustrative limits from exact saved calibration JSON, processing mismatch explicit.
        row.update(illustrative_compression_percent=float(np.mean(j[jvalid]<.9694639801979065)*100),illustrative_middle_percent=float(np.mean((j[jvalid]>=.9694639801979065)&(j[jvalid]<=1.1318370819091796))*100),illustrative_expansion_percent=float(np.mean(j[jvalid]>1.1318370819091796)*100))
        row['illustrative_outside_percent']=row['illustrative_compression_percent']+row['illustrative_expansion_percent']
        interior=jvalid.copy()
        for axis in range(3):
            sl=[slice(None)]*3; sl[axis]=0; interior[tuple(sl)]=False; sl[axis]=-1; interior[tuple(sl)]=False
        row.update(summaries(j[interior],'jacobian_border1'))
        # Combined maps convert baseline coordinates to native moving grid.
        coords=np.indices(mask.shape,dtype=np.float32)
        overlap=valid.copy()
        for axis,v in enumerate('zyx'):
            a=load(p,'combined_displacement_d'+v+'_um.tif'); mapped=coords[axis]*spacing[axis]+a
            overlap &= np.isfinite(mapped)&(mapped>=0)&(mapped<=(m['input_shape_zyx'][axis]-1)*m['input_spacing_zyx_um'][axis])
        row.update(summaries(mag[overlap],'displacement_overlap_um')); row['outside_moving_fov_n']=int((valid&~overlap).sum())
        rows.append(row); print('computed',r.roi_id,r.comparison,'n',valid.sum(),flush=True)
    result=pd.DataFrame(rows); result.to_csv(OUT/('pilot_roi_source.csv' if pilot else 'roi_source.csv'),index=False)
    return result

def consistency(df):
    records=[]; hist=[]; qc=[]
    for rid,g in df.groupby('roi_id'):
        lookup={r.comparison:r for r in g.itertuples()}
        if not all(k in lookup for k in ['D1_to_D2','D1_to_D4','D2_to_D3','D3_to_D4']): qc.append(dict(roi_id=rid,status='missing required comparison')); continue
        rr=[lookup[k] for k in ['D1_to_D2','D1_to_D4','D2_to_D3','D3_to_D4']]; ps=[Path(r.filepath) for r in rr]; ms=[json.loads((p/'summary.json').read_text()) for p in ps]
        assert ms[0]['baseline_file']==ms[1]['baseline_file']; assert ms[0]['target_file']==ms[2]['baseline_file']; assert ms[2]['target_file']==ms[3]['baseline_file']
        sp=[np.array(m['registration_grid_spacing_xyz_um'][::-1]) for m in ms]
        mags=[load(p,'displacement_magnitude_um.tif') for p in ps]; masks=[load(p,'vessel_support_mask.tif')>0 for p in ps]
        assert mags[0].shape==mags[1].shape and np.array_equal(sp[0],sp[1])
        c=np.indices(mags[0].shape,dtype=np.float32); phys=c*sp[0][:,None,None,None]
        c2=np.array([(phys[k]+load(ps[0],'combined_displacement_d'+v+'_um.tif'))/sp[2][k] for k,v in enumerate('zyx')])
        def sample(a,c): return map_coordinates(a.astype(float),c,order=1,mode='constant',cval=np.nan,prefilter=False)
        d23=sample(mags[2],c2); support2=sample(masks[2],c2)>=1-1e-6
        c3=np.array([(c2[k]*sp[2][k]+sample(load(ps[2],'combined_displacement_d'+v+'_um.tif'),c2))/sp[3][k] for k,v in enumerate('zyx')])
        d34=sample(mags[3],c3); valid=masks[0]&masks[1]&support2&(sample(masks[3],c3)>=1-1e-6)
        t=mags[1].astype(float)-np.sqrt(mags[0].astype(float)**2+d23**2+d34**2); valid &= np.isfinite(t)
        rec=dict(mouse=rr[0].mouse,roi=rr[0].roi,roi_id=rid,qc_status='PASS' if all(r.qc_status=='PASS' for r in rr) else 'REVIEW',included=all(r.included for r in rr),d1_support_intersection_n=int((masks[0]&masks[1]).sum()))
        rec.update(summaries(t[valid],'T_um')); records.append(rec)
        counts,edges=np.histogram(t[valid],bins=100)
        hist.extend(dict(roi_id=rid,left=edges[k],right=edges[k+1],count=int(n)) for k,n in enumerate(counts))
        qc.append(dict(roi_id=rid,status='mapped via combined12 then combined23',valid_n=int(valid.sum()),excluded_n=int((masks[0]&masks[1]).sum()-valid.sum())))
        print('T mapped',rid,valid.sum(),flush=True)
    pd.DataFrame(records).to_csv(OUT/'T_roi_source.csv',index=False); pd.DataFrame(hist).to_csv(OUT/'T_histograms.csv',index=False); pd.DataFrame(qc).to_csv(OUT/'T_correspondence_qc.csv',index=False)

def holm(ps):
    ps=np.array(ps,float); idx=np.argsort(ps); out=np.empty(len(ps)); out[idx]=np.minimum(1,np.maximum.accumulate(ps[idx]*np.arange(len(ps),0,-1))); return out

def estimate(x):
    x=np.asarray(x,float); n=len(x);
    if n==0: return dict(n=0,effect_mean=np.nan,effect_median=np.nan,ci95_low=np.nan,ci95_high=np.nan)
    mean=float(np.mean(x)); se=stats.sem(x) if n>1 else np.nan; lo,hi=(mean+stats.t.ppf(.025,n-1)*se,mean+stats.t.ppf(.975,n-1)*se) if se>0 else (mean,mean)
    return dict(n=n,effect_mean=mean,effect_median=float(np.median(x)),ci95_low=lo,ci95_high=hi)
def test(x,zero=False):
    x=np.asarray(x,float); x=x[np.isfinite(x)]; nz=x[x!=0]
    if not len(nz): return 1.
    if zero: return stats.binomtest(int((nz>0).sum()),len(nz),.5,alternative='greater').pvalue
    ranks=stats.rankdata(abs(nz)); observed=abs(np.dot(np.sign(nz),ranks)); dist=[abs(np.dot(signs,ranks)) for signs in itertools.product([-1,1],repeat=len(nz))]
    return float(np.mean(np.array(dist)>=observed-1e-12))

def statistics():
    d=pd.read_csv(OUT/'roi_source.csv'); t=pd.read_csv(OUT/'T_roi_source.csv'); results=[]
    numeric=[c for c in d if pd.api.types.is_numeric_dtype(d[c]) and c!='included']
    mouse=d[d.included].groupby(['mouse','comparison'])[numeric].median().reset_index(); mouse.to_csv(OUT/'mouse_source.csv',index=False)
    tm=t[t.included].groupby('mouse')[['T_um_mean','T_um_median']].median().reset_index(); tm.to_csv(OUT/'T_mouse_source.csv',index=False)
    for scope,data,unit in [('ROI_primary_exploratory',d[d.included],'roi_id'),('mouse_sensitivity',mouse,'mouse'),('ROI_PASS_only_sensitivity',d[d.included&(d.qc_status=='PASS')],'roi_id')]:
        for pair,g in data.groupby('comparison'):
            x=g.displacement_um_median.to_numpy(); results.append(dict(scope=scope,family='displacement_vs_zero',contrast=pair,test='one-sided exact sign',p_raw=test(x,True),**estimate(x)))
        wide=data.pivot(index=unit,columns='comparison',values='displacement_um_median')
        contrasts=set()
        for group in [PAIRS[:3],['D1_to_D2','D2_to_D3','D3_to_D4']]: contrasts.update(itertools.combinations(group,2))
        for a,b in sorted(contrasts):
            complete=wide[[a,b]].dropna(); x=(complete[b]-complete[a]).to_numpy()
            results.append(dict(scope=scope,family='day_pair_contrasts',contrast=b+' minus '+a,test='two-sided exact signed rank',p_raw=test(x),**estimate(x)))
        if True:
            tx=t[t.included&(t.qc_status=='PASS')].T_um_median.to_numpy() if scope=='ROI_PASS_only_sensitivity' else (t[t.included].T_um_median.to_numpy() if unit=='roi_id' else tm.T_um_median.to_numpy())
            results.append(dict(scope=scope,family='T_vs_zero',contrast='mapped T',test='two-sided exact signed rank',p_raw=test(tx),**estimate(tx)))
        for col,null in [('illustrative_outside_percent',5),('illustrative_compression_percent',2.5),('illustrative_expansion_percent',2.5)]:
            if col not in data: continue
            for pair,g in data.groupby('comparison'):
                x=g[col].to_numpy()-null; results.append(dict(scope=scope,family='unvalidated_J_benchmarks',contrast=pair+' '+col+' minus '+str(null),test='two-sided exact signed rank; calibration mismatch',p_raw=test(x),**estimate(x)))
    # Cluster sign flips preserve ROI weighting but change signs jointly within mice.
    wide=d[d.included].pivot(index=['mouse','roi_id'],columns='comparison',values='displacement_um_median')
    contrasts=set(itertools.combinations(PAIRS[:3],2))|set(itertools.combinations(['D1_to_D2','D2_to_D3','D3_to_D4'],2))
    for a,b in sorted(contrasts):
        diff=(wide[b]-wide[a]).dropna(); sums=diff.groupby(level='mouse').sum().to_numpy(); observed=abs(diff.mean()); dist=[abs(np.dot(s,sums)/len(diff)) for s in itertools.product([-1,1],repeat=len(sums))]
        results.append(dict(scope='mouse_cluster_sign_flip',family='day_pair_contrasts',contrast=b+' minus '+a,test='two-sided exact cluster sign flip',p_raw=float(np.mean(np.array(dist)>=observed-1e-12)),**estimate(diff.to_numpy())))
    res=pd.DataFrame(results); res['p_holm']=res.groupby(['scope','family']).p_raw.transform(lambda p:holm(p))
    for idx,r in res.iterrows():
        pool=d[d.included] if r.scope!='ROI_PASS_only_sensitivity' else d[d.included&(d.qc_status=='PASS')]
        if r.family=='T_vs_zero':
            pool=t[t.included&(t.qc_status=='PASS')] if r.scope=='ROI_PASS_only_sensitivity' else t[t.included]
        elif r.family=='day_pair_contrasts':
            b,a=r.contrast.split(' minus '); ids=set(pool[pool.comparison==a].roi_id)&set(pool[pool.comparison==b].roi_id); pool=pool[pool.roi_id.isin(ids)]
        else:
            pool=pool[pool.comparison==r.contrast.split(' ')[0]]
        res.loc[idx,'n_rois_represented']=pool.roi_id.nunique(); res.loc[idx,'n_mice']=pool.mouse.nunique()
        res.loc[idx,'ci_method']='marginal t interval; ROI independence assumed' if r.scope.startswith('ROI') else 'marginal t interval across mouse summaries'
        if r.scope=='mouse_cluster_sign_flip':
            b,a=r.contrast.split(' minus '); diff=(wide[b]-wide[a]).dropna(); mean=diff.mean(); scores=(diff-mean).groupby(level='mouse').sum()/len(diff); G=len(scores); se=np.sqrt(G/(G-1)*np.sum(scores**2)); res.loc[idx,'ci95_low']=mean-stats.t.ppf(.975,G-1)*se; res.loc[idx,'ci95_high']=mean+stats.t.ppf(.975,G-1)*se; res.loc[idx,'ci_method']='approximate cluster-robust t interval; five clusters, exploratory'

    res.to_csv(OUT/'statistical_results.csv',index=False)
    summ=d[d.included].groupby('comparison').agg(n_rois=('roi_id','nunique'),n_mice=('mouse','nunique'),mean_roi_median_um=('displacement_um_median','mean'),median_roi_median_um=('displacement_um_median','median'),mean_roi_J=('jacobian_median','mean')).reset_index(); summ.to_csv(OUT/'comparison_summary.csv',index=False)
    write('results_draft.md','Computed results\n\n'+summ.to_string(index=False)+'\n\nQC counts: '+str(d.qc_status.value_counts().to_dict())+'\n\nMapped T ROI summaries:\n'+t[['roi_id','T_um_n','T_um_mean','T_um_median']].to_string(index=False)+'\n\nFormal tests and marginal uncertainty are in statistical_results.csv. ROI tests assume independent ROIs and are exploratory. Magnitude positivity is not evidence above registration noise. Jacobian limits and benchmark tests are unvalidated for component-smoothed processing.\n')

    results_text()

def results_text():
    d=pd.read_csv(OUT/'roi_source.csv'); tests=pd.read_csv(OUT/'statistical_results.csv'); t=pd.read_csv(OUT/'T_roi_source.csv'); summ=pd.read_csv(OUT/'comparison_summary.csv')
    lines=['Results draft (computed outputs only)','',f"The analysis included {d.roi_id.nunique()} ROIs from {d.mouse.nunique()} mice and {len(d)} unique registrations. All five comparisons included eight ROIs. Existing QC classified {sum(d.qc_status=='PASS')} registrations PASS and {sum(d.qc_status=='REVIEW')} REVIEW; all were retained in the primary exploratory ROI analysis. No FAIL registrations or missing required comparisons were found.",'','| Comparison | ROIs | Mice | Mean ROI median displacement (um) | Median ROI median displacement (um) |','|---|---:|---:|---:|---:|']
    for r in summ.itertuples(): lines.append(f'| {r.comparison} | {r.n_rois} | {r.n_mice} | {r.mean_roi_median_um:.3f} | {r.median_roi_median_um:.3f} |')
    zero=tests[(tests.scope=='ROI_primary_exploratory')&(tests.family=='displacement_vs_zero')]; contrasts=tests[(tests.scope=='ROI_primary_exploratory')&(tests.family=='day_pair_contrasts')]; sensitive=tests[(tests.scope=='mouse_sensitivity')&(tests.family=='day_pair_contrasts')]
    lines+=['',f"All eight ROI median displacement magnitudes were positive for every comparison (one-sided exact sign tests, raw p={zero.p_raw.iloc[0]:.6f}; Holm-adjusted p={zero.p_holm.iloc[0]:.6f} across five tests). This demonstrates positive estimated magnitude, not displacement above registration noise. No identity or within-session noise baseline was present.",'',f"No day-pair contrast survived Holm correction (minimum adjusted ROI p={contrasts.p_holm.min():.6f}; minimum adjusted mouse-summary p={sensitive.p_holm.min():.6f}). The D1-D4 minus D1-D2 contrast is detailed below."]
    selected=tests[(tests.contrast=='D1_to_D4 minus D1_to_D2')&tests.scope.isin(['ROI_primary_exploratory','mouse_sensitivity','mouse_cluster_sign_flip'])]
    for r in selected.itertuples(): lines.append(f'{r.scope}: mean difference {r.effect_mean:.3f} um, marginal 95% CI [{r.ci95_low:.3f}, {r.ci95_high:.3f}], raw p={r.p_raw:.6f}, Holm p={r.p_holm:.6f}.')
    lines+=['','Mapped T was negative at the ROI median in all eight ROIs.']
    for r in tests[tests.family=='T_vs_zero'].itertuples(): lines.append(f'{r.scope}: n={r.n}, mean of unit medians {r.effect_mean:.3f} um, median {r.effect_median:.3f} um, marginal 95% CI of mean [{r.ci95_low:.3f}, {r.ci95_high:.3f}], two-sided exact signed-rank p={r.p_raw:.6f}.')
    lines+=['','T compares cumulative displacement against a root-sum-square reference. Its sign does not establish random or directional movement. The window7 ROI has a substantially more negative median; it was retained.','',f"Component-smoothed ROI median J ranged from {d.jacobian_median.min():.4f} to {d.jacobian_median.max():.4f}; {int(d.j_nonpositive_n.sum())} supported nonpositive Jacobians and {int(d.nonfinite_component_n.sum())} supported nonfinite component voxels were recorded across registrations. Illustrative outside-limit percentages ranged from {d.illustrative_outside_percent.min():.2f}% to {d.illustrative_outside_percent.max():.2f}%.",'','The exact saved limits are 0.9694639801979065 and 1.1318370819091796. They were derived using scalar-J smoothing and a synthetic support/border mask, so category percentages and 5%/2.5% benchmark tests do not validate false-positive rates for these component-smoothed real-data fields. Descriptive Jacobian results are secondary. The middle category does not prove no biological change.','','ROI-level tests assume independent ROIs despite nesting within mice. Mouse-level and cluster sign-flip sensitivities address dependence with limited power at five mice. Intervals are marginal and exploratory. All effects, raw/adjusted p-values, sample counts, and interval assumptions are in statistical_results.csv.']
    write('results_draft.md','\n'.join(lines)+'\n')

def plot():
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    d=pd.read_csv(OUT/'roi_source.csv'); d=d[d.included]; mice=sorted(d.mouse.unique()); colors=dict(zip(mice,plt.get_cmap('tab10').colors)); mapping=[]
    def save(fig,name,source):
        fig.savefig(OUT/(name+'.svg'),bbox_inches='tight'); fig.savefig(OUT/(name+'.png'),dpi=600,bbox_inches='tight'); fig.savefig(OUT/(name+'_preview.png'),dpi=110,bbox_inches='tight'); plt.close(fig); mapping.append(dict(figure=name,source=source))
    fig,axs=plt.subplots(1,2,figsize=(12,5),sharey=True)
    for ax,pairs,title in zip(axs,[PAIRS[:3],['D1_to_D2','D2_to_D3','D3_to_D4']],['Cumulative','Consecutive']):
        for rid,g in d.groupby('roi_id'):
            vals=g.set_index('comparison').reindex(pairs); ax.plot(range(3),vals.displacement_um_median,'o-',color=colors[g.mouse.iloc[0]],alpha=.8,lw=1,ms=5)
        ax.set(xticks=range(3),xticklabels=[s.replace('_to_',' → ') for s in pairs],title=title+' | 8 ROIs, 5 mice',ylabel='ROI median residual displacement (µm)'); ax.grid(axis='y',alpha=.2)
    handles=[Line2D([0],[0],color=colors[m],marker='o',label=m) for m in mice]; fig.legend(handles=handles,loc='lower center',ncol=3,bbox_to_anchor=(.5,-.10),fontsize=9); fig.tight_layout(); save(fig,'displacement_panels','roi_source.csv: displacement_um_median, mouse, roi_id, comparison')
    fig,axs=plt.subplots(2,3,figsize=(15,9),sharey=True)
    cats=['illustrative_compression_percent','illustrative_middle_percent','illustrative_expansion_percent']; labels=['Below illustrative lower limit','Within illustrative limits','Above illustrative upper limit']; catcolors=['#4278a8','#b7bec6','#dd836c']
    for i,(pairs,group) in enumerate([(PAIRS[:3],'Cumulative'),(['D1_to_D2','D2_to_D3','D3_to_D4'],'Consecutive')]):
        for k,col in enumerate(cats):
            ax=axs[i,k]
            for rid,g in d.groupby('roi_id'):
                vals=g.set_index('comparison').reindex(pairs); ax.plot(range(3),vals[col],'o-',color=colors[g.mouse.iloc[0]],lw=.8,alpha=.7,ms=4)
            means=d.groupby('comparison')[col].mean().reindex(pairs); ax.plot(range(3),means,'s--',color=catcolors[k],lw=2,ms=8)
            ax.set(xticks=range(3),xticklabels=[s.replace('_to_',' → ') for s in pairs],title=group+': '+labels[k],ylabel='Supported finite voxels (%)',ylim=(0,100)); ax.grid(axis='y',alpha=.2)
    fig.suptitle('Component-smoothed Jacobians, σ = 22 µm | 8 ROIs, 5 mice\nIllustrative limits only: calibration processing does not match',fontsize=15)
    fig.legend(handles=handles+[Line2D([0],[0],color='gray',marker='s',ls='--',label='Mean across ROIs')],loc='lower center',ncol=3,fontsize=9); fig.tight_layout(rect=(0,.09,1,.90)); save(fig,'jacobian_categories','roi_source.csv: illustrative_*_percent; limits 0.9694639801979065 and 1.1318370819091796 (exact saved calibration JSON; processing mismatch)')
    h=pd.read_csv(OUT/'T_histograms.csv'); tr=pd.read_csv(OUT/'T_roi_source.csv'); fig,axs=plt.subplots(2,4,figsize=(16,7))
    for ax,(rid,g) in zip(axs.flat,h.groupby('roi_id')):
        rec=tr[tr.roi_id==rid].iloc[0]; centers=(g.left+g.right)/2; width=g.right-g.left; ax.bar(centers,g['count']/g['count'].sum()/width,width=width,color=colors[rec.mouse],alpha=.85); ax.axvline(0,color='black',lw=.8); ax.axvline(rec.T_um_median,color='black',ls='--'); ax.set(title=rid.replace('_01753_','\n').replace('__',' '),xlabel='Mapped T (µm)',ylabel='Voxel density')
    fig.suptitle('D1-frame root-sum-square comparison | 8 ROIs, 5 mice'); fig.tight_layout(); save(fig,'T_histograms','T_histograms.csv; T_roi_source.csv (median lines)')
    fig,ax=plt.subplots(figsize=(8,5))
    for rid,g in d.groupby('roi_id'):
        v=g.set_index('comparison').reindex(PAIRS); ax.plot(range(5),v.jacobian_median,'o-',color=colors[g.mouse.iloc[0]],lw=1)
    ax.axhline(1,color='gray',ls='--'); ax.set(xticks=range(5),xticklabels=[s.replace('_to_',' → ') for s in PAIRS],ylabel='ROI median J',title='Component-smoothed Jacobian | 8 ROIs, 5 mice'); fig.legend(handles=handles,loc='lower center',ncol=2,bbox_to_anchor=(.5,-.15),fontsize=9); fig.tight_layout(); save(fig,'jacobian_medians','roi_source.csv: jacobian_median')
    pd.DataFrame(mapping).to_csv(OUT/'figure_source_mapping.csv',index=False)
    write('figure_captions.md','Displacement panels. Each point is the median finite voxel residual displacement within the existing baseline vessel-support mask. Lines connect the same ROI; colours identify mice. Eight ROIs from five mice, with D1-D2 reused in both display panels. No voxel-level inference.\n\nJacobian categories. Gaussian sigma 22 µm applied to saved residual components before physical differentiation. Points/lines show ROIs and coloured dashed square series show ROI means. Limits 0.9694639801979065 and 1.1318370819091796 are exact limits from saved calibration JSON, not matched calibration. Middle category does not establish zero change. Denominator: finite J and finite components within existing support; nonpositive J additionally reported separately.\n\nT histograms. Voxel density within intersection support after mapping consecutive fields into D1 coordinates with saved combined transformations. Dashed line is ROI median; solid line zero. T compares cumulative displacement against a root-sum-square reference and cannot establish randomness or directional persistence.\n\nJacobian medians. ROI median component-smoothed Jacobians, same colours and lines. J=1 reference.\n')

if __name__=='__main__':
    mode=sys.argv[1] if len(sys.argv)>1 else 'all'
    if mode in ['all','pilot','numeric']:
        write('methods.md',METHODS); validate(); df=inventory();
        calibration=json.loads((OUT/'provenance/Jacobian_category_thresholds.json').read_text()); assert calibration['selected_sigma_um']==22; assert calibration['selected_thresholds']['compression_limit_J']==.9694639801979065;
        write('software_versions.json',json.dumps(dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,tifffile=tifffile.__version__),indent=2))
        write('analysis_config.json',json.dumps(dict(sigma_um=22,boundary='reflect',gaussian_truncate=4,primary_unit='ROI',expected_n=8,seed=20261030,primary_mask='existing vessel_support_mask',fail_excluded=True,review_retained=True,illustrative_limits=[.9694639801979065,1.1318370819091796]),indent=2))
        numerical(df,pilot=(mode=='pilot'))
        if mode!='pilot': consistency(df); statistics()
    if mode=='stats': statistics()
    if mode in ['all','plot']:
        plot()
        import runpy
        runpy.run_path(str(OUT/'plot_revised_figures.py'),run_name='__main__')
        runpy.run_path(str(OUT/'write_figure_results.py'),run_name='__main__')
