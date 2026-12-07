from pathlib import Path
import json,importlib.util,hashlib
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent
old=pd.read_csv(P.parent/'revision_v3/roi_source.csv'); new=pd.read_csv(P/'roi_source.csv')
a=old.sort_values(['roi_id','comparison']).reset_index(drop=True); b=new.sort_values(['roi_id','comparison']).reset_index(drop=True)
assert len(b)==40 and b.roi_id.nunique()==8 and b.mouse.nunique()==5
cols=[c for c in a.select_dtypes(include='number').columns if not c.startswith('illustrative_')]
unchanged={c:bool(np.allclose(a[c],b[c],equal_nan=True,rtol=0,atol=0)) for c in cols}; assert all(unchanged.values()),unchanged
cats=['illustrative_compression_percent','illustrative_middle_percent','illustrative_expansion_percent']
assert np.allclose(b[cats].sum(axis=1),100,rtol=0,atol=1e-10)
check=pd.read_csv(P/'recalculation_verification.csv'); assert len(check)==40 and check.previous_mean_difference.max()<1e-10
cal=json.loads((P/'matched_component_calibration.json').read_text()); limits=cal['thresholds']['supported']
bench=pd.read_csv(P/'figure5_benchmark_statistics.csv'); interval=pd.read_csv(P/'styled_interval_statistics.csv')
spec=importlib.util.spec_from_file_location('wf',P.parent/'workflow.py'); w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
comparisons=[]; mouse_tests=[]
series=[('Cumulative',['D1_to_D2','D1_to_D3','D1_to_D4']),('Consecutive',['D1_to_D2','D2_to_D3','D3_to_D4'])]
for label,pairs in series:
 for category,col,null in [('Compression',cats[0],2.5),('Expansion',cats[2],2.5),('No detectable change',cats[1],95)]:
  records=[]
  for pair in pairs:
   x=b[b.comparison==pair][col]; prev=a[a.comparison==pair][col]; q=x.quantile([.25,.5,.75]); pv=w.test(x.to_numpy()-null)
   records.append(dict(series=label,category=category,comparison=pair,benchmark_percent=null,old_median=prev.median(),new_median=q.loc[.5],new_q25=q.loc[.25],new_q75=q.loc[.75],p_raw=pv))
  for rec,adj in zip(records,w.holm([r['p_raw'] for r in records])):rec['p_holm']=adj;comparisons.append(rec)
  mouse=b[b.comparison.isin(pairs)].groupby(['mouse','comparison'])[col].median().unstack()[pairs]
  pvals=[w.test(mouse[pair].to_numpy()-null) for pair in pairs]
  for pair,pval,adj in zip(pairs,pvals,w.holm(pvals)):mouse_tests.append(dict(series=label,category=category,comparison=pair,n_mice=len(mouse),p_raw=pval,p_holm=adj))
c=pd.DataFrame(comparisons);c.to_csv(P/'old_vs_matched_category_summary.csv',index=False);pd.DataFrame(mouse_tests).to_csv(P/'matched_mouse_category_tests.csv',index=False)
lo=limits['compression_limit'];hi=limits['expansion_limit']
lines=['# Matched sigma22 Jacobian correction','',f'Fresh calibration: full supported region of synthetic subject2; {limits["n"]:,} paired voxels. Estimated minus GT error quantiles, after matched component smoothing: {limits["error_q025"]:.9f}, {limits["error_q975"]:.9f}. Category limits: J < {lo:.9f}, J > {hi:.9f}.','', 'The old archived scalar-J report explicitly states: "Smoothing operation: matched Gaussian smoothing of the supplied Jacobian maps". Its old thresholds therefore do not correspond to the longitudinal component-smoothing procedure. The supplied physical-sweep functions match those used for this corrected calculation. Sigma22 is held fixed; this calculation is not a new scale-selection sweep.','', '## Updated category results','']
for label,pairs in series:
 lines.append(label+':')
 for category in ['Compression','Expansion','No detectable change']:
  g=c[(c.series==label)&(c.category==category)]
  lines.append(category+': '+ '; '.join(f'{r.comparison.replace("_to_"," to ")}: {r.new_median:.1f}% [IQR {r.new_q25:.1f}-{r.new_q75:.1f}], adjusted p={r.p_holm:.5f} vs {r.benchmark_percent:g}%' for r in g.itertuples())+'.')
 lines.append('')
lines+=['## Interpretation and manuscript changes','', 'The underlying Dice, residual displacement, T and mean-J results are unchanged. Category percentages and associated tests must use this revision. Nominal 2.5%/95%/2.5% benchmark tests remain exploratory: matched synthetic recovery-error quantiles are not independently acquired repeat-imaging noise limits, and are not confidence intervals for biological volume change. The no-detectable-change category does not prove zero change.','', 'Use the current matched limits and updated percentages in Methods, Results, Figure 5 and the relevant tables. Remove the old smoothing-mismatch caveat for these revised calculations, but retain ROI nesting and synthetic-calibration qualifications. Figure 3 old scalar-smoothing curves remain an earlier analysis; they must be explicitly labelled as such or replaced with a separate matched-component scale sweep before describing them as the validation of the final processing. No scalar-sweep numbers have been relabelled as component-sweep results.','', 'All changes are saved separately; revision_v3 and original registrations are untouched.']
(P/'CALIBRATION_CORRECTION_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
(P/'README.md').write_text('Matched sigma22 calibration revision. Start with CALIBRATION_CORRECTION_REPORT.md. Reproduce with Python run_matched_revision.py using the same recorded Python 3.10 environment and original inputs. Root and GT paths in calibrate_matched_sigma22.py are project-specific. The runner recalculates fields and category tables, tests and figures; no registration is rerun. figure5_main_preview.png is the review image; figure5_main.svg/png are export files. Prior v3 categories and scalar calibration are historical. The calibration remains based on synthetic subject2; additional datasets are not implicitly pooled.\n',encoding='utf-8')
(P/'statistical_methods_updated.md').write_text(f'Jacobian determinants were calculated after Gaussian smoothing of displacement components at sigma = 22 micrometres. Calibration used the same smoothing and determinant calculation for the full estimated and ground-truth displacement fields. The 2.5th and 97.5th percentiles of estimated-minus-ground-truth Jacobian errors across the supported interior region of synthetic subject2 were added to unity to define limits of {lo:.9f} and {hi:.9f}. Values below the lower limit were classified as compression, values above the upper limit as expansion, and intermediate values as no detectable change. These synthetic recovery-error limits and nominal category benchmark comparisons were exploratory and do not establish real-data repeat-acquisition false-positive rates. ROI nesting, tests and Holm families were unchanged. Sigma22 was held fixed rather than re-optimised in this correction.\n',encoding='utf-8')
(P/'figure5_main_caption.md').write_text(f'Figure 5. Longitudinal vascular registration and geometric changes; eight ROIs from five mice. Panel arrangement is unchanged from revision_v3: a-c overlap and residual displacement; d-g selected-ROI histograms and group mean Jacobians; h-m compression, expansion and total outside-limit percentages (with no-detectable-change medians annotated); n-o displacement-pattern T. Jacobians use sigma22 displacement-component smoothing. Updated category limits are {lo:.9f} and {hi:.9f}, derived from matched synthetic recovery errors. Group category curves show median and IQR; nominal benchmark comparisons are exploratory, with Holm adjustment over three intervals per category and series. Full numerical results and before/after comparisons accompany this figure.\n',encoding='utf-8')
verification=dict(n_registrations=len(b),n_rois=int(b.roi_id.nunique()),n_mice=int(b.mouse.nunique()),unchanged_noncategory_numeric_columns=unchanged,category_sums_100=True,max_mean_J_difference=float(check.previous_mean_difference.max()),fresh_calibration_matches_v2=np.allclose(pd.read_csv(P/'matched_GT_sigma22_metrics.csv').select_dtypes('number'),pd.read_csv(P.parent/'revision_v2/matched_GT_sigma22_metrics.csv').select_dtypes('number'),rtol=0,atol=0))
assert verification['fresh_calibration_matches_v2']
(P/'verification_matched.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
print(c.to_string(index=False)); print('Interval tests:'); print(interval.to_string(index=False));print('Verification passed.')
