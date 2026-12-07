from pathlib import Path
import sys,importlib.util,json
import numpy as np,tifffile,pandas as pd
P=Path(__file__).resolve().parent
source=P/'provenance/00_jacobian_physical_smoothing_sweep.py'; spec=importlib.util.spec_from_file_location('gt_sweep',source); g=importlib.util.module_from_spec(spec); sys.modules[spec.name]=g; spec.loader.exec_module(g)
root=Path(r'\\smb-d01-1b.nas-d01-1b.amc.nl\AHSData_L$\divh\BMEPH\Ed\YUSEF\Research_Work\04_Method_Window\final_run_grtr\subject2'); gtroot=Path(r'R:\Phelo Nasralla\isometric_tiffs\MagnGlassLargeSymmetric\Ground_Truth')
summary=json.loads((root/'summary.json').read_text()); est,source_label=g.load_estimated_full_field(root,summary); v,vm=g.load_gt_vector(gtroot/'displacement_ground_truth.nii.gz','auto'); mag,mm=g.load_gt_scalar(gtroot/'displacement_magnitude_ground_truth.nii.gz'); scalar,sm=g.load_gt_scalar(gtroot/'jacobian_determinant_ground_truth.nii.gz'); gt,spacing=g.sample_ground_truth(v,mag,scalar,summary,est['dx'].shape,g.CONVENTIONS['ed'])
mask=tifffile.imread(root/'vessel_support_mask.tif')>0; mask &= g.interior_mask(mask.shape)
for name in ['dx','dy','dz','magnitude']: mask &= np.isfinite(gt[name])
a=g.jacobian_from_field(g.smooth_field(gt,22,spacing),spacing); b=g.jacobian_from_field(g.smooth_field(est,22,spacing),spacing)
rows=[]; cal={}
for name,m in [('supported',mask),('moving',mask&(gt['magnitude']>=.25)),('stationary',mask&(gt['magnitude']<.25))]:
 metrics=g.scalar_metrics(22,name,a,b,m); valid=m&np.isfinite(a)&np.isfinite(b); err=b[valid].astype(float)-a[valid].astype(float); lo,hi=np.quantile(err,[.025,.975]); metrics.update(error_q025=lo,error_q975=hi,compression_limit=1+lo,expansion_limit=1+hi); rows.append(metrics); cal[name]=dict(error_q025=lo,error_q975=hi,compression_limit=1+lo,expansion_limit=1+hi,n=int(valid.sum()))
pd.DataFrame(rows).to_csv(P/'matched_GT_sigma22_metrics.csv',index=False)
config=dict(sigma_um=22,smoothing='displacement components before determinant',boundary='nearest',dtype='float32 smoothing, float64 derivatives, float32 determinant',field_source=source_label,GT_convention='ed',border_voxels=1,primary_calibration_region='supported',moving_threshold_um=.25,thresholds=cal,registration_root=str(root),GT_root=str(gtroot),interpretation='Matched synthetic recovery-error limits; not an empirical repeat-acquisition null/FPR calibration. Sigma22 held fixed from user selection; no new scale optimization.')
(P/'matched_component_calibration.json').write_text(json.dumps(config,indent=2)); print(pd.DataFrame(rows).to_string(index=False),flush=True)
