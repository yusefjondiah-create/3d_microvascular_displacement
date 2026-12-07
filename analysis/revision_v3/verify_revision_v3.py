from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent
D=pd.read_csv(P/'roi_source.csv'); R=pd.read_csv(P/'recalculation_verification.csv'); config=json.loads((P/'analysis_settings.json').read_text()); B=pd.read_csv(P/'figure5_benchmark_statistics.csv')
assert len(R)==len(D)==40 and D.roi_id.nunique()==8 and D.mouse.nunique()==5
assert R.previous_mean_difference.max()<1e-10
assert config['sigma_um']==22 and config['smooth_components']
assert config['limits']['compression_limit_J']==.9694639801979065 and config['limits']['expansion_limit_J']==1.1318370819091796
assert np.allclose(D[['illustrative_compression_percent','illustrative_middle_percent','illustrative_expansion_percent']].sum(axis=1),100)
assert B.p_holm.between(0,1).all()
for ext in ['png','svg']: assert (P/('figure5_main.'+ext)).stat().st_size>1000
report=dict(n_registrations=40,n_rois=8,n_mice=5,max_recomputed_mean_difference=float(R.previous_mean_difference.max()),sigma_um=22,smoothing='displacement components before Jacobian',limits=config['limits'],T_display='mean +/- SD only',median_T_retained_in_tables=True,panel_order='a-c top; d-g former P-S Jacobian panels; h-m categories; n-o T; volumes saved separately as supplement',calibration_processing_matches=False)
(P/'verification.json').write_text(json.dumps(report,indent=2)); (P/'provenance_hashes.json').write_text(json.dumps([dict(path=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in list(P.glob('*.py'))+list((P/'provenance').glob('*')) if f.is_file()],indent=2)); print(json.dumps(report,indent=2))
