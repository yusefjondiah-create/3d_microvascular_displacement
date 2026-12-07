from pathlib import Path
import subprocess,sys,json
P=Path(__file__).resolve().parent
steps=['calibrate_matched_sigma22.py']
for step in steps: subprocess.run([sys.executable,'-X','utf8',str(P/step)],check=True)
cal=json.loads((P/'matched_component_calibration.json').read_text())['thresholds']['supported']
s=json.loads((P/'analysis_settings.json').read_text())
s['limits']={'compression_limit_J':cal['compression_limit'],'expansion_limit_J':cal['expansion_limit'],'error_q2_5':cal['error_q025'],'error_q97_5':cal['error_q975']}
(P/'analysis_settings.json').write_text(json.dumps(s,indent=2))
for step in ['recalculate_matched_categories.py','prepare_figure_tables.py','analyse_additional_outcomes.py','plot_figure5_main.py','summarize_matched_revision.py']:
 subprocess.run([sys.executable,'-X','utf8',str(P/step)],check=True)
