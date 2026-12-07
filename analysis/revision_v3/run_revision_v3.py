from pathlib import Path
import subprocess,sys
P=Path(__file__).resolve().parent
mode=sys.argv[1] if len(sys.argv)>1 else 'plot'
steps=['recalculate_jacobians_old_limits.py'] if mode=='all' else []
steps+=['prepare_figure_tables.py','analyse_additional_outcomes.py','plot_figure5_main.py','plot_supplement_volume.py','write_main_figure_results.py','verify_revision_v3.py']
for step in steps: subprocess.run([sys.executable,'-X','utf8',str(P/step)],check=True)
