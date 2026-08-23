import sys
sys.path.insert(0, '.')
import fe_validation as fv
from ansys.mapdl.core import launch_mapdl

Phi, node_ids, freqs, fixed_nodes, tip_nodes = fv.load_cached_data()
mapdl = launch_mapdl(nproc=6, override=True, additional_switches='-smp', start_timeout=180)
print("MAPDL launched:", mapdl.version)
try:
    r = fv.run_one_case(mapdl, Phi, node_ids, freqs, fixed_nodes, tip_nodes, 35, 0.0010000553188674445)
    print("RAW-CALIB-AMP RESULT:", r['delta_f_over_f_pct'], "ROM predicts 1.1625%, MAC=", r['mac_value'])
finally:
    mapdl.exit()
