import sys, os
sys.path.insert(0, '.')
import fe_validation as fv
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh
from ansys.mapdl.core import launch_mapdl

Phi, node_ids, freqs, fixed_nodes, tip_nodes = fv.load_cached_data()
mode_idx = 35
u_over_t = 0.0016758838182928542
scaled_shape, scale, max_tip_mag, global_max_mag = fv.scale_mode_shape(Phi, node_ids, tip_nodes, mode_idx, u_over_t, fv.BLADE_THICKNESS_M)
f_lin = float(freqs[mode_idx])

mapdl = launch_mapdl(nproc=6, override=True, additional_switches='-smp', start_timeout=180)
print("MAPDL launched:", mapdl.version)
try:
    for cand in ["ds.dat", "file.dat", "file.inp"]:
        p = os.path.join(fv.MECH_DIR, cand)
        if os.path.exists(p):
            mapdl.input(p); break
    mapdl.prep7(); mapdl.allsel()

    static_inp = r"C:\Users\Ronin\AppData\Local\Temp\_directK_static.inp"
    fv.build_static_input(node_ids, fixed_nodes, scaled_shape, static_inp)
    mapdl.input(static_inp)
    print("static solve done")

    # Directly assemble & extract the CURRENT tangent stiffness at the
    # deformed, prescribed-displacement state -- bypassing PERTURB entirely.
    mapdl.post1()
    # Need to be in /SOLU to get a fresh stiffness assembly consistent with last state
    mapdl.slashsolu()
    mapdl.antype('STATIC', 'REST')  # restart continuation (stay at last substep)
    mm = mapdl.math
    try:
        Kt = mm.stiff(fname='file.full')
        Kt = sparse.csr_matrix(Kt.asarray(dtype=np.float64))
        print("Direct K extraction via .full: shape", Kt.shape, "nnz", Kt.nnz)
    except Exception as e:
        print("direct stiff() extraction failed:", e)
        Kt = None

finally:
    mapdl.exit()
