import sys, os
sys.path.insert(0, '.')
import fe_validation as fv
import numpy as np
from ansys.mapdl.core import launch_mapdl

Phi, node_ids, freqs, fixed_nodes, tip_nodes = fv.load_cached_data()
mode_idx = 35
u_over_t = 0.0016758838182928542
scaled_shape, scale, max_tip_mag, global_max_mag = fv.scale_mode_shape(Phi, node_ids, tip_nodes, mode_idx, u_over_t, fv.BLADE_THICKNESS_M)

# also find the node with max tip displacement to check ITS actual result
mag = np.linalg.norm(scaled_shape, axis=1)
tip_set = set(int(x) for x in tip_nodes.tolist())
tip_mask = np.array([int(n) in tip_set for n in node_ids.tolist()])
imax = np.argmax(mag*tip_mask)
maxnode = int(node_ids[imax])
print("max-displacement tip node:", maxnode, "target disp:", scaled_shape[imax], "mag:", mag[imax])

mapdl = launch_mapdl(nproc=6, override=True, additional_switches='-smp', start_timeout=180)
try:
    for cand in ["ds.dat", "file.dat", "file.inp"]:
        p = os.path.join(fv.MECH_DIR, cand)
        if os.path.exists(p):
            mapdl.input(p); break
    mapdl.prep7(); mapdl.allsel()
    static_inp = r"C:\Users\Ronin\AppData\Local\Temp\_react_static.inp"
    fv.build_static_input(node_ids, fixed_nodes, scaled_shape, static_inp)
    mapdl.input(static_inp)
    mapdl.post1(); mapdl.set("LAST")

    ux = mapdl.get_value("NODE", maxnode, "U", "X")
    uy = mapdl.get_value("NODE", maxnode, "U", "Y")
    uz = mapdl.get_value("NODE", maxnode, "U", "Z")
    print("max node actual disp:", ux, uy, uz)

    # total reaction force magnitude at hub
    mapdl.allsel()
    frsum = mapdl.run("FSUM")
    print("=== FSUM (total reaction at selected, should be full model here) ===")
    print(frsum)

    # strain energy
    mapdl.run("ETABLE,SENE,SENE")
    ssum = mapdl.run("SSUM")
    print("=== SSUM (strain energy) ===")
    print(ssum)
finally:
    mapdl.exit()
