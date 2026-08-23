import sys, os
sys.path.insert(0, '.')
import fe_validation as fv
import numpy as np
from ansys.mapdl.core import launch_mapdl

Phi, node_ids, freqs, fixed_nodes, tip_nodes = fv.load_cached_data()
mode_idx = 35
u_over_t = 0.0016758838182928542
scaled_shape, scale, max_tip_mag, global_max_mag = fv.scale_mode_shape(Phi, node_ids, tip_nodes, mode_idx, u_over_t, fv.BLADE_THICKNESS_M)
f_lin = float(freqs[mode_idx])
fixed_set = set(int(x) for x in fixed_nodes.tolist())

mapdl = launch_mapdl(nproc=6, override=True, additional_switches='-smp', start_timeout=180)
print("MAPDL launched:", mapdl.version)
try:
    for cand in ["ds.dat", "file.dat", "file.inp"]:
        p = os.path.join(fv.MECH_DIR, cand)
        if os.path.exists(p):
            mapdl.input(p); break
    mapdl.prep7(); mapdl.allsel()

    static_inp = r"C:\Users\Ronin\AppData\Local\Temp\_matkey_static.inp"
    fv.build_static_input(node_ids, fixed_nodes, scaled_shape, static_inp)
    mapdl.input(static_inp)
    print("static solve done")

    # MODAL restart with explicit MatKey=TANGENT
    lines2 = ["/SOLU","ANTYPE,STATIC,RESTART,LAST,,PERTURB","PERTURB,MODAL,TANGENT,,ALLKEEP","SOLVE,ELFORM"]
    for nid in sorted(set(int(x) for x in node_ids.tolist()) - fixed_set):
        lines2.append(f"DDELE,{nid},ALL")
    lines2 += ["ALLSEL,ALL","MODOPT,LANB,42","MXPAND,42","SOLVE","FINISH"]
    modal_inp = r"C:\Users\Ronin\AppData\Local\Temp\_matkey_modal.inp"
    with open(modal_inp,"w") as f: f.write("\n".join(lines2))
    out2 = mapdl.input(modal_inp)
    with open("matkey_output.txt","w",encoding="utf-8") as f:
        f.write(out2)
    print("modal done")

    from ansys.mapdl.reader import read_binary
    rstp_path = os.path.join(mapdl.directory, "file.rstp")
    r = read_binary(rstp_path)
    freq_list = np.array(r.time_values, dtype=float)
    print("freqs:", freq_list[:38])

    orig_shape = Phi[:, :, mode_idx]
    orig_vec = orig_shape.reshape(-1)
    orig_norm2 = float(np.dot(orig_vec, orig_vec))
    mac_values = []
    for i in range(min(len(freq_list),40)):
        rnum, disp = r.nodal_displacement(i)
        n2r = {int(nid): k for k, nid in enumerate(rnum.tolist())}
        pert_shape = np.zeros_like(orig_shape)
        for k, nid in enumerate(node_ids.tolist()):
            row = n2r.get(int(nid))
            if row is not None:
                pert_shape[k] = disp[row]
        pv = pert_shape.reshape(-1)
        num = float(np.dot(orig_vec, pv))**2
        den = orig_norm2*float(np.dot(pv,pv))
        mac_values.append(num/den if den>0 else 0.0)
    mac_values = np.array(mac_values)
    idx_mac = int(np.argmax(mac_values))
    f_new = freq_list[idx_mac]
    print(f"MATKEY=TANGENT RESULT: f_new={f_new:.4f} MAC={mac_values[idx_mac]:.4f} Delta f/f={100*(f_new-f_lin)/f_lin:.4f}% (expected ~3.25%)")
finally:
    mapdl.exit()
