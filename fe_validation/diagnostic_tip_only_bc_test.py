import sys
sys.path.insert(0, '.')
import fe_validation as fv
import numpy as np
import os, time
from ansys.mapdl.core import launch_mapdl

Phi, node_ids, freqs, fixed_nodes, tip_nodes = fv.load_cached_data()
mode_idx = 35
u_over_t = 0.0016758838182928542
scaled_shape, scale, max_tip_mag, global_max_mag = fv.scale_mode_shape(Phi, node_ids, tip_nodes, mode_idx, u_over_t, fv.BLADE_THICKNESS_M)
f_lin = float(freqs[mode_idx])

fixed_set = set(int(x) for x in fixed_nodes.tolist())
tip_set = set(int(x) for x in tip_nodes.tolist())
node_to_row = {int(nid): k for k, nid in enumerate(node_ids.tolist())}

# STATIC: prescribe displacement ONLY at tip nodes; everything else free
lines = ["/SOLU","ANTYPE,STATIC","NLGEOM,ON","NSUBST,20,100,10","OUTRES,ALL,ALL","AUTOTS,ON","CNVTOL,U,,0.001,2"]
for nid in sorted(fixed_set):
    lines.append(f"D,{nid},ALL,0")
for nid in sorted(tip_set):
    row = node_to_row.get(nid)
    if row is None: continue
    ux,uy,uz = scaled_shape[row]
    lines.append(f"D,{nid},UX,{ux:.10e}")
    lines.append(f"D,{nid},UY,{uy:.10e}")
    lines.append(f"D,{nid},UZ,{uz:.10e}")
lines += ["ALLSEL,ALL","SOLVE","FINISH"]
static_inp = r"C:\Users\Ronin\AppData\Local\Temp\_tiponly_static.inp"
with open(static_inp,"w") as f: f.write("\n".join(lines))

mapdl = launch_mapdl(nproc=6, override=True, additional_switches='-smp', start_timeout=180)
print("MAPDL launched:", mapdl.version)
try:
    for cand in ["ds.dat", "file.dat", "file.inp"]:
        p = os.path.join(fv.MECH_DIR, cand)
        if os.path.exists(p):
            mapdl.input(p); break
    mapdl.prep7(); mapdl.allsel()
    t0=time.time()
    mapdl.input(static_inp)
    print("static done", time.time()-t0)

    # MODAL: release only the tip constraints (rest of model was never constrained beyond hub)
    lines2 = ["/SOLU","ANTYPE,STATIC,RESTART,LAST,,PERTURB","PERTURB,MODAL,,,ALLKEEP","SOLVE,ELFORM"]
    for nid in sorted(tip_set):
        lines2.append(f"DDELE,{nid},ALL")
    lines2 += ["ALLSEL,ALL","MODOPT,LANB,42","MXPAND,42","SOLVE","FINISH"]
    modal_inp = r"C:\Users\Ronin\AppData\Local\Temp\_tiponly_modal.inp"
    with open(modal_inp,"w") as f: f.write("\n".join(lines2))
    t0=time.time()
    mapdl.input(modal_inp)
    print("modal done", time.time()-t0)

    from ansys.mapdl.reader import read_binary
    rstp_path = os.path.join(mapdl.directory, "file.rstp")
    r = read_binary(rstp_path)
    freq_list = np.array(r.time_values, dtype=float)
    print("freqs:", freq_list)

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
    print(f"TIP-ONLY RESULT: f_new={f_new:.4f} MAC={mac_values[idx_mac]:.4f} Delta f/f={100*(f_new-f_lin)/f_lin:.4f}% (expected ~3.25%)")
finally:
    mapdl.exit()
