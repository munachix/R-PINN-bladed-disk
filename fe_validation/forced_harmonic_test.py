# -*- coding: utf-8 -*-
"""
Full-order validation of the FORCED, DAMPED response using ANSYS's linear
perturbation HARMONIC analysis, restarted from an NLGEOM-prestressed state.

Setup: prestress the full model to modal amplitude A (mode 35) via prescribed
displacement (same validated technique as the backbone check). Release the
displacement constraints, apply real mass-proportional damping (alpha =
2*zeta*omega, exact at the drive frequency), and drive with the complex
harmonic force F0 that the CORRECTED ROM says is needed to sustain exactly
amplitude A at that frequency. If the corrected ROM's full (mass + damping +
corrected nonlinear stiffness) equation matches genuine full-order FE, the
resulting response amplitude should come back out to ~A.
"""
import numpy as np
import os
import time
from scipy import sparse

ROM_DIR = r"F:\Ansys PINN\ROM_data"
MECH_DIR = r"F:\Ansys PINN\PINN work_files\dp0\SYS\MECH"
BLADE_THICKNESS_M = 0.026368541322157893

MODE_IDX = 35
U_OVER_T_TARGET = 0.001
LAMBDA_CORRECTED = 2.1271e15


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)


def main():
    K_sec = np.load(rf"{ROM_DIR}\K_sec.npy")
    M_sec = np.load(rf"{ROM_DIR}\M_sec.npy")
    C_sec = np.load(rf"{ROM_DIR}\C_sec.npy")
    T = sparse.load_npz(rf"{ROM_DIR}\T_pccms.npz").toarray()
    Phi_sec = np.load(rf"{ROM_DIR}\Phi_sec.npy")
    master_dofs = np.load(rf"{ROM_DIR}\master_dofs.npy")
    dof_mapping = np.load(rf"{ROM_DIR}\dof_mapping.npy")
    node_ids_dm = dof_mapping[:, 0].astype(int)
    dof_comp = dof_mapping[:, 1].astype(int)
    fixed_nodes = np.load(rf"{ROM_DIR}\ns_fixed_nodes.npy")
    fixed_set = set(int(x) for x in fixed_nodes.tolist())

    f_lin = np.sqrt(K_sec[MODE_IDX, MODE_IDX] / M_sec[MODE_IDX, MODE_IDX]) / (2 * np.pi)
    omega = 2 * np.pi * f_lin
    zeta = C_sec[MODE_IDX, MODE_IDX] / (2 * np.sqrt(K_sec[MODE_IDX, MODE_IDX] * M_sec[MODE_IDX, MODE_IDX]))
    alpha = 2 * zeta * omega
    log(f"f_lin={f_lin:.4f} Hz  zeta={zeta:.6f}  alpha(mass-prop Rayleigh)={alpha:.6f}")

    v = T @ Phi_sec[:, MODE_IDX]
    tip_scale = np.max(np.abs(v[master_dofs]))
    A = (U_OVER_T_TARGET * BLADE_THICKNESS_M) / tip_scale
    log(f"target amplitude A={A:.6e} (u/t={U_OVER_T_TARGET})")

    geff = (1.0 / 6.0) * LAMBDA_CORRECTED * (3.0 / 4.0) * A ** 2
    Keff = K_sec[MODE_IDX, MODE_IDX] + geff
    Zr = Keff - M_sec[MODE_IDX, MODE_IDX] * omega ** 2
    Zi = C_sec[MODE_IDX, MODE_IDX] * omega
    F0 = complex(Zr, Zi) * A
    log(f"required modal force F0 = {F0.real:.6f} + i*{F0.imag:.6f}  (|F0|={abs(F0):.6f})")

    # node -> (ux,uy,uz) shape, for the STATIC prestress step (all non-fixed DOFs, same as
    # the validated backbone-check displacement convention)
    node_shape = {}
    for eq in range(len(node_ids_dm)):
        nid = int(node_ids_dm[eq])
        if nid in fixed_set:
            continue
        comp = dof_comp[eq]
        node_shape.setdefault(nid, [0.0, 0.0, 0.0])[comp] = v[eq]

    # Force should be applied ONLY at the blade-tip/master DOFs (a concentrated modal-force
    # excitation, consistent with how engine-order forcing is applied at master DOFs throughout
    # this project) -- NOT at every node like the displacement prestress. Re-normalize so the
    # force shape has unit generalized mass over just this restricted DOF set for a clean,
    # well-defined comparison.
    master_dof_set = set(int(x) for x in master_dofs.tolist())
    tip_node_shape = {}
    den_tip = 0.0
    for eq in range(len(node_ids_dm)):
        if eq not in master_dof_set:
            continue
        nid = int(node_ids_dm[eq])
        if nid in fixed_set:
            continue
        comp = dof_comp[eq]
        tip_node_shape.setdefault(nid, [0.0, 0.0, 0.0])[comp] = v[eq]
        den_tip += v[eq] ** 2

    # ---- Static base (prestress to amplitude A) ----
    lines = ["/SOLU", "ANTYPE,STATIC", "NLGEOM,ON", "NSUBST,20,100,10",
             "OUTRES,ALL,ALL", "AUTOTS,ON", "CNVTOL,U,,0.001,2"]
    for nid in sorted(fixed_set):
        lines.append(f"D,{nid},ALL,0")
    for nid, (ux, uy, uz) in node_shape.items():
        lines.append(f"D,{nid},UX,{ux*A:.10e}")
        lines.append(f"D,{nid},UY,{uy*A:.10e}")
        lines.append(f"D,{nid},UZ,{uz*A:.10e}")
    lines += ["ALLSEL,ALL", "SOLVE", "FINISH"]
    with open("_fh_static.inp", "w") as f:
        f.write("\n".join(lines))
    log(f"wrote static input, {len(node_shape)} driven nodes")

    # ---- PERTURB,HARMONIC restart ----
    # Work-conjugate scaling: F_compact_35 = v^T F_physical (dot product over ALL DOFs). If the
    # physical force is concentrated at master/tip DOFs as F_physical_i = c*v_i, then
    # F_compact_35 = c * sum(v_i^2 over master dofs) = c * den_tip. To get F_compact_35 = F0,
    # need c = F0 / den_tip.
    log(f"den_tip (sum v^2 over master dofs) = {den_tip:.4f}")
    c_scale = F0 / den_tip
    log(f"force-shape scale factor c = {c_scale}")

    lines2 = ["/SOLU", "ANTYPE,STATIC,RESTART,LAST,,PERTURB", "PERTURB,HARMONIC,,,ALLKEEP", "SOLVE,ELFORM"]
    for nid in node_shape.keys():
        lines2.append(f"DDELE,{nid},ALL")
    lines2.append("ALLSEL,ALL")
    lines2.append(f"ALPHAD,{alpha:.8f}")
    lines2.append("BETAD,0")
    lines2.append(f"HARFRQ,{f_lin:.6f},{f_lin:.6f}")
    lines2.append("NSUBST,1")
    lines2.append("KBC,1")
    for nid, (ux, uy, uz) in tip_node_shape.items():
        fx, fy, fz = c_scale * ux, c_scale * uy, c_scale * uz
        if abs(fx) > 1e-30:
            lines2.append(f"F,{nid},FX,{fx.real:.8e},{fx.imag:.8e}")
        if abs(fy) > 1e-30:
            lines2.append(f"F,{nid},FY,{fy.real:.8e},{fy.imag:.8e}")
        if abs(fz) > 1e-30:
            lines2.append(f"F,{nid},FZ,{fz.real:.8e},{fz.imag:.8e}")
    lines2 += ["SOLVE", "FINISH"]
    with open("_fh_harmonic.inp", "w") as f:
        f.write("\n".join(lines2))
    log("wrote harmonic perturbation input")

    import sys
    sys.path.insert(0, ".")
    from ansys.mapdl.core import launch_mapdl
    mapdl = launch_mapdl(nproc=6, override=True, additional_switches='-smp', start_timeout=180)
    log(f"MAPDL {mapdl.version} launched")
    try:
        for cand in ["ds.dat", "file.dat", "file.inp"]:
            p = os.path.join(MECH_DIR, cand)
            if os.path.exists(p):
                mapdl.input(p)
                break
        mapdl.prep7()
        mapdl.allsel()
        t0 = time.time()
        out1 = mapdl.input("_fh_static.inp")
        log(f"static solve done in {time.time()-t0:.1f}s")

        t0 = time.time()
        out2 = mapdl.input("_fh_harmonic.inp")
        log(f"harmonic perturbation solve done in {time.time()-t0:.1f}s")
        with open("fh_harmonic_output.txt", "w", encoding="utf-8") as f:
            f.write(out2)

        # read the complex harmonic result
        from ansys.mapdl.reader import read_binary
        rstp_path = os.path.join(mapdl.directory, "file.rstp")
        if not os.path.exists(rstp_path):
            log(f"ERROR: no rstp file found at {rstp_path}")
            return
        r = read_binary(rstp_path)
        log(f"rstp result sets: {r.nsets if hasattr(r,'nsets') else 'n/a'}")

        # nodal_displacement should give complex response for a harmonic analysis;
        # some readers split real/imag into separate result sets (0=real, 1=imag)
        try:
            nnum, disp_real = r.nodal_displacement(0)
            log(f"set0 (real) disp shape: {disp_real.shape}")
            resp_real = {}
            for i, nid in enumerate(nnum.tolist()):
                resp_real[int(nid)] = disp_real[i]
            if r.nsets > 1:
                nnum2, disp_imag = r.nodal_displacement(1)
                resp_imag = {}
                for i, nid in enumerate(nnum2.tolist()):
                    resp_imag[int(nid)] = disp_imag[i]
            else:
                resp_imag = {nid: np.zeros(3) for nid in resp_real}

            # project response onto v (generalized coordinate estimate): q_resp = sum(v_i * u_i) / sum(v_i^2)
            num_r = 0.0; num_i = 0.0; den = 0.0
            for nid, (ux, uy, uz) in node_shape.items():
                ur = resp_real.get(nid, np.zeros(3))
                ui = resp_imag.get(nid, np.zeros(3))
                num_r += ux*ur[0] + uy*ur[1] + uz*ur[2]
                num_i += ux*ui[0] + uy*ui[1] + uz*ui[2]
                den += ux*ux + uy*uy + uz*uz
            q_resp = complex(num_r, num_i) / den
            log(f"RESULT: response amplitude |q_resp|={abs(q_resp):.6e}  (target A={A:.6e})  "
                f"ratio={abs(q_resp)/A:.4f}")
        except Exception as e:
            log(f"post-processing failed: {e}")
            import traceback
            log(traceback.format_exc())
    finally:
        try:
            mapdl.exit()
        except Exception:
            pass
        log("MAPDL closed")


if __name__ == "__main__":
    main()
