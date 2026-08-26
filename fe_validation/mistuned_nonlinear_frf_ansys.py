# -*- coding: utf-8 -*-
"""Full-order ANSYS FRF for a genuinely MISTUNED + nonlinear case: pattern
103, mode 35, u/t=0.001. Combines the mistuning material-scaling approach
of point1_mistuned_backbone_generic.py with the self-consistent forced-
harmonic amplitude method of forced_harmonic_v2_selfconsistent.py, and
sweeps multiple frequencies (reusing the same static NLGEOM prestress
restart point for each PERTURB,HARMONIC solve) to build a real FRF curve
rather than a single point.
"""
import numpy as np
import os
import sys
import time
import json
import h5py
from scipy import sparse

ROM_DIR = r"F:\Ansys PINN\ROM_data"
MECH_DIR = r"F:\Ansys PINN\PINN work_files\dp0\SYS\MECH"
BLADE_THICKNESS_M = 0.026368541322157893
LAMBDA_CORRECTED = 2.1271e15  # mode 35 diagonal cubic coefficient

MODE_IDX = 35
PATTERN_ID = 103
U_OVER_T = float(sys.argv[1]) if len(sys.argv) > 1 else 0.001
TAG = sys.argv[2] if len(sys.argv) > 2 else "default"
K_SCALE = 3.0
M_SCALE = 1.0
BASE_MAT_ID = 1

OUT_JSON = os.path.join(os.path.dirname(__file__), f"mistuned_nonlinear_frf_results_{TAG}.json")
LOG_FILE = os.path.join(os.path.dirname(__file__), f"mistuned_nonlinear_frf_log_{TAG}.txt")


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def build_mistuning_prep_input(fname, delta, blade_node_lists, nsel_lines_for_nodes, base_mat_id=BASE_MAT_ID):
    lines = []
    for b, db in enumerate(delta):
        if abs(db) < 1e-9:
            continue
        new_mat = 1000 + b
        ex_scale = 1.0 + K_SCALE * db
        dens_scale = 1.0 + M_SCALE * db
        new_ex = 96000000000.0 * ex_scale
        new_dens = 4620.0 * dens_scale
        lines.append(f"MPCOPY,ALL,{base_mat_id},{new_mat}")
        lines.append(f"MP,EX,{new_mat},{new_ex:.6e}")
        lines.append(f"MP,DENS,{new_mat},{new_dens:.6e}")
        nodes = blade_node_lists[b]
        lines.append("NSEL,NONE")
        lines.extend(nsel_lines_for_nodes(nodes, additive=True))
        lines.append("ESLN,S,0")
        lines.append(f"EMODIF,ALL,MAT,{new_mat}")
    lines.append("ALLSEL,ALL")
    with open(fname, "w") as f:
        f.write("\n".join(lines) + "\n")
    return fname


def main():
    sys.path.insert(0, os.path.dirname(__file__))
    sys.path.insert(0, r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision")
    import fe_validation as fv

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

    blade_node_lists = [np.load(os.path.join(ROM_DIR, f"blade_blade{b}_nodes.npy")) for b in range(36)]

    with h5py.File(os.path.join(ROM_DIR, "step4", "step4_rpinn_dataset.h5"), "r") as f:
        delta = f["mistuning"]["patterns"][PATTERN_ID]
    log(f"pattern {PATTERN_ID}: min={delta.min():.4f} max={delta.max():.4f} "
        f"n_nonzero={int(np.sum(np.abs(delta) > 1e-9))}")

    # mistuned diagonal ROM entries for mode 35 (first-order sensitivity,
    # matching Step4.assemble_mistuned_matrices' own convention)
    dKb = np.zeros(K_sec.shape[0])
    dMb = np.zeros(K_sec.shape[0])
    # direct per-blade diagonal contribution using the SAME (3*delta, delta)
    # linearization applied to the modal stiffness/mass via the mode's own
    # tip participation is already embedded in K_sec/M_sec's per-blade
    # structure through T; recompute directly from Step4 for correctness.
    import Step4 as S4
    d = S4.load_all_step_data()
    dKb_full, dMb_full = S4.build_per_blade_sensitivities(d)
    K_mis, M_mis, C_mis = S4.assemble_mistuned_matrices(d, delta, dKb_full, dMb_full)

    K_mm = float(K_mis[MODE_IDX, MODE_IDX])
    M_mm = float(M_mis[MODE_IDX, MODE_IDX])
    C_mm = float(C_mis[MODE_IDX, MODE_IDX])
    f_lin_mis = np.sqrt(K_mm / M_mm) / (2 * np.pi)
    zeta = C_mm / (2 * np.sqrt(K_mm * M_mm))
    log(f"mistuned diag: K={K_mm:.4e} M={M_mm:.4e} C={C_mm:.4e} f_lin={f_lin_mis:.3f} Hz zeta={zeta:.5f}")

    v = T @ Phi_sec[:, MODE_IDX]
    tip_scale = np.max(np.abs(v[master_dofs]))
    A = (U_OVER_T * BLADE_THICKNESS_M) / tip_scale
    A_prestress = 0.5 * A
    log(f"A_target={A:.6e} A_prestress={A_prestress:.6e} tip_scale={tip_scale:.4f}")

    node_shape = {}
    for eq in range(len(node_ids_dm)):
        nid = int(node_ids_dm[eq])
        if nid in fixed_set:
            continue
        comp = dof_comp[eq]
        node_shape.setdefault(nid, [0.0, 0.0, 0.0])[comp] = v[eq]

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

    # force amplitude calibrated at the mistuned linear resonance using the
    # describing-function effective stiffness (same trick as the tuned case)
    omega0 = 2 * np.pi * f_lin_mis
    geff = (1.0 / 6.0) * LAMBDA_CORRECTED * (3.0 / 4.0) * A ** 2
    Keff = K_mm + geff
    Zr = Keff - M_mm * omega0 ** 2
    Zi = C_mm * omega0
    F0 = complex(Zr, Zi) * A
    c_scale = F0 / den_tip
    log(f"F0={F0}")

    span_hi = 10.0 + 2000.0 * U_OVER_T  # widen the search window at higher amplitude
    freqs_sweep = np.linspace(f_lin_mis - 6.0, f_lin_mis + span_hi, 9)
    log(f"frequency sweep span: {f_lin_mis-6.0:.2f} to {f_lin_mis+span_hi:.2f} Hz")

    mistune_inp = os.path.join(os.environ.get("TEMP", "."), "_mnf_mistune.inp")
    static_inp = os.path.join(os.environ.get("TEMP", "."), "_mnf_static.inp")

    build_mistuning_prep_input(mistune_inp, delta, blade_node_lists, fv.nsel_lines_for_nodes)

    lines = ["/SOLU", "ANTYPE,STATIC", "NLGEOM,ON", "NSUBST,20,100,10",
             "OUTRES,ALL,ALL", "AUTOTS,ON", "CNVTOL,U,,0.001,2"]
    for nid in sorted(fixed_set):
        lines.append(f"D,{nid},ALL,0")
    for nid, (ux, uy, uz) in node_shape.items():
        lines.append(f"D,{nid},UX,{ux*A_prestress:.10e}")
        lines.append(f"D,{nid},UY,{uy*A_prestress:.10e}")
        lines.append(f"D,{nid},UZ,{uz*A_prestress:.10e}")
    lines += ["ALLSEL,ALL", "SOLVE", "FINISH"]
    with open(static_inp, "w") as f:
        f.write("\n".join(lines))

    from ansys.mapdl.core import launch_mapdl
    mapdl = launch_mapdl(nproc=6, override=True, additional_switches='-smp', start_timeout=180)
    log(f"MAPDL {mapdl.version} launched")

    results = dict(mode_idx=MODE_IDX, pattern_id=PATTERN_ID, u_over_t=U_OVER_T,
                   f_lin_mistuned_Hz=f_lin_mis, points=[])
    try:
        mapdl.clear()
        mapdl.prep7()
        for cand in ["ds.dat", "file.dat", "file.inp"]:
            p = os.path.join(MECH_DIR, cand)
            if os.path.exists(p):
                mapdl.input(p)
                break
        mapdl.prep7()
        mapdl.allsel()
        t0 = time.time()
        mapdl.input(mistune_inp)
        log(f"  mistuning setup done in {time.time()-t0:.1f}s")

        mapdl.allsel()
        mapdl.esel('S', 'MAT', '', 1000, 1035)
        n_reassigned = int(mapdl.get_value('ELEM', '', 'COUNT'))
        mapdl.allsel()
        log(f"  VERIFY: {n_reassigned} elements reassigned to mistuned materials")
        if n_reassigned < 100:
            raise RuntimeError(f"mistuning reassignment looks wrong: only {n_reassigned} elements")

        t0 = time.time()
        mapdl.input(static_inp)
        t_static = time.time() - t0
        log(f"  static NLGEOM prestress solve done in {t_static:.1f}s")

        for fq in freqs_sweep:
            harm_inp = os.path.join(os.environ.get("TEMP", "."), f"_mnf_harm_{fq:.3f}.inp")
            lines2 = ["/SOLU", "ANTYPE,STATIC,RESTART,LAST,,PERTURB", "PERTURB,HARMONIC,,,ALLKEEP", "SOLVE,ELFORM"]
            for nid in node_shape.keys():
                lines2.append(f"DDELE,{nid},ALL")
            lines2.append("ALLSEL,ALL")
            lines2.append(f"ALPHAD,{2*zeta*omega0:.8f}")
            lines2.append("BETAD,0")
            lines2.append(f"HARFRQ,{fq:.6f},{fq:.6f}")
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
            with open(harm_inp, "w") as f:
                f.write("\n".join(lines2))

            t0 = time.time()
            mapdl.input(harm_inp)
            t_harm = time.time() - t0

            from ansys.mapdl.reader import read_binary
            rstp_path = os.path.join(mapdl.directory, "file.rstp")
            r = read_binary(rstp_path)
            nnum, disp_real = r.nodal_displacement(0)
            resp_real = {int(nid): disp_real[i] for i, nid in enumerate(nnum.tolist())}
            if r.nsets > 1:
                nnum2, disp_imag = r.nodal_displacement(1)
                resp_imag = {int(nid): disp_imag[i] for i, nid in enumerate(nnum2.tolist())}
            else:
                resp_imag = {nid: np.zeros(3) for nid in resp_real}

            num_r = 0.0; num_i = 0.0; den = 0.0
            for nid, (ux, uy, uz) in node_shape.items():
                ur = resp_real.get(nid, np.zeros(3))
                ui = resp_imag.get(nid, np.zeros(3))
                num_r += ux*ur[0] + uy*ur[1] + uz*ur[2]
                num_i += ux*ui[0] + uy*ui[1] + uz*ui[2]
                den += ux*ux + uy*uy + uz*uz
            q_resp = complex(num_r, num_i) / den
            uot_resp = abs(q_resp) * tip_scale / BLADE_THICKNESS_M
            log(f"  f={fq:.3f} Hz  |q_resp|={abs(q_resp):.6e}  u/t={uot_resp*100:.5f}%  ({t_harm:.1f}s)")
            results["points"].append(dict(freq_Hz=float(fq), q_resp_real=q_resp.real,
                                           q_resp_imag=q_resp.imag, uot_resp=float(uot_resp)))
            with open(OUT_JSON, "w") as f:
                json.dump(results, f, indent=2)
    finally:
        try:
            mapdl.exit()
        except Exception:
            pass
        log("MAPDL closed")
    log("MISTUNED NONLINEAR FRF DONE")


if __name__ == "__main__":
    main()
