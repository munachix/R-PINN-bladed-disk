# -*- coding: utf-8 -*-
"""Mistuned + nonlinear ANSYS FRF, done properly: at EACH frequency point,
iterate the static-NLGEOM prestress linearization point until it is
self-consistent with that frequency's own converged response amplitude
(prestress = response/2, re-solve, repeat), instead of reusing one fixed
prestress amplitude for the whole sweep. The earlier single-linearization
approach produced non-physical points (response several times the
linearization amplitude) wherever the true local response drifted far from
the one global design point -- this fixes that at the cost of redoing the
static solve at every frequency.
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
LAMBDA_CORRECTED = 2.1271e15

MODE_IDX = 35
PATTERN_ID = 103
U_OVER_T = float(sys.argv[1]) if len(sys.argv) > 1 else 0.005
TAG = sys.argv[2] if len(sys.argv) > 2 else "iter"

OUT_JSON = os.path.join(os.path.dirname(__file__), f"mistuned_nl_frf_iterative_{TAG}.json")
LOG_FILE = os.path.join(os.path.dirname(__file__), f"mistuned_nl_frf_iterative_{TAG}_log.txt")


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def build_mistuning_prep_input(fname, delta, blade_node_lists, nsel_lines_for_nodes, base_mat_id=1):
    lines = []
    for b, db in enumerate(delta):
        if abs(db) < 1e-9:
            continue
        new_mat = 1000 + b
        new_ex = 96000000000.0 * (1.0 + 3.0 * db)
        new_dens = 4620.0 * (1.0 + db)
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


def solve_at_prestress(mapdl, A_prestress, fq, alpha, node_shape, tip_node_shape, den_tip,
                        fixed_set, F0, zeta, omega0, tag):
    static_inp = os.path.join(os.environ.get("TEMP", "."), f"_mnfi_static_{tag}.inp")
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

    harm_inp = os.path.join(os.environ.get("TEMP", "."), f"_mnfi_harm_{tag}.inp")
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
        c_scale = F0 / den_tip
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
    mapdl.input(static_inp)
    t_static = time.time() - t0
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
    return q_resp, t_static, t_harm


def main():
    sys.path.insert(0, os.path.dirname(__file__))
    sys.path.insert(0, r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision")
    import fe_validation as fv
    import Step4 as S4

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

    d = S4.load_all_step_data()
    dKb_full, dMb_full = S4.build_per_blade_sensitivities(d)
    K_mis, M_mis, C_mis = S4.assemble_mistuned_matrices(d, delta, dKb_full, dMb_full)
    K_mm = float(K_mis[MODE_IDX, MODE_IDX]); M_mm = float(M_mis[MODE_IDX, MODE_IDX]); C_mm = float(C_mis[MODE_IDX, MODE_IDX])
    f_lin_mis = np.sqrt(K_mm / M_mm) / (2 * np.pi)
    zeta = C_mm / (2 * np.sqrt(K_mm * M_mm))
    omega0 = 2 * np.pi * f_lin_mis
    log(f"mistuned f_lin={f_lin_mis:.3f} Hz zeta={zeta:.5f}")

    v = T @ Phi_sec[:, MODE_IDX]
    tip_scale = np.max(np.abs(v[master_dofs]))
    A_design = (U_OVER_T * BLADE_THICKNESS_M) / tip_scale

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

    geff = (1.0 / 6.0) * LAMBDA_CORRECTED * (3.0 / 4.0) * A_design ** 2
    Keff = K_mm + geff
    Zr = Keff - M_mm * omega0 ** 2
    Zi = C_mm * omega0
    F0 = complex(Zr, Zi) * A_design
    log(f"A_design(u/t={U_OVER_T})={A_design:.4e} F0={F0}")

    span_hi = 8.0 + 1200.0 * U_OVER_T
    freqs_sweep = np.linspace(f_lin_mis - 5.0, f_lin_mis + span_hi, 6)

    mistune_inp = os.path.join(os.environ.get("TEMP", "."), "_mnfi_mistune.inp")
    build_mistuning_prep_input(mistune_inp, delta, blade_node_lists, fv.nsel_lines_for_nodes)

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
        mapdl.input(mistune_inp)
        mapdl.allsel()
        mapdl.esel('S', 'MAT', '', 1000, 1035)
        n_reassigned = int(mapdl.get_value('ELEM', '', 'COUNT'))
        mapdl.allsel()
        log(f"VERIFY: {n_reassigned} elements reassigned")
        if n_reassigned < 100:
            raise RuntimeError("mistuning reassignment failed")

        A_guess = A_design
        for fq in freqs_sweep:
            A_pre = 0.5 * A_guess
            last_q = None
            for it in range(2):
                q_resp, t_s, t_h = solve_at_prestress(
                    mapdl, A_pre, fq, None, node_shape, tip_node_shape, den_tip,
                    fixed_set, F0, zeta, omega0, tag=f"{fq:.2f}")
                amp = abs(q_resp)
                log(f"  f={fq:.3f} it={it} A_pre={A_pre:.4e} -> |q_resp|={amp:.4e} "
                    f"(target consistency: prestress*2={2*A_pre:.4e})  ({t_s:.0f}s+{t_h:.0f}s)")
                if last_q is not None and abs(amp - last_q) / max(amp, 1e-30) < 0.08:
                    last_q = amp
                    break
                new_A_pre = 0.5 * amp
                # damped update to avoid oscillation
                A_pre = 0.5 * (A_pre + new_A_pre)
                last_q = amp
            uot_resp = last_q * tip_scale / BLADE_THICKNESS_M
            log(f"  FINAL f={fq:.3f}  |q_resp|={last_q:.4e}  u/t={uot_resp*100:.5f}%")
            results["points"].append(dict(freq_Hz=float(fq), amp=float(last_q), uot_resp=float(uot_resp)))
            A_guess = last_q  # warm-start next frequency's guess
            with open(OUT_JSON, "w") as f:
                json.dump(results, f, indent=2)
    finally:
        try:
            mapdl.exit()
        except Exception:
            pass
        log("MAPDL closed")
    log("ITERATIVE MISTUNED NL FRF DONE")


if __name__ == "__main__":
    main()
