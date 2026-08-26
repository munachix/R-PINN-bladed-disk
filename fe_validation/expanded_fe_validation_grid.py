# -*- coding: utf-8 -*-
"""Expanded independent full-order FE validation grid: multiple mistuning
patterns x all three surrogate-target modes x two amplitude levels, each
resolved as a small FRF (one static NLGEOM prestress + several harmonic
restarts at that same linearization point, reusing the self-consistent
half-amplitude-prestress method already validated for the single-point
tuned/mistuned checks). Robust by design: amplitudes stay in the clean,
single-valued regime (u/t=0.001, 0.002) rather than chasing a fold, so this
is meant to be reliable at scale rather than dramatic.

Resumable: writes results incrementally and skips (pattern, mode, level)
combinations already present in the output JSON, so a --smoke run can be
promoted directly to the full run without repeating work.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import h5py

sys.path.insert(0, r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision")
sys.path.insert(0, r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision\fe_validation")
import Step4 as S4
import fe_validation as fv

ROM_DIR = fv.ROM_DIR
MECH_DIR = fv.MECH_DIR
BLADE_T = fv.BLADE_THICKNESS_M
LAMBDA = {35: 2.1271e15, 34: 1.4020e15, 32: 6.1737e14}
K_SCALE, M_SCALE, BASE_MAT_ID = 3.0, 1.0, 1

PATTERNS = [103, 25, 60, 130, 175, 12, 88, 155]
MODES_EO = [(35, 8), (34, 5), (32, 9)]
LEVELS_UOT = [0.001, 0.002]
N_FREQ_PER_CASE = 7
FREQ_SPAN_REL = 0.006

OUT_JSON = os.path.join(os.path.dirname(__file__), "expanded_fe_validation_results.json")
LOG_FILE = os.path.join(os.path.dirname(__file__), "expanded_fe_validation_log.txt")


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def build_mistuning_prep_input(fname, delta, blade_node_lists):
    lines = []
    for b, db in enumerate(delta):
        if abs(db) < 1e-9:
            continue
        new_mat = 1000 + b
        new_ex = 96000000000.0 * (1.0 + K_SCALE * db)
        new_dens = 4620.0 * (1.0 + M_SCALE * db)
        lines.append(f"MPCOPY,ALL,{BASE_MAT_ID},{new_mat}")
        lines.append(f"MP,EX,{new_mat},{new_ex:.6e}")
        lines.append(f"MP,DENS,{new_mat},{new_dens:.6e}")
        lines.append("NSEL,NONE")
        lines.extend(fv.nsel_lines_for_nodes(blade_node_lists[b], additive=True))
        lines.append("ESLN,S,0")
        lines.append(f"EMODIF,ALL,MAT,{new_mat}")
    lines.append("ALLSEL,ALL")
    with open(fname, "w") as f:
        f.write("\n".join(lines) + "\n")
    return fname


def run_case(mapdl, K_sec, M_sec, C_sec, T, Phi_sec, master_dofs, node_ids_dm, dof_comp,
             fixed_set, blade_node_lists, pattern_id, delta, mode_idx, EO, u_over_t):
    import Step4 as S4mod
    d = fv._CACHE.get("stepdata")
    if d is None:
        d = S4mod.load_all_step_data()
        fv._CACHE["stepdata"] = d
    dKb, dMb = S4mod.build_per_blade_sensitivities(d)
    K_mis, M_mis, C_mis = S4mod.assemble_mistuned_matrices(d, delta, dKb, dMb)

    K_mm = float(K_mis[mode_idx, mode_idx])
    M_mm = float(M_mis[mode_idx, mode_idx])
    C_mm = float(C_mis[mode_idx, mode_idx])
    f_lin = np.sqrt(K_mm / M_mm) / (2 * np.pi)
    zeta = C_mm / (2 * np.sqrt(K_mm * M_mm))
    omega0 = 2 * np.pi * f_lin
    Lambda = LAMBDA[mode_idx]

    v = T @ Phi_sec[:, mode_idx]
    tip_scale = np.max(np.abs(v[master_dofs]))
    A = (u_over_t * BLADE_T) / tip_scale
    A_prestress = 0.5 * A

    geff = (1.0 / 6.0) * Lambda * (3.0 / 4.0) * A ** 2
    Keff = K_mm + geff
    Zr = Keff - M_mm * omega0 ** 2
    Zi = C_mm * omega0
    F0 = complex(Zr, Zi) * A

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
    c_scale = F0 / den_tip

    tmp = os.environ.get("TEMP", ".")
    mistune_inp = os.path.join(tmp, "_efv_mistune.inp")
    static_inp = os.path.join(tmp, "_efv_static.inp")
    build_mistuning_prep_input(mistune_inp, delta, blade_node_lists)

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
    n_nonzero = int(np.sum(np.abs(delta) > 1e-9))
    if n_reassigned < 100 * max(n_nonzero, 1):
        raise RuntimeError(f"mistuning reassignment looks wrong: {n_reassigned} elements")

    t0 = time.time()
    mapdl.input(static_inp)
    t_static = time.time() - t0

    freqs = np.linspace(f_lin * (1 - FREQ_SPAN_REL), f_lin * (1 + FREQ_SPAN_REL), N_FREQ_PER_CASE)
    points = []
    for fq in freqs:
        harm_inp = os.path.join(tmp, f"_efv_harm.inp")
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
        t1 = time.time()
        mapdl.input(harm_inp)
        t_harm = time.time() - t1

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
        num_r = num_i = den = 0.0
        for nid, (ux, uy, uz) in node_shape.items():
            ur = resp_real.get(nid, np.zeros(3))
            ui = resp_imag.get(nid, np.zeros(3))
            num_r += ux*ur[0] + uy*ur[1] + uz*ur[2]
            num_i += ux*ui[0] + uy*ui[1] + uz*ui[2]
            den += ux*ux + uy*uy + uz*uz
        q_resp = complex(num_r, num_i) / den
        uot_resp = abs(q_resp) * tip_scale / BLADE_T
        points.append(dict(freq_Hz=float(fq), q_resp_real=q_resp.real, q_resp_imag=q_resp.imag,
                            uot_resp=float(uot_resp), t_harm_s=t_harm))
        log(f"    f={fq:.3f} |q|={abs(q_resp):.4e} u/t={uot_resp*100:.4f}% ({t_harm:.1f}s)")

    return dict(pattern_id=pattern_id, mode_idx=mode_idx, EO=EO, u_over_t=u_over_t,
                f_lin_mistuned_Hz=float(f_lin), A_target=float(A), t_static_s=t_static,
                points=points)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny 1-case run to validate the pipeline")
    args = ap.parse_args()

    fv._CACHE = {}

    K_sec = np.load(rf"{ROM_DIR}\K_sec.npy")
    M_sec = np.load(rf"{ROM_DIR}\M_sec.npy")
    C_sec = np.load(rf"{ROM_DIR}\C_sec.npy")
    from scipy import sparse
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
        all_patterns = f["mistuning"]["patterns"][:]

    patterns = PATTERNS[:1] if args.smoke else PATTERNS
    modes_eo = MODES_EO[:1] if args.smoke else MODES_EO
    levels = LEVELS_UOT[:1] if args.smoke else LEVELS_UOT

    grid = [(p, m, eo, u) for p in patterns for (m, eo) in modes_eo for u in levels]
    log(f"{'SMOKE' if args.smoke else 'FULL'} run: {len(grid)} cases queued")

    results = []
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON, encoding="utf-8") as f:
            results = json.load(f)
        log(f"resuming: {len(results)} cases already done")
    done = {(r["pattern_id"], r["mode_idx"], round(r["u_over_t"], 6)) for r in results if "error" not in r}

    from ansys.mapdl.core import launch_mapdl
    mapdl = launch_mapdl(nproc=6, override=True, additional_switches='-smp', start_timeout=180)
    log(f"MAPDL {mapdl.version} launched")
    try:
        for pid, mode_idx, EO, uot in grid:
            key = (pid, mode_idx, round(uot, 6))
            if key in done:
                log(f"skip pattern={pid} mode={mode_idx} u/t={uot} (done)")
                continue
            log(f"--- pattern={pid} mode={mode_idx} EO={EO} u/t={uot} ---")
            try:
                r = run_case(mapdl, K_sec, M_sec, C_sec, T, Phi_sec, master_dofs, node_ids_dm,
                             dof_comp, fixed_set, blade_node_lists, pid, all_patterns[pid],
                             mode_idx, EO, uot)
                results.append(r)
            except Exception as e:
                import traceback
                log(f"CASE FAILED: {e}")
                log(traceback.format_exc())
                results.append(dict(pattern_id=pid, mode_idx=mode_idx, u_over_t=uot, error=str(e)))
            with open(OUT_JSON, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
    finally:
        try:
            mapdl.exit()
        except Exception:
            pass
        log("MAPDL closed")
    log("EXPANDED FE VALIDATION DONE")


if __name__ == "__main__":
    main()
