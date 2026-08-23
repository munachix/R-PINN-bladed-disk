# -*- coding: utf-8 -*-
"""Re-run the forced+damped harmonic validation with a SELF-CONSISTENT
linearization point.

Root-cause finding (this session): the original check prestressed the model
to the FULL target peak amplitude A before the PERTURB,HARMONIC restart. But
the force F0 was computed assuming the DESCRIBING-FUNCTION (harmonic-balance,
cycle-averaged) effective stiffness geff = (1/6)*(3/4)*Lambda*A^2, whereas
ANSYS's own NLGEOM tangent stiffness at a static point q is J(q) =
0.5*Lambda*q^2 -- a DIFFERENT quantity that is exactly 4x geff when q=A. This
mismatch grows as A^2 and plausibly explains the growing error at higher
amplitude (matches the 4%-at-0.1%% vs 45%-at-0.2%% pattern).

Fix: prestress to A/2 (not A) -- algebraically, J(A/2) = 0.5*Lambda*(A/2)^2 =
0.125*Lambda*A^2 = geff(A) exactly. This makes ANSYS's own tangent stiffness
at the linearization point equal to the describing-function stiffness the
force F0 was calibrated against, without changing F0 itself (which still
targets the TRUE peak amplitude A). The response is still measured/reported
against the true target A.

This is the standard "half-amplitude prestress" trick for cubic (Duffing-type)
geometric nonlinearity in NLGEOM-based forced-response linearization checks.
"""
import numpy as np
import os
import time
import json
from scipy import sparse

ROM_DIR = r"F:\Ansys PINN\ROM_data"
MECH_DIR = r"F:\Ansys PINN\PINN work_files\dp0\SYS\MECH"
BLADE_THICKNESS_M = 0.026368541322157893

LAMBDA_CORRECTED = {35: 2.1271e15, 34: 1.4020e15, 32: 6.1737e14}

CASES = [
    (35, 0.001),
    (35, 0.002),
    (34, 0.001),
    (32, 0.001),
]


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open("forced_harmonic_v2_log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_case(mapdl, K_sec, M_sec, C_sec, T, Phi_sec, master_dofs, node_ids_dm, dof_comp, fixed_set,
             mode_idx, u_over_t):
    Lambda_corrected = LAMBDA_CORRECTED[mode_idx]
    f_lin = np.sqrt(K_sec[mode_idx, mode_idx] / M_sec[mode_idx, mode_idx]) / (2 * np.pi)
    omega = 2 * np.pi * f_lin
    zeta = C_sec[mode_idx, mode_idx] / (2 * np.sqrt(K_sec[mode_idx, mode_idx] * M_sec[mode_idx, mode_idx]))
    alpha = 2 * zeta * omega

    v = T @ Phi_sec[:, mode_idx]
    tip_scale = np.max(np.abs(v[master_dofs]))
    A = (u_over_t * BLADE_THICKNESS_M) / tip_scale
    A_prestress = 0.5 * A   # <-- the fix: self-consistent linearization point

    # F0 still targets the TRUE amplitude A (unchanged physics claim).
    geff = (1.0 / 6.0) * Lambda_corrected * (3.0 / 4.0) * A ** 2
    Keff = K_sec[mode_idx, mode_idx] + geff
    Zr = Keff - M_sec[mode_idx, mode_idx] * omega ** 2
    Zi = C_sec[mode_idx, mode_idx] * omega
    F0 = complex(Zr, Zi) * A
    log(f"--- mode {mode_idx} u/t={u_over_t}: f_lin={f_lin:.4f} A_target={A:.6e} "
        f"A_prestress={A_prestress:.6e} F0={F0} ---")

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

    # ---- Static prestress to A/2 (not A) ----
    lines = ["/SOLU", "ANTYPE,STATIC", "NLGEOM,ON", "NSUBST,20,100,10",
             "OUTRES,ALL,ALL", "AUTOTS,ON", "CNVTOL,U,,0.001,2"]
    for nid in sorted(fixed_set):
        lines.append(f"D,{nid},ALL,0")
    for nid, (ux, uy, uz) in node_shape.items():
        lines.append(f"D,{nid},UX,{ux*A_prestress:.10e}")
        lines.append(f"D,{nid},UY,{uy*A_prestress:.10e}")
        lines.append(f"D,{nid},UZ,{uz*A_prestress:.10e}")
    lines += ["ALLSEL,ALL", "SOLVE", "FINISH"]
    with open("_fhv2_static.inp", "w") as f:
        f.write("\n".join(lines))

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
    with open("_fhv2_harmonic.inp", "w") as f:
        f.write("\n".join(lines2))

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
    mapdl.input("_fhv2_static.inp")
    t_static = time.time() - t0
    t0 = time.time()
    mapdl.input("_fhv2_harmonic.inp")
    t_harm = time.time() - t0
    log(f"  static {t_static:.1f}s, harmonic {t_harm:.1f}s")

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
    ratio = abs(q_resp) / A
    log(f"  RESULT: |q_resp|={abs(q_resp):.6e} target A={A:.6e} ratio={ratio:.4f}")
    return dict(mode_idx=mode_idx, u_over_t=u_over_t, f_lin_Hz=f_lin, A_target=A,
                A_prestress=A_prestress,
                F0_real=F0.real, F0_imag=F0.imag, q_resp_real=q_resp.real, q_resp_imag=q_resp.imag,
                ratio=ratio, t_static_s=t_static, t_harm_s=t_harm)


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

    results = []
    if os.path.exists("forced_harmonic_v2_results.json"):
        with open("forced_harmonic_v2_results.json", encoding="utf-8") as f:
            results = json.load(f)
    done = {(r["mode_idx"], round(r["u_over_t"], 6)) for r in results}

    from ansys.mapdl.core import launch_mapdl
    mapdl = launch_mapdl(nproc=6, override=True, additional_switches='-smp', start_timeout=180)
    log(f"MAPDL {mapdl.version} launched")
    try:
        for mode_idx, uot in CASES:
            if (mode_idx, round(uot, 6)) in done:
                log(f"skip mode {mode_idx} u/t={uot} (done)")
                continue
            try:
                r = run_case(mapdl, K_sec, M_sec, C_sec, T, Phi_sec, master_dofs,
                             node_ids_dm, dof_comp, fixed_set, mode_idx, uot)
                results.append(r)
            except Exception as e:
                import traceback
                log(f"CASE FAILED: {e}")
                log(traceback.format_exc())
                results.append(dict(mode_idx=mode_idx, u_over_t=uot, error=str(e)))
            with open("forced_harmonic_v2_results.json", "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
    finally:
        try:
            mapdl.exit()
        except Exception:
            pass
        log("MAPDL closed")
    log("ALL V2 (SELF-CONSISTENT PRESTRESS) CASES DONE")


if __name__ == "__main__":
    main()
