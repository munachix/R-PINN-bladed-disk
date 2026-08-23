# -*- coding: utf-8 -*-
"""
Off-diagonal cubic-tensor pilot: direct reaction-force projection.

Physics: for a pure single-mode static perturbation q = A*e_p (prescribe
mode p's shape scaled to amplitude A, everything else zero), the internal
nonlinear restoring force projected onto ANY mode i is

    g_i(A e_p) = (1/6) * A^3 * K3[p]_ip   =   (1/6) * A^3 * Lambda_i,p,p,p

(derived directly from Step3's own g_i(q) = (1/6) Sum_k q_k^2 (K3[k] q)_i
formula, substituting q = A e_p). This is a MUCH more direct route to the
off-diagonal entries than degenerate eigenvalue-perturbation theory: it
needs only the reaction forces from the SAME static NLGEOM solve already
used for the diagonal (eigenvalue-based) rebuild -- no modal step, no
eigenvector-mixing analysis required.

For i=p this reduces to Lambda_pppp = 6*g_p(A e_p)/A^3, which gives a
SECOND, INDEPENDENT check on the already-validated diagonal values (the
diagonal rebuild used the eigenvalue/backbone method) -- if this matches,
the method is validated and the i!=p (off-diagonal) results can be trusted
with the same confidence.

Internal force = -(reaction force) at every displacement-prescribed DOF,
since there is no external load (F_external=0, so F_internal + F_reaction=0
at equilibrium for the fully displacement-controlled problem).

g_i(q) = Phi_i^T . F_internal(q)  (projection onto the RAW, un-mass-normalized
mode shape, consistent with how Step1/Step3 build the compact-basis
quantities: K3_sec is defined in the same secondary/compact basis Phi_sec,
so we must project using the SAME basis vectors, not an arbitrarily
renormalized one).
"""
import numpy as np
import json
import os
import time
import traceback

import sys
sys.path.insert(0, os.path.dirname(__file__))
import fe_validation as fv

ROM_DIR = fv.ROM_DIR
OUT_JSON = os.path.join(os.path.dirname(__file__), "offdiag_pilot_results.json")
LOG_FILE = os.path.join(os.path.dirname(__file__), "offdiag_pilot_log.txt")

# perturbation directions to probe -- the 3 already-validated target modes
# plus their nearest 1B-cluster neighbours (by frequency), so the pilot both
# (a) cross-validates the diagonal via a fully independent method, and
# (b) yields real off-diagonal estimates for physically adjacent mode pairs.
PROBE_MODES = [35, 34, 32]
# neighbour modes to project onto for each probe (nearest in frequency,
# from the freqs printout: ..., 33:636.17, 34:636.26, 35:636.43 all close;
# 32:636.09 near 31:636.05, 30:636.01)
PROJECT_ONTO = sorted(set([35, 34, 33, 32, 31, 30, 29, 25, 20, 10, 0, 36, 40, 49]))
U_OVER_T = 0.0003  # same clean amplitude used in the diagonal rebuild


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _solve_and_project(mapdl, Phi, node_ids, fixed_nodes, mode_idx, sign, scale, tag):
    """Run one signed static NLGEOM perturbation (q = sign*scale*e_mode_idx)
    and return {i: g_i_raw} = Phi_i^T . F_internal, UNCORRECTED (still
    contains the linear part for i==mode_idx)."""
    scaled_shape = Phi[:, :, mode_idx] * (sign * scale)
    static_inp = rf"C:\Users\Ronin\AppData\Local\Temp\_offdiag_static_{tag}.inp"
    n_applied = fv.build_static_input(node_ids, fixed_nodes, scaled_shape, static_inp)

    mapdl.clear()
    mapdl.prep7()
    for cand in ["ds.dat", "file.dat", "file.inp"]:
        p = os.path.join(fv.MECH_DIR, cand)
        if os.path.exists(p):
            mapdl.input(p)
            break
    mapdl.prep7()
    mapdl.allsel()

    t0 = time.time()
    mapdl.input(static_inp)
    t_static = time.time() - t0
    log(f"  [{tag}] static NLGEOM solve done in {t_static:.1f}s")

    from ansys.mapdl.reader import read_binary
    rst_path = os.path.join(mapdl.directory, f"{mapdl.jobname}.rst")
    if not os.path.exists(rst_path):
        raise RuntimeError(f"expected result file not found: {rst_path}")
    r = read_binary(rst_path)

    rforces, rnnum, rdof = r.nodal_reaction_forces(r.nsets - 1)
    freact = {}
    for f, nid, dof in zip(rforces.tolist(), rnnum.tolist(), rdof.tolist()):
        d = freact.setdefault(int(nid), [0.0, 0.0, 0.0])
        if dof in (1, 2, 3):
            d[dof - 1] = f

    node_ids_list = node_ids.tolist()
    g = {}
    for i in PROJECT_ONTO:
        shape_i = Phi[:, :, i]
        g_i = 0.0
        for k, nid in enumerate(node_ids_list):
            fr = freact.get(int(nid))
            if fr is None:
                continue
            fx, fy, fz = fr
            ux, uy, uz = shape_i[k]
            # F_internal = -F_reaction (no external load)
            g_i += ux * (-fx) + uy * (-fy) + uz * (-fz)
        g[i] = g_i
    return g, t_static


def run_one_probe(mapdl, Phi, node_ids, fixed_nodes, tip_nodes, mode_idx, u_over_t, K_sec):
    _, scale, max_tip_mag, global_max_mag = fv.scale_mode_shape(
        Phi, node_ids, tip_nodes, mode_idx, u_over_t, fv.BLADE_THICKNESS_M)
    A = scale
    log(f"--- probe mode {mode_idx}, u/t={u_over_t:.4f}, A(scale)={A:.6e} ---")

    g_plus, t1 = _solve_and_project(mapdl, Phi, node_ids, fixed_nodes, mode_idx, +1.0, A,
                                     f"m{mode_idx}_plus")
    g_minus, t2 = _solve_and_project(mapdl, Phi, node_ids, fixed_nodes, mode_idx, -1.0, A,
                                      f"m{mode_idx}_minus")

    # Odd (cubic + linear) part: [F(+A) - F(-A)] / 2. K_sec is EXACTLY
    # diagonal (verified numerically), so for i != mode_idx the linear
    # contribution is zero and this odd part IS the cubic force directly.
    # For i == mode_idx, subtract the known linear term K_sec[p,p]*A.
    projections = {}
    for i in PROJECT_ONTO:
        odd = (g_plus[i] - g_minus[i]) / 2.0
        even = (g_plus[i] + g_minus[i]) / 2.0  # should be ~0 (no quadratic term)
        linear = K_sec[mode_idx, mode_idx] * A if i == mode_idx else 0.0
        g_cubic = odd - linear
        projections[str(i)] = dict(g_plus=g_plus[i], g_minus=g_minus[i],
                                    odd_part=odd, even_part_check=even,
                                    linear_subtracted=linear, g_cubic=g_cubic)

    result = dict(probe_mode=mode_idx, u_over_t=u_over_t, A_scale=float(A),
                  t_static_plus_s=t1, t_static_minus_s=t2, projections=projections)
    log(f"  g_cubic(diagonal, i={mode_idx}) = {projections[str(mode_idx)]['g_cubic']:.6e}  "
        f"(even-part check: {projections[str(mode_idx)]['even_part_check']:.3e}, should be ~0)")
    return result


def main():
    log("=" * 70)
    log("OFF-DIAGONAL PILOT (reaction-force projection method, +-A stencil)")
    log("=" * 70)
    Phi, node_ids, freqs, fixed_nodes, tip_nodes = fv.load_cached_data()
    K_sec = np.load(os.path.join(ROM_DIR, "K_sec.npy"))

    results = []
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON, "r", encoding="utf-8") as f:
            results = json.load(f)
        log(f"Resuming: {len(results)} probes already completed")
    done = {r["probe_mode"] for r in results if "error" not in r}

    from ansys.mapdl.core import launch_mapdl
    mapdl = launch_mapdl(nproc=6, override=True, additional_switches='-smp', start_timeout=180)
    log(f"MAPDL {mapdl.version} launched.")

    try:
        for mode_idx in PROBE_MODES:
            if mode_idx in done:
                log(f"skip probe mode {mode_idx} (already done)")
                continue
            try:
                r = run_one_probe(mapdl, Phi, node_ids, fixed_nodes, tip_nodes, mode_idx, U_OVER_T, K_sec)
                results.append(r)
            except Exception as e:
                log(f"  PROBE FAILED (mode {mode_idx}): {e}")
                log(traceback.format_exc())
                results.append(dict(probe_mode=mode_idx, u_over_t=U_OVER_T, error=str(e)))
            with open(OUT_JSON, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
    finally:
        try:
            mapdl.exit()
        except Exception:
            pass
        log("MAPDL closed.")
    log("OFF-DIAGONAL PILOT DONE")


if __name__ == "__main__":
    main()
