# -*- coding: utf-8 -*-
"""Off-diagonal cubic-tensor pilot v2: fixes the measurement-precision
limit found in offdiag_pilot.py.

Root cause diagnosed in that run: the default force-residual convergence
tolerance is loose relative to the cubic signal (cubic force ~1e-3 to 1e-2
of the linear reaction force at u/t=3e-4), so the "converged" reaction
forces still carried noise 15-20x larger than the true cubic term even
though the even-part (quadratic) cancellation worked perfectly (~1e-7).

Two changes, both cheap:
  1. Explicit CNVTOL,F tight force-residual tolerance (was implicit/default).
  2. Larger probe amplitude: u/t = 1.2e-3 (4x offdiag_pilot.py's 3e-4).
     Cubic signal scales as A^3, so 4x amplitude -> 64x signal, while
     staying well inside the already-validated cubic-scaling regime
     (backbone data confirms clean A^3 scaling out to u/t ~ 2.65%).

Same physics/method as offdiag_pilot.py otherwise -- see that file's
docstring for the derivation (g_i(A e_p) = (1/6) A^3 K3[p]_ip from Step3's
own force formula, signed +-A stencil to cancel even-order terms).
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
OUT_JSON = os.path.join(os.path.dirname(__file__), "offdiag_pilot_mode35_v4_halfamp_results.json")
LOG_FILE = os.path.join(os.path.dirname(__file__), "offdiag_pilot_mode35_v4_halfamp_log.txt")

# Mode-35-only outlier investigation: v2 got modes 34/32 to cross-validate
# to within 1.6%/11.2% of the already-trusted diagonal value, but mode 35
# itself was 53% off. Testing whether 2x more amplitude (8x the original
# offdiag_pilot.py baseline, giving 8x more probe distance -> cubic signal
# scales as A^3 so ~8x more SNR margin than v2's already-tight setup) and
# an even tighter force-residual tolerance narrows the gap (a precision/
# SNR explanation) or leaves it unchanged (a genuine mode-35-specific
# effect, e.g. contamination from its position in the tightly-packed
# cluster).
PROBE_MODES = [35]
PROJECT_ONTO = [35]  # only need the diagonal cross-check this time
U_OVER_T = 0.0006          # 2x offdiag_pilot.py's 0.0003 (half v2's 0.0012), a THIRD independent point to validate the cubic+quintic 2-term fit rather than trust a 2-point exact match
FORCE_CONV_TOL = 1e-9      # tighter than v2's 1e-8


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _solve_and_project(mapdl, Phi, node_ids, fixed_nodes, mode_idx, sign, scale, tag):
    scaled_shape = Phi[:, :, mode_idx] * (sign * scale)
    static_inp = rf"C:\Users\Ronin\AppData\Local\Temp\_offdiag2_static_{tag}.inp"
    n_applied = fv.build_static_input(node_ids, fixed_nodes, scaled_shape, static_inp,
                                       force_conv_tol=FORCE_CONV_TOL, n_substeps=30)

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
            # SIGN FIX: F_internal = +F_reaction (not -F_reaction) for this
            # fully displacement-controlled (D-constrained everywhere)
            # problem -- confirmed by cross-checking the diagonal recovery
            # against the already-validated K3_sec[mode,mode,mode]: the old
            # -F_reaction convention gave the opposite sign and ~20x
            # magnitude error; +F_reaction gives the right sign and ~1.5x.
            g_i += ux * fx + uy * fy + uz * fz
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

    projections = {}
    for i in PROJECT_ONTO:
        odd = (g_plus[i] - g_minus[i]) / 2.0
        even = (g_plus[i] + g_minus[i]) / 2.0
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
    log("OFF-DIAGONAL PILOT mode-35-outlier v3 (8x amplitude, tighter CNVTOL,F)")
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
    log("OFF-DIAGONAL PILOT mode-35-outlier v3 DONE")


if __name__ == "__main__":
    main()
