# -*- coding: utf-8 -*-
"""Point 1 (independent full-order nonlinear FE validation) -- mistuned case.

Everything validated so far this session (diagonal tensor rebuild, off-
diagonal pilot) used the TUNED full-order model. The editor's actual
concern is broader: every number in the paper, tuned or mistuned, comes
from the same ROM + AFT-HBM machinery. This script breaks that circularity
for the mistuned case specifically, using the SAME proven method already
used for the tuned backbone validation (static NLGEOM sweep + PERTURB,MODAL
restart + MAC-tracked frequency extraction -- see fe_validation.run_one_case)
but starting from a genuinely MISTUNED full-order model, built by scaling
each blade's material properties.

Mistuning model, matched exactly to Step4.assemble_mistuned_matrices'
own convention (K_mis = K_sec + sum_b delta_b * dKb_sec, with dKb_sec
already carrying a k_scale=3 / m_scale=1 factor per the t^3-bending /
t-linear-mass sensitivity) -- i.e. a FIRST-ORDER linearization, not the
exact geometric (1+delta)^3 relationship. To make this an apples-to-apples
test of the ROM's own linearized mistuning ansatz (rather than conflating
mistuning-model error with cubic-tensor error), the full-order model here
applies the SAME linearization: blade b's Young's modulus is scaled by
(1 + 3*delta_b) and density by (1 + delta_b).

Output: a genuine full-order (75,807 DOF) mistuned nonlinear backbone
point (u/t, Delta_f/f) for a real held-out Stage-4 test condition,
directly comparable to (a) the ROM+K3_sec prediction for the identical
pattern and (b) the R-PINN prediction at the identical row.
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
OUT_JSON = os.path.join(os.path.dirname(__file__), "point1_mistuned_backbone_results.json")
LOG_FILE = os.path.join(os.path.dirname(__file__), "point1_mistuned_backbone_log.txt")

PROBE_MODE = 35          # headline mode used throughout the paper
PATTERN_ID = 103         # real held-out Stage-4 test pattern (post split-fix)
BASE_MAT_ID = 1          # confirmed from ds.dat: single shared material
K_SCALE = 3.0            # matches Step4.build_per_blade_sensitivities
M_SCALE = 1.0
U_OVER_T_LIST = [0.0006, 0.0012, 0.0019]  # brackets the real test row's u/t=0.00193


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_pattern(pattern_id):
    import h5py
    h5_path = os.path.join(ROM_DIR, "step4", "step4_rpinn_dataset.h5")
    with h5py.File(h5_path, "r") as f:
        patterns = f["mistuning"]["patterns"][:]
    return patterns[pattern_id]


def build_mistuning_prep_input(fname, delta, blade_node_lists, base_mat_id=BASE_MAT_ID):
    """APDL snippet: for every blade with |delta_b|>1e-9, duplicate the base
    material scaled per the linearized (3*delta, delta) convention and
    reassign that blade's elements to it. Assumes /PREP7 is already active
    and the base model is already loaded (this is INPUT before any static
    solve)."""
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
        lines.extend(fv.nsel_lines_for_nodes(nodes, additive=True))
        lines.append("ESLN,S,0")
        lines.append(f"EMODIF,ALL,MAT,{new_mat}")
    lines.append("ALLSEL,ALL")
    with open(fname, "w") as f:
        f.write("\n".join(lines) + "\n")
    return fname


def run_one_mistuned_case(mapdl, Phi, node_ids, freqs, fixed_nodes, tip_nodes,
                          mode_idx, u_over_t, delta, blade_node_lists):
    scaled_shape, scale, max_tip_mag, global_max_mag = fv.scale_mode_shape(
        Phi, node_ids, tip_nodes, mode_idx, u_over_t, fv.BLADE_THICKNESS_M)
    f_lin = float(freqs[mode_idx])
    log(f"--- MISTUNED mode {mode_idx}, pattern {PATTERN_ID}, u/t={u_over_t:.4f}, f_lin={f_lin:.4f} Hz ---")

    mistune_inp = rf"C:\Users\Ronin\AppData\Local\Temp\_p1_mistune_prep.inp"
    static_inp = rf"C:\Users\Ronin\AppData\Local\Temp\_p1_static_m{mode_idx}_{u_over_t:.4f}.inp"
    modal_inp = rf"C:\Users\Ronin\AppData\Local\Temp\_p1_modal_m{mode_idx}_{u_over_t:.4f}.inp"

    build_mistuning_prep_input(mistune_inp, delta, blade_node_lists)
    n_applied = fv.build_static_input(node_ids, fixed_nodes, scaled_shape, static_inp,
                                       force_conv_tol=1e-7, n_substeps=25)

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
    mapdl.input(mistune_inp)
    t_mistune = time.time() - t0
    log(f"  mistuning material setup done in {t_mistune:.1f}s")

    # Verification (the whole reason this exists: a prior NSEL bug silently
    # perturbed the wrong/partial node sets with no visible error). Compare
    # the actual number of elements reassigned to a mistuned material ID
    # against the expected total from the Python-side node lists.
    n_nonzero_blades = int(np.sum(np.abs(delta) > 1e-9))
    mapdl.allsel()
    mapdl.esel('S', 'MAT', '', 1000, 1035)
    n_reassigned = int(mapdl.get_value('ELEM', '', 'COUNT'))
    mapdl.allsel()
    log(f"  VERIFY: {n_reassigned} elements reassigned to mistuned materials "
        f"across {n_nonzero_blades} perturbed blades "
        f"({n_reassigned/max(n_nonzero_blades,1):.1f} elem/blade avg)")
    if n_reassigned < 100 * n_nonzero_blades:
        raise RuntimeError(
            f"mistuning element reassignment looks wrong: only {n_reassigned} "
            f"elements reassigned for {n_nonzero_blades} blades -- expected "
            f"several hundred per blade. Aborting rather than solving a "
            f"wrongly-mistuned model.")

    t0 = time.time()
    mapdl.input(static_inp)
    t_static = time.time() - t0
    log(f"  static NLGEOM solve done in {t_static:.1f}s")

    fv.build_modal_input(node_ids, fixed_nodes, modal_inp)
    t0 = time.time()
    mapdl.input(modal_inp)
    t_modal = time.time() - t0
    log(f"  prestressed modal solve done in {t_modal:.1f}s")

    from ansys.mapdl.reader import read_binary
    rstp_path = os.path.join(mapdl.directory, f"{mapdl.jobname}.rstp")
    if not os.path.exists(rstp_path):
        raise RuntimeError(f"expected perturbation results file not found: {rstp_path}")
    r = read_binary(rstp_path)
    freq_list = np.array(r.time_values, dtype=float)
    if len(freq_list) == 0:
        raise RuntimeError("no frequencies extracted from modal solve")

    orig_shape = Phi[:, :, mode_idx]
    orig_vec = orig_shape.reshape(-1)
    orig_norm2 = float(np.dot(orig_vec, orig_vec))
    mac_values = []
    n_cluster_check = min(len(freq_list), 40)
    for i in range(n_cluster_check):
        rnum, disp = r.nodal_displacement(i)
        node_to_row = {int(nid): k for k, nid in enumerate(rnum.tolist())}
        pert_shape = np.zeros_like(orig_shape)
        for k, nid in enumerate(node_ids.tolist()):
            row = node_to_row.get(int(nid))
            if row is not None:
                pert_shape[k] = disp[row]
        pert_vec = pert_shape.reshape(-1)
        num = float(np.dot(orig_vec, pert_vec)) ** 2
        den = orig_norm2 * float(np.dot(pert_vec, pert_vec))
        mac_values.append(num / den if den > 0 else 0.0)
    mac_values = np.array(mac_values)
    idx_mac = int(np.argmax(mac_values))
    f_new_mac = float(freq_list[idx_mac])
    df_over_f_mac = 100.0 * (f_new_mac - f_lin) / f_lin

    result = dict(mode_idx=mode_idx, pattern_id=PATTERN_ID, u_over_t=u_over_t,
                  f_lin_Hz=f_lin, f_perturbed_Hz=f_new_mac, delta_f_over_f_pct=df_over_f_mac,
                  mac_idx=idx_mac, mac_value=float(mac_values[idx_mac]),
                  n_perturbed_nodes=n_applied,
                  t_mistune_s=t_mistune, t_static_s=t_static, t_modal_s=t_modal)
    log(f"  RESULT: f_new={f_new_mac:.4f} Hz (MAC={mac_values[idx_mac]:.4f}), "
        f"Delta f/f = {df_over_f_mac:.4f}%")
    return result


def main():
    log("=" * 70)
    log("POINT 1 -- FULL-ORDER MISTUNED BACKBONE VALIDATION")
    log(f"mode={PROBE_MODE}  pattern={PATTERN_ID}")
    log("=" * 70)
    Phi, node_ids, freqs, fixed_nodes, tip_nodes = fv.load_cached_data()
    delta = load_pattern(PATTERN_ID)
    log(f"pattern {PATTERN_ID} delta stats: min={delta.min():.4f} max={delta.max():.4f} "
        f"n_nonzero={np.sum(np.abs(delta) > 1e-9)}")

    blade_node_lists = []
    for b in range(36):
        p = os.path.join(ROM_DIR, f"blade_blade{b}_nodes.npy")
        blade_node_lists.append(np.load(p))

    results = []
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON, "r", encoding="utf-8") as f:
            results = json.load(f)
        log(f"Resuming: {len(results)} points already completed")
    done = {round(r["u_over_t"], 6) for r in results if "error" not in r}

    from ansys.mapdl.core import launch_mapdl
    mapdl = launch_mapdl(nproc=6, override=True, additional_switches='-smp', start_timeout=180)
    log(f"MAPDL {mapdl.version} launched.")

    try:
        for u_over_t in U_OVER_T_LIST:
            if round(u_over_t, 6) in done:
                log(f"skip u/t={u_over_t} (already done)")
                continue
            try:
                r = run_one_mistuned_case(mapdl, Phi, node_ids, freqs, fixed_nodes, tip_nodes,
                                          PROBE_MODE, u_over_t, delta, blade_node_lists)
                results.append(r)
            except Exception as e:
                log(f"  POINT FAILED (u/t={u_over_t}): {e}")
                log(traceback.format_exc())
                results.append(dict(u_over_t=u_over_t, error=str(e)))
            with open(OUT_JSON, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
    finally:
        try:
            mapdl.exit()
        except Exception:
            pass
        log("MAPDL closed.")
    log("POINT 1 MISTUNED BACKBONE DONE")


if __name__ == "__main__":
    main()
