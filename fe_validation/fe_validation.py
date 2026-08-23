# -*- coding: utf-8 -*-
"""
Independent full-order nonlinear FE validation of the R-PINN cubic stiffness
tensor / backbone prediction.

Method
------
The cubic tensor K3 was calibrated from a SINGLE small perturbation at
u/t = 0.001 (0.1%) per mode (Section 3.2 of the paper). This script performs
a completely independent check: for each target mode, it applies a much
LARGER static displacement perturbation (u/t = 0.01, 0.02, 0.0265 -- 10x to
26x the calibration amplitude, spanning the paper's stated validity envelope)
directly to the full 75,807-DOF parent finite-element model (not the ROM),
using the mode shape extracted independently in Step 1 (Phi_all_modes.npy),
and extracts the ACTUAL tangent-stiffness natural frequency shift via a
prestressed modal restart. This is compared against the ROM-predicted
backbone (built entirely from the calibrated K3 tensor) at the SAME
amplitudes. Agreement (or disagreement) here is genuinely independent of
the AFT-HBM / R-PINN training loop -- it only shares the parent FE mesh.

Procedure per (mode, amplitude):
  1. Scale the full-order mode shape so the max nodal displacement magnitude
     equals u_over_t_target * blade_thickness.
  2. Static NLGEOM analysis: fix the hub nodes (true physical BC), then
     PRESCRIBE the scaled mode shape as a displacement field at every other
     node. Solve. This establishes a deformed, stressed equilibrium state
     along a pure single-mode direction.
  3. Remove (DDELE) the prescribed-displacement constraints (keep only the
     hub-fixed BC), then run a prestressed modal analysis (PSTRES,ON) from
     that deformed state. The structure is now free to vibrate about the
     perturbed configuration; PSTRES,ON carries the stress-stiffening
     contribution from step 2 into the eigenvalue problem.
  4. Identify the eigenfrequency closest to the target mode's linear value
     and record the shift.

Results are written incrementally to fe_validation_results.json so partial
progress survives if a later case fails.
"""
import numpy as np
import json
import os
import time
import traceback

ROM_DIR = r"F:\Ansys PINN\ROM_data"
MECH_DIR = r"F:\Ansys PINN\PINN work_files\dp0\SYS\MECH"
OUT_JSON = r"C:\Users\Ronin\AppData\Local\Temp\claude\C--Users-Ronin-PycharmProjects-Bladed-Disk-New-folder\cdb874a7-16b7-40e3-988a-a780788d9a9c\scratchpad\fe_validation_results.json"
LOG_FILE = r"C:\Users\Ronin\AppData\Local\Temp\claude\C--Users-Ronin-PycharmProjects-Bladed-Disk-New-folder\cdb874a7-16b7-40e3-988a-a780788d9a9c\scratchpad\fe_validation_log.txt"

BLADE_THICKNESS_M = 0.026368541322157892  # from blade_geometry.json

# Target modes: (full-FE / compact-basis index, physical mode label used in paper)
TARGET_MODES = [35, 34, 32]
# Amplitudes to probe (u/t). 0.002 = the actual ceiling of the training/dataset
# force range (most policy-relevant: is R-PINN's claimed operating envelope
# independently validated?). 0.01/0.02/0.0265 probe well beyond it, up to the
# paper's stated cubic-model validity envelope.
AMPLITUDES_BY_MODE = {
    35: [0.002, 0.01, 0.02, 0.0265],
    34: [0.002, 0.01],
    32: [0.002, 0.01],
}


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_cached_data():
    Phi = np.load(os.path.join(ROM_DIR, "Phi_all_modes.npy"))          # (n_nodes, 3, 72)
    node_ids = np.load(os.path.join(ROM_DIR, "mode_node_ids.npy"))      # (n_nodes,)
    freqs = np.load(os.path.join(ROM_DIR, "frequencies_all.npy"))       # (72,)
    fixed_nodes = np.load(os.path.join(ROM_DIR, "ns_fixed_nodes.npy"))  # (566,)
    # ns_bladetip_nodes.npy is only the REFERENCE sector's 21 tip nodes,
    # before replication to all 36 blades -- using it alone under-covers the
    # true max blade-tip displacement for any mode with amplitude on other
    # blades (e.g. every non-trivial nodal-diameter mode). Use the full
    # per-blade replicated map (36 x 21 = 756 nodes) instead.
    tip_map = np.load(os.path.join(ROM_DIR, "bladetip_per_blade_map.npy"), allow_pickle=True).item()
    tip_nodes = np.unique(np.concatenate([np.asarray(v) for v in tip_map.values()]))
    log(f"Loaded Phi {Phi.shape}, node_ids {node_ids.shape}, freqs {freqs.shape}, "
        f"fixed_nodes {fixed_nodes.shape}, tip_nodes {tip_nodes.shape} (all 36 blades)")
    return Phi, node_ids, freqs, fixed_nodes, tip_nodes


def scale_mode_shape(Phi, node_ids, tip_nodes, mode_idx, u_over_t_target, thickness_m):
    """Scale so the MAXIMUM BLADE-TIP displacement (paper's u/t definition:
    'the ratio of the maximum blade-tip displacement u to the blade
    thickness t') equals the target -- NOT the global max over all nodes,
    which can be dominated by a small local mesh feature unrelated to the
    physically meaningful tip amplitude."""
    shape = Phi[:, :, mode_idx]  # (n_nodes, 3), rows aligned with node_ids
    tip_set = set(int(x) for x in tip_nodes.tolist())
    tip_mask = np.array([int(nid) in tip_set for nid in node_ids.tolist()])
    if not tip_mask.any():
        raise RuntimeError("no tip nodes found in node_ids -- node ordering mismatch")
    mag = np.linalg.norm(shape, axis=1)
    max_tip_mag = mag[tip_mask].max()
    target_disp_m = u_over_t_target * thickness_m
    scale = target_disp_m / max_tip_mag
    scaled = shape * scale
    global_max_mag = mag.max()
    return scaled, scale, max_tip_mag, global_max_mag


def nsel_lines_for_nodes(nodes, additive=True):
    """APDL NSEL lines that correctly select an arbitrary, possibly
    non-contiguous, list of node IDs.

    IMPORTANT: NSEL's signature is NSEL,Type,Item,Comp,VMIN,VMAX,VINC,KABS
    -- it does NOT accept an arbitrary comma-separated list of discrete
    node IDs. `NSEL,A,NODE,,n1,n2,n3,...,n8` is silently reinterpreted as
    VMIN=n1, VMAX=n2, VINC=n3, KABS=n4 (extra values ignored), which
    almost never selects the intended nodes and can even error outright
    if n1>n2. This bit us for real: a per-blade material-reassignment
    script using that (wrong) pattern ran to completion with no visible
    error when executed via mapdl.input() on a written file (mapdl.input
    does not raise the way mapdl.run() does on a malformed command), so
    it looked successful while actually perturbing an arbitrary, mostly-
    wrong subset of each blade's true node set.

    Correct approach: sort the node IDs, merge them into maximal
    contiguous integer runs, and emit one NSEL,A,NODE,,vmin,vmax (the
    documented 2-value range form, VINC defaults to 1) per run. This is
    exact for every run (no silent misinterpretation) and cheap (a blade
    with mostly-contiguous node numbering collapses to O(1) lines).
    """
    ids = sorted(int(n) for n in nodes)
    lines = []
    op = "A" if additive else "S"
    i = 0
    n = len(ids)
    while i < n:
        j = i
        while j + 1 < n and ids[j+1] == ids[j] + 1:
            j += 1
        lines.append(f"NSEL,{op},NODE,,{ids[i]},{ids[j]}")
        op = "A"  # after the first line, always additive within this call
        i = j + 1
    return lines


def build_static_input(node_ids, fixed_nodes, scaled_shape, fname,
                        force_conv_tol=None, n_substeps=None):
    """Write an APDL command file: fix hub, prescribe mode-shape displacement
    at every other node, large-deflection static solve.

    force_conv_tol: if given, adds an explicit CNVTOL,F,,<tol>,2 on top of
    the default CNVTOL,U check. Needed for the off-diagonal reaction-force
    pilot -- the cubic signal there is ~1e-2 to 1e-3 of the linear reaction
    force, well inside the default force-residual noise floor, so the
    default tolerance silently accepts a converged-looking solution whose
    reaction forces still carry enough residual to swamp the cubic term.
    """
    fixed_set = set(int(x) for x in fixed_nodes.tolist())
    lines = []
    lines.append("/SOLU")
    lines.append("ANTYPE,STATIC")
    lines.append("NLGEOM,ON")
    lines.append(f"NSUBST,{n_substeps or 20},{(n_substeps or 20)*5},{n_substeps or 10}")
    lines.append("OUTRES,ALL,ALL")
    lines.append("AUTOTS,ON")
    lines.append("CNVTOL,U,,0.001,2")
    if force_conv_tol is not None:
        lines.append(f"CNVTOL,F,,{force_conv_tol:.3e},2")
    # true physical BC: hub fixed
    lines.append("NSEL,S,NODE,,ALL")
    for nid in sorted(fixed_set):
        lines.append(f"D,{nid},ALL,0")
    # perturbation: prescribe scaled mode shape at every other node
    n_applied = 0
    for i, nid in enumerate(node_ids.tolist()):
        nid = int(nid)
        if nid in fixed_set:
            continue
        ux, uy, uz = scaled_shape[i]
        lines.append(f"D,{nid},UX,{ux:.10e}")
        lines.append(f"D,{nid},UY,{uy:.10e}")
        lines.append(f"D,{nid},UZ,{uz:.10e}")
        n_applied += 1
    lines.append("ALLSEL,ALL")
    lines.append("SOLVE")
    lines.append("FINISH")
    with open(fname, "w") as f:
        f.write("\n".join(lines) + "\n")
    return n_applied


def build_modal_input(node_ids, fixed_nodes, fname, n_modes=42):
    """Linear-perturbation modal analysis restarted from the converged
    NLGEOM base state: remove the artificial perturbation-displacement
    constraints (keep only the hub-fixed BC) and extract the tangent-
    stiffness eigenfrequencies about that deformed configuration."""
    fixed_set = set(int(x) for x in fixed_nodes.tolist())
    lines = []
    lines.append("/SOLU")
    lines.append("ANTYPE,STATIC,RESTART,LAST,,PERTURB")
    lines.append("PERTURB,MODAL,,,ALLKEEP")
    lines.append("SOLVE,ELFORM")
    # BC changes (releasing the artificial perturbation-displacement DOFs)
    # must come AFTER SOLVE,ELFORM per ANSYS linear-perturbation procedure.
    for nid in sorted(set(int(x) for x in node_ids.tolist()) - fixed_set):
        lines.append(f"DDELE,{nid},ALL")
    lines.append("ALLSEL,ALL")
    lines.append(f"MODOPT,LANB,{n_modes}")
    lines.append(f"MXPAND,{n_modes}")
    lines.append("SOLVE")
    lines.append("FINISH")
    with open(fname, "w") as f:
        f.write("\n".join(lines) + "\n")


def run_one_case(mapdl, Phi, node_ids, freqs, fixed_nodes, tip_nodes, mode_idx, u_over_t):
    scaled_shape, scale, max_tip_mag, global_max_mag = scale_mode_shape(
        Phi, node_ids, tip_nodes, mode_idx, u_over_t, BLADE_THICKNESS_M)
    f_lin = float(freqs[mode_idx])
    log(f"--- mode {mode_idx}, u/t={u_over_t:.4f} (target TIP disp={u_over_t*BLADE_THICKNESS_M*1000:.4f} mm), "
        f"f_lin={f_lin:.4f} Hz, max_tip_mag={max_tip_mag:.6e}, global_max_mag={global_max_mag:.6e} "
        f"(ratio={global_max_mag/max_tip_mag:.3f}) ---")

    static_inp = rf"C:\Users\Ronin\AppData\Local\Temp\_fe_static_m{mode_idx}_{u_over_t:.4f}.inp"
    modal_inp = rf"C:\Users\Ronin\AppData\Local\Temp\_fe_modal_m{mode_idx}_{u_over_t:.4f}.inp"

    n_applied = build_static_input(node_ids, fixed_nodes, scaled_shape, static_inp)
    log(f"  static input written: {n_applied} perturbed nodes")

    # reload fresh model for a clean state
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
    mapdl.input(static_inp)
    t_static = time.time() - t0
    log(f"  static NLGEOM solve done in {t_static:.1f}s")

    build_modal_input(node_ids, fixed_nodes, modal_inp)
    t0 = time.time()
    mapdl.input(modal_inp)
    t_modal = time.time() - t0
    log(f"  prestressed modal solve done in {t_modal:.1f}s")

    # read resulting frequencies. A linear-perturbation modal analysis writes
    # its eigenfrequencies to a SEPARATE {jobname}.rstp file (not the base
    # analysis's .rst), so read that directly.
    from ansys.mapdl.reader import read_binary
    rstp_path = os.path.join(mapdl.directory, f"{mapdl.jobname}.rstp")
    if not os.path.exists(rstp_path):
        raise RuntimeError(f"expected perturbation results file not found: {rstp_path}")
    r = read_binary(rstp_path)
    freq_list = np.array(r.time_values, dtype=float)
    log(f"  extracted {len(freq_list)} frequencies: {freq_list}")
    if len(freq_list) == 0:
        raise RuntimeError("no frequencies extracted from modal solve")

    # The 1B family is a near-degenerate cluster (36 modes within ~2.7 Hz):
    # a perturbation this size can visibly reorder eigenvalues even though
    # the underlying eigenVECTORS barely rotate. Track the true match by
    # shape correlation (Modal Assurance Criterion) against the ORIGINAL
    # full-order mode-35/34/32 eigenvector, not by frequency rank or
    # proximity -- exactly the "cluster-aware MAC tracking" step3.py's own
    # docstring says the original calibration pipeline used.
    orig_shape = Phi[:, :, mode_idx]  # (n_nodes, 3), same node order as node_ids
    orig_vec = orig_shape.reshape(-1)
    orig_norm2 = float(np.dot(orig_vec, orig_vec))

    mac_values = []
    n_cluster_check = min(len(freq_list), 40)  # 1B cluster + a few beyond
    for i in range(n_cluster_check):
        rnum, disp = r.nodal_displacement(i)
        # disp is (n_result_nodes, 3) in the *result file's own* node order;
        # rnum gives the corresponding ANSYS node IDs -- reindex to match
        # Phi's node order (node_ids) so the dot product lines up per-node.
        node_to_row = {int(nid): k for k, nid in enumerate(rnum.tolist())}
        pert_shape = np.zeros_like(orig_shape)
        matched = 0
        for k, nid in enumerate(node_ids.tolist()):
            row = node_to_row.get(int(nid))
            if row is not None:
                pert_shape[k] = disp[row]
                matched += 1
        pert_vec = pert_shape.reshape(-1)
        num = float(np.dot(orig_vec, pert_vec)) ** 2
        den = orig_norm2 * float(np.dot(pert_vec, pert_vec))
        mac = num / den if den > 0 else 0.0
        mac_values.append(mac)

    mac_values = np.array(mac_values)
    idx_mac = int(np.argmax(mac_values))
    f_new_mac = float(freq_list[idx_mac])
    df_over_f_mac = 100.0 * (f_new_mac - f_lin) / f_lin

    # Cross-checks for the log (not the primary result)
    idx_closest = int(np.argmin(np.abs(freq_list - f_lin)))
    f_new_closest = float(freq_list[idx_closest])
    f_new_rank = float(freq_list[mode_idx]) if len(freq_list) > mode_idx else float("nan")

    result = dict(
        mode_idx=mode_idx, u_over_t=u_over_t, f_lin_Hz=f_lin,
        f_perturbed_Hz=f_new_mac, delta_f_over_f_pct=df_over_f_mac,
        mac_idx=idx_mac, mac_value=float(mac_values[idx_mac]),
        f_perturbed_closest_Hz=f_new_closest, closest_idx=idx_closest,
        f_perturbed_rank_Hz=f_new_rank,
        n_perturbed_nodes=n_applied,
        all_extracted_freqs=freq_list.tolist(),
        mac_values=mac_values.tolist(),
        t_static_s=t_static, t_modal_s=t_modal,
    )
    log(f"  RESULT (MAC-tracked, idx={idx_mac}, MAC={mac_values[idx_mac]:.4f}): "
        f"f_new={f_new_mac:.4f} Hz, Delta f/f = {df_over_f_mac:.4f}%")
    log(f"  cross-check: closest-freq idx={idx_closest} f={f_new_closest:.4f} Hz; "
        f"rank idx={mode_idx} f={f_new_rank:.4f} Hz")
    return result


def main():
    log("=" * 70)
    log("STARTING INDEPENDENT FULL-ORDER NONLINEAR FE VALIDATION")
    log("=" * 70)
    Phi, node_ids, freqs, fixed_nodes, tip_nodes = load_cached_data()

    results = []
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON, "r", encoding="utf-8") as f:
            results = json.load(f)
        log(f"Resuming: {len(results)} cases already completed")

    done_keys = {(r["mode_idx"], round(r["u_over_t"], 4)) for r in results}

    from ansys.mapdl.core import launch_mapdl
    log("Launching MAPDL...")
    mapdl = launch_mapdl(nproc=6, override=True, additional_switches='-smp',
                          start_timeout=180)
    log(f"MAPDL {mapdl.version} launched.")

    try:
        for mode_idx in TARGET_MODES:
            for u_over_t in AMPLITUDES_BY_MODE[mode_idx]:
                key = (mode_idx, round(u_over_t, 4))
                if key in done_keys:
                    log(f"skip mode {mode_idx} u/t={u_over_t} (already done)")
                    continue
                try:
                    r = run_one_case(mapdl, Phi, node_ids, freqs, fixed_nodes, tip_nodes, mode_idx, u_over_t)
                    results.append(r)
                except Exception as e:
                    log(f"  CASE FAILED: {e}")
                    log(traceback.format_exc())
                    results.append(dict(mode_idx=mode_idx, u_over_t=u_over_t, error=str(e)))
                # checkpoint after every case
                with open(OUT_JSON, "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=2)
    finally:
        try:
            mapdl.exit()
        except Exception:
            pass
        log("MAPDL closed.")

    log("=" * 70)
    log("ALL CASES DONE")
    log("=" * 70)


if __name__ == "__main__":
    main()
