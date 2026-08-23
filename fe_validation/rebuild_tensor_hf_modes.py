# -*- coding: utf-8 -*-
"""Rebuild modes 40-49 (the HF modes that failed in rebuild_tensor_all47.py)
using a FREQUENCY-WINDOWED modal extraction instead of extracting from 0 Hz.

Root cause of the failure: build_modal_input's default n_modes=42 extracts
the LOWEST 42 eigenmodes of the full 75,807-DOF model starting from 0 Hz.
The 50-mode "compact basis" is a SELECTED subset, not the raw eigenspectrum
-- there are far more than 42 real physical modes below ~2483 Hz, so the
extraction never reached modes 40-49's actual frequencies at all (confirmed:
MAC ~5e-5, Delta f/f ~ -75%, i.e. matched to unrelated low-frequency noise).

Fix: use MODOPT,LANB,NMODE,FREQB,FREQE to extract only modes within a window
around the target frequency, which finds the right mode (and its close
neighbours, needed for MAC-based tracking) directly.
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
OUT_JSON = os.path.join(os.path.dirname(__file__), "tensor_rebuild_results_hf.json")
LOG_FILE = os.path.join(os.path.dirname(__file__), "tensor_rebuild_hf_log.txt")

HF_MODES = [40, 41, 42, 43, 44, 45, 46, 47, 48, 49]
AMPLITUDES = [0.0001, 0.0002, 0.0003]
N_MODES_WINDOW = 20  # modes to extract within the frequency window


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def build_modal_input_windowed(node_ids, fixed_nodes, fname, freq_center, n_modes=N_MODES_WINDOW):
    """Same as fe_validation.build_modal_input but restricts the Lanczos
    extraction to a window around freq_center (Hz) instead of starting at 0."""
    fixed_set = set(int(x) for x in fixed_nodes.tolist())
    freqb = max(0.0, freq_center * 0.90)
    freqe = freq_center * 1.10
    lines = []
    lines.append("/SOLU")
    lines.append("ANTYPE,STATIC,RESTART,LAST,,PERTURB")
    lines.append("PERTURB,MODAL,,,ALLKEEP")
    lines.append("SOLVE,ELFORM")
    for nid in sorted(set(int(x) for x in node_ids.tolist()) - fixed_set):
        lines.append(f"DDELE,{nid},ALL")
    lines.append("ALLSEL,ALL")
    lines.append(f"MODOPT,LANB,{n_modes},{freqb:.4f},{freqe:.4f}")
    lines.append(f"MXPAND,{n_modes}")
    lines.append("SOLVE")
    lines.append("FINISH")
    with open(fname, "w") as f:
        f.write("\n".join(lines) + "\n")


def run_one_case_windowed(mapdl, Phi, node_ids, freqs, fixed_nodes, tip_nodes, mode_idx, u_over_t):
    scaled_shape, scale, max_tip_mag, global_max_mag = fv.scale_mode_shape(
        Phi, node_ids, tip_nodes, mode_idx, u_over_t, fv.BLADE_THICKNESS_M)
    f_lin = float(freqs[mode_idx])
    log(f"--- mode {mode_idx}, u/t={u_over_t:.4f}, f_lin={f_lin:.4f} Hz "
        f"(window {f_lin*0.90:.1f}-{f_lin*1.10:.1f} Hz) ---")

    static_inp = rf"C:\Users\Ronin\AppData\Local\Temp\_fehf_static_m{mode_idx}_{u_over_t:.4f}.inp"
    modal_inp = rf"C:\Users\Ronin\AppData\Local\Temp\_fehf_modal_m{mode_idx}_{u_over_t:.4f}.inp"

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

    build_modal_input_windowed(node_ids, fixed_nodes, modal_inp, f_lin)
    t0 = time.time()
    mapdl.input(modal_inp)
    t_modal = time.time() - t0

    from ansys.mapdl.reader import read_binary
    rstp_path = os.path.join(mapdl.directory, f"{mapdl.jobname}.rstp")
    if not os.path.exists(rstp_path):
        raise RuntimeError(f"expected perturbation results file not found: {rstp_path}")
    r = read_binary(rstp_path)
    freq_list = np.array(r.time_values, dtype=float)
    log(f"  extracted {len(freq_list)} frequencies in window: {freq_list}")
    if len(freq_list) == 0:
        raise RuntimeError("no frequencies extracted from windowed modal solve")

    orig_shape = Phi[:, :, mode_idx]
    orig_vec = orig_shape.reshape(-1)
    orig_norm2 = float(np.dot(orig_vec, orig_vec))

    mac_values = []
    for i in range(len(freq_list)):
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

    result = dict(
        mode_idx=mode_idx, u_over_t=u_over_t, f_lin_Hz=f_lin,
        f_perturbed_Hz=f_new_mac, delta_f_over_f_pct=df_over_f_mac,
        mac_idx=idx_mac, mac_value=float(mac_values[idx_mac]),
        n_perturbed_nodes=n_applied,
        all_extracted_freqs=freq_list.tolist(),
        mac_values=mac_values.tolist(),
        t_static_s=t_static, t_modal_s=t_modal, windowed=True,
    )
    log(f"  RESULT (MAC={mac_values[idx_mac]:.4f}): f_new={f_new_mac:.4f} Hz, "
        f"Delta f/f = {df_over_f_mac:.4f}%")
    return result


def main():
    log("=" * 70)
    log(f"REBUILDING HF MODES (windowed extraction): {HF_MODES}")
    log("=" * 70)
    Phi, node_ids, freqs, fixed_nodes, tip_nodes = fv.load_cached_data()

    results = []
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON, "r", encoding="utf-8") as f:
            results = json.load(f)
        log(f"Resuming: {len(results)} cases already completed")
    done_keys = {(r["mode_idx"], round(r["u_over_t"], 6)) for r in results if "error" not in r}

    from ansys.mapdl.core import launch_mapdl
    mapdl = launch_mapdl(nproc=6, override=True, additional_switches='-smp', start_timeout=180)
    log(f"MAPDL {mapdl.version} launched.")

    try:
        for mode_idx in HF_MODES:
            for u_over_t in AMPLITUDES:
                key = (mode_idx, round(u_over_t, 6))
                if key in done_keys:
                    continue
                try:
                    r = run_one_case_windowed(mapdl, Phi, node_ids, freqs, fixed_nodes, tip_nodes,
                                               mode_idx, u_over_t)
                    results.append(r)
                except Exception as e:
                    log(f"  CASE FAILED (mode {mode_idx}, u/t={u_over_t}): {e}")
                    log(traceback.format_exc())
                    results.append(dict(mode_idx=mode_idx, u_over_t=u_over_t, error=str(e)))
                with open(OUT_JSON, "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=2)
    finally:
        try:
            mapdl.exit()
        except Exception:
            pass
        log("MAPDL closed.")
    log("ALL HF-MODE CASES DONE")


if __name__ == "__main__":
    main()
