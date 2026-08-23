# -*- coding: utf-8 -*-
"""
Extend the independent FE re-derivation of the cubic self-coupling
coefficient (K3[k]_kkk = Lambda_kkkk) from the 3 already-validated target
modes (35, 34, 32) to the remaining 47 modes of the 50-mode compact basis.

Reuses the exact same validated methodology as rebuild_tensor.py /
fe_validation.py: prescribe the mode-k shape at 3 small, conservative
amplitudes (u/t = 0.0001, 0.0002, 0.0003 -- confirmed to keep MAC > 0.99
even for the most cluster-sensitive of the 3 already-tested modes), do a
static NLGEOM + prestressed-modal restart, MAC-track the true perturbed
frequency (handles cluster mode-veering for the 36-mode 1B family and the
near-degenerate HF pairs alike), and record Delta f/f per case.

Checkpointed: safe to interrupt and resume (skips completed cases).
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
OUT_JSON = os.path.join(os.path.dirname(__file__), "tensor_rebuild_results_all47.json")
LOG_FILE = os.path.join(os.path.dirname(__file__), "tensor_rebuild_all47_log.txt")

ALREADY_DONE_MODES = {35, 34, 32}
ALL_MODES = [m for m in range(50) if m not in ALREADY_DONE_MODES]
AMPLITUDES = [0.0001, 0.0002, 0.0003]


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    log("=" * 70)
    log(f"REBUILDING CUBIC SELF-COUPLING COEFFICIENTS ({len(ALL_MODES)} modes x "
        f"{len(AMPLITUDES)} amplitudes = {len(ALL_MODES) * len(AMPLITUDES)} cases)")
    log("=" * 70)
    Phi, node_ids, freqs, fixed_nodes, tip_nodes = fv.load_cached_data()

    results = []
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON, "r", encoding="utf-8") as f:
            results = json.load(f)
        log(f"Resuming: {len(results)} cases already completed")
    done_keys = {(r["mode_idx"], round(r["u_over_t"], 6)) for r in results if "error" not in r}

    from ansys.mapdl.core import launch_mapdl
    log("Launching MAPDL...")
    mapdl = launch_mapdl(nproc=6, override=True, additional_switches='-smp', start_timeout=180)
    log(f"MAPDL {mapdl.version} launched.")

    n_total = len(ALL_MODES) * len(AMPLITUDES)
    n_done_this_run = 0
    t_start = time.time()
    try:
        for mode_idx in ALL_MODES:
            for u_over_t in AMPLITUDES:
                key = (mode_idx, round(u_over_t, 6))
                if key in done_keys:
                    continue
                try:
                    r = fv.run_one_case(mapdl, Phi, node_ids, freqs, fixed_nodes, tip_nodes,
                                         mode_idx, u_over_t)
                    results.append(r)
                except Exception as e:
                    log(f"  CASE FAILED (mode {mode_idx}, u/t={u_over_t}): {e}")
                    log(traceback.format_exc())
                    results.append(dict(mode_idx=mode_idx, u_over_t=u_over_t, error=str(e)))
                with open(OUT_JSON, "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=2)
                n_done_this_run += 1
                elapsed = time.time() - t_start
                rate = elapsed / n_done_this_run
                remaining = n_total - len(done_keys) - n_done_this_run
                log(f"  progress: {len(done_keys) + n_done_this_run}/{n_total} cases done "
                    f"(this run: {n_done_this_run}, rate={rate:.1f}s/case, "
                    f"eta={remaining * rate / 60:.1f} min)")
    finally:
        try:
            mapdl.exit()
        except Exception:
            pass
        log("MAPDL closed.")

    log("=" * 70)
    log("ALL 47-MODE TENSOR-REBUILD CASES DONE")
    log("=" * 70)


if __name__ == "__main__":
    main()
