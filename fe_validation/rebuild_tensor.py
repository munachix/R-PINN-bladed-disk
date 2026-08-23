# -*- coding: utf-8 -*-
"""
Rebuild the cubic self-coupling coefficient (K3[k]_kk, i.e. Lambda_kkkk) for
the three R-PINN target modes from scratch, using the validated full-order
FE pipeline (fe_validation.py), independent of the lost "v7.1" extraction
script.

Method: measure Delta f/f at several CLEAN small amplitudes per mode (kept
inside the regime where MAC stays high, i.e. minimal cluster mode-mixing),
then fit Delta f/f = eta * (u/t)^2 by least squares (more robust than a
single point). Convert eta back to Lambda_kkkk via the same Jacobian
relation used in step3.py:  domega^2 = (1/2) * amp^2 * Lambda_kkkk / M_kk
(single-mode diagonal approximation, exact for pure single-mode motion,
which is what a clean high-MAC backbone measurement represents).
"""
import numpy as np
import json
import os
import time
import traceback

import sys
sys.path.insert(0, os.path.dirname(__file__))
import fe_validation as fv

from scipy import sparse

ROM_DIR = fv.ROM_DIR
OUT_JSON = os.path.join(os.path.dirname(__file__), "tensor_rebuild_results.json")
LOG_FILE = os.path.join(os.path.dirname(__file__), "tensor_rebuild_log.txt")

# Small, clean amplitudes per mode -- chosen to stay well inside the
# high-MAC regime demonstrated in the original 8-case sweep.
AMPLITUDES_BY_MODE = {
    34: [0.0002, 0.0003],
    32: [0.0002, 0.0003],
}


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    log("=" * 70)
    log("REBUILDING CUBIC SELF-COUPLING COEFFICIENTS (targeted, 3 modes)")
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

    try:
        for mode_idx, amps in AMPLITUDES_BY_MODE.items():
            for u_over_t in amps:
                key = (mode_idx, round(u_over_t, 6))
                if key in done_keys:
                    log(f"skip mode {mode_idx} u/t={u_over_t} (already done)")
                    continue
                try:
                    r = fv.run_one_case(mapdl, Phi, node_ids, freqs, fixed_nodes, tip_nodes,
                                         mode_idx, u_over_t)
                    results.append(r)
                except Exception as e:
                    log(f"  CASE FAILED: {e}")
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

    log("=" * 70)
    log("ALL TENSOR-REBUILD CASES DONE")
    log("=" * 70)


if __name__ == "__main__":
    main()
