# -*- coding: utf-8 -*-
"""Mode 49 showed an anomalous fit (ratio < 1, opposite direction from every
other mode, with MAC declining from 0.9997 to 0.9723 across the 0.0001-0.0003
amplitude sweep) -- consistent with contamination from its neighbour mode 48,
which has an exceptionally large cubic coefficient (Lambda ~1e17). Re-probe
mode 49 at smaller amplitudes to check whether the ratio converges back
toward the ~12-20x pattern every other mode shows (confirming contamination)
or stays anomalous (confirming genuinely different physics for this mode)."""
import sys, os, time, json, traceback
sys.path.insert(0, os.path.dirname(__file__))
import fe_validation as fv
from rebuild_tensor_hf_modes import run_one_case_windowed

OUT_JSON = os.path.join(os.path.dirname(__file__), "tensor_rebuild_mode49_verify.json")
LOG_FILE = os.path.join(os.path.dirname(__file__), "tensor_rebuild_mode49_verify_log.txt")
AMPLITUDES = [0.00002, 0.00004, 0.00006]


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    Phi, node_ids, freqs, fixed_nodes, tip_nodes = fv.load_cached_data()
    results = []
    from ansys.mapdl.core import launch_mapdl
    mapdl = launch_mapdl(nproc=6, override=True, additional_switches='-smp', start_timeout=180)
    log(f"MAPDL {mapdl.version} launched.")
    try:
        for u_over_t in AMPLITUDES:
            try:
                r = run_one_case_windowed(mapdl, Phi, node_ids, freqs, fixed_nodes, tip_nodes, 49, u_over_t)
                results.append(r)
            except Exception as e:
                log(f"FAILED: {e}")
                log(traceback.format_exc())
                results.append(dict(mode_idx=49, u_over_t=u_over_t, error=str(e)))
            with open(OUT_JSON, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
    finally:
        try:
            mapdl.exit()
        except Exception:
            pass
        log("MAPDL closed.")
    log("DONE")


if __name__ == "__main__":
    main()
