# -*- coding: utf-8 -*-
"""Fit Lambda_kkkk for the 10 HF modes (windowed-extraction results), merge
with the 37 already-fit modes from tensor_fit_results_all47.json, and write
a single consolidated tensor_fit_results_FULL47.json covering all 47 modes.
"""
import numpy as np
import json
from fit_tensor_all47 import load_refs, fit_mode

K_sec, M_sec, K3_sec, K3_sec_idx, Phi_full, tip_mask, blade_t = load_refs()

with open("tensor_rebuild_results_hf.json", encoding="utf-8") as f:
    hf_cases = json.load(f)

HF_MODES = [40, 41, 42, 43, 44, 45, 46, 47, 48, 49]

hf_fits = {}
for mode_idx in HF_MODES:
    fit = fit_mode(mode_idx, hf_cases, K_sec, M_sec, Phi_full, tip_mask, blade_t, mac_min=0.80)
    j = K3_sec_idx.index(mode_idx)
    cached_Lambda = float(K3_sec[j][mode_idx, mode_idx])
    fit["cached_Lambda_original"] = cached_Lambda
    if "Lambda_fit" in fit:
        fit["ratio_cached_over_fit"] = cached_Lambda / fit["Lambda_fit"]
        print(f"mode {mode_idx:2d}: n={fit['n_points']} Lambda_fit={fit['Lambda_fit']:.4e} "
              f"R2={fit['fit_R2']:.5f} cached={cached_Lambda:.4e} "
              f"ratio={fit['ratio_cached_over_fit']:7.3f}  mac_range={fit['mac_range']}")
    else:
        print(f"mode {mode_idx:2d}: FAILED - {fit.get('error')}")
    hf_fits[mode_idx] = fit

with open("tensor_fit_results_all47.json", encoding="utf-8") as f:
    main_fits_raw = json.load(f)
main_fits = {int(k): v for k, v in main_fits_raw.items()}

merged = dict(main_fits)
merged.update(hf_fits)

n_ok = sum(1 for v in merged.values() if "Lambda_fit" in v)
n_fail = sum(1 for v in merged.values() if "Lambda_fit" not in v)
print(f"\nMerged: {len(merged)} modes total, {n_ok} fit successfully, {n_fail} failed")
for m, v in sorted(merged.items()):
    if "Lambda_fit" not in v:
        print(f"  STILL FAILED: mode {m} - {v.get('error')}")

with open("tensor_fit_results_FULL47.json", "w", encoding="utf-8") as f:
    json.dump({str(k): v for k, v in merged.items()}, f, indent=2)
print("wrote tensor_fit_results_FULL47.json")
