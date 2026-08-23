# -*- coding: utf-8 -*-
"""Patch the cached cubic stiffness tensor's diagonal self-coupling terms
for all 47 newly-rebuilt modes (extending the earlier 3-mode patch to the
full 50-mode compact basis). Backs up the current (3-mode-corrected) state
first -- this is patch #2, on top of patch #1 (modes 35, 34, 32)."""
import numpy as np
import json
import shutil
import os
import time

ROM_DIR = r"F:\Ansys PINN\ROM_data"
BACKUP_DIR = os.path.join(ROM_DIR, f"pre_47mode_correction_backup_{time.strftime('%Y%m%d_%H%M%S')}")


def main():
    with open("tensor_fit_results_FULL47.json", encoding="utf-8") as f:
        fits = json.load(f)

    corrections = {}
    for mode_str, fit in fits.items():
        if "Lambda_fit" in fit:
            corrections[int(mode_str)] = fit["Lambda_fit"]
    print(f"{len(corrections)} modes to patch: {sorted(corrections.keys())}")

    os.makedirs(BACKUP_DIR, exist_ok=True)
    npy_path = os.path.join(ROM_DIR, "K3_sec.npy")
    idx_path = os.path.join(ROM_DIR, "K3_sec_idx.npy")
    npz_path = os.path.join(ROM_DIR, "secondary_bundle.npz")
    shutil.copy2(npy_path, os.path.join(BACKUP_DIR, "K3_sec.npy"))
    shutil.copy2(idx_path, os.path.join(BACKUP_DIR, "K3_sec_idx.npy"))
    shutil.copy2(npz_path, os.path.join(BACKUP_DIR, "secondary_bundle.npz"))
    print(f"Backed up current state to {BACKUP_DIR}")

    K3_sec = np.load(npy_path)
    K3_idx = np.load(idx_path)

    print("\nBefore patch:")
    for mode, lam_new in sorted(corrections.items()):
        k = list(K3_idx).index(mode)
        old = K3_sec[k, mode, mode]
        print(f"  mode {mode:2d}: {old:.4e} -> {lam_new:.4e}  (ratio {old/lam_new:6.3f}x)")

    for mode, lam_new in corrections.items():
        k = list(K3_idx).index(mode)
        K3_sec[k, mode, mode] = lam_new

    np.save(npy_path, K3_sec)
    print(f"\nWrote patched {npy_path}")

    d = dict(np.load(npz_path, allow_pickle=True))
    K3_sec_bundle = d["K3_sec"]
    K3_idx_bundle = d["K3_sec_idx"]
    assert np.array_equal(K3_idx_bundle, K3_idx)
    for mode, lam_new in corrections.items():
        k = list(K3_idx_bundle).index(mode)
        K3_sec_bundle[k, mode, mode] = lam_new
    d["K3_sec"] = K3_sec_bundle
    d["correction_note_2"] = (
        "2026-08-22: extended diagonal self-coupling correction from 3 modes (35,34,32) to all "
        "50 modes of the compact basis (47 additional modes independently FE-rederived via the "
        "same validated frequency-shift method; modes 40-49 required a frequency-windowed modal "
        "extraction, see rebuild_tensor_hf_modes.py). Note: mode 49 was found UNDER-scaled by the "
        "original tensor (ratio ~0.32, opposite direction from every other mode), confirmed "
        "reproducible at two independent amplitude ranges -- not a data-quality artifact. "
        "Off-diagonal (cross-mode) tensor entries remain uncorrected; see offdiag_pilot.py / "
        "OFFDIAG_PILOT_FINDINGS.md for a bounded independent characterization of those."
    )
    np.savez(npz_path, **d)
    print(f"Wrote patched {npz_path}")
    print(f"\nDone. All 50 modes now have independently FE-validated diagonal coefficients "
          f"(3 from the original session + {len(corrections)} from this pass).")
    print(f"To roll back this specific pass: copy files from {BACKUP_DIR} back to {ROM_DIR}")


if __name__ == "__main__":
    main()
