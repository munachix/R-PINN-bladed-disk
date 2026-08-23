# -*- coding: utf-8 -*-
"""Patch the cached cubic stiffness tensor with the independently-rebuilt,
FE-validated diagonal self-coupling coefficients for modes 35, 34, 32 --
the only three entries corrected and validated this session. Everything
else in the tensor (off-diagonal terms, the other 47 modes) is left
untouched, since only these three were independently rebuilt and checked
against full-order FE (see TENSOR_REBUILD_RESULTS.md).

Backs up the originals before writing (never overwrite without a backup).
Patches BOTH storage locations Step4.py/Step5.py can load from:
  - F:\\Ansys PINN\\ROM_data\\K3_sec.npy          (loose fallback)
  - F:\\Ansys PINN\\ROM_data\\secondary_bundle.npz (preferred bundle)
"""
import numpy as np
import shutil
import os
import time

ROM_DIR = r"F:\Ansys PINN\ROM_data"
LAMBDA_CORRECTED = {35: 2.1271e15, 34: 1.4020e15, 32: 6.1737e14}

BACKUP_DIR = os.path.join(ROM_DIR, f"pre_correction_backup_{time.strftime('%Y%m%d_%H%M%S')}")


def main():
    os.makedirs(BACKUP_DIR, exist_ok=True)

    npy_path = os.path.join(ROM_DIR, "K3_sec.npy")
    idx_path = os.path.join(ROM_DIR, "K3_sec_idx.npy")
    npz_path = os.path.join(ROM_DIR, "secondary_bundle.npz")

    shutil.copy2(npy_path, os.path.join(BACKUP_DIR, "K3_sec.npy"))
    shutil.copy2(idx_path, os.path.join(BACKUP_DIR, "K3_sec_idx.npy"))
    shutil.copy2(npz_path, os.path.join(BACKUP_DIR, "secondary_bundle.npz"))
    print(f"Backed up originals to {BACKUP_DIR}")

    # ---- patch loose K3_sec.npy ----
    K3_sec = np.load(npy_path)
    K3_idx = np.load(idx_path)
    print("\nBefore patch (loose .npy):")
    for mode, lam_new in LAMBDA_CORRECTED.items():
        k = list(K3_idx).index(mode)
        old = K3_sec[k, mode, mode]
        print(f"  mode {mode}: K3_sec[{k},{mode},{mode}] = {old:.6e}  (ratio to corrected: {old/lam_new:.3f}x)")

    for mode, lam_new in LAMBDA_CORRECTED.items():
        k = list(K3_idx).index(mode)
        K3_sec[k, mode, mode] = lam_new

    print("\nAfter patch (loose .npy):")
    for mode, lam_new in LAMBDA_CORRECTED.items():
        k = list(K3_idx).index(mode)
        print(f"  mode {mode}: K3_sec[{k},{mode},{mode}] = {K3_sec[k, mode, mode]:.6e}")

    np.save(npy_path, K3_sec)
    print(f"\nWrote patched {npy_path}")

    # ---- patch secondary_bundle.npz (preserve every other key exactly) ----
    d = dict(np.load(npz_path, allow_pickle=True))
    K3_sec_bundle = d["K3_sec"]
    K3_idx_bundle = d["K3_sec_idx"]
    assert np.array_equal(K3_idx_bundle, K3_idx), "bundle K3_sec_idx differs from loose K3_sec_idx.npy!"

    for mode, lam_new in LAMBDA_CORRECTED.items():
        k = list(K3_idx_bundle).index(mode)
        K3_sec_bundle[k, mode, mode] = lam_new

    d["K3_sec"] = K3_sec_bundle
    # provenance note, additive -- does not overwrite any existing field
    d["correction_note"] = (
        "2026-08-21: diagonal self-coupling terms for modes 35,34,32 replaced with "
        "independently FE-validated values (see TENSOR_REBUILD_RESULTS.md, "
        "FORCED_RESPONSE_VALIDATION.md). Original tensor was over-scaled ~12-14x on "
        "these 3 entries specifically. All other entries (off-diagonal terms, other "
        "47 modes) are UNCHANGED and NOT independently validated."
    )
    np.savez(npz_path, **d)
    print(f"Wrote patched {npz_path}")

    print("\nDone. To roll back: copy files from")
    print(f"  {BACKUP_DIR}")
    print(f"  back to {ROM_DIR}")


if __name__ == "__main__":
    main()
