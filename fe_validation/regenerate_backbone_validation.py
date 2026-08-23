# -*- coding: utf-8 -*-
"""Regenerate backbone_validation.json against the CORRECTED tensor,
WITHOUT re-deriving K3_sec from the raw (still over-scaled) v7.1 FD cache
and WITHOUT overwriting the already-patched K3_sec.npy/secondary_bundle.npz.

Why not just `python step3.py`: step3.py's own `project_to_secondary()`
reconstructs K3_sec fresh from the raw FD cache every time it runs -- it
does NOT read the patched K3_sec.npy from disk. And step3.py's `__main__`
block ends with `save_bundle(d)`, which would OVERWRITE the patched
K3_sec.npy/secondary_bundle.npz with the freshly-rederived (still
over-scaled) tensor, silently destroying the correction. So this script
reuses step3.py's own validated functions directly, patches the in-memory
K3_sec the same way patch_tensor.py patched the on-disk copy, runs the
verification + backbone/validate steps, and DELIBERATELY skips save_bundle.
"""
import sys
import os

sys.path.insert(0, r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision")
import step3

LAMBDA_CORRECTED = {35: 2.1271e15, 34: 1.4020e15, 32: 6.1737e14}


def main():
    step3.hdr("STEP 3 RERUN — CORRECTED TENSOR (backbone_validation.json only, NO save_bundle)")
    d = step3.load_step2()
    d = step3.compute_eps_per_mode(d)
    d = step3.compute_all_perturbations(d)
    d = step3.project_to_secondary(d)

    idx3 = list(d['idx3'])
    print("\n  Patching in-memory K3_sec diagonal self-terms (same values as patch_tensor.py):")
    for mode, lam_new in LAMBDA_CORRECTED.items():
        k = idx3.index(mode)
        old = d['K3_sec'][k, mode, mode]
        d['K3_sec'][k, mode, mode] = lam_new
        print(f"    mode {mode}: {old:.6e} -> {lam_new:.6e}  (ratio {old/lam_new:.3f}x)")

    d = step3.verify_cubic_definition(d)
    assert d['cubic_verification']['all_passed'], "cubic-tensor structural identities FAILED after patch!"
    print("\n  Structural identities (V1-V4) still pass after patch (expected -- patch only "
          "changes 3 diagonal magnitudes, not tensor structure).")

    d = step3.validate(d)   # writes backbone_validation.json with the CORRECTED numbers

    print("\n  Deliberately SKIPPING save_bundle(d) -- would overwrite the already-patched "
          "K3_sec.npy / secondary_bundle.npz with the uncorrected re-derived tensor.")
    print("\n  DONE. backbone_validation.json now reflects the corrected tensor for modes 35/34/32.")


if __name__ == "__main__":
    main()
