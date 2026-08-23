# -*- coding: utf-8 -*-
"""Regenerate backbone_validation.json against the FULLY-corrected (all 50
modes) tensor, same approach as regenerate_backbone_validation.py but
extended from 3 modes to all 50."""
import sys
import os
import json

sys.path.insert(0, r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision")
import step3

with open("lambda_corrected_all50.json", encoding="utf-8") as f:
    LAMBDA_CORRECTED = {int(k): v for k, v in json.load(f).items()}


def main():
    step3.hdr("STEP 3 RERUN — FULL 50-MODE CORRECTED TENSOR (backbone_validation.json only, NO save_bundle)")
    d = step3.load_step2()
    d = step3.compute_eps_per_mode(d)
    d = step3.compute_all_perturbations(d)
    d = step3.project_to_secondary(d)

    idx3 = list(d['idx3'])
    print(f"\n  Patching in-memory K3_sec diagonal self-terms for all {len(LAMBDA_CORRECTED)} modes:")
    for mode, lam_new in sorted(LAMBDA_CORRECTED.items()):
        k = idx3.index(mode)
        old = d['K3_sec'][k, mode, mode]
        d['K3_sec'][k, mode, mode] = lam_new
        print(f"    mode {mode:2d}: {old:.4e} -> {lam_new:.4e}  (ratio {old/lam_new:6.3f}x)")

    d = step3.verify_cubic_definition(d)
    assert d['cubic_verification']['all_passed'], "cubic-tensor structural identities FAILED after patch!"
    print("\n  Structural identities (V1-V4) still pass after patch.")

    d = step3.validate(d)   # writes backbone_validation.json with the CORRECTED numbers

    print("\n  Deliberately SKIPPING save_bundle(d).")
    print("\n  DONE. backbone_validation.json now reflects the corrected tensor for ALL 50 modes.")


if __name__ == "__main__":
    main()
