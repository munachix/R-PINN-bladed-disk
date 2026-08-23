# -*- coding: utf-8 -*-
"""Quantify third-harmonic content in the real H={1,3} AFT-HBM solution
at each forced-response validation case, using the exact same amplitude
convention as forced_harmonic_campaign.py (tip_scale = max single-component
displacement over master_dofs, per step3.py's compute_eps_per_mode)."""
import numpy as np
from scipy import sparse
import json
from h13_single_mode_solve import solve_for_target_amp, LAMBDA_CORRECTED, BLADE_THICKNESS_M

ROM_DIR = r"F:\Ansys PINN\ROM_data"

CASES = [(35, 0.001), (35, 0.002), (34, 0.001), (32, 0.001)]


def main():
    K_sec = np.load(rf"{ROM_DIR}\K_sec.npy")
    M_sec = np.load(rf"{ROM_DIR}\M_sec.npy")
    C_sec = np.load(rf"{ROM_DIR}\C_sec.npy")
    T = sparse.load_npz(rf"{ROM_DIR}\T_pccms.npz").toarray()
    Phi_sec = np.load(rf"{ROM_DIR}\Phi_sec.npy")
    master_dofs = np.load(rf"{ROM_DIR}\master_dofs.npy")

    results = []
    for mode_idx, u_over_t in CASES:
        Kk = K_sec[mode_idx, mode_idx]
        Mk = M_sec[mode_idx, mode_idx]
        Ck = C_sec[mode_idx, mode_idx]
        Lambda = LAMBDA_CORRECTED[mode_idx]
        f_lin = float(np.sqrt(Kk / Mk) / (2 * np.pi))
        Omega = 2 * np.pi * f_lin

        v = T @ Phi_sec[:, mode_idx]
        tip_scale = float(np.max(np.abs(v[master_dofs])))
        A_target = (u_over_t * BLADE_THICKNESS_M) / tip_scale  # modal-coordinate amplitude

        res = solve_for_target_amp(Kk, Mk, Ck, Lambda, Omega, A_target)
        q1 = res['q1_mag']
        q3 = res['q3_mag']
        frac = q3 / q1 if q1 > 0 else float('nan')

        # geff describing-function estimate for comparison (what the single-
        # harmonic check used)
        geff = (1.0 / 6.0) * Lambda * (3.0 / 4.0) * A_target ** 2
        Keff_df = Kk + geff
        Zr = Keff_df - Mk * Omega ** 2
        Zi = Ck * Omega
        F0_describing_fn = abs(complex(Zr, Zi)) * A_target

        rec = dict(mode_idx=mode_idx, u_over_t=u_over_t, f_lin_Hz=f_lin,
                   tip_scale=tip_scale, A_target_modal=A_target,
                   F1_exact_H13=res['F1'], F0_describing_fn=F0_describing_fn,
                   ratio_F_exact_over_df=res['F1'] / F0_describing_fn,
                   q1_mag=q1, q3_mag=q3, q3_over_q1_fraction=frac,
                   converged=res['info']['converged'], iters=res['info']['iters'])
        results.append(rec)
        print(f"mode {mode_idx} u/t={u_over_t}: f_lin={f_lin:.3f}Hz  "
              f"F1(exact H13)={res['F1']:.6e}  F0(describing-fn)={F0_describing_fn:.6e}  "
              f"ratio={res['F1']/F0_describing_fn:.4f}  "
              f"|q3|/|q1|={frac*100:.3f}%  converged={res['info']['converged']}")

    with open("h13_single_mode_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nWrote h13_single_mode_results.json")


if __name__ == "__main__":
    main()
