# -*- coding: utf-8 -*-
"""Proper up-sweep / down-sweep AFT-HBM frequency continuation for mode 35,
using the real corrected tensor, at force levels reaching high enough
amplitude (within the paper's own 3% u/t validity envelope) to show the
genuine jump/fold, traced correctly in both sweep directions.
"""
import os, sys, json
sys.path.insert(0, r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision")
import numpy as np
import Step4 as S4

d = S4.load_all_step_data()
mode, EO = 35, 8
F_base = S4.build_eo_forcing(d, EO)
f_lin = float(d.freqs_sec[mode])
K, M, C = d.K_sec, d.M_sec, d.C_sec
K3_sec, K3_idx = d.K3_sec, d.K3_idx

LEVELS_UOT = [2.0e-4, 6.0e-4, 1.2e-3, 2.0e-3, 3.5e-3, 5.0e-3, 6.5e-3]
LABELS = ['L1', 'L4', 'L7', 'L10', 'ext-1', 'ext-2', 'ext-3']

results = {}
for uot, label in zip(LEVELS_UOT, LABELS):
    alpha = S4.calibrate_force_scale(d, mode, EO, F_base, uot)
    F_c = alpha * F_base
    F_cos, F_sin = F_c.real, -F_c.imag

    span_lo = f_lin * 0.985
    span_hi = f_lin * 1.06
    n_pts = 500
    freqs_up = np.linspace(span_lo, span_hi, n_pts)
    freqs_down = freqs_up[::-1]

    def sweep(freqs):
        X0 = None
        amp = np.zeros(len(freqs))
        for i, fq in enumerate(freqs):
            om = 2 * np.pi * fq
            X, info = S4.aft_hbm_solve_with_homotopy(K, M, C, K3_sec, K3_idx, om, F_cos, F_sin, X0=X0)
            Q1 = S4.hbm_to_complex(X, d.n_sec, S4.CONFIG['hbm_harmonics'])
            amp[i] = abs(Q1[mode]) * float(d.tip_scale[mode]) / d.blade_t
            if info['converged']:
                X0 = X
        return amp

    amp_up = sweep(freqs_up)
    amp_down = sweep(freqs_down)[::-1]  # re-flip to match freqs_up ordering

    results[label] = dict(
        uot=uot,
        freqs=freqs_up.tolist(),
        amp_up=amp_up.tolist(),
        amp_down=amp_down.tolist(),
    )
    peak_up = freqs_up[np.argmax(amp_up)]
    peak_down = freqs_up[np.argmax(amp_down)]
    print(f"{label}: uot={uot:.2e}  peak_amp_up={amp_up.max():.4e} at f={peak_up:.3f}  "
          f"peak_amp_down={amp_down.max():.4e} at f={peak_down:.3f}  "
          f"gap={'YES' if not np.allclose(amp_up, amp_down, rtol=0.05) else 'no'}")

out_path = os.path.join(
    r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision\fe_validation",
    "mode35_updown_fold.json")
json.dump(results, open(out_path, "w"), indent=2)
print("saved", out_path)
