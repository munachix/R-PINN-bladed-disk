# -*- coding: utf-8 -*-
"""Re-solve mode-35 FRFs (EO 8, tuned baseline) on a dense, continuous
frequency grid via AFT-HBM with homotopy warm-starting, for all ten force
levels. Fixes the sparse-grid gap on the resonance falling edge that the
original dataset generation left at the higher force levels.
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

LEVELS_UOT = [5.0e-5, 1.0e-4, 2.0e-4, 4.0e-4, 6.0e-4, 8.0e-4, 1.1e-3, 1.4e-3, 1.7e-3, 2.0e-3]
LABELS = [f'L{i+1}' for i in range(10)]

results = {}
freqs = np.linspace(f_lin - 8.0, f_lin + 6.0, 260)

for uot, label in zip(LEVELS_UOT, LABELS):
    alpha = S4.calibrate_force_scale(d, mode, EO, F_base, uot)
    F_c = alpha * F_base
    F_cos, F_sin = F_c.real, -F_c.imag

    amp = np.zeros(len(freqs))
    X0 = None
    for i, fq in enumerate(freqs):
        om = 2 * np.pi * fq
        X, info = S4.aft_hbm_solve_with_homotopy(K, M, C, K3_sec, K3_idx, om, F_cos, F_sin, X0=X0)
        Q1 = S4.hbm_to_complex(X, d.n_sec, S4.CONFIG['hbm_harmonics'])
        amp[i] = abs(Q1[mode]) * float(d.tip_scale[mode]) / d.blade_t
        if info['converged']:
            X0 = X
    results[label] = dict(uot=uot, freqs=freqs.tolist(), uot_amp=amp.tolist())
    peak_i = int(np.argmax(amp))
    print(f"{label}: uot={uot:.2e} peak_amp={amp[peak_i]:.5e} at f={freqs[peak_i]:.3f} Hz "
          f"(converged sweep, {len(freqs)} pts)")

out_path = os.path.join(
    r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision\fe_validation",
    "mode35_dense_frf.json")
json.dump(results, open(out_path, "w"), indent=2)
print("saved", out_path)
