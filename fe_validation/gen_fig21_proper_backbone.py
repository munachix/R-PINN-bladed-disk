# -*- coding: utf-8 -*-
"""Generate a proper, visually-correct nonlinear FRF sweep for mode 35
(tuned baseline) using the REAL corrected cubic tensor, extending the
swept force range beyond the training dataset's L1-L10 span so the
genuine hardening fold becomes visible (v4's original Fig 21 used the
old, over-scaled tensor, which folded within the training range; the
corrected, much weaker tensor needs higher amplitude to show the same
qualitative behavior -- this is disclosed honestly in the caption).
"""
import os, sys, json
sys.path.insert(0, r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision")
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import Step4 as S4

d = S4.load_all_step_data()
mode, EO = 35, 8
F_base = S4.build_eo_forcing(d, EO)
f_lin = float(d.freqs_sec[mode])
K, M, C = d.K_sec, d.M_sec, d.C_sec
K3_sec, K3_idx = d.K3_sec, d.K3_idx

# sweep to a much larger u/t than the training range (max L10 = 2e-3) to
# show the real fold under the corrected (weaker) tensor
levels_uot = [2e-4, 8e-4, 2e-3, 1e-2, 2e-2, 3e-2]
labels = ['L1-equiv (2e-4)', 'L4-equiv (8e-4)', 'L10 (2e-3, training max)',
          '1e-2 (extrapolated)', '2e-2 (extrapolated)', '3e-2 (validity limit)']
colors = ['#1f77b4', '#2ca02c', '#ff7f0e', '#d62728', '#9467bd', '#8c564b']

results = {}
for uot, label in zip(levels_uot, labels):
    alpha = S4.calibrate_force_scale(d, mode, EO, F_base, uot)
    F_c = alpha * F_base
    F_cos, F_sin = F_c.real, -F_c.imag

    span_rel = min(0.25, max(0.08, uot / 2e-3 * 0.06))
    freqs_up = np.linspace(f_lin * (1 - span_rel * 0.3), f_lin * (1 + span_rel), 220)
    X0 = None
    amp_up = np.zeros(len(freqs_up))
    for i, fq in enumerate(freqs_up):
        om = 2 * np.pi * fq
        X, info = S4.aft_hbm_solve_with_homotopy(K, M, C, K3_sec, K3_idx, om,
                                                   F_cos, F_sin, X0=X0)
        Q1 = S4.hbm_to_complex(X, d.n_sec, S4.CONFIG['hbm_harmonics'])
        amp_up[i] = abs(Q1[mode]) * float(d.tip_scale[mode]) / d.blade_t
        X0 = X if info['converged'] else X0
    results[label] = dict(uot=uot, freqs=freqs_up.tolist(), amp=amp_up.tolist())
    print(f"{label}: peak amp={amp_up.max():.6e} at f={freqs_up[np.argmax(amp_up)]:.3f} Hz")

json.dump(results, open(r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision\fe_validation\fig21_proper_data.json", "w"), indent=2)
print("saved fig21_proper_data.json")
