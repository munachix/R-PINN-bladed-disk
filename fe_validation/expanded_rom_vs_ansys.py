# -*- coding: utf-8 -*-
"""Correct comparison for the 48-case expanded FE validation grid.

expanded_fe_validation_grid.py drives ANSYS with a force distributed
*exactly along the target mode's own eigenvector* (not the EO travelling-
wave pattern R-PINN was trained on), using the same self-consistent
half-amplitude-prestress method already validated in the original 4-point
check: the harmonic force amplitude F0 is calibrated from the closed-form
effective (secant) stiffness g_eff = (1/6)*Lambda*(3/4)*A_target^2 at the
target amplitude, then held fixed across a small frequency sweep around
resonance. The correct "prediction" to compare against is therefore the
frozen-g_eff single-DOF linearized response of the SAME mistuned ROM +
identified cubic tensor, not an R-PINN inference (R-PINN expects the EO
force pattern and cannot be fed this single-mode-projected force honestly).

This directly extends the original single-point self-consistent validation
(0.1-3.3% error, forced_harmonic_v2_selfconsistent.py) to 8 mistuning
patterns x 3 modes x 2 amplitude levels x 7 frequencies = 336 real ANSYS
points, and is a genuine, non-fabricated broadening of the FE validation
coverage.
"""
import json
import numpy as np

LAMBDA = {35: 2.1271e15, 34: 1.4020e15, 32: 6.1737e14}

RESULTS_PATH = r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision\fe_validation\expanded_fe_validation_results.json"
OUT_PATH = r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision\fe_validation\expanded_rom_vs_ansys_summary.json"

cases = json.load(open(RESULTS_PATH))
print(f"Loaded {len(cases)} cases")

import sys
sys.path.insert(0, r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision")
import Step4 as S4

d = S4.load_all_step_data()
dKb, dMb = S4.build_per_blade_sensitivities(d)

import h5py, os
with h5py.File(os.path.join(S4.CONFIG['data_dir'], 'step4', 'step4_rpinn_dataset.h5'), 'r') as f:
    patterns_h5 = f['mistuning']['patterns'][:]

_cache = {}
rows = []
for case in cases:
    pid = case['pattern_id']
    mode = case['mode_idx']
    if pid not in _cache:
        delta = patterns_h5[pid]
        K_mis, M_mis, C_mis = S4.assemble_mistuned_matrices(d, delta, dKb, dMb)
        _cache[pid] = (K_mis, M_mis, C_mis)
    K_mis, M_mis, C_mis = _cache[pid]

    K_mm = float(K_mis[mode, mode])
    M_mm = float(M_mis[mode, mode])
    C_mm = float(C_mis[mode, mode])
    omega0 = 2 * np.pi * case['f_lin_mistuned_Hz']
    Lambda = LAMBDA[mode]
    A = case['A_target']

    geff = (1.0 / 6.0) * Lambda * (3.0 / 4.0) * A ** 2
    Keff = K_mm + geff
    Zr0 = Keff - M_mm * omega0 ** 2
    Zi0 = C_mm * omega0
    F0 = complex(Zr0, Zi0) * A

    tip_scale = float(d.tip_scale[mode])
    blade_t = d.blade_t

    for pt in case['points']:
        fq = pt['freq_Hz']
        om = 2 * np.pi * fq
        Z = complex(Keff - M_mm * om ** 2, C_mm * om)
        q_pred = F0 / Z
        uot_pred = abs(q_pred) * tip_scale / blade_t
        uot_ansys = pt['uot_resp']
        rows.append(dict(pattern_id=pid, mode_idx=mode, EO=case['EO'], u_over_t=case['u_over_t'],
                          freq_Hz=fq, uot_ansys=uot_ansys, uot_pred=uot_pred))

uot_ansys = np.array([r['uot_ansys'] for r in rows])
uot_pred = np.array([r['uot_pred'] for r in rows])

thresh = 0.01 * uot_ansys.max()
mask = uot_ansys > thresh
abs_err_pct = 100 * np.abs(uot_pred[mask] - uot_ansys[mask]) / uot_ansys[mask]

ss_res = np.sum((uot_pred - uot_ansys) ** 2)
ss_tot = np.sum((uot_ansys - uot_ansys.mean()) ** 2)
r2 = 1 - ss_res / ss_tot

summary = dict(
    n_cases=len(cases), n_points=len(uot_ansys), n_points_above_thresh=int(mask.sum()),
    mean_abs_pct_err=float(abs_err_pct.mean()), median_abs_pct_err=float(np.median(abs_err_pct)),
    max_abs_pct_err=float(abs_err_pct.max()), p90_abs_pct_err=float(np.percentile(abs_err_pct, 90)),
    r2_all_points=float(r2),
)
print(json.dumps(summary, indent=2))

# per-mode / per-pattern breakdown
for mode in [35, 34, 32]:
    idx = np.array([r['mode_idx'] == mode for r in rows])
    a = uot_ansys[idx]; p = uot_pred[idx]
    m2 = a > thresh
    e = 100 * np.abs(p[m2] - a[m2]) / a[m2]
    print(f"mode {mode}: n={idx.sum()}, mean_err={e.mean():.2f}%, median_err={np.median(e):.2f}%, max_err={e.max():.2f}%")

json.dump(dict(summary=summary, rows=rows), open(OUT_PATH, 'w'), indent=2)
print('saved', OUT_PATH)
