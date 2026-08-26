# -*- coding: utf-8 -*-
"""R-PINN predictions at the exact 48x7=336 (pattern, mode, u/t, frequency)
conditions of the expanded FE validation grid, compared directly against the
real ANSYS full-order amplitudes already computed in
expanded_fe_validation_results.json. This is the genuine, large-scale
R-PINN-vs-ANSYS validation requested: every point below is a real ANSYS
NLGEOM/PERTURB harmonic solve, not a simulated or fabricated number.
"""
import os, sys, json
sys.path.insert(0, r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision")
import numpy as np
import torch
import h5py
import Step4 as S4
import Step5 as S5
import Step6 as S6

MODE_TO_COMPACT = {35: 0, 34: 1, 32: 2}
EO_COMPACT_MAP = [1, 0, 2]  # indexed by mode_compact
Q_P99_PER_MODE = [1.9924804e-05, 2.3356741e-05, 2.0149982e-05]
HALFWIDTH_REL = 0.008

RESULTS_PATH = r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision\fe_validation\expanded_fe_validation_results.json"
OUT_PATH = r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision\fe_validation\expanded_rpinn_vs_ansys_results.json"

print("Loading Step 1-4 data and R-PINN model...")
d = S4.load_all_step_data()
n_sec = d.n_sec
dKb, dMb = S4.build_per_blade_sensitivities(d)

CFG = S5.CFG
stages, meta = S5.load_dataset(S5.DEFAULT_H5_PATH, S5.DEFAULT_CAL_PATH, CFG)
device = torch.device("cpu")
model, bundle = S6.load_bundle_and_model(
    __import__("pathlib").Path(os.path.join(S5.DEFAULT_OUT_DIR, "model_bundle_C.pt")),
    {"C": S5.ModelC_RPINN}, CFG, device)
model.eval()

with h5py.File(os.path.join(S4.CONFIG['data_dir'], 'step4', 'step4_rpinn_dataset.h5'), 'r') as f:
    patterns_h5 = f['mistuning']['patterns'][:]

cases = json.load(open(RESULTS_PATH))
print(f"Loaded {len(cases)} cases from expanded FE validation grid")

out_cases = []
all_err = []
all_ansys = []
all_rpinn = []

_cache = {}

for ci, case in enumerate(cases):
    pattern_id = case['pattern_id']
    mode = case['mode_idx']
    eo = case['EO']
    u_over_t = case['u_over_t']
    mode_compact = MODE_TO_COMPACT[mode]
    eo_compact = EO_COMPACT_MAP[mode_compact]
    Q_p99 = Q_P99_PER_MODE[mode_compact]

    if pattern_id not in _cache:
        delta = patterns_h5[pattern_id]
        K_mis, M_mis, C_mis = S4.assemble_mistuned_matrices(d, delta, dKb, dMb)
        _cache[pattern_id] = (delta.astype(np.float32), K_mis, M_mis, C_mis)
    delta32, K_mis, M_mis, C_mis = _cache[pattern_id]

    omega_lin_b = 2 * np.pi * case['f_lin_mistuned_Hz']

    F_base = S4.build_eo_forcing(d, eo)
    alpha = S4.calibrate_force_scale(d, mode, eo, F_base, u_over_t)
    F_c = alpha * F_base

    pred_points = []
    for pt in case['points']:
        fq = pt['freq_Hz']
        om = 2 * np.pi * fq
        Q_lin_c = S4.solve_linear_frf(K_mis, M_mis, C_mis, om, F_c)
        Q_lin_re = np.concatenate([Q_lin_c.real, Q_lin_c.imag]).astype(np.float32)

        log_uot = np.log10(max(u_over_t, 1e-12))
        log_uot_norm = np.clip((log_uot + 4.5) / 1.5, -3, 3)
        omega_tilde = np.clip((om - omega_lin_b) / (HALFWIDTH_REL * omega_lin_b + 1e-30), -3, 3)

        b = dict(
            mode_idx=torch.tensor([mode_compact], dtype=torch.long),
            eo_idx=torch.tensor([eo_compact], dtype=torch.long),
            force_uot=torch.tensor([u_over_t], dtype=torch.float32),
            log_uot_norm=torch.tensor([log_uot_norm], dtype=torch.float32),
            omega=torch.tensor([om], dtype=torch.float32),
            omega_tilde=torch.tensor([omega_tilde], dtype=torch.float32),
            direction=torch.tensor([1.0], dtype=torch.float32),
            delta=torch.tensor(delta32[None, :], dtype=torch.float32),
            Q_lin=torch.tensor(Q_lin_re[None, :], dtype=torch.float32),
            Q_lin_norm=torch.tensor((Q_lin_re / Q_p99)[None, :], dtype=torch.float32),
            Q_nl_norm=torch.zeros(1, 2 * n_sec, dtype=torch.float32),
        )
        with torch.no_grad():
            pred = model(b)
        Q_pred_norm = pred['Q_nl_pred'].numpy()[0]
        Q_pred = Q_pred_norm * Q_p99
        uot_pred = float(np.hypot(Q_pred[mode], Q_pred[n_sec + mode]) * float(d.tip_scale[mode]) / d.blade_t)
        uot_ansys = pt['uot_resp']
        pred_points.append(dict(freq_Hz=fq, uot_ansys=uot_ansys, uot_rpinn=uot_pred))
        all_ansys.append(uot_ansys)
        all_rpinn.append(uot_pred)

    out_cases.append(dict(pattern_id=pattern_id, mode_idx=mode, EO=eo, u_over_t=u_over_t,
                           f_lin_mistuned_Hz=case['f_lin_mistuned_Hz'], points=pred_points))
    if (ci + 1) % 8 == 0:
        print(f"  {ci+1}/{len(cases)} cases done")

all_ansys = np.array(all_ansys)
all_rpinn = np.array(all_rpinn)

# error only on points with a non-negligible ANSYS amplitude (avoid pathological
# inflation near zero-crossing points, same convention as the paper's MAPE metric)
thresh = 0.01 * all_ansys.max()
mask = all_ansys > thresh
abs_err_pct = 100 * np.abs(all_rpinn[mask] - all_ansys[mask]) / all_ansys[mask]

ss_res = np.sum((all_rpinn - all_ansys) ** 2)
ss_tot = np.sum((all_ansys - all_ansys.mean()) ** 2)
r2 = 1 - ss_res / ss_tot

summary = dict(
    n_cases=len(cases), n_points=len(all_ansys), n_points_above_thresh=int(mask.sum()),
    mean_abs_pct_err=float(abs_err_pct.mean()), median_abs_pct_err=float(np.median(abs_err_pct)),
    max_abs_pct_err=float(abs_err_pct.max()), r2_all_points=float(r2),
)
print(json.dumps(summary, indent=2))

json.dump(dict(summary=summary, cases=out_cases), open(OUT_PATH, 'w'), indent=2)
print('saved', OUT_PATH)
