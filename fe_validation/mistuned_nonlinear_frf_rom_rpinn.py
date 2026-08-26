# -*- coding: utf-8 -*-
"""Linear ROM + R-PINN predicted FRF for the same mistuned+nonlinear
condition as mistuned_nonlinear_frf_ansys.py: pattern 103, mode 35,
u/t=0.001, dense frequency sweep.
"""
import os, sys, json
sys.path.insert(0, r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision")
import numpy as np
import torch
import h5py
import Step4 as S4
import Step5 as S5
import Step6 as S6

MODE, EO = 35, 8
PATTERN_ID = 103
U_OVER_T = 0.001

d = S4.load_all_step_data()
n_sec = d.n_sec
dKb, dMb = S4.build_per_blade_sensitivities(d)
with h5py.File(os.path.join(S4.CONFIG['data_dir'], 'step4', 'step4_rpinn_dataset.h5'), 'r') as f:
    delta = f['mistuning']['patterns'][PATTERN_ID]
K_mis, M_mis, C_mis = S4.assemble_mistuned_matrices(d, delta, dKb, dMb)
f_lin_mis = float(np.sqrt(K_mis[MODE, MODE] / M_mis[MODE, MODE]) / (2 * np.pi))
print('mistuned f_lin =', f_lin_mis)

F_base = S4.build_eo_forcing(d, MODE if False else EO)
alpha = S4.calibrate_force_scale(d, MODE, EO, F_base, U_OVER_T)
F_c = alpha * F_base

freqs = np.linspace(f_lin_mis - 6.0, f_lin_mis + 10.0, 161)

# ---- Linear ROM (mistuned) ----
amp_lin = np.zeros(len(freqs))
for i, fq in enumerate(freqs):
    om = 2 * np.pi * fq
    Q = S4.solve_linear_frf(K_mis, M_mis, C_mis, om, F_c)
    amp_lin[i] = abs(Q[MODE]) * float(d.tip_scale[MODE]) / d.blade_t

# ---- R-PINN prediction (mistuned) ----
print("Loading R-PINN model C...")
CFG = S5.CFG
stages, meta = S5.load_dataset(S5.DEFAULT_H5_PATH, S5.DEFAULT_CAL_PATH, CFG)
device = torch.device("cpu")
model, bundle = S6.load_bundle_and_model(
    __import__("pathlib").Path(os.path.join(S5.DEFAULT_OUT_DIR, "model_bundle_C.pt")),
    {"C": S5.ModelC_RPINN}, CFG, device)
model.eval()

mode_compact, eo_compact = 0, 1
Q_p99 = float(meta['Q_p99_per_mode'][mode_compact])
omega_lin_b = float(meta['omega_lin_per_mode'][mode_compact])
halfwidth_rel = 0.008
delta32 = delta.astype(np.float32)

amp_rpinn = np.zeros(len(freqs))
for i, fq in enumerate(freqs):
    om = 2 * np.pi * fq
    Q_lin_c = S4.solve_linear_frf(K_mis, M_mis, C_mis, om, F_c)
    Q_lin_re = np.concatenate([Q_lin_c.real, Q_lin_c.imag]).astype(np.float32)

    log_uot = np.log10(max(U_OVER_T, 1e-12))
    log_uot_norm = np.clip((log_uot + 4.5) / 1.5, -3, 3)
    omega_tilde = np.clip((om - omega_lin_b) / (halfwidth_rel * omega_lin_b + 1e-30), -3, 3)

    b = dict(
        mode_idx=torch.tensor([mode_compact], dtype=torch.long),
        eo_idx=torch.tensor([eo_compact], dtype=torch.long),
        force_uot=torch.tensor([U_OVER_T], dtype=torch.float32),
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
    amp_rpinn[i] = np.hypot(Q_pred[MODE], Q_pred[n_sec + MODE]) * float(d.tip_scale[MODE]) / d.blade_t

out = dict(pattern_id=PATTERN_ID, mode_idx=MODE, u_over_t=U_OVER_T, f_lin_mistuned_Hz=f_lin_mis,
           freqs=freqs.tolist(), uot_linear_rom=amp_lin.tolist(), uot_rpinn=amp_rpinn.tolist())
out_path = r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision\fe_validation\mistuned_nonlinear_frf_rom_rpinn.json"
json.dump(out, open(out_path, 'w'), indent=2)
print('saved', out_path)
print('peak linear ROM: f=%.3f amp=%.5e' % (freqs[np.argmax(amp_lin)], amp_lin.max()))
print('peak R-PINN: f=%.3f amp=%.5e' % (freqs[np.argmax(amp_rpinn)], amp_rpinn.max()))
