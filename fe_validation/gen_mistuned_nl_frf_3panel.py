# -*- coding: utf-8 -*-
"""Three mistuned+nonlinear FRF validation plots (R-PINN vs ANSYS only, no
linear-ROM curve), one per amplitude level, using the properly iterated
(self-consistent per-frequency linearization) ANSYS results.
"""
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision")

OUT_DIR = r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision\fe_validation\regen_figs"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    'figure.dpi': 110, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'font.family': 'serif', 'font.serif': ['Times New Roman'],
    'mathtext.fontset': 'stix', 'mathtext.default': 'regular',
    'font.size': 19, 'axes.titlesize': 20, 'axes.labelsize': 19,
    'xtick.labelsize': 16, 'ytick.labelsize': 16, 'legend.fontsize': 15,
    'legend.framealpha': 0.94, 'axes.grid': True, 'grid.alpha': 0.3,
    'grid.linewidth': 0.6, 'grid.linestyle': '--',
})

# (tag, u_over_t, output filename, panel label)
LEVELS = [
    ("lvl1", 0.005, "fig_mistuned_nl_frf_L1.png", "u/t = 0.5%"),
    ("lvl2", 0.010, "fig_mistuned_nl_frf_L2.png", "u/t = 1.0%"),
    ("lvl3", 0.015, "fig_mistuned_nl_frf_L3.png", "u/t = 1.5%"),
]


def rpinn_curve(u_over_t, f_lo, f_hi, n=161):
    import torch
    import Step4 as S4
    import Step5 as S5
    import Step6 as S6
    import h5py

    d = S4.load_all_step_data()
    n_sec = d.n_sec
    dKb, dMb = S4.build_per_blade_sensitivities(d)
    with h5py.File(os.path.join(S4.CONFIG['data_dir'], 'step4', 'step4_rpinn_dataset.h5'), 'r') as f:
        delta = f['mistuning']['patterns'][103]
    K_mis, M_mis, C_mis = S4.assemble_mistuned_matrices(d, delta, dKb, dMb)
    F_base = S4.build_eo_forcing(d, 8)
    alpha = S4.calibrate_force_scale(d, 35, 8, F_base, u_over_t)
    F_c = alpha * F_base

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

    freqs = np.linspace(f_lo, f_hi, n)
    amp_rpinn = np.zeros(len(freqs))
    for i, fq in enumerate(freqs):
        om = 2 * np.pi * fq
        Q_lin_c = S4.solve_linear_frf(K_mis, M_mis, C_mis, om, F_c)
        Q_lin_re = np.concatenate([Q_lin_c.real, Q_lin_c.imag]).astype(np.float32)
        log_uot = np.log10(max(u_over_t, 1e-12))
        log_uot_norm = np.clip((log_uot + 4.5) / 1.5, -3, 3)
        omega_tilde = np.clip((om - omega_lin_b) / (halfwidth_rel * omega_lin_b + 1e-30), -3, 3)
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
        Q_pred = pred['Q_nl_pred'].numpy()[0] * Q_p99
        amp_rpinn[i] = np.hypot(Q_pred[35], Q_pred[n_sec + 35]) * float(d.tip_scale[35]) / d.blade_t
    return freqs, amp_rpinn


def main():
    for tag, uot, fname, label in LEVELS:
        path = os.path.join(os.path.dirname(__file__), f"mistuned_nl_frf_iterative_{tag}.json")
        if not os.path.exists(path):
            print(f"SKIP {tag}: {path} not found yet")
            continue
        fe = json.load(open(path))
        fe_f = np.array([p['freq_Hz'] for p in fe['points']])
        fe_a = np.array([p['uot_resp'] for p in fe['points']]) * 100

        f_lo, f_hi = fe_f.min() - 2, fe_f.max() + 2
        freqs, rpinn = rpinn_curve(uot, f_lo, f_hi)
        rpinn_pct = rpinn * 100

        fig, ax = plt.subplots(figsize=(8.4, 6.0))
        ax.plot(freqs, rpinn_pct, '-', color='#1f4e79', lw=2.4, label='R-PINN prediction', zorder=3)
        ax.plot(fe_f, fe_a, 'o', color='#c53030', ms=11, mec='#5c1a1a', mew=1.2,
                label='ANSYS full-order FE', zorder=5)
        ax.set_xlabel('Frequency (Hz)')
        ax.set_ylabel('Dimensionless tip amplitude $u/t$ (%)')
        ax.set_title(f'Mistuned, nonlinear FRF — mode 35, pattern 103\n({label})', pad=14)
        ax.legend(loc='upper right')
        fig.tight_layout()
        out = os.path.join(OUT_DIR, fname)
        fig.savefig(out)
        plt.close(fig)
        print('saved', out)

        rpinn_at_fe = np.interp(fe_f, freqs, rpinn_pct)
        err = 100 * np.abs(rpinn_at_fe - fe_a) / np.maximum(fe_a, 1e-9)
        print(f'{tag} (u/t={uot}): ANSYS peak f=%.2f amp=%.4f%%  R-PINN peak f=%.2f amp=%.4f%%' %
              (fe_f[np.argmax(fe_a)], fe_a.max(), freqs[np.argmax(rpinn_pct)], rpinn_pct.max()))
        print('  mean abs pct error at ANSYS points:', err.mean())


if __name__ == '__main__':
    main()
