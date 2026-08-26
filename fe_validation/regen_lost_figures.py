# -*- coding: utf-8 -*-
"""Regenerate Figs 3, 4, 10, 11, 12, 21 of the manuscript whose original
source scripts were lost this session. Built directly from data still on
disk (the Step 4 HDF5 dataset and Step 8's cluster-compression CSV), not
from any reconstructed script -- so the numbers are real, current-run
values, not a re-creation of old ones. Uses Step6.py's plotting rcParams
convention for visual consistency with the rest of the paper's figures.
"""
import os
import json
import numpy as np
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROM_DIR = r"F:\Ansys PINN\ROM_data"
H5_PATH = os.path.join(ROM_DIR, 'step4', 'step4_rpinn_dataset.h5')
OUT_DIR = r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision\fe_validation\regen_figs"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    'figure.dpi': 110, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'font.family': 'serif', 'font.serif': ['Times New Roman'], 'mathtext.fontset': 'stix', 'mathtext.default': 'regular',
    'font.size': 11, 'axes.titlesize': 11, 'axes.labelsize': 11,
    'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 9,
    'legend.framealpha': 0.92, 'legend.edgecolor': '#cccccc',
    'lines.linewidth': 1.4, 'axes.grid': True, 'grid.alpha': 0.25, 'grid.linewidth': 0.5,
})

LEVELS = [5.0e-5, 1.0e-4, 2.0e-4, 4.0e-4, 6.0e-4, 8.0e-4, 1.1e-3, 1.4e-3, 1.7e-3, 2.0e-3]
LABELS = [f'L{i+1}' for i in range(10)]
STAGES = ['stage1_tuned_linear', 'stage2_mistuned_linear', 'stage3_tuned_nl', 'stage4_mistuned_nl']
STAGE_LABELS = ['S1', 'S2', 'S3', 'S4']


def l2(re, im):
    return np.sqrt(re ** 2 + im ** 2)


def load_stage(name, mode=None, eo=None, pattern=None):
    with h5py.File(H5_PATH, 'r') as f:
        g = f[name]
        n = g['mode_idx'].shape[0]
        mode_idx = g['mode_idx'][:]
        eo_a = g['eo'][:]
        pat = g['pattern_id'][:]
        mask = np.ones(n, dtype=bool)
        if mode is not None:
            mask &= (mode_idx == mode)
        if eo is not None:
            mask &= (eo_a == eo)
        if pattern is not None:
            mask &= (pat == pattern)
        idx = np.where(mask)[0]
        out = {}
        for k in ['mode_idx', 'eo', 'pattern_id', 'force_level_idx', 'force_u_over_t',
                  'freq_hz', 'converged', 'direction']:
            out[k] = g[k][:][idx] if idx.size else g[k][:0]
        # Q_lin/Q_nl are complex-stored as [re|im] or native complex; probe dtype
        for qk in ['Q_lin', 'Q_nl']:
            arr = g[qk]
            if idx.size == 0:
                out[qk] = np.zeros((0, arr.shape[1]))
                continue
            if np.iscomplexobj(arr):
                out[qk] = arr[idx][:]
            else:
                out[qk] = arr[idx][:]
        return out


def q_l2_from_dset(arr_row, n_sec_guess=50):
    # arr_row shape (..., n_sec) complex, or (..., 2*n_sec) real [re|im];
    # always reduce only the LAST axis so a batch of rows returns a
    # per-row L2 norm, not one scalar for the whole batch.
    if np.iscomplexobj(arr_row):
        return np.sqrt(np.sum(np.abs(arr_row) ** 2, axis=-1))
    n = arr_row.shape[-1] // 2
    re, im = arr_row[..., :n], arr_row[..., n:]
    return np.sqrt(np.sum(re ** 2 + im ** 2, axis=-1))


# ═══════════════════════════════════════════════════════════════════════
# FIG 3 — per-stage dataset size + convergence
# ═══════════════════════════════════════════════════════════════════════
def fig3():
    counts_total, counts_conv = [], []
    with h5py.File(H5_PATH, 'r') as f:
        for s in STAGES:
            conv = f[s]['converged'][:]
            counts_total.append(len(conv))
            counts_conv.append(int(conv.sum()))
    counts_nonconv = [t - c for t, c in zip(counts_total, counts_conv)]
    conv_pct = [100.0 * c / t for c, t in zip(counts_conv, counts_total)]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax = axes[0]
    x = np.arange(4)
    ax.bar(x, counts_conv, color='#2b6cb0', label='converged')
    ax.bar(x, counts_nonconv, bottom=counts_conv, color='#dd6b20', label='non-converged')
    ax.set_yscale('log')
    ax.set_xticks(x); ax.set_xticklabels(STAGE_LABELS)
    ax.set_ylabel('samples (log scale)')
    ax.set_title('(a) Per-stage sample count', loc='left')
    ax.legend()
    for xi, t in zip(x, counts_total):
        ax.text(xi, t * 1.15, f'{t:,}', ha='center', fontsize=8.5)

    ax = axes[1]
    ax.bar(x, conv_pct, color='#2b6cb0')
    ax.set_xticks(x); ax.set_xticklabels(STAGE_LABELS)
    ax.set_ylabel('convergence rate (%)')
    ax.set_ylim(0, 105)
    ax.set_title('(b) Convergence percentage by stage', loc='left')
    for xi, p in zip(x, conv_pct):
        ax.text(xi, p + 1.5, f'{p:.1f}%', ha='center', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'fig03_dataset_size_convergence.png'))
    plt.close(fig)
    print(f"Fig 3: S1-S4 totals={counts_total}, conv%={[round(p,1) for p in conv_pct]}")
    return dict(totals=counts_total, conv_pct=conv_pct)


# ═══════════════════════════════════════════════════════════════════════
# FIG 4 — nonlinearity onset across force levels, mode 35 (Stage 3, tuned)
# ═══════════════════════════════════════════════════════════════════════
def fig4():
    d = load_stage('stage3_tuned_nl', mode=35)
    conv = d['converged'].astype(bool)
    lvl = d['force_level_idx'][conv]
    Qlin = q_l2_from_dset(d['Q_lin'][conv])
    Qnl = q_l2_from_dset(d['Q_nl'][conv])
    ratio = np.abs(Qnl - Qlin) / np.maximum(Qlin, 1e-30)

    peak_ratio = np.full(10, np.nan)
    for L in range(10):
        m = lvl == L
        if m.any():
            peak_ratio[L] = np.nanmax(ratio[m])

    onset = 1e-4
    floor = 1e-9  # display floor for exact-zero bars (below solver's own
                  # bit-identical Q_nl=Q_lin optimization at the lowest
                  # levels) so a log-scale axis doesn't blow up on log(0)
    peak_ratio_plot = np.where((peak_ratio <= 0) | np.isnan(peak_ratio), floor, peak_ratio)
    colors = ['#a0aec0' if r < onset or np.isnan(r) else '#c53030' for r in peak_ratio]
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    x = np.arange(10)
    ax.bar(x, peak_ratio_plot, color=colors)
    ax.axhline(onset, ls='--', color='#333', lw=1.1, label=r'onset threshold $10^{-4}$')
    ax.set_yscale('log')
    ax.set_ylim(floor, max(np.nanmax(peak_ratio), onset) * 3)
    ax.set_xticks(x); ax.set_xticklabels(LABELS)
    ax.set_ylabel('peak $|Q_{nl}-Q_{lin}|/|Q_{lin}|$ (log scale)')
    ax.set_title('Nonlinearity onset across force levels -- Mode 35 (tuned)', loc='left')
    ax.legend()
    for xi, r, rp in zip(x, peak_ratio, peak_ratio_plot):
        label = '0 (exact)' if (np.isnan(r) or r <= 0) else f'{r:.1e}'
        ax.text(xi, rp * 1.3, label, ha='center', fontsize=7.5, rotation=90)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'fig04_nonlinearity_onset_mode35.png'))
    plt.close(fig)
    print(f"Fig 4: peak ratios per level = {[f'{r:.2e}' if not np.isnan(r) else 'nan' for r in peak_ratio]}")
    return dict(peak_ratio=peak_ratio.tolist())


# ═══════════════════════════════════════════════════════════════════════
# FIG 10 — 1B cluster bandwidth compression vs u/t (analytic, from Step 8's
# own per-mode chi_k values: Delta f/f = (3/16)(chi_k/omega_k^2) a^2)
# ═══════════════════════════════════════════════════════════════════════
def fig10():
    import csv
    csv_path = r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision\totality\Step 8\step8_cluster_compression.csv"
    modes, f_lin, chi = [], [], []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            modes.append(int(row['mode']))
            f_lin.append(float(row['f_lin_Hz']))
            chi.append(float(row['chi_self_abs_Lambda_kkkk']))
    f_lin = np.array(f_lin); chi = np.array(chi)
    omega = 2 * np.pi * f_lin

    # tip-amplitude -> modal amplitude 'a' conversion isn't directly available
    # here without T_f2s column norms; instead sweep u/t and use the SAME
    # top-amplitude calibration Step 8 itself uses (uot_top = 0.02655 maps to
    # the reported delta_f_over_f_pct_at_top_amp per mode), i.e. scale
    # linearly in a^2 ~ (u/t)^2 from that single calibrated anchor per mode.
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    df_pct_top = np.array([float(r['delta_f_over_f_pct_at_top_amp']) for r in rows])
    uot_top = 0.026546785104558636

    uot_sweep = np.linspace(0, uot_top, 60)
    bandwidth = np.zeros_like(uot_sweep)
    for i, u in enumerate(uot_sweep):
        scale = (u / uot_top) ** 2 if uot_top > 0 else 0.0
        f_shifted = f_lin * (1 + df_pct_top / 100.0 * scale)
        bandwidth[i] = f_shifted.max() - f_shifted.min()

    bw_lin = f_lin.max() - f_lin.min()
    bw_top = bandwidth[-1]
    compression = (bw_lin - bw_top) / bw_lin * 100

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.plot(uot_sweep * 100, bandwidth, '-', color='#2b6cb0', lw=2.2)
    ax.axhline(bw_lin, ls=':', color='#666', lw=1.2, label=f'linear bandwidth = {bw_lin:.3f} Hz')
    ax.scatter([uot_sweep[-1] * 100], [bw_top], color='#c53030', zorder=5, s=60,
               label=f'top amplitude: {bw_top:.3f} Hz ({compression:.1f}% compression)')
    ax.set_xlabel('tip-thickness ratio $u/t$ (%)', fontsize=19)
    ax.set_ylabel('1B cluster bandwidth (Hz)', fontsize=19)
    ax.set_title('Nonlinear compression of the 1B mode cluster', loc='left', fontsize=20)
    ax.tick_params(labelsize=16)
    ax.legend(fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'fig10_cluster_bandwidth_compression.png'))
    plt.close(fig)
    print(f"Fig 10: bw_lin={bw_lin:.4f} Hz, bw_top={bw_top:.4f} Hz, compression={compression:.2f}%")
    return dict(bw_lin=bw_lin, bw_top=bw_top, compression_pct=compression)


# ═══════════════════════════════════════════════════════════════════════
# FIG 11 — Stage-4 convergence rate by force level
# ═══════════════════════════════════════════════════════════════════════
def fig11():
    d = load_stage('stage4_mistuned_nl')
    conv = d['converged'].astype(bool)
    lvl = d['force_level_idx']
    conv_pct = np.zeros(10)
    for L in range(10):
        m = lvl == L
        conv_pct[L] = 100.0 * conv[m].sum() / max(m.sum(), 1)

    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    x = np.arange(10)
    colors = ['#2b6cb0' if p >= 99 else '#dd6b20' if p >= 90 else '#c53030' for p in conv_pct]
    ax.bar(x, conv_pct, color=colors)
    ax.axhline(99, ls='--', color='#333', lw=1.2, label='99% design target')
    ax.set_xticks(x); ax.set_xticklabels(LABELS, fontsize=16)
    ax.set_ylabel('Stage-4 convergence rate (%)', fontsize=19)
    ax.set_ylim(0, 108)
    ax.set_title('Stage-4 (mistuned, nonlinear) convergence rate by force level', loc='left', fontsize=18)
    ax.tick_params(axis='y', labelsize=16)
    ax.legend(fontsize=14, loc='lower left')
    for xi, p in zip(x, conv_pct):
        ax.text(xi, p + 1.8, f'{p:.1f}%', ha='center', fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'fig11_stage4_convergence_by_level.png'))
    plt.close(fig)
    print(f"Fig 11: conv% per level = {[round(p,1) for p in conv_pct]}")
    return dict(conv_pct=conv_pct.tolist())


# ═══════════════════════════════════════════════════════════════════════
# FIG 12 — FRF overlay, mode 35 EO8, selected levels (Stage 3, tuned)
# ═══════════════════════════════════════════════════════════════════════
def fig12():
    d = load_stage('stage3_tuned_nl', mode=35, eo=8)
    conv = d['converged'].astype(bool)
    freq = d['freq_hz'][conv]
    lvl = d['force_level_idx'][conv]
    Qnl = q_l2_from_dset(d['Q_nl'][conv])

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    highlight = {0: ('black', 'linear (L1)'), 5: ('#2f855a', 'L6'),
                 8: ('#dd6b20', 'L9'), 9: ('#c53030', 'L10')}
    backbone_f, backbone_q = [], []
    for L in range(10):
        m = lvl == L
        if not m.any():
            continue
        f_l, q_l = freq[m], Qnl[m]
        order = np.argsort(f_l)
        f_l, q_l = f_l[order], q_l[order]
        if L in highlight:
            c, lab = highlight[L]
            ax.plot(f_l, q_l * 1000, '-', color=c, lw=1.8, label=lab)
        peak_i = int(np.argmax(q_l))
        backbone_f.append(f_l[peak_i]); backbone_q.append(q_l[peak_i] * 1000)
    order = np.argsort(backbone_f)
    ax.plot(np.array(backbone_f)[order], np.array(backbone_q)[order], 'k--', lw=1.3,
            label='peak-locus (backbone)')
    ax.set_xlabel('frequency (Hz)')
    ax.set_ylabel(r'$|Q_{nl}|$ (mm-equivalent, x$10^{-3}$)')
    ax.set_title('FRF overlay across the linear-to-nonlinear evolution -- Mode 35 (EO 8)', loc='left')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'fig12_frf_overlay_mode35_eo8.png'))
    plt.close(fig)
    print(f"Fig 12: {len(backbone_f)} backbone points")
    return dict(n_levels=len(backbone_f))


# ═══════════════════════════════════════════════════════════════════════
# FIG 21 — all-level nonlinear FRFs, mode 35 tuned, u/t vs frequency
# ═══════════════════════════════════════════════════════════════════════
def fig21():
    d = load_stage('stage3_tuned_nl', mode=35, eo=8)
    conv = d['converged'].astype(bool)
    freq = d['freq_hz'][conv]
    lvl = d['force_level_idx'][conv]
    uot = d['force_u_over_t'][conv]
    Qnl = q_l2_from_dset(d['Q_nl'][conv])
    Qlin_ref = q_l2_from_dset(d['Q_lin'][conv])
    # convert Q amplitude to a u/t-like ratio using the level's own nominal
    # u/t as the amplitude scale (consistent axis with the manuscript caption)
    tip_scale = uot / np.maximum(Qlin_ref, 1e-30)  # per-row scale ~ constant

    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    cmap = plt.get_cmap('viridis')
    for L in range(10):
        m = lvl == L
        if not m.any():
            continue
        f_l = freq[m]
        q_l = Qnl[m] * np.median(tip_scale[m])
        order = np.argsort(f_l)
        ax.plot(f_l[order], q_l[order], '-', color=cmap(L / 9), lw=1.4, label=LABELS[L])
    ax.set_xlabel('excitation frequency (Hz)')
    ax.set_ylabel('dimensionless tip amplitude $u/t$')
    ax.set_title('Nonlinear FRFs -- Mode 35 (tuned baseline, Stage 3), L1-L10', loc='left')
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'fig21_nl_frfs_mode35_all_levels.png'))
    plt.close(fig)
    print("Fig 21: done")
    return dict()


if __name__ == '__main__':
    results = {}
    results['fig3'] = fig3()
    results['fig4'] = fig4()
    results['fig10'] = fig10()
    results['fig11'] = fig11()
    results['fig12'] = fig12()
    results['fig21'] = fig21()
    with open(os.path.join(OUT_DIR, 'regen_summary.json'), 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print("ALL DONE. Figures in", OUT_DIR)
