# -*- coding: utf-8 -*-
"""Regenerate Fig. 3 (as two separate panel images, matching v4's split-PNG
convention) and Fig. 4, matching v4's original color scheme and centered-title
layout, using current (corrected-tensor) data.
"""
import os
import numpy as np
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROM_DIR = r"F:\Ansys PINN\ROM_data"
H5_PATH = os.path.join(ROM_DIR, 'step4', 'step4_rpinn_dataset.h5')
OUT_DIR = r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision\fe_validation\regen_figs"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    'figure.dpi': 110, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'font.family': 'serif', 'font.serif': ['Times New Roman'],
    'mathtext.fontset': 'stix', 'mathtext.default': 'regular',
    'font.size': 19, 'axes.titlesize': 23, 'axes.labelsize': 20,
    'xtick.labelsize': 18, 'ytick.labelsize': 18, 'legend.fontsize': 16,
    'legend.framealpha': 0.92, 'legend.edgecolor': '#cccccc',
    'lines.linewidth': 1.6, 'axes.grid': True, 'grid.alpha': 0.3, 'grid.linewidth': 0.6,
    'grid.linestyle': '--',
})

GREEN = '#74C476'
ORANGE_RED = '#EF6548'
BLUE = '#1F4E79'
ORANGE = '#C55A11'
RED = '#C62828'
CHARCOAL = '#333333'

STAGES = ['stage1_tuned_linear', 'stage2_mistuned_linear', 'stage3_tuned_nl', 'stage4_mistuned_nl']
STAGE_LABELS = ['S1\ntuned linear', 'S2\nmistuned linear', 'S3\ntuned nonlinear', 'S4\nmistuned nonlinear']


def q_l2(arr):
    if np.iscomplexobj(arr):
        return np.sqrt(np.sum(np.abs(arr) ** 2, axis=-1))
    n = arr.shape[-1] // 2
    return np.sqrt(np.sum(arr[..., :n] ** 2 + arr[..., n:] ** 2, axis=-1))


def fig3a():
    counts_total, counts_conv = [], []
    with h5py.File(H5_PATH, 'r') as f:
        for s in STAGES:
            conv = f[s]['converged'][:]
            counts_total.append(len(conv))
            counts_conv.append(int(conv.sum()))
    counts_nonconv = [t - c for t, c in zip(counts_total, counts_conv)]

    fig, ax = plt.subplots(figsize=(10.2, 5.1))
    x = np.arange(4)
    ax.bar(x, counts_conv, color=GREEN, edgecolor='black', linewidth=0.6, label='Converged')
    ax.bar(x, counts_nonconv, bottom=counts_conv, color=ORANGE_RED, edgecolor='black',
           linewidth=0.6, label='Non-converged')
    ax.set_yscale('log')
    ax.set_ylim(7e2, 2e6)
    ax.set_xticks(x)
    ax.set_xticklabels(STAGE_LABELS, fontsize=15)
    ax.set_ylabel('HBM samples (log scale)')
    ax.set_title('(a) Per-stage dataset size and HBM convergence', pad=14)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.42), ncol=2, frameon=True)
    for xi, t in zip(x, counts_total):
        ax.text(xi, t * 1.25, f'{t:,}', ha='center', fontsize=19)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.34)
    out = os.path.join(OUT_DIR, 'fig03a_dataset_size.png')
    fig.savefig(out)
    plt.close(fig)
    print("Fig 3a saved:", out, "totals=", counts_total)


def fig3b():
    conv_pct = []
    with h5py.File(H5_PATH, 'r') as f:
        for s in STAGES:
            conv = f[s]['converged'][:]
            conv_pct.append(100.0 * conv.sum() / len(conv))

    fig, ax = plt.subplots(figsize=(10.2, 5.1))
    x = np.arange(4)
    colors = [BLUE, BLUE, ORANGE, RED]
    ax.bar(x, conv_pct, color=colors, edgecolor='black', linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(STAGE_LABELS, fontsize=15)
    ax.set_ylabel('Convergence rate (%)')
    ax.set_ylim(min(80, min(conv_pct) - 3), 101.5)
    ax.set_title('(b) Newton convergence rate', pad=14)
    for xi, p in zip(x, conv_pct):
        ax.text(xi, p + 0.4, f'{p:.2f}%', ha='center', fontsize=19)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, 'fig03b_convergence_rate.png')
    fig.savefig(out)
    plt.close(fig)
    print("Fig 3b saved:", out, "conv%=", [round(p, 2) for p in conv_pct])


def fig4():
    with h5py.File(H5_PATH, 'r') as f:
        g = f['stage3_tuned_nl']
        mode_idx = g['mode_idx'][:]
        idx = np.where(mode_idx == 35)[0]
        conv = g['converged'][:][idx].astype(bool)
        lvl = g['force_level_idx'][:][idx][conv]
        Qlin = q_l2(g['Q_lin'][idx][conv])
        Qnl = q_l2(g['Q_nl'][idx][conv])
    ratio = np.abs(Qnl - Qlin) / np.maximum(Qlin, 1e-30)

    peak_ratio = np.zeros(10)
    for L in range(10):
        m = lvl == L
        if m.any():
            peak_ratio[L] = np.nanmax(ratio[m])

    is_zero = peak_ratio <= 0
    colors = [CHARCOAL if z else RED for z in is_zero]
    labels = [f'L{i+1}' for i in range(10)]

    fig, ax = plt.subplots(figsize=(11.0, 5.4))
    x = np.arange(10)
    disp_floor = 0.006
    heights = np.where(is_zero, disp_floor, peak_ratio)
    ax.bar(x, heights, color=colors, edgecolor='black', linewidth=0.6)
    ax.set_ylim(0, max(peak_ratio) * 1.35)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel('Force level')
    ax.set_ylabel('Peak NL/Lin response ratio')
    ax.set_title('Onset of nonlinearity across the ten force levels (mode 35, tuned)', pad=20)
    for xi, r, h in zip(x, peak_ratio, heights):
        label = '0\n(exact)' if r <= 0 else f'{r:.3f}'
        fs = 13 if r <= 0 else 16
        ax.text(xi, h + max(peak_ratio) * 0.02, label, ha='center', fontsize=fs)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=CHARCOAL, edgecolor='black', label='Near-linear (exact)'),
               Patch(facecolor=RED, edgecolor='black', label='Nonlinear')]
    ax.legend(handles=handles, loc='upper left', frameon=True)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, 'fig04_nonlinearity_onset_mode35.png')
    fig.savefig(out)
    plt.close(fig)
    print("Fig 4 saved:", out, "peak_ratio=", [round(float(r), 4) for r in peak_ratio])


if __name__ == '__main__':
    fig3a()
    fig3b()
    fig4()
    print("DONE")
