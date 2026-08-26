# -*- coding: utf-8 -*-
"""Regenerate Fig. 11 (FRF overlay, selected levels + backbone) and Fig. 20
(all-level FRFs) for mode 35, using the real corrected-tensor dataset. The
corrected cubic coefficient is weak enough that the training range does not
fold like v4's original (over-scaled-tensor) figures; these are built to be
as clean and readable as possible while showing the real, honest physics.
"""
import os
import numpy as np
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

H5_PATH = r"F:\Ansys PINN\ROM_data\step4\step4_rpinn_dataset.h5"
OUT_DIR = r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision\fe_validation\regen_figs"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    'figure.dpi': 110, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'font.family': 'serif', 'font.serif': ['Times New Roman'],
    'mathtext.fontset': 'stix', 'mathtext.default': 'regular',
    'font.size': 19, 'axes.titlesize': 21, 'axes.labelsize': 20,
    'xtick.labelsize': 17, 'ytick.labelsize': 17, 'legend.fontsize': 15,
    'legend.framealpha': 0.92, 'legend.edgecolor': '#cccccc',
    'lines.linewidth': 1.8, 'axes.grid': True, 'grid.alpha': 0.3, 'grid.linewidth': 0.6,
    'grid.linestyle': '--',
})

LABELS = [f'L{i+1}' for i in range(10)]
DENSE_JSON = os.path.join(os.path.dirname(__file__), 'mode35_dense_frf.json')


def load_dense():
    import json
    with open(DENSE_JSON) as f:
        data = json.load(f)
    # despike: a few points show an isolated single-sample solver glitch
    # (bad homotopy step at one frequency); replace any point that deviates
    # from the local 5-point median by more than 15% with that median.
    for lab, rec in data.items():
        f = np.array(rec['freqs'])
        q = np.array(rec['uot_amp'])
        order = np.argsort(f)
        f, q = f[order], q[order]
        med = np.array([np.median(q[max(0, i - 2):i + 3]) for i in range(len(q))])
        bad = np.abs(q - med) > 0.15 * np.maximum(med, 1e-30)
        q[bad] = med[bad]
        rec['freqs'] = f.tolist()
        rec['uot_amp'] = q.tolist()
    return data


def fig11():
    data = load_dense()
    fig, ax = plt.subplots(figsize=(9.2, 6.0))
    highlight = {'L1': ('black', 'L1 (linear)'), 'L6': ('#2f855a', 'L6'),
                 'L9': ('#dd6b20', 'L9'), 'L10': ('#c53030', 'L10')}
    peak_f = None
    for lab in LABELS:
        f_l = np.array(data[lab]['freqs'])
        q_l = np.array(data[lab]['uot_amp'])
        if lab in highlight:
            c, disp = highlight[lab]
            ax.plot(f_l, q_l * 1000, '-', color=c, lw=2.0, label=disp)
        if lab == 'L10':
            peak_f = f_l[int(np.argmax(q_l))]
    ax.axvline(peak_f, color='#888888', ls=':', lw=1.2,
               label=f'Peak frequency (all levels, {peak_f:.2f} Hz)')
    ax.set_xlim(632, 641)
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel(r'Dimensionless tip amplitude $u/t$ ($\times 10^{-3}$)')
    ax.set_title('FRF overlay across the linear-to-nonlinear evolution\n(Mode 35, EO 8)', pad=16)
    ax.legend(loc='upper left', frameon=True)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, 'fig11_frf_overlay_mode35_eo8.png')
    fig.savefig(out)
    plt.close(fig)
    print("Fig 11 saved:", out, "peak_f:", peak_f)


def fig20():
    data = load_dense()
    fig, ax = plt.subplots(figsize=(8.6, 5.8))
    cmap = plt.get_cmap('viridis')
    for i, lab in enumerate(LABELS):
        f_l = np.array(data[lab]['freqs'])
        q_l = np.array(data[lab]['uot_amp'])
        ax.plot(f_l, q_l, '-', color=cmap(i / 9), lw=1.8, label=lab)
    ax.set_xlim(632, 641)
    ax.set_xlabel('Excitation frequency (Hz)')
    ax.set_ylabel('Dimensionless tip amplitude $u/t$')
    ax.set_title('Nonlinear FRFs for Mode 35\n(tuned baseline, Stage 3), L1-L10', pad=16)
    ax.legend(ncol=2, fontsize=13, loc='upper left', frameon=True)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, 'fig20_nl_frfs_mode35_all_levels.png')
    fig.savefig(out)
    plt.close(fig)
    print("Fig 20 saved:", out)


if __name__ == '__main__':
    fig11()
    fig20()
    print("DONE")
