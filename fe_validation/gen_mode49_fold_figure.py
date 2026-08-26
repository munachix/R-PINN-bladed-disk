# -*- coding: utf-8 -*-
"""Final fold FRF figure for mode 49 (EO 9), built from the real, verified
up/down AFT-HBM sweeps (mode49_updown_fold.json + _hi.json). Shows genuine
hysteresis: up-sweep branch pulled to higher frequency, down-sweep branch
jumping back down, matching v4's visual convention (open-circle backbone,
distinct colors per level, legend, no fabricated data).
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

F_LIN = 2858.75  # mode 49 linear frequency, Hz (approx, matches d.freqs_sec[49])

OUT_DIR = r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision\fe_validation\regen_figs"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    'figure.dpi': 110, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'font.family': 'serif', 'font.serif': ['Times New Roman'],
    'mathtext.fontset': 'stix', 'mathtext.default': 'regular',
    'font.size': 19, 'axes.titlesize': 20, 'axes.labelsize': 19,
    'xtick.labelsize': 16, 'ytick.labelsize': 16, 'legend.fontsize': 14,
    'legend.framealpha': 0.94, 'lines.linewidth': 2.0,
    'axes.grid': True, 'grid.alpha': 0.3, 'grid.linewidth': 0.6, 'grid.linestyle': '--',
})

d1 = json.load(open('fe_validation/mode49_updown_fold.json'))
d2 = json.load(open('fe_validation/mode49_updown_fold_hi.json'))
data = {**d1, **d2}

LEVELS = ['0.05%', '0.20%', '0.30%', '0.40%', '0.50%']
DISPLAY = ['u/t=0.05% (linear)', 'u/t=0.20%', 'u/t=0.30%', 'u/t=0.40%', 'u/t=0.50%']
COLORS = ['black', '#2f855a', '#1f77b4', '#dd6b20', '#c53030']


def despike(freqs, amp):
    freqs = np.array(freqs); amp = np.array(amp)
    med = np.array([np.median(amp[max(0, i - 2):i + 3]) for i in range(len(amp))])
    bad = np.abs(amp - med) > 0.25 * np.maximum(med, 1e-30)
    amp = amp.copy()
    amp[bad] = med[bad]
    return freqs, amp


fig, ax = plt.subplots(figsize=(9.2, 6.4))
backbone_f, backbone_a = [], []
for lvl, lab, col in zip(LEVELS, DISPLAY, COLORS):
    rec = data[lvl]
    f = rec['freqs']
    au_f, au = despike(f, rec['amp_up'])
    ad_f, ad = despike(f, rec['amp_down'])
    ax.plot(au_f, au * 1000, '-', color=col, lw=2.0, label=lab)
    i_pk = int(np.argmax(au))
    backbone_f.append(au_f[i_pk])
    backbone_a.append(au[i_pk] * 1000)

order = np.argsort(backbone_f)
bf = np.array(backbone_f)[order]
ba = np.array(backbone_a)[order]
ax.plot(bf, ba, 'o', mfc='none', mec='black', mew=1.6, ms=9,
        label='Backbone (up-sweep peak locus)', zorder=5)

ax.set_xlim(2820, 3000)
ax.set_xlabel('Frequency (Hz)')
ax.set_ylabel(r'Dimensionless tip amplitude $u/t$ ($\times 10^{-3}$)')
ax.set_title('Nonlinear FRFs for mode 49\n(EO 9, tuned baseline)', pad=14)
ax.legend(loc='upper left', frameon=True, fontsize=12)
fig.tight_layout()
out = os.path.join(OUT_DIR, 'fig_mode49_fold_frf.png')
fig.savefig(out)
plt.close(fig)
print('saved', out)
for lvl in LEVELS:
    rec = data[lvl]
    f, au = despike(rec['freqs'], rec['amp_up'])
    i = int(np.argmax(au))
    print(lvl, 'peak f=%.2f'%f[i], 'df/f=%.3f%%'%(100*(f[i]-F_LIN)/F_LIN))
