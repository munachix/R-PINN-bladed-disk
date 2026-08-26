# -*- coding: utf-8 -*-
"""Section 3.7 comparison plot: original (cached) vs. FE-re-derived diagonal
cubic self-coupling coefficient for all 50 compact-basis modes, showing the
4-24x systematic over-scaling (and mode 49's opposite-direction under-scaling)
that motivated the correction described in Section 3.7.
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT_DIR = r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision\fe_validation\regen_figs"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    'figure.dpi': 110, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'font.family': 'serif', 'font.serif': ['Times New Roman'],
    'mathtext.fontset': 'stix', 'mathtext.default': 'regular',
    'font.size': 19, 'axes.titlesize': 20, 'axes.labelsize': 19,
    'xtick.labelsize': 16, 'ytick.labelsize': 16, 'legend.fontsize': 14,
    'legend.framealpha': 0.94, 'axes.grid': True, 'grid.alpha': 0.3,
    'grid.linewidth': 0.6, 'grid.linestyle': '--',
})

with open('fe_validation/tensor_fit_results_v2_corrected.json', encoding='utf-8') as f:
    d3 = json.load(f)
with open('fe_validation/tensor_fit_results_FULL47.json', encoding='utf-8') as f:
    d47 = json.load(f)

records = {}
for k, v in d3.items():
    records[int(k)] = (v['cached_Lambda_original'], v['Lambda_fit'])
for k, v in d47.items():
    records[int(k)] = (v['cached_Lambda_original'], v['Lambda_fit'])

modes = sorted(records.keys())
orig = np.array([records[m][0] for m in modes])
fit = np.array([records[m][1] for m in modes])
ratio = orig / fit
target_modes = {35, 34, 32}

fig1, ax1 = plt.subplots(figsize=(7.0, 5.6))
fig2, ax2 = plt.subplots(figsize=(7.0, 5.6))

x = np.arange(len(modes))
colors = ['#c53030' if m in target_modes else '#1f4e79' for m in modes]
ax1.scatter(x, orig, s=34, color='#999999', label='original (cached, over-scaled)', zorder=2)
ax1.scatter(x, fit, s=34, color=colors, label='FE re-derived (corrected)', zorder=3)
for xi, m in zip(x, modes):
    if m in target_modes:
        ax1.plot([xi, xi], [orig[xi], fit[xi]], color='#c53030', lw=0.8, alpha=0.6, zorder=1)
ax1.set_yscale('log')
ax1.set_xlabel('Mode index (compact-basis order)')
ax1.set_ylabel(r'Diagonal self-coupling $|\Lambda_{kkkk}|$')
ax1.set_title('Original vs. FE-re-derived tensor\n(all 50 modes)')
ax1.legend(loc='lower right', fontsize=12)
fig1.tight_layout()
out1 = os.path.join(OUT_DIR, 'fig_sec37_tensor_correction_a.png')
fig1.savefig(out1)
plt.close(fig1)
print('saved', out1)

ax2.axhline(1.0, color='#333333', ls='--', lw=1.2, label='no correction (ratio = 1)')
bar_colors = ['#c53030' if m in target_modes else ('#dd6b20' if r < 1 else '#1f4e79')
              for m, r in zip(modes, ratio)]
ax2.bar(x, ratio, color=bar_colors, width=0.8, zorder=3)
ax2.set_yscale('log')
ax2.set_xlabel('Mode index (compact-basis order)')
ax2.set_ylabel('Original / corrected ratio')
ax2.set_title('Over-scaling factor per mode\n(mode 49 under-scaled, opposite sign)')
mode49_i = modes.index(49)
ax2.annotate('mode 49\n(under-scaled)', xy=(mode49_i, ratio[mode49_i]),
             xytext=(mode49_i - 9, 0.55), fontsize=12, color='#dd6b20',
             arrowprops=dict(arrowstyle='-', color='#dd6b20', lw=1.0))
ax2.annotate('modes 35, 34, 32\n(surrogate targets)', xy=(x[-1] * 0.55, ratio.max() * 0.5),
             fontsize=12, color='#c53030', ha='center')
ax2.legend(loc='upper left', fontsize=12)
fig2.tight_layout()
out2 = os.path.join(OUT_DIR, 'fig_sec37_tensor_correction_b.png')
fig2.savefig(out2)
plt.close(fig2)
print('saved', out2)
print(f'ratio range: {ratio.min():.3f}x .. {ratio.max():.3f}x  (n={len(modes)} modes)')
