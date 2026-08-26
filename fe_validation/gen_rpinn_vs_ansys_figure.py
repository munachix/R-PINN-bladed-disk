# -*- coding: utf-8 -*-
"""R-PINN prediction vs. independent full-order ANSYS FE validation figure."""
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
    'legend.framealpha': 0.94,
})

with open('fe_validation/rpinn_vs_ansys_results.json') as f:
    results = json.load(f)

labels = [f"mode {r['mode_idx']}\nu/t={r['u_over_t']}" for r in results]
ansys = np.array([r['amp_fe_ansys'] for r in results]) * 1e6
rpinn = np.array([r['amp_rpinn'] for r in results]) * 1e6
lin = np.array([r['amp_linear_rom'] for r in results]) * 1e6
err = np.array([r['pct_error_rpinn_vs_fe'] for r in results])

x = np.arange(len(results))
w = 0.26

fig, ax = plt.subplots(figsize=(9.0, 6.2))
ax.bar(x - w, lin, width=w, color='#9e9e9e', label='Linear ROM (no correction)')
ax.bar(x, ansys, width=w, color='#c53030', label='ANSYS full-order FE (ground truth)')
ax.bar(x + w, rpinn, width=w, color='#1f4e79', label='R-PINN prediction')

ymax_data = max(ansys.max(), rpinn.max(), lin.max())
ax.set_ylim(top=ymax_data * 1.35)
for xi, e in zip(x, err):
    ax.text(xi + w, max(ansys[xi], rpinn[xi]) + ymax_data * 0.04, f'{e:.1f}%', ha='center',
            fontsize=13, color='#1f4e79')

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel(r'Modal response amplitude $|Q|$ ($\times 10^{-6}$)')
ax.set_title('R-PINN prediction vs. independent full-order ANSYS FE', pad=14)
ax.legend(loc='upper left', fontsize=13)
fig.tight_layout()
out = os.path.join(OUT_DIR, 'fig_rpinn_vs_ansys.png')
fig.savefig(out)
plt.close(fig)
print('saved', out)
print('mean abs error:', np.mean(np.abs(err)), '%')
print('max abs error:', np.max(np.abs(err)), '%')
