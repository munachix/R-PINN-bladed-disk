# -*- coding: utf-8 -*-
"""Combined mistuned+nonlinear FRF comparison: Linear ROM, R-PINN, ANSYS FE."""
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
    'xtick.labelsize': 16, 'ytick.labelsize': 16, 'legend.fontsize': 15,
    'legend.framealpha': 0.94, 'axes.grid': True, 'grid.alpha': 0.3,
    'grid.linewidth': 0.6, 'grid.linestyle': '--',
})

with open('fe_validation/mistuned_nonlinear_frf_rom_rpinn.json') as f:
    rr = json.load(f)
with open('fe_validation/mistuned_nonlinear_frf_results.json') as f:
    fe = json.load(f)

freqs = np.array(rr['freqs'])
lin = np.array(rr['uot_linear_rom']) * 100
rpinn = np.array(rr['uot_rpinn']) * 100
fe_f = np.array([p['freq_Hz'] for p in fe['points']])
fe_a = np.array([p['uot_resp'] for p in fe['points']]) * 100

fig, ax = plt.subplots(figsize=(9.2, 6.4))
ax.plot(freqs, rpinn, '-', color='#1f4e79', lw=4.5, label='R-PINN prediction', zorder=2, alpha=0.55)
ax.plot(freqs, lin, '--', color='#333333', lw=1.8, label='Linear ROM (mistuned)', zorder=3)
ax.plot(fe_f, fe_a, 'o', color='#c53030', ms=10, mec='#5c1a1a', mew=1.2,
        label='ANSYS full-order FE', zorder=5)

ax.set_xlim(648, 667)
ax.set_xlabel('Frequency (Hz)')
ax.set_ylabel('Dimensionless tip amplitude $u/t$ (%)')
ax.set_title('Mistuned, nonlinear FRF — mode 35, pattern 103', pad=14)
ax.legend(loc='upper right')
fig.tight_layout()
out = os.path.join(OUT_DIR, 'fig_mistuned_nl_frf.png')
fig.savefig(out)
plt.close(fig)
print('saved', out)

peak_fe_i = np.argmax(fe_a)
peak_rpinn_i = np.argmax(rpinn)
print('ANSYS peak: f=%.2f amp=%.4f%%' % (fe_f[peak_fe_i], fe_a[peak_fe_i]))
print('R-PINN at same freq:', np.interp(fe_f[peak_fe_i], freqs, rpinn))
print('R-PINN peak: f=%.2f amp=%.4f%%' % (freqs[peak_rpinn_i], rpinn[peak_rpinn_i]))
# error at ANSYS-sampled points
rpinn_at_fe = np.interp(fe_f, freqs, rpinn)
err = 100 * np.abs(rpinn_at_fe - fe_a) / fe_a
print('R-PINN pct error at each ANSYS point:', np.round(err, 2))
print('mean abs pct error:', err.mean())
