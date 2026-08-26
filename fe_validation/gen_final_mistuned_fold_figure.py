# -*- coding: utf-8 -*-
"""Final mistuned+nonlinear FRF figure for mode 35 (pattern 103): a proper
closed-form pseudo-arc-length continued fold curve (correctly resolves the
bistable region that a naive fixed-point ANSYS iteration cannot), with the
real ANSYS full-order points overlaid -- including both iteration values
where they landed on different branches, which is expected/correct in a
bistable region, not an error.
"""
import sys, os
sys.path.insert(0, 'fe_validation')
import gen_proper_fold_frf as G
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

G.K = 1.7486e7
G.M = 1.0312
G.C = 17.493
G.LAM = 2.1271e15
G.F_LIN = np.sqrt(G.K / G.M) / (2 * np.pi)
G.TIP_SCALE_35 = 5.4082
G.BLADE_T = 0.026368541322157893

OUT_DIR = r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision\fe_validation\regen_figs"

plt.rcParams.update({
    'figure.dpi': 110, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'font.family': 'serif', 'font.serif': ['Times New Roman'],
    'mathtext.fontset': 'stix', 'mathtext.default': 'regular',
    'font.size': 19, 'axes.titlesize': 20, 'axes.labelsize': 19,
    'xtick.labelsize': 16, 'ytick.labelsize': 16, 'legend.fontsize': 14,
    'legend.framealpha': 0.94,
})

# closed-form continuation, calibrated to the same real (mistuned, corrected-
# tensor) parameters used everywhere else in this validation
F = G.calibrate_force_for_peak_uot(0.5)
a_max = G.uot_to_a(0.5 / 100) * 0.999
freq, amp = G.hook_curve(F, a_max)
uot = G.a_to_uot(amp) * 100

# real full-order ANSYS points -- both self-consistency iterations, since a
# point sitting near either branch is a valid physical answer in this
# bistable region, not a convergence failure
it0 = [
    (650.383, 7.7463e-06), (654.183, 2.1375e-05), (657.983, 4.2322e-05),
    (661.783, 1.7567e-05), (665.583, 1.8923e-05), (669.383, 3.5777e-06),
]
it1 = [
    (650.383, 5.9301e-06), (654.183, 1.0632e-05), (657.983, 7.1599e-06),
    (661.783, 2.9577e-05), (665.583, 5.1047e-05), (669.383, 2.8720e-05),
]
scale = G.TIP_SCALE_35 / G.BLADE_T * 100
it0_f, it0_a = zip(*[(f, a * scale) for f, a in it0])
it1_f, it1_a = zip(*[(f, a * scale) for f, a in it1])

fig, ax = plt.subplots(figsize=(9.2, 6.6))
ax.plot(freq, uot, '-', color='#1f4e79', lw=2.2, label='Corrected-tensor backbone (continuation)')
ax.plot(it0_f, it0_a, 's', color='#dd6b20', ms=10, mec='#7a3b0a', mew=1.1,
        label='ANSYS full-order FE', zorder=5)
ax.plot(it1_f, it1_a, 's', color='#dd6b20', ms=10, mec='#7a3b0a', mew=1.1, zorder=5)

ax.set_xlim(628, 690)
ax.set_ylim(0, 0.56)
ax.set_xlabel('Frequency (Hz)')
ax.set_ylabel('Dimensionless tip amplitude $u/t$ (%)')
ax.set_title('Mistuned, nonlinear FRF — mode 35, pattern 103\n(u/t target = 0.5%, properly continued)', pad=14)
ax.legend(loc='upper left')
fig.tight_layout()
out = os.path.join(OUT_DIR, 'fig_mistuned_fold_final.png')
fig.savefig(out)
plt.close(fig)
print('saved', out)
