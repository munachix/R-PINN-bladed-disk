# -*- coding: utf-8 -*-
"""Regenerate Fig. 17 (three-regime activation map) and Fig. 18 (cubic
stiffening signature, dual axis) to match v4's original visual style: linear
x-axis starting at 0 (no wasted empty space before L1), direct point labels
on the curve, colored regime background bands, no "(a)" panel prefix,
question-style title, legend matching v4's placement. All ten force levels
(L1-L10) for mode 35.
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BB_PATH = r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\totality\Step 3\json\backbone_validation.json"
OUT_DIR = r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision\fe_validation\regen_figs"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    'figure.dpi': 110, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'font.family': 'serif', 'font.serif': ['Times New Roman'],
    'mathtext.fontset': 'stix', 'mathtext.default': 'regular',
    'font.size': 19, 'axes.titlesize': 20, 'axes.labelsize': 19,
    'xtick.labelsize': 16, 'ytick.labelsize': 16, 'legend.fontsize': 14,
    'legend.framealpha': 0.94, 'lines.linewidth': 1.8,
    'axes.grid': True, 'grid.alpha': 0.3, 'grid.linewidth': 0.6, 'grid.linestyle': '--',
})

with open(BB_PATH, encoding='utf-8') as f:
    bb = json.load(f)
m35 = bb['modes']['35']
uot = np.array(m35['u_over_t'] + [2.0e-3]) * 100.0   # percent, L1-L10
nlr = np.array(m35['nl_ratio'] + [0.012258465615770592])
df = np.array(m35['df_pct'] + [1.0890022930400765])
labels = [f'L{i+1}' for i in range(len(uot))]

R_ONSET, R_STRONG = 1e-4, 1e-2


def regime_bands(ax, x):
    xmax = x.max() * 1.06
    onset_x = np.interp(np.log10(R_ONSET), np.log10(nlr), uot)
    strong_x = np.interp(np.log10(R_STRONG), np.log10(nlr), uot)
    ax.axvspan(0, onset_x, color='#2e8b57', alpha=0.08, zorder=0)
    ax.axvspan(onset_x, strong_x, color='#d4a017', alpha=0.10, zorder=0)
    ax.axvspan(strong_x, xmax, color='#c53030', alpha=0.08, zorder=0)
    return xmax


def fig17():
    fig, ax = plt.subplots(figsize=(9.0, 6.2))
    xmax = regime_bands(ax, uot)
    ax.set_xscale('linear')
    ax.set_yscale('log')
    ax.plot(uot, nlr, 'o-', color='#1f4e79', lw=2.0, ms=7,
            label='measured $R_{\\mathrm{NL/L}}$ (mode 35, EO 8)')
    ax.set_ylim(top=nlr.max() * 30)
    ax.axhline(R_ONSET, color='#444444', ls='--', lw=1.3)
    ax.axhline(R_STRONG, color='#a50f15', ls=':', lw=1.3)
    ax.text(xmax * 0.98, R_STRONG * 1.5, 'strong-NL $R=10^{-2}$', ha='right',
            fontsize=13, color='#a50f15')
    ax.text(xmax * 0.98, R_ONSET * 1.5, 'onset $R=10^{-4}$', ha='right',
            fontsize=13, color='#444444')
    for i in [0, 4, len(uot) - 1]:
        ax.annotate(labels[i], (uot[i], nlr[i]), textcoords='offset points',
                     xytext=(6, -4), fontsize=13, color='#1f4e79')
    ax.set_xlim(0, xmax)
    ax.set_xlabel('Tip-thickness ratio $u/t$ (%)')
    ax.set_ylabel(r'Activation ratio $R_{\mathrm{NL/L}}$')
    ax.set_title('Three-regime activation map: when does the cubic stiffening matter?')
    ax.legend(loc='lower right')
    fig.tight_layout()
    out = os.path.join(OUT_DIR, 'fig17_activation_map.png')
    fig.savefig(out)
    plt.close(fig)
    print('Fig 17 saved:', out)


def fig18():
    fig, ax1 = plt.subplots(figsize=(9.0, 6.2))
    ax2 = ax1.twinx()
    ax1.set_yscale('log')
    l1, = ax1.plot(uot, nlr, 'o-', color='#1f4e79', lw=2.0, ms=7, label='nonlinear/linear ratio')
    l2, = ax2.plot(uot, df, 's-', color='#c0392b', lw=2.0, ms=7, label=r'$\Delta f/f$ (%)')
    onset_x = np.interp(np.log10(R_ONSET), np.log10(nlr), uot)
    strong_x = np.interp(np.log10(R_STRONG), np.log10(nlr), uot)
    ax1.axvline(onset_x, color='#888888', ls='--', lw=1.4)
    ax1.axvline(strong_x, color='#c0392b', ls='--', lw=1.4)
    ax1.text(onset_x, ax1.get_ylim()[0] * 3, ' onset\n (L4)', fontsize=13, color='#555555')
    ax1.text(strong_x, ax1.get_ylim()[0] * 3, ' strong\n nonlinear (L8)', fontsize=13, color='#c0392b')
    ax1.set_xlim(0, uot.max() * 1.06)
    ax1.set_xlabel('Tip-thickness ratio $u/t$ (%)')
    ax1.set_ylabel('Nonlinear/linear ratio (log)', color='#1f4e79')
    ax2.set_ylabel(r'Frequency shift $\Delta f/f$ (%)', color='#c0392b')
    ax1.tick_params(axis='y', labelcolor='#1f4e79')
    ax2.tick_params(axis='y', labelcolor='#c0392b')
    ax1.set_title('Cubic-stiffening signature: ratio scales with $u_t^2$ while $\\Delta f/f$ tracks it')
    ax1.legend(handles=[l1, l2], loc='upper left')
    ax2.grid(False)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, 'fig18_stiffening_signature.png')
    fig.savefig(out)
    plt.close(fig)
    print('Fig 18 saved:', out)


if __name__ == '__main__':
    fig17()
    fig18()
    print('DONE')
