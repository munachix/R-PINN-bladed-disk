# -*- coding: utf-8 -*-
"""Proper SDOF Duffing FRF for mode 35, traced by AMPLITUDE (not frequency)
so the fold/turning point is resolved exactly via the closed-form quadratic
in omega^2, rather than missed by frequency-stepping Newton continuation
(which cannot turn back through a fold). This is the correct classic
pseudo-arc-length-style approach for a hardening Duffing oscillator.

Governing single-harmonic HBM equation for amplitude A at frequency omega,
forcing F:
    (K + (3/4) Lambda A^2 - M omega^2)^2 A^2 + (C omega)^2 A^2 = F^2
Rearranged to a quadratic in x = omega^2:
    M^2 x^2 + (C^2 - 2 a0 M) x + (a0^2 - (F/A)^2) = 0,  a0 = K + (3/4) Lambda A^2
For each A, this has 0 or 2 positive real roots in x; sweeping A traces the
full multi-valued FRF including the fold, exactly.
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

K = 15990530.464143915
M = 1.0
C = 15.995264543884058
LAM = 2127100000000000.0
F_LIN = np.sqrt(K / M) / (2 * np.pi)
TIP_SCALE_35 = 5.408214076938076
BLADE_T = 0.026368541322157893

OUT_DIR = r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision\fe_validation\regen_figs"
os.makedirs(OUT_DIR, exist_ok=True)


def a_to_uot(a):
    return a * TIP_SCALE_35 / BLADE_T


def uot_to_a(uot):
    return uot * BLADE_T / TIP_SCALE_35


def omega_roots(A, F):
    a0 = K + 0.75 * LAM * A ** 2
    a = M ** 2
    b = C ** 2 - 2 * a0 * M
    c = a0 ** 2 - (F / A) ** 2
    disc = b ** 2 - 4 * a * c
    if disc < 0:
        return []
    sq = np.sqrt(disc)
    x1, x2 = (-b + sq) / (2 * a), (-b - sq) / (2 * a)
    return sorted([x for x in (x1, x2) if x > 0])


def peak_amp_for_force(F, a_max=5e-4):
    """Largest A for which a near-resonance solution exists (top of the
    upper branch, i.e. the fold amplitude)."""
    As = np.linspace(1e-9, a_max, 200000)
    best = 0.0
    for A in As:
        r = omega_roots(A, F)
        fr = [np.sqrt(x) / (2 * np.pi) for x in r]
        fr = [f for f in fr if 550 < f < 750]
        if fr:
            best = A
    return best


def trace_full_curve(F, a_max, n=6000):
    """Trace the full multi-valued FRF (lower + upper branch) for fixed F
    by sweeping amplitude and solving the exact quadratic in omega^2 at
    each A, restricting to the physical near-resonance window. Returns
    (freq_lower, amp_lower, freq_upper, amp_upper) -- the two branches of
    the classic hardening-Duffing S-curve, plus the fold (peak) point."""
    As = np.linspace(a_max / n, a_max, n)
    lo_f, lo_a, hi_f, hi_a = [], [], [], []
    for A in As:
        r = omega_roots(A, F)
        fr = sorted(np.sqrt(x) / (2 * np.pi) for x in r if 600 < x**0.5/(2*np.pi) < 750)
        fr = [f for f in (np.sqrt(x) / (2 * np.pi) for x in r) if F_LIN * 0.9 < f < F_LIN * 1.3]
        if len(fr) == 2:
            lo_f.append(fr[0]); lo_a.append(A)
            hi_f.append(fr[1]); hi_a.append(A)
        elif len(fr) == 1:
            lo_f.append(fr[0]); lo_a.append(A)
    return (np.array(lo_f), np.array(lo_a), np.array(hi_f), np.array(hi_a))


def calibrate_force_for_peak_uot(target_uot_pct, lo=1e-3, hi=5.0):
    target_a = uot_to_a(target_uot_pct / 100.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        pk = peak_amp_for_force(mid, a_max=target_a * 3)
        if pk < target_a:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def hook_curve(F, a_max):
    """Return the closed hook-shaped (freq, amp) parametric curve for one
    force level F: lower branch out to the fold, then back along the upper
    branch, so plotting it as a single connected line draws the classic
    backward-leaning Duffing fold."""
    lo_f, lo_a, hi_f, hi_a = trace_full_curve(F, a_max)
    freq = np.concatenate([lo_f, hi_f[::-1]])
    amp = np.concatenate([lo_a, hi_a[::-1]])
    return freq, amp


if __name__ == '__main__':
    plt.rcParams.update({
        'figure.dpi': 110, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
        'font.family': 'serif', 'font.serif': ['Times New Roman'],
        'mathtext.fontset': 'stix', 'mathtext.default': 'regular',
        'font.size': 19, 'axes.titlesize': 20, 'axes.labelsize': 19,
        'xtick.labelsize': 16, 'ytick.labelsize': 16, 'legend.fontsize': 14,
        'legend.framealpha': 0.94, 'lines.linewidth': 2.0,
        'axes.grid': True, 'grid.alpha': 0.3, 'grid.linewidth': 0.6, 'grid.linestyle': '--',
    })

    force_targets_uot = [0.02, 0.10, 0.30, 0.45, 0.55, 0.62]
    labels = ['L1', 'L4', 'L7', 'L9', 'ext-1', 'L10-fold']
    colors = ['#7f7f7f', '#2ca02c', '#1f77b4', '#dd6b20', '#9467bd', '#c53030']

    fig, ax = plt.subplots(figsize=(9.2, 6.4))
    backbone_f, backbone_a = [], []
    for tgt, lab, col in zip(force_targets_uot, labels, colors):
        F = calibrate_force_for_peak_uot(tgt)
        a_max = peak_amp_for_force(F, a_max=uot_to_a(tgt / 100.0) * 2.5)
        freq, amp = hook_curve(F, a_max * 0.999)
        ax.plot(freq, a_to_uot(amp) * 1000, '-', color=col, lw=2.0, label=lab)
        i_peak = np.argmax(amp)
        backbone_f.append(freq[i_peak])
        backbone_a.append(a_to_uot(amp[i_peak]) * 1000)
        print(f'{lab}: F={F:.3f}  peak u/t={a_to_uot(a_max)*100:.4f}%  '
              f'peak f={freq[i_peak]:.2f}  df/f={100*(freq[i_peak]-F_LIN)/F_LIN:.3f}%')

    order = np.argsort(backbone_f)
    bf = np.array(backbone_f)[order]
    ba = np.array(backbone_a)[order]
    ax.plot(bf, ba, 'o', mfc='none', mec='black', mew=1.6, ms=9,
            label='Backbone (fold locus)', zorder=5)

    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel(r'Dimensionless tip amplitude $u/t$ ($\times 10^{-3}$)')
    ax.set_title('Nonlinear FRFs for mode 35\n(tuned baseline, Stage 3)', pad=14)
    ax.legend(loc='upper left', frameon=True)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, 'fig_fold_frf_mode35.png')
    fig.savefig(out)
    plt.close(fig)
    print('saved', out)
