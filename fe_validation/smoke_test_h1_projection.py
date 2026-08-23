# -*- coding: utf-8 -*-
"""Smoke test for the corrected hbm_nl_force_K3_h1 fix in Step5.py.

Independently verifies the closed-form h=1 projection against a brute-force
numerical Fourier projection: sample g(q(t)) = (1/6) qk^2 (K3[k] q) at many
points over one period for a RANDOM K3 tensor and random Q_re/Q_im, and
check that the closed-form matches the numerical cos/sin projection.
"""
import numpy as np

np.random.seed(0)


def F_kab_np(a, b, c, K3, idx):
    ak = a[idx]
    bk = b[idx]
    K3c = np.einsum('kij,j->ki', K3, c)
    return np.einsum('k,k,ki->i', ak, bk, K3c) / 3.0


def closed_form_h1(Q_re, Q_im, K3, idx):
    G_re = (3.0/8.0)*F_kab_np(Q_re, Q_re, Q_re, K3, idx) \
         + (1.0/8.0)*F_kab_np(Q_im, Q_im, Q_re, K3, idx) \
         + (1.0/4.0)*F_kab_np(Q_re, Q_im, Q_im, K3, idx)
    G_im = (3.0/8.0)*F_kab_np(Q_im, Q_im, Q_im, K3, idx) \
         + (1.0/8.0)*F_kab_np(Q_re, Q_re, Q_im, K3, idx) \
         + (1.0/4.0)*F_kab_np(Q_im, Q_re, Q_re, K3, idx)
    return G_re, G_im


def old_buggy_h1(Q_re, Q_im, K3, idx):
    G_re = (3.0/4.0) * (F_kab_np(Q_re, Q_re, Q_re, K3, idx) + F_kab_np(Q_im, Q_im, Q_re, K3, idx))
    G_im = (3.0/4.0) * (F_kab_np(Q_im, Q_im, Q_im, K3, idx) + F_kab_np(Q_re, Q_re, Q_im, K3, idx))
    return G_re, G_im


def numerical_h1(Q_re, Q_im, K3, idx, n_dirs, n_sec, N_t=4096):
    theta = 2*np.pi*np.arange(N_t)/N_t
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    q_t = np.outer(Q_re, cos_t) + np.outer(Q_im, sin_t)   # (n_sec, N_t)
    qk_t = q_t[idx, :]
    g_t = (1.0/6.0) * np.einsum('kt,kij,jt->it', qk_t**2, K3, q_t)  # (n_sec, N_t)
    # numerical Fourier projection (mean-based, matches (2/N)*sum used in HBM code)
    G_re = (2.0/N_t) * (g_t @ cos_t)
    G_im = (2.0/N_t) * (g_t @ sin_t)
    return G_re, G_im


def main():
    n_sec = 5
    n_dirs = 5
    idx = np.arange(n_dirs)  # self-only tensor, like the real K3_sec structure
    K3 = np.random.randn(n_dirs, n_sec, n_sec)
    K3 = 0.5*(K3 + K3.transpose(0, 2, 1))  # symmetrize each slab like the real tensor

    Q_re = np.random.randn(n_sec)
    Q_im = np.random.randn(n_sec)

    G_re_num, G_im_num = numerical_h1(Q_re, Q_im, K3, idx, n_dirs, n_sec)
    G_re_cf, G_im_cf = closed_form_h1(Q_re, Q_im, K3, idx)
    G_re_old, G_im_old = old_buggy_h1(Q_re, Q_im, K3, idx)

    err_new = max(np.max(np.abs(G_re_cf - G_re_num)), np.max(np.abs(G_im_cf - G_im_num)))
    err_old = max(np.max(np.abs(G_re_old - G_re_num)), np.max(np.abs(G_im_old - G_im_num)))
    scale = max(np.max(np.abs(G_re_num)), np.max(np.abs(G_im_num)))

    print(f"numerical G_re: {G_re_num}")
    print(f"corrected G_re: {G_re_cf}")
    print(f"old buggy  G_re: {G_re_old}")
    print()
    print(f"max abs error, CORRECTED formula vs numerical FFT: {err_new:.6e}  (relative: {err_new/scale:.2e})")
    print(f"max abs error, OLD BUGGY formula vs numerical FFT: {err_old:.6e}  (relative: {err_old/scale:.2e})")

    assert err_new / scale < 1e-3, "corrected formula does NOT match numerical projection!"
    print("\nPASS: corrected closed-form formula matches brute-force numerical Fourier projection.")
    if err_old / scale > 0.1:
        print("CONFIRMED: old formula was indeed significantly wrong (as the audit found).")


if __name__ == "__main__":
    main()
