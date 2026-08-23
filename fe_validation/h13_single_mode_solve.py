# -*- coding: utf-8 -*-
"""Solve the REAL H={1,3} AFT-HBM system (single-mode reduction) for the
target amplitude cases, using the paper's own aft_hbm_solve algorithm
(copied verbatim from Step4.py, restricted to n_sec=1). This tells us
whether third-harmonic content is actually large enough at u/t=0.2% to
explain the 55% forced-response mismatch, before building an expensive
2-frequency ANSYS check.
"""
import numpy as np
from scipy.linalg import lu_factor, lu_solve, norm as la_norm
from typing import List, Optional, Tuple

ROM_DIR = r"F:\Ansys PINN\ROM_data"
BLADE_THICKNESS_M = 0.026368541322157893
LAMBDA_CORRECTED = {35: 2.1271e15, 34: 1.4020e15, 32: 6.1737e14}

HARMONICS = [1, 3]
N_T = 24
MAX_ITER = 40          # generous; this is a single scalar solve, cheap
REL_TOL = 1e-10
DAMPING_MIN = 0.05


def _hbm_grid(N_t, harmonics):
    h = np.asarray(harmonics, dtype=np.float64)
    tau = 2 * np.pi * np.arange(N_t) / N_t
    E_cos = np.cos(np.outer(h, tau))
    E_sin = np.sin(np.outer(h, tau))
    return E_cos, E_sin


def compute_nl_force_and_jac_K3_batch(q_t, K3, idx3):
    n_dirs, n_sec, _ = K3.shape
    N_t = q_t.shape[1]
    qk_t = q_t[idx3, :]
    qk2 = qk_t * qk_t
    g_t = (1.0 / 6.0) * np.einsum('kt,kij,jt->it', qk2, K3, q_t, optimize='greedy')
    J = np.einsum('kt,kij->ijt', qk2, K3, optimize='greedy')
    J *= (1.0 / 6.0)
    V = np.einsum('kij,jt->kit', K3, q_t, optimize='greedy')
    delta = (1.0 / 3.0) * (qk_t[:, None, :] * V)
    if np.array_equal(idx3, np.arange(n_dirs)):
        J += delta.transpose(1, 0, 2)
    elif len(np.unique(idx3)) == len(idx3):
        J[:, idx3, :] += delta.transpose(1, 0, 2)
    else:
        np.add.at(J.transpose(1, 0, 2), idx3, delta)
    J += J.swapaxes(0, 1)
    J *= 0.5
    return g_t, J.transpose(2, 0, 1)


def aft_hbm_solve(K, M, C, K3_sec, K3_idx, Omega, F_cos, F_sin,
                   X0=None, harmonics=None, N_t=None, max_iter=None, rel_tol=None):
    harmonics = harmonics or HARMONICS
    N_t = N_t or N_T
    max_iter = max_iter or MAX_ITER
    rel_tol = rel_tol or REL_TOL

    n_sec = K.shape[0]
    n_h = len(harmonics)
    dim = n_sec * n_h * 2
    h_arr = np.asarray(harmonics, dtype=np.float64)

    E_cos, E_sin = _hbm_grid(N_t, harmonics)

    Keff = np.empty((n_h, n_sec, n_sec))
    Ccpl = np.empty((n_h, n_sec, n_sec))
    for hi, h in enumerate(h_arr):
        Keff[hi] = K - (h * Omega) ** 2 * M
        Ccpl[hi] = (h * Omega) * C

    def pack(X_mat): return X_mat.reshape(dim)
    def unpack(X_flat): return X_flat.reshape(n_sec, n_h, 2)

    if X0 is None:
        X = np.zeros((n_sec, n_h, 2))
    else:
        X = unpack(X0.copy())

    F_scale = max(la_norm(F_cos) + la_norm(F_sin), 1e-30)

    def _q_t(X_mat):
        return X_mat[:, :, 0] @ E_cos + X_mat[:, :, 1] @ E_sin

    def _residual_from_g(X_mat, G_cos, G_sin):
        R = np.zeros((n_sec, n_h, 2))
        for hi in range(n_h):
            a_h = X_mat[:, hi, 0]; b_h = X_mat[:, hi, 1]
            F_c = F_cos if harmonics[hi] == 1 else np.zeros(n_sec)
            F_s = F_sin if harmonics[hi] == 1 else np.zeros(n_sec)
            R[:, hi, 0] = Keff[hi] @ a_h + Ccpl[hi] @ b_h + G_cos[:, hi] - F_c
            R[:, hi, 1] = -Ccpl[hi] @ a_h + Keff[hi] @ b_h + G_sin[:, hi] - F_s
        return pack(R)

    def residual_only(X_mat):
        q_t = _q_t(X_mat)
        if K3_idx is None or len(K3_idx) == 0:
            g_t = np.zeros_like(q_t)
        else:
            qk_t = q_t[K3_idx, :]
            g_t = (1.0 / 6.0) * np.einsum('kt,kij,jt->it', qk_t * qk_t, K3_sec, q_t, optimize='greedy')
        G_cos = (2.0 / N_t) * (g_t @ E_cos.T)
        G_sin = (2.0 / N_t) * (g_t @ E_sin.T)
        return _residual_from_g(X_mat, G_cos, G_sin)

    def residual_and_jacobian(X_mat):
        q_t = _q_t(X_mat)
        if K3_idx is None or len(K3_idx) == 0:
            g_t = np.zeros_like(q_t)
            JNL_t = np.zeros((N_t, n_sec, n_sec))
        else:
            g_t, JNL_t = compute_nl_force_and_jac_K3_batch(q_t, K3_sec, K3_idx)

        G_cos = (2.0 / N_t) * (g_t @ E_cos.T)
        G_sin = (2.0 / N_t) * (g_t @ E_sin.T)
        R_flat = _residual_from_g(X_mat, G_cos, G_sin)

        J = np.zeros((dim, dim))
        for hi in range(n_h):
            off = np.arange(n_sec) * (n_h * 2) + hi * 2
            J[np.ix_(off + 0, off + 0)] += Keff[hi]
            J[np.ix_(off + 0, off + 1)] += Ccpl[hi]
            J[np.ix_(off + 1, off + 0)] += -Ccpl[hi]
            J[np.ix_(off + 1, off + 1)] += Keff[hi]

        JNL_flat = JNL_t.reshape(N_t, n_sec * n_sec)
        two_over_Nt = 2.0 / N_t
        W_cc = two_over_Nt * (E_cos[:, None, :] * E_cos[None, :, :])
        W_cs = two_over_Nt * (E_cos[:, None, :] * E_sin[None, :, :])
        W_sc = two_over_Nt * (E_sin[:, None, :] * E_cos[None, :, :])
        W_ss = two_over_Nt * (E_sin[:, None, :] * E_sin[None, :, :])
        J_cc = (W_cc.reshape(n_h * n_h, N_t) @ JNL_flat).reshape(n_h, n_h, n_sec, n_sec)
        J_cs = (W_cs.reshape(n_h * n_h, N_t) @ JNL_flat).reshape(n_h, n_h, n_sec, n_sec)
        J_sc = (W_sc.reshape(n_h * n_h, N_t) @ JNL_flat).reshape(n_h, n_h, n_sec, n_sec)
        J_ss = (W_ss.reshape(n_h * n_h, N_t) @ JNL_flat).reshape(n_h, n_h, n_sec, n_sec)

        k_arr = np.arange(n_sec) * (n_h * 2)
        for hi in range(n_h):
            row_cos = k_arr + hi * 2 + 0
            row_sin = k_arr + hi * 2 + 1
            for hj in range(n_h):
                col_cos = k_arr + hj * 2 + 0
                col_sin = k_arr + hj * 2 + 1
                J[np.ix_(row_cos, col_cos)] += J_cc[hi, hj]
                J[np.ix_(row_cos, col_sin)] += J_cs[hi, hj]
                J[np.ix_(row_sin, col_cos)] += J_sc[hi, hj]
                J[np.ix_(row_sin, col_sin)] += J_ss[hi, hj]
        return R_flat, J

    R_flat, J = residual_and_jacobian(X)
    R0 = la_norm(R_flat)
    lam = 0.0
    converged = False
    it = 0
    last_R = R0
    stall_count = 0
    branch_flag = 'ok'

    for it in range(1, max_iter + 1):
        try:
            lu, piv = lu_factor(J + lam * np.eye(dim))
            step = -lu_solve((lu, piv), R_flat)
        except np.linalg.LinAlgError:
            branch_flag = 'singular_J'
            break

        X_flat = pack(X)
        norm_step = la_norm(step)
        norm_X = la_norm(X_flat) + 1e-30
        if norm_step > 5 * norm_X and norm_X > 1e-20:
            step *= 5 * norm_X / norm_step

        X_new_flat = X_flat + step
        X_new = unpack(X_new_flat)

        R_new = residual_only(X_new)
        R_new_norm = la_norm(R_new)

        accept = R_new_norm < last_R * (1.0 + 1e-6)
        if accept:
            X = X_new
            R_flat = R_new
            if R_new_norm <= max(rel_tol * F_scale, rel_tol * R0):
                converged = True
                last_R = R_new_norm
                break
            _, J = residual_and_jacobian(X)
            lam = max(lam * 0.5, 0.0)
            last_R = R_new_norm
            stall_count = 0
        else:
            lam = max(lam * 2.0, DAMPING_MIN)
            stall_count += 1
            if stall_count > 8:
                branch_flag = 'stall'
                break

    info = dict(converged=bool(converged), iters=int(it), res=float(last_R),
                res_rel=float(last_R / max(F_scale, 1e-30)), branch_flag=branch_flag)
    return pack(X), info


def solve_for_target_amp(K_sec_scalar, M_sec_scalar, C_sec_scalar, Lambda, Omega, A_target,
                          harmonics=HARMONICS, N_t=N_T):
    """Bisect F1 (real cosine force) until the converged fundamental
    amplitude |q1| = sqrt(a1^2+b1^2) matches A_target."""
    K = np.array([[K_sec_scalar]])
    M = np.array([[M_sec_scalar]])
    C = np.array([[C_sec_scalar]])
    K3_sec = np.array([[[Lambda]]])
    K3_idx = np.array([0])

    def q1_mag_for_F(F1, X0=None):
        F_cos = np.array([F1])
        F_sin = np.array([0.0])
        X, info = aft_hbm_solve(K, M, C, K3_sec, K3_idx, Omega, F_cos, F_sin,
                                 X0=X0, harmonics=harmonics, N_t=N_t)
        Xr = X.reshape(1, len(harmonics), 2)
        a1, b1 = Xr[0, 0, 0], Xr[0, 0, 1]
        a3, b3 = Xr[0, 1, 0], Xr[0, 1, 1]
        q1_mag = float(np.hypot(a1, b1))
        q3_mag = float(np.hypot(a3, b3))
        return q1_mag, q3_mag, X, info

    # bracket F1 via linear estimate then bisect
    Z_lin = complex(K_sec_scalar - M_sec_scalar * Omega ** 2, C_sec_scalar * Omega)
    F1_guess = abs(Z_lin) * A_target
    lo, hi = 0.0, F1_guess
    X0 = None
    # grow hi until q1 overshoots target (hardening => need more force than linear guess)
    for _ in range(60):
        q1_mag, q3_mag, X, info = q1_mag_for_F(hi, X0=X0)
        if not info['converged']:
            hi *= 1.3
            continue
        if q1_mag >= A_target:
            break
        lo = hi
        X0 = X
        hi *= 1.5
    else:
        raise RuntimeError("failed to bracket target amplitude")

    X_lo = None
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        q1_mag, q3_mag, X, info = q1_mag_for_F(mid, X0=X0)
        if not info['converged']:
            hi = mid
            continue
        if abs(q1_mag - A_target) / A_target < 1e-6:
            return dict(F1=mid, q1_mag=q1_mag, q3_mag=q3_mag, X=X, info=info)
        if q1_mag < A_target:
            lo = mid
            X0 = X
        else:
            hi = mid
    return dict(F1=mid, q1_mag=q1_mag, q3_mag=q3_mag, X=X, info=info)


if __name__ == "__main__":
    print("This module needs tip_scale per mode -- run via h13_run.py instead.")
