# -*- coding: utf-8 -*-
"""
Fit a corrected cubic self-coupling coefficient (Lambda_kkkk) per target mode
from the clean multi-amplitude FE measurements in tensor_rebuild_results.json,
by weighted linear regression of domega^2 on amp^2 (through the origin) --
more robust than reading off a single point, and lets us report a residual/
goodness-of-fit as an honest uncertainty estimate.

domega^2 = (2*pi*f_new)^2 - (2*pi*f_lin)^2 = 0.5 * amp^2 * Lambda_kkkk / M_kk
  (single-mode diagonal approximation; M_kk = M_sec[mode,mode] = 1 exactly,
   since Phi_sec is mass-normalized)
"""
import numpy as np
import json
from scipy import sparse

ROM_DIR = r"F:\Ansys PINN\ROM_data"


def load_rom_refs():
    K_sec = np.load(rf"{ROM_DIR}\K_sec.npy")
    M_sec = np.load(rf"{ROM_DIR}\M_sec.npy")
    K3_sec = np.load(rf"{ROM_DIR}\K3_sec.npy")
    K3_sec_idx = np.load(rf"{ROM_DIR}\K3_sec_idx.npy").astype(int).tolist()
    T = sparse.load_npz(rf"{ROM_DIR}\T_pccms.npz").toarray()
    Phi_sec = np.load(rf"{ROM_DIR}\Phi_sec.npy")
    master_dofs = np.load(rf"{ROM_DIR}\master_dofs.npy")
    blade_t = json.load(open(rf"{ROM_DIR}\blade_geometry.json"))["blade_thickness_mean_m"]
    return K_sec, M_sec, K3_sec, K3_sec_idx, T, Phi_sec, master_dofs, blade_t


def fit_mode(mode_idx, cases, K_sec, M_sec, T, Phi_sec, master_dofs, blade_t, mac_min=0.80):
    v = T @ Phi_sec[:, mode_idx]
    tip_scale = np.max(np.abs(v[master_dofs]))
    f_lin = np.sqrt(K_sec[mode_idx, mode_idx] / M_sec[mode_idx, mode_idx]) / (2 * np.pi)

    xs, ys, macs, uots = [], [], [], []
    for r in cases:
        if r.get("mode_idx") != mode_idx or "error" in r:
            continue
        mac = r.get("mac_value", 0.0)
        if mac < mac_min:
            continue
        uot = r["u_over_t"]
        amp = (uot * blade_t) / tip_scale
        f_new = f_lin * (1 + r["delta_f_over_f_pct"] / 100.0)
        domega2 = (2 * np.pi * f_new) ** 2 - (2 * np.pi * f_lin) ** 2
        xs.append(0.5 * amp ** 2)
        ys.append(domega2)
        macs.append(mac)
        uots.append(uot)

    xs = np.array(xs); ys = np.array(ys); macs = np.array(macs)
    if len(xs) < 2:
        return dict(mode_idx=mode_idx, n_points=len(xs), error="fewer than 2 clean points")

    # weighted least squares through the origin: y = Lambda * x, weight by MAC^2
    w = macs ** 2
    Lambda_fit = float(np.sum(w * xs * ys) / np.sum(w * xs * xs))
    resid = ys - Lambda_fit * xs
    ss_res = float(np.sum(w * resid ** 2))
    ss_tot = float(np.sum(w * (ys - np.average(ys, weights=w)) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return dict(mode_idx=mode_idx, n_points=len(xs), f_lin_Hz=float(f_lin),
                tip_scale=float(tip_scale), Lambda_fit=Lambda_fit, fit_R2=r2,
                points=[dict(u_over_t=u, x=float(x), y=float(y), mac=float(m))
                        for u, x, y, m in zip(uots, xs, ys, macs)])


def main():
    K_sec, M_sec, K3_sec, K3_sec_idx, T, Phi_sec, master_dofs, blade_t = load_rom_refs()
    with open("tensor_rebuild_results.json", encoding="utf-8") as f:
        cases = json.load(f)

    out = {}
    for mode_idx in [35, 34, 32]:
        fit = fit_mode(mode_idx, cases, K_sec, M_sec, T, Phi_sec, master_dofs, blade_t)
        j = K3_sec_idx.index(mode_idx)
        cached_Lambda = float(K3_sec[j][mode_idx, mode_idx])
        fit["cached_Lambda_original"] = cached_Lambda
        if "Lambda_fit" in fit:
            fit["ratio_cached_over_fit"] = cached_Lambda / fit["Lambda_fit"]
        out[mode_idx] = fit
        print(f"mode {mode_idx}: n={fit.get('n_points')} Lambda_fit={fit.get('Lambda_fit'):.4e} "
              f"R2={fit.get('fit_R2'):.5f} cached={cached_Lambda:.4e} "
              f"ratio={fit.get('ratio_cached_over_fit'):.3f}" if "Lambda_fit" in fit else f"mode {mode_idx}: {fit}")

    with open("tensor_fit_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
