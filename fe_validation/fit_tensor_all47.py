# -*- coding: utf-8 -*-
"""Fit Lambda_kkkk for all 47 newly-rebuilt modes, using the exact same
methodology as fit_tensor_v2_corrected.py (validated on modes 35/34/32):
domega^2 = 0.5 * amp^2 * Lambda_kkkk, amp = (u/t * blade_t) / vector_mag_max,
weighted least squares with weight = MAC^2, MAC >= 0.80 filter.
"""
import numpy as np
import json

ROM_DIR = r"F:\Ansys PINN\ROM_data"


def load_refs():
    K_sec = np.load(rf"{ROM_DIR}\K_sec.npy")
    M_sec = np.load(rf"{ROM_DIR}\M_sec.npy")
    K3_sec = np.load(rf"{ROM_DIR}\K3_sec.npy")
    K3_sec_idx = np.load(rf"{ROM_DIR}\K3_sec_idx.npy").astype(int).tolist()
    Phi_full = np.load(rf"{ROM_DIR}\Phi_all_modes.npy")
    mode_node_ids = np.load(rf"{ROM_DIR}\mode_node_ids.npy")
    tip_map = np.load(rf"{ROM_DIR}\bladetip_per_blade_map.npy", allow_pickle=True).item()
    tip_nodes = np.unique(np.concatenate([np.asarray(v) for v in tip_map.values()]))
    tip_set = set(int(x) for x in tip_nodes.tolist())
    tip_mask = np.array([int(n) in tip_set for n in mode_node_ids.tolist()])
    blade_t = json.load(open(rf"{ROM_DIR}\blade_geometry.json"))["blade_thickness_mean_m"]
    return K_sec, M_sec, K3_sec, K3_sec_idx, Phi_full, tip_mask, blade_t


def fit_mode(mode_idx, cases, K_sec, M_sec, Phi_full, tip_mask, blade_t, mac_min=0.80):
    f_lin = np.sqrt(K_sec[mode_idx, mode_idx] / M_sec[mode_idx, mode_idx]) / (2 * np.pi)
    shape = Phi_full[:, :, mode_idx]
    mag = np.linalg.norm(shape, axis=1)
    vector_mag_max = mag[tip_mask].max()

    xs, ys, macs, uots = [], [], [], []
    for r in cases:
        if r.get("mode_idx") != mode_idx or "error" in r:
            continue
        mac = r.get("mac_value", 0.0)
        if mac < mac_min:
            continue
        uot = r["u_over_t"]
        amp = (uot * blade_t) / vector_mag_max
        f_new = f_lin * (1 + r["delta_f_over_f_pct"] / 100.0)
        domega2 = (2 * np.pi * f_new) ** 2 - (2 * np.pi * f_lin) ** 2
        xs.append(0.5 * amp ** 2)
        ys.append(domega2)
        macs.append(mac)
        uots.append(uot)

    xs = np.array(xs); ys = np.array(ys); macs = np.array(macs)
    if len(xs) < 2:
        return dict(mode_idx=mode_idx, n_points=len(xs), f_lin_Hz=float(f_lin),
                    error="fewer than 2 clean (MAC>=0.80) points")

    w = macs ** 2
    Lambda_fit = float(np.sum(w * xs * ys) / np.sum(w * xs * xs))
    resid = ys - Lambda_fit * xs
    ss_res = float(np.sum(w * resid ** 2))
    ss_tot = float(np.sum(w * (ys - np.average(ys, weights=w)) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return dict(mode_idx=mode_idx, n_points=len(xs), f_lin_Hz=float(f_lin),
                vector_mag_max=float(vector_mag_max), Lambda_fit=Lambda_fit, fit_R2=r2,
                mac_range=[float(macs.min()), float(macs.max())],
                points=[dict(u_over_t=u, x=float(x), y=float(y), mac=float(m))
                        for u, x, y, m in zip(uots, xs, ys, macs)])


def main():
    K_sec, M_sec, K3_sec, K3_sec_idx, Phi_full, tip_mask, blade_t = load_refs()
    with open("tensor_rebuild_results_all47.json", encoding="utf-8") as f:
        cases = json.load(f)

    already_done = {35, 34, 32}
    all_modes = [m for m in range(50) if m not in already_done]

    out = {}
    n_ok, n_fail = 0, 0
    for mode_idx in all_modes:
        fit = fit_mode(mode_idx, cases, K_sec, M_sec, Phi_full, tip_mask, blade_t)
        j = K3_sec_idx.index(mode_idx)
        cached_Lambda = float(K3_sec[j][mode_idx, mode_idx])
        fit["cached_Lambda_original"] = cached_Lambda
        if "Lambda_fit" in fit:
            fit["ratio_cached_over_fit"] = cached_Lambda / fit["Lambda_fit"] if fit["Lambda_fit"] != 0 else float("nan")
            n_ok += 1
            print(f"mode {mode_idx:2d}: n={fit['n_points']} Lambda_fit={fit['Lambda_fit']:.4e} "
                  f"R2={fit['fit_R2']:.5f} cached={cached_Lambda:.4e} "
                  f"ratio={fit['ratio_cached_over_fit']:7.3f}  mac_range={fit['mac_range']}")
        else:
            n_fail += 1
            print(f"mode {mode_idx:2d}: FAILED - {fit.get('error')}")
        out[mode_idx] = fit

    with open("tensor_fit_results_all47.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n{n_ok} modes fit successfully, {n_fail} modes need attention")


if __name__ == "__main__":
    main()
