# -*- coding: utf-8 -*-
"""Proper, careful R-PINN-vs-FE frequency-sweep backbone comparison,
built from scratch using the ROM's own closed-form linear solver
(Step4.solve_linear_frf) plus Step5's exact feature-engineering formulas
-- not reused (coarse, jittered) dataset rows, which an earlier attempt
this session found unreliable (edge-truncation artifacts, argmax noise).

Cross-validated at the linear limit (lowest target u/t, where the R-PINN's
own amplitude gate is near zero) against the already-trusted eigenvalue-
based MAC-tracked ROM prediction from the Point-1 comparison before
trusting anything from this script.
"""
import os, sys, json, time
sys.path.insert(0, r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision")
import numpy as np
import torch
import Step4 as S4
import Step5 as S5
import Step6 as S6

LOG = []
def log(msg):
    print(msg, flush=True)
    LOG.append(msg)


def main():
    log("Loading Step 1-3 data + mistuned matrices for pattern 103...")
    d = S4.load_all_step_data()
    dKb, dMb = S4.build_per_blade_sensitivities(d)

    import h5py
    with h5py.File(os.path.join(S4.CONFIG['data_dir'], 'step4', 'step4_rpinn_dataset.h5'), 'r') as f:
        delta = f['mistuning']['patterns'][103]
    K_mis, M_mis, C_mis = S4.assemble_mistuned_matrices(d, delta, dKb, dMb)

    mode, EO = 35, 8
    F_base = S4.build_eo_forcing(d, EO)
    f_lin = float(d.freqs_sec[mode])

    log("Loading R-PINN model C + Step5 dataset meta (for Q_p99 / omega_lin norm constants)...")
    CFG = S5.CFG
    stages, meta = S5.load_dataset(S5.DEFAULT_H5_PATH, S5.DEFAULT_CAL_PATH, CFG)
    device = torch.device("cpu")
    model, bundle = S6.load_bundle_and_model(
        __import__("pathlib").Path(os.path.join(S5.DEFAULT_OUT_DIR, "model_bundle_C.pt")),
        {"C": S5.ModelC_RPINN}, CFG, device)
    model.eval()

    mode_compact, eo_compact = 0, 1  # confirmed mapping: mode 35->0, EO 8->1
    Q_p99 = float(meta['Q_p99_per_mode'][mode_compact])
    omega_lin_b = float(meta['omega_lin_per_mode'][mode_compact])
    halfwidth_rel = 0.008  # Step4.CONFIG['freq_sweep_halfwidth_rel']
    n_sec = 50

    def rpinn_backbone(target_uot, n_freq=241, span_rel=0.06):
        alpha = S4.calibrate_force_scale(d, mode, EO, F_base, target_uot)
        f_center = f_lin
        freqs = np.linspace(f_center * (1 - span_rel), f_center * (1 + span_rel), n_freq)
        Q_pred_l2 = np.zeros(n_freq)
        Q_lin_l2 = np.zeros(n_freq)
        for i, fq in enumerate(freqs):
            om = 2 * np.pi * fq
            Q_lin_c = S4.solve_linear_frf(K_mis, M_mis, C_mis, om, alpha * F_base)
            Q_lin_re = np.concatenate([Q_lin_c.real, Q_lin_c.imag]).astype(np.float32)
            # Track mode 35's OWN modal amplitude, not the global L2 norm
            # over all 50 modes -- the EO-8 forcing excites the whole tight
            # 1B cluster, so a global-norm peak can lock onto a NEIGHBORING
            # mode's resonance instead of mode 35's, unlike the eigenvalue-
            # based MAC-tracking calc this is being cross-validated against.
            Q_lin_l2[i] = np.abs(Q_lin_c[mode])

            uot_here = target_uot  # fixed force level across the sweep (matches dataset convention)
            log_uot = np.log10(max(uot_here, 1e-12))
            log_uot_norm = np.clip((log_uot + 4.5) / 1.5, -3, 3)
            omega_tilde = np.clip((om - omega_lin_b) / (halfwidth_rel * omega_lin_b + 1e-30), -3, 3)

            b = dict(
                mode_idx=torch.tensor([mode_compact], dtype=torch.long),
                eo_idx=torch.tensor([eo_compact], dtype=torch.long),
                force_uot=torch.tensor([uot_here], dtype=torch.float32),
                log_uot_norm=torch.tensor([log_uot_norm], dtype=torch.float32),
                omega=torch.tensor([om], dtype=torch.float32),
                omega_tilde=torch.tensor([omega_tilde], dtype=torch.float32),
                direction=torch.tensor([1.0], dtype=torch.float32),
                delta=torch.tensor(delta[None, :], dtype=torch.float32),
                Q_lin=torch.tensor(Q_lin_re[None, :], dtype=torch.float32),
                Q_lin_norm=torch.tensor((Q_lin_re / Q_p99)[None, :], dtype=torch.float32),
                Q_nl_norm=torch.zeros(1, 2 * n_sec, dtype=torch.float32),
            )
            with torch.no_grad():
                pred = model(b)
            Q_pred_norm = pred['Q_nl_pred'].numpy()[0]
            Q_pred = Q_pred_norm * Q_p99
            # same mode-35-only convention as Q_lin_l2 above (Q_pred is the
            # full 50-mode [re|im] response vector, physical-basis indexed)
            Q_pred_l2[i] = float(np.hypot(Q_pred[mode], Q_pred[n_sec + mode]))
        return freqs, Q_pred_l2, Q_lin_l2

    # ── Cross-validation at the LOWEST amplitude: R-PINN's gate should be
    # ~0 there, so its peak should closely track the pure-linear ROM peak,
    # which itself should match the earlier trusted eigenvalue-based
    # MAC-tracked prediction (2.978% at the linear limit for pattern 103).
    log("Cross-validating at low amplitude (gate near 0)...")
    freqs, Qp, Ql = rpinn_backbone(1e-5, n_freq=241, span_rel=0.06)
    peak_lin_i = int(np.argmax(Ql))
    peak_rpinn_i = int(np.argmax(Qp))
    df_lin = (freqs[peak_lin_i] - f_lin) / f_lin * 100
    df_rpinn = (freqs[peak_rpinn_i] - f_lin) / f_lin * 100
    log(f"  linear-ROM peak: f={freqs[peak_lin_i]:.4f} Hz df/f={df_lin:.4f}%  "
        f"(sweep edges: {freqs[0]:.2f}-{freqs[-1]:.2f} Hz, edge artifact: {peak_lin_i in (0,len(freqs)-1)})")
    log(f"  R-PINN peak (should closely match, gate~0): f={freqs[peak_rpinn_i]:.4f} Hz df/f={df_rpinn:.4f}%")
    log(f"  reference (eigenvalue-based, MAC-tracked, from earlier REVISION_PLAN entry): 2.978%")
    ok = bool(abs(df_lin - 2.978) < 0.5 and abs(df_rpinn - df_lin) < 0.5)
    log(f"  CROSS-VALIDATION {'PASSED' if ok else 'FAILED'}")

    results = {}
    if ok:
        for u in [0.0006, 0.0012, 0.0019]:
            freqs, Qp, Ql = rpinn_backbone(u, n_freq=241, span_rel=0.06)
            peak_i = int(np.argmax(Qp))
            df = (freqs[peak_i] - f_lin) / f_lin * 100
            at_edge = bool(peak_i in (0, len(freqs) - 1))
            log(f"u/t={u}: R-PINN peak f={freqs[peak_i]:.4f} Hz df/f={df:.4f}%  "
                f"(edge artifact: {at_edge})")
            results[u] = dict(f_peak=float(freqs[peak_i]), df_pct=float(df), edge_artifact=at_edge)
    else:
        log("Cross-validation failed -- NOT trusting the amplitude sweep, reporting nothing further.")

    out = dict(cross_validation=dict(df_lin=float(df_lin), df_rpinn=float(df_rpinn), passed=ok), results=results)
    out_path = r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision\fe_validation\rpinn_dense_backbone_sweep_results.json"
    json.dump(out, open(out_path, "w"), indent=2)
    with open(r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision\fe_validation\rpinn_dense_backbone_sweep_log.txt", "w") as f:
        f.write("\n".join(LOG))
    log(f"saved: {out_path}")


if __name__ == "__main__":
    main()
