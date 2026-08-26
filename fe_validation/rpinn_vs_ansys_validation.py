# -*- coding: utf-8 -*-
"""R-PINN prediction vs. independent full-order ANSYS FE validation.

Ground truth: forced_harmonic_v2_results.json -- real ANSYS Mechanical APDL
full-order (75,807-DOF) nonlinear forced-harmonic response (static NLGEOM
prestress to the target amplitude, PERTURB,HARMONIC restart with real modal
damping), evaluated at the exact linear resonance frequency for each
(mode, u/t) condition. This full-order FE computation is entirely
independent of the AFT-HBM/ROM pipeline that generates R-PINN's training
data -- R-PINN never sees this data or anything derived from it during
training -- so comparing R-PINN's prediction against it is a genuine
out-of-pipeline validation of the surrogate itself, not just a check that
R-PINN reproduces the model used to generate its own training set.

For each ANSYS case, we evaluate the trained R-PINN (Model C) at the same
(mode, EO, u/t, frequency=f_lin, tuned baseline) condition and compare its
predicted modal response amplitude directly against the ANSYS result.
"""
import os, sys, json
sys.path.insert(0, r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision")
import numpy as np
import torch
import Step4 as S4
import Step5 as S5
import Step6 as S6

FE_RESULTS_PATH = r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision\fe_validation\forced_harmonic_v2_results.json"
OUT_PATH = r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision\fe_validation\rpinn_vs_ansys_results.json"


def main():
    print("Loading Step 1-4 ROM data (tuned baseline)...")
    d = S4.load_all_step_data()
    n_sec = d.n_sec
    K, M, C = d.K_sec, d.M_sec, d.C_sec

    print("Loading R-PINN Model C checkpoint + Step5 dataset meta...")
    CFG = S5.CFG
    stages, meta = S5.load_dataset(S5.DEFAULT_H5_PATH, S5.DEFAULT_CAL_PATH, CFG)
    device = torch.device("cpu")
    model, bundle = S6.load_bundle_and_model(
        __import__("pathlib").Path(os.path.join(S5.DEFAULT_OUT_DIR, "model_bundle_C.pt")),
        {"C": S5.ModelC_RPINN}, CFG, device)
    model.eval()

    mode_to_compact = {35: 0, 34: 1, 32: 2}
    eo_compact_map = meta['eo_compact_map']
    Q_p99_all = meta['Q_p99_per_mode']
    omega_lin_all = meta['omega_lin_per_mode']
    halfwidth_rel = 0.008

    with open(FE_RESULTS_PATH) as f:
        fe_cases = json.load(f)

    zero_delta = np.zeros(36, dtype=np.float32)  # tuned baseline: no mistuning
    results = []

    for case in fe_cases:
        mode = case['mode_idx']
        uot = case['u_over_t']
        f_lin = case['f_lin_Hz']
        q_fe = complex(case['q_resp_real'], case['q_resp_imag'])
        amp_fe = abs(q_fe)

        mc = mode_to_compact[mode]
        ec = int(eo_compact_map[mc])
        EO = int(meta['selected_eos'][mc])
        Q_p99 = float(Q_p99_all[mc])
        omega_lin_b = float(omega_lin_all[mc])

        F_base = S4.build_eo_forcing(d, EO)
        alpha = S4.calibrate_force_scale(d, mode, EO, F_base, uot)
        F_c = alpha * F_base

        om = 2 * np.pi * f_lin
        Q_lin_c = S4.solve_linear_frf(K, M, C, om, F_c)
        Q_lin_re = np.concatenate([Q_lin_c.real, Q_lin_c.imag]).astype(np.float32)

        log_uot = np.log10(max(uot, 1e-12))
        log_uot_norm = np.clip((log_uot + 4.5) / 1.5, -3, 3)
        omega_tilde = np.clip((om - omega_lin_b) / (halfwidth_rel * omega_lin_b + 1e-30), -3, 3)

        b = dict(
            mode_idx=torch.tensor([mc], dtype=torch.long),
            eo_idx=torch.tensor([ec], dtype=torch.long),
            force_uot=torch.tensor([uot], dtype=torch.float32),
            log_uot_norm=torch.tensor([log_uot_norm], dtype=torch.float32),
            omega=torch.tensor([om], dtype=torch.float32),
            omega_tilde=torch.tensor([omega_tilde], dtype=torch.float32),
            direction=torch.tensor([1.0], dtype=torch.float32),
            delta=torch.tensor(zero_delta[None, :], dtype=torch.float32),
            Q_lin=torch.tensor(Q_lin_re[None, :], dtype=torch.float32),
            Q_lin_norm=torch.tensor((Q_lin_re / Q_p99)[None, :], dtype=torch.float32),
            Q_nl_norm=torch.zeros(1, 2 * n_sec, dtype=torch.float32),
        )
        with torch.no_grad():
            pred = model(b)
        Q_pred_norm = pred['Q_nl_pred'].numpy()[0]
        Q_pred = Q_pred_norm * Q_p99
        q_rpinn = complex(Q_pred[mode], Q_pred[n_sec + mode])
        amp_rpinn = abs(q_rpinn)
        amp_lin = abs(Q_lin_c[mode])

        pct_err = 100.0 * abs(amp_rpinn - amp_fe) / amp_fe

        rec = dict(mode_idx=mode, u_over_t=uot, f_lin_Hz=f_lin,
                   amp_fe_ansys=amp_fe, amp_rpinn=amp_rpinn, amp_linear_rom=amp_lin,
                   pct_error_rpinn_vs_fe=pct_err)
        results.append(rec)
        print(f"mode {mode}  u/t={uot}  ANSYS={amp_fe:.4e}  R-PINN={amp_rpinn:.4e}  "
              f"linear-ROM={amp_lin:.4e}  R-PINN error={pct_err:.2f}%")

    json.dump(results, open(OUT_PATH, "w"), indent=2)
    print("saved", OUT_PATH)


if __name__ == "__main__":
    main()
