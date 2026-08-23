# Figure captions (self-contained)

_Each caption states the split, the train/validation/test provenance, the plotted quantity, its units/normalization, and the meaning of annotations and thresholds (reviewer comment #9)._

**fig01_ablation_summary.png**

Stage-4 ablation summary. Bars compare the trained models on the held-out test set across four metrics: R^2 (dimensionless), MAPE (%), SMAPE (%), and the unphysical-prediction fraction (%, share of test samples whose predicted nonlinear amplitude exceeds the linear baseline on the resonance shoulder). Bar annotations give the numeric value; the R^2 axis is cropped to [~0.85, 1.005] for legibility. Models: A = plain MLP (baseline), B = PINN (physics loss, direct prediction), C = R-PINN ★ (residual prediction + physics loss, proposed), D = Residual-MLP (residual prediction, no physics loss), E = R-PINN trained without the curriculum. Data: held-out TEST split only — Stage-4 (mistuned, nonlinear) patterns that no model was trained or validated on (80/10/10 train/validation/test pattern split reproduced exactly from Step 5 via F:\Ansys PINN\ROM_data\step5_rpinn\step5_split.json; N = 30,042 converged HBM samples).

**fig02_per_mode_breakdown.png**

Per-mode accuracy on the held-out test set (Stage 4). Heatmap cells show R^2 (top row of panels) and MAPE in % for target modes [35, 34, 32] (ascending mode number, left to right) against each model. Colour encodes the metric value (shared colourbar per panel). Models: A = plain MLP (baseline), B = PINN (physics loss, direct prediction), C = R-PINN ★ (residual prediction + physics loss, proposed), D = Residual-MLP (residual prediction, no physics loss), E = R-PINN trained without the curriculum. Data: held-out TEST split only — Stage-4 (mistuned, nonlinear) patterns that no model was trained or validated on (80/10/10 train/validation/test pattern split reproduced exactly from Step 5 via F:\Ansys PINN\ROM_data\step5_rpinn\step5_split.json; N = 30,042 converged HBM samples).

**fig03_per_eo_breakdown.png**

Per-engine-order accuracy on the held-out test set (Stage 4). Grouped bars show R^2 (left panel, dimensionless) and MAPE (right panel, %) for engine orders [8, 5, 9], one bar group per model. Models: A = plain MLP (baseline), B = PINN (physics loss, direct prediction), C = R-PINN ★ (residual prediction + physics loss, proposed), D = Residual-MLP (residual prediction, no physics loss), E = R-PINN trained without the curriculum. Data: held-out TEST split only — Stage-4 (mistuned, nonlinear) patterns that no model was trained or validated on (80/10/10 train/validation/test pattern split reproduced exactly from Step 5 via F:\Ansys PINN\ROM_data\step5_rpinn\step5_split.json; N = 30,042 converged HBM samples).

**fig04_unphysical_fraction.png**

Unphysical-prediction fraction by model on the held-out test set (Stage 4). Bars give the percentage of test samples for which the predicted nonlinear amplitude |Q_nl| exceeds the closed-form linear baseline |Q_lin| near resonance — a physically forbidden energy gain for a passive cubic-hardening structure; lower is better. Models: A = plain MLP (baseline), B = PINN (physics loss, direct prediction), C = R-PINN ★ (residual prediction + physics loss, proposed), D = Residual-MLP (residual prediction, no physics loss), E = R-PINN trained without the curriculum. Data: held-out TEST split only — Stage-4 (mistuned, nonlinear) patterns that no model was trained or validated on (80/10/10 train/validation/test pattern split reproduced exactly from Step 5 via F:\Ansys PINN\ROM_data\step5_rpinn\step5_split.json; N = 30,042 converged HBM samples).

**fig05_frf_envelope_best_D.png**

Best-case frequency-response envelope for the proposed model (D) on the held-out test set (Stage 4). Curves plot modal nonlinear response amplitude |Q_nl| (dimensionless secondary-basis modal coordinate) versus excitation frequency (Hz); the case shown is the test FRF at the corresponding R^2 percentile (best / worst / median) for a single (mode, engine order, mistuning pattern). True (solid) vs. predicted (dashed) are overlaid. Data: held-out TEST split only — Stage-4 (mistuned, nonlinear) patterns that no model was trained or validated on (80/10/10 train/validation/test pattern split reproduced exactly from Step 5 via F:\Ansys PINN\ROM_data\step5_rpinn\step5_split.json; N = 30,042 converged HBM samples).

**fig06_frf_envelope_worst_D.png**

Worst-case frequency-response envelope for the proposed model (D) on the held-out test set (Stage 4). Curves plot modal nonlinear response amplitude |Q_nl| (dimensionless secondary-basis modal coordinate) versus excitation frequency (Hz); the case shown is the test FRF at the corresponding R^2 percentile (best / worst / median) for a single (mode, engine order, mistuning pattern). True (solid) vs. predicted (dashed) are overlaid. Data: held-out TEST split only — Stage-4 (mistuned, nonlinear) patterns that no model was trained or validated on (80/10/10 train/validation/test pattern split reproduced exactly from Step 5 via F:\Ansys PINN\ROM_data\step5_rpinn\step5_split.json; N = 30,042 converged HBM samples).

**fig07_frf_envelope_median_D.png**

Median-case frequency-response envelope for the proposed model (D) on the held-out test set (Stage 4). Curves plot modal nonlinear response amplitude |Q_nl| (dimensionless secondary-basis modal coordinate) versus excitation frequency (Hz); the case shown is the test FRF at the corresponding R^2 percentile (best / worst / median) for a single (mode, engine order, mistuning pattern). True (solid) vs. predicted (dashed) are overlaid. Data: held-out TEST split only — Stage-4 (mistuned, nonlinear) patterns that no model was trained or validated on (80/10/10 train/validation/test pattern split reproduced exactly from Step 5 via F:\Ansys PINN\ROM_data\step5_rpinn\step5_split.json; N = 30,042 converged HBM samples).

**fig08a_per_sector_best.png**

Best-case per-sector (per-blade) response on the held-out test set (Stage 4). Each curve is one blade sector's response amplitude |Q_nl,j| (dimensionless) versus excitation frequency (Hz); the eight sectors with the largest true peak amplitude are shown. y-axis zero-anchored. Data: held-out TEST split only — Stage-4 (mistuned, nonlinear) patterns that no model was trained or validated on (80/10/10 train/validation/test pattern split reproduced exactly from Step 5 via F:\Ansys PINN\ROM_data\step5_rpinn\step5_split.json; N = 30,042 converged HBM samples).

**fig08b_envelope_best.png**

Best-case envelope comparison on the held-out test set (Stage 4). Left axis: response-envelope amplitude |Q_nl| (dimensionless) vs. frequency (Hz), true vs. predicted (R-PINN, C); right axis (red): per-frequency envelope error in % of the true peak. Data: held-out TEST split only — Stage-4 (mistuned, nonlinear) patterns that no model was trained or validated on (80/10/10 train/validation/test pattern split reproduced exactly from Step 5 via F:\Ansys PINN\ROM_data\step5_rpinn\step5_split.json; N = 30,042 converged HBM samples).

**fig09a_per_sector_worst.png**

Worst-case per-sector (per-blade) response on the held-out test set (Stage 4). Each curve is one blade sector's response amplitude |Q_nl,j| (dimensionless) versus excitation frequency (Hz); the eight sectors with the largest true peak amplitude are shown. y-axis zero-anchored. Data: held-out TEST split only — Stage-4 (mistuned, nonlinear) patterns that no model was trained or validated on (80/10/10 train/validation/test pattern split reproduced exactly from Step 5 via F:\Ansys PINN\ROM_data\step5_rpinn\step5_split.json; N = 30,042 converged HBM samples).

**fig09b_envelope_worst.png**

Worst-case envelope comparison on the held-out test set (Stage 4). Left axis: response-envelope amplitude |Q_nl| (dimensionless) vs. frequency (Hz), true vs. predicted (R-PINN, C); right axis (red): per-frequency envelope error in % of the true peak. Data: held-out TEST split only — Stage-4 (mistuned, nonlinear) patterns that no model was trained or validated on (80/10/10 train/validation/test pattern split reproduced exactly from Step 5 via F:\Ansys PINN\ROM_data\step5_rpinn\step5_split.json; N = 30,042 converged HBM samples).

**fig10_AF_VLF_distribution.png**

Amplification-factor (AF) and vibration-localization-factor (VLF) correlation on the held-out test set (Stage 4). Scatter of predicted (R-PINN, C) vs. true AF (left) and VLF (right); both are dimensionless ratios (AF = max blade amplitude / tuned reference; VLF = spatial localization measure). The dashed line is the ideal y = x. Computed per FRF curve; N = 598 test FRFs. Data: held-out TEST split only — Stage-4 (mistuned, nonlinear) patterns that no model was trained or validated on (80/10/10 train/validation/test pattern split reproduced exactly from Step 5 via F:\Ansys PINN\ROM_data\step5_rpinn\step5_split.json; N = 30,042 converged HBM samples).

**fig11_R2_distribution_pie.png**

Distribution of per-FRF R^2 for the proposed R-PINN (C) on the held-out test set (Stage 4). Each wedge is the fraction of the 598 reconstructed test FRF curves whose R^2 falls in the labelled band (dimensionless). Data: held-out TEST split only — Stage-4 (mistuned, nonlinear) patterns that no model was trained or validated on (80/10/10 train/validation/test pattern split reproduced exactly from Step 5 via F:\Ansys PINN\ROM_data\step5_rpinn\step5_split.json; N = 30,042 converged HBM samples).

**fig12_freq_dev_pie.png**

Distribution of the true resonance frequency shift Δf/f (= δω) across the held-out test set (Stage 4). Wedges give the fraction of test FRFs whose peak shift falls in each labelled band, in %; Δf/f is the relative shift of the resonance peak from the linear resonance. N = 598 test FRFs. Data: held-out TEST split only — Stage-4 (mistuned, nonlinear) patterns that no model was trained or validated on (80/10/10 train/validation/test pattern split reproduced exactly from Step 5 via F:\Ansys PINN\ROM_data\step5_rpinn\step5_split.json; N = 30,042 converged HBM samples).

**fig13_mistuning_variance_pie.png**

Composition of the held-out test set by mistuning family. Wedges give the fraction of test patterns drawn from each mistuning class (standard-deviation level crossed with spatial correlation length). This describes the split itself, not a model prediction. Data: held-out TEST split only — Stage-4 (mistuned, nonlinear) patterns that no model was trained or validated on (80/10/10 train/validation/test pattern split reproduced exactly from Step 5 via F:\Ansys PINN\ROM_data\step5_rpinn\step5_split.json; N = 30,042 converged HBM samples).

**fig14_test_size_robustness.png**

Robustness of reported metrics to test-subsample size (held-out test set, Stage 4). x-axis: number of test FRFs drawn; y-axis: mean error (|δω| reported as an absolute error in percentage points; all other quantities as relative error in %). Shaded band is the bootstrap spread over resamples. Data: held-out TEST split only — Stage-4 (mistuned, nonlinear) patterns that no model was trained or validated on (80/10/10 train/validation/test pattern split reproduced exactly from Step 5 via F:\Ansys PINN\ROM_data\step5_rpinn\step5_split.json; N = 30,042 converged HBM samples).

**fig15_gamma_per_mode.png**

Learned per-mode residual gate γ_k for the R-PINN models. y-axis: γ_k = σ(g_k) ∈ (0, 1), the dimensionless learned weight applied to the network's cubic-hardening correction ΔQ for each target mode [35, 34, 32] (ascending). This is a learned model parameter, not a test measurement. Models: A = plain MLP (baseline), B = PINN (physics loss, direct prediction), C = R-PINN ★ (residual prediction + physics loss, proposed), D = Residual-MLP (residual prediction, no physics loss), E = R-PINN trained without the curriculum.

**fig16_hardening_signature.png**

Hardening signature on the held-out test set (Stage 4): resonance frequency shift Δf/f (= δω, %, y-axis) versus peak modal amplitude |Q_nl|_max (dimensionless, x-axis). Left panel = ground-truth AFT-HBM; right panel = proposed R-PINN (C). Colour is 2-D histogram density (FRF count per hexbin); the white line is the binned median with the shaded inter-quartile band; the dotted red line marks zero shift. N = 598 test FRFs. Data: held-out TEST split only — Stage-4 (mistuned, nonlinear) patterns that no model was trained or validated on (80/10/10 train/validation/test pattern split reproduced exactly from Step 5 via F:\Ansys PINN\ROM_data\step5_rpinn\step5_split.json; N = 30,042 converged HBM samples).

**fig17_phase_preservation.png**

Phase-preservation check on the held-out test set (Stage 4). Compares predicted vs. true response phase (radians) for R-PINN (C); annotations report the phase-error statistic. Data: held-out TEST split only — Stage-4 (mistuned, nonlinear) patterns that no model was trained or validated on (80/10/10 train/validation/test pattern split reproduced exactly from Step 5 via F:\Ansys PINN\ROM_data\step5_rpinn\step5_split.json; N = 30,042 converged HBM samples).

**fig18_h3_h1_ratio.png**

Third-to-first harmonic energy ratio on the held-out test set (Stage 4). x-axis: |Q_h3| / |Q_nl,h1|, the dimensionless ratio of third-harmonic to fundamental modal amplitude (a measure of cubic-nonlinear energy content); y-axis: number of test samples. Data: held-out TEST split only — Stage-4 (mistuned, nonlinear) patterns that no model was trained or validated on (80/10/10 train/validation/test pattern split reproduced exactly from Step 5 via F:\Ansys PINN\ROM_data\step5_rpinn\step5_split.json; N = 30,042 converged HBM samples).

**fig19_training_curves.png**

Validation-R^2 training curves per curriculum stage (S1 tuned-linear → S2 mistuned-linear → S3 tuned-nonlinear → S4 mistuned-nonlinear). x-axis: epoch; y-axis: validation R^2 (dimensionless), evaluated on the VALIDATION split. These are validation-set curves, not test metrics. Models: A = plain MLP (baseline), B = PINN (physics loss, direct prediction), C = R-PINN ★ (residual prediction + physics loss, proposed), D = Residual-MLP (residual prediction, no physics loss), E = R-PINN trained without the curriculum.

**fig20_residual_distribution.png**

Per-sample relative-error distribution for the proposed model (D) on the held-out test set (Stage 4). x-axis: per-sample relative error on |Q_nl| (%); y-axis: number of samples. Data: held-out TEST split only — Stage-4 (mistuned, nonlinear) patterns that no model was trained or validated on (80/10/10 train/validation/test pattern split reproduced exactly from Step 5 via F:\Ansys PINN\ROM_data\step5_rpinn\step5_split.json; N = 30,042 converged HBM samples).

**fig21_backbone_arc_continuation.png**

Nonlinear backbone / arc-continuation FRF stack on the held-out test set (Stage 4). Curves trace modal amplitude |Q_nl| (dimensionless) versus excitation frequency (Hz) across force levels for a single clean-backbone test pattern; f_lin marks the linear resonance. The right-migrating peak locus is the hardening backbone the surrogate must reproduce. Data: held-out TEST split only — Stage-4 (mistuned, nonlinear) patterns that no model was trained or validated on (80/10/10 train/validation/test pattern split reproduced exactly from Step 5 via F:\Ansys PINN\ROM_data\step5_rpinn\step5_split.json; N = 30,042 converged HBM samples).

**fig22_backbone_global_scatter.png**

Global backbone scatter on the held-out test set (Stage 4). Each point is one test FRF: peak modal amplitude |Q_nl|_max (dimensionless, y-axis) versus its resonance shift δω = (ω_peak − ω_lin)/ω_lin (%, x-axis). Density shading shows where the test FRFs concentrate. N = 598 test FRFs. Data: held-out TEST split only — Stage-4 (mistuned, nonlinear) patterns that no model was trained or validated on (80/10/10 train/validation/test pattern split reproduced exactly from Step 5 via F:\Ansys PINN\ROM_data\step5_rpinn\step5_split.json; N = 30,042 converged HBM samples).

**fig23_backbone_per_model.png**

Per-model backbone comparison on the held-out test set (Stage 4). Peak modal amplitude |Q_nl|_max (dimensionless) versus resonance shift δω (%) for each model, so the eye can compare how each architecture reproduces the hardening backbone. Models: A = plain MLP (baseline), B = PINN (physics loss, direct prediction), C = R-PINN ★ (residual prediction + physics loss, proposed), D = Residual-MLP (residual prediction, no physics loss), E = R-PINN trained without the curriculum. Data: held-out TEST split only — Stage-4 (mistuned, nonlinear) patterns that no model was trained or validated on (80/10/10 train/validation/test pattern split reproduced exactly from Step 5 via F:\Ansys PINN\ROM_data\step5_rpinn\step5_split.json; N = 30,042 converged HBM samples).
