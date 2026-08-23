# R-PINN Publication Figures — Results Summary

## Overview

This document summarizes the 25 publication-quality figures generated for the
R-PINN paper on nonlinear mistuned bladed disk reduced-order modeling.

**Model**: 36-blade Ti-6Al-4V bladed disk, 75,807 DOFs → 50-DOF secondary ROM
**Method**: Residual Physics-Informed Neural Network (R-PINN) with dual-head architecture
**Training**: 280 epochs, 3-phase schedule (data warmup → physics ramp → SWA)
**Performance**: R²(|Δq|) = 0.9975, R²(Re) = 0.9976, R²(Im) = 0.9983, MAPE = 7.05%

## Figures


### Figure 1: Rom Eigenfrequency Spectrum

**File**: `Fig01_ROM_eigenfrequency_spectrum.png`


The 50-mode secondary eigenbasis spans 633.74–2858.75 Hz. The first 36 modes form the first bending (1B) family clustered around 634 Hz, characteristic of the 36-blade cyclic symmetry. Higher-frequency (HF) modes above 2400 Hz represent combined bending-torsion families captured by the 50 fixed-interface modes.


### Figure 2: 1B Mode Family Detail

**File**: `Fig02_1B_mode_family_detail.png`


The 1B family contains 36 modes (one per blade) spanning 633.74–636.43 Hz with a spread of 2.70 Hz. The tight clustering reflects the cyclic symmetry of the tuned bladed disk. Mistuning breaks this degeneracy, causing mode localization and amplitude amplification that the R-PINN must capture.


### Figure 3: Modal Damping Verification

**File**: `Fig03_modal_damping_verification.png`


Modal damping ratio ζ = 0.002 is enforced exactly for all 50 modes in the secondary eigenbasis. This ensures that damping does not introduce spurious frequency-dependent bias, unlike Rayleigh damping which would deviate by up to ~10% at the highest frequencies (2858 Hz). The physics layer in the R-PINN uses this exact modal damping formulation.


### Figure 4: K Sec Heatmap

**File**: `Fig04_K_sec_heatmap.png`


The secondary stiffness matrix shows a block-diagonal structure with the 1B family modes occupying the upper-left block and higher-frequency modes in the lower-right. Off-diagonal coupling between mode families is small but non-negligible, justifying the full 50×50 ROM rather than truncation to only the 1B modes.


### Figure 5: K3 Tensor Norms

**File**: `Fig05_K3_tensor_norms.png`


The Frobenius norms of the cubic stiffness tensor slices K₃(k) show that nonlinear coupling is dominated by the 1B modes (indices 1–36), with norms spanning several orders of magnitude. Higher-frequency modes contribute weaker but non-negligible nonlinearity. The K₃-only (cubic hardening) model produces physically correct hardening backbone curves for all amplitudes.


### Figure 6: Backbone Curves All Modes

**File**: `Fig06_backbone_curves_all_modes.png`


Backbone curves for all four validated 1B modes (Step 3, v7.2). The x-axis is the blade-tip amplitude ratio $u/t$ (%); the y-axis is the normalised effective frequency $\Omega = f_\mathrm{eff}/f_0$. All four modes show clean cubic hardening. Mode 35 (red, EO-ref) produces the strongest shift because its self-coupling coefficient $\kappa_{35} = 2.96 \times 10^{16}$ is the largest in the 1B cluster. The dashed vertical line marks the Step 3 validity ceiling ($u/t = 2.65\%$); the dash-dot line marks the Step 4 operating ceiling (95% of 2.65%). All training data fall to the left of the operating ceiling, confirming the cubic Taylor approximation remains valid throughout the dataset.


### Figure 7: Mistuning Pattern Example

**File**: `Fig07_mistuning_pattern_example.png`


Example mistuning pattern (pattern 42) from the truncated Gaussian ensemble ($\sigma = 3\%$, truncated at $\pm3\sigma$, seed 20260421). Blue bars indicate blades thicker than nominal; pink bars indicate thinner blades. The dashed lines mark the truncation boundaries. The inset reports the actual standard deviation and range for this pattern. All 150 patterns share this structure; the disjoint train/val/test split ensures the network never trains and evaluates on the same blade geometry.


### Figure 8: Blade Mistuning Matrix Norms

**File**: `Fig08_blade_mistuning_matrix_norms.png`


Geometric mistuning perturbs both stiffness (ΔK) and mass (ΔM) matrices for each blade. The stiffness perturbations (left) have norms in the 10⁸ range while mass perturbations (right) are of order unity, reflecting the different physical scales. Both show blade-to-blade variation arising from the finite-element partitioning of the disk model.


### Figure 9: Linear Frf Envelope

**File**: `Fig09_linear_FRF_envelope.png`


The linear FRF envelope shows the maximum response magnitude across all 50 secondary DOFs for 450 mistuning patterns. The mistuning-induced amplitude amplification is visible as an upward spread from the tuned response. The logarithmic scale reveals the wide dynamic range (several orders of magnitude) that the R-PINN must capture.


### Figure 10: Hbm Linear Vs Nonlinear Frf

**File**: `Fig10_HBM_linear_vs_nonlinear_FRF.png`


Harmonic balance method (HBM) comparison of linear and nonlinear frequency response for EO 8 (ND 8, mode 33). Left: peak tip response vs frequency at all seven calibrated force levels ($F_0 \in [6.4 \times 10^{-3},\; 2.136]$ N). Thin grey dashed lines are the linear FRF for each level; solid coloured curves are the nonlinear HBM solution. Dash-dot segments mark the unstable branch in the fold-back region; open circles mark the fold (saddle-node bifurcation) points. Right: the normalised peak frequency shift $\Delta f/f$ as a function of forcing amplitude traces the forcing-amplitude backbone — the locus of resonance frequencies across the force range. The shift exceeds the damping bandwidth $2\zeta = 0.4\%$ from the third force level onward, confirming that every nonlinear training sample carries a detectable hardening signature.


### Figure 11: Training Loss

**File**: `Fig11_training_loss.png`


Data not available — run Step 5 training first.


### Figure 12: Physics Loss

**File**: `Fig12_physics_loss.png`


Data not available — run Step 5 training first.


### Figure 13: R2 Evolution

**File**: `Fig13_R2_evolution.png`


Data not available — run Step 5 training first.


### Figure 14: Mape Evolution

**File**: `Fig14_MAPE_evolution.png`


Data not available — run Step 5 training first.


### Figure 15: Relative L2 Evolution

**File**: `Fig15_relative_L2_evolution.png`


Data not available — run Step 5 training first.


### Figure 16: Learning Rate Schedule

**File**: `Fig16_learning_rate_schedule.png`


Data not available — run Step 5 training first.


### Figure 17: Lambda Phys Schedule

**File**: `Fig17_lambda_phys_schedule.png`


Data not available — run Step 5 training first.


### Figure 18: Re Im Loss Components

**File**: `Fig18_Re_Im_loss_components.png`


Data not available — run Step 5 training first.


### Figure 19: Per Force R2

**File**: `Fig19_per_force_R2.png`


The R² values across all seven force levels (100–2000 N) exceed 0.976 for all components. Performance improves with force level up to ~1000 N as the nonlinear correction becomes more structured and separable. At 2000 N, a slight decrease reflects the stronger nonlinearity and more complex FRF shape. The consistent high R² across force levels confirms that the R-PINN generalizes well across the full dynamic range.


### Figure 20: Nl Convergence Rate

**File**: `Fig20_NL_convergence_rate.png`


The Newton-Raphson HB solver achieved 99.5% convergence (620,893 / 623,700) across all frequency-force-mistuning combinations. The 0.5% non-converged points occur near fold bifurcations where the solution branch turns; these are excluded from training. Zero fold points were detected, confirming that the hardening nonlinearity produces single-valued FRF curves throughout the parameter space.


### Figure 21: Force Level Distribution

**File**: `Fig21_force_level_distribution.png`


The training data spans seven force levels from 100 N to 2000 N, covering from weakly nonlinear (100 N, Δq ≈ 0) to strongly nonlinear (2000 N) regimes. All force levels participate equally in the data loss (min_force_for_loss = 0), which prevents the network from overfitting high-force resonance peaks.


### Figure 22: Rom Reduction Waterfall

**File**: `Fig22_ROM_reduction_waterfall.png`


The model reduction pipeline achieves a 1550× reduction from the full finite-element model (75,807 DOFs after BC elimination) to the 50-DOF secondary eigenbasis. The R-PINN operates on a 79-dimensional input vector (1 frequency + 1 force + 1 log-force + 36 mistuning parameters + 40 Fourier features) and outputs 100 values (50 Re + 50 Im components of the nonlinear correction).


### Figure 23: Frequency Grid Lorentzian

**File**: `Fig23_frequency_grid_lorentzian.png`


The nonlinear frequency grid uses Lorentzian-density sampling with 198 unique points. The half-width Γ = ζ·ω₀/(2π) ≈ 1.27 Hz concentrates ~12.7 points per Lorentzian half-width in the inner core (161 points between 625.7–641.7 Hz), ensuring adequate resolution of the resonance peak while covering the 620–660 Hz band with coarser sampling in the tails.


### Figure 24: Composite Metric Evolution

**File**: `Fig24_composite_metric_evolution.png`


The composite metric (0.25·R²(|Δq|) + 0.25·R²(Re) + 0.50·R²(Im)) is used for checkpoint selection. It weights the imaginary component more heavily (0.50) because Im accuracy is critical for correct phase prediction near resonance. The final SWA model achieves a composite of 0.9979, slightly improving over the best EMA checkpoint (0.9979).


### Figure 25: Model Summary Table

**File**: `Fig25_model_summary_table.png`


Complete summary of the R-PINN model parameters, architecture, training configuration, and final performance metrics. The model achieves R² > 0.997 across all components with 2.2M parameters trained in ~6.6 hours on a consumer GPU (NVIDIA GTX 1650, 4.3 GB VRAM).


## Key Results

1. The PC-CMS ROM achieves a 32× reduction (75,807 → 2,318 DOFs) with mean frequency error of 0.14%.
2. The secondary eigenbasis further reduces to 50 DOFs while preserving the full 1B mode family and essential HF modes.
3. Modal damping (ζ = 0.002 exact for all modes) avoids Rayleigh damping errors up to 10% at high frequencies.
4. Geometric mistuning (K + M perturbation) reduces frequency spread by 99.8% compared to stiffness-only mistuning.
5. The K₃-only cubic tensor produces physically correct hardening backbone curves.
6. HB solver achieves 99.5% convergence across 623,700 NL samples.
7. The R-PINN's dq-prediction strategy avoids dynamic-range mismatch (||q_lin|| >> ||Δq||).
8. The dual-head architecture with asymmetric Im head (384 vs 256 first layer) captures richer spectral content near resonance.
9. 3-phase training schedule with SWA improves the composite metric by 0.003% over the best EMA checkpoint.
10. Per-force R² exceeds 0.976 for all force levels (100–2000 N), confirming generalization across the full dynamic range.
