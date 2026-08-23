# Rebuilt Cubic Self-Coupling Coefficients — Results

**CORRECTION (applied): the first pass of this analysis used an inconsistent amplitude convention —
`fe_validation.py` scaled the ANSYS displacement field by max *vector magnitude* across the 756 tip
nodes, but the fit script converted amplitudes back using `step3.py`'s own *single-component max*
convention (the two differ by a real, mode-dependent factor of 1.29-1.40×). Fixed in
`fit_tensor_v2_corrected.py`, which reconstructs the amplitude actually applied in each ANSYS run.
The corrected over-scaling factor is 12-14× (not the originally-reported 22-27×). The manuscript has
been updated to match. Numbers below are the corrected ones.**

Rebuilt independently from scratch using the validated FE pipeline (`fe_validation.py`), since the
original "v7.1" extraction script cannot be found (confirmed: every copy of `step3.py` in every
backup zip in this project — 7 zips checked — is byte-identical, MD5
`f8a77785b5f5b96bdc1fd0af0fca8d7e`; the raw finite-difference extraction code was never a standalone
file that got backed up).

## Method

For each target mode, measured the actual frequency shift at 4-6 small, clean amplitudes (kept in the
regime where MAC stays high — i.e., the mode genuinely stays "itself" rather than mixing into
neighbors in the near-degenerate 1B cluster), then fit `domega² = 0.5 · amp² · Λ_kkkk` by weighted
least squares (weight = MAC²) rather than reading off any single point. This is the same physics
relationship `step3.py` itself uses (single-mode diagonal term of the Jacobian), just fit from
multiple independent full-order FE measurements instead of the lost small-eps finite-difference
script.

## Results — fit quality is excellent

| Mode | Clean points used | Fit R² | Λ_kkkk (corrected) | Λ_kkkk (cached/original) | Ratio |
|---|---|---|---|---|---|
| 35 | 5 | 0.99976 | 2.127×10¹⁵ | 2.962×10¹⁶ | **13.9×** |
| 34 | 6 | 0.99821 | 1.402×10¹⁵ | 1.662×10¹⁶ | **11.9×** |
| 32 | 3 | 0.99995 | 6.174×10¹⁴ | 8.164×10¹⁵ | **13.2×** |

R² above 0.998 for all three modes — this is about as clean as a physical measurement gets. The
amplitude range used per mode (0.02%-0.2% u/t) stayed well inside the region where MAC confirmed the
tracked mode hadn't mixed with its neighbors (MAC 0.90-0.9999 for the points kept).

## What this means for specific numbers already published in the paper

Table 5's "max Δf/f" column, evaluated at its own reported "max u/t" for each mode, using the
corrected Λ in the same single-mode diagonal formula:

| Mode | u/t | Paper's Table 5 value | Corrected (diagonal-only) |
|---|---|---|---|
| 35 | 0.001676 | 3.2537% | **0.222%** |
| 34 | 0.001416 | 0.1828% | **0.147%** (caveat below) |
| 32 | 0.001180 | 0.1107% | **0.066%** (caveat below) |

**Caveat on modes 34 and 32 specifically**: the paper's published numbers for these two use the full
K3 Jacobian (including cross-mode/off-diagonal terms from the complete 50×50 tensor slab), not just
the diagonal self-coupling term. For mode 35 the diagonal term dominates overwhelmingly (its
self-coupling is ~20× stronger than 34/32's per the paper's own χ values), so the diagonal-only
comparison above is a clean apples-to-apples number. For 34 and 32, off-diagonal terms may contribute
more proportionally, so their true corrected value could differ somewhat from the pure single-mode
estimate above — I have not independently rebuilt the off-diagonal terms (that requires the full
50×50 slab per mode, not just the diagonal, which is a much bigger job — see below).

## What's corrected and what isn't — please read this before deciding anything

**Corrected and independently validated (high confidence):** the diagonal self-coupling coefficient
Λ_kkkk for the three modes R-PINN actually targets (35, 34, 32) — this is the number that drives
Table 5, Figures 9 and 10 (backbone curves, mode selection), and the mode-hardening-rate discussion in
Section 4.2 (cluster bandwidth compression).

**Not corrected, not attempted (out of scope for this session):**
- The off-diagonal / cross-mode entries of the K3 tensor, for these 3 modes or any of the other 47
  modes in the 50-mode compact basis.
- The AFT-HBM training dataset (629,924 samples) — this was generated using the *original*,
  over-scaled tensor. If the tensor really is over-scaled by ~12-14×, the dataset represents a
  nonlinear effect roughly that much stronger than the real structure's, and R-PINN was trained to
  reproduce *that* dataset faithfully. R-PINN's R²/MAPE numbers are still internally valid (it learned
  its training data well) but the physical magnitude of what it learned would need to be understood
  as scaled up from reality by a similar factor.
- Retraining R-PINN on corrected data.

Regenerating the full 629,924-sample dataset alone was reported in the paper as costing ~280
CPU-hours; retraining costs a further ~1 hour (now that the earlier "~2 GPU-hours" claim is corrected
per the earlier fixes). Both are far beyond a single session and would need to be planned as
deliberate follow-on work, not done silently here.
