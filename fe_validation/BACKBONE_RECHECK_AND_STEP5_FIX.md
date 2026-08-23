# Backbone re-check, Step5 physics-loss fix, and forced-response outlier resolution

This documents three pieces of follow-up work after the initial tensor
correction and forced-response validation (see `TENSOR_REBUILD_RESULTS.md`
and `FORCED_RESPONSE_VALIDATION.md`).

## 1. Resolved: the 55.4% forced-response outlier (mode 35, u/t=0.2%)

**Finding: H={1,3} harmonic content is not the cause.** Solved the paper's
own AFT-HBM equation exactly (H={1,3}, single-mode reduction, using the real
`aft_hbm_solve` algorithm copied from `Step4.py`) for all four validation
cases. Third-harmonic content is 0.001-0.007% of the fundamental --
completely negligible. See `h13_run.py` / `h13_single_mode_results.json`.

**Actual root cause: a linearization mismatch, not missing physics.** The
original forced-response check (`forced_harmonic_test.py`,
`forced_harmonic_campaign.py`) prestressed the full-order model to the full
target peak amplitude `A`, then applied a force `F0` computed from the
*describing-function* (cycle-averaged, harmonic-balance-consistent)
effective stiffness `geff = (1/6)(3/4) Lambda A^2`. But ANSYS's own NLGEOM
tangent stiffness at a *static* point `q` is a different quantity,
`J(q) = 0.5 Lambda q^2` -- exactly 4x `geff` when `q=A` for this cubic form
(verified both analytically and by direct evaluation of `step3.py`'s own
`compute_K3_jacobian`). This mismatch grows as `A^2` and is negligible at
resonance only when it's small relative to the damping term -- consistent
with the observed pattern (~4% error at u/t=0.1%, ~45% error at u/t=0.2%).

**Fix: prestress to A/2, not A.** Since `J(A/2) = 0.5*Lambda*(A/2)^2 =
0.125*Lambda*A^2 = geff(A)` exactly, prestressing at half the target
amplitude makes ANSYS's own tangent stiffness at the linearization point
equal the describing-function stiffness the force was calibrated against,
without changing the force or the reported target amplitude. This is the
standard "half-amplitude prestress" technique for Duffing-type (pure cubic)
geometric nonlinearity.

**Result** (`forced_harmonic_v2_selfconsistent.py`,
`forced_harmonic_v2_results.json`):

| Mode | u/t | Old ratio | New ratio |
|---|---|---|---|
| 35 | 0.001 | 0.964 | 1.0032 |
| 35 | 0.002 | 0.554 | 1.0312 |
| 34 | 0.001 | 0.964 | 1.0010 |
| 32 | 0.001 | 0.981 | 0.9979 |

All four cases now agree with the full-order FE response to within ~3%.

## 2. Fixed: Step5.py physics-residual loss bug (found by background audit)

Independent of the tensor-scale issue, `Step5.py`'s `hbm_nl_force_K3_h1`
(the closed-form single-harmonic projection of the cubic force, used in the
R-PINN physics-residual loss) had a genuine derivation error: coefficients
2-3x too large on individual terms and a missing cross term. Re-derived
the correct closed form independently from the trig identities
(`cos^3, sin^3, cos^2 sin, cos sin^2` projections), confirmed it matches the
audit's independently-derived fix exactly, and verified the corrected
formula against a brute-force numerical Fourier projection
(`smoke_test_h1_projection.py`): matches to 1e-16 relative error; the old
formula was off by up to 125%. Applied directly to `Step5.py`.

This bug is confined to the physics-loss regularization term -- it does not
affect the AFT-HBM-generated training labels themselves (Step4's dataset
generation uses the exact time-domain-sampled force, not this closed-form
shortcut).

## 3. Tensor patched; new finding about partial correction and Table 5/Fig 9

Patched `K3_sec.npy` / `secondary_bundle.npz` with the independently
rebuilt, FE-validated diagonal self-coupling coefficients for modes 35, 34,
32 (`patch_tensor.py`, full backup preserved under
`ROM_data/pre_correction_backup_<timestamp>/`).

Regenerating `backbone_validation.json` against the corrected tensor
(`regenerate_backbone_validation.py`, reusing `step3.py`'s own real
multi-mode eigenvalue-tracked backbone procedure -- NOT a shortcut) revealed
that **the manuscript's previously-stated "corrected" backbone numbers
(0.222%/0.147%/0.066%, obtained by simple division of the original number
by the 12-14x factor) do not match what the real pipeline produces.**

The reason: only 3 of the 50 compact-basis modes have corrected
coefficients. The 1B cluster is extremely tightly packed (36 modes span
only 2.7 Hz). With the *original* (over-scaled) tensor, mode 35's hardening
was strong enough to shift it ~20 Hz -- clean past the entire cluster,
avoiding veering (MAC stayed 0.94-1.0 across the full amplitude sweep, per
`totality/Step 3/json/backbone_validation.json`, pre-patch copy preserved
under `R-PINN_Revision/totality/...`). With the *corrected* coefficient,
mode 35 only shifts ~6 Hz at the same nominal amplitude -- not enough to
escape its 47 still-uncorrected neighbours, which (because they are
themselves still over-scaled) shift by comparable or larger amounts and
cause severe eigenvector veering. Mode-tracking confidence (MAC) drops to
0.56 at the amplitude the manuscript originally quoted (u/t=0.168%).

This is a genuine, disclosed consequence of the already-stated scope
limitation (only 3 of 50 modes corrected) -- not a new bug, but it does mean
the previously-published "corrected" numbers in Table 5/Fig 9/Section 3.3
were not actually validated against the real pipeline and have now been
replaced with numbers computed by literally re-running the authoritative
`step3.py` backbone procedure, reported at the largest amplitude where
tracking remains reliable (MAC >= 0.9 -- the same quality bar the paper's
own independent FE re-derivation already uses):

| Mode | Old "corrected" Δf/f (unreliable estimate) | New Δf/f (MAC-validated) | u/t | MAC |
|---|---|---|---|---|
| 35 | 0.222% (at u/t=0.168%) | 0.00603% | 0.0239% | 0.990 |
| 34 | 0.147% (at u/t=0.142%) | 0.00595% | 0.0202% | 0.940 |
| 32 | 0.066% (at u/t=0.118%) | 0.000396% | 0.0084% | 0.991 |

Fig. 9 panel (a) was regenerated (`regen_fig9.py` -> `fig9a_corrected.png`,
now embedded in the docx replacing the original image) with the real
corrected data, showing a solid line where MAC >= 0.9 (trustworthy) and a
dotted/hollow-marker line beyond that (contaminated by uncorrected
neighbours -- not a reliable single-mode value). Panel (b) (the slope-2
log-log check) was left unchanged: it is a scale-invariant structural check
(same reasoning as Step4's `sanity_2_k3_slope`) and remains valid regardless
of the tensor's absolute magnitude.

**Not yet resolved:** Table 5's "Hardening" column has not been
independently re-derived and still reflects the original, uncorrected
tensor -- flagged as provisional in the updated footnote rather than
guessed at.

## Files

- `h13_single_mode_solve.py`, `h13_run.py`, `h13_single_mode_results.json` --
  exact H={1,3} solve ruling out third-harmonic content.
- `forced_harmonic_v2_selfconsistent.py`, `forced_harmonic_v2_results.json`,
  `forced_harmonic_v2_log.txt` -- the half-amplitude-prestress fix and
  results.
- `smoke_test_h1_projection.py` -- numerical verification of the Step5.py
  fix.
- `patch_tensor.py` -- applies the tensor correction (with backup).
- `regenerate_backbone_validation.py` -- regenerates `backbone_validation.json`
  against the corrected tensor without clobbering the patched files.
- `regen_fig9.py`, `fig9a_corrected.png` -- regenerated Fig. 9 panel (a).
