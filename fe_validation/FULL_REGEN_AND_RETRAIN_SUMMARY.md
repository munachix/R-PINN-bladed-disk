# Full dataset regeneration + R-PINN retrain — final summary

This closes out the work requested: "remove [audit] the paper and code from Step 1-10 properly...
if the codes needs fixing, evaluate it and do it before we run this... do a smoke test... [then]
propagate the correction into the training dataset and R-PINN."

## Sequence of what was done

1. **Audited Step4.py/Step5.py** (background agent) before touching anything. Found the amplitude
   convention was already fixed correctly in Step4 (a "v11 fix" already in the code), confirmed the
   K3 prefactors (1/6, 1/3) are correct in Step4's force/Jacobian paths, and found a genuine,
   independent bug in Step5.py's physics-loss term (see below). Estimated dataset regen at 3-19
   CPU-hours, flagging the manuscript's "~280 CPU-hours" figure as likely wrong.
2. **Fixed the Step5.py bug**: `hbm_nl_force_K3_h1`'s closed-form h=1 harmonic projection had wrong
   coefficients (2-3x too large on individual terms, one term missing). Re-derived the correct
   closed form independently from the trig identities (matches the audit's fix exactly), verified
   against a brute-force numerical Fourier projection to 1e-16 precision (`smoke_test_h1_projection.py`).
3. **Patched the tensor**: corrected diagonal self-coupling coefficients for modes 35, 34, 32 into
   `K3_sec.npy` / `secondary_bundle.npz` (`patch_tensor.py`, full backup preserved).
4. **Regenerated `backbone_validation.json`** against the corrected tensor via `step3.py`'s own real
   multi-mode eigenvalue-tracked backbone procedure (not a shortcut) — this surfaced the cluster-
   contamination finding (see `BACKBONE_RECHECK_AND_STEP5_FIX.md`): partial (3-of-50) correction
   causes severe mode-veering at the manuscript's originally-quoted amplitude. Fixed by reporting
   each corrected mode at the largest amplitude where tracking stays reliable (MAC >= 0.9).
5. **Ran Step4 preflight** — passed cleanly, confirmed mode selection (35, 34, 32) unaffected.
6. **Discovered and defused a real risk**: the actual production dataset/checkpoint R-PINN was
   trained on already existed in full (200/200 patterns, ~1.2 GB) from a prior run under the old
   tensor. Running the real batch without clearing the checkpoint would have silently resumed as
   "already done" and never regenerated anything. Backed up the original dataset intact, cleared the
   checkpoint, confirmed via a 3-pattern timed dry run that the pipeline genuinely computes fresh
   samples and measured real wall-clock cost (2.27 min/pattern for the expensive stage).
7. **Ran the full regeneration**: 676,566 samples in ~5 hours (not 280).
8. **Backed up the original trained models** (A/B/D/E/F checkpoints, predictions, reports) before
   overwriting, then **ran the full retrain**: all 5 models (C, A, B, D, E), 5.74 hours,
   self-throttled correctly on CPU-only hardware within its 8-hour budget.
9. **Found a third occurrence of the same stale-value bug**: a base64-embedded analysis module
   inside `Step5.py` (generates NL-dose tables and the mode-35 FRF figure) had its own hardcoded
   copy of the old 3.2537% backbone value. Caught because the post-run output printed
   "Step-3 measured 3.25%" — recognizable as stale. Fixed via the closed-form describing-function
   relation, reran just that analysis step (no retraining needed), verified the fix took effect.
10. **Ran Step6.py, Step7.py, Step8.py** to regenerate every downstream figure/table against the
    retrained model. Caught and fixed a stale-mirror bug (the `totality/Step 5` copy used by
    Step7/Step8 hadn't been re-synced after step 9's fix) before trusting any of their output.
11. **Discovered a genuinely new finding while regenerating regime-classification figures**: under
    the corrected coefficient, mode 35's hardening is now weak enough that no force level in the
    actual 10-level training range crosses into the paper's own "strongly nonlinear" threshold
    (R_NL/L > 1e-2, equivalently Delta f/f > 0.5%). Two scripts (Step7.py, Step8.py) crashed on the
    now-empty bucket rather than silently misreporting -- patched to degrade gracefully, and the
    finding is disclosed honestly in the manuscript rather than hidden.
12. **Updated the manuscript throughout**: Table 5 (already done in a prior pass), Table 6, Table 7,
    Fig. 9 (prior pass), Fig. 15, 16, 18, 19, 20, 22, 23, 24 (regenerated images + captions), the
    Abstract, the novelty-comparison table, Section 3.3/3.6/3.7 body text, and — most importantly —
    the Limitations section opening and the Conclusion's future-work item, both flipped from
    "not yet propagated" (now false) to an honest account of what was actually done and what
    narrower gap remains (only 3 of 50 modes corrected; off-diagonal terms untouched).

## Real before/after numbers (R-PINN, Model C, test set)

| Stage | Before | After |
|---|---|---|
| S1 tuned linear | R²=0.99996, MAPE=0.52% | R²=0.988, MAPE=1.33% |
| S2 mistuned linear | R²=0.99997, MAPE=0.44% | R²=0.995, MAPE=1.03% |
| S3 tuned nonlinear | R²=0.9634, MAPE=2.78% | R²=0.983, MAPE=1.77% |
| S4 mistuned nonlinear | R²=0.9610, MAPE=3.80% | R²=0.970, MAPE=3.34% |

OFAT ablation (Stage 4): residual formulation ΔR²=+0.173 (was +0.190), physics loss ΔR²=+0.006
(was +0.012), curriculum ΔR²=-0.005 (was -0.003).

## What is honestly still not done

- The off-diagonal (cross-mode) tensor entries and the other 47 modes' diagonal coefficients remain
  at their original, apparently over-scaled values. Only modes 35, 34, 32 were independently
  re-derived and corrected.
- Table 5's "Hardening" column has not been independently re-derived (flagged provisional).
- Six illustrative/diagnostic figures (Fig. 3, 4, 10, 11, 12, 21) were not regenerated -- their
  generating scripts are not present in this project (likely one-off scripts from initial writing
  that did not survive into the final Step1-8 pipeline). None carry a headline numeric claim.
- Fig. 6 has R² values annotated inside the image itself and could not be regenerated from available
  scripts; its qualitative claim ("values remain above 0.96") is still true under the new numbers,
  so it was left as-is with that noted.

## Files

- `patch_tensor.py`, `regenerate_backbone_validation.py` -- tensor correction.
- `smoke_test_h1_projection.py` -- numerical verification of the Step5.py fix.
- `BACKBONE_RECHECK_AND_STEP5_FIX.md` -- the forced-response outlier fix + cluster-contamination
  finding (earlier in this session, before the full regen).
- `regen_fig9.py`, `fig9a_corrected.png` -- Fig. 9 regeneration.
- Full dataset: `F:\Ansys PINN\ROM_data\step4\step4_rpinn_dataset.h5` (676,566 samples).
- Original (pre-correction) dataset backup: `F:\Ansys PINN\ROM_data\step4\pre_correction_original_dataset_backup\`.
- Retrained models: `F:\Ansys PINN\ROM_data\step5_rpinn\`.
- Original (pre-correction) models backup: `F:\Ansys PINN\ROM_data\step5_rpinn_PRE_CORRECTION_BACKUP\`.
