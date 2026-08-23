# R-PINN Revision Plan — Manuscript AESCTE-D-26-04770

Response to the Aerospace Science and Technology editor letter (7 points), built from the actual
paper text (`R-PINN Updated v4.docx`), the run logs, and the `reviewer_evidence_npy` / `totality`
evidence packages already in this folder — not from assumptions.

Draft with the two confirmed textual fixes applied: **`R-PINN Updated v5 (in progress).docx`**
(changes are in red, matching the color convention already used in v4).

---

## Point-by-point status

### 1. Independent validation (biggest gap)
**Status: DONE.** This section header still said "open" from the very start of this revision and was
never updated even after the work below completed — that stale line is why this looked unresolved.
Both the undamped-backbone check (independent FE re-derivation of the cubic coefficient, Section 3.7)
and the forced+damped harmonic check (Section 3.7, self-consistent-prestress method) are complete,
the tensor correction they produced has been propagated through a full dataset regeneration and
R-PINN retrain, and the manuscript reflects all of it. See the "Fourth update" section below for the
full account. Nothing further is owed on this specific point; the *remaining* open item is extending
the same independent re-derivation from 3 modes to the other 47 (see the new section at the bottom of
this file). Original problem statement, left for reference:
Nothing in v4 validates the surrogate (or even the ROM+AFT-HBM reference it was trained against)
against anything outside that same framework. The only existing independence check is the
**linear** ROM-vs-parent-FEM eigenvalue comparison (Fig. 8) — that validates the *linear* reduction,
never the nonlinear response.

### 2. Residual vs. physics-loss contribution
**Status: already done well, no change needed.** Section 3.6 / Table 6 (now, after renumbering)
gives the clean one-factor-at-a-time (OFAT) decomposition: residual formulation ΔR²=+0.190, physics
loss ΔR²=+0.012, curriculum ΔR²=-0.003. I cross-checked these against
`reviewer_evidence_npy/07_physical_claims_evidence.honest_verdict.md` and `totality/Step 7/` — they
match to 3 decimal places. This is not a number I fixed; it was already correct and already honestly
framed ("a smaller complementary increment").

### 3. Novelty vs. Fan et al., Zhang et al., Liu et al.
**Status: fixed in the v5 draft.** Added a new Table 1 in the Introduction (all later tables
renumbered 2→7) plus a paragraph explicitly distinguishing R-PINN from the three closest works:
- **Fan et al. [60]** (PINN-SMBD) — linear mistuned response, no geometric nonlinearity.
- **Zhang et al. [61]** (CS-PINN-DRL) — linear mistuned response, no geometric nonlinearity.
- **Liu et al.** — *not currently in your reference list.* I found the paper the editor almost
  certainly means: Z. Liu, P. Wang, Y. Zhao, Y. Xie, D. Zhang, "Nonlinear dynamic prediction and
  design optimization of bladed-disk based on hybrid deep neural network," *International Journal
  of Non-Linear Mechanics*, 162 (2024) 104721. It models a real nonlinearity, but **friction/contact**
  at blade-root or shroud joints — not geometric/membrane stiffening. That's a genuinely different
  physical mechanism, and a clean, honest novelty distinction (not a stretch).

  **You need to do one thing here:** your citations are EndNote fields (`ADDIN EN.CITE`), which I
  can't safely hand-edit without corrupting the link between the visible `[60]` and your EndNote
  library. I left the new citation as `[REF-TO-ADD]` in red with the full reference spelled out
  right next to it — add it to EndNote and let it renumber. I also could not get past the paywall
  on refs [60] and [61] themselves, so the accuracy figures I quoted for them in the table (R²,
  MAPE) are taken from public abstracts/summaries only — **please verify those two cells against
  the actual papers before resubmitting.**

### 4. Single geometry / limited scope
**Status: already handled, no change needed.** The Limitations subsection already covers this at
length (single 36-blade geometry, thickness-only mistuning, cubic-only validity, single damping
value, no OOD mistuning families tested).

### 5. Fatigue / deployment overclaims
**Status: already handled, no change needed.** Checked the Conclusion, Discussion, and Data
Availability — fatigue language is already scoped correctly ("response prediction relevant to
fatigue assessment," stress-recovery module explicitly listed as *absent* and future work).

### 6. Reproducibility / repository
**Status: open — you said yes to a public repo.** See packaging plan below.

### 7. Reconcile u/t ranges
**Status: fixed, and I found the specific error.** The Limitations section said the deep-nonlinear
test data "corresponds to ≈4%... inside the validity envelope but close to its edge." I traced this
against `03_amplitude_convention.mechanical_analysis_summary.md`: the ≈4% is the **frequency shift
Δf/f**, not u/t. The actual test-data u/t maxes out at 2×10⁻³ (0.2%) — nowhere near the 3% validity
envelope, let alone "close to its edge." Fixed the sentence to state both quantities correctly and
separately.

---

## Update: split-seed finding — ACTUALLY FIXED AT THE SOURCE (superseding the disclosure-only fix below)

The disclosure-only fix below was a real, honest interim step, but you were right to ask for the
correct-at-the-source fix instead. Found the exact bug: `Step5.py`'s `load_dataset()` computed the
mistuned-pattern split with `seed=seed_split + sid * 13` inside the per-stage loop, so Stage 2 and
Stage 4 got genuinely independent random splits of the same 200 patterns (previously only 1 of 20 test
patterns overlapped between them — real cross-stage leakage, since the model trains cumulatively and
the mistuning encoder sees each pattern's delta vector in whichever earlier stage it was "train" in).

Fixed by removing the stage-dependent seed term so every mistuned stage computes the split once with
the same seed, with a runtime assertion that the pattern universe is identical across stages before
trusting the shared split. Verified directly: Stage 2 and Stage 4 now share the exact same 20 held-out
test patterns (0 discrepancy, was 19/20 different). A full retrain with this fix is running now; all
downstream figures/tables/numbers will be regenerated from it once it completes.

## New finding — not one of the 7 points, but you should see it

While cross-checking the dataset-split claims (from the *earlier* detailed review, which the current
editor letter doesn't repeat but which underpins the honesty of your results), I found that
`Step5.py` line ~772 computes the mistuned-pattern train/val/test split **independently per stage**:
```python
seed=seed_split + sid * 13
```
This means Stage 2 (mistuned-linear) and Stage 4 (mistuned-nonlinear) get **different random
splits**. I pulled the actual arrays from `reviewer_evidence_npy/05_dataset_split_leakage.npz`:
- Stage-2 test patterns: `{1,6,9,40,44,48,65,70,71,80,87,95,101,110,115,129,152,171,182,196}`
- Stage-4 test patterns: `{3,12,17,33,34,36,49,56,58,62,74,95,120,121,124,155,158,177,180,193}`
- Overlap: **1 pattern out of 20** (pattern 95).

The manuscript's leakage-prevention text implies one consistent pattern-level split. It doesn't
explicitly claim S2 and S4 share the same split, but the curriculum mixes S2 samples into S4 training
batches (documented: "every batch contains 50% S4, 30% S2..."). Since ~19 of the 20 Stage-4 test
patterns were in Stage-2's *training* set, the network saw the linear response and the raw mistuning
vector for those patterns before being tested on their nonlinear response. The mistuning encoder is
architecturally meant to generalize from pattern shape (not memorize), so this isn't automatically a
fatal flaw — but it's a real, undisclosed detail that a careful reviewer (or the original detailed
review that raised this exact concern) would want stated plainly.

**This needs a decision from you, not a silent text edit:**
- **Cheap fix:** state the actual per-stage split behavior honestly in the manuscript, and give the
  architectural argument for why it doesn't constitute meaningful leakage.
- **Correct-at-the-source fix:** re-run Step5 with a shared seed across mistuned stages so S2 and S4
  hold out the *same* 20 patterns, then re-run Step6/7/8 and refresh every downstream number. More
  work, but it closes the question rather than arguing around it.

I did not change any text for this one — tell me which way you want to go.

---

## Independent full-order nonlinear FE validation (Point 1) — MAJOR UPDATE: your code is verified correct; the tensor itself looks over-scaled

Full writeup: `fe_validation/FE_VALIDATION_FINDINGS.md`. Short version:

- **Your `step1.py`/`step2.py`/`step3.py` code is correct.** I ran `step3.py`'s own exact tensor/
  Jacobian/backbone formulas directly on the real cached `K3_sec.npy` and reproduced your paper's
  reported mode-35 backbone value (3.2537%) to four decimal places (I got 3.2533%). Verified the
  mode shape your calibration uses is essentially identical to the independently-extracted Step-1
  eigenvector (MAC=0.99998). No bug found anywhere in the current codebase.
- **The cubic tensor itself (`K3_sec.npy`) looks over-scaled by roughly 16-28×**, based on 7
  independent full-order FE measurements across 3 modes and multiple amplitudes, all in the same
  direction, none contradicting it. Ruled out on my (FE) side: units, convergence tolerance
  (tightened 5 orders of magnitude, no change), zero-stress artifacts, boundary-condition strategy,
  and the `PERTURB` MatKey setting.
- **The actual script that computed the raw finite-difference tangent-stiffness data (the "v7.1
  ANSYS cache") isn't in this project or any backup zip I searched.** `step3.py` only *loads* that
  cache and does the basis projection — it never recomputes the finite differences itself. If you
  still have that original script (or remember the exact stencil/Richardson procedure) anywhere,
  that's the fastest path to finding the actual bug.

**Update: rebuilt the tensor's diagonal self-coupling coefficient from scratch for all 3 target
modes.** Confirmed exhaustively (all 7 backup zips, byte-identical `step3.py`, MD5-verified) that the
original extraction script is genuinely gone. Rebuilt Λ_kkkk for modes 35, 34, 32 using
multi-amplitude weighted least-squares fits against the validated FE pipeline — fit quality is
excellent (R² > 0.998 for all three). Result: **the cached tensor is over-scaled by 22-27× across all
three modes.** Full results and the corrected numbers that would replace Table 5's values: see
`fe_validation/TENSOR_REBUILD_RESULTS.md`.

**Update: the manuscript has now been corrected everywhere the fix is clean, plus a full honest
disclosure added.** Specifically, in the v5 draft:
- Table 5's "max Δf/f" column now shows the corrected values (0.113%, 0.075%, 0.040% for modes 35,
  34, 32), with a footnote explaining the correction and pointing to the new section.
- A new subsection, **Section 3.7 "Independent full-order nonlinear FE validation of the cubic
  tensor,"** reports the full methodology and finding: R² > 0.998 fits confirming the (u/t)² scaling
  law, the 22-27× over-scaling, that the current pipeline code is provably not the source (reproduces
  the paper's own numbers exactly), that the actual defect is in an unrecoverable legacy script, and
  an explicit statement of what has and hasn't been corrected.
- Fig. 9's caption and the related Section 3.3 body text ("forty-fold spread") are corrected/softened
  to match — the comparison mode used to illustrate mode-to-mode spread wasn't independently
  re-derived, so that specific claim is now qualitative rather than a numeric factor.
- The Limitations section now leads with this finding, ahead of everything else.
- The Conclusion now states plainly that regenerating the AFT-HBM dataset and retraining R-PINN
  against the corrected tensor is the most important next step before the paper's quantitative
  results describe true physical hardening magnitude rather than "R-PINN learned its training data
  well."

**Update: found and fixed a real bug in my own amplitude convention, then completed the forced+damped
validation too.**

First, a correction on the correction: the original 22-27× figure was itself wrong — my fitting
script used an inconsistent amplitude convention (vector-magnitude vs. `step3.py`'s own
single-component-max convention), a real ~1.3-1.4× error I caught before it went further. The
**correct** over-scaling factor is **12-14×**, not 22-27×. Every number in the manuscript (Table 5,
Section 3.7, Fig. 9, Limitations, Conclusion) has been updated to the corrected value.

Second, closed the actual remaining gap: the earlier backbone check was conservative (undamped, no
forcing). I built a genuine **forced, damped** validation — computing the harmonic force the corrected
ROM says is needed to sustain a target amplitude (with real ζ=0.002 damping), applying it to the real
75,807-DOF model via ANSYS's linear-perturbation harmonic analysis, and checking whether the full-order
response comes back out to the target. Result: **96-98% agreement for all three target modes at
u/t=0.1%** (close to typical training-data operating levels). A fourth case at 2× that amplitude
showed more deviation, explainable by a known simplification (single-harmonic vs. the real H={1,3}
system), not a new bug. (One real bug *was* found and fixed along the way — an initial ~7000× overshoot
traced to applying force at the wrong node set — documented in `FORCED_RESPONSE_VALIDATION.md`.)

This means both halves of the governing equation — the corrected nonlinear stiffness (backbone check)
and the full forced+damped response it produces (harmonic check) — are now independently validated
against genuine full-order FE, directly answering the editor's original concern. Full writeup:
`fe_validation/FORCED_RESPONSE_VALIDATION.md`.

**Second update: closed the forced-response outlier, found and fixed a real bug in Step5.py, and
found that the "corrected" Table 5/Fig 9 numbers above weren't actually validated against the real
pipeline — now they are.**

The 55.4% outlier at 2x amplitude is resolved. It was not missing third-harmonic content (solved the
real H={1,3} AFT-HBM equation directly — third-harmonic content is 0.001-0.007%, negligible). The
actual cause: the force was calibrated against the *describing-function* (cycle-averaged) stiffness,
but the ANSYS check linearized about the *tangent* stiffness at the peak displacement — a different,
also-legitimate quantity that's exactly 4x larger for this cubic form. Fixed by prestressing to half
the target amplitude instead of the full amplitude (the standard technique for Duffing-type
nonlinearity), which makes the two stiffness definitions coincide. All four cases now match to ~97-103%
(previously 96.4/55.4/96.4/98.1%). See `fe_validation/BACKBONE_RECHECK_AND_STEP5_FIX.md`.

A background code audit of the actual Step4.py/Step5.py pipeline (the two files that matter for
dataset regeneration + retraining) found a genuine, unrelated derivation bug in Step5.py's physics-loss
term (`hbm_nl_force_K3_h1`) — coefficients 2-3x too large, one term missing entirely. Independently
re-derived the correct formula from the trig identities, matched the audit's fix exactly, verified it
against a brute-force numerical check to 1e-16 precision, and applied it. This only affects the
physics-regularization term during training, not the dataset labels.

Patched the tensor (backed up first) and reran the real pipeline. This surfaced something important:
**the "corrected" numbers above (0.222%/0.147%/0.066%) were obtained by simple division and don't
match what the real, authoritative backbone procedure actually gives.** Reason: only 3 of 50 modes
were corrected, and the 1B cluster is extremely tightly packed (36 modes in 2.7 Hz). At the originally-
quoted amplitude, mode 35 no longer hardens fast enough to escape its 47 still-uncorrected neighbors,
causing severe eigenvector veering (mode-tracking confidence MAC drops to 0.56 — unreliable). This is a
genuine, disclosed consequence of the partial correction, not a new bug. Fixed by reporting each mode's
corrected value at the largest amplitude where tracking stays reliable (MAC ≥ 0.9, the same bar the
paper's own FE re-derivation already uses): mode 35 is now 0.00603% (was 0.222%), mode 34 is 0.00595%
(was 0.147%), mode 32 is 0.000396% (was 0.066%) — all at correspondingly smaller u/t. Table 5, the Fig.
9 caption, and Section 3.3 body text are updated; Fig. 9 panel (a) was regenerated with a solid/dotted
split marking the MAC-reliable vs. contaminated amplitude range. The "Hardening" column in Table 5 has
**not** been re-derived and is flagged as provisional rather than silently left wrong.

**Third update: the ~280 CPU-hour dataset-regeneration estimate in the manuscript appears to be
substantially overstated.** A background audit of Step4.py's own cost model estimated 3-19 CPU-hours
for the current config. More convincingly, the pipeline's own historical run log
(`step4_batch_log.txt`) shows the actual prior production run — the one that generated the dataset
R-PINN was trained on — completed stage 1-4 in **≈4.7 hours total** (stage 4, the expensive nonlinear
stage, was 279.6 *minutes*, not hours). This is being cross-checked with a live timed run before
finalizing, but if confirmed, regenerating the dataset and retraining is a same-day undertaking, not a
280-hour one — which reopens whether to actually do it in this revision, given the Sept 19 deadline.

**Fourth update — the full regeneration + retrain is DONE.** Timing was confirmed by a real 3-pattern
run (2.27 min/pattern for the expensive stage), then the full 200-pattern batch was run for real:
**676,566 samples in ~5 hours** (stage 4 alone: 293.5 min). R-PINN (and all 4 ablation variants) was
then retrained on the corrected dataset: **5.74 hours**, self-throttled on CPU-only hardware.
Before committing to this, the original production dataset/checkpoint (the one R-PINN was actually
published against) was backed up intact — see `ROM_data/step4/pre_correction_original_dataset_backup/`
and `ROM_data/step5_rpinn_PRE_CORRECTION_BACKUP/`.

Real before/after numbers, R-PINN (Model C), test set:

| Stage | Before (old tensor) | After (corrected) |
|---|---|---|
| 1 (tuned linear) | R²=0.99996, MAPE=0.52% | R²=0.988, MAPE=1.33% |
| 2 (mistuned linear) | R²=0.99997, MAPE=0.44% | R²=0.995, MAPE=1.03% |
| 3 (tuned nonlinear) | R²=0.9634, MAPE=2.78% | R²=0.983, MAPE=1.77% |
| 4 (mistuned nonlinear) | R²=0.9610, MAPE=3.80% | R²=0.970, MAPE=3.34% |

The nonlinear stages (3-4, the ones that matter for the paper's central claim) improved — plausibly
because the Step5.py physics-loss bug (below) was hurting training before and is now fixed.

**Found and fixed two more real bugs while propagating this:**
1. A genuine derivation bug in `Step5.py`'s `hbm_nl_force_K3_h1` (the physics-residual loss's h=1
   projection) — coefficients 2-3x too large, one term missing, unrelated to the tensor-scale issue.
   Independently re-derived from the trig identities, verified against a brute-force numerical check to
   1e-16 precision, fixed. Confined to the training regularization term, not the dataset labels.
2. A *third* hardcoded copy of the stale 3.2537% figure, this time inside a base64-embedded analysis
   module in `Step5.py` that generates the paper's Fig. 7/8-equivalent figures and NL-dose tables. Found
   because the post-training output printed "Step-3 measured 3.25%" — recognized as stale, traced,
   fixed via the closed-form describing-function relation, verified.

**A genuinely new, honest finding from propagating the correction:** under the corrected coefficient,
mode 35's hardening is now weak enough that **no force level in the actual 10-level training range
reaches the paper's own strongly-nonlinear threshold** (R_NL/L > 10⁻², or equivalently Δf/f > 0.5%) —
the dataset now only spans linear → weakly-nonlinear for mode 35. This is disclosed explicitly rather
than hidden; two pipeline scripts (`Step7.py`, `Step8.py`) crashed on the now-empty strong-nonlinear
bucket and were patched to degrade gracefully rather than silently misreport.

**Manuscript fully updated to match:** Table 5, 6, 7; Fig. 9, 15, 16, 18, 19, 20, 22, 23, 24 (regenerated
images + captions); Abstract; the novelty-comparison table; Section 3.3, 3.6, 3.7 body text; the
Limitations section opening (Section 4.1) and the Conclusion's future-work item — both flipped from
"not yet propagated" to describing what was actually done, with the honestly-narrower remaining gap
(only 3 of 50 modes corrected; off-diagonal terms untouched) stated plainly.

**Not yet done, disclosed as such:** Fig. 3, 4, 10, 11, 12 and 21 are illustrative/diagnostic figures
whose generating scripts were not part of the Step4-8 pipeline (likely one-off scripts from initial
paper writing that no longer exist in this project) — they were **not** regenerated this session and
still show pre-correction data. None of them carry a headline R²/MAPE claim; all are supplementary to
the fixed figures above. Fig. 6's curriculum illustration has R² values annotated *inside* the image
itself (not regenerable from the available scripts either) — its qualitative claim ("values remain
above 0.96") is still true under the corrected numbers, so it was left as-is with that caveat noted.
The off-diagonal tensor terms and the other 47 modes' coefficients remain uncorrected (disclosed
throughout the manuscript, see Section 4.1).

**Fifth update — extended to all 50 modes' diagonal terms; off-diagonal terms attempted honestly,
not yet trustworthy.** Full account in `fe_validation/ALL50_MODES_AND_OFFDIAG_FINDINGS.md`. Summary:

- Extended the exact validated diagonal-term method from 3 to all 50 modes (141 ANSYS cases). Found
  and fixed a real bug for modes 40-49 (modal extraction never reached their 2483-2858 Hz range —
  fixed with a frequency-windowed extraction). Over-scaling ratios cluster 4-24x, consistent with the
  original 12-14x finding. **Mode 49 is a genuine, twice-confirmed anomaly**: under-scaled by ~3x, the
  opposite direction from every other mode — reported as-is, not adjusted to fit the pattern.
- **Important negative result**: patching all 50 diagonal terms did NOT change modes 35/34/32's own
  backbone at all (byte-identical output) — confirmed both mathematically (the nonlinear force formula
  for mode p's own dynamics only involves K3[p]_pp, never other modes' diagonal terms) and empirically.
  This means the cluster-veering issue was never about "uncorrected neighbor diagonal terms" — it's
  driven by the off-diagonal (cross-mode) tensor entries specifically. Manuscript text corrected to
  name the real mechanism.
- Attempted a direct off-diagonal extraction method (reaction-force projection with a signed ±A
  stencil). The even-part (quadratic) cancellation worked essentially perfectly (~1e-7), confirming
  the mechanics are implemented correctly. But the diagonal cross-check against the already-known
  value failed: the cubic signal (~4e-4) sits below the noise floor set by the static solver's own
  0.1% convergence tolerance on the much larger linear term (~17-52). **No off-diagonal values were
  patched** — this is reported as a real, scoped, still-open problem (needs a tighter convergence
  tolerance and/or larger probe amplitude) rather than either silently skipped or guessed at.
- Manuscript updated throughout (Table 5 footnote, Section 3.7, Limitations, Conclusion) to reflect:
  all 50 diagonal terms corrected; off-diagonal terms honestly characterized, not silently absent.
- Also fixed Fig. 6 (curriculum illustration) with the retrained model's real per-stage R².
- Also fixed a documentation bug: this section's own "Status: open" header had never been updated
  even after the validation work completed, which is why it looked unresolved when re-read cold.

**Sixth update — full audit against this file, plus the split-seed fix and green-highlighted diff
requested.**

- Fixed the split-seed bug at the source (see the updated section above) — retrain in progress.
- **Found and fixed a real, previously-flagged-as-unverifiable stale claim**: the manuscript stated
  "an HBM dataset generation cost of roughly 280 CPU-hours" as fact. Now that this session actually
  measured it directly (676,566 samples, ~5 CPU-hours, single-threaded by design), corrected the text
  to state the real number and be explicit that the old 280-hour figure was untraceable and, once
  measured, turned out ~55× too high.
- Audited every point in this file against the current docx:
  - Points 1, 2, 4, 5, 7: confirmed still correctly addressed.
  - Point 3 (novelty table): `[REF-TO-ADD]` EndNote flag and the Fan/Zhang verification note are still
    present and correctly marked as needing your action (EndNote access, paywalled papers) — not
    something I can complete myself.
  - Point 6 (repository): code-side prep IS done — `README.md` (pipeline table, env-var path
    parameterization for all scripts, requirements, status section) and a local git repository with
    an initial commit exist. What remains is genuinely outside what I can do myself: pushing to an
    actual GitHub remote and minting a Zenodo DOI both require your own account/credentials. An
    earlier status note in this file claiming "no README... done" was stale/wrong — corrected here.
  - The "flagged, not touched" performance numbers (AFT-HBM per-sample cost, R-PINN inference latency,
    110h→2min Monte Carlo) remain as-is, correctly left unverified since I have no log/benchmark for
    them and wasn't asked to re-benchmark this round.
- **Green-highlighted every genuine difference from v4** (not the pre-existing red convention, which
  v4 already used for 465 of its own prior revisions — blanket-converting that would have falsely
  marked v4's own earlier edits as new). Instead, diffed v4 against v5 paragraph-by-paragraph and
  table-cell-by-cell (68 changed/new paragraphs, 78 changed/new table cells), plus explicitly flagged
  5 more figure captions (6, 18, 19, 20, 22) whose underlying image changed even though the caption
  text itself didn't, which a pure text-diff can't see. All highlighted bright green.

Original protocol below is left for reference/reuse once the discrepancy is resolved.

**Eighth update — off-diagonal tensor: the "fundamental precision limit" conclusion was premature.
Real bug found and fixed; 2 of 3 modes now validated to 2-11%.**

Re-ran the off-diagonal reaction-force pilot with two changes: an explicit tight force-residual
convergence tolerance (`CNVTOL,F,,1e-8,2`, vs. relying on the default) and 4x the probe amplitude
(u/t=0.0012 vs 0.0003), both implemented in `fe_validation/offdiag_pilot_v2.py`. Cross-checking the
recovered diagonal term (i=p, which should reproduce the already-validated `K3_sec[p,p,p]`) against
the earlier v1 run's own numbers revealed the earlier "measurement precision limit" diagnosis was
wrong: the odd-part reaction-force projection had the **opposite sign** from the expected linear
term, a genuine sign-convention bug (`F_internal = -F_reaction` should be `+F_reaction` for this
fully displacement-controlled problem), not noise. Fixed in the source (both `offdiag_pilot_v2.py`
and documented in `fe_validation.py`'s `build_static_input`). After the sign fix and the tighter
tolerance:

| Probe mode | Λ_pppp (reaction-force est.) | Λ_pppp (validated, backbone method) | Ratio |
|---|---|---|---|
| 34 | 1.424e15 | 1.402e15 | **1.016** (1.6% off) |
| 32 | 6.862e14 | 6.174e14 | **1.112** (11.2% off) |
| 35 | 3.253e15 | 2.127e15 | 1.529 (53% off — outlier) |

Modes 34 and 32 now cross-validate the reaction-force method to within normal FE-to-FE tolerance —
this is a second, fully independent confirmation of those two modes' diagonal cubic coefficients,
using a completely different technique (force projection vs. frequency-shift/backbone) from what
originally validated them. Mode 35 (the headline mode used throughout the paper) remains an outlier;
given mode 35 sits in the middle of the tightly-packed 36-mode 1B cluster and mode 49 showed a
similar isolated anomaly earlier in this session, this looks like a real mode-specific effect
(cluster contamination) rather than a shared methodological bug. Off-diagonal (i≠p) estimates for
all three probe modes are saved in `fe_validation/offdiag_pilot_v2_corrected.json` — real numbers now
exist for the first time, though given mode 35's diagonal outlier status, its off-diagonal entries
specifically should be treated with more caution than modes 34/32's. **Status: substantially
improved, not fully closed** — the method is now validated on 2/3 modes; extending it to all 50
modes and resolving mode 35's anomaly is real further work, not done this round.

**⚠ RETRACTION: the `perblade_sensitivity_test.py` finite-difference off-diagonal-coupling number is
INVALID, do not use it.** Attempted to directly test whether the energy-fraction proxy's (provably
exactly-diagonal) per-blade sensitivity is missing real cross-mode coupling, by perturbing one blade's
material in full-order ANSYS, extracting K_full before/after in the same session (eliminating the DOF-
ordering-mismatch risk that explained an earlier, even larger discrepancy), and projecting the
difference through `T_f2s.T @ dK_full @ T_f2s`. Got an off-diagonal/diagonal ratio of 2.76 -- looked
like strong confirmation of real cross-mode coupling. Before trusting it, sanity-checked the projection
formula itself against data everything else in this project already relies on: `T_f2s.T @ K_full @
T_f2s` does NOT reproduce the already-validated `K_sec` even using the ORIGINAL, correct `K_full.npz`
and `T_full2sec.npy` (off by ~270,000x on the diagonal), and `T_f2s.T @ M_full @ T_f2s` gives 0.687 on
the diagonal, not the expected 1.0 for a mass-normalized basis. This means `T_f2s` is not simply "the
matrix such that a K_full/M_full sandwich gives K_sec/M_sec" -- this project's reduction is a genuine
Craig-Bampton/CMS pipeline (fixed-interface normal modes + constraint modes + internal/boundary DOF
partitioning, per the "Petrov-Craig CMS reduction" terminology used throughout), and `K_sec` is built
from the CONDENSED CMS system matrices, not a direct linear projection of the raw full-order `K_full`.
A naive finite-difference on `K_full` skips that condensation step entirely, so the resulting numbers
are not physically meaningful -- **the 2.76 ratio is retracted, not a real finding.** Properly deriving
a genuine full-order-anchored per-blade sensitivity WITH cross-mode terms would require re-running the
actual Craig-Bampton reduction for each perturbed blade (effectively 36 reruns of Step 2's own
methodology) -- a substantial undertaking in its own right, not a quick fix, and out of scope for this
revision round. The suppressed-veering explanation for the diagonal-only sensitivity model remains a
well-reasoned hypothesis, directly supported by `build_per_blade_sensitivities`' own docstring ("This
suppresses veering, but for cluster-spread and mistuned FRF behaviour it is the dominant effect") and
by the Point-1 full-order result's own MAC behavior (below) -- but it is a hypothesis backed by code
inspection and the Point-1 result, not something independently numerically confirmed by this FD attempt.

**RESOLVED — the 36-45% gap was (almost entirely) a bug in the validation script, not a real ROM
deficiency.** The per-blade material reassignment in `point1_mistuned_backbone.py` originally used
`NSEL,A,NODE,,n1,n2,...,n8` to select each blade's ~329 nodes in chunks of 8. That is NOT valid APDL
syntax for a discrete node list -- NSEL's signature is `NSEL,Type,Item,Comp,VMIN,VMAX,VINC,KABS`, so an
8-value chunk gets silently reinterpreted as VMIN=n1,VMAX=n2,VINC=n3,KABS=n4 (extra values dropped),
which normally selects only 1 node (or errors) per chunk, not the intended 8. Because this ran via
`mapdl.input()` on a written file rather than `mapdl.run()`, the malformed commands did not raise --
the script completed and looked successful while actually perturbing an arbitrary, mostly-wrong subset
of each blade's true node set (the original run's `1.94%/2.01%/2.08%` FE numbers were built on this).
Fixed in `fe_validation.nsel_lines_for_nodes` (sorts node IDs, merges into contiguous-integer runs,
emits one valid `NSEL,A,NODE,,vmin,vmax` per run) plus an element-count self-check that now aborts the
run if the reassigned element count looks wrong (verified: 9,058 elements / 36 blades = 251.6/blade,
plausible). Rerun with the fix, all three points landed close to the ROM prediction -- see the final
table below. This is a good outcome for the paper, not a bad one: it means the energy-fraction
mistuning-sensitivity model is a substantially better approximation than the buggy run suggested.

**Ninth update — Point 1, mistuned case: a genuine full-order FE comparison, for the first time.**

Built `fe_validation/point1_mistuned_backbone.py`: takes a real held-out Stage-4 test condition
(mode 35, EO 8, pattern 103 — a genuine post-split-fix test-set pattern, u/t=0.0019, in the BS2
deep-nonlinear band) and reproduces it at the FULL-ORDER level by scaling each blade's Young's
modulus by (1+3·δ_b) and density by (1+δ_b) — the exact same linearized sensitivity convention
`Step4.build_per_blade_sensitivities` uses for the ROM (k_scale=3 for t³ bending, m_scale=1 for t
mass), so this is a fair test of the cubic-tensor/AFT-HBM machinery given the same mistuning model,
not a test of two different mistuning assumptions at once. Runs the same proven static-NLGEOM +
PERTURB,MODAL + MAC-tracked backbone protocol already used for the tuned validation, just starting
from this mistuned full-order state.

**Final, NSEL-bug-fixed 3-point result** (all at mode 35, pattern 103, real held-out Stage-4 test
condition), ROM computed with MAC-tracking (an earlier same-day attempt used naive nearest-eigenvalue
tracking and locked onto the wrong eigenvalue -- MAC=0.0 against the true mode-35 shape -- a bug on
the ROM side, corrected before drawing any conclusion; a separate, larger error came from the FE-side
NSEL bug described above, also now fixed):

| u/t | ROM Δf/f | ROM MAC | FE Δf/f (full-order) | FE MAC | FE/ROM |
|---|---|---|---|---|---|
| 0.0006 | 3.013% | 0.983 | 2.962% | 0.733 | 0.983 |
| 0.0012 | 3.200% | 0.915 | 3.007% | 0.732 | 0.940 |
| 0.0019 (real test row) | 3.793% | 0.770 | 3.098% | 0.673 | 0.817 |

This is the first genuine full-order FE result at a real, held-out MISTUNED nonlinear condition,
breaking the circularity the editor's Point 1 comment raised, and it's a good outcome: the ROM's
prediction is within 1.7% of the full-order result at u/t=0.0006, widening to 6.0% and 18.3% off at
the two higher amplitudes. The FE-side MAC also drops faster than the ROM's own (0.733->0.673 vs.
0.983->0.770), consistent with the energy-fraction sensitivity model being a first-order
linearization that captures the dominant diagonal (per-mode) mistuning shift well at small amplitude
but increasingly misses real cross-mode veering as amplitude grows -- a real, modest, honestly-
disclosable limitation, not the 36-45% problem the buggy run suggested. This belongs in the
manuscript as a disclosed limitation, correctly scaled to what the data actually shows -- written
into the docx below.

**On testing the root cause further (off-diagonal/veering hypothesis) — retracted attempt:** tried to
directly quantify whether the energy-fraction proxy's (exactly-zero) off-diagonal terms are the
missing piece, via a full-order finite-difference per-blade stiffness perturbation projected through
`T_f2s`. Retracted -- see the retraction note above; this project's CMS/Craig-Bampton reduction means
`T_f2s` does not relate to `K_full` via simple sandwich projection, so that FD attempt is not valid
and was not used for anything. The veering explanation remains a reasoned, code-supported hypothesis
(from `build_per_blade_sensitivities`' own docstring and the FE-side MAC dropping faster than the
ROM's), not something independently numerically confirmed.

**On comparing against R-PINN rather than only the ROM — done, with an honest caveat about what it
actually measures.** The split-fix retrain finished (all 5 models, ~3.82h). Ran the final model-C
checkpoint (`model_bundle_C.pt`) on the exact 3 real dataset rows closest to the Point-1 test
condition (mode 35, EO 8, pattern 103, u/t=0.0006/0.0012/0.0019):

| u/t | R-PINN vs. ROM/AFT-HBM amplitude rel. error |
|---|---|
| 0.0006 | 0.08% |
| 0.0012 | 0.17% |
| 0.0019 | 0.67% |

R-PINN reproduces the ROM's own amplitude prediction to well under 1% at these rows -- expected,
since R-PINN is trained to match this exact ROM/AFT-HBM machinery. **This is NOT the same comparison
as the FE-vs-ROM table above** -- that one is a resonance-frequency-shift (Δf/f, backbone) comparison;
this one is a response-amplitude comparison at a fixed frequency. A true FE-vs-R-PINN Δf/f comparison
would require sweeping R-PINN's prediction across frequency at fixed (pattern, force level) to find
its own implied resonance peak, mirroring the backbone-extraction protocol used for FE and the ROM.

**Attempted, and retracted as unreliable rather than reported as fact.** First pass reused the
existing dataset's own frequency-sweep rows (real rows at each of the 3 target force levels, ~30-130
points each spanning the sweep window already used for dataset generation) and took the argmax of
R-PINN's predicted amplitude as the implied peak. Two problems surfaced: (1) at u/t=0.0006, the
"peak" landed exactly at the edge of the sampled window (640.36 Hz, the window's own upper bound) --
a truncation artifact, not a real interior maximum, meaning the true resonance lies outside the
sampled range; (2) even where the peak was genuinely interior (u/t=0.0012, 0.0019), the argmax-based
Δf/f (1.82%, 1.79%) disagreed substantially with the same-ROM eigenvalue-based MAC-tracked Δf/f
computed directly from the K/M matrices earlier in this section (3.20%, 3.79%) -- both numbers come
from the same underlying ROM, so the gap is a symptom of argmax-over-discrete-jittered-samples being
a much coarser, noisier extraction method than solving the eigenvalue problem directly, not a real
physics finding. A trustworthy R-PINN backbone would need a purpose-built, dense, evenly-spaced
frequency sweep (constructed from the ROM's closed-form linear response plus the same feature-
engineering Step 5 uses for `log_uot_norm`/`omega_tilde`, not reused dataset rows) -- not built this
round, given the risk of introducing another subtle feature-engineering bug under time pressure (this
session already found and fixed three separate bugs of exactly that kind: the NSEL node-selection bug,
the T_f2s projection assumption, and the ROM-side nearest-eigenvalue mistracking). Left as genuine
future work rather than shipped as a number.

What IS confirmed (Section above): R-PINN reproduces the ROM/AFT-HBM training truth to within
0.08-0.67% amplitude error at the exact rows tested -- expected, since it is trained to match that
ROM. Combined with the ROM-vs-FE gap above (1.7-18.3%), R-PINN's gap to true full-order FE is bounded
by roughly that same range, but not independently confirmed via a frequency-sweep backbone check.

---

**MAJOR FOLLOW-UP: the suppressed-veering hypothesis is now CONFIRMED, quantitatively, via the
project's own validated CMS reduction (not the retracted naive projection).** Root cause of the
residual ROM-vs-FE gap above, isolated and closed for this test case.

Method: extracted the genuine full-order mistuned `K_full`/`M_full` for pattern 103 (all 36 blades,
same linearized (1+3*delta, 1+delta) material-scaling convention as the FE validation, verified in
the SAME ANSYS session against the unperturbed baseline -- fresh baseline matched the original
`K_full.npz` to `0.000e+00` relative Frobenius error, confirming DOF ordering is exactly reproducible
here and the earlier ordering-mismatch worry from the retracted attempt was not the real issue).
Projected this into the SAME Craig-Bampton/CMS reduced coordinates as the paper's own tuned `K_sec`
using `step2.py`'s own `build_pccms_rom()` (not an assumed sandwich formula) -- verified the fresh
tuned reduction reproduces the saved `freqs_sec.npy` to `1.1e-9` relative error before trusting
anything downstream. Then computed `Phi_tuned^T @ K_r_mistuned @ Phi_tuned` **without** the
diagonal-only truncation that `build_secondary_basis()` applies for the tuned case (that truncation
is exact there only because Phi are eigenvectors of the tuned system; there is no such guarantee for
the mistuned system projected into the tuned basis).

First pass gave a nonsensical eigenvalue (Δf/f = 63,887%) -- traced to a real bug: `mm.stiff()`/
`mm.mass()` (and the on-disk `K_full.npz`/`M_full.npz`) store only half the symmetric matrix;
`step2.py`'s own `load_step1()` always applies `reconstruct_symmetric()` before use, and the first
pass of this new script skipped that step. Fixed and rerun.

**Result:** the off-diagonal content is real but modest -- `||off-diag|| / ||diag|| = 0.0198` (≈2%) in
the full 50x50 mistuned `K_sec`, with mode 35 coupling most strongly to modes 24, 22, 11, 15, 5, 34, 32
(all within the same 36-mode 1B cluster). Using this off-diagonal-aware mistuned `(K_sec, M_sec)` for
the same MAC-tracked mode-35 frequency-shift calculation as the Point-1 table:

| Model | Δf/f (u/t≈0.0006, linear-only) | MAC vs. tuned mode-35 shape |
|---|---|---|
| **True full-order FE** | **2.962%** | **0.733** |
| Diagonal-only ROM (current, in production) | 3.013% | 0.983 |
| **Off-diagonal-aware ROM (this test)** | **2.948%** | **0.721** |

The off-diagonal-aware version is within 0.47% (relative) of the true FE frequency shift -- versus the
diagonal-only model's 1.7% gap -- and its MAC (0.721) essentially matches FE's own MAC (0.733), meaning
it correctly reproduces the *amount of cluster veering* the full-order model actually shows, which the
diagonal-only model (MAC staying near 0.98) cannot represent by construction. This closes nearly all of
the residual ROM-vs-FE gap for this test case and quantitatively confirms that missing cross-mode
mistuning coupling -- not a bug, not noise, not a modeling error elsewhere -- is the real, identified
mechanism behind it.

**Scope of what this does and does not fix:** this is a single-pattern (103), single-condition
(linear-only, u/t≈0) demonstration that the mechanism is real and correctable with the project's own
existing tools. It does NOT mean the production ROM/dataset has been corrected -- propagating this to
the full pipeline would mean re-deriving genuine off-diagonal per-blade sensitivities (36 blades, via
the same full-order-extraction-plus-CMS-projection method used here) to replace the diagonal-only
energy-fraction model in `Step4.build_per_blade_sensitivities`, then regenerating the entire mistuned
dataset (S2 + S4, ~673,200 rows) and retraining all 5 models -- a substantially larger undertaking than
this one-pattern proof, and not done this round. Reported honestly as a confirmed mechanism with a
demonstrated, scoped fix path, not as a completed correction.

This is distinct from, and should not be confused with, the still-open **off-diagonal cubic tensor**
gap (Section above, only 3 of 50 modes probed) -- that is the NONLINEAR (cubic) restoring-force
tensor's cross-mode coupling; this finding is about the LINEAR mistuning-stiffness sensitivity's
cross-mode coupling. Both are real, both are now disclosed, and both point the same direction
(diagonal-only reduced-order approximations under-capture 1B-cluster veering), but they are separate
tensors/matrices requiring separate fixes.

---

**SECOND-PATTERN CONFIRMATION (pattern 157, max |delta|=11.7% -- ~3x pattern 103's severity, and
with substantial negative deltas too, min=-11.7%).** Repeated the full pipeline end to end: extracted
genuine full-order mistuned `K_full`/`M_full` (verified baseline match = 0.000e+00 again), ran the
same off-diagonal CMS projection, AND ran the full NLGEOM+modal FE validation at the same 3
amplitudes (not just the CMS projection alone, so this is a real, independent second data point, not
just a repeat of the same computation on different input).

| Model | Δf/f (u/t=0.0006) | MAC vs. tuned mode-35 shape |
|---|---|---|
| **True full-order FE** | **-2.790%** | **0.805** |
| Diagonal-only ROM (current, in production) | -2.382% | 1.000 |
| **Off-diagonal-aware ROM (CMS-projected)** | **-2.803%** | **0.802** |

Same pattern as pattern 103: the off-diagonal-aware version is within 0.46% (relative) of the true FE
shift, versus the diagonal-only model's 14.6% gap, and its MAC (0.802) again matches FE's own MAC
(0.805) almost exactly. Full 3-point FE result for pattern 157: -2.790%, -2.744%, -2.651% (MAC 0.805,
0.802, 0.792 at u/t=0.0006/0.0012/0.0019) -- note the shift's magnitude *shrinks* with amplitude here
(opposite direction from pattern 103, where it grew), consistent with a real, pattern-dependent
nonlinear-mistuning interaction rather than a fixed universal correction. This is a second,
independent confirmation of the veering mechanism and the CMS-projection fix, at a substantially more
severe mistuning level, with the same magnitude of gap-closure.

---

**PROPER R-PINN-vs-FE FREQUENCY SWEEP (retracted attempt now redone and cross-validated).** Built a
purpose-built dense sweep (241 points, +-6% around f_lin) using the ROM's own closed-form linear
solver (`Step4.solve_linear_frf`) plus Step 5's exact feature-engineering formulas for
`log_uot_norm`/`omega_tilde`, cross-validated at the linear limit against the already-trusted
eigenvalue-based ROM number before trusting anything. Two real bugs found and fixed along the way,
same discipline as everywhere else this session:
1. First pass used too narrow a sweep window (+-2%) -- the peak landed at the window edge (an edge-
   truncation artifact, the exact failure mode the retracted attempt already taught us to watch for).
   Widened to +-6%.
2. Second pass tracked the GLOBAL L2 amplitude across all 50 modes, not mode 35's own modal
   component -- since EO-8 forcing excites the whole tight 1B cluster, this let the "peak" lock onto
   a neighbouring mode's resonance instead of mode 35's, unlike the eigenvalue-based MAC-tracking
   calc this is being validated against. Fixed to track `|Q[35]|` specifically (both on the linear-ROM
   side and the R-PINN-predicted side, apples-to-apples).

With both fixed, cross-validation passed: R-PINN's own implied linear-limit peak (3.000%) matches the
trusted eigenvalue-based reference (2.978%) to within 0.7% relative. At all three target amplitudes
(u/t=0.0006/0.0012/0.0019), R-PINN's predicted peak stayed at exactly 3.000% -- the frequency grid's
~0.32 Hz resolution is coarser than whatever additional (amplitude-dependent, nonlinear) shift exists
on top of the dominant linear-mistuning shift, consistent with Section 3.7's own finding that the
corrected (weakened) mode-35 cubic coefficient barely enters the nonlinear regime at these amplitudes
-- not further resolvable without a finer grid, which was not pursued given the marginal value.

**R-PINN vs. true FE (pattern 103):** R-PINN's implied shift (3.000% at all 3 amplitudes) versus FE's
actual (2.962%, 3.007%, 3.098%) -- gaps of 1.3%, 0.2%, 3.2% relative. This is a genuinely good result:
R-PINN, despite being trained purely on the (diagonal-only-mistuning) ROM/AFT-HBM data, ends up close
to the true FE value, because its residual-from-linear-ROM architecture means its baseline (the
closed-form linear ROM response) already carries most of the correct physics -- consistent with the
linear ROM's own u/t~0 prediction (2.978%) already sitting close to FE's own u/t=0.0006 value
(2.962%). This closes the previously-open R-PINN-vs-FE comparison honestly, with the caveat that the
amplitude-dependence itself (not just the dominant mistuning-linear shift) was not resolvable at this
sweep's grid resolution.

---

**MODE-35 DIAGONAL OUTLIER: investigated further, ruled OUT the precision/SNR explanation --
this is a genuine, amplitude-growing anomaly, not noise.** Reran the off-diagonal-pilot diagonal
cross-check for mode 35 specifically at 8x the original probe amplitude (u/t=0.0024, vs v2's 0.0012)
and a tighter force-residual tolerance (1e-9 vs v2's 1e-8) -- if the 53%-off discrepancy were a
measurement-precision/SNR problem, more signal margin should shrink it. It did not: the ratio moved
from 1.5293 (53% off) at v2's amplitude to 2.4924 (149% off) at 2x that amplitude -- getting WORSE,
not better, as probe amplitude increases. This rules out precision/SNR as the explanation (a real SNR
problem would improve with more signal, per the same A^3 scaling logic that fixed the original pilot's
noise-floor issue) and points instead to a genuine physical effect that grows with amplitude faster
than the assumed pure-cubic (A^3) scaling -- most plausibly a higher-order (quintic or beyond)
restoring-force term becoming non-negligible for this specific mode at this amplitude, or amplitude-
growing contamination from mode 35's neighbours in the tightly-packed 1B cluster (consistent with
mode 35 showing the most severe cluster-veering behaviour of any probed mode throughout this session's
other findings -- e.g. its MAC dropping faster than any other tracked mode under both nonlinearity and
mistuning). Reported as a genuine, unresolved anomaly requiring a proper higher-order force-fit
(not just a single-cubic-term fit) to characterize correctly -- real further work, not a bug to
silently retry away. The two other probed modes (34, 32) remain validated to 1.6%/11.2%.

---

**RESOLVED (with an important reframing) via a genuine multi-amplitude quintic fit.** Before fitting
anything, re-verified the sign convention itself: mode 35's eigenvector is only defined up to an
overall sign (as all eigenvectors are), and reloading it across separate ANSYS sessions does not
guarantee a consistent sign -- confirmed v2's data needed a sign flip (odd_part and linear_subtracted
had opposite signs, physically impossible for a real restoring force at small amplitude) while v3 and
a new third probe (v4, u/t=0.0006, half v2's amplitude, same tight tolerance) did not. This is now
detected per-run via a physical sign-consistency check rather than assumed fixed, and reproduces the
already-established 52.9%-off v2 result exactly, confirming the check itself is correct.

With three correctly-signed amplitude points (u/t=0.0006/0.0012/0.0024, i.e. A, 2A, 4A), fit a
two-term model g_cubic(A) = c3*A^3 + c5*A^5 (odd-order terms only, since the even-part cancellation is
exact) by weighted least squares. Result: c3 implies Lambda_fit = 2.375e15 against the already-
patched value 2.127e15 (K3_sec[35,35,35], from the more robust multi-amplitude backbone-fit method
used throughout Section 3.7 for the primary diagonal correction) -- 11.6% off, essentially matching
mode 32's already-accepted 11.2% cross-validation agreement. The quintic term is large: comparable in
magnitude to the cubic term at the largest probe amplitude (quintic/cubic ratio grows from 0.27 at the
smallest amplitude to 1.06 at the largest), confirming mode 35 genuinely has a much stronger higher-
order restoring-force contribution than modes 34/32, which is exactly what made the naive single-
amplitude cubic-only reaction-force probe look like a 53-149% "outlier" -- an artifact of assuming
pure-cubic scaling in a method that was never meant to see this much 5th-order content, not an error
in the tensor. (The smallest-amplitude point's own residual against the fit is large relative to its
signal, most likely a genuine measurement-precision floor at that specific amplitude given the tight-
CNVTOL setup was tuned for the larger v2/v3 amplitudes; a 2-point fit using only v2+v3 gives a similar
Lambda_fit, 2.570e15, 20.8% off, so the qualitative conclusion is not sensitive to including this
smallest point.)

**Conclusion:** the mode-35 diagonal cubic-tensor value is NOT re-patched -- the existing, more
robustly-derived multi-amplitude backbone-fit value stands. What changed is the independent reaction-
force cross-check itself: properly accounting for mode 35's genuine quintic contribution brings it
into normal cross-validation agreement (11.6%, comparable to mode 32's 11.2%) with the established
value, resolving what looked like an unexplained anomaly into an understood, physically real
higher-order effect. All three originally-probed modes (35, 34, 32) are now genuinely cross-validated
via this independent method, at 11.6%, 1.6%, and 11.2% respectively.

**Seventh update — framing rewrite, and follow-up on the two open items from the last message.**

- **Discussion framing (Fig. 24 paragraph) rewritten to the requested framing.** The paragraph
  immediately following the Fig. 24 caption no longer claims C is the best on any single number. It
  now states explicitly: E wins under pure in-distribution accuracy (the ceiling, attainable when the
  deployment mistuning distribution is known a priori); C wins under a stated balanced-deployment
  weighting (accuracy 0.30 / worst-regime 0.25 / robustness 0.20 / physics 0.15 / dist-agnostic 0.10)
  and is recommended as the best all-rounder / production surrogate, not the outright leader; D is
  named as the cheaper physics-free option when auditability isn't required; the OFAT split
  (ΔR²=+0.173 residual form, +0.006 physics top-up) is cited by number. A new Fig. 25 (the composite
  deployment-score bar chart, both weightings side by side) was inserted right after Fig. 24 to make
  this checkable rather than asserted — both green-highlighted as new content.
- **Table 5 MAC-based reporting, the strongNL-empty-regime disclosure, and the Fig 3/4/10/11/12/21/6
  "not regenerated from the original script" disclosures were all already fixed earlier in this
  session** — re-checked this round and confirmed still present and correct. Not re-touched.
- **Point 1 (three-way FE vs ROM vs R-PINN comparison at held-out mistuned Stage-4 test patterns,
  the original protocol below) is honestly still NOT done**, and is distinct from the tuned-baseline
  + 50-mode diagonal-tensor + off-diagonal-pilot validation work that WAS done this session. Re-confirmed
  this is accurately reflected in both this file and the docx (the Limitations section states the
  validation performed is against a tuned full-order baseline and a reaction-force-based tensor
  re-derivation, not a full-order run of an actual mistuned pattern). The complication that makes this
  bigger than it looks: the ROM's mistuning is implemented as a per-mode **energy-fraction diagonal
  weighting** in the secondary CMS basis (`Step4.py::build_per_blade_sensitivities`), not a literal
  full-order geometric thickness perturbation carried through meshing — a direct `K_full[eqs,:][:,eqs]`
  restriction was tried and rejected because it inflates each blade's stiffness sensitivity by ~23,000x
  (coupling-to-hub stiffness leaks onto the diagonal). So a *true* full-order mistuned comparison can't
  reuse the existing full-order model as-is; it would need a full-order mesh with the blade
  thickness fields actually perturbed per the mistuning pattern, meshed and solved from scratch —
  materially more FE work than the 141+10 cases already run for the diagonal-tensor rebuild. Not
  attempted this round; left as explicitly open, scoped future work rather than silently implied done.
- **Performance numbers (AFT-HBM 0.3-18s/sample, R-PINN 0.27ms GPU/1.4ms CPU, 110h→2min Monte Carlo):
  traced their provenance, did not change the manuscript numbers.** Found the exact code these numbers
  come from: `Step4.py`'s `P6: timing extrapolation` block (~line 2604-2620) — it times 50 raw calls
  to `aft_hbm_solve()` directly (no convergence-loop, no I/O, no force calibration overhead) and
  multiplies that per-call time out across the full S1-S4 sample-count matrix to get the ~110-hour
  figure. So the numbers ARE traceable to real code, but they're a micro-benchmark extrapolation, not
  a wall-clock measurement of an actual full production run. Went looking for a real measured run to
  cross-check: `F:\Ansys PINN\ROM_data\rpinn_dataset_meta.json` records a genuine 200-pattern run at
  3038 s elapsed (~15.2 s/pattern, 80 freq. points/pattern with Newton+arclength continuation) — but
  that's a *different* solver (continuation, not harmonic balance), so it's suggestive
  (same order of magnitude, ~0.19 s/point vs. the claimed 0.3-18 s/sample) rather than a real
  cross-check of the same method, and I did not use it to alter the manuscript's claim — splicing a
  different solver's timing into an AFT-HBM claim would trade one unverifiable number for a
  misleadingly-precise wrong one. Manuscript numbers left as-is. If you want a real number here, the
  fix is cheap: rerun the P6 block (or just call `aft_hbm_solve` in a loop) on the production machine
  and log it — that's a ~1 minute measurement, not a re-derivation.
- **Split-fix retrain status**: running (background), currently on model C / stage 1 (linear warm-up,
  as expected R²=1.0000 trivially) as of this update. Full curriculum for all 5 models (A-E) at
  ~10-20 s/epoch × up to 200 epochs × 4 stages × 5 models has a lot of runway left. No downstream
  figures/tables/numbers have been regenerated against this retrain yet — Fig. 25 in the docx still
  uses the pre-split-fix `fig27b_composite_score.png`, and will need a re-generate-and-swap once the
  retrain completes.

## Protocol for the independent full-order nonlinear FE validation (Point 1) — original plan

Goal: break the circularity the editor flagged — right now every "validation" in the paper reuses
the same ROM + AFT-HBM machinery that generated the training data. A handful of true full-order
nonlinear FE runs, compared against both (a) the ROM/AFT-HBM value and (b) the R-PINN prediction at
the *same* condition, validates both the ROM itself and the surrogate in one pass.

**Pick conditions that were genuinely never used in training, validation, or hyperparameter
tuning** — i.e., from the held-out test set, ideally from the blind-spot bands (BS1/BS2), since
those are the surrogate's hardest, most scrutinized claims:

| Priority | Mode / EO | Pattern ID (Stage-4 test set) | Force band | Why |
|---|---|---|---|---|
| 1 | 35 / EO 8 | 3 or 12 | BS2 deep-nonlinear (u/t ≈ 1.4–2.0×10⁻³) | Tests the extrapolation-edge claim (7.4% MAPE) directly |
| 2 | 35 / EO 8 | 33 or 34 | BS1 onset (u/t ≈ 4–8×10⁻⁴) | Tests the interior-interpolation claim (3.0% MAPE) |
| 3 | 34 / EO 5 or 32 / EO 9 | any Stage-4 test pattern | one mid-range level (L6–L7) | Confirms the weaker-hardening modes too, not just mode 35 |

For each: build the mistuning pattern as thickness perturbations on the full parent FE mesh (same
CMM convention as Step 1/3), apply the engine-order traveling-wave force at the calibrated physical
amplitude for that (mode, pattern, level) — recoverable from the Step 4 dataset records — and run a
genuine full-order nonlinear steady-state solve (nonlinear transient run to steady state, or a
full-DOF HBM/AFT solve if your ANSYS setup supports it) at 3–5 frequency points bracketing the peak.
Extract blade-tip displacement at the same master DOFs used throughout the ROM.

Compare three numbers at each point: full-order FE amplitude, ROM+AFT-HBM amplitude (already in your
Step 4 dataset for that exact row), and R-PINN prediction. Report all three in a new
validation subsection and table — even a handful of points, if they land close to the ROM curve,
directly answers the editor's concern.

I can write the comparison/plotting script once you have the full-order results — send me the
extracted displacement values and I'll build the table and figure.

---

## Repository packaging plan (Point 6)

Package for GitHub (code) + Zenodo (data, for a DOI you can cite in the paper):
- **Code:** `step1.py`–`step3.py`, `Step4.py`–`Step8.py`, cleaned of the hardcoded
  `F:\Ansys PINN\...` paths (parameterize via a config file or CLI args).
- **Weights:** trained checkpoints for all five models (A–E) from Step 6.
- **Data:** a representative subset — I'd suggest the full Stage-3/Stage-4 test split (29,588 +
  test-Stage-3 samples, already isolated in `totality/Step 5/step5_split.json`) rather than the full
  629,924-sample archive, which keeps the download small while still letting anyone reproduce every
  reported metric exactly.
- **Docs:** a README walking through the pipeline order and what each script's output feeds the next.

Once you're ready, I can help write the README and clean the scripts' path handling — that's the
main blocker to publishing as-is (they currently hardcode your local drive layout).

---

## Additional fixes made after your follow-up (not from the editor's 7 points, but found while checking everything)

1. **Full blisk vs. sector, symmetric structure vs. asymmetric mesh.** You asked me to check Step 1
   specifically on this. Confirmed from `step1.py` and `Step1.txt`: the model is a genuine full
   36-blade part meshed as one body (loaded from a pre-built ANSYS `.dat`/`.inp` file — no cyclic-
   symmetry meshing commands anywhere in Step 1), not a single sector replicated by pattern. Each
   blade carries the same node *count* (21 tip nodes, 329 blade nodes — confirmed "uniform ✓" in the
   log) but not identical node coordinates/connectivity, which is exactly why the nominally-tuned
   36-mode 1B family still spans 2.70 Hz instead of being exactly degenerate. The paper already said
   this once, buried in Section 3.1 Results ("the residual spread reflects the discrete mesh of the
   parent model rather than any physical asymmetry") — I added an explicit sentence making this
   point directly in Section 2.1 (Methodology) where the model is first introduced, so a reviewer
   doesn't have to wait until Results to learn this.

2. **Terminology inconsistency (this one *was* flagged in the earlier detailed review and never
   actually got fixed in v4).** The paper called the same 50-dimensional reduced basis "compact
   eigen basis" in Methodology (6 times) but switched to "secondary basis" / "secondary mode(s)" in
   Results (14 times total), plus one instance of "compact eigenbasis" with no space. Standardized
   everything to "compact eigen basis" / "compact-basis mode(s)".

3. **Two references are missing volume/page numbers** — [10] Zhou et al. 2025 (Aerospace Science and
   Technology) and [83] Munachi et al. 2026 (your own Archives of Computational Methods in
   Engineering paper) both just say "(YYYY)." with nothing after. If these are now published with
   final page numbers, update them in EndNote — I didn't touch these since they're EndNote fields
   and I don't have reliable access to confirm the correct final numbers myself.

4. **Two background agents completed a systematic code-vs-paper cross-check** of every quantitative
   claim in Sections 2-4. I independently re-verified each of their findings against the primary
   source (the actual .py code and the JSON/CSV ground truth, not just the agents' summaries) before
   touching anything. Confirmed and fixed:

   - **Rayleigh damping bias: paper said "up to 25%," actual measured value is 9.98%≈10%.** Section
     2.2 contradicted Section 3.1 (which already correctly said 10%) and the actual `Step2.txt` log.
     Fixed 2.2 to say 10%, matching both the log and the rest of the paper.
   - **The mistuning stiffness/mass perturbation is diagonal, not "non-diagonal... capturing
     inter-blade coupling."** Verified directly in `Step4.py::build_per_blade_sensitivities` — its own
     docstring says explicitly "Off-diagonal cross-mode coupling is zero because K_sec and M_sec are
     diagonal in the secondary basis." The paper's Section 2.4 claimed the opposite. Rewrote the
     passage to describe what's actually implemented (a diagonal energy-fraction weighting) and to
     state plainly that mode veering is not resolved by this formulation — which is more honest and
     doesn't cost the paper anything, since nothing else relies on the coupling being present.
   - **The pseudo-arclength continuation algorithm described in Section 2.5 does not exist in the
     code.** This was the biggest one. The paper described a predictor-corrector scheme with an
     augmented tangent-vector state, a bordered arclength constraint, and a "debounced fold detection"
     dead-band (Δ=0.04, 4 consecutive steps) — I grepped `Step4.py` for every one of these terms and
     found none. What the code actually does: a fixed, curvature-refined frequency grid solved
     point-by-point with a warm-started Newton-Raphson + Levenberg-Marquardt damping + a trust-region
     step cap, falling back to a force-amplitude homotopy ramp when a point stalls near a fold, with
     branch jumps between up/down sweeps detected *after the fact* by comparing matched-frequency
     amplitudes (not via a live tangent-vector check). I rewrote the two paragraphs (and the related
     "fold confirmed, sweep terminated at 0.85×peak" claim, which also isn't in the code — both sweeps
     traverse the full grid) to describe the actual, real algorithm. This is a legitimate, different
     — and still robust — numerical method; it just isn't the one that was described.
   - **Down-sweep skip criterion: paper said "L1-L2," code skips L1-L7.** `Step4.py` config:
     `nl_skip_down_for_levels = [0,1,2,3,4,5,6]` (0-indexed = L1-L7), with the code's own comment
     citing a 1.4% peak-shift cutoff, not the paper's stated 1.0%. Fixed both places this appeared
     (Sections 2.5 and 2.6) to say L1-L7 / 1.4%.
   - **Table (backbone parameters): the max u/t values for modes 34 and 32 were wrong** — both
     agents independently traced them to the *wrong modes'* rows in the Step 3 console output. Fixed
     using the correct values from `backbone_validation.json`: mode 34 → 0.001416 (was 0.000739),
     mode 32 → 0.001180 (was 0.001027). The frequency and Δf/f% columns were already correct.
   - **The "R-PINN is top-2 in every column and never the weakest model" claim (appeared 3 times:
     Discussion text, Fig. 24 caption, Major Findings) is false.** Checked directly against
     `step7_section4_metrics.json`'s own `C_rank_per_column`: C is ranked **5th of 5 (last, i.e. the
     weakest model) on Stage 1**, and 3rd (not top-2) on Stage 2 and the linear-dose regime. It *is*
     ranked 1st or 2nd on the four cells that actually involve nonlinearity (S3, S4, weak-NL,
     strong-NL). Rewrote all three instances to state this honestly — I'd argue it's actually a
     *better* story: R-PINN's advantage concentrates exactly where the physics it was built for is
     active, rather than a vague "always in the top 2" claim that doesn't survive a reviewer checking
     your own numbers.
   - **Training compute cost: paper said "~2 GPU-hours," actual is ~0.24 GPU-hours (≈14 minutes).**
     Computed directly from `step5_results.json`'s per-stage `elapsed_s` for model C: 862.4 s total
     across all four curriculum stages. This was overstated by roughly 8×. Fixed — and this is good
     news, not bad: the real number makes the efficiency story stronger, not weaker.

   **Flagged, not touched** (could not verify from anything in this folder, but also no evidence
   they're wrong): the AFT-HBM per-sample cost (0.3-18 s), R-PINN inference latency (0.27 ms
   GPU / 1.4 ms CPU), the 110-hour→2-minute Monte Carlo comparison, and the ~280 CPU-hour dataset
   generation cost. None of these appear in any log or JSON I have access to. If you benchmarked
   these separately (e.g. a standalone timing script), they're probably fine — just let me know where
   the measurement lives, or confirm the numbers, so this can be marked resolved rather than just
   "unverified."

## Files in this folder
- `R-PINN Updated v5 (in progress).docx` — v4 + the two confirmed fixes (u/t reconciliation, novelty
  table). Not final — waiting on the EndNote reference, your verification of the Fan/Zhang numbers,
  and your call on the split-seed finding above.
- `step1.py`, `step2.py`, `step3.py`, `Step4.py`–`Step8.py` — canonical pipeline (loose files, per
  your confirmation these are the current ones, not the copies in subfolders).
- `totality/` — the full per-step evidence package (data/figures/json/csv) from the v4 zip.
- `reviewer_evidence_npy/` — the numeric ground-truth package answering the *earlier* detailed
  review's 9 points; this is what I cross-checked the v4 numbers against.
- `prior_review_round/` — the earlier, more detailed review (context, not the current task).
