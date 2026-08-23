# Independent Full-Order Nonlinear FE Validation — Findings

> **CORRECTION (superseded by later work):** everything below used an inconsistent amplitude
> convention (vector-magnitude tip displacement instead of `step3.py`'s own single-component-max
> convention), which inflated the apparent over-scaling by ~1.3-1.4×. The ratios below (16-28×,
> 28.3×, etc.) are **not** the final numbers. The corrected, apples-to-apples over-scaling factor is
> **12-14×** (13.9/11.9/13.2 for modes 35/34/32) — see `TENSOR_REBUILD_RESULTS.md` and
> `FORCED_RESPONSE_VALIDATION.md` for the corrected values and the completed independent rebuild +
> forced-response validation. This file is kept as-is below as an honest record of the discovery
> process; do not cite its numeric ratios.

**Updated finding: your `step1.py`/`step2.py`/`step3.py` code is correct. The cubic tensor
(`K3_sec.npy`) itself appears to be over-scaled by roughly 16-28×, consistent across three target
modes and four amplitudes. The script that originally computed the raw finite-difference tangent
stiffness data (the "v7.1 ANSYS cache") is not present in this project or any of the backup zips I
searched — only its output (`physical_cubic_diffs_v71.npz`) survives. That script is what needs to
be found or rebuilt.**

## Part 1 — Your code (step1-3.py) is verified correct

I took `step3.py`'s own exact formulas (`compute_K3_jacobian`, `compute_nl_force_K3`, the
`eigh(K_sec + J3, M_sec)` backbone sweep) and ran them directly, in isolation, on the real cached
`K3_sec.npy` tensor at the exact amplitude your Table 5 reports for mode 35 (u/t = 0.001676). Result:
**Δf/f = 3.2533%**, against the paper's reported **3.2537%** — matching to four decimal places. I also
directly compared the physical mode shape your tensor calibration uses (`T @ Phi_sec[:,35]`) against
the raw full-order eigenvector from Step 1 (`Phi_all_modes.npy`): MAC = 0.99998, scale ratio = 0.9999
— essentially identical vectors. There is no bug in the tensor projection, the 1/6 and 1/3 Jacobian
prefactors, the symmetrization, or the backbone eigenvalue tracking. **This part of your pipeline
reproduces your own published number exactly.**

## Part 2 — Independent FE measurement vs. the cached tensor: a real, large gap

Using the validated full-order FE pipeline (see `fe_validation.py` and the earlier section below), I
measured the actual frequency shift at several amplitudes and back-calculated what cubic coefficient
(Λ, i.e. `K3_sec[mode][mode,mode]`) would be needed to produce that measured shift through the exact
same Jacobian formula. Compared against the tensor's actual cached value:

| Mode | u/t | Measured Δf/f | MAC | Cached Λ / FE-implied Λ |
|---|---|---|---|---|
| 35 | 0.00100 (raw calibration amplitude) | 0.0389% | 0.995 | **28.3×** |
| 35 | 0.00168 | 0.1126% | 0.978 | 27.4× |
| 35 | 0.00200 | 0.1625% | 0.967 | 27.1× |
| 35 | 0.01000 | 4.272% | 0.858 | 25.2× |
| 34 | 0.00200 | 0.1526% | 0.826 | 22.8× |
| 34 | 0.01000 | 4.260% | 0.622 | 20.0× |
| 32 | 0.00200 | 0.1547% | 0.632 | 16.2× |

Two things stand out. First, **the direction is consistent and large in every single measurement** —
the cached tensor always predicts a much bigger hardening effect than the independent FE probe
measures, never the reverse. Second, the ratio isn't a single clean constant — it drifts down with
amplitude (28→25 for mode 35 as u/t rises 10×) and is smaller for the weaker-hardening modes (34, 32)
than the strongest one (35). That pattern is what you'd expect from a mix of (a) a real, substantial
over-scaling in the original extraction, plus (b) my own measurement getting noisier at larger
amplitude and weaker modes as the near-degenerate 1B cluster mixes (MAC visibly drops: 0.995 → 0.360
across the table). So the ~16-28× figure is a reasonable range, not a single precise number — the
cleanest, highest-confidence data point (mode 35 at the exact raw calibration amplitude, MAC=0.995)
gives 28.3×.

**What I ruled out on my (FE) side**, across the full investigation: units (confirmed MKS/meters),
incomplete convergence (checked actual vs. target displacement to full precision), a zero-stress
artifact (nonzero strain energy and reaction force confirmed), boundary-condition strategy
(full-field vs. tip-only prescribed displacement — both undershoot, ruling out over-constraint),
convergence tolerance (tightened by 5 orders of magnitude, no change), the `PERTURB` material-key
setting (`AUTO` vs. explicit `TANGENT` — identical result), and mode-shape/amplitude convention
(proven identical to what your tensor calibration itself uses). My own measurements are internally
consistent: Δf/f follows a clean ~amplitude² power law across nearly two decades of amplitude for
mode 35 (slope ≈ 2.0, exactly the Duffing-cubic signature), which means I'm measuring something real
and physically consistent — just smaller than the cached tensor predicts.

## Part 3 — Where the actual bug most likely lives

`step3.py`'s own docstring is explicit that it does **not** perform the finite-difference/Richardson
extrapolation itself — it loads `physical_tangent_diffs_v71.npz` / `physical_cubic_diffs_v71.npz`
(the "v7.1 ANSYS cache") and only does the basis projection (`T^T · diff · T`) on top. The actual
code that ran the ANSYS restarts at the four stencil points (+ε, −ε, +ε/2, −ε/2) and combined them via
Richardson extrapolation is **not in `step1.py`, `step2.py`, or `step3.py` as they exist today** — I
confirmed this by reading `compute_all_perturbations()` in `step3.py`, which explicitly raises an
error if that cache is incomplete rather than computing anything itself.

I searched every backup zip in the New folder (`Everything.zip`, `Comment.zip`, `Done finally.zip`,
`Extra.zip`, `FINALLY (2).zip`, `Finally.zip`, `blisk_benchmark_python_done.zip`, `Step5.zip`, `file
from Step 6.zip`) and every oddly-named loose script (`Generator.py`, `Push.py`, `checkup.py`,
`diagnose_pce.py`, etc.) for anything matching "v7.1", "Richardson", or a real ANSYS perturbation
loop. I did not find it — every copy of `step3.py` I found is the same v7.8 "unified" version that
already assumes the cache exists. **If that original extraction script still exists anywhere — an old
`.py` file not in this project folder, a Jupyter notebook, an interactive APDL session log, or just
your memory of the exact stencil/Richardson code — that's the fastest way to find the actual bug.**
Likely places to check based on how the exponent factors line up: an incorrectly-weighted Richardson
combination, a mismatched step size between the numerator and denominator of the central-difference
formula, or a unit/scale inconsistency in how ε was applied during the actual ANSYS restart (as
opposed to how it's *computed* today in `compute_eps_per_mode`, which I verified matches the cached
`dq` values almost exactly — so ε-*sizing* is not the bug, something in how ε was *used* during the
restart likely is).

## What this means for the paper, honestly

If this holds up, the cubic tensor — and therefore the AFT-HBM training data, and therefore
everything R-PINN was trained to reproduce — has been calibrated against a hardening effect that's
roughly an order of magnitude (or more) too strong. R-PINN's R²/MAPE numbers would still be
"correct" in the sense that it faithfully learned to reproduce its training data; the concern is
whether that training data represents the true physics as accurately as the paper currently claims.
**I have not touched the manuscript based on this** — it's too consequential and not yet fully
resolved to act on without your sign-off. A full fix (finding/fixing the original extraction script,
regenerating the tensor, and re-running the downstream AFT-HBM dataset + R-PINN training) is a
multi-day undertaking, not something to do silently in this session.

## Files

- `fe_validation.py` — the working, validated FE probe script.
- `fe_validation_log.txt`, `fe_validation_results.json` — raw results, all 8 original cases.
- `diagnostic_*.py` — the five follow-up experiments (control case at calibration amplitude, tip-only
  BC, reaction/strain check, units check, MatKey=TANGENT check).
