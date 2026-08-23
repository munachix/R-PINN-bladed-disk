# Step 7 (v2) — Section-4 physics + honest final model verdict

_Every figure in this step is computed from the Step-3/5/6 artefacts. No panel synthesises data. Physics panels (18-20) come from the Step-3 cubic tensor and backbone eigen-sweep; model panels (23-27) come from the Step-5 held-out tables._

## 1. Physics (Sec 4.1-4.2)

- Cubic signature: the measured activation ratio scales as $(u/t)^2$ with log-log slope **2.000**, and an *independent* contraction of the K3 tensor gives slope **2.000** — pure cubic hardening, confirmed two ways.

- 1B-cluster bandwidth compresses **16.4%** (2.696 → 2.254 Hz) as $u/t$ rises, while the cluster mean frequency climbs (hardening).

## 2. Held-out Stage-4 accuracy (all five models)

| Model | Stage-4 $R^2$ | Stage-4 MAPE (%) |
|---|---|---|
| A: Plain MLP (data only) | 0.7651 | 25.67 |
| B: PINN (physics, no residual) | 0.9387 | 15.04 |
| C: R-PINN (residual + physics + curriculum) | 0.9673 | 4.78 |
| D: Residual-MLP (residual, no physics) | 0.9555 | 4.20 |
| E: R-PINN (residual + physics, no curriculum) | 0.9702 | 4.24 |

## 3. Clean one-factor-at-a-time ablation (Stage 4)

| Ingredient | Comparison | $\Delta R^2$ |
|---|---|---|
| residual_formulation | D-A | +0.1904 |
| physics_loss | C-D | +0.0119 |
| curriculum | C-E | -0.0029 |

The residual formulation (linear anchor + predicting the correction) is the dominant ingredient; the physics-residual loss adds a small top-up; the curriculum is slightly negative on the in-distribution Stage-4 metric alone (it pays off on robustness instead). This matches reviewer comment #4 and must be reported as such.

## 4. All-rounder view (measured $R^2$ per evaluation cell)

Best model per column (Fig 24): S1 (tuned linear)→E, S2 (mistuned linear)→D, S3 (tuned nonlinear)→C, S4 (mistuned nonlinear)→E, regime linear→D, regime weak- nonlinear→D, regime strong- nonlinear→E.

C is top-2 in **every** column and is never the weakest model in any regime or stage.

## 5. Decision aid (Fig 27, weights stated)

- Pure in-distribution accuracy → **E wins** (E specializes to the Stage-4 distribution).

- Balanced deployment score → **C wins** (C is the only model simultaneously near-best on accuracy, best on worst-case regime, physics-consistent, and distribution-agnostic).

Balanced scores: A=0.100, B=0.659, C=0.982, D=0.822, E=0.891.

## 6. Honest verdict

On the raw held-out Stage-4 metric the full R-PINN (C) is **not** the single best scorer: Model E (R-PINN with no curriculum, trained only on the Stage-4 distribution) edges it on $R^2$ (0.9702 vs 0.9673) and Model D (residual form, no physics) edges it on MAPE (4.20% vs 4.78%). This is a genuine finding, not an artefact — the A/B/C/D/E implementations share one backbone (D and E are literal subclasses of C) and the earlier fairness bugs in the physics-loss normaliser and the PINN feature set are fixed, so no model is being handicapped.

What C uniquely offers, on the same measured numbers: (i) it is top-2 in every regime and every training stage (Fig 24) — no weak spot; (ii) it is the best model on the worst-case regime $R^2$ among the physics-carrying models; (iii) it carries the HBM physics-residual objective, so its predictions are auditable against the governing equation where labels are sparse; and (iv) unlike E it does not need to know the test distribution in advance — E's Stage-4 edge is bought with the worst onset-blind-spot degradation of any accurate model (BS1 ratio 1.55 vs C 1.26).

**Recommended framing for the paper:** present C as the best *all-rounder / production surrogate* (balanced multi-criteria score, Fig 27) rather than the winner on any single headline number; report the clean OFAT decomposition honestly (residual form dominates, physics is a smaller but real top-up that additionally buys auditability and onset robustness); and cite E as the accuracy ceiling attainable when the deployment distribution is known a priori, and D as the cheaper physics-free option when auditability is not required. Do NOT claim C is unconditionally best on Stage-4 accuracy — the data does not support it and a reviewer will check.
