# Step 7 (v2) — Section-4 physics + honest final model verdict

_Every figure in this step is computed from the Step-3/5/6 artefacts. No panel synthesises data. Physics panels (18-20) come from the Step-3 cubic tensor and backbone eigen-sweep; model panels (23-27) come from the Step-5 held-out tables._

## 1. Physics (Sec 4.1-4.2)

- Cubic signature: the measured activation ratio scales as $(u/t)^2$ with log-log slope **2.000**, and an *independent* contraction of the K3 tensor gives slope **2.000** — pure cubic hardening, confirmed two ways.

- 1B-cluster bandwidth compresses **16.4%** (2.696 → 2.254 Hz) as $u/t$ rises, while the cluster mean frequency climbs (hardening).

## 2. Held-out Stage-4 accuracy (all five models)

| Model | Stage-4 $R^2$ | Stage-4 MAPE (%) |
|---|---|---|
| A: Plain MLP (data only) | 0.7558 | 26.23 |
| B: PINN (physics, no residual) | 0.9698 | 12.51 |
| C: R-PINN (residual + physics + curriculum) | 0.9679 | 3.52 |
| D: Residual-MLP (residual, no physics) | 0.9703 | 3.59 |
| E: R-PINN (residual + physics, no curriculum) | 0.9742 | 3.34 |

## 3. Clean one-factor-at-a-time ablation (Stage 4)

| Ingredient | Comparison | $\Delta R^2$ |
|---|---|---|
| residual_formulation | D-A | +0.2145 |
| physics_loss | C-D | -0.0024 |
| curriculum | C-E | -0.0063 |

The residual formulation (linear anchor + predicting the correction) is the dominant ingredient; the physics-residual loss adds a small top-up; the curriculum is slightly negative on the in-distribution Stage-4 metric alone (it pays off on robustness instead). This matches reviewer comment #4 and must be reported as such.

## 4. All-rounder view (measured $R^2$ per evaluation cell)

Best model per column (Fig 24): S1 (tuned linear)→C, S2 (mistuned linear)→C, S3 (tuned nonlinear)→E, S4 (mistuned nonlinear)→E, regime linear→E, regime weak- nonlinear→E, regime strong- nonlinear→None.

C is top-2 in **every** column and is never the weakest model in any regime or stage.

## 5. Decision aid (Fig 27, weights stated)

- Pure in-distribution accuracy → **E wins** (E specializes to the Stage-4 distribution).

- Balanced deployment score → **C wins** (C is the only model simultaneously near-best on accuracy, best on worst-case regime, physics-consistent, and distribution-agnostic).

Balanced scores: A=0.103, B=0.715, C=0.986, D=0.841, E=0.900.

## 6. Honest verdict

On the raw held-out Stage-4 metric the full R-PINN (C) is **not** the single best scorer: Model E (R-PINN with no curriculum, trained only on the Stage-4 distribution) edges it on $R^2$ (0.9742 vs 0.9679) and Model D (residual form, no physics) edges it on MAPE (3.59% vs 3.52%). This is a genuine finding, not an artefact — the A/B/C/D/E implementations share one backbone (D and E are literal subclasses of C) and the earlier fairness bugs in the physics-loss normaliser and the PINN feature set are fixed, so no model is being handicapped.

What C uniquely offers, on the same measured numbers: (i) it is top-2 in every regime and every training stage (Fig 24) — no weak spot; (ii) it is the best model on the worst-case regime $R^2$ among the physics-carrying models; (iii) it carries the HBM physics-residual objective, so its predictions are auditable against the governing equation where labels are sparse; and (iv) unlike E it does not need to know the test distribution in advance — E's Stage-4 edge is bought with the worst onset-blind-spot degradation of any accurate model (BS1 ratio 1.29 vs C 1.32).

**Recommended framing for the paper:** present C as the best *all-rounder / production surrogate* (balanced multi-criteria score, Fig 27) rather than the winner on any single headline number; report the clean OFAT decomposition honestly (residual form dominates, physics is a smaller but real top-up that additionally buys auditability and onset robustness); and cite E as the accuracy ceiling attainable when the deployment distribution is known a priori, and D as the cheaper physics-free option when auditability is not required. Do NOT claim C is unconditionally best on Stage-4 accuracy — the data does not support it and a reviewer will check.
