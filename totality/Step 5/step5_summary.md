# Step 5 Ablation Summary (v6.1 — factorial)

## Headline table

| Letter | Model | Stage | R² | MAPE % | NRMSE |  n  |
|---|---|---|---|---|---|---|
| A | A_PlainMLP | 1 | 0.9732 | 7.07 | 2.606e-02 | 176 |
| A | A_PlainMLP | 2 | 0.7937 | 26.05 | 5.958e-02 | 33,240 |
| A | A_PlainMLP | 3 | 0.9765 | 9.39 | 2.881e-02 | 166 |
| A | A_PlainMLP | 4 | 0.7558 | 26.23 | 8.801e-02 | 30,042 |
| B | B_PINN | 1 | 0.9749 | 12.82 | 2.524e-02 | 176 |
| B | B_PINN | 2 | 0.9779 | 18.73 | 1.949e-02 | 33,240 |
| B | B_PINN | 3 | 0.9638 | 8.80 | 3.574e-02 | 166 |
| B | B_PINN | 4 | 0.9698 | 12.51 | 3.097e-02 | 30,042 |
| C | C_RPINN | 1 | 0.9995 | 0.35 | 3.387e-03 | 176 |
| C | C_RPINN | 2 | 0.9994 | 0.29 | 3.208e-03 | 33,240 |
| C | C_RPINN | 3 | 0.9701 | 2.00 | 3.251e-02 | 166 |
| C | C_RPINN | 4 | 0.9679 | 3.52 | 3.190e-02 | 30,042 |
| D | D_ResidualMLP | 1 | 0.9956 | 1.30 | 1.060e-02 | 176 |
| D | D_ResidualMLP | 2 | 0.9983 | 0.52 | 5.365e-03 | 33,240 |
| D | D_ResidualMLP | 3 | 0.9773 | 1.66 | 2.829e-02 | 166 |
| D | D_ResidualMLP | 4 | 0.9703 | 3.59 | 3.068e-02 | 30,042 |
| E | E_RPINN_NoCurric | 1 | 0.9875 | 1.19 | 1.781e-02 | 176 |
| E | E_RPINN_NoCurric | 2 | 0.9938 | 0.65 | 1.032e-02 | 33,240 |
| E | E_RPINN_NoCurric | 3 | 0.9865 | 1.37 | 2.181e-02 | 166 |
| E | E_RPINN_NoCurric | 4 | 0.9742 | 3.34 | 2.862e-02 | 30,042 |

## Factorial ablation — one factor at a time (Stage 4)

Each row changes exactly one ingredient; Δ is the effect of ADDING that ingredient (positive ΔR² / positive MAPE reduction ⇒ the ingredient helps).

| Factor | Comparison | ΔR² | ΔMAPE (reduction, pp) | R²(with) | R²(without) |
|---|---|---|---|---|---|
| residual formulation | D−A | +0.2145 | +22.64 | 0.9703 | 0.7558 |
| physics loss | C−D | -0.0024 | +0.07 | 0.9679 | 0.9703 |
| curriculum | C−E | -0.0063 | -0.17 | 0.9679 | 0.9742 |

_Legacy (confounded) comparisons, for continuity with earlier drafts:_

| Confounded gap | Comparison | ΔR² | ΔMAPE (reduction, pp) |
|---|---|---|---|
| physics on plain MLP | B−A | +0.2139 | +13.72 |
| residual+anchor+curriculum on PINN | C−B | -0.0018 | +8.99 |

## Interpretation (computed from the numbers above)

- **Residual formulation vs physics loss (clean OFAT).** With the architecture held fixed, the physics loss changes Stage-4 R² by -0.0024 (C−D); with physics held out, the residual formulation changes R² by +0.2145 (D−A). The **residual formulation (D−A)** is the larger single contributor here (+0.2145 vs -0.0024 for the physics loss (C−D)). This is measured, not asserted.
- **Curriculum.** Removing the staged curriculum (train the same R-PINN directly on Stage 4, model E) changes Stage-4 R² by -0.0063 relative to the curriculum-trained R-PINN (C−E). A positive value means the curriculum helps at equal total budget; a value near zero means the schedule is not the source of the gain on the in-distribution Stage-4 test (check the retention and blind-spot tables for where the curriculum pays off).
- **Correction to the legacy narrative (reviewer comment #4).** In the old three-model comparison the PINN−MLP gap (B−A, ΔR²=+0.2139) is **larger** than the R-PINN−PINN gap (C−B, ΔR²=-0.0018). So in that confounded reading the **physics loss** carries more of the improvement than the step that adds the residual anchor (plus curriculum) on top of the PINN. Any text implying the residual anchor is the dominant contributor in the B→C comparison is inconsistent with these numbers and has been corrected; the clean OFAT rows above are the attribution the paper should quote.
- **Design note.** D and C are the *same* network; they differ only in whether the HBM physics term is in the loss. E and C are the *same* network and the *same* loss; they differ only in the training schedule (E gets the summed budget of all four stages, spent entirely on Stage 4). So each Δ above isolates a single ingredient.
