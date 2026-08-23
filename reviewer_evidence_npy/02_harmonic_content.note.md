# Step 5 — harmonic content of the R-PINN (reviewer note)

This complements `step4_harmonic_content.md`; the two are consistent by construction.

- **Prediction.** Every model has TWO output heads: the fundamental complex amplitude `Q_nl` (h=1) from `out[:, :2n]` and the third-harmonic amplitude `Q_h3` (h=3) from `out[:, 2n:]`. The R-PINN therefore predicts both the fundamental and the third harmonic.
- **Physics residual (fundamental only).** The PINN residual is R(θ) = Z(ω)·Q_pred − F − F_NL,K3^(h1)(Q_pred), i.e. enforced on the fundamental; F_NL,K3^(h1) is the first-harmonic AFT projection of the cubic force (¾ K3 : Q_pred³).
- **Third harmonic (weak supervision).** `Q_h3` is constrained by a separate weak label loss with weight w_h3 = 0.05, not through the h=1 residual.
- **Solver / labels.** Data come from the AFT-HBM solver with harmonic set H = {1, 3} (odd only, cubic K3); labels stored are Q_lin, Q_nl (h1), Q_h3 (h3), residual_force (h1).
- **Convergence.** Verified in Step 4 (Check B) by re-solving H = {1,3,5} vs stored H = {1,3}; max ||ΔQ1||/||Q1|| = 1.63e-08 (< 2%).
