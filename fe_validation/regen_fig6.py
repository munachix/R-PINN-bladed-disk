# -*- coding: utf-8 -*-
"""Regenerate Fig. 6 (four-stage curriculum / progressive physics activation)
with the retrained R-PINN's real per-stage R^2 values baked in, matching the
original figure's style as closely as possible."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["cmr10", "Times New Roman", "DejaVu Serif"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.formatter.use_mathtext"] = True

stages = ["S1: tuned linear", "S2: mistuned linear", "S3: tuned nonlinear", "S4: mistuned nonlinear"]
mistuning = [50, 100, 50, 100]
nonlinearity = [0, 0, 100, 100]
r2 = [0.988, 0.995, 0.983, 0.970]

ORANGE = "#c9670e"
BLUE = "#1f4e79"

fig, ax = plt.subplots(figsize=(10.6, 4.7), dpi=170)
x = np.arange(4)
w = 0.38
ax.bar(x - w / 2, mistuning, w, color=ORANGE, edgecolor="black", linewidth=0.6,
       label=r"Mistuning $\boldsymbol{\delta} \neq 0$")
ax.bar(x + w / 2, nonlinearity, w, color=BLUE, edgecolor="black", linewidth=0.6,
       label=r"Cubic nonlinearity $\mathbf{K}^{(3)} \neq 0$")

for xi, v in zip(x, r2):
    ax.text(xi, 108, rf"$R^2$={v:.3f}", ha="center", va="bottom", fontsize=15,
             color=BLUE, fontweight="bold")

ax.set_title("Four-stage curriculum: progressive physics activation", fontsize=16)
ax.set_ylabel("Active in stage (%)", fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(stages, fontsize=12.5)
ax.set_ylim(0, 122)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.grid(True, axis="y", linestyle="--", alpha=0.5)
ax.set_axisbelow(True)
ax.tick_params(labelsize=12)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=13,
          frameon=True, edgecolor="#888888")

fig.tight_layout()
out_path = r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision\fe_validation\fig6_corrected.png"
fig.savefig(out_path, dpi=170, bbox_inches="tight")
print(f"Saved {out_path}")
