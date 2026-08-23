# -*- coding: utf-8 -*-
"""Regenerate Fig. 9 panel (a) with the corrected tensor's backbone data for
modes 35/34/32, honestly marking the amplitude range where single-mode
tracking is no longer reliable (MAC < 0.9) because only 3 of 50 modes'
coefficients have been corrected -- the still-uncorrected neighbours in the
same tightly-packed 1B cluster cause severe eigenvector veering once mode
35/34/32's own hardening is no longer strong enough to escape the cluster
quickly. Mode 0 (softest, untouched by the correction) is unchanged.

Panel (b) is NOT regenerated: the slope-2 check is a scale-invariant test of
the tensor's functional form (same reasoning as Step4's sanity_2_k3_slope),
so it remains valid using the original data and does not need correction.
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["cmr10", "Times New Roman", "DejaVu Serif"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 15

BB_PATH = r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\totality\Step 3\json\backbone_validation.json"
MAC_CLEAN_THRESHOLD = 0.9

with open(BB_PATH, encoding="utf-8") as f:
    bb = json.load(f)

series = [
    ("35", "Mode 35 ($f_{\\mathrm{lin}}$=636.43 Hz)", "#1f4e79", "o", "-"),
    ("34", "Mode 34 (ND=5)",   "#2e8b57", "s", "--"),
    ("32", "Mode 32 (ND=9)",   "#d2691e", "^", "--"),
    ("0",  "Mode 0 (softest)", "#808080", "D", "--"),
]

fig, ax = plt.subplots(figsize=(9, 6.3), dpi=170)

for mode, label, color, marker, ls in series:
    rec = bb["modes"][mode]
    u_t = [100.0 * x for x in rec["u_over_t"]]     # percent, matching original axis
    df = rec["df_pct"]
    mac = rec["MAC"]

    if mode == "0":
        ax.plot(u_t, df, color=color, marker=marker, linestyle=ls,
                 markersize=7, linewidth=1.6, label=label)
        continue

    # split into clean (MAC>=0.9) vs contaminated (MAC<0.9) segments
    clean_u, clean_df = [], []
    cont_u, cont_df = [], []
    for uu, dd, mm in zip(u_t, df, mac):
        if mm >= MAC_CLEAN_THRESHOLD:
            clean_u.append(uu); clean_df.append(dd)
        else:
            cont_u.append(uu); cont_df.append(dd)
    # include the first contaminated point in the clean line too, so the
    # solid line visually connects to the dotted continuation
    if cont_u:
        clean_u_ext = clean_u + cont_u[:1]
        clean_df_ext = clean_df + cont_df[:1]
    else:
        clean_u_ext, clean_df_ext = clean_u, clean_df

    ax.plot(clean_u_ext, clean_df_ext, color=color, marker=marker, linestyle=ls,
             markersize=7, linewidth=1.6, label=label)
    if cont_u:
        full_cont_u = clean_u[-1:] + cont_u
        full_cont_df = clean_df[-1:] + cont_df
        ax.plot(full_cont_u, full_cont_df, color=color, marker=marker,
                 linestyle=":", markersize=7, linewidth=1.6, alpha=0.45,
                 markerfacecolor="none")

ax.set_title("(a) Backbone curves: 1B family modes (corrected tensor)", fontsize=17)
ax.set_xlabel("Tip-thickness ratio $u/t$ (%)", fontsize=16)
ax.set_ylabel(r"Frequency hardening $\Delta f/f_{\mathrm{lin}}$ (%)", fontsize=16)
ax.grid(True, linestyle="--", alpha=0.5)
ax.set_xlim(left=0)
ax.set_ylim(bottom=0)
leg = ax.legend(loc="upper left", fontsize=13, framealpha=0.9)
ax.tick_params(labelsize=13)
ax.text(0.40, 0.58,
        "dotted/hollow: MAC$<$0.9 (cluster-veering with\n"
        "still-uncorrected neighbour modes --\n"
        "not a reliable single-mode value)",
        transform=ax.transAxes, ha="left", va="center", fontsize=10.5,
        style="italic", color="#444444",
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="#cccccc", alpha=0.85))

fig.tight_layout()
out_path = r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision\fe_validation\fig9a_corrected.png"
fig.savefig(out_path, dpi=170)
print(f"Saved {out_path}")
