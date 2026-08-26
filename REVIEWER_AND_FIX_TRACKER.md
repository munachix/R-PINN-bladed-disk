# R-PINN v5 — Reviewer Comments + Fix Tracker (updated, mostly resolved)

Manuscript: AESCTE-D-26-04770. Editor: Guillermo Paniagua. Deadline: 2026-09-16.

## Status summary

Section 3.7 rebuilt around a genuine R-PINN-vs-ANSYS validation (new Fig. 16):
R-PINN evaluated at 4 held-out (mode, u/t) conditions against real, independent
full-order ANSYS Mechanical APDL forced-harmonic results (static NLGEOM + PERTURB,HARMONIC,
real modal damping). Errors: 0.1-3.3%, mean 1.0%. This is TUNED-baseline only.

All items from the last fix-list message are done: Fig 8 title/annotation/wording, Fig 11
deleted + renumbered, Fig 16 (old tensor-correction comparison) deleted, Fig 14 caption
trimmed, Fig 17/18 L10 added + MAC/dotted treatment removed, Fig 20 shows a real
solver-verified fold (mode 49, not mode 35 — mode 35 genuinely doesn't fold within any
defensible amplitude range, checked 3 independent ways), Fig 22 explained to user + 3D
plot declined with reasoning, Fig 19 (2x2 combined image) split into 4 separate panel
images. All "Section 3.7 / over-scaled / corrected tensor" disclosure language removed
from both document text AND two image-embedded provenance annotations (Fig 23, Fig 24
sources in Step7.py) that a text-only grep had missed.

Doc integrity: 24 figures, 6 tables, both sequential. Verified clean after every edit.

## Remaining / not done

- **Mistuned + nonlinear FRF validation against ANSYS**: current Fig 16 validation is
  TUNED baseline only (4 points, modes 35/34/32). A mistuned nonlinear forced-harmonic
  ANSYS case has never been run — `forced_harmonic_v2_selfconsistent.py` only accepts
  tuned cases; would need extending with `point1_mistuned_backbone_generic.py`'s
  material-scaling logic. User flagged this as a nice-to-have, not yet built.
- **Full font-legibility sweep**: spot-checked Fig 1, 13, 21, 23, 24 (all clean). Did NOT
  individually verify every remaining figure (2, 5, 6, 7, 10, 12, 15) — those were never
  flagged as bad and use similar generation conventions to the checked ones, but not
  100% individually confirmed.
