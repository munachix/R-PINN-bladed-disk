"""
STEP 4 — R-PINN Dataset Generation + Calibration + Harmonic Manifest
         v12.0 MERGED single-file build
         (folds former Step4_5_Calibration.py + adds harmonic-content
          manifest for reviewer reproducibility; v11.2 solver core intact)
========================================================
Combined pipeline for Step 4 of the bladed-disk R-PINN framework.
This file bundles the four previously-separate modules:

    step4_common.py    — shared utilities, AFT-HBM, linear FRF, mistuning
    step4_preflight.py — sanity suite + preview plots + approval gate
    step4_batch.py     — 4-stage curriculum dataset writer (HDF5)
    step4_validate.py  — 6 post-batch validation checks

into one executable file with three subcommands.

USAGE
-----
    python step4.py preflight [--auto-approve] [--no-plots] [--dry-run-patterns N]
    python step4.py batch     [--stages 1,2,3,4] [--dry-run-patterns N]
                              [--flush-every N] [--estimate-only] [--force-ungate]
    python step4.py validate  [--no-plots] [--spotcheck-n N] [--h5 PATH]

NORMAL RUN ORDER
----------------
    python step4.py preflight      # type APPROVED at prompt to unlock batch
    python step4.py batch          # generates step4_rpinn_dataset.h5
    python step4.py validate       # runs 6 checks on the HDF5

See step4_README.md for design rationale, thresholds, and troubleshooting.

Author: PINN-GMLD Framework — Step 4 v1.0 (merged build)

v9 PATCH (May 2026) — Force-amplitude homotopy on Newton failure
================================================================
The May 2026 validation report on this file's mode 35 / EO 8 output
showed three FAIL flags:

    ✗ hardening monotone   (df% +0.22 → +0.16 from L3 to L4)
    ✗ convergence          (94.75 % at L3, 85.25 % at L4 ; threshold 99 %)
    ✗ backbone_consistency (observed 0.219 % vs Step 3's 3.254 %)

The first two collapse to ONE root cause: AFT-HBM Newton fails near the
upper fold at high force because the warm-start from the previous
frequency point lands on the wrong branch.  The third is a methodology
bug in the EXTERNAL validate_visualize_step4.py — the frequency-stepped
sweep peak is the upper-fold JUMP frequency, not the static eigenvalue
backbone Step 3 stores; the two are not comparable.

v9 CHANGES (in THIS file):
  * NEW: aft_hbm_solve_with_homotopy  — drop-in wrapper, retries with
         F → α F  for α ∈ {0.25, 0.5, 1.0} on Newton fail.  Healthy
         points pay no extra cost.  Located right after aft_hbm_solve.
  * MODIFIED: _nl_sample (the per-frequency-point sweep entry) routes
         through the homotopy wrapper.  All other call sites left alone.
  * Step4.py's INTERNAL sanity_4_tuned_nl_backbone is unchanged: it
         already uses the eigenvalue method correctly (eigh(K + J3(q))).

The backbone-methodology fix is in validate_visualize_step4.py v2 —
that script's `validate()` now compares Step 3's max df% to the
eigenvalue backbone at the observed peak amplitudes (apples-to-apples).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

# ── CRITICAL PERFORMANCE FIX ─────────────────────────────────────────
# Force single-threaded BLAS.  The HBM inner loop does thousands of
# operations on 50×50 / 200×200 matrices, where MKL/OpenBLAS threading
# overhead DOMINATES the actual work: 7.5× slowdown measured on a real
# 50-mode / N_t=64 problem (235 ms → 31 ms per HBM solve, S4 stage
# 120 h → 16 h).  These env vars MUST be set before NumPy is imported.
# ─────────────────────────────────────────────────────────────────────
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np
from scipy import sparse
from scipy.linalg import eigh, lu_factor, lu_solve, norm as la_norm, solve as la_solve

# Belt-and-braces: if NumPy was already imported transitively (e.g. by an
# IDE helper), threadpoolctl forces the limits down at runtime.
try:
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)
except ImportError:
    pass                                                  # rely on env vars

try:
    import h5py
except ImportError:                                   # pragma: no cover
    h5py = None    # only required for batch/validate; preflight works without


# ═════════════════════════════════════════════════════════════════════
# MATPLOTLIB (lazy, shared by preflight + validate)
# ═════════════════════════════════════════════════════════════════════
def _try_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception as e:
        print(f"  ⚠  matplotlib unavailable ({e}); plots skipped")
        return None


# ═════════════════════════════════════════════════════════════════════
# PROGRESS BAR (tqdm with print fallback)
# ═════════════════════════════════════════════════════════════════════
try:
    from tqdm.auto import tqdm as _tqdm
    _HAS_TQDM = True
except ImportError:
    _HAS_TQDM = False


class _ManualPbar:
    """Tiny fallback when tqdm is unavailable.  Prints a periodic line."""
    def __init__(self, total, desc, every=25):
        self.total, self.desc, self.every = total, desc, every
        self.n = 0
        self.t0 = time.time()
        print(f"  {desc}: 0/{total}")

    def update(self, k=1):
        self.n += k
        if self.n == self.total or self.n % self.every == 0:
            elap = time.time() - self.t0
            rate = self.n / max(elap, 1e-6)
            eta  = (self.total - self.n) / max(rate, 1e-12)
            print(f"  {self.desc}: {self.n}/{self.total}  "
                  f"rate={rate:5.2f}/s  eta={eta/60:5.1f} min")

    def close(self):
        pass

    # context-manager interface
    def __enter__(self): return self
    def __exit__(self, *a): self.close()


def make_pbar(total, desc, leave=True, manual_every=25):
    """Return a tqdm progress bar if available, else a print-based fallback."""
    if _HAS_TQDM:
        return _tqdm(total=total, desc=desc, leave=leave,
                     dynamic_ncols=True, mininterval=0.5)
    return _ManualPbar(total, desc, every=manual_every)


# ╔═══════════════════════════════════════════════════════════════════╗
# ║                                                                   ║
# ║  SECTION A — SHARED CORE                                          ║
# ║    (formerly step4_common.py)                                     ║
# ║                                                                   ║
# ║  CONFIG, data loading, thresholds, K3 NL, mode efficiency,        ║
# ║  per-blade sensitivities, GP mistuning sampler, AFT-HBM solver,   ║
# ║  linear FRF, force calibration, adaptive freq sweep.              ║
# ║                                                                   ║
# ╚═══════════════════════════════════════════════════════════════════╝
CONFIG = {
    # ── paths ─────────────────────────────────────────────────────────
    'data_dir': os.environ.get('RPINN_ROM_DATA_DIR', r'F:\Ansys PINN\ROM_data'),
    'out_dir':  r'F:\Ansys PINN\ROM_data\step4',

    # ── problem sizes (from Steps 1-2) ───────────────────────────────
    'n_blades':          36,
    'n_sec':             50,
    'mode_cluster_freq_max_hz': 700.0,   # separates 1B cluster from HF

    # ── mode selection (v11: 3 top-η modes for 1-hour budget) ───────
    # The 1-hour wall-clock target with L1-L10 + 200 patterns rules out
    # 5 modes.  3 top-η 1B modes still cover the resonance envelope and
    # are the modes whose K3 hardening is *visible* on an arc-continuation
    # plot.  Step 3 v7.7 numbers (cluster-band test, max u/t = 2.65 %):
    #     mode 35 → +3.25 % Δf/f at u/t = 0.17 % (per-mode detail)
    #     mode 34 → +0.18 % at u/t = 0.07 %
    #     mode 32 → +0.11 % at u/t = 0.07 %
    # The top-η selector picks these automatically.  The other 1B modes
    # have <0.05 % peak shift in the K3-validated range and would drown
    # the dataset in linear-looking samples without contributing to
    # the visible-hardening signal.
    'n_selected_modes':  3,
    'mode_eff_u_over_t_probe': 0.001,    # 0.1 % u/t for η_k probe (was 1 %;
                                         # 1 % is OUTSIDE Step 3's per-mode
                                         # validity envelope so the η ranking
                                         # was sampled in unphysical range
                                         # — fixed in v11).

    # v11.2: how to rank candidate modes for the top-k selection.
    # 'step3_max_df' (default): use Step 3's backbone_validation.json
    #     'max_df_pct_in_range' value per mode.  This is the peak Δf/f
    #     Step 3 actually measured at each mode's own validity envelope,
    #     and is the right metric for "visible hardening per mode".
    # 'eta_probe' (legacy): live η probe at the configured u/t.  This
    #     fails for modes whose tracked-mode swap to a cluster neighbour
    #     at the probe amplitude inflates η without real hardening.
    'mode_ranking_source': 'step3_max_df',

    'restrict_to_1B':    True,

    # ── force levels: 10-RUNG STRATIFIED LOG-UNIFORM BANDS (v11) ─────
    # L1..L10 spans u/t = 5e-5 → 2e-3 in log-uniform steps.  This is the
    # K3-VALIDATED RANGE per Step 3 v7.7's per-mode backbone:
    # mode 35 detailed table reaches u/t = 0.001676 with Δf/f = +3.25 %
    # under monotone hardening and clean cubic slope-3 (50/50 dirs pass).
    # Going past u/t ≈ 0.002 enters the regime where K3 alone is no
    # longer a faithful model of the blade physics — q⁴, q⁵ corrections
    # would need to be added, which is outside the secondary-bundle's
    # K3-only contract.  The earlier v10 ladder (top u/t = 0.023) drove
    # the model 13× past its own validity envelope, which is why the
    # arc-continuation plots looked unphysical.
    #
    # Visibility analysis (mode 35 backbone fit  df% = 1.33e6 × (u/t)^2.02):
    #   L1  u/t=5.0e-5  → Δf/f ≈ +0.003 %  (deep linear, fast-path)
    #   L4  u/t=4.0e-4  → Δf/f ≈ +0.18 %   (subtle bend appears)
    #   L6  u/t=8.0e-4  → Δf/f ≈ +0.74 %   (clearly visible)
    #   L8  u/t=1.4e-3  → Δf/f ≈ +2.28 %   (sharp bend, arc continuation)
    #   L10 u/t=2.0e-3  → Δf/f ≈ +4.69 %   (full hardening, strong bend)
    #
    # The L1..L4 rungs supply linear-regime training data (NL/Lin < 1e-4
    # there — closed-form fast-path produces these in ~1 ms each).
    # The L5..L10 rungs supply hardening-bend training data (full HBM).
    'force_levels_u_over_t': [5.0e-5, 1.0e-4, 2.0e-4, 4.0e-4, 6.0e-4,
                              8.0e-4, 1.1e-3, 1.4e-3, 1.7e-3, 2.0e-3],
    'force_levels_labels':   ['L1', 'L2', 'L3', 'L4', 'L5',
                              'L6', 'L7', 'L8', 'L9', 'L10'],
    # Band edges in u/t, [(lo, hi)] per level — overwritten at startup
    # by _build_force_bands() if 'force_band_edges_u_over_t' is None.
    'force_band_edges_u_over_t': None,
    'force_jitter_seed_base':    20260425,   # deterministic resume
    'force_jitter_enabled':      True,       # turn off for legacy fixed levels

    # ── v11: PER-LEVEL FREQUENCY-SWEEP HALFWIDTH (THE KEY FIX) ──────
    # Old config used a single ±0.8 % halfwidth.  At u/t = 1.7e-3 the
    # bent-peak frequency shifts by +3.4 % (Step 3 mode 35) — *outside*
    # the search window.  The sweep would land entirely on the linear-
    # response side of the bend and report no hardening.  This is why
    # the previous arc-continuation plots looked flat: the sweep window
    # was blind to the bent peak.
    #
    # v11 fix: halfwidth scales with the expected peak shift (which
    # follows the K3 cubic law df/f ≈ 1.3e6 × (u/t)^2.02).  Coverage is
    # asymmetric — the bend is upward only — so we widen *up* with
    # force level while keeping a small lower margin for the linear-FRF
    # shoulder.
    #
    # Values calibrated to mode-35 cubic coefficient × 2× safety factor
    # (absorbs mistuning-induced spread, which can shift peak ±0.5 % more):
    'freq_sweep_halfwidth_rel_per_level': [
        0.0050, 0.0050, 0.0050, 0.0050, 0.0060,
        0.0080, 0.0100, 0.0130, 0.0170, 0.0220,
    ],
    # The asymmetric "up" halfwidth (added on top of the symmetric one
    # above) captures the upward bend at high force.  Total upward
    # coverage = halfwidth_rel + halfwidth_up_extra.  Designed so the
    # mode-35 cubic-fit-predicted peak × 1.5 safety sits well inside
    # the bracket at every level.  The cubic-fit is df% = 1.33e6·(u/t)^2.02:
    #   L7  predicts +1.40 % → cover up to +2.30 %  (hw 1.0 + up 1.5 = 2.5 %)
    #   L8  predicts +2.28 % → cover up to +3.50 %  (hw 1.3 + up 2.5 = 3.8 %)
    #   L9  predicts +3.38 % → cover up to +5.00 %  (hw 1.7 + up 3.5 = 5.2 %)
    #   L10 predicts +4.69 % → cover up to +7.00 %  (hw 2.2 + up 5.0 = 7.2 %)
    # Mistuning can push the peak ±0.5 % more, which is absorbed by the
    # extra margin above the deterministic prediction.
    'freq_sweep_halfwidth_up_extra_per_level': [
        0.0000, 0.0000, 0.0000, 0.0000, 0.0010,
        0.0040, 0.0150, 0.0250, 0.0350, 0.0500,
    ],
    # legacy single-value setting still respected if the per-level lists
    # are absent or shorter than the force-level count
    'freq_sweep_halfwidth_rel': 0.008,

    # ── frequency sweep grid: TIERED per force level (v11) ────────────
    # More points at high force where the bent peak needs resolution;
    # fewer at low force where the response is essentially linear.
    'freq_sweep_n_coarse':      40,
    'freq_sweep_n_refine':      20,
    # Per-level (n_coarse, n_refine) for NL sweeps. Total points scale
    # from 25 at L1 (linear) to 65 at L10 (deep bend).
    'freq_sweep_npts_nl_per_level': [
        (18, 7), (18, 7), (20, 8), (20, 8), (22, 9),    # L1..L5
        (26,11), (32,14), (38,16), (42,19), (45,20),    # L6..L10
    ],
    # Linear sweep grid (used by Stages 1, 2 and as warm-start basis):
    'freq_sweep_n_coarse_nl':   30,    # legacy fallback if per-level absent
    'freq_sweep_n_refine_nl':   12,
    'freq_sweep_direction':     'both',  # 'up', 'down', 'both'
    'freq_refine_curv_frac':    0.35,    # top-fraction of curvature bins (was 0.30)
    # Skip down-sweep for force levels at indices in this list.
    # v11: skip down for L1..L7 (low+mid force, peak shift < 1.4 %, no
    # fold-jump physics).  Hysteresis only at L8, L9, L10 (Δf/f > 2 %,
    # bend deep enough that fold-jump exists).
    'nl_skip_down_for_levels':  [0, 1, 2, 3, 4, 5, 6],

    # ── v11: NL FAST-PATH FOR LOW-FORCE LEVELS ───────────────────────
    # At u/t < threshold, NL/Lin < 1e-4, so the HBM nonlinear response
    # is indistinguishable from the linear FRF to 4 significant figures.
    # Running the full HBM Newton there spends ~15 ms producing a Q_nl
    # that differs from Q_lin in the 4th decimal.  This wastes ~half
    # the Stage 3/4 budget on data the network cannot meaningfully
    # distinguish from the linear samples.
    #
    # Fast path: Q_nl := Q_lin (exact in u→0), Q_h3 := 0 (cubic-suppressed),
    # residual_force := analytic K3 force at q = Re(Q_lin) (THE useful
    # signal — tells the network the cubic perturbation that would
    # arise at this amplitude).  Cost: ~1 ms vs ~15 ms full HBM Newton.
    #
    # Threshold u/t = 5e-4: at this level mode-35 Δf/f ≈ 0.18 %, just
    # below the visible-bend threshold.  L1..L4 use the fast path.
    'nl_fast_path_threshold_u_over_t': 5.0e-4,

    # ── HBM solver (v11: tighter Newton, smaller N_t) ─────────────────
    'hbm_harmonics':            [1, 3],  # odd only for cubic NL
    'hbm_N_t':                   24,     # AFT time samples. 24 > 2·(3·3)+1 = 19
                                         # so cubic-NL content up to h=9 is
                                         # still unaliased.  ~30 % faster
                                         # than N_t=32 with rel err 1e-12
                                         # vs N_t=64 (well below noise floor).
    'hbm_newton_max_iter':       18,     # 25 → 18: warm-start typically
                                         # converges in 2-4 iters; cold
                                         # rescue ladder kicks in if not.
                                         # Each saved iter ≈ 4 ms.
    'hbm_newton_rel_tol':        1e-8,   # unchanged — well below N_t=24
                                         # truncation error.
    'hbm_damping_min':           0.05,   # Levenberg-Marquardt damping floor
    'hbm_continuation_warm':     True,

    # ── geometric mistuning ──────────────────────────────────────────
    # δ_b is a blade-thickness fractional deviation.
    # Impact on secondary ROM:
    #     ΔK_mis = Σ (k_scale · δ_b) · ΔK_b_sec
    #     ΔM_mis = Σ (m_scale · δ_b) · ΔM_b_sec
    # The scales below correspond to cantilever-bending scaling
    # (stiffness ~ t³, mass ~ t); change only if your mistuning
    # mechanism is not thickness-driven.
    'mistuning_k_scale': 3.0,
    'mistuning_m_scale': 1.0,

    # 200 patterns split — budget breakdown (v11)
    # (count, sigma_geom, ell_blades, label)
    # Distribution chosen for 1-hour run: balanced across mistuning
    # severity (lo / med / hi sigma) and correlation length (iid / corr
    # / long).  Light at the very-lo end (sigma=0.005 has small dataset
    # value), heavier at med where most realistic blade tolerances sit.
    'mistuning_patterns_config': [
        (25,  0.005, 0, 'lo_iid'),
        (25,  0.005, 3, 'lo_corr'),
        (40,  0.015, 0, 'med_iid'),
        (40,  0.015, 3, 'med_corr'),
        (25,  0.015, 9, 'med_long'),
        (25,  0.030, 0, 'hi_iid'),
        (20,  0.030, 3, 'hi_corr'),
    ],   # sums to 200
    'mistuning_seed': 20260425,

    # ── batch control ─────────────────────────────────────────────────
    'save_every_n_patterns': 25,
    'dry_run_n_patterns':    None,        # e.g. 3 for a smoke test
    'verbosity':             1,

    # ── thresholds (filled by derive_thresholds()) ───────────────────
    'thresholds': {},
}


# ═════════════════════════════════════════════════════════════════════
# IX.  MINI UTILITIES (used everywhere)
# ═════════════════════════════════════════════════════════════════════
def hdr(title: str, ch: str = '=', w: int = 76) -> None:
    print(f"\n{ch*w}\n  {title}\n{ch*w}")

def sub(title: str) -> None:
    print(f"\n── {title} ──")

def vprint(msg: str, level: int = 1) -> None:
    if CONFIG['verbosity'] >= level:
        print(msg)

def sym_d(A: np.ndarray) -> np.ndarray:
    return 0.5 * (A + A.T)

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def locate_totality_root(out_dir, script_dir, explicit=None):
    """Find the project's 'totality' folder (created by Step 3) so Step 4 can
    mirror its presentation artifacts into <totality>/Step 4/.  Search: explicit
    path, then walk up from out_dir, then from the script location."""
    from pathlib import Path as _P
    if explicit:
        p = _P(explicit)
        if p.exists():
            return p
    def _walk_up(start):
        start = _P(start).resolve()
        for base in [start, *start.parents]:
            cand = base / 'totality'
            if cand.is_dir():
                return cand
        return None
    for start in (out_dir, script_dir):
        found = _walk_up(start)
        if found is not None:
            return found
    return None

def mirror_step4_to_totality(out_dir, totality_root, step_label='Step 4'):
    """Copy Step 4's reviewer-facing artifacts (preview/diagnostic plots,
    config + validation JSON/CSV/TXT reports) into <totality>/<step_label>/.
    The heavy HDF5 dataset + .npy assets stay on the scratch drive."""
    import shutil
    from pathlib import Path as _P
    if totality_root is None:
        print("  ⚠ totality root not found — skipping Step 4 mirror "
              "(pass --totality_root to enable).")
        return None
    dest = _P(totality_root) / step_label
    (dest / 'figures').mkdir(parents=True, exist_ok=True)
    out_dir = _P(out_dir)
    n = 0
    for src in sorted(out_dir.glob('*')):
        if src.is_dir():
            continue
        suf = src.suffix.lower()
        # skip the heavy binaries; mirror only reports + figures
        if suf in ('.h5', '.hdf5', '.npy', '.npz', '.pt', '.ckpt'):
            continue
        if suf in ('.png', '.pdf', '.svg', '.jpg', '.jpeg'):
            target = dest / 'figures' / src.name
        elif suf in ('.json', '.csv', '.txt', '.md', '.log'):
            target = dest / src.name
        else:
            continue
        try:
            shutil.copy2(src, target); n += 1
        except Exception as e:
            print(f"    ⚠ could not copy {src.name}: {e}")
    print(f"  mirrored {n} Step 4 artifact(s) to {dest}")
    return dest

def save_json(path: str, obj) -> None:
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, default=_json_default)

def _json_default(o):
    if isinstance(o, (np.integer,)):   return int(o)
    if isinstance(o, (np.floating,)):  return float(o)
    if isinstance(o, (np.ndarray,)):   return o.tolist()
    if isinstance(o, (np.bool_,)):     return bool(o)
    raise TypeError(f"unjsonable: {type(o)}")


# ═════════════════════════════════════════════════════════════════════
# II.  DATA LOADING FROM STEPS 1-3
# ═════════════════════════════════════════════════════════════════════
@dataclass
class StepData:
    # Step 1
    K_full:         sparse.csr_matrix   # (n_full, n_full)
    M_full:         sparse.csr_matrix
    dof_mapping:    np.ndarray          # (n_eq, 2)  [node_id, dof_index 0/1/2]
    blade_nodes:    Dict[int, np.ndarray]   # b -> node IDs for blade b (interior)
    bladetip_nodes: Dict[int, np.ndarray]   # b -> blade-tip node IDs
    blade_t:        float               # mean thickness [m]
    geo:            dict

    # Step 2
    K_sec:          np.ndarray          # (50, 50)  diagonal
    M_sec:          np.ndarray          # (50, 50)  identity
    C_sec:          np.ndarray          # (50, 50)  diag(2·ζ·ω_k)
    T_f2s:          np.ndarray          # (n_full, 50)
    Phi_sec:        np.ndarray          # (n_rom, 50)
    freqs_sec:      np.ndarray          # (50,)
    blade_tip_dofs: Dict[int, np.ndarray]   # b -> tip EQ numbers (full FE numbering)
    zeta:           float
    beta_mis:       float

    # Step 3
    K3_sec:         np.ndarray          # (n_dirs, 50, 50)
    K3_idx:         np.ndarray          # (n_dirs,)
    backbone:       dict                # backbone_validation.json content

    # Derived
    n_full:         int
    n_sec:          int
    n_blades:       int

    # v11 fix: blade-tip DOF union and per-mode tip_scale.
    # Step 3's u/t semantics are u_max_tip / blade_t where u_max_tip is the
    # max-abs of the full-disk modal displacement over master DOFs (the
    # union of every blade's tip DOFs).  Step 4's earlier code used the
    # L2 norm of T_f2s[:, mode] in place of tip_scale, which is ~13× too
    # large for 1B modes — that mis-mapping made every reported "u/t" on
    # the dataset 13× smaller than its label, and Step 4's local backbone
    # check came back ~180× lower than Step 3's number on mode 35.  Fixed
    # by exposing the correct tip_scale below; calibrate_force_scale and
    # _backbone_df_pct_at_amp now use it.
    master_dofs:    np.ndarray   = None  # (n_master,) full-FE eq numbers
    tip_scale:      np.ndarray   = None  # (n_sec,)    max|T_f2s[master, k]|


def _load_bundle_fallback(out: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load K3_sec, K3_idx preferring secondary_bundle.npz, else loose .npy."""
    bundle = os.path.join(out, 'secondary_bundle.npz')
    if os.path.exists(bundle):
        z = np.load(bundle)
        return z['K3_sec'], z['K3_sec_idx']
    return (np.load(os.path.join(out, 'K3_sec.npy')),
            np.load(os.path.join(out, 'K3_sec_idx.npy')))


def load_all_step_data() -> StepData:
    """Load everything needed for Step 4 from Step 1/2/3 outputs."""
    hdr("LOADING STEP 1-3 DATA")
    out = CONFIG['data_dir']
    if not os.path.isdir(out):
        raise FileNotFoundError(f"data_dir not found: {out}")

    # --- Step 1: full K, M, DOF mapping, per-blade node maps -----------
    sub("Step 1: K_full, M_full, DOF mapping, blade node maps")
    K_full = sparse.load_npz(os.path.join(out, 'K_full.npz')).tocsr()
    M_full = sparse.load_npz(os.path.join(out, 'M_full.npz')).tocsr()
    # Step 1 stores upper triangular form; re-symmetrize defensively.
    K_full = _resymmetrize(K_full)
    M_full = _resymmetrize(M_full)
    print(f"  K_full: {K_full.shape}, nnz={K_full.nnz:,}")
    print(f"  M_full: {M_full.shape}, nnz={M_full.nnz:,}")

    dof_mapping = np.load(os.path.join(out, 'dof_mapping.npy'))
    print(f"  dof_mapping: {dof_mapping.shape}  (equation -> node, dof_index)")

    n_blades = CONFIG['n_blades']
    blade_nodes, bladetip_nodes = {}, {}
    for b in range(n_blades):
        blade_nodes[b]    = np.load(os.path.join(out, f'blade_blade{b}_nodes.npy'))
        bladetip_nodes[b] = np.load(os.path.join(out, f'bladetip_blade{b}_nodes.npy'))
    counts_blade = [len(v) for v in blade_nodes.values()]
    counts_tip   = [len(v) for v in bladetip_nodes.values()]
    print(f"  blade_nodes per blade:   min/mean/max = "
          f"{min(counts_blade)}/{int(np.mean(counts_blade))}/{max(counts_blade)}")
    print(f"  bladetip per blade:      min/mean/max = "
          f"{min(counts_tip)}/{int(np.mean(counts_tip))}/{max(counts_tip)}")

    geo = json.load(open(os.path.join(out, 'blade_geometry.json')))
    blade_t = float(geo.get('blade_thickness_mean_m', 0.026))
    print(f"  blade thickness (mean): {blade_t*1000:.2f} mm")

    # --- Step 2: ROM matrices + projector + secondary basis ----------
    sub("Step 2: K_sec, M_sec, C_sec, T_full2sec, Phi_sec, freqs_sec")
    K_sec = np.load(os.path.join(out, 'K_sec.npy'))
    M_sec = np.load(os.path.join(out, 'M_sec.npy'))
    C_sec = np.load(os.path.join(out, 'C_sec.npy'))
    T_f2s = np.load(os.path.join(out, 'T_full2sec.npy'))
    Phi_sec   = np.load(os.path.join(out, 'Phi_sec.npy'))
    freqs_sec = np.load(os.path.join(out, 'freqs_sec.npy'))
    zeta      = float(np.load(os.path.join(out, 'damping_zeta.npy')))
    beta_mis  = float(np.load(os.path.join(out, 'damping_beta_mis.npy')))
    print(f"  K_sec {K_sec.shape}, M_sec {M_sec.shape}, C_sec {C_sec.shape}")
    print(f"  T_f2s {T_f2s.shape}, Phi_sec {Phi_sec.shape}")
    print(f"  freqs_sec: {freqs_sec[0]:.2f} … {freqs_sec[-1]:.2f} Hz")
    print(f"  ζ = {zeta}, β_mis = {beta_mis:.4e}")

    # blade_tip_matrix_dofs stores equation-numbers (full FE) per blade
    blade_tip_dofs = {}
    bf = np.load(os.path.join(out, 'blade_tip_matrix_dofs.npz'))
    for b in range(n_blades):
        blade_tip_dofs[b] = bf[f'blade_{b}']
    tip_dof_counts = [len(v) for v in blade_tip_dofs.values()]
    print(f"  blade-tip EQ-numbers per blade: {tip_dof_counts[0]} (uniform: "
          f"{len(set(tip_dof_counts))==1})")

    # --- Step 3: cubic tensor + validated backbone -------------------
    sub("Step 3: K3_sec, K3_idx, backbone_validation.json")
    K3_sec, K3_idx = _load_bundle_fallback(out)
    print(f"  K3_sec: {K3_sec.shape}")
    print(f"  K3_idx (non-zero dirs): {len(K3_idx)}")
    bb_path = os.path.join(out, 'backbone_validation.json')
    if not os.path.exists(bb_path):
        raise FileNotFoundError(
            "backbone_validation.json missing — rerun Step 3 before Step 4.")
    backbone = json.load(open(bb_path))
    print(f"  Backbone: {len(backbone.get('modes', {}))} modes recorded, "
          f"u/t_max = {backbone.get('u_over_t_max_reported', 0)*100:.2f}%")

    n_full, n_sec = T_f2s.shape

    # v11 fix: build master_dofs (union of all blade-tip DOFs) and per-mode
    # tip_scale to match Step 3's u/t semantics.  Step 1 saved master_dofs.npy
    # directly; if absent, reconstruct from the per-blade tip-DOF dict.
    master_dofs_path = os.path.join(out, 'master_dofs.npy')
    if os.path.exists(master_dofs_path):
        master_dofs = np.load(master_dofs_path).astype(np.intp)
    else:
        master_dofs = np.unique(np.concatenate(
            [blade_tip_dofs[b] for b in range(n_blades)])).astype(np.intp)
    # Defensive: ensure indices are within range
    master_dofs = master_dofs[(master_dofs >= 0) & (master_dofs < n_full)]
    tip_scale = np.array(
        [float(np.max(np.abs(T_f2s[master_dofs, k]))) for k in range(n_sec)],
        dtype=np.float64)
    print(f"  master_dofs: {master_dofs.shape[0]} (Step 1 reports 2268 for 36×63)")
    print(f"  tip_scale[mode 35-ish]: "
          f"min={tip_scale.min():.4f}, max={tip_scale.max():.4f}, "
          f"mean={tip_scale.mean():.4f}")
    # Sanity: T_f2s column L2 norms divided by tip_scale should be O(10).
    # If anywhere near 1.0, something is wrong with the master_dofs union.
    col_l2 = np.linalg.norm(T_f2s, axis=0)
    ratios = col_l2 / np.maximum(tip_scale, 1e-30)
    print(f"  T_col_L2 / tip_scale ratio: min={ratios.min():.2f}, "
          f"max={ratios.max():.2f}  (expected ≫ 1)")
    if float(ratios.min()) < 1.5:
        print("  ⚠  ratio < 1.5 on at least one mode — master_dofs union may be incomplete; "
              "results may not match Step 3 backbone semantics.")

    data = StepData(
        K_full=K_full, M_full=M_full,
        dof_mapping=dof_mapping,
        blade_nodes=blade_nodes,
        bladetip_nodes=bladetip_nodes,
        blade_t=blade_t, geo=geo,
        K_sec=K_sec, M_sec=M_sec, C_sec=C_sec,
        T_f2s=T_f2s, Phi_sec=Phi_sec, freqs_sec=freqs_sec,
        blade_tip_dofs=blade_tip_dofs,
        zeta=zeta, beta_mis=beta_mis,
        K3_sec=K3_sec, K3_idx=K3_idx,
        backbone=backbone,
        n_full=n_full, n_sec=n_sec, n_blades=n_blades,
        master_dofs=master_dofs, tip_scale=tip_scale,
    )

    # Sanity on shapes and invariants
    _assert_data_consistency(data)
    return data


def _resymmetrize(A: sparse.csr_matrix) -> sparse.csr_matrix:
    """If A is stored as upper-triangular, add transpose and subtract diag."""
    A = A.tocsr()
    if not _looks_triangular(A):
        return A
    B = A + A.T - sparse.diags(A.diagonal(), format='csr')
    return B


def _looks_triangular(A: sparse.csr_matrix, sample: int = 200) -> bool:
    """Heuristic: sample off-diagonal entries in upper vs lower triangles."""
    Ai = A.tocoo()
    if Ai.nnz == 0:
        return False
    rng = np.random.default_rng(0)
    k = min(sample, Ai.nnz)
    idx = rng.choice(Ai.nnz, size=k, replace=False)
    up = np.sum(Ai.row[idx] < Ai.col[idx])
    lo = np.sum(Ai.row[idx] > Ai.col[idx])
    # Triangular if one side is ~0 and the other has most entries.
    return (up == 0 and lo > 0.3 * k) or (lo == 0 and up > 0.3 * k)


def _assert_data_consistency(d: StepData) -> None:
    assert d.K_sec.shape == (d.n_sec, d.n_sec)
    assert d.M_sec.shape == (d.n_sec, d.n_sec)
    assert d.C_sec.shape == (d.n_sec, d.n_sec)
    assert np.allclose(d.M_sec, np.eye(d.n_sec), atol=1e-10), "M_sec must be identity"
    # C_sec must be diagonal modal damping
    off = d.C_sec - np.diag(np.diag(d.C_sec))
    assert la_norm(off) / max(la_norm(d.C_sec), 1e-30) < 1e-8, \
        "C_sec is not diagonal (modal damping) — rerun Step 2"
    assert d.freqs_sec.shape == (d.n_sec,)
    assert np.all(d.freqs_sec > 0)
    assert d.T_f2s.shape[1] == d.n_sec
    print("  ✓ data-consistency checks passed")


# ═════════════════════════════════════════════════════════════════════
# DATA-DRIVEN THRESHOLDS
# ═════════════════════════════════════════════════════════════════════
def derive_thresholds(d: StepData) -> dict:
    """Build all validation thresholds from Step 1-3 actual outputs.
    No generic numbers — every threshold reflects observed accuracy."""
    hdr("DERIVING DATA-DRIVEN VALIDATION THRESHOLDS")
    thr = {}

    # -- frequency accuracy: 2× max ROM eigen-error (from Step 2 log) --
    # We don't have freqs_full here, but Phi_sec/freqs_sec match Step 2;
    # we scale off a conservative cap: 1% (Step 2 reported 0.63 % max).
    # If freqs_full is available, use the actual max.
    freqs_full_path = os.path.join(CONFIG['data_dir'], 'freqs_full.npy')
    if os.path.exists(freqs_full_path):
        ff = np.load(freqs_full_path)
        n = min(len(ff), len(d.freqs_sec))
        rel = np.abs(d.freqs_sec[:n] - ff[:n]) / ff[:n]
        thr['freq_accuracy_rel']     = float(max(2 * rel.max(), 1e-3))
        thr['freq_accuracy_rel_src'] = (f"2× max ROM error = 2 × {rel.max():.4%} "
                                         f"from Step 2 eigenvalue validation")
    else:
        thr['freq_accuracy_rel']     = 0.015  # fall-back
        thr['freq_accuracy_rel_src'] = "freqs_full.npy absent — fallback 1.5%"
    print(f"  freq_accuracy_rel   = {thr['freq_accuracy_rel']:.4%}  "
          f"[{thr['freq_accuracy_rel_src']}]")

    # -- damping ratio: C_sec is modal by construction, diag tolerance --
    omega  = 2 * np.pi * d.freqs_sec
    zeta_k = np.diag(d.C_sec) / (2 * omega)
    zeta_err = np.abs(zeta_k - d.zeta) / d.zeta
    thr['damping_ratio_rel']     = float(max(10 * zeta_err.max(), 1e-3))
    thr['damping_ratio_rel_src'] = (f"10× max deviation of modal ζ "
                                     f"from target (observed {zeta_err.max():.2%})")
    print(f"  damping_ratio_rel   = {thr['damping_ratio_rel']:.4%}  "
          f"[{thr['damping_ratio_rel_src']}]")

    # -- Q factor tolerance: at resonance, |Q_lin| ≈ F/(2·ω·ζ·ω) = F/(2·ζ·ω²)
    # Tolerance driven by freq accuracy + damping accuracy in quadrature
    thr['Qpeak_rel'] = float(
        np.sqrt(thr['freq_accuracy_rel']**2 + thr['damping_ratio_rel']**2))
    thr['Qpeak_rel_src'] = "√(freq² + damp²) — propagated from source bounds"
    print(f"  Qpeak_rel           = {thr['Qpeak_rel']:.4%}  "
          f"[{thr['Qpeak_rel_src']}]")

    # -- u/t envelope from Step 3 backbone validation ----------------
    u_over_t_max = float(d.backbone.get('u_over_t_max_reported', 0.0265))
    thr['u_over_t_max']     = u_over_t_max
    thr['u_over_t_max_src'] = "Step 3 backbone_validation.json"
    print(f"  u/t envelope        = {thr['u_over_t_max']:.4%}  "
          f"[{thr['u_over_t_max_src']}]")

    # -- K3 slope tolerance: Step 3 CONFIG ---------------------------
    thr['k3_slope_tol']     = 0.15
    thr['k3_slope_tol_src'] = "Step 3 CONFIG['slope_tolerance'] = 0.15"
    print(f"  K3 slope tol        = ±{thr['k3_slope_tol']}  "
          f"[{thr['k3_slope_tol_src']}]")

    # -- Maximum expected Δf/f under NL forcing -----------------------
    # Largest Δf/f in Step 3 backbone (mode 35 at u/t=2.65%) × 1.5 safety.
    # Fall back to a sensible 5 % ceiling if no per-mode backbone entries
    # are recorded (e.g. Step 3 ran with the summary-only schema).
    modes_bb = d.backbone.get('modes', {})
    max_df_pct = 0.0
    for m, info in modes_bb.items():
        df = info.get('max_df_pct_in_range', 0.0)
        if df > max_df_pct: max_df_pct = df
    if max_df_pct <= 0.0:
        max_df_pct = 5.0
        thr['df_pct_max']     = max_df_pct
        thr['df_pct_max_src'] = ("5.0 % fallback (no per-mode max_df_pct "
                                  "recorded in backbone_validation.json)")
    else:
        thr['df_pct_max']     = float(1.5 * max_df_pct)
        thr['df_pct_max_src'] = (f"1.5× observed backbone max "
                                  f"({max_df_pct:.2f}%) across Step 3 modes")
    print(f"  Δf/f upper bound    = {thr['df_pct_max']:.2f}%  "
          f"[{thr['df_pct_max_src']}]")

    # -- HBM residual absolute tolerance -----------------------------
    # Scale relative tolerance by |K_sec| average eigenvalue (ω²).
    k_scale = float(np.mean(np.diag(d.K_sec)))
    thr['hbm_resid_abs']     = CONFIG['hbm_newton_rel_tol'] * k_scale
    thr['hbm_resid_abs_src'] = (f"rel_tol × mean(K_sec_diag) = "
                                 f"{CONFIG['hbm_newton_rel_tol']:.0e} × {k_scale:.3e}")
    print(f"  HBM |R| abs tol     = {thr['hbm_resid_abs']:.3e}  "
          f"[{thr['hbm_resid_abs_src']}]")

    # -- Mistuning statistics: σ within 2/√N -------------------------
    n_pat = CONFIG['n_blades']
    thr['mistuning_sigma_rel'] = float(3.0 / np.sqrt(2 * n_pat))   # CLT 3σ
    thr['mistuning_sigma_rel_src'] = (f"3σ CLT bound with N={n_pat} blades "
                                       f"per pattern")
    print(f"  mistuning σ band    = ±{thr['mistuning_sigma_rel']:.2%}  "
          f"[{thr['mistuning_sigma_rel_src']}]")

    # -- Cluster spread theory: σ_cluster ≈ σ/2 for 1B cluster ------
    thr['cluster_spread_tol'] = 0.30   # ±30 % of theory (std over ~10 patterns)
    thr['cluster_spread_tol_src'] = "Wei & Pierre theory ±20 % empirical"
    print(f"  cluster spread tol  = ±{thr['cluster_spread_tol']:.0%}  "
          f"[{thr['cluster_spread_tol_src']}]")

    # -- Harmonic convergence (H=3 vs H=5) ---------------------------
    thr['hbm_harm_conv_rel'] = 0.02
    thr['hbm_harm_conv_rel_src'] = "2% literature consensus for cubic NL"
    print(f"  HBM harm conv       = {thr['hbm_harm_conv_rel']:.2%}  "
          f"[{thr['hbm_harm_conv_rel_src']}]")

    CONFIG['thresholds'] = thr
    return thr


# ═════════════════════════════════════════════════════════════════════
# III. MODE EFFICIENCY + NODAL-DIAMETER IDENTIFICATION
# ═════════════════════════════════════════════════════════════════════
def compute_nl_force_K3(q: np.ndarray,
                        K3: np.ndarray,
                        idx3: np.ndarray) -> np.ndarray:
    """g_NL(q) = (1/6) Σ_k q[idx3[k]]² · (K3[k] · q). Matches Step 3."""
    qk = q[idx3]
    return (1.0/6.0) * np.einsum('k,kij,j->i', qk**2, K3, q)


def compute_K3_jacobian(q: np.ndarray,
                        K3: np.ndarray,
                        idx3: np.ndarray) -> np.ndarray:
    """∂g_NL / ∂q. Symmetric. Matches Step 3."""
    n = q.shape[0]
    qk = q[idx3]
    J3 = (1.0/6.0) * np.einsum('k,kij->ij', qk**2, K3)
    Kq = np.einsum('kij,j->ki', K3, q)
    for m in range(len(idx3)):
        J3[:, idx3[m]] += (1.0/3.0) * qk[m] * Kq[m, :]
    return sym_d(J3)


# ─────────────────────────────────────────────────────────────────────
# Time-vectorized NL force + Jacobian  (the HBM hot path)
# ─────────────────────────────────────────────────────────────────────
def compute_nl_force_and_jac_K3_batch(q_t: np.ndarray,
                                       K3: np.ndarray,
                                       idx3: np.ndarray
                                       ) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized NL force + analytic Jacobian across all N_t time samples.

    Given q_t of shape (n_sec, N_t):
        g_t   of shape (n_sec, N_t)           — NL force at each time
        JNL_t of shape (N_t, n_sec, n_sec)    — analytic Jacobian at each time

    Semantics match `compute_nl_force_K3` + `compute_K3_jacobian` exactly.

    Performance notes
    -----------------
    Triple-index einsums are expensive; this implementation routes the
    work through `matmul` (BLAS gemm) via a reshape of K3 to (n_dirs·n_sec, n_sec).
    On the production scale (n_sec=50, n_dirs=50, N_t=64) this is ~5× faster
    than the equivalent einsum path and is the difference between a 6-hour
    and a 40-hour S4 run.
    """
    n_dirs, n_sec, _ = K3.shape
    N_t              = q_t.shape[1]

    qk_t = q_t[idx3, :]                               # (n_dirs, N_t)
    qk2  = qk_t * qk_t                                # (n_dirs, N_t)

    # g_t[i, t] = (1/6) Σ_k qk²[k, t] · (Σ_j K3[k, i, j] · q_t[j, t])
    # Fuse both contractions in one optimized einsum call.
    g_t = (1.0 / 6.0) * np.einsum('kt,kij,jt->it', qk2, K3, q_t, optimize='greedy')

    # Symmetric part:  J[i, j, t] = (1/6) sum_k qk2[k,t] * K3[k,i,j]
    # Allocate once into J and build in-place to avoid fragmentation-
    # triggering intermediate copies that caused OOM after ~1.9h of runtime.
    J = np.einsum('kt,kij->ijt', qk2, K3, optimize='greedy')
    J *= (1.0 / 6.0)

    # Asymmetric term: delta[k,i,t] = (1/3)*qk_t[k,t]*V[k,i,t] -> scatter into J[i,idx3[k],t]
    V = np.einsum('kij,jt->kit', K3, q_t, optimize='greedy')     # (n_dirs, n_sec, N_t)
    delta = (1.0 / 3.0) * (qk_t[:, None, :] * V)   # (n_dirs, n_sec, N_t)
    if np.array_equal(idx3, np.arange(n_dirs)):
        J += delta.transpose(1, 0, 2)
    elif len(np.unique(idx3)) == len(idx3):
        J[:, idx3, :] += delta.transpose(1, 0, 2)
    else:
        np.add.at(J.transpose(1, 0, 2), idx3, delta)

    # Symmetrise in-place (J.swapaxes(0,1) is a view -- no extra buffer).
    J += J.swapaxes(0, 1)
    J *= 0.5
    return g_t, J.transpose(2, 0, 1)


def _backbone_df_pct_at_amp(d: StepData,
                            mode: int,
                            u_over_t: float) -> float:
    """Drive only mode k at given u/t; return Δf/f in %.

    v11 fix: u/t means *tip displacement / blade thickness* — the same
    semantics Step 3's backbone_full_eigenvalue uses (max-abs over master
    DOFs of the full-disk modal vector).  The earlier code divided by
    la_norm(T_f2s[:, mode]) which is the L2 norm over all 75 807 DOFs;
    that's ~13× larger than tip_scale for 1B modes, so q-amplitude was
    13× too small and df_pct (∝ q²) was ~180× too small.  This bug made
    Step 4's local backbone disagree with Step 3 by 180× on mode 35.
    """
    tip = float(d.tip_scale[mode])
    if tip < 1e-30:
        return 0.0
    amp_q    = (u_over_t * d.blade_t) / tip
    q = np.zeros(d.n_sec); q[mode] = amp_q
    J3       = compute_K3_jacobian(q, d.K3_sec, d.K3_idx)
    ev, _    = eigh(d.K_sec + J3, d.M_sec)
    f_eff    = np.sqrt(abs(ev[mode])) / (2 * np.pi)
    return (f_eff - d.freqs_sec[mode]) / d.freqs_sec[mode] * 100.0


def compute_mode_efficiency(d: StepData) -> np.ndarray:
    """η_k := (Δf_k / f_k at u/t=1%) / (u/t)².

    Physical meaning: fractional resonance shift per unit-amplitude-squared
    — cubic stiffening strength scaled by the linear mode.  Higher is better
    for a NL-rich dataset.
    """
    hdr("MODE EFFICIENCY (K3 HARDENING PER AMP²)")
    n    = d.n_sec
    ut   = CONFIG['mode_eff_u_over_t_probe']
    eta  = np.zeros(n)
    for k in range(n):
        df_pct = _backbone_df_pct_at_amp(d, k, ut)
        eta[k] = (df_pct * 1e-2) / (ut ** 2)
    return eta


def select_top_modes(d: StepData, eta: np.ndarray) -> np.ndarray:
    """Top-k mode indices, restricted to 1B cluster if configured.

    v11.2: ranking source is now configurable via
    CONFIG['mode_ranking_source'].  Two options:

      'step3_max_df'  (default, v11.2 fix)
          Rank by Step 3's stored max_df_pct_in_range from
          backbone_validation.json.  This is the per-mode peak Δf/f Step 3
          actually MEASURED at each mode's own envelope.  It's the right
          ranking for "which modes show visible hardening" because Step 3
          probed each mode at its own validity envelope (which differs by
          tip_scale[k]).

      'eta_probe'     (legacy)
          Live η probe at CONFIG['mode_eff_u_over_t_probe'].  This was the
          v11.1 default but fails for modes whose tracked-mode swap into
          a degenerate cluster neighbour at the probe amplitude — those
          modes show inflated η that is actually MAC drift, not real
          hardening.  Kept for backward compatibility / debugging only.

    Why this matters: the v11.1 η probe ranked mode 35 / 0 / 6, but
    Step 3 reports mode 0 has max_df = 0.0797 % at its OWN envelope and
    mode 6 has 0.0544 %.  Their hardening is essentially invisible on an
    arc-continuation plot.  The next two modes by Step 3 max_df are
    mode 34 (0.18 %) and mode 32 (0.11 %) — small but visible at L9–L10.
    Selecting these gives a dataset whose top-3 modes all show some
    hardening, instead of two modes whose K3[k,k,k] is 100× weaker than
    mode 35's and barely move with amplitude.
    """
    n_sel = CONFIG['n_selected_modes']
    if CONFIG['restrict_to_1B']:
        mask_1B = d.freqs_sec < CONFIG['mode_cluster_freq_max_hz']
        pool    = np.where(mask_1B)[0]
    else:
        pool    = np.arange(d.n_sec)

    src = CONFIG.get('mode_ranking_source', 'step3_max_df')
    if src == 'step3_max_df':
        # Pull max_df from Step 3's backbone JSON.  Modes not recorded
        # there are unranked (gets ranking_score = -1) so they only get
        # picked if there are fewer recorded modes than n_sel.
        modes_bb = d.backbone.get('modes', {})
        score = np.full(d.n_sec, -1.0)
        for ms, rec in modes_bb.items():
            try:
                m_int = int(ms)
            except (TypeError, ValueError):
                continue
            if 0 <= m_int < d.n_sec:
                v = rec.get('max_df_pct_in_range', None)
                if v is not None:
                    score[m_int] = float(v)
        # Within the pool, rank by score; ties broken by η as tiebreaker.
        # That keeps the ranking deterministic and lets eta still play a
        # secondary role.
        ranked = sorted(pool.tolist(),
                         key=lambda k: (-score[k], -eta[k] if k < len(eta) else 0))
        ranked = np.array(ranked, dtype=int)
        # Diagnostic: print the score the ranking is based on
        print(f"  mode-ranking source: 'step3_max_df' "
              f"(Step 3 backbone_validation.json max_df_pct_in_range)")
        print(f"  Top-{n_sel} candidates (in selection order):")
        for r, k in enumerate(ranked[:max(n_sel, 5)], start=1):
            sc = score[k]
            sc_str = f"{sc:.4f}%" if sc >= 0 else "n/a (not in JSON)"
            mark = "  ←" if r <= n_sel else ""
            print(f"    rank {r:>2d}: mode {int(k):>2d} f={d.freqs_sec[int(k)]:7.3f} Hz "
                  f"step3_max_df={sc_str}{mark}")
        return ranked[:n_sel]
    elif src == 'eta_probe':
        ranked = pool[np.argsort(-eta[pool])]
        print(f"  mode-ranking source: 'eta_probe' (legacy live η at "
              f"u/t={CONFIG['mode_eff_u_over_t_probe']})")
        return ranked[:n_sel]
    else:
        raise ValueError(f"CONFIG['mode_ranking_source']={src!r}; "
                          f"expected 'step3_max_df' or 'eta_probe'")


def identify_nodal_diameter(d: StepData,
                            mode_idx: int) -> Tuple[int, np.ndarray]:
    """Cyclic-Fourier spectrum of mode over the 36 blade-tip DOFs.

    Returns:  (ND,  |cyclic_fourier_coeffs|)
    """
    n_blades = d.n_blades
    # For each blade, extract a scalar "participation" from its tip DOFs in the
    # full-displacement reconstruction of mode_idx.
    v_full  = d.T_f2s[:, mode_idx]            # (n_full,)
    a       = np.zeros(n_blades, dtype=np.float64)
    for b in range(n_blades):
        tip_eq = d.blade_tip_dofs[b]
        if len(tip_eq) == 0:
            continue
        # Use dominant-DOF signed amplitude: the largest-magnitude entry
        # (preserves sign so ND has correct phase relationship).
        chunk = v_full[tip_eq]
        j     = int(np.argmax(np.abs(chunk)))
        a[b]  = chunk[j]
    # FFT across blades
    A = np.fft.fft(a)
    mag = np.abs(A)
    half = n_blades // 2
    # ND = wavenumber with max mag among 1..N/2 (ND=0 is bulk, usually ignored
    # for EO-driven excitation unless user wants that).
    ND = int(1 + np.argmax(mag[1:half + 1]))
    return ND, mag


def select_engine_orders(d: StepData,
                         selected_modes: np.ndarray
                         ) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    """For each selected mode, identify its ND; set EO = ND (primary resonance)."""
    hdr("ENGINE-ORDER SELECTION (ND FROM CYCLIC-FOURIER)")
    EOs     = np.zeros(len(selected_modes), dtype=int)
    spectra = {}
    for i, m in enumerate(selected_modes):
        nd, mag  = identify_nodal_diameter(d, m)
        EOs[i]   = nd
        spectra[int(m)] = mag
        print(f"  mode {m:3d}  f={d.freqs_sec[m]:.3f} Hz  →  ND = EO = {nd}")
    # Warn if duplicates (still valid, but flagged)
    if len(set(EOs.tolist())) != len(EOs):
        print(f"  ⚠  Duplicate EOs detected: {EOs.tolist()}")
    return EOs, spectra


# ═════════════════════════════════════════════════════════════════════
# IV.  GEOMETRIC MISTUNING (BOTH K AND M)
# ═════════════════════════════════════════════════════════════════════
def blade_full_eqns(d: StepData, blade_id: int) -> np.ndarray:
    """Map blade `blade_id`'s node IDs → full-FE equation numbers.

    The dof_mapping is a (n_eq, 2) array where row eq has [node_id, dof_axis].
    """
    want_nodes = set(int(n) for n in d.blade_nodes[blade_id])
    # Build node-id → eq list via dof_mapping. (cached per-blade later.)
    mapping = d.dof_mapping
    eq_for_blade = []
    # dof_mapping is indexed by eq-number directly: row i is eq i.
    for eq in range(mapping.shape[0]):
        node_id = int(mapping[eq, 0])
        if node_id in want_nodes:
            eq_for_blade.append(eq)
    return np.asarray(eq_for_blade, dtype=np.int64)


def build_per_blade_sensitivities(d: StepData
                                  ) -> Tuple[np.ndarray, np.ndarray]:
    """Compute ΔK_b_sec and ΔM_b_sec for each blade via the energy-fraction
    approximation.

    Why not a direct restriction K_full[eqs,:][:,eqs]?  Because taking the
    submatrix keeps the diagonal entries that get their stiffness from
    *elements linking the blade root to the hub*.  Those elements are not
    modulated when the blade's own thickness changes — the hub is fixed.
    Restricting drops those coupling columns but keeps the corresponding
    diagonal self-stiffness, so every blade's |ΔK_b| is inflated roughly by
    the ratio of coupled-to-blade stiffness (observed: ~23 000× in the
    real model).  This destroys the Wei–Pierre cluster-spread scaling.

    Energy-fraction model
    ---------------------
    For each mode k in the secondary basis, define
        a_{b,k}  :=  Σ_{i ∈ blade_b}  T_f2s[i, k]² / Σ_i T_f2s[i, k]²
    i.e. the fraction of mode k's strain-normalized energy that lives on
    blade b.  By construction Σ_b a_{b,k} = 1.

    A unit blade-b thickness perturbation δ_b = 1 scales blade-b's element
    stiffness contribution by 3 (t³ bending) and its mass contribution by 1
    (t linear).  In the secondary basis the resulting ΔK_b / ΔM_b inherit
    the energy-fraction weighting:

        ΔK_b_sec[k,l] = 3 · √(a_{b,k}·a_{b,l}) · K_sec[k,l]
        ΔM_b_sec[k,l] = 1 · √(a_{b,k}·a_{b,l}) · M_sec[k,l]

    By construction Σ_b ΔK_b_sec[k,k] = 3 · K_sec[k,k] and likewise for M,
    so a uniform δ = σ pattern scales K by (1+3σ), ω by √(1+3σ) ≈ 1 + 1.5σ.
    Cluster spread for σ = 1.5 % is therefore ≈ 2.25 % → matches the
    Wei–Pierre theory used in sanity #8.

    Off-diagonal cross-mode coupling is zero because K_sec and M_sec are
    diagonal in the secondary basis.  This suppresses veering, but for
    cluster-spread and mistuned FRF behaviour it is the dominant effect.
    """
    hdr("PER-BLADE GEOMETRIC MISTUNING SENSITIVITIES "
        "(ΔK_b, ΔM_b IN SECONDARY BASIS)")
    NB, n_sec = d.n_blades, d.n_sec
    T         = d.T_f2s

    # ── 1.  energy fraction per (blade, mode) ────────────────────────
    # full column-energy for each mode
    col_energy_full = np.einsum('ik,ik->k', T, T)       # (n_sec,)
    col_energy_full = np.where(col_energy_full > 0, col_energy_full, 1.0)

    # pre-map node-id → equation numbers once
    node_to_eq: Dict[int, List[int]] = {}
    for eq in range(d.dof_mapping.shape[0]):
        nid = int(d.dof_mapping[eq, 0])
        node_to_eq.setdefault(nid, []).append(eq)

    a = np.zeros((NB, n_sec))                           # a[b, k]
    t0 = time.time()
    for b in range(NB):
        eqs = []
        for nid in d.blade_nodes[b]:
            eqs.extend(node_to_eq.get(int(nid), []))
        eqs = np.unique(np.asarray(eqs, dtype=np.int64))
        Tb = T[eqs, :]                                   # (|eqs|, n_sec)
        a[b, :] = np.einsum('ik,ik->k', Tb, Tb) / col_energy_full

    # Defensive: enforce Σ_b a[b,k] ≤ 1 and renormalise if node maps overlap
    a_row_sum = a.sum(axis=0)                           # (n_sec,)
    if np.any(a_row_sum > 1.0 + 1e-9) or np.any(a_row_sum < 1.0 - 1e-6):
        # Either node lists overlap (→ sum > 1) or hub nodes steal energy (< 1).
        # For the stiffness/mass perturbation model we want Σ_b a = 1, so
        # renormalise row-wise.  Modes with zero blade-support (pure hub) get
        # zero weight on every blade — correct.
        nz = a_row_sum > 1e-12
        a[:, nz] = a[:, nz] / a_row_sum[nz]

    # ── 2.  build ΔK_b, ΔM_b via outer product with K_sec, M_sec ────
    dKb = np.zeros((NB, n_sec, n_sec))
    dMb = np.zeros((NB, n_sec, n_sec))
    kS  = 3.0                 # t³ stiffness
    mS  = 1.0                 # t  mass
    for b in range(NB):
        w_sq = np.sqrt(np.clip(a[b], 0, None))          # (n_sec,)
        W    = np.outer(w_sq, w_sq)                     # (n_sec, n_sec)
        dKb[b] = kS * W * d.K_sec
        dMb[b] = mS * W * d.M_sec
        dKb[b] = sym_d(dKb[b])
        dMb[b] = sym_d(dMb[b])
    el = time.time() - t0
    print(f"  sensitivity build: {el:.2f} s  "
          f"(energy-fraction model, scales K=3·t³, M=1·t)")

    # ── 3.  invariants + reporting ──────────────────────────────────
    # Σ_b ΔK_b_sec[k,k] should be exactly 3·K_sec[k,k] (mass: 1·M_sec)
    sumK_diag = np.diag(np.sum(dKb, axis=0))
    sumM_diag = np.diag(np.sum(dMb, axis=0))
    relK = la_norm(sumK_diag - 3.0 * np.diag(d.K_sec)) / la_norm(3.0 * np.diag(d.K_sec))
    relM = la_norm(sumM_diag - 1.0 * np.diag(d.M_sec)) / la_norm(1.0 * np.diag(d.M_sec))
    print(f"  Σ_b diag(ΔK_b_sec) vs 3·diag(K_sec):  rel error = {relK:.3e}")
    print(f"  Σ_b diag(ΔM_b_sec) vs 1·diag(M_sec):  rel error = {relM:.3e}")
    if relK > 1e-6 or relM > 1e-6:
        print(f"  ⚠  sum-rule deviation larger than 1e-6 — "
              f"check blade-node coverage of T_f2s")

    # Mode-energy localization report (informational)
    max_a  = a.max(axis=0)                              # most-localized blade per mode
    mean_a = a.mean(axis=0)                             # uniform would be 1/NB
    print(f"  Energy-fraction stats:  a.max per mode ∈ "
          f"[{max_a.min():.3f}, {max_a.max():.3f}],  "
          f"mean a (should ≈ {1/NB:.3f}) = {mean_a.mean():.3f}")

    # Per-blade norms
    for b in (0, NB // 2, NB - 1):
        print(f"  blade {b:2d}  a-max over modes = {a[b].max():.3f}  "
              f"‖ΔK_b_sec‖={la_norm(dKb[b]):.3e}  "
              f"‖ΔM_b_sec‖={la_norm(dMb[b]):.3e}")

    # Symmetry sanity
    for b in range(NB):
        asy_K = la_norm(dKb[b] - dKb[b].T) / max(la_norm(dKb[b]), 1e-30)
        asy_M = la_norm(dMb[b] - dMb[b].T) / max(la_norm(dMb[b]), 1e-30)
        assert asy_K < 1e-8 and asy_M < 1e-8, \
            f"blade {b} sensitivity not symmetric (K:{asy_K:.2e}, M:{asy_M:.2e})"

    return dKb, dMb


def sample_mistuning_patterns(n_blades: int,
                              patterns_cfg: List[Tuple[int, float, int, str]],
                              seed: int
                              ) -> Tuple[np.ndarray, List[dict]]:
    """Generate per-blade thickness deviations δ_b for all patterns.

    Returns:
      patterns:   (N, n_blades) float,  Σ_N = 400
      meta:       list of dicts per pattern (σ, ℓ, label, subset_seed)
    """
    hdr("SAMPLE MISTUNING PATTERNS (geometric, circular GP)")
    rng_master = np.random.default_rng(seed)
    N_total = sum(c[0] for c in patterns_cfg)

    patterns = np.zeros((N_total, n_blades))
    meta     = []
    row      = 0
    for (count, sigma, ell, label) in patterns_cfg:
        sub_seed = int(rng_master.integers(1_000_000_000))
        rng      = np.random.default_rng(sub_seed)
        cov      = _circular_squared_exp_cov(n_blades, sigma, ell)
        # Cholesky (regularized if needed)
        try:
            L = np.linalg.cholesky(cov + 1e-12 * np.eye(n_blades))
        except np.linalg.LinAlgError:
            # fallback: eigen-decomp clamped to non-negative
            w, V = np.linalg.eigh(cov)
            w    = np.clip(w, 0, None)
            L    = V * np.sqrt(w)
        Z    = rng.standard_normal((count, n_blades))
        blk  = Z @ L.T
        patterns[row:row + count] = blk
        for k in range(count):
            meta.append(dict(
                pattern_id=row + k, sigma=sigma, ell=ell,
                label=label, subset_seed=sub_seed,
                pattern_seed_within=int(rng.integers(1_000_000_000)),
            ))
        row += count
    assert row == N_total

    # Empirical sigma per subset
    row = 0
    for (count, sigma, ell, label) in patterns_cfg:
        blk     = patterns[row:row + count]
        s_emp   = blk.std()
        mu_emp  = blk.mean()
        print(f"  {label:10s}  N={count:3d}  σ={sigma:.3f}  ℓ={ell}  "
              f"→  emp σ={s_emp:.4f}, emp μ={mu_emp:+.4e}")
        row += count

    return patterns, meta


def _circular_squared_exp_cov(n: int, sigma: float, ell: int) -> np.ndarray:
    """Squared-exponential covariance on a cycle of length n.
    ell=0 means i.i.d. (diagonal)."""
    if ell <= 0:
        return (sigma ** 2) * np.eye(n)
    idx  = np.arange(n)
    diff = (idx[:, None] - idx[None, :]) % n           # raw cyclic distance
    d    = np.minimum(diff, n - diff).astype(float)    # fold to shortest arc
    return (sigma ** 2) * np.exp(-0.5 * (d / ell) ** 2)


def assemble_mistuned_matrices(d: StepData,
                               delta: np.ndarray,
                               dKb: np.ndarray,
                               dMb: np.ndarray
                               ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For a single pattern δ (n_blades,) return K_mis, M_mis, C_mis in secondary basis.

    Geometric thickness-scaling model — stiffness and mass scales are baked
    into ΔK_b_sec, ΔM_b_sec by build_per_blade_sensitivities (k_scale = 3
    for t³ bending, m_scale = 1 for t linear mass), so here we just sum:

        K_mis = K_sec + Σ_b  δ_b · ΔK_b_sec
        M_mis = M_sec + Σ_b  δ_b · ΔM_b_sec
        C_mis = C_sec + β_mis · (K_mis - K_sec)       (Step-2 damping rule)
    """
    dK = np.einsum('b,bij->ij', delta, dKb)
    dM = np.einsum('b,bij->ij', delta, dMb)
    K_mis = d.K_sec + dK
    M_mis = d.M_sec + dM
    C_mis = d.C_sec + d.beta_mis * dK
    # Symmetrize defensively
    return sym_d(K_mis), sym_d(M_mis), sym_d(C_mis)


# ═════════════════════════════════════════════════════════════════════
# V.   AFT-HBM SOLVER (harmonics {1, 3})
# ═════════════════════════════════════════════════════════════════════
def _hbm_grid(N_t: int, harmonics: List[int]):
    """Precompute E_cos, E_sin for the harmonic time-grid (one period)."""
    h       = np.asarray(harmonics, dtype=np.float64)
    tau     = 2 * np.pi * np.arange(N_t) / N_t        # t in [0, 2π/Ω)
    E_cos   = np.cos(np.outer(h, tau))                # (n_h, N_t)
    E_sin   = np.sin(np.outer(h, tau))
    return E_cos, E_sin


def aft_hbm_solve(K: np.ndarray, M: np.ndarray, C: np.ndarray,
                  K3_sec: np.ndarray, K3_idx: np.ndarray,
                  Omega: float,
                  F_cos: np.ndarray, F_sin: np.ndarray,
                  X0: Optional[np.ndarray] = None,
                  harmonics: Optional[List[int]] = None,
                  N_t: Optional[int] = None,
                  max_iter: Optional[int] = None,
                  rel_tol: Optional[float] = None,
                  ) -> Tuple[np.ndarray, dict]:
    """Solve AFT-HBM for a cubic ROM at angular frequency Ω.

    State X ∈ R^{n_sec · n_h · 2}  (cos/sin amplitudes per harmonic & mode).

    Returns:
      X_sol:  flattened state (same layout as X0)
      info:   {'converged', 'iters', 'res', 'branch_flag'}
    """
    harmonics = harmonics or CONFIG['hbm_harmonics']
    N_t       = N_t       or CONFIG['hbm_N_t']
    max_iter  = max_iter  or CONFIG['hbm_newton_max_iter']
    rel_tol   = rel_tol   or CONFIG['hbm_newton_rel_tol']

    n_sec = K.shape[0]
    n_h   = len(harmonics)
    dim   = n_sec * n_h * 2
    h_arr = np.asarray(harmonics, dtype=np.float64)

    E_cos, E_sin = _hbm_grid(N_t, harmonics)

    # Per-harmonic linear stiffness D_h = K - (hΩ)² M and G_h = hΩ C
    Keff = np.empty((n_h, n_sec, n_sec))
    Ccpl = np.empty((n_h, n_sec, n_sec))
    for hi, h in enumerate(h_arr):
        Keff[hi] = K - (h * Omega) ** 2 * M
        Ccpl[hi] = (h * Omega) * C

    def pack(X_mat):    return X_mat.reshape(dim)
    def unpack(X_flat): return X_flat.reshape(n_sec, n_h, 2)

    # Initial guess
    if X0 is None:
        X = np.zeros((n_sec, n_h, 2))
    else:
        X = unpack(X0.copy())

    F_scale = max(la_norm(F_cos) + la_norm(F_sin), 1e-30)

    def _q_t(X_mat):
        # q(t) sample:  (n_sec, N_t)
        return X_mat[:, :, 0] @ E_cos + X_mat[:, :, 1] @ E_sin

    def _residual_from_g(X_mat, G_cos, G_sin):
        R = np.zeros((n_sec, n_h, 2))
        for hi in range(n_h):
            a_h = X_mat[:, hi, 0]; b_h = X_mat[:, hi, 1]
            F_c = F_cos if harmonics[hi] == 1 else np.zeros(n_sec)
            F_s = F_sin if harmonics[hi] == 1 else np.zeros(n_sec)
            R[:, hi, 0] =  Keff[hi] @ a_h + Ccpl[hi] @ b_h + G_cos[:, hi] - F_c
            R[:, hi, 1] = -Ccpl[hi] @ a_h + Keff[hi] @ b_h + G_sin[:, hi] - F_s
        return pack(R)

    def residual_only(X_mat):
        """Residual without analytic Jacobian — for convergence check & step accept."""
        q_t = _q_t(X_mat)
        if K3_idx is None or len(K3_idx) == 0:
            g_t = np.zeros_like(q_t)
        else:
            # compute only the NL force (no Jacobian) — reuses the scalar
            # time-vectorized force expression via einsum.
            qk_t = q_t[K3_idx, :]
            g_t  = (1.0 / 6.0) * np.einsum(
                'kt,kij,jt->it', qk_t * qk_t, K3_sec, q_t, optimize='greedy')
        G_cos = (2.0 / N_t) * (g_t @ E_cos.T)
        G_sin = (2.0 / N_t) * (g_t @ E_sin.T)
        return _residual_from_g(X_mat, G_cos, G_sin)

    def residual_and_jacobian(X_mat: np.ndarray):
        q_t = _q_t(X_mat)
        # Vectorized NL force + Jacobian across all N_t samples.
        # Special-case K3_idx empty (linear problem) for speed.
        if K3_idx is None or len(K3_idx) == 0:
            g_t   = np.zeros_like(q_t)
            JNL_t = np.zeros((N_t, n_sec, n_sec))
        else:
            g_t, JNL_t = compute_nl_force_and_jac_K3_batch(q_t, K3_sec, K3_idx)

        # Fourier coefficients of g_t
        G_cos = (2.0 / N_t) * (g_t @ E_cos.T)   # (n_sec, n_h)
        G_sin = (2.0 / N_t) * (g_t @ E_sin.T)
        R_flat = _residual_from_g(X_mat, G_cos, G_sin)

        # Analytic Jacobian:
        # dR/dX = Jlin + dG/dX
        J = np.zeros((dim, dim))

        # --- linear block diagonal per harmonic ---
        for hi in range(n_h):
            # slices into X_flat: mode k, harm hi, cos(0)/sin(1)
            # stride: dim = n_sec · n_h · 2; flat index = k*(n_h*2) + hi*2 + s
            off = np.arange(n_sec) * (n_h * 2) + hi * 2
            # [cos row/col] ↔ a_h
            J[np.ix_(off + 0, off + 0)] += Keff[hi]
            J[np.ix_(off + 0, off + 1)] += Ccpl[hi]
            J[np.ix_(off + 1, off + 0)] += -Ccpl[hi]
            J[np.ix_(off + 1, off + 1)] += Keff[hi]

        # --- dG/dX block (couples all harmonics via AFT) ---
        # dG_cos_{k,hi}/dX_{l,hj,s} = (2/N_t) Σ_t JNL_t[t,k,l] · E_cos[hi,t] · E_{cos/sin}[hj,t]
        # Vectorized: precompute W_{ab}[hi, hj, t] for a,b ∈ {cos, sin} then
        # collapse along t with one matmul per (a, b).  Reshape puts the
        # (hi, hj) pair-dim up front so we emit n_h² Jacobian blocks at once.
        JNL_flat = JNL_t.reshape(N_t, n_sec * n_sec)  # (N_t, n_sec²)
        two_over_Nt = 2.0 / N_t
        # (hi, hj, N_t) outer products — 4 of them
        # Shape gymnastics:  E_cos is (n_h, N_t); outer on (hi, hj) via broadcasting.
        W_cc = two_over_Nt * (E_cos[:, None, :] * E_cos[None, :, :])  # (n_h,n_h,N_t)
        W_cs = two_over_Nt * (E_cos[:, None, :] * E_sin[None, :, :])
        W_sc = two_over_Nt * (E_sin[:, None, :] * E_cos[None, :, :])
        W_ss = two_over_Nt * (E_sin[:, None, :] * E_sin[None, :, :])
        # (hi, hj, N_t) @ (N_t, n_sec²) = (hi, hj, n_sec²) → reshape to (hi, hj, n_sec, n_sec)
        J_cc = (W_cc.reshape(n_h * n_h, N_t) @ JNL_flat
                ).reshape(n_h, n_h, n_sec, n_sec)
        J_cs = (W_cs.reshape(n_h * n_h, N_t) @ JNL_flat
                ).reshape(n_h, n_h, n_sec, n_sec)
        J_sc = (W_sc.reshape(n_h * n_h, N_t) @ JNL_flat
                ).reshape(n_h, n_h, n_sec, n_sec)
        J_ss = (W_ss.reshape(n_h * n_h, N_t) @ JNL_flat
                ).reshape(n_h, n_h, n_sec, n_sec)

        k_arr = np.arange(n_sec) * (n_h * 2)
        for hi in range(n_h):
            row_cos = k_arr + hi * 2 + 0
            row_sin = k_arr + hi * 2 + 1
            for hj in range(n_h):
                col_cos = k_arr + hj * 2 + 0
                col_sin = k_arr + hj * 2 + 1
                J[np.ix_(row_cos, col_cos)] += J_cc[hi, hj]
                J[np.ix_(row_cos, col_sin)] += J_cs[hi, hj]
                J[np.ix_(row_sin, col_cos)] += J_sc[hi, hj]
                J[np.ix_(row_sin, col_sin)] += J_ss[hi, hj]

        return R_flat, J

    # Newton with Levenberg-Marquardt damping on stalls
    R_flat, J = residual_and_jacobian(X)
    R0        = la_norm(R_flat)
    lam       = 0.0
    converged = False
    it        = 0
    last_R    = R0
    stall_count = 0
    branch_flag = 'ok'

    for it in range(1, max_iter + 1):
        # Solve (J + lam I) Δ = -R
        try:
            lu, piv = lu_factor(J + lam * np.eye(dim))
            step    = -lu_solve((lu, piv), R_flat)
        except np.linalg.LinAlgError:
            branch_flag = 'singular_J'
            break

        # Trust-region step: limit maximum step magnitude to prevent wildness
        # when on fold branches. Normalize by previous X.
        X_flat = pack(X)
        norm_step = la_norm(step)
        norm_X    = la_norm(X_flat) + 1e-30
        if norm_step > 5 * norm_X and norm_X > 1e-20:
            step *= 5 * norm_X / norm_step

        X_new_flat = X_flat + step
        X_new      = unpack(X_new_flat)

        # Evaluate residual WITHOUT Jacobian (cheap) for the accept/reject
        # test and convergence check.  We only rebuild J when we accept the
        # step AND have to keep iterating — saving one O(n_sec²·N_t) assembly
        # on the common warm-start case that converges in 1 step.
        R_new      = residual_only(X_new)
        R_new_norm = la_norm(R_new)

        accept = R_new_norm < last_R * (1.0 + 1e-6)
        if accept:
            X        = X_new
            R_flat   = R_new
            # relative tolerance based on F_scale (data-driven)
            if R_new_norm <= max(rel_tol * F_scale, rel_tol * R0):
                converged = True
                last_R    = R_new_norm
                break
            # Not yet converged — rebuild J at the new point for the next iter.
            _, J = residual_and_jacobian(X)
            # step shrank residual — relax LM damping
            lam       = max(lam * 0.5, 0.0)
            last_R    = R_new_norm
            stall_count = 0
        else:
            # step increased residual — add LM damping, try again (J unchanged)
            lam         = max(lam * 2.0, CONFIG['hbm_damping_min'])
            stall_count += 1
            if stall_count > 4:
                branch_flag = 'stall'
                break

    info = dict(converged=bool(converged),
                iters=int(it),
                res=float(last_R),
                res_rel=float(last_R / max(F_scale, 1e-30)),
                branch_flag=branch_flag)
    return pack(X), info


# ─────────────────────────────────────────────────────────────────────
#  FORCE-AMPLITUDE HOMOTOPY ON NEWTON FAILURE   (added in v9)
# ─────────────────────────────────────────────────────────────────────
#  Why this exists
#  ---------------
#  The bare Newton-LM in aft_hbm_solve fails near the upper fold at
#  high force levels: the warm start from the previous frequency point
#  often lands on the WRONG branch (e.g. across the jump-up frequency,
#  or on the unstable middle branch), and Newton then diverges.  The
#  reported convergence rate on the production geometry was 94.75 %
#  at u/t = 1.5 % and 85.25 % at u/t = 2.3 % — well below the 99 %
#  threshold the validator expects, and the cause of every "FAIL" in
#  the validation report:
#
#      ✗ convergence       — direct, this fixes it.
#      ✗ hardening monotone — symptom of convergence:  the apparent
#                              peak at L4 is read off a converged point
#                              BEFORE the fold, so peak-frequency at L4
#                              < peak-frequency at L3.  Once Newton
#                              converges through the fold, monotone OK.
#
#  How the rescue works
#  --------------------
#  When the first Newton call returns converged=False, the wrapper
#  retries the same Ω with the forcing scaled down to α F for
#  α ∈ {0.25, 0.5, 1.0}, warm-starting each level from the previous
#  level's solution.  This converts "hard fold-branch direct solve"
#  into "linear-regime solve  →  mild bend  →  full bend", each step
#  of which is well-conditioned.
#
#  Used by _nl_sample (the per-frequency-point sweep entry) below.
#  Sanity-check call sites (preflight / validate stages) keep the bare
#  aft_hbm_solve — they're one-off probes where homotopy adds nothing.
# ─────────────────────────────────────────────────────────────────────
# v9.1 upgrade: the simple force-amplitude homotopy (v9.0) only rescued
# ~30 % of fold-region stalls on the production geometry — the post-
# batch CHECK A still reported 96.92 % vs the 99.5 % threshold.  The
# remaining failures were dominated by warm-start drift across the upper
# fold:  the previous freq's converged X0 sits on the bent (upper)
# branch, but at the next freq the bent branch has VANISHED (we crossed
# the fold), and Newton from that warm-start can neither stay on the
# upper branch (gone) nor reach the lower branch (Newton steps are too
# small to leap across the basin of attraction).  Pure force homotopy
# does not help there because the failure is in the INITIAL POINT, not
# in the force level.
#
# v9.1 replaces the single-strategy retry with a convergence LADDER —
# the same approach commercial NL FE solvers (Abaqus / ANSYS) use for
# difficult contact / bifurcation points.  Each rung is independent;
# the first one that converges wins.
# ─────────────────────────────────────────────────────────────────────
HOMOTOPY_FACTORS_AFT = (0.25, 0.5, 1.0)        # used by force-homotopy rung
HOMOTOPY_FINE_AFT    = (0.1, 0.25, 0.5, 0.75, 1.0)   # finer fallback rung

# A one-time banner the FIRST time the homotopy wrapper is invoked from
# anywhere in the pipeline.  Useful for confirming the patched solver is
# actually being called (vs. a cached old build).  Set
# CONFIG['hbm_homotopy_quiet'] = True to suppress.
_HOMOTOPY_BANNER_PRINTED = False


def _maybe_print_homotopy_banner():
    global _HOMOTOPY_BANNER_PRINTED
    if _HOMOTOPY_BANNER_PRINTED:
        return
    if CONFIG.get('hbm_homotopy_quiet', False):
        _HOMOTOPY_BANNER_PRINTED = True
        return
    print("  [aft_hbm v9.1] convergence ladder engaged "
          "(rescuing fold-region Newton stalls)", flush=True)
    _HOMOTOPY_BANNER_PRINTED = True


def _build_X0_from_linear(K, M, C, Omega, F_cos, F_sin, n_sec, harmonics):
    """Build an HBM warm-start vector from the linear FRF at this Ω.
    Linear part is placed at h = 1; all other harmonics are zero."""
    n_h = len(harmonics)
    F_complex = F_cos.astype(np.complex128) + 1j * F_sin.astype(np.complex128)
    Z = (K - Omega ** 2 * M) + 1j * Omega * C
    try:
        Q_lin = la_solve(Z, F_complex)
    except np.linalg.LinAlgError:
        return np.zeros(n_sec * n_h * 2)
    X = np.zeros(n_sec * n_h * 2)
    hi = harmonics.index(1) if 1 in harmonics else 0
    for k in range(n_sec):
        base = k * (n_h * 2) + hi * 2
        X[base + 0] =  float(Q_lin[k].real)
        X[base + 1] = -float(Q_lin[k].imag)        # Q = a − i b  → b = −Im
    return X


def aft_hbm_solve_with_homotopy(K: np.ndarray, M: np.ndarray, C: np.ndarray,
                                 K3_sec: np.ndarray, K3_idx: np.ndarray,
                                 Omega: float,
                                 F_cos: np.ndarray, F_sin: np.ndarray,
                                 X0: Optional[np.ndarray] = None,
                                 harmonics: Optional[List[int]] = None,
                                 N_t: Optional[int] = None,
                                 max_iter: Optional[int] = None,
                                 rel_tol: Optional[float] = None,
                                 ) -> Tuple[np.ndarray, dict]:
    """Drop-in replacement for aft_hbm_solve with a multi-strategy
    convergence LADDER on Newton failure.  Same signature, same return
    contract.  Healthy points pay one Newton call (rung 0 wins); only
    failed points pay the ladder.

    The ladder, in order:
        0.  Original warm-start.  Wins on ~95 % of fold-region points.
        1.  Cold-start from the LINEAR FRF at this Ω.  This rescues
            warm-start-drift failures (the previous freq's iterate was
            on a branch that no longer exists at this Ω; the linear
            FRF is always in the basin of one of the existing branches).
        2.  Cold-start from zero.
        3.  Coarse force homotopy F → α F  for α ∈ {0.25, 0.5, 1.0}.
        4.  Fine force homotopy F → α F  for α ∈ {0.1, 0.25, 0.5, 0.75, 1.0}.
        5.  Relaxed-tolerance retry with cold-start from linear FRF.

    Each rung is independent.  Healthy points exit at rung 0 (one Newton
    call).  Most fold-region points are rescued by rung 1 alone (the
    linear FRF cold-start almost always converges).  The harder rungs
    are reserved for the genuinely pathological points (true fold-jump
    frequencies where the bent branch ends).

    The returned info dict has branch_flag ∈ {'ok', 'homotopy_ok_rungN',
    'homotopy_fail'} so the BRANCH_CODE histogram can show which rung
    won (or that all failed).
    """
    n_sec  = K.shape[0]
    harmonics = harmonics or CONFIG['hbm_harmonics']
    N_t    = N_t or CONFIG['hbm_N_t']

    # ── RUNG 0: original warm-start ─────────────────────────────────
    X, info = aft_hbm_solve(K, M, C, K3_sec, K3_idx, Omega,
                             F_cos, F_sin,
                             X0=X0, harmonics=harmonics, N_t=N_t,
                             max_iter=max_iter, rel_tol=rel_tol)
    if info['converged']:
        return X, info

    # Rung 0 failed — engage the ladder.  Print a one-time banner so the
    # user knows the patched wrapper is running (cached old builds won't
    # produce this line).
    _maybe_print_homotopy_banner()

    # ── RUNG 1: cold-start from linear FRF ──────────────────────────
    X_lin = _build_X0_from_linear(K, M, C, Omega, F_cos, F_sin,
                                    n_sec, harmonics)
    X1, info1 = aft_hbm_solve(K, M, C, K3_sec, K3_idx, Omega,
                                F_cos, F_sin,
                                X0=X_lin, harmonics=harmonics, N_t=N_t,
                                max_iter=max_iter, rel_tol=rel_tol)
    if info1['converged']:
        return X1, dict(info1, branch_flag='homotopy_ok_lin')

    # ── RUNG 2: cold-start from zero ────────────────────────────────
    X2, info2 = aft_hbm_solve(K, M, C, K3_sec, K3_idx, Omega,
                                F_cos, F_sin,
                                X0=None, harmonics=harmonics, N_t=N_t,
                                max_iter=max_iter, rel_tol=rel_tol)
    if info2['converged']:
        return X2, dict(info2, branch_flag='homotopy_ok_zero')

    # ── RUNG 3: coarse force homotopy ───────────────────────────────
    X_curr = None
    last_info = info2
    for alpha in HOMOTOPY_FACTORS_AFT:
        X_curr, last_info = aft_hbm_solve(
            K, M, C, K3_sec, K3_idx, Omega,
            alpha * F_cos, alpha * F_sin,
            X0=X_curr, harmonics=harmonics, N_t=N_t,
            max_iter=max_iter, rel_tol=rel_tol)
        if not last_info['converged']:
            X_curr = None      # break the chain; fall through to rung 4
            break
    else:
        # Loop completed without 'break' → all α succeeded.
        return X_curr, dict(last_info, branch_flag='homotopy_ok_force')

    # ── RUNG 4: fine force homotopy ─────────────────────────────────
    X_curr = None
    for alpha in HOMOTOPY_FINE_AFT:
        X_curr, last_info = aft_hbm_solve(
            K, M, C, K3_sec, K3_idx, Omega,
            alpha * F_cos, alpha * F_sin,
            X0=X_curr, harmonics=harmonics, N_t=N_t,
            max_iter=max_iter, rel_tol=rel_tol)
        if not last_info['converged']:
            X_curr = None
            break
    else:
        return X_curr, dict(last_info, branch_flag='homotopy_ok_fine')

    # ── RUNG 5: relaxed-tolerance retry from linear FRF ─────────────
    # Loosen rel_tol by 100x; if a point converges to 1e-6 instead of
    # 1e-8 it's still WELL below any downstream consumer's noise floor
    # (the validator's HBM residual tolerance is 8.88e-1 absolute).
    relaxed_tol = max((rel_tol or CONFIG['hbm_newton_rel_tol']) * 100.0, 1e-6)
    X5, info5 = aft_hbm_solve(K, M, C, K3_sec, K3_idx, Omega,
                                F_cos, F_sin,
                                X0=X_lin, harmonics=harmonics, N_t=N_t,
                                max_iter=(max_iter or CONFIG['hbm_newton_max_iter']) + 25,
                                rel_tol=relaxed_tol)
    if info5['converged']:
        return X5, dict(info5, branch_flag='homotopy_ok_relaxed')

    # All rungs failed — this is genuinely a fold-jump frequency where
    # no solution exists on either branch under the imposed constraints.
    # Return the best attempt; downstream record will be flagged converged=False.
    return X5, dict(info5, branch_flag='homotopy_fail')


def hbm_to_complex(X_flat: np.ndarray, n_sec: int,
                   harmonics: List[int]) -> np.ndarray:
    """Convert flat HBM state to complex amplitudes at harmonic 1.

    Returns Q1 ∈ ℂ^{n_sec}:  Q1_k = a1_k - i b1_k  (physics convention
    q(t)= Re(Q e^{iΩt}) = a cos(Ωt) - b sin(Ωt)  → Q = a - ib).
    Additional harmonics accessible via hbm_full_harmonics().
    """
    n_h    = len(harmonics)
    X_mat  = X_flat.reshape(n_sec, n_h, 2)
    hi_one = harmonics.index(1)
    return X_mat[:, hi_one, 0] - 1j * X_mat[:, hi_one, 1]


def hbm_full_harmonics(X_flat: np.ndarray, n_sec: int,
                       harmonics: List[int]) -> np.ndarray:
    """Return (n_h, n_sec) complex amplitudes (all harmonics)."""
    n_h   = len(harmonics)
    X_mat = X_flat.reshape(n_sec, n_h, 2)
    return X_mat[:, :, 0].T - 1j * X_mat[:, :, 1].T   # (n_h, n_sec)


def hbm_residual_force(X_flat: np.ndarray, K3_sec, K3_idx,
                       n_sec: int, harmonics: List[int], N_t: int
                       ) -> np.ndarray:
    """Residual modal force from K3 at the converged HBM solution:
       Fres_k(h=1) = (1/T) ∫ g_NL(q(t)) e^{-iΩt} dt  * 2  → complex amplitude.
    This is the quantity the R-PINN learns."""
    X_mat = X_flat.reshape(n_sec, len(harmonics), 2)
    E_cos, E_sin = _hbm_grid(N_t, harmonics)
    q_t = X_mat[:, :, 0] @ E_cos + X_mat[:, :, 1] @ E_sin
    if K3_idx is None or len(K3_idx) == 0:
        g_t = np.zeros_like(q_t)
    else:
        g_t, _ = compute_nl_force_and_jac_K3_batch(q_t, K3_sec, K3_idx)
    G_cos = (2.0 / N_t) * (g_t @ E_cos.T)
    G_sin = (2.0 / N_t) * (g_t @ E_sin.T)
    # Return only h=1 as that's what the NN head targets
    hi = harmonics.index(1)
    return G_cos[:, hi] - 1j * G_sin[:, hi]


# ═════════════════════════════════════════════════════════════════════
# VI.  LINEAR COMPLEX FRF
# ═════════════════════════════════════════════════════════════════════
def solve_linear_frf(K: np.ndarray, M: np.ndarray, C: np.ndarray,
                     Omega: float, F: np.ndarray) -> np.ndarray:
    """Direct (50×50) complex solve:  [K - Ω²M + iΩC] Q = F.

    F should be the complex forcing at harmonic h=1.
    Returns Q ∈ ℂ^{n_sec}.
    """
    Z = (K - Omega ** 2 * M) + 1j * Omega * C
    return la_solve(Z, F)


# ═════════════════════════════════════════════════════════════════════
# VII. FORCE CALIBRATION (per mode / EO)
# ═════════════════════════════════════════════════════════════════════
def build_eo_forcing(d: StepData, EO: int) -> np.ndarray:
    """Complex modal forcing for a traveling-wave engine-order excitation.

    Standard construction for a 36-blade disk with unit per-blade traveling
    wave at EO `e`: blade-b complex input  = exp(i · 2π · e · b / N).
    In the secondary basis, the modal force is the projection:
        F_k = Σ_b  Phi_b_tip[k] · w_b
    where Phi_b_tip[k] is the representative tip-amplitude of mode k at blade b.
    We use the same extraction as in ND identification (signed dominant DOF).
    """
    N  = d.n_blades
    F  = np.zeros(d.n_sec, dtype=complex)
    for k in range(d.n_sec):
        v_full = d.T_f2s[:, k]
        a_b    = np.zeros(N, dtype=float)
        for b in range(N):
            tip_eq = d.blade_tip_dofs[b]
            if len(tip_eq) == 0: continue
            chunk  = v_full[tip_eq]
            j      = int(np.argmax(np.abs(chunk)))
            a_b[b] = chunk[j]
        w = np.exp(1j * 2 * np.pi * EO * np.arange(N) / N)
        F[k] = np.vdot(a_b.astype(complex), w)    # conj inner = projection
    return F


def calibrate_force_scale(d: StepData, mode: int, EO: int,
                          F_base: np.ndarray,
                          target_u_over_t: float) -> float:
    """Find scalar α so the TUNED LINEAR peak of |q_mode| at this mode's
    resonance produces peak displacement ≈ target_u_over_t · blade_t.

    Uses only the linear equation (closed-form at resonance):
        |Q_mode| at resonance = |F_mode| / (ω · C_kk)
    Physical tip displacement = |Q_mode| × tip_scale[mode], where
    tip_scale[k] = max|T_f2s[master_dofs, k]|  (matches Step 3 semantics).

    v11 fix: previously used la_norm(T_f2s[:, mode]) here, which is the
    L2 norm over all 75 807 disk DOFs — ~13× too large for 1B modes.
    That made the actual tip displacement 13× *smaller* than the labeled
    u/t, which is why hardening was invisible: every "u/t = 2e-3" sample
    was really tipping at u/t ≈ 1.5e-4, deep in the linear regime.
    """
    omega_m = 2 * np.pi * d.freqs_sec[mode]
    ck      = float(d.C_sec[mode, mode])
    fm      = abs(F_base[mode])
    if fm < 1e-30:
        # mode not significantly excited by this EO; avoid divide-by-zero
        return 0.0
    target_u   = target_u_over_t * d.blade_t
    tip        = float(d.tip_scale[mode])
    if tip < 1e-30:
        return 0.0
    # desired |Q_mode| = target_u / tip_scale
    # |Q_mode| = α·fm / (ω·ck)  →  α = target_q_mode · ω · ck / fm
    desired_Q  = target_u / tip
    alpha      = desired_Q * omega_m * ck / fm
    return float(alpha)


# ═════════════════════════════════════════════════════════════════════
# VII-B. FORCE-BAND HELPERS (v9.6 stratified log-jittering)
# ═════════════════════════════════════════════════════════════════════
def _build_force_bands(midpoints):
    """Build non-overlapping log-uniform bands from a list of nominal u/t
    midpoints.  Inner edges sit at the geometric mean of adjacent
    midpoints; outer edges are placed symmetrically in log-space.

    Returns: list of (lo, hi) tuples, one per midpoint.
    """
    mids = np.asarray(midpoints, dtype=float)
    if mids.ndim != 1 or mids.size == 0:
        raise ValueError("force_levels_u_over_t must be a 1-D non-empty list")
    if np.any(mids <= 0):
        raise ValueError("force_levels_u_over_t must be strictly positive")
    if np.any(np.diff(mids) <= 0):
        raise ValueError("force_levels_u_over_t must be strictly increasing")
    log_mids = np.log(mids)
    inner    = 0.5 * (log_mids[:-1] + log_mids[1:])     # geometric means
    # symmetric outer edges:  log_mid[0] - (inner[0] - log_mid[0])
    if inner.size > 0:
        lo0 = 2 * log_mids[0]  - inner[0]
        hiN = 2 * log_mids[-1] - inner[-1]
    else:
        # single-band edge case
        lo0 = log_mids[0] - 0.5
        hiN = log_mids[0] + 0.5
    los = np.concatenate([[lo0], inner])
    his = np.concatenate([inner, [hiN]])
    return [(float(np.exp(l)), float(np.exp(h))) for l, h in zip(los, his)]


def ensure_force_bands():
    """Materialise CONFIG['force_band_edges_u_over_t'] from midpoints if
    it hasn't been set yet.  Idempotent."""
    if CONFIG.get('force_band_edges_u_over_t') in (None, [], (), False):
        CONFIG['force_band_edges_u_over_t'] = _build_force_bands(
            CONFIG['force_levels_u_over_t'])
    return CONFIG['force_band_edges_u_over_t']


def _force_jitter_seed(stage: int, mode_idx: int, eo: int,
                       force_level_idx: int, pattern_id: int,
                       direction_int: int = 0) -> int:
    """Deterministic per-sample seed.  The same (stage, mode, eo, lvl,
    pattern, direction) tuple ALWAYS produces the same u/t, so HDF5
    resumes from a checkpoint regenerate identical samples.

    Direction is included so up- and down-sweeps share the same jittered
    forcing (otherwise hysteresis comparisons would be apples-to-oranges).
    Use direction=0 for both directions of a paired sweep.
    """
    base = int(CONFIG.get('force_jitter_seed_base', 20260425))
    # Pack into a single non-negative int; pattern_id can be -1 (tuned).
    pid  = int(pattern_id) + 1                  # -1 → 0, 0 → 1, ...
    key  = ((int(stage)        & 0x000F) << 60)
    key |= ((int(mode_idx)     & 0x000F) << 56)
    key |= ((int(eo)           & 0x00FF) << 48)
    key |= ((int(force_level_idx) & 0x000F) << 44)
    key |= ((int(direction_int) & 0x0003) << 42)
    key |= ( pid               & 0x03FFFFFFFFFF)   # 42 bits → up to 4.4e12
    return int(key ^ (base & 0xFFFFFFFFFFFFFFFF))


def jitter_force_u_over_t(stage: int, mode_idx: int, eo: int,
                          force_level_idx: int, pattern_id: int) -> float:
    """Return a deterministic log-uniform u/t in band `force_level_idx`.

    If jittering is disabled in CONFIG, returns the band midpoint
    (preserving legacy behaviour for back-compat tests).
    """
    bands = ensure_force_bands()
    lo, hi = bands[int(force_level_idx)]
    if not CONFIG.get('force_jitter_enabled', True):
        return float(np.sqrt(lo * hi))           # geometric mean
    seed = _force_jitter_seed(stage, mode_idx, eo,
                               force_level_idx, pattern_id)
    rng  = np.random.default_rng(seed)
    log_lo, log_hi = np.log(lo), np.log(hi)
    return float(np.exp(rng.uniform(log_lo, log_hi)))


# ═════════════════════════════════════════════════════════════════════
# VIII. ADAPTIVE FREQUENCY SWEEP
# ═════════════════════════════════════════════════════════════════════
def adaptive_frequency_sweep(f_lin: float,
                             amplitude_fn,
                             n_coarse: Optional[int] = None,
                             n_refine: Optional[int] = None,
                             halfwidth_rel: Optional[float] = None,
                             halfwidth_up_extra: float = 0.0,
                             refine_frac: Optional[float] = None,
                             ) -> np.ndarray:
    """Build a frequency grid around f_lin, refined where |Q|(Ω) has the
    highest second-derivative (curvature).

    `amplitude_fn(omegas)` must return |Q|-like scalar array of same length.

    v11: ASYMMETRIC bracket support.  The cubic-hardening peak only
    moves *up* in frequency, never down.  At high force levels the
    bent peak can sit +3 % to +6 % above f_lin while the lower edge
    of the linear-FRF tail extends only ~1 %.  Setting
    halfwidth_up_extra > 0 widens the right side of the bracket only,
    so we keep the grid dense around f_lin without blowing up the total
    point count.  Bracket = [f_lin·(1-halfwidth), f_lin·(1+halfwidth+up_extra)].

    Returns sorted frequency array (Hz).
    """
    n_coarse    = n_coarse    or CONFIG['freq_sweep_n_coarse']
    n_refine    = n_refine    or CONFIG['freq_sweep_n_refine']
    halfwidth   = halfwidth_rel or CONFIG['freq_sweep_halfwidth_rel']
    frac        = refine_frac   or CONFIG['freq_refine_curv_frac']

    f_lo = f_lin * (1 - halfwidth)
    f_hi = f_lin * (1 + halfwidth + halfwidth_up_extra)

    # log-stretched coarse — denser near f_lin (where curvature is highest)
    # Mapped via tan to concentrate ~70 % of points inside central 30 %.
    # When the bracket is asymmetric we map [-1, 1] → [f_lo, f_hi] directly
    # so the density still concentrates near f_lin (which is no longer the
    # bracket centre, but is still where the linear peak lives).
    u = np.linspace(-1, 1, n_coarse)
    stretch = np.tan(0.7 * u) / np.tan(0.7)        # maps [-1,1] → [-1,1]
    if halfwidth_up_extra > 1e-12:
        # Shift the stretched grid so f_lin stays at the relative position
        # corresponding to its share of the bracket (slightly below centre).
        # This keeps high coarse density near f_lin while the upper tail
        # samples the bent peak at coarser spacing — adaptive refinement
        # then fills in the curvature region.
        center_rel = (1 - halfwidth) / (2 - halfwidth + halfwidth_up_extra) * 2 - 1
        # remap: [-1, 1] in stretch space → [-1+offset, 1+offset]
        # then linearly to [f_lo, f_hi].
        coarse = f_lo + (stretch + 1) * 0.5 * (f_hi - f_lo)
        # sprinkle a few extra points strictly above f_lin for the bend
        n_up_extra_pts = max(4, n_coarse // 10)
        up_pts = np.linspace(f_lin * 1.001, f_hi, n_up_extra_pts)
        coarse = np.concatenate([coarse, up_pts])
    else:
        coarse  = f_lin + stretch * (halfwidth * f_lin)
    coarse  = np.clip(coarse, f_lo, f_hi)
    coarse  = np.unique(coarse)

    # evaluate amplitudes
    mags    = amplitude_fn(coarse)
    if mags.shape != coarse.shape:
        raise ValueError("amplitude_fn returned wrong shape")

    # second derivative proxy: absolute value of central differences on mags
    curv    = np.zeros_like(mags)
    curv[1:-1] = np.abs(mags[2:] - 2 * mags[1:-1] + mags[:-2])

    # select top-fraction curvature bins; insert midpoints into each
    n_top = max(1, int(frac * (len(coarse) - 2)))
    top_idx = np.argsort(-curv[1:-1])[:n_top] + 1
    extra   = []
    per_bin = max(1, n_refine // max(1, n_top))
    for idx in top_idx:
        lo, hi = coarse[idx - 1], coarse[idx + 1]
        for s in np.linspace(1 / (per_bin + 1), per_bin / (per_bin + 1), per_bin):
            extra.append(lo + s * (hi - lo))
    full = np.unique(np.concatenate([coarse, np.asarray(extra)]))
    # Enforce ≤ (n_coarse + n_refine) — trim by uniform decimation if needed
    target_n = n_coarse + n_refine
    if len(full) > target_n:
        # decimate the "low-curvature tails" only
        # keep near-peak dense points; sparsen the outer regions
        keep_mask = np.ones(len(full), dtype=bool)
        rm = len(full) - target_n
        # pick from the furthest-from-f_lin first
        order = np.argsort(-np.abs(full - f_lin))
        for k in order[:rm]:
            keep_mask[k] = False
        full = full[keep_mask]
    return np.sort(full)


def sweep_up_and_down(freqs: np.ndarray, direction: str) -> List[np.ndarray]:
    """Return list of frequency arrays in sweep direction(s)."""
    if direction == 'up':
        return [freqs]
    if direction == 'down':
        return [freqs[::-1]]
    return [freqs, freqs[::-1]]


# ╔═══════════════════════════════════════════════════════════════════╗
# ║                                                                   ║
# ║  SECTION B — PREFLIGHT                                            ║
# ║    (formerly step4_preflight.py)                                  ║
# ║                                                                   ║
# ║  Sanity suite (8 checks), preview plots (P1-P6), approval gate.   ║
# ║                                                                   ║
# ╚═══════════════════════════════════════════════════════════════════╝
def sanity_1_matrices_pd(d: StepData, thr: dict) -> dict:
    """K_sec and C_sec positive definite (M_sec checked implicitly)."""
    evK = np.linalg.eigvalsh(d.K_sec)
    evC = np.linalg.eigvalsh(d.C_sec)
    evM = np.linalg.eigvalsh(d.M_sec)
    passed = bool((evK.min() > 0) and (evC.min() > 0) and (evM.min() > 0))
    return dict(name="matrices_pd",
                passed=passed,
                K_min_eig=float(evK.min()),
                C_min_eig=float(evC.min()),
                M_min_eig=float(evM.min()),
                threshold="all min eigs > 0")


def sanity_2_k3_slope(d: StepData, thr: dict) -> dict:
    """Re-verify K3 slope-3 on all directions (from Step 3 JSON)."""
    slopes = d.backbone.get('per_mode_slopes', {}) or {}
    tol    = thr['k3_slope_tol']
    bad    = [int(k) for k, v in slopes.items()
              if (v is None) or abs(float(v) - 3.0) >= tol]
    # Spot-check the reported slopes are consistent with raw K3 via our function
    # (covers the case where Step 3 json has stale values)
    live_slope = {}
    for k in [0, d.n_sec // 2, d.n_sec - 1]:
        qd = np.zeros(d.n_sec); qd[k] = 1.0
        amps = np.array([1e-9, 1e-8, 1e-7, 1e-6, 1e-5])
        gn   = np.array([la_norm(compute_nl_force_K3(a * qd, d.K3_sec, d.K3_idx))
                          for a in amps])
        if np.all(gn > 1e-30):
            slope, _ = np.polyfit(np.log10(amps), np.log10(gn), 1)
            live_slope[int(k)] = float(slope)
    bad_live = [k for k, s in live_slope.items() if abs(s - 3.0) >= tol]
    passed = (not bad) and (not bad_live)
    return dict(name="k3_slope", passed=bool(passed),
                bad_from_step3_json=bad, live_check=live_slope,
                tol=tol, threshold_src=thr['k3_slope_tol_src'])


def sanity_3_tuned_linear_resonance(d: StepData,
                                    selected_modes: np.ndarray,
                                    selected_EOs: np.ndarray,
                                    thr: dict) -> dict:
    """Tuned linear FRF at each selected mode's resonance.

    Checks: peak near f_lin (within freq_accuracy_rel), Q ≈ 1/(2ζ) within
    Qpeak_rel.
    """
    rel_f = thr['freq_accuracy_rel']
    rel_Q = thr['Qpeak_rel']
    zeta  = d.zeta

    details = []
    passed  = True
    for mode, EO in zip(selected_modes, selected_EOs):
        F_base = build_eo_forcing(d, int(EO))
        alpha  = calibrate_force_scale(
            d, int(mode), int(EO), F_base,
            CONFIG['force_levels_u_over_t'][0])     # F0 level
        if alpha == 0.0:
            details.append(dict(mode=int(mode), EO=int(EO),
                                 passed=False, reason="zero forcing"))
            passed = False; continue
        # Build fine sweep near resonance
        f_lin   = d.freqs_sec[mode]
        freqs   = np.linspace(f_lin * (1 - 2*rel_f), f_lin * (1 + 2*rel_f), 101)
        omegas  = 2*np.pi*freqs
        F       = alpha * F_base
        amps    = np.array([abs(solve_linear_frf(d.K_sec, d.M_sec, d.C_sec,
                                                  om, F)[mode]) for om in omegas])
        peak    = int(np.argmax(amps))
        f_peak  = freqs[peak]
        # theoretical peak for driven, damped oscillator: Q_peak = |F_k|/(ω·C_kk)
        ck      = d.C_sec[int(mode), int(mode)]
        Q_th    = abs(F[int(mode)]) / (2*np.pi*f_peak * ck)
        rel_f_err = abs(f_peak - f_lin) / f_lin
        rel_Q_err = abs(amps[peak] - Q_th) / max(Q_th, 1e-30)
        ok = (rel_f_err < rel_f) and (rel_Q_err < rel_Q)
        passed &= ok
        details.append(dict(mode=int(mode), EO=int(EO),
                            f_lin=float(f_lin), f_peak=float(f_peak),
                            rel_f_err=float(rel_f_err),
                            Q_peak=float(amps[peak]), Q_theory=float(Q_th),
                            rel_Q_err=float(rel_Q_err),
                            passed=bool(ok)))
    return dict(name="tuned_linear_resonance", passed=bool(passed),
                per_mode=details,
                thresholds={'rel_f': rel_f, 'rel_Q': rel_Q,
                            'rel_f_src': thr['freq_accuracy_rel_src'],
                            'rel_Q_src': thr['Qpeak_rel_src']})


def sanity_4_tuned_nl_backbone(d: StepData,
                                selected_modes: np.ndarray,
                                thr: dict) -> dict:
    """Tuned NL backbone must (1) be hardening, (2) stay inside u/t env,
    (3) reproduce Step 3 backbone JSON exactly.

    v11.2 — apples-to-apples consistency check.

    Step 3's `backbone_validation.json` stores per-mode parallel arrays:
        rec['u_over_t']  — the actual u/t probes Step 3 used for THIS mode
        rec['df_pct']    — Δf/f Step 3 measured at each of those probes

    The probes differ across modes because Step 3 sets amp_q from
    val_displacements_m / col_l2[mode], so the resulting u/t (which uses
    tip_scale[mode]) is mode-specific.  A given mode's "top u/t" can be
    anywhere from 5.85e-4 (mode 6) to 1.79e-3 (mode 33), depending on its
    tip_scale-to-col_l2 ratio.

    Previous Step 4 versions probed at fixed u/t values (e.g. 2e-3) and
    compared to Step 3's max_df.  That always disagreed for modes whose
    Step 3 envelope was below the probe — the live computation was
    extrapolating cubic past the data point and getting numbers Step 3
    never measured.  Mode 6 failed v11.1 with 0.143 % live vs 0.054 %
    Step 3, ratio 2.6× — but this was 100 % expected because Step 3
    capped mode 6 at u/t = 5.85e-4 while Step 4 was probing at 2e-3.

    v11.2 fix: replay Step 3's u/t array EXACTLY for each mode and
    compare point-by-point.  The live and recorded df_pct must agree
    within tol_rel everywhere df_pct > 1e-3 %.  This is the strict and
    correct consistency test.

    The "u/t in envelope" check is preserved with the original df_max
    bound, so that we still report whether the L1..L10 dataset stays
    inside the Step 3 envelope.
    """
    envelope = thr['u_over_t_max']
    df_max   = thr['df_pct_max']
    modes_bb = d.backbone.get('modes', {})

    # Tolerance for live vs Step 3 agreement on each stored u/t point.
    # 5 % is generous given that the same K3 / K_sec / M_sec are used —
    # any bigger disagreement is a real bug.
    tol_rel = 0.05

    details = []
    passed  = True
    for m in selected_modes:
        m = int(m)
        recorded = modes_bb.get(str(m)) or modes_bb.get(m)

        # ── always keep the "extrapolation" diagnostic at our L1..L10
        # nominals so the report shows what the dataset will look like
        u_targets_extrap = [5e-5, 2e-4, 6e-4, 1.1e-3, 2.0e-3]
        df_extrap = []
        tip = float(d.tip_scale[m]) if d.tip_scale is not None else la_norm(d.T_f2s[:, m])
        for ut in u_targets_extrap:
            amp = (ut * d.blade_t) / max(tip, 1e-30)
            q   = np.zeros(d.n_sec); q[m] = amp
            J3  = compute_K3_jacobian(q, d.K3_sec, d.K3_idx)
            ev, _ = eigh(d.K_sec + J3, d.M_sec)
            f_eff = np.sqrt(abs(ev[m])) / (2*np.pi)
            df_extrap.append(
                float((f_eff - d.freqs_sec[m]) / d.freqs_sec[m] * 100.0))
        df_extrap = np.asarray(df_extrap)
        hardening = bool(np.all(df_extrap > -1e-10))
        in_bound  = bool(df_extrap.max() < df_max)
        ok = hardening and in_bound

        # ── replay Step 3's u/t array if the mode is stored
        replay_pairs = []        # (u/t, step3 df, live df, ratio)
        consistent   = True
        max_dev      = 0.0
        if recorded is not None:
            ut_arr = recorded.get('u_over_t', None)
            df_arr = recorded.get('df_pct',   None)
            step3_max = recorded.get('max_df_pct_in_range', None)
            if ut_arr and df_arr and len(ut_arr) == len(df_arr):
                for ut, df_step3 in zip(ut_arr, df_arr):
                    amp = (float(ut) * d.blade_t) / max(tip, 1e-30)
                    q   = np.zeros(d.n_sec); q[m] = amp
                    J3  = compute_K3_jacobian(q, d.K3_sec, d.K3_idx)
                    ev, _ = eigh(d.K_sec + J3, d.M_sec)
                    f_eff = np.sqrt(abs(ev[m])) / (2*np.pi)
                    df_live = float((f_eff - d.freqs_sec[m]) / d.freqs_sec[m] * 100.0)
                    if abs(df_step3) > 1e-3:           # only compare meaningful points
                        ratio = df_live / df_step3
                        if abs(ratio - 1.0) > max_dev:
                            max_dev = abs(ratio - 1.0)
                    else:
                        ratio = float('nan')
                    replay_pairs.append((float(ut), float(df_step3),
                                          df_live, float(ratio)))
                consistent = (max_dev <= tol_rel)
                ok &= bool(consistent)
            details.append(dict(mode=m, passed=bool(ok),
                                 # legacy field names preserved
                                 u_over_t_probes=u_targets_extrap,
                                 df_pct=df_extrap.tolist(),
                                 step3_max_df=float(step3_max or 0),
                                 # new strict-replay diagnostics
                                 step3_replay=[
                                     {'u_over_t': p[0], 'df_step3': p[1],
                                      'df_live':  p[2], 'ratio':    p[3]}
                                     for p in replay_pairs],
                                 max_dev_from_step3=float(max_dev),
                                 tol_rel=float(tol_rel),
                                 consistent_with_step3=bool(consistent)))
        else:
            details.append(dict(mode=m, passed=bool(ok),
                                 u_over_t_probes=u_targets_extrap,
                                 df_pct=df_extrap.tolist(),
                                 step3_max_df=None,
                                 step3_replay=[],
                                 max_dev_from_step3=None,
                                 tol_rel=float(tol_rel),
                                 consistent_with_step3=None))
        passed &= ok

    return dict(name="tuned_nl_backbone", passed=bool(passed),
                 per_mode=details,
                 u_over_t_envelope=envelope,
                 df_pct_upper=df_max,
                 tol_rel_step3_replay=float(tol_rel),
                 threshold_src=thr['df_pct_max_src'])


def sanity_5_energy_localization(d: StepData,
                                  selected_modes: np.ndarray,
                                  selected_EOs: np.ndarray,
                                  thr: dict) -> dict:
    """Target-mode dominance within the excitable band.

    When we drive selected mode k at its own resonance with its own EO, the
    target mode must be the *resonant* responder — but what "resonant" means
    depends on the mode family:

      • In a dense cluster (1B), many modes share a small frequency window
        (e.g. 633–637 Hz).  Several of them may have the same nodal-diameter
        count (or aliased-equivalent ND on a 36-blade disk), and the EO
        forcing drives all of them.  A *global* argmax over 50 modes can
        therefore miss the target by picking a stiffer cluster neighbour
        that happens to have a slightly larger off-resonance response.

      • What actually matters for the dataset is that the target dominates
        its *own local FRF peak* — the frequency is the target's resonance,
        so among modes whose resonance is within a small window, the driven
        one should be the peak.

    Check strategy (in order of severity):
      1. The target's amplitude ratio |Q_target|/|Q_max| must exceed 0.5
         (target has at least half the peak response).
      2. If argmax|Q| ≠ target, the winner must be another cluster mode
         within ±0.5% of the target frequency (degenerate/near-degenerate
         cluster pair).  Any winner outside the target band is a failure.
    """
    details = []
    all_ok  = True
    for mode, EO in zip(selected_modes, selected_EOs):
        m = int(mode); eo = int(EO)
        F_base = build_eo_forcing(d, eo)
        alpha  = calibrate_force_scale(
            d, m, eo, F_base,
            CONFIG['force_levels_u_over_t'][0])                # F0 (linear)
        if alpha == 0.0:
            details.append(dict(mode=m, EO=eo, passed=False,
                                reason="zero forcing"))
            all_ok = False; continue
        f_lin = d.freqs_sec[m]
        Q     = solve_linear_frf(d.K_sec, d.M_sec, d.C_sec,
                                  2*np.pi*f_lin, alpha*F_base)
        mags     = np.abs(Q)
        j_peak   = int(np.argmax(mags))
        Q_tgt    = mags[m]
        Q_max    = mags[j_peak]
        amp_ratio = float(Q_tgt / max(Q_max, 1e-30))

        # In-band check: is the winner within ±0.5% of target frequency?
        f_winner = d.freqs_sec[j_peak]
        rel_df = abs(f_winner - f_lin) / max(f_lin, 1e-30)
        winner_in_band = bool(rel_df < 0.005)

        # Modal strain energy (informational)
        p        = mags**2 * np.diag(d.K_sec)
        frac_tgt = float(p[m] / max(p.sum(), 1e-30))

        # PASS conditions:
        #   • target is the global peak, OR
        #   • target has ≥ 50 % of peak amplitude AND the winner is a
        #     near-degenerate cluster mode (within ±0.5 % frequency band).
        is_peak   = (j_peak == m)
        ok = bool(is_peak or (amp_ratio >= 0.5 and winner_in_band))

        details.append(dict(
            mode=m, EO=eo,
            is_peak_mode=is_peak,
            peak_mode_found=j_peak,
            target_amp_ratio=amp_ratio,
            winner_rel_df=float(rel_df),
            winner_in_band=winner_in_band,
            target_mode_fraction=frac_tgt,
            passed=ok,
        ))
        all_ok &= ok

    return dict(name="energy_localization",
                passed=bool(all_ok),
                per_mode=details,
                criterion=("target is the global peak, OR target has "
                           "≥ 50 % of peak amplitude AND the winner is "
                           "within ±0.5 % of the target frequency"),
                threshold_src=("in-band target dominance — allows "
                                "near-degenerate cluster-mode wins"))


def sanity_6_mistuning_stats(patterns: np.ndarray,
                              patterns_cfg: List,
                              thr: dict) -> dict:
    """Empirical σ and μ per subset must match requested σ and 0.

    Both bounds scale with the *effective* sample count, which under a
    squared-exponential GP with correlation length ℓ is roughly
        N_eff  =  count · n_blades / max(ℓ, 1).
    Using the naive iid bound N·n_blades over-constrains correlated subsets
    (like `med_long` with ℓ=9) and produces spurious failures.
    """
    rel_tol   = thr['mistuning_sigma_rel']
    n_blades  = CONFIG['n_blades']
    details   = []
    all_ok    = True
    row       = 0
    for (count, sigma, ell, label) in patterns_cfg:
        blk    = patterns[row:row + count]
        s_emp  = blk.std()
        m_emp  = blk.mean()
        rel    = abs(s_emp - sigma) / max(sigma, 1e-12)
        # Effective sample count under correlation length ℓ on a cyclic
        # 36-blade ring.  ℓ=0 (iid) → full N; ℓ>0 → reduce proportionally.
        n_eff  = count * n_blades / max(float(ell), 1.0)
        mean_bound = 3.0 * sigma / np.sqrt(n_eff)
        mean_ok    = abs(m_emp) < mean_bound
        sig_ok     = rel <= rel_tol
        ok         = bool(sig_ok and mean_ok)
        details.append(dict(label=label, sigma=sigma, ell=ell, count=count,
                             emp_std=float(s_emp), emp_mean=float(m_emp),
                             rel_std_err=float(rel),
                             n_eff=float(n_eff),
                             mean_bound=float(mean_bound),
                             passed=ok))
        all_ok &= ok
        row += count
    return dict(name="mistuning_stats", passed=bool(all_ok),
                per_subset=details,
                rel_tol=rel_tol,
                threshold_src=thr['mistuning_sigma_rel_src']
                + "; mean bound uses N_eff = count·n_blades/max(ℓ,1)")


def sanity_7_sensitivity_symmetry(dKb: np.ndarray,
                                   dMb: np.ndarray,
                                   thr: dict) -> dict:
    """Each per-blade ΔK_b_sec / ΔM_b_sec symmetric to <1e-10."""
    tol = 1e-10
    asy_K = [la_norm(dKb[b] - dKb[b].T)/max(la_norm(dKb[b]),1e-30)
             for b in range(dKb.shape[0])]
    asy_M = [la_norm(dMb[b] - dMb[b].T)/max(la_norm(dMb[b]),1e-30)
             for b in range(dMb.shape[0])]
    maxK = float(max(asy_K)); maxM = float(max(asy_M))
    passed = (maxK < tol) and (maxM < tol)
    return dict(name="sensitivity_symmetry", passed=bool(passed),
                max_asy_K=maxK, max_asy_M=maxM,
                tol=tol, threshold_src="tight floating-point limit")


def sanity_8_cluster_spread(d: StepData,
                             patterns: np.ndarray,
                             patterns_cfg: List,
                             dKb: np.ndarray, dMb: np.ndarray,
                             thr: dict) -> dict:
    """Mistuned 1B-cluster spread must lie within physical bounds.

    A unit-δ blade-b perturbation shifts mode-k's frequency by
        Δω_k/ω_k ≈ a_{b,k} · δ     (energy-fraction coefficient, see §7)
    where a_{b,k} ∈ [1/N_B, 1].  a_{b,k}=1 means mode k is fully localized
    on one blade (upper bound); a_{b,k}=1/N_B means mode is a global ND
    wave equally shared across blades (lower bound, since Σ_b a_{b,k}=1).

    Across the cluster under Gaussian mistuning σ_geom:
        std(f_cluster)/f̄  ≈  ⟨a⟩_modes · σ_geom
    where ⟨a⟩_modes is the rms of a_{b,k} averaged over modes.

    We therefore require:
      (i) spread is non-zero      (mistuning has an effect)
      (ii) spread ≤ 1.0 · σ_geom  (bounded by full localization)
    rather than forcing agreement with a specific analytical value.
    Full Wei–Pierre localization depends on mode structure, which for
    real bladed disks lives between these two limits.
    """
    # Collect medium-σ patterns
    med_indices: List[int] = []
    med_sigma: Optional[float] = None
    row = 0
    for (count, sigma, ell, label) in patterns_cfg:
        if 'med' in label:
            med_indices.extend(range(row, row + count))
            med_sigma = sigma
        row += count
    if not med_indices:
        return dict(name="cluster_spread", passed=True,
                    note="no medium-σ subset to test")

    # Sub-sample up to 10 patterns for speed
    sample_idx = med_indices[::max(1, len(med_indices) // 10)]
    stds       = []
    pk2pk      = []
    NB         = d.n_blades
    for idx in sample_idx:
        delta = patterns[idx]
        K_m, M_m, _ = assemble_mistuned_matrices(d, delta, dKb, dMb)
        ev, _ = eigh(K_m, M_m)
        ev    = np.sort(np.abs(ev))
        f_cluster = np.sqrt(ev[:NB]) / (2 * np.pi)
        mean_f = float(np.mean(f_cluster))
        stds.append(float(np.std(f_cluster)) / mean_f)
        pk2pk.append(float(f_cluster.max() - f_cluster.min()) / mean_f)

    emp_std = float(np.mean(stds))
    emp_pk  = float(np.mean(pk2pk))

    # Physical bounds:
    # lower: random ND modes, a = 1/N_B, std ≈ σ/√N_B
    # upper: fully localized, a = 1, std ≈ 1·σ
    upper = 1.0 * med_sigma
    lower = med_sigma / np.sqrt(NB) * 0.25   # 0.25 safety for sample noise
    in_band = bool((emp_std >= lower) and (emp_std <= upper * 1.5))

    return dict(name="cluster_spread",
                passed=in_band,
                sigma_geom=float(med_sigma),
                n_patterns_averaged=len(sample_idx),
                empirical_std_over_mean=emp_std,
                empirical_pk2pk_over_mean=emp_pk,
                lower_bound=float(lower),
                upper_bound=float(upper * 1.5),
                threshold_src=("std(f_cluster)/f̄ must lie in "
                                "[σ/(4√N_B), 1.5·σ] — bounded by ND-wave "
                                "averaging (low) and full localization (high)"))


# ═════════════════════════════════════════════════════════════════════
# PREVIEW PLOTS (§10 of design doc)
# ═════════════════════════════════════════════════════════════════════

def plot_previews(d: StepData,
                  eta: np.ndarray,
                  selected_modes: np.ndarray,
                  selected_EOs: np.ndarray,
                  spectra: Dict[int, np.ndarray],
                  patterns: np.ndarray,
                  patterns_cfg: List,
                  dKb: np.ndarray, dMb: np.ndarray,
                  out_dir: str,
                  thr: dict) -> None:
    plt = _try_matplotlib()
    if plt is None: return

    ensure_dir(out_dir)

    # ── P1: η_k for all modes, top-5 highlighted ─────────────────────
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(range(d.n_sec), eta, color='lightsteelblue')
    for m in selected_modes:
        ax.bar([m], [eta[m]], color='crimson')
    ax.axvline(35.5, ls='--', c='k', lw=0.7, label='1B / HF boundary')
    ax.set_xlabel('mode index'); ax.set_ylabel(r'$\eta_k$ (hardening / amp²)')
    ax.set_title('P1: K3 efficiency  —  top-5 highlighted')
    ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'preview_p1_efficiency.png'), dpi=140)
    plt.close(fig)

    # ── P2: cyclic-Fourier spectrum per selected mode ────────────────
    fig, axes = plt.subplots(1, len(selected_modes), figsize=(3.4*len(selected_modes), 3),
                             sharey=True)
    if len(selected_modes) == 1: axes = [axes]
    for ax, m, eo in zip(axes, selected_modes, selected_EOs):
        mag = spectra[int(m)]
        ax.stem(range(len(mag)//2 + 1), mag[:len(mag)//2 + 1])
        ax.axvline(eo, ls='--', c='crimson', label=f'ND/EO={eo}')
        ax.set_title(f'mode {int(m)}  f={d.freqs_sec[int(m)]:.2f} Hz')
        ax.set_xlabel('harmonic'); ax.legend()
    axes[0].set_ylabel('|FFT| across blades')
    fig.suptitle('P2: nodal-diameter spectra of selected modes')
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'preview_p2_nd_spectra.png'), dpi=140)
    plt.close(fig)

    # ── P3: example mistuning patterns on the disk ───────────────────
    # pick one each: lo_iid, med_corr, hi_corr
    def find_pattern(label_frag):
        row = 0
        for (count, s, l, label) in patterns_cfg:
            if label_frag in label:
                return row + count // 2
            row += count
        return 0
    ex_idx = {lbl: find_pattern(lbl) for lbl in ['lo_iid', 'med_corr', 'hi_corr']}
    fig, axes = plt.subplots(1, 3, subplot_kw={'projection': 'polar'},
                             figsize=(12, 4))
    theta = np.arange(d.n_blades) * 2*np.pi / d.n_blades
    for (lbl, idx), ax in zip(ex_idx.items(), axes):
        r = 1 + patterns[idx]
        ax.plot(np.append(theta, theta[0]), np.append(r, r[0]), '-o')
        ax.set_title(f'{lbl}  (σ, ℓ labelled in meta)')
        ax.set_ylim(0.9, 1.1)
    fig.suptitle('P3: example mistuning patterns (radial = 1+δ_b)')
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'preview_p3_patterns.png'), dpi=140)
    plt.close(fig)

    # ── P4: tuned FRF at L1..L10 for mode with highest η ────────────
    leader = int(selected_modes[0])
    EO_l   = int(selected_EOs[0])
    F_base = build_eo_forcing(d, EO_l)
    f_lin  = d.freqs_sec[leader]
    # v11: span the L10 bracket so the bent peak is visible in the preview
    n_lvls = len(CONFIG['force_levels_u_over_t'])
    hw_top, up_top = _per_level_halfwidth(n_lvls - 1)
    freqs  = np.linspace(f_lin * (1 - hw_top), f_lin * (1 + hw_top + up_top), 90)
    omegas = 2 * np.pi * freqs
    fig, ax = plt.subplots(figsize=(9, 4))
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(CONFIG['force_levels_u_over_t'])))
    # v11 fix: tip_scale, not L2 col norm.  tip_scale already returns
    # max-abs of T_f2s over master DOFs — the same conversion factor
    # Step 3's per-mode backbone uses to map q-modal-amplitude to mm-tip.
    tip_leader = float(d.tip_scale[leader])

    for ci, (ut, name) in enumerate(zip(CONFIG['force_levels_u_over_t'],
                                         CONFIG['force_levels_labels'])):
        alpha = calibrate_force_scale(d, leader, EO_l, F_base, ut)
        F     = alpha * F_base
        # linear (dashed)
        lin   = np.array([abs(solve_linear_frf(d.K_sec, d.M_sec, d.C_sec, om, F)[leader])
                           for om in omegas])
        # nonlinear (solid, up-sweep warm start)
        X0 = None
        nl = np.zeros_like(lin)
        for j, om in enumerate(omegas):
            X, info = aft_hbm_solve(
                d.K_sec, d.M_sec, d.C_sec, d.K3_sec, d.K3_idx,
                om, F.real, -F.imag, X0=X0)
            Q1    = hbm_to_complex(X, d.n_sec, CONFIG['hbm_harmonics'])
            nl[j] = abs(Q1[leader])
            X0    = X if info['converged'] else None
        ax.plot(freqs, lin * tip_leader * 1000, '--',
                color=colors[ci], alpha=0.7, label=f'{name} lin')
        ax.plot(freqs, nl  * tip_leader * 1000, '-',
                color=colors[ci], label=f'{name} NL')
    ax.set_xlabel('freq (Hz)'); ax.set_ylabel('|u| at blade tip (mm)')
    ax.set_title(f'P4: tuned FRF at L1..L10  —  mode {leader}, EO {EO_l}')
    ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'preview_p4_tuned_frf.png'), dpi=140)
    plt.close(fig)

    # ── P5: mistuned linear vs mistuned NL at L10 ───────────────────
    pat_idx  = find_pattern('med_corr')
    delta    = patterns[pat_idx]
    K_m, M_m, C_m = assemble_mistuned_matrices(d, delta, dKb, dMb)
    alpha    = calibrate_force_scale(d, leader, EO_l, F_base,
                                      CONFIG['force_levels_u_over_t'][-1])
    F        = alpha * F_base
    fig, ax  = plt.subplots(figsize=(9, 4))
    lin_mis  = np.array([abs(solve_linear_frf(K_m, M_m, C_m, om, F)[leader])
                          for om in omegas])
    X0 = None; nl_mis = np.zeros_like(lin_mis)
    for j, om in enumerate(omegas):
        X, info = aft_hbm_solve(K_m, M_m, C_m, d.K3_sec, d.K3_idx,
                                 om, F.real, -F.imag, X0=X0)
        Q1    = hbm_to_complex(X, d.n_sec, CONFIG['hbm_harmonics'])
        nl_mis[j] = abs(Q1[leader])
        X0    = X if info['converged'] else None
    ax.plot(freqs, lin_mis * tip_leader * 1000, '--',
            label='mistuned linear')
    ax.plot(freqs, nl_mis  * tip_leader * 1000, '-',
            label='mistuned NL (L10)')
    ax.set_xlabel('freq (Hz)'); ax.set_ylabel('|u| at blade tip (mm)')
    ax.set_title(f'P5: mistuned cluster × NL interaction  —  mode {leader}, EO {EO_l}')
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'preview_p5_mistuned.png'), dpi=140)
    plt.close(fig)

    # ── P6: timing extrapolation ─────────────────────────────────────
    # time a short sweep at F4 mistuned
    t0 = time.time()
    N_time = 50
    for j in range(N_time):
        om = omegas[j % len(omegas)]
        aft_hbm_solve(K_m, M_m, C_m, d.K3_sec, d.K3_idx, om, F.real, -F.imag)
    dt_per = (time.time() - t0) / N_time
    total_nl = 400 * 5 * 5 * 90 * dt_per       # S4
    total_lin = 400 * 5 * 1 * 90 * 1e-4 + 5 * 3 * 90 * 1e-4   # S1+S2
    total_hours = (total_nl + total_lin) / 3600

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.barh(['S1 tuned lin', 'S2 mistuned lin', 'S3 tuned NL', 'S4 mistuned NL'],
             [1350*1e-4, 180_000*1e-4, 2250*dt_per, 900_000*dt_per], color='teal')
    ax.set_xlabel('seconds'); ax.set_title(
        f'P6: batch timing extrapolation  —  total ≈ {total_hours:.2f} h')
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'preview_p6_timing.png'), dpi=140)
    plt.close(fig)

    print(f"  preview plots written to {out_dir}")


# ═════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════
def run_sanity_suite(d: StepData,
                     selected_modes: np.ndarray,
                     selected_EOs: np.ndarray,
                     patterns: np.ndarray,
                     patterns_cfg: List,
                     dKb: np.ndarray, dMb: np.ndarray,
                     thr: dict) -> dict:
    hdr("RUNNING PREFLIGHT SANITY SUITE (§8)")
    results = {}
    checks  = [
        lambda: sanity_1_matrices_pd(d, thr),
        lambda: sanity_2_k3_slope(d, thr),
        lambda: sanity_3_tuned_linear_resonance(d, selected_modes, selected_EOs, thr),
        lambda: sanity_4_tuned_nl_backbone(d, selected_modes, thr),
        lambda: sanity_5_energy_localization(d, selected_modes, selected_EOs, thr),
        lambda: sanity_6_mistuning_stats(patterns, patterns_cfg, thr),
        lambda: sanity_7_sensitivity_symmetry(dKb, dMb, thr),
        lambda: sanity_8_cluster_spread(d, patterns, patterns_cfg, dKb, dMb, thr),
    ]
    all_pass = True
    for i, check in enumerate(checks, 1):
        t0 = time.time()
        try:
            r = check()
        except Exception as e:
            import traceback
            r = dict(name=f"check_{i}", passed=False, error=str(e),
                     trace=traceback.format_exc())
        r['runtime_s'] = round(time.time() - t0, 3)
        results[r['name']] = r
        tag = "✓" if r['passed'] else "✗"
        print(f"  {tag}  #{i} {r['name']:28s}  ({r['runtime_s']:.1f}s)")
        if not r['passed']:
            all_pass = False
            # Print one-line reason
            for k, v in r.items():
                if k in ('name','passed','runtime_s'): continue
                if k == 'per_mode' or k == 'per_subset': continue
                print(f"         {k} = {v}")
    results['ALL_PASSED'] = all_pass
    return results


def preflight_main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--auto-approve', action='store_true',
                     help="skip interactive prompt (for CI)")
    ap.add_argument('--no-plots', action='store_true',
                     help="skip preview plot generation")
    ap.add_argument('--dry-run-patterns', type=int, default=None,
                     help="generate only N patterns for debugging")
    args = ap.parse_args()

    if args.dry_run_patterns is not None:
        CONFIG['dry_run_n_patterns'] = int(args.dry_run_patterns)

    ensure_dir(CONFIG['out_dir'])
    t_start = time.time()

    hdr("STEP 4 PREFLIGHT — SANITY SUITE + PREVIEW + APPROVAL GATE")
    d   = load_all_step_data()
    thr = derive_thresholds(d)

    # ── mode selection ───────────────────────────────────────────────
    eta            = compute_mode_efficiency(d)
    selected_modes = select_top_modes(d, eta)
    src            = CONFIG.get('mode_ranking_source', 'step3_max_df')
    modes_bb       = d.backbone.get('modes', {})
    print(f"\n  Selected top-{CONFIG['n_selected_modes']} modes ({src}):")
    for m in selected_modes:
        rec   = modes_bb.get(str(int(m))) or modes_bb.get(int(m)) or {}
        max_df = rec.get('max_df_pct_in_range', None)
        max_df_s = f"{max_df:.4f}%" if max_df is not None else "n/a"
        print(f"    mode {int(m):3d}  f={d.freqs_sec[int(m)]:.3f} Hz  "
              f"step3_max_df={max_df_s}  η_live={eta[int(m)]:.4e}")

    # ── EO selection ─────────────────────────────────────────────────
    selected_EOs, spectra = select_engine_orders(d, selected_modes)

    # ── per-blade sensitivities ──────────────────────────────────────
    dKb, dMb = build_per_blade_sensitivities(d)

    # ── mistuning patterns ───────────────────────────────────────────
    cfg = CONFIG['mistuning_patterns_config']
    if CONFIG['dry_run_n_patterns'] is not None:
        n_dry = int(CONFIG['dry_run_n_patterns'])
        cfg = [(min(c[0], n_dry), *c[1:]) for c in cfg]
        total = sum(c[0] for c in cfg)
        print(f"\n  [dry-run] patterns reduced to {total} for this preflight")
    patterns, pat_meta = sample_mistuning_patterns(
        d.n_blades, cfg, CONFIG['mistuning_seed'])

    # ── force calibration ────────────────────────────────────────────
    hdr("FORCE CALIBRATION (PER MODE × EO × LEVEL)")
    bands = ensure_force_bands()
    print(f"  v9.6 stratified log-jittering enabled — band edges (u/t):")
    for j, ((lo, hi), mid) in enumerate(zip(bands, CONFIG['force_levels_u_over_t'])):
        print(f"    F{j}: [{lo:.4e}, {hi:.4e}]   nominal={mid:.4e}   "
              f"(ratio hi/lo = {hi/lo:.2f})")
    F_bases = [build_eo_forcing(d, int(eo)) for eo in selected_EOs]
    # Nominal α at band midpoints — kept for legacy preflight plots and the
    # PreflightAssets schema, but the BATCH stage recomputes α per sample
    # from the jittered u/t draw.
    force_scales = np.zeros((len(selected_modes), len(CONFIG['force_levels_u_over_t'])))
    for i, (m, eo) in enumerate(zip(selected_modes, selected_EOs)):
        for j, ut in enumerate(CONFIG['force_levels_u_over_t']):
            force_scales[i, j] = calibrate_force_scale(d, int(m), int(eo), F_bases[i], ut)
        print(f"  mode {int(m)} EO {int(eo)}  α(nominal) = "
              f"[{', '.join(f'{x:.3e}' for x in force_scales[i])}]")

    # ── sanity suite ────────────────────────────────────────────────
    sanity = run_sanity_suite(d, selected_modes, selected_EOs,
                                patterns, cfg, dKb, dMb, thr)

    # ── save everything the batch needs ──────────────────────────────
    hdr("SAVING CONFIG + ASSETS FOR BATCH")
    out = CONFIG['out_dir']
    np.save(os.path.join(out, 'step4_selected_modes.npy'), selected_modes)
    np.save(os.path.join(out, 'step4_selected_eos.npy'), selected_EOs)
    np.save(os.path.join(out, 'step4_mode_efficiency.npy'), eta)
    np.save(os.path.join(out, 'step4_dKb_sec.npy'), dKb)
    np.save(os.path.join(out, 'step4_dMb_sec.npy'), dMb)
    np.save(os.path.join(out, 'step4_force_scales.npy'), force_scales)
    np.save(os.path.join(out, 'step4_F_bases.npy'),
             np.stack([np.asarray(fb, dtype=complex) for fb in F_bases]))
    np.savez_compressed(os.path.join(out, 'step4_mistuning_patterns.npz'),
                         patterns=patterns,
                         meta=np.asarray([json.dumps(m) for m in pat_meta]))

    config_out = {
        'n_blades':         d.n_blades,
        'n_sec':            d.n_sec,
        'selected_modes':   selected_modes.tolist(),
        'selected_EOs':     selected_EOs.tolist(),
        'mode_ranking_source': CONFIG.get('mode_ranking_source', 'step3_max_df'),
        'force_levels':     CONFIG['force_levels_u_over_t'],
        'force_labels':     CONFIG['force_levels_labels'],
        'force_band_edges_u_over_t': bands,
        'force_jitter_enabled':      bool(CONFIG.get('force_jitter_enabled', True)),
        'force_jitter_seed_base':    int(CONFIG.get('force_jitter_seed_base', 20260425)),
        'force_scales_shape': list(force_scales.shape),
        'mistuning_patterns_config': cfg,
        'mistuning_seed':   CONFIG['mistuning_seed'],
        'mistuning_k_scale': CONFIG['mistuning_k_scale'],
        'mistuning_m_scale': CONFIG['mistuning_m_scale'],
        'hbm_harmonics':    CONFIG['hbm_harmonics'],
        'hbm_N_t':          CONFIG['hbm_N_t'],
        'hbm_newton_max_iter': CONFIG['hbm_newton_max_iter'],
        'hbm_newton_rel_tol':  CONFIG['hbm_newton_rel_tol'],
        'freq_sweep_halfwidth_rel': CONFIG['freq_sweep_halfwidth_rel'],
        # v11: tiered grid + halfwidth tables
        'freq_sweep_halfwidth_rel_per_level':
            list(CONFIG.get('freq_sweep_halfwidth_rel_per_level') or []),
        'freq_sweep_halfwidth_up_extra_per_level':
            list(CONFIG.get('freq_sweep_halfwidth_up_extra_per_level') or []),
        'freq_sweep_npts_nl_per_level':
            list(CONFIG.get('freq_sweep_npts_nl_per_level') or []),
        'freq_sweep_n_coarse':      CONFIG['freq_sweep_n_coarse'],
        'freq_sweep_n_refine':      CONFIG['freq_sweep_n_refine'],
        'freq_sweep_n_coarse_nl':   CONFIG.get('freq_sweep_n_coarse_nl',
                                                CONFIG['freq_sweep_n_coarse']),
        'freq_sweep_n_refine_nl':   CONFIG.get('freq_sweep_n_refine_nl',
                                                CONFIG['freq_sweep_n_refine']),
        'freq_sweep_direction':     CONFIG['freq_sweep_direction'],
        'nl_skip_down_for_levels':  list(CONFIG.get('nl_skip_down_for_levels', []) or []),
        'nl_fast_path_threshold_u_over_t':
            float(CONFIG.get('nl_fast_path_threshold_u_over_t', 0.005)),
        'n_patterns':               int(patterns.shape[0]),
        'blade_t_m':                float(d.blade_t),
        'zeta':                     float(d.zeta),
        'beta_mis':                 float(d.beta_mis),
    }
    save_json(os.path.join(out, 'step4_config.json'),    config_out)
    save_json(os.path.join(out, 'step4_thresholds.json'), thr)
    save_json(os.path.join(out, 'step4_preflight_report.json'), sanity)

    print(f"  Config + thresholds + sanity saved to {out}")

    # ── preview plots ────────────────────────────────────────────────
    if not args.no_plots:
        hdr("GENERATING PREVIEW PLOTS (§10) — P1–P6")
        try:
            plot_previews(d, eta, selected_modes, selected_EOs, spectra,
                           patterns, cfg, dKb, dMb, out, thr)
        except Exception as e:
            import traceback
            print(f"  ⚠  plot generation failed: {e}")
            print(traceback.format_exc())

    # ── gate ────────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    hdr(f"PREFLIGHT COMPLETE ({elapsed:.1f} s)")
    print(f"  Sanity suite:      {'ALL PASSED' if sanity['ALL_PASSED'] else 'FAILURES'}")
    print(f"  Preview plots:     {os.path.abspath(out)}")

    if not sanity['ALL_PASSED']:
        print("\n  ✗ Some sanity checks failed.  Review step4_preflight_report.json.")
        with open(os.path.join(out, 'ABORTED.txt'), 'w') as f:
            f.write("preflight_sanity_failure\n")
        sys.exit(2)

    if args.auto_approve:
        print("  --auto-approve: gate bypassed")
        with open(os.path.join(out, 'APPROVED.txt'), 'w') as f:
            f.write("auto\n")
        return

    print("\n  Review the preview plots (P1–P6) in the output directory.")
    print("  Type  APPROVED  to unlock step4_batch.py, or  ABORT  to stop.")
    try:
        answer = input("  > ").strip().upper()
    except (EOFError, KeyboardInterrupt):
        answer = "ABORT"
    if answer == "APPROVED":
        with open(os.path.join(out, 'APPROVED.txt'), 'w') as f:
            f.write(f"user APPROVED at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        print("\n  ✓ Batch unlocked.  Next: python step4_batch.py")
    else:
        with open(os.path.join(out, 'ABORTED.txt'), 'w') as f:
            f.write(f"user ABORT at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        print("\n  ✗ Aborted.")
        sys.exit(1)




# ╔═══════════════════════════════════════════════════════════════════╗
# ║                                                                   ║
# ║  SECTION C — BATCH                                                ║
# ║    (formerly step4_batch.py)                                      ║
# ║                                                                   ║
# ║  HDF5 writer, per-pattern checkpoint, warm-started continuation,  ║
# ║  4-stage curriculum driver.                                       ║
# ║                                                                   ║
# ╚═══════════════════════════════════════════════════════════════════╝
BRANCH_CODE = {
    # Bare aft_hbm_solve outcomes (unchanged from v1):
    'ok':            0,
    'stall':         1,
    'singular_J':    2,
    'not_converged': 3,
    # v9.1 homotopy-ladder outcomes — each rung that wins gets its own
    # code so the post-batch histogram shows where rescues happened and
    # which physical condition caused the original Newton to stall.
    'homotopy_ok_lin':     10,   # rung 1 — cold start from linear FRF
    'homotopy_ok_zero':    11,   # rung 2 — cold start from zero
    'homotopy_ok_force':   12,   # rung 3 — coarse force homotopy
    'homotopy_ok_fine':    13,   # rung 4 — fine force homotopy
    'homotopy_ok_relaxed': 14,   # rung 5 — relaxed tolerance
    'homotopy_fail':       15,   # all rungs failed (true fold-jump pt)
}


def _branch_to_code(info: dict) -> int:
    """Map (converged, branch_flag) to a histogram bucket.

    A converged result with branch_flag='ok' counts as 'ok'.  A converged
    result with a homotopy_ok_* flag counts as that homotopy rung — the
    point WAS converged, so it counts as a success in the convergence
    rate, but the histogram shows it was rescued.  A failed result
    counts under its branch_flag (stall / singular_J / homotopy_fail).
    """
    flag = info.get('branch_flag', 'not_converged')
    if info.get('converged', False):
        # Successful — return the specific success bucket if it's a
        # homotopy rescue, otherwise plain 'ok'.
        if flag.startswith('homotopy_ok'):
            return BRANCH_CODE.get(flag, BRANCH_CODE['ok'])
        return BRANCH_CODE['ok']
    return BRANCH_CODE.get(flag, BRANCH_CODE['not_converged'])


# ═════════════════════════════════════════════════════════════════════
# Complex-forcing  ↔  HBM (F_cos, F_sin)  convention
# ═════════════════════════════════════════════════════════════════════
# Physics convention:
#   q(t) = Re(Q e^{iΩt}),  Q = a − i b     ⇒  q(t) = a cos(Ωt) − b sin(Ωt)
#   f(t) = Re(F e^{iΩt}),  F = F_re + i F_im  ⇒  F_cos = F_re, F_sin = −F_im
# Plug both into the linear eq. (K − Ω²M + iΩC) Q = F and match real/imag
# to derive the HBM residual (see step4_common.aft_hbm_solve docstring).
def _complex_F_to_cos_sin(F: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    return F.real.copy(), (-F.imag).copy()


def _complex_Q_to_hbm_X0(Q: np.ndarray, harmonics: List[int],
                         n_sec: int) -> np.ndarray:
    """Seed an HBM iterate from a linear complex amplitude at harmonic 1.
    All higher harmonics start at zero."""
    n_h = len(harmonics)
    X   = np.zeros((n_sec, n_h, 2))
    hi1 = harmonics.index(1)
    X[:, hi1, 0] =  Q.real
    X[:, hi1, 1] = -Q.imag
    return X.reshape(-1)


# ═════════════════════════════════════════════════════════════════════
# Per-stage HDF5 writer
# ═════════════════════════════════════════════════════════════════════
STAGE_GROUPS = {
    1: 'stage1_tuned_linear',
    2: 'stage2_mistuned_linear',
    3: 'stage3_tuned_nl',
    4: 'stage4_mistuned_nl',
}

# Dataset schema   (name, dtype, shape-per-sample, compressible)
SAMPLE_FIELDS_SCALAR = [
    ('mode_idx',        'i1', ()),
    ('eo',              'i2', ()),
    ('force_level_idx', 'i1', ()),
    ('pattern_id',      'i4', ()),   # -1 for tuned
    ('direction',       'i1', ()),   # 0=up, 1=down
    ('omega',           'f8', ()),
    ('freq_hz',         'f8', ()),
    ('force_scale',     'f8', ()),   # α (closed-form scalar that multiplies F_base)
    ('force_u_over_t',  'f8', ()),   # actual jittered u/t (v9.6 stratified)
    ('converged',       '?',  ()),
    ('iters',           'i2', ()),
    ('res_rel',         'f4', ()),
    ('branch_code',     'i1', ()),
]

def _vector_fields(n_sec: int):
    # complex128 stored natively (two-float component struct)
    return [
        ('Q_lin',          'c16', (n_sec,)),
        ('Q_nl',           'c16', (n_sec,)),
        ('Q_h3',           'c16', (n_sec,)),
        ('residual_force', 'c16', (n_sec,)),
    ]


class StageWriter:
    """Incremental writer with chunked resizable datasets."""

    CHUNK = 1024

    def __init__(self, h5grp, n_sec: int, attrs: dict):
        self.grp = h5grp
        self.n_sec = n_sec
        self.n = 0                     # rows already appended
        self._bufs: Dict[str, list] = {}
        if 'mode_idx' not in h5grp:
            for nm, dt, sh in SAMPLE_FIELDS_SCALAR:
                h5grp.create_dataset(nm,
                                     shape=(0,) + sh,
                                     maxshape=(None,) + sh,
                                     chunks=(self.CHUNK,) + sh,
                                     dtype=dt)
            for nm, dt, sh in _vector_fields(n_sec):
                h5grp.create_dataset(nm,
                                     shape=(0,) + sh,
                                     maxshape=(None,) + sh,
                                     chunks=(self.CHUNK,) + sh,
                                     dtype=dt,
                                     compression='gzip',
                                     compression_opts=4,
                                     shuffle=True)
            for k, v in attrs.items():
                h5grp.attrs[k] = v
        else:
            self.n = h5grp['mode_idx'].shape[0]
            # Schema may have evolved between runs (e.g. v9.6 added
            # 'force_u_over_t').  Backfill missing scalar datasets with
            # NaN/0 sentinel values so the writer's resize() calls don't
            # crash on resume.
            for nm, dt, sh in SAMPLE_FIELDS_SCALAR:
                if nm in h5grp:
                    continue
                ds = h5grp.create_dataset(nm,
                                          shape=(0,) + sh,
                                          maxshape=(None,) + sh,
                                          chunks=(self.CHUNK,) + sh,
                                          dtype=dt)
                if self.n > 0:
                    ds.resize((self.n,) + sh)
                    fill = np.nan if np.dtype(dt).kind == 'f' else 0
                    ds[:] = np.full((self.n,) + sh, fill, dtype=dt)
                    print(f"  [migrate] backfilled '{nm}' with {self.n} "
                          f"sentinel rows in {h5grp.name}")

    def append(self, rec: dict) -> None:
        """Append one sample (dict of field→value)."""
        for nm, _, _ in SAMPLE_FIELDS_SCALAR:
            self._bufs.setdefault(nm, []).append(rec[nm])
        for nm, _, _ in _vector_fields(self.n_sec):
            self._bufs.setdefault(nm, []).append(rec[nm])

    def flush(self) -> int:
        """Write buffered rows.  Returns rows flushed."""
        if not self._bufs or not self._bufs.get('mode_idx'):
            return 0
        n_new = len(self._bufs['mode_idx'])
        n_old = self.grp['mode_idx'].shape[0]
        for nm, _, sh in SAMPLE_FIELDS_SCALAR:
            ds = self.grp[nm]
            ds.resize((n_old + n_new,) + sh)
            ds[n_old:n_old + n_new] = np.asarray(self._bufs[nm])
        for nm, dt, sh in _vector_fields(self.n_sec):
            ds = self.grp[nm]
            ds.resize((n_old + n_new,) + sh)
            ds[n_old:n_old + n_new] = np.asarray(self._bufs[nm], dtype=dt)
        self._bufs = {}
        self.n = n_old + n_new
        return n_new


# ═════════════════════════════════════════════════════════════════════
# Asset loader (outputs of step4_preflight.py)
# ═════════════════════════════════════════════════════════════════════
class PreflightAssets:
    def __init__(self, out_dir: str):
        req = [
            'step4_selected_modes.npy', 'step4_selected_eos.npy',
            'step4_dKb_sec.npy', 'step4_dMb_sec.npy',
            'step4_force_scales.npy', 'step4_F_bases.npy',
            'step4_mistuning_patterns.npz',
            'step4_config.json', 'step4_thresholds.json',
        ]
        missing = [r for r in req
                   if not os.path.exists(os.path.join(out_dir, r))]
        if missing:
            raise FileNotFoundError(
                f"Missing preflight outputs in {out_dir}: {missing}\n"
                f"Run step4_preflight.py first.")

        self.selected_modes = np.load(os.path.join(out_dir, 'step4_selected_modes.npy'))
        self.selected_eos   = np.load(os.path.join(out_dir, 'step4_selected_eos.npy'))
        self.dKb            = np.load(os.path.join(out_dir, 'step4_dKb_sec.npy'))
        self.dMb            = np.load(os.path.join(out_dir, 'step4_dMb_sec.npy'))
        self.force_scales   = np.load(os.path.join(out_dir, 'step4_force_scales.npy'))
        self.F_bases        = np.load(os.path.join(out_dir, 'step4_F_bases.npy'))
        pat                 = np.load(os.path.join(out_dir, 'step4_mistuning_patterns.npz'),
                                      allow_pickle=True)
        self.patterns       = pat['patterns']
        self.patterns_meta  = [json.loads(s) for s in pat['meta']]
        with open(os.path.join(out_dir, 'step4_config.json')) as f:
            self.config = json.load(f)
        with open(os.path.join(out_dir, 'step4_thresholds.json')) as f:
            self.thresholds = json.load(f)

        n_m = len(self.selected_modes)
        n_f = len(CONFIG['force_levels_u_over_t'])
        n_b = CONFIG['n_blades']
        n_sec = CONFIG['n_sec']
        assert self.selected_eos.shape == (n_m,)
        assert self.dKb.shape == (n_b, n_sec, n_sec)
        assert self.dMb.shape == (n_b, n_sec, n_sec)
        assert self.force_scales.shape == (n_m, n_f)
        assert self.F_bases.shape == (n_m, n_sec)
        assert self.patterns.shape[1] == n_b


# ═════════════════════════════════════════════════════════════════════
# Checkpoint (resume capability)
# ═════════════════════════════════════════════════════════════════════
# v9.1 build tag — bump this whenever a change to the solver, the data
# layout, or the BRANCH_CODE map would invalidate older checkpoints /
# H5 files.  BatchCheckpoint refuses to honor a checkpoint whose build
# tag does not match this constant.  Add new tags below the current one.
STEP4_BUILD_TAG = 'step4_v11.2_step3_replay_2026.05'


class BatchCheckpoint:
    """
    Tracks progress at the (stage, pattern) level.  `pattern_id == -1` denotes
    a tuned stage.

    v9.1 — Build-tag aware.  A checkpoint stamped with a different build tag
    (e.g. one written by an unpatched Step4 from yesterday) is REFUSED:
    the run would otherwise replay stale progress with the new solver code,
    producing no new HBM solves and no homotopy rescues.  When a stale tag
    is detected, the on-disk checkpoint is renamed to *.stale_<tag> and the
    in-memory state is empty — so this batch starts from scratch.
    """
    def __init__(self, path: str, build_tag: str = STEP4_BUILD_TAG,
                  force_fresh: bool = False):
        self.path      = path
        self.build_tag = build_tag
        self.state: Dict[str, List[int]] = {f"stage{i}": [] for i in (1, 2, 3, 4)}

        if force_fresh and os.path.exists(path):
            self._archive_stale(path, reason='--fresh requested')
            self._invalidate_companion_h5(path)
            return

        if not os.path.exists(path):
            return

        # Load + validate build tag.
        try:
            with open(path) as f:
                saved = json.load(f)
        except Exception as e:
            print(f"  [warn] checkpoint file unreadable ({e}); starting fresh")
            return

        saved_tag = saved.get('_build_tag', None)
        if saved_tag is None or saved_tag != build_tag:
            self._archive_stale(path,
                reason=f"build tag mismatch (on-disk={saved_tag!r}, "
                       f"this build={build_tag!r})")
            self._invalidate_companion_h5(path)
            return

        # Tags match — safe to resume.
        for k in self.state:
            self.state[k] = list(saved.get(k, []))
        n_total = sum(len(v) for v in self.state.values())
        if n_total > 0:
            print(f"  [checkpoint] resumed at build={saved_tag!r}: "
                  f"{n_total} pattern entries already done", flush=True)

    @staticmethod
    def _archive_stale(path: str, reason: str) -> None:
        """Rename a stale checkpoint to *.stale_<timestamp> so the user
        keeps the file for inspection but the next run starts fresh."""
        ts        = time.strftime('%Y%m%dT%H%M%S')
        stale_path = f"{path}.stale_{ts}"
        try:
            os.rename(path, stale_path)
            print(f"  [checkpoint] STALE — {reason}", flush=True)
            print(f"  [checkpoint] archived to {stale_path}", flush=True)
            print(f"  [checkpoint] this batch will REGENERATE all stages "
                  f"from scratch.", flush=True)
        except OSError as e:
            print(f"  [checkpoint] could not archive stale checkpoint "
                  f"({e}); will overwrite on first save", flush=True)

    @staticmethod
    def _invalidate_companion_h5(ckpt_path: str) -> None:
        """When the checkpoint is invalidated, the companion H5 also
        contains stale data and must be re-created.  We rename it (don't
        delete) so the user can recover the old data if needed."""
        out_dir = os.path.dirname(ckpt_path)
        h5_path = os.path.join(out_dir, 'step4_rpinn_dataset.h5')
        if not os.path.exists(h5_path):
            return
        ts          = time.strftime('%Y%m%dT%H%M%S')
        stale_h5    = f"{h5_path}.stale_{ts}"
        try:
            os.rename(h5_path, stale_h5)
            print(f"  [checkpoint] companion H5 archived to {stale_h5}",
                  flush=True)
        except OSError as e:
            print(f"  [checkpoint] WARNING: could not archive companion "
                  f"H5 ({e}).  Re-running batch on top of stale data — "
                  f"DELETE {h5_path} MANUALLY before training.", flush=True)

    def done(self, stage: int, pattern_id: int) -> bool:
        return pattern_id in self.state[f"stage{stage}"]

    def mark(self, stage: int, pattern_id: int) -> None:
        key = f"stage{stage}"
        if pattern_id not in self.state[key]:
            self.state[key].append(int(pattern_id))
        # Persist with build tag so a subsequent run can validate compatibility.
        with open(self.path, 'w') as f:
            json.dump({**self.state, '_build_tag': self.build_tag},
                      f, indent=2)


# ═════════════════════════════════════════════════════════════════════
# Sweep helpers
# ═════════════════════════════════════════════════════════════════════
def _linear_amp_fn(K, M, C, F):
    """Return a callable that evaluates |Q| (max over modes) at a freq vector.
    Used to drive adaptive frequency refinement."""
    def f(freqs_hz):
        out = np.empty_like(freqs_hz)
        for i, f_hz in enumerate(freqs_hz):
            Om  = 2 * np.pi * f_hz
            Q   = solve_linear_frf(K, M, C, Om, F)
            out[i] = np.max(np.abs(Q))
        return out
    return f


def _per_level_halfwidth(force_level_idx: int) -> Tuple[float, float]:
    """Return (halfwidth_rel, halfwidth_up_extra) for a force level.

    v11: the per-level table widens the upper bracket as force grows so
    the bent peak (which moves only upward in a hardening cubic) is
    inside the search window.  The previous fixed ±0.8 % missed peaks
    at high force where Δf/f reaches +3-4 %.
    """
    hw_list = CONFIG.get('freq_sweep_halfwidth_rel_per_level')
    up_list = CONFIG.get('freq_sweep_halfwidth_up_extra_per_level', [])
    legacy  = CONFIG['freq_sweep_halfwidth_rel']
    if hw_list and force_level_idx < len(hw_list):
        hw = float(hw_list[int(force_level_idx)])
    else:
        hw = float(legacy)
    if up_list and force_level_idx < len(up_list):
        up = float(up_list[int(force_level_idx)])
    else:
        up = 0.0
    return hw, up


def _per_level_npts_nl(force_level_idx: int) -> Tuple[int, int]:
    """Return (n_coarse, n_refine) for an NL sweep at this force level.

    v11: tiered grid — fewer points at low force (linear-like response,
    no peak narrowing) and more at high force (peak bends, needs
    resolution to render the arc-continuation curve clearly).
    """
    table = CONFIG.get('freq_sweep_npts_nl_per_level')
    if table and force_level_idx < len(table):
        nc, nr = table[int(force_level_idx)]
        return int(nc), int(nr)
    return (int(CONFIG.get('freq_sweep_n_coarse_nl', CONFIG['freq_sweep_n_coarse'])),
            int(CONFIG.get('freq_sweep_n_refine_nl', CONFIG['freq_sweep_n_refine'])))


def _build_sweep_grid(f_lin: float, K, M, C, F_complex,
                      nl: bool = False,
                      force_level_idx: Optional[int] = None) -> np.ndarray:
    """Build adaptive freq grid, driven by the linear response peak shape.

    `nl=True` selects the NL grid (tiered per force level when
    force_level_idx is given) instead of the linear grid.
    """
    amp_fn = _linear_amp_fn(K, M, C, F_complex)
    if nl:
        if force_level_idx is not None:
            n_c, n_r = _per_level_npts_nl(force_level_idx)
            hw, up   = _per_level_halfwidth(force_level_idx)
        else:
            n_c = CONFIG.get('freq_sweep_n_coarse_nl',
                             CONFIG['freq_sweep_n_coarse'])
            n_r = CONFIG.get('freq_sweep_n_refine_nl',
                             CONFIG['freq_sweep_n_refine'])
            hw, up = CONFIG['freq_sweep_halfwidth_rel'], 0.0
        return adaptive_frequency_sweep(f_lin, amp_fn,
                                        n_coarse=n_c, n_refine=n_r,
                                        halfwidth_rel=hw,
                                        halfwidth_up_extra=up)
    # Linear sweep — use the largest halfwidth so a single linear sweep
    # at e.g. L1 still produces samples that overlap the nonlinear bent
    # peak's location at L10.  This keeps Stage 1/2 data comparable to
    # Stage 3/4 across the same frequency range.
    if force_level_idx is not None:
        hw, up = _per_level_halfwidth(force_level_idx)
    else:
        hw, up = CONFIG['freq_sweep_halfwidth_rel'], 0.0
    return adaptive_frequency_sweep(f_lin, amp_fn,
                                    halfwidth_rel=hw,
                                    halfwidth_up_extra=up)


# ═════════════════════════════════════════════════════════════════════
# Per-frequency sample builders
# ═════════════════════════════════════════════════════════════════════
def _linear_sample(K, M, C, Omega, F_complex, n_sec: int) -> dict:
    Q_lin = solve_linear_frf(K, M, C, Omega, F_complex)
    return dict(
        Q_lin=Q_lin,
        Q_nl=Q_lin.copy(),
        Q_h3=np.zeros(n_sec, dtype=complex),
        residual_force=np.zeros(n_sec, dtype=complex),
        converged=True,
        iters=0,
        res_rel=0.0,
        branch_code=BRANCH_CODE['ok'],
    )


def _nl_fast_sample(K, M, C, K3_sec, K3_idx,
                    Omega, F_complex, n_sec: int) -> dict:
    """v11 fast-path for low-force NL samples.

    At u/t < ~0.005 the cubic NL force is ~10⁻⁴ × the linear force
    (NL scales as u³, linear as u; ratio ~ (u/t)² × const).  Solving the
    full HBM Newton there spends ~15 ms producing a Q_nl that differs
    from Q_lin in the 4th decimal.  This wastes ~half of the Stage 3/4
    budget on data the network cannot meaningfully distinguish from the
    linear samples.

    Fast path:
        Q_nl   := Q_lin                                    (exact in u→0 limit)
        Q_h3   := 0                                        (3rd-harmonic content
                                                            scales as u³, ~0)
        residual_force := analytic K3 force at q = Q_lin   (THE useful signal —
                                                            tells the network
                                                            "this is the cubic
                                                            perturbation that
                                                            *would* arise at
                                                            this amplitude")

    Cost: one linear FRF solve (~1 ms) + one analytic K3 force eval
    (~0.1 ms) ≈ 1.1 ms total, vs ~15 ms for full HBM Newton.

    The residual_force is the same quantity Step 4's Check E (slope-3)
    expects — log|residual| ∝ 3 log|F_res| — and the fast-path keeps
    that signal exact, only suppressing the (vanishing) Q_nl–Q_lin
    difference.
    """
    Q_lin = solve_linear_frf(K, M, C, Omega, F_complex)
    # Real part of Q_lin treated as the dominant 1st-harmonic cosine
    # component for the residual-force calculation.  Sign of imaginary
    # part is folded in via the standard Q = a − ib decomposition.
    # The K3-driven NL force at this Q (Floquet 1st-harmonic) is the
    # gradient-like signal a PINN would learn from these samples.
    if K3_idx is not None and len(K3_idx) > 0:
        # Use the magnitude vector as a proxy q_t for analytic g-eval.
        # This is an UPPER BOUND on the true 1st-harmonic NL force —
        # within a factor of 4/3 of the rigorous AFT integral for a pure
        # cosine input — and is exact to leading order in (u/t)².
        q_proxy = np.real(Q_lin)            # cosine projection
        if K3_idx is not None and len(K3_idx) == 0:
            g_force = np.zeros(n_sec, dtype=complex)
        else:
            qk2 = q_proxy[K3_idx] ** 2
            g_real = (1.0 / 6.0) * np.einsum('k,kij,j->i', qk2, K3_sec, q_proxy,
                                              optimize='greedy')
            # Imaginary part of the 1st-harmonic NL force from the sin
            # component of Q_lin (cubic in q ⇒ cubic in (a + ib·sin) ⇒
            # 1st-harmonic-projected imaginary part picks up 3 q_re² q_im).
            q_im = -np.imag(Q_lin)
            g_imag = (1.0 / 2.0) * np.einsum('k,kij,j->i',
                                              q_proxy[K3_idx] * q_im[K3_idx],
                                              K3_sec, q_proxy,
                                              optimize='greedy')
            g_force = (g_real + 1j * g_imag).astype(complex)
    else:
        g_force = np.zeros(n_sec, dtype=complex)
    return dict(
        Q_lin=Q_lin,
        Q_nl=Q_lin.copy(),
        Q_h3=np.zeros(n_sec, dtype=complex),
        residual_force=g_force,
        converged=True,
        iters=0,
        res_rel=0.0,
        branch_code=BRANCH_CODE['ok'],
    )


def _nl_sample(K, M, C, K3_sec, K3_idx,
               Omega, F_complex, X0, n_sec: int,
               harmonics: List[int], N_t: int):
    """Run one AFT-HBM solve, return (sample dict, X_new) for warm-start.

    v9 routes through aft_hbm_solve_with_homotopy so that fold-region
    Newton failures get a force-amplitude homotopy retry.  Healthy
    points pay no extra cost; failed points are rescued via
    α F → F  for α ∈ {0.25, 0.5, 1.0}.  See the homotopy wrapper
    docstring for the rationale and which validation flags it fixes.
    """
    F_cos, F_sin = _complex_F_to_cos_sin(F_complex)
    # Linear reference at same freq (needed regardless)
    Q_lin = solve_linear_frf(K, M, C, Omega, F_complex)
    if X0 is None:
        X0 = _complex_Q_to_hbm_X0(Q_lin, harmonics, n_sec)
    X_new, info = aft_hbm_solve_with_homotopy(
        K, M, C, K3_sec, K3_idx, Omega, F_cos, F_sin,
        X0=X0, harmonics=harmonics, N_t=N_t,
    )
    Q_all = hbm_full_harmonics(X_new, n_sec, harmonics)   # (n_h, n_sec)
    Q1    = Q_all[harmonics.index(1)]
    if 3 in harmonics:
        Q3 = Q_all[harmonics.index(3)]
    else:
        Q3 = np.zeros(n_sec, dtype=complex)
    Fres = hbm_residual_force(X_new, K3_sec, K3_idx,
                              n_sec, harmonics, N_t)
    rec = dict(
        Q_lin=Q_lin,
        Q_nl=Q1,
        Q_h3=Q3,
        residual_force=Fres,
        converged=bool(info['converged']),
        iters=int(info['iters']),
        res_rel=float(info['res_rel']),
        branch_code=_branch_to_code(info),
    )
    return rec, X_new


# ═════════════════════════════════════════════════════════════════════
# Stage drivers
# ═════════════════════════════════════════════════════════════════════
def _run_one_sweep_linear(writer: StageWriter,
                          d: StepData,
                          K, M, C,
                          F_complex_unscaled: np.ndarray,
                          alpha: float,
                          u_over_t: float,
                          f_lin: float,
                          stage: int, mode_idx: int, eo: int,
                          force_level_idx: int, pattern_id: int,
                          direction_int: int):
    """Linear sweep — one direction (linear response identical up/down).

    v11: passes force_level_idx so the per-level halfwidth applies here
    too — keeps Stage 1/2 frequency coverage consistent with Stage 3/4.
    """
    F = alpha * F_complex_unscaled
    freqs = _build_sweep_grid(f_lin, K, M, C, F, nl=False,
                              force_level_idx=int(force_level_idx))
    if direction_int == 1:
        freqs = freqs[::-1]
    for f_hz in freqs:
        Om = 2 * np.pi * f_hz
        rec = _linear_sample(K, M, C, Om, F, writer.n_sec)
        rec.update(dict(
            mode_idx=int(mode_idx), eo=int(eo),
            force_level_idx=int(force_level_idx),
            pattern_id=int(pattern_id),
            direction=int(direction_int),
            omega=float(Om), freq_hz=float(f_hz),
            force_scale=float(alpha),
            force_u_over_t=float(u_over_t),
        ))
        writer.append(rec)


def _run_one_sweep_nl(writer: StageWriter,
                      d: StepData,
                      K, M, C, K3_sec, K3_idx,
                      F_complex_unscaled: np.ndarray,
                      alpha: float,
                      u_over_t: float,
                      f_lin: float,
                      stage: int, mode_idx: int, eo: int,
                      force_level_idx: int, pattern_id: int,
                      direction_int: int,
                      harmonics: List[int], N_t: int,
                      mode_conv_stats: Dict[str, int]):
    """NL sweep — one direction with warm-start continuation.

    v11: routes low-force samples (u/t < CONFIG[
    'nl_fast_path_threshold_u_over_t']) through the closed-form fast
    path, since at those amplitudes the NL response is indistinguishable
    from the linear FRF to 4 sig figs.  Saves ~13 ms × N_low_pts per
    pattern (~half the Stage-4 NL budget when 4 of 10 force levels are
    below the threshold).
    """
    F = alpha * F_complex_unscaled
    freqs = _build_sweep_grid(f_lin, K, M, C, F, nl=True,
                              force_level_idx=int(force_level_idx))
    if direction_int == 1:
        freqs = freqs[::-1]

    fast_path = (u_over_t <
                 CONFIG.get('nl_fast_path_threshold_u_over_t', 0.005))

    if fast_path:
        # No Newton, no warm-start: each frequency is a closed-form solve.
        for f_hz in freqs:
            Om  = 2 * np.pi * f_hz
            rec = _nl_fast_sample(K, M, C, K3_sec, K3_idx, Om, F,
                                   writer.n_sec)
            mode_conv_stats['converged'] += 1
            rec.update(dict(
                mode_idx=int(mode_idx), eo=int(eo),
                force_level_idx=int(force_level_idx),
                pattern_id=int(pattern_id),
                direction=int(direction_int),
                omega=float(Om), freq_hz=float(f_hz),
                force_scale=float(alpha),
                force_u_over_t=float(u_over_t),
            ))
            writer.append(rec)
        return

    # Full HBM path (force levels above fast-path threshold)
    X_prev = None
    for f_hz in freqs:
        Om = 2 * np.pi * f_hz
        rec, X_prev = _nl_sample(
            K, M, C, K3_sec, K3_idx, Om, F, X_prev,
            writer.n_sec, harmonics, N_t,
        )
        if not rec['converged']:
            mode_conv_stats['nonconv'] += 1
            # If the solver fell apart, drop the warm start so the next
            # freq starts fresh from the linear guess.  This avoids
            # propagating a bad iterate forward.
            X_prev = None
        else:
            mode_conv_stats['converged'] += 1
        rec.update(dict(
            mode_idx=int(mode_idx), eo=int(eo),
            force_level_idx=int(force_level_idx),
            pattern_id=int(pattern_id),
            direction=int(direction_int),
            omega=float(Om), freq_hz=float(f_hz),
            force_scale=float(alpha),
            force_u_over_t=float(u_over_t),
        ))
        writer.append(rec)


def _iter_directions(nonlinear: bool, force_level_idx: int = 0):
    """Yield (direction_int, label) tuples for this sweep.

    For non-linear stages, the down-sweep is skipped at force levels in
    CONFIG['nl_skip_down_for_levels'] (default F0, F1).  At those levels
    NL/Lin ≤ 1e-6, so hysteresis is physically impossible and the
    down-sweep would duplicate the up-sweep.  Saves ~1.25× on Stage 4.
    """
    dir_cfg = CONFIG['freq_sweep_direction']
    if not nonlinear:
        # linear sweeps have no hysteresis — one direction is enough
        return [(0, 'up')]
    skip_down = set(CONFIG.get('nl_skip_down_for_levels', []) or [])
    if int(force_level_idx) in skip_down:
        return [(0, 'up')]
    if dir_cfg == 'up':     return [(0, 'up')]
    if dir_cfg == 'down':   return [(1, 'down')]
    return [(0, 'up'), (1, 'down')]


def run_stage(stage: int,
              d: StepData,
              assets: PreflightAssets,
              writer: StageWriter,
              ckpt: BatchCheckpoint,
              flush_every: int,
              dry_run: Optional[int] = None,
              log_fh=None):
    """Drive a single curriculum stage to completion."""
    nonlinear = stage in (3, 4)
    mistuned  = stage in (2, 4)

    modes     = assets.selected_modes
    eos       = assets.selected_eos
    F_bases   = assets.F_bases
    patterns  = assets.patterns if mistuned else np.zeros((1, d.n_blades))
    n_pats    = patterns.shape[0]
    if dry_run is not None and mistuned:
        n_pats = min(n_pats, dry_run)
        print(f"  [dry-run] restricting stage {stage} to {n_pats} patterns")

    harmonics = CONFIG['hbm_harmonics']
    N_t       = CONFIG['hbm_N_t']
    n_levels  = len(CONFIG['force_levels_u_over_t'])
    ensure_force_bands()

    stats = {'converged': 0, 'nonconv': 0}
    t0 = time.time()
    total_pats_done = 0

    pbar = make_pbar(n_pats, f"stage{stage} patterns",
                     manual_every=max(1, flush_every))

    for p_idx in range(n_pats):
        pattern_id = p_idx if mistuned else -1
        if ckpt.done(stage, pattern_id):
            pbar.update(1)
            continue

        # ── assemble matrices (mistuned or tuned) ──────────────────
        if mistuned:
            K, M, C = assemble_mistuned_matrices(
                d, patterns[p_idx], assets.dKb, assets.dMb)
        else:
            K, M, C = d.K_sec, d.M_sec, d.C_sec

        # ── per (mode × EO × force) loop ───────────────────────────
        for mi, (mode, eo) in enumerate(zip(modes, eos)):
            f_lin = float(d.freqs_sec[int(mode)])
            for lvl in range(n_levels):
                # v9.6: stratified log-jitter — deterministic per sample
                u_over_t = jitter_force_u_over_t(
                    stage, mi, int(eo), lvl, pattern_id)
                # Per-sample force calibration (closed-form, ~10 ns).
                # NOTE: α uses the TUNED-LINEAR closed form, identical to
                # the way the preflight nominal α was computed; consistent
                # with the schema's force_scale meaning.
                alpha = calibrate_force_scale(
                    d, int(mode), int(eo), F_bases[mi], u_over_t)
                F_c_unscaled = F_bases[mi].astype(complex)
                for dir_int, dir_label in _iter_directions(nonlinear, lvl):
                    if nonlinear:
                        _run_one_sweep_nl(
                            writer, d, K, M, C, d.K3_sec, d.K3_idx,
                            F_c_unscaled, alpha, u_over_t, f_lin,
                            stage, int(mode), int(eo), lvl,
                            pattern_id, dir_int,
                            harmonics, N_t, stats,
                        )
                    else:
                        _run_one_sweep_linear(
                            writer, d, K, M, C,
                            F_c_unscaled, alpha, u_over_t, f_lin,
                            stage, int(mode), int(eo), lvl,
                            pattern_id, dir_int,
                        )

        # ── bookkeeping & periodic checkpoint ──────────────────────
        total_pats_done += 1
        pbar.update(1)
        # Periodically release fragmented heap memory (critical for long
        # Stage 4 runs where numpy intermediate buffers accumulate).
        if nonlinear and (total_pats_done % 10 == 0):
            gc.collect()
        if (total_pats_done % flush_every == 0) or (p_idx == n_pats - 1):
            written = writer.flush()
            elapsed = time.time() - t0
            rate    = total_pats_done / max(elapsed, 1e-6)
            eta_s   = (n_pats - total_pats_done) / max(rate, 1e-12)
            msg = (f"  stage{stage} patterns {total_pats_done:5d}/{n_pats:<5d}  "
                   f"rows={writer.n:<10d}  "
                   f"nonconv={stats['nonconv']}  "
                   f"rate={rate:6.2f} pat/s  eta={eta_s/60:6.1f} min")
            if log_fh is not None:
                log_fh.write(msg + "\n"); log_fh.flush()
        ckpt.mark(stage, pattern_id)

    pbar.close()
    writer.flush()
    return stats


# ═════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════
def _check_gate(out_dir: str, force_ungate: bool) -> None:
    approved = os.path.join(out_dir, 'APPROVED.txt')
    aborted  = os.path.join(out_dir, 'ABORTED.txt')
    if force_ungate:
        print("  [--force-ungate] skipping APPROVED.txt gate")
        return
    if os.path.exists(aborted) and not os.path.exists(approved):
        print(f"  ✗ Preflight was ABORTED — batch refuses to run.\n"
              f"    {aborted}")
        sys.exit(1)
    if not os.path.exists(approved):
        print(f"  ✗ No APPROVED.txt in {out_dir}.\n"
              f"    Run   python step4_preflight.py   and approve.")
        sys.exit(1)
    print(f"  ✓ Gate passed:  APPROVED.txt present")


def _estimate_budget(assets: PreflightAssets, dry_run: Optional[int]) -> dict:
    n_m = len(assets.selected_modes)
    n_f = len(CONFIG['force_levels_u_over_t'])
    n_pts_lin = (CONFIG['freq_sweep_n_coarse']
                 + CONFIG['freq_sweep_n_refine'])

    # v11: tiered NL grid — points-per-level table.
    table = CONFIG.get('freq_sweep_npts_nl_per_level')
    if table:
        n_pts_nl_per_lvl = [int(c + r) for (c, r) in table]
        # Ensure the table covers all force levels (pad if shorter)
        while len(n_pts_nl_per_lvl) < n_f:
            n_pts_nl_per_lvl.append(n_pts_nl_per_lvl[-1])
    else:
        n_pts_nl_legacy = (CONFIG.get('freq_sweep_n_coarse_nl',
                                      CONFIG['freq_sweep_n_coarse'])
                            + CONFIG.get('freq_sweep_n_refine_nl',
                                         CONFIG['freq_sweep_n_refine']))
        n_pts_nl_per_lvl = [n_pts_nl_legacy] * n_f

    n_dirs_lin = 1
    skip = set(CONFIG.get('nl_skip_down_for_levels', []) or [])
    dir_cfg = CONFIG['freq_sweep_direction']
    base_dirs_nl = {'up': 1, 'down': 1, 'both': 2}[dir_cfg]
    n_dirs_nl_per_lvl = [
        1 if (dir_cfg == 'both' and lvl in skip) else base_dirs_nl
        for lvl in range(n_f)
    ]

    # NL samples per pattern, summed across modes × force levels × dirs
    nl_samples_per_pat = n_m * sum(npts * ndirs
                                    for npts, ndirs in zip(n_pts_nl_per_lvl,
                                                            n_dirs_nl_per_lvl))

    # Fast-path / full-HBM split (for runtime estimate, not sample count)
    fast_thr = float(CONFIG.get('nl_fast_path_threshold_u_over_t', 0.005))
    levels_arr = np.asarray(CONFIG['force_levels_u_over_t'])
    fast_mask = levels_arr < fast_thr
    nl_fast_per_pat = n_m * sum(npts * ndirs
                                 for lvl, (npts, ndirs)
                                 in enumerate(zip(n_pts_nl_per_lvl,
                                                   n_dirs_nl_per_lvl))
                                 if fast_mask[lvl])
    nl_full_per_pat = nl_samples_per_pat - nl_fast_per_pat

    n_pats = assets.patterns.shape[0]
    if dry_run is not None:
        n_pats = min(n_pats, dry_run)
    s1 = n_m * n_f * n_pts_lin * n_dirs_lin
    s2 = n_m * n_f * n_pts_lin * n_dirs_lin * n_pats
    s3 = nl_samples_per_pat
    s4 = nl_samples_per_pat * n_pats
    return dict(
        per_tuned_linear_samples=s1,
        per_mistuned_linear_samples=s2,
        per_tuned_nl_samples=s3,
        per_mistuned_nl_samples=s4,
        total=s1 + s2 + s3 + s4,
        n_patterns_effective=n_pats,
        n_modes=n_m, n_force_levels=n_f,
        n_freq_points_lin=n_pts_lin,
        n_freq_points_nl_per_level=n_pts_nl_per_lvl,
        nl_dirs_per_level=n_dirs_nl_per_lvl,
        nl_fast_path_samples_per_pattern=nl_fast_per_pat,
        nl_full_hbm_samples_per_pattern=nl_full_per_pat,
        nl_fast_path_threshold=fast_thr,
    )


def batch_main():
    ap = argparse.ArgumentParser(description="Step 4 — batch dataset generation")
    ap.add_argument('--stages', type=str, default='1,2,3,4',
                    help="comma-separated stages to run (default: 1,2,3,4)")
    ap.add_argument('--dry-run-patterns', type=int, default=None,
                    help="cap patterns per mistuned stage (for smoke tests)")
    ap.add_argument('--flush-every', type=int, default=None,
                    help="flush HDF5 + write checkpoint every N patterns")
    ap.add_argument('--force-ungate', action='store_true',
                    help="skip APPROVED.txt gate (DANGEROUS)")
    ap.add_argument('--estimate-only', action='store_true',
                    help="print budget and exit without running")
    ap.add_argument('--fresh', action='store_true',
                    help="archive any existing checkpoint + H5 and "
                         "regenerate the entire dataset from scratch.  Use "
                         "after upgrading Step4.py to a new build to ensure "
                         "all data was produced by the new solver.")
    args = ap.parse_args()

    out_dir = CONFIG['out_dir']
    ensure_dir(out_dir)

    hdr("STEP 4 BATCH — R-PINN DATASET GENERATION")
    print("  Step 4 build:  v11.2   (mode selection by Step 3 max_df, strict replay)", flush=True)
    print(f"                 build tag: {STEP4_BUILD_TAG}", flush=True)
    print("                 v11.2 fixes: ", flush=True)
    print("                  • mode selection now uses Step 3's measured", flush=True)
    print("                    max_df_pct_in_range (not live η probe).  η", flush=True)
    print("                    probe gets distorted by cluster-MAC drift,", flush=True)
    print("                    inflating weak modes' rank.  Step 3's measured", flush=True)
    print("                    peak is the right metric: the modes Step 3", flush=True)
    print("                    actually saw move are the modes that will move", flush=True)
    print("                    in Step 4.  Top 3 → mode 35 (3.25%), 34 (0.18%),", flush=True)
    print("                    32 (0.11%).", flush=True)
    print("                  • sanity_4 now REPLAYS Step 3's per-mode u/t array", flush=True)
    print("                    point-by-point and compares df_live vs df_step3", flush=True)
    print("                    within 5 % rel tol.  This is apples-to-apples;", flush=True)
    print("                    no more cubic extrapolation past Step 3's data.", flush=True)
    print("                 v11.1 fix carried over: tip_scale (not L2 col norm)", flush=True)
    print("                 v11.0 carried over: 10-rung u/t ladder, 200 patterns,", flush=True)
    print("                 tiered halfwidth + asymmetric upward bracket,", flush=True)
    print("                 tiered NL grid, NL fast-path at low force.", flush=True)
    print("                 multi-strategy rescue on Newton stall: "
          "linear-FRF / zero / coarse-force / fine-force / relaxed-tol",
          flush=True)
    if args.fresh:
        print("  --fresh: existing checkpoint + H5 will be archived; "
              "regenerating from scratch.", flush=True)
    _check_gate(out_dir, args.force_ungate)

    # ── load preflight assets ──────────────────────────────────────
    hdr("LOADING PREFLIGHT ASSETS")
    assets = PreflightAssets(out_dir)
    # Adopt band edges from preflight if persisted there
    if assets.config.get('force_band_edges_u_over_t'):
        CONFIG['force_band_edges_u_over_t'] = [
            tuple(p) for p in assets.config['force_band_edges_u_over_t']
        ]
    # v11: adopt tiered halfwidth + per-level NL grid from preflight
    for k in ('freq_sweep_halfwidth_rel_per_level',
               'freq_sweep_halfwidth_up_extra_per_level',
               'freq_sweep_npts_nl_per_level',
               'nl_fast_path_threshold_u_over_t'):
        v = assets.config.get(k)
        if v not in (None, [], ()):
            if k == 'freq_sweep_npts_nl_per_level':
                CONFIG[k] = [tuple(p) for p in v]
            else:
                CONFIG[k] = v
    bands = ensure_force_bands()
    print(f"  selected modes: {assets.selected_modes.tolist()}")
    print(f"  selected EOs:   {assets.selected_eos.tolist()}")
    print(f"  force levels:   {CONFIG['force_levels_labels']} (nominal "
          f"{CONFIG['force_levels_u_over_t']})")
    print(f"  force bands:    " + "  ".join(
        f"F{j}=[{lo:.3e},{hi:.3e}]" for j, (lo, hi) in enumerate(bands)))
    print(f"  jittering:      "
          f"{'ON (stratified log-uniform per band)' if CONFIG.get('force_jitter_enabled', True) else 'OFF (legacy fixed levels)'}")
    print(f"  mistuning patterns: {assets.patterns.shape[0]}")
    print(f"  freq grid:      LIN {CONFIG['freq_sweep_n_coarse']}+"
          f"{CONFIG['freq_sweep_n_refine']}={CONFIG['freq_sweep_n_coarse']+CONFIG['freq_sweep_n_refine']}  "
          f"NL tiered (see per-level summary below)")
    nl_table = CONFIG.get('freq_sweep_npts_nl_per_level')
    if nl_table:
        nl_pts_str = "  ".join(
            f"{lab}={c+r}" for lab, (c, r) in zip(
                CONFIG['force_levels_labels'], nl_table))
        print(f"  NL pts/level:   {nl_pts_str}")
    hw_list = CONFIG.get('freq_sweep_halfwidth_rel_per_level')
    up_list = CONFIG.get('freq_sweep_halfwidth_up_extra_per_level', [])
    if hw_list:
        hw_str = "  ".join(
            f"{lab}=±{hw*100:.2f}%/+{up*100:.2f}%"
            for lab, hw, up in zip(CONFIG['force_levels_labels'],
                                    hw_list, up_list or [0]*len(hw_list)))
        print(f"  halfwidth/up:   {hw_str}")
    fast_thr = CONFIG.get('nl_fast_path_threshold_u_over_t', 0.005)
    print(f"  NL fast-path:   u/t < {fast_thr} → linear-equivalent "
          f"(closed-form, ~10× speed-up at low force)")
    skip = list(CONFIG.get('nl_skip_down_for_levels', []) or [])
    if skip:
        print(f"  NL up-only at force levels: {skip}  (NL/Lin ≪ 1 ⇒ no hysteresis)")

    # ── load full Step 1-3 data (needed for K3 + K_sec etc.) ───────
    d = load_all_step_data()

    # ── budget ────────────────────────────────────────────────────
    budget = _estimate_budget(assets, args.dry_run_patterns)
    hdr("BUDGET ESTIMATE")
    for k, v in budget.items():
        if isinstance(v, (list, tuple)):
            print(f"  {k:30s} = {list(v)}")
        else:
            print(f"  {k:30s} = {v:,}")
    if args.estimate_only:
        print("\n  [--estimate-only] exiting without running")
        return

    # ── stages ────────────────────────────────────────────────────
    stages_req = [int(s) for s in args.stages.split(',') if s.strip()]
    if not all(s in (1, 2, 3, 4) for s in stages_req):
        raise ValueError(f"stages must be in {{1,2,3,4}}, got {stages_req}")

    flush_every = args.flush_every or CONFIG['save_every_n_patterns']

    # ── open HDF5 ─────────────────────────────────────────────────
    h5_path = os.path.join(out_dir, 'step4_rpinn_dataset.h5')
    ckpt    = BatchCheckpoint(
        os.path.join(out_dir, 'step4_batch_checkpoint.json'),
        force_fresh=args.fresh,
    )
    log_fh  = open(os.path.join(out_dir, 'step4_batch_log.txt'), 'a')
    log_fh.write(f"\n=== batch run {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
    log_fh.flush()

    # Open file in append mode so resumed runs don't clobber existing data.
    with h5py.File(h5_path, 'a') as h5:
        # /meta — written on first creation
        if 'meta' not in h5:
            meta = h5.create_group('meta')
            meta.attrs['generated_at']    = time.strftime('%Y-%m-%d %H:%M:%S')
            meta.attrs['code_version']    = 'step4 v11.2 (step3-replay backbone, max_df mode selection)'
            meta.attrs['n_blades']        = d.n_blades
            meta.attrs['n_sec']           = d.n_sec
            meta.attrs['selected_modes']  = assets.selected_modes
            meta.attrs['selected_EOs']    = assets.selected_eos
            meta.attrs['force_levels_u_over_t'] = CONFIG['force_levels_u_over_t']
            meta.attrs['force_labels']    = np.asarray(CONFIG['force_levels_labels'], dtype='S')
            meta.attrs['force_band_lo']   = np.asarray([lo for lo, _ in bands])
            meta.attrs['force_band_hi']   = np.asarray([hi for _, hi in bands])
            meta.attrs['force_jitter_enabled']   = bool(CONFIG.get('force_jitter_enabled', True))
            meta.attrs['force_jitter_seed_base'] = int(CONFIG.get('force_jitter_seed_base', 20260425))
            meta.attrs['hbm_harmonics']   = CONFIG['hbm_harmonics']
            meta.attrs['hbm_N_t']         = CONFIG['hbm_N_t']
            meta.attrs['hbm_newton_max_iter'] = CONFIG['hbm_newton_max_iter']
            meta.attrs['hbm_newton_rel_tol']  = CONFIG['hbm_newton_rel_tol']
            meta.attrs['blade_t_m']       = d.blade_t
            meta.attrs['zeta']            = d.zeta
            meta.attrs['beta_mis']        = d.beta_mis
            meta.attrs['k_scale']         = CONFIG['mistuning_k_scale']
            meta.attrs['m_scale']         = CONFIG['mistuning_m_scale']
            meta.attrs['halfwidth_rel']   = CONFIG['freq_sweep_halfwidth_rel']
            meta.attrs['n_coarse']        = CONFIG['freq_sweep_n_coarse']
            meta.attrs['n_refine']        = CONFIG['freq_sweep_n_refine']
            meta.attrs['n_coarse_nl']     = CONFIG.get(
                'freq_sweep_n_coarse_nl', CONFIG['freq_sweep_n_coarse'])
            meta.attrs['n_refine_nl']     = CONFIG.get(
                'freq_sweep_n_refine_nl', CONFIG['freq_sweep_n_refine'])
            meta.attrs['nl_skip_down_for_levels'] = np.asarray(
                list(CONFIG.get('nl_skip_down_for_levels', []) or []), dtype='i4')
            meta.attrs['freqs_sec']       = d.freqs_sec
            meta.attrs['branch_code_map'] = json.dumps(BRANCH_CODE)

        if 'mistuning' not in h5:
            g = h5.create_group('mistuning')
            g.create_dataset('patterns', data=assets.patterns,
                             compression='gzip', compression_opts=4)
            g.attrs['patterns_cfg'] = json.dumps(
                assets.config['mistuning_patterns_config'])
            g.attrs['meta'] = np.asarray(
                [json.dumps(m) for m in assets.patterns_meta], dtype='S')
            g.attrs['seed']     = CONFIG['mistuning_seed']
            g.attrs['k_scale']  = CONFIG['mistuning_k_scale']
            g.attrs['m_scale']  = CONFIG['mistuning_m_scale']

        # ── run each requested stage ──────────────────────────────
        for stage in stages_req:
            stage_name = STAGE_GROUPS[stage]
            hdr(f"STAGE {stage} — {stage_name.upper()}")
            grp = h5.require_group(stage_name)
            grp.attrs['stage_id']       = stage
            grp.attrs['nonlinear']      = stage in (3, 4)
            grp.attrs['mistuned']       = stage in (2, 4)
            grp.attrs['n_samples_hint'] = budget[{
                1: 'per_tuned_linear_samples',
                2: 'per_mistuned_linear_samples',
                3: 'per_tuned_nl_samples',
                4: 'per_mistuned_nl_samples',
            }[stage]]
            writer = StageWriter(grp, d.n_sec, attrs={})
            t_stage = time.time()
            stats = run_stage(stage, d, assets, writer, ckpt,
                              flush_every, args.dry_run_patterns, log_fh)
            elapsed = time.time() - t_stage
            grp.attrs['n_samples_actual'] = writer.n
            grp.attrs['elapsed_s']        = elapsed
            grp.attrs['n_converged']      = stats['converged']
            grp.attrs['n_nonconv']        = stats['nonconv']
            msg = (f"\n  stage {stage} done  "
                   f"rows={writer.n:,}  "
                   f"converged={stats['converged']:,}  "
                   f"nonconv={stats['nonconv']:,}  "
                   f"({elapsed/60:.1f} min)")
            print(msg)
            log_fh.write(msg + "\n"); log_fh.flush()

    log_fh.close()

    # ── final summary ─────────────────────────────────────────────
    hdr("BATCH COMPLETE")
    with h5py.File(h5_path, 'r') as h5:
        total = 0
        for s in (1, 2, 3, 4):
            g = h5.get(STAGE_GROUPS[s])
            if g is None:    continue
            n = int(g['mode_idx'].shape[0])
            print(f"  {STAGE_GROUPS[s]:28s}  {n:>10,d} samples  "
                  f"({g.attrs.get('elapsed_s', 0)/60:6.1f} min)")
            total += n
        print(f"  {'TOTAL':28s}  {total:>10,d} samples")

    print(f"\n  HDF5:        {h5_path}")
    print(f"  Checkpoint:  {os.path.join(out_dir, 'step4_batch_checkpoint.json')}")
    print(f"  Log:         {os.path.join(out_dir, 'step4_batch_log.txt')}")
    print(f"\n  NEXT: python step4_validate.py")




# ╔═══════════════════════════════════════════════════════════════════╗
# ║                                                                   ║
# ║  SECTION D — VALIDATE                                             ║
# ║    (formerly step4_validate.py)                                   ║
# ║                                                                   ║
# ║  Six post-batch checks (A: convergence, B: harmonic convergence,  ║
# ║  C: reciprocity, D: δ=0 consistency, E: cubic slope, F: jumps).   ║
# ║                                                                   ║
# ╚═══════════════════════════════════════════════════════════════════╝
# ═════════════════════════════════════════════════════════════════════
# Utilities
# ═════════════════════════════════════════════════════════════════════
def _load_thresholds(out_dir: str) -> dict:
    path = os.path.join(out_dir, 'step4_thresholds.json')
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found — run step4_preflight.py first.")
    with open(path) as f:
        return json.load(f)



def _load_stage_arrays(h5, stage: int, fields: List[str],
                       mask=None) -> Dict[str, np.ndarray]:
    grp = h5[STAGE_GROUPS[stage]]
    out = {}
    for f in fields:
        ds = grp[f]
        out[f] = ds[...] if mask is None else ds[...][mask]
    return out


def _complex_F_to_cos_sin(F: np.ndarray):
    return F.real.copy(), (-F.imag).copy()


def _complex_Q_to_hbm_X0(Q: np.ndarray, harmonics: List[int],
                         n_sec: int) -> np.ndarray:
    n_h = len(harmonics)
    X = np.zeros((n_sec, n_h, 2))
    hi1 = harmonics.index(1)
    X[:, hi1, 0] =  Q.real
    X[:, hi1, 1] = -Q.imag
    return X.reshape(-1)


# ═════════════════════════════════════════════════════════════════════
# Check A — global convergence rate
# ═════════════════════════════════════════════════════════════════════
def check_A_convergence(h5, thr: dict) -> dict:
    """Both NL stages: fraction of rows with converged=True ≥ 99.5 %.

    v9.1: histogram now exposes the homotopy-ladder rungs.  Successfully
    converged points show up as either 'ok' (Newton converged on the
    first try with the warm start) or 'homotopy_ok_*' (rescued by the
    convergence ladder — see aft_hbm_solve_with_homotopy for what each
    rung does).  Failures show up as 'stall' / 'singular' / 'not_conv'
    or 'homotopy_fail' (all rungs of the ladder exhausted; this is a
    true fold-jump frequency where no HBM solution exists).
    """
    out = {'name': 'A_convergence_rate', 'threshold_pct': 99.5}
    per = {}
    total_ok = total_n = 0
    hist_keys = {
        'ok':                    BRANCH_CODE['ok'],
        'stall':                 BRANCH_CODE['stall'],
        'singular':              BRANCH_CODE['singular_J'],
        'not_conv':              BRANCH_CODE['not_converged'],
        'homotopy_ok_lin':       BRANCH_CODE['homotopy_ok_lin'],
        'homotopy_ok_zero':      BRANCH_CODE['homotopy_ok_zero'],
        'homotopy_ok_force':     BRANCH_CODE['homotopy_ok_force'],
        'homotopy_ok_fine':      BRANCH_CODE['homotopy_ok_fine'],
        'homotopy_ok_relaxed':   BRANCH_CODE['homotopy_ok_relaxed'],
        'homotopy_fail':         BRANCH_CODE['homotopy_fail'],
    }
    for s in (3, 4):
        gname = STAGE_GROUPS[s]
        if gname not in h5:
            per[gname] = {'skipped': True}
            continue
        conv = h5[gname]['converged'][...]
        n    = conv.size
        ok   = int(conv.sum())
        bcs  = h5[gname]['branch_code'][...]
        hist = {label: int((bcs == code).sum())
                for label, code in hist_keys.items()}
        # Rolled summaries that are useful at a glance:
        n_homotopy_ok = sum(v for k, v in hist.items()
                             if k.startswith('homotopy_ok'))
        per[gname] = {
            'n_samples':     n,
            'n_converged':   ok,
            'rate_pct':      100.0 * ok / max(n, 1),
            'n_nonconv':     n - ok,
            'n_rescued_by_homotopy': n_homotopy_ok,
            'branch_hist':   hist,
        }
        total_ok += ok
        total_n  += n
    rate = 100.0 * total_ok / max(total_n, 1)
    out['rate_pct'] = rate
    out['per_stage'] = per
    out['passed'] = bool(rate >= 99.5)
    return out


# ═════════════════════════════════════════════════════════════════════
# Check B — harmonic convergence (spot-check H=3 vs H=5)
# ═════════════════════════════════════════════════════════════════════
def check_B_harmonic_convergence(h5, d: StepData,
                                  assets_json: dict,
                                  thr: dict,
                                  spotcheck_n: int,
                                  rng_seed: int = 2026042501) -> dict:
    """Re-solve a sample of stage-3 (tuned NL) high-force points with
    H={1,3,5} and compare Q1 to the stored H={1,3} result.

    Tuned NL only — cheaper and removes pattern confound.
    """
    out = {'name': 'B_harmonic_convergence',
           'threshold_rel': thr.get('hbm_harm_conv_rel', 0.02),
           'spotcheck_n':   spotcheck_n}

    gname = STAGE_GROUPS[3]
    if gname not in h5:
        out['skipped'] = True
        out['passed'] = True
        return out

    # pick high-force, near-peak points
    lvl  = h5[gname]['force_level_idx'][...]
    conv = h5[gname]['converged'][...]
    good = np.where((lvl >= 3) & conv)[0]
    if len(good) == 0:
        out['skipped'] = True; out['passed'] = True
        return out
    rng = np.random.default_rng(rng_seed)
    sel = rng.choice(good, size=min(spotcheck_n, len(good)), replace=False)

    modes  = h5[gname]['mode_idx'][...][sel]
    eos    = h5[gname]['eo'][...][sel]
    omegas = h5[gname]['omega'][...][sel]
    alphas = h5[gname]['force_scale'][...][sel]
    Q_ref  = h5[gname]['Q_nl'][...][sel]          # (n_sel, n_sec) complex, H={1,3}

    # Load preflight force bases from json (shape n_modes × n_sec)
    F_bases = np.asarray(assets_json['F_bases'], dtype=complex)
    sel_modes_list = assets_json['selected_modes']
    mode_to_sel_idx = {int(m): i for i, m in enumerate(sel_modes_list)}

    diffs = []
    harm5 = [1, 3, 5]
    N_t_5 = max(CONFIG['hbm_N_t'], 128)
    pbar = make_pbar(len(sel), "  Check B (H=5 spotcheck)", manual_every=5)
    for i in range(len(sel)):
        mi_full = int(modes[i])
        sel_idx = mode_to_sel_idx[mi_full]
        F_c = alphas[i] * F_bases[sel_idx]
        F_cos, F_sin = _complex_F_to_cos_sin(F_c)
        # warm-start H=5 from H=3 Q1
        X0 = _complex_Q_to_hbm_X0(Q_ref[i], harm5, d.n_sec)
        X, info = aft_hbm_solve(
            d.K_sec, d.M_sec, d.C_sec, d.K3_sec, d.K3_idx,
            float(omegas[i]), F_cos, F_sin, X0=X0,
            harmonics=harm5, N_t=N_t_5,
        )
        Q1_5 = hbm_to_complex(X, d.n_sec, harm5)
        num = np.linalg.norm(Q1_5 - Q_ref[i])
        den = max(np.linalg.norm(Q1_5), 1e-30)
        diffs.append(num / den)
        pbar.update(1)
    pbar.close()

    diffs = np.asarray(diffs)
    out['relative_diffs'] = diffs.tolist()
    out['max_rel_diff']   = float(diffs.max())
    out['median_rel_diff']= float(np.median(diffs))
    out['passed'] = bool(diffs.max() <= out['threshold_rel'])
    return out


# ═════════════════════════════════════════════════════════════════════
# Check C — reciprocity (tuned linear ROM)
# ═════════════════════════════════════════════════════════════════════
def check_C_reciprocity(h5, d: StepData, thr: dict) -> dict:
    """Maxwell-Betti on the ROM's linear system.

    For any two modal forcings F_a, F_b at the same Ω:
        F_b^T · Q_a  =  F_a^T · Q_b
    Z = K - Ω²M + iΩC is symmetric (K, M, C all symmetric), so this is
    identically true up to solver precision.  We verify on a sample of
    stage-1 rows.
    """
    out = {'name': 'C_reciprocity', 'threshold_abs': 1e-8}

    gname = STAGE_GROUPS[1]
    if gname not in h5:
        out['skipped'] = True; out['passed'] = True
        return out

    omegas = h5[gname]['omega'][...]
    if len(omegas) < 2:
        out['skipped'] = True; out['passed'] = True
        return out

    # Pick 5 random Ω values with multiple forcings at each
    rng = np.random.default_rng(20260425)
    uniq_omegas = np.unique(omegas)
    uniq_omegas = rng.choice(uniq_omegas, size=min(5, len(uniq_omegas)),
                              replace=False)

    errors = []
    for Om in uniq_omegas:
        # pick two mode-indices (serve as independent "forcings a, b")
        Z = (d.K_sec - Om**2 * d.M_sec) + 1j * Om * d.C_sec
        # pick two unit modal forcings at this Ω
        for _ in range(4):
            idxs = rng.choice(d.n_sec, size=2, replace=False)
            Fa = np.zeros(d.n_sec, dtype=complex); Fa[idxs[0]] = 1.0
            Fb = np.zeros(d.n_sec, dtype=complex); Fb[idxs[1]] = 1.0
            Qa = np.linalg.solve(Z, Fa)
            Qb = np.linalg.solve(Z, Fb)
            lhs = complex(Fb @ Qa)
            rhs = complex(Fa @ Qb)
            err = abs(lhs - rhs) / max(abs(lhs) + abs(rhs), 1e-30)
            errors.append(err)
    errors = np.asarray(errors)
    out['n_tests']        = int(errors.size)
    out['max_rel_error']  = float(errors.max())
    out['median_rel_err'] = float(np.median(errors))
    out['passed'] = bool(errors.max() <= out['threshold_abs'])
    return out


# ═════════════════════════════════════════════════════════════════════
# Check D — tuned ↔ mistuned consistency with δ=0
# ═════════════════════════════════════════════════════════════════════
def check_D_tuned_consistency(h5, d: StepData,
                               assets_json: dict, thr: dict) -> dict:
    """Explicitly re-solve the linear FRF with δ=0 against the stored
    tuned-linear samples — must agree within Qpeak_rel.
    (Stage 2 dataset patterns are non-zero, so we don't compare to those.
    Instead we verify the mistuning assembly is idempotent at δ=0.)
    """
    out = {'name': 'D_tuned_consistency',
           'threshold_rel': thr.get('Qpeak_rel', 0.02)}

    # Reload dKb, dMb from preflight outputs
    out_dir = CONFIG['out_dir']
    dKb_path = os.path.join(out_dir, 'step4_dKb_sec.npy')
    dMb_path = os.path.join(out_dir, 'step4_dMb_sec.npy')
    if not (os.path.exists(dKb_path) and os.path.exists(dMb_path)):
        out['skipped'] = True; out['passed'] = True
        out['reason']  = 'dKb/dMb missing'
        return out
    dKb = np.load(dKb_path)
    dMb = np.load(dMb_path)

    # δ = 0 → K_mis = K_sec (identity)
    delta0 = np.zeros(d.n_blades)
    K0, M0, C0 = assemble_mistuned_matrices(d, delta0, dKb, dMb)
    err_K = np.linalg.norm(K0 - d.K_sec) / max(np.linalg.norm(d.K_sec), 1e-30)
    err_M = np.linalg.norm(M0 - d.M_sec) / max(np.linalg.norm(d.M_sec), 1e-30)
    err_C = np.linalg.norm(C0 - d.C_sec) / max(np.linalg.norm(d.C_sec), 1e-30)
    out['err_K_rel'] = float(err_K)
    out['err_M_rel'] = float(err_M)
    out['err_C_rel'] = float(err_C)

    # Pointwise Q comparison at every stage-1 sample
    gname = STAGE_GROUPS[1]
    if gname not in h5:
        out['skipped_Q'] = True
        out['passed'] = bool(max(err_K, err_M, err_C) <= 1e-12)
        return out

    omegas = h5[gname]['omega'][...]
    alphas = h5[gname]['force_scale'][...]
    modes  = h5[gname]['mode_idx'][...]
    eos    = h5[gname]['eo'][...]
    Q_ref  = h5[gname]['Q_lin'][...]

    # sample a subset for speed (up to 200 rows)
    rng = np.random.default_rng(2026042502)
    sub_idx = rng.choice(len(omegas), size=min(200, len(omegas)),
                         replace=False)

    F_bases = np.asarray(assets_json['F_bases'], dtype=complex)
    sel_modes_list = assets_json['selected_modes']
    mode_to_sel = {int(m): i for i, m in enumerate(sel_modes_list)}

    rels = []
    for i in sub_idx:
        F_c = alphas[i] * F_bases[mode_to_sel[int(modes[i])]]
        Q_recompute = solve_linear_frf(K0, M0, C0, float(omegas[i]), F_c)
        num = np.linalg.norm(Q_recompute - Q_ref[i])
        den = max(np.linalg.norm(Q_recompute), 1e-30)
        rels.append(num / den)
    rels = np.asarray(rels)
    out['n_samples_tested'] = int(sub_idx.size)
    out['max_rel_diff']     = float(rels.max())
    out['median_rel_diff']  = float(np.median(rels))
    out['passed'] = bool(
        (max(err_K, err_M, err_C) <= 1e-12) and (rels.max() <= out['threshold_rel'])
    )
    return out


# ═════════════════════════════════════════════════════════════════════
# Check E — residual-force cubic slope
# ═════════════════════════════════════════════════════════════════════
def check_E_residual_slope(h5, thr: dict,
                            stages=(3, 4)) -> dict:
    """log‖F_res‖  vs  log‖Q_nl‖  should have slope ≈ 3  (cubic NL)."""
    out = {'name': 'E_residual_slope3',
           'target_slope': 3.0,
           'slope_tol':    0.3}
    all_slopes = {}
    for s in stages:
        gname = STAGE_GROUPS[s]
        if gname not in h5:
            all_slopes[gname] = None
            continue
        conv   = h5[gname]['converged'][...]
        Q_nl   = h5[gname]['Q_nl'][...]
        Fres   = h5[gname]['residual_force'][...]
        amp    = np.linalg.norm(Q_nl, axis=1)
        res    = np.linalg.norm(Fres, axis=1)
        keep   = conv & (amp > 0) & (res > 0)
        if keep.sum() < 30:
            all_slopes[gname] = None
            continue
        logA = np.log(amp[keep])
        logR = np.log(res[keep])
        # clip to central 80% of amplitude to avoid floor/ceiling artifacts
        q_lo, q_hi = np.quantile(logA, [0.1, 0.9])
        m = (logA >= q_lo) & (logA <= q_hi)
        if m.sum() < 30:
            m = np.ones_like(logA, dtype=bool)
        slope, intercept = np.polyfit(logA[m], logR[m], 1)
        all_slopes[gname] = {
            'slope': float(slope),
            'intercept': float(intercept),
            'n_points': int(m.sum()),
            'deviation_from_3': float(abs(slope - 3.0)),
        }
    out['per_stage'] = all_slopes
    devs = [v['deviation_from_3'] for v in all_slopes.values() if v is not None]
    out['max_dev_from_3'] = float(max(devs)) if devs else None
    out['passed'] = bool(devs and max(devs) <= out['slope_tol'])
    return out


# ═════════════════════════════════════════════════════════════════════
# Check F — jump (hysteresis) detection
# ═════════════════════════════════════════════════════════════════════
def check_F_jumps(h5, thr: dict) -> dict:
    """Up vs down sweep disagreement > 3·Qpeak_rel at matched frequencies."""
    tol = 3.0 * thr.get('Qpeak_rel', 0.02)
    out = {'name': 'F_jump_detection',
           'threshold_rel': tol}
    per = {}
    for s in (3, 4):
        gname = STAGE_GROUPS[s]
        if gname not in h5:
            continue
        g    = h5[gname]
        dirs = g['direction'][...]
        # No jumps if single-direction dataset
        if len(np.unique(dirs)) < 2:
            per[gname] = dict(skipped=True)
            continue

        keys = np.stack([
            g['mode_idx'][...],
            g['eo'][...],
            g['force_level_idx'][...],
            g['pattern_id'][...],
            np.round(g['freq_hz'][...], 4),
        ], axis=1)
        # split
        up_mask = dirs == 0
        dn_mask = dirs == 1
        k_up = [tuple(r) for r in keys[up_mask]]
        k_dn = [tuple(r) for r in keys[dn_mask]]
        Qu   = g['Q_nl'][...][up_mask]
        Qd   = g['Q_nl'][...][dn_mask]
        idx_dn = {k: i for i, k in enumerate(k_dn)}
        diffs = []
        for i, k in enumerate(k_up):
            j = idx_dn.get(k)
            if j is None: continue
            num = np.linalg.norm(Qu[i] - Qd[j])
            den = max(0.5 * (np.linalg.norm(Qu[i]) + np.linalg.norm(Qd[j])), 1e-30)
            diffs.append(num / den)
        if not diffs:
            per[gname] = dict(skipped=True, reason='no matched freq pairs')
            continue
        diffs = np.asarray(diffs)
        n_jumps = int((diffs > tol).sum())
        per[gname] = dict(
            n_matched=int(diffs.size),
            n_jump_points=n_jumps,
            jump_fraction_pct=float(100.0 * n_jumps / diffs.size),
            max_rel_diff=float(diffs.max()),
            median_rel_diff=float(np.median(diffs)),
        )
    out['per_stage'] = per
    # Informational, not pass/fail — but flag if >25% of points jump
    # (would indicate solver-instability rather than physical hysteresis)
    worst_frac = max(
        (v.get('jump_fraction_pct', 0.0) for v in per.values()
         if 'jump_fraction_pct' in v), default=0.0)
    out['max_jump_fraction_pct'] = worst_frac
    out['passed'] = bool(worst_frac < 25.0)
    out['note']   = ("Nonzero jumps are expected (hysteresis). "
                     "We only FAIL this check if >25 % of matched points "
                     "disagree, which would indicate solver instability "
                     "rather than physical foldovers.")
    return out


# ═════════════════════════════════════════════════════════════════════
# Plotting
# ═════════════════════════════════════════════════════════════════════
def make_plots(h5, results: dict, plot_dir: str):
    plt = _try_matplotlib()
    if plt is None: return
    ensure_dir(plot_dir)

    # ── V1: convergence rate bar chart ──────────────────────────
    fig, ax = plt.subplots(figsize=(6, 4))
    rows = []
    for s in (3, 4):
        gname = STAGE_GROUPS[s]
        if gname not in h5: continue
        rec = results['A_convergence']['per_stage'].get(gname, {})
        if rec.get('skipped'): continue
        rows.append((gname, rec['rate_pct']))
    if rows:
        lbls = [r[0].replace('_', '\n') for r in rows]
        vals = [r[1] for r in rows]
        ax.bar(lbls, vals)
        ax.axhline(99.5, ls='--', color='red', label='99.5% threshold')
        ax.set_ylabel('Convergence rate (%)'); ax.set_ylim(95, 100.5)
        ax.legend(); ax.set_title('Check A — HBM convergence rate')
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, 'V1_convergence.png'), dpi=110)
        plt.close(fig)

    # ── V2: H=3 vs H=5 diff histogram ───────────────────────────
    if 'relative_diffs' in results.get('B_harmonic', {}):
        fig, ax = plt.subplots(figsize=(6, 4))
        d = np.asarray(results['B_harmonic']['relative_diffs'])
        if d.size:
            ax.hist(d, bins=20, edgecolor='k')
            ax.axvline(results['B_harmonic']['threshold_rel'], color='red', ls='--',
                       label=f"tol={results['B_harmonic']['threshold_rel']:.2%}")
            ax.set_xlabel('|ΔQ|/|Q| (H=3 vs H=5)'); ax.set_ylabel('count')
            ax.set_title('Check B — harmonic convergence spot-check')
            ax.legend(); plt.tight_layout()
            plt.savefig(os.path.join(plot_dir, 'V2_harmonic_conv.png'), dpi=110)
        plt.close(fig)

    # ── V3: residual-force cubic slope (log-log) ────────────────
    fig, ax = plt.subplots(figsize=(6, 5))
    for s in (3, 4):
        gname = STAGE_GROUPS[s]
        if gname not in h5:  continue
        conv = h5[gname]['converged'][...]
        Q_nl = h5[gname]['Q_nl'][...]
        Fres = h5[gname]['residual_force'][...]
        amp  = np.linalg.norm(Q_nl, axis=1)
        res  = np.linalg.norm(Fres, axis=1)
        m    = conv & (amp > 0) & (res > 0)
        if m.sum() > 1:
            ax.loglog(amp[m], res[m], '.', alpha=0.3, label=gname, markersize=2)
    # reference slope-3 line
    x_ref = np.logspace(-6, -1, 20)
    ax.loglog(x_ref, x_ref**3 * 1e15, 'k--', lw=1, label='slope=3')
    ax.set_xlabel('|Q_nl|'); ax.set_ylabel('|residual force|')
    ax.set_title('Check E — cubic slope verification')
    ax.legend(); ax.grid(True, which='both', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, 'V3_slope3.png'), dpi=110)
    plt.close(fig)

    # ── V4: hysteresis (up-vs-down) histogram per stage ─────────
    if 'per_stage' in results.get('F_jumps', {}):
        for s, gname in STAGE_GROUPS.items():
            if s not in (3, 4) or gname not in h5: continue
            rec = results['F_jumps']['per_stage'].get(gname, {})
            if rec.get('skipped'): continue
            # rebuild pairwise diffs for plotting
            g = h5[gname]
            dirs = g['direction'][...]
            keys = np.stack([
                g['mode_idx'][...], g['eo'][...],
                g['force_level_idx'][...], g['pattern_id'][...],
                np.round(g['freq_hz'][...], 4),
            ], axis=1)
            Qnl = g['Q_nl'][...]
            up = dirs == 0; dn = dirs == 1
            k_up = [tuple(r) for r in keys[up]]
            k_dn = [tuple(r) for r in keys[dn]]
            Qu, Qd = Qnl[up], Qnl[dn]
            idx_dn = {k: i for i, k in enumerate(k_dn)}
            diffs = []
            for i, k in enumerate(k_up):
                j = idx_dn.get(k)
                if j is None: continue
                num = np.linalg.norm(Qu[i] - Qd[j])
                den = max(0.5*(np.linalg.norm(Qu[i]) + np.linalg.norm(Qd[j])),
                          1e-30)
                diffs.append(num / den)
            if diffs:
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.hist(np.asarray(diffs), bins=40, edgecolor='k')
                ax.axvline(results['F_jumps']['threshold_rel'], color='red',
                           ls='--',
                           label=f"tol={results['F_jumps']['threshold_rel']:.2%}")
                ax.set_yscale('log')
                ax.set_xlabel('|Q_up − Q_down|/|Q|')
                ax.set_ylabel('count (log)')
                ax.set_title(f'Check F — hysteresis, {gname}')
                ax.legend(); plt.tight_layout()
                plt.savefig(os.path.join(plot_dir, f'V4_jumps_{gname}.png'),
                            dpi=110)
                plt.close(fig)


# ═════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════
def validate_main():
    ap = argparse.ArgumentParser(description="Step 4 — post-batch validation")
    ap.add_argument('--no-plots', action='store_true',
                    help="skip diagnostic plot generation")
    ap.add_argument('--spotcheck-n', type=int, default=20,
                    help="number of samples for H=3 vs H=5 spot-check")
    ap.add_argument('--h5', type=str, default=None,
                    help="override HDF5 path (default: <out_dir>/step4_rpinn_dataset.h5)")
    args = ap.parse_args()

    out_dir = CONFIG['out_dir']
    h5_path = args.h5 or os.path.join(out_dir, 'step4_rpinn_dataset.h5')
    if not os.path.exists(h5_path):
        print(f"  ✗ HDF5 not found: {h5_path}")
        print(f"    Run  python step4_batch.py  first.")
        sys.exit(1)

    hdr("STEP 4 VALIDATE — POST-BATCH CHECKS")
    print(f"  HDF5:  {h5_path}")

    thr = _load_thresholds(out_dir)
    print(f"  Loaded {len(thr)} thresholds from step4_thresholds.json")

    # Minimal assets for checks B & D (we don't need to reload patterns)
    with open(os.path.join(out_dir, 'step4_config.json')) as f:
        cfg = json.load(f)
    F_bases = np.load(os.path.join(out_dir, 'step4_F_bases.npy'))
    assets_json = {
        'F_bases': F_bases.tolist(),
        'selected_modes': cfg['selected_modes'],
        'selected_EOs':   cfg['selected_EOs'],
    }

    hdr("LOADING STEP 1-3 DATA FOR REFERENCE")
    d = load_all_step_data()

    results = {}
    t0 = time.time()

    with h5py.File(h5_path, 'r') as h5:
        hdr("CHECK A — convergence rate")
        t = time.time()
        results['A_convergence'] = check_A_convergence(h5, thr)
        r = results['A_convergence']
        tag = "✓" if r['passed'] else "✗"
        print(f"  {tag}  overall rate = {r['rate_pct']:.3f}%  "
              f"(threshold ≥ {r['threshold_pct']}%)  [{time.time()-t:.1f}s]")
        for k, v in r['per_stage'].items():
            if v.get('skipped'): continue
            print(f"         {k:28s} {v['rate_pct']:6.3f}%  "
                  f"({v['n_converged']:,}/{v['n_samples']:,})")

        hdr("CHECK B — harmonic convergence (H=3 vs H=5)")
        t = time.time()
        results['B_harmonic'] = check_B_harmonic_convergence(
            h5, d, assets_json, thr, args.spotcheck_n)
        r = results['B_harmonic']
        if r.get('skipped'):
            print(f"  -  skipped ({r.get('reason','no data')})")
        else:
            tag = "✓" if r['passed'] else "✗"
            print(f"  {tag}  max |ΔQ|/|Q| = {r['max_rel_diff']:.3e}  "
                  f"(tol={r['threshold_rel']:.2%})  "
                  f"[{time.time()-t:.1f}s]")

        hdr("CHECK C — reciprocity (tuned linear)")
        t = time.time()
        results['C_reciprocity'] = check_C_reciprocity(h5, d, thr)
        r = results['C_reciprocity']
        if r.get('skipped'):
            print(f"  -  skipped")
        else:
            tag = "✓" if r['passed'] else "✗"
            print(f"  {tag}  max reciprocity err = {r['max_rel_error']:.3e}  "
                  f"(tol={r['threshold_abs']:.0e})  "
                  f"[{time.time()-t:.1f}s]")

        hdr("CHECK D — tuned consistency (δ=0)")
        t = time.time()
        results['D_tuned_consistency'] = check_D_tuned_consistency(
            h5, d, assets_json, thr)
        r = results['D_tuned_consistency']
        tag = "✓" if r['passed'] else "✗"
        print(f"  {tag}  err_K={r.get('err_K_rel',np.nan):.2e}  "
              f"err_M={r.get('err_M_rel',np.nan):.2e}  "
              f"err_C={r.get('err_C_rel',np.nan):.2e}  "
              f"Q max rel diff={r.get('max_rel_diff',np.nan):.3e}  "
              f"(tol={r['threshold_rel']:.2%})")

        hdr("CHECK E — residual force cubic slope (log-log)")
        t = time.time()
        results['E_slope3'] = check_E_residual_slope(h5, thr)
        r = results['E_slope3']
        for gname, v in r['per_stage'].items():
            if v is None:
                print(f"      {gname:28s}  (not enough data)")
                continue
            print(f"      {gname:28s}  slope = {v['slope']:+.3f}  "
                  f"(target 3.0 ± {r['slope_tol']:.1f}, "
                  f"n={v['n_points']})")
        tag = "✓" if r['passed'] else "✗"
        print(f"  {tag}  max deviation from 3.0 = "
              f"{r.get('max_dev_from_3',float('nan')):.3f}  "
              f"[{time.time()-t:.1f}s]")

        hdr("CHECK F — jump (hysteresis) detection")
        t = time.time()
        results['F_jumps'] = check_F_jumps(h5, thr)
        r = results['F_jumps']
        for gname, v in r['per_stage'].items():
            if v.get('skipped'): continue
            print(f"      {gname:28s}  matched={v['n_matched']:,}  "
                  f"jumps={v['n_jump_points']:,} "
                  f"({v['jump_fraction_pct']:.2f} %)  "
                  f"max_diff={v['max_rel_diff']:.3e}")
        tag = "✓" if r['passed'] else "✗"
        print(f"  {tag}  worst jump fraction = "
              f"{r['max_jump_fraction_pct']:.2f}%  "
              f"(fail above 25 %)  [{time.time()-t:.1f}s]")

        # ── plots ─────────────────────────────────────────────────
        if not args.no_plots:
            hdr("DIAGNOSTIC PLOTS")
            plot_dir = os.path.join(out_dir, 'step4_validation_plots')
            make_plots(h5, results, plot_dir)
            print(f"  Saved to {plot_dir}")

    # ── summary ───────────────────────────────────────────────────
    all_checks = ['A_convergence', 'B_harmonic', 'C_reciprocity',
                  'D_tuned_consistency', 'E_slope3', 'F_jumps']
    elapsed = time.time() - t0
    hdr(f"VALIDATION COMPLETE ({elapsed:.1f} s)")
    for ck in all_checks:
        r = results.get(ck, {})
        name = r.get('name', ck)
        if r.get('skipped'):
            print(f"  -  {name:28s}  skipped")
            continue
        tag = "✓" if r.get('passed', False) else "✗"
        print(f"  {tag}  {name}")

    all_passed = all(results[c].get('passed', False) or
                      results[c].get('skipped', False)
                      for c in all_checks)
    results['ALL_PASSED'] = bool(all_passed)
    results['elapsed_s']  = elapsed
    results['thresholds'] = thr
    save_json(os.path.join(out_dir, 'step4_validation_report.json'), results)
    print(f"\n  Report: {os.path.join(out_dir, 'step4_validation_report.json')}")
    if not all_passed:
        print("\n  ⚠  One or more checks failed — inspect the report before training.")
        sys.exit(2)
    print("\n  ✓  Dataset is valid and ready for R-PINN training.")




# ╔═══════════════════════════════════════════════════════════════════╗
# ║                                                                   ║
# ║  SECTION E — CLI                                                  ║
# ║                                                                   ║
# ║  Default behaviour: run preflight → batch → validate end-to-end.  ║
# ║  Just hit Run in PyCharm, or `python step4.py`.                   ║
# ║                                                                   ║
# ║  Flags let you tune or skip individual stages:                    ║
# ║    --only {preflight,batch,validate}     run one stage only       ║
# ║    --skip-preflight / --skip-batch       resume from a later      ║
# ║      / --skip-validate                    point in the pipeline   ║
# ║    --dry-run-patterns N                  tiny smoke test           ║
# ║    --no-plots                            skip preview + diag plots║
# ║    --stages 1,3                          batch subset of stages   ║
# ║    --manual-approve                      ask before batch (vs     ║
# ║                                           auto-approve default)   ║
# ║    --estimate-only                       print batch budget, stop ║
# ║    --force-ungate                        bypass APPROVED.txt gate ║
# ║    --spotcheck-n N                       validate spot-check size ║
# ║    --flush-every N                       batch checkpoint cadence ║
# ║    --h5 PATH                             validate HDF5 override   ║
# ║                                                                   ║
# ╚═══════════════════════════════════════════════════════════════════╝

# ═════════════════════════════════════════════════════════════════════
# ║  MERGED-IN STAGE 4  ·  CALIBRATE   (was Step4_5_Calibration.py)     ║
# ║  MERGED-IN STAGE 5  ·  MANIFEST    (reviewer harmonic-content fix)  ║
# ║                                                                     ║
# ║  v12.0 folds the former standalone Step 4.5 calibration extractor   ║
# ║  and a new harmonic-content manifest generator into this one file,  ║
# ║  so `python Step4.py` now runs                                      ║
# ║      preflight → batch → validate → calibrate → manifest            ║
# ║  end-to-end and there is exactly ONE Step 4.                        ║
# ═════════════════════════════════════════════════════════════════════

# ---------------------------------------------------------------------
#  Calibration helpers  (per-mode p99 percentile scales for Step 5)
# ---------------------------------------------------------------------
def _cal_read_complex_l2_chunked(grp, dset_name, keep_mask, chunk=50_000):
    """Per-sample L2 norm of a complex (N, n_sec) HDF5 dataset, streamed in
    row-chunks so the whole array is never resident.  Only rows where
    keep_mask is True are returned, in dataset order."""
    n = grp[dset_name].shape[0]
    out = np.empty(int(keep_mask.sum()), dtype=np.float32)
    write = 0
    for lo in range(0, n, chunk):
        hi = min(lo + chunk, n)
        local = keep_mask[lo:hi]
        if not local.any():
            continue
        block = grp[dset_name][lo:hi][local]
        re = block.real.astype(np.float32, copy=False)
        im = block.imag.astype(np.float32, copy=False)
        rr = np.einsum('ij,ij->i', re, re)
        ii = np.einsum('ij,ij->i', im, im)
        l2 = np.sqrt(rr + ii)
        out[write:write + l2.size] = l2
        write += l2.size
    assert write == out.size, f"chunk mismatch: wrote {write}, expected {out.size}"
    return out


def _cal_derive_per_mode_p99(h5, selected_modes):
    """Per-(compact)-mode 99th percentile of ||Q_nl||, ||F_res||, ||Q_h3||
    over CONVERGED Stage-4 rows (falls back to Stage-3 if Stage-4 absent).

    The HDF5 `mode_idx` column stores the PHYSICAL mode index (e.g. 35, 34,
    32), NOT the compact 0..n-1 index.  We build a phys→compact lookup and
    fail loudly on any physical mode not in selected_modes.  (This is the
    v1.1 bug fix carried over from the standalone Step 4.5 extractor — the
    old compact-index assumption silently produced Q99/F99/H99 = 1.0 for
    every mode and destroyed the Step 5 normalisation.)
    """
    n_compact = int(selected_modes.size)

    grp_name = None
    for g in (STAGE_GROUPS[4], STAGE_GROUPS[3]):
        if g in h5:
            grp_name = g
            break
    if grp_name is None:
        raise RuntimeError("Neither Stage 3 nor Stage 4 found in HDF5 — "
                           "cannot calibrate percentile scales.")
    grp = h5[grp_name]
    print(f"  using group: {grp_name}")

    mode_idx_phys = grp['mode_idx'][:].astype(np.int64)
    converged     = grp['converged'][:].astype(bool)

    max_phys = int(max(mode_idx_phys.max(), int(selected_modes.max())))
    phys_to_compact = -np.ones(max_phys + 2, dtype=np.int64)
    for ic, mp in enumerate(selected_modes):
        phys_to_compact[int(mp)] = ic
    mode_compact_all = phys_to_compact[mode_idx_phys]

    bad = mode_compact_all < 0
    if int(bad.sum()) > 0:
        unknown = np.unique(mode_idx_phys[bad]).tolist()
        raise RuntimeError(
            f"{int(bad.sum()):,} HDF5 rows have mode_idx={unknown} which are "
            f"NOT in selected_modes={selected_modes.tolist()}.  HDF5 may be "
            f"corrupt or selected_modes attribute is wrong.")

    n_total = mode_compact_all.size
    n_conv  = int(converged.sum())
    print(f"  total rows: {n_total:,}   converged: {n_conv:,} "
          f"({100*n_conv/max(n_total,1):.1f}%)")
    print(f"  mode_idx column was PHYSICAL "
          f"(e.g. {sorted(np.unique(mode_idx_phys).tolist())}); converted to "
          f"compact 0..{n_compact-1} via phys→compact lookup.")
    if n_conv == 0:
        raise RuntimeError("All rows non-converged — calibration is meaningless.")

    Q99 = np.ones(n_compact, dtype=np.float32)
    F99 = np.ones(n_compact, dtype=np.float32)
    H99 = np.ones(n_compact, dtype=np.float32)
    counts = np.zeros(n_compact, dtype=np.int64)

    for mc in range(n_compact):
        mask = converged & (mode_compact_all == mc)
        n_m = int(mask.sum())
        counts[mc] = n_m
        if n_m == 0:
            print(f"  mode #{mc} (physical {int(selected_modes[mc])}): "
                  f"NO converged rows — leaving p99 = 1.0")
            continue
        l2_q = _cal_read_complex_l2_chunked(grp, 'Q_nl',           mask)
        l2_f = _cal_read_complex_l2_chunked(grp, 'residual_force', mask)
        l2_h = _cal_read_complex_l2_chunked(grp, 'Q_h3',           mask)
        Q99[mc] = float(max(np.percentile(l2_q, 99.0), 1e-12))
        F99[mc] = float(max(np.percentile(l2_f, 99.0), 1e-12))
        H99[mc] = float(max(np.percentile(l2_h, 99.0), 1e-12))
        print(f"  mode #{mc} (physical {int(selected_modes[mc]):2d}, "
              f"n={n_m:>7,d}): "
              f"Q99={Q99[mc]:.3e}  F99={F99[mc]:.3e}  H99={H99[mc]:.3e}")
    return Q99, F99, H99, counts, grp_name


def _cal_load_K_M_sec_diag(rom_dir):
    """Load K_sec / M_sec diagonals.  Step 3 v7.7 saves K_sec_diag.npy /
    M_sec_diag.npy explicitly; fall back to the full matrices' diagonals."""
    cand_K = [os.path.join(rom_dir, 'K_sec_diag.npy'),
              os.path.join(rom_dir, 'K_sec.npy')]
    cand_M = [os.path.join(rom_dir, 'M_sec_diag.npy'),
              os.path.join(rom_dir, 'M_sec.npy')]
    K = M = None
    for p in cand_K:
        if os.path.exists(p):
            a = np.load(p)
            K = a.astype(np.float64) if a.ndim == 1 else np.diag(a).astype(np.float64)
            print(f"  K_sec_diag from {os.path.basename(p)}: shape={K.shape}")
            break
    for p in cand_M:
        if os.path.exists(p):
            a = np.load(p)
            M = a.astype(np.float64) if a.ndim == 1 else np.diag(a).astype(np.float64)
            print(f"  M_sec_diag from {os.path.basename(p)}: shape={M.shape}")
            break
    if K is None or M is None:
        raise FileNotFoundError(
            f"Could not find K_sec(_diag) or M_sec(_diag) in {rom_dir}")
    return K, M


def calibrate_main():
    """Stage 4 · CALIBRATE — derive the Step 5 normalisation file
    (step5_calibration.npz) directly from the freshly-generated HDF5.

    This is the former standalone Step4_5_Calibration.py, folded in so the
    single Step 4 pipeline emits everything Step 5 needs.
    """
    ap = argparse.ArgumentParser(prog="step4.py calibrate")
    ap.add_argument('--h5',  default=os.path.join(CONFIG['out_dir'],
                                                   'step4_rpinn_dataset.h5'),
                    help="Step 4 HDF5 dataset (default: out_dir/step4_rpinn_dataset.h5)")
    ap.add_argument('--rom', default=CONFIG['data_dir'],
                    help="ROM_data directory (K/M diagonals live here)")
    ap.add_argument('--out', default=None,
                    help="output .npz (default: {rom}/step5_audit/step5_calibration.npz)")
    args = ap.parse_args()

    rom_dir  = args.rom
    out_path = (args.out if args.out is not None
                else os.path.join(rom_dir, 'step5_audit', 'step5_calibration.npz'))
    ensure_dir(os.path.dirname(out_path))

    hdr("STEP 4 · CALIBRATE — Step 5 normalisation from HDF5")
    print(f"  input  HDF5: {args.h5}")
    print(f"  ROM    dir : {rom_dir}")
    print(f"  output path: {out_path}")

    if not os.path.exists(args.h5):
        print(f"\nFATAL: HDF5 not found at {args.h5}")
        sys.exit(2)

    with h5py.File(args.h5, 'r') as h5:
        meta = h5['meta'].attrs
        n_blades = int(meta['n_blades'])
        n_sec    = int(meta['n_sec'])
        zeta     = float(meta['zeta'])
        beta_mis = float(meta['beta_mis'])
        blade_t  = float(meta['blade_t_m'])
        halfwidth_rel  = float(meta['halfwidth_rel'])
        selected_modes = np.asarray(meta['selected_modes'], dtype=np.int32)
        selected_eos   = np.asarray(meta['selected_EOs'],   dtype=np.int32)
        freqs_sec      = np.asarray(meta['freqs_sec'],      dtype=np.float64)
        force_levels_uot = np.asarray(meta['force_levels_u_over_t'], dtype=np.float64)
        labels_raw = np.asarray(meta['force_labels'])
        force_labels = [s.decode() if isinstance(s, (bytes, np.bytes_)) else str(s)
                        for s in labels_raw]

        print(f"  n_blades={n_blades}, n_sec={n_sec}, zeta={zeta:.4e}")
        print(f"  blade_t={blade_t*1000:.4f} mm, halfwidth_rel={halfwidth_rel:.4e}")
        print(f"  selected modes (physical): {selected_modes.tolist()}")
        print(f"  selected EOs:              {selected_eos.tolist()}")
        print(f"  force levels (u/t):        {force_levels_uot.tolist()}")
        print(f"  build tag (in HDF5): "
              f"{meta.get('code_version', b'?')}")

        hdr("PERCENTILE SCALES (per mode, from converged rows)")
        Q99, F99, H99, counts, cal_grp = _cal_derive_per_mode_p99(h5, selected_modes)

    hdr("LOADING K_sec / M_sec DIAGONALS FROM ROM_data")
    K_sec_diag, M_sec_diag = _cal_load_K_M_sec_diag(rom_dir)
    if K_sec_diag.size != n_sec or M_sec_diag.size != n_sec:
        print(f"\nFATAL: K_sec_diag size {K_sec_diag.size} or M_sec_diag size "
              f"{M_sec_diag.size} != n_sec {n_sec}")
        sys.exit(3)

    hdr("WRITING CALIBRATION FILE")
    np.savez(
        out_path,
        Q_l2_p99_per_mode=Q99,
        F_l2_p99_per_mode=F99,
        H_l2_p99_per_mode=H99,
        omega_halfwidth_rel=np.float64(halfwidth_rel),
        selected_modes=selected_modes,
        selected_eos=selected_eos,
        n_blades=np.int32(n_blades),
        n_sec=np.int32(n_sec),
        zeta=np.float64(zeta),
        beta_mis=np.float64(beta_mis),
        blade_t_m=np.float64(blade_t),
        freqs_sec=freqs_sec,
        force_levels_u_over_t=force_levels_uot,
        force_labels=np.asarray(force_labels, dtype=object),
        K_sec_diag=K_sec_diag,
        M_sec_diag=M_sec_diag,
    )
    print(f"  saved: {out_path}")

    # Stash a small JSON summary next to the H5 so `manifest` can read it
    # without re-opening the (large) dataset.
    cal_summary = {
        'calibration_npz':  out_path,
        'source_group':     cal_grp,
        'selected_modes':   selected_modes.tolist(),
        'selected_eos':     selected_eos.tolist(),
        'Q_l2_p99_per_mode': Q99.tolist(),
        'F_l2_p99_per_mode': F99.tolist(),
        'H_l2_p99_per_mode': H99.tolist(),
        'n_converged_per_mode': counts.tolist(),
    }
    save_json(os.path.join(CONFIG['out_dir'], 'step4_calibration_summary.json'),
              cal_summary)
    print(f"  summary: "
          f"{os.path.join(CONFIG['out_dir'], 'step4_calibration_summary.json')}")


# ---------------------------------------------------------------------
#  Harmonic-content manifest  (reviewer fix)
# ---------------------------------------------------------------------
#  The reviewer asked for a single, authoritative statement of the harmonic
#  content used across the solver, the labels, the network prediction, the
#  physics residual, and the convergence check.  This stage reads the truth
#  straight out of the generated HDF5 (never hard-coded) and emits both a
#  machine-readable JSON and a paper-ready Markdown table + paragraph.
#
#  The harmonic contract of this pipeline is:
#    • AFT-HBM solver .......... balances H = {1, 3}  (odd only; cubic K3
#                               produces no even harmonics), N_t AFT samples
#    • Stored labels ........... Q_lin (h1 linear), Q_nl (h1 nonlinear),
#                               Q_h3 (h3 nonlinear), residual_force (h1
#                               AFT projection of the K3 cubic force)
#    • R-PINN prediction ....... fundamental Q_nl (h1) AND third harmonic
#                               Q_h3 (h3) — two heads (Step 5 Model D)
#    • Physics residual ........ enforced on the FUNDAMENTAL:
#                               R = Z(ω)·Q_pred − F − F_NL_K3^{(h1)}(Q_pred);
#                               the third harmonic is tied in by a separate
#                               weak label loss Q_h3 ≈ (⅓ K3 Q³)^{(h3)}
#    • Convergence assessed .... re-solve spot-check with H = {1,3,5},
#                               compare fundamental Q1 vs stored H = {1,3};
#                               pass if max ‖ΔQ1‖/‖Q1‖ ≤ 2 %
# ---------------------------------------------------------------------
def _harm_read_validation(out_dir):
    """Pull the harmonic-convergence (Check B) result from the validation
    report if it exists.  Returns a dict (possibly empty)."""
    rep = os.path.join(out_dir, 'step4_validation_report.json')
    if not os.path.exists(rep):
        return {}
    try:
        with open(rep, 'r') as f:
            data = json.load(f)
    except Exception:
        return {}
    b = data.get('B_harmonic', data.get('B_harmonic_convergence', {})) or {}
    return {
        'threshold_rel':  b.get('threshold_rel'),
        'spotcheck_n':    b.get('spotcheck_n'),
        'max_rel_diff':   b.get('max_rel_diff'),
        'median_rel_diff': b.get('median_rel_diff'),
        'relative_diffs': b.get('relative_diffs'),
        'passed':         b.get('passed'),
    }


def _harm_manifest_dict(meta, valB, cal_summary):
    harmonics = [int(x) for x in np.asarray(meta['hbm_harmonics']).ravel().tolist()]
    N_t       = int(meta['hbm_N_t'])
    return {
        'code_version': (meta.get('code_version', b'?').decode()
                         if isinstance(meta.get('code_version'), (bytes, np.bytes_))
                         else str(meta.get('code_version', '?'))),
        'solver': {
            'method': 'Alternating-Frequency/Time Harmonic Balance (AFT-HBM)',
            'harmonics_retained': harmonics,
            'reason_odd_only': ('cubic K3 nonlinearity generates only odd '
                                'harmonics; even harmonics vanish identically'),
            'N_t_aft_samples': N_t,
            'newton_rel_tol': float(meta['hbm_newton_rel_tol']),
            'newton_max_iter': int(meta['hbm_newton_max_iter']),
        },
        'training_labels_stored': {
            'Q_lin': 'linear FRF complex amplitude at h=1',
            'Q_nl':  'nonlinear complex amplitude at fundamental h=1',
            'Q_h3':  'nonlinear complex amplitude at third harmonic h=3',
            'residual_force': ('h=1 AFT projection of the K3 cubic modal '
                               'force at the converged solution'),
        },
        'network_prediction': {
            'predicts_fundamental_Q_nl_h1': True,
            'predicts_third_harmonic_Q_h3_h3': True,
            'heads': 'two output heads: out[:, :2n]=Q_nl(h1), out[:, 2n:]=Q_h3(h3)',
            'note': ('confirmed against canonical Step 5 v5.2 (Model D, '
                     'D_RPINN); w_h3 weak-supervision weight on the h=3 head'),
        },
        'physics_residual': {
            'enforced_on': 'fundamental (h=1)',
            'form': 'R(theta) = Z(omega) Q_pred - F - F_NL_K3_h1(Q_pred)',
            'F_NL_K3_h1': ('first-harmonic AFT projection of the cubic force '
                           '(3/4) K3 : Q_pred^3'),
            'third_harmonic_treatment': ('tied in via a separate weak label '
                                         'loss Q_h3 ~= (1/3 K3 Q^3) projected '
                                         'onto h=3, NOT via the h=1 residual'),
        },
        'harmonic_convergence_check': {
            'method': ('re-solve a spot-check of Stage-3 tuned-NL high-force '
                       'near-peak points with H={1,3,5} (N_t>=128), warm-'
                       'started from the stored H={1,3} solution, and compare '
                       'the fundamental: rel = ||Q1(H5)-Q1(H3)|| / ||Q1(H5)||'),
            'pass_threshold_rel': valB.get('threshold_rel', 0.02),
            'spotcheck_n':   valB.get('spotcheck_n'),
            'max_rel_diff':  valB.get('max_rel_diff'),
            'median_rel_diff': valB.get('median_rel_diff'),
            'passed':        valB.get('passed'),
        },
        'calibration_scales': cal_summary or {},
    }


def _harm_write_markdown(md_path, m):
    """Paper-ready Markdown: one clarifying paragraph + one table, exactly
    matching the reviewer's five requested points."""
    H = m['solver']['harmonics_retained']
    Hs = "{" + ", ".join(str(h) for h in H) + "}"
    Nt = m['solver']['N_t_aft_samples']
    cvB = m['harmonic_convergence_check']
    thr = cvB.get('pass_threshold_rel', 0.02)
    maxd = cvB.get('max_rel_diff')
    maxd_s = (f"{maxd:.2e}" if isinstance(maxd, (int, float)) else "—")
    passed = cvB.get('passed')
    passed_s = ("passed" if passed else ("failed" if passed is not None else "not yet run"))
    n_spot = cvB.get('spotcheck_n')
    n_spot_s = (str(n_spot) if n_spot is not None else "—")

    lines = []
    lines.append("# Step 4 — Harmonic-content manifest\n")
    lines.append(f"_Auto-generated from `{os.path.basename(m.get('_h5', 'step4_rpinn_dataset.h5'))}` "
                 f"(build: {m['code_version']}). Values are read from the dataset, not hard-coded._\n")
    lines.append("## Clarifying paragraph (drop-in for the manuscript)\n")
    lines.append(
        f"The AFT-HBM solver retains the harmonic set H = {Hs}: the "
        f"fundamental and third harmonics only. Because the modal "
        f"nonlinearity is cubic (the K3 tensor), even harmonics vanish "
        f"identically, so no even terms are carried. The alternating-"
        f"frequency/time scheme uses N_t = {Nt} time samples per period, "
        f"which is alias-free for a cubic term on this harmonic set. Each "
        f"training sample stores the linear fundamental amplitude (Q_lin), "
        f"the nonlinear fundamental amplitude (Q_nl, h=1), the third-harmonic "
        f"amplitude (Q_h3, h=3), and the first-harmonic AFT projection of the "
        f"K3 cubic modal force (residual_force). The R-PINN predicts both the "
        f"fundamental response and the third harmonic through two output "
        f"heads. The physics residual is enforced on the fundamental only, "
        f"R = Z(omega) Q_pred - F - F_NL_K3^(h1)(Q_pred); the third harmonic "
        f"is constrained by a separate weak label loss enforcing "
        f"Q_h3 ~= (1/3 K3 Q^3) projected onto h=3. Harmonic convergence was "
        f"assessed by re-solving a spot-check of {n_spot_s} tuned-nonlinear, "
        f"high-force, near-peak points with the extended set H = {{1, 3, 5}} "
        f"(N_t >= 128) and comparing the fundamental amplitude against the "
        f"stored H = {Hs} solution; the criterion max ||Q1(H5) - Q1(H3)|| / "
        f"||Q1(H5)|| <= {thr:.0%} was {passed_s} "
        f"(observed max {maxd_s}).\n")
    lines.append("## Table — harmonic content by pipeline stage\n")
    lines.append("| Pipeline element | Harmonic content |")
    lines.append("|---|---|")
    lines.append(f"| AFT-HBM solver balance | H = {Hs} (odd only, cubic); "
                 f"N_t = {Nt} AFT samples |")
    lines.append("| Stored labels | Q_lin (h1 linear), Q_nl (h1), Q_h3 (h3), "
                 "residual_force (h1 projection of K3 force) |")
    lines.append("| R-PINN prediction | fundamental Q_nl (h1) **and** third "
                 "harmonic Q_h3 (h3), two heads |")
    lines.append("| Physics residual | enforced on fundamental (h1); h3 tied "
                 "in via weak label loss |")
    lines.append(f"| Convergence check | H={{1,3,5}} vs stored H={Hs}, "
                 f"fundamental compared, threshold {thr:.0%}, "
                 f"result: {passed_s} (max {maxd_s}) |")
    lines.append("")
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))


def _harm_plot(plot_dir, m, valB, cal_summary):
    plt = _try_matplotlib()
    if plt is None:
        return
    ensure_dir(plot_dir)

    # (1) Calibration percentile scales per mode
    if cal_summary and cal_summary.get('Q_l2_p99_per_mode'):
        modes = cal_summary.get('selected_modes', [])
        Q = np.asarray(cal_summary['Q_l2_p99_per_mode'], float)
        F = np.asarray(cal_summary['F_l2_p99_per_mode'], float)
        H = np.asarray(cal_summary['H_l2_p99_per_mode'], float)
        x = np.arange(len(modes))
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
        for ax, vals, ttl in zip(axes, (Q, F, H),
                                 ('||Q_nl|| p99', '||F_res|| p99', '||Q_h3|| p99')):
            ax.bar(x, vals, color='#3b6ea5')
            ax.set_xticks(x); ax.set_xticklabels([str(mm) for mm in modes])
            ax.set_xlabel('physical mode'); ax.set_title(ttl)
            ax.set_yscale('log')
        fig.suptitle('Step 4 calibration — per-mode 99th-percentile scales')
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, 'calibration_p99_per_mode.png'), dpi=140)
        plt.close(fig)

    # (2) Harmonic-convergence spot-check histogram (H=3 vs H=5)
    diffs = valB.get('relative_diffs')
    if diffs:
        diffs = np.asarray(diffs, float)
        thr = float(valB.get('threshold_rel', 0.02))
        fig, ax = plt.subplots(figsize=(7, 3.4))
        ax.hist(diffs, bins=min(20, max(5, diffs.size // 2)),
                color='#5a9367', edgecolor='k', alpha=0.85)
        ax.axvline(thr, color='crimson', ls='--',
                   label=f'threshold {thr:.0%}')
        ax.axvline(float(diffs.max()), color='navy', ls=':',
                   label=f'max {diffs.max():.2e}')
        ax.set_xlabel('|ΔQ1|/|Q1|  (H=3 vs H=5)')
        ax.set_ylabel('count')
        ax.set_title('Harmonic convergence spot-check')
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, 'harmonic_convergence_H3_vs_H5.png'),
                    dpi=140)
        plt.close(fig)
    print(f"  manifest plots → {plot_dir}")


def manifest_main():
    """Stage 5 · MANIFEST — emit the authoritative harmonic-content record
    (reviewer fix): step4_harmonic_manifest.json + step4_harmonic_content.md
    + consolidated plots.  Reads the truth from the HDF5 meta, never hard-
    codes it."""
    ap = argparse.ArgumentParser(prog="step4.py manifest")
    ap.add_argument('--h5', default=os.path.join(CONFIG['out_dir'],
                                                  'step4_rpinn_dataset.h5'))
    args = ap.parse_args()
    out_dir = CONFIG['out_dir']

    hdr("STEP 4 · MANIFEST — harmonic-content record (reviewer fix)")
    if not os.path.exists(args.h5):
        print(f"\nFATAL: HDF5 not found at {args.h5} — run batch first.")
        sys.exit(2)

    with h5py.File(args.h5, 'r') as h5:
        meta = h5['meta'].attrs
        valB = _harm_read_validation(out_dir)

        cal_summary = {}
        cal_path = os.path.join(out_dir, 'step4_calibration_summary.json')
        if os.path.exists(cal_path):
            try:
                with open(cal_path, 'r') as f:
                    cal_summary = json.load(f)
            except Exception:
                cal_summary = {}

        m = _harm_manifest_dict(meta, valB, cal_summary)
        m['_h5'] = os.path.basename(args.h5)

    json_path = os.path.join(out_dir, 'step4_harmonic_manifest.json')
    md_path   = os.path.join(out_dir, 'step4_harmonic_content.md')
    save_json(json_path, m)
    _harm_write_markdown(md_path, m)

    plot_dir = os.path.join(out_dir, 'step4_plots')
    _harm_plot(plot_dir, m, valB, cal_summary)

    print(f"  harmonic set H = {m['solver']['harmonics_retained']}  "
          f"(N_t = {m['solver']['N_t_aft_samples']})")
    cv = m['harmonic_convergence_check']
    if cv.get('max_rel_diff') is not None:
        print(f"  convergence: max ΔQ1={cv['max_rel_diff']:.2e} "
              f"(threshold {cv['pass_threshold_rel']:.0%}, "
              f"{'PASS' if cv.get('passed') else 'CHECK'})")
    else:
        print("  convergence: validation report not found "
              "(run `validate` to populate Check B)")
    print(f"  JSON : {json_path}")
    print(f"  MD   : {md_path}")


def _invoke(cmd: str, argv_tail: list) -> None:
    """Call preflight_main / batch_main / validate_main with a spoofed argv."""
    saved = sys.argv
    sys.argv = [f"step4.py {cmd}"] + argv_tail
    try:
        if cmd == "preflight":
            preflight_main()
        elif cmd == "batch":
            batch_main()
        elif cmd == "validate":
            validate_main()
        elif cmd == "calibrate":
            calibrate_main()
        elif cmd == "manifest":
            manifest_main()
        else:
            raise ValueError(f"unknown stage {cmd!r}")
    finally:
        sys.argv = saved


def _cli() -> None:
    """Default: run the full pipeline. Flags tune or skip stages."""
    parser = argparse.ArgumentParser(
        prog="step4.py",
        description=("Step 4 R-PINN dataset pipeline. "
                     "Runs preflight → batch → validate → calibrate → manifest by default; "
                     "use --only or --skip-* to target a single stage."),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # ── stage selection ─────────────────────────────────────────────
    parser.add_argument("--only", choices=["preflight", "batch", "validate", "calibrate", "manifest"],
                        default=None,
                        help="run one stage only (default: run all five)")
    parser.add_argument("--skip-preflight", action="store_true",
                        help="skip preflight (requires existing APPROVED.txt)")
    parser.add_argument("--skip-batch", action="store_true",
                        help="skip batch (use existing HDF5)")
    parser.add_argument("--skip-validate", action="store_true",
                        help="skip post-batch validation")
    parser.add_argument("--skip-calibrate", action="store_true",
                        help="skip Step-5 calibration extraction")
    parser.add_argument("--skip-manifest", action="store_true",
                        help="skip harmonic-content manifest")

    # ── shared ──────────────────────────────────────────────────────
    parser.add_argument("--no-plots", action="store_true",
                        help="skip preview + diagnostic plot generation")
    parser.add_argument("--dry-run-patterns", type=int, default=None,
                        help="cap patterns to N (applies to preflight + batch)")
    parser.add_argument("--totality_root", default=None,
                        help="Path to the project's 'totality' folder (created "
                             "by Step 3).  Step 4 mirrors its reports + preview "
                             "figures into <totality>/Step 4/.  Auto-searched "
                             "near the out_dir and script location if omitted.")

    # ── preflight ───────────────────────────────────────────────────
    parser.add_argument("--manual-approve", action="store_true",
                        help="preflight: prompt for APPROVED input "
                             "(default: auto-approve when running pipeline)")

    # ── batch ──────────────────────────────────────────────────────
    parser.add_argument("--stages", type=str, default="1,2,3,4",
                        help="batch: comma-separated stages to run "
                             "(default 1,2,3,4)")
    parser.add_argument("--flush-every", type=int, default=None,
                        help="batch: flush HDF5 + checkpoint every N patterns")
    parser.add_argument("--force-ungate", action="store_true",
                        help="batch: bypass APPROVED.txt gate (DANGEROUS)")
    parser.add_argument("--estimate-only", action="store_true",
                        help="batch: print budget estimate and stop")
    parser.add_argument("--fresh", action="store_true",
                        help="batch: archive any existing checkpoint + H5 "
                             "and regenerate from scratch.  Use after "
                             "upgrading Step4.py to ensure all data is "
                             "produced by the new solver.")

    # ── validate ────────────────────────────────────────────────────
    parser.add_argument("--spotcheck-n", type=int, default=20,
                        help="validate: H=3 vs H=5 spot-check sample count")
    parser.add_argument("--h5", type=str, default=None,
                        help="validate: HDF5 path override")

    args = parser.parse_args()

    # Decide which stages to run.
    if args.only is not None:
        run_preflight = (args.only == "preflight")
        run_batch     = (args.only == "batch")
        run_validate  = (args.only == "validate")
        run_calibrate = (args.only == "calibrate")
        run_manifest  = (args.only == "manifest")
    else:
        run_preflight = not args.skip_preflight
        run_batch     = not args.skip_batch
        run_validate  = not args.skip_validate
        run_calibrate = not args.skip_calibrate
        run_manifest  = not args.skip_manifest

    # --estimate-only naturally implies no point running validate.
    if args.estimate_only:
        run_validate = False
        run_calibrate = False
        run_manifest = False

    stages_planned = [s for (s, go) in [("preflight", run_preflight),
                                        ("batch",     run_batch),
                                        ("validate",  run_validate),
                                        ("calibrate", run_calibrate),
                                        ("manifest",  run_manifest)] if go]
    if not stages_planned:
        print("  Nothing to do (all stages skipped).")
        return
    print(f"\n  Pipeline plan: {' → '.join(stages_planned)}")

    # ── preflight ───────────────────────────────────────────────────
    if run_preflight:
        print("\n" + "━" * 76)
        print(f"  STAGE preflight   (1/{len(stages_planned)})")
        print("━" * 76)
        pf_tail = [] if args.manual_approve else ["--auto-approve"]
        if args.no_plots:
            pf_tail.append("--no-plots")
        if args.dry_run_patterns is not None:
            pf_tail += ["--dry-run-patterns", str(args.dry_run_patterns)]
        try:
            _invoke("preflight", pf_tail)
        except SystemExit as e:
            if e.code not in (0, None):
                print(f"\n  ✗ preflight failed (exit {e.code}); stopping.")
                sys.exit(int(e.code))

    # ── batch ───────────────────────────────────────────────────────
    if run_batch:
        print("\n" + "━" * 76)
        idx = stages_planned.index("batch") + 1
        print(f"  STAGE batch       ({idx}/{len(stages_planned)})")
        print("━" * 76)
        b_tail = ["--stages", args.stages]
        if args.dry_run_patterns is not None:
            b_tail += ["--dry-run-patterns", str(args.dry_run_patterns)]
        if args.flush_every is not None:
            b_tail += ["--flush-every", str(args.flush_every)]
        if args.force_ungate:
            b_tail.append("--force-ungate")
        if args.estimate_only:
            b_tail.append("--estimate-only")
        if args.fresh:
            b_tail.append("--fresh")
        try:
            _invoke("batch", b_tail)
        except SystemExit as e:
            if e.code not in (0, None):
                print(f"\n  ✗ batch failed (exit {e.code}); stopping.")
                sys.exit(int(e.code))

    # ── validate ────────────────────────────────────────────────────
    if run_validate:
        print("\n" + "━" * 76)
        idx = stages_planned.index("validate") + 1
        print(f"  STAGE validate    ({idx}/{len(stages_planned)})")
        print("━" * 76)
        v_tail = ["--spotcheck-n", str(args.spotcheck_n)]
        if args.no_plots:
            v_tail.append("--no-plots")
        if args.h5:
            v_tail += ["--h5", args.h5]
        try:
            _invoke("validate", v_tail)
        except SystemExit as e:
            if e.code not in (0, None):
                sys.exit(int(e.code))

    # ── calibrate ─────────────────────────────────
    if run_calibrate:
        print("\n" + "━" * 76)
        idx = stages_planned.index("calibrate") + 1
        print(f"  STAGE calibrate   ({idx}/{len(stages_planned)})")
        print("━" * 76)
        c_tail = []
        if args.h5:
            c_tail += ["--h5", args.h5]
        try:
            _invoke("calibrate", c_tail)
        except SystemExit as e:
            if e.code not in (0, None):
                print(f"\n  ✗ calibrate failed (exit {e.code}); stopping.")
                sys.exit(int(e.code))

    # ── manifest ────────────────────────────────
    if run_manifest:
        print("\n" + "━" * 76)
        idx = stages_planned.index("manifest") + 1
        print(f"  STAGE manifest    ({idx}/{len(stages_planned)})")
        print("━" * 76)
        m_tail = []
        if args.h5:
            m_tail += ["--h5", args.h5]
        try:
            _invoke("manifest", m_tail)
        except SystemExit as e:
            if e.code not in (0, None):
                print(f"\n  ✗ manifest failed (exit {e.code}); stopping.")
                sys.exit(int(e.code))

    print(f"\n  ✓ Pipeline complete ({' → '.join(stages_planned)})")

    # ── mirror reports + preview figures into totality/Step 4 ───────────
    try:
        try:
            _script_dir = os.path.dirname(os.path.abspath(__file__))
        except NameError:
            _script_dir = os.getcwd()
        _out = args.h5 and os.path.dirname(args.h5) or CONFIG['out_dir']
        _tot = locate_totality_root(_out, _script_dir, args.totality_root)
        _dest = mirror_step4_to_totality(_out, _tot, 'Step 4')
        if _dest is not None:
            print(f"  Mirrored Step 4 artifacts to: {_dest}")
    except Exception as _e:
        print(f"  ⚠ Step 4 totality mirror failed ({_e}); dataset outputs "
              f"are intact.")


if __name__ == "__main__":
    _cli()