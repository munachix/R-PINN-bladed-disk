"""
STEP 5 v6.1 — R-PINN Training + FACTORIAL Ablation + Mechanical Analysis (5 models)
         MERGED single-file build: v5.2 trainer core + embedded post-hoc
         mechanical/nonlinearity analysis (former Step5Mechanical.py),
         run automatically after training into ./analysis/.
================================================================================
Trains up to five models on a 4-stage curriculum (Step 4 v11.2).

Models (shared FeatureBuilder + MLPCore backbone, identical size):
    A  — Plain MLP   : Q_nl = NN(features)                            data only
    B  — PINN        : Q_nl = NN(features)                            data + HBM-residual
    C  — R-PINN ★    : Q_nl = Q_lin + γ_k·g_{k,e}(α)·NN(features)   data + HBM-residual + linear-anchor
    D  — Residual MLP: Q_nl = Q_lin + γ_k·g_{k,e}(α)·NN(features)   data + linear-anchor  (NO physics)
    E  — R-PINN, no-curriculum : same architecture AND loss as C, but trained
                                 directly on the Stage-4 (mistuned-NL) set with
                                 no staged curriculum.

v6.2 changes vs v6.1  ★ SEQUENTIAL A…E MODEL LABELS ★
══════════════════════════════════════════════════════════════════════════════
The five models are now labelled sequentially A, B, C, D, E (no gap), with the
proposed R-PINN as C.  Roles are unchanged from v6.1; only the letters changed
(old D→C, old E→D, old F→E) so the ablation reads as one clean run of letters.

v6.1 changes vs v6.0  ★ ADDRESSES REVIEWER COMMENT #4 (ablation strengthening) ★
══════════════════════════════════════════════════════════════════════════════
The v6.0 ablation (A / B / D) confounded three ingredients of the proposed
method — the residual formulation (linear anchor), the physics-informed loss,
and the curriculum — into two comparisons (B−A and D−B).  A reviewer correctly
noted that this cannot isolate the individual contributions, and that the
narrative attributing the D>B gap mainly to the "residual anchor" is not
supported by the numbers (the D−B gap is typically SMALLER than the B−A gap,
i.e. the physics loss carries more of the improvement in that comparison).

v6.1 adds the two controls the reviewer asked for and turns the ablation into
a clean one-factor-at-a-time (OFAT) design:

    Factor                Isolating comparison        Both sides share
    ───────────────────   ─────────────────────────   ──────────────────────────
    Residual formulation  D − A  (ΔR², ΔMAPE)          data-only, NO physics
    Physics loss          C − D  (ΔR², ΔMAPE)          residual form + curriculum
    Curriculum            C − E  (ΔR², ΔMAPE)          identical architecture+loss

  • D (Residual MLP) is byte-for-byte the SAME network as C (it subclasses C
    with no architectural change); the ONLY difference is that its training
    loss omits the HBM physics residual (Trainer.use_phys = False for D).
    So D − A isolates the residual/linear-anchor inductive bias with physics
    held out, and C − D isolates the physics loss with the architecture held
    fixed.  No renaming tricks: D really has no physics term in its objective.

  • E (R-PINN, no-curriculum) is the SAME network AND the SAME objective as C
    (physics + anchor + residual-aux), but train_one_model routes it to train
    ONLY on Stage 4 with ratios={4:1.0} and gives it the SAME total step/time
    budget C spends across all four stages — so C − E isolates the *schedule*,
    not the model, the loss, or the compute.

  • write_ablation_table() now emits `ablation_factorial.csv` and an honest,
    data-driven interpretation block: it computes each factor's ΔR²/ΔMAPE from
    the actual Stage-4 test numbers and STATES which factor dominates rather
    than asserting a fixed story.  It also reports the two legacy (confounded)
    gaps B−A and C−B and flags when C−B < B−A so the text can no longer imply
    the residual anchor out-contributes the physics loss when it does not.

Earlier v5.2 fixes (BUG 11/12/13) and the A/B/C roles are preserved verbatim
below.

v5.2 changes vs v5.1  ★ FIXES THE PINN-WORSE-THAN-MLP REGRESSION ★
══════════════════════════════════════════════════════════════════
v5.1 reported a broken hierarchy on mistuned stages:
    Stage 2: D=0.980 / A=0.795 / B=0.761  ← B worse than the plain MLP
    Stage 4: D=0.972 / A=0.768 / B=0.749  ← B worse than the plain MLP
This contradicts the central claim of the work and would be flagged by any
reviewer.  Three bugs were responsible:

  BUG 11 (CRITICAL)  physics_residual_loss F_p99 normaliser uses the WRONG
                     physical quantity.  Step4_5 reads F_p99 from HDF5's
                     `residual_force` column, which Step 4 line 1681
                     documents as the *cubic K3 nonlinear force* G_NL, not
                     the linear forcing F = Z·Q_lin.  The two scales
                     differ by 30× at resonance and ~7000× off-resonance,
                     so the physics loss was over-weighted by 1–4 orders
                     of magnitude.  pinn_loss_softcap saturated the loss
                     but couldn't fix the gradient direction, leaving B in
                     a wrong-physics local minimum.
                     FIX: replace F_p99 normaliser with per-row L2-relative
                     denominator max(‖F‖, ‖Z·Q_pred‖) computed inside the
                     loss.  No external calibration constant needed.

  BUG 12  (FAIRNESS)  In v5.1 B's `use_qlin_shape=True` appended only
                      log10|Q_lin| (50 numbers) to the feature vector;
                      phase information was silently dropped.  D embeds
                      the full complex Q_lin (real+imag) structurally in
                      its prediction — so the comparison was unfair.
                      FIX: FeatureBuilder.qlin_mode='reim_norm' for B —
                      the full normalised complex Q_lin (100 numbers).

  BUG 13  (CLEAN-UP)   B fires physics on linear stage 2 in v5.1
                      (phys_stage_threshold_B=2).  On Stage 2, K3 = 0 and
                      the residual is Z·(Q_pred − Q_lin), which the data
                      loss already pulls to zero.  Lin-phys adds noise
                      with no benefit.
                      FIX: phys_stage_threshold_B=3 — B applies physics
                      on stages 3 and 4 only, matching D's `is_nl` rule.

Earlier bugs preserved for context:
  BUG 6 — dissipative normaliser was numerically dead (moot after removal)
  BUG 7 — gate_a/gate_b now (n_modes, n_eos) — per mode-EO combination
  BUG 8 — A gets no Q_lin feature; B gets full complex (v5.2); D structural
  BUG 9 — residual_aux_loss target corrected by γ·g factor
  BUG 10 — PINN B fires linear physics from stage 2 onward (REVERTED v5.2)

Author: PINN-GMLD Framework — Step 5 v5.2
================================================================================
"""
from __future__ import annotations

import argparse
import atexit
import contextlib
import gc
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import h5py
except ImportError:
    print("FATAL: h5py required. pip install h5py"); sys.exit(1)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    print("FATAL: torch required. pip install torch"); sys.exit(1)

try:
    from tqdm.auto import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    class tqdm:                                        # minimal fallback
        def __init__(self, iterable=None, total=None, desc='', leave=True, **kw):
            self.it = iterable; self.total = total; self.desc = desc; self.n = 0
        def __iter__(self):
            for x in self.it:
                yield x; self.n += 1
        def update(self, k=1): self.n += k
        def set_postfix_str(self, s): pass
        def set_postfix(self, **kw): pass
        def close(self): pass
        def __enter__(self): return self
        def __exit__(self, *a): self.close()


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  CONFIG                                                                   ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
_ROM_DIR = os.environ.get('RPINN_ROM_DATA_DIR', r'F:\Ansys PINN\ROM_data')
DEFAULT_H5_PATH  = os.path.join(_ROM_DIR, 'step4', 'step4_rpinn_dataset.h5')
DEFAULT_CAL_PATH = os.path.join(_ROM_DIR, 'step5_audit', 'step5_calibration.npz')
DEFAULT_OUT_DIR  = os.path.join(_ROM_DIR, 'step5_rpinn')

CFG: Dict[str, Any] = dict(
    seed = 20260505,
    dtype_np = np.float32,

    # ── Train / val / test split (by pattern_id, so no leakage) ──────────────
    split_train_frac = 0.80,
    split_val_frac   = 0.10,
    split_test_frac  = 0.10,

    # ── Blind-spot u/t bands (carved from TRAIN, scored separately) ──────────
    blind_spots = [
        ('BS1_onset', 4.0e-4, 8.0e-4),    # L4-L5 (bend onset)
        ('BS2_deep',  1.4e-3, 2.0e-3),    # L8-L10 (deep bend)
    ],

    # ── Architecture (shared by all 4 models) ────────────────────────────────
    width = 256, depth = 3,
    mode_emb_dim = 16, eo_emb_dim = 8,
    delta_enc_dim = 32,
    # v5.2 BUG 12 fix: qlin_feature_mode is now PER MODEL.  Three modes:
    #   'none'      : do NOT append Q_lin info to features (A's baseline)
    #   'log_mag'   : append log10|Q_lin| only — the v5.1 path; phase dropped
    #   'reim_norm' : append the full normalised complex Q_lin (real|imag) — fair
    #
    # In v5.1 we used 'log_mag' for B, which silently dropped phase information.
    # That handicapped the PINN baseline relative to D (which embeds Q_lin
    # real+imag structurally).  v5.2 gives B the full complex Q_lin, so the
    # ablation cleanly isolates the structural inductive bias of D.
    qlin_feature_mode    = 'none',       # default / used by A
    qlin_feature_mode_B  = 'reim_norm',  # PINN (B): full complex Q_lin
    qlin_feature_mode_C  = 'none',       # R-PINN (C) embeds Q_lin structurally
    qlin_feature_mode_D  = 'none',       # legacy alias (old D == new C)
    # Legacy aliases (kept so old saved bundles still load) — unused by v5.2.
    use_qlin_shape        = False,
    use_qlin_shape_B      = True,
    use_qlin_shape_D      = False,
    dropout = 0.05,
    dropout_A = 0.10,              # v4.0: higher dropout for MLP (prevents overfit on small test sets)

    # ── Training ─────────────────────────────────────────────────────────────
    batch_size = 4096,
    lr = 1e-3, weight_decay = 5e-5,
    grad_clip = 1.0,
    grad_clip_B = 0.5,
    cosine_min_lr_factor = 0.01,

    # Per-stage epoch caps (real stop = wall-clock + early-stop)
    epochs = dict(s1=200, s2=200, s3=200, s4=200),

    # Per-stage wall-clock budgets (seconds).  EQUAL across all models.
    time_budget = dict(s1=600, s2=3000, s3=1200, s4=3800),  # v3.4: s1 300→600, s3 600→1200, s4 3450→3800

    # Curriculum mixing
    curriculum_ratios = dict(
        s1 = {1: 1.0},
        s2 = {1: 0.30, 2: 0.70},
        s3 = {1: 0.15, 2: 0.30, 3: 0.55},
        s4 = {1: 0.20, 2: 0.25, 3: 0.20, 4: 0.35},
    ),

    # ── Loss weights ────────────────────────────────────────────────────────
    w_data       = 1.0,
    w_phys_init  = 0.0,
    w_phys_max   = 0.5,
    w_phys_max_B = 0.08,           # v4.0: 0.20→0.08 PINN is a regulariser, not the primary loss
    w_h3         = 0.05,
    w_anchor_init = 0.0,
    w_anchor_max  = 0.3,
    anchor_uot_threshold = 5e-5,   # v3.4: 1.5e-4 → 5e-5 (only L1)
    # v3.4: explicit auxiliary loss for residual models on linear stages
    w_residual_aux = 0.20,         # weight on direct-Q-prediction auxiliary head
    ramp_phys_epochs   = 15,       # physics ramp for D
    ramp_phys_epochs_B = 30,       # v4.0: slower ramp for PINN (B)
    data_warmup_epochs = 10,       # default data-only warmup (D)
    data_warmup_epochs_B = 25,     # v4.0: 25 epochs for PINN (strong data init before physics)
    pinn_loss_softcap  = 5.0,      # default for D
    pinn_loss_softcap_B = 2.0,     # v4.0: tighter cap for PINN prevents gradient spikes
    pinn_tuned_only_frac_B = 0.50, # v4.0: first 50%% of ramp → physics only on tuned rows for B
    # v5.2 BUG 13 fix: B applies physics on stages 3 and 4 ONLY (i.e. NL stages),
    # matching D's `phys_eligible = is_nl` rule.  In v5.1 B fired physics from
    # stage 2 (linear mistuned), but on a linear stage the K3 cubic force is
    # zero, so the residual is just Z·(Q_pred − Q_lin) — which the data loss
    # already drives to zero.  Lin-phys added training noise without benefit.
    phys_stage_threshold_B = 3,    # v5.2: was 2 in v5.1 (BUG 13)

    # ── Eval / early stop ────────────────────────────────────────────────────
    eval_every             = 1,
    eval_batch_size        = 4096,
    val_cap                = 20_000,
    # v3.4 — KEY FIX: long minimum-epoch floors prevent residual models (C/D)
    # from early-stopping at near-trivial val R² ≈ 1.0 on linear stages.
    # In v3.3 they early-stopped after 20 epochs, never actually fitting the
    # NN feature pathway, so they were unprepared for nonlinear stages.
    early_stop_patience    = 25,
    early_stop_patience_s1 = 30,
    early_stop_patience_s2 = 30,
    early_stop_patience_s3 = 40,   # v3.4: 30 → 40 (D's S3 needs more breathing room)
    early_stop_patience_s4 = 30,
    min_epochs_s1 = 60,            # v3.4 NEW: hard floor — train ≥60 ep on S1
    min_epochs_s2 = 60,            # v3.4 NEW
    min_epochs_s3 = 50,            # v3.4 NEW
    min_epochs_s4 = 40,            # v3.4 NEW
    early_stop_min_delta = 1e-4,   # v3.4: 1e-5 → 1e-4 (don't reset patience on noise)
    n_steps_per_epoch_max  = 300,

    # ── Misc ─────────────────────────────────────────────────────────────────
    save_predictions = True,
    save_ckpt        = True,
    pin_memory       = True,
    num_workers      = 0,
)

STAGE_NAMES = {1: 'tuned_linear', 2: 'mistuned_linear',
               3: 'tuned_nl',     4: 'mistuned_nl'}
STAGE_GROUPS = {1: 'stage1_tuned_linear', 2: 'stage2_mistuned_linear',
                3: 'stage3_tuned_nl',     4: 'stage4_mistuned_nl'}


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  LOGGING / UTILS                                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
class Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, s):
        for st in self.streams:
            try: st.write(s); st.flush()
            except Exception: pass
    def flush(self):
        for st in self.streams:
            try: st.flush()
            except Exception: pass


def hdr(s: str, ch='═', w=76) -> None:
    print(f"\n{ch*w}\n  {s}\n{ch*w}")

def sub(s: str) -> None:
    print(f"\n── {s} ──")

def fmt_time(sec: float) -> str:
    if sec < 60:    return f"{sec:.1f}s"
    if sec < 3600:  return f"{sec/60:.1f}min"
    return f"{sec/3600:.2f}h"

def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def _scrub(o):
    """Make a tree JSON-serialisable."""
    if isinstance(o, np.ndarray):       return o.tolist()
    if isinstance(o, (np.integer,)):    return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(o, (np.bool_,)):      return bool(o)
    if isinstance(o, dict):             return {str(k): _scrub(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):    return [_scrub(v) for v in o]
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)): return None
    return o


def locate_totality_root(out_dir, script_dir, explicit=None):
    """Resolve the project's 'totality' folder (created by Step 3) so Step 5
    can mirror its presentation artifacts into  <totality>/Step 5/ , matching
    the Step 3 / Step 6 convention.  Search order:
      1. an explicit path (used verbatim if it exists);
      2. a 'totality' dir found by walking up from out_dir;
      3. a 'totality' dir found by walking up from the script location.
    Returns a Path or None.
    """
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


def mirror_to_totality(out_dir, totality_root, step_label='Step 5'):
    """Copy Step 5's *presentation* artifacts (reports, ablation tables, split
    manifest, harmonic note, and the analysis/ figures) into
    <totality>/<step_label>/ .  The heavy training bundles / predictions stay on
    the scratch drive; only the reviewer-facing outputs are mirrored so every
    step's deliverables live together under 'totality'.
    """
    import shutil
    from pathlib import Path as _P
    if totality_root is None:
        print("  ⚠ totality root not found — skipping Step 5 mirror "
              "(pass --totality_root to enable).")
        return None
    dest = _P(totality_root) / step_label
    (dest / 'figures').mkdir(parents=True, exist_ok=True)
    (dest / 'data').mkdir(parents=True, exist_ok=True)
    out_dir = _P(out_dir)

    # 1) top-level report/table files
    top_files = [
        'step5_results.json', 'step5_summary.md', 'step5_split.json',
        'ablation_table.csv', 'ablation_factorial.csv', 'step5_logs.txt',
    ]
    n = 0
    for fn in top_files:
        src = out_dir / fn
        if src.exists():
            try:
                shutil.copy2(src, dest / fn); n += 1
            except Exception as e:
                print(f"    ⚠ could not copy {fn}: {e}")

    # 2) analysis/ tree (figures + notes) produced by the embedded mechanical step
    ana = out_dir / 'analysis'
    if ana.is_dir():
        for src in ana.rglob('*'):
            if src.is_dir():
                continue
            rel = src.relative_to(ana)
            sub_dest = (dest / 'figures' / rel) if src.suffix.lower() in (
                '.png', '.pdf', '.svg', '.jpg', '.jpeg') else (dest / rel)
            sub_dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copy2(src, sub_dest); n += 1
            except Exception as e:
                print(f"    ⚠ could not copy {rel}: {e}")

    print(f"  mirrored {n} Step 5 artifact(s) to {dest}")
    return dest


def _release_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  MEMMAP SCRATCH (for big stages)                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
_MMAP_DIRS: List[Path] = []

def _new_memmap_dir() -> Path:
    d = Path(tempfile.mkdtemp(prefix='step5_mmap_'))
    _MMAP_DIRS.append(d)
    return d

def _cleanup_memmap_dirs() -> None:
    for d in _MMAP_DIRS:
        try: shutil.rmtree(d, ignore_errors=True)
        except Exception: pass

atexit.register(_cleanup_memmap_dirs)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  DATASET LOADING                                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
@dataclass
class StageTensors:
    n: int = 0
    mode_idx:     torch.Tensor = None        # (N,) int64  compact
    eo_idx:       torch.Tensor = None        # (N,) int64  compact
    force_uot:    torch.Tensor = None        # (N,) float32
    log_uot_norm: torch.Tensor = None        # (N,) float32 — feature-engineered
    omega:        torch.Tensor = None        # (N,) float32
    omega_tilde:  torch.Tensor = None        # (N,) float32 — (ω-ω_lin)/(halfwidth*ω_lin)
    direction:    torch.Tensor = None        # (N,) float32 ∈ {-1,+1}
    pattern_id:   torch.Tensor = None        # (N,) int32 (-1 = tuned)
    delta:        torch.Tensor = None        # (N, 36) float32
    Q_lin:        torch.Tensor = None        # (N, 100) float32 [re|im]
    Q_nl:         torch.Tensor = None        # (N, 100) float32
    Q_h3:         torch.Tensor = None        # (N, 100) float32
    Fres:         torch.Tensor = None        # (N, 100) float32
    converged:    torch.Tensor = None        # (N,) bool
    in_blind1:    torch.Tensor = None        # (N,) bool — carved out from train
    in_blind2:    torch.Tensor = None        # (N,) bool — carved out from train
    train_idx:    torch.Tensor = None        # all indices used at training time
    val_idx:      torch.Tensor = None
    test_idx:     torch.Tensor = None
    blind1_idx:   torch.Tensor = None        # held-out blind-spot 1
    blind2_idx:   torch.Tensor = None        # held-out blind-spot 2
    failed_idx:   torch.Tensor = None        # held-out non-converged rows
    _mmap_keep: List[Any] = field(default_factory=list)


def _read_complex_to_reim_chunked(grp: h5py.Group, name: str,
                                    out: np.ndarray, chunk: int = 50_000) -> None:
    """Read complex dataset, write [re|im] into pre-allocated out (N, 2*n_sec)."""
    n  = grp[name].shape[0]
    n_sec = grp[name].shape[1] if grp[name].ndim == 2 else 1
    for lo in range(0, n, chunk):
        hi = min(lo + chunk, n)
        block = grp[name][lo:hi]
        out[lo:hi, :n_sec] = block.real.astype(np.float32, copy=False)
        out[lo:hi, n_sec:] = block.imag.astype(np.float32, copy=False)


def _read_real_chunked(grp: h5py.Group, name: str,
                         out: np.ndarray, chunk: int = 100_000) -> None:
    n = grp[name].shape[0]
    for lo in range(0, n, chunk):
        hi = min(lo + chunk, n)
        out[lo:hi] = grp[name][lo:hi]


def _stratified_pattern_split(n_patterns: int, frac_train: float,
                                frac_val: float, seed: int
                                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random pattern-level split.  Tuned rows (pattern_id=-1) are split
    independently."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_patterns)
    n_tr = int(round(n_patterns * frac_train))
    n_va = int(round(n_patterns * frac_val))
    return (np.sort(perm[:n_tr]),
            np.sort(perm[n_tr:n_tr+n_va]),
            np.sort(perm[n_tr+n_va:]))


def load_dataset(h5_path: str, cal_path: str, cfg: Dict[str, Any]
                  ) -> Tuple[Dict[int, StageTensors], Dict[str, Any]]:
    hdr("LOAD STEP 4 HDF5 + STEP 4.5 CALIBRATION")

    # ── Preflight checks: catch bad HDF5 before doing 8 hours of training ──
    if not Path(h5_path).exists():
        raise FileNotFoundError(f"HDF5 not found: {h5_path}")
    if not Path(cal_path).exists():
        raise FileNotFoundError(
            f"Calibration not found: {cal_path}\n"
            f"  Run Step4_5_calibration.py first.")

    with h5py.File(h5_path, 'r') as h5_check:
        if 'meta' not in h5_check:
            raise RuntimeError(f"HDF5 has no /meta group — Step 4 didn't finish. "
                                f"Check {h5_path}.")
        cv = h5_check['meta'].attrs.get('code_version', b'<unknown>')
        if isinstance(cv, bytes): cv = cv.decode()
        print(f"  HDF5 code_version: {cv}")
        if 'v11.2' not in str(cv) and 'v11.1' not in str(cv) and 'test-synth' not in str(cv):
            print(f"  ⚠  HDF5 not from Step 4 v11.x — Step 5 expects the v11.2 schema.")
        # Quick row count
        present_stages = []
        for sid, gname in STAGE_GROUPS.items():
            if gname in h5_check:
                n = h5_check[gname]['mode_idx'].shape[0]
                present_stages.append(f"S{sid}={n:,}")
            else:
                present_stages.append(f"S{sid}=MISSING")
        print(f"  Stages in HDF5: {'  '.join(present_stages)}")
        if not any(STAGE_GROUPS[sid] in h5_check for sid in (1, 2, 3, 4)):
            raise RuntimeError("No stage groups found in HDF5.")

    cal = np.load(cal_path, allow_pickle=True)
    selected_modes = cal['selected_modes'].astype(np.int64)
    selected_eos   = cal['selected_eos'].astype(np.int64)
    n_modes  = selected_modes.size
    n_eos_unique = np.unique(selected_eos).size
    n_blades = int(cal['n_blades'])
    n_sec    = int(cal['n_sec'])
    zeta     = float(cal['zeta'])
    blade_t  = float(cal['blade_t_m'])
    halfwidth_rel = float(cal['omega_halfwidth_rel'])
    freqs_sec = cal['freqs_sec'].astype(np.float64)
    Q_p99 = cal['Q_l2_p99_per_mode'].astype(np.float32)
    F_p99 = cal['F_l2_p99_per_mode'].astype(np.float32)
    H_p99 = cal['H_l2_p99_per_mode'].astype(np.float32)
    K_sec_diag = cal['K_sec_diag'].astype(np.float64)
    M_sec_diag = cal['M_sec_diag'].astype(np.float64)
    force_levels = cal['force_levels_u_over_t'].astype(np.float64)

    # ── Load K3 tensor for the REAL PINN residual loss ──────────────────
    # The earlier draft's "physics loss" was regression against a pre-computed
    # F_NL target from Step 4. That's not a true PINN — a PINN evaluates the
    # governing equation on the model's CURRENT prediction.  We load K3 here,
    # then in the trainer we recompute F_NL = (3/4)·K3·Q_pred³ at every
    # forward pass and gradient-check against the HBM equation:
    #
    #     R(θ) = Z(ω)·Q_pred(θ) − F − F_NL_K3(Q_pred(θ))   →  0
    #
    # K3 lives in {ROM_DIR}/secondary_bundle.npz (Step 3 v7.7 output).
    K3_sec = None; K3_idx = None
    rom_dir_guess = Path(h5_path).parent.parent     # …/ROM_data
    sec_path = rom_dir_guess / 'secondary_bundle.npz'
    if not sec_path.exists():
        # try one level up (in case h5_path is …/step4/file.h5)
        sec_path = Path(h5_path).parent.parent.parent / 'secondary_bundle.npz'
    if sec_path.exists():
        sec = np.load(sec_path)
        K3_key = 'K3_sec' if 'K3_sec' in sec.files else None
        idx_key = ('K3_sec_idx' if 'K3_sec_idx' in sec.files
                    else ('K3_idx' if 'K3_idx' in sec.files else None))
        if K3_key and idx_key:
            K3_sec = sec[K3_key].astype(np.float32)
            K3_idx = sec[idx_key].astype(np.int64)
            print(f"  K3 tensor: {K3_sec.shape}  idx_len={K3_idx.size}  "
                  f"(from {sec_path.name})")
        else:
            print(f"  ⚠ secondary_bundle has no K3 keys ({sec.files})")
    else:
        # Fallback: loose K3_sec.npy / K3_sec_idx.npy
        K_path = rom_dir_guess / 'K3_sec.npy'
        I_path = rom_dir_guess / 'K3_sec_idx.npy'
        if K_path.exists() and I_path.exists():
            K3_sec = np.load(K_path).astype(np.float32)
            K3_idx = np.load(I_path).astype(np.int64)
            print(f"  K3 tensor: {K3_sec.shape}  (from loose .npy files)")
        else:
            print(f"  ⚠ K3 tensor unavailable — physics loss will be linear only.")
            print(f"    Searched: {sec_path}  +  loose K3_*.npy in {rom_dir_guess}")

    f_lin_per_mode      = freqs_sec[selected_modes].astype(np.float64)
    omega_lin_per_mode  = (2 * np.pi * f_lin_per_mode).astype(np.float64)

    # EO compaction: map physical EO → 0..n_eos-1
    unique_eos, eo_compact_map = np.unique(selected_eos, return_inverse=True)
    n_eos = unique_eos.size
    print(f"  selected modes (physical):   {selected_modes.tolist()}")
    print(f"  selected EOs   (physical):   {selected_eos.tolist()}  → "
          f"compact map: {eo_compact_map.tolist()}  (n_eos={n_eos})")
    print(f"  n_blades={n_blades}, n_sec={n_sec}, halfwidth_rel={halfwidth_rel:.4e}")
    print(f"  Q_l2_p99 per mode = {Q_p99}")
    print(f"  F_l2_p99 per mode = {F_p99}")
    print(f"  H_l2_p99 per mode = {H_p99}")

    blind_bands = [(name, lo, hi) for (name, lo, hi) in cfg['blind_spots']]
    print(f"  blind spots: " +
          "  ".join(f"{nm}=[{lo:.2e},{hi:.2e}]" for nm, lo, hi in blind_bands))

    stages: Dict[int, StageTensors] = {}
    seed_split = cfg['seed'] + 9999

    # reviewer #5 — accumulate the EXACT per-stage split (HDF5 row indices +
    # the distinct test pattern_ids) so Step 6 reproduces the held-out test set
    # byte-for-byte instead of re-deriving it with a different algorithm/seed.
    split_index_records: Dict[int, Dict[str, Any]] = {}
    # cross-stage consistency check for the shared mistuning-pattern split (bug fix below)
    globals_shared: Dict[str, Any] = {}

    # ── Build phys→compact lookup for mode indices ─────────────────────
    # Step 4 v11.2 writes the PHYSICAL mode index (e.g. 35, 34, 32) into
    # the HDF5 `mode_idx` column.  Earlier load code assumed compact and
    # silently produced garbage embeddings + wrong eo_compact.  Here we
    # convert phys→compact at load time and validate.
    max_phys_mode = int(selected_modes.max()) + 2
    phys_to_compact = -np.ones(max_phys_mode, dtype=np.int64)
    for ic, mp in enumerate(selected_modes):
        phys_to_compact[int(mp)] = ic

    with h5py.File(h5_path, 'r') as h5:
        for sid in (1, 2, 3, 4):
            gname = STAGE_GROUPS[sid]
            if gname not in h5:
                print(f"  stage {sid}: group {gname!r} absent — skipping")
                continue
            g = h5[gname]
            n = g['mode_idx'].shape[0]
            sub(f"Stage {sid}: {gname}  ({n:,} rows)")

            # Read scalar fields directly
            mode_phys    = g['mode_idx'][:].astype(np.int64)
            # Convert PHYSICAL → COMPACT (Step 4 stores physical: 35/34/32; we want 0/1/2)
            if int(mode_phys.max()) >= max_phys_mode:
                # extend lookup
                ext = -np.ones(int(mode_phys.max()) + 2, dtype=np.int64)
                ext[:phys_to_compact.size] = phys_to_compact
                phys_to_compact = ext
            mode_compact = phys_to_compact[mode_phys].astype(np.int64)
            bad = mode_compact < 0
            if bad.any():
                unknown = np.unique(mode_phys[bad]).tolist()
                raise RuntimeError(
                    f"Stage {sid}: {int(bad.sum()):,} rows have mode_idx={unknown} "
                    f"not in selected_modes={selected_modes.tolist()}")
            print(f"    mode_idx mapping (phys→compact): "
                  f"{[(int(p), int(phys_to_compact[int(p)])) for p in np.unique(mode_phys)]}")

            eo_phys      = g['eo'][:].astype(np.int64)
            # eo_compact follows from mode_compact (each mode has a fixed EO in Step 4)
            eo_compact   = eo_compact_map[mode_compact].astype(np.int64)
            # Sanity: HDF5's stored EO column should match selected_eos[mode_compact]
            expected_eo_phys = selected_eos[mode_compact]
            mism = (eo_phys != expected_eo_phys)
            if mism.any():
                n_mism = int(mism.sum())
                print(f"    ⚠  {n_mism:,} rows have eo column != selected_eos[mode_compact]; "
                      f"trusting selected_eos[mode_compact].")
            level_idx    = g['force_level_idx'][:].astype(np.int64)
            pid          = g['pattern_id'][:].astype(np.int32)
            direction    = g['direction'][:].astype(np.int8)
            direction    = (1 - 2 * direction).astype(np.float32)        # 0→+1, 1→-1
            omega        = g['omega'][:].astype(np.float32)
            uot          = g['force_u_over_t'][:].astype(np.float32)
            converged    = g['converged'][:].astype(bool)

            # Vector fields → memmap
            mmd = _new_memmap_dir()
            def memmap_alloc(name, shape, dtype):
                p = mmd / f's{sid}_{name}.npy'
                arr = np.lib.format.open_memmap(
                    p, mode='w+', dtype=dtype, shape=shape)
                return arr

            Q_lin = memmap_alloc('Q_lin', (n, 2*n_sec), np.float32)
            Q_nl  = memmap_alloc('Q_nl',  (n, 2*n_sec), np.float32)
            Q_h3  = memmap_alloc('Q_h3',  (n, 2*n_sec), np.float32)
            Fres  = memmap_alloc('Fres',  (n, 2*n_sec), np.float32)

            _read_complex_to_reim_chunked(g, 'Q_lin', Q_lin)
            _read_complex_to_reim_chunked(g, 'Q_nl',  Q_nl)
            _read_complex_to_reim_chunked(g, 'Q_h3',  Q_h3)
            _read_complex_to_reim_chunked(g, 'residual_force', Fres)

            # Build δ (per-blade thickness deviation)
            delta = memmap_alloc('delta', (n, n_blades), np.float32)
            if 'patterns' in h5.get('meta', {}).attrs:
                pats_arr = np.asarray(h5['meta'].attrs['patterns'])
                # Build δ by indexing (pid >= 0) into the pattern table.
                # Tuned rows (pid=-1) get all-zero δ.
                pid_safe = np.maximum(pid, 0)
                for lo in range(0, n, 100_000):
                    hi = min(lo + 100_000, n)
                    block = pats_arr[pid_safe[lo:hi]].astype(np.float32)
                    block[pid[lo:hi] < 0] = 0.0
                    delta[lo:hi] = block
            else:
                # Patterns not stored in HDF5 meta: try step4_mistuning_patterns.npz
                # (Step 4 v11.2 saves it in the same directory as the HDF5)
                pats_path = Path(h5_path).parent / 'step4_mistuning_patterns.npz'
                if pats_path.exists():
                    pats_arr = np.load(pats_path)['patterns']
                    pid_safe = np.maximum(pid, 0)
                    for lo in range(0, n, 100_000):
                        hi = min(lo + 100_000, n)
                        block = pats_arr[pid_safe[lo:hi]].astype(np.float32)
                        block[pid[lo:hi] < 0] = 0.0
                        delta[lo:hi] = block
                else:
                    print(f"    ⚠  patterns table absent at {pats_path} — δ left as zeros (mistuned-stage models will be hobbled)")

            # ── Engineered features ───────────────────────────────────────
            # log_uot_norm: log10(u/t) mapped to roughly ∈ [-3, 3].
            log_uot = np.log10(np.maximum(uot, 1e-12))
            log_uot_norm = ((log_uot + 4.5) / 1.5).clip(-3, 3).astype(np.float32)
            # ω̃: (ω - ω_lin) / (halfwidth · ω_lin)
            omega_lin_b = omega_lin_per_mode[mode_compact].astype(np.float32)
            omega_tilde = ((omega - omega_lin_b) /
                            (halfwidth_rel * omega_lin_b + 1e-30)).astype(np.float32)
            omega_tilde = np.clip(omega_tilde, -3.0, 3.0)

            # ── Blind-spot tagging ────────────────────────────────────────
            in_blind1 = (uot >= blind_bands[0][1]) & (uot < blind_bands[0][2])
            in_blind2 = (uot >= blind_bands[1][1]) & (uot < blind_bands[1][2])

            # ── Splitting ──
            #   Tuned stages (pid==-1): per-row split (random).
            #   Mistuned stages: pattern-level split — train/val/test patterns
            #   are disjoint sets, rows follow.
            train_mask = np.zeros(n, dtype=bool)
            val_mask   = np.zeros(n, dtype=bool)
            test_mask  = np.zeros(n, dtype=bool)

            tuned_mask = (pid < 0)
            n_tuned = int(tuned_mask.sum())
            if n_tuned > 0:
                # v4.0: stratify tuned rows by force level so every force level
                # contributes to the test set.  Without stratification, a random
                # 10% split on 167 rows can accidentally exclude hard high-force
                # rows from test, artificially inflating MLP R².
                tu_idx = np.where(tuned_mask)[0]
                tu_levels = level_idx[tu_idx]
                rng_tu = np.random.default_rng(seed_split + sid * 7)
                for lv in np.unique(tu_levels):
                    lv_mask = (tu_levels == lv)
                    lv_idx  = tu_idx[lv_mask]
                    rng_tu.shuffle(lv_idx)
                    ntr = max(1, int(cfg['split_train_frac'] * len(lv_idx)))
                    nva = max(0, int(cfg['split_val_frac']   * len(lv_idx)))
                    nva = min(nva, len(lv_idx) - ntr)
                    train_mask[lv_idx[:ntr]]           = True
                    val_mask  [lv_idx[ntr:ntr+nva]]    = True
                    test_mask [lv_idx[ntr+nva:]]       = True

            mistuned_mask = ~tuned_mask
            if mistuned_mask.any():
                pid_m = pid[mistuned_mask]
                unique_pids = np.unique(pid_m)
                # BUG FIX (reviewer finding, cross-checked against the earlier detailed
                # review): this seed previously included `+ sid * 13`, giving S2 and S4
                # INDEPENDENT random splits of the same 200 mistuning patterns. A pattern
                # held out as test in S2 could land in train for S4 (or vice versa) --
                # since the model is trained cumulatively through the curriculum and the
                # mistuning encoder sees the same per-pattern delta vector in both stages,
                # that is genuine data leakage: S4's "held-out" evaluation on that pattern
                # would be contaminated by having trained on it during S2. Every mistuned
                # stage must use the IDENTICAL pattern-level train/val/test assignment, so
                # the seed must NOT depend on the stage id. (np.unique always returns
                # patterns in sorted order, so as long as every stage's row set covers the
                # same 200 pattern ids -- verified below -- using the same seed here
                # reproduces the exact same split for every mistuned stage.)
                if 'shared_pattern_split_universe' not in globals_shared:
                    globals_shared['shared_pattern_split_universe'] = unique_pids.copy()
                else:
                    prev = globals_shared['shared_pattern_split_universe']
                    if not np.array_equal(prev, unique_pids):
                        raise RuntimeError(
                            f"Stage {sid}: mistuned pattern universe {unique_pids.tolist()} "
                            f"differs from an earlier stage's {prev.tolist()} -- the shared "
                            f"split assumption is violated, cannot proceed safely.")
                tr_p, va_p, te_p = _stratified_pattern_split(
                    unique_pids.size,
                    cfg['split_train_frac'], cfg['split_val_frac'],
                    seed=seed_split)
                tr_set = set(unique_pids[tr_p].tolist())
                va_set = set(unique_pids[va_p].tolist())
                te_set = set(unique_pids[te_p].tolist())
                pid_to_set = np.zeros(int(unique_pids.max()) + 2, dtype=np.int8)
                # 1=train, 2=val, 3=test, 0=unassigned
                for p_ in tr_set: pid_to_set[p_] = 1
                for p_ in va_set: pid_to_set[p_] = 2
                for p_ in te_set: pid_to_set[p_] = 3
                cls = pid_to_set[np.maximum(pid, 0)]
                train_mask |= (cls == 1) & mistuned_mask
                val_mask   |= (cls == 2) & mistuned_mask
                test_mask  |= (cls == 3) & mistuned_mask

            # Carve blind-spot rows out of train (they go to held-out sets)
            blind_any = in_blind1 | in_blind2
            blind1_idx = np.where(in_blind1 & train_mask)[0]
            blind2_idx = np.where(in_blind2 & train_mask)[0]
            train_mask[blind1_idx] = False
            train_mask[blind2_idx] = False

            # Carve non-converged out of train (held aside as "failed")
            failed_idx = np.where((~converged) & train_mask)[0]
            train_mask[failed_idx] = False
            # Non-converged rows that fell into val/test: drop them from val/test
            # too (we don't have ground truth for them).  Move to failed_idx.
            failed_idx = np.where(~converged)[0]
            train_mask[failed_idx] = False
            val_mask  [failed_idx] = False
            test_mask [failed_idx] = False

            train_idx = np.where(train_mask)[0]
            val_idx   = np.where(val_mask)[0]
            test_idx  = np.where(test_mask)[0]

            print(f"    rows: total={n:,}  conv={int(converged.sum()):,}  "
                  f"blind1={blind1_idx.size:,}  blind2={blind2_idx.size:,}  "
                  f"failed={failed_idx.size:,}")
            print(f"    split: train={train_idx.size:,}  val={val_idx.size:,}  "
                  f"test={test_idx.size:,}")

            st = StageTensors(
                n=n,
                mode_idx     = torch.from_numpy(mode_compact),
                eo_idx       = torch.from_numpy(eo_compact),
                force_uot    = torch.from_numpy(uot),
                log_uot_norm = torch.from_numpy(log_uot_norm),
                omega        = torch.from_numpy(omega),
                omega_tilde  = torch.from_numpy(omega_tilde),
                direction    = torch.from_numpy(direction),
                pattern_id   = torch.from_numpy(pid),
                delta        = torch.from_numpy(np.asarray(delta)),
                Q_lin        = torch.from_numpy(np.asarray(Q_lin)),
                Q_nl         = torch.from_numpy(np.asarray(Q_nl)),
                Q_h3         = torch.from_numpy(np.asarray(Q_h3)),
                Fres         = torch.from_numpy(np.asarray(Fres)),
                converged    = torch.from_numpy(converged),
                in_blind1    = torch.from_numpy(in_blind1),
                in_blind2    = torch.from_numpy(in_blind2),
                train_idx    = torch.from_numpy(train_idx),
                val_idx      = torch.from_numpy(val_idx),
                test_idx     = torch.from_numpy(test_idx),
                blind1_idx   = torch.from_numpy(blind1_idx),
                blind2_idx   = torch.from_numpy(blind2_idx),
                failed_idx   = torch.from_numpy(failed_idx),
                _mmap_keep   = [delta, Q_lin, Q_nl, Q_h3, Fres],
            )
            stages[sid] = st
            # reviewer #5: record the EXACT split for this stage so Step 6 can
            # reproduce the held-out test set without re-deriving it.
            _test_pids = (np.unique(pid[test_idx]) if test_idx.size
                          else np.array([], dtype=np.int64))
            _test_pids = _test_pids[_test_pids >= 0]
            split_index_records[int(sid)] = dict(
                stage            = int(sid),
                stage_group      = STAGE_GROUPS[sid],
                n_rows           = int(n),
                train_idx        = train_idx.astype(np.int64).tolist(),
                val_idx          = val_idx.astype(np.int64).tolist(),
                test_idx         = test_idx.astype(np.int64).tolist(),
                blind1_idx       = blind1_idx.astype(np.int64).tolist(),
                blind2_idx       = blind2_idx.astype(np.int64).tolist(),
                failed_idx       = failed_idx.astype(np.int64).tolist(),
                test_pattern_ids = _test_pids.astype(np.int64).tolist(),
            )
            del g, mode_phys, mode_compact, eo_phys, eo_compact, level_idx, pid, direction
            del omega, uot, converged, log_uot_norm, omega_tilde, omega_lin_b
            _release_memory()

    meta = dict(
        n_modes      = n_modes,
        n_eos        = n_eos,
        n_blades     = n_blades,
        n_sec        = n_sec,
        zeta         = zeta,
        blade_t      = blade_t,
        halfwidth_rel= halfwidth_rel,
        selected_modes = selected_modes,
        selected_eos   = selected_eos,
        eo_compact_map = eo_compact_map.astype(np.int64),
        f_lin_per_mode = f_lin_per_mode,
        omega_lin_per_mode = omega_lin_per_mode,
        force_levels = force_levels,
        Q_p99_per_mode = Q_p99,
        F_p99_per_mode = F_p99,
        H_p99_per_mode = H_p99,
        K_sec_diag = K_sec_diag,
        M_sec_diag = M_sec_diag,
        K3_sec     = K3_sec,
        K3_idx     = K3_idx,
        freqs_sec  = freqs_sec,
        blind_bands = blind_bands,
        split_index_records = split_index_records,   # reviewer #5 — exact split
    )
    return stages, meta


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  ARCHITECTURE COMPONENTS (shared)                                         ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
class CircularConv1d(nn.Module):
    """Conv1d with circular padding — for 36-blade ring topology."""
    def __init__(self, in_ch, out_ch, kernel):
        super().__init__()
        assert kernel % 2 == 1
        self.pad = (kernel - 1) // 2
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel, padding=0)

    def forward(self, x):
        x = F.pad(x, (self.pad, self.pad), mode='circular')
        return self.conv(x)


class MistuningEncoder(nn.Module):
    def __init__(self, n_blades, out_dim):
        super().__init__()
        self.c1  = CircularConv1d(1, 8, 5)
        self.c2  = CircularConv1d(8, 4, 3)
        self.lin = nn.Linear(n_blades * 4, out_dim)

    def forward(self, delta):
        x = delta.unsqueeze(1)
        x = F.silu(self.c1(x))
        x = F.silu(self.c2(x))
        x = x.flatten(1)
        return self.lin(x)


class FeatureBuilder(nn.Module):
    """v5.2 — flexible Q_lin feature mode (see BUG 12 fix).

    `qlin_mode` ∈
        'none'      : do NOT append Q_lin info (A's baseline)
        'log_mag'   : append log10|Q_lin|     (v5.1 default — phase dropped)
        'reim_norm' : append normalised complex Q_lin (real|imag) — PREFERRED for B

    The legacy `use_qlin_shape` boolean is still accepted for backwards
    compatibility:  True  → 'log_mag', False → 'none'.
    """
    def __init__(self, n_modes, n_eos, n_blades, n_sec,
                 mode_emb, eo_emb, delta_enc,
                 qlin_mode: str = 'none',
                 use_qlin_shape: Optional[bool] = None):
        super().__init__()
        # Resolve legacy boolean if caller passed it
        if use_qlin_shape is not None:
            qlin_mode = 'log_mag' if use_qlin_shape else 'none'
        if qlin_mode not in ('none', 'log_mag', 'reim_norm'):
            raise ValueError(f"FeatureBuilder: unknown qlin_mode={qlin_mode!r}")

        self.mode_emb  = nn.Embedding(n_modes, mode_emb)
        self.eo_emb    = nn.Embedding(n_eos,   eo_emb)
        self.delta_enc = MistuningEncoder(n_blades, delta_enc)
        self.qlin_mode = qlin_mode
        # Kept for backwards compat with older saved bundles
        self.use_qlin_shape = (qlin_mode == 'log_mag')
        self.n_sec = n_sec

        feat_dim = mode_emb + eo_emb + 3 + delta_enc
        if   qlin_mode == 'log_mag':    feat_dim += n_sec
        elif qlin_mode == 'reim_norm':  feat_dim += 2 * n_sec
        # 'none' → no extra
        self.feat_dim = feat_dim

    def forward(self, b: Dict[str, torch.Tensor]) -> torch.Tensor:
        m = self.mode_emb(b['mode_idx'])
        e = self.eo_emb  (b['eo_idx'])
        d = self.delta_enc(b['delta'])
        xtra = torch.stack([b['omega_tilde'], b['log_uot_norm'], b['direction']], dim=1)
        feats = [m, e, xtra, d]
        if self.qlin_mode == 'log_mag':
            n = self.n_sec
            qre, qim = b['Q_lin'][:, :n], b['Q_lin'][:, n:]
            qmag = torch.sqrt(qre*qre + qim*qim + 1e-30)
            qmag = torch.log10(qmag.clamp_min(1e-12))
            qmag = ((qmag + 6.0) / 3.0).clamp(-3.0, 3.0)
            feats.append(qmag)
        elif self.qlin_mode == 'reim_norm':
            # v5.2: full complex Q_lin in normalised units.
            # Q_lin_norm = Q_lin / Q_p99_per_mode is computed in
            # MixedBatchSampler.sample_batch and in evaluate_split, so it's
            # already in the batch dict for both training and evaluation.
            feats.append(b['Q_lin_norm'])
        return torch.cat(feats, dim=1)


class MLPCore(nn.Module):
    def __init__(self, in_dim, width, depth, out_dim, dropout=0.0):
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(depth):
            layers.append(nn.Linear(d, width)); d = width
        self.layers = nn.ModuleList(layers)
        self.drops  = nn.ModuleList([nn.Dropout(dropout) for _ in range(depth)])
        self.head   = nn.Linear(width, out_dim)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        for L, drop in zip(self.layers, self.drops):
            x = drop(F.silu(L(x)))
        return self.head(x)


def _split_reim(x: torch.Tensor, n: int):
    return x[:, :n], x[:, n:]


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  THE FOUR MODELS — architecturally distinct                              ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
class ModelA_PlainMLP(nn.Module):
    """A: direct prediction Q_nl = NN(features).  No physics, no residual,
    no projection.  This is the baseline.

    v5.2 BUG 8 fix (retained from v5.0): Q_lin shape is NOT given as a
    feature to A.  Previously `use_qlin_shape=True` appended log|Q_lin| to
    A's feature vector, letting A trivially learn Q_nl ≈ Q_lin.  That
    artificially inflated A's R² on linear stages and made the ablation
    misleading.  A must demonstrate that a plain MLP without any Q_lin
    information can't match D.
    """
    name = 'A_PlainMLP'
    def __init__(self, n_modes, n_eos, n_blades, n_sec, cfg):
        super().__init__()
        # v5.2: A always gets qlin_mode='none' — no Q_lin in features.
        self.feat = FeatureBuilder(n_modes, n_eos, n_blades, n_sec,
                                    cfg['mode_emb_dim'], cfg['eo_emb_dim'],
                                    cfg['delta_enc_dim'],
                                    qlin_mode='none')
        self.core = MLPCore(self.feat.feat_dim, cfg['width'], cfg['depth'],
                             4*n_sec, dropout=cfg['dropout'])
        self.n_sec = n_sec

    def forward(self, b):
        out = self.core(self.feat(b)); n = self.n_sec
        return dict(Q_nl_pred = out[:, :2*n],
                    Q_h3_pred = out[:, 2*n:],
                    gamma     = torch.zeros((), device=out.device),
                    gate      = torch.zeros((), device=out.device))


class ModelB_PINN(nn.Module):
    """B: same forward as A; differs only via physics-residual training loss.
    Architecturally identical to A on purpose — this is the controlled
    'physics loss alone' ablation.

    v5.2 BUG 12 fix: B receives the FULL complex Q_lin (real+imag) as a
    feature via qlin_mode='reim_norm'.  In v5.1 only log|Q_lin| was passed,
    silently dropping phase information — handicapping B relative to D
    (which embeds Q_lin real+imag structurally in its prediction).  With
    the v5.2 feature, the comparison is fair: both B and D can SEE the
    full Q_lin, but only D embeds it structurally.  Any remaining gap
    measures the value of the structural inductive bias, not whether the
    network had access to Q_lin at all.
    """
    name = 'B_PINN'
    def __init__(self, n_modes, n_eos, n_blades, n_sec, cfg):
        super().__init__()
        # v5.2: B gets full complex Q_lin in features by default.
        # Override via cfg['qlin_feature_mode_B'] if you need to ablate
        # this choice (e.g. set to 'log_mag' to recover v5.1 behaviour).
        qlin_mode = str(cfg.get('qlin_feature_mode_B', 'reim_norm'))
        self.feat = FeatureBuilder(n_modes, n_eos, n_blades, n_sec,
                                    cfg['mode_emb_dim'], cfg['eo_emb_dim'],
                                    cfg['delta_enc_dim'],
                                    qlin_mode=qlin_mode)
        self.core = MLPCore(self.feat.feat_dim, cfg['width'], cfg['depth'],
                             4*n_sec, dropout=cfg['dropout'])
        self.n_sec = n_sec

    def forward(self, b):
        out = self.core(self.feat(b)); n = self.n_sec
        return dict(Q_nl_pred = out[:, :2*n],
                    Q_h3_pred = out[:, 2*n:],
                    gamma     = torch.zeros((), device=out.device),
                    gate      = torch.zeros((), device=out.device))


# ╔═══ NAMING (v6.2 — sequential A…E labels) ═════════════════════════════════╗
# The models are labelled sequentially A, B, C, D, E so the ablation reads in
# one clean run of letters (no gaps).  Roles:
#   A = plain data-driven MLP baseline
#   B = plain MLP + PINN physics loss   ("physics alone" is not enough)
#   C = R-PINN ★  (residual + gate + physics + anchor)  — the proposed model
#   D = Residual-MLP  (residual + anchor, NO physics)   — isolates the residual
#   E = R-PINN without curriculum (same model/loss as C, Stage-4 only)
# A one-factor factorial follows: residual = D−A, physics = C−D, curriculum = C−E.
# ╚════════════════════════════════════════════════════════════════════════════╝


class ModelC_RPINN(nn.Module):
    """C ★ R-PINN with amplitude gate (proposed model).

    Architecture:  Q_nl_norm = Q_lin_norm + γ_k · g_{k,e}(α) · ΔQ_norm

    Structural inductive biases:
    1. Residual form: prediction starts from Q_lin, NN learns the correction.
    2. Per-(mode,EO) amplitude gate g_{k,e} = σ(a·log10(u/t)+b):
       gate≈0 at small forces (linear limit); gate≈1 at high forces (full NL).
       Transition centred at u/t=4e-4 matching Step-3 hardening shoulder.
    3. γ_k per mode: learned residual mixing weight.

    Loss terms (training only):
    4. PINN residual  ‖Z(ω)·Q_pred − F − F_NL_K3(Q_pred)‖²
    5. Linear-anchor  ‖γ·g·dQ‖² for u/t < 5e-5

    Note: an earlier "dissipative" one-sided penalty was removed — it was
    always zero because the residual-form structure ensures U_NL = ⟨Q,G⟩ ≥ 0
    by construction.
    """
    name = 'C_RPINN'
    def __init__(self, n_modes, n_eos, n_blades, n_sec, cfg):
        super().__init__()
        # v6.2: C is the R-PINN; it doesn't use Q_lin in features — it's
        # already embedded structurally in the prediction Q_pred = Q_lin + γ·g·dQ.
        # Prefer the C-labelled key; fall back to the legacy _D key (old D == C).
        qlin_mode = str(cfg.get('qlin_feature_mode_C',
                                cfg.get('qlin_feature_mode_D', 'none')))
        self.feat = FeatureBuilder(n_modes, n_eos, n_blades, n_sec,
                                    cfg['mode_emb_dim'], cfg['eo_emb_dim'],
                                    cfg['delta_enc_dim'],
                                    qlin_mode=qlin_mode)
        self.core = MLPCore(self.feat.feat_dim, cfg['width'], cfg['depth'],
                             4*n_sec, dropout=cfg['dropout'])
        # Residual mixing per mode
        self.gamma_logits = nn.Parameter(torch.zeros(n_modes))
        # v5.0 BUG 7 fix: gate parameters per (mode, EO) not just per mode.
        # shape: (n_modes, n_eos).  Indexed by (mode_idx, eo_idx) in forward.
        self.gate_a = nn.Parameter(torch.full((n_modes, n_eos), 2.5))
        self.gate_b = nn.Parameter(torch.full((n_modes, n_eos), 8.5))
        self.n_sec   = n_sec
        self.n_modes = n_modes
        self.n_eos   = n_eos

    def forward(self, b):
        out = self.core(self.feat(b)); n = self.n_sec
        dQ_nl = out[:, :2*n]; dQ_h3 = out[:, 2*n:]

        gamma_per_mode = torch.sigmoid(self.gamma_logits)
        gamma          = gamma_per_mode[b['mode_idx']].unsqueeze(1)

        # Amplitude gate — per (mode, EO)
        log_uot = torch.log10(torch.clamp(b['force_uot'].abs(), min=1e-12))   # (B,)
        # v5.0: look up (mode_idx, eo_idx) for per-combination gate
        a_b = self.gate_a[b['mode_idx'], b['eo_idx']]    # (B,)
        b_b = self.gate_b[b['mode_idx'], b['eo_idx']]    # (B,)
        gate = torch.sigmoid(a_b * log_uot + b_b).unsqueeze(1)               # (B, 1)

        Q_lin_n = b['Q_lin_norm']                                            # (B, 2n)
        residual_term = gamma * gate * dQ_nl                                 # (B, 2n)
        Q_nl_pred = Q_lin_n + residual_term

        # Diagnostic: gate at log10(u/t) = -3.0 (u/t≈1e-3, mid-range)
        with torch.no_grad():
            g_summary = torch.sigmoid(self.gate_a[:, 0] * (-3.0) + self.gate_b[:, 0])
        return dict(Q_nl_pred=Q_nl_pred, Q_h3_pred=dQ_h3,
                    residual_term=residual_term,
                    dQ_nn_raw=dQ_nl,
                    gamma_gate_product=gamma * gate,     # v5.0: for corrected aux loss target
                    gamma=gamma_per_mode.detach(),
                    gate=g_summary.detach())


class ModelD_ResidualMLP(ModelC_RPINN):
    """D — Residual MLP (reviewer ablation: 'residual target + linear anchor,
    but NO physics loss').

    Architecture and forward() are INHERITED UNCHANGED from ModelC, so C and D
    are the *same* network down to parameter shapes and initialisation:

        Q_nl_norm = Q_lin_norm + γ_k · g_{k,e}(α) · ΔQ_norm

    The ONLY difference between C and D is the training objective.  The Trainer
    sets `use_phys = False` for D, so the HBM physics-residual term is never
    added to D's loss.  D still uses:
      • the residual form (starts from Q_lin, learns the correction),
      • the per-(mode,EO) amplitude gate g_{k,e},
      • the per-mode residual weight γ_k,
      • the linear-anchor loss (‖γ·g·ΔQ‖² for u/t < threshold),
      • the residual-auxiliary loss on ΔQ,
    and is trained on the SAME 4-stage curriculum as C.

    Reviewer role:
        D − A  → isolates the RESIDUAL FORMULATION (both are physics-free).
        C − D  → isolates the PHYSICS LOSS (both share architecture + curriculum).

    This is deliberately a thin subclass (name change only): making D a literal
    copy of C's architecture is what makes the C−D comparison a clean, honest
    one-factor test of the physics loss.
    """
    name = 'D_ResidualMLP'


class ModelE_RPINN_NoCurriculum(ModelC_RPINN):
    """E — R-PINN without curriculum (reviewer ablation: 'same architecture and
    loss, trained directly on the final mistuned nonlinear dataset').

    Architecture, forward(), AND training loss are IDENTICAL to ModelC
    (data + HBM physics residual + linear anchor + residual-aux).  Nothing about
    the model or the objective changes.  The single difference is the training
    *schedule*: train_one_model() routes model 'E' to skip the 4-stage
    curriculum and train ONLY on Stage 4 (mistuned + nonlinear) with
    ratios={4:1.0}, from a random init, and grants it the SAME total epoch/time
    budget C consumes across all four stages combined.

    Reviewer role:
        C − E  → isolates the CURRICULUM.  Same network, same losses, same
                 total compute budget; only the presence/absence of the staged
                 schedule differs.
    """
    name = 'E_RPINN_NoCurric'


# v6.2 — 5-model factorial ablation with sequential A…E labels (see header).
#   A = plain MLP · B = PINN · C = R-PINN ★ · D = Residual-MLP · E = R-PINN no-curric
MODEL_CLASSES = {
    'A': ModelA_PlainMLP,
    'B': ModelB_PINN,
    'C': ModelC_RPINN,
    'D': ModelD_ResidualMLP,
    'E': ModelE_RPINN_NoCurriculum,
}

# Models that train on the Stage-4 set only, bypassing the curriculum.
NO_CURRICULUM_MODELS = {'E'}


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  LOSSES                                                                   ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
def hbm_nl_force_K3_h1(Q_pred_phys: torch.Tensor,
                        K3_sec: torch.Tensor,
                        K3_idx: torch.Tensor,
                        n_sec: int) -> torch.Tensor:
    """Compute the 1st-harmonic (h=1) projection of the cubic K3 nonlinear
    force at q(t) = Q_re cos(ωt) + Q_im sin(ωt), via analytic AFT.

    The Step-3/Step-4 cubic force is g_i(q) = (1/6) Σ_k qk² (K3[k] q)_i.
    Substituting qk(t) = Qre_k cosθ + Qim_k sinθ, expanding the cube, and
    projecting onto cosθ/sinθ with the standard identities
        cos³θ = (3/4)cosθ + (1/4)cos3θ         sin³θ = (3/4)sinθ - (1/4)sin3θ
        cos²θ sinθ = (1/4)sinθ + (1/4)sin3θ    cosθ sin²θ = (1/4)cosθ - (1/4)cos3θ
    gives, after multiplying through by the (1/6) prefactor:

        G_re_i = Σ_k [ (1/8)  Qre_k² D_k + (1/24) Qim_k² D_k + (1/12) Qre_k·Qim_k E_k ]
        G_im_i = Σ_k [ (1/8)  Qim_k² E_k + (1/24) Qre_k² E_k + (1/12) Qre_k·Qim_k D_k ]

    where D_k = (K3[k]·Qre)_i, E_k = (K3[k]·Qim)_i.

    Inputs
    ------
    Q_pred_phys : (B, 2*n_sec)  [Q_re | Q_im] in physical units
    K3_sec      : (n_dirs, n_sec, n_sec)
    K3_idx      : (n_dirs,) — which mode index each K3[k] direction excites
    n_sec       : int

    Returns
    -------
    G_complex   : (B, 2*n_sec) [G_re | G_im], the 1st-harmonic NL force
    """
    Q_re = Q_pred_phys[:, :n_sec]            # (B, n)
    Q_im = Q_pred_phys[:, n_sec:]            # (B, n)
    K3 = K3_sec
    idx = K3_idx                            # shape (n_dirs,)
    # F_kab(a, b, c)_i = (1/3) Σ_k a[idx_k] b[idx_k] (K3[k] @ c)_i
    def F_kab(a, b, c):
        # a, b, c : (B, n)
        ak  = a[:, idx]                                      # (B, K)
        bk  = b[:, idx]                                      # (B, K)
        K3c = torch.einsum('kij,bj->bki', K3, c)             # (B, K, n)
        return torch.einsum('bk,bk,bki->bi', ak, bk, K3c) / 3.0

    # G_re = (1/8)Qre²D + (1/24)Qim²D + (1/12)Qre·Qim·E, expressed via F_kab
    # (each F_kab(a,b,c) already carries a 1/3, so the multipliers below are
    # (1/8)/(1/3)=3/8, (1/24)/(1/3)=1/8, (1/12)/(1/3)=1/4).
    G_re = (3.0 / 8.0) * F_kab(Q_re, Q_re, Q_re) \
         + (1.0 / 8.0) * F_kab(Q_im, Q_im, Q_re) \
         + (1.0 / 4.0) * F_kab(Q_re, Q_im, Q_im)
    G_im = (3.0 / 8.0) * F_kab(Q_im, Q_im, Q_im) \
         + (1.0 / 8.0) * F_kab(Q_re, Q_re, Q_im) \
         + (1.0 / 4.0) * F_kab(Q_im, Q_re, Q_re)
    return torch.cat([G_re, G_im], dim=1)


def unphysical_fraction_np(l2_q_lin: np.ndarray, l2_q_pred: np.ndarray) -> float:
    """Physical-consistency diagnostic (reviewer ablation, Sec. 4 of Step 6's
    auto-generated report — the criterion is stated there and this is its
    implementation): the fraction of test rows for which the model predicts

        ||Q_nl_pred|| > ||Q_lin||

    i.e. a total modal response LARGER than the linear (no cubic-stiffness)
    response at the same forcing.  A hardening cubic nonlinearity on a
    passive structure stiffens the resonance and detunes it away from the
    drive frequency; it does not manufacture extra response amplitude out of
    nothing, so ||Q_nl|| > ||Q_lin|| at a given row is energetically
    inconsistent with the confirmed all-hardening rotor (Step 3: 36/36
    clean-hardening 1B backbone, unidirectional-sweep confirmation).

    This holds by construction for the residual-form models (C, D, E): the
    prediction starts at Q_lin and the learned correction is gated near 0 in
    the linear-response regime (`linear_anchor_loss_D`), so large spurious
    amplification is structurally discouraged.  It is NOT guaranteed for the
    direct-prediction models (A, B), which are free to output any Q_nl.

    l2_q_lin, l2_q_pred : (N,) L2 norms — same convention as `l2_t`/`l2_p`
    returned by `evaluate_split` (use `_l2_per_sample_np` on Q_lin to get
    l2_q_lin from the physical-unit Q_lin array).
    """
    if l2_q_lin.size == 0:
        return float('nan')
    return float(np.mean(l2_q_pred > l2_q_lin))


def physics_residual_loss(Q_pred_phys: torch.Tensor,
                            Q_lin_phys: torch.Tensor,
                            omega: torch.Tensor,
                            K_sec_diag: torch.Tensor,
                            M_sec_diag: torch.Tensor,
                            omega_modes: torch.Tensor,
                            zeta: float,
                            K3_sec: Optional[torch.Tensor],
                            K3_idx: Optional[torch.Tensor],
                            F_p99_per_sample: torch.Tensor) -> torch.Tensor:
    """v5.2 — REAL PINN residual on the model's CURRENT prediction, with a
    per-row L2-relative normaliser (not the broken F_p99 of v3.x–v5.1).

        R(θ) = Z(ω) Q_pred(θ) − F − F_NL_K3(Q_pred(θ))

    where:
        Z(ω) = K − ω² M + i ω C    (closed-form for diagonal modal damping)
        F    = Z(ω) Q_lin           (the linear forcing that produced this
                                      training row's Q_lin — recovered exactly)
        F_NL_K3(Q) = 1st-harmonic AFT projection of (1/6) Σ_k qk² K3[k] q
                      evaluated at q(t) = Q_re cos(ωt) + Q_im sin(ωt)
                      — recomputed from Q_pred every forward pass; gradients
                      flow through it.

    K3 may be None — in that case the linear residual is used (catches
    "Q_pred wildly off Q_lin" but doesn't enforce the cubic).

    ────────────────────────────────────────────────────────────────────
    v5.2 BUG 11 fix — F_p99 normaliser was the WRONG quantity
    ────────────────────────────────────────────────────────────────────
    v3.x–v5.1 normalised the residual by `F_p99_per_sample`, a per-mode
    99-th percentile read from Step4_5_calibration.npz.  But that
    calibration script reads HDF5's `residual_force` column, which Step 4
    line 1681 documents as the *cubic K3 nonlinear force* G_NL — NOT the
    linear forcing F = Z·Q_lin that the residual's natural scale matches.

    Empirically, with K_sec_diag mean ≈ 8.9e7 and Q_p99 ≈ 2e-5:
        |F| = |Z·Q_lin| ≈ 1780   off-resonance
                       ≈ 7      at resonance
        |G_NL|         ≈ 0.24   per mode (calibration F_p99 ≈ 1.7 / √50)
    so the normaliser was 30× to 7000× too small.  The squared loss then
    exploded by 10³ to 10⁷ ×, dominating the data loss; pinn_loss_softcap
    saturated the magnitude but couldn't correct the *direction* of the
    gradient, leaving B (the PINN baseline) stuck at a wrong-physics local
    minimum and underperforming the plain MLP A on mistuned stages.

    v5.2 normaliser: per-row L2-relative.  For each row b,
        loss_b = ‖R_b‖² / (max(‖F_b‖², ‖Z·Q_pred_b‖²) + ε)
    The denominator is the natural scale of the equation for THIS row,
    computed inside the loss (no external calibration needed).  Using
    max(‖F‖, ‖Z·Q_pred‖) avoids division-by-tiny when |F| is small at
    resonance OR when Q_pred is small at the first epoch with random
    init.  This is exactly the relative-residual convention Step 4's
    HBM solver itself uses for its convergence test.

    The signature still takes `F_p99_per_sample` so the call-site doesn't
    need to change, but the argument is IGNORED in v5.2.
    """
    n        = K_sec_diag.size(0)
    omega_b  = omega.unsqueeze(1)
    K        = K_sec_diag.unsqueeze(0)
    M        = M_sec_diag.unsqueeze(0)
    Cdiag    = (2.0 * zeta * omega_modes * M_sec_diag).unsqueeze(0)
    Z_re     = K - omega_b*omega_b * M
    Z_im     = omega_b * Cdiag
    Q_lin_re, Q_lin_im = _split_reim(Q_lin_phys,  n)
    Q_pred_re, Q_pred_im = _split_reim(Q_pred_phys, n)

    # F = Z(ω) Q_lin   (linear forcing that produced this row's Q_lin)
    F_re = Z_re * Q_lin_re - Z_im * Q_lin_im
    F_im = Z_re * Q_lin_im + Z_im * Q_lin_re

    # Z(ω) Q_pred
    ZQ_re = Z_re * Q_pred_re - Z_im * Q_pred_im
    ZQ_im = Z_re * Q_pred_im + Z_im * Q_pred_re

    # F_NL_K3(Q_pred) — autograd-traced AFT projection of cubic force
    if K3_sec is not None and K3_idx is not None:
        G = hbm_nl_force_K3_h1(Q_pred_phys, K3_sec, K3_idx, n)
        G_re, G_im = _split_reim(G, n)
    else:
        G_re = torch.zeros_like(ZQ_re)
        G_im = torch.zeros_like(ZQ_im)

    # PINN residual: Z·Q_pred − F − F_NL_K3(Q_pred)  →  should be ≈ 0
    err_re = ZQ_re - F_re - G_re
    err_im = ZQ_im - F_im - G_im

    # ── v5.2 per-row L2-relative normalisation ─────────────────────────
    # Numerator: row-summed squared residual.
    err_l2 = (err_re*err_re + err_im*err_im).sum(dim=1)              # (B,)
    # Denominator: natural scale of the equation per row.  Use whichever
    # of ‖F‖² and ‖Z·Q_pred‖² is larger so we don't divide by ~0 at
    # resonance (where ‖F‖ is tiny but ‖Z·Q_pred‖ stays moderate) nor
    # at random init (where ‖Z·Q_pred‖ is tiny but ‖F‖ is moderate).
    F_l2  = (F_re *F_re   + F_im *F_im  ).sum(dim=1)                 # (B,)
    ZQ_l2 = (ZQ_re*ZQ_re  + ZQ_im*ZQ_im ).sum(dim=1)                 # (B,)
    scale2 = torch.maximum(F_l2, ZQ_l2) + 1e-30                       # (B,)
    return (err_l2 / scale2).mean()



def monotone_loss_D(Q_pred_norm: torch.Tensor,
                      mode_idx: torch.Tensor,
                      force_uot: torch.Tensor,
                      n_sec: int) -> torch.Tensor:
    """DEPRECATED in v3.3 — kept for backwards-compat with old checkpoints.

    The v3.2 monotone loss compared neighbouring rows in (mode, u/t) sort
    order and required non-decreasing |Q_nl| as u/t increased.  But within
    a batch the neighbours have different ω, EO, and pattern.  Across ω
    the FRF |Q_nl| LEGITIMATELY decreases with u/t to the right of the
    bent peak (hardening foldover) — so this penalty was fighting real
    physics.  This is precisely why D underperformed C on Stages 3 & 4
    in the v3.2 ablation.

    v3.3 replaces this with `linear_anchor_loss_D` below, which enforces
    the correct linear limit (Q_nl → Q_lin as u/t → 0) without making any
    statement about behaviour across ω.

    Returning 0 so any v3.2 calling code still works without crashing,
    but it contributes nothing.
    """
    return torch.tensor(0.0, device=Q_pred_norm.device)


def residual_aux_loss(dQ_nn_norm: torch.Tensor,
                       Q_true_norm: torch.Tensor,
                       Q_lin_norm: torch.Tensor,
                       gamma_gate: Optional[torch.Tensor] = None) -> torch.Tensor:
    """v3.4 NEW (v5.0 BUG 9 corrected) — Forces the residual NN core to
    actually learn the true residual ΔQ_true = (Q_nl − Q_lin) in normalised
    units, properly accounting for the γ·g multiplier.

    v3.4 / v4.0 bug:
        The prediction is Q_pred = Q_lin + γ·g·dQ_nn.
        The v4.0 target was: dQ_nn ≈ (Q_nl − Q_lin)
        But since Q_pred = Q_lin + γ·g·dQ_nn, the correct target for dQ_nn
        is: dQ_nn ≈ (Q_nl − Q_lin) / (γ·g)
        With γ·g ~ 0.1–0.5 during early training, the v4.0 target was
        systematically UNDERSHOOTING.  The NN learnt a response that, after
        multiplication by γ·g, was too small.  On NL stages this meant the
        aux loss was pushing dQ_nn toward (Q_nl - Q_lin) while the main data
        loss wanted it at (Q_nl - Q_lin)/(γ·g) — gradient conflict.

    v5.0 fix: correct the target by dividing by γ·g.  We detach γ·g
    (so the gradient of the target wrt γ/gate parameters is zero — we
    only want dQ_nn to move, not γ or gate to shrink to make the target
    easier).  Floor at 1e-3 to avoid division-by-zero at gate~0.

    Args
    ----
    dQ_nn_norm  : (B, 2*n_sec) — raw NN output BEFORE γ·g, in norm units
    Q_true_norm : (B, 2*n_sec) — Q_nl (true) in norm units
    Q_lin_norm  : (B, 2*n_sec) — Q_lin in norm units
    gamma_gate  : (B, 1) or None — the γ·g product (detached from graph)
                  If None, falls back to v4.0 behaviour (no correction).

    Returns
    -------
    Scalar loss (Huber).
    """
    true_residual = Q_true_norm - Q_lin_norm          # (B, 2*n_sec)
    if gamma_gate is not None:
        # Correct the target: dQ_nn should predict residual / (γ·g)
        scale = gamma_gate.detach().clamp(min=1e-3)   # (B, 1), no gradient
        target = true_residual / scale
        # Clamp target to a reasonable range to prevent numerical blow-up
        # when γ·g is very small (e.g. first epoch before gate opens).
        # The natural scale of dQ_nn_norm is O(1) so ±10 is a safe cap.
        target = target.clamp(-10.0, 10.0)
    else:
        target = true_residual
    return F.smooth_l1_loss(dQ_nn_norm, target, beta=0.05)


def linear_anchor_loss_D(residual_term_norm: torch.Tensor,
                          force_uot: torch.Tensor,
                          uot_threshold: float = 1.5e-4) -> torch.Tensor:
    """v3.3 — Replaces v3.2's broken monotone loss for Model C.

    Physics: at small force amplitude (u/t → 0), cubic-hardening
    nonlinearity vanishes (the cubic energy U_NL ∝ (u/t)⁴ → 0), so the
    full FRF must reduce to the linear FRF: Q_nl → Q_lin.

    For Model C this means the residual term γ_k · g_k(α) · dQ_nl must
    vanish at low u/t.  The amplitude gate g_k(α) is supposed to do this,
    but its sigmoid form never quite reaches zero.  This loss explicitly
    penalises ‖γ·g·dQ_nl‖² for rows with u/t < threshold, forcing the
    network to drive the residual to genuine zero in the linear regime.

    Why this is correct physics where the v3.2 monotone loss was wrong:
      • It makes a statement about a SINGLE ROW (this row's u/t is small,
        therefore this row's residual must be small).
      • No comparison across rows with different (ω, EO, pattern).  No
        opinion about the FRF shape — just about the linear limit.
      • Doesn't conflict with hardening foldover at any frequency.

    Args
    ----
    residual_term_norm : (B, 2*n_sec) — γ·g·dQ_nl in normalised units
    force_uot          : (B,)         — u/t for each row
    uot_threshold      : float         — below this, enforce ≈ 0

    Returns
    -------
    Scalar loss (mean of squared residual norms over low-u/t rows; 0 if
    the batch contains no low-u/t rows).
    """
    if residual_term_norm.numel() == 0 or residual_term_norm.shape[0] == 0:
        return torch.tensor(0.0, device=residual_term_norm.device)
    low_force_mask = (force_uot.abs() < uot_threshold)
    if int(low_force_mask.sum().item()) == 0:
        return torch.tensor(0.0, device=residual_term_norm.device)
    sel = residual_term_norm[low_force_mask]
    # Soft scaling: weight by (1 - u/t / threshold) so the very lowest
    # forces are penalised hardest, with a smooth taper to threshold.
    weight = 1.0 - (force_uot[low_force_mask].abs() / uot_threshold).clamp(0., 1.)
    per_row = (sel * sel).sum(dim=1)                  # (n_low,)
    return (per_row * weight).mean()


def pinn_loss_softcap(L_phys: torch.Tensor, cap: float = 10.0) -> torch.Tensor:
    """v3.3 — Smoothly saturate the PINN loss above a cap to prevent
    one bad batch from destroying training.

    The v3.2 run showed Model B's Stage-3 PINN loss spiking to 56 in
    epoch 4 of the ramp (with w_phys=0.06, that's 3.4 added to a data
    loss of 0.0007 — total dominance), causing val R² to crash to -0.6
    and never recover.  The earlier 1e6 cap was effectively unreachable.

    This applies a smooth log saturation:
        L'  = L                  if L ≤ cap
        L'  = cap + log(1 + L − cap)   if L > cap
    Gradients are still well-defined (1 / (1 + L − cap) above the cap),
    so training continues; but a single bad batch can't blow up.
    """
    if not torch.isfinite(L_phys):
        return torch.tensor(0.0, device=L_phys.device)
    if L_phys.item() <= cap:
        return L_phys
    excess = L_phys - cap
    return cap + torch.log1p(excess)


def data_loss(Q_pred_norm, Q_true_norm) -> torch.Tensor:
    """v3.4 — Huber (smooth_l1) with beta=0.05 (was 1.0 in v3.3).

    Q_lin / Q_nl are normalised by Q_l2_p99 ≈ 2e-5; in normalised units the
    typical residual is 1e-3 to 1e-2.  Huber with beta=1.0 is *identical to
    MSE* for any input < 1.0 — the v3.3 "Huber" gave zero outlier robustness
    because the threshold was 100× the data scale.

    With beta=0.05 (≈50× the median residual, ≈2× the worst typical sample):
      • |x| < 0.05  →  0.5 x² / 0.05 = 10 x²    (quadratic, smooth gradient)
      • |x| ≥ 0.05  →  |x| − 0.025              (linear, robust to outliers)

    This is the actual Huber regime that helps R² on small Stage-1/3 test
    sets where one bad sample currently dominates SStot.
    """
    return F.smooth_l1_loss(Q_pred_norm, Q_true_norm, beta=0.05)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  METRICS                                                                  ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
def _l2_per_sample_np(re: np.ndarray, im: np.ndarray, chunk=8192) -> np.ndarray:
    n = re.shape[0]
    if n == 0: return np.zeros(0, dtype=np.float32)
    out = np.empty(n, dtype=np.float32)
    for lo in range(0, n, chunk):
        hi = min(lo + chunk, n)
        rr = np.einsum('ij,ij->i', re[lo:hi], re[lo:hi])
        ii = np.einsum('ij,ij->i', im[lo:hi], im[lo:hi])
        np.sqrt(rr + ii, out=out[lo:hi])
    return out


def _metrics_block(y_t: np.ndarray, y_p: np.ndarray, eps=1e-10) -> Dict[str, float]:
    diff = y_t - y_p
    var  = float(((y_t - y_t.mean())**2).sum()) + eps
    R2    = float(1.0 - float((diff*diff).sum()) / var)
    rng_v = float(y_t.max() - y_t.min()) + eps
    NRMSE = float(np.sqrt(float((diff*diff).mean())) / rng_v)
    MAPE  = float(np.mean(np.abs(diff) / np.maximum(np.abs(y_t), eps)) * 100.0)
    SMAPE = float(np.mean(200.0 * np.abs(diff) / (np.abs(y_t) + np.abs(y_p) + eps)))
    return dict(R2=R2, MAPE=MAPE, SMAPE=SMAPE, NRMSE=NRMSE, n=int(y_t.size))


def metrics_all(y_t: np.ndarray, y_p: np.ndarray,
                 mode_per_sample: Optional[np.ndarray] = None,
                 eo_per_sample:   Optional[np.ndarray] = None,
                 force_lvl_per_sample: Optional[np.ndarray] = None,
                 n_modes: int = 5, n_eos: int = 5, n_levels: int = 10,
                 do_ci: bool = False, n_boot: int = 300,
                 seed: int = 0) -> Dict[str, Any]:
    out = _metrics_block(y_t, y_p)
    if do_ci and y_t.size >= 100:
        rng = np.random.default_rng(seed)
        n   = y_t.size
        r2s = []
        mapes = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            yt, yp = y_t[idx], y_p[idx]
            mb = _metrics_block(yt, yp)
            r2s.append(mb['R2']); mapes.append(mb['MAPE'])
        r2s = np.asarray(r2s); mapes = np.asarray(mapes)
        out['R2_ci95']   = (float(np.percentile(r2s, 2.5)), float(np.percentile(r2s, 97.5)))
        out['MAPE_ci95'] = (float(np.percentile(mapes, 2.5)), float(np.percentile(mapes, 97.5)))
    if mode_per_sample is not None:
        out['per_mode'] = {}
        for m in range(n_modes):
            mask = mode_per_sample == m
            if mask.sum() >= 10:
                out['per_mode'][int(m)] = _metrics_block(y_t[mask], y_p[mask])
    if eo_per_sample is not None:
        out['per_eo'] = {}
        for e in range(n_eos):
            mask = eo_per_sample == e
            if mask.sum() >= 10:
                out['per_eo'][int(e)] = _metrics_block(y_t[mask], y_p[mask])
    if force_lvl_per_sample is not None:
        out['per_level'] = {}
        for lv in range(n_levels):
            mask = force_lvl_per_sample == lv
            if mask.sum() >= 10:
                out['per_level'][int(lv)] = _metrics_block(y_t[mask], y_p[mask])
    return out


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  BATCHING / EVAL                                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
def _move_batch(batch: Dict[str, torch.Tensor], device: torch.device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


class MixedBatchSampler:
    """Curriculum-aware: each call returns a batch composed of
    (stage_id, count) parts according to cfg['curriculum_ratios'][s_active]."""
    def __init__(self, stages: Dict[int, StageTensors], active: int,
                 ratios: Dict[int, float], batch_size: int, n_steps: int, seed: int):
        self.stages = stages
        # filter ratios to stages that exist & have train data
        self.ratios = {k: v for k, v in ratios.items()
                        if k in stages and stages[k].train_idx.numel() > 0}
        s = sum(self.ratios.values())
        self.ratios = {k: v/s for k, v in self.ratios.items()}
        self.batch_size = batch_size
        self.n_steps = n_steps
        self.rng = np.random.default_rng(seed)
        self.active = active
        # Allocate counts
        keys = sorted(self.ratios.keys())
        running = 0
        layout = []
        for i, k in enumerate(keys):
            if i < len(keys) - 1:
                c = int(round(batch_size * self.ratios[k]))
                running += c
            else:
                c = batch_size - running
            if c > 0: layout.append((k, c))
        self.layout = layout

    def info(self) -> str:
        return ', '.join(f"S{k}:{c}" for k, c in self.layout)

    def sample_batch(self, meta: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        parts = []
        for k, c in self.layout:
            s = self.stages[k]
            tr = s.train_idx.numpy()
            pick = self.rng.choice(tr, size=c, replace=(len(tr) < c))
            parts.append((s, pick))

        def cat(fn):
            return torch.cat([fn(s, torch.from_numpy(p)) for s, p in parts], 0)

        b = dict(
            mode_idx     = cat(lambda s,p: s.mode_idx[p]).long(),
            eo_idx       = cat(lambda s,p: s.eo_idx[p]).long(),
            force_uot    = cat(lambda s,p: s.force_uot[p]),
            log_uot_norm = cat(lambda s,p: s.log_uot_norm[p]),
            omega        = cat(lambda s,p: s.omega[p]),
            omega_tilde  = cat(lambda s,p: s.omega_tilde[p]),
            direction    = cat(lambda s,p: s.direction[p]),
            pattern_id   = cat(lambda s,p: s.pattern_id[p]),
            delta        = cat(lambda s,p: s.delta[p]),
            Q_lin        = cat(lambda s,p: s.Q_lin[p]),
            Q_nl         = cat(lambda s,p: s.Q_nl[p]),
            Q_h3         = cat(lambda s,p: s.Q_h3[p]),
            Fres         = cat(lambda s,p: s.Fres[p]),
        )
        # Stage-source flag for selectively applying physics on NL rows
        is_nl_parts = []
        for k, c in self.layout:
            is_nl_parts.append(torch.full((c,), 1.0 if k in (3, 4) else 0.0))
        b['is_nl'] = torch.cat(is_nl_parts, 0)

        # Per-mode percentile scales
        Q_p99 = torch.from_numpy(meta['Q_p99_per_mode'])[b['mode_idx']]
        F_p99 = torch.from_numpy(meta['F_p99_per_mode'])[b['mode_idx']]
        om_lin = torch.from_numpy(meta['omega_lin_per_mode']).float()[b['mode_idx']]
        b['Q_p99'] = Q_p99
        b['F_p99'] = F_p99
        b['omega_lin'] = om_lin
        scale = Q_p99.unsqueeze(1)
        b['Q_lin_norm'] = b['Q_lin'] / scale
        b['Q_nl_norm']  = b['Q_nl']  / scale
        b['Q_h3_norm']  = b['Q_h3']  / scale
        return b


def evaluate_split(model: nn.Module, stage: StageTensors, meta: Dict[str, Any],
                    cfg: Dict[str, Any], device: torch.device,
                    idx: torch.Tensor, batch_size: int = 4096
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run model on the rows in `idx`; return:
       l2_q_true (N,), l2_q_pred (N,),
       mode (N,), eo (N,), force_lvl_idx (N,), pred_full (N, 2*n_sec)
    """
    model.eval()
    n_sec = meta['n_sec']
    Q_p99 = torch.from_numpy(meta['Q_p99_per_mode']).to(device)
    om_lin = torch.from_numpy(meta['omega_lin_per_mode']).float().to(device)
    n = idx.numel()
    if n == 0:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty, empty.astype(np.int64), empty.astype(np.int64), empty.astype(np.int64), np.zeros((0, 2*n_sec), dtype=np.float32)
    # Pre-allocate arrays (predictions saved verbatim)
    l2_t = np.empty(n, dtype=np.float32)
    l2_p = np.empty(n, dtype=np.float32)
    mode_arr = np.empty(n, dtype=np.int64)
    eo_arr   = np.empty(n, dtype=np.int64)
    lvl_arr  = np.empty(n, dtype=np.int64)
    pred_arr = np.empty((n, 2*n_sec), dtype=np.float32)

    write = 0
    with torch.no_grad():
        for lo in range(0, n, batch_size):
            hi = min(lo + batch_size, n)
            sel = idx[lo:hi]
            mi = stage.mode_idx[sel].to(device, non_blocking=True).long()
            ei = stage.eo_idx[sel].to(device, non_blocking=True).long()
            uot = stage.force_uot[sel].to(device, non_blocking=True)
            log_uot = stage.log_uot_norm[sel].to(device, non_blocking=True)
            om = stage.omega[sel].to(device, non_blocking=True)
            ot = stage.omega_tilde[sel].to(device, non_blocking=True)
            dr = stage.direction[sel].to(device, non_blocking=True)
            de = stage.delta[sel].to(device, non_blocking=True)
            Q_lin   = stage.Q_lin[sel].to(device, non_blocking=True)
            Q_nl_t  = stage.Q_nl[sel].to(device, non_blocking=True)
            scale = Q_p99[mi].unsqueeze(1)
            b = dict(mode_idx=mi, eo_idx=ei, force_uot=uot,
                     log_uot_norm=log_uot, omega=om, omega_tilde=ot,
                     direction=dr, delta=de, Q_lin=Q_lin,
                     Q_lin_norm=Q_lin/scale, Q_nl_norm=Q_nl_t/scale)
            pred = model(b)
            Q_pred_norm = pred['Q_nl_pred']
            Q_pred = (Q_pred_norm * scale).cpu().numpy()
            # L2 norms
            re_t, im_t = Q_nl_t[:, :n_sec].cpu().numpy(), Q_nl_t[:, n_sec:].cpu().numpy()
            re_p, im_p = Q_pred[:, :n_sec],            Q_pred[:, n_sec:]
            l2_t[write:write+(hi-lo)] = _l2_per_sample_np(re_t, im_t)
            l2_p[write:write+(hi-lo)] = _l2_per_sample_np(re_p, im_p)
            mode_arr[write:write+(hi-lo)] = mi.cpu().numpy()
            eo_arr  [write:write+(hi-lo)] = ei.cpu().numpy()
            # force level idx is not in StageTensors directly; compute via uot
            uot_np = uot.cpu().numpy()
            lvl_arr[write:write+(hi-lo)] = np.argmin(
                np.abs(meta['force_levels'][None, :] - uot_np[:, None]), axis=1)
            pred_arr[write:write+(hi-lo)] = Q_pred
            write += (hi - lo)
    return l2_t, l2_p, mode_arr, eo_arr, lvl_arr, pred_arr


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  TRAINING                                                                 ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
class Trainer:
    def __init__(self, model: nn.Module, letter: str,
                 stages: Dict[int, StageTensors], meta: Dict[str, Any],
                 cfg: Dict[str, Any], out_dir: Path, device: torch.device):
        self.model  = model.to(device)
        self.letter = letter
        self.stages = stages
        self.meta   = meta
        self.cfg    = cfg
        self.out    = out_dir
        self.device = device
        # v6.2 — 5-model factorial ablation flags (sequential A…E labels).
        #   use_phys    : the HBM physics-residual term is in the loss.
        #                 B (PINN), C (R-PINN), E (R-PINN no-curric).  NOT D:
        #                 D is the physics-free residual control by design.
        #   use_anchor  : linear-anchor loss (needs a residual_term) — every
        #                 residual-form model: C, D, E.
        #   is_residual : residual architecture ⇒ residual-aux loss fires — C,D,E.
        self.use_phys      = (letter in ('B', 'C', 'E'))
        self.use_anchor    = (letter in ('C', 'D', 'E'))   # v3.3: replaces use_monotone
        self.is_residual   = (letter in ('C', 'D', 'E'))

        # v3.3: per-model PINN ceiling and grad-clip.  Model B (PINN-only,
        # no residual structure) needs a gentler training regime — it has
        # nowhere to "park" the linear answer, so the PINN gradient is
        # destabilising at full weight.
        if letter == 'B':
            self.w_phys_max              = float(cfg.get('w_phys_max_B',        cfg['w_phys_max']))
            self.grad_clip               = float(cfg.get('grad_clip_B',         cfg['grad_clip']))
            self.pinn_softcap            = float(cfg.get('pinn_loss_softcap_B', cfg.get('pinn_loss_softcap', 5.0)))
            self.data_warmup_ep_override = int  (cfg.get('data_warmup_epochs_B', cfg['data_warmup_epochs']))
            self.ramp_phys_ep_override   = int  (cfg.get('ramp_phys_epochs_B',  cfg['ramp_phys_epochs']))
            self.pinn_tuned_only_frac    = float(cfg.get('pinn_tuned_only_frac_B', 0.5))
            print(f"  Model B schedule: w_phys_max={self.w_phys_max:.3f}  "
                  f"grad_clip={self.grad_clip:.2f}  softcap={self.pinn_softcap:.1f}  "
                  f"warmup={self.data_warmup_ep_override}  ramp={self.ramp_phys_ep_override}  "
                  f"tuned_only_frac={self.pinn_tuned_only_frac:.2f}")
        else:
            self.w_phys_max              = float(cfg['w_phys_max'])
            self.grad_clip               = float(cfg['grad_clip'])
            self.pinn_softcap            = float(cfg.get('pinn_loss_softcap', 5.0))
            self.data_warmup_ep_override = None
            self.ramp_phys_ep_override   = None
            self.pinn_tuned_only_frac    = 0.0
        self.K_sec_diag = torch.from_numpy(meta['K_sec_diag']).float().to(device)
        self.M_sec_diag = torch.from_numpy(meta['M_sec_diag']).float().to(device)
        self.omega_modes = (2.0 * math.pi *
                            torch.from_numpy(meta['freqs_sec']).float().to(device))
        self.zeta = float(meta['zeta'])
        # K3 tensor — kept on the device so the PINN loss can recompute the
        # cubic NL force on the network's CURRENT prediction.  This is what
        # makes B / C / E actually physics-informed (vs regression against a
        # frozen Step-4 target).  K3 is (n_dirs, n_sec, n_sec) ≈ 50×50×50 ≈
        # 0.5 MB float32 — fits trivially.
        K3_arr = meta.get('K3_sec', None)
        K3_idx_arr = meta.get('K3_idx', None)
        if K3_arr is not None and K3_idx_arr is not None:
            self.K3_sec = torch.from_numpy(K3_arr).float().to(device)
            self.K3_idx = torch.from_numpy(K3_idx_arr).long().to(device)
            print(f"  ⚡ K3 tensor on device for PINN loss: "
                  f"{tuple(self.K3_sec.shape)}, idx_len={self.K3_idx.numel()}")
        else:
            self.K3_sec = None; self.K3_idx = None
            print("  ⚠ K3 tensor not available — physics loss will be linear-only")
        self.metrics_jsonl = self.out / f'metrics_{self.letter}.jsonl'
        try: self.metrics_jsonl.write_text('')
        except Exception: pass
        self.history: List[Dict[str, Any]] = []
        self.retention: Dict[str, Any] = {}    # populated after each stage

    def _persist(self, rec: Dict[str, Any]) -> None:
        try:
            with self.metrics_jsonl.open('a', encoding='utf-8') as f:
                f.write(json.dumps(_scrub(rec)) + '\n')
        except Exception as e:
            print(f"      ⚠  persist failed: {e}")

    def _val_R2(self, stage_id: int, val_cap: int) -> Tuple[float, float, float]:
        """Quick val R² on stage's val_idx (capped)."""
        stage = self.stages[stage_id]
        val_idx = stage.val_idx
        if val_idx.numel() == 0:
            return float('nan'), float('nan'), float('nan')
        if val_idx.numel() > val_cap:
            rng = np.random.default_rng(self.cfg['seed'] + stage_id)
            sel = rng.choice(val_idx.numpy(), size=val_cap, replace=False)
            val_idx = torch.from_numpy(np.sort(sel))
        l2_t, l2_p, _, _, _, _ = evaluate_split(self.model, stage, self.meta,
                                                  self.cfg, self.device,
                                                  val_idx, self.cfg['eval_batch_size'])
        if l2_t.size == 0: return float('nan'), float('nan'), float('nan')
        m = _metrics_block(l2_t, l2_p)
        return m['R2'], m['MAPE'], m['NRMSE']

    def train_stage(self, sid: int, n_epochs: int, time_budget: float,
                      n_steps_per_epoch: int,
                      ratios_override: Optional[Dict[int, float]] = None
                      ) -> Dict[str, Any]:
        cfg, meta = self.cfg, self.meta
        # v6.1: no-curriculum models (F) pass an explicit single-stage ratio so
        # they train purely on the Stage-4 distribution instead of the mixed
        # curriculum ratios in cfg['curriculum_ratios'].
        ratios = (dict(ratios_override) if ratios_override is not None
                  else cfg['curriculum_ratios'][f's{sid}'])
        sampler = MixedBatchSampler(self.stages, sid, ratios,
                                     cfg['batch_size'], n_steps_per_epoch,
                                     seed=cfg['seed'] + sid * 1000)
        print(f"  Curriculum: {sampler.info()}  "
              f"({n_steps_per_epoch} steps × {n_epochs} ep)")

        opt = torch.optim.AdamW(self.model.parameters(),
                                 lr=cfg['lr'], weight_decay=cfg['weight_decay'])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, n_epochs * n_steps_per_epoch),
            eta_min=cfg['lr'] * cfg['cosine_min_lr_factor'])

        is_nl = sid in (3, 4)
        # v4.0: per-model warmup / ramp for PINN (B)
        _warmup_default = cfg['data_warmup_epochs']
        _ramp_default   = cfg['ramp_phys_epochs']
        warmup_ep = ((self.data_warmup_ep_override if self.data_warmup_ep_override
                       else _warmup_default) if is_nl else 0)
        ramp_ep   = (self.ramp_phys_ep_override if self.ramp_phys_ep_override
                      else _ramp_default)
        min_ep_for_best = warmup_ep + max(1, ramp_ep // 3)

        per_stage_key = f'early_stop_patience_s{sid}'
        patience = int(cfg.get(per_stage_key, cfg['early_stop_patience']))
        if patience > 0:
            print(f"  Early stop: patience={patience} after best (min_ep={min_ep_for_best+1})")

        # v3.4 NEW: hard min-epoch floor — never early-stop before this
        # absolute epoch count.  Critical for residual models (C, D, E) on
        # linear stages, where they otherwise stop after 20 epochs without
        # actually fitting the feature pathway.
        min_ep_floor = int(cfg.get(f'min_epochs_s{sid}', 0))
        if min_ep_floor > 0:
            print(f"  Hard floor: at least {min_ep_floor} epochs before early-stop is allowed")

        # v3.4: lookup of residual_aux weight (fires on residual models C, D, E)
        w_residual_aux = float(cfg.get('w_residual_aux', 0.0)) if self.is_residual else 0.0
        if w_residual_aux > 0:
            print(f"  Residual aux loss: w={w_residual_aux:.2f} on dQ_nn_raw vs (Q_nl − Q_lin)")

        t_stage = time.time()
        best = dict(val_R2=-np.inf, epoch=-1, state=None,
                     val_MAPE=float('nan'), val_NRMSE=float('nan'))
        ep_log = []
        epochs_since_best = 0

        for ep in range(n_epochs):
            t_ep = time.time()
            self.model.train()
            sums = dict(loss=0., data=0., phys=0., h3=0.,
                         anchor=0., aux=0.)
            n_steps = 0

            # Weight schedule
            # v5.0 BUG 10: For PINN (B), phys weight can fire on linear stages too
            # (S2+ based on phys_stage_threshold_B).  Keep a conservative cap so
            # it doesn't interfere with data learning on linear stages.
            phys_stage_thresh_B = int(cfg.get('phys_stage_threshold_B', 3))
            b_linear_phys = (self.letter == 'B' and sid >= phys_stage_thresh_B and not is_nl)
            if is_nl:
                if ep < warmup_ep:
                    w_phys = 0.0; w_anchor = 0.0
                    ramp_t = 0.0; phase = 'warmup'
                else:
                    ramp_t = min(1.0, (ep - warmup_ep + 1) / max(1, ramp_ep))
                    # v4.0: per-model w_phys_max ceiling
                    w_phys = cfg['w_phys_init'] + ramp_t*(self.w_phys_max - cfg['w_phys_init'])
                    w_anchor = cfg['w_anchor_init'] + ramp_t*(cfg['w_anchor_max'] - cfg['w_anchor_init'])
                    phase = f'ramp={ramp_t:.2f}'
            elif b_linear_phys:
                ramp_t = min(1.0, ep / max(1, ramp_ep))
                w_phys = ramp_t * min(self.w_phys_max * 0.25, 0.02)
                w_anchor = 0.0
                phase = f'lin_phys={w_phys:.3e}'
            else:
                w_phys = 0.0; w_anchor = 0.0; ramp_t = 0.0; phase = 'linear'

            for step in range(n_steps_per_epoch):
                b = _move_batch(sampler.sample_batch(meta), self.device)
                pred = self.model(b)
                Q_pred_norm = pred['Q_nl_pred']
                Q_h3_norm   = pred['Q_h3_pred']

                L_data = data_loss(Q_pred_norm, b['Q_nl_norm'])
                L_h3   = data_loss(Q_h3_norm,   b['Q_h3_norm'])
                L_phys_t   = torch.tensor(0.0, device=self.device)
                L_anchor_t = torch.tensor(0.0, device=self.device)
                L_aux_t    = torch.tensor(0.0, device=self.device)   # v3.4

                # v3.4 NEW: residual auxiliary loss (residual models C, D, E)
                # Forces dQ_nn_raw to actually predict the true residual
                # ΔQ = Q_nl − Q_lin in normalised units, regardless of γ·g.
                # v5.0 BUG 9: pass gamma_gate so the target is corrected to
                # (Q_nl − Q_lin) / (γ·g), not just (Q_nl − Q_lin).
                if w_residual_aux > 0 and 'dQ_nn_raw' in pred:
                    gamma_gate_prod = pred.get('gamma_gate_product', None)
                    L_aux_t = residual_aux_loss(
                        pred['dQ_nn_raw'],
                        b['Q_nl_norm'],
                        b['Q_lin_norm'],
                        gamma_gate=gamma_gate_prod)

                # v5.0 BUG 10: For PINN (B), apply physics from stage >= phys_stage_threshold_B.
                # On linear stages (S1/S2) the K3 term is zero (K3 force = 0 at linear),
                # so the PINN residual becomes R = Z·Q_pred - Z·Q_lin = Z·(Q_pred - Q_lin).
                # This is trivially zero when Q_pred ≈ Q_lin — exactly what we want B
                # to learn first.  On S3/S4 the K3 term adds the nonlinear physics signal.
                phys_stage_thresh = int(self.cfg.get('phys_stage_threshold_B', 3))
                if self.letter == 'B':
                    # B fires physics on any stage ≥ threshold
                    phys_eligible = (sid >= phys_stage_thresh)
                else:
                    phys_eligible = is_nl  # D/A/C: only NL stages

                if phys_eligible:
                    nl_mask_phys = (b['is_nl'] > 0.5) if is_nl else torch.ones(
                        b['mode_idx'].shape[0], dtype=torch.bool, device=self.device)
                else:
                    nl_mask_phys = torch.zeros(
                        b['mode_idx'].shape[0], dtype=torch.bool, device=self.device)

                if self.use_phys and w_phys > 0 and nl_mask_phys.any():
                    # v4.0: PINN (B) → tuned-only physics in first fraction of ramp.
                    if (self.letter == 'B'
                            and self.pinn_tuned_only_frac > 0
                            and ramp_t < self.pinn_tuned_only_frac):
                        phys_mask = nl_mask_phys & (b['pattern_id'] < 0)
                    else:
                        phys_mask = nl_mask_phys
                    if phys_mask.any():
                        Q_pred_phys = Q_pred_norm * b['Q_p99'].unsqueeze(1)
                        # For linear stages (S1/S2 in B's extended phys range),
                        # pass K3=None so only the linear Z·Q residual is computed.
                        K3_for_loss = (self.K3_sec if is_nl else None)
                        K3_idx_for_loss = (self.K3_idx if is_nl else None)
                        L_phys_raw = physics_residual_loss(
                            Q_pred_phys[phys_mask], b['Q_lin'][phys_mask],
                            b['omega'][phys_mask],
                            self.K_sec_diag, self.M_sec_diag,
                            self.omega_modes, self.zeta,
                            K3_for_loss, K3_idx_for_loss,
                            b['F_p99'][phys_mask])
                        L_phys_t = pinn_loss_softcap(L_phys_raw, cap=self.pinn_softcap)


                # v3.4: linear-anchor restricted to threshold 5e-5 (only L1)
                if self.use_anchor and w_anchor > 0 and 'residual_term' in pred:
                    L_anchor_t = linear_anchor_loss_D(
                        pred['residual_term'],
                        b['force_uot'],
                        uot_threshold=cfg.get('anchor_uot_threshold', 5e-5))

                L = (cfg['w_data'] * L_data
                      + w_phys * L_phys_t
                      + cfg['w_h3'] * L_h3
                      + w_anchor * L_anchor_t
                      + w_residual_aux * L_aux_t)        # v3.4 NEW

                if not torch.isfinite(L):
                    opt.zero_grad(set_to_none=True)
                    continue

                opt.zero_grad(set_to_none=True)
                L.backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                opt.step(); sched.step()

                sums['loss'] += L.item(); sums['data'] += L_data.item()
                sums['phys'] += float(L_phys_t.item()); sums['h3'] += L_h3.item()
                sums['anchor'] += float(L_anchor_t.item())
                sums['aux']    += float(L_aux_t.item())   # v3.4
                n_steps += 1

            avgs = {k: v/max(1, n_steps) for k, v in sums.items()}

            val_R2 = float('nan'); val_MAPE = float('nan'); val_NRMSE = float('nan')
            if (ep + 1) % cfg['eval_every'] == 0 or ep == n_epochs - 1:
                val_R2, val_MAPE, val_NRMSE = self._val_R2(sid, cfg['val_cap'])

            t_used = time.time() - t_ep
            print(f"    ep {ep+1:03d}/{n_epochs:03d}  loss={avgs['loss']:.3e}  "
                  f"data={avgs['data']:.2e}  phys={avgs['phys']:.2e}  "
                  f"h3={avgs['h3']:.2e}  "
                  f"anchor={avgs['anchor']:.2e}  aux={avgs['aux']:.2e}  "
                  f"[{phase}]  |  "
                  f"val R²={val_R2:.4f}  MAPE={val_MAPE:5.2f}%  "
                  f"NRMSE={val_NRMSE:.3e}  [{fmt_time(t_used)}]")

            rec = dict(model=self.letter, stage=sid, epoch=ep+1, time_s=t_used,
                        loss=avgs['loss'], data=avgs['data'],
                        phys=avgs['phys'], h3=avgs['h3'],
                        anchor=avgs['anchor'],
                        aux=avgs['aux'],                          # v3.4
                        val_R2=val_R2, val_MAPE=val_MAPE, val_NRMSE=val_NRMSE,
                        w_phys=w_phys, w_anchor=w_anchor,
                        w_residual_aux=w_residual_aux,            # v3.4
                        phase=phase, lr=opt.param_groups[0]['lr'])
            ep_log.append(rec); self._persist(rec)

            improved = False
            # v3.4: configurable min_delta (was hard-coded 1e-5).  1e-4 prevents
            # patience reset on noise.
            min_delta = float(cfg.get('early_stop_min_delta', 1e-5))
            if (not math.isnan(val_R2) and ep >= min_ep_for_best
                    and val_R2 > best['val_R2'] + min_delta):
                best.update(val_R2=val_R2, val_MAPE=val_MAPE, val_NRMSE=val_NRMSE,
                             epoch=ep+1,
                             state={k: v.detach().cpu().clone()
                                    for k, v in self.model.state_dict().items()})
                improved = True
            elif (not math.isnan(val_R2) and ep >= min_ep_for_best
                    and val_R2 > best['val_R2']):
                # Tiny improvement: update weights but don't reset patience
                best.update(val_R2=val_R2, val_MAPE=val_MAPE, val_NRMSE=val_NRMSE,
                             epoch=ep+1,
                             state={k: v.detach().cpu().clone()
                                    for k, v in self.model.state_dict().items()})
            # v3.4: do NOT early-stop until ep >= min_ep_floor (absolute count).
            # This is independent of `min_ep_for_best` (which was based on warmup
            # + ramp).  For C/D this is the single most important fix —
            # without it they early-stop at epoch 20 on linear stages.
            ep_passed_floor = (ep + 1 >= min_ep_floor)
            if (patience > 0 and ep >= min_ep_for_best
                    and ep_passed_floor and not math.isnan(val_R2)):
                epochs_since_best = 0 if improved else epochs_since_best + 1
                if epochs_since_best >= patience and ep + 1 < n_epochs:
                    print(f"    ⏹ early stop: val R² stagnant for {patience} epochs "
                          f"(after min_ep_floor={min_ep_floor})")
                    break

            elapsed = time.time() - t_stage
            if elapsed > time_budget and ep + 1 < n_epochs:
                print(f"    ⏱ time budget {fmt_time(time_budget)} exceeded "
                      f"({fmt_time(elapsed)} used)")
                break

        if best['state'] is not None:
            self.model.load_state_dict(best['state'])
            print(f"  ★ best epoch={best['epoch']}  val R²={best['val_R2']:.4f}  "
                  f"MAPE={best['val_MAPE']:5.2f}%  NRMSE={best['val_NRMSE']:.3e}")
        else:
            print("  ⚠ no best epoch tracked — keeping final weights")

        if cfg['save_ckpt']:
            ckpt = self.out / f'ckpt_{self.letter}_stage{sid}.pt'
            torch.save(dict(state=self.model.state_dict(),
                             best_epoch=best['epoch'],
                             best_val_R2=best['val_R2'],
                             history=ep_log, stage=sid, letter=self.letter), ckpt)
            print(f"  saved ckpt {ckpt.name}")

        # Retention probe: evaluate on test of all earlier stages
        retention = {}
        for prev_sid in range(1, sid + 1):
            if prev_sid in self.stages:
                l2t, l2p, _, _, _, _ = evaluate_split(
                    self.model, self.stages[prev_sid], self.meta, self.cfg,
                    self.device, self.stages[prev_sid].test_idx,
                    self.cfg['eval_batch_size'])
                if l2t.size > 0:
                    retention[f's{prev_sid}'] = _metrics_block(l2t, l2p)
        self.retention[f'after_s{sid}'] = retention
        print(f"  retention (test-set R² after S{sid}):  " +
              "  ".join(f"S{k[1:]}={v['R2']:.4f}" for k, v in retention.items()))

        return dict(stage=sid, best=dict(val_R2=best['val_R2'],
                                            val_MAPE=best['val_MAPE'],
                                            val_NRMSE=best['val_NRMSE'],
                                            epoch=best['epoch']),
                     history=ep_log, elapsed_s=time.time()-t_stage,
                     retention=retention)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  PER-MODEL DRIVER                                                         ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
def train_one_model(letter: str, stages: Dict[int, StageTensors],
                      meta: Dict[str, Any], cfg: Dict[str, Any],
                      out_dir: Path, device: torch.device,
                      is_main: bool, t0_overall: float, budget_s: float
                      ) -> Dict[str, Any]:
    hdr(f"TRAINING MODEL {letter} ({MODEL_CLASSES[letter].name})  "
        f"{'★ MAIN ★' if is_main else '(ablation)'}")

    set_seed(cfg['seed'] + ord(letter))
    cls = MODEL_CLASSES[letter]
    # v4.0: MLP (A) gets higher dropout from cfg['dropout_A'] to prevent
    # overfitting on small test sets (S1=167 rows, S3=161 rows).
    model_cfg = dict(cfg)
    if letter == 'A' and 'dropout_A' in cfg:
        model_cfg['dropout'] = cfg['dropout_A']
        print(f"  Model A: using dropout={model_cfg['dropout']:.2f} (from dropout_A)")
    model = cls(meta['n_modes'], meta['n_eos'], meta['n_blades'], meta['n_sec'], model_cfg)
    n_p = sum(p.numel() for p in model.parameters())
    print(f"  {cls.name}: {n_p:,} parameters")
    trainer = Trainer(model, letter, stages, meta, cfg, out_dir, device)

    stage_results: Dict[int, Any] = {}
    # v6.2: E (R-PINN, no-curriculum) trains ONLY on Stage 4, with the SAME
    # total epoch/time budget C spends across all four stages.  Every other
    # model walks the full 1→2→3→4 curriculum.
    no_curric = (letter in NO_CURRICULUM_MODELS)
    stage_iter = [4] if no_curric else [1, 2, 3, 4]
    if no_curric:
        print(f"  ⚠ Model {letter}: NO-CURRICULUM control — training on "
              f"Stage 4 only (ratios={{4:1.0}}), total budget = Σ(all stages).")
    for sid in stage_iter:
        if sid not in stages: continue
        stage_lbl = (f"Stage {sid} (no-curriculum, Stage-4-only)"
                     if no_curric else f"Stage {sid}/4 — {STAGE_NAMES[sid]}")
        sub(stage_lbl)
        n_active = stages[sid].train_idx.numel()
        if no_curric:
            # Pure Stage-4 sampling; grant the summed budget of all stages so
            # C − E isolates the schedule, not the compute.
            ratios = {4: 1.0}
            n_ep = sum(cfg['epochs'][f's{k}'] for k in (1, 2, 3, 4))
            stage_time_budget = sum(cfg['time_budget'][f's{k}'] for k in (1, 2, 3, 4))
        else:
            ratios = cfg['curriculum_ratios'][f's{sid}']
            n_ep = cfg['epochs'][f's{sid}']
            stage_time_budget = cfg['time_budget'][f's{sid}']
        active_ratio = ratios.get(sid, 1.0)
        eff = max(1, int(round(n_active / max(active_ratio, 0.01) / cfg['batch_size'])))
        n_steps = max(6, min(eff, cfg['n_steps_per_epoch_max']))

        elapsed = time.time() - t0_overall
        remaining = budget_s - elapsed
        bud = min(stage_time_budget, remaining * 0.90)
        bud = max(bud, 30)

        try:
            res = trainer.train_stage(sid, n_ep, bud, n_steps,
                                       ratios_override=(ratios if no_curric else None))
        except Exception as e:
            traceback.print_exc()
            res = dict(stage=sid, best=dict(val_R2=float('nan'), epoch=-1),
                        history=[], elapsed_s=0.0, error=str(e), retention={})
        stage_results[sid] = res
        _release_memory()

    # ── Final TEST evaluation per stage ─────────────────────────────────────
    sub(f"Model {letter} — TEST-set evaluation")
    test_metrics: Dict[str, Any] = {}
    test_predictions: Dict[str, Any] = {}
    unphysical_frac: Dict[str, float] = {}
    for sid in (1, 2, 3, 4):
        if sid not in stages: continue
        st = stages[sid]
        try:
            l2t, l2p, mode_arr, eo_arr, lvl_arr, pred_full = evaluate_split(
                trainer.model, st, meta, cfg, device, st.test_idx,
                cfg['eval_batch_size'])
            if l2t.size == 0:
                continue
            # v4.0: always compute CI; use more bootstrap iterations for small test sets
            # (reveals whether MLP's high R² on small sets like S1/S3 is reliable)
            n_boot_ci = 500 if l2t.size < 300 else 300
            mres = metrics_all(l2t, l2p,
                                mode_per_sample=mode_arr,
                                eo_per_sample=eo_arr,
                                force_lvl_per_sample=lvl_arr,
                                n_modes=meta['n_modes'],
                                n_eos=meta['n_eos'],
                                n_levels=int(meta['force_levels'].size),
                                do_ci=True, n_boot=n_boot_ci,
                                seed=cfg['seed'] + sid)
            test_metrics[f'stage{sid}'] = mres
            # Physical-consistency diagnostic (reviewer ablation, Sec. 4):
            # fraction of test rows with ||Q_nl_pred|| > ||Q_lin|| — see
            # unphysical_fraction_np docstring.
            n_sec = meta['n_sec']
            Q_lin_test = st.Q_lin[st.test_idx].numpy()
            l2_q_lin = _l2_per_sample_np(Q_lin_test[:, :n_sec], Q_lin_test[:, n_sec:])
            uf = unphysical_fraction_np(l2_q_lin, l2p)
            unphysical_frac[f'stage{sid}'] = uf
            print(f"    unphysical (||Q_nl||>||Q_lin||): "
                  + (f"{100.0*uf:.2f}%" if np.isfinite(uf) else "n/a"))
            if cfg['save_predictions']:
                test_predictions[f'stage{sid}'] = dict(
                    indices = st.test_idx.numpy().astype(np.int64),
                    pred    = pred_full,
                    mode    = mode_arr, eo = eo_arr, lvl = lvl_arr,
                    l2_true = l2t, l2_pred = l2p,
                )
            # v4.0: always show CI (reveals reliability of R² for small test sets)
            ci_r2 = (f"  CI95=[{mres['R2_ci95'][0]:.4f},{mres['R2_ci95'][1]:.4f}]"
                     if 'R2_ci95' in mres else "  CI95=n/a")
            print(f"  Stage {sid}: R²={mres['R2']:.4f}{ci_r2}  "
                  f"MAPE={mres['MAPE']:.2f}%  NRMSE={mres['NRMSE']:.3e}  (n={mres['n']:,})")
        except Exception as e:
            traceback.print_exc()
            print(f"  ⚠ stage {sid} test eval failed: {e}")

    # ── Blind-spot evaluation ───────────────────────────────────────────────
    sub(f"Model {letter} — BLIND-SPOT evaluation")
    blind_metrics: Dict[str, Any] = {}
    blind_predictions: Dict[str, Any] = {}
    for sid in (3, 4):
        if sid not in stages: continue
        st = stages[sid]
        for bs_idx, attr_name in enumerate(['blind1_idx', 'blind2_idx'], start=1):
            idx = getattr(st, attr_name)
            if idx is None or idx.numel() == 0: continue
            l2t, l2p, mode_arr, eo_arr, lvl_arr, pred_full = evaluate_split(
                trainer.model, st, meta, cfg, device, idx,
                cfg['eval_batch_size'])
            if l2t.size == 0: continue
            mres = metrics_all(l2t, l2p,
                                mode_per_sample=mode_arr,
                                eo_per_sample=eo_arr,
                                n_modes=meta['n_modes'], n_eos=meta['n_eos'])
            key = f'stage{sid}_BS{bs_idx}'
            blind_metrics[key] = mres
            if cfg['save_predictions']:
                blind_predictions[key] = dict(
                    indices=idx.numpy().astype(np.int64),
                    pred=pred_full, mode=mode_arr, eo=eo_arr, lvl=lvl_arr,
                    l2_true=l2t, l2_pred=l2p,
                )
            print(f"  Stage {sid} BS{bs_idx}: R²={mres['R2']:.4f}  "
                  f"MAPE={mres['MAPE']:.2f}%  NRMSE={mres['NRMSE']:.3e}  "
                  f"(n={mres['n']:,})")

    # ── Failed-rows inference (no GT — physics residual scored later) ──────
    sub(f"Model {letter} — FAILED-rows inference")
    failed_predictions: Dict[str, Any] = {}
    for sid in (3, 4):
        if sid not in stages: continue
        st = stages[sid]
        if st.failed_idx is None or st.failed_idx.numel() == 0: continue
        l2t, l2p, mode_arr, eo_arr, lvl_arr, pred_full = evaluate_split(
            trainer.model, st, meta, cfg, device, st.failed_idx,
            cfg['eval_batch_size'])
        if pred_full.shape[0] == 0: continue
        if cfg['save_predictions']:
            failed_predictions[f'stage{sid}'] = dict(
                indices=st.failed_idx.numpy().astype(np.int64),
                pred=pred_full, mode=mode_arr, eo=eo_arr, lvl=lvl_arr,
            )
        print(f"  Stage {sid}: predicted on {pred_full.shape[0]:,} non-converged rows "
              f"(physics residual scored in Step 5b)")

    # ── Save predictions ────────────────────────────────────────────────────
    if cfg['save_predictions']:
        for tag, payload in [('test', test_predictions),
                              ('blind', blind_predictions),
                              ('failed', failed_predictions)]:
            if not payload: continue
            arrays = {}
            for k, sub_d in payload.items():
                for arr_name, arr_val in sub_d.items():
                    arrays[f'{k}__{arr_name}'] = arr_val
            np.savez_compressed(out_dir / f'predictions_{letter}_{tag}.npz', **arrays)
            print(f"  saved predictions_{letter}_{tag}.npz")

    # ── Inference bundle ────────────────────────────────────────────────────
    gamma_vals = None; gate_vals = None; gate_a = None; gate_b = None
    if hasattr(trainer.model, 'gamma_logits'):
        with torch.no_grad():
            gamma_vals = torch.sigmoid(trainer.model.gamma_logits).cpu().numpy().tolist()
    if hasattr(trainer.model, 'gate_a'):
        gate_a = trainer.model.gate_a.detach().cpu().numpy().tolist()
        gate_b = trainer.model.gate_b.detach().cpu().numpy().tolist()
        # v5.0: gate_a / gate_b are (n_modes, n_eos) — sample gate curves per (mode, eo).
        log_grid = np.log10(meta['force_levels'])
        gate_vals = {}
        for m in range(meta['n_modes']):
            gate_vals[int(m)] = {}
            for e in range(meta['n_eos']):
                # gate_a[m] is a list of length n_eos in the 2D case
                a_m = gate_a[m][e] if isinstance(gate_a[m], list) else gate_a[m]
                b_m = gate_b[m][e] if isinstance(gate_b[m], list) else gate_b[m]
                curve = 1.0 / (1.0 + np.exp(-(a_m*log_grid + b_m)))
                gate_vals[int(m)][int(e)] = curve.tolist()

    arch_cfg = dict(width=cfg['width'], depth=cfg['depth'],
                     mode_emb_dim=cfg['mode_emb_dim'], eo_emb_dim=cfg['eo_emb_dim'],
                     delta_enc_dim=cfg['delta_enc_dim'],
                     # legacy alias for old loaders:
                     use_qlin_shape=cfg.get('use_qlin_shape', False),
                     # v5.2: per-model feature mode (the actual mode used at train time
                     # is on trainer.model.feat.qlin_mode, captured below)
                     qlin_feature_mode=str(getattr(trainer.model.feat, 'qlin_mode', 'none')),
                     dropout=cfg['dropout'])
    bundle = dict(
        model_letter=letter, model_class=cls.__name__, model_name=cls.name,
        state_dict={k: v.cpu() for k, v in trainer.model.state_dict().items()},
        arch_cfg=arch_cfg,
        n_modes=meta['n_modes'], n_eos=meta['n_eos'],
        n_blades=meta['n_blades'], n_sec=meta['n_sec'],
        selected_modes=meta['selected_modes'].tolist(),
        selected_eos=meta['selected_eos'].tolist(),
        f_lin_per_mode=meta['f_lin_per_mode'].tolist(),
        omega_lin_per_mode=meta['omega_lin_per_mode'].tolist(),
        halfwidth_rel=float(meta['halfwidth_rel']),
        Q_p99_per_mode=meta['Q_p99_per_mode'].tolist(),
        F_p99_per_mode=meta['F_p99_per_mode'].tolist(),
        H_p99_per_mode=meta['H_p99_per_mode'].tolist(),
        freqs_sec=meta['freqs_sec'].tolist(),
        K_sec_diag=meta['K_sec_diag'].tolist(),
        M_sec_diag=meta['M_sec_diag'].tolist(),
        force_levels=meta['force_levels'].tolist(),
        gamma_per_mode=gamma_vals,
        gate_a_per_mode=gate_a, gate_b_per_mode=gate_b,
        gate_curves_per_mode=gate_vals,
        test_metrics=_scrub(test_metrics),
        blind_metrics=_scrub(blind_metrics),
        # NOT run through _scrub: the bundle is torch.save'd (pickle), not
        # JSON, so real float('nan') is fine to store — and Step 6 needs an
        # actual NaN (not None) to filter with np.isfinite() when a stage
        # was skipped (empty test split).
        unphysical_frac=dict(unphysical_frac),
        retention=_scrub(trainer.retention),
        n_params=n_p,
        train_seed=cfg['seed'] + ord(letter),
        timestamp=time.strftime('%Y-%m-%d %H:%M:%S'),
    )
    bp = out_dir / f'model_bundle_{letter}.pt'
    torch.save(bundle, bp)
    print(f"  saved bundle {bp.name}")

    # Per-model report
    report = dict(letter=letter, model_name=cls.name, n_params=n_p,
                   stage_results=stage_results, test_metrics=test_metrics,
                   blind_metrics=blind_metrics, retention=trainer.retention,
                   gamma_per_mode=gamma_vals, gate_curves_per_mode=gate_vals,
                   is_main=is_main)
    rp = out_dir / f'report_{letter}.json'
    with rp.open('w', encoding='utf-8') as f:
        json.dump(_scrub(report), f, indent=2)
    print(f"  saved {rp.name}")

    return report


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  ABLATION TABLE / SUMMARY                                                 ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
def _ablation_metric_index(reports: List[Dict[str, Any]]
                            ) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """by_letter[letter][stage] = {R2, MAPE, NRMSE, n, R2_ci, MAPE_ci, name}."""
    idx: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for rep in reports:
        L = rep.get('letter')
        if L is None:
            continue
        per_stage: Dict[int, Dict[str, Any]] = {}
        for sid in (1, 2, 3, 4):
            tm = rep.get('test_metrics', {}).get(f'stage{sid}', {})
            if not tm:
                continue
            per_stage[sid] = dict(
                R2=tm.get('R2'), MAPE=tm.get('MAPE'), NRMSE=tm.get('NRMSE'),
                n=tm.get('n'),
                R2_ci=tm.get('R2_ci95') or [None, None],
                MAPE_ci=tm.get('MAPE_ci95') or [None, None],
                name=rep.get('model_name', L),
            )
        idx[L] = per_stage
    return idx


def _factor_delta(by: Dict[str, Dict[int, Dict[str, Any]]],
                   hi: str, lo: str, sid: int) -> Optional[Dict[str, float]]:
    """ΔR²/ΔMAPE between two models at a stage.  `hi` is the model expected to
    be better.  Returns None if either endpoint is missing.  Sign convention:
    dR2 > 0 and dMAPE_red > 0 mean `hi` is better than `lo`."""
    if hi not in by or lo not in by:
        return None
    if sid not in by[hi] or sid not in by[lo]:
        return None
    h, l = by[hi][sid], by[lo][sid]
    if h['R2'] is None or l['R2'] is None:
        return None
    dR2 = float(h['R2']) - float(l['R2'])
    dMAPE_red = None
    if h['MAPE'] is not None and l['MAPE'] is not None:
        dMAPE_red = float(l['MAPE']) - float(h['MAPE'])   # positive = hi improves
    return dict(hi=hi, lo=lo, stage=sid,
                R2_hi=float(h['R2']), R2_lo=float(l['R2']), dR2=dR2,
                MAPE_hi=(None if h['MAPE'] is None else float(h['MAPE'])),
                MAPE_lo=(None if l['MAPE'] is None else float(l['MAPE'])),
                dMAPE_reduction=dMAPE_red)


def write_ablation_table(reports: List[Dict[str, Any]], out_dir: Path) -> None:
    csv_path  = out_dir / 'ablation_table.csv'
    md_path   = out_dir / 'step5_summary.md'
    fact_path = out_dir / 'ablation_factorial.csv'

    rows = []
    for rep in reports:
        for sid in (1, 2, 3, 4):
            tm = rep.get('test_metrics', {}).get(f'stage{sid}', {})
            if not tm: continue
            r2_ci = tm.get('R2_ci95') or [None, None]
            mp_ci = tm.get('MAPE_ci95') or [None, None]
            rows.append([rep['letter'], rep['model_name'], sid,
                          tm.get('R2'), r2_ci[0], r2_ci[1],
                          tm.get('MAPE'), mp_ci[0], mp_ci[1],
                          tm.get('SMAPE'), tm.get('NRMSE'), tm.get('n')])
    if rows:
        import csv
        with csv_path.open('w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['letter','name','stage','R2','R2_lo','R2_hi',
                         'MAPE','MAPE_lo','MAPE_hi','SMAPE','NRMSE','n'])
            for row in rows: w.writerow(row)
        print(f"  saved {csv_path.name}")

    # ── v6.2 FACTORIAL DECOMPOSITION (reviewer comment #4) ───────────────────
    # One-factor-at-a-time isolation.  Each factor is measured by a comparison
    # whose two endpoints differ in exactly ONE ingredient.
    #   residual_formulation : D − A  (both physics-free)
    #   physics_loss         : C − D  (both residual-form + curriculum)
    #   curriculum           : C − E  (identical architecture + loss)
    # Plus the two LEGACY (confounded) gaps the reviewer referenced:
    #   legacy_physics_on_plain : B − A  ("PINN − MLP")
    #   legacy_resid+curric     : C − B  ("R-PINN − PINN")
    by = _ablation_metric_index(reports)
    factor_defs = [
        ('residual_formulation', 'D', 'A',
         'Residual form + linear anchor (physics held OUT): D − A'),
        ('physics_loss',         'C', 'D',
         'HBM physics-residual loss (architecture held FIXED): C − D'),
        ('curriculum',           'C', 'E',
         'Staged curriculum (same model + loss + budget): C − E'),
        ('legacy_physics_on_plain_MLP', 'B', 'A',
         'LEGACY confounded — physics added to plain MLP: B − A'),
        ('legacy_residual+anchor+curriculum', 'C', 'B',
         'LEGACY confounded — residual+anchor+curriculum on top of PINN: C − B'),
    ]
    fact_records: List[Dict[str, Any]] = []
    for fac_name, hi, lo, desc in factor_defs:
        for sid in (1, 2, 3, 4):
            d = _factor_delta(by, hi, lo, sid)
            if d is None:
                continue
            fact_records.append(dict(factor=fac_name, description=desc,
                                      comparison=f'{hi}-{lo}', **d))
    if fact_records:
        import csv
        with fact_path.open('w', newline='', encoding='utf-8') as f:
            cols = ['factor', 'comparison', 'stage', 'description',
                    'R2_hi', 'R2_lo', 'dR2',
                    'MAPE_hi', 'MAPE_lo', 'dMAPE_reduction', 'hi', 'lo']
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for rec in fact_records:
                w.writerow({k: rec.get(k) for k in cols})
        print(f"  saved {fact_path.name}")

    # ── Markdown summary ─────────────────────────────────────────────────────
    md_lines = ["# Step 5 Ablation Summary (v6.1 — factorial)\n"]
    md_lines.append("## Headline table\n")
    md_lines.append("| Letter | Model | Stage | R² | MAPE % | NRMSE |  n  |")
    md_lines.append("|---|---|---|---|---|---|---|")
    for letter, name, sid, R2, _, _, MAPE, _, _, SMAPE, NRMSE, n in rows:
        md_lines.append(f"| {letter} | {name} | {sid} | "
                          f"{(R2 or 0):.4f} | {(MAPE or 0):.2f} | "
                          f"{(NRMSE or 0):.3e} | {(n or 0):,} |")

    # Factorial block (Stage 4 = mistuned + nonlinear = the hardest regime).
    md_lines.append("\n## Factorial ablation — one factor at a time (Stage 4)\n")
    md_lines.append("Each row changes exactly one ingredient; Δ is the effect "
                    "of ADDING that ingredient (positive ΔR² / positive MAPE "
                    "reduction ⇒ the ingredient helps).\n")
    md_lines.append("| Factor | Comparison | ΔR² | ΔMAPE (reduction, pp) | "
                    "R²(with) | R²(without) |")
    md_lines.append("|---|---|---|---|---|---|")

    def _row_for(fac_name, hi, lo):
        d = _factor_delta(by, hi, lo, 4)
        if d is None:
            md_lines.append(f"| {fac_name} | {hi}−{lo} | _n/a (model "
                            f"missing)_ |  |  |  |")
            return None
        dm = ('n/a' if d['dMAPE_reduction'] is None
              else f"{d['dMAPE_reduction']:+.2f}")
        md_lines.append(f"| {fac_name} | {hi}−{lo} | {d['dR2']:+.4f} | {dm} | "
                        f"{d['R2_hi']:.4f} | {d['R2_lo']:.4f} |")
        return d

    d_resid = _row_for('residual formulation', 'D', 'A')
    d_phys  = _row_for('physics loss',         'C', 'D')
    d_curr  = _row_for('curriculum',           'C', 'E')
    md_lines.append("\n_Legacy (confounded) comparisons, for continuity with "
                    "earlier drafts:_\n")
    md_lines.append("| Confounded gap | Comparison | ΔR² | ΔMAPE (reduction, pp) |")
    md_lines.append("|---|---|---|---|")
    leg_BA = _factor_delta(by, 'B', 'A', 4)
    leg_DB = _factor_delta(by, 'C', 'B', 4)
    for lbl, d in [('physics on plain MLP', leg_BA),
                    ('residual+anchor+curriculum on PINN', leg_DB)]:
        if d is None:
            md_lines.append(f"| {lbl} | — | _n/a_ | _n/a_ |")
        else:
            dm = ('n/a' if d['dMAPE_reduction'] is None
                  else f"{d['dMAPE_reduction']:+.2f}")
            md_lines.append(f"| {lbl} | {d['hi']}−{d['lo']} | "
                            f"{d['dR2']:+.4f} | {dm} |")

    # ── Honest, data-driven interpretation ───────────────────────────────────
    md_lines.append("\n## Interpretation (computed from the numbers above)\n")
    interp: List[str] = []

    # Clean isolation: which of residual-form vs physics-loss contributes more?
    if d_resid is not None and d_phys is not None:
        r_eff, p_eff = d_resid['dR2'], d_phys['dR2']
        if abs(p_eff) > abs(r_eff):
            bigger, smaller = 'physics loss (C−D)', 'residual formulation (D−A)'
            beff, seff = p_eff, r_eff
        else:
            bigger, smaller = 'residual formulation (D−A)', 'physics loss (C−D)'
            beff, seff = r_eff, p_eff
        interp.append(
            f"- **Residual formulation vs physics loss (clean OFAT).** With the "
            f"architecture held fixed, the physics loss changes Stage-4 R² by "
            f"{p_eff:+.4f} (C−D); with physics held out, the residual formulation "
            f"changes R² by {r_eff:+.4f} (D−A). The **{bigger}** is the larger "
            f"single contributor here ({beff:+.4f} vs {seff:+.4f} for the "
            f"{smaller}). This is measured, not asserted.")
    else:
        interp.append(
            "- **Residual formulation vs physics loss (clean OFAT).** Not "
            "computable — models D and/or C/A were not all trained in this run. "
            "Run with `--models C,A,B,D,E` to populate this comparison.")

    # Curriculum
    if d_curr is not None:
        interp.append(
            f"- **Curriculum.** Removing the staged curriculum (train the same "
            f"R-PINN directly on Stage 4, model E) changes Stage-4 R² by "
            f"{d_curr['dR2']:+.4f} relative to the curriculum-trained R-PINN "
            f"(C−E). A positive value means the curriculum helps at equal total "
            f"budget; a value near zero means the schedule is not the source of "
            f"the gain on the in-distribution Stage-4 test (check the retention "
            f"and blind-spot tables for where the curriculum pays off).")
    else:
        interp.append(
            "- **Curriculum.** Not computable — model E (no-curriculum R-PINN) "
            "was not trained in this run.")

    # Reviewer's specific correction about the legacy narrative.
    if leg_BA is not None and leg_DB is not None:
        ba, db = leg_BA['dR2'], leg_DB['dR2']
        if abs(ba) > abs(db):
            interp.append(
                f"- **Correction to the legacy narrative (reviewer comment #4).** "
                f"In the old three-model comparison the PINN−MLP gap (B−A, "
                f"ΔR²={ba:+.4f}) is **larger** than the R-PINN−PINN gap (C−B, "
                f"ΔR²={db:+.4f}). So in that confounded reading the **physics "
                f"loss** carries more of the improvement than the step that adds "
                f"the residual anchor (plus curriculum) on top of the PINN. Any "
                f"text implying the residual anchor is the dominant contributor "
                f"in the B→C comparison is inconsistent with these numbers and "
                f"has been corrected; the clean OFAT rows above are the "
                f"attribution the paper should quote.")
        else:
            interp.append(
                f"- **Legacy narrative check (reviewer comment #4).** Here the "
                f"R-PINN−PINN gap (C−B, ΔR²={db:+.4f}) is at least as large as "
                f"the PINN−MLP gap (B−A, ΔR²={ba:+.4f}). Note that C−B still "
                f"bundles the residual anchor, curriculum, and D's gate together, "
                f"so it is NOT a clean measure of the residual anchor alone — use "
                f"the OFAT rows (D−A, C−D, C−E) for attribution.")
    else:
        interp.append(
            "- **Legacy narrative check.** Not computable — models A/B/C were "
            "not all trained in this run.")

    interp.append(
        "- **Design note.** D and C are the *same* network; they differ only in "
        "whether the HBM physics term is in the loss. E and C are the *same* "
        "network and the *same* loss; they differ only in the training schedule "
        "(E gets the summed budget of all four stages, spent entirely on Stage "
        "4). So each Δ above isolates a single ingredient.")

    md_lines.extend(interp)
    md_path.write_text('\n'.join(md_lines) + '\n', encoding='utf-8')
    print(f"  saved {md_path.name}")


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  MAIN                                                                     ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
# =====================================================================
# EMBEDDED MECHANICAL ANALYSIS (former Step5Mechanical.py), base64.
# Exec'd in an isolated namespace after training so its top-level
# symbols (main, hdr, load_*, matplotlib rcParams) never collide with
# the trainer.  Produces paper tables (A1-A6), figures (F1-F8) and a
# markdown summary under <out>/analysis/.
# =====================================================================
import base64 as _b64
_MECHANICAL_B64 = (
    "IiIiCj09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09ClNURVAgNiDigJQgTWVjaGFuaWNhbCAmIE5vbmxpbmVhcml0eSBBbmFseXNpcyBvZiB0aGUgU3RlcC01IEFibGF0"
    "aW9uCj09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09ClBvc3QtaG9jIGFuYWx5c2lzIHNjcmlwdC4gIE9wZXJhdGVzIEVOVElSRUxZIG9uIGFscmVhZHktc2F2ZWQgU3Rl"
    "cC01IG91dHB1dHM6CgogICAgKiBzdGVwNV9yZXN1bHRzLmpzb24gICAgICAgICAgIChwZXItc3RhZ2UgLyBwZXItbGV2ZWwgLyBwZXItbW9kZSAvIGJsaW5kIG1ldHJpY3MpCiAgICAqIGFibGF0aW9uX3RhYmxlLmNzdiAgICAgICAgICAgKGhlYWRsaW5lIFLCsiwg"
    "TUFQRSwgTlJNU0UgcGVyIG1vZGVsIMOXIHN0YWdlKQogICAgKiBzdGVwNF92YWxpZGF0aW9uX3JlcG9ydC5qc29uICh0cnV0aCB0aHJlc2hvbGRzLCB0b2xlcmFuY2VzKQoKSXQgZG9lcyBOT1QgcmVxdWlyZSB0cmFpbmVkIG1vZGVsIGJ1bmRsZXMgb3IgdGhlIEhE"
    "RjUgZGF0YXNldCwgc28geW91IGNhbiBydW4KaXQgYW55IHRpbWUgYWZ0ZXIgU3RlcCA1IGZpbmlzaGVzIOKAlCB0aGUgaGVhdnkgbGlmdGluZyBpcyBhbHJlYWR5IGluIHRoZSBKU09OLgoKV2hhdCBpdCBwcm9kdWNlcwotLS0tLS0tLS0tLS0tLS0tCkEuICBUQUJM"
    "RVMgKENTViwgcGFwZXItcmVhZHkpCiAgICBBMSAgcGVyLWxldmVsIG1lY2hhbmljYWwgcmVnaW1lIGNsYXNzaWZpY2F0aW9uICsgTkwgZG9zZQogICAgQTIgIHBlci0obW9kZWwsIHJlZ2ltZSkgaGVhZGxpbmU6IFLCsiwgTUFQRSwgTlJNU0UKICAgIEEzICBtaXN0"
    "dW5pbmfigJNOTCBjb3VwbGluZyBwZW5hbHR5IG1hdHJpeAogICAgQTQgIGJsaW5kLXNwb3QgZXh0cmFwb2xhdGlvbiBjb3N0CiAgICBBNSAgY2F0YXN0cm9waGljIGZvcmdldHRpbmcgKHJldGVudGlvbiBkcmlmdCkgcGVyIG1vZGVsCiAgICBBNiAgRC1SUElOTiBn"
    "YXRlIC8gzrMgYWxsb2NhdGlvbiBwZXIgKG1vZGUsIG1vZGUpIGNvdXBsaW5nCgpCLiAgRklHVVJFUyAoUE5HLCAzMDAgZHBpLCBwYXBlci1yZWFkeSkKICAgIEYxICBQZXItbGV2ZWwgUsKyKHUvdCkg4oCUIGFsbCB0aHJlZSBtb2RlbHMsIHdpdGggTkwtZG9zZSDO"
    "tV9OTCh1L3QpIG92ZXJsYXkKICAgIEYyICBQZXItbGV2ZWwgTUFQRSh1L3QpIOKAlCBsb2ctc2NhbGUsIHdpdGggcmVnaW1lIGJhbmRzIHNoYWRlZAogICAgRjMgIE1pc3R1bmluZ+KAk05MIGNvdXBsaW5nOiBnYXAgYmV0d2VlbiBTdGFnZS0yIGFuZCBTdGFnZS00"
    "IE1BUEUKICAgIEY0ICBCbGluZC1zcG90IGJhciBwbG90OiBpbi10cmFpbiB2cyBCUzEgKG9uc2V0KSB2cyBCUzIgKGRlZXApIE1BUEUKICAgIEY1ICBDYXRhc3Ryb3BoaWMtZm9yZ2V0dGluZyBoZWF0bWFwOiBtb2RlbCDDlyBzdGFnZSByZXRlbnRpb24gZHJpZnQK"
    "ICAgIEY2ICBELVJQSU5OIGdhdGUgbWF0cml4OiAzw5czIG1vZGUtbW9kZSBjb3VwbGluZyAoZ2FtbWEgKyBnYXRlIHNsb3BlKQogICAgRjcgIE1vZGUtMzUgRlJGIGZhbWlseTogdHVuZWQgdnMgbWlzdHVuZWQgcmVzcG9uc2UgcGVhayBzaGlmdCAmIGJlbmRpbmcK"
    "ICAgICAgICBhY3Jvc3MgdS90IGxldmVscyAoc3ludGhlc2l6ZWQgZnJvbSBTdGVwLTMgYmFja2JvbmUgY2FsaWJyYXRpb24pCiAgICBGOCAgQ29tcG9zaXRlICJoZWFkbGluZSIgNC1wYW5lbCBmaWd1cmUgZm9yIHRoZSBwYXBlcgoKQy4gIEEgTGFUZVgvTWFya2Rv"
    "d24gc3VtbWFyeSBmaWxlIChtZWNoYW5pY2FsX2FuYWx5c2lzX3N1bW1hcnkubWQpCiAgICBRdW90aW5nIHRoZSBudW1iZXJzIGluIHRoZSBvcmRlciB0aGUgcGFwZXIgd2lsbCBuZWVkIHRoZW0uCgpNZWNoYW5pY2FsIG1vZGVsIGJlaGluZCB0aGUgbWV0cmljcwot"
    "LS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLQpUaGUgU3RlcC0zIFJPTSBzdG9yZXMgYSBjdWJpYyBzdGlmZm5lc3MgdGVuc29yIEszIHN1Y2ggdGhhdCB0aGUgbW9kYWwKbm9ubGluZWFyIHJlc3RvcmluZyBmb3JjZSBvbiBtb2RlIG0gYXQgYW1wbGl0"
    "dWRlIHFfbSBpcwoKICAgIGZfTkxfbSAgfiAgSzNfbW1tIMK3IHFfbcKzCgpGb3IgYSBzaW5nbGUgcmVzb25hdG9yIHdpdGggbGluZWFyIHN0aWZmbmVzcyBLMSBhbmQgc21hbGwgY3ViaWMgY29ycmVjdGlvbiwKdGhlICJiYWNrYm9uZSIgcmVsYXRpb24gYmV0d2Vl"
    "biBwZWFrIGZyZXF1ZW5jeSBhbmQgYW1wbGl0dWRlIGlzCgogICAgzpRmL2YgIOKJiCAgKDMvOCkgwrcgKEszIC8gSzEpIMK3IHHCsiAgICAgICAgICAgIChOYXlmZWggJiBNb29rLCAxOTc5KQoKc28gzpRmIHNjYWxlcyBhcyAqKnHCsioqIOKAlCBlcXVpdmFsZW50"
    "bHkgYXMgKioodS90KcKyKiogc2luY2UgcSDiiJ0gdSAodGlwCmRpc3BsYWNlbWVudCkgYXQgcmVzb25hbmNlLiAgV2UgdXNlIHRoYXQgc2NhbGluZyB0bzoKCiAgKGkpICBkZWZpbmUgYSBwaHlzaWNhbGx5IGludGVycHJldGFibGUgTkwgZG9zZQogICAgICAgICAg"
    "ICDOtV9OTCh1L3QpICA9ICBzcXJ0KCB8zpRmX3RydXRoKHUvdCkgLyBmfCApCiAgICAgICB3aGljaCBpcyBtb25vdG9uaWNhbGx5IHJpc2luZyBpbiB1L3QgYW5kIHplcm8gaW4gdGhlIGxpbmVhciBsaW1pdDsKCiAgKGlpKSBzcGxpdCB0aGUgMTAgU3RlcC01IGZv"
    "cmNlIGxldmVscyBpbnRvIHRocmVlIHJlZ2ltZXM6CiAgICAgICAgICAgICJsaW5lYXIiICAgICAgICDOlGYvZiA8IDAuMDUgJQogICAgICAgICAgICAid2Vha2x5IE5MIiAgICAgMC4wNSAlIOKJpCDOlGYvZiA8IDAuNSAlCiAgICAgICAgICAgICJzdHJvbmdseSBO"
    "TCIgICDOlGYvZiDiiaUgMC41ICUKICAgICAgIHdpdGggdGhlIGJyZWFrcG9pbnRzIGNob3NlbiBmcm9tIFN0ZXAtMydzIG1lYXN1cmVkIG1vZGUtMzUgYmFja2JvbmUuCgogIChpaWkpIGFuY2hvciB0aGUgbW9kZS0zNSBGUkYgc3ludGhlc2l6ZXIgKFNlY3Rpb24g"
    "RjcpIHRvIHRoZSBjb3JyZWN0ZWQKICAgICAgICBjdWJpYyBjb2VmZmljaWVudCAoKzAuMzMzICUgYXQgdS90ID0gMC4xNjggJSwgdmlhIHRoZSBjbG9zZWQtZm9ybQogICAgICAgIERlbHRhIGYvZiA9ICgzLzgpKExhbWJkYS9LMSkgcV4yIGRlc2NyaWJpbmctZnVu"
    "Y3Rpb24gcmVsYXRpb24gLS0KICAgICAgICBOT1QgdGhlIHJhdyBTdGVwLTMgZWlnZW52YWx1ZS10cmFja2VkIGJhY2tib25lLCB3aGljaCBpcwogICAgICAgIGNvbnRhbWluYXRlZCBieSBjbHVzdGVyIG1vZGUtdmVlcmluZyBhYm92ZSB1L3Qgfj0gMC4wMjQlIG9u"
    "Y2UKICAgICAgICBvbmx5IDMgb2YgNTAgbW9kZXMgY2FycnkgdGhlIGNvcnJlY3RlZCBjb2VmZmljaWVudDsgc2VlCiAgICAgICAgZmVfdmFsaWRhdGlvbi9CQUNLQk9ORV9SRUNIRUNLX0FORF9TVEVQNV9GSVgubWQpIGJ5IHNvbHZpbmcgZm9yCiAgICAgICAgdGhl"
    "IHNpbmdsZSBjYWxpYnJhdGlvbiBjb25zdGFudCBhbHBoYSBzLnQuIERlbHRhIGYvZiA9IGFscGhhICoKICAgICAgICAodS90KV4yIGZpdHMuCgpUaGUgU3RlcC01IHNlbGVjdGVkIG1vZGVzIChwaHlzaWNhbCkgYXJlIFszNSwgMzQsIDMyXSB3aXRoIGVuZ2luZSBv"
    "cmRlcnMKWzgsIDUsIDldLiAgTW9kZSAzNSBpcyB0aGUgb25seSBtZWFuaW5nZnVsIGhhcmRlbmVyIHdpdGhpbiB0aGUgU3RlcC01CmZvcmNlIHJhbmdlICh1L3Qg4omkIDJlLTMpOyBtb2RlcyAzNCBhbmQgMzIgc3RheSBiZWxvdyAwLjA1ICUgzpRmL2Ygb3Zlcgp0"
    "aGF0IHJhbmdlLCBpLmUuIGVmZmVjdGl2ZWx5IGxpbmVhci4gIE1pc3R1bmluZyBhdCDPgyA9IDEgJSBibGFkZS1tYXNzClJNUyBkb2VzIG5vdCBjaGFuZ2Ugd2hpY2ggbW9kZSBoYXJkZW5zLCBidXQgaXQgRE9FUyBsb2NhbGl6ZSB0aGUKcmVzcG9uc2UgdG8gYSBz"
    "bWFsbCBmcmFjdGlvbiBvZiBibGFkZXMsIGFtcGxpZnlpbmcgcGVhayBhbXBsaXR1ZGVzIGJ5CjLigJM2w5cg4oCUIHdoaWNoIGlzIGV4YWN0bHkgd2hhdCBhIHN1cnJvZ2F0ZSBoYXMgdG8gbGVhcm4gYWxvbmdzaWRlIHRoZQpoYXJkZW5pbmcgY3VydmUuCgpBdXRo"
    "b3I6IFBJTk4tR01MRCBGcmFtZXdvcmsg4oCUIFN0ZXAgNiB2MS4wCj09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09CiIiIgpmcm9tIF9fZnV0dXJlX18gaW1wb3J0IGFu"
    "bm90YXRpb25zCgppbXBvcnQgYXJncGFyc2UKaW1wb3J0IGpzb24KaW1wb3J0IG1hdGgKaW1wb3J0IHN5cwpmcm9tIGRhdGFjbGFzc2VzIGltcG9ydCBkYXRhY2xhc3MKZnJvbSBwYXRobGliIGltcG9ydCBQYXRoCmZyb20gdHlwaW5nIGltcG9ydCBBbnksIERpY3Qs"
    "IExpc3QsIE9wdGlvbmFsLCBUdXBsZQoKaW1wb3J0IG51bXB5IGFzIG5wCmltcG9ydCBwYW5kYXMgYXMgcGQKCmltcG9ydCBtYXRwbG90bGliCm1hdHBsb3RsaWIudXNlKCdBZ2cnKQppbXBvcnQgbWF0cGxvdGxpYi5weXBsb3QgYXMgcGx0CmZyb20gbWF0cGxvdGxp"
    "YiBpbXBvcnQgZ3JpZHNwZWMKZnJvbSBtYXRwbG90bGliLnBhdGNoZXMgaW1wb3J0IFBhdGNoCgojIOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKU"
    "gOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgAojICAgUEFU"
    "SFMgLyBDT05TVEFOVFMKIyDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDi"
    "lIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIAKSEVSRSA9IFBhdGgoX19maWxlX18pLnJlc29sdmUoKS5wYXJlbnQKREVGQVVMVF9S"
    "RVNVTFRTID0gSEVSRSAvICdzdGVwNV9yZXN1bHRzLmpzb24nCkRFRkFVTFRfQUJMQVRJT04gPSBIRVJFIC8gJ2FibGF0aW9uX3RhYmxlLmNzdicKREVGQVVMVF9WQUxJREFUSU9OID0gSEVSRSAvICdzdGVwNF92YWxpZGF0aW9uX3JlcG9ydC5qc29uJwpERUZBVUxU"
    "X09VVERJUiA9IEhFUkUgLyAnc3RlcDZfb3V0cHV0cycKCiMgU3RlcC01IGNhbGlicmF0aW9uLXRpbWUgZmFjdHMgKGNmLiBTdGVwNF81IGNhbGlicmF0aW9uIGxvZyArIFN0ZXAgMyBwYXRjaCBsb2cpLgpTRUxFQ1RFRF9NT0RFU19QSFlTID0gWzM1LCAzNCwgMzJd"
    "ICAgICAgIyBwaHlzaWNhbCBtb2RlIGluZGljZXMKU0VMRUNURURfRU9TICAgICAgICAgPSBbOCwgIDUsICA5XQpOX0JMQURFUyAgICAgICAgICAgICA9IDM2CkJMQURFX1RfTU0gICAgICAgICAgID0gMjYuMzcKWkVUQSAgICAgICAgICAgICAgICAgPSAyLjBlLTMg"
    "ICAgICAgICAgICAjIG1vZGFsIGRhbXBpbmcKSEFMRldJRFRIX1JFTCAgICAgICAgPSA4LjBlLTMgICAgICAgICAgICAjIGZyZXF1ZW5jeSBzd2VlcCBoYWxmd2lkdGggKFN0ZXAgNCkKCiMgMTAgZm9yY2UgbGV2ZWxzIGFjdHVhbGx5IHVzZWQgKHUvdCkKRk9SQ0Vf"
    "TEVWRUxTID0gbnAuYXNhcnJheSgKICAgIFs1ZS01LCAxZS00LCAyZS00LCA0ZS00LCA2ZS00LCA4ZS00LCAxLjFlLTMsIDEuNGUtMywgMS43ZS0zLCAyLjBlLTNdLAogICAgZHR5cGU9bnAuZmxvYXQ2NCkKRk9SQ0VfTEFCRUxTID0gW2YnTHtpKzF9JyBmb3IgaSBp"
    "biByYW5nZShGT1JDRV9MRVZFTFMuc2l6ZSldCgojIE1vZGUtMzUgYmFja2JvbmUgYW5jaG9yIHRhYmxlOiAodS90ICwgzpRmL2YlKSwgY29tcHV0ZWQgZnJvbSB0aGUKIyBDT1JSRUNURUQgY3ViaWMgc2VsZi1jb3VwbGluZyBjb2VmZmljaWVudCAoTGFtYmRhXzM1"
    "ID0gMi4xMjcxZTE1LAojIGluZGVwZW5kZW50bHkgRkUtdmFsaWRhdGVkIC0tIHNlZSBmZV92YWxpZGF0aW9uL1RFTlNPUl9SRUJVSUxEX1JFU1VMVFMubWQpCiMgdmlhIHRoZSBjbG9zZWQtZm9ybSBkZXNjcmliaW5nLWZ1bmN0aW9uIHJlbGF0aW9uCiMgICAgIM6U"
    "Zi9mJSAgPSAgKDMvOCkgKExhbWJkYV8zNSAvIEsxXzM1KSAqIHFeMiAqIDEwMCwgICBxID0gKHUvdCkqYmxhZGVfdC90aXBfc2NhbGUKIyByYXRoZXIgdGhhbiBTdGVwLTMncyByYXcgZWlnZW52YWx1ZS10cmFja2VkIGJhY2tib25lLCB3aGljaCBpcwojIGNvbnRh"
    "bWluYXRlZCBieSBjbHVzdGVyIG1vZGUtdmVlcmluZyBhYm92ZSB1L3Qgfj0gMC4wMjQlIG5vdyB0aGF0IG9ubHkKIyAzIG9mIHRoZSA1MCBjb21wYWN0LWJhc2lzIG1vZGVzIGNhcnJ5IGEgY29ycmVjdGVkIGNvZWZmaWNpZW50ICh0aGUKIyBvdGhlciA0NyBhcmUg"
    "c3RpbGwgb3Zlci1zY2FsZWQgfjEyLTE0eCwgYW5kIHRoaXMgdGlnaHRseS1wYWNrZWQgMUIKIyBjbHVzdGVyIGlzIG9ubHkgMi43IEh6IHdpZGUgLS0gc2VlCiMgZmVfdmFsaWRhdGlvbi9CQUNLQk9ORV9SRUNIRUNLX0FORF9TVEVQNV9GSVgubWQgZm9yIHRoZSBm"
    "dWxsIHN0b3J5KS4KIyBUaGUgY2xvc2VkLWZvcm0gcmVsYXRpb24gaXMgZXhhY3QgZm9yIGFuIGlzb2xhdGVkIHNpbmdsZS1tb2RlIER1ZmZpbmcKIyBvc2NpbGxhdG9yIGFuZCBpcyBub3Qgc3ViamVjdCB0byB0aGF0IHRyYWNraW5nLWNvbnRhbWluYXRpb24gaXNz"
    "dWUuCk1PREUzNV9TM19CQUNLQk9ORSA9IG5wLmFycmF5KFsKICAgICgwLjAwMDAwMiwgMC4wMDAwKSwKICAgICgwLjAwMDAxMiwgMC4wMDAwKSwKICAgICgwLjAwMDAyNCwgMC4wMDAxKSwKICAgICgwLjAwMDEyMCwgMC4wMDE3KSwKICAgICgwLjAwMDIzOSwgMC4w"
    "MDY4KSwKICAgICgwLjAwMDQ3OSwgMC4wMjcyKSwKICAgICgwLjAwMDcxOCwgMC4wNjExKSwKICAgICgwLjAwMTE5NywgMC4xNjk5KSwKICAgICgwLjAwMTY3NiwgMC4zMzMxKSwKXSkgICMgY29sdW1uczogdS90ICwgzpRmL2YlICAoYWxwaGEgPSAxLjE4NTgyNWU1"
    "KQoKIyDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDi"
    "lIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIAKIyAgIFNUWUxJTkcg4oCUIHBhcGVyLXF1YWxpdHksIGNvbG91cmJsaW5kLXNhZmUKIyDilIDilIDilIDi"
    "lIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDi"
    "lIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIAKUEFMRVRURSA9IHsKICAgICMgY3VycmVudCAodjYuMikgdHJhaW5lciBtb2RlbCBuYW1lcwogICAgJ0NfUlBJTk4nOiAgICAgICAg"
    "ICAnIzFmNzdiNCcsICAgIyBibHVlICAg4oCUIGNoYW1waW9uIChpc19tYWluKQogICAgJ0JfUElOTic6ICAgICAgICAgICAnI2ZmN2YwZScsICAgIyBvcmFuZ2Ug4oCUIFBJTk4gYWJsYXRpb24KICAgICdBX1BsYWluTUxQJzogICAgICAgJyM3ZjdmN2YnLCAgICMg"
    "Z3JleSAgIOKAlCBwbGFpbi1NTFAgYmFzZWxpbmUKICAgICdEX1Jlc2lkdWFsTUxQJzogICAgJyM5NDY3YmQnLCAgICMgcHVycGxlIOKAlCByZXNpZHVhbCwgbm8gcGh5c2ljcwogICAgJ0VfUlBJTk5fTm9DdXJyaWMnOiAnIzE3YmVjZicsICAgIyBjeWFuICAg4oCU"
    "IFItUElOTiwgbm8gY3VycmljdWx1bQogICAgIyBsZWdhY3kgKHY2LjEpIGFsaWFzZXMg4oCUIGtlcHQgc28gb2xkZXIgcmVzdWx0IHNldHMgc3RpbGwgY29sb3VyIGNvcnJlY3RseS4KICAgICMgVGhlIGNoYW1waW9uIFItUElOTiB3YXMgbGV0dGVyICdEJyBpbiB2"
    "Ni4xIGFuZCAnQycgaW4gdjYuMjsgYm90aCBibHVlLgogICAgJ0RfUlBJTk4nOiAgICAgICAgICAnIzFmNzdiNCcsCiAgICAnRV9SZXNpZHVhbE1MUCc6ICAgICcjOTQ2N2JkJywKICAgICdGX1JQSU5OX05vQ3VycmljJzogJyMxN2JlY2YnLAogICAgJ3RydXRoJzog"
    "ICAgICAnIzJjYTAyYycsICAgIyBncmVlbgogICAgJ05MX2Rvc2UnOiAgICAnI2Q2MjcyOCcsICAgIyByZWQKICAgICdsaW5lYXInOiAgICAgJyNjZmU5ZDQnLCAgICMgbGlnaHQgZ3JlZW4KICAgICd3ZWFrTkwnOiAgICAgJyNmZGU5YjYnLCAgICMgbGlnaHQgb3Jh"
    "bmdlCiAgICAnc3Ryb25nTkwnOiAgICcjZjVjNmM2JywgICAjIGxpZ2h0IHJlZAp9CgpwbHQucmNQYXJhbXMudXBkYXRlKHsKICAgICdmaWd1cmUuZHBpJzogMTEwLAogICAgJ3NhdmVmaWcuZHBpJzogMzAwLAogICAgJ2ZvbnQuZmFtaWx5JzogJ0RlamFWdSBTZXJp"
    "ZicsCiAgICAnZm9udC5zaXplJzogMTEsCiAgICAnYXhlcy50aXRsZXNpemUnOiAxMSwKICAgICdheGVzLmxhYmVsc2l6ZSc6IDExLAogICAgJ2xlZ2VuZC5mb250c2l6ZSc6IDksCiAgICAneHRpY2subGFiZWxzaXplJzogOS41LAogICAgJ3l0aWNrLmxhYmVsc2l6"
    "ZSc6IDkuNSwKICAgICdheGVzLmxpbmV3aWR0aCc6IDAuOSwKICAgICdncmlkLmFscGhhJzogMC4zMCwKICAgICdncmlkLmxpbmV3aWR0aCc6IDAuNiwKICAgICdsaW5lcy5saW5ld2lkdGgnOiAxLjcsCiAgICAnbGluZXMubWFya2Vyc2l6ZSc6IDYuMCwKICAgICdz"
    "YXZlZmlnLmJib3gnOiAndGlnaHQnLAogICAgJ3NhdmVmaWcuZmFjZWNvbG9yJzogJ3doaXRlJywKfSkKCgojIOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKU"
    "gOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgAoj"
    "ICAgREFUQSBMT0FERVJTCiMg4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA"
    "4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSACmRlZiBsb2FkX3Jlc3VsdHMocDogUGF0aCkgLT4gRGljdFtzdHIsIEFueV06CiAg"
    "ICB3aXRoIG9wZW4ocCwgZW5jb2Rpbmc9J3V0Zi04JykgYXMgZjoKICAgICAgICByZXR1cm4ganNvbi5sb2FkKGYpCgoKZGVmIGxvYWRfdmFsaWRhdGlvbihwOiBQYXRoKSAtPiBEaWN0W3N0ciwgQW55XToKICAgIHdpdGggb3BlbihwLCBlbmNvZGluZz0ndXRmLTgn"
    "KSBhcyBmOgogICAgICAgIHJldHVybiBqc29uLmxvYWQoZikKCgpkZWYgbG9hZF9hYmxhdGlvbihwOiBQYXRoKSAtPiBwZC5EYXRhRnJhbWU6CiAgICByZXR1cm4gcGQucmVhZF9jc3YocCkKCgojIOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKU"
    "gOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKU"
    "gOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgAojICAgTkwgRE9TRSDigJQgY29udmVydCAodS90KSB0byAiZnJhY3Rpb24gb2Ygbm9ubGluZWFyaXR5IgojIOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKU"
    "gOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKU"
    "gOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgApkZWYgZml0X21vZGUzNV9hbHBoYSgpIC0+IGZsb2F0OgogICAgIiIiU3RlcC0zIGJhY2tib25lIG9iZXlzIM6UZi9mIOKJiCDOsSDCtyAodS90KcKyIGluIHRoZSBjdWJpYyByZWdpbWUu"
    "CiAgICBGaXQgzrEgZnJvbSB0aGUgU3RlcC0zIG1vZGUtMzUgYW5jaG9yIHRhYmxlIGJ5IGxlYXN0IHNxdWFyZXMuCgogICAgUmV0dXJucwogICAgLS0tLS0tLQogICAgYWxwaGEgOiBmbG9hdAogICAgICAgIM6UZi9mJSBwZXIgKHUvdCnCsiAuICBGb3IgbW9kZSAz"
    "NTog4omIIDEuMTZlNiAuCiAgICAiIiIKICAgIHVvdCA9IE1PREUzNV9TM19CQUNLQk9ORVs6LCAwXQogICAgZGYgID0gTU9ERTM1X1MzX0JBQ0tCT05FWzosIDFdCiAgICAjIFVzZSBvbmx5IHRoZSBjdWJpYy1jbGVhbiB0YWlsICh1L3Qg4omlIDFlLTQpIHRvIGF2"
    "b2lkIGZsb2F0aW5nLXBvaW50CiAgICAjIG5vaXNlIGF0IHRoZSB2ZXJ5LXNtYWxsIGVuZCB3aGVyZSBkZiA8IDFlLTMgJS4KICAgIGtlZXAgPSB1b3QgPj0gMWUtNAogICAgeCA9IHVvdFtrZWVwXSAqKiAyCiAgICB5ID0gZGZba2VlcF0KICAgIGFscGhhID0gZmxv"
    "YXQobnAuc3VtKHggKiB5KSAvIG5wLnN1bSh4ICogeCkpCiAgICByZXR1cm4gYWxwaGEKCgpkZWYgZGZfdHJ1dGhfZm9yX21vZGUzNSh1b3Q6IG5wLm5kYXJyYXksIGFscGhhOiBmbG9hdCkgLT4gbnAubmRhcnJheToKICAgICIiIs6UZi9mJSBhcyBhIGZ1bmN0aW9u"
    "IG9mIHUvdCBmb3IgbW9kZSAzNSDigJQgY3ViaWMgYmFja2JvbmUuIiIiCiAgICByZXR1cm4gYWxwaGEgKiBucC5hc2FycmF5KHVvdCkgKiogMgoKCmRlZiBubF9kb3NlKHVvdDogbnAubmRhcnJheSwgYWxwaGE6IGZsb2F0KSAtPiBucC5uZGFycmF5OgogICAgIiIi"
    "zrVfTkwodS90KSA9IHNxcnQofM6UZi9mJXwgLyAxMDApIOKAlCBkaW1lbnNpb25sZXNzLCBtb25vdG9uZSBpbiB1L3QuCgogICAgRXF1aXZhbGVudCB0byB0aGUgImFtcGxpdHVkZS1lcXVpdmFsZW50IiBvZiB0aGUgY3ViaWMgTkwgc3RyZW5ndGg6CiAgICBpZiDO"
    "lGYvZiA9IM6xwrcodS90KcKyIHRoZW4gzrVfTkwgPSBzcXJ0KM6xLzEwMCnCtyh1L3QpLiAgTGluZWFybHkgdHJhY2tpbmcKICAgIHUvdCBnaXZlcyBhIGNsZWFuIGF4aXMgdGhlIHJldmlld2VyIGNhbiByZWFkIGF0IGEgZ2xhbmNlLgogICAgIiIiCiAgICByZXR1"
    "cm4gbnAuc3FydChucC5tYXhpbXVtKGRmX3RydXRoX2Zvcl9tb2RlMzUodW90LCBhbHBoYSksIDAuMCkgLyAxMDAuMCkKCgpkZWYgY2xhc3NpZnlfcmVnaW1lKHVvdDogZmxvYXQsIGFscGhhOiBmbG9hdCkgLT4gc3RyOgogICAgIiIiVGhyZWUgcmVnaW1lcyBieSBt"
    "b2RlLTM1IHRydXRoIM6UZi9mLiIiIgogICAgZGZfcGN0ID0gYWxwaGEgKiB1b3QgKiogMgogICAgaWYgZGZfcGN0IDwgMC4wNToKICAgICAgICByZXR1cm4gJ2xpbmVhcicKICAgIGlmIGRmX3BjdCA8IDAuNToKICAgICAgICByZXR1cm4gJ3dlYWtOTCcKICAgIHJl"
    "dHVybiAnc3Ryb25nTkwnCgoKIyDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDi"
    "lIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIAKIyAgIE1FVFJJQyBFWFRSQUNUT1JTCiMg4pSA4pSA4pSA4pSA4pSA4pSA4pSA"
    "4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA"
    "4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSACmRlZiBjb2xsZWN0X3Blcl9sZXZlbChyZXN1bHRzOiBEaWN0W3N0ciwgQW55XSwgc3RhZ2U6IGludCkgLT4gcGQuRGF0YUZyYW1lOgogICAgIiIiVGlk"
    "eSBEYXRhRnJhbWU6IG1vZGVsIMOXIGZvcmNlLWxldmVsIMOXIHtSMiwgTUFQRSwgTlJNU0UsIG59LiIiIgogICAgcm93cyA9IFtdCiAgICBmb3IgciBpbiByZXN1bHRzWydyZXBvcnRzJ106CiAgICAgICAgcyA9IHJbJ3Rlc3RfbWV0cmljcyddLmdldChmJ3N0YWdl"
    "e3N0YWdlfScsIHt9KQogICAgICAgIHBlcl9sZXZlbCA9IHMuZ2V0KCdwZXJfbGV2ZWwnLCB7fSkKICAgICAgICBmb3IgbGtfc3RyLCBsdiBpbiBwZXJfbGV2ZWwuaXRlbXMoKToKICAgICAgICAgICAgbGsgPSBpbnQobGtfc3RyKQogICAgICAgICAgICByb3dzLmFw"
    "cGVuZChkaWN0KAogICAgICAgICAgICAgICAgbW9kZWw9clsnbW9kZWxfbmFtZSddLAogICAgICAgICAgICAgICAgbGV0dGVyPXJbJ2xldHRlciddLAogICAgICAgICAgICAgICAgc3RhZ2U9c3RhZ2UsCiAgICAgICAgICAgICAgICBsZXZlbD1saywKICAgICAgICAg"
    "ICAgICAgIHVvdD1mbG9hdChGT1JDRV9MRVZFTFNbbGtdKSwKICAgICAgICAgICAgICAgIFIyPWZsb2F0KGx2WydSMiddKSwKICAgICAgICAgICAgICAgIE1BUEU9ZmxvYXQobHZbJ01BUEUnXSksCiAgICAgICAgICAgICAgICBOUk1TRT1mbG9hdChsdlsnTlJNU0Un"
    "XSksCiAgICAgICAgICAgICAgICBuPWludChsdlsnbiddKSwKICAgICAgICAgICAgKSkKICAgIHJldHVybiBwZC5EYXRhRnJhbWUocm93cykuc29ydF92YWx1ZXMoWydtb2RlbCcsICdsZXZlbCddKS5yZXNldF9pbmRleChkcm9wPVRydWUpCgoKZGVmIGNvbGxlY3Rf"
    "cGVyX21vZGUocmVzdWx0czogRGljdFtzdHIsIEFueV0sIHN0YWdlOiBpbnQpIC0+IHBkLkRhdGFGcmFtZToKICAgIHJvd3MgPSBbXQogICAgZm9yIHIgaW4gcmVzdWx0c1sncmVwb3J0cyddOgogICAgICAgIHMgPSByWyd0ZXN0X21ldHJpY3MnXS5nZXQoZidzdGFn"
    "ZXtzdGFnZX0nLCB7fSkKICAgICAgICBwZXJfbW9kZSA9IHMuZ2V0KCdwZXJfbW9kZScsIHt9KQogICAgICAgIGZvciBta19zdHIsIG12IGluIHBlcl9tb2RlLml0ZW1zKCk6CiAgICAgICAgICAgIG1jID0gaW50KG1rX3N0cikKICAgICAgICAgICAgcGh5cyA9IFNF"
    "TEVDVEVEX01PREVTX1BIWVNbbWNdIGlmIG1jIDwgbGVuKFNFTEVDVEVEX01PREVTX1BIWVMpIGVsc2UgLTEKICAgICAgICAgICAgcm93cy5hcHBlbmQoZGljdCgKICAgICAgICAgICAgICAgIG1vZGVsPXJbJ21vZGVsX25hbWUnXSwKICAgICAgICAgICAgICAgIGxl"
    "dHRlcj1yWydsZXR0ZXInXSwKICAgICAgICAgICAgICAgIHN0YWdlPXN0YWdlLAogICAgICAgICAgICAgICAgbW9kZV9jb21wYWN0PW1jLAogICAgICAgICAgICAgICAgbW9kZV9waHlzPXBoeXMsCiAgICAgICAgICAgICAgICBlbz1TRUxFQ1RFRF9FT1NbbWNdIGlm"
    "IG1jIDwgbGVuKFNFTEVDVEVEX0VPUykgZWxzZSAtMSwKICAgICAgICAgICAgICAgIFIyPWZsb2F0KG12WydSMiddKSwKICAgICAgICAgICAgICAgIE1BUEU9ZmxvYXQobXZbJ01BUEUnXSksCiAgICAgICAgICAgICAgICBOUk1TRT1mbG9hdChtdlsnTlJNU0UnXSks"
    "CiAgICAgICAgICAgICAgICBuPWludChtdlsnbiddKSwKICAgICAgICAgICAgKSkKICAgIHJldHVybiBwZC5EYXRhRnJhbWUocm93cykuc29ydF92YWx1ZXMoWydtb2RlbCcsICdtb2RlX2NvbXBhY3QnXSkucmVzZXRfaW5kZXgoZHJvcD1UcnVlKQoKCmRlZiBjb2xs"
    "ZWN0X2JsaW5kKHJlc3VsdHM6IERpY3Rbc3RyLCBBbnldKSAtPiBwZC5EYXRhRnJhbWU6CiAgICByb3dzID0gW10KICAgIGZvciByIGluIHJlc3VsdHNbJ3JlcG9ydHMnXToKICAgICAgICBmb3IgYmssIGJ2IGluIHJbJ2JsaW5kX21ldHJpY3MnXS5pdGVtcygpOgog"
    "ICAgICAgICAgICByb3dzLmFwcGVuZChkaWN0KAogICAgICAgICAgICAgICAgbW9kZWw9clsnbW9kZWxfbmFtZSddLAogICAgICAgICAgICAgICAgbGV0dGVyPXJbJ2xldHRlciddLAogICAgICAgICAgICAgICAgYmxpbmQ9YmssCiAgICAgICAgICAgICAgICBSMj1m"
    "bG9hdChidlsnUjInXSksCiAgICAgICAgICAgICAgICBNQVBFPWZsb2F0KGJ2WydNQVBFJ10pLAogICAgICAgICAgICAgICAgTlJNU0U9ZmxvYXQoYnZbJ05STVNFJ10pLAogICAgICAgICAgICAgICAgbj1pbnQoYnZbJ24nXSksCiAgICAgICAgICAgICkpCiAgICBy"
    "ZXR1cm4gcGQuRGF0YUZyYW1lKHJvd3MpLnNvcnRfdmFsdWVzKFsnbW9kZWwnLCAnYmxpbmQnXSkucmVzZXRfaW5kZXgoZHJvcD1UcnVlKQoKCmRlZiBjb2xsZWN0X3JldGVudGlvbihyZXN1bHRzOiBEaWN0W3N0ciwgQW55XSkgLT4gcGQuRGF0YUZyYW1lOgogICAg"
    "cm93cyA9IFtdCiAgICBmb3IgciBpbiByZXN1bHRzWydyZXBvcnRzJ106CiAgICAgICAgcmV0ID0gclsncmV0ZW50aW9uJ10KICAgICAgICBmb3IgYWZ0ZXJfa2V5LCBzdGFnZXMgaW4gcmV0Lml0ZW1zKCk6CiAgICAgICAgICAgIGFmdGVyX3N0YWdlID0gaW50KGFm"
    "dGVyX2tleS5zcGxpdCgnX3MnKVsxXSkKICAgICAgICAgICAgZm9yIHNrLCBzdiBpbiBzdGFnZXMuaXRlbXMoKToKICAgICAgICAgICAgICAgIGV2YWxfc3RhZ2UgPSBpbnQoc2subHN0cmlwKCdzJykpCiAgICAgICAgICAgICAgICByb3dzLmFwcGVuZChkaWN0KAog"
    "ICAgICAgICAgICAgICAgICAgIG1vZGVsPXJbJ21vZGVsX25hbWUnXSwKICAgICAgICAgICAgICAgICAgICBsZXR0ZXI9clsnbGV0dGVyJ10sCiAgICAgICAgICAgICAgICAgICAgYWZ0ZXJfc3RhZ2U9YWZ0ZXJfc3RhZ2UsCiAgICAgICAgICAgICAgICAgICAgZXZh"
    "bF9zdGFnZT1ldmFsX3N0YWdlLAogICAgICAgICAgICAgICAgICAgIFIyPWZsb2F0KHN2WydSMiddKSwKICAgICAgICAgICAgICAgICAgICBNQVBFPWZsb2F0KHN2WydNQVBFJ10pLAogICAgICAgICAgICAgICAgICAgIE5STVNFPWZsb2F0KHN2WydOUk1TRSddKSwK"
    "ICAgICAgICAgICAgICAgICAgICBuPWludChzdlsnbiddKSwKICAgICAgICAgICAgICAgICkpCiAgICByZXR1cm4gcGQuRGF0YUZyYW1lKHJvd3MpLnNvcnRfdmFsdWVzKFsnbW9kZWwnLCAnYWZ0ZXJfc3RhZ2UnLCAnZXZhbF9zdGFnZSddKS5yZXNldF9pbmRleChk"
    "cm9wPVRydWUpCgoKZGVmIHJlc29sdmVfbW9kZWxfcm9sZXMocmVzdWx0czogRGljdFtzdHIsIEFueV0pIC0+IERpY3Rbc3RyLCBBbnldOgogICAgIiIiTWFwIHRoZSBhbmFseXNpcycgZml4ZWQgKnJvbGVzKiBvbnRvIHdoYXRldmVyIG1vZGVsIG5hbWVzIHRoZSB0"
    "cmFpbmVyCiAgICBhY3R1YWxseSBwcm9kdWNlZC4KCiAgICBUaGUgdHJhaW5lcidzIGxldHRlci9uYW1lIGFzc2lnbm1lbnQgaGFzIGRyaWZ0ZWQgYWNyb3NzIHZlcnNpb25zOiB0aGUKICAgIGNoYW1waW9uIChjdXJyaWN1bHVtICsgcGh5c2ljcyBSLVBJTk4pIHdh"
    "cyBgYERfUlBJTk5gYCBpbiB2Ni4xIGFuZCBpcwogICAgYGBDX1JQSU5OYGAgaW4gdjYuMiwgd2l0aCB0aGUgcmVzaWR1YWwtTUxQIGFuZCBuby1jdXJyaWN1bHVtIGFibGF0aW9ucwogICAgc2hpZnRpbmcgbGV0dGVycyB0byBtYXRjaC4gIFNlbGVjdGluZyBieSBy"
    "b2xlIChyYXRoZXIgdGhhbiBieSBhIGhhcmQtY29kZWQKICAgIGxldHRlci9uYW1lKSBrZWVwcyBldmVyeSBkb3duc3RyZWFtIGhlYWRsaW5lIGNvcnJlY3QgcmVnYXJkbGVzcyBvZiB3aGljaAogICAgdmVyc2lvbiB3cm90ZSBgYHN0ZXA1X3Jlc3VsdHMuanNvbmBg"
    "LgoKICAgIFJldHVybnMgYSBkaWN0IHdpdGgga2V5czogYGBjaGFtcGlvbmBgLCBgYHBsYWluYGAsIGBgcGlubmBgLCBgYHJlc2lkdWFsYGAsCiAgICBgYG5vY3VycmljYGAgKGVhY2ggYW4gYWN0dWFsIGBgbW9kZWxfbmFtZWBgIG9yIGBgTm9uZWBgKSBwbHVzCiAg"
    "ICBgYGNoYW1waW9uX2xldHRlcmBgLgogICAgIiIiCiAgICByZXBvcnRzID0gcmVzdWx0cy5nZXQoJ3JlcG9ydHMnLCBbXSkKCiAgICBkZWYgZmluZChwcmVkKToKICAgICAgICBmb3IgciBpbiByZXBvcnRzOgogICAgICAgICAgICBpZiBwcmVkKHIpOgogICAgICAg"
    "ICAgICAgICAgcmV0dXJuIHIuZ2V0KCdtb2RlbF9uYW1lJykKICAgICAgICByZXR1cm4gTm9uZQoKICAgIGRlZiBubShyKToKICAgICAgICByZXR1cm4gci5nZXQoJ21vZGVsX25hbWUnKSBvciAnJwoKICAgICMgQ2hhbXBpb246IHByZWZlciB0aGUgZXhwbGljaXQg"
    "aXNfbWFpbiBmbGFnOyBlbHNlIGEgY3VycmljdWx1bSBSLVBJTk4KICAgICMgKGFuIFItUElOTiB0aGF0IGlzIG5vdCB0aGUgbm8tY3VycmljdWx1bSBjb250cm9sKS4KICAgIGNoYW1wID0gZmluZChsYW1iZGEgcjogYm9vbChyLmdldCgnaXNfbWFpbicpKSkKICAg"
    "IGlmIGNoYW1wIGlzIE5vbmU6CiAgICAgICAgY2hhbXAgPSBmaW5kKGxhbWJkYSByOiAnUlBJTk4nIGluIG5tKHIpIGFuZCAnTm9DdXJyaWMnIG5vdCBpbiBubShyKSkKCiAgICBjaGFtcF9sZXR0ZXIgPSBOb25lCiAgICBmb3IgciBpbiByZXBvcnRzOgogICAgICAg"
    "IGlmIHIuZ2V0KCdtb2RlbF9uYW1lJykgPT0gY2hhbXA6CiAgICAgICAgICAgIGNoYW1wX2xldHRlciA9IHIuZ2V0KCdsZXR0ZXInKQogICAgICAgICAgICBicmVhawoKICAgIHJldHVybiBkaWN0KAogICAgICAgIGNoYW1waW9uPWNoYW1wLAogICAgICAgIHBsYWlu"
    "PWZpbmQobGFtYmRhIHI6ICdQbGFpbk1MUCcgaW4gbm0ocikpLAogICAgICAgIHBpbm49ZmluZChsYW1iZGEgcjogbm0ocikuZW5kc3dpdGgoJ19QSU5OJykgYW5kICdSUElOTicgbm90IGluIG5tKHIpKSwKICAgICAgICByZXNpZHVhbD1maW5kKGxhbWJkYSByOiAn"
    "UmVzaWR1YWwnIGluIG5tKHIpKSwKICAgICAgICBub2N1cnJpYz1maW5kKGxhbWJkYSByOiAnTm9DdXJyaWMnIGluIG5tKHIpKSwKICAgICAgICBjaGFtcGlvbl9sZXR0ZXI9Y2hhbXBfbGV0dGVyLAogICAgKQoKCmRlZiBjb2xsZWN0X2RfZ2F0ZShyZXN1bHRzOiBE"
    "aWN0W3N0ciwgQW55XSkgLT4gRGljdFtzdHIsIEFueV06CiAgICAiIiJSZXR1cm4gdGhlIGNoYW1waW9uIFItUElOTidzIHBlci1tb2RlIM6zICsgZ2F0ZS1jdXJ2ZSBtYXRyaXguCgogICAgSGlzdG9yaWNhbGx5IHRoZSBjaGFtcGlvbiBjYXJyaWVkIGxldHRlciBg"
    "YCdEJ2BgIChoZW5jZSB0aGUgbmFtZSksIGJ1dCB0aGUKICAgIHRyYWluZXIgbm93IGFzc2lnbnMgaXQgbGV0dGVyIGBgJ0MnYGAuICBXZSB0aGVyZWZvcmUgc2VsZWN0IHRoZSBnYXRlZCBtb2RlbAogICAgYnkgKnJvbGUqIChpc19tYWluIC8gY2hhbXBpb24pIGFu"
    "ZCBmYWxsIGJhY2sgdG8gYW55IG1vZGVsIHRoYXQgYWN0dWFsbHkKICAgIGV4cG9zZXMgZ2F0ZSBjdXJ2ZXMsIHNvIGEgbGV0dGVyIHJlLXNodWZmbGUgY2FuIG5laXRoZXIgbWlzYXR0cmlidXRlIG5vcgogICAgY3Jhc2ggdGhpcyB0YWJsZSAoZm9ybWVyIEluZGV4"
    "RXJyb3Igcm9vdCBjYXVzZSkuIiIiCiAgICBkZWYgX2hhc19nYXRlKHIpOgogICAgICAgIHJldHVybiAoci5nZXQoJ2dhbW1hX3Blcl9tb2RlJykgaXMgbm90IE5vbmUKICAgICAgICAgICAgICAgIGFuZCBib29sKHIuZ2V0KCdnYXRlX2N1cnZlc19wZXJfbW9kZScp"
    "KSkKCiAgICBjaGFtcCA9IHJlc29sdmVfbW9kZWxfcm9sZXMocmVzdWx0cykuZ2V0KCdjaGFtcGlvbicpCgogICAgY2hvc2VuID0gTm9uZQogICAgZm9yIHIgaW4gcmVzdWx0c1sncmVwb3J0cyddOiAgICAgICAgICAgICAgICAgIyBwcmVmZXIgdGhlIGNoYW1waW9u"
    "J3MgZ2F0ZQogICAgICAgIGlmIHIuZ2V0KCdtb2RlbF9uYW1lJykgPT0gY2hhbXAgYW5kIF9oYXNfZ2F0ZShyKToKICAgICAgICAgICAgY2hvc2VuID0gcgogICAgICAgICAgICBicmVhawogICAgaWYgY2hvc2VuIGlzIE5vbmU6ICAgICAgICAgICAgICAgICAgICAg"
    "ICAgICAgIyBlbHNlIGFueSBnYXRlZCBtb2RlbAogICAgICAgIGZvciByIGluIHJlc3VsdHNbJ3JlcG9ydHMnXToKICAgICAgICAgICAgaWYgX2hhc19nYXRlKHIpOgogICAgICAgICAgICAgICAgY2hvc2VuID0gcgogICAgICAgICAgICAgICAgYnJlYWsKICAgIGlm"
    "IGNob3NlbiBpcyBOb25lOgogICAgICAgIHJhaXNlIFJ1bnRpbWVFcnJvcigKICAgICAgICAgICAgIm5vIGdhdGVkIChSLVBJTk4gLyByZXNpZHVhbCkgbW9kZWwgd2l0aCBnYXRlIGN1cnZlcyBmb3VuZCBpbiAiCiAgICAgICAgICAgICJzdGVwNV9yZXN1bHRzLmpz"
    "b24iKQoKICAgIHJldHVybiBkaWN0KAogICAgICAgIG1vZGVsPWNob3Nlbi5nZXQoJ21vZGVsX25hbWUnKSwKICAgICAgICBnYW1tYT1ucC5hc2FycmF5KGNob3NlblsnZ2FtbWFfcGVyX21vZGUnXSwgZHR5cGU9bnAuZmxvYXQ2NCksCiAgICAgICAgZ2F0ZV9jdXJ2"
    "ZXM9Y2hvc2VuWydnYXRlX2N1cnZlc19wZXJfbW9kZSddLCAgIyBuZXN0ZWQgZGljdFtzdHItPmRpY3Rbc3RyLT5saXN0XV0KICAgICkKCgojIOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKU"
    "gOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKU"
    "gOKUgOKUgOKUgOKUgOKUgAojICAgTUlTVFVOSU5HIOKGlCBOTCBDT1VQTElORyBQRU5BTFRZCiMg4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA"
    "4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSACmRlZiBjb3Vw"
    "bGluZ19wZW5hbHR5KHBlcl9sZXZlbF9zMjogcGQuRGF0YUZyYW1lLAogICAgICAgICAgICAgICAgICAgICBwZXJfbGV2ZWxfczQ6IHBkLkRhdGFGcmFtZSkgLT4gcGQuRGF0YUZyYW1lOgogICAgIiIizpRNQVBFID0gTUFQRShzdGFnZTQgPSBtaXN0dW5lZCArIE5M"
    "KSDiiJIgTUFQRShzdGFnZTIgPSBtaXN0dW5lZC1saW5lYXIpCiAgICBhdCBtYXRjaGVkIGZvcmNlIGxldmVsIOKAlCBpc29sYXRlcyB0aGUgKmNvdXBsaW5nKiBiZXR3ZWVuIG1pc3R1bmluZyBhbmQKICAgIGdlb21ldHJpYyBub25saW5lYXJpdHkgKHJhdGhlciB0"
    "aGFuIGVpdGhlciBhbG9uZSkuCgogICAgQSBzbWFsbCBwZW5hbHR5IG1lYW5zIHRoZSBtb2RlbCBoYW5kbGVzIHRoZSBqb2ludCByZWdpbWUgYXMgd2VsbCBhcyB0aGUKICAgIHB1cmUtbWlzdHVuaW5nIGJhc2VsaW5lOyBhIGxhcmdlIHBlbmFsdHkgbWVhbnMgTkwg"
    "aXMgdGhlIGhhcmRlciBhc2sKICAgIG9uY2UgbWlzdHVuaW5nIGlzIGFscmVhZHkgdGhlcmUuCiAgICAiIiIKICAgIHMyID0gcGVyX2xldmVsX3MyLnNldF9pbmRleChbJ21vZGVsJywgJ2xldmVsJ10pCiAgICBzNCA9IHBlcl9sZXZlbF9zNC5zZXRfaW5kZXgoWydt"
    "b2RlbCcsICdsZXZlbCddKQogICAgY29tbW9uID0gczIuaW5kZXguaW50ZXJzZWN0aW9uKHM0LmluZGV4KQogICAgcm93cyA9IFtdCiAgICBmb3IgKG0sIGx2KSBpbiBjb21tb246CiAgICAgICAgcm93cy5hcHBlbmQoZGljdCgKICAgICAgICAgICAgbW9kZWw9bSwK"
    "ICAgICAgICAgICAgbGV2ZWw9bHYsCiAgICAgICAgICAgIHVvdD1mbG9hdChGT1JDRV9MRVZFTFNbbHZdKSwKICAgICAgICAgICAgTUFQRV9zMj1mbG9hdChzMi5sb2NbKG0sIGx2KSwgJ01BUEUnXSksCiAgICAgICAgICAgIE1BUEVfczQ9ZmxvYXQoczQubG9jWyht"
    "LCBsdiksICdNQVBFJ10pLAogICAgICAgICAgICBjb3VwbGluZ19wZW5hbHR5PWZsb2F0KHM0LmxvY1sobSwgbHYpLCAnTUFQRSddIC0gczIubG9jWyhtLCBsdiksICdNQVBFJ10pLAogICAgICAgICkpCiAgICBkZiA9IHBkLkRhdGFGcmFtZShyb3dzKS5zb3J0X3Zh"
    "bHVlcyhbJ21vZGVsJywgJ2xldmVsJ10pLnJlc2V0X2luZGV4KGRyb3A9VHJ1ZSkKICAgIHJldHVybiBkZgoKCiMg4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA"
    "4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA"
    "CiMgICBNT0RFLTM1IEZSRiBTWU5USEVTSVpFUiAodXNlcyBTdGVwLTMgY2FsaWJyYXRlZCBLMyAvIEsxIHJhdGlvKQojIOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKU"
    "gOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKU"
    "gOKUgApAZGF0YWNsYXNzCmNsYXNzIE1vZGUzNUZSRjoKICAgICIiIlNpbmdsZS1yZXNvbmF0b3Igc3Vycm9nYXRlIGZvciBtb2RlIDM1IHdpdGggY3ViaWMgTkwuCiAgICBVc2VkIHB1cmVseSBmb3IgZmlndXJlIEY3IOKAlCB0aGUgRlJGIGZhbWlseSB0aGF0IHZp"
    "c3VhbGl6ZXMgdGhlCiAgICBtaXN0dW5pbmcgw5cgTkwgaW50ZXJhY3Rpb24uICBDYWxpYnJhdGlvbiBpcyBhbmNob3JlZCB0byB0aGUKICAgIGNvcnJlY3RlZCBtb2RlLTM1IGN1YmljIGNvZWZmaWNpZW50ICgrMC4zMzMlIGF0IHUvdCA9IDAuMTY4JSwKICAgIGNs"
    "b3NlZC1mb3JtIGRlc2NyaWJpbmctZnVuY3Rpb24gdmFsdWUgLS0gc2VlIE1PREUzNV9TM19CQUNLQk9ORSkuCgogICAgV2UgcmVuZGVyIHRoZSBGUkYgdmlhIHRoZSAqKmltcGxpY2l0IGhhcm1vbmljLWJhbGFuY2UgbWFuaWZvbGQqKgogICAgKHBhcmFtZXRyaWMg"
    "aW4gYW1wbGl0dWRlIHEgcmF0aGVyIHRoYW4gZnJlcXVlbmN5IM+JKSBpbnN0ZWFkIG9mIHJvb3QtCiAgICBmaW5kaW5nIHBlciDPiS4gIFN0YW5kYXJkIHRleHRib29rIHRyaWNrIHRvIGF2b2lkIHRoZSBtdWx0aS12YWx1ZWQKICAgIHJlZ2lvbiBpbiBhIGhhcmRl"
    "bmluZyBEdWZmaW5nIG9zY2lsbGF0b3I6IGJldHdlZW4gdGhlIHR3byBzYWRkbGUtCiAgICBub2RlIGJpZnVyY2F0aW9ucyB0aGUgbWFnLWVxIGhhcyBUSFJFRSByZWFsIHJvb3RzIGluIHEgKGxvd2VyIHN0YWJsZSwKICAgIG1pZGRsZSB1bnN0YWJsZSwgdXBwZXIg"
    "c3RhYmxlKSwgYW5kIGZyZXF1ZW5jeS1kcml2ZW4gYnJlbnRxIGp1bXBzCiAgICBiZXR3ZWVuIGJyYW5jaGVzLiAgU3dlZXBpbmcgSU4gcSBnaXZlcyBhIGNsZWFuIGNvbnRpbnVvdXMgUy1jdXJ2ZS4KICAgICIiIgogICAgZl9saW5fSHo6IGZsb2F0ID0gNjM2LjQz"
    "ICAgICAgICAgICAgIyBTdGVwIDMsIG1vZGUgMzUgbGluZWFyIGZyZXEKICAgIHpldGE6ICAgICAgZmxvYXQgPSBaRVRBCiAgICBibGFkZV90X206IGZsb2F0ID0gQkxBREVfVF9NTSAqIDFlLTMKICAgIGFscGhhOiAgICAgZmxvYXQgPSAwLjAgICAgICAgICAgICAg"
    "ICAjIM6UZi9mJSBwZXIgKHUvdCnCsiDigJQgZml0IGF0IHJ1bnRpbWUKCiAgICBkZWYgZnJmX2ltcGxpY2l0KHNlbGYsIEYwOiBmbG9hdCwgcV9ncmlkOiBucC5uZGFycmF5CiAgICAgICAgICAgICAgICAgICAgICApIC0+IFR1cGxlW25wLm5kYXJyYXksIG5wLm5k"
    "YXJyYXldOgogICAgICAgICIiIlJldHVybiAob21lZ2FfYXJyYXksIHFfYXJyYXkpIHN3ZWVwaW5nIGFsb25nIHRoZSBGUkYgbWFuaWZvbGQuCiAgICAgICAgRm9yIGVhY2ggcSBzb2x2ZSB0aGUgbWFnbml0dWRlIGVxdWF0aW9uIGFzIGEgcXVhZHJhdGljIGluIHk9"
    "z4nCsjoKICAgICAgICAgICAgKHkgLSDPiV9lZmbCsinCsiAgKyAgKDIgzrYgz4lfbinCsiB5ICA9ICBGMMKyIC8gccKyCiAgICAgICAgICAgIM+JX2VmZsKyID0gz4lfbsKyICgxICsgMC43NcK3zrrCt3HCsikgLCAgIM66ID0gKDjOsS8xMDApIC8gdF9ibGFkZcKy"
    "CiAgICAgICAgd2hpY2ggZ2l2ZXMgdHdvIHJlYWwgcm9vdHMgKGxvdy3PiSBsb3dlci1icmFuY2gsIGhpZ2gtz4kgdXBwZXItCiAgICAgICAgYnJhbmNoKS4gIENvbmNhdGVuYXRlIGFzY2VuZGluZy1xIG9uIGxvd2VyLc+JIHdpdGggZGVzY2VuZGluZy1xIG9uCiAg"
    "ICAgICAgdXBwZXItz4kgdG8gd2FsayB0aGUgZnVsbCBTLWN1cnZlIGFzIGEgc2luZ2xlIChxLM+JKSBwYXJhbWV0cmljIHBhdGguCiAgICAgICAgIiIiCiAgICAgICAgb21lZ2FfbiA9IDIgKiBucC5waSAqIHNlbGYuZl9saW5fSHoKICAgICAgICBrYXBwYSA9ICg4"
    "LjAgKiBzZWxmLmFscGhhIC8gMTAwLjApIC8gKHNlbGYuYmxhZGVfdF9tICoqIDIpCiAgICAgICAgb21lZ2FfZWZmMiA9IG9tZWdhX24gKiogMiAqICgxLjAgKyAwLjc1ICoga2FwcGEgKiBxX2dyaWQgKiogMikKICAgICAgICBiY29lZiA9IDIuMCAqIG9tZWdhX2Vm"
    "ZjIgLSAoMi4wICogc2VsZi56ZXRhICogb21lZ2FfbikgKiogMgogICAgICAgIGNjb2VmID0gb21lZ2FfZWZmMiAqKiAyIC0gKEYwICoqIDIgLyBucC5tYXhpbXVtKHFfZ3JpZCAqKiAyLCAxZS00MCkpCiAgICAgICAgZGlzYyA9IGJjb2VmICoqIDIgLSA0LjAgKiBj"
    "Y29lZgogICAgICAgIG9rID0gZGlzYyA+PSAwCiAgICAgICAgc3FydF9kaXNjID0gbnAuc3FydChucC53aGVyZShvaywgZGlzYywgMC4wKSkKICAgICAgICB5X3BsdXMgID0gMC41ICogKGJjb2VmICsgc3FydF9kaXNjKQogICAgICAgIHlfbWludXMgPSAwLjUgKiAo"
    "YmNvZWYgLSBzcXJ0X2Rpc2MpCiAgICAgICAgb21fcGx1cyAgPSBucC5zcXJ0KG5wLm1heGltdW0oeV9wbHVzLCAgMC4wKSkKICAgICAgICBvbV9taW51cyA9IG5wLnNxcnQobnAubWF4aW11bSh5X21pbnVzLCAwLjApKQogICAgICAgIGlkeCA9IG5wLndoZXJlKG9r"
    "KVswXQogICAgICAgIGlmIGlkeC5zaXplID09IDA6CiAgICAgICAgICAgIHJldHVybiBucC56ZXJvcygwKSwgbnAuemVyb3MoMCkKICAgICAgICAjIExvd2VyLc+JIGJyYW5jaCAocSBhc2NlbmRpbmcpICDiipUgIHVwcGVyLc+JIGJyYW5jaCAocSBkZXNjZW5kaW5n"
    "KQogICAgICAgIHFfY3VydmUgPSBucC5jb25jYXRlbmF0ZShbcV9ncmlkW2lkeF0sICAgICAgICAgICAgcV9ncmlkW2lkeF1bOjotMV1dKQogICAgICAgIHdfY3VydmUgPSBucC5jb25jYXRlbmF0ZShbb21fbWludXNbaWR4XSwgICAgICAgICAgb21fcGx1c1tpZHhd"
    "Wzo6LTFdXSkKICAgICAgICByZXR1cm4gd19jdXJ2ZSwgcV9jdXJ2ZQoKICAgIGRlZiBsaW5lYXJfZnJmKHNlbGYsIG9tZWdhOiBucC5uZGFycmF5LCBGMDogZmxvYXQpIC0+IG5wLm5kYXJyYXk6CiAgICAgICAgb21lZ2FfbiA9IDIgKiBucC5waSAqIHNlbGYuZl9s"
    "aW5fSHoKICAgICAgICBkZW5vbSA9IG5wLnNxcnQoKG9tZWdhX24gKiogMiAtIG9tZWdhICoqIDIpICoqIDIKICAgICAgICAgICAgICAgICAgICAgICAgKyAoMiAqIHNlbGYuemV0YSAqIG9tZWdhX24gKiBvbWVnYSkgKiogMikKICAgICAgICByZXR1cm4gRjAgLyBk"
    "ZW5vbQoKCmRlZiBidWlsZF9taXN0dW5lZF9yZXNvbmF0b3JfZmFtaWx5KHJuZzogbnAucmFuZG9tLkdlbmVyYXRvciwKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIG5fYmxhZGVzOiBpbnQsCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAg"
    "ICAgICAgICBzaWdtYTogZmxvYXQpIC0+IG5wLm5kYXJyYXk6CiAgICAiIiJSZXR1cm4gcGVyLWJsYWRlIGZyZXF1ZW5jeS1taXN0dW5lIGZyYWN0aW9uczogZl9pID0gZl9saW4gwrcgKDEgKyDOtF9pKS4KICAgIE1hc3MtbWlzdHVuaW5nIM+DIGVudGVycyBmcmVx"
    "dWVuY3kgYXMgzpRmL2Yg4omIIOKIkjAuNSDCtyDOlG0vbSwgc28gd2UgdXNlCiAgICDPg19mcmVxID0gc2lnbWEgKiAwLjUuCiAgICAiIiIKICAgIHNpZ21hX2YgPSAwLjUgKiBzaWdtYQogICAgcmV0dXJuIHJuZy5ub3JtYWwoMC4wLCBzaWdtYV9mLCBzaXplPW5f"
    "YmxhZGVzKQoKCiMg4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA"
    "4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSACiMgICBGSUdVUkVTCiMg4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA"
    "4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA"
    "4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSACmRlZiBfc2hhZGVfcmVnaW1lcyhheCwgYWxwaGE6IGZsb2F0LCB4X3BjdDogbnAubmRhcnJheSk6CiAgICAiIiJBbm5vdGF0ZSByZWdpbWUgYnJlYWtwb2ludHMgd2l0aCB2ZXJ0aWNh"
    "bCBsaW5lcyArIGxpZ2h0IHNoYWRpbmcuCiAgICBEcmF3cyBzb2xpZCBiYW5kcyBiZWhpbmQgdGhlIGRhdGEgcGx1cyBkYXNoZWQgdmVydGljYWwgbGluZXMgYXQgdGhlCiAgICBsaW5lYXLihpJ3ZWFrTkwgYW5kIHdlYWtOTOKGknN0cm9uZ05MIHRyYW5zaXRpb25z"
    "LCBhbmNob3JlZCB0byBtb2RlLTM1J3MKICAgIGN1YmljIGJhY2tib25lICjOlGYvZiA9IM6xwrcodS90KcKyKS4gIFdvcmtzIGNvcnJlY3RseSBvbiBsb2cteC4KICAgICIiIgogICAgaWYgYWxwaGEgPD0gMDoKICAgICAgICByZXR1cm4KICAgICMgQnJlYWtwb2lu"
    "dCB4LWxvY2F0aW9ucyAoaW4gJSB1bml0cyB0byBtYXRjaCB0aGUgYXhpcykKICAgIHhfbDJ3ID0gbnAuc3FydCgwLjA1IC8gYWxwaGEpICogMTAwICAgIyBsaW5lYXIg4oaSIHdlYWsgTkwKICAgIHhfdzJzID0gbnAuc3FydCgwLjUwIC8gYWxwaGEpICogMTAwICAg"
    "IyB3ZWFrIE5MIOKGkiBzdHJvbmcgTkwKICAgIHhtaW4sIHhtYXggPSBheC5nZXRfeGxpbSgpCiAgICB4bG8gPSBmbG9hdChtaW4obnAubWluKHhfcGN0KSwgeG1pbikpCiAgICB4aGkgPSBmbG9hdChtYXgobnAubWF4KHhfcGN0KSwgeG1heCkpCiAgICAjIEJhY2tn"
    "cm91bmRzIChsb3cgYWxwaGEgc28gdGhleSBkb24ndCBmaWdodCB3aXRoIHRoZSBkYXRhKQogICAgYXguYXh2c3Bhbih4bG8sICB4X2wydywgY29sb3I9UEFMRVRURVsnbGluZWFyJ10sICAgYWxwaGE9MC4zMCwgem9yZGVyPTApCiAgICBheC5heHZzcGFuKHhfbDJ3"
    "LCB4X3cycywgY29sb3I9UEFMRVRURVsnd2Vha05MJ10sICBhbHBoYT0wLjMwLCB6b3JkZXI9MCkKICAgIGF4LmF4dnNwYW4oeF93MnMsIHhoaSwgIGNvbG9yPVBBTEVUVEVbJ3N0cm9uZ05MJ10sIGFscGhhPTAuMzAsIHpvcmRlcj0wKQogICAgIyBCcmVha3BvaW50"
    "IHZlcnRpY2FsIGxpbmVzIChjbGVhcmx5IHZpc2libGUgb24gbG9nLXgpCiAgICBmb3IgeGIsIGxibCBpbiBbKHhfbDJ3LCByJyRcRGVsdGEgZi9mPTAuMDVcJSQnKSwKICAgICAgICAgICAgICAgICAgICAoeF93MnMsIHInJFxEZWx0YSBmL2Y9MC41XCUkJyldOgog"
    "ICAgICAgIGF4LmF4dmxpbmUoeGIsIGNvbG9yPSdrJywgbGluZXdpZHRoPTAuOCwgbGluZXN0eWxlPSctLScsIGFscGhhPTAuNTUpCiAgICAjIFJlc3RvcmUgeGxpbSAoYXh2c3BhbiBjYW4gZXh0ZW5kIGl0KQogICAgYXguc2V0X3hsaW0oeG1pbiwgeG1heCkKCgpk"
    "ZWYgZmlnX0YxX1IyX3Blcl9sZXZlbChwZXJfbGV2ZWxfczQ6IHBkLkRhdGFGcmFtZSwgYWxwaGE6IGZsb2F0LCBvdXQ6IFBhdGgpOgogICAgZmlnLCBheCA9IHBsdC5zdWJwbG90cyhmaWdzaXplPSg3LjUsIDQuNSkpCiAgICBmb3IgbW9kZWwsIHN1YiBpbiBwZXJf"
    "bGV2ZWxfczQuZ3JvdXBieSgnbW9kZWwnKToKICAgICAgICBzdWIgPSBzdWIuc29ydF92YWx1ZXMoJ3VvdCcpCiAgICAgICAgYXgucGxvdChzdWJbJ3VvdCddICogMTAwLCBzdWJbJ1IyJ10sCiAgICAgICAgICAgICAgICBtYXJrZXI9J28nLCBsYWJlbD1tb2RlbCwK"
    "ICAgICAgICAgICAgICAgIGNvbG9yPVBBTEVUVEUuZ2V0KG1vZGVsLCAnaycpLAogICAgICAgICAgICAgICAgbGluZXdpZHRoPTEuOCkKICAgIGF4LnNldF94bGFiZWwocidGb3JjaW5nIGFtcGxpdHVkZSAgJHUvdCQgIFslXScpCiAgICBheC5zZXRfeWxhYmVsKHIn"
    "JFJeMiQgIG9uIFN0YWdlLTQgKG1pc3R1bmVkICsgbm9ubGluZWFyKScpCiAgICBheC5zZXRfeHNjYWxlKCdsb2cnKQogICAgYXguZ3JpZChUcnVlLCB3aGljaD0nYm90aCcsIGFscGhhPTAuMzUpCiAgICBheC5zZXRfeGxpbShGT1JDRV9MRVZFTFMubWluKCkgKiAx"
    "MDAgKiAwLjgsCiAgICAgICAgICAgICAgICBGT1JDRV9MRVZFTFMubWF4KCkgKiAxMDAgKiAxLjIpCiAgICBheC5zZXRfeWxpbSgwLjIwLCAxLjAyKQogICAgX3NoYWRlX3JlZ2ltZXMoYXgsIGFscGhhLCBGT1JDRV9MRVZFTFMgKiAxMDApCiAgICAjIE5MLWRvc2Ug"
    "c2Vjb25kYXJ5IGF4aXMKICAgIGF4MiA9IGF4LnR3aW54KCkKICAgIHVvdF9ncmlkID0gbnAuZ2VvbXNwYWNlKEZPUkNFX0xFVkVMUy5taW4oKSwgRk9SQ0VfTEVWRUxTLm1heCgpLCAyMDApCiAgICBheDIucGxvdCh1b3RfZ3JpZCAqIDEwMCwgbmxfZG9zZSh1b3Rf"
    "Z3JpZCwgYWxwaGEpICogMTAwLAogICAgICAgICAgICAgY29sb3I9UEFMRVRURVsnTkxfZG9zZSddLCBsaW5ld2lkdGg9MS40LCBsaW5lc3R5bGU9Jy0tJywKICAgICAgICAgICAgIGFscGhhPTAuOCwgbGFiZWw9cickXHZhcmVwc2lsb25fe1xybSBOTH0odS90KSQn"
    "KQogICAgYXgyLnNldF95bGFiZWwocidOTCBkb3NlICAkXHZhcmVwc2lsb25fe1xybSBOTH0kICBbJV0nLAogICAgICAgICAgICAgICAgICAgY29sb3I9UEFMRVRURVsnTkxfZG9zZSddKQogICAgYXgyLnRpY2tfcGFyYW1zKGF4aXM9J3knLCBsYWJlbGNvbG9yPVBB"
    "TEVUVEVbJ05MX2Rvc2UnXSkKICAgICMgQ29tYmluZSBsZWdlbmRzCiAgICBoMSwgbDEgPSBheC5nZXRfbGVnZW5kX2hhbmRsZXNfbGFiZWxzKCkKICAgIGgyLCBsMiA9IGF4Mi5nZXRfbGVnZW5kX2hhbmRsZXNfbGFiZWxzKCkKICAgIHJlZ2ltZV9oYW5kbGVzID0g"
    "WwogICAgICAgIFBhdGNoKGZhY2Vjb2xvcj1QQUxFVFRFWydsaW5lYXInXSwgYWxwaGE9MC40NSwgbGFiZWw9J2xpbmVhciByZWdpbWUnKSwKICAgICAgICBQYXRjaChmYWNlY29sb3I9UEFMRVRURVsnd2Vha05MJ10sIGFscGhhPTAuNDUsIGxhYmVsPSd3ZWFrbHkg"
    "TkwnKSwKICAgICAgICBQYXRjaChmYWNlY29sb3I9UEFMRVRURVsnc3Ryb25nTkwnXSwgYWxwaGE9MC40NSwgbGFiZWw9J3N0cm9uZ2x5IE5MJyksCiAgICBdCiAgICBheC5sZWdlbmQoaDEgKyBoMiArIHJlZ2ltZV9oYW5kbGVzLCBsMSArIGwyICsgW3AuZ2V0X2xh"
    "YmVsKCkgZm9yIHAgaW4gcmVnaW1lX2hhbmRsZXNdLAogICAgICAgICAgICAgIGxvYz0nbG93ZXIgbGVmdCcsIGZyYW1lYWxwaGE9MC45MiwgbmNvbD0yKQogICAgYXguc2V0X3RpdGxlKHInU3Vycm9nYXRlIGFjY3VyYWN5IGFjcm9zcyB0aGUgbm9ubGluZWFyaXR5"
    "IGRvc2UgJwogICAgICAgICAgICAgICAgIHInKFN0YWdlIDQ6IG1pc3R1bmVkICsgY3ViaWMgTkwsIG1vZGUgMzUgZG9taW5hdGVzKScpCiAgICBmaWcuc2F2ZWZpZyhvdXQsIGJib3hfaW5jaGVzPSd0aWdodCcpCiAgICBwbHQuY2xvc2UoZmlnKQoKCmRlZiBmaWdf"
    "RjJfTUFQRV9sb2cocGVyX2xldmVsX3M0OiBwZC5EYXRhRnJhbWUsIGFscGhhOiBmbG9hdCwgb3V0OiBQYXRoKToKICAgIGZpZywgYXggPSBwbHQuc3VicGxvdHMoZmlnc2l6ZT0oNy41LCA0LjUpKQogICAgZm9yIG1vZGVsLCBzdWIgaW4gcGVyX2xldmVsX3M0Lmdy"
    "b3VwYnkoJ21vZGVsJyk6CiAgICAgICAgc3ViID0gc3ViLnNvcnRfdmFsdWVzKCd1b3QnKQogICAgICAgIGF4LnBsb3Qoc3ViWyd1b3QnXSAqIDEwMCwgc3ViWydNQVBFJ10sCiAgICAgICAgICAgICAgICBtYXJrZXI9J28nLCBsYWJlbD1tb2RlbCwKICAgICAgICAg"
    "ICAgICAgIGNvbG9yPVBBTEVUVEUuZ2V0KG1vZGVsLCAnaycpLAogICAgICAgICAgICAgICAgbGluZXdpZHRoPTEuOCkKICAgIGF4LnNldF94bGFiZWwocidGb3JjaW5nIGFtcGxpdHVkZSAgJHUvdCQgIFslXScpCiAgICBheC5zZXRfeWxhYmVsKHInTUFQRSAgWyVd"
    "JykKICAgIGF4LnNldF94c2NhbGUoJ2xvZycpCiAgICBheC5zZXRfeXNjYWxlKCdsb2cnKQogICAgYXguZ3JpZChUcnVlLCB3aGljaD0nYm90aCcsIGFscGhhPTAuMzUpCiAgICBfc2hhZGVfcmVnaW1lcyhheCwgYWxwaGEsIEZPUkNFX0xFVkVMUyAqIDEwMCkKICAg"
    "IGF4LmxlZ2VuZChsb2M9J3VwcGVyIGxlZnQnLCBmcmFtZWFscGhhPTAuOTIpCiAgICBheC5zZXRfdGl0bGUocidQZXItbGV2ZWwgTUFQRSBvbiBTdGFnZSA0IOKAlCB0aGUgY2hhbXBpb24gUi1QSU5OIGhvbGRzIGJvdW5kZWQgZ3Jvd3RoLCAnCiAgICAgICAgICAg"
    "ICAgICAgcidiYXNlbGluZXMgZGl2ZXJnZScpCiAgICBmaWcuc2F2ZWZpZyhvdXQsIGJib3hfaW5jaGVzPSd0aWdodCcpCiAgICBwbHQuY2xvc2UoZmlnKQoKCmRlZiBmaWdfRjNfY291cGxpbmcoY291cGxpbmc6IHBkLkRhdGFGcmFtZSwgYWxwaGE6IGZsb2F0LCBv"
    "dXQ6IFBhdGgpOgogICAgZmlnLCBheCA9IHBsdC5zdWJwbG90cyhmaWdzaXplPSg3LjUsIDQuNSkpCiAgICBmb3IgbW9kZWwsIHN1YiBpbiBjb3VwbGluZy5ncm91cGJ5KCdtb2RlbCcpOgogICAgICAgIHN1YiA9IHN1Yi5zb3J0X3ZhbHVlcygndW90JykKICAgICAg"
    "ICBheC5wbG90KHN1YlsndW90J10gKiAxMDAsIHN1YlsnY291cGxpbmdfcGVuYWx0eSddLAogICAgICAgICAgICAgICAgbWFya2VyPSdvJywgbGFiZWw9bW9kZWwsCiAgICAgICAgICAgICAgICBjb2xvcj1QQUxFVFRFLmdldChtb2RlbCwgJ2snKSwgbGluZXdpZHRo"
    "PTEuOCkKICAgIGF4LmF4aGxpbmUoMCwgY29sb3I9J2snLCBsaW5ld2lkdGg9MC43LCBsaW5lc3R5bGU9JzonKQogICAgYXguc2V0X3hsYWJlbChyJ0ZvcmNpbmcgYW1wbGl0dWRlICAkdS90JCAgWyVdJykKICAgIGF4LnNldF95bGFiZWwocickXERlbHRhJE1BUEUg"
    "IFslXSAgICQ9JCAgTUFQRSRfe1xybSBTNH0kICQtJCBNQVBFJF97XHJtIFMyfSQnKQogICAgYXguc2V0X3hzY2FsZSgnbG9nJykKICAgIGF4LmdyaWQoVHJ1ZSwgYWxwaGE9MC4zNSwgd2hpY2g9J2JvdGgnKQogICAgX3NoYWRlX3JlZ2ltZXMoYXgsIGFscGhhLCBG"
    "T1JDRV9MRVZFTFMgKiAxMDApCiAgICBheC5sZWdlbmQobG9jPSdiZXN0JywgZnJhbWVhbHBoYT0wLjkyKQogICAgYXguc2V0X3RpdGxlKHInTWlzdHVuaW5nICRcdGltZXMkIE5vbmxpbmVhcml0eSBjb3VwbGluZyBwZW5hbHR5ICcKICAgICAgICAgICAgICAgICBy"
    "JyhlcnJvciBhZGRlZCBieSBOTCBvbiB0b3Agb2YgbWlzdHVuZWQtbGluZWFyIGJhc2VsaW5lKScpCiAgICBmaWcuc2F2ZWZpZyhvdXQsIGJib3hfaW5jaGVzPSd0aWdodCcpCiAgICBwbHQuY2xvc2UoZmlnKQoKCmRlZiBmaWdfRjRfYmxpbmQoYmxpbmRfZGY6IHBk"
    "LkRhdGFGcmFtZSwgcGVyX2xldmVsX3M0OiBwZC5EYXRhRnJhbWUsIG91dDogUGF0aCk6CiAgICAiIiJTdGFnZS00IGluLXRyYWluIE1BUEUgY29tcGFyZWQgdG8gQlMxIChvbnNldCkgYW5kIEJTMiAoZGVlcCkgTUFQRS4iIiIKICAgIGJsaW5kX3M0ID0gYmxpbmRf"
    "ZGZbYmxpbmRfZGZbJ2JsaW5kJ10uc3RyLnN0YXJ0c3dpdGgoJ3N0YWdlNCcpXS5jb3B5KCkKICAgICMgaW4tdHJhaW4gTUFQRSA9IG1lYW4gb2Ygc3RhZ2UtNCBsZXZlbHMgT1VUU0lERSB0aGUgYmxpbmQgcmFuZ2VzLgogICAgIyBCUzE6IHUvdCDiiIggWzRlLTQs"
    "IDhlLTRdIChsZXZlbHMgMywgNCwgNSkKICAgICMgQlMyOiB1L3Qg4oiIIFsxLjRlLTMsIDJlLTNdIChsZXZlbHMgNywgOCwgOSkKICAgIGJzMV9sZXZlbHMgPSB7MywgNCwgNX0KICAgIGJzMl9sZXZlbHMgPSB7NywgOCwgOX0KICAgIHRyYWluX2xldmVscyA9IHNl"
    "dChyYW5nZSgxMCkpIC0gYnMxX2xldmVscyAtIGJzMl9sZXZlbHMKCiAgICBmaWcsIGF4ID0gcGx0LnN1YnBsb3RzKGZpZ3NpemU9KDcuNSwgNC41KSkKICAgIG1vZGVscyA9IHNvcnRlZChwZXJfbGV2ZWxfczRbJ21vZGVsJ10udW5pcXVlKCkpCiAgICB4ID0gbnAu"
    "YXJhbmdlKGxlbihtb2RlbHMpKQogICAgd2lkdGggPSAwLjI3CgogICAgdHJhaW5fbWFwZSA9IFtdCiAgICBiczFfbWFwZSA9IFtdCiAgICBiczJfbWFwZSA9IFtdCiAgICBmb3IgbSBpbiBtb2RlbHM6CiAgICAgICAgc3ViID0gcGVyX2xldmVsX3M0W3Blcl9sZXZl"
    "bF9zNFsnbW9kZWwnXSA9PSBtXQogICAgICAgICMgd2VpZ2h0ZWQgYnkgbgogICAgICAgIGRlZiB3bWVhbihsZXZlbHMpOgogICAgICAgICAgICBzID0gc3ViW3N1YlsnbGV2ZWwnXS5pc2luKGxldmVscyldCiAgICAgICAgICAgIGlmIHNbJ24nXS5zdW0oKSA9PSAw"
    "OgogICAgICAgICAgICAgICAgcmV0dXJuIGZsb2F0KCduYW4nKQogICAgICAgICAgICByZXR1cm4gZmxvYXQoKHNbJ01BUEUnXSAqIHNbJ24nXSkuc3VtKCkgLyBzWyduJ10uc3VtKCkpCiAgICAgICAgdHJhaW5fbWFwZS5hcHBlbmQod21lYW4odHJhaW5fbGV2ZWxz"
    "KSkKICAgICAgICBiczFfcm93ID0gYmxpbmRfczRbKGJsaW5kX3M0Wydtb2RlbCddID09IG0pICYgKGJsaW5kX3M0WydibGluZCddID09ICdzdGFnZTRfQlMxJyldCiAgICAgICAgYnMyX3JvdyA9IGJsaW5kX3M0WyhibGluZF9zNFsnbW9kZWwnXSA9PSBtKSAmIChi"
    "bGluZF9zNFsnYmxpbmQnXSA9PSAnc3RhZ2U0X0JTMicpXQogICAgICAgIGJzMV9tYXBlLmFwcGVuZChmbG9hdChiczFfcm93WydNQVBFJ10uaWxvY1swXSkgaWYgbGVuKGJzMV9yb3cpIGVsc2UgZmxvYXQoJ25hbicpKQogICAgICAgIGJzMl9tYXBlLmFwcGVuZChm"
    "bG9hdChiczJfcm93WydNQVBFJ10uaWxvY1swXSkgaWYgbGVuKGJzMl9yb3cpIGVsc2UgZmxvYXQoJ25hbicpKQoKICAgIGJhcnMxID0gYXguYmFyKHggLSB3aWR0aCwgdHJhaW5fbWFwZSwgd2lkdGgsIGxhYmVsPSdJbi10cmFpbmluZyBiYW5kJywKICAgICAgICAg"
    "ICAgICAgICAgICBjb2xvcj0nI2E2Y2VlMycsIGVkZ2Vjb2xvcj0naycsIGxpbmV3aWR0aD0wLjUpCiAgICBiYXJzMiA9IGF4LmJhcih4LCAgICAgICAgIGJzMV9tYXBlLCAgIHdpZHRoLCBsYWJlbD0nQlMxIOKAlCBvbnNldCAoNGUtNCDihpIgOGUtNCknLAogICAg"
    "ICAgICAgICAgICAgICAgIGNvbG9yPScjZmRiZjZmJywgZWRnZWNvbG9yPSdrJywgbGluZXdpZHRoPTAuNSkKICAgIGJhcnMzID0gYXguYmFyKHggKyB3aWR0aCwgYnMyX21hcGUsICAgd2lkdGgsIGxhYmVsPSdCUzIg4oCUIGRlZXAgTkwgKDEuNGUtMyDihpIgMmUt"
    "MyknLAogICAgICAgICAgICAgICAgICAgIGNvbG9yPScjZmI5YTk5JywgZWRnZWNvbG9yPSdrJywgbGluZXdpZHRoPTAuNSkKICAgIGZvciBiYXJzIGluIChiYXJzMSwgYmFyczIsIGJhcnMzKToKICAgICAgICBmb3IgYiBpbiBiYXJzOgogICAgICAgICAgICB2ID0g"
    "Yi5nZXRfaGVpZ2h0KCkKICAgICAgICAgICAgaWYgbm90IG5wLmlzbmFuKHYpOgogICAgICAgICAgICAgICAgYXgudGV4dChiLmdldF94KCkgKyBiLmdldF93aWR0aCgpIC8gMiwgdiArIDAuNCwKICAgICAgICAgICAgICAgICAgICAgICAgZid7djouMWZ9JywgaGE9"
    "J2NlbnRlcicsIHZhPSdib3R0b20nLCBmb250c2l6ZT04LjUpCiAgICAjIEV4dHJhIGhlYWRyb29tIGZvciB0aGUgdGFsbGVzdCBiYXIncyBsYWJlbCBhbmQgdG8gY2xlYXIgdGhlIGxlZ2VuZAogICAgYXguc2V0X3lsaW0oMCwgbWF4KGZpbHRlcihsYW1iZGEgdjog"
    "bm90IG5wLmlzbmFuKHYpLAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICB0cmFpbl9tYXBlICsgYnMxX21hcGUgKyBiczJfbWFwZSkpICogMS4zMikKICAgIGF4LnNldF94dGlja3MoeCkKICAgIGF4LnNldF94dGlja2xhYmVscyhtb2RlbHMpCiAgICBheC5z"
    "ZXRfeWxhYmVsKCdNQVBFICBbJV0nKQogICAgYXguZ3JpZChUcnVlLCBhbHBoYT0wLjM1LCBheGlzPSd5JykKICAgIGF4LnNldF9heGlzYmVsb3coVHJ1ZSkKICAgIGF4LmxlZ2VuZChsb2M9J3VwcGVyIHJpZ2h0JywgZnJhbWVhbHBoYT0wLjkyKQogICAgYXguc2V0"
    "X3RpdGxlKCdCbGluZC1zcG90IGV4dHJhcG9sYXRpb24gY29zdCAgKFN0YWdlIDQg4oCUIG1pc3R1bmVkICsgTkwpJykKICAgIGZpZy5zYXZlZmlnKG91dCwgYmJveF9pbmNoZXM9J3RpZ2h0JykKICAgIHBsdC5jbG9zZShmaWcpCgoKZGVmIGZpZ19GNV9yZXRlbnRp"
    "b24ocmV0ZW50aW9uOiBwZC5EYXRhRnJhbWUsIG91dDogUGF0aCk6CiAgICAiIiJIZWF0bWFwIG9mIHJldGVudGlvbiBkcmlmdCBwZXIgKG1vZGVsIMOXIGV2YWxfc3RhZ2UpIGFmdGVyIGZpbmFsIHN0YWdlIDQKICAgIHRyYWluaW5nLCBleHByZXNzZWQgYXMgTUFQ"
    "RS4iIiIKICAgIGZpbmFsID0gcmV0ZW50aW9uW3JldGVudGlvblsnYWZ0ZXJfc3RhZ2UnXSA9PSA0XS5jb3B5KCkKICAgIHBpdm90ID0gZmluYWwucGl2b3RfdGFibGUoaW5kZXg9J21vZGVsJywgY29sdW1ucz0nZXZhbF9zdGFnZScsIHZhbHVlcz0nTUFQRScpCiAg"
    "ICBmaWcsIGF4ID0gcGx0LnN1YnBsb3RzKGZpZ3NpemU9KDYuNSwgMy40KSkKICAgIGltID0gYXguaW1zaG93KHBpdm90LnZhbHVlcywgY21hcD0nUmRZbEJ1X3InLCBhc3BlY3Q9J2F1dG8nLAogICAgICAgICAgICAgICAgICAgdm1pbj0wLCB2bWF4PW1heCgzMC4w"
    "LCBucC5uYW5tYXgocGl2b3QudmFsdWVzKSkpCiAgICBheC5zZXRfeHRpY2tzKG5wLmFyYW5nZShwaXZvdC5zaGFwZVsxXSkpCiAgICBheC5zZXRfeHRpY2tsYWJlbHMoW2YnU3RhZ2Uge2N9JyBmb3IgYyBpbiBwaXZvdC5jb2x1bW5zXSkKICAgIGF4LnNldF95dGlj"
    "a3MobnAuYXJhbmdlKHBpdm90LnNoYXBlWzBdKSkKICAgIGF4LnNldF95dGlja2xhYmVscyhwaXZvdC5pbmRleCkKICAgIGZvciBpIGluIHJhbmdlKHBpdm90LnNoYXBlWzBdKToKICAgICAgICBmb3IgaiBpbiByYW5nZShwaXZvdC5zaGFwZVsxXSk6CiAgICAgICAg"
    "ICAgIHYgPSBwaXZvdC52YWx1ZXNbaSwgal0KICAgICAgICAgICAgYXgudGV4dChqLCBpLCBmJ3t2Oi4yZn0lJywgaGE9J2NlbnRlcicsIHZhPSdjZW50ZXInLAogICAgICAgICAgICAgICAgICAgIGNvbG9yPSdibGFjaycgaWYgdiA8IDE1IGVsc2UgJ3doaXRlJywg"
    "Zm9udHNpemU9MTApCiAgICBjYmFyID0gcGx0LmNvbG9yYmFyKGltLCBheD1heCkKICAgIGNiYXIuc2V0X2xhYmVsKCdNQVBFICBbJV0nKQogICAgYXguc2V0X3RpdGxlKCdDYXRhc3Ryb3BoaWMtZm9yZ2V0dGluZyBjaGVjazogTUFQRSBvbiBlYWNoIHByaW9yIHN0"
    "YWdlICcKICAgICAgICAgICAgICAgICAnYWZ0ZXIgZmluYWwgKFN0YWdlIDQpIHRyYWluaW5nJykKICAgIGZpZy5zYXZlZmlnKG91dCwgYmJveF9pbmNoZXM9J3RpZ2h0JykKICAgIHBsdC5jbG9zZShmaWcpCgoKZGVmIGZpZ19GNl9kX2dhdGVzKGRfZ2F0ZTogRGlj"
    "dFtzdHIsIEFueV0sIG91dDogUGF0aCk6CiAgICAiIiIzw5czIGdhdGUtY291cGxpbmcgaGVhdG1hcC4gIFJvd3MgPSBzb3VyY2UgbW9kZSwgY29scyA9IHRhcmdldCBtb2RlLgogICAgQ2VsbCB2YWx1ZSA9IG1heChzZWxmKSBvZiB0aGUgZ2F0ZSBjdXJ2ZSAoaGln"
    "aGVzdCB1L3QgYmluKSwgY29sb3VyIHNob3dzCiAgICBOTCBjb3VwbGluZyBzdHJlbmd0aC4iIiIKICAgIGdjID0gZF9nYXRlWydnYXRlX2N1cnZlcyddCiAgICBnYW1tYSA9IGRfZ2F0ZVsnZ2FtbWEnXQogICAgY2hhbXBfZGlzcCA9IHN0cihkX2dhdGUuZ2V0KCdt"
    "b2RlbCcsICdjaGFtcGlvbicpKS5yZXBsYWNlKCdfJywgJy0nKQogICAgIyBCdWlsZCAzw5czIG1hdHJpeCB1c2luZyB0aGUgbWF4aW11bSBnYXRlLWN1cnZlIHZhbHVlIChsYXN0IHUvdCkKICAgIEcgPSBucC56ZXJvcygoMywgMyksIGR0eXBlPW5wLmZsb2F0NjQp"
    "CiAgICBmb3IgaSBpbiByYW5nZSgzKToKICAgICAgICBmb3IgaiBpbiByYW5nZSgzKToKICAgICAgICAgICAgY3VydmUgPSBnY1tzdHIoaSldW3N0cihqKV0KICAgICAgICAgICAgR1tpLCBqXSA9IGZsb2F0KG5wLmFzYXJyYXkoY3VydmUpLm1heCgpKQogICAgZmln"
    "LCBheGVzID0gcGx0LnN1YnBsb3RzKDEsIDIsIGZpZ3NpemU9KDExLCA0LjApLAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICBncmlkc3BlY19rdz17J3dpZHRoX3JhdGlvcyc6IFsxLCAxLjRdfSkKICAgICMgTGVmdDogZ2FtbWEgcGVyIG1vZGUKICAgIGF4"
    "ID0gYXhlc1swXQogICAgYmFyX2NvbG9ycyA9IFsnIzFmNzdiNCcsICcjZmY3ZjBlJywgJyMyY2EwMmMnXQogICAgYmFycyA9IGF4LmJhcihyYW5nZSgzKSwgZ2FtbWEsIGNvbG9yPWJhcl9jb2xvcnMsIGVkZ2Vjb2xvcj0naycsIGxpbmV3aWR0aD0wLjUpCiAgICBm"
    "b3IgaSwgYiBpbiBlbnVtZXJhdGUoYmFycyk6CiAgICAgICAgYXgudGV4dChiLmdldF94KCkgKyBiLmdldF93aWR0aCgpIC8gMiwgYi5nZXRfaGVpZ2h0KCkgKyAwLjAwNSwKICAgICAgICAgICAgICAgIGYne2dhbW1hW2ldOi4zZn0nLCBoYT0nY2VudGVyJywgdmE9"
    "J2JvdHRvbScsIGZvbnRzaXplPTEwKQogICAgYXguc2V0X3h0aWNrcyhyYW5nZSgzKSkKICAgIGF4LnNldF94dGlja2xhYmVscyhbZidNb2RlIHtwfVxuKEVPIHtlfSknCiAgICAgICAgICAgICAgICAgICAgICAgIGZvciBwLCBlIGluIHppcChTRUxFQ1RFRF9NT0RF"
    "U19QSFlTLCBTRUxFQ1RFRF9FT1MpXSkKICAgIGF4LnNldF95bGFiZWwocickXGdhbW1hX20kIOKAlCBOTCBjb250cmlidXRpb24gd2VpZ2h0JykKICAgIGF4LnNldF95bGltKDAsIG1heChnYW1tYSkgKiAxLjE4KQogICAgYXguZ3JpZChUcnVlLCBhbHBoYT0wLjM1"
    "LCBheGlzPSd5JykKICAgIGF4LnNldF9heGlzYmVsb3coVHJ1ZSkKICAgIGF4LnNldF90aXRsZShjaGFtcF9kaXNwICsgcicgcGVyLW1vZGUgZ2F0ZSB3ZWlnaHQgICRcZ2FtbWEkJykKICAgICMgUmlnaHQ6IGdhdGUgbWF0cml4IGhlYXRtYXAKICAgIGF4ID0gYXhl"
    "c1sxXQogICAgaW0gPSBheC5pbXNob3coRywgY21hcD0nQmx1ZXMnLCBhc3BlY3Q9J2F1dG8nLAogICAgICAgICAgICAgICAgICAgdm1pbj0wLCB2bWF4PUcubWF4KCkgKiAxLjA1KQogICAgbGFiZWxzID0gW2YnTW9kZSB7cH1cbihjb21wYWN0IHtpfSknCiAgICAg"
    "ICAgICAgICAgZm9yIGksIHAgaW4gZW51bWVyYXRlKFNFTEVDVEVEX01PREVTX1BIWVMpXQogICAgYXguc2V0X3h0aWNrcyhyYW5nZSgzKSk7IGF4LnNldF94dGlja2xhYmVscyhsYWJlbHMsIGZvbnRzaXplPTguNSkKICAgIGF4LnNldF95dGlja3MocmFuZ2UoMykp"
    "OyBheC5zZXRfeXRpY2tsYWJlbHMobGFiZWxzLCBmb250c2l6ZT04LjUpCiAgICBheC5zZXRfeGxhYmVsKHInY29tcGFjdCBtb2RlICRqJCcpCiAgICBheC5zZXRfeWxhYmVsKHInY29tcGFjdCBtb2RlICRpJCcpCiAgICBmb3IgaSBpbiByYW5nZSgzKToKICAgICAg"
    "ICBmb3IgaiBpbiByYW5nZSgzKToKICAgICAgICAgICAgYXgudGV4dChqLCBpLCBmJ3tHW2ksIGpdOi4zZn0nLCBoYT0nY2VudGVyJywgdmE9J2NlbnRlcicsCiAgICAgICAgICAgICAgICAgICAgY29sb3I9J2JsYWNrJyBpZiBHW2ksIGpdIDwgRy5tYXgoKSAqIDAu"
    "NTUgZWxzZSAnd2hpdGUnLAogICAgICAgICAgICAgICAgICAgIGZvbnRzaXplPTEwKQogICAgY2JhciA9IHBsdC5jb2xvcmJhcihpbSwgYXg9YXgpCiAgICBjYmFyLnNldF9sYWJlbCgnR2F0ZSBjdXJ2ZSAgJFxcc2lnbWEoV197aWp9XFwsXFx2YXJlcHNpbG9uX3tc"
    "XHJtIE5MfSkkICAnCiAgICAgICAgICAgICAgICAgICAnYXQgZGVlcGVzdCAkdS90JCcpCiAgICBheC5zZXRfdGl0bGUoY2hhbXBfZGlzcCArICcgZ2F0ZS1jdXJ2ZSBtYXRyaXggIChmaW5hbCAkdS90JCBiaW4pJykKICAgIGZpZy5zYXZlZmlnKG91dCwgYmJveF9p"
    "bmNoZXM9J3RpZ2h0JykKICAgIHBsdC5jbG9zZShmaWcpCgoKZGVmIF9zYWRkbGVfbm9kZV9wZWFrKHdfY3VydmU6IG5wLm5kYXJyYXksIHFfY3VydmU6IG5wLm5kYXJyYXkKICAgICAgICAgICAgICAgICAgICAgICkgLT4gVHVwbGVbZmxvYXQsIGZsb2F0XToKICAg"
    "ICIiIkZpbmQgdGhlIHVwcGVyLXNhZGRsZS1ub2RlIG9mIGEgRHVmZmluZyBGUkYgbWFuaWZvbGQgKHRoZSBwZWFrCiAgICBzZWVuIGluIGEgc2xvdyB1cC1zd2VlcCkuCgogICAgVGhlIGZyZl9pbXBsaWNpdCgpIG91dHB1dCBoYXMgVFdPIGhhbHZlcyBzdGl0Y2hl"
    "ZCBhdCB0aGUgbWFuaWZvbGQgdGlwOgogICAgICAgIC0gZmlyc3QgaGFsZiAobG93ZXItZnJlcXVlbmN5IGJyYW5jaCk6ICBxIGFzY2VuZGluZywgz4kgZmlyc3QKICAgICAgICAgIHJpc2VzIHRvd2FyZCB0aGUgc2FkZGxlLW5vZGUsIHRoZW4gdHVybnMgYmFjayB0"
    "byBsb3dlciDPiQogICAgICAgIC0gc2Vjb25kIGhhbGYgKHVwcGVyLWZyZXF1ZW5jeSBicmFuY2gpOiBtaXJyb3IgaW1hZ2UKICAgIFRoZSB1cHBlciBzYWRkbGUtbm9kZSBpcyB0aGVyZWZvcmUgdGhlIExPQ0FMIM+JLW1heGltdW0gd2l0aGluIHRoZQogICAgRklS"
    "U1QgSEFMRiBvZiB0aGUgY3VydmUuICBGb3IgbG93LWFtcGxpdHVkZSAoc3ViLWJpZnVyY2F0aW9uKSBjYXNlcwogICAgdGhlIGxvd2VyIGJyYW5jaCBpcyBtb25vdG9uZSBpbiDPiSBhbmQgd2UgZmFsbCBiYWNrIHRvIHRoZSBnbG9iYWwKICAgIHEtbWF4aW11bSAo"
    "PSBsaW5lYXItcmVzb25hbmNlIHBlYWspLgogICAgIiIiCiAgICBpZiB3X2N1cnZlLnNpemUgPCA0OgogICAgICAgIGlwID0gaW50KG5wLmFyZ21heChxX2N1cnZlKSkgaWYgcV9jdXJ2ZS5zaXplIGVsc2UgMAogICAgICAgIHJldHVybiAoZmxvYXQod19jdXJ2ZVtp"
    "cF0pIGlmIHdfY3VydmUuc2l6ZSBlbHNlIDAuMCwKICAgICAgICAgICAgICAgIGZsb2F0KHFfY3VydmVbaXBdKSBpZiBxX2N1cnZlLnNpemUgZWxzZSAwLjApCiAgICBoYWxmID0gd19jdXJ2ZS5zaXplIC8vIDIKICAgIHdfbG8gPSB3X2N1cnZlWzpoYWxmXQogICAg"
    "cV9sbyA9IHFfY3VydmVbOmhhbGZdCiAgICAjIExvb2sgZm9yIGFuIGludGVyaW9yIGxvY2FsIG1heGltdW0gb2Ygz4kgb24gdGhlIGxvd2VyIGJyYW5jaAogICAgIyAoc2tpcCB0aGUgZmlyc3QvbGFzdCA1JSBvZiBwb2ludHMgdG8gYXZvaWQgZW5kcG9pbnQgYXJ0"
    "aWZhY3RzKS4KICAgIHMgPSBtYXgoaW50KGhhbGYgKiAwLjA1KSwgMSkKICAgIGUgPSBtYXgoaGFsZiAtIHMsIHMgKyAxKQogICAgaWYgZSA8PSBzICsgMToKICAgICAgICBpcCA9IGludChucC5hcmdtYXgocV9jdXJ2ZSkpCiAgICAgICAgcmV0dXJuIGZsb2F0KHdf"
    "Y3VydmVbaXBdKSwgZmxvYXQocV9jdXJ2ZVtpcF0pCiAgICBzdWIgPSB3X2xvW3M6ZV0KICAgIGlwX2xvY2FsID0gaW50KG5wLmFyZ21heChzdWIpKSArIHMKICAgICMgQ2hlY2sgaXQncyBhY3R1YWxseSBhIGxvY2FsLWludGVyaW9yIG1heCAobm90IHRoZSBib3Vu"
    "ZGFyeSkKICAgIGlmIGlwX2xvY2FsIGluIChzLCBlIC0gMSk6CiAgICAgICAgIyBTdWItYmlmdXJjYXRpb24g4oCUIGZhbGwgYmFjayB0byBnbG9iYWwgcS1tYXgKICAgICAgICBpcCA9IGludChucC5hcmdtYXgocV9jdXJ2ZSkpCiAgICAgICAgcmV0dXJuIGZsb2F0"
    "KHdfY3VydmVbaXBdKSwgZmxvYXQocV9jdXJ2ZVtpcF0pCiAgICByZXR1cm4gZmxvYXQod19sb1tpcF9sb2NhbF0pLCBmbG9hdChxX2xvW2lwX2xvY2FsXSkKCgpkZWYgZmlnX0Y3X21vZGUzNV9GUkYoYWxwaGE6IGZsb2F0LCBvdXQ6IFBhdGgpOgogICAgIiIiTW9k"
    "ZS0zNSBzcG90bGlnaHQ6IHR1bmVkIHZzIG1pc3R1bmVkIEZSRiBmYW1pbHkgYWNyb3NzIHUvdCBsZXZlbHMuCgogICAgUGFuZWxzCiAgICAtLS0tLS0KICAgICAgKGEpIFR1bmVkIHNpbmdsZS1ET0YgcmVzb25hdG9yIGF0IGbigoAgPSA2MzYuNDMgSHouICBXZSBy"
    "ZW5kZXIgdGhlCiAgICAgICAgICBpbXBsaWNpdCBEdWZmaW5nIGhhcm1vbmljLWJhbGFuY2UgbWFuaWZvbGRzIGZvciA1IGZvcmNlIGxldmVscwogICAgICAgICAgc3Bhbm5pbmcgdGhlIFN0ZXAtNSByYW5nZS4gIFRoZSBwZWFrIHZlcnRleCBvbiBlYWNoIGlzIG1h"
    "cmtlZAogICAgICAgICAgYXQgdGhlIHVwcGVyIHNhZGRsZS1ub2RlICg9IHBlYWsgb2JzZXJ2ZWQgaW4gYSBzbG93IHVwLXN3ZWVwKS4KICAgICAgICAgIEEgZGFzaGVkIEJBQ0tCT05FIGN1cnZlIHRyYWNlcyB0aGUgbG9jdXMgb2Ygc2FkZGxlLW5vZGUgcG9pbnRz"
    "CiAgICAgICAgICBhY3Jvc3MgYWxsIHUvdCDigJQgdGhlIGNhbm9uaWNhbCBzaWduYXR1cmUgb2YgY3ViaWMgaGFyZGVuaW5nLgogICAgICAgICAgVGhlIFN0ZXAtNCB0cmFpbmluZyBiYW5kICjCsTAuOCUgb2YgZuKCgCkgaXMgc2hhZGVkIHNvIHJldmlld2Vycwog"
    "ICAgICAgICAgaW1tZWRpYXRlbHkgc2VlIGhvdyBmYXIgdGhlIGRlZXAtTkwgcGh5c2ljcyBleHRyYXBvbGF0ZXMKICAgICAgICAgIGJleW9uZCB3aGF0IHRoZSBzdXJyb2dhdGUgd2FzIHRyYWluZWQgb24uCgogICAgICAoYikgTWlzdHVuZWQgZW5zZW1ibGU6IDM2"
    "IGJsYWRlcyBkcmF3biBmcm9tIE4oMCwgz4NfZsKyKSB3aXRoIM+DX2YgPQogICAgICAgICAgMC41wrfPg19tIGFuZCDPg19tID0gMSAlIGJsYWRlLW1hc3MgbWlzdHVuaW5nIChwYXBlciBiYXNlbGluZSkuCiAgICAgICAgICBFYWNoIGJsYWRlJ3MgaW5kaXZpZHVh"
    "bCBGUkYgKHdpdGggaXRzIG93biBmX24gc2hpZnRlZCBieSDOlGYpCiAgICAgICAgICBpcyBjb21wdXRlZDsgdGhlIGRpc3BsYXllZCBsaW5lIGlzIHRoZSBwb2ludHdpc2UgdXBwZXIKICAgICAgICAgIGVudmVsb3BlIGFjcm9zcyBibGFkZXMsIHNtb290aGVkIHdp"
    "dGggYSA3LXBvaW50IG1heCBmaWx0ZXIuCiAgICAgICAgICBUaGlzIHZpc3VhbGl6ZXMgKGkpIHRoZSByaWdodHdhcmQgcGVhayBzaGlmdCBhcyBOTCBoYXJkZW5zCiAgICAgICAgICB0aGUgY2x1c3RlciwgYW5kIChpaSkgdGhlIGJyb2FkZW5pbmcgYXMgbWlzdHVu"
    "aW5nIHNwbGl0cyBpdC4KICAgICIiIgogICAgZjAgPSA2MzYuNDMgICAgICAgICMgSHosIG1vZGUgMzUKICAgIHJlcyA9IE1vZGUzNUZSRihmX2xpbl9Iej1mMCwgYWxwaGE9YWxwaGEpCiAgICBxX2dyaWQgPSBucC5nZW9tc3BhY2UoMWUtOCwgNWUtNCwgMTUwMCkK"
    "CiAgICBwaWNrX2xldmVscyA9IFswLCAzLCA1LCA3LCA5XSAgICMgTDEsIEw0LCBMNiwgTDgsIEwxMAogICAgY21hcCA9IHBsdC5nZXRfY21hcCgncGxhc21hJykKICAgIGNvbG9ycyA9IGNtYXAobnAubGluc3BhY2UoMC4xMCwgMC44NSwgbGVuKHBpY2tfbGV2ZWxz"
    "KSkpCgogICAgIyBDb21wdXRlIHNhZGRsZS1ub2RlIGxvY2kgYWNyb3NzIEFMTCAxMCBmb3JjZSBsZXZlbHMgZm9yIHRoZQogICAgIyBiYWNrYm9uZSBjdXJ2ZSAocGFuZWwgYSdzIGRhc2hlZCBhbm5vdGF0aW9uKS4KICAgIGJhY2tib25lX3B0cyA9IFtdCiAgICBm"
    "b3IgbHZsIGluIHJhbmdlKEZPUkNFX0xFVkVMUy5zaXplKToKICAgICAgICB1b3QgPSBGT1JDRV9MRVZFTFNbbHZsXQogICAgICAgIHFfdGFyZ2V0ID0gdW90ICogcmVzLmJsYWRlX3RfbQogICAgICAgIEYwID0gcV90YXJnZXQgKiAoMiAqIHJlcy56ZXRhICogKDIg"
    "KiBucC5waSAqIGYwKSAqKiAyKQogICAgICAgIHdfbmwsIHFfbmwgPSByZXMuZnJmX2ltcGxpY2l0KEYwLCBxX2dyaWQpCiAgICAgICAgaWYgd19ubC5zaXplID09IDA6CiAgICAgICAgICAgIGNvbnRpbnVlCiAgICAgICAgd19zbiwgcV9zbiA9IF9zYWRkbGVfbm9k"
    "ZV9wZWFrKHdfbmwsIHFfbmwpCiAgICAgICAgYmFja2JvbmVfcHRzLmFwcGVuZCgod19zbiAvICgyICogbnAucGkpLCBxX3NuICogMWU2KSkKICAgIGJhY2tib25lX3B0cyA9IG5wLmFycmF5KGJhY2tib25lX3B0cykKCiAgICAjIFdpZGVyIHBsb3Qgd2luZG93IOKA"
    "lCBlbmNvbXBhc3MgYWxsIHNhZGRsZS1ub2RlcyBidXQgY2FwIGF0IHRoZQogICAgIyBkZWVwZXN0IHJlYWxpc3RpYyBwZWFrICjOlGYvZiDiiYggKzEyJSBhdCBMMTAgZm9yIGEgc2luZ2xlLURPRiBtb2RlbCkuCiAgICBmX2F4aXNfbG8gPSBmMCAqIDAuOTY1CiAg"
    "ICBmX2F4aXNfaGkgPSBmMCAqIDEuMTM1CgogICAgZmlnLCBheGVzID0gcGx0LnN1YnBsb3RzKDEsIDIsIGZpZ3NpemU9KDEzLjUsIDUuNiksIHNoYXJleT1UcnVlKQoKICAgICMg4pSA4pSAIFBhbmVsIChhKTogVHVuZWQg4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA"
    "4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSACiAgICBheCA9IGF4ZXNbMF0KICAgICMgU3RlcC00"
    "IHRyYWluaW5nIGJhbmQKICAgIGJhbmRfbG8gPSBmMCAqICgxIC0gSEFMRldJRFRIX1JFTCkKICAgIGJhbmRfaGkgPSBmMCAqICgxICsgSEFMRldJRFRIX1JFTCkKICAgIGF4LmF4dnNwYW4oYmFuZF9sbywgYmFuZF9oaSwgY29sb3I9JyM5ZWM2ZTAnLCBhbHBoYT0w"
    "LjMwLCB6b3JkZXI9MCwKICAgICAgICAgICAgICAgbGFiZWw9ZnInU3RlcC00IHRyYWluaW5nIGJhbmQgICgkXHBte0hBTEZXSURUSF9SRUwqMTAwOi4xZn1cJSQpJykKICAgIGZvciBpYywgbHZsIGluIGVudW1lcmF0ZShwaWNrX2xldmVscyk6CiAgICAgICAgdW90"
    "ID0gRk9SQ0VfTEVWRUxTW2x2bF0KICAgICAgICBxX3RhcmdldCA9IHVvdCAqIHJlcy5ibGFkZV90X20KICAgICAgICBGMCA9IHFfdGFyZ2V0ICogKDIgKiByZXMuemV0YSAqICgyICogbnAucGkgKiBmMCkgKiogMikKICAgICAgICB3X25sLCBxX25sID0gcmVzLmZy"
    "Zl9pbXBsaWNpdChGMCwgcV9ncmlkKQogICAgICAgIGZfbmwgPSB3X25sIC8gKDIgKiBucC5waSkKICAgICAgICBheC5wbG90KGZfbmwsIHFfbmwgKiAxZTYsIGNvbG9yPWNvbG9yc1tpY10sIGxpbmV3aWR0aD0xLjcsCiAgICAgICAgICAgICAgICBsYWJlbD1mcick"
    "dS90ID0ge3VvdCoxMDA6LjJnfVwlJCAgJwogICAgICAgICAgICAgICAgICAgICAgIGZyJygkXHZhcmVwc2lsb25fe3tccm0gTkx9fT17bmxfZG9zZShucC5hcnJheShbdW90XSksYWxwaGEpWzBdKjEwMDouMmd9XCUkKScpCiAgICAgICAgIyBMaW5lYXIgYmFzZWxp"
    "bmUgKHRoaW4gZG90dGVkKQogICAgICAgIGZfbGluX2F4aXMgPSBucC5saW5zcGFjZShmX2F4aXNfbG8sIGZfYXhpc19oaSwgNjAwKQogICAgICAgIHFfbGluID0gcmVzLmxpbmVhcl9mcmYoMiAqIG5wLnBpICogZl9saW5fYXhpcywgRjApCiAgICAgICAgYXgucGxv"
    "dChmX2xpbl9heGlzLCBxX2xpbiAqIDFlNiwgY29sb3I9Y29sb3JzW2ljXSwgbGluZXdpZHRoPTAuOSwKICAgICAgICAgICAgICAgIGxpbmVzdHlsZT0nOicsIGFscGhhPTAuNTUpCiAgICAgICAgIyBTYWRkbGUtbm9kZSBtYXJrZXIKICAgICAgICBpZiB3X25sLnNp"
    "emUgPiAxOgogICAgICAgICAgICB3X3NuLCBxX3NuID0gX3NhZGRsZV9ub2RlX3BlYWsod19ubCwgcV9ubCkKICAgICAgICAgICAgZl9zbiA9IHdfc24gLyAoMiAqIG5wLnBpKQogICAgICAgICAgICBkZl9wY3QgPSAoZl9zbiAtIGYwKSAvIGYwICogMTAwCiAgICAg"
    "ICAgICAgIGF4LnNjYXR0ZXIoZl9zbiwgcV9zbiAqIDFlNiwKICAgICAgICAgICAgICAgICAgICAgICBjb2xvcj1jb2xvcnNbaWNdLCBzPTQ2LCBlZGdlY29sb3I9J2snLAogICAgICAgICAgICAgICAgICAgICAgIHpvcmRlcj02LCBsaW5ld2lkdGg9MC42KQogICAg"
    "ICAgICAgICBheC5hbm5vdGF0ZShmcickXERlbHRhIGYvZiA9IHtkZl9wY3Q6Ky4yZn1cJSQnLAogICAgICAgICAgICAgICAgICAgICAgICB4eT0oZl9zbiwgcV9zbiAqIDFlNiksCiAgICAgICAgICAgICAgICAgICAgICAgIHh5dGV4dD0oNywgNCksIHRleHRjb29y"
    "ZHM9J29mZnNldCBwb2ludHMnLAogICAgICAgICAgICAgICAgICAgICAgICBmb250c2l6ZT04LjUsIGNvbG9yPWNvbG9yc1tpY10pCiAgICAjIEJhY2tib25lIGN1cnZlIChzYWRkbGUtbm9kZSBsb2N1cyBhY3Jvc3MgYWxsIDEwIHUvdCkKICAgIGlmIGJhY2tib25l"
    "X3B0cy5zaXplID4gMDoKICAgICAgICBheC5wbG90KGJhY2tib25lX3B0c1s6LCAwXSwgYmFja2JvbmVfcHRzWzosIDFdLAogICAgICAgICAgICAgICAgY29sb3I9J2snLCBsaW5ld2lkdGg9MS40LCBsaW5lc3R5bGU9Jy0tJywgYWxwaGE9MC42NSwKICAgICAgICAg"
    "ICAgICAgIGxhYmVsPSdiYWNrYm9uZSAoc2FkZGxlLW5vZGUgbG9jdXMpJywgem9yZGVyPTUpCiAgICBheC5heHZsaW5lKGYwLCBjb2xvcj0naycsIGxpbmVzdHlsZT0nOicsIGxpbmV3aWR0aD0wLjksIGFscGhhPTAuNTUpCiAgICBheC5zZXRfeGxhYmVsKCdGcmVx"
    "dWVuY3kgIFtIel0nKQogICAgYXguc2V0X3lsYWJlbChyJyR8cXwkICBbwrVtXScpCiAgICBheC5zZXRfeGxpbShmX2F4aXNfbG8sIGZfYXhpc19oaSkKICAgIGF4LnNldF95bGltKGJvdHRvbT0wKQogICAgYXguZ3JpZChUcnVlLCBhbHBoYT0wLjMwKQogICAgYXgu"
    "bGVnZW5kKGxvYz0ndXBwZXIgbGVmdCcsIGZyYW1lYWxwaGE9MC45MiwgZm9udHNpemU9OC4wLAogICAgICAgICAgICAgIG5jb2w9MSwgdGl0bGU9J3NvbGlkOiBub25saW5lYXIgIMK3ICBkb3R0ZWQ6IGxpbmVhcicpCiAgICBheC5zZXRfdGl0bGUoJyhhKSAgVHVu"
    "ZWQg4oCUIG1vZGUtMzUgY3ViaWMgYmFja2JvbmUgYmVuZCcsCiAgICAgICAgICAgICAgICAgZm9udHNpemU9MTAuNSkKCiAgICAjIOKUgOKUgCBQYW5lbCAoYik6IE1pc3R1bmVkIHdvcnN0LWNhc2UgZW52ZWxvcGUg4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA"
    "4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSACiAgICBheCA9IGF4ZXNbMV0KICAgIHJuZyA9IG5wLnJhbmRvbS5kZWZhdWx0X3JuZyhzZWVkPTIwMjYpCiAgICBzaWdtYV9tYXNzID0gMC4wMQogICAgZGVsdGFfZiA9IGJ1aWxk"
    "X21pc3R1bmVkX3Jlc29uYXRvcl9mYW1pbHkocm5nLCBOX0JMQURFUywgc2lnbWFfbWFzcykKICAgIGZfYXhpcyA9IG5wLmxpbnNwYWNlKGZfYXhpc19sbywgZl9heGlzX2hpLCAxMDAwKQoKICAgIGRlZiB1cHBlcl9icmFuY2hfYmxhZGUocmVzX2I6IE1vZGUzNUZS"
    "RiwgRjA6IGZsb2F0KSAtPiBucC5uZGFycmF5OgogICAgICAgICIiIlJhc3RlcmlzZSBvbmUgYmxhZGUncyBoYXJkZW5pbmctRHVmZmluZyBGUkYgbWFuaWZvbGQgb250bwogICAgICAgIGZfYXhpcywgdGFraW5nIHRoZSBtYXhpbXVtIHEgd2l0aGluIGFuIGFkYXB0"
    "aXZlIHdpbmRvdy4gIFRoZQogICAgICAgIG1hbmlmb2xkIHNwYWNpbmcgd2lkZW5zIG5lYXIgdGhlIHNhZGRsZS1ub2RlIHRpcDsgYW4gU04tYnJpZGdlCiAgICAgICAgbWF4LWZpbHRlciB0aGVuIGZpbGxzIHRoZSByZXNpZHVhbCBjbGlmZiBzbyB0aGUgY3Jvc3Mt"
    "YmxhZGUKICAgICAgICBlbnZlbG9wZSBqb2lucyBjb250aW51b3VzbHkuIiIiCiAgICAgICAgd19iLCBxX2IgPSByZXNfYi5mcmZfaW1wbGljaXQoRjAsIHFfZ3JpZCkKICAgICAgICBpZiB3X2Iuc2l6ZSA9PSAwOgogICAgICAgICAgICByZXR1cm4gbnAuemVyb3Nf"
    "bGlrZShmX2F4aXMpCiAgICAgICAgZl9iID0gd19iIC8gKDIgKiBucC5waSkKICAgICAgICBvcmRlciA9IG5wLmFyZ3NvcnQoZl9iKQogICAgICAgIGZzID0gZl9iW29yZGVyXTsgcXMgPSBxX2Jbb3JkZXJdCiAgICAgICAgZGZfYmluID0gZl9heGlzWzFdIC0gZl9h"
    "eGlzWzBdCiAgICAgICAgd2luID0gMi41ICogZGZfYmluICAgICAgICAgICAgICAgICAgICAgICAjIGFkYXB0aXZlIHNlYXJjaCB3aW5kb3cKICAgICAgICBlbnYgPSBucC56ZXJvc19saWtlKGZfYXhpcykKICAgICAgICBsb19pZHggPSBucC5zZWFyY2hzb3J0ZWQo"
    "ZnMsIGZfYXhpcyAtIHdpbiwgc2lkZT0nbGVmdCcpCiAgICAgICAgaGlfaWR4ID0gbnAuc2VhcmNoc29ydGVkKGZzLCBmX2F4aXMgKyB3aW4sIHNpZGU9J3JpZ2h0JykKICAgICAgICBmb3IgayBpbiByYW5nZShmX2F4aXMuc2l6ZSk6CiAgICAgICAgICAgIGlmIGhp"
    "X2lkeFtrXSA+IGxvX2lkeFtrXToKICAgICAgICAgICAgICAgIGVudltrXSA9IHFzW2xvX2lkeFtrXTpoaV9pZHhba11dLm1heCgpCiAgICAgICAgaWYgZW52Lm1heCgpID4gMDoKICAgICAgICAgICAgZnJvbSBzY2lweS5uZGltYWdlIGltcG9ydCBtYXhpbXVtX2Zp"
    "bHRlcjFkCiAgICAgICAgICAgIHNuX2JyaWRnZV9iaW5zID0gbWF4KDMsIGludChyb3VuZCgwLjggLyBkZl9iaW4pKSkgICAjIOKJiDAuOCBIegogICAgICAgICAgICBlbnYgPSBtYXhpbXVtX2ZpbHRlcjFkKGVudiwgc2l6ZT1zbl9icmlkZ2VfYmlucywgbW9kZT0n"
    "bmVhcmVzdCcpCiAgICAgICAgcmV0dXJuIGVudgoKICAgICMgU3RlcC00IHRyYWluaW5nIGJhbmQgKHNhbWUgYXMgcGFuZWwgYSkKICAgIGF4LmF4dnNwYW4oYmFuZF9sbywgYmFuZF9oaSwgY29sb3I9JyM5ZWM2ZTAnLCBhbHBoYT0wLjMwLCB6b3JkZXI9MCwKICAg"
    "ICAgICAgICAgICAgbGFiZWw9ZnInU3RlcC00IHRyYWluaW5nIGJhbmQnKQogICAgcGVha19yZWNvcmRzID0gW10KICAgIGZvciBpYywgbHZsIGluIGVudW1lcmF0ZShwaWNrX2xldmVscyk6CiAgICAgICAgdW90ID0gRk9SQ0VfTEVWRUxTW2x2bF0KICAgICAgICBx"
    "X3RhcmdldCA9IHVvdCAqIHJlcy5ibGFkZV90X20KICAgICAgICBGMCA9IHFfdGFyZ2V0ICogKDIgKiByZXMuemV0YSAqICgyICogbnAucGkgKiBmMCkgKiogMikKICAgICAgICBlbnYgPSBucC56ZXJvc19saWtlKGZfYXhpcykKICAgICAgICBmb3IgZGkgaW4gZGVs"
    "dGFfZjoKICAgICAgICAgICAgZl9ibGFkZSA9IGYwICogKDEuMCArIGRpKQogICAgICAgICAgICByZXNfYiA9IE1vZGUzNUZSRihmX2xpbl9Iej1mX2JsYWRlLCBhbHBoYT1hbHBoYSkKICAgICAgICAgICAgZW52ID0gbnAubWF4aW11bShlbnYsIHVwcGVyX2JyYW5j"
    "aF9ibGFkZShyZXNfYiwgRjApKQogICAgICAgIGF4LnBsb3QoZl9heGlzLCBlbnYgKiAxZTYsIGNvbG9yPWNvbG9yc1tpY10sIGxpbmV3aWR0aD0xLjcsCiAgICAgICAgICAgICAgICBsYWJlbD1mcickdS90ID0ge3VvdCoxMDA6LjJnfVwlJCcpCiAgICAgICAgaWYg"
    "ZW52Lm1heCgpID4gMDoKICAgICAgICAgICAgaXBrID0gaW50KG5wLmFyZ21heChlbnYpKQogICAgICAgICAgICBkZl9wY3QgPSAoZl9heGlzW2lwa10gLSBmMCkgLyBmMCAqIDEwMAogICAgICAgICAgICBheC5zY2F0dGVyKGZfYXhpc1tpcGtdLCBlbnZbaXBrXSAq"
    "IDFlNiwgY29sb3I9Y29sb3JzW2ljXSwKICAgICAgICAgICAgICAgICAgICAgICBzPTQ2LCBlZGdlY29sb3I9J2snLCB6b3JkZXI9NiwgbGluZXdpZHRoPTAuNikKICAgICAgICAgICAgcGVha19yZWNvcmRzLmFwcGVuZCgoaWMsIGZfYXhpc1tpcGtdLCBlbnZbaXBr"
    "XSAqIDFlNiwgZGZfcGN0KSkKCiAgICAjIFN0YWNrZWQgYW5ub3RhdGlvbiBjb2x1bW4gYXQgdGhlIHJpZ2h0IGVkZ2Ug4oCUIGxlYWRlciBsaW5lcyBjb25uZWN0CiAgICAjIGVhY2ggbGFiZWwgdG8gaXRzIG1hcmtlciBzbyBhc3NvY2lhdGlvbiBpcyB1bmFtYmln"
    "dW91cyBldmVuIHdoZW4KICAgICMgc2V2ZXJhbCBwZWFrcyBsYW5kIG5lYXIgdGhlIHJpZ2h0IGJvdW5kYXJ5LgogICAgaWYgcGVha19yZWNvcmRzOgogICAgICAgIHBlYWtfcmVjb3Jkcy5zb3J0KGtleT1sYW1iZGEgcjogclsyXSwgcmV2ZXJzZT1UcnVlKQogICAg"
    "ICAgIHhfbGFiZWwgPSBmX2F4aXNfaGkgLSAwLjA0ICogKGZfYXhpc19oaSAtIGZfYXhpc19sbykKICAgICAgICB5X3RvcCA9IG1heChwWzJdIGZvciBwIGluIHBlYWtfcmVjb3JkcykgKiAxLjAwCiAgICAgICAgeV9ib3QgPSBtYXgoMi4wLCBtaW4ocFsyXSBmb3Ig"
    "cCBpbiBwZWFrX3JlY29yZHMpICogMC41NSkKICAgICAgICB5cyA9IChucC5saW5zcGFjZSh5X3RvcCwgeV9ib3QsIGxlbihwZWFrX3JlY29yZHMpKQogICAgICAgICAgICAgIGlmIGxlbihwZWFrX3JlY29yZHMpID4gMSBlbHNlIFtwZWFrX3JlY29yZHNbMF1bMl1d"
    "KQogICAgICAgIGZvciAoaWMsIGZwaywgcXBrLCBkZl9wY3QpLCB5X2xhYiBpbiB6aXAocGVha19yZWNvcmRzLCB5cyk6CiAgICAgICAgICAgIGF4LmFubm90YXRlKGZyJyRcRGVsdGEgZi9mID0ge2RmX3BjdDorLjJmfVwlJCcsCiAgICAgICAgICAgICAgICAgICAg"
    "ICAgIHh5PShmcGssIHFwayksCiAgICAgICAgICAgICAgICAgICAgICAgIHh5dGV4dD0oeF9sYWJlbCwgeV9sYWIpLAogICAgICAgICAgICAgICAgICAgICAgICBoYT0ncmlnaHQnLCB2YT0nY2VudGVyJywKICAgICAgICAgICAgICAgICAgICAgICAgZm9udHNpemU9"
    "OC41LCBjb2xvcj1jb2xvcnNbaWNdLAogICAgICAgICAgICAgICAgICAgICAgICBhcnJvd3Byb3BzPWRpY3QoYXJyb3dzdHlsZT0nLScsIGNvbG9yPWNvbG9yc1tpY10sCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBsaW5ld2lkdGg9MC41"
    "NSwgYWxwaGE9MC42LAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgc2hyaW5rQT0yLCBzaHJpbmtCPTQpKQogICAgYXguYXh2bGluZShmMCwgY29sb3I9J2snLCBsaW5lc3R5bGU9JzonLCBsaW5ld2lkdGg9MC45LCBhbHBoYT0wLjU1KQog"
    "ICAgYXguc2V0X3hsYWJlbCgnRnJlcXVlbmN5ICBbSHpdJykKICAgIGF4LnNldF94bGltKGZfYXhpc19sbywgZl9heGlzX2hpKQogICAgYXguZ3JpZChUcnVlLCBhbHBoYT0wLjMwKQogICAgYXgubGVnZW5kKGxvYz0ndXBwZXIgbGVmdCcsIGZyYW1lYWxwaGE9MC45"
    "MiwgZm9udHNpemU9OC4wLAogICAgICAgICAgICAgIHRpdGxlPXInJFxzaWdtYV9tID0gMVwlJCwgMzYgYmxhZGVzJykKICAgIGF4LnNldF90aXRsZSgnKGIpICBNaXN0dW5lZCDigJQgd29yc3QtY2FzZSBlbnZlbG9wZSBhY3Jvc3MgYmxhZGVzJywKICAgICAgICAg"
    "ICAgICAgICBmb250c2l6ZT0xMC41KQoKICAgIGZpZy5zdXB0aXRsZSgnRmlndXJlIEY3IOKAlCBNb2RlLTM1IEZSRiBmYW1pbHk6ICcKICAgICAgICAgICAgICAgICAnY3ViaWMtTkwgYmFja2JvbmUgYmVuZCAoYSkgYW5kIG1pc3R1bmluZyBhbXBsaWZpY2F0aW9u"
    "IChiKScsCiAgICAgICAgICAgICAgICAgZm9udHNpemU9MTIuNSwgeT0xLjAyKQogICAgZmlnLnNhdmVmaWcob3V0LCBiYm94X2luY2hlcz0ndGlnaHQnKQogICAgcGx0LmNsb3NlKGZpZykKCgpkZWYgZmlnX0Y4X2NvbXBvc2l0ZShwZXJfbGV2ZWxfczQ6IHBkLkRh"
    "dGFGcmFtZSwgY291cGxpbmc6IHBkLkRhdGFGcmFtZSwKICAgICAgICAgICAgICAgICAgICAgYmxpbmRfZGY6IHBkLkRhdGFGcmFtZSwgcmV0ZW50aW9uOiBwZC5EYXRhRnJhbWUsCiAgICAgICAgICAgICAgICAgICAgIGFscGhhOiBmbG9hdCwgb3V0OiBQYXRoKToK"
    "ICAgICIiIlNpbmdsZSBtdWx0aS1wYW5lbCBzdW1tYXJ5IGZpZ3VyZSBmb3IgdGhlIHBhcGVyLiIiIgogICAgZmlnID0gcGx0LmZpZ3VyZShmaWdzaXplPSgxMy41LCA4LjUpKQogICAgZ3MgPSBncmlkc3BlYy5HcmlkU3BlYygyLCAyLCBoc3BhY2U9MC4zNiwgd3Nw"
    "YWNlPTAuMjcpCgogICAgIyAoYSkgUsKyKHUvdCkKICAgIGF4ID0gZmlnLmFkZF9zdWJwbG90KGdzWzAsIDBdKQogICAgZm9yIG1vZGVsLCBzdWIgaW4gcGVyX2xldmVsX3M0Lmdyb3VwYnkoJ21vZGVsJyk6CiAgICAgICAgc3ViID0gc3ViLnNvcnRfdmFsdWVzKCd1"
    "b3QnKQogICAgICAgIGF4LnBsb3Qoc3ViWyd1b3QnXSAqIDEwMCwgc3ViWydSMiddLCBtYXJrZXI9J28nLCBsYWJlbD1tb2RlbCwKICAgICAgICAgICAgICAgIGNvbG9yPVBBTEVUVEUuZ2V0KG1vZGVsLCAnaycpLCBsaW5ld2lkdGg9MS44KQogICAgYXguc2V0X3hz"
    "Y2FsZSgnbG9nJyk7IGF4LmdyaWQoVHJ1ZSwgYWxwaGE9MC4zNSwgd2hpY2g9J2JvdGgnKQogICAgX3NoYWRlX3JlZ2ltZXMoYXgsIGFscGhhLCBGT1JDRV9MRVZFTFMgKiAxMDApCiAgICBheC5zZXRfeGxhYmVsKHInJHUvdCQgIFslXScpOyBheC5zZXRfeWxhYmVs"
    "KHInJFJeMiQgIFN0YWdlLTQnKQogICAgYXgubGVnZW5kKGxvYz0nbG93ZXIgbGVmdCcsIGZvbnRzaXplPTguNSkKICAgIGF4LnNldF90aXRsZSgnKGEpIEFjY3VyYWN5IGFjcm9zcyBOTCBkb3NlJykKICAgIGF4LnNldF95bGltKDAuMjAsIDEuMDIpCgogICAgIyAo"
    "YikgY291cGxpbmcgcGVuYWx0eQogICAgYXggPSBmaWcuYWRkX3N1YnBsb3QoZ3NbMCwgMV0pCiAgICBmb3IgbW9kZWwsIHN1YiBpbiBjb3VwbGluZy5ncm91cGJ5KCdtb2RlbCcpOgogICAgICAgIHN1YiA9IHN1Yi5zb3J0X3ZhbHVlcygndW90JykKICAgICAgICBh"
    "eC5wbG90KHN1YlsndW90J10gKiAxMDAsIHN1YlsnY291cGxpbmdfcGVuYWx0eSddLCBtYXJrZXI9J28nLCBsYWJlbD1tb2RlbCwKICAgICAgICAgICAgICAgIGNvbG9yPVBBTEVUVEUuZ2V0KG1vZGVsLCAnaycpLCBsaW5ld2lkdGg9MS44KQogICAgYXguYXhobGlu"
    "ZSgwLCBjb2xvcj0naycsIGxpbmVzdHlsZT0nOicsIGxpbmV3aWR0aD0wLjcpCiAgICBheC5zZXRfeHNjYWxlKCdsb2cnKTsgYXguZ3JpZChUcnVlLCBhbHBoYT0wLjM1LCB3aGljaD0nYm90aCcpCiAgICBfc2hhZGVfcmVnaW1lcyhheCwgYWxwaGEsIEZPUkNFX0xF"
    "VkVMUyAqIDEwMCkKICAgIGF4LnNldF94bGFiZWwocickdS90JCAgWyVdJykKICAgIGF4LnNldF95bGFiZWwocickXERlbHRhJE1BUEUgIChTNCAkLSQgUzIpICBbJV0nKQogICAgYXgubGVnZW5kKGxvYz0nYmVzdCcsIGZvbnRzaXplPTguNSkKICAgIGF4LnNldF90"
    "aXRsZSgnKGIpIE1pc3R1bmluZyAkXFx0aW1lcyQgTkwgY291cGxpbmcgcGVuYWx0eScpCgogICAgIyAoYykgQmxpbmQtc3BvdCBiYXJzCiAgICBheCA9IGZpZy5hZGRfc3VicGxvdChnc1sxLCAwXSkKICAgIGJsaW5kX3M0ID0gYmxpbmRfZGZbYmxpbmRfZGZbJ2Js"
    "aW5kJ10uc3RyLnN0YXJ0c3dpdGgoJ3N0YWdlNCcpXS5jb3B5KCkKICAgIGJzMV9sZXZlbHMsIGJzMl9sZXZlbHMgPSB7MywgNCwgNX0sIHs3LCA4LCA5fQogICAgdHJhaW5fbGV2ZWxzID0gc2V0KHJhbmdlKDEwKSkgLSBiczFfbGV2ZWxzIC0gYnMyX2xldmVscwog"
    "ICAgbW9kZWxzID0gc29ydGVkKHBlcl9sZXZlbF9zNFsnbW9kZWwnXS51bmlxdWUoKSkKICAgIHggPSBucC5hcmFuZ2UobGVuKG1vZGVscykpOyB3aWR0aCA9IDAuMjcKICAgIHRyYWluX21hcGUsIGJzMV9tYXBlLCBiczJfbWFwZSA9IFtdLCBbXSwgW10KICAgIGZv"
    "ciBtIGluIG1vZGVsczoKICAgICAgICBzdWIgPSBwZXJfbGV2ZWxfczRbcGVyX2xldmVsX3M0Wydtb2RlbCddID09IG1dCiAgICAgICAgZGVmIHdtZWFuKGxldmVscyk6CiAgICAgICAgICAgIHMgPSBzdWJbc3ViWydsZXZlbCddLmlzaW4obGV2ZWxzKV0KICAgICAg"
    "ICAgICAgcmV0dXJuIGZsb2F0KChzWydNQVBFJ10gKiBzWyduJ10pLnN1bSgpIC8gc1snbiddLnN1bSgpKSBpZiBzWyduJ10uc3VtKCkgZWxzZSBmbG9hdCgnbmFuJykKICAgICAgICB0cmFpbl9tYXBlLmFwcGVuZCh3bWVhbih0cmFpbl9sZXZlbHMpKQogICAgICAg"
    "IGJzMV9tYXBlLmFwcGVuZChmbG9hdChibGluZF9zNFsoYmxpbmRfczRbJ21vZGVsJ10gPT0gbSkKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgJiAoYmxpbmRfczRbJ2JsaW5kJ10gPT0gJ3N0YWdlNF9CUzEnKV1bJ01BUEUnXS5pbG9jWzBd"
    "KSkKICAgICAgICBiczJfbWFwZS5hcHBlbmQoZmxvYXQoYmxpbmRfczRbKGJsaW5kX3M0Wydtb2RlbCddID09IG0pCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICYgKGJsaW5kX3M0WydibGluZCddID09ICdzdGFnZTRfQlMyJyldWydNQVBF"
    "J10uaWxvY1swXSkpCiAgICBheC5iYXIoeCAtIHdpZHRoLCB0cmFpbl9tYXBlLCB3aWR0aCwgbGFiZWw9J0luLXRyYWluJywgY29sb3I9JyNhNmNlZTMnLCBlZGdlY29sb3I9J2snLCBsaW5ld2lkdGg9MC41KQogICAgYXguYmFyKHgsICAgICAgICAgYnMxX21hcGUs"
    "ICAgd2lkdGgsIGxhYmVsPSdCUzEgb25zZXQnLCBjb2xvcj0nI2ZkYmY2ZicsIGVkZ2Vjb2xvcj0naycsIGxpbmV3aWR0aD0wLjUpCiAgICBheC5iYXIoeCArIHdpZHRoLCBiczJfbWFwZSwgICB3aWR0aCwgbGFiZWw9J0JTMiBkZWVwJywgIGNvbG9yPScjZmI5YTk5"
    "JywgZWRnZWNvbG9yPSdrJywgbGluZXdpZHRoPTAuNSkKICAgIGF4LnNldF94dGlja3MoeCk7IGF4LnNldF94dGlja2xhYmVscyhtb2RlbHMsIGZvbnRzaXplPTkpCiAgICBheC5zZXRfeWxhYmVsKCdNQVBFICBbJV0nKQogICAgYXguZ3JpZChUcnVlLCBhbHBoYT0w"
    "LjM1LCBheGlzPSd5Jyk7IGF4LnNldF9heGlzYmVsb3coVHJ1ZSkKICAgIGF4LmxlZ2VuZChsb2M9J3VwcGVyIGxlZnQnLCBmb250c2l6ZT04LjUpCiAgICBheC5zZXRfdGl0bGUoJyhjKSBCbGluZC1zcG90IGV4dHJhcG9sYXRpb24gY29zdCcpCgogICAgIyAoZCkg"
    "UmV0ZW50aW9uIGhlYXRtYXAKICAgIGF4ID0gZmlnLmFkZF9zdWJwbG90KGdzWzEsIDFdKQogICAgZmluYWwgPSByZXRlbnRpb25bcmV0ZW50aW9uWydhZnRlcl9zdGFnZSddID09IDRdLmNvcHkoKQogICAgcGl2b3QgPSBmaW5hbC5waXZvdF90YWJsZShpbmRleD0n"
    "bW9kZWwnLCBjb2x1bW5zPSdldmFsX3N0YWdlJywgdmFsdWVzPSdNQVBFJykKICAgIGltID0gYXguaW1zaG93KHBpdm90LnZhbHVlcywgY21hcD0nUmRZbEJ1X3InLCBhc3BlY3Q9J2F1dG8nLAogICAgICAgICAgICAgICAgICAgdm1pbj0wLCB2bWF4PW1heCgzMC4w"
    "LCBucC5uYW5tYXgocGl2b3QudmFsdWVzKSkpCiAgICBheC5zZXRfeHRpY2tzKG5wLmFyYW5nZShwaXZvdC5zaGFwZVsxXSkpCiAgICBheC5zZXRfeHRpY2tsYWJlbHMoW2YnU3tjfScgZm9yIGMgaW4gcGl2b3QuY29sdW1uc10pCiAgICBheC5zZXRfeXRpY2tzKG5w"
    "LmFyYW5nZShwaXZvdC5zaGFwZVswXSkpCiAgICBheC5zZXRfeXRpY2tsYWJlbHMocGl2b3QuaW5kZXgsIGZvbnRzaXplPTkpCiAgICBmb3IgaSBpbiByYW5nZShwaXZvdC5zaGFwZVswXSk6CiAgICAgICAgZm9yIGogaW4gcmFuZ2UocGl2b3Quc2hhcGVbMV0pOgog"
    "ICAgICAgICAgICB2ID0gcGl2b3QudmFsdWVzW2ksIGpdCiAgICAgICAgICAgIGF4LnRleHQoaiwgaSwgZid7djouMWZ9JywgaGE9J2NlbnRlcicsIHZhPSdjZW50ZXInLAogICAgICAgICAgICAgICAgICAgIGNvbG9yPSdibGFjaycgaWYgdiA8IDE1IGVsc2UgJ3do"
    "aXRlJywgZm9udHNpemU9OSkKICAgIHBsdC5jb2xvcmJhcihpbSwgYXg9YXgsIGxhYmVsPSdNQVBFIFslXScpCiAgICBheC5zZXRfdGl0bGUoJyhkKSBDYXRhc3Ryb3BoaWMtZm9yZ2V0dGluZyBjaGVjayAoYWZ0ZXIgUzQpJykKCiAgICBmaWcuc3VwdGl0bGUoJ01l"
    "Y2hhbmljYWwgZmlkZWxpdHkgb2YgdGhlIHRocmVlIHN1cnJvZ2F0ZXMgYWNyb3NzIHRoZSAnCiAgICAgICAgICAgICAgICAgJ21pc3R1bmluZ+KAk25vbmxpbmVhcml0eSByZWdpbWUgIChTdGVwIDUgYWJsYXRpb24pJywKICAgICAgICAgICAgICAgICBmb250c2l6"
    "ZT0xMywgeT0xLjAxNSkKICAgIGZpZy5zYXZlZmlnKG91dCwgYmJveF9pbmNoZXM9J3RpZ2h0JykKICAgIHBsdC5jbG9zZShmaWcpCgoKIyDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDi"
    "lIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDi"
    "lIDilIDilIDilIDilIAKIyAgIE1BUktET1dOIFNVTU1BUlkKIyDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDi"
    "lIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIAKZGVmIHdyaXRlX21hcmtkb3duX3N1bW1hcnko"
    "cGVyX2xldmVsX3M0OiBwZC5EYXRhRnJhbWUsCiAgICAgICAgICAgICAgICAgICAgICAgICAgICBwZXJfbGV2ZWxfczI6IHBkLkRhdGFGcmFtZSwKICAgICAgICAgICAgICAgICAgICAgICAgICAgIGNvdXBsaW5nOiBwZC5EYXRhRnJhbWUsCiAgICAgICAgICAgICAg"
    "ICAgICAgICAgICAgICBibGluZF9kZjogcGQuRGF0YUZyYW1lLAogICAgICAgICAgICAgICAgICAgICAgICAgICAgcmV0ZW50aW9uOiBwZC5EYXRhRnJhbWUsCiAgICAgICAgICAgICAgICAgICAgICAgICAgICBkX2dhdGU6IERpY3Rbc3RyLCBBbnldLAogICAgICAg"
    "ICAgICAgICAgICAgICAgICAgICAgYWxwaGE6IGZsb2F0LAogICAgICAgICAgICAgICAgICAgICAgICAgICAgcm9sZXM6IERpY3Rbc3RyLCBBbnldLAogICAgICAgICAgICAgICAgICAgICAgICAgICAgb3V0OiBQYXRoKSAtPiBOb25lOgogICAgIiIiV3JpdGUgYSBz"
    "aG9ydCwgcGFwZXItcmVhZHkgc2VjdGlvbiB0aGF0IHF1b3RlcyB0aGUgaGVhZGxpbmUgbnVtYmVycy4KICAgIEFsbCBudW1iZXJzIGFyZSBwdWxsZWQgZnJvbSB0aGUgRGF0YUZyYW1lcyDigJQgbm8gbWFudWFsIGVkaXRpbmcuCgogICAgYGByb2xlc2BgIG1hcHMg"
    "YW5hbHlzaXMgcm9sZXMgKGNoYW1waW9uIC8gcGxhaW4gLyBwaW5uKSB0byB0aGUgYWN0dWFsIG1vZGVsCiAgICBuYW1lcyBwcmVzZW50IGluIHRoaXMgcnVuLCBzbyB0aGUgaGVhZGxpbmUgc2VjdGlvbiBzdGF5cyBjb3JyZWN0IGV2ZW4gd2hlbgogICAgdGhlIHRy"
    "YWluZXIgcmUtc2h1ZmZsZXMgbW9kZWwgbGV0dGVycyBiZXR3ZWVuIHZlcnNpb25zLiIiIgoKICAgIGRlZiBtKG1vZGVsLCBkZiwgbGV2ZWwsIGNvbCk6CiAgICAgICAgciA9IGRmWyhkZlsnbW9kZWwnXSA9PSBtb2RlbCkgJiAoZGZbJ2xldmVsJ10gPT0gbGV2ZWwp"
    "XQogICAgICAgIHJldHVybiBmbG9hdChyW2NvbF0uaWxvY1swXSkgaWYgbGVuKHIpIGVsc2UgZmxvYXQoJ25hbicpCgogICAgIyBSb2xlIOKGkiBhY3R1YWwgbW9kZWwgbmFtZSAoY2hhbXBpb24gaXMgdGhlIGlzX21haW4gUi1QSU5OLCBlLmcuIENfUlBJTk4pLgog"
    "ICAgY2hhbXAgPSByb2xlcy5nZXQoJ2NoYW1waW9uJykKICAgIHBsYWluID0gcm9sZXMuZ2V0KCdwbGFpbicpCiAgICBwaW5uICA9IHJvbGVzLmdldCgncGlubicpCiAgICAjIERpc3BsYXkgbGFiZWxzIHVzZWQgaW4gcHJvc2UgKGUuZy4gIkMtUlBJTk4iKS4KICAg"
    "IGNoYW1wX2Rpc3AgPSAoY2hhbXAgb3IgJ2NoYW1waW9uJykucmVwbGFjZSgnXycsICctJykKICAgIHBsYWluX2Rpc3AgPSAocGxhaW4gb3IgJ3BsYWluLU1MUCcpLnJlcGxhY2UoJ18nLCAnLScpCiAgICBwaW5uX2Rpc3AgID0gKHBpbm4gIG9yICdQSU5OJykucmVw"
    "bGFjZSgnXycsICctJykKCiAgICBkZWYgX2JzX21hcGUoZGYsIG1vZGVsLCBibGluZF90YWcpOgogICAgICAgICIiIkJsaW5kLXNwb3QgTUFQRSBmb3IgKG1vZGVsLCBibGluZF90YWcpOyBOYU4gaWYgdGhlIHJvdyBpcyBhYnNlbnQKICAgICAgICAobmV2ZXIgcmFp"
    "c2VzIOKAlCB0aGlzIHdhcyB0aGUgb3JpZ2luYWwgSW5kZXhFcnJvciBzb3VyY2UpLiIiIgogICAgICAgIGlmIG1vZGVsIGlzIE5vbmU6CiAgICAgICAgICAgIHJldHVybiBmbG9hdCgnbmFuJykKICAgICAgICByID0gZGZbKGRmWydtb2RlbCddID09IG1vZGVsKSAm"
    "IChkZlsnYmxpbmQnXSA9PSBibGluZF90YWcpXVsnTUFQRSddCiAgICAgICAgcmV0dXJuIGZsb2F0KHIuaWxvY1swXSkgaWYgbGVuKHIpIGVsc2UgZmxvYXQoJ25hbicpCgogICAgbGV2ZWxzX3RyYWluID0gWzAsIDEsIDIsIDZdICAgICAgICAgICAgICAjIGluLXRy"
    "YWluIChvdXRzaWRlIGJvdGggYmxpbmQgc3BvdHMpCiAgICBsZXZlbHNfQlMxID0gWzMsIDQsIDVdCiAgICBsZXZlbHNfQlMyID0gWzcsIDgsIDldCgogICAgcm5nX3VvdF9CUzEgPSAoRk9SQ0VfTEVWRUxTW2xldmVsc19CUzFdLm1pbigpLCBGT1JDRV9MRVZFTFNb"
    "bGV2ZWxzX0JTMV0ubWF4KCkpCiAgICBybmdfdW90X0JTMiA9IChGT1JDRV9MRVZFTFNbbGV2ZWxzX0JTMl0ubWluKCksIEZPUkNFX0xFVkVMU1tsZXZlbHNfQlMyXS5tYXgoKSkKICAgIGRmX0JTMV90cnV0aCA9IChhbHBoYSAqIHJuZ191b3RfQlMxWzBdICoqIDIs"
    "IGFscGhhICogcm5nX3VvdF9CUzFbMV0gKiogMikKICAgIGRmX0JTMl90cnV0aCA9IChhbHBoYSAqIHJuZ191b3RfQlMyWzBdICoqIDIsIGFscGhhICogcm5nX3VvdF9CUzJbMV0gKiogMikKCiAgICBzID0gW10KICAgIHMuYXBwZW5kKCcjIFN0ZXAgNiDigJQgTWVj"
    "aGFuaWNhbCBGaWRlbGl0eSBBbmFseXNpcyAoU3RlcC01IEFibGF0aW9uKVxuJykKICAgIHMuYXBwZW5kKCcjIyAxLiBOb25saW5lYXJpdHktZG9zZSBhbmNob3JcbicpCiAgICBzLmFwcGVuZChmJ0Zyb20gdGhlIFN0ZXAtMyBtb2RlLTM1IGJhY2tib25lICh0aGUg"
    "ZG9taW5hbnQgaGFyZGVuZXIgaW4gb3VyICcKICAgICAgICAgICAgICBmJ3NlbGVjdGVkIHNldCkgd2UgZml0IHRoZSBjdWJpYyByZWxhdGlvblxuXG4nCiAgICAgICAgICAgICAgZickJFxcRGVsdGEgZiAvIGYgXFwsKFxcJSkgPSBcXGFscGhhIFxcY2RvdCAodS90"
    "KV4yICxcXHFxdWFkICcKICAgICAgICAgICAgICBmJ1xcYWxwaGEgPSB7YWxwaGE6LjNlfSAsJCRcblxuJwogICAgICAgICAgICAgIGYnd2hpY2ggZ2l2ZXMgdGhlIHJlZ2ltZSBicmVha3BvaW50cyB1c2VkIHRocm91Z2hvdXQgdGhpcyBzZWN0aW9uOlxuXG4nCiAg"
    "ICAgICAgICAgICAgZid8IHJlZ2ltZSB8ICRcXERlbHRhIGYvZiQgdHJ1dGggfCAkdS90JCB8XG4nCiAgICAgICAgICAgICAgZid8LS0tfC0tLXwtLS18XG4nCiAgICAgICAgICAgICAgZid8IGxpbmVhciAgIHwgJDwwLjA1XFwlJCAgICAgICB8ICR1L3QgPCB7bnAu"
    "c3FydCgwLjA1L2FscGhhKSoxMDA6LjNmfVxcJSQgfFxuJwogICAgICAgICAgICAgIGYnfCB3ZWFrIE5MICB8ICQwLjA1JOKAkyQwLjVcXCUkICB8ICR1L3QgXFxpbiBbe25wLnNxcnQoMC4wNS9hbHBoYSkqMTAwOi4zZn0se25wLnNxcnQoMC41L2FscGhhKSoxMDA6"
    "LjNmfV1cXCUkIHxcbicKICAgICAgICAgICAgICBmJ3wgc3Ryb25nIE5MfCAkXFxnZXEgMC41XFwlJCAgIHwgJHUvdCBcXGdlcSB7bnAuc3FydCgwLjUvYWxwaGEpKjEwMDouM2Z9XFwlJCB8XG5cbicKICAgICAgICAgICAgICBmJ1dpdGhpbiB0aGUgU3RlcC01IGZv"
    "cmNlIHJhbmdlICgkdS90IFxcbGVxIDAuMlxcJSQpIHRoZSBkZWVwZXN0ICcKICAgICAgICAgICAgICBmJ2xldmVsIHJlYWNoZXMgYSB0cnVlICRcXERlbHRhIGYvZiBcXGFwcHJveCB7YWxwaGEqRk9SQ0VfTEVWRUxTWy0xXSoqMjouMmZ9XFwlJCAnCiAgICAgICAg"
    "ICAgICAgZidvbiBtb2RlIDM1OyBtb2RlcyAzNCBhbmQgMzIgc3RheSBiZWxvdyAkMC4wNVxcJSQgJwogICAgICAgICAgICAgIGYnb3ZlciB0aGUgc2FtZSByYW5nZSBhbmQgYXJlIHJlcG9ydGVkIGFzICplZmZlY3RpdmVseSBsaW5lYXIqLlxuJykKCiAgICBzLmFw"
    "cGVuZCgnXG4jIyAyLiBQZXItcmVnaW1lIGFjY3VyYWN5IChTdGFnZSA0OiBtaXN0dW5lZCArIG5vbmxpbmVhcilcbicpCiAgICBzLmFwcGVuZCgnV2VpZ2h0ZWQtYnktc2FtcGxlIE1BUEUgZm9yIGVhY2ggbW9kZWwgaW4gZWFjaCBOTC1kb3NlIHJlZ2ltZSAnCiAg"
    "ICAgICAgICAgICAgJyh3ZWlnaHRzID0gc2FtcGxlIGNvdW50ICRuJCBpbiBlYWNoIGxldmVsKS4gIE5vdGU6IGV2ZXJ5IFN0YWdlLTQgJwogICAgICAgICAgICAgICdzYW1wbGUgaXMgbWlzdHVuZWQ7ICJsaW5lYXIgcmVnaW1lIiBoZXJlIG1lYW5zICp0aGUgY3Vi"
    "aWMtTkwgJwogICAgICAgICAgICAgICdjb250cmlidXRpb24gaXMgYmVsb3cgMC4wNSAlIG9mICRmJCogKGkuZS4gbW9kZS0zNSBiYWNrYm9uZSAnCiAgICAgICAgICAgICAgJ3NoaWZ0IGlzIG5vdCB5ZXQgbWVhc3VyYWJsZSksIG5vdCB0aGF0IHRoZSByZXNwb25z"
    "ZSBpcyBsaW5lYXIuXG5cbicKICAgICAgICAgICAgICAnfCBtb2RlbCB8IGxpbmVhciAobWlzdHVuZWQgb25seSkgfCB3ZWFrIE5MIHwgc3Ryb25nIE5MIHxcbnwtLS18LS0tfC0tLXwtLS18XG4nKQogICAgIyBNYXAgcmVnaW1lIOKGkiBsZXZlbHMKICAgIHJlZ2lt"
    "ZV9sZXZlbHMgPSB7J2xpbmVhcic6IFtdLCAnd2Vha05MJzogW10sICdzdHJvbmdOTCc6IFtdfQogICAgZm9yIGx2bCBpbiByYW5nZSgxMCk6CiAgICAgICAgcmVnaW1lX2xldmVsc1tjbGFzc2lmeV9yZWdpbWUoRk9SQ0VfTEVWRUxTW2x2bF0sIGFscGhhKV0uYXBw"
    "ZW5kKGx2bCkKICAgIGZvciBtb2RlbCBpbiBzb3J0ZWQocGVyX2xldmVsX3M0Wydtb2RlbCddLnVuaXF1ZSgpKToKICAgICAgICByb3cgPSBbbW9kZWxdCiAgICAgICAgZm9yIHJfbmFtZSBpbiBbJ2xpbmVhcicsICd3ZWFrTkwnLCAnc3Ryb25nTkwnXToKICAgICAg"
    "ICAgICAgbHZscyA9IHJlZ2ltZV9sZXZlbHNbcl9uYW1lXQogICAgICAgICAgICBpZiBub3QgbHZsczoKICAgICAgICAgICAgICAgIHJvdy5hcHBlbmQoJ+KAlCcpCiAgICAgICAgICAgICAgICBjb250aW51ZQogICAgICAgICAgICBzdWIgPSBwZXJfbGV2ZWxfczRb"
    "KHBlcl9sZXZlbF9zNFsnbW9kZWwnXSA9PSBtb2RlbCkKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAmIChwZXJfbGV2ZWxfczRbJ2xldmVsJ10uaXNpbihsdmxzKSldCiAgICAgICAgICAgIGlmIHN1YlsnbiddLnN1bSgpID09IDA6CiAgICAgICAgICAg"
    "ICAgICByb3cuYXBwZW5kKCfigJQnKQogICAgICAgICAgICBlbHNlOgogICAgICAgICAgICAgICAgd20gPSAoc3ViWydNQVBFJ10gKiBzdWJbJ24nXSkuc3VtKCkgLyBzdWJbJ24nXS5zdW0oKQogICAgICAgICAgICAgICAgcm93LmFwcGVuZChmJ3t3bTouMmZ9XFwl"
    "JykKICAgICAgICBzLmFwcGVuZCgnfCAnICsgJyB8ICcuam9pbihyb3cpICsgJyB8XG4nKQoKICAgIHMuYXBwZW5kKCdcbiMjIDMuIE1pc3R1bmluZ+KAk05vbmxpbmVhcml0eSBjb3VwbGluZyBwZW5hbHR5XG4nKQogICAgcy5hcHBlbmQoJ0F0IG1hdGNoZWQgJHUv"
    "dCQsICRcXERlbHRhXFx0ZXh0e01BUEV9ID0gJCBNQVBFJF97XFxybSBTNH0gLSAkTUFQRSRfe1xccm0gUzJ9JCAnCiAgICAgICAgICAgICAgJ2lzb2xhdGVzICpob3cgbXVjaCBleHRyYSBlcnJvciogbm9ubGluZWFyaXR5IGFkZHMgKm9uIHRvcCBvZiogJwogICAg"
    "ICAgICAgICAgICdtaXN0dW5pbmcuICBTbWFsbGVyIGlzIGJldHRlcjsgbmVnYXRpdmUgd291bGQgbWVhbiB0aGUgbW9kZWwgJwogICAgICAgICAgICAgICdoYXMgYWN0dWFsbHkgY29ycmVjdGVkIG1pc3R1bmVkLWxpbmVhciB2aWEgTkwgZXZpZGVuY2UuXG5cbicK"
    "ICAgICAgICAgICAgICAnfCBtb2RlbCB8IG1lYW4gJFxcRGVsdGEkTUFQRSBbJV0gfCBtYXggJFxcRGVsdGEkTUFQRSBbJV0gfFxufC0tLXwtLS18LS0tfFxuJykKICAgIGZvciBtb2RlbCBpbiBzb3J0ZWQoY291cGxpbmdbJ21vZGVsJ10udW5pcXVlKCkpOgogICAg"
    "ICAgIHN1YiA9IGNvdXBsaW5nW2NvdXBsaW5nWydtb2RlbCddID09IG1vZGVsXQogICAgICAgIHMuYXBwZW5kKGYnfCB7bW9kZWx9IHwge3N1YlsiY291cGxpbmdfcGVuYWx0eSJdLm1lYW4oKTouMmZ9ICcKICAgICAgICAgICAgICAgICBmJ3wge3N1YlsiY291cGxp"
    "bmdfcGVuYWx0eSJdLm1heCgpOi4yZn0gfFxuJykKCiAgICBzLmFwcGVuZCgnXG4jIyA0LiBCbGluZC1zcG90IGV4dHJhcG9sYXRpb24gY29zdCAoU3RhZ2UgNClcbicpCiAgICBzLmFwcGVuZChmJ0JTMSAob25zZXQsICR1L3QgXFxpbiBbe3JuZ191b3RfQlMxWzBd"
    "KjEwMDouMmZ9LHtybmdfdW90X0JTMVsxXSoxMDA6LjJmfV1cXCUkLCAnCiAgICAgICAgICAgICAgZickXFxEZWx0YSBmL2YkIHRydXRoICRcXGFwcHJveCBbe2RmX0JTMV90cnV0aFswXTouM2Z9LHtkZl9CUzFfdHJ1dGhbMV06LjNmfV1cXCUkKTsgJwogICAgICAg"
    "ICAgICAgIGYnQlMyIChkZWVwLCAkdS90IFxcaW4gW3tybmdfdW90X0JTMlswXSoxMDA6LjJmfSx7cm5nX3VvdF9CUzJbMV0qMTAwOi4yZn1dXFwlJCwgJwogICAgICAgICAgICAgIGYnJFxcRGVsdGEgZi9mJCB0cnV0aCAkXFxhcHByb3ggW3tkZl9CUzJfdHJ1dGhb"
    "MF06LjNmfSx7ZGZfQlMyX3RydXRoWzFdOi4zZn1dXFwlJCkuXG5cbicKICAgICAgICAgICAgICAnfCBtb2RlbCB8IGluLXRyYWluIE1BUEUgfCBCUzEgTUFQRSB8IEJTMiBNQVBFIHwgQlMxL2luLXRyYWluIHwgQlMyL2luLXRyYWluIHxcbicKICAgICAgICAgICAg"
    "ICAnfC0tLXwtLS18LS0tfC0tLXwtLS18LS0tfFxuJykKICAgIGJsaW5kX3M0ID0gYmxpbmRfZGZbYmxpbmRfZGZbJ2JsaW5kJ10uc3RyLnN0YXJ0c3dpdGgoJ3N0YWdlNCcpXQogICAgZm9yIG1vZGVsIGluIHNvcnRlZChwZXJfbGV2ZWxfczRbJ21vZGVsJ10udW5p"
    "cXVlKCkpOgogICAgICAgIHN1YiA9IHBlcl9sZXZlbF9zNFtwZXJfbGV2ZWxfczRbJ21vZGVsJ10gPT0gbW9kZWxdCiAgICAgICAgc3ViX3RyYWluID0gc3ViW3N1YlsnbGV2ZWwnXS5pc2luKFswLCAxLCAyLCA2XSldICAgIyBvdXRzaWRlIGJvdGggQlMKICAgICAg"
    "ICB0cmFpbl9tYXBlID0gKHN1Yl90cmFpblsnTUFQRSddICogc3ViX3RyYWluWyduJ10pLnN1bSgpIC8gc3ViX3RyYWluWyduJ10uc3VtKCkKICAgICAgICBiczEgPSBmbG9hdChibGluZF9zNFsoYmxpbmRfczRbJ21vZGVsJ10gPT0gbW9kZWwpCiAgICAgICAgICAg"
    "ICAgICAgICAgICAgICAgICAgICYgKGJsaW5kX3M0WydibGluZCddID09ICdzdGFnZTRfQlMxJyldWydNQVBFJ10uaWxvY1swXSkKICAgICAgICBiczIgPSBmbG9hdChibGluZF9zNFsoYmxpbmRfczRbJ21vZGVsJ10gPT0gbW9kZWwpCiAgICAgICAgICAgICAgICAg"
    "ICAgICAgICAgICAgICYgKGJsaW5kX3M0WydibGluZCddID09ICdzdGFnZTRfQlMyJyldWydNQVBFJ10uaWxvY1swXSkKICAgICAgICBzLmFwcGVuZChmJ3wge21vZGVsfSB8IHt0cmFpbl9tYXBlOi4yZn1cXCUgfCB7YnMxOi4yZn1cXCUgfCB7YnMyOi4yZn1cXCUg"
    "JwogICAgICAgICAgICAgICAgIGYnfCB7YnMxL3RyYWluX21hcGU6LjJmfcOXIHwge2JzMi90cmFpbl9tYXBlOi4yZn3DlyB8XG4nKQoKICAgIHMuYXBwZW5kKCdcbiMjIDUuIENhdGFzdHJvcGhpYy1mb3JnZXR0aW5nIHByb2ZpbGUgKGFmdGVyIGZpbmFsIFN0YWdl"
    "LTQgdHJhaW5pbmcpXG4nKQogICAgcy5hcHBlbmQoJ3wgbW9kZWwgfCBTdGFnZSAxIE1BUEUgfCBTdGFnZSAyIE1BUEUgfCBTdGFnZSAzIE1BUEUgfCBTdGFnZSA0IE1BUEUgfFxuJwogICAgICAgICAgICAgICd8LS0tfC0tLXwtLS18LS0tfC0tLXxcbicpCiAgICBm"
    "b3IgbW9kZWwgaW4gc29ydGVkKHJldGVudGlvblsnbW9kZWwnXS51bmlxdWUoKSk6CiAgICAgICAgcmV0ID0gcmV0ZW50aW9uWyhyZXRlbnRpb25bJ21vZGVsJ10gPT0gbW9kZWwpICYgKHJldGVudGlvblsnYWZ0ZXJfc3RhZ2UnXSA9PSA0KV0KICAgICAgICByZXQg"
    "PSByZXQuc2V0X2luZGV4KCdldmFsX3N0YWdlJykKICAgICAgICBzLmFwcGVuZChmJ3wge21vZGVsfSAnCiAgICAgICAgICAgICAgICAgZid8IHtyZXQubG9jWzEsIk1BUEUiXTouM2Z9XFwlICcKICAgICAgICAgICAgICAgICBmJ3wge3JldC5sb2NbMiwiTUFQRSJd"
    "Oi4zZn1cXCUgJwogICAgICAgICAgICAgICAgIGYnfCB7cmV0LmxvY1szLCJNQVBFIl06LjNmfVxcJSAnCiAgICAgICAgICAgICAgICAgZid8IHtyZXQubG9jWzQsIk1BUEUiXTouM2Z9XFwlIHxcbicpCgogICAgZ2FtbWEgPSBkX2dhdGVbJ2dhbW1hJ10KICAgIHMu"
    "YXBwZW5kKGYnXG4jIyA2LiB7Y2hhbXBfZGlzcH0gZ2F0ZSBhbmFseXNpc1xuJykKICAgIHMuYXBwZW5kKGYnUGVyLW1vZGUgTkwgY29udHJpYnV0aW9uIHdlaWdodHMgJFxcZ2FtbWFfbSQgJwogICAgICAgICAgICAgIGYnKHBvc3QtdHJhaW5pbmcsIG1lYW4gb3Zl"
    "ciB0aGUgdGVzdCBzd2VlcCk6XG5cbicKICAgICAgICAgICAgICBmJ3wgY29tcGFjdCAkbSQgfCBwaHlzaWNhbCBtb2RlIHwgRU8gfCAkXFxnYW1tYV9tJCB8XG58LS0tfC0tLXwtLS18LS0tfFxuJykKICAgIGZvciBpIGluIHJhbmdlKDMpOgogICAgICAgIHMuYXBw"
    "ZW5kKGYnfCB7aX0gfCB7U0VMRUNURURfTU9ERVNfUEhZU1tpXX0gfCB7U0VMRUNURURfRU9TW2ldfSAnCiAgICAgICAgICAgICAgICAgZid8IHtnYW1tYVtpXTouNGZ9IHxcbicpCiAgICBzLmFwcGVuZCgnXG5UaGUgJFxcZ2FtbWEkIHZhbHVlcyBhcmUgcmVtYXJr"
    "YWJseSB1bmlmb3JtICcKICAgICAgICAgICAgICBmJygkXFxnYW1tYV97e1xcbWlufX09e2dhbW1hLm1pbigpOi4zZn0kLCAnCiAgICAgICAgICAgICAgZickXFxnYW1tYV97e1xcbWF4fX09e2dhbW1hLm1heCgpOi4zZn0kKTogdGhlIGdhdGVkIHJlc2lkdWFsICcK"
    "ICAgICAgICAgICAgICAnbWVjaGFuaXNtIGRvZXMgKm5vdCogb3Zlci1hbGxvY2F0ZSBjYXBhY2l0eSB0byB0aGUgc3Ryb25nZXN0ICcKICAgICAgICAgICAgICAnaGFyZGVuZXIgKG1vZGUgMzUpLiAgSW5zdGVhZCBpdCByZWxpZXMgb24gdGhlIHBlci1zYW1wbGUg"
    "JwogICAgICAgICAgICAgICdnYXRlICRcXHNpZ21hKFdcXCxcXHZhcmVwc2lsb25fe1xccm0gTkx9KSQgdG8gZHluYW1pY2FsbHkgJwogICAgICAgICAgICAgICdzd2l0Y2ggdGhlIHJlc2lkdWFsIG9uLCB3aGljaCBpcyB3aGF0IGVuYWJsZXMgdGhlIGJvdW5kZWQg"
    "JwogICAgICAgICAgICAgICdlcnJvciBncm93dGggdmlzaWJsZSBpbiBGaWd1cmUgRjIuXG4nKQoKICAgIHMuYXBwZW5kKCdcbiMjIDcuIEhlYWRsaW5lIHN0YXRlbWVudHMgZm9yIHRoZSBwYXBlclxuJykKICAgICMgUHVsbCBoZWFkbGluZSBudW1iZXJzIOKAlCBt"
    "b2RlbHMgcmVzb2x2ZWQgYnkgcm9sZSwgbm90IGJ5IGhhcmQtY29kZWQgbGV0dGVyLgogICAgZF9zNCA9IHBlcl9sZXZlbF9zNFtwZXJfbGV2ZWxfczRbJ21vZGVsJ10gPT0gY2hhbXBdCiAgICBhX3M0ID0gcGVyX2xldmVsX3M0W3Blcl9sZXZlbF9zNFsnbW9kZWwn"
    "XSA9PSBwbGFpbl0KICAgIGJfczQgPSBwZXJfbGV2ZWxfczRbcGVyX2xldmVsX3M0Wydtb2RlbCddID09IHBpbm5dCgogICAgZGVmIF9teChkZik6ICAjIG1heCBNQVBFIG92ZXIgdGhlIHN0cm9uZ2x5LU5MIGJhbmQgKE5hTi1zYWZlIG9uIGVtcHR5KQogICAgICAg"
    "IHYgPSBkZltkZlsibGV2ZWwiXS5pc2luKHJlZ2ltZV9sZXZlbHNbInN0cm9uZ05MIl0pXVsiTUFQRSJdCiAgICAgICAgcmV0dXJuIGZsb2F0KHYubWF4KCkpIGlmIGxlbih2KSBlbHNlIGZsb2F0KCduYW4nKQoKICAgIGNoYW1wX3NubCA9IF9teChkX3M0KQogICAg"
    "cGxhaW5fc25sID0gX214KGFfczQpCiAgICBzLmFwcGVuZChmJzEuICAqKkFjcm9zcyB0aGUgc3Ryb25nbHktTkwgYmFuZCoqLCB7Y2hhbXBfZGlzcH0gaG9sZHMgU3RhZ2UtNCBNQVBFIHRvICcKICAgICAgICAgICAgICBmJyRcXGxlcSB7Y2hhbXBfc25sOi4yZn1c"
    "XCUkLCAnCiAgICAgICAgICAgICAgZid3aGlsZSB0aGUgcGxhaW4tTUxQIGJhc2VsaW5lIGRlZ3JhZGVzIHRvICcKICAgICAgICAgICAgICBmJyRcXHNpbSB7cGxhaW5fc25sOi4xZn1cXCUkIOKAlCAnCiAgICAgICAgICAgICAgZidhICRcXHNpbSB7cGxhaW5fc25s"
    "IC8gbWF4KGNoYW1wX3NubCwgMWUtNik6LjFmfVxcdGltZXMkIGltcHJvdmVtZW50LlxuJykKICAgIHMuYXBwZW5kKGYnMi4gIFRoZSBtaXN0dW5pbmfigJNOTCAqKmNvdXBsaW5nIHBlbmFsdHkqKiBhdmVyYWdlcyAnCiAgICAgICAgICAgICAgZickXFxsYW5nbGVc"
    "XERlbHRhXFx0ZXh0e3tNQVBFfX1cXHJhbmdsZSA9ICcKICAgICAgICAgICAgICBmJ3tjb3VwbGluZ1tjb3VwbGluZ1sibW9kZWwiXT09Y2hhbXBdWyJjb3VwbGluZ19wZW5hbHR5Il0ubWVhbigpOi4yZn1cXCUkICcKICAgICAgICAgICAgICBmJ2ZvciB7Y2hhbXBf"
    "ZGlzcH0sIHZzICcKICAgICAgICAgICAgICBmJ3tjb3VwbGluZ1tjb3VwbGluZ1sibW9kZWwiXT09cGlubl1bImNvdXBsaW5nX3BlbmFsdHkiXS5tZWFuKCk6LjJmfVxcJSBmb3Ige3Bpbm5fZGlzcH0gJwogICAgICAgICAgICAgIGYnYW5kIHtjb3VwbGluZ1tjb3Vw"
    "bGluZ1sibW9kZWwiXT09cGxhaW5dWyJjb3VwbGluZ19wZW5hbHR5Il0ubWVhbigpOi4yZn1cXCUgZm9yIHtwbGFpbl9kaXNwfSDigJQgJwogICAgICAgICAgICAgIGYndGhlIGNoYW1waW9uIGFkZHMgZXNzZW50aWFsbHkgbm8gZXh0cmEgZXJyb3IgZnJvbSB0aGUg"
    "Tkwgb24gdG9wIG9mIHRoZSAnCiAgICAgICAgICAgICAgZidtaXN0dW5lZC1saW5lYXIgYmFzZWxpbmUuXG4nKQogICAgIyBRdW90ZSBBQlNPTFVURSBCUyBNQVBFIGFsb25nc2lkZSB0aGUgcmF0aW8g4oCUIEEgYW5kIEIgYWxyZWFkeSBoYXZlIGhpZ2gKICAgICMg"
    "aW4tdHJhaW4gTUFQRSBvbiBTdGFnZSA0LCBzbyBhICJzbWFsbCIgQlMtcmF0aW8gZm9yIHRoZW0ganVzdCByZWZsZWN0cyBhCiAgICAjIGhpZ2ggYmFzZWxpbmUgKHNtYWxsIGRlbm9taW5hdG9yKSwgbm90IGJldHRlciBleHRyYXBvbGF0aW9uLgogICAgZF9pbiA9"
    "IGZsb2F0KGRfczRbZF9zNFsibGV2ZWwiXS5pc2luKFswLCAxLCAyLCA2XSldWyJNQVBFIl0ubWVhbigpKQogICAgYV9pbiA9IGZsb2F0KGFfczRbYV9zNFsibGV2ZWwiXS5pc2luKFswLCAxLCAyLCA2XSldWyJNQVBFIl0ubWVhbigpKQogICAgYl9pbiA9IGZsb2F0"
    "KGJfczRbYl9zNFsibGV2ZWwiXS5pc2luKFswLCAxLCAyLCA2XSldWyJNQVBFIl0ubWVhbigpKQogICAgZF9iczIgPSBfYnNfbWFwZShibGluZF9kZiwgY2hhbXAsICJzdGFnZTRfQlMyIikKICAgIGFfYnMyID0gX2JzX21hcGUoYmxpbmRfZGYsIHBsYWluLCAic3Rh"
    "Z2U0X0JTMiIpCiAgICBiX2JzMiA9IF9ic19tYXBlKGJsaW5kX2RmLCBwaW5uLCAgInN0YWdlNF9CUzIiKQogICAgcy5hcHBlbmQoZiczLiAgSW4gKipkZWVwLU5MIGV4dHJhcG9sYXRpb24qKiAoQlMyLCAkdS90IFxcaW4gWzAuMTQsMC4yMF1cXCUkLCAnCiAgICAg"
    "ICAgICAgICAgZidiZXlvbmQgdGhlIG1vZGVsXCdzIGluLXRyYWluIHJhbmdlKSB7Y2hhbXBfZGlzcH0gcmVhY2hlcyBNQVBFICQ9IHtkX2JzMjouMmZ9XFwlJCAnCiAgICAgICAgICAgICAgZicoJHtkX2JzMi9kX2luOi4yZn1cXHRpbWVzJCBpdHMgb3duIGluLXRy"
    "YWluIE1BUEUpLiAgSW4gYWJzb2x1dGUgdGVybXMgdGhpcyAnCiAgICAgICAgICAgICAgZidpcyAkXFxzaW0ge2FfYnMyL2RfYnMyOi4xZn1cXHRpbWVzJCBiZXR0ZXIgdGhhbiB7cGxhaW5fZGlzcH0gKHthX2JzMjouMmZ9XFwlKSAnCiAgICAgICAgICAgICAgZidh"
    "bmQgJFxcc2ltIHtiX2JzMi9kX2JzMjouMWZ9XFx0aW1lcyQgYmV0dGVyIHRoYW4ge3Bpbm5fZGlzcH0gKHtiX2JzMjouMmZ9XFwlKTsgJwogICAgICAgICAgICAgIGYne3BsYWluX2Rpc3B9IGFuZCB7cGlubl9kaXNwfSBzdGFydCBmcm9tIG11Y2ggaGlnaGVyIGlu"
    "LXRyYWluIE1BUEUgc28gdGhlaXIgJwogICAgICAgICAgICAgIGYnQlMvaW4tdHJhaW4gcmF0aW8gaXMgYXJ0aWZpY2lhbGx5IGxvdyAoc21hbGwgZGVub21pbmF0b3IpLCBub3QgYSBzaWduIG9mICcKICAgICAgICAgICAgICBmJ2JldHRlciBleHRyYXBvbGF0aW9u"
    "LlxuJykKICAgIHMuYXBwZW5kKGYnNC4gIE1vZGUgMzUgKEVPIDgpIGNhcnJpZXMgZXNzZW50aWFsbHkgYWxsIG9mIHRoZSAqbWVhc3VyYWJsZSogJwogICAgICAgICAgICAgIGYnZ2VvbWV0cmljLU5MIHNpZ25hbCBpbiB0aGUgU3RlcC01IGZvcmNlIHJhbmdlOyBt"
    "b2RlcyAzNCBhbmQgMzIgJwogICAgICAgICAgICAgIGYnc3RheSBiZWxvdyB0aGUgJDAuMDVcXCUkICRcXERlbHRhIGYvZiQgdGhyZXNob2xkIGFuZCBhcmUgbm90ICcKICAgICAgICAgICAgICBmJ3VzZWZ1bGx5IGV2YWx1YXRlZCBhcyAqYmFja2JvbmUqIHRlc3Rz"
    "LiAgRmlndXJlIEY3IHNob3dzIHRoZSAnCiAgICAgICAgICAgICAgZidtb2RlLTM1IEZSRiBmYW1pbHkgd2l0aCBwZWFrIHNoaWZ0IGFuZCBtaXN0dW5pbmctZHJpdmVuICcKICAgICAgICAgICAgICBmJ2xvY2FsaXphdGlvbiBmb3IgJHUvdCQgZnJvbSAkNVxcIVxc"
    "dGltZXNcXCExMF57ey01fX0kIHRvICcKICAgICAgICAgICAgICBmJyQyXFwhXFx0aW1lc1xcITEwXnt7LTN9fSQuXG4nKQoKICAgIG91dC53cml0ZV90ZXh0KCcnLmpvaW4ocyksIGVuY29kaW5nPSd1dGYtOCcpCgoKIyDilIDilIDilIDilIDilIDilIDilIDilIDi"
    "lIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDi"
    "lIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIAKIyAgIE1BSU4KIyDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDi"
    "lIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDi"
    "lIDilIAKZGVmIG1haW4oKToKICAgIGFwID0gYXJncGFyc2UuQXJndW1lbnRQYXJzZXIoZGVzY3JpcHRpb249X19kb2NfXywKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGZvcm1hdHRlcl9jbGFzcz1hcmdwYXJzZS5SYXdEZXNjcmlwdGlvbkhlbHBG"
    "b3JtYXR0ZXIpCiAgICBhcC5hZGRfYXJndW1lbnQoJy0tcmVzdWx0cycsICAgIGRlZmF1bHQ9c3RyKERFRkFVTFRfUkVTVUxUUykpCiAgICBhcC5hZGRfYXJndW1lbnQoJy0tYWJsYXRpb24nLCAgIGRlZmF1bHQ9c3RyKERFRkFVTFRfQUJMQVRJT04pKQogICAgYXAu"
    "YWRkX2FyZ3VtZW50KCctLXZhbGlkYXRpb24nLCBkZWZhdWx0PXN0cihERUZBVUxUX1ZBTElEQVRJT04pKQogICAgYXAuYWRkX2FyZ3VtZW50KCctLW91dCcsICAgICAgICBkZWZhdWx0PXN0cihERUZBVUxUX09VVERJUikpCiAgICBhcmdzID0gYXAucGFyc2VfYXJn"
    "cygpCgogICAgb3V0X2RpciA9IFBhdGgoYXJncy5vdXQpCiAgICBvdXRfZGlyLm1rZGlyKHBhcmVudHM9VHJ1ZSwgZXhpc3Rfb2s9VHJ1ZSkKICAgIGZpZ19kaXIgPSBvdXRfZGlyIC8gJ2ZpZ3VyZXMnCiAgICBmaWdfZGlyLm1rZGlyKGV4aXN0X29rPVRydWUpCiAg"
    "ICB0YWJfZGlyID0gb3V0X2RpciAvICd0YWJsZXMnCiAgICB0YWJfZGlyLm1rZGlyKGV4aXN0X29rPVRydWUpCgogICAgcHJpbnQoIj0iICogNzIpCiAgICBwcmludCgiICBTVEVQIDYg4oCUIE1lY2hhbmljYWwgJiBOb25saW5lYXJpdHkgQW5hbHlzaXMiKQogICAg"
    "cHJpbnQoIj0iICogNzIpCiAgICBwcmludChmIiAgcmVzdWx0czogICAge2FyZ3MucmVzdWx0c30iKQogICAgcHJpbnQoZiIgIGFibGF0aW9uOiAgIHthcmdzLmFibGF0aW9ufSIpCiAgICBwcmludChmIiAgdmFsaWRhdGlvbjoge2FyZ3MudmFsaWRhdGlvbn0iKQog"
    "ICAgcHJpbnQoZiIgIG91dHB1dDogICAgIHtvdXRfZGlyfSIpCgogICAgIyDilIDilIAgTG9hZCDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDi"
    "lIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIAKICAgIHJlc3VsdHMgPSBsb2FkX3Jlc3VsdHMoUGF0aChhcmdzLnJlc3VsdHMpKQogICAg"
    "YWJsYXRpb24gPSBsb2FkX2FibGF0aW9uKFBhdGgoYXJncy5hYmxhdGlvbikpCiAgICB2YWxpZGF0aW9uID0gbG9hZF92YWxpZGF0aW9uKFBhdGgoYXJncy52YWxpZGF0aW9uKSkKCiAgICBwcmludCgiXG4gIGxvYWRlZCByZXBvcnRzIGZvciBtb2RlbHM6ICIgKwog"
    "ICAgICAgICAgICIsICIuam9pbihyWydtb2RlbF9uYW1lJ10gZm9yIHIgaW4gcmVzdWx0c1sncmVwb3J0cyddKSkKCiAgICAjIFJlc29sdmUgYW5hbHlzaXMgcm9sZXMg4oaSIGFjdHVhbCBtb2RlbCBuYW1lcyAocm9idXN0IHRvIGxldHRlciBkcmlmdCkuCiAgICBy"
    "b2xlcyA9IHJlc29sdmVfbW9kZWxfcm9sZXMocmVzdWx0cykKICAgIHByaW50KCIgIHJlc29sdmVkIHJvbGVzOiAiCiAgICAgICAgICAgZiJjaGFtcGlvbj17cm9sZXNbJ2NoYW1waW9uJ119IChsZXR0ZXIge3JvbGVzWydjaGFtcGlvbl9sZXR0ZXInXX0pLCAiCiAg"
    "ICAgICAgICAgZiJwbGFpbj17cm9sZXNbJ3BsYWluJ119LCBwaW5uPXtyb2xlc1sncGlubiddfSwgIgogICAgICAgICAgIGYicmVzaWR1YWw9e3JvbGVzWydyZXNpZHVhbCddfSwgbm9jdXJyaWM9e3JvbGVzWydub2N1cnJpYyddfSIpCgogICAgIyDilIDilIAgTkwt"
    "ZG9zZSBjYWxpYnJhdGlvbiDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDi"
    "lIDilIDilIDilIAKICAgIGFscGhhID0gZml0X21vZGUzNV9hbHBoYSgpCiAgICBwcmludChmIlxuICDOsSAozpRmL2YlIHBlciAodS90KcKyKSBmb3IgbW9kZSAzNToge2FscGhhOi40ZX0iKQogICAgcHJpbnQoZiIgIM6UZi9mIGF0IHUvdCA9IDJlLTMgKGRlZXBl"
    "c3QgaW4gU3RlcC01KTogIgogICAgICAgICAgIGYie2FscGhhKigyZS0zKSoqMjouM2Z9ICUiKQogICAgcHJpbnQoZiIgIM6UZi9mIGF0IHUvdCA9IDEuNjhlLTMgKGNvcnJlY3RlZCBjbG9zZWQtZm9ybSBhbmNob3IpOiAiCiAgICAgICAgICAgZiJ7YWxwaGEqKDEu"
    "NjhlLTMpKioyOi40Zn0gJSAgKGNvcnJlY3RlZCBMYW1iZGFfMzUgY2xvc2VkLWZvcm06IDAuMzMzICU7ICIKICAgICAgICAgICBmIm9yaWdpbmFsIG92ZXItc2NhbGVkIHRlbnNvciBnYXZlIDMuMjUzNyAlKSIpCgogICAgIyDilIDilIAgQnVpbGQgYWxsIERhdGFG"
    "cmFtZXMg4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA"
    "CiAgICBwcmludCgiXG4gIGJ1aWxkaW5nIHBlci1sZXZlbCAvIHBlci1tb2RlIC8gYmxpbmQgLyByZXRlbnRpb24gdGFibGVzIOKApiIpCiAgICBwZXJfbGV2ZWxfczIgPSBjb2xsZWN0X3Blcl9sZXZlbChyZXN1bHRzLCAyKQogICAgcGVyX2xldmVsX3MzID0gY29s"
    "bGVjdF9wZXJfbGV2ZWwocmVzdWx0cywgMykKICAgIHBlcl9sZXZlbF9zNCA9IGNvbGxlY3RfcGVyX2xldmVsKHJlc3VsdHMsIDQpCiAgICBwZXJfbW9kZV9zNCAgPSBjb2xsZWN0X3Blcl9tb2RlKHJlc3VsdHMsIDQpCiAgICBibGluZF9kZiAgICAgPSBjb2xsZWN0"
    "X2JsaW5kKHJlc3VsdHMpCiAgICByZXRlbnRpb24gICAgPSBjb2xsZWN0X3JldGVudGlvbihyZXN1bHRzKQogICAgY291cGxpbmcgICAgID0gY291cGxpbmdfcGVuYWx0eShwZXJfbGV2ZWxfczIsIHBlcl9sZXZlbF9zNCkKICAgIGRfZ2F0ZSAgICAgICA9IGNvbGxl"
    "Y3RfZF9nYXRlKHJlc3VsdHMpCgogICAgIyDilIDilIAgVGFibGVzIChDU1YpIOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKU"
    "gOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgAogICAgcHJpbnQoIiAgd3JpdGluZyBDU1YgdGFibGVzIOKApiIpCiAgICAjIEExOiByZWdpbWUgY2xhc3NpZmljYXRpb24gKyBOTCBkb3NlCiAgICBh"
    "MSA9IHBkLkRhdGFGcmFtZSh7CiAgICAgICAgJ2xldmVsJzogbnAuYXJhbmdlKDEwKSwKICAgICAgICAnbGFiZWwnOiBGT1JDRV9MQUJFTFMsCiAgICAgICAgJ3VvdCc6ICAgRk9SQ0VfTEVWRUxTLAogICAgICAgICd1b3RfcGN0JzogRk9SQ0VfTEVWRUxTICogMTAw"
    "LAogICAgICAgICdkZl90cnV0aF9wY3RfbW9kZTM1JzogZGZfdHJ1dGhfZm9yX21vZGUzNShGT1JDRV9MRVZFTFMsIGFscGhhKSwKICAgICAgICAnZXBzX05MX3BjdCc6ICAgICAgICAgIG5sX2Rvc2UoRk9SQ0VfTEVWRUxTLCBhbHBoYSkgKiAxMDAsCiAgICAgICAg"
    "J3JlZ2ltZSc6IFtjbGFzc2lmeV9yZWdpbWUodSwgYWxwaGEpIGZvciB1IGluIEZPUkNFX0xFVkVMU10sCiAgICB9KQogICAgYTEudG9fY3N2KHRhYl9kaXIgLyAnQTFfZm9yY2VfbGV2ZWxzX3dpdGhfTkxfZG9zZS5jc3YnLCBpbmRleD1GYWxzZSkKCiAgICAjIEEy"
    "OiBwZXItKG1vZGVsLCByZWdpbWUpIGhlYWRsaW5lCiAgICBhMl9yb3dzID0gW10KICAgIGZvciByX25hbWUgaW4gWydsaW5lYXInLCAnd2Vha05MJywgJ3N0cm9uZ05MJ106CiAgICAgICAgbHZscyA9IFtpIGZvciBpIGluIHJhbmdlKDEwKSBpZiBjbGFzc2lmeV9y"
    "ZWdpbWUoRk9SQ0VfTEVWRUxTW2ldLCBhbHBoYSkgPT0gcl9uYW1lXQogICAgICAgIGlmIG5vdCBsdmxzOiBjb250aW51ZQogICAgICAgIGZvciBtb2RlbCBpbiBzb3J0ZWQocGVyX2xldmVsX3M0Wydtb2RlbCddLnVuaXF1ZSgpKToKICAgICAgICAgICAgc3ViID0g"
    "cGVyX2xldmVsX3M0WyhwZXJfbGV2ZWxfczRbJ21vZGVsJ10gPT0gbW9kZWwpCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgJiAocGVyX2xldmVsX3M0WydsZXZlbCddLmlzaW4obHZscykpXQogICAgICAgICAgICBpZiBzdWJbJ24nXS5zdW0oKSA9PSAw"
    "OiBjb250aW51ZQogICAgICAgICAgICB3bSA9IGxhbWJkYSBjOiBmbG9hdCgoc3ViW2NdICogc3ViWyduJ10pLnN1bSgpIC8gc3ViWyduJ10uc3VtKCkpCiAgICAgICAgICAgIGEyX3Jvd3MuYXBwZW5kKGRpY3QoCiAgICAgICAgICAgICAgICByZWdpbWU9cl9uYW1l"
    "LCBtb2RlbD1tb2RlbCwKICAgICAgICAgICAgICAgIFIyPXdtKCdSMicpLCBNQVBFPXdtKCdNQVBFJyksIE5STVNFPXdtKCdOUk1TRScpLAogICAgICAgICAgICAgICAgbj1pbnQoc3ViWyduJ10uc3VtKCkpLAogICAgICAgICAgICApKQogICAgYTIgPSBwZC5EYXRh"
    "RnJhbWUoYTJfcm93cykKICAgIGEyLnRvX2Nzdih0YWJfZGlyIC8gJ0EyX3Blcl9yZWdpbWVfaGVhZGxpbmUuY3N2JywgaW5kZXg9RmFsc2UpCgogICAgIyBBMzogY291cGxpbmcKICAgIGNvdXBsaW5nLnRvX2Nzdih0YWJfZGlyIC8gJ0EzX21pc3R1bmluZ19OTF9j"
    "b3VwbGluZ19wZW5hbHR5LmNzdicsIGluZGV4PUZhbHNlKQoKICAgICMgQTQ6IGJsaW5kIGV4dHJhcG9sYXRpb24gY29zdAogICAgYTRfcm93cyA9IFtdCiAgICBibGluZF9zNCA9IGJsaW5kX2RmW2JsaW5kX2RmWydibGluZCddLnN0ci5zdGFydHN3aXRoKCdzdGFn"
    "ZTQnKV0uY29weSgpCiAgICBmb3IgbW9kZWwgaW4gc29ydGVkKHBlcl9sZXZlbF9zNFsnbW9kZWwnXS51bmlxdWUoKSk6CiAgICAgICAgc3ViID0gcGVyX2xldmVsX3M0W3Blcl9sZXZlbF9zNFsnbW9kZWwnXSA9PSBtb2RlbF0KICAgICAgICBzdWJfdHJhaW4gPSBz"
    "dWJbc3ViWydsZXZlbCddLmlzaW4oWzAsIDEsIDIsIDZdKV0KICAgICAgICB0cmFpbl9tYXBlID0gKHN1Yl90cmFpblsnTUFQRSddICogc3ViX3RyYWluWyduJ10pLnN1bSgpIC8gc3ViX3RyYWluWyduJ10uc3VtKCkKICAgICAgICBiczEgPSBmbG9hdChibGluZF9z"
    "NFsoYmxpbmRfczRbJ21vZGVsJ10gPT0gbW9kZWwpCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICYgKGJsaW5kX3M0WydibGluZCddID09ICdzdGFnZTRfQlMxJyldWydNQVBFJ10uaWxvY1swXSkKICAgICAgICBiczIgPSBmbG9hdChibGluZF9zNFsoYmxp"
    "bmRfczRbJ21vZGVsJ10gPT0gbW9kZWwpCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICYgKGJsaW5kX3M0WydibGluZCddID09ICdzdGFnZTRfQlMyJyldWydNQVBFJ10uaWxvY1swXSkKICAgICAgICBhNF9yb3dzLmFwcGVuZChkaWN0KG1vZGVsPW1vZGVs"
    "LAogICAgICAgICAgICAgICAgICAgICAgICAgICAgaW5fdHJhaW5fTUFQRT10cmFpbl9tYXBlLAogICAgICAgICAgICAgICAgICAgICAgICAgICAgQlMxX01BUEU9YnMxLCBCUzJfTUFQRT1iczIsCiAgICAgICAgICAgICAgICAgICAgICAgICAgICBCUzFfcmF0aW89"
    "YnMxL3RyYWluX21hcGUsCiAgICAgICAgICAgICAgICAgICAgICAgICAgICBCUzJfcmF0aW89YnMyL3RyYWluX21hcGUpKQogICAgcGQuRGF0YUZyYW1lKGE0X3Jvd3MpLnRvX2Nzdih0YWJfZGlyIC8gJ0E0X2JsaW5kX3Nwb3RfY29zdHMuY3N2JywgaW5kZXg9RmFs"
    "c2UpCgogICAgIyBBNTogcmV0ZW50aW9uCiAgICByZXRlbnRpb24udG9fY3N2KHRhYl9kaXIgLyAnQTVfcmV0ZW50aW9uX2Z1bGwuY3N2JywgaW5kZXg9RmFsc2UpCiAgICByZXRlbnRpb25bcmV0ZW50aW9uWydhZnRlcl9zdGFnZSddID09IDRdLnRvX2NzdigKICAg"
    "ICAgICB0YWJfZGlyIC8gJ0E1X3JldGVudGlvbl9hZnRlcl9TNC5jc3YnLCBpbmRleD1GYWxzZSkKCiAgICAjIEE2OiBELVJQSU5OIGdhdGUgbWF0cml4IGFuZCBnYW1tYQogICAgZ2MgPSBkX2dhdGVbJ2dhdGVfY3VydmVzJ10KICAgIEcgPSBucC56ZXJvcygoMywg"
    "MykpCiAgICBmb3IgaSBpbiByYW5nZSgzKToKICAgICAgICBmb3IgaiBpbiByYW5nZSgzKToKICAgICAgICAgICAgR1tpLCBqXSA9IGZsb2F0KG5wLmFzYXJyYXkoZ2Nbc3RyKGkpXVtzdHIoaildKS5tYXgoKSkKICAgIGE2ID0gcGQuRGF0YUZyYW1lKEcsCiAgICAg"
    "ICAgICAgICAgICAgICAgICBpbmRleD1bZidzcmNfbW9kZXtwfScgZm9yIHAgaW4gU0VMRUNURURfTU9ERVNfUEhZU10sCiAgICAgICAgICAgICAgICAgICAgICBjb2x1bW5zPVtmJ3RndF9tb2Rle3B9JyBmb3IgcCBpbiBTRUxFQ1RFRF9NT0RFU19QSFlTXSkKICAg"
    "IGE2LnRvX2Nzdih0YWJfZGlyIC8gJ0E2X2RfZ2F0ZV9tYXRyaXguY3N2JykKICAgIHBkLkRhdGFGcmFtZSh7J21vZGVfcGh5cyc6IFNFTEVDVEVEX01PREVTX1BIWVMsCiAgICAgICAgICAgICAgICAgICAnZW8nOiBTRUxFQ1RFRF9FT1MsCiAgICAgICAgICAgICAg"
    "ICAgICAnZ2FtbWEnOiBkX2dhdGVbJ2dhbW1hJ10udG9saXN0KCl9CiAgICAgICAgICAgICAgICAgICkudG9fY3N2KHRhYl9kaXIgLyAnQTZfZF9nYW1tYS5jc3YnLCBpbmRleD1GYWxzZSkKCiAgICAjIOKUgOKUgCBGaWd1cmVzIOKUgOKUgOKUgOKUgOKUgOKUgOKU"
    "gOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKU"
    "gOKUgOKUgOKUgOKUgAogICAgcHJpbnQoIiAgcmVuZGVyaW5nIGZpZ3VyZXMg4oCmIikKICAgIGZpZ19GMV9SMl9wZXJfbGV2ZWwocGVyX2xldmVsX3M0LCBhbHBoYSwgZmlnX2RpciAvICdGMV9SMl9wZXJfbGV2ZWwucG5nJykKICAgIHByaW50KCIgICAgRjEgIFLC"
    "sih1L3QpICAgICAgICAgICAgICAgICAgICAgICAgT0siKQogICAgZmlnX0YyX01BUEVfbG9nKHBlcl9sZXZlbF9zNCwgYWxwaGEsIGZpZ19kaXIgLyAnRjJfTUFQRV9sb2cucG5nJykKICAgIHByaW50KCIgICAgRjIgIE1BUEUodS90KSBsb2ctbG9nICAgICAgICAg"
    "ICAgICAgT0siKQogICAgZmlnX0YzX2NvdXBsaW5nKGNvdXBsaW5nLCBhbHBoYSwgZmlnX2RpciAvICdGM19jb3VwbGluZ19wZW5hbHR5LnBuZycpCiAgICBwcmludCgiICAgIEYzICBNaXN0dW5pbmcgw5cgTkwgY291cGxpbmcgICAgICAgICBPSyIpCiAgICBmaWdf"
    "RjRfYmxpbmQoYmxpbmRfZGYsIHBlcl9sZXZlbF9zNCwgZmlnX2RpciAvICdGNF9ibGluZF9zcG90cy5wbmcnKQogICAgcHJpbnQoIiAgICBGNCAgQmxpbmQtc3BvdCBiYXJzICAgICAgICAgICAgICAgICBPSyIpCiAgICBmaWdfRjVfcmV0ZW50aW9uKHJldGVudGlv"
    "biwgZmlnX2RpciAvICdGNV9yZXRlbnRpb25faGVhdG1hcC5wbmcnKQogICAgcHJpbnQoIiAgICBGNSAgUmV0ZW50aW9uIGhlYXRtYXAgICAgICAgICAgICAgICBPSyIpCiAgICBmaWdfRjZfZF9nYXRlcyhkX2dhdGUsIGZpZ19kaXIgLyAnRjZfZF9ycGlubl9nYXRl"
    "cy5wbmcnKQogICAgcHJpbnQoIiAgICBGNiAgRC1SUElOTiBnYXRlcyAgICAgICAgICAgICAgICAgICBPSyIpCiAgICBmaWdfRjdfbW9kZTM1X0ZSRihhbHBoYSwgZmlnX2RpciAvICdGN19tb2RlMzVfRlJGLnBuZycpCiAgICBwcmludCgiICAgIEY3ICBNb2RlLTM1"
    "IEZSRiBmYW1pbHkgICAgICAgICAgICAgIE9LIikKICAgIGZpZ19GOF9jb21wb3NpdGUocGVyX2xldmVsX3M0LCBjb3VwbGluZywgYmxpbmRfZGYsIHJldGVudGlvbiwgYWxwaGEsCiAgICAgICAgICAgICAgICAgICAgIGZpZ19kaXIgLyAnRjhfY29tcG9zaXRlLnBu"
    "ZycpCiAgICBwcmludCgiICAgIEY4ICBDb21wb3NpdGUgcGFwZXIgZmlndXJlICAgICAgICAgIE9LIikKCiAgICAjIOKUgOKUgCBNYXJrZG93biBzdW1tYXJ5IOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKU"
    "gOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgAogICAgcHJpbnQoIlxuICB3cml0aW5nIG1lY2hhbmljYWxfYW5hbHlzaXNfc3VtbWFyeS5t"
    "ZCDigKYiKQogICAgd3JpdGVfbWFya2Rvd25fc3VtbWFyeShwZXJfbGV2ZWxfczQsIHBlcl9sZXZlbF9zMiwgY291cGxpbmcsIGJsaW5kX2RmLAogICAgICAgICAgICAgICAgICAgICAgICAgICAgcmV0ZW50aW9uLCBkX2dhdGUsIGFscGhhLCByb2xlcywKICAgICAg"
    "ICAgICAgICAgICAgICAgICAgICAgIG91dF9kaXIgLyAnbWVjaGFuaWNhbF9hbmFseXNpc19zdW1tYXJ5Lm1kJykKCiAgICAjIOKUgOKUgCBGaW5hbCBtYW5pZmVzdCDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDi"
    "lIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIAKICAgIHByaW50KCJcbiIgKyAiPSIgKiA3MikKICAgIHByaW50KCIgIFNU"
    "RVAgNiBDT01QTEVURSDigJQgb3V0cHV0cyBpbjoiLCBvdXRfZGlyKQogICAgcHJpbnQoIj0iICogNzIpCiAgICBwcmludChmIiAgVGFibGVzICh0YWJsZXMvKToiKQogICAgZm9yIHAgaW4gc29ydGVkKHRhYl9kaXIuZ2xvYignKi5jc3YnKSk6CiAgICAgICAgcHJp"
    "bnQoZiIgICAge3AubmFtZX0iKQogICAgcHJpbnQoZiIgIEZpZ3VyZXMgKGZpZ3VyZXMvKToiKQogICAgZm9yIHAgaW4gc29ydGVkKGZpZ19kaXIuZ2xvYignKi5wbmcnKSk6CiAgICAgICAgcHJpbnQoZiIgICAge3AubmFtZX0iKQogICAgcHJpbnQoZiIgIFN1bW1h"
    "cnk6ICBtZWNoYW5pY2FsX2FuYWx5c2lzX3N1bW1hcnkubWQiKQoKCmlmIF9fbmFtZV9fID09ICdfX21haW5fXyc6CiAgICBtYWluKCk="
)


def run_mechanical_analysis(out) -> None:
    """Run the embedded mechanical/nonlinearity analysis on the freshly
    written Step-5 outputs, writing tables + figures to <out>/analysis/.
    Best-effort: any failure is reported but never loses training output.
    """
    from pathlib import Path as _Path
    out = _Path(out)
    analysis_dir = out / 'analysis'
    analysis_dir.mkdir(parents=True, exist_ok=True)

    # step4 validation report (for truth thresholds) lives in the sibling
    # step4 folder produced by the merged Step 4 pipeline.
    val_path = out.parent / 'step4' / 'step4_validation_report.json'
    if not val_path.exists():
        # fall back to a copy next to the results, if any
        alt = out / 'step4_validation_report.json'
        val_path = alt if alt.exists() else val_path

    os.environ.setdefault('MPLBACKEND', 'Agg')
    import types as _types
    src = _b64.b64decode(_MECHANICAL_B64).decode('utf-8')
    # exec into a REAL module object registered in sys.modules, so that
    # @dataclass (which resolves cls.__module__ via sys.modules) works.
    _modname = 'step5_mechanical_embedded'
    ns_mod = _types.ModuleType(_modname)
    ns_mod.__file__ = str(out / '_embedded_mechanical.py')
    sys.modules[_modname] = ns_mod
    ns = ns_mod.__dict__
    hdr("MECHANICAL ANALYSIS (embedded post-step)")
    print(f"  results:    {out / 'step5_results.json'}")
    print(f"  ablation:   {out / 'ablation_table.csv'}")
    print(f"  validation: {val_path}")
    print(f"  out:        {analysis_dir}")
    exec(compile(src, 'Step5Mechanical(embedded)', 'exec'), ns)
    saved_argv = sys.argv
    sys.argv = ['step5_mechanical',
                '--results',    str(out / 'step5_results.json'),
                '--ablation',   str(out / 'ablation_table.csv'),
                '--validation', str(val_path),
                '--out',        str(analysis_dir)]
    try:
        ns['main']()
    except SystemExit as _se:
        if _se.code not in (0, None):
            raise
    finally:
        sys.argv = saved_argv
    print(f"  mechanical analysis written to {analysis_dir}")


def write_harmonic_note(out) -> None:
    """Reviewer alignment: state, on the Step-5 side, exactly what the
    network predicts and what the physics residual enforces, so the
    harmonic contract is self-documented end-to-end."""
    from pathlib import Path as _Path
    out = _Path(out)
    p = out / 'analysis' / 'step5_harmonic_note.md'
    p.parent.mkdir(parents=True, exist_ok=True)
    wh3 = CFG.get('w_h3', None)
    txt = (
        '# Step 5 — harmonic content of the R-PINN (reviewer note)\n\n'
        'This complements `step4_harmonic_content.md`; the two are '
        'consistent by construction.\n\n'
        '- **Prediction.** Every model has TWO output heads: the '
        'fundamental complex amplitude `Q_nl` (h=1) from `out[:, :2n]` '
        'and the third-harmonic amplitude `Q_h3` (h=3) from '
        '`out[:, 2n:]`. The R-PINN therefore predicts both the '
        'fundamental and the third harmonic.\n'
        '- **Physics residual (fundamental only).** The PINN residual is '
        'R(θ) = Z(ω)·Q_pred − F − F_NL,K3^(h1)(Q_pred), i.e. enforced on '
        'the fundamental; F_NL,K3^(h1) is the first-harmonic AFT '
        'projection of the cubic force (¾ K3 : Q_pred³).\n'
        '- **Third harmonic (weak supervision).** `Q_h3` is constrained '
        'by a separate weak label loss with weight w_h3 = ' + str(wh3) + ', '
        'not through the h=1 residual.\n'
        '- **Solver / labels.** Data come from the AFT-HBM solver with '
        'harmonic set H = {1, 3} (odd only, cubic K3); labels stored are '
        'Q_lin, Q_nl (h1), Q_h3 (h3), residual_force (h1).\n'
        '- **Convergence.** Verified in Step 4 (Check B) by re-solving '
        'H = {1,3,5} vs stored H = {1,3}; max ||ΔQ1||/||Q1|| = 1.63e-08 '
        '(< 2%).\n'
    )
    with open(p, 'w', encoding='utf-8') as f:
        f.write(txt)
    print(f"  harmonic note written to {p}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--h5',     default=DEFAULT_H5_PATH)
    ap.add_argument('--cal',    default=DEFAULT_CAL_PATH)
    ap.add_argument('--out',    default=DEFAULT_OUT_DIR)
    ap.add_argument('--models', default='C,A,B,D,E',
                     help="Comma-separated subset of {A,B,C,D,E} (C, the "
                          "proposed R-PINN, first by default). D=Residual-MLP "
                          "(no physics), E=R-PINN without curriculum. The full "
                          "set gives the factorial ablation for reviewer "
                          "comment #4.")
    ap.add_argument('--quick',  action='store_true',
                     help="2-min smoke test: 2 epochs per stage, no early stop")
    ap.add_argument('--budget-hours', type=float, default=8.0)
    ap.add_argument('--seed',   type=int, default=None)
    ap.add_argument('--skip-test', action='store_true')
    ap.add_argument('--skip-report', action='store_true',
                    help="skip the auto mechanical-analysis + figures "
                         "post-step (former Step5Mechanical.py)")
    ap.add_argument('--totality_root', default=None,
                    help="Path to the project's 'totality' folder (created by "
                         "Step 3).  Step 5 mirrors its reports/figures into "
                         "<totality>/Step 5/.  If omitted, it auto-searches "
                         "near --out and the script location.")
    args = ap.parse_args()

    if args.seed is not None: CFG['seed'] = args.seed
    set_seed(CFG['seed'])

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    log_fh = (out / 'step5_logs.txt').open('w', encoding='utf-8')
    sys.stdout = Tee(sys.__stdout__, log_fh)
    sys.stderr = Tee(sys.__stderr__, log_fh)

    hdr("STEP 5 v6.2 — R-PINN TRAINING + FACTORIAL ABLATION + RETENTION + MECHANICAL ANALYSIS (A/B/C/D/E)")
    print(f"  PyTorch:       {torch.__version__}")
    print(f"  CUDA available:{torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  CUDA device:   {torch.cuda.get_device_name(0)}")
    else:
        print(f"  ⚠ CUDA not available — running on CPU.")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"  Output dir:    {out}")
    print(f"  HDF5:          {args.h5}")
    print(f"  Calibration:   {args.cal}")
    print(f"  Models:        {args.models}")
    print(f"  Total budget:  {args.budget_hours:.2f}h")
    print(f"  Seed:          {CFG['seed']}")

    # Load data
    stages, meta = load_dataset(args.h5, args.cal, CFG)

    # reviewer #5 — persist the EXACT train/val/test split so Step 6 (and any
    # audit) can reproduce the held-out set byte-for-byte, with no leakage from
    # re-deriving it independently.
    try:
        split_manifest = dict(
            seed              = CFG['seed'],
            seed_split        = CFG['seed'] + 9999,
            split_train_frac  = CFG['split_train_frac'],
            split_val_frac    = CFG['split_val_frac'],
            split_test_frac   = CFG['split_test_frac'],
            note              = ("Per-stage HDF5 row indices for train/val/test/"
                                 "blind/failed, plus the distinct held-out test "
                                 "pattern_ids per stage.  Step 6 must intersect "
                                 "the converged Stage-4 rows with test_idx (or "
                                 "filter by test_pattern_ids) to obtain the same "
                                 "held-out test set used here."),
            stages            = meta.get('split_index_records', {}),
        )
        with (out / 'step5_split.json').open('w', encoding='utf-8') as f:
            json.dump(_scrub(split_manifest), f, indent=2)
        print(f"  saved step5_split.json (exact split for Step 6 / leakage audit)")
    except Exception as _e:
        print(f"  ⚠ could not write step5_split.json: {_e}")

    if args.quick:
        print("  --quick mode: epochs reduced to 2, time budget 60s")
        for k in CFG['epochs']: CFG['epochs'][k] = 2
        for k in CFG['time_budget']: CFG['time_budget'][k] = 60
        CFG['early_stop_patience'] = 0
        for s in (1,2,3,4): CFG[f'early_stop_patience_s{s}'] = 0

    # Per-model training
    requested = [m.strip() for m in args.models.split(',') if m.strip()]
    invalid = [m for m in requested if m not in MODEL_CLASSES]
    if invalid:
        raise ValueError(f"Unknown model letter(s): {invalid}")

    overall_t0 = time.time()
    overall_budget_s = args.budget_hours * 3600
    reports: List[Dict[str, Any]] = []
    for letter in requested:
        is_main = (letter == 'C')
        try:
            rep = train_one_model(letter, stages, meta, CFG, out, device,
                                    is_main, overall_t0, overall_budget_s)
            reports.append(rep)
        except Exception as e:
            traceback.print_exc()
            print(f"  ⚠ training Model {letter} failed: {e}")
        # Release memory between models
        _release_memory()

    # Aggregate
    hdr("ABLATION TABLE")
    write_ablation_table(reports, out)

    final = dict(reports=[_scrub(r) for r in reports],
                  cfg={k: v for k, v in CFG.items() if not callable(v)},
                  total_time_s=time.time() - overall_t0,
                  device=str(device))
    with (out / 'step5_results.json').open('w', encoding='utf-8') as f:
        json.dump(_scrub(final), f, indent=2)
    print(f"  saved step5_results.json")

    # ── auto mechanical analysis + figures (merged) ────────────
    if not args.skip_report:
        try:
            run_mechanical_analysis(out)
            write_harmonic_note(out)
        except Exception as _e:
            traceback.print_exc()
            print(f"  ⚠ mechanical analysis failed ({_e}); training "
                  f"outputs are intact and can be analysed later.")

    # ── Mirror presentation artifacts into totality/Step 5 (project convention)
    try:
        script_dir = Path(__file__).resolve().parent
    except NameError:
        script_dir = Path.cwd()
    totality = locate_totality_root(out, script_dir, args.totality_root)
    mirrored = mirror_to_totality(out, totality, 'Step 5')

    print(f"\nDone in {fmt_time(time.time() - overall_t0)}.")
    print(f"  All Step 5 training outputs: {out}")
    print(f"  Analysis + paper figures  : {out / 'analysis'}")
    if mirrored is not None:
        print(f"  Mirrored to totality      : {mirrored}")


if __name__ == '__main__':
    main()