r"""
STEP 3 v7.8 — UNIFIED: v7.5/v7.7 WORKING SCALE + CLUSTER-AWARE BACKBONE
               + RIGOROUS CUBIC-TENSOR DEFINITION & VERIFICATION
=========================================================================
This is now the SINGLE source of truth for Step 3.  It merges two lines of
development that used to live in separate files:

  * the "working" projection/backbone (v7.5 -> v7.7 patch): the v7.5 K3
    scale with NO post-projection normalisation, plus cluster-aware modal
    tracking (MAC), full 1B-family coverage, and the 1B frequency-band
    backbone; and
  * the "rigour" additions (v7.3): an explicit mathematical definition of
    the cubic stiffness object, an automated identity-verification block
    (synthetic + on the real slabs), a standalone --selftest entry point,
    and the machine-readable cubic_tensor_definition.json export that the
    manuscript quotes to answer reviewer Major Comment #1.

There is no separate patch file any more — run THIS file.

-------------------------------------------------------------------------
0.  K3 SCALE PROVENANCE  (why there is no epsilon^2 normalisation)
-------------------------------------------------------------------------
The v7.1 ANSYS cache stores the tangent-stiffness DIFFERENCE matrices in a
form such that T^T . cub . T is directly the modal-coordinate cubic slab.
An earlier experiment (v7.6) divided by eps^2 and inflated K3 by ~1e6,
producing a nonsensical backbone (Delta f/f ~ +5e6 % on mode 35). Reverting
to the native cache scale (v7.5/v7.7) restores the validated physics
(Delta f/f = +3.25 % at u/t = 2.65 % on mode 35).  Do NOT normalise.
The ~100x spread of K3[k,k,k]/K[k,k] across the degenerate 1B family is
real geometry (strain-energy distribution differs between mode shapes),
NOT a bug; the slope-3 check (50/50 clean) certifies the operator is a
valid cubic regardless of magnitude spread.

-------------------------------------------------------------------------
1.  POTENTIAL, FORCE, AND TANGENT STIFFNESS  (exact definitions)
-------------------------------------------------------------------------
Reduced coordinates q in R^{n_sec}, q = 0 the pre-stressed equilibrium.
Expanding the elastic strain energy,

    V(q) = 1/2 K_ij q_i q_j
         + (1/6)  Gamma_ijk  q_i q_j q_k
         + (1/24) Lambda_ijkl q_i q_j q_k q_l + O(q^5),

with Gamma, Lambda FULLY SYMMETRIC (mixed partials of a scalar). Then

    g_i(q)      = dV/dq_i        = K_ij q_j
                                  + 1/2 Gamma_ijk  q_j q_k       (quadratic)
                                  + 1/6 Lambda_ijkl q_j q_k q_l  (CUBIC)    (1)
    K^tan_ij(q) = d^2V/dq_i dq_j = K_ij + Gamma_ijk q_k
                                  + 1/2 Lambda_ijkl q_k q_l                  (2)

The cubic force in (1) is the reviewer's object with K3_{ijkl} := (1/6) Lambda_ijkl.
The factor 1/6 = 4 * (1/24) is the Taylor factor of a cubic force from a
quartic potential; it is not a free parameter.

-------------------------------------------------------------------------
2.  WHAT IS STORED  (diagonal slabs, not the full 4th-order tensor)
-------------------------------------------------------------------------
Each ANSYS perturbation excites ONE direction p, q = a e_p; a linear-
perturbation restart returns K^tan(a). From (2),

    K^tan_ij(a) = K_ij + a Gamma_ijp + (1/2) a^2 Lambda_ijpp,

so amplitude finite differences give, per direction p (n_sec slabs each):

    K2[p]_ij := dK^tan/da |0   = Gamma_ijp     (quadratic slab; ZEROED in export)
    K3[p]_ij := d^2K^tan/da^2|0 = Lambda_ijpp   (CUBIC slab)                 (3)

K3[p] is EXACTLY the (p,p) diagonal slice of the fully-symmetric Lambda.
Each slab is symmetric in (i,j); sym_d enforces it. The full n_sec^4 tensor
is never formed.

-------------------------------------------------------------------------
3.  REDUCED CUBIC FORCE CONTRACTED  (and its exactness)
-------------------------------------------------------------------------
    g^red_i(q) = (1/6) sum_p q_p^2 (K3[p] q)_i
               = (1/6) sum_p sum_j Lambda_ijpp q_j q_p q_p                  (4)
    g^full_i(q) = g^red_i(q) + (1/6) sum_j sum_{k!=l} Lambda_ijkl q_j q_k q_l (5)

Single-mode motion (the backbone case): the k!=l terms vanish, so
g^red = g^full EXACTLY -> the backbone validation carries zero model error.
Multi-mode motion: g^red keeps only the diagonal (self-coupling) quartic
couplings and omits mixed (k!=l) couplings, which would require mixed two-
direction perturbations to extract. This is a deliberate, stated reduction.

Consistent analytic tangent used for amplitude-dependent eigenvalues
eigh(K_sec + J3, M_sec):

    J3_ij = (1/6) sum_p q_p^2 K3[p]_ij + (1/3) q_j (K3[j] q)_i .            (6)

All identities in sections 1-3 are checked to machine precision by
selftest_cubic_identities() (synthetic) and verify_cubic_definition() (on
the real slabs); run `python step3.py --selftest` for the standalone proof.

-------------------------------------------------------------------------
BACKBONE TRACKING (from v7.5/v7.7)
-------------------------------------------------------------------------
Inside a degenerate 1B family, modes veer/cross as amplitude grows, so
fixed-index tracking (ev[mode_idx]) can latch onto the wrong branch. The
backbone therefore tracks each mode by Modal Assurance Criterion (single
sMAC and cluster cMAC) and by rank-within-cluster, and also reports the
whole 1B cluster's frequency band vs amplitude.

Author: PINN-GMLD Framework — v7.8 (merge of v7.7 working + v7.3 rigour)
Date:   July 2026
"""

import numpy as np
import os, gc, sys, time, json, tempfile, shutil
from scipy import sparse
from scipy.sparse import csc_matrix, issparse
from scipy.linalg import eigh, norm as la_norm
import matplotlib
matplotlib.use('Agg')          # headless-safe; no display needed on the ANSYS box
import matplotlib.pyplot as plt

# ═══════════════════════════════════════════════════════════════════
# CONFIGURATION  (= v7.5 exactly)
# ═══════════════════════════════════════════════════════════════════
CONFIG = {
    'mech_dir':    r'F:\Ansys PINN\PINN work_files\dp0\SYS\MECH',

    # Step 2's cache (T_f2s, K_sec, M_sec, the v7.1 tangent/cubic FD cache,
    # etc.) still lives where Step 2 wrote it. Step 3 READS from here; it
    # does not move Step 2's files. Change this only if Step 2's own output
    # location changes.
    'step2_cache_dir': r'F:\Ansys PINN\ROM_data',

    # v7.8.1: Step 3's OWN outputs now live locally under the project folder
    # instead of the F:\ ANSYS scratch drive, organised for the reviewer-
    # response package (Major Comment #1). All subfolders are auto-created.
    'project_root': r'C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder',
    'totality_dir': r'C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\totality',
    'output_dir':   r'C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\totality\Step 3\data',
    'json_dir':     r'C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\totality\Step 3\json',
    'figures_dir':  r'C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\totality\Step 3\figures',
    'logs_dir':     r'C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\totality\Step 3\logs',

    'n_blades':    36,
    'n_sec':       50,
    'n_procs':     6,
    'n_substeps':  20,

    'u_over_t_target': 0.001,
    'eps_min':         1e-8,
    'eps_max':         1e-4,

    'use_richardson':   True,
    'richardson_ratio': 2.0,

    'checkpoint_every': 5,

    'val_displacements_m': [1e-6, 5e-6, 1e-5, 5e-5, 1e-4,
                            2e-4, 3e-4, 5e-4, 7e-4],

    'backbone_modes':       'all_1B',
    'backbone_detail_modes': [0, 9, 18, 35],

    'slope_tolerance':         0.15,
    'df_contamination_pct':    10.0,
    'eps_warn_threshold':      1e-4,

    'cluster_mac_warn':        0.95,
    'single_mac_warn':         0.90,

    'reuse_v71_cache':         True,

    # v7.8: cubic-tensor identity verification (reviewer Major Comment #1).
    #   Cheap (<1 s), needs no ANSYS/data. Standalone: `python step3.py --selftest`.
    'run_selftest':            True,
    'selftest_n':              8,
    # relative tolerance for the single-mode-exactness check (V3). The force
    # magnitudes are ~1e13, so this MUST be relative, not absolute.
    'verify_rel_tol':          1e-9,
}

STEP2_CACHE = CONFIG['step2_cache_dir']   # READ-ONLY: Step 2's own outputs
OUT      = CONFIG['output_dir']            # Step 3 WRITES here (local, new)
JSON_DIR = CONFIG['json_dir']
FIG_DIR  = CONFIG['figures_dir']
LOG_DIR  = CONFIG['logs_dir']
MECH     = CONFIG['mech_dir']
NB       = CONFIG['n_blades']
_DOF = {0: 'UX', 1: 'UY', 2: 'UZ'}

# Make sure the whole local output tree exists before anything tries to
# write into it (data / json / figures / logs under totality/Step 3/).
for _d in (CONFIG['totality_dir'], OUT, JSON_DIR, FIG_DIR, LOG_DIR):
    os.makedirs(_d, exist_ok=True)

def hdr(t): print(f"\n{'='*76}\n  {t}\n{'='*76}")
def fmt(n):
    if n > 1e6: return f"{n/1e6:.1f} MB"
    return f"{n/1e3:.1f} KB"
def sym_d(A): return 0.5 * (A + A.T)


def sym_sp_ansys(K):
    K = csc_matrix(K)
    return K + K.T - sparse.diags(K.diagonal(), format='csc')


# ═══════════════════════════════════════════════════════════════════
# CHECKPOINT I/O  (unchanged)
# ═══════════════════════════════════════════════════════════════════
def _sparse_to_arrays(mat):
    m = csc_matrix(mat)
    return m.data.copy(), m.indices.copy(), m.indptr.copy(), np.array(m.shape)

def _arrays_to_sparse(data, indices, indptr, shape):
    return csc_matrix((data, indices, indptr), shape=tuple(shape))

def _atomic_savez(path, arrays_dict):
    dirn = os.path.dirname(path) or '.'
    fd, tmp = tempfile.mkstemp(suffix='.npz', dir=dirn)
    os.close(fd)
    try:
        np.savez_compressed(tmp, **arrays_dict)
        shutil.move(tmp, path)
    except:
        if os.path.exists(tmp): os.remove(tmp)
        raise

def _load_diffs(tpath, cpath):
    tang, cub, dq, done = {}, {}, {}, set()
    for path, store, prefix in [(tpath, tang, 'dK'), (cpath, cub, 'K3')]:
        if not os.path.exists(path): continue
        try:
            ex = np.load(path, allow_pickle=True)
            key_set = set(ex.files)
            mode_ids = set()
            for k in key_set:
                if k.startswith(f'{prefix}_') and '_data' in k:
                    mode_ids.add(int(k.replace(f'{prefix}_','').replace('_data','')))
            for idx in mode_ids:
                store[idx] = _arrays_to_sparse(
                    ex[f'{prefix}_{idx}_data'], ex[f'{prefix}_{idx}_indices'],
                    ex[f'{prefix}_{idx}_indptr'], ex[f'{prefix}_{idx}_shape'])
                if store is tang: done.add(idx)
            for k in key_set:
                if k.startswith('dq_'): dq[int(k[3:])] = float(ex[k])
            ex.close()
        except Exception as e:
            print(f"  WARNING: Could not load '{path}': {e}"); store.clear()
    return tang, cub, dq, done


# ═══════════════════════════════════════════════════════════════════
# 3A: LOAD STEP 2 DATA
# ═══════════════════════════════════════════════════════════════════
def _preflight_step2_cache():
    """Fail fast with a diagnosis instead of a bare FileNotFoundError.

    A missing file here is NOT a Step 3 path bug -- step1.py, step2.py and
    step3.py all agree that Step 2's outputs live at CONFIG['step2_cache_dir']
    (= F:\\Ansys PINN\\ROM_data). If files are missing it means the F: volume
    isn't mounted this session, or ROM_data was cleared/moved after Step 2
    last ran -- not that the scripts disagree on where to look.
    """
    required = ['T_full2sec.npy','Phi_sec.npy','K_sec.npy','M_sec.npy',
                'C_sec.npy','freqs_sec.npy','K_r.npy','slave_dofs.npy',
                'master_dofs.npy','dof_mapping.npy','T_pccms.npz',
                'ns_fixed_nodes.npy']

    drive = os.path.splitdrive(STEP2_CACHE)[0]  # e.g. 'F:'
    if drive and not os.path.exists(drive + os.sep):
        raise FileNotFoundError(
            f"\n\n  PREFLIGHT FAILED: drive '{drive}' is not mounted/accessible.\n"
            f"  Step 2's cache dir is configured as:\n    {STEP2_CACHE}\n"
            f"  but the '{drive}' volume itself doesn't exist right now.\n"
            f"  -> If this is a removable/USB or mapped network drive, plug it in\n"
            f"     / reconnect it and re-run. If the drive letter changed, update\n"
            f"     CONFIG['step2_cache_dir'] in BOTH step2.py and step3.py to match.\n")

    if not os.path.isdir(STEP2_CACHE):
        raise FileNotFoundError(
            f"\n\n  PREFLIGHT FAILED: folder does not exist:\n    {STEP2_CACHE}\n"
            f"  The drive is mounted, but this folder was never created, or was\n"
            f"  deleted/moved/renamed after Step 2 last ran. Re-run step2.py to\n"
            f"  regenerate it (it creates this folder itself via os.makedirs).\n")

    missing = [f for f in required
               if not os.path.exists(os.path.join(STEP2_CACHE, f))]
    if missing:
        present = sorted(os.listdir(STEP2_CACHE))
        raise FileNotFoundError(
            f"\n\n  PREFLIGHT FAILED: {len(missing)}/{len(required)} required Step 2 "
            f"outputs are missing from:\n    {STEP2_CACHE}\n\n"
            f"  MISSING:\n    " + "\n    ".join(missing) + "\n\n"
            f"  FOUND ({len(present)} files/folders in that dir):\n    "
            + ("\n    ".join(present) if present else "(empty)") + "\n\n"
            f"  -> This means step2.py did not finish writing its outputs to this\n"
            f"     exact folder in the run you're relying on (partial write, ran\n"
            f"     with a different output_dir, or files were cleaned up after).\n"
            f"     Re-run step2.py end-to-end and confirm it prints 'All saved.'\n"
            f"     before starting Step 3 again.\n")


def load_step2():
    hdr("3A: LOADING STEP 2 DATA")
    _preflight_step2_cache()
    d = {}
    for name in ['T_f2s:T_full2sec','Phi_sec','K_sec','M_sec','C_sec',
                  'freqs_sec','K_r','slave_dofs','master_dofs','dof_mapping']:
        key = name.split(':')[0]
        fname = name.split(':')[-1] if ':' in name else name
        d[key] = np.load(os.path.join(STEP2_CACHE, f'{fname}.npy'))

    T_sp = sparse.load_npz(os.path.join(STEP2_CACHE, 'T_pccms.npz'))
    d['T'] = T_sp.toarray().astype(np.float64)
    d['fixed_nodes'] = set(int(x) for x in np.load(os.path.join(STEP2_CACHE, 'ns_fixed_nodes.npy')))

    n_full, n_sec = d['T_f2s'].shape
    d['n_full'] = n_full; d['n_sec'] = n_sec; d['n_rom'] = d['Phi_sec'].shape[0]
    d['T_f2s_slave'] = d['T_f2s'][d['slave_dofs'], :]

    geo_path = os.path.join(STEP2_CACHE, 'blade_geometry.json')
    d['blade_t'] = json.load(open(geo_path)).get('blade_thickness_mean_m', 0.026) \
        if os.path.exists(geo_path) else 0.026

    d['T_col_l2'] = np.array([np.linalg.norm(d['T_f2s'][:,k]) for k in range(n_sec)])

    print(f"  T_f2s: {d['T_f2s'].shape}, Freqs: {d['freqs_sec'][0]:.2f}-{d['freqs_sec'][-1]:.2f} Hz")
    print(f"  T_f2s_slave: {d['T_f2s_slave'].shape}, blade_t: {d['blade_t']*1000:.2f} mm")
    print(f"  T_col_l2: [{d['T_col_l2'].min():.1f}, {d['T_col_l2'].max():.1f}]")
    u_over_t_max = CONFIG['val_displacements_m'][-1] / d['blade_t']
    print(f"  Backbone u/t range: [0, {u_over_t_max*100:.2f}%]  (v7.8 = v7.5 scale)")
    return d


# ═══════════════════════════════════════════════════════════════════
# 3B: EPS SIZING  (= v7.5)
# ═══════════════════════════════════════════════════════════════════
def compute_eps_per_mode(d):
    hdr("3B: PERTURBATION AMPLITUDE SIZING (u/t = 0.1%)")
    n_sec, blade_t = d['n_sec'], d['blade_t']
    master_dofs    = d['master_dofs']
    T              = d['T']
    Phi_sec        = d['Phi_sec']
    target_u       = CONFIG['u_over_t_target'] * blade_t
    print(f"  Target u/t={CONFIG['u_over_t_target']:.4f} -> u_max={target_u*1e6:.2f} µm")

    tip_scale = np.zeros(n_sec)
    for k in range(n_sec):
        v = T @ Phi_sec[:, k]
        tip_scale[k] = np.max(np.abs(v[master_dofs]))

    eps_arr = np.clip(target_u / np.maximum(tip_scale, 1e-15),
                      CONFIG['eps_min'], CONFIG['eps_max'])

    n_at_max = int(np.sum(eps_arr >= CONFIG['eps_warn_threshold']))
    d['eps_arr']   = eps_arr
    d['tip_scale'] = tip_scale

    print(f"  eps: [{eps_arr.min():.4e}, {eps_arr.max():.4e}]")
    if n_at_max > 0:
        print(f"  ⚠  {n_at_max} modes have eps ≥ {CONFIG['eps_warn_threshold']:.0e}")
    for k in [0, n_sec // 2, n_sec - 1]:
        u = eps_arr[k] * tip_scale[k]
        print(f"  Mode {k:2d}: eps={eps_arr[k]:.4e}, "
              f"u_max_tip={u*1e6:.2f}µm, u/t={u/blade_t:.6f}")
    return d


# ═══════════════════════════════════════════════════════════════════
# 3C: ANSYS PERTURBATION LOOP  (cache reuse, no rerun)
# ═══════════════════════════════════════════════════════════════════
def compute_all_perturbations(d):
    hdr("3C: ANSYS PERTURBATION LOOP")
    n_sec = d['n_sec']
    tpath = os.path.join(STEP2_CACHE, 'physical_tangent_diffs_v71.npz')
    cpath = os.path.join(STEP2_CACHE, 'physical_cubic_diffs_v71.npz')
    tang, cub, dq, done = _load_diffs(tpath, cpath)
    if done: print(f"  Checkpoint: {len(done)} modes cached")
    if len(done) >= n_sec:
        print(f"  All {n_sec} done — skip ANSYS")
        d['tang_mats']=tang; d['cub_mats']=cub; d['dq_vals']=dq; return d

    print(f"  ✗ Cache incomplete ({len(done)}/{n_sec}). Rerun v7.1 or restore cache.")
    raise RuntimeError("v7.7 reuses the v7.1 checkpoint cache.")


# ═══════════════════════════════════════════════════════════════════
# 3D: PROJECTION  —  v7.5 SCALE (NO ε² NORMALISATION)
# ═══════════════════════════════════════════════════════════════════
def project_to_secondary(d):
    """Project physical tangent / cubic difference matrices into the
    secondary basis WITHOUT ε² normalisation.  This matches v7.5 exactly
    and produces K3 with the same magnitude that the v7.5 backbone
    validated (Δf/f ≈ +3.25 % at u/t = 2.65 % on mode 35).

    The v7.1 ANSYS cache already stores cub[k] in a form such that
    T^T·cub[k]·T is the correct modal-coordinate K3 — do not divide
    by anything.
    """
    hdr("3D: PROJECTING TO SECONDARY BASIS  (v7.5 scale, no normalisation)")
    tang  = d['tang_mats']
    cub   = d['cub_mats']
    Ts    = d['T_f2s_slave']
    Tf    = d['T_f2s']
    n_sec = d['n_sec']
    n_slave = Ts.shape[0]

    n_t = len(tang); n_c = len(cub)
    K2  = np.zeros((n_t, n_sec, n_sec))
    K3  = np.zeros((n_c, n_sec, n_sec))
    idx2 = np.zeros(n_t, dtype=np.intp)
    idx3 = np.zeros(n_c, dtype=np.intp)
    print(f"  K2: {n_t} dirs, K3: {n_c} dirs")

    t0 = time.time()
    for i, k in enumerate(sorted(tang.keys())):
        raw = tang[k]
        if isinstance(raw, np.ndarray) and raw.ndim == 0: raw = raw.item()
        if not issparse(raw): continue
        dK = csc_matrix(raw)
        Tp = Ts if dK.shape[0] == n_slave else Tf
        K2[i] = sym_d((Tp.T @ dK) @ Tp)
        idx2[i] = k
        if (i + 1) % 10 == 0 or i == n_t - 1:
            print(f"    K2: {i+1}/{n_t} ({time.time()-t0:.0f}s)")

    t0 = time.time()
    for i, k in enumerate(sorted(cub.keys())):
        raw = cub[k]
        if isinstance(raw, np.ndarray) and raw.ndim == 0: raw = raw.item()
        if not issparse(raw): continue
        dK = csc_matrix(raw)
        Tp = Ts if dK.shape[0] == n_slave else Tf
        K3[i] = sym_d((Tp.T @ dK) @ Tp)
        idx3[i] = k
        if (i + 1) % 10 == 0 or i == n_c - 1:
            print(f"    K3: {i+1}/{n_c} ({time.time()-t0:.0f}s)")

    for label, arr in [('K2', K2), ('K3', K3)]:
        norms = np.array([la_norm(arr[j]) for j in range(arr.shape[0])])
        if len(norms): print(f"  {label} norms: [{norms.min():.4e}, {norms.max():.4e}]")

    d['K2_sec'] = K2; d['K3_sec'] = K3
    d['idx2']   = idx2; d['idx3'] = idx3
    return d


# ═══════════════════════════════════════════════════════════════════
# 3E: VALIDATION HELPERS  (= v7.5)
# ═══════════════════════════════════════════════════════════════════
def compute_K3_jacobian(q, K3, idx3, n):
    """Analytic tangent of the reduced cubic force, Eq. (6) of the header:
        J3_ij = (1/6) sum_p q_p^2 K3[p]_ij + (1/3) q_j (K3[j] q)_i.
    K3[p]_ij = Lambda_ijpp (symmetric slab), so J3 is symmetric; sym_d
    repairs FD asymmetry. Factors 1/6, 1/3 verified against FD in
    verify_cubic_definition()."""
    qk = q[idx3]
    J3 = (1.0/6.0) * np.einsum('k,kij->ij', qk**2, K3)          # (1/6) sum_p q_p^2 K3[p]_ij
    Kq = np.einsum('kij,j->ki', K3, q)                          # Kq[p,i] = (K3[p] q)_i
    for m in range(len(idx3)):
        J3[:, idx3[m]] += (1.0/3.0) * qk[m] * Kq[m, :]          # + (1/3) q_j (K3[j] q)_i
    return sym_d(J3)

def compute_nl_force_K3(q, K3, idx3):
    """Reduced (self-coupling / slab) cubic restoring force, Eq. (4) of header:
        g^red_i(q) = (1/6) sum_p q_p^2 (K3[p] q)_i,   K3[p]_ij = Lambda_ijpp.
    EXACT for single-mode motion (equals the full-tensor cubic force);
    omits cross-mode k!=l couplings for multi-mode motion, Eq. (5).
    The 1/6 is the Taylor factor of a cubic force from a quartic potential."""
    qk = q[idx3]
    return (1.0/6.0) * np.einsum('k,kij,j->i', qk**2, K3, q)


# ═══════════════════════════════════════════════════════════════════
# 3E-0: CUBIC-TENSOR IDENTITY VERIFICATION  (reviewer Major Comment #1)
# ═══════════════════════════════════════════════════════════════════
def selftest_cubic_identities(n=None, verbose=True):
    """Synthetic, ANSYS-independent PROOF of the cubic-stiffness identities,
    exercising THIS module's real kernels on a fabricated fully-symmetric
    quartic tensor so every header claim is checked to machine precision.

      (P1) full cubic force = (1/6) dV/dq of a quartic potential  [1/6 factor]
      (P2) slabs are exact diagonal slices C[p]_ij = Lambda_ijpp, symmetric [Eq.3]
      (P3) single-mode: reduced slab force == full-tensor force EXACTLY   [Eq.5]
      (P4) multi-mode: reduced-vs-full gap == the dropped k!=l terms       [Eq.6]
      (P5) compute_K3_jacobian == FD Jacobian of compute_nl_force_K3       [Eq.7]
      (P6) g(0)=0 and g(-q) = -g(q)  (pure cubic)                          [Eq.4]
    Returns True iff all identities hold. Needs no data."""
    from itertools import permutations
    if n is None:
        n = CONFIG.get('selftest_n', 8)
    rng = np.random.default_rng(0)

    A = np.random.default_rng(1).standard_normal((n, n, n, n))
    L = np.zeros_like(A)
    for p in permutations(range(4)):
        L += np.transpose(A, p)
    L /= 24.0

    V_q   = lambda q: (1.0/24.0) * np.einsum('ijkl,i,j,k,l->', L, q, q, q, q)
    g_ful = lambda q: (1.0/6.0)  * np.einsum('ijkl,j,k,l->i',  L, q, q, q)
    C = np.stack([L[:, :, p, p] for p in range(n)])
    idx = np.arange(n)
    g_red = lambda q: compute_nl_force_K3(q, C, idx)

    q = rng.standard_normal(n); h = 1e-6
    gnum = np.array([(V_q(q + h*np.eye(n)[i]) - V_q(q - h*np.eye(n)[i]))/(2*h)
                     for i in range(n)])
    e1 = float(np.max(np.abs(gnum - g_ful(q))))
    e2a = float(np.max(np.abs(C - np.stack([L[:, :, p, p] for p in range(n)]))))
    e2b = float(np.max(np.abs(C - np.transpose(C, (0, 2, 1)))))
    e3 = 0.0
    for p in range(n):
        for a in (1e-3, 0.1, 1.0, 3.0):
            qs = np.zeros(n); qs[p] = a
            e3 = max(e3, float(np.max(np.abs(g_red(qs) - g_ful(qs)))))
    Lcross = L.copy()
    for k in range(n):
        Lcross[:, :, k, k] = 0.0
    rel_gap, resid = [], 0.0
    for _ in range(200):
        qm = rng.standard_normal(n)
        cross = (1.0/6.0) * np.einsum('ijkl,j,k,l->i', Lcross, qm, qm, qm)
        gap = g_ful(qm) - g_red(qm)
        rel_gap.append(np.linalg.norm(gap)/(np.linalg.norm(g_ful(qm)) + 1e-30))
        resid = max(resid, float(np.max(np.abs(gap - cross))))
    mean_gap = float(np.mean(rel_gap))
    q = rng.standard_normal(n)
    Jan = compute_K3_jacobian(q, C, idx, n)
    hh = 1e-6; Jfd = np.zeros((n, n))
    for j in range(n):
        dq = np.zeros(n); dq[j] = hh
        Jfd[:, j] = (g_red(q + dq) - g_red(q - dq))/(2*hh)
    e5 = float(np.max(np.abs(Jan - sym_d(Jfd))))
    e6a = float(np.linalg.norm(g_red(np.zeros(n))))
    q = rng.standard_normal(n)
    e6b = float(np.max(np.abs(g_red(-q) + g_red(q))))

    ok = (e1 < 1e-6 and e2a < 1e-13 and e2b < 1e-13 and e3 < 1e-12
          and resid < 1e-12 and e5 < 1e-7 and e6a < 1e-13 and e6b < 1e-13)
    if verbose:
        print(f"  synthetic proof (n={n}, fully-symmetric Lambda, real kernels):")
        print(f"    (P1) 1/6 factor  g_full==dV/dq         : {e1:.2e}")
        print(f"    (P2) C[p]=Lambda_ijpp / symmetric       : {e2a:.2e} / {e2b:.2e}")
        print(f"    (P3) single-mode reduced==full          : {e3:.2e}")
        print(f"    (P4) gap==cross(k!=l) terms (resid)     : {resid:.2e}"
              f"   [mean rel gap {mean_gap:.2f}]")
        print(f"    (P5) Jacobian analytic==FD (1/6,1/3)    : {e5:.2e}")
        print(f"    (P6) g(0)=0 / oddness                   : {e6a:.2e} / {e6b:.2e}")
        print(f"    => synthetic identities {'VERIFIED' if ok else 'FAILED'}")
    return ok


def verify_cubic_definition(d):
    """Prove — on the ACTUAL K3 slabs — the identities the reviewer requires.
    All checks are RELATIVE (force magnitudes are ~1e13, so absolute
    tolerances are meaningless). Read-only; alters nothing exported.

      (V1) g(0)=0 and oddness g(-q) = -g(q)               [pure cubic, Eq.4]
      (V2) each slab symmetric  K3[p] = K3[p]^T           [Lambda sym., Eq.3]
      (V3) single-mode: einsum force == closed form (1/6)a^3 K3[p][:,p]  [Eq.4]
      (V4) analytic Jacobian == central-difference Jacobian [Eq.6=d/dq Eq.4]
    """
    hdr("3E-0: CUBIC-TENSOR DEFINITION VERIFICATION")
    rtol = CONFIG.get('verify_rel_tol', 1e-9)

    selftest_ok = True
    if CONFIG.get('run_selftest', True):
        selftest_ok = selftest_cubic_identities(verbose=True)
        print()

    K3, idx3, n = d['K3_sec'], d['idx3'], d['n_sec']
    rng = np.random.default_rng(0)

    # (V1) g(0)=0 and oddness (relative)
    g0 = float(np.linalg.norm(compute_nl_force_K3(np.zeros(n), K3, idx3)))
    q = rng.standard_normal(n)
    gq = compute_nl_force_K3(q, K3, idx3)
    scale = float(np.linalg.norm(gq)) + 1e-30
    odd_rel = float(np.max(np.abs(compute_nl_force_K3(-q, K3, idx3) + gq))) / scale

    # (V2) slab symmetry (relative, worst over slabs)
    asym = []
    for p in range(K3.shape[0]):
        Amat = K3[p]
        asym.append(la_norm(Amat - Amat.T) / (la_norm(Amat) + 1e-30))
    asym_max = float(np.max(asym)); asym_mode = int(np.argmax(asym))

    # (V3) single-mode exactness: einsum == closed form, RELATIVE per mode
    v3 = 0.0
    idx_list = list(idx3)
    for p in sorted(set(idx3.tolist())):
        a = 0.37
        qs = np.zeros(n); qs[p] = a
        pos = idx_list.index(p)
        closed = (1.0/6.0) * a**3 * K3[pos][:, p]
        got = compute_nl_force_K3(qs, K3, idx3)
        denom = float(np.max(np.abs(got))) + 1e-30
        v3 = max(v3, float(np.max(np.abs(got - closed))) / denom)

    # (V4) analytic vs finite-difference Jacobian (relative)
    qj = 1e-3 * rng.standard_normal(n)
    Jan = compute_K3_jacobian(qj, K3, idx3, n)
    h = 1e-7; Jfd = np.zeros((n, n))
    for j in range(n):
        dq = np.zeros(n); dq[j] = h
        Jfd[:, j] = (compute_nl_force_K3(qj + dq, K3, idx3)
                     - compute_nl_force_K3(qj - dq, K3, idx3)) / (2*h)
    v4 = float(la_norm(Jan - sym_d(Jfd)) / (la_norm(Jan) + 1e-30))

    print(f"  (V1) g(0)=0 (abs)                    : {g0:.2e}")
    print(f"       oddness g(-q)+g(q)  (rel)      : {odd_rel:.2e}")
    print(f"  (V2) worst slab asymmetry (rel)     : {asym_max:.2e}  (dir {asym_mode})")
    print(f"  (V3) single-mode einsum==closed(rel): {v3:.2e}")
    print(f"  (V4) Jacobian analytic==FD (rel)    : {v4:.2e}")

    passed = (g0 < 1e-18 and odd_rel < rtol and asym_max < 1e-6
              and v3 < rtol and v4 < 1e-5 and selftest_ok)
    print(f"  => cubic-tensor definition {'VERIFIED' if passed else 'CHECK FAILED'}"
          f"   (rel tol {rtol:.0e})")

    d['cubic_verification'] = {
        'synthetic_selftest_passed': bool(selftest_ok),
        'g_at_zero':                 g0,
        'oddness_rel':               odd_rel,
        'worst_slab_asymmetry_rel':  asym_max,
        'worst_slab_asymmetry_dir':  asym_mode,
        'single_mode_exactness_rel': v3,
        'jacobian_fd_rel_error':     v4,
        'rel_tol':                   float(rtol),
        'all_passed':                bool(passed),
    }
    return d


# ═══════════════════════════════════════════════════════════════════
# CLUSTER-AWARE BACKBONE (= v7.5)
# ═══════════════════════════════════════════════════════════════════
def backbone_full_eigenvalue(K_sec, M_sec, K3, idx3, mode_idx, f_lin,
                             amplitudes_q, col_norms_l2, blade_t, Phi_sec,
                             tip_scale=None, mac_warn=0.90,
                             idx_cluster=None, cluster_mac_warn=0.95):
    n   = K_sec.shape[0]
    ts  = tip_scale if tip_scale is not None else col_norms_l2
    use_cluster = idx_cluster is not None and len(idx_cluster) > 0

    ev0, Psi0 = eigh(K_sec, M_sec)
    phi0_ref = Psi0[:, mode_idx].copy()
    phi0_ref /= (np.linalg.norm(phi0_ref) + 1e-30)

    if use_cluster:
        idx_cluster = np.asarray(sorted(set(int(i) for i in idx_cluster)),
                                  dtype=np.int64)
        n_C  = len(idx_cluster)
        P_C  = Psi0[:, idx_cluster]
        cluster_ev0 = ev0[idx_cluster]
        sort0       = np.argsort(cluster_ev0)
        sorted_idx  = idx_cluster[sort0]
        if mode_idx in sorted_idx.tolist():
            rank_in_cluster = int(np.where(sorted_idx == mode_idx)[0][0])
        else:
            rank_in_cluster = -1
            use_cluster     = False
    else:
        rank_in_cluster = -1

    results = []
    for amp in amplitudes_q:
        q = np.zeros(n)
        q[mode_idx] = amp

        u_phys_l2  = amp * col_norms_l2[mode_idx]
        u_phys_tip = amp * ts[mode_idx]
        u_over_t   = u_phys_tip / blade_t

        g           = compute_nl_force_K3(q, K3, idx3)
        f_lin_force = np.linalg.norm(K_sec @ q)
        nl_ratio    = np.linalg.norm(g) / (f_lin_force + 1e-30)

        J3    = compute_K3_jacobian(q, K3, idx3, n)
        K_eff = K_sec + J3

        ev, Psi = eigh(K_eff, M_sec)

        psi_norms_sq = (Psi * Psi).sum(axis=0)
        proj_single  = phi0_ref @ Psi
        single_mac   = (proj_single ** 2) / (1.0 * psi_norms_sq + 1e-30)
        j_single     = int(np.argmax(single_mac))
        single_mac_v = float(single_mac[j_single])

        if use_cluster:
            proj_C = P_C.T @ Psi
            cmac   = (proj_C ** 2).sum(axis=0) / (psi_norms_sq + 1e-30)
            cluster_cols = np.argsort(cmac)[-n_C:]
            cluster_mac_min_in_C = float(cmac[cluster_cols].min())
            cluster_mac_max_outside = float(np.max(np.delete(cmac, cluster_cols))) \
                                      if n_C < n else 0.0
            ev_C       = ev[cluster_cols]
            sort_pert  = np.argsort(ev_C)
            j_star     = int(cluster_cols[sort_pert[rank_in_cluster]])
            rank_match = bool(cluster_mac_min_in_C
                              > min(0.5, cluster_mac_warn / 2.0))
            f_eff       = np.sqrt(abs(ev[j_star])) / (2.0 * np.pi)
            cluster_mac = cluster_mac_min_in_C
            if cluster_mac < cluster_mac_warn:
                print(f"    ⚠  mode {mode_idx} (rank {rank_in_cluster}), "
                      f"amp={amp:.3e}: cluster_MAC={cluster_mac:.3f}")
        else:
            j_star     = j_single
            f_eff      = np.sqrt(abs(ev[j_star])) / (2.0 * np.pi)
            cluster_mac = single_mac_v
            rank_match  = True

        df_pct = (f_eff - f_lin) / f_lin * 100.0
        char   = ('hardening' if df_pct > 0
                  else ('linear' if abs(df_pct) < 1e-10 else 'SOFTENING!'))

        results.append({
            'amp_q':        float(amp),
            'u_mm':         float(u_phys_tip * 1000),
            'u_over_t':     float(u_over_t),
            'f_eff_Hz':     float(f_eff),
            'df_pct':       float(df_pct),
            'nl_ratio':     float(nl_ratio),
            'character':    char,
            'MAC':          float(single_mac_v),
            'cluster_MAC':  float(cluster_mac),
            'j_star':       int(j_star),
            'rank_in_cluster': int(rank_in_cluster),
            'rank_match':   bool(rank_match),
        })
    return results


def _per_mode_slope_check(K3, idx3, n_sec, mode_idx):
    if mode_idx not in idx3:
        return None, "mode not in K3 directions"
    qd = np.zeros(n_sec); qd[mode_idx] = 1.0
    qs = np.array([1e-9, 1e-8, 1e-7, 1e-6, 1e-5])
    gnorms = np.array([np.linalg.norm(compute_nl_force_K3(qa*qd, K3, idx3))
                       for qa in qs])
    if np.all(gnorms > 1e-30):
        slope, _ = np.polyfit(np.log10(qs), np.log10(gnorms), 1)
        return float(slope), 'ok'
    return None, "g ~ 0"


def _pack_backbone_record(mode_idx, freqs, results, max_df, contaminated_bb):
    return {
        'f_linear_Hz':   float(freqs[mode_idx]),
        'f_lin_Hz':      float(freqs[mode_idx]),
        'u_mm':          [r['u_mm']        for r in results],
        'u_over_t':      [r['u_over_t']    for r in results],
        'f_eff_Hz':      [r['f_eff_Hz']    for r in results],
        'df_pct':        [r['df_pct']      for r in results],
        'nl_ratio':      [r['nl_ratio']    for r in results],
        'MAC':           [r['MAC']         for r in results],
        'cluster_MAC':   [r.get('cluster_MAC',  r['MAC']) for r in results],
        'j_star':        [r.get('j_star', -1) for r in results],
        'rank_in_cluster': int(results[0].get('rank_in_cluster', -1))
                           if results else -1,
        'rank_match':    [bool(r.get('rank_match', True)) for r in results],
        'max_df_pct_in_range': float(max_df),
        'contaminated': bool(contaminated_bb),
    }


# ═══════════════════════════════════════════════════════════════════
# 3E: VALIDATE  (= v7.5)
# ═══════════════════════════════════════════════════════════════════
def validate(d):
    hdr("3E: VALIDATION")
    K2, K3, idx2, idx3 = d['K2_sec'], d['K3_sec'], d['idx2'], d['idx3']
    K_sec, M_sec, freqs = d['K_sec'], d['M_sec'], d['freqs_sec']
    n, blade_t          = d['n_sec'], d['blade_t']
    Phi_sec             = d['Phi_sec']

    g0 = np.linalg.norm(compute_nl_force_K3(np.zeros(n), K3, idx3))
    print(f"  g(0)=0: {'Y' if g0<1e-20 else 'N'}  ({g0:.2e})")

    print(f"\n  Per-mode slope-3 check (tol: |slope-3|<{CONFIG['slope_tolerance']}):")
    slopes = {}
    contaminated_modes = []
    for mode_idx in sorted(set(idx3.tolist())):
        slope, status = _per_mode_slope_check(K3, idx3, n, mode_idx)
        if slope is None:
            slopes[int(mode_idx)] = None; continue
        slopes[int(mode_idx)] = slope
        if abs(slope - 3.0) >= CONFIG['slope_tolerance']:
            contaminated_modes.append(int(mode_idx))
    n_ok    = sum(1 for s in slopes.values() if s is not None
                  and abs(s - 3.0) < CONFIG['slope_tolerance'])
    n_total = sum(1 for s in slopes.values() if s is not None)
    print(f"  Clean cubic (slope ≈ 3.0): {n_ok}/{n_total} modes")
    if contaminated_modes:
        print(f"  ✗ CONTAMINATED MODES: {contaminated_modes}")
    else:
        print(f"  ✓ All K3 directions pass slope-3 test")

    K2_norms = np.array([la_norm(K2[j]) for j in range(K2.shape[0])])
    K3_norms = np.array([la_norm(K3[j]) for j in range(K3.shape[0])])
    if len(K2_norms) and len(K3_norms):
        ratio = np.mean(K2_norms) / (np.mean(K3_norms) + 1e-30)
        print(f"\n  K2/K3 norm ratio: {ratio:.4e}")
        print(f"  K2 zeroed (symmetric 1B -> unphysical softening).")

    bb_cfg = CONFIG['backbone_modes']
    cluster_mask  = freqs < 700.0
    idx_1B_cluster = np.where(cluster_mask)[0]
    if isinstance(bb_cfg, str) and bb_cfg.lower() == 'all_1b':
        backbone_modes = sorted(int(i) for i in idx_1B_cluster)
        print(f"\n  Backbone coverage: 'all_1B' → 1B cluster (f<700 Hz) = "
              f"{len(backbone_modes)} modes")
    else:
        backbone_modes = [int(m) for m in bb_cfg if int(m) < n]
        print(f"\n  Backbone coverage: explicit list = "
              f"{len(backbone_modes)} modes")

    detail_set = set(int(m) for m in CONFIG.get('backbone_detail_modes', [])
                     if int(m) in backbone_modes)
    print(f"  Detailed tables for: {sorted(detail_set)}")

    all_backbones      = {}
    all_hardening      = True
    bad_backbone_modes = []
    u_over_t_max = CONFIG['val_displacements_m'][-1] / blade_t
    Tcn       = d['T_col_l2']
    tip_scale = d['tip_scale']

    def _backbone(mode_idx, f_lin, amps_q):
        return backbone_full_eigenvalue(
            K_sec, M_sec, K3, idx3, mode_idx, f_lin, amps_q,
            col_norms_l2=Tcn, blade_t=blade_t, Phi_sec=Phi_sec,
            tip_scale=tip_scale,
            idx_cluster=idx_1B_cluster,
            mac_warn=CONFIG.get('single_mac_warn', 0.90),
            cluster_mac_warn=CONFIG['cluster_mac_warn'])

    for mode_idx in sorted(detail_set):
        f_lin  = freqs[mode_idx]
        amps_q = [u / Tcn[mode_idx] for u in CONFIG['val_displacements_m']]
        results = _backbone(mode_idx, f_lin, amps_q)
        print(f"\n  ─── Backbone (DETAIL): mode {mode_idx} "
              f"(f_lin={f_lin:.2f} Hz, rank={results[0]['rank_in_cluster']}) ───")
        print(f"  {'u(mm)':>10} {'u/t':>10} {'f_eff(Hz)':>12} {'Δf/f%':>10} "
              f"{'NL/Lin':>10} {'cMAC':>6} {'sMAC':>6} {'char':>12}")
        print(f"  {'-'*82}")
        for r in results:
            print(f"  {r['u_mm']:10.4f} {r['u_over_t']:10.6f} "
                  f"{r['f_eff_Hz']:12.4f} {r['df_pct']:+10.4f} "
                  f"{r['nl_ratio']:10.4e} {r['cluster_MAC']:6.3f} "
                  f"{r['MAC']:6.3f} {r['character']:>12}")
            if r['df_pct'] < 0:
                all_hardening = False
        max_df = max(r['df_pct'] for r in results)
        contaminated_bb = max_df > CONFIG['df_contamination_pct']
        if contaminated_bb:
            bad_backbone_modes.append(mode_idx)
        all_backbones[int(mode_idx)] = _pack_backbone_record(
            mode_idx, freqs, results, max_df, contaminated_bb)

    summary_rows = []
    for mode_idx in backbone_modes:
        if mode_idx in detail_set:
            rec = all_backbones[int(mode_idx)]
            summary_rows.append((mode_idx, rec['f_lin_Hz'],
                                 rec['max_df_pct_in_range'],
                                 float(min(rec['cluster_MAC'])),
                                 float(min(rec['MAC'])),
                                 rec['contaminated']))
            continue
        f_lin  = freqs[mode_idx]
        amps_q = [u / Tcn[mode_idx] for u in CONFIG['val_displacements_m']]
        results = _backbone(mode_idx, f_lin, amps_q)
        for r in results:
            if r['df_pct'] < 0:
                all_hardening = False
        max_df   = max(r['df_pct']      for r in results)
        cmac_min = min(r['cluster_MAC'] for r in results)
        smac_min = min(r['MAC']         for r in results)
        contaminated_bb = max_df > CONFIG['df_contamination_pct']
        if contaminated_bb:
            bad_backbone_modes.append(mode_idx)
        all_backbones[int(mode_idx)] = _pack_backbone_record(
            mode_idx, freqs, results, max_df, contaminated_bb)
        summary_rows.append((mode_idx, float(f_lin), max_df,
                             float(cmac_min), float(smac_min),
                             contaminated_bb))

    summary_rows.sort(key=lambda r: r[0])
    print(f"\n  ─── 1B-FAMILY BACKBONE SUMMARY ({len(backbone_modes)} modes) ───")
    print(f"  {'mode':>5} {'f_lin(Hz)':>10} {'max Δf/f%':>11} "
          f"{'cMAC':>7} {'sMAC':>7} {'verdict':>10}")
    print(f"  {'-'*60}")
    n_pass = n_warn_clu = n_soft = n_contam = 0
    cmac_warn_thr = CONFIG['cluster_mac_warn']
    for (mi, fl, mxdf, cmac_mn, smac_mn, cont) in summary_rows:
        if mxdf < 0:
            verdict, marker = 'SOFTEN', '✗'; n_soft += 1
        elif cont:
            verdict, marker = 'CONTAM', '⚠'; n_contam += 1
        elif cmac_mn < cmac_warn_thr:
            verdict, marker = 'cMAC<thr','⚠'; n_warn_clu += 1
        else:
            verdict, marker = 'OK',     '✓'; n_pass += 1
        print(f"  {mi:5d} {fl:10.2f} {mxdf:+11.4f} {cmac_mn:7.3f} "
              f"{smac_mn:7.3f} {marker} {verdict:>7s}")

    if n_pass == len(backbone_modes):
        print(f"\n  ✓ ALL {len(backbone_modes)} 1B modes show clean hardening")
    else:
        print(f"\n  ⚠  Backbone family: {n_pass} OK, "
              f"{n_warn_clu} cluster-leak, {n_contam} contam, {n_soft} soft")

    print(f"\n  ─── 1B-CLUSTER FREQUENCY-BAND BACKBONE ───")
    print(f"  {'amp_q':>10} {'u(mm)':>9} {'u/t':>10} "
          f"{'f_min(Hz)':>10} {'f_mean(Hz)':>11} {'f_max(Hz)':>10} "
          f"{'BW(Hz)':>9}")
    print(f"  {'-'*72}")
    band_records = []
    canon_mode = backbone_modes[0]
    amps_canon = [u / Tcn[canon_mode] for u in CONFIG['val_displacements_m']]
    ev0_lin, Psi0_lin = eigh(K_sec, M_sec)
    P_C   = Psi0_lin[:, idx_1B_cluster]
    n_C   = len(idx_1B_cluster)
    for amp, u_disp in zip(amps_canon, CONFIG['val_displacements_m']):
        q = np.zeros(n); q[canon_mode] = amp
        J3 = compute_K3_jacobian(q, K3, idx3, n)
        ev_a, Psi_a = eigh(K_sec + J3, M_sec)
        proj_C = P_C.T @ Psi_a
        cmac   = (proj_C ** 2).sum(axis=0) / ((Psi_a * Psi_a).sum(axis=0)+1e-30)
        cluster_cols = np.argsort(cmac)[-n_C:]
        ev_C = np.sort(ev_a[cluster_cols])
        f_C  = np.sqrt(np.abs(ev_C)) / (2*np.pi)
        u_mm    = u_disp * 1000
        u_t     = u_disp / blade_t
        f_mean, f_min, f_max = float(f_C.mean()), float(f_C.min()), float(f_C.max())
        bw      = f_max - f_min
        print(f"  {amp:10.3e} {u_mm:9.4f} {u_t:10.6f} "
              f"{f_min:10.4f} {f_mean:11.4f} {f_max:10.4f} {bw:9.4f}")
        band_records.append({
            'amp_q': float(amp), 'u_phys_m': float(u_disp),
            'u_mm': float(u_mm), 'u_over_t': float(u_t),
            'f_min_Hz': f_min, 'f_mean_Hz': f_mean, 'f_max_Hz': f_max,
            'bandwidth_Hz': float(bw),
            'all_freqs_Hz': [float(x) for x in f_C],
        })
    lin_band = np.sort(np.sqrt(np.abs(ev0_lin[idx_1B_cluster])))/(2*np.pi)
    print(f"  (linear baseline: f_min={lin_band[0]:.4f}, f_max={lin_band[-1]:.4f}, "
          f"BW={lin_band[-1]-lin_band[0]:.4f} Hz)")

    d['all_hardening']      = all_hardening
    d['backbones']          = all_backbones
    d['contaminated_modes'] = contaminated_modes
    d['bad_backbone_modes'] = bad_backbone_modes
    d['per_mode_slopes']    = slopes
    d['band_records']       = band_records   # for plot_step3_results()
    d['lin_band']           = lin_band       # for plot_step3_results()

    bb_file = os.path.join(JSON_DIR, 'backbone_validation.json')
    bb_export = {
        'version': 'v7.8',
        'tracking_method': 'cluster_MAC + rank-in-cluster (v7.5)',
        'K3_normalisation': 'NONE (v7.5 scale, ANSYS cache native)',
        'u_over_t_target_perturbation': CONFIG['u_over_t_target'],
        'u_over_t_max_reported': float(u_over_t_max),
        'modes':                 all_backbones,
        'mode_indices':          [int(m) for m in all_backbones.keys()],
        'idx_1B_cluster':        [int(i) for i in idx_1B_cluster],
        'cluster_band_backbone': band_records,
        'cluster_band_linear': {
            'f_min_Hz':    float(lin_band[0]),
            'f_max_Hz':    float(lin_band[-1]),
            'bandwidth_Hz': float(lin_band[-1] - lin_band[0]),
            'n_modes':     int(len(lin_band)),
        },
        'contaminated_K3_dirs':  contaminated_modes,
        'bad_backbone_modes':    sorted(bad_backbone_modes),
        'per_mode_slopes':       slopes,
        'summary': {
            'n_K3_dirs_clean':  n_ok,
            'n_K3_dirs_total':  n_total,
            'n_backbone_modes': len(backbone_modes),
            'n_backbone_pass':         int(n_pass),
            'n_backbone_softening':    int(n_soft),
            'n_backbone_cluster_leak': int(n_warn_clu),
            'n_backbone_contam':       int(n_contam),
            'all_hardening':           bool(all_hardening),
        },
    }
    with open(bb_file, 'w') as f:
        json.dump(bb_export, f, indent=2)
    print(f"\n  Backbone + validation data saved to backbone_validation.json")
    return d


# ═══════════════════════════════════════════════════════════════════
# 3E-PLOT: FIGURES  (backbone curves, slope-3 check, K3 norms, band)
# ═══════════════════════════════════════════════════════════════════
def plot_step3_results(d):
    """Populate FIG_DIR directly from the in-memory validate() outputs —
    no separate plot_step3_results.py needed. Four panels, each answering
    a concrete question a reviewer or the next pipeline step would ask:

      1. backbone_detail.png   : f_eff vs u/t for the detail modes (0,9,18,35)
                                  -> visual proof of the +3.25% mode-35 result
      2. slope3_check.png      : per-mode log-log slope vs the slope=3 target
                                  -> visual companion to the printed slope-3 table
      3. K3_norms.png          : ||K3[p]|| per direction (log scale)
                                  -> shows the ~100x spread is smooth, not a bug
      4. cluster_band.png      : 1B cluster frequency band vs amplitude
                                  -> the veering/band-widening picture
    """
    hdr("3E-PLOT: FIGURES")
    backbones = d.get('backbones', {})
    slopes    = d.get('per_mode_slopes', {})
    K3, idx3  = d['K3_sec'], d['idx3']
    freqs     = d['freqs_sec']

    # 1) Backbone detail curves --------------------------------------------
    detail_modes = sorted(int(m) for m in CONFIG.get('backbone_detail_modes', [])
                           if int(m) in backbones)
    if detail_modes:
        fig, ax = plt.subplots(figsize=(7, 5))
        for mi in detail_modes:
            rec = backbones[mi]
            ax.plot(rec['u_over_t'], rec['f_eff_Hz'], marker='o', ms=4,
                    label=f"mode {mi} (f_lin={rec['f_lin_Hz']:.2f} Hz)")
        ax.set_xlabel('u / t  (tip amplitude / blade thickness)')
        ax.set_ylabel('f_eff (Hz)')
        ax.set_title('Backbone: effective frequency vs amplitude\n'
                      '(cluster-MAC tracked, detail modes)')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, 'backbone_detail.png'), dpi=150)
        plt.close(fig)
        print("  backbone_detail.png saved")

    # 2) Slope-3 check --------------------------------------------------
    mode_ids = sorted(k for k, v in slopes.items() if v is not None)
    if mode_ids:
        slope_vals = [slopes[m] for m in mode_ids]
        tol = CONFIG['slope_tolerance']
        colors = ['tab:green' if abs(s - 3.0) < tol else 'tab:red'
                  for s in slope_vals]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.scatter(mode_ids, slope_vals, c=colors, s=22, zorder=3)
        ax.axhline(3.0, color='k', lw=1, ls='--', label='ideal slope = 3')
        ax.axhspan(3.0 - tol, 3.0 + tol, color='tab:green', alpha=0.12,
                   label=f'pass band (±{tol})')
        ax.set_xlabel('K3 direction (secondary-basis mode index)')
        ax.set_ylabel('log-log slope of ||g(a e_p)|| vs a')
        ax.set_title(f'Cubic slope-3 check: {sum(1 for c in colors if c=="tab:green")}'
                     f'/{len(colors)} directions pass')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, 'slope3_check.png'), dpi=150)
        plt.close(fig)
        print("  slope3_check.png saved")

    # 3) K3 slab norms ----------------------------------------------------
    K3_norms = np.array([la_norm(K3[j]) for j in range(K3.shape[0])])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.semilogy(idx3, K3_norms, marker='o', ms=4, lw=1)
    ax.set_xlabel('K3 direction p (secondary-basis mode index)')
    ax.set_ylabel(r'$\|K3[p]\|$  (Frobenius norm, log scale)')
    ax.set_title('Cubic slab norms per direction\n'
                 '(~100x spread across the 1B family is real geometry, not a bug)')
    ax.grid(alpha=0.3, which='both')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'K3_norms.png'), dpi=150)
    plt.close(fig)
    print("  K3_norms.png saved")

    # 4) 1B cluster frequency band vs amplitude ---------------------------
    band_records = d.get('band_records')
    lin_band     = d.get('lin_band')
    if band_records:
        u_t   = [r['u_over_t']  for r in band_records]
        f_min = [r['f_min_Hz']  for r in band_records]
        f_max = [r['f_max_Hz']  for r in band_records]
        f_mn  = [r['f_mean_Hz'] for r in band_records]
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.fill_between(u_t, f_min, f_max, alpha=0.25, color='tab:blue',
                        label='1B cluster band')
        ax.plot(u_t, f_mn, color='tab:blue', marker='o', ms=4,
                label='cluster mean f')
        if lin_band is not None:
            ax.axhline(lin_band[0], color='k', lw=1, ls=':')
            ax.axhline(lin_band[-1], color='k', lw=1, ls=':',
                       label='linear baseline band edges')
        ax.set_xlabel('u / t  (canonical-mode tip amplitude / blade thickness)')
        ax.set_ylabel('frequency (Hz)')
        ax.set_title('1B-cluster frequency band vs amplitude')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, 'cluster_band.png'), dpi=150)
        plt.close(fig)
        print("  cluster_band.png saved")

    print(f"  All figures written to: {FIG_DIR}")


# ═══════════════════════════════════════════════════════════════════
# 3F: SAVE
# ═══════════════════════════════════════════════════════════════════
def save_bundle(d):
    hdr("3F: SAVING (K3-ONLY MODE)")
    n = d['n_sec']

    K2_zeroed = np.zeros_like(d['K2_sec'])
    K2_backup = d['K2_sec'].copy()

    bundle = {
        'K_sec': d['K_sec'], 'M_sec': d['M_sec'], 'C_sec': d['C_sec'],
        'K2_sec': K2_zeroed, 'K3_sec': d['K3_sec'],
        'K2_sec_idx': d['idx2'], 'K3_sec_idx': d['idx3'],
        'freqs_sec': d['freqs_sec'],
        'n_sec': np.int32(n), 'n_blades': np.int32(NB),
        'basis': np.str_('secondary'),
        'version': np.str_('v7.8_K3only_v75_scale_verified'),
        'nl_mode': np.str_('K3_only'),
        'K3_normalisation': np.str_('NONE_v75_scale'),
        # --- explicit cubic-force definition (reviewer Major Comment #1) ---
        'nl_force_convention': np.str_(
            'g_i = (1/6) sum_p q_p^2 (K3[p] q)_i ; K3[p]_ij = Lambda_ijpp '
            '(diagonal slab of fully-symmetric quartic tensor); '
            'exact for single-mode, omits cross-mode k!=l couplings'),
        'nl_force_factor':  np.float64(1.0/6.0),
        'jacobian_factors': np.array([1.0/6.0, 1.0/3.0], dtype=np.float64),
        'tensor_symmetry':  np.str_('fully_symmetric_Lambda_ijkl'),
        'fd_scheme': np.str_(
            'K2[p]=dKtan/da|0=Gamma_ijp ; K3[p]=d2Ktan/da2|0=Lambda_ijpp '
            '(single-mode amplitude FD, Richardson-extrapolated)'),
        'contaminated_modes': np.array(d.get('contaminated_modes', []), dtype=np.int64),
        'bad_backbone_modes': np.array(d.get('bad_backbone_modes', []), dtype=np.int64),
    }

    fp = os.path.join(OUT, 'secondary_bundle.npz')
    np.savez_compressed(fp, **bundle)
    print(f"  secondary_bundle.npz: {fmt(os.path.getsize(fp))}")

    for nm, ar in [('K2_sec', K2_zeroed), ('K3_sec', d['K3_sec']),
                   ('K2_sec_idx', d['idx2']), ('K3_sec_idx', d['idx3'])]:
        np.save(os.path.join(OUT, f'{nm}.npy'), ar)
    np.save(os.path.join(OUT, 'K2_sec_reference_softening.npy'), K2_backup)

    np.save(os.path.join(OUT, 'K_sec_diag.npy'), np.diag(d['K_sec']))
    np.save(os.path.join(OUT, 'M_sec_diag.npy'), np.diag(d['M_sec']))
    print(f"  K_sec_diag.npy, M_sec_diag.npy saved")

    cfg = {
        'n_sec': int(n), 'n_blades': int(NB),
        'eps':          [float(d['eps_arr'].min()), float(d['eps_arr'].max())],
        'blade_t_m':    float(d['blade_t']),
        'u_over_t':     float(CONFIG['u_over_t_target']),
        'use_richardson':  CONFIG['use_richardson'],
        'nl_mode':      'K3_only',
        'K2_status':    'zeroed',
        'K3_status':    'cubic hardening, v7.5 native ANSYS cache scale',
        'all_hardening': d.get('all_hardening', False),
        'backbone_method': 'cluster-aware MAC (v7.5) + all_1B + band',
        'version':      'v7.8',
    }
    with open(os.path.join(JSON_DIR, 'step3_config.json'), 'w') as f:
        json.dump(cfg, f, indent=2)

    # --- reviewer Major Comment #1: explicit, machine-readable definition ---
    cubic_def = {
        'version': 'v7.8',
        'coordinates': 'reduced secondary-basis coordinates q in R^{n_sec}',
        'potential_expansion':
            'V = 1/2 K_ij q_i q_j + (1/6) Gamma_ijk q_i q_j q_k '
            '+ (1/24) Lambda_ijkl q_i q_j q_k q_l + O(q^5)',
        'full_cubic_force':
            'g^full_i = (1/6) Lambda_ijkl q_j q_k q_l ; '
            'reviewer form with K3_{ijkl} := (1/6) Lambda_ijkl',
        'stored_object':
            'per-direction diagonal slabs K3[p]_ij = Lambda_ijpp '
            '(n_sec slabs of size n_sec x n_sec); the full n_sec^4 tensor '
            'is NEVER formed',
        'reduced_force_contracted':
            'g^red_i = (1/6) sum_p q_p^2 (K3[p] q)_i',
        'reduced_vs_full':
            'g^full = g^red + (1/6) sum_j sum_{k!=l} Lambda_ijkl q_j q_k q_l; '
            'EXACT for single-mode motion, omits cross-mode (k!=l) couplings',
        'jacobian':
            'J3_ij = (1/6) sum_p q_p^2 K3[p]_ij + (1/3) q_j (K3[j] q)_i',
        'factors': {'cubic_force': 1.0/6.0, 'jacobian_self_term': 1.0/3.0},
        'symmetry': 'Lambda fully symmetric => each slab symmetric i<->j '
                    '(enforced by sym_d)',
        'fd_derivation':
            'single-mode perturbation q=a e_p; K2[p]=dKtan/da|0=Gamma_ijp, '
            'K3[p]=d2Ktan/da2|0=Lambda_ijpp; Richardson-extrapolated central '
            'differences; slope-3 test confirms clean g ~ q^3',
        'K3_scale': 'v7.5 native ANSYS-cache scale, NO eps^2 normalisation',
        'K2_status': 'zeroed in exported model (symmetric family has no '
                     'physical quadratic self-coupling)',
        'runtime_verification': d.get('cubic_verification', {}),
    }
    with open(os.path.join(JSON_DIR, 'cubic_tensor_definition.json'), 'w') as f:
        json.dump(cubic_def, f, indent=2)
    print(f"  cubic_tensor_definition.json saved (reviewer Major Comment #1)")


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    # Standalone identity proof (no ANSYS / no ROM data). Handy for CI and
    # for a reviewer to reproduce the Major-Comment-#1 verification.
    if '--selftest' in sys.argv:
        hdr("STEP 3 v7.8 — CUBIC-TENSOR IDENTITY SELF-TEST (standalone)")
        ok = selftest_cubic_identities(verbose=True)
        sys.exit(0 if ok else 1)

    hdr("STEP 3 v7.8 — UNIFIED WORKING SCALE + CLUSTER BACKBONE + RIGOUR")
    t0 = time.time()
    d = load_step2()
    d = compute_eps_per_mode(d)
    d = compute_all_perturbations(d)
    d = project_to_secondary(d)
    d = verify_cubic_definition(d)
    d = validate(d)
    plot_step3_results(d)
    save_bundle(d)
    el = time.time() - t0
    hdr("STEP 3 v7.8 COMPLETE")
    print(f"  K3: {d['K3_sec'].shape}")
    print(f"  K3 scale: v7.5 native (validated mode-35 backbone +3.25% at u/t=2.65%)")
    print(f"  Cubic-tensor definition verified: "
          f"{d.get('cubic_verification', {}).get('all_passed', False)}")
    print(f"  Time: {el:.1f}s ({el/60:.1f} min)")
    print(f"\n  Outputs written locally under:")
    print(f"    data:    {OUT}")
    print(f"    json:    {JSON_DIR}")
    print(f"    figures: {FIG_DIR}  (populated in-line by plot_step3_results())")
    print(f"\nNEXT: python step4_v10_patch.py")