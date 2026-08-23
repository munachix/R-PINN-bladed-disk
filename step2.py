"""
STEP 2 v8.0: PC-CMS ROM + Secondary Eigenbasis (MODAL DAMPING)
================================================================
v8.0 — ONE CHANGE vs v7.0 —
  damping_ratio: 0.0005 → 0.002

  Rationale: ζ=0.0005 made the NL upper-branch basin narrower than the
  σ=3% mistuning perturbation, so Step 4 (v5 and earlier) could not
  reach the upper branch under mistuning and Step4_1 had to override
  ζ at runtime.  ζ=0.002 is the physically realistic value for blade
  bending modes and fixes the basin-width problem at the source.

  Everything else (modal-damping construction, β_mis formula, output
  files) is unchanged from v7.0.  Rerun Step 2 → Step 3 → Step 4 v6.

v7.0 unchanged notes (kept for reference):
  Rayleigh damping C = α·M + β·K gives ζ = 0.002 ONLY at two anchor
  frequencies. At HF modes (~2800 Hz), damping ratio diverges to 0.0025
  (25% error). This corrupts HF mode training in the PINN.

  NEW: Modal damping in the secondary eigenbasis:
    C_sec = diag(2·ζ·ω_k)    for each mode k
  Since Phi_sec are mass-normalised eigenvectors of (K_r, M_r), this
  gives EXACT ζ = 0.002 for every mode regardless of frequency.

  For mistuning perturbation, damping change is proportional to stiffness
  change only (mass stays tuned):
    C_mis = C_sec + β_mis · (K_mis - K_sec)
  where β_mis = ζ / (π · f_ref) captures the proportional relationship
  between stiffness perturbation and damping perturbation.

  Rayleigh α, β are still saved for reference/comparison but are NOT
  used by Steps 4 or 5.

Outputs:
  K_r.npy, M_r.npy, C_r.npy            — ROM matrices (n_rom × n_rom)
  T_pccms.npz                           — projection basis (sparse)
  freqs_rom.npy                         — ROM frequencies
  blade_rom_indices.npz                 — blade DOF indices in ROM
  Phi_sec.npy                           — secondary eigenvectors (n_rom × n_sec)
  freqs_sec.npy                         — secondary frequencies
  T_full2sec.npy                        — full-to-secondary projection
  rom_manifest.json                     — ROM metadata
  damping_alpha.npy, damping_beta.npy   — Rayleigh coefficients (reference only)
  damping_beta_mis.npy                  — NEW: mistuning damping coefficient
  damping_zeta.npy                      — NEW: target damping ratio

Author: PINN-GMLD Framework — v7.0 (modal damping)
Date:   April 2026
"""

import numpy as np, os, time, json
from scipy import sparse
from scipy.sparse.linalg import eigsh, splu
from scipy.linalg import eigh

CONFIG = {
    'output_dir':      r'F:\Ansys PINN\ROM_data',
    'n_blades':        36,
    'n_fi_modes':      50,
    'n_fi_compute':    60,
    'n_sec':           50,
    'damping_ratio':   0.002,       # v8: was 0.0005 — too light for mistuning
                                     # studies (upper-branch basin narrower than
                                     # mistuning perturbation).  ζ=0.002 is
                                     # realistic for blade modes and makes the
                                     # NL upper branch reachable under σ=3%.
    'cm_batch':        64,
}

OUT = CONFIG['output_dir']; NB = CONFIG['n_blades']
def hdr(t): print(f"\n{'='*70}\n  {t}\n{'='*70}")

def reconstruct_symmetric(A):
    A = A.tocsc()
    return A + A.T - sparse.diags(A.diagonal(), format='csc')

def parse_mapping(path):
    labels = {'UX':0,'UY':1,'UZ':2}
    nd2r = {}
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p)<3: continue
            try:
                eqn, node = int(p[0]), int(p[1])
                di = labels.get(p[2].strip(), -1)
                if di < 0: continue
                nd2r[(node,di)] = eqn-1
            except: continue
    return nd2r


# ═══════════════════════════════════════════════════════════════════
# LOAD STEP 1 DATA
# ═══════════════════════════════════════════════════════════════════
def load_step1():
    hdr("2A: LOADING STEP 1 DATA")
    d = {}
    K = reconstruct_symmetric(sparse.load_npz(os.path.join(OUT,'K_full.npz')))
    M = reconstruct_symmetric(sparse.load_npz(os.path.join(OUT,'M_full.npz')))
    d['K'], d['M'], d['n_dof'] = K, M, K.shape[0]
    print(f"  K: {K.shape}, M: {M.shape}")

    nd2r = parse_mapping(os.path.join(OUT,'Stiff_mapped.mapping'))
    d['nd2r'] = nd2r
    print(f"  {len(nd2r):,} DOFs mapped")

    for fn in ['frequencies_all.npy','freqs_full.npy']:
        fp = os.path.join(OUT,fn)
        if os.path.exists(fp):
            d['freqs_full'] = np.load(fp)
            print(f"  {len(d['freqs_full'])} modes: "
                  f"{d['freqs_full'][0]:.2f}–{d['freqs_full'][-1]:.2f} Hz")
            break

    d['tip_maps'] = {}
    for b in range(NB):
        fp = os.path.join(OUT, f'bladetip_blade{b}_nodes.npy')
        if os.path.exists(fp):
            d['tip_maps'][b] = np.load(fp)
    print(f"  {len(d['tip_maps'])} blades, "
          f"{len(d['tip_maps'].get(0,[]))} tip nodes/blade")
    return d


# ═══════════════════════════════════════════════════════════════════
# BUILD PC-CMS ROM
# ═══════════════════════════════════════════════════════════════════
def build_pccms_rom(d):
    hdr("2B: PC-CMS ROM CONSTRUCTION")
    K, M, nd2r = d['K'], d['M'], d['nd2r']
    n_dof = d['n_dof']; n_fi = CONFIG['n_fi_modes']

    # 1. Master DOFs (blade-tip ordered)
    print("  1. Master DOFs...")
    btmd = {}
    for b in range(NB):
        nodes = d['tip_maps'].get(b, np.array([]))
        dofs = sorted({nd2r[(int(nid),di)] for nid in nodes for di in range(3)
                       if (int(nid),di) in nd2r})
        btmd[b] = dofs
    ntp = min(len(btmd[b]) for b in range(NB))
    for b in range(NB): btmd[b] = btmd[b][:ntp]
    print(f"    {ntp}/blade × {NB} = {ntp*NB} master")

    master_ordered, bri = [], {}
    for b in range(NB):
        bri[b] = np.arange(b*ntp, (b+1)*ntp, dtype=int)
        master_ordered.extend(btmd[b])
    master = np.array(master_ordered, dtype=int)
    n_m = len(master)
    slave = np.setdiff1d(np.arange(n_dof), master).astype(int)

    # 2. Partition
    print("  2. Partitioning...")
    K_ss = K[np.ix_(slave,slave)].tocsc()
    K_sm = K[np.ix_(slave,master)]
    M_ss = M[np.ix_(slave,slave)].tocsc()

    # 3. Constraint modes
    print(f"  3. Constraint modes ({n_m} solves)...")
    t0 = time.time()
    lu = splu(K_ss)
    psi_c = np.zeros((len(slave), n_m), dtype=np.float64)
    batch = CONFIG['cm_batch']
    for j0 in range(0, n_m, batch):
        j1 = min(j0+batch, n_m)
        rhs = -K_sm[:, j0:j1].toarray()
        for k, col in enumerate(rhs.T):
            psi_c[:, j0+k] = lu.solve(col)
        if j1 % 500 == 0 or j1 == n_m:
            print(f"      {j1}/{n_m}")
    print(f"    {time.time()-t0:.1f}s")

    # 4. Fixed-interface modes
    print(f"  4. Computing {n_fi} FI modes...")
    t0 = time.time()
    try:
        ev_fi, phi_fi = eigsh(K_ss, k=CONFIG['n_fi_compute'], M=M_ss,
                              sigma=0.0, which='LM')
    except:
        ev_fi, phi_fi = eigsh(K_ss, k=CONFIG['n_fi_compute'], M=M_ss,
                              which='SM')
    idx = np.argsort(ev_fi)
    ev_fi = ev_fi[idx[:n_fi]]; phi_fi = phi_fi[:, idx[:n_fi]]
    freqs_fi = np.sqrt(np.abs(ev_fi))/(2*np.pi)
    for i in range(n_fi):
        nm = np.sqrt(abs(phi_fi[:,i] @ (M_ss @ phi_fi[:,i])))
        if nm > 1e-10: phi_fi[:,i] /= nm
    print(f"    FI: {freqs_fi[0]:.2f}–{freqs_fi[-1]:.2f} Hz ({time.time()-t0:.1f}s)")

    # 5. Assemble T
    print("  5. Assembling T...")
    n_rom = n_m + n_fi
    T = np.zeros((n_dof, n_rom), dtype=np.float64)
    for i, mdof in enumerate(master): T[mdof, i] = 1.0
    T[slave, :n_m] = psi_c; T[slave, n_m:] = phi_fi
    print(f"    T: {T.shape} ({n_dof:,}→{n_rom}, {n_dof//n_rom}× reduction)")

    # 6. Project
    print("  6. Projecting...")
    t0 = time.time()
    MT = M@T; KT = K@T
    M_r = 0.5*((r:=T.T@MT) + r.T)
    K_r = 0.5*((r:=T.T@KT) + r.T)
    print(f"    {time.time()-t0:.1f}s")

    eigvals_r, eigvecs_r = eigh(K_r, M_r)
    freqs_rom = np.sqrt(np.abs(eigvals_r))/(2*np.pi)

    # ══════════════════════════════════════════════════════════════
    # FIX v7.0: MODAL DAMPING (replaces Rayleigh)
    # ══════════════════════════════════════════════════════════════
    zeta = CONFIG['damping_ratio']
    omega_rom = 2 * np.pi * freqs_rom  # angular frequencies of ROM modes

    # Modal damping in ROM eigenbasis: C_modal = Φ^T C Φ = diag(2ζωk)
    # But we need C_r in the ROM coordinate system (not eigenbasis).
    # C_r = M_r · Φ · diag(2ζωk) · Φ^T · M_r  (for mass-normalised Φ)
    # Since eigvecs_r are mass-normalised: Φ^T M_r Φ = I
    # => C_r = (M_r Φ) · diag(2ζωk) · (M_r Φ)^T / ...
    # More directly: C_r = Σ_k 2ζωk · (M_r φk)(M_r φk)^T / (φk^T M_r φk)
    # But since φk are M-normalised: φk^T M_r φk = 1
    # So: C_r = Σ_k 2ζωk · M_r φk φk^T M_r
    # Actually the cleanest form: C_r = M_r · Φ · diag(2ζωk) · Φ^T · M_r
    # because M_r Φ are the "M-weighted" eigenvectors.

    # More efficient: work in eigenbasis coordinates
    # If y = Φ^T M_r x (modal coordinates), then C in modal coords is diag(2ζωk)
    # C_r = (M_r^{-1} is messy). Use the identity directly:
    # For any vector x: x^T C_r x = Σ_k 2ζωk (φk^T M_r x)^2
    # C_r = M_r Φ diag(2ζωk) Φ^T M_r  — this is correct for M-normalised Φ

    # Actually the standard result is simpler. For M-ortho eigenvectors:
    # C_r = inv(Φ^T) diag(2ζωk) inv(Φ)
    # and since Φ^T M_r Φ = I => inv(Φ) = Φ^T M_r, inv(Φ^T) = M_r Φ
    # So C_r = M_r Φ diag(2ζωk) Φ^T M_r

    MrPhi = M_r @ eigvecs_r  # (n_rom, n_rom)
    C_modal_diag = 2.0 * zeta * omega_rom  # (n_rom,)
    C_r = MrPhi @ np.diag(C_modal_diag) @ MrPhi.T
    C_r = 0.5 * (C_r + C_r.T)  # ensure symmetry

    # Rayleigh coefficients — saved for REFERENCE ONLY (not used by Steps 4/5)
    f1 = freqs_rom[0]; w1 = 2*np.pi*f1
    idx2 = next((i for i in range(1, len(freqs_rom)) if freqs_rom[i] > 2*f1),
                len(freqs_rom)-1)
    w2 = 2*np.pi*freqs_rom[idx2]
    A = np.array([[1/(2*w1), w1/2], [1/(2*w2), w2/2]])
    alpha, beta = np.linalg.solve(A, [zeta, zeta])
    print(f"    Rayleigh (reference only): α={alpha:.4e}, β={beta:.4e}")

    # Mistuning damping coefficient
    # For mistuned system: C_mis = C_sec + β_mis · (K_mis - K_sec)
    # β_mis chosen so that a pure stiffness perturbation δK produces
    # the correct damping perturbation δC = β_mis · δK
    # From Rayleigh: δC ≈ β · δK (mass is tuned, so α·δM = 0)
    # But we want exact modal damping, so we use:
    #   β_mis = ζ / (π · f_ref)
    # where f_ref is the reference frequency (center of 1B band)
    f_ref = np.mean(freqs_rom[:36])  # mean of 1B cluster
    beta_mis = zeta / (np.pi * f_ref)
    print(f"    Modal damping: ζ={zeta} for ALL {len(freqs_rom)} modes")
    print(f"    β_mis = ζ/(π·f_ref) = {beta_mis:.6e} (f_ref={f_ref:.2f} Hz)")

    # ── Verify: every mode gets exact ζ ──
    print(f"    Damping ratio verification (modal damping, all mode groups):")
    # Check via eigenvalue problem: if C_r gives exact modal damping,
    # then Φ^T C_r Φ should be diag(2ζωk)
    C_modal_check = eigvecs_r.T @ C_r @ eigvecs_r
    for i in [0, 1, 35, 36, 40, 49, min(len(freqs_rom)-1, 71)]:
        if i >= len(freqs_rom): continue
        wi = 2 * np.pi * freqs_rom[i]
        # From modal damping matrix: ζ_i = C_modal_check[i,i] / (2·ωi)
        zeta_i = C_modal_check[i, i] / (2 * wi) if wi > 0 else 0
        # Compare with Rayleigh (what v6.1 gave)
        zeta_rayleigh = alpha / (2 * wi) + beta * wi / 2
        label = "1B" if i < 36 else "HF"
        print(f"      Mode {i:3d} ({label}): f={freqs_rom[i]:8.2f} Hz, "
              f"ζ_modal={zeta_i:.6f}, ζ_rayleigh={zeta_rayleigh:.6f} "
              f"(target={zeta:.6f})")

    # Off-diagonal check
    offdiag = C_modal_check - np.diag(np.diag(C_modal_check))
    offdiag_norm = np.linalg.norm(offdiag) / np.linalg.norm(C_modal_check)
    print(f"    Off-diagonal coupling: {offdiag_norm:.6e} "
          f"({'✓ negligible' if offdiag_norm < 1e-10 else '⚠ non-zero'})")

    # Eigenvalue validation
    hdr("2C: EIGENVALUE VALIDATION")
    ff = d['freqs_full']; nc = min(len(ff), len(freqs_rom), 50)
    errs = np.abs(freqs_rom[:nc]-ff[:nc])/ff[:nc]*100
    for i in range(0, nc, max(1,nc//10)):
        print(f"  {i+1:4d}  full={ff[i]:10.2f}  ROM={freqs_rom[i]:10.2f}  "
              f"err={errs[i]:.4f}%")
    print(f"\n  Mean: {errs.mean():.4f}%, Max: {errs.max():.4f}%")

    d.update({'T':T, 'M_r':M_r, 'K_r':K_r, 'C_r':C_r,
              'freqs_rom':freqs_rom, 'master_dofs':master, 'slave_dofs':slave,
              'n_rom':n_rom, 'n_master':n_m, 'n_fi':n_fi,
              'ntp':ntp, 'alpha':alpha, 'beta':beta, 'beta_mis':beta_mis,
              'btmd':btmd, 'bri':bri, 'eigvecs_rom':eigvecs_r})
    return d


# ═══════════════════════════════════════════════════════════════════
# SECONDARY EIGENBASIS
# ═══════════════════════════════════════════════════════════════════
def build_secondary_basis(d):
    hdr("2D: SECONDARY EIGENBASIS")
    n_sec = CONFIG['n_sec']
    K_r, M_r = d['K_r'], d['M_r']
    zeta = CONFIG['damping_ratio']

    print(f"  Computing {n_sec} eigenmodes of (K_r, M_r)...")
    t0 = time.time()
    eigvals, Phi = eigh(K_r, M_r, subset_by_index=[0, n_sec-1])
    freqs = np.sqrt(np.abs(eigvals)) / (2*np.pi)
    print(f"  Done in {time.time()-t0:.1f}s")
    print(f"  Freq range: {freqs[0]:.2f}–{freqs[-1]:.2f} Hz")
    print(f"  1B cluster: {np.sum(freqs < 700)} modes below 700 Hz")

    # Mass-normalise
    for k in range(n_sec):
        nm = np.sqrt(abs(Phi[:,k] @ (M_r @ Phi[:,k])))
        if nm > 1e-10: Phi[:,k] /= nm

    # T_full2sec = T @ Phi_sec
    print("  Computing T_full2sec = T_sparse @ Phi_sec ...")
    t0 = time.time()
    T_sp = sparse.csr_matrix(d['T'])
    T_f2s = T_sp.dot(Phi)
    print(f"  T_full2sec: {T_f2s.shape}, {T_f2s.nbytes/1e6:.1f} MB, {time.time()-t0:.1f}s")

    # Column norms
    col_norms = np.array([np.linalg.norm(T_f2s[:,k]) for k in range(n_sec)])
    print(f"  T_f2s column norms: min={col_norms.min():.2f}, "
          f"max={col_norms.max():.2f}, mean={col_norms.mean():.2f}")
    print(f"  ★ q_sec=1e-4 → physical displacement ≈ {1e-4*col_norms[0]:.4f} m "
          f"= {1e-4*col_norms[0]*1000:.2f} mm")

    # K_sec, M_sec in secondary basis
    K_sec = np.diag(np.diag(Phi.T @ K_r @ Phi))
    M_sec = np.eye(n_sec)

    # ══════════════════════════════════════════════════════════════
    # FIX v7.0: MODAL DAMPING in secondary eigenbasis
    # ══════════════════════════════════════════════════════════════
    # Since Phi_sec are mass-normalised eigenvectors of (K_r, M_r),
    # and K_sec = diag(ωk²), and M_sec = I, the modal damping matrix is:
    #   C_sec = diag(2·ζ·ωk)
    # This gives EXACT ζ = 0.002 for every mode.
    omega_sec = 2 * np.pi * freqs
    C_sec = np.diag(2.0 * zeta * omega_sec)

    # Verify: compare with Rayleigh C_sec (what v6.1 produced)
    alpha, beta = d['alpha'], d['beta']
    C_sec_rayleigh = alpha * M_sec + beta * K_sec
    print(f"\n  Modal damping verification in secondary basis:")
    print(f"  {'Mode':>6} {'Freq(Hz)':>10} {'ζ_modal':>10} {'ζ_rayleigh':>12} {'Error%':>10}")
    for k in [0, 17, 35, 36, 40, 45, 49]:
        if k >= n_sec: continue
        wk = omega_sec[k]
        zeta_modal = C_sec[k,k] / (2 * wk) if wk > 0 else 0
        zeta_rayl  = C_sec_rayleigh[k,k] / (2 * wk) if wk > 0 else 0
        err = abs(zeta_rayl - zeta) / zeta * 100
        label = "1B" if k < 36 else "HF"
        print(f"  {k:4d}({label}) {freqs[k]:10.2f} {zeta_modal:10.6f} "
              f"{zeta_rayl:12.6f} {err:10.4f}%")

    # Show worst-case Rayleigh error (demonstrates why modal damping is needed)
    zeta_rayl_all = np.array([C_sec_rayleigh[k,k] / (2 * omega_sec[k])
                              if omega_sec[k] > 0 else 0 for k in range(n_sec)])
    worst_idx = np.argmax(np.abs(zeta_rayl_all - zeta))
    print(f"\n  Worst Rayleigh error: mode {worst_idx} "
          f"(f={freqs[worst_idx]:.2f} Hz), "
          f"ζ_rayleigh={zeta_rayl_all[worst_idx]:.6f} vs target {zeta:.6f} "
          f"({abs(zeta_rayl_all[worst_idx]-zeta)/zeta*100:.2f}% error)")
    print(f"  Modal damping: ALL modes have ζ = {zeta:.6f} exactly ✓")

    d.update({
        'Phi_sec': Phi, 'freqs_sec': freqs,
        'T_full2sec': T_f2s, 'T_f2s_col_norms': col_norms,
        'K_sec': K_sec, 'M_sec': M_sec, 'C_sec': C_sec,
        'n_sec': n_sec,
    })
    return d


# ═══════════════════════════════════════════════════════════════════
# SAVE
# ═══════════════════════════════════════════════════════════════════
def save_rom(d):
    hdr("2E: SAVING")
    for name, arr in [('M_r',d['M_r']),('K_r',d['K_r']),('C_r',d['C_r']),
                       ('freqs_rom',d['freqs_rom']),
                       ('master_dofs',d['master_dofs']),
                       ('slave_dofs',d['slave_dofs']),
                       ('Phi_sec',d['Phi_sec']),('freqs_sec',d['freqs_sec']),
                       ('T_full2sec',d['T_full2sec']),
                       ('K_sec',d['K_sec']),('M_sec',d['M_sec']),('C_sec',d['C_sec']),
                       ('T_f2s_col_norms',d['T_f2s_col_norms'])]:
        np.save(os.path.join(OUT, f'{name}.npy'), arr)

    # Rayleigh damping coefficients — REFERENCE ONLY
    np.save(os.path.join(OUT, 'damping_alpha.npy'), np.float64(d['alpha']))
    np.save(os.path.join(OUT, 'damping_beta.npy'), np.float64(d['beta']))
    print(f"  Saved damping_alpha.npy = {d['alpha']:.6e} (reference only)")
    print(f"  Saved damping_beta.npy  = {d['beta']:.6e} (reference only)")

    # NEW: Modal damping parameters — USED BY STEPS 4 AND 5
    np.save(os.path.join(OUT, 'damping_beta_mis.npy'), np.float64(d['beta_mis']))
    np.save(os.path.join(OUT, 'damping_zeta.npy'), np.float64(CONFIG['damping_ratio']))
    print(f"  Saved damping_beta_mis.npy = {d['beta_mis']:.6e} (for mistuning)")
    print(f"  Saved damping_zeta.npy     = {CONFIG['damping_ratio']:.6f}")

    sparse.save_npz(os.path.join(OUT,'T_pccms.npz'), sparse.csr_matrix(d['T']))
    np.savez(os.path.join(OUT,'blade_rom_indices.npz'),
             **{f'blade_{b}': d['bri'][b] for b in range(NB)})
    np.savez(os.path.join(OUT,'blade_rom_indices_step4.npz'),
             **{f'blade_{b}': d['bri'][b] for b in range(NB)})
    np.savez(os.path.join(OUT,'blade_tip_matrix_dofs.npz'),
             **{f'blade_{b}': np.array(d['btmd'][b]) for b in range(NB)})

    manifest = {
        'n_dof': int(d['n_dof']), 'n_rom': int(d['n_rom']),
        'n_master': int(d['n_master']), 'n_fi': int(d['n_fi']),
        'n_sec': int(d['n_sec']), 'n_blades': NB,
        'freq_range_hz': [float(d['freqs_rom'][0]), float(d['freqs_rom'][-1])],
        'sec_freq_range_hz': [float(d['freqs_sec'][0]), float(d['freqs_sec'][-1])],
        'T_f2s_col_norm_mean': float(d['T_f2s_col_norms'].mean()),
        'damping_alpha': float(d['alpha']),
        'damping_beta': float(d['beta']),
        'damping_beta_mis': float(d['beta_mis']),
        'damping_ratio_target': float(CONFIG['damping_ratio']),
        'damping_model': 'modal',  # CHANGED from 'rayleigh'
        'damping_note': 'C_sec=diag(2*zeta*omega_k), C_mis=C_sec+beta_mis*(K_mis-K_sec)',
    }
    with open(os.path.join(OUT, 'rom_manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)
    print("  All saved.")


if __name__ == '__main__':
    hdr("STEP 2 v7.0: PC-CMS ROM + SECONDARY BASIS (MODAL DAMPING)")
    d = load_step1()
    d = build_pccms_rom(d)
    d = build_secondary_basis(d)
    save_rom(d)
    hdr("DONE")
    print(f"  {d['n_dof']:,} → {d['n_rom']} → {d['n_sec']} DOFs")
    print(f"  Freq err: mean={np.abs(d['freqs_rom'][:50]-d['freqs_full'][:50]).mean()/d['freqs_full'][:50].mean()*100:.4f}%")
    print(f"  Damping: MODAL (ζ={CONFIG['damping_ratio']} for ALL modes)")
    print(f"  β_mis = {d['beta_mis']:.6e}")
    print(f"  Rayleigh α={d['alpha']:.6e}, β={d['beta']:.6e} (reference only)")
    print(f"\nNEXT: python step3_v6.py  (rerun — C_sec changed in bundle)")