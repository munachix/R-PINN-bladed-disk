# -*- coding: utf-8 -*-
"""Definitive test of the suppressed-veering hypothesis: build a genuine,
non-diagonal mistuned K_sec for pattern 103 by projecting the full-order
mistuned K_full (extracted via extract_mistuned_Kfull_pattern103.py) into
the SAME Craig-Bampton/CMS reduced coordinate system as the paper's own
tuned K_sec, using step2.py's own build_pccms_rom() -- not the naive/wrong
T_f2s sandwich from the earlier retracted attempt.

step2.py's own K_sec is diagonal by explicit construction (K_sec =
diag(diag(Phi.T @ K_r @ Phi))) because Phi are eigenvectors of the TUNED
(K_r, M_r) -- that diagonalization is exact there, up to numerical noise.
Projecting the MISTUNED K_r into the SAME (tuned) Phi basis has no such
guarantee: Phi_tuned.T @ K_r_mistuned @ Phi_tuned should show real
off-diagonal content if cross-mode veering matters, and this uses the
project's own validated reduction method to get it, not an assumption
about how T_f2s relates to K_full.
"""
import os, sys, time
sys.path.insert(0, r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision")
import numpy as np
from scipy import sparse
import step2 as S2

PATTERN_ID = int(sys.argv[1])
LOG_FILE = os.path.join(os.path.dirname(__file__), f"cms_offdiag_test_p{PATTERN_ID}_log.txt")


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    log("=" * 70)
    log("CMS-BASED OFF-DIAGONAL MISTUNING TEST (pattern 103)")
    log("=" * 70)

    OUT = S2.CONFIG['output_dir']

    log("Loading Step 1 data + building TUNED CMS reduction (T, K_r, M_r)...")
    d = S2.load_step1()
    t0 = time.time()
    d = S2.build_pccms_rom(d)
    log(f"tuned build_pccms_rom done in {time.time()-t0:.1f}s")
    T_tuned = d['T']
    K_r_tuned = d['K_r']

    # Cross-check against the already-saved freqs_sec.npy / Phi_sec.npy
    d = S2.build_secondary_basis(d)
    freqs_sec_fresh = d['freqs_sec']
    Phi_sec_fresh = d['Phi_sec']
    freqs_sec_saved = np.load(os.path.join(OUT, 'freqs_sec.npy'))
    rel_err = np.max(np.abs(freqs_sec_fresh[:50] - freqs_sec_saved[:50]) / freqs_sec_saved[:50])
    log(f"VERIFY: fresh vs saved freqs_sec max rel err = {rel_err:.3e} (should be ~0)")
    if rel_err > 1e-4:
        log("ABORT: fresh CMS reduction does not reproduce the saved secondary basis. "
            "Do not trust anything downstream.")
        return

    log("Loading mistuned K_full/M_full (pattern 103, all 36 blades)...")
    # BUG FIX: mm.stiff()/mm.mass() (and the on-disk K_full.npz/M_full.npz)
    # store only half the symmetric matrix -- step2.py's own load_step1()
    # always applies reconstruct_symmetric() before use. The first pass of
    # this script skipped that, silently using a half-populated matrix in
    # the T^T K T projection, which produced a nonsensical eigenvalue
    # (df/f = 63886%). Verified the fix is needed: the earlier same-format
    # comparison (raw vs raw) matched exactly, which just confirms BOTH
    # sides were stored the same (half) way, not that either was complete.
    K_mis_full = S2.reconstruct_symmetric(sparse.load_npz(os.path.join(OUT, f'K_full_mistuned_pattern{PATTERN_ID}.npz')))
    M_mis_full = S2.reconstruct_symmetric(sparse.load_npz(os.path.join(OUT, f'M_full_mistuned_pattern{PATTERN_ID}.npz')))

    log("Projecting mistuned K_full/M_full into the TUNED CMS coordinates: "
        "X_r_mistuned = T_tuned^T @ X_mistuned_full @ T_tuned ...")
    t0 = time.time()
    K_r_mistuned = T_tuned.T @ (K_mis_full @ T_tuned)
    K_r_mistuned = 0.5 * (K_r_mistuned + K_r_mistuned.T)
    M_r_mistuned = T_tuned.T @ (M_mis_full @ T_tuned)
    M_r_mistuned = 0.5 * (M_r_mistuned + M_r_mistuned.T)
    log(f"done in {time.time()-t0:.1f}s")

    log("Projecting into the secondary (50-mode) basis WITHOUT diagonalizing: "
        "K_sec_mistuned_full = Phi_tuned^T @ K_r_mistuned @ Phi_tuned ...")
    K_sec_mistuned_full = Phi_sec_fresh.T @ (K_r_mistuned @ Phi_sec_fresh)
    K_sec_mistuned_full = 0.5 * (K_sec_mistuned_full + K_sec_mistuned_full.T)
    M_sec_mistuned_full = Phi_sec_fresh.T @ (M_r_mistuned @ Phi_sec_fresh)
    M_sec_mistuned_full = 0.5 * (M_sec_mistuned_full + M_sec_mistuned_full.T)

    diag_part = np.diag(np.diag(K_sec_mistuned_full))
    offdiag_part = K_sec_mistuned_full - diag_part
    diag_norm = np.linalg.norm(diag_part)
    offdiag_norm = np.linalg.norm(offdiag_part)
    log(f"K_sec_mistuned_full: ||diag||={diag_norm:.4e}  ||off-diag||={offdiag_norm:.4e}  "
        f"ratio off/diag={offdiag_norm/diag_norm:.4f}")

    # Compare to the CURRENT diagonal-only energy-fraction mistuned prediction
    # for this same pattern (already validated in REVISION_PLAN's Point-1 table).
    K_sec_tuned = np.diag(np.diag(Phi_sec_fresh.T @ K_r_tuned @ Phi_sec_fresh))
    dK_new = K_sec_mistuned_full - K_sec_tuned
    log(f"mode-35 (idx 35) row of dK_new: diag={dK_new[35,35]:.4e}")
    top_coupled = np.argsort(-np.abs(dK_new[35, :]))[:8]
    log(f"mode-35's strongest off-diagonal couplings (mode idx: dK value): "
        + ", ".join(f"{j}:{dK_new[35,j]:.3e}" for j in top_coupled if j != 35))

    np.save(os.path.join(OUT, f'K_sec_mistuned_pattern{PATTERN_ID}_full_offdiag.npy'), K_sec_mistuned_full)
    np.save(os.path.join(OUT, f'M_sec_mistuned_pattern{PATTERN_ID}_full_offdiag.npy'), M_sec_mistuned_full)
    log(f"saved K_sec_mistuned_pattern{PATTERN_ID}_full_offdiag.npy, "
        f"M_sec_mistuned_pattern{PATTERN_ID}_full_offdiag.npy")

    # ── Genuine Delta f/f prediction using this off-diagonal-aware mistuned
    # ROM, MAC-tracked against the tuned mode-35 shape (e_35 in this basis,
    # same convention as the earlier eigenvalue-based ROM comparison) ──
    log("Computing MAC-tracked mode-35 frequency shift from the new "
        "off-diagonal-aware mistuned (K_sec, M_sec)...")
    from scipy.linalg import eigh as dense_eigh
    mode = 35
    f_lin = float(freqs_sec_fresh[mode])
    e35 = np.zeros(50); e35[mode] = 1.0

    for u in [0.0006, 0.0012, 0.0019]:
        # linear-only prediction (no cubic term) -- matches how the FE-side
        # Delta f/f was extracted at u/t=0 in the earlier ROM comparison;
        # the cubic contribution at these amplitudes was already shown to be
        # a small addition on top of the dominant linear mistuning shift.
        ev, evec = dense_eigh(K_sec_mistuned_full, M_sec_mistuned_full)
        f_all = np.sqrt(np.abs(ev)) / (2 * np.pi)
        Me35 = M_sec_mistuned_full @ e35
        num = (evec.T @ Me35) ** 2
        den = (e35 @ Me35) * np.einsum('ij,ij->j', evec, M_sec_mistuned_full @ evec)
        mac = num / den
        idx = int(np.argmax(mac))
        df = (f_all[idx] - f_lin) / f_lin * 100
        log(f"u/t={u:.4f} (linear-only, off-diagonal-aware ROM): "
            f"MAC-best idx={idx} f={f_all[idx]:.4f} Hz MAC={mac[idx]:.4f} df/f={df:.4f}%")
        break  # linear-only result is amplitude-independent; report once

    log("DONE")


if __name__ == "__main__":
    main()
