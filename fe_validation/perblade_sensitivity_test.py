# -*- coding: utf-8 -*-
"""Root-cause test for the 36-45% ROM-vs-FE mistuning gap.

Step4.build_per_blade_sensitivities's own docstring says it directly:
"Off-diagonal cross-mode coupling is zero because K_sec and M_sec are
diagonal in the secondary basis. This suppresses veering, but for
cluster-spread and mistuned FRF behaviour it is the dominant effect."
Confirmed by direct code read: dKb[b] = kS * outer(w,w) * K_sec is an
elementwise (Hadamard) product against the diagonal K_sec, so dKb[b] is
PROVABLY exactly diagonal for every blade -- the ROM's per-blade mistuning
sensitivity structurally cannot produce cross-mode (veering) coupling.

This script tests whether that's really the dominant cause of the gap
found in point1_mistuned_backbone.py, by extracting a REAL full-order
per-blade stiffness sensitivity (finite difference on K_full itself, via
a minimal-mode modal extraction to assemble+read K/M off the perturbed
model) for ONE blade, projecting it into the secondary basis, and checking
how much off-diagonal (cross-mode, i.e. veering) content it has relative
to the energy-fraction proxy's exactly-zero off-diagonal.
"""
import numpy as np
import os
import time
import sys

sys.path.insert(0, os.path.dirname(__file__))
import fe_validation as fv

ROM_DIR = fv.ROM_DIR
LOG_FILE = os.path.join(os.path.dirname(__file__), "perblade_sensitivity_test_log.txt")


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _extract_KM(mapdl, n_modes_probe=2):
    mapdl.slashsolu()
    mapdl.antype('MODAL')
    mapdl.modopt('LANB', n_modes_probe)
    t0 = time.time()
    mapdl.solve()
    mapdl.finish()
    t_solve = time.time() - t0
    mm = mapdl.math
    from scipy import sparse
    K = sparse.csr_matrix(mm.stiff().asarray(dtype=np.float64))
    M = sparse.csr_matrix(mm.mass().asarray(dtype=np.float64))
    return K, M, t_solve


def extract_K_full_baseline_and_perturbed(mapdl, blade_nodes, delta_b, n_modes_probe=2):
    """Extract BOTH the unperturbed baseline and the perturbed (blade
    `blade_nodes` scaled per the same (1+3*delta, 1+delta) convention as
    point1_mistuned_backbone.py) stiffness/mass matrices IN THE SAME MAPDL
    SESSION, back to back, with no /CLEAR or model reload in between.

    This matters: an earlier version diffed a freshly-extracted K against
    the OLD K_full.npz from Step 1's original (separate) session, and got
    a finite-difference sensitivity ~55,000x larger than the energy-
    fraction proxy -- implausibly large for a single-blade perturbation
    affecting <1% of the model's DOFs. The likely cause is that ANSYS's
    equation numbering is not guaranteed identical across separate model
    loads/sessions (even with identical topology), so subtracting two
    matrices extracted in different sessions is close to subtracting two
    UNRELATED orderings, not a clean finite difference. Extracting both
    from the same session eliminates that risk by construction.
    """
    mapdl.clear()
    mapdl.prep7()
    for cand in ["ds.dat", "file.dat", "file.inp"]:
        p = os.path.join(fv.MECH_DIR, cand)
        if os.path.exists(p):
            mapdl.input(p)
            break
    mapdl.prep7()
    mapdl.allsel()

    K_base, M_base, t_base = _extract_KM(mapdl, n_modes_probe)
    log(f"  baseline K/M extracted in {t_base:.1f}s")

    ex_scale = 1.0 + 3.0 * delta_b
    dens_scale = 1.0 + 1.0 * delta_b
    new_ex = 96000000000.0 * ex_scale
    new_dens = 4620.0 * dens_scale
    new_mat = 1001

    mapdl.prep7()
    mapdl.run(f"MPCOPY,ALL,1,{new_mat}")
    mapdl.run(f"MP,EX,{new_mat},{new_ex:.6e}")
    mapdl.run(f"MP,DENS,{new_mat},{new_dens:.6e}")
    mapdl.run("NSEL,NONE")
    for line in fv.nsel_lines_for_nodes(blade_nodes, additive=True):
        mapdl.run(line)
    mapdl.run("ESLN,S,0")
    n_sel = int(mapdl.get_value('ELEM', '', 'COUNT'))
    mapdl.run(f"EMODIF,ALL,MAT,{new_mat}")
    mapdl.run("ALLSEL,ALL")
    log(f"  reassigned {n_sel} elements to perturbed material {new_mat}")

    K_pert, M_pert, t_pert = _extract_KM(mapdl, n_modes_probe)
    log(f"  perturbed K/M extracted in {t_pert:.1f}s")

    # sanity: matrix sizes and a distant, definitely-untouched DOF's
    # diagonal entry should match EXACTLY between baseline and perturbed
    # (same session -> same ordering -> only blade-0-adjacent entries
    # should differ at all).
    if K_base.shape != K_pert.shape:
        raise RuntimeError(f"shape mismatch within the SAME session: {K_base.shape} vs {K_pert.shape}")
    diff_diag = np.abs(K_pert.diagonal() - K_base.diagonal())
    n_changed = int(np.sum(diff_diag > 1e-6 * np.abs(K_base.diagonal())))
    log(f"  same-session sanity: {n_changed} / {K_base.shape[0]} diagonal DOFs changed "
        f"(expect a small number, localized to blade 0's own DOFs -- not thousands)")

    return K_base, K_pert, n_sel


def main():
    log("=" * 70)
    log("PER-BLADE SENSITIVITY ROOT-CAUSE TEST")
    log("=" * 70)

    T_f2s = np.load(os.path.join(ROM_DIR, 'T_full2sec.npy'))
    K_sec = np.load(os.path.join(ROM_DIR, 'K_sec.npy'))
    blade0_nodes = np.load(os.path.join(ROM_DIR, 'blade_blade0_nodes.npy'))
    log(f"T_f2s: {T_f2s.shape}, blade0 nodes: {len(blade0_nodes)}")

    from ansys.mapdl.core import launch_mapdl
    mapdl = launch_mapdl(nproc=6, override=True, additional_switches='-smp', start_timeout=180)
    log(f"MAPDL {mapdl.version} launched.")

    delta_b = 0.04  # matches pattern 103's typical perturbation scale
    try:
        K_base, K_pert, n_sel = extract_K_full_baseline_and_perturbed(
            mapdl, blade0_nodes, delta_b, n_modes_probe=2)

        dK_full = (K_pert - K_base) / delta_b  # finite-difference dK/ddelta_b, same-session
        dK_b_sec_fd = T_f2s.T @ (dK_full @ T_f2s)
        dK_b_sec_fd = np.asarray(dK_b_sec_fd)

        diag_fd = np.diag(dK_b_sec_fd)
        offdiag_fd_norm = np.linalg.norm(dK_b_sec_fd - np.diag(diag_fd))
        diag_norm = np.linalg.norm(diag_fd)
        log(f"FD dK_b_sec (blade 0, same-session): ||diag||={diag_norm:.4e}  "
            f"||off-diag||={offdiag_fd_norm:.4e}  ratio off/diag={offdiag_fd_norm/diag_norm:.4f}")
        log(f"mode-35 FD diagonal dK_b_sec[35,35]={dK_b_sec_fd[35,35]:.4e}")

        # compare to the energy-fraction proxy for blade 0
        import sys as _s
        _s.path.insert(0, r"C:\Users\Ronin\PycharmProjects\Bladed Disk\New folder\R-PINN_Revision")
        import Step4 as S4
        d = S4.load_all_step_data()
        dKb_proxy, dMb_proxy = S4.build_per_blade_sensitivities(d)
        proxy_b0 = dKb_proxy[0]
        proxy_diag_norm = np.linalg.norm(np.diag(proxy_b0))
        log(f"energy-fraction proxy (blade 0): ||diag||={proxy_diag_norm:.4e}  "
            f"diag[35,35]={proxy_b0[35,35]:.4e}  (off-diag is exactly 0 by construction)")
        log(f"ratio FD-diag/proxy-diag (mode 35) = {dK_b_sec_fd[35,35]/proxy_b0[35,35]:.4f}")

        np.save(os.path.join(os.path.dirname(__file__), 'dK_b0_sec_fd.npy'), dK_b_sec_fd)
        log("saved dK_b0_sec_fd.npy")
    finally:
        try:
            mapdl.exit()
        except Exception:
            pass
        log("MAPDL closed.")
    log("DONE")


if __name__ == "__main__":
    main()
