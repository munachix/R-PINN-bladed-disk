# -*- coding: utf-8 -*-
"""Extract the genuine full-order mistuned K_full/M_full for pattern 103
(all 36 blades scaled per the linearized (3*delta,delta) convention,
matching point1_mistuned_backbone.py exactly), in the SAME ANSYS session
as a fresh baseline extraction -- verified against the original K_full.npz
before trusting anything -- so this can be fed into step2.py's own
Craig-Bampton/CMS reduction to get a genuinely-derived, non-diagonal
mistuned K_sec with real cross-mode coupling (the load_pccms_rom pipeline
zeroes K_sec's off-diagonal only because it's built from the TUNED
system's own eigenvectors, where that's mathematically exact; projecting
the MISTUNED K_r into the TUNED Phi basis has no such guarantee and
should show real off-diagonal content if cross-mode coupling matters).
"""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from scipy import sparse
import fe_validation as fv

ROM_DIR = fv.ROM_DIR
LOG_FILE = os.path.join(os.path.dirname(__file__), "extract_mistuned_Kfull_log.txt")


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def extract_KM(mapdl, n_modes=72):
    mapdl.slashsolu()
    mapdl.antype('MODAL')
    mapdl.modopt('LANB', n_modes)
    t0 = time.time()
    mapdl.solve()
    mapdl.finish()
    t_solve = time.time() - t0
    mm = mapdl.math
    K = sparse.csr_matrix(mm.stiff().asarray(dtype=np.float64))
    M = sparse.csr_matrix(mm.mass().asarray(dtype=np.float64))
    return K, M, t_solve


def main():
    log("=" * 70)
    log("EXTRACT MISTUNED K_full/M_full FOR PATTERN 103 (all 36 blades)")
    log("=" * 70)

    K_full_orig = sparse.load_npz(os.path.join(ROM_DIR, 'K_full.npz')).tocsr()
    M_full_orig = sparse.load_npz(os.path.join(ROM_DIR, 'M_full.npz')).tocsr()
    log(f"original K_full/M_full: {K_full_orig.shape}")

    blade_node_lists = []
    for b in range(36):
        p = os.path.join(ROM_DIR, f'blade_blade{b}_nodes.npy')
        blade_node_lists.append(np.load(p))
    log(f"loaded {len(blade_node_lists)} blade node lists")

    import h5py
    with h5py.File(os.path.join(ROM_DIR, 'step4', 'step4_rpinn_dataset.h5'), 'r') as f:
        delta = f['mistuning']['patterns'][103]
    log(f"pattern 103 delta stats: min={delta.min():.4f} max={delta.max():.4f} "
        f"n_nonzero={(np.abs(delta) > 1e-9).sum()}")

    from ansys.mapdl.core import launch_mapdl
    mapdl = launch_mapdl(nproc=6, override=True, additional_switches='-smp', start_timeout=180)
    log(f"MAPDL {mapdl.version} launched.")

    try:
        mapdl.clear()
        mapdl.prep7()
        for cand in ["ds.dat", "file.dat", "file.inp"]:
            p = os.path.join(fv.MECH_DIR, cand)
            if os.path.exists(p):
                mapdl.input(p)
                break
        mapdl.prep7()
        mapdl.allsel()

        log("--- baseline (no perturbation) extraction, verifying vs K_full.npz ---")
        K_base, M_base, t_base = extract_KM(mapdl, n_modes=72)
        log(f"baseline extracted in {t_base:.1f}s, shape={K_base.shape}")

        if K_base.shape != K_full_orig.shape:
            raise RuntimeError(f"shape mismatch: fresh {K_base.shape} vs original {K_full_orig.shape}")
        diff = (K_base - K_full_orig)
        rel_fro = float(np.sqrt((diff.multiply(diff)).sum()) / np.sqrt((K_full_orig.multiply(K_full_orig)).sum()))
        log(f"VERIFY: ||K_fresh - K_original||_F / ||K_original||_F = {rel_fro:.3e}  "
            f"(should be ~0 if DOF ordering matches)")
        if rel_fro > 1e-6:
            log("ABORT: fresh baseline does NOT match the original K_full.npz -- "
                "DOF ordering is not reproducible across sessions. Do not trust "
                "anything downstream of this.")
            return

        log("--- baseline VERIFIED. Applying pattern-103 mistuning (all 36 blades) ---")
        prep_file = os.path.join(ROM_DIR, "_mistune103_all36_prep.inp")
        BASE_MAT_ID = 1
        K_SCALE, M_SCALE = 3.0, 1.0
        lines = []
        for b, db in enumerate(delta):
            if abs(db) < 1e-9:
                continue
            new_mat = 1000 + b
            ex_scale = 1.0 + K_SCALE * db
            dens_scale = 1.0 + M_SCALE * db
            new_ex = 96000000000.0 * ex_scale
            new_dens = 4620.0 * dens_scale
            lines.append(f"MPCOPY,ALL,{BASE_MAT_ID},{new_mat}")
            lines.append(f"MP,EX,{new_mat},{new_ex:.6e}")
            lines.append(f"MP,DENS,{new_mat},{new_dens:.6e}")
            nodes = blade_node_lists[b]
            lines.append("NSEL,NONE")
            lines.extend(fv.nsel_lines_for_nodes(nodes, additive=True))
            lines.append("ESLN,S,0")
            lines.append(f"EMODIF,ALL,MAT,{new_mat}")
        lines.append("ALLSEL,ALL")
        with open(prep_file, "w") as f:
            f.write("\n".join(lines) + "\n")

        mapdl.prep7()
        mapdl.input(prep_file)
        n_sel = int(mapdl.get_value('ELEM', '', 'COUNT'))
        log(f"VERIFY: {n_sel} elements reassigned across 36 blades ({n_sel/36:.1f} elem/blade avg)")
        mapdl.allsel()

        log("--- mistuned extraction ---")
        K_mis, M_mis, t_mis = extract_KM(mapdl, n_modes=72)
        log(f"mistuned extracted in {t_mis:.1f}s, shape={K_mis.shape}")

        # sanity: number of changed stiffness diagonal DOFs should be
        # localized (a modest fraction of the model), not everything.
        diff_diag = np.abs(K_mis.diagonal() - K_base.diagonal())
        n_changed = int(np.sum(diff_diag > 1e-6 * np.abs(K_base.diagonal())))
        log(f"same-session sanity: {n_changed} / {K_base.shape[0]} diagonal DOFs changed by mistuning")

        sparse.save_npz(os.path.join(ROM_DIR, 'K_full_mistuned_pattern103.npz'), K_mis)
        sparse.save_npz(os.path.join(ROM_DIR, 'M_full_mistuned_pattern103.npz'), M_mis)
        log("saved K_full_mistuned_pattern103.npz, M_full_mistuned_pattern103.npz")
    finally:
        try:
            mapdl.exit()
        except Exception:
            pass
        log("MAPDL closed.")
    log("DONE")


if __name__ == "__main__":
    main()
