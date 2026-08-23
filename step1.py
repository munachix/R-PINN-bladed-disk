"""
STEP 1 v6: ANSYS Data Extraction + Geometry + FI Stiffness Perturbations
=========================================================================
Extracts ALL data needed by subsequent steps from a full-disk bladed-disk
ANSYS model via PyMAPDL.

Outputs (to output_dir):
  K_full.npz, M_full.npz          — sparse global stiffness/mass
  node_ids.npy, node_coordinates.npy
  ns_*_nodes.npy, ns_*_coords.npy — named selection data
  *_per_blade_map.npy              — blade-replicated node maps
  Stiff_mapped.mapping/.hb        — DOF equation mapping
  dof_mapping.npy, master_dofs.npy, slave_dofs.npy
  frequencies_all.npy, Phi_all_modes.npy
  blade_geometry.json              — measured blade thickness, radii
  tangent_stiffness_diffs.npz      — FI ∂K tangent diffs (if computed)
  cubic_stiffness_diffs.npz        — FI ∂²K cubic diffs (if computed)

Author: PINN-GMLD Framework — v6
Date:   March 2026
"""

import numpy as np, os, shutil, json, time
from pathlib import Path
from scipy import sparse
from scipy.sparse import csc_matrix
from scipy.spatial import cKDTree

# ═══════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════
CONFIG = {
    # Override via env vars (e.g. RPINN_PROJECT_DIR) so this repo runs
    # without hardcoding one machine's absolute paths.
    'project_dir': os.environ.get('RPINN_PROJECT_DIR', r'F:\Ansys PINN\PINN work_files'),
    'mech_dir':    os.environ.get('RPINN_MECH_DIR', r'F:\Ansys PINN\PINN work_files\dp0\SYS\MECH'),
    'output_dir':  os.environ.get('RPINN_ROM_DATA_DIR', r'F:\Ansys PINN\ROM_data'),
    'n_blades':          36,
    'n_modes_compute':   72,
    'n_procs':           6,
    'mode':              'full_disk',
    'ns_fixed':          'FIXED',
    'ns_bladetip':       'BLADETIP',
    'ns_blade':          'BLADE',
    'max_match_dist_mm': 0.01,
    'use_checkpoints':   True,

    # FI stiffness perturbation settings
    'compute_fi_diffs':  True,      # compute tangent/cubic FI diffs
    'n_fi_perturb':      20,        # number of FI modes to perturb
    'fi_eps_target_mm':  0.005,     # target max displacement in model units
    'fi_n_substeps':     10,
}

OUT = CONFIG['output_dir']
NB  = CONFIG['n_blades']
os.makedirs(OUT, exist_ok=True)

def hdr(t): print(f"\n{'='*70}\n  {t}\n{'='*70}")
def _ckpt(*fns): return all(os.path.exists(os.path.join(OUT, f)) for f in fns)

def save_sparse(path, matrix, name="matrix"):
    M = sparse.csr_matrix(matrix)
    sparse.save_npz(path, M)
    print(f"    Saved {name}: {M.shape}, nnz={M.nnz:,}")
    return M


# ═══════════════════════════════════════════════════════════════════
# 1A. LAUNCH PyMAPDL
# ═══════════════════════════════════════════════════════════════════
def launch_mapdl():
    hdr("STEP 1A: LAUNCHING PyMAPDL")
    from ansys.mapdl.core import launch_mapdl as _launch
    mapdl = _launch(nproc=CONFIG['n_procs'], override=True,
                    additional_switches='-smp')
    print(f"  MAPDL version: {mapdl.version}")
    return mapdl


# ═══════════════════════════════════════════════════════════════════
# 1B. LOAD MODEL
# ═══════════════════════════════════════════════════════════════════
def setup_model(mapdl):
    hdr("STEP 1B: LOADING FULL-DISK MODEL")
    mech = CONFIG['mech_dir']
    mapdl.run(f"/CWD,'{mech}'")
    for fname in ['ds.dat', 'file.dat', 'file.inp']:
        if os.path.exists(os.path.join(mech, fname)):
            mapdl.clear(); mapdl.input(fname)
            print(f"  Loaded: {fname}")
            mapdl.prep7(); mapdl.allsel()
            print(f"  Mesh: {mapdl.mesh.n_node:,} nodes, "
                  f"{mapdl.mesh.n_elem:,} elements")
            return mapdl
    raise FileNotFoundError(f"No model file in {mech}")


# ═══════════════════════════════════════════════════════════════════
# 1C. NODES, NAMED SELECTIONS, BLADE REPLICATION
# ═══════════════════════════════════════════════════════════════════
def get_all_nodes(mapdl):
    hdr("STEP 1C: ALL NODES + NAMED SELECTIONS")
    mapdl.prep7(); mapdl.allsel()
    nids = mapdl.mesh.nnum.copy()
    xyz  = mapdl.mesh.nodes[:, :3].copy()
    np.save(os.path.join(OUT, 'node_ids.npy'), nids)
    np.save(os.path.join(OUT, 'node_coordinates.npy'), xyz)
    print(f"  {len(nids):,} nodes")
    return nids, xyz


def query_named_selections(mapdl):
    mapdl.prep7(); ns_data = {}
    for label, comp in [('fixed', CONFIG['ns_fixed']),
                         ('bladetip', CONFIG['ns_bladetip']),
                         ('blade', CONFIG['ns_blade'])]:
        print(f"\n  '{comp}'...")
        try:
            mapdl.allsel()
            mapdl.cmsel('S', comp, 'NODE')
            n = int(mapdl.get('NCOUNT', 'NODE', '0', 'COUNT'))
            if n == 0:
                mapdl.allsel(); mapdl.cmsel('S', comp, 'ELEM')
                mapdl.nsle('S')
                n = int(mapdl.get('NCOUNT', 'NODE', '0', 'COUNT'))
            nids = mapdl.mesh.nnum.copy()
            xyz  = mapdl.mesh.nodes[:, :3].copy()
            ns_data[label] = {'node_ids': nids, 'coords': xyz}
            np.save(os.path.join(OUT, f'ns_{label}_nodes.npy'), nids)
            np.save(os.path.join(OUT, f'ns_{label}_coords.npy'), xyz)
            print(f"    {len(nids):,} nodes")
        except Exception as e:
            print(f"    Failed: {e}"); ns_data[label] = None
    mapdl.allsel()
    return ns_data


def replicate_to_all_blades(ns_data, all_ids, all_coords):
    hdr("STEP 1D: REPLICATING TO ALL BLADES")
    sector_deg = 360.0 / NB
    tree = cKDTree(all_coords)
    for label in ['bladetip', 'blade']:
        info = ns_data.get(label)
        if info is None: continue
        ref_xyz, ref_ids = info['coords'], info['node_ids']
        ang = np.degrees(np.arctan2(ref_xyz[:,1], ref_xyz[:,0])) % 360
        ref_blade = int(round(np.mean(ang) / sector_deg)) % NB
        print(f"  '{label}': {len(ref_ids)} ref nodes on blade {ref_blade}")
        blade_map = {}
        for b in range(NB):
            theta = np.radians((b - ref_blade) * sector_deg)
            c, s = np.cos(theta), np.sin(theta)
            rot = ref_xyz.copy()
            rot[:,0] = ref_xyz[:,0]*c - ref_xyz[:,1]*s
            rot[:,1] = ref_xyz[:,0]*s + ref_xyz[:,1]*c
            _, idxs = tree.query(rot)
            matched = all_ids[idxs]
            blade_map[b] = np.unique(matched) if label == 'bladetip' else matched
        for b in range(NB):
            np.save(os.path.join(OUT, f'{label}_blade{b}_nodes.npy'), blade_map[b])
        np.save(os.path.join(OUT, f'{label}_per_blade_map.npy'),
                blade_map, allow_pickle=True)
        ns_data[f'{label}_per_blade'] = blade_map
        counts = [len(blade_map[b]) for b in range(NB)]
        print(f"    All {NB} blades: {counts[0]} nodes — "
              f"{'uniform ✓' if len(set(counts))==1 else 'NON-UNIFORM!'}")
    return ns_data


# ═══════════════════════════════════════════════════════════════════
# 1E. MEASURE BLADE GEOMETRY (critical for Step 3 validation)
# ═══════════════════════════════════════════════════════════════════
def measure_blade_geometry(ns_data, all_coords):
    hdr("STEP 1E: MEASURING BLADE GEOMETRY")
    geo = {}

    # Blade tip nodes → outer radius
    tip = ns_data.get('bladetip')
    if tip is not None:
        tip_xyz = tip['coords']
        r_tip = np.sqrt(tip_xyz[:,0]**2 + tip_xyz[:,1]**2)
        geo['outer_radius_m'] = float(r_tip.max())
        geo['tip_z_range_m'] = [float(tip_xyz[:,2].min()), float(tip_xyz[:,2].max())]
        geo['tip_z_extent_m'] = float(tip_xyz[:,2].max() - tip_xyz[:,2].min())
        print(f"  Outer radius: {geo['outer_radius_m']*1000:.2f} mm")
        print(f"  Tip Z extent: {geo['tip_z_extent_m']*1000:.2f} mm")

    # Blade nodes → blade dimensions
    blade = ns_data.get('blade')
    if blade is not None:
        b_xyz = blade['coords']
        r_blade = np.sqrt(b_xyz[:,0]**2 + b_xyz[:,1]**2)
        geo['inner_radius_m'] = float(r_blade.min())
        geo['blade_span_m'] = float(r_blade.max() - r_blade.min())
        geo['blade_z_extent_m'] = float(b_xyz[:,2].max() - b_xyz[:,2].min())
        print(f"  Inner radius: {geo['inner_radius_m']*1000:.2f} mm")
        print(f"  Blade span:   {geo['blade_span_m']*1000:.2f} mm")
        print(f"  Blade Z extent: {geo['blade_z_extent_m']*1000:.2f} mm")

        # Estimate blade thickness: for each radial slice, measure Z extent
        r_bins = np.linspace(r_blade.min(), r_blade.max(), 20)
        z_extents = []
        for i in range(len(r_bins)-1):
            mask = (r_blade >= r_bins[i]) & (r_blade < r_bins[i+1])
            if np.sum(mask) > 2:
                z_extents.append(b_xyz[mask, 2].max() - b_xyz[mask, 2].min())
        if z_extents:
            geo['blade_thickness_min_m'] = float(min(z_extents))
            geo['blade_thickness_max_m'] = float(max(z_extents))
            geo['blade_thickness_mean_m'] = float(np.mean(z_extents))
            print(f"  Blade thickness (Z): min={min(z_extents)*1000:.2f}, "
                  f"max={max(z_extents)*1000:.2f}, "
                  f"mean={np.mean(z_extents)*1000:.2f} mm")

    # Full model extents
    geo['model_x_range_m'] = [float(all_coords[:,0].min()), float(all_coords[:,0].max())]
    geo['model_y_range_m'] = [float(all_coords[:,1].min()), float(all_coords[:,1].max())]
    geo['model_z_range_m'] = [float(all_coords[:,2].min()), float(all_coords[:,2].max())]
    geo['n_blades'] = NB

    fp = os.path.join(OUT, 'blade_geometry.json')
    with open(fp, 'w') as f:
        json.dump(geo, f, indent=2)
    print(f"  Saved: blade_geometry.json")
    return geo


# ═══════════════════════════════════════════════════════════════════
# 1F. MATRIX EXTRACTION, DOF MAPPING, MODE SHAPES
# ═══════════════════════════════════════════════════════════════════
def extract_matrices(mapdl):
    hdr("STEP 1F: STIFFNESS AND MASS MATRICES")
    mapdl.slashsolu(); mapdl.antype('MODAL')
    mapdl.modopt('LANB', CONFIG['n_modes_compute'])
    mapdl.solve(); mapdl.finish()
    mm = mapdl.math
    K = sparse.csr_matrix(mm.stiff().asarray(dtype=np.float64))
    M = sparse.csr_matrix(mm.mass().asarray(dtype=np.float64))
    save_sparse(os.path.join(OUT, 'K_full.npz'), K, 'K')
    save_sparse(os.path.join(OUT, 'M_full.npz'), M, 'M')
    return M, K

def export_dof_mapping(mapdl):
    hdr("STEP 1G: DOF MAPPING")
    mech = CONFIG['mech_dir']
    mapdl.run("/AUX2")
    mapdl.run(f"FILE,'file','full','{mech}'")
    mapdl.run("HBMAT,'Stiff_mapped','hb',' ',ASCII,STIFF,YES,YES")
    mapdl.run("FINISH")
    for fname in ['Stiff_mapped.mapping', 'Stiff_mapped.hb']:
        for d in [mapdl.directory, mech]:
            src = os.path.join(d, fname)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(OUT, fname))
                break

def extract_mode_shapes(mapdl):
    hdr("STEP 1H: MODE SHAPES")
    result = mapdl.result
    n_sets = result.n_results
    freqs, shapes, nnum = [], [], None
    for i in range(n_sets):
        freqs.append(result.time_values[i])
        nn, disp = result.nodal_displacement(i)
        if nnum is None: nnum = nn
        shapes.append(disp[:, :3])
    freqs = np.array(freqs)
    Phi = np.array(shapes).transpose(1, 2, 0)
    np.save(os.path.join(OUT, 'frequencies_all.npy'), freqs)
    np.save(os.path.join(OUT, 'freqs_full.npy'), freqs)
    np.save(os.path.join(OUT, 'Phi_all_modes.npy'), Phi)
    np.save(os.path.join(OUT, 'mode_node_ids.npy'), nnum)
    print(f"  {len(freqs)} modes: {freqs[0]:.2f}–{freqs[-1]:.2f} Hz")
    return freqs, Phi, nnum


# ═══════════════════════════════════════════════════════════════════
# 1I. PARSE MAPPING, BUILD MASTER/SLAVE DOF LISTS
# ═══════════════════════════════════════════════════════════════════
def load_mapping():
    hdr("STEP 1I: PARSING DOF MAPPING")
    mf = os.path.join(OUT, 'Stiff_mapped.mapping')
    labels = {'UX':0,'UY':1,'UZ':2}
    s2n, nd2s = [], {}
    with open(mf) as f:
        for line in f:
            p = line.split()
            if len(p)<3 or not p[0].isdigit(): continue
            try:
                eqn, node = int(p[0]), int(p[1])
                di = labels.get(p[2].strip(), -1)
                if di < 0: continue
                s2n.append((node, di)); nd2s[(node, di)] = eqn-1
            except: continue
    print(f"  {len(s2n):,} equations, {len({n for n,_ in s2n}):,} nodes")
    np.save(os.path.join(OUT, 'dof_mapping.npy'), np.array(s2n, dtype=np.int64))
    return {'solver_to_node': s2n, 'node_dof_to_solver': nd2s,
            'n_equations': len(s2n)}

def build_master_dofs(ns_data, mapping):
    hdr("STEP 1J: MASTER DOF INDICES")
    n2s = mapping['node_dof_to_solver']
    tip_map = ns_data.get('bladetip_per_blade', {})
    all_m, bm = [], {}
    for b in range(NB):
        nodes = tip_map.get(b, np.array([]))
        dofs = sorted({n2s[(int(nid),d)] for nid in nodes for d in range(3)
                       if (int(nid),d) in n2s})
        bm[b] = np.array(dofs, dtype=int)
        all_m.extend(dofs)
        if b < 3 or b == NB-1:
            print(f"  Blade {b:2d}: {len(nodes)} tip → {len(bm[b])} DOFs")
    master = np.unique(all_m).astype(int)
    slave  = np.setdiff1d(np.arange(mapping['n_equations']), master)
    print(f"\n  Master: {len(master):,}  Slave: {len(slave):,}")
    np.save(os.path.join(OUT, 'master_dofs.npy'), master)
    np.save(os.path.join(OUT, 'slave_dofs.npy'), slave)
    np.savez(os.path.join(OUT, 'blade_master_map.npz'),
             **{f'blade_{b}': bm[b] for b in range(NB)})
    return master, slave, bm


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    hdr("STEP 1 v6: ANSYS EXTRACTION + GEOMETRY")
    mapdl = None
    try:
        mapdl = launch_mapdl()
        mapdl = setup_model(mapdl)
        ids, xyz = get_all_nodes(mapdl)
        ns = query_named_selections(mapdl)
        ns = replicate_to_all_blades(ns, ids, xyz)
        geo = measure_blade_geometry(ns, xyz)
        if not (_ckpt('K_full.npz','M_full.npz') and CONFIG['use_checkpoints']):
            extract_matrices(mapdl)
        if not (_ckpt('Stiff_mapped.mapping') and CONFIG['use_checkpoints']):
            export_dof_mapping(mapdl)
        if not (_ckpt('Phi_all_modes.npy') and CONFIG['use_checkpoints']):
            extract_mode_shapes(mapdl)
    finally:
        if mapdl:
            try: mapdl.exit(); print("  MAPDL closed.")
            except: pass
    mapping = load_mapping()
    if mapping:
        build_master_dofs(ns, mapping)

    hdr("STEP 1 DONE — FILES CREATED")
    for fn in sorted(os.listdir(OUT)):
        fp = os.path.join(OUT, fn)
        if os.path.isfile(fp):
            sz = os.path.getsize(fp)/1e6
            if sz > 0.001: print(f"  {fn:45s} {sz:8.2f} MB")
    print(f"\nNEXT: python step2_v6.py")