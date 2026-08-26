# R-PINN: Residual-Physics-Informed Neural Network for Mistuned Bladed Disks

Code accompanying "A Residual-Physics-Informed Neural Network (R-PINN) for
Reduced-Order Modeling of Mistuned Bladed Disks with Geometric Nonlinearity"
(Manuscript AESCTE-D-26-04770, Aerospace Science and Technology).

## Pipeline

Each stage writes its outputs to `ROM_DATA_DIR` and reads the previous
stage's outputs from the same place.

| Script | Purpose |
|---|---|
| `step1.py` | ANSYS/PyMAPDL full-order extraction: `K_full`, `M_full`, DOF mapping, per-blade node maps, measured blade geometry. |
| `step2.py` | Petrov-Craig CMS reduction: full order (75,807 DOF) -> secondary/compact basis (50 DOF). Produces `K_sec`, `M_sec`, `C_sec`, `T_full2sec`, `Phi_sec`. |
| `step3.py` | Cubic stiffness tensor (`K3_sec`) construction and tuned-backbone validation against ANSYS nonlinear static sweeps. |
| `Step4.py` | AFT-HBM (H={1,3}) forced-response dataset generation across the 4-stage curriculum (tuned/mistuned x linear/nonlinear), with mode-tracking, checkpointing, and a preflight sanity suite (`--preflight`). |
| `Step5.py` | Trains the 5 compared architectures (A-E, including the proposed R-PINN, model C) on the Step 4 dataset. |
| `Step6.py` | Post-training analysis: per-stage/per-regime metrics, calibration checks, OFAT ablation. |
| `Step7.py` / `Step8.py` | Cross-model comparison figures, deployment-scoring (composite criteria), blind-spot / strong-nonlinear regime breakdowns. |
| `fe_validation/` | Independent-validation scripts: direct FE re-derivation of the cubic tensor (diagonal, all 50 modes) via reaction-force projection, off-diagonal pilot, mode-tracking cross-checks. Exploratory/investigation scripts, kept for provenance rather than as a maintained pipeline stage. |

## Configuration

All absolute paths are read from environment variables, falling back to the
values used to produce the manuscript's results if unset:

| Variable | Used by | Default |
|---|---|---|
| `RPINN_PROJECT_DIR` | `step1.py` | `F:\Ansys PINN\PINN work_files` |
| `RPINN_MECH_DIR` | `step1.py` | `F:\Ansys PINN\PINN work_files\dp0\SYS\MECH` |
| `RPINN_ROM_DATA_DIR` | `step1.py`, `Step4.py`, `Step5.py`, `Step6.py`, `fe_validation/*.py` | `F:\Ansys PINN\ROM_data` |

`Step5.py` and `Step6.py` additionally accept `--h5`, `--cal`, `--out_dir`
CLI flags that override the environment-derived defaults per run.

Set these before running any stage, e.g. (PowerShell):

```powershell
$env:RPINN_ROM_DATA_DIR = "D:\your\data\dir"
python step1.py
```

## Requirements

- ANSYS Mechanical + PyMAPDL (`ansys-mapdl-core`, `ansys-mapdl-reader`) for
  `step1.py`, `step3.py`'s backbone validation, and everything in
  `fe_validation/`.
- PyTorch (CUDA build recommended; training/inference in the manuscript
  targets an NVIDIA GTX 1650) for `Step5.py` onward.
- `numpy`, `scipy`, `h5py`, `matplotlib`.

## Trained weights and dataset

Trained checkpoints for models A-E (`Step5.py` output) and the generated
AFT-HBM dataset (`Step4.py` output, `step4_rpinn_dataset.h5`) are not
included in this repository due to size; see the manuscript's data
availability statement for the archived-data DOI.

## Status / known limitations

See `REVISION_PLAN.md` for the full, current audit against the editor's
requested revisions, including what has been independently validated
(the diagonal cubic-tensor self-coupling terms for all 50 modes; a
genuine full-order nonlinear FE comparison at a held-out mistuned
Stage-4 test point) and what remains an open, disclosed limitation
(off-diagonal cubic-tensor terms beyond 3 probe modes; a frequency-swept
R-PINN-vs-FE backbone comparison), plus the provenance of every reported
performance number.

`fe_validation/expanded_fe_validation_grid.py` runs a broader, real
ANSYS full-order check (8 mistuning patterns x 3 surrogate-target modes
x 2 amplitude levels x 7 frequency points = 336 points, self-consistent
prestress method). It confirms the manuscript's disclosed limitation —
the diagonal-only mistuning-sensitivity model's frequency-shift gap is
not isolated to mode 35/pattern 103, and is markedly worse for modes 34
and 32 (`fe_validation/expanded_rom_vs_ansys.py` computes the
comparison and summary statistics from the raw results).

## Path handling note

`step1.py`, `Step4.py`, `Step5.py`, and `Step6.py` read their data
directory from `RPINN_ROM_DATA_DIR` (see Configuration above) and fall
back to the development machine's path only if unset. The scripts in
`fe_validation/` are exploratory/investigation scripts written during
the revision and still hardcode the development machine's local paths
(`C:\Users\...`) — they are kept for provenance rather than as a
maintained, portable pipeline stage, and would need their path
constants edited to run elsewhere.
