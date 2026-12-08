# Datasets

All 5 mm voxels, LF = 1500 and HF = 5000 photons (one primary each) per voxel unless noted.
Named by volume folder; configs in `configs/<folder>/`, outputs in `outputs/<folder>/`
(`docs/outputs.md`). Check sizes and states against the data before relying on them; last
full check 2026-11-12 (file and primary counts, manifests, overlaps, symlinks: all as below).

## `voxel_sets_x+365+485_y+315+435_z+297.5+452.5_5mm` (Ian Wang's centered box)

`/global/cfs/projectdirs/m2676/users/iwang/sim_output/centered_425_375_375`, box x 0.365-0.485,
y 0.315-0.435, z 0.2975-0.4525 m, 25×25×32 grid. File names
`run{i}_v{voxel}_x_y_z.stp.lh5`. Data config: `configs/voxel_sets_x+365+485_y+315+435_z+297.5+452.5_5mm/data.yaml`; outputs in
`outputs/voxel_sets_x+365+485_y+315+435_z+297.5+452.5_5mm` (`docs/outputs.md`).

| Folder | Voxels | Role |
|---|---|---|
| `LF_sim/lf` | 2000 | `evt_train` |
| `validation/lf/lf` | 500 | `evt_validation` / `evt_test` 50/50 |
| `LF_primaries/lf` | 2000 | `rate_unlabeled` (inputs only, contains the 200 HF positions) |
| `HF_sim/hf` | 200 | `rate_train` |
| `validation/hf/hf` | 500 | `rate_validation` / `rate_test` 50/50 |

- Crashed or truncated files are listed in `exclude_files` of the data config (file survey,
  2026-10-22; its `per_file.csv` is no longer kept).
- 7 LF_sim voxels near x≈0.425, y≈0.37 are only partly filled (they overlap a Ge detector);
  they stay as normal voxels.
- Ian's reboost HF maps (`iwang/output_maps_new`) store the same per-voxel hit ratio as the
  raw outputs (checked 2026-11-02); use the raw outputs. Only per-channel maps would add
  information (a different target).

## `voxel_sets_x-800-600_y+50+250_z+400+600_5mm` (Sofia Calgaro, LBNL secondment)

Sofia Calgaro's voxel sets
`/global/cfs/cdirs/m2676/users/calgaro/lbnl_secondment/voxel_sets_x-800-600_y+50+250_z+400+600_5mm`,
CSV manifests per role (`voxels_{LF_train,CNP_val,LF2_train,HF_train,GP_val}.csv`). Data
config: `configs/voxel_sets_x-800-600_y+50+250_z+400+600_5mm/data.yaml`. About 6400 LF2 / 640 HF train voxels;
GP_val (500) is split seeded 50/50 into `rate_validation` / `rate_test`; no `evt_test`.
320 of the 640 HF train positions are LF2 positions (nested part of the design).

- 11 GP_val voxels share positions with CNP_val (lists sampled independently). Accepted for
  this dataset (`SHARED_VALIDATION_ROLES` includes `rate_test`); new campaigns must sample
  validation and test disjoint instead.
- Its reboost maps (`.../voxel_sets_x+600+800_y-250-50_z+400+600_5mm/maps`) are empty: y
  binning typo (-0.5 instead of -0.05 m). Not needed: the raw outputs are used.
- Benchmark config: `configs/voxel_sets_x-800-600_y+50+250_z+400+600_5mm/benchmark.yaml`.

## `voxel_sets_x+300+500_y-100+100_z-100+100_5mm`, `photon_x+300+500_y-100+100_z-100+100` (own genesis-remage campaign)

On `$PSCRATCH` (`/pscratch/sd/a/aschuetz/genesis-remage/`; purge policy, data can vanish):

- Voxel sets `voxel_sets_x+300+500_y-100+100_z-100+100_5mm`, same sampling and roles as
  LBNL; the validation lists are disjoint here.
  Data config: `configs/voxel_sets_x+300+500_y-100+100_z-100+100_5mm/data.yaml`.
  Manifests `voxels_<set>.csv`, renamed 2026-11-18 (`evt` = event model, `reg` = regression)
  and 2026-11-19 (`reg_*` → `rate_*` = rate model, same voxels and files); `voxel_id` prefixes
  `evtT_n` / `evtV_n` / `rateT_n` / `rateV_n` = train / validation of set n:

  | Manifest | Old name | Voxels | Role |
  |---|---|---|---|
  | `evt_1_train` | `LF_train` | 6400 LF | `evt_train` |
  | `evt_1_val` | `CNP_val` | 1600 LF (500 before 2026-11-18) | `evt_validation` |
  | `evt_2_train` | `LF2_train` | 6400 LF | `rate_unlabeled` (also `event_file` npz per voxel) |
  | `rate_1_train` | `HF_train` | 640 HF | `rate_train` (`partner_lf_id` → `evtT_2_*`) |
  | `rate_1_val` | `GP_val` | 1000 HF (500 before 2026-11-19) | `rate_validation` (all; 50/50 with `rate_test` before 2026-11-19) |
  | `rate_2_val` | – | 44 540 HF, no `evt_*` / `rate_*` position | not in the data config |
  | `rate_3_val` | – | 12 480 HF at the `evt_1_train` / `evt_2_train` positions (not those in `rate_1_train`) | not in the data config |
  | `rate_4_val` | – | 1600 HF at the `evt_1_val` positions | not in the data config |

  Runs before 2026-11-18 selected and scored `evt_validation` on 500 voxels; later runs use
  1600, so their `lf_validation` metrics are not directly comparable. Runs before 2026-11-19
  were scored on 250 `rate_1_val` voxels (`rate_validation` half), later ones on all 1000; the
  box has no `rate_test` now. `manifest.json` in the campaign folder describes the sets
  (2026-11-19): with `rate_1_*`, `rate_2_val`, `rate_3_val` and `rate_4_val` every box voxel that
  has LAr has one 5000-photon HF run (60 260 of the 64 000; `run20001`-`run79120` from the
  `--hf-rest` simulation, also the 500 voxels `rate_1_val` took over from `rate_2_val`).
  `rateV_3_2925` holds 1170 photons only (voxel almost all HPGe / copper).
  Benchmark config (`rate_validation/hf`, rate models of this voxel set and the fields of the
  photon store): `configs/voxel_sets_x+300+500_y-100+100_z-100+100_5mm/benchmark.yaml`.
- Homogeneous box `box_x+300+500_y-100+100_z-100+100` (32 chunks of 400k isotropic photons,
  9.68 ± 0.22 eV) → photon store `outputs/photon_x+300+500_y-100+100_z-100+100/data` (moved from `$PSCRATCH`
  2026-11-07; `configs/photon_x+300+500_y-100+100_z-100+100/photons.yaml`, `docs/photon-store.md`).
- PhotonPath rerun of the box (2026-12-06, genesis-remage
  `campaigns/box_x+300+500_y-100+100_z-100+100_photon_path`, same macros and seeds + PhotonPath
  output, remage fork branch `photon-path`): files on
  `/pscratch/sd/a/aschuetz/genesis-remage/box_x+300+500_y-100+100_z-100+100_photon_path/results`
  (pscratch is purged after 8 weeks unaccessed); same photons and hits as the box, plus a
  `photon_path` row per photon. Store sidecars `stage` (`docs/photon-store.md`).
- PhotonPath rerun of the voxel sets (2026-12-07, genesis-remage
  `campaigns/voxel_sets_x+300+500_y-100+100_z-100+100_5mm_photon_path`, same 74 660 voxel macros
  and seeds + PhotonPath output, all Store options): files on
  `/pscratch/sd/a/aschuetz/genesis-remage/voxel_sets_x+300+500_y-100+100_z-100+100_5mm_photon_path/results`
  (pscratch purge); every file identical to the original plus `photon_path` (one row per photon).
  Same seed alone does not give the same file: Geant4 state carries over between the voxels run
  in one remage process and shifts the next voxel's random stream by a few events. 951 voxels
  (756 HF, 195 LF) ran after other voxels in the original than in the rerun chunks; they were
  re-simulated by replaying their original process (the voxels of its original chunk log, in
  order; alone if the original ran alone). Reproducing a voxel campaign therefore needs its
  chunk logs. Event-cache columns `stage` from it (`photon_path cache`, `docs/photon-store.md`),
  view `theta_absolute_stage`.
- Repeated photons `repeat_box_x+300+500_y-100+100_z-100+100` (2026-12-01, genesis-remage
  `sample_repeat_box.py`, sim-seed 2026): 5000 photons drawn homogeneously in the same box
  (own GPS run, not from the box campaign or the store), each simulated 2000 times (10 M
  events; repeats differ in polarisation and all later randomness). Per-photon table
  `outputs/repeat_box_x+300+500_y-100+100_z-100+100/photons.npz` (`repeat_photons.py`, format
  in its docstring): stream features and k hits of R = 2000 per photon; 45 711 hits, mean p
  0.457 %, 299 photons with k = 0. **Test set only**: per-photon truth k / R for scoring, no
  selection or tuning on it. Campaign folder (config, `photons.lh5`, `chunks.csv`) on CFS in
  `genesis-remage/campaigns/`, its outputs on `$PSCRATCH`. Build:
  `python -m legend_optical_map_ml.repeat_photons build <campaign> <out>`.
  Geometry near the box for the line-of-sight inputs: `geometry_near_box.json` in the same
  folder (`scripts/extract_geometry.py` from `l1000.gdml`; `docs/line-of-sight.md`).
- PhotonPath rerun of the repeated photons (2026-12-07, genesis-remage
  `campaigns/repeat_box_x+300+500_y-100+100_z-100+100_photon_path`, same macros, inputs and seeds
  + PhotonPath output): results on
  `/pscratch/sd/a/aschuetz/genesis-remage/repeat_box_x+300+500_y-100+100_z-100+100_photon_path/results`
  (pscratch purge), identical hits; per photon and half of the repeats (even / odd) the counts of
  green / blue repeats and their hits in `outputs/repeat_box_x+300+500_y-100+100_z-100+100/photon_path.npz`
  (analysis script, not a module). Test set only, like the original.

## Older by-primaries layout

`/global/cfs/cdirs/m2676/users/aschuetz/data/lar_optical_map/by_primaries/N{500,750,1000,1500,5000}/{nonzero,zero}/`:
symlinks to the original `.stp.lh5` files, by simulated primary count (nonzero / zero:
38/47, 157/70, 146/78, 159/65, 56/9). The root manifest excludes eight failed one-primary
runs. Folders have no LF/HF role; `source.directories` assigns it. List the `zero` folder too
to include zero-hit voxels.
