# Photon store (ungrouped photons)

Homogeneous campaigns (photons uniform over a volume, any shape) are not voxels; the neural
field trains on every photon of them. `photon_store.py` converts such LH5 files once into a
photon store (config `configs/photon_<volume>/photons.yaml`, schema `config.py:PhotonStoreConfig`), and
`photon_loader.PhotonStream` reads it during training. Formats in the module docstrings.

```bash
python -m legend_optical_map_ml.photon_store build configs/photon_x+300+500_y-100+100_z-100+100/photons.yaml --workers 8
python -m legend_optical_map_ml.photon_store info outputs/photon_x+300+500_y-100+100_z-100+100/data
# Large campaigns: plan once, convert tasks in a Slurm array, then finalize
python -m legend_optical_map_ml.photon_store plan CONFIG.yaml
python -m legend_optical_map_ml.photon_store run CONFIG.yaml --task-index $SLURM_ARRAY_TASK_ID --task-count N
python -m legend_optical_map_ml.photon_store finalize CONFIG.yaml
```

- **Records**: 28 bytes per photon, x, y, z (m) and px, py, pz (MeV) as float32, exactly as
  remage writes them, plus the any-channel label. Per-detector hits are kept in a sparse table
  per shard. No photon is dropped.
- **Shards** of about `shard_photons` photons (default 10⁸, ≈ 2.8 GB). The photons inside a
  shard are permuted once when it is written, so any contiguous block is a random sample.
  Each shard summary records the code that wrote it (`outputs.md`, Code provenance).
  Shard folders are striped over 8 Lustre targets when `lfs` exists.
- **Splits** per source file, from a seeded hash of its key (`<source name>/<relative path>`),
  so adding files never moves existing ones. A changed source file is an error.
  `shard_photons`, `split` and `seed` are fixed once the store exists; sources may be added.
- **Normalization**: shards store raw values. Each shard's moments are computed while
  converting; the train shards' moments are merged exactly for the normalization, without a
  pass over the data. Each trained model stores the normalization it used.
- **Loader**: per pass, every shard is cut into blocks with a new random boundary offset, all
  blocks are permuted, consecutive blocks form a buffer that is permuted on the device, and
  the buffers are cut into batches. Every photon is used once per pass, the grouping changes
  every pass, and there is no global permutation index. Background threads read whole blocks
  into pinned host buffers; copies to the GPU run on a side stream. `in_memory: true` keeps
  the rank's shards in RAM after the first read and uses small blocks (almost a full shuffle,
  no I/O). Several ranks get disjoint blocks and the same number of batches. A pass is
  deterministic, so training can resume at a batch index.

## Input transform

`event_source_options.transform` (schema `config.py:StreamTransformConfig`) transforms the
records for training: the same `cylindrical` and `phi` blocks as a data YAML (`theta.cylindrical`,
`phi`; `docs/data-config.md`), with an absolute or omitted vertex, e.g.

```yaml
event_source_options:
  transform:
    cylindrical: {rotational_symmetry: 6}
    phi:
      vertex: {representation: absolute, coordinates: cylindrical}
      momentum: {representation: components, coordinates: cylindrical}
```

- `batches()` transforms each buffer on the device after the copy (torch, `features.py:
  stream_features_torch`); `load()` uses the numpy reference (`stream_features`), which the
  data views also use. The store stays raw; records become [M, W + 1], label bits last.
- `normalization()` then comes from the transformed columns of a fixed sample, the first
  photons of every train shard (shards are permuted when written), at most
  `normalization_photons` (default 10⁷); it lists the column names and the transform.
- The view at the run's `data_directory` must build the same phi columns (same `cylindrical`
  and `phi`): RESUM_FLEX maps the view's phi columns one by one into the stream units without
  checking their meaning. `tests/test_configs.py` checks every stream config in `configs/`.

## Extra columns

`event_source_options.extra_columns: <name>` or a list of names (with `in_memory: true`)
appends precomputed per-photon columns from sidecar files next to every shard
(`<shard>.<name>.npy` and `.json`, e.g. the line-of-sight columns, `docs/line-of-sight.md`, or
`stage`, below; several sidecars in the order of the list, e.g. `[los_mesh, stage]`) after
the (transformed) record columns, before the label bits, in `batches()`, `load()`, `normalization()` and `columns`.
In memory a row is then [x, y, z, px, py, pz, extras, label], so blocks and permutations are
unchanged. The normalization comes from the sample of the first photons of every train shard
(as with a transform), extras included. Missing sidecars, a photon count or column list that
differs from the shard, sidecars from different geometries, a name listed twice or a
column name in two sidecars are errors; `dim_phi` counts the extra columns.

Sidecars hold new per-photon columns while they are being chosen; once the inputs and targets
are settled, the store is rewritten with them in its records (large-scale training).

### Simulation details (PhotonPath rerun)

A rerun of the store's campaign with the same macros and seeds plus the remage PhotonPath
output (fork branch `photon-path`) holds the same photons and a `photon_path` row per photon.

```bash
python -m legend_optical_map_ml.photon_path store STORE RERUN_RESULTS --name stage
```

rebuilds every shard from the rerun files as the store does (files in the shard's order,
vertex order, the shard's seeded permutation), stops if the rebuilt records differ from the
stored ones in any bit (vertex, momentum, label), and writes `<shard>.stage.npy`: `stage_blue`
= [end_stage = 1], `stage_green` = [end_stage = 2] (one-hot, UV = both 0). Box store rerun:
genesis-remage `campaigns/box_x+300+500_y-100+100_z-100+100_photon_path`, files on pscratch
(`docs/datasets.md`). The repeated-photon set has no such columns.

Voxel views (event cache): the same columns for the cached files, from the rerun file of the
same name in the same fidelity folder (`RERUN_RESULTS/hf`, `/lf`), vertex and momentum checked
bit for bit against the cached events; read by views with `phi.photon_path`
(`docs/data-config.md`):

```bash
python -m legend_optical_map_ml.photon_path cache VIEW_DIR... --results RERUN_RESULTS \
    [--name stage] [--workers N]   # <cache>/photon_path/<name>/<shard>.npy
```

Written for `voxel_sets_x+300+500_y-100+100_z-100+100_5mm` from its rerun (`docs/datasets.md`);
view `theta_absolute_stage` with the MLP + BLL `mlp_bll.theta_absolute_stage.lr3e-3.yaml`, the
RESuM support network `mlp_bll.lf1.theta_absolute_stage.lr3e-3.yaml` and its MFGP pair
`mfgp.mlp_bll_lf1_stage.log(.hetnoise).yaml` (options E4: level 0 the support network's mean on
evt_2_train with each photon's own stage, the GP on the voxel centre only).
Result (v1, 2026-12-08, rate_1_val = rate_validation/hf, 1000 voxels):
- MFGP with the stage support network as level 0: predictive count NLL 2.995 (both noise
  models), RMSE 0.98e-3, Pearson r 0.52, calibration slope 0.97, against 3.049-3.068 / 1.02-1.04e-3
  / 0.46 / 0.71-0.90 for the lf1 MFGPs without stage and 3.057-3.062 for the raw-LF MFGPs. The
  GP sees only voxel centres, so this is a usable surrogate. The stage is a by-product of the
  LF simulation that already exists for the evt_2_train voxels: per voxel the support network's
  mean is about P(hit | green) times the voxel's green fraction (about 390 green photons
  instead of about 7 hits), a less noisy LF level.
- The event models with stage, scored on own photons, are an upper bound only: a voxel's
  simulated green photons already tell how many hits it can have. From the network mean
  alone: plugin count NLL 2.955 (LF2 + HF) and 2.950 (lf1) against 3.031 for the same MLP + BLL
  without stage on own photons (RMSE 0.94-0.95e-3 against 1.01e-3).
- Their Bayesian last layer: with the stage as input the network is certain that UV photons
  (end_stage 0, half of all photons) never hit and puts their logits at about -24 (LF2 + HF) or
  -18 (lf1), so p(1 - p) is about 1e-11 to 1e-8 and these photons add nothing to the Hessian
  (share of its trace < 0.2 %; green photons 65-95 %). The feature directions that vary mainly
  on UV photons (63 / 71 of 257 with eigenvalue < 1e-3) are held only by the prior (sd 0.4), so
  the weight draws shift the logits of UV photons by sd 7.9 (LF2 + HF) or 2.7 (lf1). At -24 +- 8 a
  draw reaches p > 1 % for 0.7 % of the draws, which lifts the mean over the draws by about
  0.0008 (observed 0.0011): the LF2 + HF score file (mean of the draws 0.0055 against 0.0045
  observed, slope 0.35) shows the last layer's failure, not the network's; in the lf1 run the
  same effect is negligible (logit -18 +- 2.7). Not dead units (GELU; feature rank 256, no unit
  silent in training is active in validation). The MFGP uses only the network mean.
  (`analysis/2026-12-08_e4_stage_resum/last_layer_diag.md`, job 62885584.)
Fields with them (options E2): `field_raw_mom.cos_lr3e-3_p40_b16384_stage.yaml` (vertex,
momentum, stage; `dim_phi: 8`) and `..._los_mesh_stage.yaml` (`extra_columns: [los_mesh, stage]`,
`dim_phi: 18`), selected on the store's validation photons, without voxel evaluation or score
config.
Result (v1, 2026-12-07, store validation, hit log loss): 33.54 mbit/photon for both, against
41.66 (vertex + momentum) and 41.22 (+ los_mesh); both use all inputs. On green photons the loss
equals that of a constant P(hit | green) = 1.76 % (gain +0.001 ± 0.024 mbit per green photon):
the 3688 validation hits do not resolve a dependence of P(hit | green) on vertex, direction or
line of sight. The predicted spread within green photons (sd 1.3 % / 5 % of the mean) would gain
only 0.002 / 0.03 mbit, so a variation of that size is below what this set can test.
On the repeated photons rerun with PhotonPath (`docs/datasets.md`; 2000 repeats per photon)
P(hit | green) is consistent with one constant (1.74 %, chi2 / dof 4775 / 4714), and q · (green
fraction) has learned fraction 1.008: in the box the per-photon hit rate is the green fraction
times a constant, so all that is left for a surrogate is P(green | x).

## Training and evaluation

`configs/photon_<volume>/field_*.yaml` are RESUM_FLEX stream configs (`core.surrogates stream`,
RESUM_FLEX `docs/stream.md`), trained on GPU with `scripts/slurm/train_photon_field.sbatch`
(`docs/slurm.md`). The field is selected on the store's validation photons and evaluated on
the voxel campaign with the RESUM_FLEX `score` stage (`data_directory`: the voxel view,
`data_provider`: `OpticalDataset`; `docs/benchmark.md`).

Learning rate: `training.lr_schedule` (`{kind: cosine, final_fraction: 0.01}`, default
constant) spans all optimizer steps of the run (RESUM_FLEX ≥ e470cb4, its `docs/stream.md`).

A stream model sees the view's φ columns as they are (RESUM_FLEX maps each into its stream
units), so the view's φ must be the stream records: absolute x, y, z, px, py, pz (view
`theta_absolute`), or the view with the loader's `transform` (above). A stream model never
uses θ; `dim_theta` must match the view: `null` on an event-only view (`theta.model_input:
false`, RESUM_FLEX ≥ b185b97), or the view's θ width on a view with θ (the stream
configs here: `dim_theta: 3`, view `theta_absolute`), where θ is passed and ignored. `tests/test_stream_evaluation.py` trains a
stream model with a transform and checks its predictions on such a view.
