# Run configs for optical data

The optical-specific parts of training and GP configs. All model, training and GP settings:
RESUM_FLEX `docs/configs.md` (models `docs/models.md`, Bayesian last layer
`docs/last-layer.md`, GP `docs/gp.md`). Relative paths resolve from the run YAML.

## Data and destinations (every run config)

| Setting | Meaning |
|---|---|
| `data_provider` | `legend_optical_map_ml.provider:OpticalDataset` |
| `data_config` | Data YAML checked and prepared before the run (`docs/preparation.md`) |
| `data_directory` | Prepared view: the data YAML's `output_directory` or one of its `views/<name>` (`docs/data-config.md`, Views) |
| `partitions` | Run splits (train, validation, test) → data-config roles |
| `train_sets` | Several role/fidelity sets for training (rate models: LF2 + HF, `docs/benchmark.md`) |
| `output_directory` | New, empty path per run; bump `_vN` instead of overwriting |

## Configs in `configs/`

`configs/<dataset>/` holds the chosen configs only (per experiment the one chosen to proceed
with, or its best model); tested variants stay
with their runs (each run folder keeps its own `train.yaml` / `stream.yaml` / `mfgp.yaml`,
`experiment.json` and `score_*/score.yaml`) and in git history. Names: `<model>[.<data>].<view>.<variant>.yaml`
(`mlp_bll.lf1.theta_absolute_stage.lr3e-3.yaml` = MLP + BLL on LF1 only, view `theta_absolute_stage`,
learning rate 3e-3); a run's folder is the name with `.` → `_`. Box
(`voxel_sets_x+300+500_y-100+100_z-100+100_5mm`):

| Config | What |
|---|---|
| `mlp_bll.theta_absolute.lr3e-3.yaml` | MLP + BLL on LF2 + HF, the benchmark reference |
| `mlp_bll.theta_absolute_los_mesh.lr3e-3.yaml` | the same on the view with line of sight (`docs/line-of-sight.md`) |
| `mlp_bll.lf1.theta_absolute_stage.lr3e-3.yaml` + `mfgp.mlp_bll_lf1_stage.log.hetnoise.yaml` | RESuM: support network on LF1 with end_stage inputs (`docs/photon-store.md`), MFGP on its mean |

Photon store: `field_raw_mom.cos_lr3e-3_p40_b16384.yaml` (neural field, raw position + raw
momentum). x-800: `mlp_bll.theta_absolute.lr3e-3.yaml`. Each scored model has a
`score.<config>` on `rate_validation/hf`. `tests/test_configs.py` and `tests/test_field_configs.py`
check that a config differs from the reference MLP + BLL only in what its name says.

## Event-model training

- `train` reads `evt_train`, `evt_validation` (`lf_validation: true`) and `evt_test`
  (`test_fidelities: [lf]`, needs `unblind_test`). Set `hf_validation: false`: HF roles are GP
  levels and benchmark sets.
- Checkpoints are selected on LF validation; `selection: bernoulli_log_loss` for natural
  sampling (`average_precision` only for mixup training, whose outputs are ranking scores). It weighs the voxel rate and the
  within-voxel separation alike: per voxel, the summed log loss = count NLL − within-voxel gain
  + a term of the data only.
- MLP + BLL (`mlp_bll*.yaml`): `lr_schedule: {kind: cosine, final_fraction:
  0.01}` and `n_passes: 20` (RESUM_FLEX ≥ c8d2c22). `n_events` can't exceed the fewest photons
  of a training voxel (1500 LF).
- Seeds: one config writes `seed0`; `--run-seed 1`, `2` run the other seeds of the same config.
- Neural field (`core.surrogates stream`, RESUM_FLEX `docs/stream.md`): `encoding` of the
  emission point (`kind: none` = raw, or Fourier with `max_frequency`), `direction.encoding`
  (`momentum` = raw, or `harmonics`); `training.weight_decay` uses AdamW (RESUM_FLEX ≥ 234b797).
- Large validation sets: `selection_max_design_points: N` selects on a seeded subset (`validation_seed`;
  the full sets are still evaluated once at the end); `evaluation_threads: N` (same results;
  2.65 ms per 1000-event voxel on 1 thread, 0.9 ms on 16).
- CPU training: `training_threads: N` (torch threads of the training steps and the
  last-layer fit; default 1, the only setting that reproduces earlier runs bit for bit). With
  `--cpus-per-task=32` (16 physical cores) use 16: one thread per core, 3.9x faster steps than
  1; 32 threads share cores and are slower. The MLP + BLL configs set 16.
- Rate models (`train_sets`: LF2 + HF, or `mlp_bll.lf1`) set `partitions.test: rate_test`:
  their test set is the blinded GP test, so the `score` stage refuses it without
  `unblind_test` (support models keep `evt_test`). `test_fidelities: []` keeps training from
  evaluating it.
- Every training config sets `residual_test: {}`: the residual learnability test runs in
  the read-out (off by default in RESUM_FLEX; needs the `lgbm` extra). Runs trained without
  it get it afterwards with `residual.<model>.yaml` (`core.surrogates residual`).
- Another input representation (e.g. the absolute emission point): a named view in the data
  YAML, selected by `data_directory`, not a model-side transform: RESUM_FLEX never adds θ
  to φ (since 2aa0677), so a model on the emission point (e.g. the field, `encoding.columns:
  [0, 1, 2]`) trains on a view with an absolute vertex. An event-only view
  (`theta.model_input: false`) suits `mlp`, `mlp_bll` and the field.
  The `score` stage (`docs/benchmark.md`) scores it on the run's view; the provider moves
  donor photons into the scored voxel (`transfer_events`: absolute positions shifted by the
  centre difference, cylindrical features re-encoded at the new azimuth, offsets unchanged). As a support model its `predict` output feeds a GP
  like any other (`docs/data-config.md`).

## GP runs (`mfgp`, `binomial`)

Example: `configs/voxel_sets_x+300+500_y-100+100_z-100+100_5mm/mfgp.mlp_bll_lf1_stage.log.hetnoise.yaml`, run after
`predict` wrote the level-0 file.

- `levels` from lowest to highest fidelity; the last is predicted. Typical: `model_mean` of
  the MLP on `rate_unlabeled/lf`, then `observed_fraction` of `rate_train/hf`. Name parts:
  `log` (log space), `raw_lf` (simulated LF fraction as level 0), `hetnoise` (per-voxel binomial
  noise, `observation_noise: binomial`; else `learned`); `binomial.*` = count GP.
- MFGP without an event model (`raw_lf`): levels = the MLP + BLL
  `train_sets` (simulated `rate_unlabeled/lf` → `rate_train/hf`).
- RESuM: support network `mlp_bll.lf1.<view>.<variant>.yaml` (trained on `evt_train`),
  `predict` on `rate_unlabeled` in the same view, then the MFGP on that view.
- MFGP count score (RESUM_FLEX ≥ 0596a45): an MFGP's own NLL is a rate density
  (`density_nll`), not comparable with the count NLL of event models and the binomial GP.
  Fits since then add `count_predictive` (binomial mixed over latent rate draws, no
  observation noise) to `metrics.json`; earlier fits get it with `score.mfgp.<name>.yaml`.
- `inference` points at the `predict` output; `evaluation` names held-out roles. Keep test
  roles out of `levels` and blinded until choices are final.
- GP fitting time grows steeply with the number of voxels: run on a compute node
  (`docs/slurm.md`).
