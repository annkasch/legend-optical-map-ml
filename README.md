# legend-optical-map-ml

Machine-learning surrogates of the LEGEND liquid-argon (LAr) optical map, built on
[RESUM_FLEX](https://github.com/annkasch/RESUM_FLEX). This repository holds everything
specific to the optical-map application:

- `legend_optical_map_ml/`: LH5 reader, shared event cache, prepared views (several per data
  YAML: `views:`), role-based splits, features and reports, and `provider.OpticalDataset`,
  the dataset provider RESUM_FLEX reads the prepared data through; `benchmark` compares
  finished runs, `run_summary` writes all results of one run to `summary.md`
  ([docs](docs/run-summary.md)).
- `configs/`: one folder per dataset with its data YAML (box voxel campaign
  `voxel_sets_x+300+500_y-100+100_z-100+100_5mm`, its homogeneous photon store, the LBNL set
  `voxel_sets_x-800-600_y+50+250_z+400+600_5mm`, Ian Wang's centered box) and the chosen model
  configs: MLP with a Bayesian last layer (`mlp_bll`), RESuM (`mlp_bll.lf1` + MFGP, with end_stage
  inputs), the neural field on the photon store (`field_raw_mom`), each with its
  benchmark `score.*` config ([run configs](docs/run-config.md), [benchmark](docs/benchmark.md)).
- `scripts/slurm/`: Perlmutter job scripts for individual stages and dependent pipelines.
- `docs/`: one short file per topic, listed in the routing table of [CLAUDE.md](CLAUDE.md).

Models, training, validation metrics and the multi-fidelity GP are RESUM_FLEX's.

## Setup

Create one environment in this checkout and use RESUM_FLEX's lockfile to install its
dependencies, including CPU-only PyTorch. Run these commands from the optical-map repository
root; use Python 3.11 or 3.12:

```bash
APP_ROOT=$PWD
RESUM_FLEX_ROOT=/path/to/RESUM_FLEX
uv venv --python 3.11 .venv  # or use 3.12
(
  cd "$RESUM_FLEX_ROOT"
  UV_PROJECT_ENVIRONMENT="$APP_ROOT/.venv" uv sync --extra gp
)
uv pip install --python .venv/bin/python -e .
```

Replace `/path/to/RESUM_FLEX` with the path to your RESUM_FLEX checkout. `uv sync` installs
RESUM_FLEX into the app checkout's `.venv`; the last command installs this package there too.
Training commands and Slurm then use that same environment. A `.venv` symlink or environment
from another checkout is not required.

## Workflow (from the repository root)

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
B=voxel_sets_x+300+500_y-100+100_z-100+100_5mm
# 1. Train an event model; the data are prepared (or updated) from data_config first
.venv/bin/python -m core.surrogates train configs/$B/mlp_bll.lf1.theta_absolute_stage.lr3e-3.yaml
# 2. Mean predicted p for the unlabeled LF voxels (rate_unlabeled)
.venv/bin/python -m core.surrogates predict \
    outputs/$B/event_learning/mlp_bll_lf1_theta_absolute_stage_lr3e-3/v1/seed0/checkpoints/best \
    outputs/$B/data/views/theta_absolute_stage rate_unlabeled --threads 8
# 3. Two-level GP: network mean -> observed HF fraction
.venv/bin/python -m core.surrogates mfgp configs/$B/mfgp.mlp_bll_lf1_stage.log.hetnoise.yaml
```

On Perlmutter, create the Slurm log directory and submit each step from the repository root:

```bash
mkdir -p outputs/slurm_logs
sbatch -t 01:00:00 scripts/slurm/train_surrogate.sbatch configs/CONFIG.yaml [train|mfgp]
```

To submit training, mean prediction, and GP fitting as dependent jobs, use:

```bash
scripts/slurm/submit_surrogate_pipeline.sh \
  configs/voxel_sets_x+300+500_y-100+100_z-100+100_5mm/mlp_bll.lf1.theta_absolute_stage.lr3e-3.yaml \
  configs/voxel_sets_x+300+500_y-100+100_z-100+100_5mm/mfgp.mlp_bll_lf1_stage.log.hetnoise.yaml \
  -t 01:00:00
```

Jobs run in the `shared` QOS, billed only for the CPUs they ask; see
[the Slurm guide](docs/slurm.md) for the queue rule and details.

The batch script uses this checkout's `.venv/bin/python` by default; set `RESUM_PYTHON` to
the executable path of another interpreter if needed.
Outputs (prepared data, event cache, runs, Slurm logs) go to `outputs/` (not tracked).
Test sets stay blinded until a config sets `unblind_test: true`.

## Documentation

The routing table in [CLAUDE.md](CLAUDE.md) lists one file per topic and when to read it: design, datasets,
data configs, preparation, event cache, run configs, photon store, benchmark and
Slurm. Toolkit topics (models, training, GPs, metrics): the
[RESUM_FLEX docs index](https://github.com/annkasch/RESUM_FLEX/blob/main/docs/index.md).

## Tests

```bash
.venv/bin/python -m pytest -q
```

Tests use small synthetic LH5 fixtures, never the real simulations.
