# legend-optical-map-ml — agent brief

Application repository: surrogates of the LEGEND liquid-argon (LAr) optical map on top of
RESUM_FLEX (separate checkout, editable install in `.venv` per the README setup, own
`CLAUDE.md`). Data handling,
configs, job scripts and the benchmark live here; models, training, GPs and metrics are
RESUM_FLEX's: change toolkit code there, application code here.

Start of a task: load only what the task needs, using the table below. It lists every doc in
`docs/`.

| Task | Read | Code |
|---|---|---|
| First use: setup, the three CLI steps | `README.md` | |
| Change library code | `docs/design.md` | the module it names |
| A dataset: paths, roles, bad files | `docs/datasets.md` | `configs/<dataset>/data.yaml` |
| Write or change a data YAML, add a view | `docs/data-config.md` | `config.py`, `split.py`, `view.py` |
| Preparation, sync, unlabeled inputs | `docs/preparation.md` | `pipeline.py`, `view.py`, `provider.py` |
| Event cache | `docs/event-cache.md` | `event_cache.py` |
| Where a config, data view or run goes; code provenance | `docs/outputs.md` | `configs/<dataset>/`, `provenance.py` |
| Training or GP run config | `docs/run-config.md`, then RESUM_FLEX `docs/configs.md` | `configs/` |
| Homogeneous campaign, neural field | `docs/photon-store.md` | `photon_store.py`, `photon_loader.py`, `photon_path.py` |
| Line-of-sight inputs (geometry file, store sidecars, voxel-view columns) | `docs/line-of-sight.md` | `line_of_sight.py`, `scripts/extract_geometry.py` |
| Which inputs were tried, their configs and results | `docs/input-experiments.md` | `configs/<dataset>/` |
| Per-photon truth (repeated photons) | `docs/datasets.md` | `repeat_photons.py` |
| Compare models, which data a model trains on | `docs/benchmark.md` | `benchmark.py`, `configs/<dataset>/benchmark.yaml` |
| Summary of one finished run (all its results) | `docs/run-summary.md` | `run_summary.py` |
| Submit or check jobs | `docs/slurm.md`, RESUM_FLEX `docs/nersc.md` | `scripts/slurm/` |

## Concepts
- voxel = design point θ (centre), photon = event φ (vertex offset, momentum), outcome =
  photon seen by any channel. Quantity of interest: hit rate per voxel (hits / photons).
- view = recipe on the event cache (files, roles, features, normalization; no feature
  arrays). One data YAML per dataset, with further named views in `views:` (one split for
  all); a run picks its view by `data_directory`. Event-only views (`theta.model_input:
  false`) keep one row per voxel and serve the centres as metadata (`docs/data-config.md`).
- LF / HF = low / high fidelity (photons per voxel); LF2 = `rate_unlabeled`. Roles:
  `docs/data-config.md`; which model trains and is scored on what: `docs/benchmark.md`.
- Datasets are named by their volume folder in `configs/` and `outputs/` (`voxel_sets_…`,
  `photon_…`), never by short names; origin and paths: `docs/datasets.md`.

## Commands
```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/pytest -q                       # ~2 min on a login node
.venv/bin/ruff check .                    # must stay clean
.venv/bin/python -m core.surrogates train|mfgp|binomial|stream CONFIG.yaml
.venv/bin/python -m core.surrogates predict RUN/checkpoints/best DATA_DIR PARTITION
.venv/bin/python -m core.surrogates within_point configs/<dataset>/within_point.<model>.yaml  # finished run
.venv/bin/python -m core.surrogates residual configs/<dataset>/residual.<model>.yaml  # finished run
.venv/bin/python -m core.surrogates score configs/<dataset>/score.<model>.yaml  # benchmark score
.venv/bin/python -m legend_optical_map_ml.benchmark configs/<dataset>/benchmark.yaml  # reads runs only
.venv/bin/python -m legend_optical_map_ml.run_summary RUN  # regenerates RUN/summary.md
.venv/bin/python -m legend_optical_map_ml.line_of_sight store STORE --geometry G.json --name los  # sidecar columns
.venv/bin/python -m legend_optical_map_ml.line_of_sight cache VIEW_DIR --geometry G.json --name los  # event-cache columns
.venv/bin/python -m legend_optical_map_ml.photon_path store STORE RERUN_RESULTS --name stage  # end_stage sidecars
.venv/bin/python -m legend_optical_map_ml.photon_path cache VIEW_DIR --results RERUN_RESULTS  # event-cache end_stage columns
```
Login nodes: one single-threaded process of up to ~15 min; real data, GP fits and training
go to Slurm (`docs/slurm.md`).

## Rules
- RESUM_FLEX rules apply: behaviour through YAML, explicit seeds, statistics from training
  roles only, test sets blinded (`unblind_test`), one never-overwritten `output_directory` per
  run (bump `_vN`).
- Data: use raw simulation outputs, not reboost maps. Exclude only truncated or broken files
  (`exclude_files`); keep voxels partly overlapping a Ge detector as normal voxels. New
  campaigns sample validation and test disjoint; don't add split rules to repair overlaps.
- Large intermediates go to `outputs/`.
- Style: ruff (line 100, E,F,I,B,UP, py311), type hints, a synthetic-fixture test per change.
  Check the code rather than guess; ask when intent or data format is unclear.

## Don't
- Don't read `.venv/`, raw LH5 files (inspect with a short h5py script), or arrays,
  checkpoints and plots in `outputs/`; read a run's `metrics.json`, `compute.json`,
  `experiment.json` or a benchmark `report.md`.
- Don't commit `outputs/` or data. Don't put application code, paths or configs into
  RESUM_FLEX.

## Workflow
After each finished, tested step: commit the code, tests, configs and docs you changed (stage
files explicitly, leave the user's uncommitted edits out) and push the current branch to
`origin`. Never commit `outputs/`.

## Keeping context current
- Facts about the code, data or datasets go into the matching doc (one topic per file, listed
  in the table above), not into memory or this file. New topic → new short file + a row in
  the table above.
- When you add, rename or remove modules, commands, datasets or rules, update this file and
  the doc in the same commit.
