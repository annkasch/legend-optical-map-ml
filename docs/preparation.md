# Data preparation

Preparation turns a data config into a prepared view (`pipeline.py`). It caches new or
changed LH5 files (`docs/event-cache.md`), assigns roles, fits normalization and writes the
view and split metadata; it never trains.

```python
from legend_optical_map_ml import prepare_optical_data
from legend_optical_map_ml.config import load_optical_config

prepared = prepare_optical_data(load_optical_config("configs/voxel_sets_x+365+485_y+315+435_z+297.5+452.5_5mm/data.yaml"))
```

Usually not needed by hand: a run config with `data_config` calls
`ensure_prepared_optical_data` before loading data.

## Keeping prepared data in sync

The run's `data_directory` must be one of the data YAML's views: `output_directory` or
`output_directory/views/<name>` (`docs/data-config.md`). Each run compares the data YAML with
each view's `config.json` (written only by preparation) and the raw files with
`source_stamp.json` (path, size, mtime per file). If both match for every view, no raw file is
read. Otherwise file contents are checked and the stale views are rebuilt (a raw-file change
makes all of them stale), reading only files missing from the cache; all views share one
split. Compatible existing role assignments are kept; explicit split policies take
precedence; invalid inputs and conflicting voxel groups raise. Whether data were regenerated
is recorded in the run's `experiment.json`.

Jobs started together on stale data (e.g. several seeds after a YAML change) prepare once:
the rebuild holds `output_directory/.prepare.lock` (a directory, created atomically, so it
also works across nodes; `owner.json` names host and pid). The other jobs print whom they wait
for, then find the views current and reuse them. The holder touches the lock every 30 s; a
lock untouched for 10 min is left from a killed job and is taken over, no manual cleanup.

## What preparation computes

- Label: `stp/optical/evtid` is matched to `vtx/evtid`; an event is 1 if any configured
  detector recorded a hit (multiple hits count once). Inputs have one primary per event
  (`vtx/n_part == 1`).
- θ = voxel centre; φ = vertex offset from the centre and momentum components (per config).
- Normalization from streaming moments over the training files (`evt_train`), applied to every
  role and fidelity. From the same moments, once per view, the spread (standard deviation) of
  every normalized θ and φ column goes to RESUM_FLEX `scale_imbalance`: it warns when spreads
  differ by more than 10× (only possible with `minmax` or `none`; constant columns ignored) and
  the record is stored as `scale_check` in `normalization.json`. Batches are not checked (they
  are rebuilt at every training step). The photon store always standardizes, so it has no check.
- The view (`view.npy`, `view.json`) lists each file's partition, fidelity, path and sha256. `code.json`
  records the code that prepared it (`outputs.md`, Code provenance).
  `load_partition(directory, partition, fidelity)` builds the normalized `StandardBatch`
  (φ float32) with a provenance sha256 over the files and `view.json`, and checks that the
  cache still holds the same file contents.

## Unlabeled inputs and context-free inference

Simulations without optical output (vertex and momentum only, e.g. `LF_primaries`) go into
`rate_unlabeled`. The cache marks them `labeled = False`; reading their labels or hits raises,
and preparation fails if one lands in a labeled role. They load only through
`OpticalView(dir).load_inputs(partition, fidelity)`; the labels there are zero placeholders
and must never be scored.

```bash
.venv/bin/python -m core.surrogates predict RUN/checkpoints/best DATA_DIR rate_unlabeled --threads 8
```

writes `RUN/inference/best/rate_unlabeled_lf.{npz,json}`: per voxel the file, centre,
normalized θ, event count and `mean_probability`, plus provenance. Only context-free models
(mlp, transformer, bdt); results are never overwritten. Predict voxels the model was not
trained on.
