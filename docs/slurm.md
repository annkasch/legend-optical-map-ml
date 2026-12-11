# Slurm jobs on Perlmutter

Login-node limits and general job settings: RESUM_FLEX `docs/nersc.md`. All scripts run from
the repository root, default to account m2676, `debug` QOS and 15 min, and log to
`outputs/slurm_logs/%x-%j.out` (`mkdir -p outputs/slurm_logs` first). CPU scripts use
`.venv/bin/python` (override with `RESUM_PYTHON`).

Queue: every job that fits debug (at most 30 min and a few nodes; a stream field takes ~5 min)
goes to `debug`, with a limit sized to the expected run time; this holds for real runs and
simulation campaigns too (split an array job to respect debug's per-user job limit). Use
`-q regular -t HH:MM:SS` only for jobs that need longer or more nodes, e.g. GP fits; regular
queue waits can take hours.

| Script | Runs |
|---|---|
| `train_surrogate.sbatch CONFIG.yaml [train\|mfgp\|binomial\|within_point\|residual\|score] [ARGS...]` | CPU node, one stage; `BLAS_THREADS` (default 1); ARGS go to the stage, e.g. `train --run-seed 1`; after `train` and `score` it also writes `RUN/summary.md` (`run-summary.md`; a failing summary does not fail the job) |
| `predict_surrogate.sbatch CHECKPOINT DATA_DIR PARTITION [options]` | CPU node, context-free mean prediction |
| `submit_surrogate_pipeline.sh RUN.yaml GP.yaml [sbatch options]` | train → predict → MFGP as dependent jobs |
| `train_photon_field.sbatch CONFIG.yaml` | GPU node, `core.surrogates stream`; NERSC `pytorch` module, RESUM_FLEX from `RESUM_FLEX_ROOT`, else the checkout installed into `.venv` (README setup; same as the CPU jobs); `--gpus-per-node=4` runs DDP via torchrun |
| `line_of_sight.sbatch store\|cache STORE\|VIEW_DIR GEOMETRY.json [NAME]` | CPU node (128 workers), line-of-sight columns (`docs/line-of-sight.md`): `store` = sidecars for every shard of a photon store, `cache` = event-cache columns for the files of a prepared voxel view; NAME defaults to `los` |

GP fits need many BLAS threads: `BLAS_THREADS=32` for `mfgp` / `binomial` (with 1 thread
the LBNL binomial GP timed out after 4 h; with 32 it took 34 min). Give a long time limit only
to the stage that needs it: queue wait grows with the limit, and a pending job's limit can be
lowered with `scontrol` but usually not raised.

## Dependent pipeline

```bash
scripts/slurm/submit_surrogate_pipeline.sh \
  configs/voxel_sets_x+300+500_y-100+100_z-100+100_5mm/mlp_bll.lf1.theta_absolute_stage.lr3e-3.yaml \
  configs/voxel_sets_x+300+500_y-100+100_z-100+100_5mm/mfgp.mlp_bll_lf1_stage.log.hetnoise.yaml \
  -q regular -t 01:00:00
```

The wrapper reads the run directory, data directory, model-mean partition, fidelity and
inference path from the two YAMLs. It needs a context-free model and one `model_mean` GP
level, submits three jobs with `afterok` dependencies and prints their IDs (`squeue -j ID`).
The training output directory must be empty and the inference output must not exist yet. A
failed stage leaves the later jobs blocked. Options after the configs apply to all three
jobs; `PREDICT_THREADS` (default 8) sets the prediction workers, `GP_BLAS_THREADS` (default
32) the MFGP BLAS threads, `GP_TIME` (e.g. `12:00:00`) the MFGP job's own time limit.

Compute per run (`compute.json`, or `sacct` for older jobs) enters the benchmark
(`docs/benchmark.md`).
