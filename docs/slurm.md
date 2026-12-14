# Slurm jobs on Perlmutter

Login-node limits and general job settings: RESUM_FLEX `docs/nersc.md`. All scripts run from
the repository root, default to account m2676, `shared` QOS and 15 min, and log to
`outputs/slurm_logs/%x-%j.out` (`mkdir -p outputs/slurm_logs` first). CPU scripts use
`.venv/bin/python` (override with `RESUM_PYTHON`).

Queue: `debug` and `regular` give and bill whole nodes (128 cores, 256 CPUs, also when a job
asks for 32 CPUs; `sacct` `AllocTRES` billing=256); `shared` bills only the CPUs (and GPUs)
asked, so `compute.json` core-hours are what the job costs.

Which queue, per job (memory: ~1.9 GB per CPU in shared, 32 CPUs = 61 GB, enough for every run
so far; debug at most 30 min; shared at most 48 h and one node):
1. Jobs of <= 10 min (smoke runs, timing tests, quick checks): `-q debug`; the whole node costs
   at most ~0.15 node-hours more than shared.
2. Longer jobs: ask for the start estimate, which submits nothing:
   `sbatch --test-only scripts/slurm/SCRIPT.sbatch ARGS` (shared, the default) and the same
   with `-q debug` or `-q regular`. `squeue --start -u $USER` shows it for waiting jobs. The
   estimate assumes every queued job runs to its limit, so the real start is usually earlier.
3. Shared starts within 4 h: submit as is (shared). Otherwise `-q debug` if the job fits in
   30 min, else `-q regular`: 8x the cost of a 32-CPU shared job, but it starts now.
Jobs that fill whole nodes (all four GPUs, several nodes) use `-q regular` (or `debug`).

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
  -t 01:00:00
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
