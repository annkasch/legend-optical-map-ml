#!/usr/bin/env bash
# Line-of-sight columns on a Perlmutter CPU node (docs/line-of-sight.md), from the repository
# root:
#   sbatch scripts/slurm/line_of_sight.sbatch store STORE GEOMETRY.json [NAME]
#     sidecar columns for every shard of a photon store
#   sbatch scripts/slurm/line_of_sight.sbatch cache VIEW_DIR GEOMETRY.json [NAME]
#     event-cache columns for the files of a prepared voxel view (before preparing a view with
#     phi.line_of_sight)
# NAME defaults to los; one worker process per CPU of the task. The environment defaults to
# this checkout's .venv/bin/python; set RESUM_PYTHON to override. Defaults: shared QOS (128 CPUs
# = half a node, billed as such), 20 min; -t HH:MM:SS for longer (docs/slurm.md).
#SBATCH --account=m2676
#SBATCH --constraint=cpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=00:20:00
#SBATCH --job-name=line-of-sight
#SBATCH --output=outputs/slurm_logs/%x-%j.out
set -euo pipefail

usage="usage: line_of_sight.sbatch store|cache STORE|VIEW_DIR GEOMETRY.json [NAME]"
mode=${1:?$usage}
target=${2:?$usage}
geometry=${3:?$usage}
name=${4:-los}
if [[ "$mode" != store && "$mode" != cache ]]; then
    echo "$usage" >&2
    exit 2
fi
cd "$SLURM_SUBMIT_DIR"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python_exe=${RESUM_PYTHON:-.venv/bin/python}
if [[ ! -x "$python_exe" ]]; then
    echo "Python interpreter '$python_exe' not found or not executable; see README setup." >&2
    exit 2
fi
workers=${SLURM_CPUS_PER_TASK:-1}
echo "job $SLURM_JOB_ID on $(hostname), commit $(git rev-parse --short HEAD), $workers workers"
srun "$python_exe" -m legend_optical_map_ml.line_of_sight "$mode" "$target" \
    --geometry "$geometry" --name "$name" --workers "$workers"
