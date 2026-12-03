#!/usr/bin/env bash
# Line-of-sight sidecar columns for every shard of a photon store on a Perlmutter CPU node
# (docs/line-of-sight.md), from the repository root:
#   sbatch scripts/slurm/line_of_sight.sbatch STORE GEOMETRY.json [NAME]
# NAME defaults to los; one worker process per CPU of the task. The environment defaults to
# this checkout's .venv/bin/python; set RESUM_PYTHON to override.
#SBATCH --account=m2676
#SBATCH --constraint=cpu
#SBATCH --qos=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=00:20:00
#SBATCH --job-name=line-of-sight
#SBATCH --output=outputs/slurm_logs/%x-%j.out
set -euo pipefail

store=${1:?usage: line_of_sight.sbatch STORE GEOMETRY.json [NAME]}
geometry=${2:?usage: line_of_sight.sbatch STORE GEOMETRY.json [NAME]}
name=${3:-los}
cd "$SLURM_SUBMIT_DIR"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python_exe=${RESUM_PYTHON:-.venv/bin/python}
if [[ ! -x "$python_exe" ]]; then
    echo "Python interpreter '$python_exe' not found or not executable; see README setup." >&2
    exit 2
fi
workers=${SLURM_CPUS_PER_TASK:-1}
echo "job $SLURM_JOB_ID on $(hostname), commit $(git rev-parse --short HEAD), $workers workers"
srun "$python_exe" -m legend_optical_map_ml.line_of_sight store "$store" \
    --geometry "$geometry" --name "$name" --workers "$workers"
