#!/bin/bash
# Run training or standalone MFGP on a Perlmutter CPU node, from the repository root:
#   sbatch scripts/slurm/train_surrogate.sbatch configs/CONFIG.yaml [train|mfgp|binomial|within_point|residual|score] [ARGS...]
# ARGS go to the stage, e.g. `train --run-seed 1` (the seed1 run of a seed0 config; also score).
# After a successful train or score stage the job also writes RUN/summary.md.
# Install resum-flex and this package into the same environment as described in README.md.
# The default interpreter is this checkout's .venv/bin/python; set RESUM_PYTHON to an
# executable path to override.
# BLAS threads default to 1 (training); GP fits on thousands of voxels profit from more:
#   BLAS_THREADS=32 sbatch scripts/slurm/train_surrogate.sbatch GP.yaml mfgp
# Defaults: account m2676, shared QOS (32 CPUs = 16 cores, billed as such), 15 min. Set the
# time on the command line, e.g.
#   sbatch -t 02:00:00 scripts/slurm/train_surrogate.sbatch CONFIG.yaml
# Quick checks (<= ~10 min) may use -q debug; debug and regular bill the whole node (docs/slurm.md).
#SBATCH --account=m2676
#SBATCH --constraint=cpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=00:15:00
#SBATCH --job-name=resum-train
#SBATCH --output=outputs/slurm_logs/%x-%j.out
set -euo pipefail
config=${1:?usage: sbatch scripts/slurm/train_surrogate.sbatch CONFIG.yaml [train|mfgp|binomial|within_point|residual|score]}
command=${2:-train}
shift $(( $# < 2 ? $# : 2 ))  # the rest are stage arguments
case "$command" in
    train|mfgp|binomial|within_point|residual|score) ;;
    *) echo "Unknown command '$command'; choose train, mfgp, binomial, within_point, residual or score." >&2; exit 2 ;;
esac
cd "$SLURM_SUBMIT_DIR"
# torch threads: training_threads (training steps, last-layer fit; default 1) and
# evaluation_threads (evaluation passes) in the run config; BLAS_THREADS below for numpy/GPs.
threads=${BLAS_THREADS:-1}
export OMP_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=$threads MKL_NUM_THREADS=$threads
python_exe=${RESUM_PYTHON:-.venv/bin/python}
if [[ ! -x "$python_exe" ]]; then
    echo "Python interpreter '$python_exe' not found or not executable; see the README setup instructions." >&2
    exit 2
fi
echo "job $SLURM_JOB_ID on $(hostname), commit $(git rev-parse --short HEAD), $command $config $*, $threads BLAS threads"
srun --cpu-bind=none "$python_exe" -u -m core.surrogates "$command" "$config" "$@"
# After train and score: regenerate RUN/summary.md (docs/run-summary.md). A failing summary
# is reported only; the job's results are already written.
if [[ "$command" == train || "$command" == score ]]; then
    seed=()
    while (( $# )); do
        case "$1" in
            --run-seed) seed=(--run-seed "${2:-}"); shift $(( $# < 2 ? 1 : 2 )) ;;
            --run-seed=*) seed=(--run-seed "${1#*=}"); shift ;;
            *) shift ;;
        esac
    done
    "$python_exe" -m legend_optical_map_ml.run_summary --config "$config" --stage "$command" \
        "${seed[@]}" || echo "run summary not written (see above); the $command results are" \
        "unaffected: python -m legend_optical_map_ml.run_summary RUN" >&2
fi
