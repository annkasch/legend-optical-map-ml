#!/bin/bash
# Train a neural field on a photon store on Perlmutter GPU nodes, from the repository root:
#   sbatch scripts/slurm/train_photon_field.sbatch configs/photon_<volume>/field_CONFIG.yaml
# Uses the NERSC pytorch module (CUDA PyTorch) with RESUM_FLEX and this package on PYTHONPATH
# (RESUM_FLEX checkout: RESUM_FLEX_ROOT if set, else the one installed into this checkout's
# .venv by the README setup; RESUM_PYTHON overrides that interpreter). All four GPUs of a node
# (whole node, so regular QOS):
#   sbatch -q regular -t HH:MM:SS --gpus-per-node=4 scripts/slurm/train_photon_field.sbatch CONFIG.yaml
# runs one rank per GPU with torchrun (DistributedDataParallel).
# Defaults: account m2676, shared QOS (1 GPU + 32 CPUs = a quarter node, billed as such), 15 min;
# -t HH:MM:SS for longer runs, -q debug only for quick checks (docs/slurm.md).
#SBATCH --account=m2676
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --time=00:15:00
#SBATCH --job-name=photon-field
#SBATCH --output=outputs/slurm_logs/%x-%j.out
set -euo pipefail
config=${1:?usage: sbatch scripts/slurm/train_photon_field.sbatch CONFIG.yaml}
cd "$SLURM_SUBMIT_DIR"
if [[ -n "${RESUM_FLEX_ROOT:-}" ]]; then
    resum=$(realpath "$RESUM_FLEX_ROOT")
else
    # The checkout the CPU jobs use: where this checkout's environment imports RESUM_FLEX from.
    python_exe=${RESUM_PYTHON:-.venv/bin/python}
    resum=$("$python_exe" -I -c \
        'import pathlib, core; print(pathlib.Path(core.__file__).resolve().parents[1])' \
        2>/dev/null) || resum=""
fi
if [[ -z "$resum" || ! -d "$resum/core" ]]; then
    echo "RESUM_FLEX checkout not found: set RESUM_FLEX_ROOT or install RESUM_FLEX into" \
        "${RESUM_PYTHON:-.venv/bin/python}'s environment (README setup)." >&2
    exit 2
fi
module load pytorch
export PYTHONPATH="$resum:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4
gpus=${SLURM_GPUS_PER_NODE:-1}
gpus=${gpus##*:}
echo "job $SLURM_JOB_ID on $(hostname), $gpus GPU(s), commits $(git rev-parse --short HEAD) / $(git -C "$resum" rev-parse --short HEAD), $config"
nvidia-smi -L
if [[ "$gpus" -gt 1 ]]; then
    srun --cpu-bind=none torchrun --standalone --nproc-per-node="$gpus" \
        -m core.surrogates stream "$config"
else
    srun --cpu-bind=none python -u -m core.surrogates stream "$config"
fi
