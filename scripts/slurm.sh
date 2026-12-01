#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo 'Usage: sbatch [allocation flags] scripts/slurm.sh DATA_CACHE RUN_DIR PLAN DEADLINE_ISO8601' >&2
  exit 2
fi
if [[ ${SLURM_NTASKS:-0} != 12 ]]; then
  echo 'Request exactly 12 tasks with one H100 per task for this launch script.' >&2
  exit 2
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONUNBUFFERED=1
mkdir -p "$2"

srun --ntasks=12 --gpus-per-task=1 --kill-on-bad-exit=1 \
  --output="$2/slurm-worker-%t.log" --error="$2/slurm-worker-%t.err" \
  "${PYTHON:-python}" -u -m pv_sweep worker --workers 12 \
  --dataset "$1" --run "$2" --plan "$3" --until "$4" \
  --cpu-threads "$OMP_NUM_THREADS" --telemetry-seconds 10
