#!/bin/bash
#SBATCH --job-name=llp_continual
#SBATCH --output=logs/llp-%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=20:00:00
#SBATCH --array=0-2

mkdir -p logs results
export PYTHONPATH="$PWD:$PYTHONPATH"

case $SLURM_ARRAY_TASK_ID in
    0) uv run --offline exp_virtual_drift.py ;;
    1) uv run --offline exp_real_drift.py ;;
    2) uv run --offline exp_total_drift.py ;;
esac