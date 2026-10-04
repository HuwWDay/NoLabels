#!/bin/bash
#SBATCH --job-name=llp_continual
#SBATCH --output=logs/llp-%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=10:00:00
#SBATCH --array=0-9
#SBATCH --mail-user=huw.day@bristol.ac.uk
#SBATCH --mail-type=END,FAIL

# Create output log directory if it doesn't exist
mkdir -p logs

# Set Python environment path to current working directory
export PYTHONPATH="$PWD:$PYTHONPATH"

#uv run exp_virtual_drift.py
uv run exp_real_drift.py
#uv run exp_total_drift.py