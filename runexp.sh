#!/bin/bash
#SBATCH --job-name=llp_continual
#SBATCH --output=logs/llp-%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-9
#SBATCH --mail-user=huw.day@bristol.ac.uk
#SBATCH --mail-type=END,FAIL

# Create output log directory if it doesn't exist
mkdir -p logs

# Set Python environment path to current working directory
export PYTHONPATH="$PWD:$PYTHONPATH"

# Define configurations to run across the array (2 losses x 5 seeds = 10 tasks)
LOSSES=("prop" "ul")
SEEDS=(42 123 456 789 999)

NUM_SEEDS=${#SEEDS[@]}
LOSS_IDX=$(( SLURM_ARRAY_TASK_ID / NUM_SEEDS ))
SEED_IDX=$(( SLURM_ARRAY_TASK_ID % NUM_SEEDS ))

CHOSEN_LOSS=${LOSSES[$LOSS_IDX]}
CHOSEN_SEED=${SEEDS[$SEED_IDX]}

echo "Running Array Task ID ${SLURM_ARRAY_TASK_ID}: Loss=${CHOSEN_LOSS}, Seed=${CHOSEN_SEED}"

# Run training driver via uv
uv run train_llp.py \
    --loss "${CHOSEN_LOSS}" \
    --seed "${CHOSEN_SEED}" \
    --epochs 20 \
    --data_dir "./data"