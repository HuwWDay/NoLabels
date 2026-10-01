#!/bin/bash
#SBATCH --job-name=llp_active
#SBATCH --output=logs/active-%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:30:00
#SBATCH --array=0-23
#SBATCH --mail-user=huw.day@bristol.ac.uk
#SBATCH --mail-type=END,FAIL

mkdir -p logs
export PYTHONPATH="$PWD:$PYTHONPATH"

# Grid configuration: 2 losses x 3 strategies x 4 budgets
LOSSES=("prop" "ul")
STRATEGIES=("medoid" "uncertainty" "random")
BUDGETS=(50 100 200 500)

NUM_BUDGETS=${#BUDGETS[@]}
NUM_STRATS=${#STRATEGIES[@]}

# Decode array index
BUDGET_IDX=$(( SLURM_ARRAY_TASK_ID % NUM_BUDGETS ))
TMP=$(( SLURM_ARRAY_TASK_ID / NUM_BUDGETS ))
STRAT_IDX=$(( TMP % NUM_STRATS ))
LOSS_IDX=$(( TMP / NUM_STRATS ))

CHOSEN_LOSS=${LOSSES[$LOSS_IDX]}
CHOSEN_STRAT=${STRATEGIES[$STRAT_IDX]}
CHOSEN_BUDGET=${BUDGETS[$BUDGET_IDX]}

echo "Running Active Array Job ${SLURM_ARRAY_TASK_ID}: Loss=${CHOSEN_LOSS}, Strat=${CHOSEN_STRAT}, Budget=${CHOSEN_BUDGET}"

uv run train_active_llp.py \
    --loss "${CHOSEN_LOSS}" \
    --strategy "${CHOSEN_STRAT}" \
    --budget "${CHOSEN_BUDGET}" \
    --seed 42 \
    --epochs 20 \
    --data_dir "./data" \
    --output_dir "./results_active"