#!/bin/bash
#SBATCH --job-name=llp_tabular
#SBATCH --output=logs/tabular-%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --array=0-23
#SBATCH --mail-user=huw.day@bristol.ac.uk
#SBATCH --mail-type=END,FAIL

# Place right after #SBATCH directives:
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mkdir -p logs
export PYTHONPATH="$PWD:$PYTHONPATH"

# Grid: 2 datasets x 3 strategies x 4 budgets (24 tasks)
# (Evaluated on L_prop first, which performs best under bag constraints)
DATASETS=("electricity" "covertype")
STRATEGIES=("medoid" "uncertainty" "random")
BUDGETS=(50 100 200 500)

NUM_BUDGETS=${#BUDGETS[@]}
NUM_STRATS=${#STRATEGIES[@]}

BUDGET_IDX=$(( SLURM_ARRAY_TASK_ID % NUM_BUDGETS ))
TMP=$(( SLURM_ARRAY_TASK_ID / NUM_BUDGETS ))
STRAT_IDX=$(( TMP % NUM_STRATS ))
DATASET_IDX=$(( TMP / NUM_STRATS ))

CHOSEN_DATASET=${DATASETS[$DATASET_IDX]}
CHOSEN_STRAT=${STRATEGIES[$STRAT_IDX]}
CHOSEN_BUDGET=${BUDGETS[$BUDGET_IDX]}

echo "Running Tabular Task ${SLURM_ARRAY_TASK_ID}: Dataset=${CHOSEN_DATASET}, Strat=${CHOSEN_STRAT}, Budget=${CHOSEN_BUDGET}"

uv run train_active_llp.py \
    --dataset "${CHOSEN_DATASET}" \
    --loss "prop" \
    --strategy "${CHOSEN_STRAT}" \
    --budget "${CHOSEN_BUDGET}" \
    --seed 42 \
    --epochs 20 \
    --data_dir "./data_tabular" \
    --output_dir "./results_active"