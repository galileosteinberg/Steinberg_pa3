#!/bin/bash
#SBATCH --job-name=pa3_exp
#SBATCH --partition=gpu48g
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH -o logs/exp_%j.out
#SBATCH -e logs/exp_%j.err

# Single Experiment Script
# Usage: sbatch scripts/run_single_experiment.sh <task> <lora_r> <train_size>
# task: "qa" or "code"
# Example: sbatch scripts/run_single_experiment.sh qa 8 1.0
# Example: sbatch scripts/run_single_experiment.sh code 16 0.5

TASK=${1:-qa}
LORA_R=${2:-8}
TRAIN_SIZE=${3:-1.0}

# Create directories
mkdir -p logs outputs cache

cd $SLURM_SUBMIT_DIR

echo "============================================"
echo "PA3 Experiment Started"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Task: $TASK"
echo "LoRA Rank: $LORA_R"
echo "Train Size: $TRAIN_SIZE"
echo "Date: $(date)"
echo "============================================"

# Check GPU
nvidia-smi

# Set environment
export HF_HOME=./cache
export TRANSFORMERS_CACHE=./cache
export CUDA_VISIBLE_DEVICES=0

# Activate environment
source .venv/bin/activate

# Output directory
TRAIN_SIZE_INT=$(echo "$TRAIN_SIZE * 100" | bc | cut -d. -f1)
OUTPUT_DIR="outputs/${TASK}_r${LORA_R}_t${TRAIN_SIZE_INT}"

echo "Output directory: $OUTPUT_DIR"

if [ "$TASK" == "qa" ]; then
    echo "Running QA training..."
    uv run python train_qa.py \
        --lora_r $LORA_R \
        --train_size $TRAIN_SIZE \
        --output_dir $OUTPUT_DIR \
        --cache_dir ./cache \
        --num_epochs 3 \
        --batch_size 16 \
        --eval_base \
        --fp16

elif [ "$TASK" == "code" ]; then
    echo "Running Code Generation training..."
    uv run python train_code.py \
        --lora_r $LORA_R \
        --train_size $TRAIN_SIZE \
        --output_dir $OUTPUT_DIR \
        --cache_dir ./cache \
        --num_epochs 3 \
        --batch_size 4 \
        --gradient_accumulation_steps 4 \
        --use_4bit \
        --eval_base \
        --fp16

else
    echo "Unknown task: $TASK"
    echo "Use 'qa' or 'code'"
    exit 1
fi

echo "============================================"
echo "Job Completed: $(date)"
echo "============================================"
