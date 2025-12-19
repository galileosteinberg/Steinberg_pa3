#!/bin/bash
#SBATCH --job-name=code_eval
#SBATCH --partition=gpu48g
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH -o logs/code_eval_%j.out
#SBATCH -e logs/code_eval_%j.err

# Code Generation Evaluation-Only Job Script
# Usage: sbatch scripts/run_eval_code.sh <checkpoint_dir> [eval_samples]
# Example: sbatch scripts/run_eval_code.sh outputs/code_r8_t10
# Example: sbatch scripts/run_eval_code.sh outputs/code_r8_t10 1000

# Required argument: checkpoint directory
CHECKPOINT_DIR=${1:?Error: Please provide checkpoint directory as first argument}
EVAL_SAMPLES=${2:-}  # Optional: number of samples (empty = all)

# Use fast SSD for caches
export HF_HOME=/data/$(whoami)/.cache/huggingface
export UV_CACHE_DIR=/data/$(whoami)/.cache/uv
export TRANSFORMERS_CACHE=/data/$(whoami)/.cache/huggingface
export CUDA_VISIBLE_DEVICES=0

# Create cache directories on SSD
mkdir -p /data/$(whoami)/.cache/huggingface
mkdir -p /data/$(whoami)/.cache/uv

# Create project directory on SSD and sync files
PROJECT_DIR=/data/$(whoami)/Steinberg_pa3
mkdir -p $PROJECT_DIR
rsync -a --exclude='.venv' --exclude='cache' --exclude='__pycache__' $SLURM_SUBMIT_DIR/ $PROJECT_DIR/

# Change to SSD project directory
cd $PROJECT_DIR

# Create logs directory
mkdir -p logs

# Sync environment on SSD
uv sync

echo "============================================"
echo "Verifying SSD Setup"
echo "============================================"
echo "HF_HOME: $HF_HOME"
echo "Working directory: $(pwd)"
echo "Filesystem check (should show /data):"
df -h . | head -2
echo "============================================"

echo "============================================"
echo "Code Generation Evaluation Job Started"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Checkpoint Dir: $CHECKPOINT_DIR"
echo "Eval Samples: ${EVAL_SAMPLES:-all}"
echo "Date: $(date)"
echo "============================================"

# Check GPU
nvidia-smi

# Build eval command
EVAL_CMD="uv run python eval_code.py --checkpoint_dir $CHECKPOINT_DIR --cache_dir /data/$(whoami)/.cache/huggingface --use_4bit"

if [ -n "$EVAL_SAMPLES" ]; then
    EVAL_CMD="$EVAL_CMD --eval_samples $EVAL_SAMPLES"
fi

echo "Running: $EVAL_CMD"
$EVAL_CMD

# Copy results back to home directory
rsync -a $PROJECT_DIR/outputs/ $SLURM_SUBMIT_DIR/outputs/
rsync -a $PROJECT_DIR/logs/ $SLURM_SUBMIT_DIR/logs/

echo "============================================"
echo "Job Completed: $(date)"
echo "============================================"
