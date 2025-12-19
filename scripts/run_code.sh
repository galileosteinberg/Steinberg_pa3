#!/bin/bash
#SBATCH --job-name=code_train
#SBATCH --partition=gpu48g
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH -o logs/code_%j.out
#SBATCH -e logs/code_%j.err

# Code Generation Training Job Script
# Usage: sbatch scripts/run_code.sh [lora_r] [train_size]
# Example: sbatch scripts/run_code.sh 8 1.0

# Default values
LORA_R=${1:-8}
TRAIN_SIZE=${2:-1.0}

# Use fast SSD for caches (not slow home directory HDD)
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

# Create logs and outputs directories
mkdir -p logs outputs

# Sync environment on SSD
uv sync

echo "============================================"
echo "Verifying SSD Setup"
echo "============================================"
echo "HF_HOME: $HF_HOME"
echo "UV_CACHE_DIR: $UV_CACHE_DIR"
echo "TRANSFORMERS_CACHE: $TRANSFORMERS_CACHE"
echo "Working directory: $(pwd)"
echo ""
echo "Filesystem check (should show /data):"
df -h . | head -2
echo ""
echo "Cache directories on SSD:"
ls -la /data/$(whoami)/.cache/ 2>/dev/null || echo "Cache dir not yet populated"
echo "============================================"

echo "============================================"
echo "Code Generation Training Job Started"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "LoRA Rank: $LORA_R"
echo "Train Size: $TRAIN_SIZE"
echo "Working Dir: $(pwd)"
echo "Date: $(date)"
echo "============================================"

# Check GPU
nvidia-smi

# Create output directory name based on config
OUTPUT_DIR="outputs/code_r${LORA_R}_t$(echo $TRAIN_SIZE | sed 's/\.//')"

echo "Output directory: $OUTPUT_DIR"

# Run training
# Note: Using 4-bit quantization to fit Mellum-4b in GPU memory
uv run python train_code.py \
    --lora_r $LORA_R \
    --train_size $TRAIN_SIZE \
    --output_dir $OUTPUT_DIR \
    --cache_dir /data/$(whoami)/.cache/huggingface \
    --num_epochs 3 \
    --batch_size 4 \
    --gradient_accumulation_steps 4 \
    --learning_rate 2e-4 \
    --use_4bit \
    --eval_base \
    --fp16

# Copy results back to home directory
rsync -a $PROJECT_DIR/outputs/ $SLURM_SUBMIT_DIR/outputs/
rsync -a $PROJECT_DIR/logs/ $SLURM_SUBMIT_DIR/logs/

echo "============================================"
echo "Job Completed: $(date)"
echo "============================================"
