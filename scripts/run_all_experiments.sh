#!/bin/bash
# Submit all experiments to Slurm
# Usage: bash scripts/run_all_experiments.sh

echo "Submitting all PA3 experiments..."
echo "=================================="

# Create logs directory
mkdir -p logs

# Define experiment configurations
LORA_RANKS=(4 8 16)
TRAIN_SIZES=(0.3 0.5 1.0)

echo ""
echo "Submitting QA experiments..."
echo "----------------------------"

for lora_r in "${LORA_RANKS[@]}"; do
    for train_size in "${TRAIN_SIZES[@]}"; do
        echo "Submitting QA: r=${lora_r}, train_size=${train_size}"
        sbatch scripts/run_qa.sh $lora_r $train_size
        sleep 1  # Small delay between submissions
    done
done

echo ""
echo "Submitting Code Generation experiments..."
echo "-----------------------------------------"

for lora_r in "${LORA_RANKS[@]}"; do
    for train_size in "${TRAIN_SIZES[@]}"; do
        echo "Submitting Code: r=${lora_r}, train_size=${train_size}"
        sbatch scripts/run_code.sh $lora_r $train_size
        sleep 1  # Small delay between submissions
    done
done

echo ""
echo "=================================="
echo "All experiments submitted!"
echo "Check job status with: squeue -u \$USER"
echo "View logs in: logs/"
echo "=================================="
