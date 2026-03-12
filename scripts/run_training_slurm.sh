#!/bin/bash
#SBATCH --job-name=flight_delay_training
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mail-type=ALL
#SBATCH --mail-user=udwbr@student.kit.edu
#SBATCH --mem=128200
#SBATCH --time=72:00:00
#SBATCH --partition=gpu_mi300
#SBATCH --gres=gpu:1

# Load necessary modules
# Hinweis: Modulnamen können auf v3.0 leicht abweichen, ggf. 'module avail' prüfen
module purge
module load compiler/gnu
module load devel/cuda
module load devel/python

# Ensure we are in the right directory
cd ..

# Activate virtual environment
source venv/bin/activate

# Run the training pipeline
# - Trainiert Random Forest, XGBoost und LightGBM
# - Nutzt GPU für XGBoost/LightGBM (--device gpu)
# - Hyperparameter-Tuning ist standardmäßig aktiv (siehe config)
echo "Starting training job..."

# Training not on Corona, Evaluate on Corona and not on Corona
python -m src.cli \
    --models random_forest xgboost lightgbm \
    --device gpu \
    --log-level INFO \
    --train-years 2019 \
    --val-years 2020 \
    --test-years 2022 \
    --force-retrain

# Train on Corona, Evaluate on Corona and not on Corona
python -m src.cli \
    --models random_forest xgboost lightgbm \
    --device gpu \
    --log-level INFO \
    --train-years 2020 \
    --val-years 2021 \
    --test-years 2022 \
    --force-retrain

echo "Job finished."
