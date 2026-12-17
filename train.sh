#!/bin/bash
#PBS -N bicausal_train
#PBS -q workq
#PBS -l nodes=1:ppn=8
#PBS -l ngpus=1
#PBS -l mem=32gb
#PBS -l walltime=48:00:00
#PBS -j oe
#PBS -o train_job.log

# 1. Switch to project directory
if [ -n "$PBS_O_WORKDIR" ]; then
    cd "$PBS_O_WORKDIR"
else
    cd "$(dirname "$0")"
fi

# 2. Point directly to your conda environment's python
PYTHON_ENV="/home/s_divya2/miniconda3/envs/groupformer_mamba/bin/python"

export LD_LIBRARY_PATH=/home/s_divya2/miniconda3/envs/groupformer_mamba/lib:$LD_LIBRARY_PATH
export PYTHONUNBUFFERED=1

echo "=== Job started on $(hostname) at $(date) ==="
echo "=== Working directory: $(pwd) ==="
echo "=== Python path: $($PYTHON_ENV -c "import sys; print(sys.executable)") ==="

# Check PyTorch and GPU recognition
$PYTHON_ENV -c "import torch; print('PyTorch version:', torch.__version__, '| CUDA available:', torch.cuda.is_available())"

nvidia-smi

# 3. Run training with your conda environment's Python
$PYTHON_ENV main.py train --mode train --cfg configs/volleyball_config.yml

echo "=== Job finished at $(date) ==="

