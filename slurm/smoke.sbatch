#!/bin/bash
#SBATCH --job-name=s2n-smoke
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/sen2naip/logs/%x-%j.out
set -euo pipefail
S=/scratch/$USER/sen2naip
export HF_HOME=$S/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
cd $S/code
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
PY=$S/env/bin/python
$PY -c "import torch,transformers;print('torch',torch.__version__,'cuda',torch.version.cuda,'tf',transformers.__version__,'gpu',torch.cuda.get_device_name(0))"
# 2) weight transfer + speed, fp32 and bf16, both models
for M in sfg swin2sr; do for A in none bf16; do
  $PY train.py --data $S/data/prepared --out $S/runs/smoke_${M}_${A} --model $M --pretrained --amp $A --max-iters 60 --workers 6
  rm -rf $S/runs/smoke_${M}_${A}
done; done
