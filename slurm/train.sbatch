#!/bin/bash
# usage: sbatch [--account=courses --qos=course --time=36:00:00 | --account=general --qos=general --time=12:00:00] \
#        train.sbatch <model: sfg|swin2sr> <pretrained: 0|1> <seed> [amp: none|bf16]
#SBATCH --job-name=s2n-train
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/scratch/%u/sen2naip/logs/%x-%j.out
set -euo pipefail
MODEL=$1; PRE=$2; SEED=$3; AMP=${4:-none}
S=/scratch/$USER/sen2naip
export HF_HOME=$S/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
TAG=${MODEL}_$([ "$PRE" = 1 ] && echo pre || echo scratch)_s${SEED}
RUN=$S/runs/$TAG
cd $S/code
# stop ~25 min before the wall limit, then resubmit self with the same account/qos/time
LIMIT_MIN=$(squeue -j $SLURM_JOB_ID -h -o %l | awk -F'[-:]' '{ if (NF==4) print $1*1440+$2*60+$3; else if (NF==3) print $1*60+$2; else print $1 }')
BUDGET=$(( LIMIT_MIN - 25 ))
PREFLAG=$([ "$PRE" = 1 ] && echo --pretrained || true)
$S/env/bin/python train.py --data $S/data/prepared --out $RUN --model $MODEL $PREFLAG --seed $SEED --amp $AMP \
  --workers 6 --max-minutes $BUDGET
if [ -f $RUN/DONE ]; then
  $S/env/bin/python evaluate.py --data $S/data/prepared --method $RUN --out $S/results/$TAG
else
  sbatch --account=$SLURM_JOB_ACCOUNT --qos=$(squeue -j $SLURM_JOB_ID -h -o %q) --time=$(squeue -j $SLURM_JOB_ID -h -o %l) \
    --job-name=$SLURM_JOB_NAME $S/code/../slurm/train.sbatch $MODEL $PRE $SEED $AMP
fi
