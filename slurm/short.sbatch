#!/bin/bash
# Short-budget suite: run several trainings back-to-back in ONE job (same recipe, --epochs E), each evaluated on the test set.
# usage: sbatch -A <acct> -q <qos> -t 7:00:00 short.sbatch <epochs> <model:pre:seed> [<model:pre:seed> ...]
#SBATCH --job-name=s2n-short
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/scratch/%u/sen2naip/logs/%x-%j.out
set -uo pipefail
E=$1; shift
S=/scratch/$USER/sen2naip
export HF_HOME=$S/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
cd $S/code
if [ "${FIG:-0}" = 1 ]; then  # figures from the final 200-epoch models (wait <=45 min for their evaluation)
  for i in $(seq 90); do [ -f $S/results/sfg_pre_s0.csv ] && [ -f $S/results/sfg_scratch_s0.csv ] && break; sleep 30; done
  $S/env/bin/python make_figures.py --data $S/data/prepared --results $S/results --n 6 \
    --runs SOTA=$S/runs/sfg_scratch_s0 Ours=$S/runs/sfg_pre_s0 --out $S/results/figures || echo "figures failed"
fi
if [ "${REEVAL:-0}" = 1 ]; then  # re-score finished models with the brightness-corrected metric added
  for m in sfg_scratch_s0 sfg_pre_s0 $(ls $S/runs | grep _e50_ || true); do
    [ -f $S/runs/$m/final.pt ] && $S/env/bin/python evaluate.py --data $S/data/prepared --method $S/runs/$m --out $S/results/$m > /dev/null && echo "re-evaluated $m"
  done
fi
for spec in "$@"; do
  IFS=: read MODEL PRE SEED <<< "$spec"
  TAG=${MODEL}_$([ "$PRE" = 1 ] && echo pre || echo scratch)_e${E}_s${SEED}
  RUN=$S/runs/$TAG
  [ -f $S/results/$TAG.csv ] && { echo "skip $TAG (done)"; continue; }
  echo "=== $TAG start $(date)"
  $S/env/bin/python train.py --data $S/data/prepared --out $RUN --model $MODEL $([ "$PRE" = 1 ] && echo --pretrained) \
    --seed $SEED --epochs $E --workers 6 && \
  $S/env/bin/python evaluate.py --data $S/data/prepared --method $RUN --out $S/results/$TAG
  echo "=== $TAG end $(date)"
done
