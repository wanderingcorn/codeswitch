#!/bin/bash
#SBATCH --job-name=cs-sweep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=23
#SBATCH --output=logs/%x_%A_%a.out

source ~/codeswitch/.venv/bin/activate
cd ~/codeswitch
export TORCHDYNAMO_DISABLE=1
export TOKENIZERS_PARALLELISM=false

# python -u -m codeswitch.eval_switch out/all_qwen_8k_dur02

LINE=$(grep -vE '^\s*(#|$)' grid.txt | sed -n "${SLURM_ARRAY_TASK_ID}p")
read -r NAME MODEL OVERRIDES <<< "$LINE"
echo "== $NAME | $MODEL | $OVERRIDES =="
python -u run.py --name "$NAME" --model "$MODEL" --set $OVERRIDES