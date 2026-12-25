#!/bin/bash -l
#SBATCH --job-name=decontext-ragtime1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:2
#SBATCH --constraint=80gb
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=4-00:00:00
#SBATCH --array=0-15%1
#SBATCH --output=logs/%x-%A-%a.out
#SBATCH --error=logs/%x-%A-%a.err

# Decompose RAGTIME1 (all languages, in mlir.mt) with Llama-3.3-70B. Run from data_prep/.
# Submit again to resume; keep NUM_SHARDS the same. Then:
#   python merge_claims.py --corpus /exp/scale25/ragtime/docs/mlir.mt.jsonl \
#       --claims "$HOME/scratch/decontext/ragtime1/*.jsonl" --output <new file>.jsonl.gz
# The existing claims in ~/scratch/ragtime1 are not touched.
set -eo pipefail
source ~/.bashrc
initconda
conda activate vllm
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
cd $HOME/claim-augmented-generation

NUM_SHARDS=16
SHARD=$SLURM_ARRAY_TASK_ID

python -m data_prep.decontext.ragtime \
    --input /exp/scale25/ragtime/docs/mlir.mt.jsonl \
    --output $HOME/scratch/decontext/ragtime1/mlir.shard${SHARD}-of-${NUM_SHARDS}.jsonl \
    --num_gpus $SLURM_GPUS_ON_NODE \
    --max_model_len 16384 \
    --shard_index $SHARD \
    --num_shards $NUM_SHARDS
