#!/bin/bash -l
#SBATCH --job-name=decontext-crux-mds
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:2
#SBATCH --constraint=80gb
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-3%1
#SBATCH --output=logs/%x-%A-%a.out
#SBATCH --error=logs/%x-%A-%a.err

# Decompose CRUX-MDS with Llama-3.3-70B. Run from data_prep/:
#   python prepare_crux_mds.py       # 1. corpus.jsonl.gz
#   sbatch decontext_crux_mds.sh     # 2. claims; submit again to resume
#   D=$HOME/scratch/crux-mds         # 3. {id, title, text, statements}
#   srun -p cpu --mem=32G -t 1:00:00 python merge_claims.py --corpus $D/corpus.jsonl.gz \
#       --claims "$D/decontext/*.jsonl" --output $D/crux-mds.processed-claims.jsonl.gz
# Two shards at once (4 GPUs): sbatch --array=0-3%2 decontext_crux_mds.sh
# Keep NUM_SHARDS the same when resuming.
set -eo pipefail
source ~/.bashrc
initconda
conda activate vllm
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
cd $HOME/claim-augmented-generation

INPUT=${INPUT:-$HOME/scratch/crux-mds/corpus.jsonl.gz}
OUTPUT_DIR=${OUTPUT_DIR:-$HOME/scratch/crux-mds/decontext}
NUM_SHARDS=${NUM_SHARDS:-4}
SHARD=${SLURM_ARRAY_TASK_ID:-0}

python -m data_prep.decontext.crux_mds \
    --input $INPUT \
    --output $OUTPUT_DIR/claims.shard${SHARD}-of-${NUM_SHARDS}.jsonl \
    --num_gpus $SLURM_GPUS_ON_NODE \
    --shard_index $SHARD \
    --num_shards $NUM_SHARDS
