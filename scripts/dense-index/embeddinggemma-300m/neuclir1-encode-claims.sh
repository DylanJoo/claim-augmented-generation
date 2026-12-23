#!/bin/bash -l
#SBATCH --job-name=neuclir1-gemma-enc-claims
#SBATCH --output=logs/neuclir1-enc-claims.out.%a
#SBATCH --error=logs/neuclir1-enc-claims.err.%a
#SBATCH --partition=gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --array=0-2
#SBATCH --time=24:00:00

# google/embeddinggemma-300m on the old DICE claims of NeuCLIR1 (the "statements" field of
# ~/scratch/neuclir1/${LANG}.processed-claims.jsonl.gz), ~114M claims total.
# One array task (1 L40S) per language, looping over NUM_SHARDS strided shards of its documents
#   -> claims_emb/claims_emb.${LANG}-{0..4}.pkl, ids "{docid}#{i}"
# bf16 compute, "document" prompt, vectors saved as fp16 (~170 GB total)

# ENV
source ~/.bashrc
initconda
conda activate inference
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

MODEL_NAME_OR_PATH=google/embeddinggemma-300m
LANGS=(
"fas"
"rus"
"zho"
)
NUM_SHARDS=5
LANG=${LANGS[$SLURM_ARRAY_TASK_ID]}

DOCS=${HOME}/scratch/neuclir1/${LANG}.processed-claims.jsonl.gz
output_dir=${HOME}/scratch/neuclir1/${MODEL_NAME_OR_PATH##*/}/claims_emb
mkdir -p $output_dir

cd $HOME/claim-augmented-generation

for SHARD_ID in $(seq 0 $((NUM_SHARDS - 1))); do
    OUT=$output_dir/claims_emb.${LANG}-${SHARD_ID}.pkl
    [ -s "$OUT" ] && { echo "skip $OUT"; continue; }
    echo Encoding NeuCLIR1 claims $LANG shard $SHARD_ID
    python pipeline/encode_st.py \
        --model_name_or_path $MODEL_NAME_OR_PATH \
        --dataset_path $DOCS \
        --unit_field statements \
        --exclude_title \
        --max_len 512 \
        --batch_size 1024 \
        --bf16 \
        --output_dtype float16 \
        --dataset_shard_index ${SHARD_ID} \
        --dataset_number_of_shards ${NUM_SHARDS} \
        --encode_output_path $OUT || exit 1
done
