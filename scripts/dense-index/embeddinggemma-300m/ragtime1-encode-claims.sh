#!/bin/bash -l
#SBATCH --job-name=ragtime1-gemma-enc-claims
#SBATCH --output=logs/ragtime1-enc-claims.out.%a
#SBATCH --error=logs/ragtime1-enc-claims.err.%a
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-19
#SBATCH --time=24:00:00

# ENV
source ~/.bashrc
initconda
conda activate inference

# "document" prompt: "title: none | text: "  (fp32: embeddinggemma does not support fp16;
# add --bf16 only on A100/L40S/H100, V100 has no bf16)
MODEL_NAME_OR_PATH=google/embeddinggemma-300m

LANGS=(
"arb-trans"
"eng-docs"
"rus-trans"
"zho-trans"
)
NUM_SHARDS=5

LANG_IDX=$(( SLURM_ARRAY_TASK_ID / NUM_SHARDS ))
SHARD_ID=$(( SLURM_ARRAY_TASK_ID % NUM_SHARDS ))
LANG=${LANGS[$LANG_IDX]}

DOCS=${HOME}/scratch/ragtime1/${LANG}.processed-claims.jsonl.gz
output_dir=${HOME}/scratch/ragtime1/${MODEL_NAME_OR_PATH##*/}/claims_emb
mkdir -p $output_dir
OUT=$output_dir/claims_emb.${LANG}-${SHARD_ID}.pkl
[ -s "$OUT" ] && { echo "skip $OUT"; exit 0; }

cd $HOME/claim-augmented-generation

echo Encoding ragtime1 claims $LANG shard $SHARD_ID
python pipeline/encode_st.py \
    --model_name_or_path $MODEL_NAME_OR_PATH \
    --dataset_path $DOCS \
    --max_len 512 \
    --batch_size 256 \
    --exclude_title \
    --unit_field statements \
    --dataset_shard_index ${SHARD_ID} \
    --dataset_number_of_shards ${NUM_SHARDS} \
    --encode_output_path $OUT
