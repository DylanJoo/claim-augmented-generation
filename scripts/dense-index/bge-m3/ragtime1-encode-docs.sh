#!/bin/bash -l
#SBATCH --job-name=ragtime1-encode-docs-bge-m3
#SBATCH --output=logs/ragtime1-enc-docs.out.%a
#SBATCH --error=logs/ragtime1-enc-docs.err.%a
#SBATCH --partition=gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-19%2
#SBATCH --time=24:00:00

# Copy of ../Qwen3-Embedding-0.6B/ragtime1-encode-docs.sh for BAAI/bge-m3: same shards and tevatron arguments,
# with local Slurm/conda instead of LUMI singularity, and --encode_output_dtype float16
# (this tevatron needs an output dtype with --bf16; saved as fp16 to halve the disk, the 0.6B ones are fp32).
# bge-m3 (XLM-R, dense output): CLS pooling, normalized, no query/passage prefix, right padding.

# ENV
source ~/.bashrc
initconda
conda activate inference
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1          # model downloaded by the query job

MODEL_NAME_OR_PATH=BAAI/bge-m3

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
output_dir=${HOME}/scratch/ragtime1/${MODEL_NAME_OR_PATH##*/}/docs_emb/
mkdir -p $output_dir

echo Encoding ragtime1 documents $LANG shard $SHARD_ID
python -m tevatron.retriever.driver.encode \
    --output_dir=temp \
    --model_name_or_path $MODEL_NAME_OR_PATH \
    --per_device_eval_batch_size 64 \
    --passage_max_len 1024 \
    --pooling cls --bf16 --normalize \
    --encode_output_dtype float16 \
    --exclude_title \
    --passage_prefix "" \
    --dataset_path $DOCS \
    --encode_output_path $output_dir/docs_emb.${LANG}-${SHARD_ID}.pkl \
    --dataset_shard_index ${SHARD_ID} \
    --dataset_number_of_shards ${NUM_SHARDS}
