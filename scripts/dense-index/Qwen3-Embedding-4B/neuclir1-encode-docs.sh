#!/bin/bash -l
#SBATCH --job-name=neuclir1-encode-docs-qwen3-4b
#SBATCH --output=logs/neuclir1-enc-docs.out.%a
#SBATCH --error=logs/neuclir1-enc-docs.err.%a
#SBATCH --partition=gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --array=0-14%2
#SBATCH --time=24:00:00

# ENV
source ~/.bashrc
initconda
conda activate inference
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1          # model downloaded by the query job

MODEL_NAME_OR_PATH=Qwen/Qwen3-Embedding-4B

LANGS=(
"fas"
"rus"
"zho"
)
NUM_SHARDS=5

LANG_IDX=$(( SLURM_ARRAY_TASK_ID / NUM_SHARDS ))
SHARD_ID=$(( SLURM_ARRAY_TASK_ID % NUM_SHARDS ))
LANG=${LANGS[$LANG_IDX]}

DOCS=${HOME}/scratch/neuclir1/${LANG}.processed-claims.jsonl.gz
output_dir=${HOME}/scratch/neuclir1/${MODEL_NAME_OR_PATH##*/}/docs_emb/
mkdir -p $output_dir

echo Encoding NeuCLIR1 documents $LANG shard $SHARD_ID
python -m tevatron.retriever.driver.encode \
    --output_dir=temp \
    --model_name_or_path $MODEL_NAME_OR_PATH \
    --per_device_eval_batch_size 64 \
    --passage_max_len 1024 \
    --pooling last --bf16 --normalize \
    --encode_output_dtype float16 \
    --exclude_title \
    --padding_side left \
    --passage_prefix "" \
    --dataset_path $DOCS \
    --encode_output_path $output_dir/docs_emb.${LANG}-${SHARD_ID}.pkl \
    --dataset_shard_index ${SHARD_ID} \
    --dataset_number_of_shards ${NUM_SHARDS}
