#!/bin/bash -l
#SBATCH --job-name=neuclir1-gemma-enc-docs
#SBATCH --output=logs/neuclir1-enc-docs.out.%a
#SBATCH --error=logs/neuclir1-enc-docs.err.%a
#SBATCH --partition=gpu
#SBATCH --gres=gpu:l40s:4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-gpu=48G
#SBATCH --array=0-2
#SBATCH --time=08:00:00

# One array task per language; 4 L40S per task, one encoder process per GPU,
# each taking a strided 1/4 of the language -> docs_emb.${LANG}-{0..3}.pkl
# "document" prompt: "title: none | text: "; bf16 compute (embeddinggemma does NOT support fp16),
# vectors saved as fp16 (~16 GB total for ~10.1M docs)

# ENV
source ~/.bashrc
initconda
conda activate inference
export HF_HUB_OFFLINE=1          # model is already in the HF cache
export TOKENIZERS_PARALLELISM=false

MODEL_NAME_OR_PATH=google/embeddinggemma-300m
LANGS=(
"fas"
"rus"
"zho"
)
NUM_GPUS=4
LANG=${LANGS[$SLURM_ARRAY_TASK_ID]}

DOCS=${HOME}/scratch/neuclir1/${LANG}.processed-claims.jsonl.gz
output_dir=${HOME}/scratch/neuclir1/${MODEL_NAME_OR_PATH##*/}/docs_emb
LOG_DIR=${SLURM_SUBMIT_DIR}/logs
mkdir -p $output_dir $LOG_DIR

cd $HOME/claim-augmented-generation

echo Encoding neuclir1 documents $LANG on $NUM_GPUS GPUs
PIDS=()
for GPU in $(seq 0 $((NUM_GPUS - 1))); do
    OUT=$output_dir/docs_emb.${LANG}-${GPU}.pkl
    [ -s "$OUT" ] && { echo "skip $OUT"; continue; }
    CUDA_VISIBLE_DEVICES=$GPU python pipeline/encode_st.py \
        --model_name_or_path $MODEL_NAME_OR_PATH \
        --dataset_path $DOCS \
        --max_len 1024 \
        --batch_size 256 \
        --bf16 \
        --output_dtype float16 \
        --exclude_title \
        --dataset_shard_index ${GPU} \
        --dataset_number_of_shards ${NUM_GPUS} \
        --encode_output_path $OUT \
        > $LOG_DIR/neuclir1-enc-docs.${LANG}-${GPU}.log 2>&1 &
    PIDS+=($!)
done

FAIL=0
for PID in "${PIDS[@]}"; do wait $PID || FAIL=1; done
[ $FAIL -eq 0 ] && echo "done $LANG" || { echo "a shard of $LANG failed, see $LOG_DIR/neuclir1-enc-docs.${LANG}-*.log" >&2; exit 1; }
