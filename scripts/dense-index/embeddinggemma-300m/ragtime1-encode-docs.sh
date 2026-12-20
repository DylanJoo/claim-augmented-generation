#!/bin/bash -l
#SBATCH --job-name=ragtime1-gemma-enc-docs
#SBATCH --output=logs/ragtime1-enc-docs.out.%a
#SBATCH --error=logs/ragtime1-enc-docs.err.%a
#SBATCH --partition=gpu
#SBATCH --gres=gpu:l40s:4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --array=0-3
#SBATCH --time=06:00:00

# One array task per language; 4 L40S per task, one encoder process per GPU,
# each taking a strided 1/4 of the language -> docs_emb.${LANG}-{0..3}.pkl
# "document" prompt: "title: none | text: "; bf16 (embeddinggemma does NOT support fp16)

# ENV
source ~/.bashrc
initconda
conda activate inference
export HF_HUB_OFFLINE=1          # model is already in the HF cache
export TOKENIZERS_PARALLELISM=false

MODEL_NAME_OR_PATH=google/embeddinggemma-300m
LANGS=(
"arb-trans"
"eng-docs"
"rus-trans"
"zho-trans"
)
NUM_GPUS=4
LANG=${LANGS[$SLURM_ARRAY_TASK_ID]}

DOCS=${HOME}/scratch/ragtime1/${LANG}.processed-claims.jsonl.gz
output_dir=${HOME}/scratch/ragtime1/${MODEL_NAME_OR_PATH##*/}/docs_emb
LOG_DIR=${SLURM_SUBMIT_DIR}/logs
mkdir -p $output_dir $LOG_DIR

cd $HOME/claim-augmented-generation

echo Encoding ragtime1 documents $LANG on $NUM_GPUS GPUs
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
        --exclude_title \
        --dataset_shard_index ${GPU} \
        --dataset_number_of_shards ${NUM_GPUS} \
        --encode_output_path $OUT \
        > $LOG_DIR/ragtime1-enc-docs.${LANG}-${GPU}.log 2>&1 &
    PIDS+=($!)
done

FAIL=0
for PID in "${PIDS[@]}"; do wait $PID || FAIL=1; done
[ $FAIL -eq 0 ] && echo "done $LANG" || { echo "a shard of $LANG failed, see $LOG_DIR/ragtime1-enc-docs.${LANG}-*.log" >&2; exit 1; }
