#!/bin/bash -l
#SBATCH --job-name=ragtime1-gemma-enc-claim-dice
#SBATCH --output=logs/ragtime1-enc-claim-dice.out.%a
#SBATCH --error=logs/ragtime1-enc-claim-dice.err.%a
#SBATCH --partition=gpu
#SBATCH --gres=gpu:l40s:4
#SBATCH --mem-per-gpu=48G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --array=0-3%4
#SBATCH --time=06:00:00

# google/embeddinggemma-300m on the old DICE claims (~/scratch/ragtime1/dice, 10 files/lang,
# {"docid", "claims": [...]}), ~57.4M claims total.
# One array task per language (all 4 may run at once), 4 L40S per task, one encoder
# process per GPU on a strided 1/4 of the language's documents
#   -> claim-dice_emb/claim-dice.${LANG}-{0..3}.pkl, ids "{docid}#{i}" (same as Qwen claim-dice_SQ8)
# bf16 compute, "document" prompt, vectors saved as fp16 (~92 GB total instead of ~180 GB)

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

CLAIM_FILES=(${HOME}/scratch/ragtime1/dice/${LANG}.processed-claims_dice_claims.shard*of10.jsonl)
[ ${#CLAIM_FILES[@]} -eq 10 ] || { echo "expected 10 dice files for $LANG, got ${#CLAIM_FILES[@]}" >&2; exit 1; }
output_dir=${HOME}/scratch/ragtime1/${MODEL_NAME_OR_PATH##*/}/claim-dice_emb
LOG_DIR=${SLURM_SUBMIT_DIR}/logs
mkdir -p $output_dir $LOG_DIR

cd $HOME/claim-augmented-generation

echo Encoding ragtime1 dice claims $LANG on $NUM_GPUS GPUs
PIDS=()
for GPU in $(seq 0 $((NUM_GPUS - 1))); do
    OUT=$output_dir/claim-dice.${LANG}-${GPU}.pkl
    [ -s "$OUT" ] && { echo "skip $OUT"; continue; }
    CUDA_VISIBLE_DEVICES=$GPU python pipeline/encode_st.py \
        --model_name_or_path $MODEL_NAME_OR_PATH \
        --dataset_path "${CLAIM_FILES[@]}" \
        --unit_field claims \
        --exclude_title \
        --max_len 512 \
        --batch_size 1024 \
        --bf16 \
        --output_dtype float16 \
        --dataset_shard_index ${GPU} \
        --dataset_number_of_shards ${NUM_GPUS} \
        --encode_output_path $OUT \
        > $LOG_DIR/ragtime1-enc-claim-dice.${LANG}-${GPU}.log 2>&1 &
    PIDS+=($!)
done

FAIL=0
for PID in "${PIDS[@]}"; do wait $PID || FAIL=1; done
[ $FAIL -eq 0 ] && echo "done $LANG" || { echo "a shard of $LANG failed, see $LOG_DIR/ragtime1-enc-claim-dice.${LANG}-*.log" >&2; exit 1; }
