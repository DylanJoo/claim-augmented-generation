#!/bin/bash -l
#SBATCH --job-name=crux-mds-duc04-encode-q-gemma
#SBATCH --output=logs/crux-mds-duc04-enc-q-gemma.out
#SBATCH --error=logs/crux-mds-duc04-enc-q-gemma.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00

# Submit from the repo root (logs/ is there).
# Same encode_st.py arguments as ragtime1-encode-q.sh (full sentence-transformers stack and
# the built-in "query" prompt),
# except on V100: fp32 weights instead of bf16, vectors saved as fp16.

# ENV
source ~/.bashrc
initconda
conda activate inference
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1

MODEL_NAME_OR_PATH=google/embeddinggemma-300m
output_dir=${HOME}/scratch/crux-mds-duc04/${MODEL_NAME_OR_PATH##*/}/queries_emb
mkdir -p $output_dir

cd $HOME/claim-augmented-generation

echo Encoding crux-mds-duc04 queries
python pipeline/encode_st.py \
    --model_name_or_path $MODEL_NAME_OR_PATH \
    --dataset_path data/crux-mds-duc04.topics.test.jsonl \
    --encode_is_query \
    --max_len 512 \
    --batch_size 128 \
    --output_dtype float16 \
    --encode_output_path $output_dir/queries_emb.pkl
