#!/bin/bash -l
#SBATCH --job-name=crux-mds-duc04-encode-q-bge-m3
#SBATCH --output=logs/crux-mds-duc04-enc-q-bge-m3.out
#SBATCH --error=logs/crux-mds-duc04-enc-q-bge-m3.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00

# Submit from the repo root (logs/ is there).
# Same tevatron arguments as ragtime1-encode-q.sh, except on V100: fp32 weights
# (no bf16) with sdpa, since flash attention needs fp16/bf16 and a newer GPU; vectors saved as fp16.

# ENV
source ~/.bashrc
initconda
conda activate inference
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1

MODEL_NAME_OR_PATH=BAAI/bge-m3
output_dir=${HOME}/scratch/crux-mds-duc04/${MODEL_NAME_OR_PATH##*/}/queries_emb
mkdir -p $output_dir

cd $HOME/claim-augmented-generation

echo Encoding crux-mds-duc04 queries
python -m tevatron.retriever.driver.encode \
    --output_dir=temp \
    --model_name_or_path $MODEL_NAME_OR_PATH \
    --per_device_eval_batch_size 128 \
    --query_max_len 512 \
    --pooling cls --normalize \
    --attn_implementation sdpa \
    --encode_output_dtype float16 \
    --encode_is_query \
    --query_prefix "" \
    --dataset_path data/crux-mds-duc04.topics.test.jsonl \
    --encode_output_path $output_dir/queries_emb.pkl
