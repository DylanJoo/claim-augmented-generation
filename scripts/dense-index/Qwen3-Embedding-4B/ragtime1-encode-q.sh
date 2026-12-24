#!/bin/bash -l
#SBATCH --job-name=ragtime1-encode-q-qwen3-4b
#SBATCH --output=logs/ragtime1-enc-q.out
#SBATCH --error=logs/ragtime1-enc-q.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00

# Copy of ../Qwen3-Embedding-0.6B/ragtime1-encode-q.sh for Qwen/Qwen3-Embedding-4B: same shards and tevatron arguments,
# with local Slurm/conda instead of LUMI singularity, and --encode_output_dtype float16
# (this tevatron needs an output dtype with --bf16; saved as fp16 to halve the disk, the 0.6B ones are fp32).

# ENV
source ~/.bashrc
initconda
conda activate inference
export TOKENIZERS_PARALLELISM=false

MODEL_NAME_OR_PATH=Qwen/Qwen3-Embedding-4B
output_dir=${HOME}/scratch/ragtime1/${MODEL_NAME_OR_PATH##*/}/queries_emb/
mkdir -p $output_dir

cd $HOME/claim-augmented-generation

echo Encoding RAGTIME1 queries
python -m tevatron.retriever.driver.encode \
    --output_dir=temp \
    --model_name_or_path $MODEL_NAME_OR_PATH \
    --per_device_eval_batch_size 128 \
    --query_max_len 512 \
    --pooling last --bf16 --normalize \
    --encode_output_dtype float16 \
    --padding_side left \
    --encode_is_query \
    --query_prefix "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:" \
    --dataset_path data/ragtime2025.topics.test.jsonl \
    --encode_output_path $output_dir/queries_emb.pkl
