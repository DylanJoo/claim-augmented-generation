#!/bin/bash -l
#SBATCH --job-name=neuclir1-gemma-enc-q
#SBATCH --output=logs/neuclir1-enc-q.out
#SBATCH --error=logs/neuclir1-enc-q.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00

# ENV
source ~/.bashrc
initconda
conda activate inference
export HF_HUB_OFFLINE=1

# sentence-transformers runs the full ST stack (mean pool + 2x Dense + normalize)
# and the model's built-in "query" prompt: "task: search result | query: "
MODEL_NAME_OR_PATH=google/embeddinggemma-300m
output_dir=${HOME}/scratch/neuclir1/${MODEL_NAME_OR_PATH##*/}/queries_emb
mkdir -p $output_dir

cd $HOME/claim-augmented-generation

echo Encoding NEUCLIR1 queries
python pipeline/encode_st.py \
    --model_name_or_path $MODEL_NAME_OR_PATH \
    --dataset_path data/neuclir2024.topics.test.jsonl \
    --encode_is_query \
    --max_len 512 \
    --batch_size 128 \
    --bf16 \
    --encode_output_path $output_dir/queries_emb.pkl
