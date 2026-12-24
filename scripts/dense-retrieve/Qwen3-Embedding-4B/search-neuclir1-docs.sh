#!/bin/bash -l
#SBATCH --job-name=qwen3-4b-search-docs
#SBATCH --output=logs/search-neuclir1-docs.out
#SBATCH --error=logs/search-neuclir1-docs.err
#SBATCH --partition=cpu
#SBATCH --ntasks-per-node=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=03:00:00

# ENV
source ~/.bashrc
initconda
conda activate basic

MODEL_NAME_OR_PATH=Qwen/Qwen3-Embedding-4B
MODEL_NAME=${MODEL_NAME_OR_PATH##*/}

EMB_ROOT=${HOME}/scratch/neuclir1/${MODEL_NAME}
query_dir=${EMB_ROOT}/queries_emb
passage_dir=${EMB_ROOT}/docs_emb

cd $HOME/claim-augmented-generation

    python pipeline/run_dense.py \
    --topics data/neuclir2024.topics.test.jsonl \
    --query_reps $query_dir/queries_emb.pkl \
    --passage_reps "$passage_dir/docs_emb.*.pkl" \
    --output runs/run.neuclir1.documents.${MODEL_NAME}.txt \
    --k 1000 \
    --tag Qwen3-Embedding-4B:doc
