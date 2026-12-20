#!/bin/bash -l
#SBATCH --job-name=gemma-search-docs
#SBATCH --output=logs/search-ragtime1-docs.out
#SBATCH --error=logs/search-ragtime1-docs.err
#SBATCH --partition=cpu
#SBATCH --ntasks-per-node=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=00:30:00

# ENV
source ~/.bashrc
initconda
conda activate basic

MODEL_NAME_OR_PATH=google/embeddinggemma-300m
MODEL_NAME=${MODEL_NAME_OR_PATH##*/}

EMB_ROOT=${HOME}/scratch/ragtime1/${MODEL_NAME}
query_dir=${EMB_ROOT}/queries_emb
passage_dir=${EMB_ROOT}/docs_emb

cd $HOME/claim-augmented-generation

    python pipeline/run_dense.py \
    --topics data/ragtime2025.topics.test.jsonl \
    --query_reps $query_dir/queries_emb.pkl \
    --passage_reps "$passage_dir/docs_emb.*.pkl" \
    --output runs/run.ragtime1.documents.${MODEL_NAME}.txt \
    --k 1000 \
    --tag embeddinggemma-300m:doc
