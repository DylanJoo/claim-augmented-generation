#!/bin/sh
#SBATCH --job-name=search-ragtime1-cc-kmeans-llmrerank
#SBATCH --output=logs/search-ragtime1-cc-kmeans-llmrerank.out
#SBATCH --error=logs/search-ragtime1-cc-kmeans-llmrerank.err
#SBATCH --partition=cpu
#SBATCH --ntasks-per-node=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=24:00:00

# cc-kmeans on top of the Llama-3.3-70B reranked Qwen3 top-100 (runs/relrerank/,
# baseline-llm-reranking/<ds>-rerank-llm.sh): lancer and rankgpt.

# ENV
source ~/.bashrc
initconda
conda activate basic

cd $HOME/claim-augmented-generation

MODEL_NAME=Qwen3-Embedding-0.6B
EMB_ROOT=$HOME/scratch/ragtime1/${MODEL_NAME}

# Chosen cc-kmeans setting (final tables + runs/robustness), hard-coded:
TOP_M=20
N_CLUSTERS=50
LABEL_MODE=binary
ALPHA=0.5
LAMBDA=0.6
for METHOD in lancer rankgpt; do
    BASE=runs/relrerank/run.ragtime1.documents.${MODEL_NAME}.autollmrerank-70b-${METHOD}.txt
    OUT=runs/relrerank-cckmeans/run.ragtime1.documents.${MODEL_NAME}.autollmrerank-70b-${METHOD}.cckmeans.top${TOP_M}-k${N_CLUSTERS}-${LABEL_MODE}.alpha-${ALPHA}.lambda-${LAMBDA}.txt
    [ -s "$OUT" ] && { echo "skip $OUT"; continue; }
    python pipeline/run_cc_kmeans.py \
        --topics data/ragtime2025.topics.test.jsonl \
        --run-file $BASE \
        --corpus  "$HOME/scratch/ragtime1/*.processed-claims.jsonl.gz" \
        --claim-reps "$EMB_ROOT/claims-old_emb/claims_emb.*.pkl" \
        --output "$OUT" \
        --k 100 \
        --alpha ${ALPHA} \
        --lambda-mult ${LAMBDA} \
        --kmeans-top-m ${TOP_M} \
        --kmeans-n-clusters ${N_CLUSTERS} \
        --kmeans-label-mode ${LABEL_MODE} \
        --tag doc-cckmeans-top${TOP_M}-k${N_CLUSTERS}-a${ALPHA}-l${LAMBDA}-llm-${METHOD}
done
