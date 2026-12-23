#!/bin/sh
#SBATCH --job-name=gemma-search-neuclir1-cc-kmeans
#SBATCH --output=logs/search-neuclir1-cc-kmeans.out
#SBATCH --error=logs/search-neuclir1-cc-kmeans.err
#SBATCH --partition=cpu
#SBATCH --ntasks-per-node=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=48:00:00

# ENV
source ~/.bashrc
initconda
conda activate basic

cd $HOME/claim-augmented-generation

MODEL_NAME=embeddinggemma-300m
EMB_ROOT=$HOME/scratch/neuclir1/${MODEL_NAME}


# Chosen cc-kmeans setting (final tables + runs/robustness), hard-coded:
TOP_M=20
N_CLUSTERS=50
LABEL_MODE=binary
ALPHA=0.5
LAMBDA=0.6
OUT=runs/cckmeans/run.neuclir1.documents.embeddinggemma-300m.cckmeans.top${TOP_M}-k${N_CLUSTERS}-${LABEL_MODE}.alpha-${ALPHA}.lambda-${LAMBDA}.txt
[ -s "$OUT" ] && { echo "skip $OUT"; exit 0; }
python pipeline/run_cc_kmeans.py \
    --topics data/neuclir2024.topics.test.jsonl \
    --run-file runs/run.neuclir1.documents.embeddinggemma-300m.txt \
    --corpus  "$HOME/scratch/neuclir1/*.processed-claims.jsonl.gz" \
    --claim-reps "$EMB_ROOT/claims_emb/claims_emb.*.pkl" \
    --output "$OUT" \
    --k 100 \
    --alpha ${ALPHA} \
    --lambda-mult ${LAMBDA} \
    --kmeans-top-m ${TOP_M} \
    --kmeans-n-clusters ${N_CLUSTERS} \
    --kmeans-label-mode ${LABEL_MODE} \
    --tag doc-cckmeans-top${TOP_M}-k${N_CLUSTERS}-a${ALPHA}-l${LAMBDA}
