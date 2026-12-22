#!/bin/sh
#SBATCH --job-name=search-neuclir1-cc-kmeans
#SBATCH --output=logs/search-neuclir1-dice.out
#SBATCH --error=logs/search-neuclir1-dice.err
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

# Same grid as scripts/dense-retrieve/Qwen3-Embedding-0.6B/divrerank/search-neuclir1-cc-kmeans.sh,
# but reranking modernbert's own dense doc run with modernbert claim reps.
MODEL_NAME=modernbert-base.cover-5k
EMB_ROOT=$HOME/scratch/neuclir1/${MODEL_NAME}
BASE_RUN=runs/hybrid/run.neuclir1.hybrid-claim-rrf-doc.${MODEL_NAME}.alpha-0.8.txt

# 54 runs (existing outputs skipped)
# Chosen setting (final tables + runs/robustness): top20, k50, binary, alpha 0.5, lambda 0.6.
# The loops below are the sweep it was picked from; outputs that exist are skipped.
LABEL_MODE=binary
for TOP_M in 20; do
for ALPHA in 0.2 0.3 0.4 0.5 0.6 0.7;do
for N_CLUSTERS in 50 75 100; do
for LAMBDA in 0.5 0.6 0.7; do
    OUT=runs/dice/run.neuclir1.hybrid-a0.8.${MODEL_NAME}.cckmeans.top${TOP_M}-k${N_CLUSTERS}-${LABEL_MODE}.alpha-${ALPHA}.lambda-${LAMBDA}.txt
    [ -s "$OUT" ] && { echo "skip $OUT"; continue; }
    python pipeline/run_cc_kmeans.py \
        --topics data/neuclir2024.topics.test.jsonl \
        --run-file ${BASE_RUN} \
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
done
done
done
done
        # --run-file runs/run.neuclir1.documents.${MODEL_NAME}.txt \
