#!/bin/sh
#SBATCH --job-name=search-ragtime1-cc-kmeans-docid-order
#SBATCH --output=logs/search-ragtime1-cc-kmeans-docid-order.out
#SBATCH --error=logs/search-ragtime1-cc-kmeans-docid-order.err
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

MODEL_NAME=Qwen3-Embedding-0.6B
EMB_ROOT=$HOME/scratch/ragtime1/${MODEL_NAME}
BASE=runs/docid-order/base/run.ragtime1.documents.${MODEL_NAME}.docid-order.txt

# Qwen3's top-100 reordered by docid (arbitrary w.r.t. relevance), scores reassigned
# in that order: same pool as the Qwen3 run, but the top-20 k-means fits on is random
[ -s "$BASE" ] || python pipeline/robustness_docid_order_run.py \
    --run-file runs/run.ragtime1.documents.${MODEL_NAME}.txt \
    --output $BASE \
    --depth 100 \
    --tag qwen3-embed-0.6b:doc:docid-order

# Same sweep as search-ragtime1-cc-kmeans-sanity.sh (existing outputs skipped)
LABEL_MODE=binary
for TOP_M in 20; do
for ALPHA in 0.4 0.5 0.6;do
for N_CLUSTERS in 50 75 100; do
for LAMBDA in 0.5 0.6 0.7; do
    OUT=runs/docid-order/reranked/run.ragtime1.documents.${MODEL_NAME}.docid-order.cckmeans.top${TOP_M}-k${N_CLUSTERS}-${LABEL_MODE}.alpha-${ALPHA}.lambda-${LAMBDA}.txt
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
        --tag doc-cckmeans-top${TOP_M}-k${N_CLUSTERS}-a${ALPHA}-l${LAMBDA}-docid-order
done
done
done
done
