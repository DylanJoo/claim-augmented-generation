#!/bin/sh
#SBATCH --job-name=gemma-search-ragtime1-cc-kmeans
#SBATCH --output=logs/search-ragtime1-dice.out
#SBATCH --error=logs/search-ragtime1-dice.err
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
EMB_ROOT=$HOME/scratch/ragtime1/${MODEL_NAME}
BASE_RUN=runs/hybrid/run.ragtime1.hybrid-claim-rrf-doc.${MODEL_NAME}.alpha-0.8.txt

# Chosen cc-kmeans setting (final tables + runs/robustness), hard-coded:
TOP_M=20
N_CLUSTERS=50
LABEL_MODE=binary
ALPHA=0.5
LAMBDA=0.6
OUT=runs/dice/run.ragtime1.hybrid-a0.8.${MODEL_NAME}.cckmeans.top${TOP_M}-k${N_CLUSTERS}-${LABEL_MODE}.alpha-${ALPHA}.lambda-${LAMBDA}.txt
[ -s "$OUT" ] && { echo "skip $OUT"; exit 0; }
python pipeline/run_cc_kmeans.py \
    --topics data/ragtime2025.topics.test.jsonl \
    --run-file ${BASE_RUN} \
    --corpus  "$HOME/scratch/ragtime1/*.processed-claims.jsonl.gz" \
    --claim-reps "$EMB_ROOT/claim-dice_emb/claim-dice.*.pkl" \
    --output "$OUT" \
    --k 100 \
    --alpha ${ALPHA} \
    --lambda-mult ${LAMBDA} \
    --kmeans-top-m ${TOP_M} \
    --kmeans-n-clusters ${N_CLUSTERS} \
    --kmeans-label-mode ${LABEL_MODE} \
    --tag hybrid-cckmeans-top${TOP_M}-k${N_CLUSTERS}-a${ALPHA}-l${LAMBDA}
