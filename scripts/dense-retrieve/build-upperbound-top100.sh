#!/bin/bash -l
#SBATCH --job-name=build-upperbound-top100
#SBATCH --output=logs/build-upperbound-top100.out
#SBATCH --error=logs/build-upperbound-top100.err
#SBATCH --partition=cpu
#SBATCH --ntasks-per-node=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=1:00:00

# Upper bound conditioned on each base run's top-100: the pool is reordered with the
# ground-truth subtopic qrel to maximize subtopic recall (greedy max coverage, as in
# src/evaluator/rac_eval_ub.py), then written as a run -> runs/upperbound/.

# ENV
source ~/.bashrc
initconda
conda activate basic

cd $HOME/claim-augmented-generation

for DATASET in ragtime1 neuclir1; do
    case $DATASET in
        ragtime1) QREL=$HOME/trec2026/data/ragtime1/ragtime25-test-request.qrel ;;
        neuclir1) QREL=$HOME/trec2026/data/neuclir/neuclir24-test-request.qrel ;;
    esac
for MODEL_NAME in Qwen3-Embedding-0.6B modernbert-base.cover-5k; do
    python pipeline/robustness_upperbound_run.py \
        --run-file runs/run.${DATASET}.documents.${MODEL_NAME}.txt \
        --qrel $QREL \
        --output runs/upperbound/run.${DATASET}.documents.${MODEL_NAME}.ub-strecall-top100.txt \
        --depth 100 \
        --objective strecall \
        --tag ub-strecall-top100 || exit 1
done
done
