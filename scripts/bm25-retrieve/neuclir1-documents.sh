#!/bin/bash -l
#SBATCH --job-name=neuclir1-retrieve-d
#SBATCH --output=logs/%x.out
#SBATCH --error=logs/%x.err
#SBATCH --cpus-per-task=8
#SBATCH --partition=cpu
#SBATCH --mem=128G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=04:00:00

source ~/.bashrc
initconda
conda activate inference
set -e

cd $HOME/claim-augmented-generation
python pipeline/run_bm25.py \
    --topics data/neuclir2024.topics.test.jsonl \
    --index  $HOME/scratch/neuclir1/documents.bm25s \
    --output runs/run.neuclir1.documents.bm25.txt \
    --k 1000 \
    --stopwords en \
    --stemmer snowball \
    --tag bm25-doc
