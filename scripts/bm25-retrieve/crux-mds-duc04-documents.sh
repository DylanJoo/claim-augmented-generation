#!/bin/bash -l
#SBATCH --job-name=crux-mds-duc04-retrieve-d
#SBATCH --output=logs/%x.out
#SBATCH --error=logs/%x.err
#SBATCH --cpus-per-task=8
#SBATCH --partition=cpu
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=01:00:00

source ~/.bashrc
initconda
conda activate inference
set -e

cd $HOME/claim-augmented-generation
python pipeline/run_bm25.py \
    --topics data/crux-mds-duc04.topics.test.jsonl \
    --index  $HOME/scratch/crux-mds-duc04/documents.bm25s \
    --output runs/run.crux-mds-duc04.documents.bm25.txt \
    --k 1000 \
    --stopwords en \
    --stemmer snowball \
    --tag bm25-doc
