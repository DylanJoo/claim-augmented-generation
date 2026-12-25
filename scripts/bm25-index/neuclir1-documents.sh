#!/bin/bash -l
#SBATCH --job-name=neuclir1-index-d
#SBATCH --cpus-per-task=8
#SBATCH --partition=cpu
#SBATCH --mem=240G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x.out

# The index must be stemmed (--stemmer snowball) to match the
# stemmed queries in bm25-retrieve.

source ~/.bashrc
initconda
conda activate inference
set -e

cd $HOME/claim-augmented-generation
python src/retrieval/indexing.py \
    --input $HOME/scratch/neuclir1/*.processed-claims.jsonl.gz \
    --index $HOME/scratch/neuclir1/documents.bm25s \
    --stopwords en \
    --stemmer snowball \
    --include-title --k1 1.2 --b 0.75
