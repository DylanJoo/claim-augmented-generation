#!/bin/bash -l
#SBATCH --job-name=crux-mds-duc04-index-d
#SBATCH --cpus-per-task=8
#SBATCH --partition=cpu
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x.out

# Same settings as {neuclir1,ragtime1}-documents.sh. The index must be
# stemmed to match the stemmed queries in bm25-retrieve.
# Corpus has no titles, so --include-title is not needed.

source ~/.bashrc
initconda
conda activate inference
set -e

cd $HOME/claim-augmented-generation
python src/retrieval/indexing.py \
    --input $HOME/scratch/crux-mds-duc04/corpus.jsonl.gz \
    --index $HOME/scratch/crux-mds-duc04/documents.bm25s \
    --stopwords en \
    --stemmer snowball \
    --k1 1.2 --b 0.75
