#!/bin/bash -l
#SBATCH --job-name=setr
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:l40s:4
#SBATCH --mem=48G
#SBATCH --cpus-per-task=16
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=12:00:00

# usage: sbatch run_setr.sh <ragtime1|neuclir1>

# ENV
source ~/.bashrc
initconda
conda activate vllm

# L40S nodes: NCCL peer-to-peer over PCIe hangs at vLLM init -> use NCCL's non-P2P path
export NCCL_P2P_DISABLE=1
export HF_HUB_OFFLINE=1

cd $HOME/claim-augmented-generation

SYSTEM=$1
case "$SYSTEM" in
    ragtime1) TOPICS=data/ragtime2025.topics.test.jsonl ;;
    neuclir1) TOPICS=data/neuclir2024.topics.test.jsonl ;;
    *) echo "usage: sbatch $0 <ragtime1|neuclir1>" >&2; exit 1 ;;
esac

for BASE in modernbert-base.cover-5k Qwen3-Embedding-0.6B; do
    python setR/run_setr.py \
        --topics $TOPICS \
        --run-file runs/run.${SYSTEM}.documents.${BASE}.txt \
        --corpus "$HOME/scratch/${SYSTEM}/*.processed-claims.jsonl.gz" \
        --output runs/setr/run.${SYSTEM}.${BASE}.setr-iri.txt \
        --model meta-llama/Llama-3.3-70B-Instruct \
        --k 20 \
        --depth 100
done
