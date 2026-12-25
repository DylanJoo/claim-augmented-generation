#!/bin/bash -l
#SBATCH --job-name=rac-eval-ub
#SBATCH --output=logs/rac-eval-ub.out
#SBATCH --error=logs/rac-eval-ub.err
#SBATCH --partition=cpu
#SBATCH --ntasks-per-node=1
#SBATCH --nodes=1
#SBATCH --mem=16G
#SBATCH --time=2:00:00

cd ${HOME}/claim-augmented-generation/

K2=100
system=$1
if [ -z "$system" ]; then
    echo "usage: $0 <neuclir1|ragtime1|ragtime2|crux-mds-duc04>" >&2
    exit 1
fi

case "$system" in
    neuclir1)
        run_glob="runs/neuclir1/run.neuclir1*.txt"
        priority_runs="runs/run.neuclir1.documents.bm25.txt runs/run.neuclir1.documents.Qwen3-Embedding-0.6B.txt runs/run.neuclir1.documents.modernbert-base.cover-5k.txt"
        qrel="$HOME/trec2026/data/neuclir/neuclir24-test-request.qrel"
        ;;
    ragtime1)
        run_glob="runs/ragtime1/run.ragtime1*.txt"
        priority_runs="runs/run.ragtime1.documents.bm25.txt runs/run.ragtime1.documents.Qwen3-Embedding-0.6B.txt runs/run.ragtime1.documents.modernbert-base.cover-5k.txt"
        qrel="$HOME/trec2026/data/ragtime1/ragtime25-test-request.qrel"
        ;;
    crux-mds-duc04)
        run_glob="runs/crux-mds-duc04/run.crux-mds-duc04*.txt"
        priority_runs="runs/run.crux-mds-duc04.documents.bm25.txt runs/run.crux-mds-duc04.documents.Qwen3-Embedding-0.6B.txt runs/run.crux-mds-duc04.documents.modernbert-base.cover-5k.txt"
        qrel="$HOME/claim-augmented-generation/data/crux-mds-duc04.qrel"
        ;;
    *)
        echo "unknown system: $system (expected neuclir1|ragtime1|ragtime2|crux-mds-duc04)" >&2
        exit 1
        ;;
esac

echo "| UB(Run) | StRecall@10 | @20 | alpha_nDCG@10 | @20 |"
echo "|---|---|---|---|---|"
# for run in $priority_runs $run_glob; do
for run in $priority_runs; do
    case " $seen " in
        *" $run "*) continue ;;
    esac
    seen="$seen $run"
    python -m src.evaluator.rac_eval_ub \
        --run $run \
        --qrel $qrel \
        --k2 $K2
done
