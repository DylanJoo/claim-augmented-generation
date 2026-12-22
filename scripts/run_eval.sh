#!/bin/bash -l
#SBATCH --job-name=rac-eval
#SBATCH --output=logs/rac-eval.out
#SBATCH --error=logs/rac-eval.err
#SBATCH --partition=cpu
#SBATCH --ntasks-per-node=1
#SBATCH --nodes=1
#SBATCH --mem=16G
#SBATCH --time=2:00:00

cd ${HOME}/claim-augmented-generation/

system=$1
scope=$2
scopes="first|cckmeans|claim-based-scoring|claims-agg|hybrid|relrerank|prime|oracle|docid-order|dice|robustness|trecruns|setr"
if [ -z "$system" ] || [ -z "$scope" ]; then
    echo "usage: $0 <neuclir1|ragtime1> <$scopes>" >&2
    exit 1
fi

case "$system" in
    neuclir1) qrel="$HOME/trec2026/data/neuclir/neuclir24-test-request.qrel" ;;
    ragtime1) qrel="$HOME/trec2026/data/ragtime1/ragtime25-test-request.qrel" ;;
    *)
        echo "unknown system: $system (expected neuclir1|ragtime1)" >&2
        exit 1
        ;;
esac

case "$scope" in
    first)
        run_glob="runs/run.${system}*.txt"
        ;;
    cckmeans|claim-based-scoring|claims-agg|hybrid|relrerank|dice|robustness|trecruns|setr)
        run_glob="runs/${scope}/run.${system}*.txt"
        ;;
    prime)
        # relevant-only pool: base run filtered to qrel-relevant docs (original order kept),
        # so differences isolate the reranker's ordering
        run_glob="runs/prime/base/run.${system}*.txt runs/prime/reranked/run.${system}*.txt"
        ;;
    oracle)
        # all-relevant pool: every qrel-relevant doc, retrieved or not
        run_glob="runs/oracle/base/run.${system}*.txt runs/oracle/reranked/run.${system}*.txt"
        ;;
    docid-order)
        # Qwen3 top-100 reordered by docid: same pool, random top-20
        run_glob="runs/docid-order/base/run.${system}*.txt runs/docid-order/reranked/run.${system}*.txt"
        ;;
    *)
        echo "unknown scope: $scope (expected $scopes)" >&2
        exit 1
        ;;
esac

out="results/${system}-${scope}.md"
mkdir -p "$(dirname "$out")"

# unmatched globs stay literal in bash; keep only files that exist
runs=()
for run in $run_glob; do
    [ -f "$run" ] && runs+=("$run")
done

python -m src.evaluator.rac_eval \
    --run "${runs[@]}" \
    --qrel $qrel \
    | tee "$out"

echo "wrote $out"
