"""
Subtopic-recall upper-bound run -- reorders a base run's top-`depth` docs with the
ground-truth subtopic qrel, so the ranking is the best achievable from that pool.
Same greedy as src/evaluator/rac_eval_ub.py (which only reports the metrics):

  - strecall (default): each step picks the pool doc covering the most subtopics
    not yet covered (greedy max coverage).
  - alpha_ndcg: each step picks the doc with the largest
    sum_s (1 - alpha) ** (# picked docs covering s) (Clarke et al., 2008).

Once nothing new can be gained the remaining pool docs keep their base-run order;
hits below `depth` are appended unchanged. Topics without qrels are left as they
are. It reads the test qrel, so it is a ceiling to compare against, not a method.

Usage:
    python pipeline/robustness_upperbound_run.py \
        --run-file runs/run.ragtime1.documents.Qwen3-Embedding-0.6B.txt \
        --qrel $HOME/trec2026/data/ragtime1/ragtime25-test-request.qrel \
        --output runs/upperbound/run.ragtime1.documents.Qwen3-Embedding-0.6B.ub-strecall-top100.txt \
        [--depth 100] [--objective strecall|alpha_ndcg] [--tag ub-strecall-top100]
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from utils import load_run
from src.evaluator.rac_eval import load_diversity_qrel
from src.evaluator.rac_eval_ub import build_subtopic_map, greedy_strecall_oracle, greedy_alpha_ndcg_oracle


def main():
    parser = argparse.ArgumentParser(description="Oracle (qrel-aware) reordering of a run's top-depth")
    parser.add_argument("--run-file", required=True)
    parser.add_argument("--qrel", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--depth", type=int, default=100)
    parser.add_argument("--objective", choices=["strecall", "alpha_ndcg"], default="strecall")
    parser.add_argument("--tag", default="ub-strecall-top100")
    args = parser.parse_args()

    run = load_run(args.run_file)  # {qid: [(docid, score), ...]} sorted by score desc
    subtopic_map = build_subtopic_map(load_diversity_qrel(args.qrel))
    greedy = greedy_strecall_oracle if args.objective == "strecall" else greedy_alpha_ndcg_oracle

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    n_oracle = 0
    with open(args.output, "w", encoding="utf-8") as out:
        for qid in sorted(run):
            docids = [d for d, _ in run[qid]]
            top, rest = docids[:args.depth], docids[args.depth:]
            if qid in subtopic_map:
                top = greedy(top, subtopic_map[qid])
                n_oracle += 1
            ranked = top + rest
            for rank, docid in enumerate(ranked, start=1):
                out.write(f"{qid} Q0 {docid} {rank} {len(ranked) - rank + 1} {args.tag}\n")
    print(f"wrote {args.output} ({len(run)} queries, {n_oracle} reordered by {args.objective} "
          f"oracle over top-{args.depth})")


if __name__ == "__main__":
    main()
