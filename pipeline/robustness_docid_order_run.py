"""
Docid-ordered sanity-check run -- takes a doc-level TREC run and reorders its
top-`depth` hits by docid, which for UUID docids is an arbitrary order
unrelated to relevance. The pool (which docs are in the top-`depth`) and the
set of score values are unchanged: the original scores, sorted descending, are
handed out to the docs in docid order, so the reranker's relevance term keeps
its usual scale but no longer says anything about the docs. Hits below
`depth` are kept as they are.

Diagnostic, not a retrieval method: fed to a diversity reranker as
--run-file, the top-20 the reranker fits on is effectively random among the
base run's top-`depth`. See runs/docid-order/.

Usage:
    python pipeline/robustness_docid_order_run.py \
        --run-file runs/run.ragtime1.documents.Qwen3-Embedding-0.6B.txt \
        --output runs/docid-order/base/run.ragtime1.documents.Qwen3-Embedding-0.6B.docid-order.txt \
        [--depth 100] [--tag qwen3-embed-0.6b:doc:docid-order]
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from utils import load_run


def main():
    parser = argparse.ArgumentParser(description="Reorder a run's top-depth hits by docid")
    parser.add_argument("--run-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--depth", type=int, default=100)
    parser.add_argument("--tag", default="docid-order")
    args = parser.parse_args()

    run = load_run(args.run_file)  # {qid: [(docid, score), ...]} sorted by score desc
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as out:
        for qid in sorted(run):
            hits = run[qid]
            top, rest = hits[:args.depth], hits[args.depth:]
            docids = sorted(d for d, _ in top)
            scores = [s for _, s in top]  # already descending
            reordered = list(zip(docids, scores)) + rest
            for rank, (docid, score) in enumerate(reordered, start=1):
                out.write(f"{qid} Q0 {docid} {rank} {score:.6f} {args.tag}\n")
    print(f"wrote {args.output} ({len(run)} queries, top-{args.depth} reordered by docid)")


if __name__ == "__main__":
    main()
