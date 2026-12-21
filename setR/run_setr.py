"""
SetR baseline (Lee et al., ACL 2025, https://aclanthology.org/2025.acl-long.861/),
zero-shot with an off-the-shelf LLM: the "selection_IRI" prompt
(Information Requirement Identification) from
https://github.com/LGAI-Research/SetR/blob/main/generate_data.py

For each query: top-k first-stage docs -> one LLM call -> parse
"### Final Selection: [i] [j] ..." -> write a TREC run with the selected docs
first (selection order), then the rest of the first-stage run in its order.

Usage:
    python setR/run_setr.py \
        --topics data/ragtime2025.topics.test.jsonl \
        --run-file runs/run.ragtime1.documents.Qwen3-Embedding-0.6B.txt \
        --corpus "$HOME/scratch/ragtime1/*.processed-claims.jsonl.gz" \
        --output runs/setr/run.ragtime1.Qwen3-Embedding-0.6B.setr-iri.txt
"""

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from utils import load_topics, load_corpus, load_run  # noqa: E402

# ---------------------------------------------------------------------------
# Prompts copied verbatim from LGAI-Research/SetR generate_data.py
# Copyright (c) LG AI Research. BSD 3-Clause License (see the SetR repo's License.md).
# ---------------------------------------------------------------------------
selection_sys_prompt = "You are RankLLM, an intelligent assistant that can rank and select passages based on their relevancy to the query."

selection_IRI_prompt = """I will provide you with {num} passages, each indicated by a numerical identifier []. Select the passages based on their relevance to the search query: {question}.

{context}


Search Query: {question}


Please follow the steps below:
Step 1. Please list up the information requirements to answer the query.
Step 2. for each requirement in Step 1, find the passages that has the information of the requirement.
Step 3. Choose the passages that mostly covers clear and diverse informations to answer the query. Number of passages is unlimited. The format of final output should be '### Final Selection: [] []', e.g., ### Final Selection: [4] [2]."""
# ---------------------------------------------------------------------------


def format_passage(i, doc, max_words):
    # SetR: "[i] title: {title}\t{text}" (title only if present), newlines -> one space
    text = " ".join(doc["text"].split()[:max_words])
    if doc["title"]:
        text = f"title: {doc['title']}\t{text}"
    return re.sub(r"\n+", " ", f"[{i}] {text}")


def parse_selection(output, n):
    # take the ids after the last "Final Selection", keep valid, de-duplicated, in order
    tail = output.rsplit("Final Selection", 1)[-1] if "Final Selection" in output else ""
    ids = []
    for m in re.findall(r"\[(\d+)\]", tail):
        i = int(m)
        if 1 <= i <= n and i not in ids:
            ids.append(i)
    return ids


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--topics", required=True)
    p.add_argument("--run-file", required=True)
    p.add_argument("--corpus", required=True, nargs="+")
    p.add_argument("--output", required=True)
    p.add_argument("--model", default="meta-llama/Llama-3.3-70B-Instruct")
    p.add_argument("--k", type=int, default=20, help="candidates shown to the LLM (SetR uses 20)")
    p.add_argument("--max-words", type=int, default=512, help="truncate each doc to this many words")
    p.add_argument("--max-tokens", type=int, default=4096, help="generation length (SetR uses 4096)")
    p.add_argument("--max-model-len", type=int, default=32768)
    p.add_argument("--tag", default="setr-iri")
    args = p.parse_args()

    topics = load_topics(args.topics)
    run = load_run(args.run_file)
    corpus = load_corpus(args.corpus)

    qids, prompts, cands = [], [], []
    for t in topics:
        qid = str(t["qid"])
        if qid not in run:
            continue
        docids = [d for d, _ in run[qid][: args.k]]
        context = "\n\n\n".join(format_passage(i + 1, corpus[d], args.max_words) for i, d in enumerate(docids))
        prompts.append(selection_IRI_prompt.format(num=len(docids), question=t["query"], context=context))
        qids.append(qid)
        cands.append(docids)

    from llm.vllm import LLM
    llm = LLM(args.model, temperature=0.0, max_tokens=args.max_tokens,
              dtype="bfloat16", max_model_len=args.max_model_len)
    outputs = llm.generate(prompts, system_message=selection_sys_prompt)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    n_fail = 0
    with open(args.output, "w") as fout, open(args.output + ".jsonl", "w") as fraw:
        for qid, docids, out in zip(qids, cands, outputs):
            sel = parse_selection(out, len(docids))
            n_fail += not sel
            selected = [docids[i - 1] for i in sel]
            rest = [d for d, _ in run[qid] if d not in selected]
            for rank, d in enumerate(selected + rest, start=1):
                fout.write(f"{qid} Q0 {d} {rank} {-rank} {args.tag}\n")
            fraw.write(json.dumps({"qid": qid, "candidates": docids, "selected": selected, "output": out}) + "\n")
    print(f"wrote {args.output} ({len(qids)} queries, {n_fail} with no parsable selection)")


if __name__ == "__main__":
    main()
