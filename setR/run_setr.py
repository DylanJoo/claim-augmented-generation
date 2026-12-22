"""
SetR baseline (Lee et al., ACL 2025, https://aclanthology.org/2025.acl-long.861/),
zero-shot with an off-the-shelf LLM: the "selection_IRI" prompt
(Information Requirement Identification) from
https://github.com/LGAI-Research/SetR/blob/main/generate_data.py

For each query: split the top-`depth` first-stage docs into windows of `k`
(default 100 -> 5 windows of 20, SetR's own prompt size) -> one LLM call per
window -> parse "### Final Selection: [i] [j] ..." -> final subset = union of
the window selections, in window order (window 1's picks first, each in the
LLM's order) -> TREC run: selected docs first, then the rest of the
first-stage run in its order.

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
from utils import load_topics, load_run, _resolve_files, _open_file  # noqa: E402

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


def load_docs(patterns, needed):
    # like utils.load_corpus, but keeps only the docs we will show to the LLM
    docs = {}
    for fpath in _resolve_files(patterns):
        with _open_file(fpath) as f:
            for line in f:
                if not line.strip():
                    continue
                doc = json.loads(line)
                if doc["id"] in needed:
                    docs[doc["id"]] = {"title": (doc.get("title") or "").strip(),
                                       "text": (doc.get("text") or "").strip()}
    return docs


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
    p.add_argument("--k", type=int, default=20, help="docs per prompt / window (SetR uses 20)")
    p.add_argument("--depth", type=int, default=100, help="top-depth docs scanned in windows of k (100 -> 5 windows)")
    p.add_argument("--max-words", type=int, default=512, help="truncate each doc to this many words")
    p.add_argument("--max-tokens", type=int, default=4096, help="generation length (SetR uses 4096)")
    p.add_argument("--max-model-len", type=int, default=32768)
    p.add_argument("--tag", default="setr-iri")
    args = p.parse_args()

    topics = load_topics(args.topics)
    run = load_run(args.run_file)
    needed = {d for hits in run.values() for d, _ in hits[: args.depth]}
    corpus = load_docs(args.corpus, needed)

    # one prompt per (query, window)
    jobs, prompts = [], []
    for t in topics:
        qid = str(t["qid"])
        if qid not in run:
            continue
        top = [d for d, _ in run[qid][: args.depth]]
        for w in range(0, len(top), args.k):
            docids = top[w : w + args.k]
            context = "\n\n\n".join(format_passage(i + 1, corpus[d], args.max_words) for i, d in enumerate(docids))
            prompts.append(selection_IRI_prompt.format(num=len(docids), question=t["query"], context=context))
            jobs.append((qid, docids))

    import torch
    import vllm
    llm = vllm.LLM(args.model, dtype="bfloat16", max_model_len=args.max_model_len,
                   tensor_parallel_size=torch.cuda.device_count(), enable_prefix_caching=True,
                   disable_custom_all_reduce=True)
    messages = [[{"role": "system", "content": selection_sys_prompt},
                 {"role": "user", "content": prompt}] for prompt in prompts]
    params = vllm.SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    outputs = [o.outputs[0].text for o in llm.chat(messages, params)]

    # union of window selections, in window order
    sels = [[docids[i - 1] for i in parse_selection(out, len(docids))] for (_, docids), out in zip(jobs, outputs)]
    selected = {}
    for (qid, _), sel in zip(jobs, sels):
        selected.setdefault(qid, []).extend(sel)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as fout:
        for qid, sel in selected.items():
            rest = [d for d, _ in run[qid] if d not in sel]
            for rank, d in enumerate(sel + rest, start=1):
                fout.write(f"{qid} Q0 {d} {rank} {-rank} {args.tag}\n")
    with open(args.output + ".jsonl", "w") as fraw:
        for (qid, docids), sel, out in zip(jobs, sels, outputs):
            fraw.write(json.dumps({"qid": qid, "candidates": docids, "selected": sel, "output": out}) + "\n")
    n_fail = sum(not sel for sel in sels)
    print(f"wrote {args.output} ({len(selected)} queries, {len(jobs)} windows, "
          f"{n_fail} windows with no parsable selection)")


if __name__ == "__main__":
    main()
