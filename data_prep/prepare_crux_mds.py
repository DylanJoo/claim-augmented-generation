"""
Prepare CRUX-MDS (DUC04) for tevatron encoding and the retrieval pipeline.

Corpus: train+test of crux-mds-corpus, {"id", "contents"} -> {"id", "title", "text"}
Topics: crux-mds-duc04 requests,       {"id", "request"}  -> {"qid", "query", "meta"}

Qrels:  crux-mds-duc04 diversity qrels, same docid renaming as the corpus

Docids are renamed from "duc04-test-0:0#0" to "duc04-test-0:0$0", because the search
code reserves '#' for claims ("{docid}#{i}"). To compare a run with the original CRUX
files (e.g. ratings), turn the '$' back into '#'; no original docid contains a '$'.

Usage:
    # local clones in ~/datasets (default)
    python data_prep/prepare_crux_mds.py

    # download from the Hugging Face Hub instead
    python data_prep/prepare_crux_mds.py --from-hub
"""

import argparse
import gzip
import json
import os

from datasets import load_dataset
from tqdm import tqdm

CORPUS_REPO = "DylanJHJ/crux-mds-corpus"
CRUX_REPO = "DylanJHJ/crux"
CORPUS_FILES = {
    "train": ["collections/multi_news-train-docs.jsonl"],
    "test": ["collections/duc04-test-docs.jsonl", "collections/multi_news-test-docs.jsonl"],
}
TOPICS_FILE = "crux-mds-duc04/topic/requests.Llama-3.1-70B-Instruct.0-1.jsonl"
QRELS_FILE = "crux-mds-duc04/qrels/div_qrels-tau3.txt"


def rename_docid(docid):
    if docid.count("#") != 1 or "$" in docid:
        raise ValueError(f"Unexpected docid format: {docid}")
    return docid.replace("#", "$")


def load_corpus(args):
    if args.from_hub:
        return load_dataset(CORPUS_REPO, split="train+test")
    data_files = {split: [os.path.join(args.corpus_dir, f) for f in files]
                  for split, files in CORPUS_FILES.items()}
    return load_dataset("json", data_files=data_files, split="train+test")


def crux_path(args, filename):
    if args.from_hub:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(CRUX_REPO, filename, repo_type="dataset")
    return os.path.join(args.crux_dir, filename)


def write_corpus(dataset, output_path):
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    seen, n_empty = set(), 0
    # write to a temporary name, so an interrupted job never leaves a truncated corpus
    tmp_path = output_path + ".tmp"
    with gzip.open(tmp_path, "wt", encoding="utf-8", compresslevel=6) as out:
        for doc in tqdm(dataset, desc="Writing corpus"):
            docid = rename_docid(doc["id"])
            if docid in seen:
                raise ValueError(f"Duplicate docid: {docid}")
            seen.add(docid)
            text = (doc["contents"] or "").strip()
            n_empty += not text
            out.write(json.dumps({"id": docid, "title": "", "text": text},
                                 ensure_ascii=False) + "\n")
    os.replace(tmp_path, output_path)
    print(f"Wrote {len(seen)} documents ({n_empty} with empty text) to {output_path}")


def write_topics(input_path, output_path):
    n = 0
    with open(input_path, encoding="utf-8") as fin, open(output_path, "w", encoding="utf-8") as out:
        for line in fin:
            if not line.strip():
                continue
            topic = json.loads(line)
            out.write(json.dumps({
                "qid": topic["id"],
                "query": topic["request"].strip(),
                "meta": {"collection_id": "crux-mds-corpus", "track": "crux-mds-duc04"},
            }) + "\n")
            n += 1
    print(f"Wrote {n} topics to {output_path}")


def write_qrels(input_path, output_path):
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    n = 0
    with open(input_path, encoding="utf-8") as fin, open(output_path, "w", encoding="utf-8") as out:
        for line in fin:
            if not line.strip():
                continue
            qid, subtopic, docid, rel = line.split()
            out.write(f"{qid} {subtopic} {rename_docid(docid)} {rel}\n")
            n += 1
    print(f"Wrote {n} qrels to {output_path}")


def main():
    home = os.path.expanduser("~")
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from-hub", action="store_true", help="Download instead of reading local clones")
    parser.add_argument("--corpus-dir", default=f"{home}/datasets/crux-mds-corpus")
    parser.add_argument("--crux-dir", default=f"{home}/datasets/crux")
    parser.add_argument("--output-corpus", default=f"{home}/scratch/crux-mds/corpus.jsonl.gz")
    parser.add_argument("--output-topics", default="data/crux-mds-duc04.topics.test.jsonl")
    parser.add_argument("--output-qrels", default="data/crux-mds-duc04.qrel")
    args = parser.parse_args()

    write_topics(crux_path(args, TOPICS_FILE), args.output_topics)
    write_qrels(crux_path(args, QRELS_FILE), args.output_qrels)
    write_corpus(load_corpus(args), args.output_corpus)


if __name__ == "__main__":
    main()
