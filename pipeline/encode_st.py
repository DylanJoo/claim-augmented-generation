"""
Encode queries / documents / claims with a sentence-transformers model
(e.g. google/embeddinggemma-300m) and save tevatron-compatible pickles:
    pickle.dump((reps: np.ndarray[float32, N x D], lookup_ids: list[str]), f)
so the output plugs straight into pipeline/run_dense.py, run_hybrid_dense.py,
run_cc_kmeans.py, ...

Unlike tevatron's AutoModel + pooling, this runs the full ST module stack
(transformer -> mean pool -> Dense -> Dense -> Normalize) and applies the
model's own "query" / "document" prompts.

Input fields follow tevatron's EncodeDataset:
  query:    id  <- query_id | id | request_id | qid ; text <- query_text | query | request
  passage:  id  <- docid | id | _id ; text <- text | contents  (title prepended unless --exclude_title)
"""

import argparse
import gzip
import json
import logging
import os
import pickle

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def first(d, keys, default=None):
    for k in keys:
        if d.get(k) is not None:
            return d[k]
    return default


def open_file(fpath):
    if fpath.endswith(".gz"):
        return gzip.open(fpath, "rt", encoding="utf-8")
    return open(fpath, "r", encoding="utf-8")


def load_rows(path, is_query, exclude_title, shard_index, num_shards, unit_field=None):
    """Strided sharding (row i -> shard i % num_shards): one streaming pass.
    With unit_field (e.g. 'statements'), each document row expands into one row
    per unit with id '{docid}#{i}' (same as data_prep/flatten_claims.py);
    sharding is over documents, so a doc's claims stay in one shard."""
    ids, texts = [], []
    with open_file(path) as f:
        i = -1
        for line in f:
            line = line.strip()
            if not line:
                continue
            i += 1
            if i % num_shards != shard_index:
                continue
            row = json.loads(line)
            if unit_field:
                pid = first(row, ["docid", "id", "_id"])
                title = (row.get("title") or "").strip()
                for j, unit in enumerate(row.get(unit_field) or []):
                    text = unit.strip()
                    if title and not exclude_title:
                        text = title + " " + text
                    ids.append(f"{pid}#{j}")
                    texts.append(text)
                continue
            if is_query:
                rid = first(row, ["query_id", "id", "request_id", "qid"])
                text = first(row, ["query_text", "query", "request"], "")
            else:
                rid = first(row, ["docid", "id", "_id"])
                text = first(row, ["text", "contents"], "") or ""
                title = (row.get("title") or "").strip()
                if title and not exclude_title:
                    text = title + " " + text
            ids.append(str(rid))
            texts.append(text.strip())
    return ids, texts


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_name_or_path", default="google/embeddinggemma-300m")
    p.add_argument("--dataset_path", required=True)
    p.add_argument("--encode_output_path", required=True)
    p.add_argument("--encode_is_query", action="store_true")
    p.add_argument("--prompt_name", default=None,
                   help="ST prompt name; default 'query' or 'document' by --encode_is_query")
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--exclude_title", action="store_true")
    p.add_argument("--unit_field", default=None,
                   help="expand each document into its units, e.g. 'statements' for claims")
    p.add_argument("--dataset_shard_index", type=int, default=0)
    p.add_argument("--dataset_number_of_shards", type=int, default=1)
    p.add_argument("--bf16", action="store_true",
                   help="bf16 weights (embeddinggemma does NOT support fp16; fp32 is the safe default)")
    args = p.parse_args()

    prompt_name = args.prompt_name or ("query" if args.encode_is_query else "document")

    ids, texts = load_rows(args.dataset_path, args.encode_is_query, args.exclude_title,
                           args.dataset_shard_index, args.dataset_number_of_shards,
                           args.unit_field)
    logger.info("Loaded %d rows (shard %d/%d) from %s", len(ids),
                args.dataset_shard_index, args.dataset_number_of_shards, args.dataset_path)

    dtype = torch.bfloat16 if args.bf16 else torch.float32
    model = SentenceTransformer(args.model_name_or_path,
                                device="cuda" if torch.cuda.is_available() else "cpu",
                                model_kwargs={"dtype": dtype})
    model.max_seq_length = args.max_len
    logger.info("Modules:\n%s", model)
    logger.info("Model %s | prompt '%s' = %r | max_len %d | dtype %s",
                args.model_name_or_path, prompt_name, model.prompts.get(prompt_name),
                args.max_len, dtype)

    reps = model.encode(
        texts,
        prompt_name=prompt_name,
        batch_size=args.batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)

    os.makedirs(os.path.dirname(os.path.abspath(args.encode_output_path)), exist_ok=True)
    with open(args.encode_output_path, "wb") as f:
        pickle.dump((reps, ids), f)
    logger.info("Saved %s reps to %s", reps.shape, args.encode_output_path)


if __name__ == "__main__":
    main()
