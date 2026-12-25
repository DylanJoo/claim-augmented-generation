"""
Decompose documents into standalone statements with vLLM (in-process). Shared by
neuclir.py, ragtime.py, ragtime2.py and crux_mds.py, which only choose the prompt.

Writes one {"id", "statements"} per line. Finished documents are skipped, so the same
command resumes an interrupted run (keep --num_shards the same).
"""

import argparse
import gzip
import json
import os

from .prompts import system_prompt
from .utils import batch_iterator


def postprocess(text):
    x = text.strip().split('</s>')
    x = [xx.strip().replace('<s>', '').replace('</s>', '') for xx in x]
    return [xx for xx in x if xx not in ['', ' ', '\n']]


def open_file(path):
    return gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")


def load_done_ids(path):
    """Ids already written. Cuts off a half-written last line left by a killed job."""
    done = set()
    if not os.path.exists(path):
        return done
    valid_bytes = 0
    with open(path, "rb+") as f:
        for line in f:
            if not line.endswith(b"\n"):
                break
            done.add(json.loads(line)["id"])
            valid_bytes += len(line)
        f.truncate(valid_bytes)
    return done


def load_shard(path, shard_index, num_shards, done):
    docs = []
    with open_file(path) as f:
        for i, line in enumerate(f):
            if i % num_shards != shard_index:
                continue
            try:
                doc = json.loads(line)
            except json.JSONDecodeError:
                print(f"Skipped malformed line {i + 1} of {path}", flush=True)
                continue
            if doc["id"] not in done:
                docs.append({"id": doc["id"], "title": doc.get("title") or "", "text": doc["text"]})
    return docs


def parse_args(description):
    parser = argparse.ArgumentParser(description=description,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="Corpus .jsonl or .jsonl.gz with id, text (and title)")
    parser.add_argument("--output", required=True, help="Output .jsonl of this shard")
    parser.add_argument("--model", default="meta-llama/Llama-3.3-70B-Instruct")
    parser.add_argument("--num_gpus", type=int, default=2)
    parser.add_argument("--max_model_len", type=int, default=8192)
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--max_num_seqs", type=int, default=128, help="Documents decoded at once")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.95)
    parser.add_argument("--chunk_size", type=int, default=4096, help="Documents between two writes to disk")
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    return parser.parse_args()


def run(args, user_prompt):
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    done = load_done_ids(args.output)
    docs = load_shard(args.input, args.shard_index, args.num_shards, done)
    print(f"Shard {args.shard_index} of {args.num_shards}: {len(done)} done, {len(docs)} to do", flush=True)
    if not docs:
        return

    from vllm import LLM, SamplingParams
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=args.num_gpus,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    tokenizer = llm.get_tokenizer()
    sampling_params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_tokens)
    # vLLM stops the whole run on a prompt that is too long, so leave those out.
    # The margin covers the chat template and some room for the answer.
    max_prompt_tokens = args.max_model_len - 512

    n_seen = n_truncated = n_too_long = 0
    with open(args.output, "a", encoding="utf-8") as out:
        for batch in batch_iterator(docs, size=args.chunk_size):
            ids, messages = [], []
            for doc in batch:
                prompt = user_prompt.format(title=doc["title"], text=doc["text"])
                if len(tokenizer.encode(system_prompt + prompt)) > max_prompt_tokens:
                    n_too_long += 1
                    print(f"Skipped {doc['id']}: longer than --max_model_len allows", flush=True)
                    continue
                ids.append(doc["id"])
                messages.append([{"role": "system", "content": system_prompt},
                                 {"role": "user", "content": prompt}])
            outputs = llm.chat(messages, sampling_params, use_tqdm=False) if messages else []
            for docid, output in zip(ids, outputs):
                n_truncated += output.outputs[0].finish_reason == "length"
                out.write(json.dumps({"id": docid, "statements": postprocess(output.outputs[0].text)},
                                     ensure_ascii=False) + "\n")
            out.flush()
            n_seen += len(batch)
            print(f"{n_seen}/{len(docs)} documents, {n_truncated} cut off by the token limit, "
                  f"{n_too_long} skipped as too long", flush=True)
