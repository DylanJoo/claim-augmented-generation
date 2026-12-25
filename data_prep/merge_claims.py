"""
Step 3 of the decomposition: join the generated statements with their corpus into the
format of the existing neuclir1/ragtime1 files, in corpus order:
    {"id", "title", "text", "statements"}   (*.processed-claims.jsonl.gz)
"""

import argparse
import glob
import gzip
import json
import os
import sys


def open_file(path):
    return gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", required=True, help="Corpus .jsonl or .jsonl.gz")
    parser.add_argument("--claims", required=True, nargs="+", help="Generated shards; globs accepted")
    parser.add_argument("--output", required=True, help="Output .jsonl.gz")
    parser.add_argument("--allow-missing", action="store_true",
                        help="Write documents without generated statements with an empty list instead of stopping")
    args = parser.parse_args()

    paths = sorted({p for pattern in args.claims for p in glob.glob(pattern)})
    if not paths:
        sys.exit(f"No claim files match {args.claims}")
    statements = {}
    for path in paths:
        with open_file(path) as f:
            for line in f:
                item = json.loads(line)
                statements[item["id"]] = item["statements"]
    print(f"Read statements of {len(statements)} documents from {len(paths)} file(s)")

    n_docs = n_claims = n_empty = 0
    missing = []
    tmp_path = args.output + ".tmp"
    with open_file(args.corpus) as fin, gzip.open(tmp_path, "wt", encoding="utf-8", compresslevel=6) as out:
        for line in fin:
            doc = json.loads(line)
            claims = statements.get(doc["id"])
            if claims is None:
                missing.append(doc["id"])
                claims = []
            elif not claims:
                n_empty += 1
            n_docs += 1
            n_claims += len(claims)
            out.write(json.dumps({"id": doc["id"], "title": doc.get("title") or "", "text": doc["text"],
                                  "statements": claims}, ensure_ascii=False) + "\n")

    print(f"{n_docs} documents, {n_claims} claims, {n_empty} with no statements, {len(missing)} not generated")
    if missing and not args.allow_missing:
        os.remove(tmp_path)
        sys.exit(f"Nothing written: e.g. {missing[:3]} not generated. Resubmit the generation job, "
                 "or pass --allow-missing.")
    os.replace(tmp_path, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
