"""
Decompose CRUX-MDS documents. They have no title: text-only prompt, same as RAGTIME.
Options and output: see generate.py.

    python -m data_prep.decontext.crux_mds --input corpus.jsonl.gz --output claims.jsonl
"""

from .generate import parse_args, run
from .prompts import user_prompt_en_no_title

if __name__ == "__main__":
    run(parse_args(__doc__), user_prompt_en_no_title)
