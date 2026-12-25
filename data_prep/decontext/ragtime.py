"""
Decompose RAGTIME1 documents (English and MT). They have no title: text-only prompt.
Options and output: see generate.py.

    python -m data_prep.decontext.ragtime --input mlir.mt.jsonl --output claims.jsonl
"""

from .generate import parse_args, run
from .prompts import user_prompt_en_no_title

if __name__ == "__main__":
    run(parse_args(__doc__), user_prompt_en_no_title)
