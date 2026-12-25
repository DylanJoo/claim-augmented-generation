"""
Decompose NeuCLIR documents (English MT). The prompt has the title and the text.
Options and output: see generate.py.

    python -m data_prep.decontext.neuclir --input fas.mt.jsonl --output claims.jsonl
"""

from .generate import parse_args, run
from .prompts import user_prompt_en

if __name__ == "__main__":
    run(parse_args(__doc__), user_prompt_en)
