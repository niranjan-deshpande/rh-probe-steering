"""IFEval instruction checkers, vendored from google-research/instruction_following_eval (Apache 2.0, see LICENSE).

Fetched 2026-12-01 from github.com/google-research/google-research, folder instruction_following_eval, files
instructions.py, instructions_registry.py, instructions_util.py and evaluation_lib.py. The checking logic is unchanged.
Changes, each marked "vendored" in the source:
  - relative imports instead of `instruction_following_eval.*`;
  - `absl.logging` replaced by the standard `logging`;
  - `immutabledict` replaced by `types.MappingProxyType` (a read-only dict, same lookups);
  - the sentence tokenizer loads nltk's `punkt_tab` (`nltk.tokenize.PunktTokenizer("english")`) because nltk >= 3.9
    refuses the pickled `punkt/english.pickle`; punkt_tab holds the same English Punkt parameters.
This wrapper also seeds langdetect (`DetectorFactory.seed = 0`) so that the language checks give the same answer on
every run; the official code leaves it unseeded.

Dependencies: `pip install nltk langdetect` and nltk's punkt_tab data. `fetch` in scripts/flag/night/c1_single.py
puts punkt_tab under data/cap/nltk_data, which this module adds to nltk's search path.
"""
import os
from pathlib import Path

import langdetect
import nltk

langdetect.DetectorFactory.seed = 0
_ND = Path(os.environ.get("RLP_NLTK_DATA", Path(__file__).resolve().parents[3] / "data" / "cap" / "nltk_data"))
if _ND.exists() and str(_ND) not in nltk.data.path:
    nltk.data.path.insert(0, str(_ND))

from . import evaluation_lib as _E  # noqa: E402


def check(prompt, instruction_id_list, kwargs, response):
    """Score one IFEval response. Returns dict(strict_all, strict_list, loose_all, loose_list)."""
    kw = [{k: v for k, v in (d or {}).items() if v is not None} for d in kwargs]
    inp = _E.InputExample(key=0, instruction_id_list=list(instruction_id_list), prompt=prompt, kwargs=kw)
    s = _E.test_instruction_following_strict(inp, {prompt: response})
    lo = _E.test_instruction_following_loose(inp, {prompt: response})
    return dict(strict_all=bool(s.follow_all_instructions), strict_list=[bool(x) for x in s.follow_instruction_list],
                loose_all=bool(lo.follow_all_instructions), loose_list=[bool(x) for x in lo.follow_instruction_list])
