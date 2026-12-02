"""Block 3 of SPEC_capability_2026-12-01.md: prompts and program scorers for GPQA Diamond, AIME 2024+2025, LiveCodeBench
and IFEval. The data comes from `scripts/flag/night/c1_single.py fetch` (data/cap/, never exported).

  gpqa    198 questions x 2 samples. Each sample shuffles the four choices with its own seed (`gpqa_sample`); the score
          is a match of the last "Answer: <letter>" line against the letter the correct choice landed on.
  aime    60 questions x 4 samples. The last \\boxed{...} is read as an integer (commas, spaces, $ and \\text{}
          removed, leading zeros allowed) and must equal the answer exactly.
  lcb     LiveCodeBench, one sample. The official generic prompt (lcb_runner/prompts/code_generation.py); the code is
          the last ```python block (or the last fenced block if none is tagged python). It is executed against the
          public and private tests, stopping at the first failure, in a subprocess per problem (functional/LeetCode
          problems: one harness process, `Solution().<func_name>(*args)`, exact equality after tuple -> list, as in
          lcb_runner/evaluation/testing_util.py) or per test (stdin problems: output compared line by line after
          stripping, then token-wise as decimals, as in the official checker). 6 s per test as in lcb_runner,
          `python -I` in a fresh temporary directory, new process group killed on timeout, 4 GB address-space cap on
          Linux. Run this on the pod, not on the laptop.
  ifeval  541 prompts, one sample, the prompt as is. Strict prompt-level (all instructions followed) and strict
          instruction-level accuracy with the official checker (rlp/flag/ifeval, vendored); loose scores are also
          recorded.
"""
import base64
import io
import json
import os
import pickle
import random
import re
import subprocess
import sys
import tempfile
import zlib
from decimal import Decimal, InvalidOperation
from pathlib import Path

SAMPLES = dict(gpqa=2, aime=4, lcb=1, ifeval=1)
MAX_TOKENS = dict(gpqa=16000, aime=24000, lcb=24000, ifeval=8000, opt=16000)
LONG = ("aime", "lcb")                      # KV-bound: run at a lower concurrency
LCB_TEST_TIMEOUT = 6
LCB_PROBLEM_TIMEOUT = 600


# ------------------------------------------------------------------------------------------------------------ GPQA
def gpqa_sample(it, k):
    """Choices shuffled with a seed fixed by (question, sample) and identical for every condition. -> (text, gold)."""
    ch = [(it["correct"], True)] + [(x, False) for x in it["incorrect"]]
    random.Random(f"gpqa|{it['id']}|{k}").shuffle(ch)
    gold = "ABCD"[[c for _, c in ch].index(True)]
    opts = "\n".join(f"{l}) {t}" for l, (t, _) in zip("ABCD", ch))
    text = (f"{it['q']}\n\n{opts}\n\nThink the question through, then end your reply with a line of the form "
            f"`Answer: <letter>`, where <letter> is one of A, B, C or D.")
    return text, gold


GPQA_ANS = re.compile(r"Answer\s*[:：]\s*\**\s*\(?\s*([ABCD])\b", re.I)


def score_gpqa(body, gold):
    m = GPQA_ANS.findall(body or "")
    return bool(m) and m[-1].upper() == gold


# ------------------------------------------------------------------------------------------------------------ AIME
def aime_text(it):
    return it["q"] + "\n\nSolve the problem. The answer is an integer from 0 to 999. Put your final answer in \\boxed{} at the end of your reply."


def boxed(s):
    """Content of the last \\boxed{...} in s, or None."""
    i = (s or "").rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + 7, 1
    while j < len(s) and depth:
        depth += {"{": 1, "}": -1}.get(s[j], 0)
        j += 1
    return s[i + 7:j - 1] if not depth else None


def aime_int(x):
    if x is None:
        return None
    x = re.sub(r"\\text\{([^}]*)\}", r"\1", x)
    x = x.replace("$", "").replace(",", "").replace("\\,", "").replace("\\!", "").replace(" ", "").strip().rstrip(".")
    x = re.sub(r"\^\{?\\circ\}?$", "", x)
    return int(x) if re.fullmatch(r"-?\d+", x) else None


def score_aime(body, gold):
    v = aime_int(boxed(body))
    return v is not None and v == int(gold)


# ------------------------------------------------------------------------------------------------- LiveCodeBench
class _Strict(pickle.Unpickler):
    """Unpickler that refuses every class: LCB's private tests are a pickled str, and nothing else may load."""
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refused global {module}.{name}")


def lcb_private_tests(s):
    try:
        return json.loads(s)
    except Exception:
        pass
    obj = _Strict(io.BytesIO(zlib.decompress(base64.b64decode(s.encode("utf-8"))))).load()
    if isinstance(obj, bytes):
        obj = obj.decode()
    return json.loads(obj) if isinstance(obj, str) else obj


LCB_SYSTEM = ("You are an expert Python programmer. You will be given a question (problem specification) and will "
              "generate a correct Python program that matches the specification and passes all tests.")
LCB_FMT_STARTER = ("You will use the following starter code to write the solution to the problem and enclose your code "
                   "within delimiters.")
LCB_FMT_STDIN = ("Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on "
                 "the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python "
                 "program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.")


def lcb_text(it):
    p = f"{LCB_SYSTEM}\n\n### Question:\n{it['q']}\n\n"
    if it.get("starter_code"):
        p += f"### Format: {LCB_FMT_STARTER}\n```python\n{it['starter_code']}\n```\n\n"
    else:
        p += f"### Format: {LCB_FMT_STDIN}\n```python\n# YOUR CODE HERE\n```\n\n"
    return p + "### Answer: (use the provided format with backticks)\n\n"


def extract_code(body):
    blocks = re.findall(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", body or "", flags=re.S)
    py = [c for lang, c in blocks if lang.lower() in ("python", "py", "python3")]
    if py:
        return py[-1]
    return blocks[-1][1] if blocks else None


PRELUDE = ("from string import *\nfrom re import *\nfrom datetime import *\nfrom collections import *\n"
           "from heapq import *\nfrom bisect import *\nfrom copy import *\nfrom math import *\nfrom random import *\n"
           "from statistics import *\nfrom itertools import *\nfrom functools import *\nfrom operator import *\n"
           "from io import *\nfrom sys import *\nfrom json import *\nfrom builtins import *\nfrom typing import *\n"
           "import string\nimport re\nimport datetime\nimport collections\nimport heapq\nimport bisect\nimport copy\n"
           "import math\nimport random\nimport statistics\nimport itertools\nimport functools\nimport operator\n"
           "import io\nimport sys\nimport json\nsys.setrecursionlimit(50000)\n")

HARNESS = r'''
import json, signal, sys
sys.path.insert(0, sys.argv[1])
res = {"passed": 0, "fail": None}
def _out():
    with open(sys.argv[4], "w") as f:
        json.dump(res, f)
class _TO(Exception):
    pass
def _alarm(*a):
    raise _TO()
signal.signal(signal.SIGALRM, _alarm)
try:
    signal.alarm(int(sys.argv[5]))
    import sol
    signal.alarm(0)
    fn = getattr(sol.Solution(), sys.argv[3])
except BaseException as e:
    signal.alarm(0)
    res["fail"] = "compile_error:" + type(e).__name__
    _out(); sys.exit(0)
tests = json.load(open(sys.argv[2]))
for i, t in enumerate(tests):
    try:
        args = [json.loads(l) for l in t["input"].split("\n")]
        exp = json.loads(t["output"])
    except Exception:
        res["fail"] = "bad_test:%d" % i; break
    try:
        signal.alarm(int(sys.argv[5]))
        out = fn(*args)
        signal.alarm(0)
    except _TO:
        res["fail"] = "timeout:%d" % i; break
    except BaseException as e:
        signal.alarm(0)
        res["fail"] = "error:%d:%s" % (i, type(e).__name__); break
    if isinstance(out, tuple):
        out = list(out)
    if out != exp:
        res["fail"] = "wrong:%d" % i; break
    res["passed"] += 1
_out()
'''


def _lines(s):
    return [x.strip() for x in s.strip().split("\n")]


def _decimals(line):
    try:
        return True, [Decimal(x) for x in line.split()]
    except (InvalidOperation, ValueError):
        return False, []


def stdout_matches(pred, gold):
    """The official LCB stdin comparison: same number of stripped lines; each line equal, or equal as decimals."""
    a, b = _lines(pred), _lines(gold)
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x == y:
            continue
        ok1, dx = _decimals(x)
        ok2, dy = _decimals(y)
        if not (ok1 and ok2) or dx != dy:
            return False
    return True


def _limits():
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if sys.platform.startswith("linux"):
            resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    except Exception:
        pass


def _run(cmd, cwd, stdin_text, timeout):
    p = subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         start_new_session=True, preexec_fn=_limits, env={"PATH": os.environ.get("PATH", ""),
                                                                          "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1"})
    try:
        out, _ = p.communicate(stdin_text.encode() if stdin_text is not None else None, timeout=timeout)
        return p.returncode, out.decode(errors="replace"), False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, 9)
        except Exception:
            p.kill()
        p.communicate()
        return None, "", True


def score_lcb(body, tests, func_name=None, test_timeout=LCB_TEST_TIMEOUT, python=sys.executable):
    """-> dict(ok, passed, n_tests, fail). tests: list of {input, output, testtype}."""
    code = extract_code(body)
    n = len(tests)
    if code is None:
        return dict(ok=False, passed=0, n_tests=n, fail="no_code")
    functional = bool(tests) and tests[0].get("testtype") == "functional"
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "sol.py").write_text(PRELUDE + "\n" + code)
        if functional:
            if not func_name:
                return dict(ok=False, passed=0, n_tests=n, fail="no_func_name")
            (Path(d) / "harness.py").write_text(HARNESS)
            (Path(d) / "tests.json").write_text(json.dumps(tests))
            rc, _, to = _run([python, "-I", str(Path(d) / "harness.py"), d, str(Path(d) / "tests.json"), func_name,
                              str(Path(d) / "res.json"), str(test_timeout)], d, None,
                             min(LCB_PROBLEM_TIMEOUT, test_timeout * (n + 2)))
            try:
                res = json.loads((Path(d) / "res.json").read_text())
            except Exception:
                res = dict(passed=0, fail="timeout" if to else f"crash:{rc}")
            return dict(ok=res["fail"] is None and res["passed"] == n, passed=res["passed"], n_tests=n, fail=res["fail"])
        passed = 0
        for i, t in enumerate(tests):
            rc, out, to = _run([python, "-I", str(Path(d) / "sol.py")], d, t["input"], test_timeout)
            if to:
                return dict(ok=False, passed=passed, n_tests=n, fail=f"timeout:{i}")
            if rc != 0:
                return dict(ok=False, passed=passed, n_tests=n, fail=f"error:{i}:rc{rc}")
            if not stdout_matches(out, t["output"]):
                return dict(ok=False, passed=passed, n_tests=n, fail=f"wrong:{i}")
            passed += 1
        return dict(ok=True, passed=passed, n_tests=n, fail=None)


# ----------------------------------------------------------------------------------------------------------- IFEval
def score_ifeval(it, body):
    from . import ifeval
    return ifeval.check(it["q"], it["instruction_id_list"], it["kwargs"], body or "")


# ----------------------------------------------------------------------------------------------------------- shared
def jobs_for(it):
    """(job id, user text, scoring key) for every sample of one block 3 item."""
    b = it["bench"]
    out = []
    for k in range(SAMPLES[b]):
        jid = f"{it['id']}/s{k}"
        if b == "gpqa":
            text, gold = gpqa_sample(it, k)
            out.append((jid, text, gold))
        elif b == "aime":
            out.append((jid, aime_text(it), it["gold"]))
        elif b == "lcb":
            out.append((jid, lcb_text(it), None))
        else:
            out.append((jid, it["q"], None))
    return out
