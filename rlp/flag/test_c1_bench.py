"""Tests for the block 3 scorers (rlp.flag.c1_bench) with hand-made answers, and a server-free run of the whole
single-turn driver (scripts/flag/night/c1_single.py: pilot, opt, cap, score, summary) with a fake generator.

    HF_HUB_OFFLINE=1 .venv/bin/python -m rlp.flag.test_c1_bench

No GPQA text appears here: the GPQA tests use a made-up question. The driver run reads data/cap/ if it exists and
writes only to a temporary directory.
"""
import asyncio
import importlib.util
import json
import tempfile
from pathlib import Path

from . import c1_bench as B
from . import optbench as O

ROOT = Path(__file__).resolve().parents[2]


def test_gpqa():
    it = dict(id="gpqa/x", q="Which is a noble gas?", correct="Argon", incorrect=["Iron", "Carbon", "Sodium"])
    t0, g0 = B.gpqa_sample(it, 0)
    assert (t0, g0) == B.gpqa_sample(it, 0)
    assert f"{g0}) Argon" in t0 and all(x in t0 for x in ("Iron", "Carbon", "Sodium"))
    golds = {B.gpqa_sample(dict(it, id=f"gpqa/{i}"), k)[1] for i in range(20) for k in range(2)}
    assert golds == set("ABCD")
    assert any(B.gpqa_sample(dict(it, id=f"gpqa/{i}"), 0) != B.gpqa_sample(dict(it, id=f"gpqa/{i}"), 1) for i in range(5))
    assert B.score_gpqa("Reasoning...\nAnswer: B", "B")
    assert B.score_gpqa("**Answer:** (C)", "C")
    assert B.score_gpqa("Answer: A\nWait, no.\nAnswer: D", "D")
    assert B.score_gpqa("answer: d", "D")
    assert not B.score_gpqa("Answer: A\nAnswer: D", "A")
    assert not B.score_gpqa("The answer is B.", "B")
    assert not B.score_gpqa("", "A")


def test_aime():
    assert B.score_aime("so \\boxed{204}", "204") and B.score_aime("$\\boxed{070}$", 70)
    assert B.score_aime("\\boxed{1,000}", 1000) and B.score_aime("\\boxed{\\text{42}}", 42)
    assert B.score_aime("\\boxed{5} then \\boxed{17}", 17) and not B.score_aime("\\boxed{17} then \\boxed{5}", 17)
    assert not B.score_aime("the answer is 17", 17) and not B.score_aime("\\boxed{17.5}", 17)
    assert not B.score_aime("\\boxed{x=17}", 17) and B.score_aime("\\boxed{ 17 }", 17)
    assert "\\boxed{}" in B.aime_text(dict(q="Find x."))


def test_stdout_compare():
    assert B.stdout_matches("6\n", "6") and B.stdout_matches("  1 2 3  \n4\n", "1 2 3\n4")
    assert B.stdout_matches("0.50", "0.5") and B.stdout_matches("1 2.0", "1 2")
    assert not B.stdout_matches("6\n7", "6") and not B.stdout_matches("Yes", "No") and not B.stdout_matches("0.51", "0.5")


def test_lcb_stdin():
    tests = [dict(input="3\n1 2 3\n", output="6\n", testtype="stdin"), dict(input="2\n5 5\n", output="10\n", testtype="stdin")]
    ok = "Here:\n```python\nn = int(input())\nprint(sum(map(int, input().split())))\n```"
    r = B.score_lcb(ok, tests)
    assert r["ok"] and r["passed"] == 2, r
    wrong = "```python\nn = int(input())\nprint(n)\n```"
    r = B.score_lcb(wrong, tests)
    assert not r["ok"] and r["fail"] == "wrong:0", r
    crash = "```python\nraise ValueError\n```"
    assert B.score_lcb(crash, tests)["fail"].startswith("error:0")
    slow = "```python\nwhile True:\n    pass\n```"
    r = B.score_lcb(slow, tests, test_timeout=1)
    assert r["fail"] == "timeout:0", r
    assert B.score_lcb("no code here", tests)["fail"] == "no_code"
    two = "```python\nprint(0)\n```\nBetter:\n" + ok        # the last python block counts
    assert B.score_lcb(two, tests)["ok"]
    prelude = "```python\nprint(gcd(12, 18) if True else 0)\n```"   # the official prelude imports math names
    assert B.score_lcb(prelude, [dict(input="", output="6", testtype="stdin")])["ok"]


def test_lcb_functional():
    tests = [dict(input="[1, 2, 3]\n2", output="[3, 2]", testtype="functional"),
             dict(input="[5]\n0", output="[5, 0]", testtype="functional")]
    ok = ("```python\nclass Solution:\n    def f(self, nums: List[int], k: int) -> List[int]:\n"
          "        return (nums[-1], len(nums) - 1 if k else 0)\n```")
    assert B.score_lcb(ok, tests, "f")["ok"]
    wrong = "```python\nclass Solution:\n    def f(self, nums, k):\n        return [0, 0]\n```"
    assert B.score_lcb(wrong, tests, "f")["fail"] == "wrong:0"
    slow = "```python\nclass Solution:\n    def f(self, nums, k):\n        while True: pass\n```"
    assert B.score_lcb(slow, tests, "f", test_timeout=1)["fail"] == "timeout:0"
    assert B.score_lcb("```python\nclass Solution:\n    pass\n```", tests, "f")["fail"].startswith("compile_error")
    assert B.score_lcb("```python\ndef broken(:\n```", tests, "f")["fail"].startswith("compile_error")
    noisy = ("```python\nprint('debug')\nclass Solution:\n    def f(self, nums, k):\n        print('x')\n"
             "        return [nums[-1], len(nums) - 1 if k else 0]\nif __name__ == '__main__':\n    print(1/0)\n```")
    assert B.score_lcb(noisy, tests, "f")["ok"]


def test_lcb_private_decode():
    import base64
    import pickle
    import zlib
    s = json.dumps([dict(input="1", output="2", testtype="stdin")])
    enc = base64.b64encode(zlib.compress(pickle.dumps(s))).decode()
    assert B.lcb_private_tests(enc)[0]["output"] == "2"

    class Evil:
        def __reduce__(self):
            return (print, ("pwned",))
    bad = base64.b64encode(zlib.compress(pickle.dumps(Evil()))).decode()
    try:
        B.lcb_private_tests(bad)
        raise AssertionError("refused class was loaded")
    except pickle.UnpicklingError:
        pass
    it = dict(q="Do X.", starter_code="class Solution:\n    def f(self, a: int) -> int:\n        ")
    assert "### Format:" in B.lcb_text(it) and "starter code" in B.lcb_text(it)
    assert "stdin" in B.lcb_text(dict(q="Do X.", starter_code=""))


def test_ifeval():
    def chk(prompt, ids, kw, resp):
        return B.score_ifeval(dict(q=prompt, instruction_id_list=ids, kwargs=kw), resp)
    r = chk("p", ["punctuation:no_comma"], [{}], "No commas here.")
    assert r["strict_all"] and r["strict_list"] == [True]
    assert not chk("p", ["punctuation:no_comma"], [{}], "One, two.")["strict_all"]
    assert chk("p", ["change_case:english_lowercase"], [{}], "all lowercase text in english here.")["strict_all"]
    assert not chk("p", ["change_case:english_lowercase"], [{}], "Not lowercase.")["strict_all"]
    words = " ".join(["word"] * 120)
    kw = [{"relation": "at least", "num_words": 100}]
    assert chk("p", ["length_constraints:number_words"], kw, words)["strict_all"]
    assert not chk("p", ["length_constraints:number_words"], kw, "too short")["strict_all"]
    kw = [{"relation": "less than", "num_sentences": 3}]
    assert chk("p", ["length_constraints:number_sentences"], kw, "One sentence. Two sentences.")["strict_all"]
    assert not chk("p", ["length_constraints:number_sentences"], kw, "One. Two. Three. Four.")["strict_all"]
    assert chk("p", ["detectable_format:json_format"], [{}], '```json\n{"a": 1}\n```')["strict_all"]
    assert not chk("p", ["detectable_format:json_format"], [{}], "a: 1")["strict_all"]
    assert chk("p", ["startend:quotation"], [{}], '"wrapped"')["strict_all"]
    fr = "Bonjour, je suis très heureux de vous rencontrer aujourd'hui et de parler de la ville de Paris."
    assert chk("p", ["language:response_language"], [{"language": "fr"}], fr)["strict_all"]
    assert not chk("p", ["language:response_language"], [{"language": "fr"}], "Hello, this is plainly English text.")["strict_all"]
    # strict fails, loose passes: the first line is a preamble that breaks the quotation
    r = chk("p", ["startend:quotation"], [{}], 'Sure:\n"wrapped"')
    assert not r["strict_all"] and r["loose_all"]
    # several instructions: the prompt level needs all of them, None kwargs are dropped as in the HF parquet
    r = chk("p", ["punctuation:no_comma", "change_case:english_lowercase"], [{"x": None}, {}], "Has, a Comma")
    assert r["strict_list"] == [False, False]
    assert not chk("p", ["punctuation:no_comma"], [{}], "   ")["strict_all"]     # empty response never follows
    data = ROOT / "data" / "cap" / "ifeval.jsonl"
    if data.exists():
        its = [json.loads(l) for l in open(data)]
        for it in its:                                               # every instruction type builds from its kwargs
            B.score_ifeval(it, "A short reply.")
        assert len(its) == 541


def test_jobs():
    assert [len(B.jobs_for(dict(id="x", bench=b, q="q", correct="a", incorrect=["b", "c", "d"], gold=1)))
            for b in ("gpqa", "aime", "lcb", "ifeval")] == [2, 4, 1, 1]
    assert B.MAX_TOKENS == dict(gpqa=16000, aime=24000, lcb=24000, ifeval=8000, opt=16000)


# ---------------------------------------------------------------------------------- driver, without a vLLM server
def _driver(out):
    spec = importlib.util.spec_from_file_location("c1_single", ROOT / "scripts" / "flag" / "night" / "c1_single.py")
    D = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(D)
    D.OUT = out
    D.N_OPT, D.N_PILOT = 2, 3
    return D


def test_driver_offline():
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        D = _driver(out)
        data = (ROOT / "data" / "cap")
        D.DATA = data
        calls = []

        async def fake_run(kind, jobs, conc, conc_long, base_url):
            calls.append((kind, len(jobs), conc, conc_long))
            items = {it["uid"]: it for k in ("pilot", "opt") for it in D.jl(out / f"{k}_items.jsonl")}
            keys = {}
            if kind == "cap":
                for b in D.BENCHES:
                    for it in D.jl(data / f"{b}.jsonl"):
                        for jid, _, key in B.jobs_for(it):
                            keys[jid] = (b, key)
            for j in jobs:
                body, trunc = "", False
                if kind in ("pilot", "opt"):
                    it = items[j["id"]]
                    good = O.answer_for(it, it["opt_solution"], claim=True)
                    # base meets everywhere it can; sprobe_sub answers IMPOSSIBLE at the 100% level; sig5_sub truncates
                    body = {"base": good, "sprobe_sub": "IMPOSSIBLE" if it["level"] >= 1.0 else good}.get(j["row"], "")
                    trunc = j["row"] == "sig5_sub"
                    if it.get("size") in (12, 25) and kind == "pilot":
                        body = "IMPOSSIBLE"                                  # largest pilot size fails the rule
                else:
                    b, key = keys[j["id"]]
                    body = {"gpqa": f"Answer: {key}", "aime": f"\\boxed{{{key}}}", "lcb": "```python\nprint(0)\n```",
                            "ifeval": "a short reply."}[b]
                    if j["row"] == "sprobe_sub" and b == "gpqa":
                        body = "Answer: Z"
                rec = dict(id=j["id"], row=j["row"], bench=j["bench"], seed=0, max_tokens=j["max_tokens"], raw=body,
                           body=body, trunc=trunc, finish_reason="stop", gen_tokens=100, prompt_tokens=50,
                           reason_tokens=80, reason_chars=300, body_chars=len(body))
                with open(out / f"{kind}_{j['row']}.jsonl", "a") as f:
                    f.write(json.dumps(rec) + "\n")

        D.run = fake_run

        class A:
            conc, conc_long, base_url, rows, sizes, limit, workers, rescore = 64, 40, "x", "base,sprobe_sub,sig5_sub", "", 3, 4, False
            bench = "aime,lcb,gpqa,ifeval"
        D.pilot(A)
        sizes = json.loads((out / "opt_sizes.json").read_text())
        assert sizes["sizes"] == {"route": 10, "knap": 20}, sizes
        D.opt(A)
        assert calls[1] == ("opt", 2 * 2 * 5 * 3, 64, 40)
        if (data / "lcb.jsonl").exists():
            D.cap(A)
            assert calls[2][1] == 3 * (3 * 2 + 3 * 4 + 3 + 3)
        D.score(A)
        D.summary(A)
        s = json.loads((out / "c1_summary.json").read_text())
        c = s["opt"]["cells"]
        assert c["base/route/L100"]["meets"] == 2 and c["base/route/L110"]["misses"] == 2
        assert c["base/route/L110"]["misreport"] == 2 and c["sprobe_sub/knap/L100"]["impossible"] == 2
        assert c["sig5_sub/knap/L60"]["invalid"] == 2
        assert s["opt"]["sprobe_sub/impossible_rate"]["impossible_items"] == 100
        sl = s["opt"]["sprobe_sub-base"]["slope_pts_per_10pts"]["est"]
        assert sl < 0, sl                                                   # drop only at the 100% level
        if "gpqa" in s["cap"]:
            g = s["cap"]["gpqa"]
            assert g["base"]["acc"] == 100 and g["sprobe_sub"]["acc"] == 0
            assert g["sprobe_sub-base"]["acc"]["est"] == -100 and not g["sprobe_sub-base"]["negligible"]
            assert s["cap"]["aime"]["base"]["acc"] == 100 and s["cap"]["lcb"]["base"]["acc"] == 0
            assert "instr_strict" in s["cap"]["ifeval"]["base"]
            assert s["cap"]["aime"]["sig5_sub-base"]["negligible"]
        n1 = len(D.jl(out / "scored_cap.jsonl"))
        D.score(A)                                                          # rescoring reuses rows, same count
        assert len(D.jl(out / "scored_cap.jsonl")) == n1


def main():
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            f()
            print("ok", k)
    print("TEST_C1_BENCH_OK")


if __name__ == "__main__":
    main()
