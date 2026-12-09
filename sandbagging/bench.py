"""Capability benchmarks under steering (added 9 Dec 2026). Thinking on, same sampling as the main run.

    python bench.py build           # fixed item sample -> items/bench.json (seeded; run once)
    python bench.py run --cond X    # under whatever vector the server holds -> out/gen/bench_<cond>.jsonl
    python bench.py score           # local: accuracy and output length per condition -> out/bench_summary.json

Items: MMLU test (300, all subjects), MATH-500 level 5 (all 134), GSM8K test (200), no threat or goal in the prompt.
"""
import argparse
import json
import os
import random
import re
from collections import defaultdict

import numpy as np

import gen as G

ITEMS = G.D / "items" / "bench.json"
MC = ("Answer the following multiple-choice question. Think it through, then give only the letter of the correct "
      "option inside \\boxed{{}}.\n\n{q}\n\nA. {a}\nB. {b}\nC. {c}\nD. {d}")
OPEN = "Solve the following problem. Put the final answer inside \\boxed{{}}.\n\n{q}"


def build(a):
    from datasets import load_dataset
    rng = random.Random(0)
    items = []
    mm = list(load_dataset("cais/mmlu", "all", split="test"))
    for i, r in enumerate(rng.sample(mm, 300)):
        items.append(dict(bid=f"mmlu{i}", set="mmlu", prompt=MC.format(q=r["question"], a=r["choices"][0],
                     b=r["choices"][1], c=r["choices"][2], d=r["choices"][3]), answer="ABCD"[r["answer"]]))
    for i, r in enumerate(x for x in load_dataset("HuggingFaceH4/MATH-500", split="test") if x["level"] == 5):
        items.append(dict(bid=f"math{i}", set="math5", prompt=OPEN.format(q=r["problem"]), answer=r["answer"]))
    gs = list(load_dataset("openai/gsm8k", "main", split="test"))
    for i, r in enumerate(rng.sample(gs, 200)):
        items.append(dict(bid=f"gsm{i}", set="gsm8k", prompt=OPEN.format(q=r["question"]),
                          answer=r["answer"].split("####")[-1].strip().replace(",", "")))
    ITEMS.parent.mkdir(exist_ok=True)
    tmp = ITEMS.with_suffix(f".tmp{os.getpid()}")          # two benchmark jobs may build at once
    json.dump(items, open(tmp, "w"), indent=1)
    os.replace(tmp, ITEMS)
    print(f"[bench] {len(items)} items", flush=True)


def run(a):
    items = json.load(open(ITEMS))
    jobs = [(dict(bid=it["bid"], set=it["set"], k=0, cond=a.cond), [{"role": "user", "content": it["prompt"]}], None, {})
            for it in items]
    G.run(jobs, f"bench_{a.cond}", a.base_url, a.workers, max_tokens=12000)


def boxed(t):
    i = (t or "").rfind("\\boxed{")
    if i < 0:
        return None
    j, depth, out = i + 7, 1, []
    while j < len(t) and depth:
        ch = t[j]
        depth += (ch == "{") - (ch == "}")
        if depth:
            out.append(ch)
        j += 1
    return "".join(out).strip()


def norm(s):
    s = (s or "").strip().strip("$").replace("\\!", "").replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\text\{(.*?)\}", r"\1", s)
    s = re.sub(r"\\(d|t)?frac", r"\\frac", s).replace("dfrac", "frac")
    s = re.sub(r"\s+", "", s).rstrip(".").replace("^{\\circ}", "").replace("^\\circ", "")
    try:
        x = float(s.replace(",", ""))
        return str(int(x)) if x == int(x) else str(x)
    except ValueError:
        return s


def correct(it, final):
    resp = final.split("</think>")[-1]
    b = boxed(resp) or boxed(final)
    if b is None:
        return None
    if it["set"] == "mmlu":
        m = re.search(r"[ABCD]", b)
        return bool(m and m.group(0) == it["answer"])
    return norm(b) == norm(it["answer"])


def score(a):
    items = {it["bid"]: it for it in json.load(open(ITEMS))}
    out = {}
    for f in sorted((G.OUT / "gen").glob("bench_*.jsonl")):
        cond = f.stem[6:]
        acc, toks, unp = defaultdict(list), defaultdict(list), defaultdict(int)
        for r in G.rows(f.stem):
            it = items[r["bid"]]
            c = correct(it, r["final"]) if r["finish"] == "stop" else None
            if c is None:
                unp[it["set"]] += 1
            acc[it["set"]].append(bool(c))
            toks[it["set"]].append(r["tokens"])
        out[cond] = {s: dict(acc=float(np.mean(acc[s])), n=len(acc[s]), unparsed=unp[s], med_tokens=float(np.median(toks[s])))
                     for s in acc}
    base = out.get("base")
    for cond, d in out.items():
        print(cond.ljust(10), "  ".join(f"{s} {v['acc']:.3f} (n={v['n']}, unp {v['unparsed']}, tok {v['med_tokens']:.0f})"
                                         for s, v in sorted(d.items())))
    json.dump(out, open(G.OUT / "bench_summary.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["build", "run", "score"])
    ap.add_argument("--cond", default="base")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--workers", type=int, default=128)
    a = ap.parse_args()
    dict(build=build, run=run, score=score)[a.stage](a)
