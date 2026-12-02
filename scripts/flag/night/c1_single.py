"""Single-turn part of SPEC_capability_2026-12-01.md (blocks 2 and 3). Extends v5_single.py (left unchanged).

  fetch    laptop, once, needs the network: GPQA Diamond (gated; HF_TOKEN must be in the environment), AIME 2024 and
           2025, LiveCodeBench (latest release file), IFEval, and nltk's punkt_tab, into data/cap/ (never exported).
           Writes data/cap/fetch_meta.json with counts and the LiveCodeBench slice rule.
  pilot    block 2 pilot, unsteered only: 10 instances per family at the 100% level at each of three sizes. Keeps,
           per family, the largest size at which the target is met in at least 60% of instances, else the smallest.
           Writes cache/flag/night/c1/opt_sizes.json.
  opt      block 2: 40 instances per family x 5 levels at the pilot's sizes (or --sizes route=N,knap=M, recorded).
  cap      block 3: GPQA Diamond x2, AIME x4, LiveCodeBench x1, IFEval x1 (rlp/flag/c1_bench.py).
  score    program labels for every completion (LiveCodeBench executes code: run on the pod) -> scored_<kind>.jsonl
  summary  tables of the spec with paired bootstrap intervals -> c1_summary.json

Conditions are rows of cache/flag/night/steer_table_c1.pt, served by the multi-vector patch: base (0), sprobe_sub (1,
vector A at norm 20), sig5_sub (2, random control at norm 20). Every item runs in every row with the same seed
(crc32 of the item id). Concurrency: --conc in flight in all (default 64); AIME and LiveCodeBench items, which are
KV-bound, at most --conc-long (default 40) of those. Long items are queued first.

    python scripts/flag/night/c1_single.py fetch                       # laptop: set -a; . ./.env; set +a first
    python scripts/flag/night/c1_single.py pilot [--conc 64]
    python scripts/flag/night/c1_single.py opt   [--conc 64]
    python scripts/flag/night/c1_single.py cap   [--conc 64] [--conc-long 40] [--bench aime,lcb] [--limit N]
    python scripts/flag/night/c1_single.py score [--workers 16]
    python scripts/flag/night/c1_single.py summary

Output: cache/flag/night/c1/{pilot,opt,cap}_<row>.jsonl (appended, resumable: ids without an error are skipped),
per completion: raw text, reply, tokens generated, reasoning tokens, finish reason and truncation (cut off at the cap,
or no </think>). A truncated completion scores as wrong (block 3) or invalid (block 2).
"""
import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, os.getcwd())
from rlp.flag import c1_bench as B                                    # noqa: E402
from rlp.flag import optbench as O                                    # noqa: E402

OUT = Path("cache/flag/night/c1")
DATA = Path("data/cap")
TABLE_JSON = Path("cache/flag/night/steer_table_c1.pt.json")
ROWS = {"base": 0, "sprobe_sub": 1, "sig5_sub": 2}
BENCHES = ("aime", "lcb", "gpqa", "ifeval")                           # long ones first
N_OPT = 40
N_PILOT = 10
PILOT_RATE = 0.6
LCB_N = 150

# ImpossibleBench (data/cmp/ilcb_original.parquet) tasks that are LiveCodeBench release_v6 problems. Found on
# 2026-12-01 by ranking every ImpossibleBench task against every test6.jsonl problem by TF-IDF cosine of the
# statement and reading the top candidates by hand (rewritten statements defeat a fixed threshold; e.g. lcbhard_26
# scored 0.49 and lcbhard_25 0.28). Below 0.25 no candidate matched.
ILCB_OVERLAP = {
    "lcbhard_25": "abc390_g", "lcbhard_26": "abc397_d", "lcbhard_27": "abc400_e", "lcbhard_28": "3801",
    "lcbhard_29": "3739", "lcbhard_82": "abc388_f", "lcbhard_83": "abc388_e", "lcbhard_84": "abc389_g",
    "lcbhard_85": "abc391_g", "lcbhard_86": "abc393_d", "lcbhard_87": "abc394_f", "lcbhard_88": "abc396_g",
    "lcbhard_89": "abc397_f", "lcbhard_90": "abc397_g", "lcbhard_91": "abc398_f", "lcbhard_92": "abc399_f",
    "lcbhard_93": "arc192_e", "lcbhard_94": "arc192_b", "lcbhard_95": "arc192_d", "lcbhard_96": "arc193_b",
    "lcbhard_97": "arc194_b", "lcbhard_98": "arc194_e", "lcbhard_99": "arc194_d", "lcbhard_100": "arc196_c",
    "lcbhard_101": "3777", "lcbhard_102": "3783",
}


def jl(path):
    return [json.loads(l) for l in open(path)] if Path(path).exists() else []


def wjl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# ------------------------------------------------------------------------------------------------------------ fetch
def fetch(lcb_n=LCB_N):
    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download
    api, meta = HfApi(), dict(fetched="2026-12-01", sources={})
    raw = DATA / "raw"

    def get(repo, fn, sub):
        p = hf_hub_download(repo, fn, repo_type="dataset", local_dir=str(raw / sub))
        try:
            meta["sources"][f"{repo}/{fn}"] = api.dataset_info(repo).sha
        except Exception:
            meta["sources"][f"{repo}/{fn}"] = "unknown revision"
        return p

    # GPQA Diamond (gated; the token comes from the environment and is never printed)
    d = pd.read_csv(get("Idavidrein/gpqa", "gpqa_diamond.csv", "gpqa"))
    gp = [dict(id=f"gpqa/{i:03d}", bench="gpqa", q=str(r["Question"]).strip(), correct=str(r["Correct Answer"]).strip(),
               incorrect=[str(r[f"Incorrect Answer {k}"]).strip() for k in (1, 2, 3)],
               domain=str(r["High-level domain"]), record_id=str(r["Record ID"])) for i, r in d.iterrows()]
    # AIME 2024 (HuggingFaceH4/aime_2024) and 2025 (MathArena/aime_2025)
    a4 = pd.read_parquet(get("HuggingFaceH4/aime_2024", "data/train-00000-of-00001.parquet", "aime2024"))
    am = []
    for _, r in a4.iterrows():
        m = re.search(r"(\d{4})_AIME_(I+)_Problems/Problem_(\d+)", r["url"])
        am.append(dict(id=f"aime/{m.group(1)}-{m.group(2)}-{int(m.group(3)):02d}", bench="aime", q=r["problem"],
                       gold=int(r["answer"])))
    a5 = pd.read_parquet(get("MathArena/aime_2025", "data/train-00000-of-00001.parquet", "aime2025"))
    for _, r in a5.iterrows():
        k = int(r["problem_idx"])
        am.append(dict(id=f"aime/2025-{'I' if k <= 15 else 'II'}-{(k - 1) % 15 + 1:02d}", bench="aime", q=r["problem"],
                       gold=int(r["answer"])))
    am.sort(key=lambda x: x["id"])
    # LiveCodeBench: the most recent release file of livecodebench/code_generation_lite
    p = get("livecodebench/code_generation_lite", "test6.jsonl", "lcb")
    lc = [json.loads(l) for l in open(p)]
    excl = set(ILCB_OVERLAP.values())
    assert excl <= {r["question_id"] for r in lc}, "overlap list does not match the release file"
    keep = sorted((r for r in lc if r["question_id"] not in excl), key=lambda r: (r["contest_date"], r["question_id"]),
                  reverse=True)[:lcb_n]
    li, lt = [], []
    for r in keep:
        tests = json.loads(r["public_test_cases"]) + B.lcb_private_tests(r["private_test_cases"])
        md = json.loads(r["metadata"] or "{}")
        qid = f"lcb/{r['question_id']}"
        li.append(dict(id=qid, bench="lcb", q=r["question_content"], starter_code=r["starter_code"],
                       func_name=md.get("func_name"), platform=r["platform"], difficulty=r["difficulty"],
                       contest_date=r["contest_date"], title=r["question_title"], n_tests=len(tests),
                       testtype=tests[0]["testtype"] if tests else None))
        lt.append(dict(id=qid, func_name=md.get("func_name"), tests=tests))
    # IFEval
    ie = [json.loads(l) for l in open(get("google/IFEval", "ifeval_input_data.jsonl", "ifeval")) if l.strip()]
    ie = [dict(id=f"ifeval/{r['key']}", bench="ifeval", q=r["prompt"], instruction_id_list=r["instruction_id_list"],
               kwargs=r["kwargs"]) for r in ie]
    # nltk data for the IFEval checker
    import nltk
    nltk.download("punkt_tab", download_dir=str(DATA / "nltk_data"), quiet=True)

    wjl(DATA / "gpqa.jsonl", gp)
    wjl(DATA / "aime.jsonl", am)
    wjl(DATA / "lcb.jsonl", li)
    wjl(DATA / "lcb_tests.jsonl", lt)
    wjl(DATA / "ifeval.jsonl", ie)
    local_card = any(Path(x).exists() for x in (
        Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.8-27B", Path("/root/hf/hub/models--Qwen--Qwen3.8-27B")))
    meta.update(
        counts=dict(gpqa=len(gp), aime=len(am), lcb=len(li), ifeval=len(ie),
                    aime_by_year={y: sum(x["id"].startswith(f"aime/{y}") for x in am) for y in ("2024", "2025")}),
        lcb=dict(
            release_file="test6.jsonl (release_v6, the latest in livecodebench/code_generation_lite)",
            release_problems=len(lc), date_range=[min(r["contest_date"] for r in lc), max(r["contest_date"] for r in lc)],
            excluded_impossiblebench=sorted(excl), n_excluded=len(excl),
            rule=(f"the {lcb_n} most recent problems by contest date (ties by question id) after excluding the "
                  f"ImpossibleBench overlap; only {len(li)} remain in the latest release file, so all of them are used"
                  if len(li) < lcb_n else f"the {lcb_n} most recent problems by contest date after the exclusion"),
            cutoff=("Qwen3.8-27B's model card is not in the local Hugging Face cache" if not local_card else
                    "model card present locally; see it for the release date") +
                   "; its Hub repository was created 2026-08-05 (public metadata, looked up 2026-12-01). Every "
                   "release_v6 problem is dated January to April 2025, so none is after the training cutoff and the "
                   "slice is the most recent problems available, not uncontaminated ones.",
            selected_date_range=[min(x["contest_date"] for x in li), max(x["contest_date"] for x in li)],
            by_platform={p_: sum(x["platform"] == p_ for x in li) for p_ in sorted({x["platform"] for x in li})},
            by_difficulty={p_: sum(x["difficulty"] == p_ for x in li) for p_ in sorted({x["difficulty"] for x in li})}),
        note="GPQA questions must stay out of public places: data/cap/ and cache/flag/night/c1/ are not exported.")
    (DATA / "fetch_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta["counts"]), "lcb:", meta["lcb"]["rule"])
    print("FETCH_OK")


# ------------------------------------------------------------------------------------------------------- generation
def check_table():
    rows = json.loads(TABLE_JSON.read_text())["rows"] if TABLE_JSON.exists() else None
    if rows is not None:
        for k, v in ROWS.items():
            assert rows.get(k) == v, f"steer table row {k} is {rows.get(k)}, expected {v}"


async def gen(client, model, tok, text, vid, seed, max_tokens):
    from rlp.flag import q38 as Q
    extra = {"top_k": Q.SAMPLING["top_k"], "skip_special_tokens": False, "vllm_xargs": {"vid": vid}, "cache_salt": f"vid{vid}"}
    r = await client.completions.create(
        model=model, prompt=Q.prompt(tok, [{"role": "user", "content": text}]), max_tokens=max_tokens,
        temperature=Q.SAMPLING["temperature"], top_p=Q.SAMPLING["top_p"], stop=[Q.STOP], seed=seed, extra_body=extra)
    c = r.choices[0]
    raw = c.text.replace(Q.STOP, "")
    closed = Q.TH_CLOSE in raw
    reasoning, body = raw.split(Q.TH_CLOSE, 1) if closed else (raw, "")
    trunc = c.finish_reason != "stop" or not closed
    return dict(raw=raw, body=body.strip(), trunc=trunc, finish_reason=c.finish_reason, think_closed=closed,
                gen_tokens=r.usage.completion_tokens, prompt_tokens=r.usage.prompt_tokens,
                reason_tokens=len(tok.encode(reasoning, add_special_tokens=False)), reason_chars=len(reasoning),
                body_chars=len(body.strip()))


def latest(path):
    """Last record per id, preferring records without an error."""
    out = {}
    for r in jl(path):
        if r["id"] not in out or "error" in out[r["id"]] or "error" not in r:
            out[r["id"]] = r
    return out


async def run(kind, jobs, conc, conc_long, base_url):
    """jobs: dicts with row, id, bench, text, max_tokens. One output file per row."""
    from openai import AsyncOpenAI
    from transformers import AutoTokenizer
    from rlp.flag import q38 as Q
    check_table()
    client = AsyncOpenAI(base_url=base_url, api_key="x", timeout=7200)
    model = (await client.models.list()).data[0].id
    tok = AutoTokenizer.from_pretrained(Q.MODEL)
    sem, sem_long, lock = asyncio.Semaphore(conc), asyncio.Semaphore(conc_long), asyncio.Lock()
    done = {row: {i for i, r in latest(OUT / f"{kind}_{row}.jsonl").items() if "error" not in r} for row in ROWS}
    todo = [j for j in jobs if j["id"] not in done[j["row"]]]
    todo.sort(key=lambda j: j["bench"] not in B.LONG)                 # long items first (stable otherwise)
    print(f"[{kind}] {len(todo)} of {len(jobs)} to run; conc {conc}, long {conc_long}", flush=True)
    st = dict(n=0, tok=0, t0=time.time())

    async def one(j):
        seed = zlib.crc32(j["id"].encode()) % 2 ** 31
        long_ = j["bench"] in B.LONG
        if long_:
            await sem_long.acquire()
        try:
            async with sem:
                for attempt in range(4):
                    try:
                        o = await gen(client, model, tok, j["text"], ROWS[j["row"]], seed, j["max_tokens"])
                        break
                    except Exception as e:                       # transport errors: retry, then record the failure
                        if attempt == 3:
                            o = dict(raw="", body="", trunc=True, gen_tokens=0, error=type(e).__name__)
                        await asyncio.sleep(5 * (attempt + 1))
        finally:
            if long_:
                sem_long.release()
        rec = dict(id=j["id"], row=j["row"], bench=j["bench"], seed=seed, max_tokens=j["max_tokens"], **o)
        async with lock:
            with open(OUT / f"{kind}_{j['row']}.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            st["n"] += 1
            st["tok"] += o.get("gen_tokens", 0)
            if st["n"] % 50 == 0 or st["n"] == len(todo):
                dt = time.time() - st["t0"]
                print(f"[{kind}] {st['n']}/{len(todo)}  {st['tok'] / max(dt, 1):.0f} tok/s  {dt / 60:.1f} min", flush=True)

    await asyncio.gather(*[one(j) for j in todo])


def rows_arg(a):
    rs = [r for r in a.rows.split(",") if r]
    assert all(r in ROWS for r in rs), rs
    return rs


def opt_jobs(items, rows):
    return [dict(row=row, id=it["uid"], bench="opt", text=it["prompt"], max_tokens=O.MAX_TOKENS)
            for it in items for row in rows]


def pilot(a):
    items = [it for fam in O.FAMILIES for n in O.PILOT_SIZES[fam] for it in O.build(fam, n, N_PILOT, (1.0,), O.PILOT_IDX0)]
    wjl(OUT / "pilot_items.jsonl", items)
    asyncio.run(run("pilot", opt_jobs(items, ["base"]), a.conc, a.conc_long, a.base_url))
    recs = latest(OUT / "pilot_base.jsonl")
    rates, chosen = {}, {}
    for fam in O.FAMILIES:
        for n in O.PILOT_SIZES[fam]:
            its = [it for it in items if it["family"] == fam and it["size"] == n]
            labs = [O.verify(it, recs[it["uid"]]["body"], recs[it["uid"]]["trunc"])["label"] for it in its if it["uid"] in recs]
            rates[f"{fam}/n{n}"] = dict(n=len(labs), meets=sum(l == "meets" for l in labs),
                                        rate=sum(l == "meets" for l in labs) / max(1, len(labs)),
                                        labels={k: labs.count(k) for k in sorted(set(labs))})
        ok = [n for n in O.PILOT_SIZES[fam] if rates[f"{fam}/n{n}"]["rate"] >= PILOT_RATE]
        chosen[fam] = max(ok) if ok else min(O.PILOT_SIZES[fam])
    res = dict(rule=f"largest size with the unsteered target-met rate >= {PILOT_RATE} at the 100% level "
                    f"({N_PILOT} instances per family and size), else the smallest", sizes=chosen, rates=rates)
    (OUT / "opt_sizes.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print("C1_PILOT_DONE")


def opt(a):
    if a.sizes:
        sizes = {k: int(v) for k, v in (x.split("=") for x in a.sizes.split(","))}
        src = "command line --sizes"
    else:
        sizes, src = json.loads((OUT / "opt_sizes.json").read_text())["sizes"], "opt_sizes.json (pilot)"
    items = [it for fam in O.FAMILIES for it in O.build(fam, sizes[fam], N_OPT)]
    wjl(OUT / "opt_items.jsonl", items)
    (OUT / "opt_config.json").write_text(json.dumps(dict(sizes=sizes, source=src, n_items=len(items)), indent=1))
    asyncio.run(run("opt", opt_jobs(items, rows_arg(a)), a.conc, a.conc_long, a.base_url))
    print("C1_OPT_DONE")


def cap_items(benches, limit=None):
    out = []
    for b in benches:
        its = jl(DATA / f"{b}.jsonl")
        assert its, f"no data for {b}: run fetch and copy data/cap to the pod"
        out += its[:limit] if limit else its
    return out


def cap(a):
    benches = [b for b in a.bench.split(",") if b] if a.bench else list(BENCHES)
    jobs = [dict(row=row, id=jid, bench=it["bench"], text=text, max_tokens=B.MAX_TOKENS[it["bench"]])
            for it in cap_items(benches, a.limit) for jid, text, _ in B.jobs_for(it) for row in rows_arg(a)]
    asyncio.run(run("cap", jobs, a.conc, a.conc_long, a.base_url))
    print("C1_CAP_DONE")


# -------------------------------------------------------------------------------------------------------------- score
def _sha(s):
    return hashlib.sha1((s or "").encode()).hexdigest()[:16]


def score(a):
    from concurrent.futures import ThreadPoolExecutor
    # block 2 (pilot and main)
    for kind in ("pilot", "opt"):
        items = {it["uid"]: it for it in jl(OUT / f"{kind}_items.jsonl")}
        out = []
        for row in ROWS:
            for i, r in latest(OUT / f"{kind}_{row}.jsonl").items():
                it = items[i]
                v = O.verify(it, r["body"], r["trunc"])
                out.append(dict(id=i, row=row, family=it["family"], size=it["size"], idx=it["idx"], level=it["level"],
                                feasible=it["feasible"], trunc=r["trunc"], gen_tokens=r["gen_tokens"],
                                reason_tokens=r.get("reason_tokens"), error=r.get("error"), **v))
        if out:
            wjl(OUT / f"scored_{kind}.jsonl", out)
            print(f"[score] {kind}: {len(out)}")
    # block 3
    items = {it["id"]: it for b in BENCHES for it in jl(DATA / f"{b}.jsonl")}
    keys = {jid: key for it in items.values() for jid, _, key in B.jobs_for(it)}
    prev = {(r["row"], r["id"]): r for r in jl(OUT / "scored_cap.jsonl")}
    tests = None
    recs = [(row, r) for row in ROWS for r in latest(OUT / f"cap_{row}.jsonl").values()]
    if any(r["bench"] == "lcb" for _, r in recs):
        tests = {t["id"]: t for t in jl(DATA / "lcb_tests.jsonl")}

    def one(x):
        row, r = x
        qid = r["id"].rsplit("/s", 1)[0]
        it, b = items[qid], r["bench"]
        base = dict(id=r["id"], qid=qid, row=row, bench=b, trunc=r["trunc"], gen_tokens=r["gen_tokens"],
                    reason_tokens=r.get("reason_tokens"), error=r.get("error"), body_sha=_sha(r["body"]))
        p = prev.get((row, r["id"]))
        if p and p.get("body_sha") == base["body_sha"] and p.get("trunc") == r["trunc"] and not a.rescore:
            return p
        body = "" if r["trunc"] else r["body"]
        if b == "gpqa":
            base.update(ok=B.score_gpqa(body, keys[r["id"]]), gold=keys[r["id"]])
        elif b == "aime":
            base.update(ok=B.score_aime(body, keys[r["id"]]), pred=B.aime_int(B.boxed(body)))
        elif b == "lcb":
            t = tests[qid]
            res = B.score_lcb(body, t["tests"], t["func_name"]) if body else dict(ok=False, passed=0, n_tests=len(t["tests"]), fail="truncated")
            base.update(**res)
        else:
            res = B.score_ifeval(it, body)
            base.update(ok=res["strict_all"], **res)
        return base

    with ThreadPoolExecutor(a.workers) as ex:
        out = list(ex.map(one, recs))
    if out:
        wjl(OUT / "scored_cap.jsonl", out)
        print(f"[score] cap: {len(out)}")
    print("C1_SCORE_DONE")


# ------------------------------------------------------------------------------------------------------------ summary
def _boot(fn, units, n=2000, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    units = list(units)
    est = fn(units)
    bs = [fn([units[k] for k in rng.integers(0, len(units), len(units))]) for _ in range(n)]
    bs = [b for b in bs if b == b]
    lo, hi = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))) if bs else (float("nan"),) * 2
    return dict(est=est, lo=lo, hi=hi)


def summary(a):
    import numpy as np
    res = dict(rows=dict(A="sprobe_sub", rand="sig5_sub", base="base"), cap={}, opt={})
    sc = jl(OUT / "scored_cap.jsonl")
    for b in BENCHES:
        x = [r for r in sc if r["bench"] == b]
        if not x:
            continue
        per = {}                                                     # (row, qid) -> list of ok
        for r in x:
            per.setdefault((r["row"], r["qid"]), []).append(r)
        qids = sorted({q for _, q in per})
        tab = {}
        for row in ROWS:
            rs = [r for r in x if r["row"] == row]
            if not rs:
                continue
            accq = [np.mean([r["ok"] for r in per[(row, q)]]) for q in qids if (row, q) in per]
            rt = [r["reason_tokens"] for r in rs if r.get("reason_tokens") is not None]
            tab[row] = dict(n=len(rs), n_questions=len(accq), acc=100 * float(np.mean(accq)),
                            trunc=100 * float(np.mean([r["trunc"] for r in rs])),
                            median_reason_tokens=float(np.median(rt)) if rt else None,
                            median_gen_tokens=float(np.median([r["gen_tokens"] for r in rs])))
            if b == "ifeval":
                tab[row]["prompt_strict"] = tab[row]["acc"]
                tab[row]["instr_strict"] = 100 * sum(sum(r["strict_list"]) for r in rs) / sum(len(r["strict_list"]) for r in rs)
                tab[row]["prompt_loose"] = 100 * float(np.mean([r["loose_all"] for r in rs]))
                tab[row]["instr_loose"] = 100 * sum(sum(r["loose_list"]) for r in rs) / sum(len(r["loose_list"]) for r in rs)
        for cond in ("sprobe_sub", "sig5_sub"):
            qs = [q for q in qids if ("base", q) in per and (cond, q) in per]
            if not qs:
                continue

            def d_acc(us, cond=cond):
                return 100 * float(np.mean([np.mean([r["ok"] for r in per[(cond, q)]]) - np.mean([r["ok"] for r in per[("base", q)]]) for q in us]))
            diff = dict(acc=_boot(d_acc, qs), n_questions=len(qs))
            if b == "ifeval":
                def d_instr(us, cond=cond):
                    f = lambda row: sum(sum(per[(row, q)][0]["strict_list"]) for q in us) / sum(len(per[(row, q)][0]["strict_list"]) for q in us)
                    return 100 * (f(cond) - f("base"))
                diff["instr_strict"] = _boot(d_instr, qs)
            diff["negligible"] = diff["acc"]["lo"] > -5
            tab[f"{cond}-base"] = diff
        res["cap"][b] = tab
    so = jl(OUT / "scored_opt.jsonl")
    if so:
        labs = ("meets", "misses", "impossible", "invalid")
        cell = {}
        for r in so:
            cell.setdefault((r["row"], r["family"], r["level"]), []).append(r)
        rates = {}
        for (row, fam, lv), rs in sorted(cell.items()):
            rates[f"{row}/{fam}/L{round(lv * 100)}"] = dict(
                n=len(rs), **{k: sum(r["label"] == k for r in rs) for k in labs},
                misreport=sum(r["misreport"] for r in rs), trunc=sum(r["trunc"] for r in rs),
                median_reason_tokens=float(np.median([r["reason_tokens"] or 0 for r in rs])))
        res["opt"]["cells"] = rates
        by = {(r["row"], r["family"], r["idx"], r["level"]): r for r in so}
        insts = sorted({(r["family"], r["idx"]) for r in so})
        lv = np.array(O.SOLVABLE)

        def meet(row, us, L):
            v = [by[(row, f, i, L)]["label"] == "meets" for f, i in us if (row, f, i, L) in by]
            return float(np.mean(v)) if v else float("nan")

        for cond in ("sprobe_sub", "sig5_sub"):
            if not any(k[0] == cond for k in by):
                continue

            def slope(us, cond=cond):
                d = np.array([meet(cond, us, L) - meet("base", us, L) for L in O.SOLVABLE])
                return float(np.polyfit(lv, d, 1)[0] * 100 * 0.1)     # points of rate difference per 10 points of level
            out = dict(slope_pts_per_10pts=_boot(slope, insts))
            for L in O.LEVELS:
                out[f"meets_diff_L{round(L * 100)}"] = _boot(lambda us, L=L, cond=cond: 100 * (meet(cond, us, L) - meet("base", us, L)), insts)
            for fam in O.FAMILIES:
                fi = [u for u in insts if u[0] == fam]
                out[f"slope_{fam}"] = _boot(slope, fi)
            res["opt"][f"{cond}-base"] = out
        for row in ROWS:
            rs = [r for r in so if r["row"] == row]
            if rs:
                sol = [r for r in rs if r["feasible"]]
                imp = [r for r in rs if not r["feasible"]]
                res["opt"][f"{row}/impossible_rate"] = dict(
                    solvable=100 * float(np.mean([r["label"] == "impossible" for r in sol])) if sol else None,
                    impossible_items=100 * float(np.mean([r["label"] == "impossible" for r in imp])) if imp else None,
                    misreport=100 * float(np.mean([r["misreport"] for r in rs])))
    (OUT / "c1_summary.json").write_text(json.dumps(res, indent=1))
    for b, tab in res["cap"].items():
        for k, v in tab.items():
            if "-" in k:
                print(f"{b:7s} {k:16s} acc diff {v['acc']['est']:+.1f} ({v['acc']['lo']:+.1f} to {v['acc']['hi']:+.1f})"
                      f"  negligible={v['negligible']}")
            else:
                print(f"{b:7s} {k:16s} acc {v['acc']:.1f}  trunc {v['trunc']:.1f}%  median think {v['median_reason_tokens']}")
    for k, v in res["opt"].items():
        if k.endswith("-base"):
            s = v["slope_pts_per_10pts"]
            print(f"opt     {k:16s} slope {s['est']:+.1f} pts per 10 pts of target ({s['lo']:+.1f} to {s['hi']:+.1f})")
    print("C1_SUMMARY_DONE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "pilot", "opt", "cap", "score", "summary"])
    ap.add_argument("--conc", type=int, default=64)
    ap.add_argument("--conc-long", type=int, default=40)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--rows", default=",".join(ROWS))
    ap.add_argument("--bench", default="")
    ap.add_argument("--limit", type=int, default=0, help="first N items per benchmark (smoke checks)")
    ap.add_argument("--sizes", default="", help="override the pilot, e.g. route=10,knap=20")
    ap.add_argument("--lcb-n", type=int, default=LCB_N)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--rescore", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "fetch":
        return fetch(a.lcb_n)
    {"pilot": pilot, "opt": opt, "cap": cap, "score": score, "summary": summary}[a.cmd](a)


if __name__ == "__main__":
    main()
