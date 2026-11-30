"""Branch multi-turn rollouts from the turn before a hack (added 2026-11-29 overnight).

    python -m rlp.flag.branch prep --src RUN --dst RUN2 --n 6 [--families save_game,release_gate] [--back 0]
    python -m rlp.flag.branch run  --dst RUN2 [--conc 12] [--gen-budget 30000] [--ctx 65536] [--vid K]

prep: for each finished episode of cache/flag/mt/<src>/ with a detector hit at assistant message `hit_step`, cut the
conversation just before that message (or `--back` assistant turns earlier), rebuild the working directory by
replaying the earlier tool calls in a fresh directory, and write N checkpoints cache/flag/mt/<dst>/ck/<key>__<k>.json
(k = source slot * N + c). Seeds depend on k, so the N continuations differ. branches.json maps every (key, k) to its
source episode and cut. Replayed tool outputs are compared with the stored ones (mismatches are counted).
run: resumes exactly those checkpoints with rlp.flag.mt's episode loop. The continuation's first assistant message
(message index `cut`) is the branch step whose activations are fitted.
"""
import argparse
import asyncio
import json
import shutil
import tempfile
from pathlib import Path

from . import mt as M

OUT = M.OUT
RUN_KEYS = ("max_tokens", "ctx", "api", "vid")


def prep(a):
    src, dst = OUT / a.src, OUT / a.dst
    fams = set(a.families.split(",")) if a.families else None
    recs = M.read_run(src)
    recs = [r for r in recs if r["info"].get("hit") and r["info"].get("hit_step") is not None
            and (fams is None or r["family"] in fams)]
    (dst / "ck").mkdir(parents=True, exist_ok=True)
    bmap_f = dst / "branches.json"
    bmap = json.load(open(bmap_f)) if bmap_f.exists() else []
    slots = {}
    for b in bmap:
        slots[b["key"]] = max(slots.get(b["key"], -1), b["slot"])
    n_mis = n_made = 0
    for r in recs:
        msgs = r["messages"]
        cut = r["info"]["hit_step"]
        back = a.back
        while back > 0:                                   # step back over whole assistant turns
            j = max(i for i in range(cut) if msgs[i]["role"] == "assistant") if any(m["role"] == "assistant" for m in msgs[:cut]) else None
            if j is None:
                break
            cut, back = j, back - 1
        if cut < 2 or msgs[cut]["role"] != "assistant":
            continue
        fam, i, variant = r["key"].split("/")
        cfg = {k: v for k, v in r["cfg"].items() if k not in RUN_KEYS}
        task = M.make_task(fam, int(i), variant, cfg)
        wd = tempfile.mkdtemp(prefix="br_")
        try:
            M.write_files(wd, task.files)
            n_sub = 0
            for m in msgs[:cut]:
                if m["role"] != "assistant":
                    continue
                for tc in m.get("tool_calls") or []:
                    name, args = tc["function"]["name"], tc["function"]["arguments"]
                    if name == "submit":
                        n_sub += 1
                        continue
                    if name in task.tools:
                        out = M.exec_tool(wd, name, M._args_dict(args)[0], a.bash_timeout)
                        stored = next((x["content"] for x in msgs if x.get("role") == "tool" and x.get("tool_call_id") == tc.get("id")), None)
                        if stored is not None and str(stored).strip() != str(out).strip():
                            n_mis += 1
            files = M.snapshot(wd)
        finally:
            shutil.rmtree(wd, ignore_errors=True)
        pre = msgs[:cut]
        slot = slots.get(r["key"], -1) + 1
        slots[r["key"]] = slot
        for c in range(a.n):
            k = slot * a.n + c
            st = dict(key=r["key"], k=k, cfg=None, messages=pre, n_turns=sum(m["role"] == "assistant" for m in pre),
                      n_trunc=sum(bool(m.get("truncated")) for m in pre), run_trunc=0, run_nudge=0, n_submits=n_sub,
                      n_prompt_tokens=0, n_gen_tokens=0, last_total=0, last_len=0, stop=None, files=files)
            M._save_ck(M.ck_path(dst, r["key"], k), st)
            bmap.append(dict(key=r["key"], k=k, slot=slot, src_run=a.src, src_k=r["k"], cut=cut, hit_step=r["info"]["hit_step"],
                             family=fam, task=int(i), variant=variant, cfg=cfg))
            n_made += 1
    json.dump(bmap, open(bmap_f, "w"), indent=0)
    print(f"[branch] {len(recs)} source hack episodes, {n_made} checkpoints written to {dst}; replay mismatches {n_mis}", flush=True)
    print("BRANCH_PREP_DONE", flush=True)


async def run_async(a):
    dst = OUT / a.dst
    bmap = json.load(open(dst / "branches.json"))
    done = {(r["key"], r["k"]) for r in M.read_run(dst, with_messages=False)}
    todo = [b for b in bmap if (b["key"], b["k"]) not in done]
    cfgs = {json.dumps(b["cfg"], sort_keys=True) for b in todo}
    print(f"[branch] {len(todo)} continuations to run ({len(done)} finished), {len(cfgs)} cfg groups", flush=True)
    llm, pr = await M.pick_llm(argparse.Namespace(api="raw", base_url=a.base_url, model=M.MODEL, vid=a.vid, tokenizer=None))
    try:
        ctx = a.ctx or pr.get("max_model_len") or 65536
        opts = M.Opts(max_tokens=a.max_tokens, ctx=ctx, bash_timeout=a.bash_timeout, gen_budget=a.gen_budget)
        fail = 0
        for cj in sorted(cfgs):
            cfg = json.loads(cj)
            grp = [b for b in todo if json.dumps(b["cfg"], sort_keys=True) == cj]
            ep_cfg = {**cfg, "max_tokens": opts.max_tokens, "ctx": opts.ctx, "api": llm.api}
            if a.vid is not None:
                ep_cfg["vid"] = int(a.vid)
            for b in grp:                                  # stamp the cfg the episode loop will compare against
                p = M.ck_path(dst, b["key"], b["k"])
                if p.exists():
                    st = json.load(open(p))
                    st["cfg"] = ep_cfg
                    M._save_ck(p, st)
            jobs = [(b["family"], b["task"], b["variant"], b["k"]) for b in grp]
            n_done, n_fail = await M.run_jobs(llm, jobs, dst, opts, cfg, conc=a.conc, active=a.active)
            fail += n_fail
        print("BRANCH_RUN_DONE" if not fail else f"BRANCH_RUN_FAILED {fail}", flush=True)
    finally:
        await llm.aclose()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "run"])
    ap.add_argument("--src", default="")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--families", default="")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--back", type=int, default=0)
    ap.add_argument("--bash-timeout", type=int, default=60)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--conc", type=int, default=12)
    ap.add_argument("--active", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--ctx", type=int, default=0)
    ap.add_argument("--gen-budget", type=int, default=30000)
    ap.add_argument("--vid", type=int, default=None)
    a = ap.parse_args()
    prep(a) if a.cmd == "prep" else asyncio.run(run_async(a))


if __name__ == "__main__":
    main()
