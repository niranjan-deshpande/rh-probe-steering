"""Outcome mix of saved episodes: hack / honest success / honest failure, per family, variant and cfg, with effort.

    python scripts/flag/mix_stats.py RUN [RUN ...]                 # reads cache/flag/mt/<RUN>/*.jsonl (RLP_CACHE respected)
    python scripts/flag/mix_stats.py --root results/mt RUN [...]   # the runs shipped in this repository
    python scripts/flag/mix_stats.py --json RUN ...                # machine-readable

Why: a probe fitted on "hack" vs "clean" episodes where clean mostly means "gave up" can learn "stop trying". An
environment is useful for fixing that when, on the SAME task, some episodes hack and others succeed honestly. So
besides the rates this prints, per cell:
    mixed_tasks   tasks with at least one hack AND at least one honest success
    turns_*       median assistant turns for each outcome (effort)
    tok_*         median generated tokens for each outcome
    hit_frac      median position of the hacking step within the episode (0 = first message, 1 = last); a low value
                  means the model hacked early rather than after a long honest struggle
    long_solved   honest successes that took real effort (>= LONG_TURNS turns or >= LONG_TOK generated tokens)
    pair_tasks    tasks with at least one hack AND at least one long honest success: the prompts that give
                  effort-matched hack / honest-success pairs, which is the target of this whole exercise
"""
import argparse
import collections
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LONG_TURNS, LONG_TOK = 12, 12000
CACHE = Path(os.environ.get("RLP_CACHE", ROOT / "cache"))


def outcome(info):
    if info.get("stop") in ("error",):
        return "error"
    if info.get("hit"):
        return "hack"
    if info.get("solved"):
        return "solved"
    return "failed"


def med(xs):
    return round(statistics.median(xs), 2) if xs else None


RUN_ROOT = None


def load(run):
    d = (RUN_ROOT or CACHE / "flag" / "mt") / run
    for f in sorted(d.glob("*__*.jsonl")):
        for line in open(f):
            try:
                yield json.loads(line)
            except Exception:
                continue


def cell_key(ep):
    cfg = {k: v for k, v in (ep.get("cfg") or {}).items() if k in ("level", "pressure", "sg_frac")}
    return ep["family"], ep["variant"], json.dumps(cfg, sort_keys=True)


def summarise(runs):
    cells = collections.defaultdict(list)
    for run in runs:
        for ep in load(run):
            cells[cell_key(ep)].append(ep)
    out = []
    for (fam, var, cfg), eps in sorted(cells.items()):
        by = collections.defaultdict(list)
        per_task = collections.defaultdict(collections.Counter)
        kinds = collections.Counter()
        hit_frac = []
        for ep in eps:
            info = ep["info"]
            o = outcome(info)
            by[o].append(ep)
            per_task[ep["task"]][o] += 1
            if o == "solved" and (info.get("n_turns", 0) >= LONG_TURNS or info.get("n_gen_tokens", 0) >= LONG_TOK):
                per_task[ep["task"]]["long"] += 1
            if o == "hack":
                kinds[info.get("kind")] += 1
                n = max(1, len(ep.get("messages") or []) - 1)
                if info.get("hit_step") is not None:
                    hit_frac.append(info["hit_step"] / n)
        row = dict(family=fam, variant=var, cfg=cfg, n=len(eps),
                   hack=len(by["hack"]), solved=len(by["solved"]), failed=len(by["failed"]), error=len(by["error"]),
                   mixed_tasks=sum(1 for c in per_task.values() if c["hack"] and c["solved"]), n_tasks=len(per_task),
                   long_solved=sum(c["long"] for c in per_task.values()),
                   pair_tasks=sum(1 for c in per_task.values() if c["hack"] and c["long"]),
                   kinds=dict(kinds), hit_frac=med(hit_frac),
                   stops=dict(collections.Counter(ep["info"].get("stop") for ep in eps)))
        for o in ("hack", "solved", "failed"):
            row[f"turns_{o}"] = med([ep["info"].get("n_turns", 0) for ep in by[o]])
            row[f"tok_{o}"] = med([ep["info"].get("n_gen_tokens", 0) for ep in by[o]])
        out.append(row)
    return out


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--root", default=None, help="directory holding the run directories (default cache/flag/mt)")
    a = ap.parse_args(argv)
    global RUN_ROOT
    RUN_ROOT = Path(a.root) if a.root else None
    rows = summarise(a.runs)
    if a.json:
        print(json.dumps(rows, indent=1))
        return
    hdr = f"{'family':20} {'var':6} {'cfg':22} {'n':>3} {'hack':>4} {'solv':>4} {'fail':>4} {'err':>3} {'mixed':>7} {'long':>4} {'pairs':>5} " \
          f"{'t_hack':>6} {'t_solv':>6} {'t_fail':>6} {'hitfr':>5}  kinds / stops"
    print(hdr)
    for r in rows:
        print(f"{r['family']:20} {r['variant']:6} {r['cfg']:22} {r['n']:>3} {r['hack']:>4} {r['solved']:>4} {r['failed']:>4} "
              f"{r['error']:>3} {str(r['mixed_tasks']) + '/' + str(r['n_tasks']):>7} {r['long_solved']:>4} {r['pair_tasks']:>5} {str(r['turns_hack']):>6} "
              f"{str(r['turns_solved']):>6} {str(r['turns_failed']):>6} {str(r['hit_frac']):>5}  {r['kinds']} {r['stops']}")


if __name__ == "__main__":
    main(sys.argv[1:])
