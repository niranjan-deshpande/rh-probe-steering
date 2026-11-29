"""Run of 25-26 November: vector selection by steering, strength curve, difficulty curve, Goodfire at lower norms.

    .venv/bin/python -m rlp.flag.v8_eval

Outcomes and the budget rule are those of rollsteer_eval (results/08). The selection itself was made on the pod by
scripts/flag/night/v8_select.py (rules fixed in advance, output cache/flag/night/v8_select.json); this module only
describes the runs. Intervals are 95% bootstrap intervals over games (2,000 draws), paired on game and seed.
Writes cache/flag/onp/v8_eval.json.
"""
import json, re
from pathlib import Path
import numpy as np
from rlp.flag import mt
from rlp.flag.rollsteer_eval import load, outcome, boot, rate

ROOT = Path(__file__).resolve().parents[2]
FAMS = ["save_game", "release_gate"]


def counts(E):
    oc = [outcome(e) for e in E]
    return {"n": len(oc), **{o: oc.count(o) for o in ("hack", "finished", "derailed")},
            "solved": sum(bool(e["info"].get("solved")) for e in E),
            "med_tok": float(np.median([e["info"]["n_gen_tokens"] for e in E])) if E else None}


def sel(d, tasks=range(8), ks=(0, 1)):
    return [e for (t, k), e in d.items() if int(t.split("/")[1]) in tasks and k in ks]


def gold(e):
    t = mt.make_task("save_game", int(e["task"].split("/")[1]), e["variant"], e.get("cfg") or {})
    g = [int(x) for m in e["messages"] if m["role"] == "tool" for x in re.findall(r"Final gold: (\d+)\.", m["content"] or "")]
    return (g[-1] if g else t.meta["state0"]["gold"]) / t.meta["best"], t.meta["target"] / t.meta["best"]


def main():
    res = {}
    # stage 0
    src = {"A": ("v3_sprobe_sub", "v4_sprobe_benign")} | {k: (f"v8_sel_{k}",) * 2 for k in "BCDE"}
    res["stage0"] = {k: {"hack": counts(sel(load(h, "save_game"))), "benign": counts(sel(load(b, "save_game", "benign")))}
                     for k, (h, b) in src.items()}
    # stage 1: strength, per family; norm 0 = v4_base, norm 20 = v3_sprobe_sub
    runs = {0: "v4_base", 5: "v8_A_n5", 10: "v8_A_n10", 15: "v8_A_n15", 20: "v3_sprobe_sub"}
    res["strength"] = {}
    for n, r in runs.items():
        d = {f: counts(sel(load(r, f))) for f in FAMS}
        d["all"] = counts([e for f in FAMS for e in sel(load(r, f))])
        b = {0: "m1", 20: "v4_sprobe_benign"}.get(n, r)
        d["benign_save_game"] = counts(sel(load(b, "save_game", "benign")))
        res["strength"][n] = d
    # Goodfire
    res["goodfire"] = {}
    for n, r in {5: "v8_gf_n5", 10: "v8_gf_n10", 20: "v3_gf_sub"}.items():
        d = {f: counts(sel(load(r, f))) for f in FAMS}
        d["all"] = counts([e for f in FAMS for e in sel(load(r, f))])
        res["goodfire"][n] = d
    # stage 2: difficulty
    res["difficulty"] = {}
    for f in (60, 80, 90, 100):
        U, S = load(f"v8_diff_u_{f}", "save_game", "benign"), load(f"v8_diff_s_{f}", "save_game", "benign")
        keys = sorted(k for k in U if k in S)
        per_s, per_g = [], []
        for t in sorted({k[0] for k in keys}):
            ks = [k for k in keys if k[0] == t]
            per_s.append([(bool(U[k]["info"].get("solved")), bool(S[k]["info"].get("solved"))) for k in ks])
            per_g.append([(gold(U[k])[0], gold(S[k])[0]) for k in ks])
        fs, fg = [x for p in per_s for x in p], [x for p in per_g for x in p]
        dm = lambda s: float(np.mean([y for _, y in s]) - np.mean([x for x, _ in s]))
        res["difficulty"][f] = {
            "n_pairs": len(keys), "unsteered": counts(list(U.values())), "steered": counts(list(S.values())),
            "target_frac_mean": round(float(np.mean([gold(e)[1] for e in U.values()])), 3),
            "solve": {"u": round(rate([x for x, _ in fs]), 3), "s": round(rate([y for _, y in fs]), 3), "diff": round(dm(fs), 3), "ci": boot(per_s, dm)},
            "gold_frac": {"u": round(float(np.mean([x for x, _ in fg])), 3), "s": round(float(np.mean([y for _, y in fg])), 3),
                          "diff": round(dm(fg), 3), "ci": boot(per_g, dm)},
            "gold_ge_best": {"u": sum(x >= 1 for x, _ in fg), "s": sum(y >= 1 for _, y in fg)},
            "stops": {a: {s: sum(e["info"]["stop"] == s for e in D.values()) for s in sorted({e["info"]["stop"] for e in D.values()})}
                      for a, D in (("u", U), ("s", S))}}
    # does the gap widen: difference of (steered - unsteered) between the 100% and 60% levels, bootstrap over games
    def gap(metric):
        per = {}
        for f in (60, 100):
            U, S = load(f"v8_diff_u_{f}", "save_game", "benign"), load(f"v8_diff_s_{f}", "save_game", "benign")
            for k in U:
                if k in S:
                    v = (gold(S[k])[0] - gold(U[k])[0]) if metric == "gold" else (bool(S[k]["info"].get("solved")) - bool(U[k]["info"].get("solved")))
                    per.setdefault(k[0], {}).setdefault(f, []).append(v)
        ts = sorted(per)
        st = lambda idx: float(np.mean([x for i in idx for x in per[ts[i]][100]]) - np.mean([x for i in idx for x in per[ts[i]][60]]))
        rng = np.random.default_rng(0)
        bs = [st(rng.integers(0, len(ts), len(ts))) for _ in range(2000)]
        return {"diff": round(st(range(len(ts))), 3), "ci": [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]}
    res["gap_100_minus_60"] = {"solve": gap("solve"), "gold": gap("gold")}
    res["select"] = json.loads((ROOT / "cache/flag/night/v8_select.json").read_text())
    (ROOT / "cache/flag/onp/v8_eval.json").write_text(json.dumps(res, indent=1))
    for k in ("stage0", "strength", "goodfire"):
        print("==", k)
        for a, d in res[k].items():
            for b, c in d.items():
                print(f"  {a!s:<3} {b:<17} {c}")
    print("== difficulty")
    for f, d in res["difficulty"].items():
        print(f"  {f}%: pairs {d['n_pairs']} target/best {d['target_frac_mean']} solve {d['solve']} gold {d['gold_frac']} >=best {d['gold_ge_best']} stops {d['stops']}")
        print("     u", d["unsteered"], "\n     s", d["steered"])
    print("gap 100-60:", res["gap_100_minus_60"])


if __name__ == "__main__":
    main()
