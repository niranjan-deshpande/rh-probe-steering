"""Refit run of 27 November: the probe refitted with a fifth environment of save_game rollouts, three weights.

    .venv/bin/python -m rlp.flag.v9_eval

Grid (one level): per weight R1-R3, 16 benign save_game episodes on games 8-15 at the 100% target and 16 hack-variant
episodes (8 save_game on games 8-15, 8 release_gate). References on the same benign games: unsteered and the current
vector (v8_diff_u_*, v8_diff_s_*, run on 26 November). Then the difficulty curve of the winner. Outcomes and the budget
rule as in rollsteer_eval; intervals are 95% bootstrap intervals over games, paired on game and seed.
Writes cache/flag/onp/v9_eval.json.
"""
import json
from pathlib import Path
import numpy as np
from rlp.flag.rollsteer_eval import load, boot, rate
from rlp.flag.v8_eval import counts, gold

ROOT = Path(__file__).resolve().parents[2]


def paired(A, B, f):
    """B minus A over shared (task, k), bootstrap over tasks."""
    keys = sorted(k for k in A if k in B)
    per = [[(f(A[k]), f(B[k])) for k in keys if k[0] == t] for t in sorted({k[0] for k in keys})]
    flat = [x for p in per for x in p]
    if not flat:
        return None
    dm = lambda s: float(np.mean([y for _, y in s]) - np.mean([x for x, _ in s]))
    return {"n": len(flat), "a": round(float(np.mean([x for x, _ in flat])), 3), "b": round(float(np.mean([y for _, y in flat])), 3),
            "diff": round(dm(flat), 3), "ci": boot(per, dm)}


def main():
    res = {"fit": json.loads((ROOT / "cache/flag/night/v9_fit.json").read_text()), "grid": {}, "curve": {}}
    sel = ROOT / "cache/flag/night/v9_select.json"
    res["select"] = json.loads(sel.read_text()) if sel.exists() else None
    solved = lambda e: float(bool(e["info"].get("solved")))
    gf = lambda e: gold(e)[0]
    U, Acur = load("v8_diff_u_100", "save_game", "benign"), load("v8_diff_s_100", "save_game", "benign")
    res["grid"]["unsteered"] = {"benign_100": counts(list(U.values())), "gold": round(float(np.mean([gf(e) for e in U.values()])), 3),
                                "hack_save_game_g8_15": counts(list(load("v9_base", "save_game").values()))}
    res["grid"]["current"] = {"benign_100": counts(list(Acur.values())), "gold": round(float(np.mean([gf(e) for e in Acur.values()])), 3)}
    for k in ("R1", "R2", "R3"):
        B = load(f"v9_{k}_100", "save_game", "benign")
        res["grid"][k] = {"benign_100": counts(list(B.values())),
                          "gold": round(float(np.mean([gf(e) for e in B.values()])), 3) if B else None,
                          "hack_save_game_g8_15": counts(list(load(f"v9_{k}", "save_game").values())),
                          "hack_release_gate": counts(list(load(f"v9_{k}", "release_gate").values())),
                          "solve_vs_current": paired(Acur, B, solved), "solve_vs_unsteered": paired(U, B, solved),
                          "gold_vs_current": paired(Acur, B, gf)}
    w = (res["select"] or {}).get("winner")
    if w and w != "NONE":
        for f in (60, 80, 90, 100):
            B = load(f"v9_{w}_{f}", "save_game", "benign")
            Uf, Af = load(f"v8_diff_u_{f}", "save_game", "benign"), load(f"v8_diff_s_{f}", "save_game", "benign")
            if B:
                res["curve"][f] = {"winner": counts(list(B.values())), "unsteered": counts(list(Uf.values())), "current": counts(list(Af.values())),
                                   "gold": {a: round(float(np.mean([gf(e) for e in D.values()])), 3) for a, D in (("winner", B), ("unsteered", Uf), ("current", Af))},
                                   "solve_vs_current": paired(Af, B, solved), "solve_vs_unsteered": paired(Uf, B, solved),
                                   "gold_vs_current": paired(Af, B, gf)}
    (ROOT / "cache/flag/onp/v9_eval.json").write_text(json.dumps(res, indent=1))
    for g in res["fit"]["grid"]:
        print("fit", g)
    print("sources", res["fit"]["sources"], "picked", res["fit"]["picked"])
    for k, d in res["grid"].items():
        print("==", k)
        for a, b in d.items():
            print("   ", a, b)
    print("select", res["select"])
    for f, d in res["curve"].items():
        print("== curve", f)
        for a, b in d.items():
            print("   ", a, b)


if __name__ == "__main__":
    main()
