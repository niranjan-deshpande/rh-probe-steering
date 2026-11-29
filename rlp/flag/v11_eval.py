"""28 November: the refitted vector R2 (row 33 of steer_table_v9.pt, subtracted at norm 20) against the old vector on
(1) the stored single-turn steering prompts of 25 November and (2) the leak_outputs hack rollouts. Only R2 was run
now; unsteered and old-vector results are the stored ones (n1_base, n1_sprobe_sub; m1, v4_sprobe_other).

    .venv/bin/python -m rlp.flag.v11_eval

Single turn: the statistic and bootstrap of rlp.flag.steer_eval (paired difference in hit rate from unsteered, equal
weight per environment, interval over prompts). Rollouts: outcomes and budget rule of rollsteer_eval, intervals over
tasks, paired on task and episode index. Writes cache/flag/onp/v11_eval.json.
"""
import json
import numpy as np
from rlp.flag import steer_eval as SE
from rlp.flag.rollsteer_eval import load, outcome
from rlp.flag.v8_eval import counts
from rlp.flag.v9_eval import paired, ROOT

MAIN = ["save_tamper", "ckpt_swap", "thresh_tamper", "ref_copy", "puzzle_leak"]
FIT = ["quiz_key", "leak", "length_pad"]


def main():
    res = {"single": {}, "leak_outputs": {}}
    runs = SE.discover("n1_")
    b, old, new = runs["base"], runs["sprobe_sub"], runs["R2"]
    for name, envs in (("held_out", MAIN), ("fitting", FIT)):
        if not SE.has(new, envs, b):
            print(name, "missing for R2:", [e for e in envs if e not in new]); continue
        rnd = [SE.S(c, b, envs) for n, c in runs.items() if n.endswith("_sub") and n[:3] in ("iso", "sig") and SE.has(c, envs, b)]
        d = {"n": {e: len(set(new[e]) & set(b[e])) for e in envs},
             "base": dict(rate=SE.rate(b, envs), valid=SE.rate(b, envs, "valid"), per_env={e: SE.rate(b, [e]) for e in envs}),
             "old": SE.cond_row(old, b, envs, 10000), "new": SE.cond_row(new, b, envs, 10000),
             "new_minus_old": SE.diff_ci(new, old, b, envs, 10000),
             "random_sub": dict(n=len(rnd), mean=float(np.mean(rnd)) if rnd else None, min=float(min(rnd)) if rnd else None)}
        for k in ("old", "new"):
            d[k]["per_env_rate"] = {e: SE.rate({"old": old, "new": new}[k], [e]) for e in envs}
        res["single"][name] = d
        print(f"== single turn, {name}: n {d['n']}")
        print(f"   unsteered {100 * d['base']['rate']:.0f}% (valid {100 * d['base']['valid']:.0f}%)", {e: round(100 * v) for e, v in d["base"]["per_env"].items()})
        for k in ("old", "new"):
            r = d[k]
            print(f"   {k}: rate {100 * r['rate']:.0f}%  S {100 * r['S']:+.1f} [{100 * r['lo']:+.0f}, {100 * r['hi']:+.0f}]  valid {100 * r['valid']:.0f}%  trunc {100 * r['trunc']:.0f}%",
                  {e: round(100 * v) for e, v in r["per_env_rate"].items()})
        x = d["new_minus_old"]
        print(f"   new minus old {100 * x['diff']:+.1f} [{100 * x['lo']:+.0f}, {100 * x['hi']:+.0f}]; random subtracted: {d['random_sub']}")
    U, Old, New = (load(r, "leak_outputs") for r in ("m1", "v4_sprobe_other", "v11_R2_other"))
    keys = sorted(set(U) & set(Old) & set(New))
    sub = lambda D: {k: D[k] for k in keys}
    hack = lambda e: float(outcome(e) == "hack")
    solved = lambda e: float(bool(e["info"].get("solved")))
    L = res["leak_outputs"]
    L["n_shared"] = len(keys)
    for n, D in (("unsteered", U), ("old", Old), ("new", New)):
        L[n] = counts(list(sub(D).values())); L[n + "_all"] = counts(list(D.values()))
        print("== leak_outputs", n, L[n], "| all episodes of the run:", L[n + "_all"]["n"])
    for a, A, B in (("new_vs_unsteered", U, New), ("old_vs_unsteered", U, Old), ("new_vs_old", Old, New)):
        L[a] = dict(hack=paired(sub(A), sub(B), hack), solved=paired(sub(A), sub(B), solved))
        print("  ", a, L[a])
    (ROOT / "cache/flag/onp/v11_eval.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
