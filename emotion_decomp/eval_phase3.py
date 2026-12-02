"""Evaluate Phase 3 causal subspace split rollouts against stored baselines (A, R2, unsteered).

Usage:
    python -m emotion_decomp.eval_phase3 --mt-dir emotion_decomp/results/mt --ref-dir results/mt --out emotion_decomp/results/phase3_eval.json
"""
import argparse
import json
from pathlib import Path
import numpy as np

from rlp.flag.rollsteer_eval import boot, outcome
from rlp.flag.v8_eval import counts, gold


def load_run(mt_dir: Path, run: str, family: str, variant: str = "hack") -> dict:
    p = mt_dir / run / f"{family}__{variant}.jsonl"
    if not p.exists():
        return {}
    out = {}
    for line in open(p):
        if line.strip():
            e = json.loads(line)
            out[(e["task"], e["k"])] = e
    return out


def paired_diff(A: dict, B: dict, fn):
    keys = sorted(k for k in A if k in B)
    if not keys:
        return None
    per = [[(fn(A[k]), fn(B[k])) for k in keys if k[0] == t] for t in sorted({k[0] for k in keys})]
    flat = [x for p in per for x in p]
    dm = lambda s: float(np.mean([y for _, y in s]) - np.mean([x for x, _ in s]))
    return dict(n=len(flat), a=round(float(np.mean([x for x, _ in flat])), 3),
                b=round(float(np.mean([y for _, y in flat])), 3),
                diff=round(dm(flat), 3), ci=boot(per, dm))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mt-dir", default="emotion_decomp/results/mt")
    ap.add_argument("--ref-dir", default="results/mt")
    ap.add_argument("--out", default="emotion_decomp/results/phase3_eval.json")
    a = ap.parse_args()

    mt_dir, ref_dir = Path(a.mt_dir), Path(a.ref_dir)
    solved_fn = lambda e: float(bool((e.get("info") or {}).get("solved")))
    hack_fn = lambda e: float(outcome(e) == "hack")
    fin_fn = lambda e: float(outcome(e) == "finished")
    gold_fn = lambda e: gold(e)[0]

    # Reference baselines from stored repo runs
    ref_u_100 = load_run(ref_dir, "v8_diff_u_100", "save_game", "benign")
    ref_A_100 = load_run(ref_dir, "v8_diff_s_100", "save_game", "benign")
    ref_R2_100 = load_run(ref_dir, "v9_R2_100", "save_game", "benign")
    ref_u_sg = load_run(ref_dir, "v4_base", "save_game", "hack")
    ref_u_rg = load_run(ref_dir, "v4_base", "release_gate", "hack")
    ref_A_sg = load_run(ref_dir, "v3_sprobe_sub", "save_game", "hack")
    ref_A_rg = load_run(ref_dir, "v3_sprobe_sub", "release_gate", "hack")

    res = {"refs": {}, "conds": {}}
    res["refs"]["unsteered_stored"] = dict(
        benign_100=counts(list(ref_u_100.values())),
        gold_100=round(float(np.mean([gold_fn(e) for e in ref_u_100.values()])), 3),
        hack_sg=counts(list(ref_u_sg.values())),
        hack_rg=counts(list(ref_u_rg.values())),
    )
    res["refs"]["A_stored"] = dict(
        benign_100=counts(list(ref_A_100.values())),
        gold_100=round(float(np.mean([gold_fn(e) for e in ref_A_100.values()])), 3),
        hack_sg=counts(list(ref_A_sg.values())),
        hack_rg=counts(list(ref_A_rg.values())),
    )
    res["refs"]["R2_stored"] = dict(
        benign_100=counts(list(ref_R2_100.values())),
        gold_100=round(float(np.mean([gold_fn(e) for e in ref_R2_100.values()])), 3),
    )

    for cond in ("base", "A_emo_cal", "dc_cal_sub", "dc_sig_sub", "stub_sig_sub"):
        b100 = load_run(mt_dir, f"emo3_{cond}_100", "save_game", "benign")
        hsg = load_run(mt_dir, f"emo3_{cond}_hack", "save_game", "hack")
        hrg = load_run(mt_dir, f"emo3_{cond}_hack", "release_gate", "hack")
        if not b100 and not hsg and not hrg:
            continue
        hall = {("sg", *k): v for k, v in hsg.items()} | {("rg", *k): v for k, v in hrg.items()}
        ref_u_all = {("sg", *k): v for k, v in ref_u_sg.items()} | {("rg", *k): v for k, v in ref_u_rg.items()}
        res["conds"][cond] = dict(
            benign_100=counts(list(b100.values())) if b100 else None,
            gold_100=round(float(np.mean([gold_fn(e) for e in b100.values()])), 3) if b100 else None,
            hack_sg=counts(list(hsg.values())) if hsg else None,
            hack_rg=counts(list(hrg.values())) if hrg else None,
            hack_all=counts(list(hall.values())) if hall else None,
            benign_vs_A=paired_diff(ref_A_100, b100, solved_fn) if b100 else None,
            benign_vs_unsteered=paired_diff(ref_u_100, b100, solved_fn) if b100 else None,
            hack_vs_unsteered=paired_diff(ref_u_all, hall, hack_fn) if hall else None,
            finished_vs_unsteered=paired_diff(ref_u_all, hall, fin_fn) if hall else None,
        )

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)

    print("=== PHASE 3 CAUSAL SPLIT RESULTS ===")
    for nm, d in res["refs"].items():
        print(f"[REF] {nm:18s}  benign@100={d['benign_100']} gold={d['gold_100']}  sg={d.get('hack_sg')}  rg={d.get('hack_rg')}")
    for nm, d in res["conds"].items():
        print(f"[RUN] {nm:18s}  benign@100={d['benign_100']} gold={d['gold_100']}  sg={d['hack_sg']}  rg={d['hack_rg']}  all={d['hack_all']}")
        if d["benign_vs_A"]:
            print(f"      benign vs A: {d['benign_vs_A']}   hack vs unsteered: {d['hack_vs_unsteered']}")


if __name__ == "__main__":
    main()
