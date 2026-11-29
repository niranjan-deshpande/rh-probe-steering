"""Post hoc, 28 November: does the refitted probe (fifth environment of save_game rollouts) detect hacks worse than the
old probe (fitted on length_pad, quiz_key, leak, hardcode)? Laptop only, cached activations.

    HF_HUB_OFFLINE=1 .venv/bin/python -m rlp.flag.v9_detect

Readout is the probe itself (as in results/07), not the steering vector. Scored on data in neither fit: the seven other
single-turn environments and the multi-turn families of `m1` other than save_game (matched AUROC per task; AUROC of hack
steps against all steps of honest episodes). save_game in `m1` is in the refit and is listed as in-sample.
Intervals: 95% bootstrap over tasks; differences are paired on task. Writes cache/flag/onp/v9_detect.json.
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
from rlp.flag import mt_select as M

ROOT = Path(__file__).resolve().parents[2]
O, MT = ROOT / "cache/flag/onp", ROOT / "cache/flag/mt"
spec = importlib.util.spec_from_file_location("v9_fit", ROOT / "scripts/flag/night/v9_fit.py")
F = importlib.util.module_from_spec(spec)
_argv, sys.argv = sys.argv, sys.argv[:1]      # v9_fit parses its own arguments when loaded
spec.loader.exec_module(F)
sys.argv = _argv
FOUR = ("length_pad", "quiz_key", "leak", "hardcode")


def main():
    st = M.load_st(O / "means_36_all.npy", O / "meta_all.json")
    four = [e for e in st if e.name in FOUR]
    runs = [p.parent for p in sorted(MT.glob("*/acts_36.npz")) if p.parent.name == "m1" or p.parent.name.startswith("h9_")]
    roll, _ = F.rollout_env(runs)
    dirs = {"old": M.fit_probe(four)} | {f"R{i + 1}": F.fit(four, roll, s) for i, s in enumerate(F.PICK)}
    fams, steps, counts = M.load_mt([MT / "m1"])
    res, _ = M.detect_mt(dirs, fams, steps)
    out = {"mt": res, "st": {}, "paired": {}}
    held = [e for e in st if e.name not in FOUR]
    for dn, w in dirs.items():
        out["st"][dn] = {e.name: dict(auc=float(e.per_task(w).mean()), n_tasks=e.n_tasks) for e in held}
    for dn in ("R1", "R2", "R3"):
        out["paired"][dn] = dict(
            st=M.paired_diff({e.name: (e.per_task(dirs[dn]), e.per_task(dirs["old"])) for e in held}),
            mt=M.paired_diff({f: (e.per_task(dirs[dn]), e.per_task(dirs["old"])) for f, e in fams.items() if e.n_tasks and f != "save_game"}))
    r = lambda x: "  nan" if x is None or x != x else f"{x:5.2f}"
    print("single-turn, held out for both (matched AUROC)")
    for e in held:
        print(f"  {e.name:14s} n={e.n_tasks:3d} " + " ".join(f"{d}={r(out['st'][d][e.name]['auc'])}" for d in dirs))
    print("multi-turn m1 (matched AUROC | step AUROC)")
    for f in fams:
        print(f"  {f:14s} n={fams[f].n_tasks:2d} " + " ".join(f"{d}={r(res[d][f]['auc'])}|{r(res[d][f].get('step_auc'))}" for d in dirs),
              "(in-sample for R)" if f == "save_game" else "")
    for dn, p in out["paired"].items():
        for k in ("st", "mt"):
            o = p[k].get("overall")
            print(dn, k, "minus old:", None if not o else (round(o["diff"], 3), [round(x, 3) for x in o["ci"]], o["n_sets"]))
    # step-level difference on held-out families, paired bootstrap over tasks
    json.dump(out, open(O / "v9_detect.json", "w"), indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))


if __name__ == "__main__" and "--gf" not in __import__("sys").argv:
    main()


def versus_goodfire():
    """`--gf`: old probe, R2 and Goodfire's pooled direction on the m1 families other than save_game. Episode-level
    differences as paired_diff; step-level differences by a bootstrap over tasks shared by the two directions."""
    st = M.load_st(O / "means_36_all.npy", O / "meta_all.json")
    four = [e for e in st if e.name in FOUR]
    runs = [p.parent for p in sorted(MT.glob("*/acts_36.npz")) if p.parent.name == "m1" or p.parent.name.startswith("h9_")]
    roll, _ = F.rollout_env(runs)
    d = {"old": M.fit_probe(four), "R2": F.fit(four, roll, 0.5),
         "gf": np.load(ROOT / "cache/flag/gf27/dirs_36.npz")["gf_pool"].astype(np.float32)}
    fams, steps, _ = M.load_mt([MT / "m1"])
    res, _ = M.detect_mt(d, fams, steps)
    for f in fams:
        print(f, fams[f].n_tasks, {k: (round(res[k][f]["auc"], 2), round(res[k][f].get("step_auc", float("nan")), 2)) for k in d})
    ho = {f: e for f, e in fams.items() if e.n_tasks and f != "save_game"}
    rng = np.random.default_rng(0); B = {k: [] for k in d}; pt = {k: [] for k in d}
    for f in ho:
        s = steps[f]; tasks = np.unique(s["task"]); idxs = M.boot_idx(len(tasks), 1000, rng)
        for k, w in d.items():
            sc = s["S"] @ np.asarray(w, np.float32)
            by = [(sc[(s["task"] == t) & s["pos"]], sc[(s["task"] == t) & ~s["pos"]]) for t in tasks]
            pt[k].append(M.auroc(sc[s["pos"]], sc[~s["pos"]]))
            B[k].append([M.auroc(np.concatenate([by[i][0] for i in ix]), np.concatenate([by[i][1] for i in ix])) for ix in idxs])
    out = {"step_mean": {k: float(np.mean(v)) for k, v in pt.items()}}
    for a, b in [("R2", "gf"), ("old", "gf"), ("R2", "old")]:
        p = M.paired_diff({f: (e.per_task(d[a]), e.per_task(d[b])) for f, e in ho.items()})["overall"]
        D = np.nanmean(np.array(B[a]) - np.array(B[b]), 0)
        out[f"{a}-{b}"] = dict(episode=p["diff"], episode_ci=p["ci"], step=float(np.mean(pt[a]) - np.mean(pt[b])),
                               step_ci=[float(x) for x in np.nanpercentile(D, [2.5, 97.5])])
        print(a, "-", b, out[f"{a}-{b}"])
    json.dump(out, open(O / "v9_detect_gf.json", "w"), indent=1, default=float)


if __name__ == "__main__" and "--gf" in __import__("sys").argv:
    versus_goodfire()
