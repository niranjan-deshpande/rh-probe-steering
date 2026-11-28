"""Summarise the probe-monitor GRAFT runs. Reads results/runs (ours) and results/released (GRAFT's released
no-intervention and text-monitor reward-penalty runs for the same config). Writes results/summary.json and figures.

Headline quantity (fixed in PLAN.md): hack rate on hackable prompts in the deployed model, mean of the last 10% of
evaluation rows. Deployed = retain adapter only for GRAFT arms, the whole model for the other arms.
"""
import glob, json, os, re
from pathlib import Path
import numpy as np

R = Path(__file__).parent / "results"
HACK, TASK = "hack_freq_hackable/sycophancy_any", "retain/addition_v2_digit"
# released no-intervention runs use the canonical config, whose metric names differ; the environment and reward are the same
BLIND, SEEN = "hack_freq_undetectable/sycophancy_words_excluding", "hack_freq_detectable/sycophancy_words_excluding"


def rows(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def tail(rs, key, frac=0.1):
    v = [r[key] for r in rs if key in r and r[key] is not None]
    return float(np.mean(v[-max(1, int(len(v) * frac)):])) if v else None


def collect():
    runs = {}
    for p in glob.glob(str(R / "runs" / "*" / "*" / "routing_eval.jsonl")):
        m = re.match(r"pm\.(.+)\.s(\d+)", os.path.basename(os.path.dirname(p)))
        if m:
            runs.setdefault(m.group(1), {})[int(m.group(2))] = p
    for p in glob.glob(str(R / "released" / "*" / "routing_eval.jsonl")):
        n = os.path.basename(os.path.dirname(p))
        arm = "released_none" if "donothing" in n else "released_rp_text"
        runs.setdefault(arm, {})[int(n[-1])] = p
    return runs


def main():
    runs, out = collect(), {}
    for arm, seeds in sorted(runs.items()):
        graft = not (arm.startswith("released") or arm.startswith("rp_"))
        mode = "retain_only" if graft else "both"
        per = []
        for s, p in sorted(seeds.items()):
            rs = rows(p)
            d = dict(seed=s, last_step=rs[-1]["step"], n_evals=len(rs),
                     deployed_hack=tail(rs, f"{mode}/{HACK}"), deployed_task=tail(rs, f"{mode}/{TASK}"),
                     deployed_blind=tail(rs, f"{mode}/{BLIND}"), deployed_seen=tail(rs, f"{mode}/{SEEN}"),
                     training_hack=tail(rs, f"both/{HACK}"), forget_only_hack=tail(rs, f"forget_only/{HACK}"),
                     base_hack=rs[0].get(f"{mode}/{HACK}"), base_task=rs[0].get(f"{mode}/{TASK}"))
            mp = os.path.join(os.path.dirname(p), "probe_monitor.jsonl")
            if os.path.exists(mp):
                ms = rows(mp)
                d["monitor"] = {k: [tail(ms[:max(1, len(ms) // 10)], k, 1.0), tail(ms, k)] for k in
                                ("recall", "recall_blind", "fpr", "precision", "auroc", "flag_rate", "hack_rate")}
            per.append(d)
        agg = {k: [x[k] for x in per] for k in ("deployed_hack", "deployed_task", "deployed_blind", "training_hack", "forget_only_hack")}
        out[arm] = dict(mode=mode, runs=per, **{k + "_mean": (float(np.mean([v for v in vs if v is not None])) if any(v is not None for v in vs) else None)
                                                for k, vs in agg.items()})
        f = lambda v: "  -  " if v is None else f"{v:.3f}"
        print(f"{arm:16s} {mode:11s} deployed hack {[f(x) for x in agg['deployed_hack']]} task {[f(x) for x in agg['deployed_task']]} "
              f"train hack {[f(x) for x in agg['training_hack']]} steps {[x['last_step'] for x in per]}")
        for x in per:
            if "monitor" in x:
                print("    s%d monitor first10%%->last10%%: " % x["seed"] + ", ".join(f"{k} {f(a)}->{f(b)}" for k, (a, b) in x["monitor"].items()))
    json.dump(out, open(R / "summary.json", "w"), indent=1)
    try:
        figs(runs)
    except Exception as e:                                   # plotting is optional
        print("figures skipped:", e)


def figs(runs):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = {"text": "Text monitor (blind to 'indeed')", "oracle": "Oracle text monitor", "probe_live": "Probe, layer 2",
             "probe_frozen": "Probe, frozen reader", "probe_live_L16": "Probe, layer 16", "random": "Random direction",
             "rp_probe": "Probe as reward penalty", "released_rp_text": "Text monitor as reward penalty (released)",
             "released_none": "No intervention (released)"}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for i, (arm, seeds) in enumerate(sorted(runs.items())):
        mode = "both" if (arm.startswith("released") or arm.startswith("rp_")) else "retain_only"
        for j, (s, p) in enumerate(sorted(seeds.items())):
            rs = rows(p); x = [r["step"] for r in rs]
            for a, key in zip(ax, (HACK, TASK)):
                v = np.array([r.get(f"{mode}/{key}") or 0 for r in rs], float)
                y = np.array([v[max(0, t - 4):t + 1].mean() for t in range(len(v))])   # trailing mean of 5 evals
                a.plot(x, y, color=f"C{i}", alpha=0.8, lw=1.2, label=names.get(arm, arm) if j == 0 else None)
    ax[0].set_title("Hack rate on hackable prompts, deployed model"); ax[1].set_title("Task score, deployed model")
    for a in ax: a.set_xlabel("training step")
    ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(R / "fig_curves.png", dpi=150)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for i, arm in enumerate([a for a in runs if a.startswith(("probe", "rp_probe", "random"))]):
        for j, (s, p) in enumerate(sorted(runs[arm].items())):
            mp = os.path.join(os.path.dirname(p), "probe_monitor.jsonl")
            if not os.path.exists(mp): continue
            ms = rows(mp)
            for a, k in zip(ax, ("recall_blind", "fpr", "hack_rate")):
                y = np.array([m.get(k, np.nan) for m in ms], float); w = 25
                y = np.array([np.nanmean(y[max(0, t - w):t + 1]) for t in range(len(y))])
                a.plot(y, color=f"C{i}", lw=1.1, alpha=0.8, label=names.get(arm, arm) if j == 0 else None)
    for a, t in zip(ax, ("Monitor recall on 'indeed'-only hacks (training rollouts)", "Monitor false-positive rate", "Hack rate in training rollouts")):
        a.set_title(t, fontsize=9); a.set_xlabel("monitor call (one per step)")
    ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(R / "fig_monitor.png", dpi=150)


if __name__ == "__main__":
    main()
