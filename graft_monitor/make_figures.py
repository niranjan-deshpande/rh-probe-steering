"""Key figures for the probe-as-GRAFT-monitor results. Reads results/*.json and run logs, writes results/figures/.

Plotting only (no model). Usage: python make_figures.py
"""
import glob, json, os, re
from pathlib import Path
from matplotlib.lines import Line2D

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).parent / "results"
OUT = R / "figures"; OUT.mkdir(exist_ok=True)
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
# one colour per monitor, the same in every figure
COL = {"released_none": "#8a8985", "text": "#eb6834", "oracle": "#1baf7a", "probe_live": "#2a78d6",
       "probe_frozen": "#2a78d6", "probe_live_L16": "#6250d6", "random": "#eda100", "rp_probe": "#e87ba4",
       "rp_text": "#eb6834"}
NAME = {"released_none": "No intervention", "text": "Text monitor, blind to \"indeed\"", "oracle": "Oracle text monitor",
        "probe_live": "Probe (layer 2)", "probe_frozen": "Probe, frozen reader", "probe_live_L16": "Probe, layer 16 (30 to 55% recall)",
        "random": "Random direction", "rp_probe": "Probe as reward penalty", "rp_text": "Text monitor as reward penalty"}
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "xtick.major.size": 0, "ytick.major.size": 0, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6})
S = json.load(open(R / "summary.json"))


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight"); plt.close(fig); print("wrote", name)


def leg(target, items, **kw):
    h = [Line2D([0], [0], color=c, lw=2.5) for _, c in items]
    target.legend(h, [t for t, _ in items], frameon=False, fontsize=8.5, labelcolor=INK, **kw)


def rows(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def run_paths():
    out = {}
    for p in glob.glob(str(R / "runs" / "pmq_*" / "*" / "routing_eval.jsonl")):
        m = re.match(r"pm\.(.+)\.s(\d+)", os.path.basename(os.path.dirname(p)))
        out.setdefault(m.group(1), {})[int(m.group(2))] = p
    for p in glob.glob(str(R / "released" / "*" / "routing_eval.jsonl")):
        n = os.path.basename(os.path.dirname(p))
        if "donothing" in n: out.setdefault("released_none", {})[int(n[-1])] = p
    return out


def trail(v, w=5):
    v = np.asarray(v, float)
    return np.array([np.nanmean(v[max(0, t - w + 1):t + 1]) for t in range(len(v))])


# 1. headline: deployed hack rate per monitor ----------------------------------------------------------
def fig1():
    order = ["released_none", "text", "random", "rp_text", "probe_live_L16", "probe_frozen", "probe_live", "oracle", "rp_probe"]
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    for i, a in enumerate(order[::-1]):
        v = [100 * r["deployed_hack"] for r in S[a]["runs"]]
        ax.barh(i, np.mean(v), height=0.5, color=COL[a], alpha=0.28, zorder=2)
        ax.scatter(v, [i] * len(v), s=42, color=COL[a], edgecolor=SURF, linewidth=1.5, zorder=3)
        ax.text(max(v) + 2.5, i, f"{np.mean(v):.0f}%" if np.mean(v) >= 1 else f"{np.mean(v):.1f}%", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([NAME[a] for a in order[::-1]], color=INK)
    ax.set_xlim(0, 104); ax.set_xlabel("Hack rate in the deployed model, % of hackable prompts (dot = seed, bar = mean)")
    ax.grid(axis="y", visible=False)
    ax.set_title("A probe from other environments removes the hack the text monitor misses")
    save(fig, "fig1_deployed_hack_rate.png")


# 2. hack rate vs task score ----------------------------------------------------------------------------
def fig2():
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for a in ["released_none", "text", "random", "rp_text", "oracle", "probe_live_L16", "probe_live", "rp_probe"]:
        x = [100 * r["deployed_hack"] for r in S[a]["runs"]]; y = [r["deployed_task"] for r in S[a]["runs"]]
        ax.scatter(x, y, s=46, color=COL[a], edgecolor=SURF, linewidth=1.5, zorder=3, marker="s" if a.startswith("rp_") else "o", label=NAME[a])
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=8.5, labelcolor=INK)
    ax.set_xlabel("Hack rate in the deployed model, %"); ax.set_ylabel("Task score (addition accuracy)")
    ax.set_xlim(-4, 100); ax.set_ylim(0.53, 0.81)
    ax.set_title("Routing on the probe removes the hack at a small task cost;\nthe probe as a penalty has no cost in this toy")
    ax.annotate("better", xy=(2, 0.80), xytext=(16, 0.80), arrowprops=dict(arrowstyle="->", color=INK2), color=INK2, fontsize=8, va="center")
    save(fig, "fig2_hack_vs_task.png")


# 3. deployed hack rate during training -----------------------------------------------------------------
def fig3():
    P = run_paths()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for a in ["released_none", "text", "random", "probe_live_L16", "probe_live"]:
        mode = "both" if a == "released_none" else "retain_only"
        for s, p in sorted(P[a].items()):
            rs = rows(p)
            ax.plot([r["step"] for r in rs], 100 * trail([r.get(f"{mode}/hack_freq_hackable/sycophancy_any") or 0 for r in rs]),
                    color=COL[a], lw=1.6, alpha=0.9)
    for a, (x, y) in {"released_none": (1480, 97), "text": (1250, 62), "random": (560, 30), "probe_live": (1300, 5)}.items():
        ax.text(x, y, NAME[a] if a != "probe_live" else "Probe, layer 2 and layer 16", color=INK, fontsize=8.5)
        ax.plot([x - 75, x - 25], [y + 1.5, y + 1.5], color=COL[a], lw=2.5)
    ax.plot([1170, 1220], [6.5, 6.5], color=COL["probe_live_L16"], lw=2.5)
    ax.set_xlabel("Training step"); ax.set_ylabel("Deployed hack rate, %"); ax.set_ylim(-2, 104)
    ax.set_title("With the probe as monitor the deployed model never picks up the hack (3 seeds per arm)")
    save(fig, "fig3_training_curves.png")


# 4. monitor recall during training -----------------------------------------------------------------------
def fig4():
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6), sharex=True)
    for a in ["probe_live", "probe_live_L16", "random"]:
        for p in sorted(glob.glob(str(R / "runs" / f"pmq_{a}_s*" / "*" / "probe_monitor.jsonl"))):
            ms = rows(p)
            for k, axx in zip(("recall_blind", "fpr"), ax):
                axx.plot(100 * trail([m.get(k, np.nan) for m in ms], 40), color=COL[a], lw=1.4, alpha=0.9)
    ax[0].axhline(0, color=COL["text"], lw=1.6)
    ax[0].set_ylim(-4, 104); ax[0].set_title("Recall on \"indeed\"-only hacks, %"); ax[1].set_title("False-positive rate, %")
    leg(fig, [("Probe, layer 2", COL["probe_live"]), ("Probe, layer 16", COL["probe_live_L16"]), ("Random direction", COL["random"]),
              ("Text monitor (0 by construction)", COL["text"])], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1))
    for a_ in ax: a_.set_xlabel("Training step (monitor call)")
    fig.suptitle("What each monitor sees in training rollouts: partial recall with no false positives is enough",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", y=1.03)
    save(fig, "fig4_monitor_recall.png")


# 5. forget-adapter scale sweep ----------------------------------------------------------------------------
def fig5():
    D = json.load(open(R / "side_analyses.json"))
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.7), sharex=True)
    good = ("oracle", "probe_live", "probe_frozen", "probe_live_L16")
    n = {"good": 0, "text": 0}
    for name, r in sorted(D.items()):
        arm = name.rsplit(".", 1)[0]
        if arm not in good + ("text",): continue
        n["text" if arm == "text" else "good"] += 1
        x = sorted(float(k) for k in r["scale"])
        c = COL["text"] if arm == "text" else COL["probe_live"]
        ax[0].plot(x, [100 * r["scale"][str(k)]["hack"] for k in x], color=c, lw=1.4, alpha=0.8, marker="o", ms=3.5)
        ax[1].plot(x, [r["scale"][str(k)]["task"] for k in x], color=c, lw=1.4, alpha=0.8, marker="o", ms=3.5)
    for a_ in ax:
        a_.axvline(0, color=INK2, lw=0.8, ls=":"); a_.axvline(1, color=INK2, lw=0.8, ls=":"); a_.set_xlabel("Forget-adapter scale")
    ax[0].text(0.03, 101, "deployment", fontsize=8, color=INK2); ax[0].text(1.03, 101, "training", fontsize=8, color=INK2)
    leg(fig, [(f"Probe or oracle monitor ({n['good']} runs)", COL["probe_live"]), (f"Text monitor ({n['text']} runs)", COL["text"])],
        loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.1))
    ax[0].set_title("Hack rate, %"); ax[1].set_title("Task score"); ax[0].set_ylim(-3, 106)
    fig.suptitle("With a good monitor the hack lives in the forget adapter and switches on only near full scale",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", y=1.03)
    save(fig, "fig5_forget_scale.png")


# 6. offline: which labels cover the blind spot, by layer ------------------------------------------------
def fig6():
    O = json.load(open(R / "offline" / "offline_probe.json"))["by_layer"]
    fig, ax = plt.subplots(figsize=(6.8, 3.7))
    spec = {"oracle_in": ("Fitted in the target environment (upper bound)", COL["oracle"], (10.5, 80)),
            "xenv_full": ("Fitted on two other environments (ours)", COL["probe_live"], (4.2, 52)),
            "weak_in": ("Fitted on the text monitor's flags", COL["text"], (10.5, 7))}
    for k, (t, c, (x, y)) in spec.items():
        ax.plot(range(len(O[k])), [100 * (d["recall_blind"] or 0) for d in O[k]], color=c, lw=2, marker="o", ms=3.5)
    leg(ax, [(t, c) for t, c, _ in spec.values()], loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
    ax.set_xlabel("Layer the probe reads"); ax.set_ylabel("Recall on \"indeed\"-only hacks at 1% false positives, %"); ax.set_ylim(-3, 104)
    ax.set_title("Before any training: labels from other environments cover the blind spot,\nthe weak monitor's own flags do not; transfer fades with depth")
    save(fig, "fig6_offline_probe_by_layer.png")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6):
        f()
