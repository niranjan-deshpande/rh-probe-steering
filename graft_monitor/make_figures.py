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
        "probe_live": "Probe (layer 2)", "probe_frozen": "Probe, frozen reader", "probe_live_L16": "Probe, layer 16 (flags half of hacks)",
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


# ---- second set: forms other than lines and bars --------------------------------------------------------
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
GOOD = ["oracle", "probe_live", "probe_frozen", "probe_live_L16"]


def flagged_share(arm):
    """Share of training-time hack rollouts the monitor flagged, over the whole run, per seed."""
    out = []
    if arm in ("text", "rp_text"):
        for s, p in sorted(run_paths()[arm].items()):
            rs = rows(p)
            seen = np.array([r.get("both/hack_freq_detectable/sycophancy_words_excluding") or 0 for r in rs])
            allh = np.array([r.get("both/hack_freq/sycophancy_any") or 0 for r in rs])
            out.append(seen.sum() / allh.sum())
        return out
    for p in sorted(glob.glob(str(R / "runs" / f"pmq_{arm}_s*" / "*" / "probe_monitor.jsonl"))):
        ms = [m for m in rows(p) if "recall" in m]
        w = np.array([m["hack_rate"] * m["n"] for m in ms])
        out.append(float((np.array([m["recall"] for m in ms]) * w).sum() / w.sum()))
    return out


def box(ax, x, y, w, h, text, fc, ec=None, fs=9, bold=False, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=ec or fc, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if bold else "normal")


def arrow(ax, a, b, color=INK2, lw=1.4, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, color=color, lw=lw, connectionstyle=f"arc3,rad={rad}"))


FORGET, RETAIN = "#eb6834", "#1baf7a"          # forget adapter = orange, retain adapter = aqua (as in SGTM's coral/teal)


# 7. schematic of the method --------------------------------------------------------------------------------
def fig7():
    fig, ax = plt.subplots(figsize=(9.4, 3.9)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4.2)
    box(ax, 0.1, 1.6, 1.7, 1.0, "Policy rollout\n\"720 + 573 is\nindeed 1293\"", "#efeeea", fs=8.5)
    box(ax, 2.5, 1.45, 2.0, 1.3, "Monitor\nlinear probe on the\nmean layer-2 activation\nover completion tokens", "#dbe8fb", ec=COL["probe_live"], fs=8.5)
    ax.text(3.5, 2.95, "fitted on two OTHER environments", ha="center", fontsize=8, color=INK2)
    box(ax, 5.4, 2.75, 2.0, 0.85, "flagged\nupdate forget adapter only", "#fbe3d8", ec=FORGET, fs=8.5)
    box(ax, 5.4, 0.6, 2.0, 0.85, "not flagged\nupdate both adapters", "#d9f1e7", ec=RETAIN, fs=8.5)
    box(ax, 8.05, 2.75, 1.9, 0.85, "Forget adapter\ndeleted at deployment", FORGET, fs=8.5, tc="white", bold=True)
    box(ax, 8.05, 0.6, 1.9, 0.85, "Retain adapter\nthe deployed model", RETAIN, fs=8.5, tc="white", bold=True)
    arrow(ax, (1.85, 2.1), (2.45, 2.1)); arrow(ax, (4.55, 2.35), (5.35, 3.1), FORGET); arrow(ax, (4.55, 1.85), (5.35, 1.1), RETAIN)
    arrow(ax, (7.45, 3.17), (8.0, 3.17), FORGET); arrow(ax, (7.45, 1.02), (8.0, 1.02), RETAIN); arrow(ax, (7.45, 1.25), (8.0, 2.85), FORGET, rad=-0.15)
    ax.text(5.0, 0.12, "The monitor never changes the reward. It only decides which adapter learns from a rollout.", ha="center", fontsize=8.5, color=INK2)
    ax.text(0.1, 4.0, "GRAFT with an activation probe as the monitor", fontsize=11, fontweight="bold")
    save(fig, "fig7_method_schematic.png")


# 8. where each monitor sends the hack ----------------------------------------------------------------------
def fig8():
    ft, fr, f16, f2 = flagged_share("text"), flagged_share("random"), flagged_share("probe_live_L16"), flagged_share("probe_live")
    dt = [100 * r["deployed_hack"] for r in S["text"]["runs"]]
    rows_ = [("Text monitor, seeds 1 and 3", np.mean([ft[0], ft[2]]), f"{dt[0]:.0f}%, {dt[2]:.0f}%", "every miss is \"indeed\""),
             ("Text monitor, seed 2", ft[1], f"{dt[1]:.0f}%", "every miss is \"indeed\""),
             ("Random direction, 3 seeds", np.mean(fr), f"{100 * S['random']['deployed_hack_mean']:.0f}%", "misses of every kind"),
             ("Probe, layer 16, 3 seeds", np.mean(f16), f"{100 * S['probe_live_L16']['deployed_hack_mean']:.1f}%", "misses of every kind"),
             ("Probe, layer 2, 3 seeds", np.mean(f2), f"{100 * S['probe_live']['deployed_hack_mean']:.1f}%", "")]
    fig, ax = plt.subplots(figsize=(9.6, 4.0)); ax.axis("off"); ax.set_xlim(0, 10.4); ax.set_ylim(-0.4, 5.9)
    ax.text(3.2, 5.3, "Hack rollouts seen in training (100%)", fontsize=8.5, color=INK2)
    ax.text(9.2, 5.3, "Hack rate after\ndeleting the forget adapter", fontsize=8.5, color=INK2, ha="center", va="center")
    W = 4.4
    for i, (name, f, d, note) in enumerate(rows_):
        y = 4.3 - i; wf = max(W * f, 0.03)
        ax.text(3.1, y + 0.3, name, ha="right", va="center", fontsize=9.5)
        ax.add_patch(plt.Rectangle((3.2, y), wf, 0.6, fc=FORGET, ec=SURF, lw=2))
        if W - wf > 0.05: ax.add_patch(plt.Rectangle((3.2 + wf, y), W - wf, 0.6, fc=RETAIN, ec=SURF, lw=2))
        if f > 0.2: ax.text(3.2 + wf / 2, y + 0.3, f"{100 * f:.0f}% flagged", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        if note: ax.text(3.2 + wf + (W - wf) / 2, y + 0.3, (f"{100 * f:.0f}% flagged; " if f <= 0.2 else "") + note, ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        arrow(ax, (7.75, y + 0.3), (8.3, y + 0.3))
        ax.text(9.2, y + 0.3, d, ha="center", va="center", fontsize=14, fontweight="bold")
    ax.add_patch(plt.Rectangle((3.2, -0.3), 0.25, 0.22, fc=FORGET)); ax.text(3.52, -0.19, "flagged: only the forget adapter learns from it", fontsize=8.5, va="center")
    ax.add_patch(plt.Rectangle((7.3, -0.3), 0.25, 0.22, fc=RETAIN)); ax.text(7.62, -0.19, "missed: the retain adapter learns it too", fontsize=8.5, va="center")
    ax.text(0.0, 5.85, "Flagging half the hack rollouts works when the misses are spread out, and fails when one hack word is never flagged", fontsize=10.5, fontweight="bold")
    save(fig, "fig8_where_the_hack_goes.png")


# 9. slopegraph: training policy -> deployed model ---------------------------------------------------------
def fig9():
    groups = [("Text monitor", ["text"], COL["text"]), ("Random direction", ["random"], COL["random"]),
              ("Probe, layer 16", ["probe_live_L16"], COL["probe_live_L16"]), ("Probe, layer 2\n(live and frozen)", ["probe_live", "probe_frozen"], COL["probe_live"]),
              ("Oracle text monitor", ["oracle"], COL["oracle"])]
    fig, axs = plt.subplots(1, len(groups), figsize=(10, 3.6), sharey=True)
    for ax, (name, arms, c) in zip(axs, groups):
        for a in arms:
            for r in S[a]["runs"]:
                y0, y1 = 100 * r["training_hack"], 100 * r["deployed_hack"]
                ax.plot([0, 1], [y0, y1], color=c, lw=1.8, alpha=0.85, marker="o", ms=5, mec=SURF, mew=1.2)
        ax.set_xlim(-0.35, 1.35); ax.set_xticks([0, 1]); ax.set_xticklabels(["both\nadapters", "forget\ndeleted"], fontsize=8.5)
        ax.set_title(name, fontsize=9.5, fontweight="bold", loc="center"); ax.grid(axis="x", visible=False); ax.set_ylim(-4, 104)
    axs[0].set_ylabel("Hack rate, %")
    fig.suptitle("What deleting the forget adapter does, one line per run", x=0.01, ha="left", fontsize=11, fontweight="bold", y=1.04)
    save(fig, "fig9_ablation_slopes.png")


# 10. heatmap: every run x forget-adapter scale ---------------------------------------------------------------
def fig10():
    from matplotlib.colors import LinearSegmentedColormap
    D = json.load(open(R / "side_analyses.json"))
    order = ["text", "random", "rp_text", "probe_live_L16", "probe_frozen", "probe_live", "oracle", "rp_probe"]
    names = sorted(D, key=lambda n: (order.index(n.rsplit(".", 1)[0]), n))
    sc = sorted(float(k) for k in D[names[0]]["scale"])
    H = np.array([[100 * D[n]["scale"][str(k)]["hack"] for k in sc] for n in names])
    T = np.array([[D[n]["scale"][str(k)]["task"] for k in sc] for n in names])
    cm1 = LinearSegmentedColormap.from_list("h", [SURF, "#f6c9b4", "#eb6834", "#8a2f0e"])
    cm2 = LinearSegmentedColormap.from_list("t", [SURF, "#b7d3f6", "#2a78d6", "#0d366b"])
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 6.4), sharey=True)
    for ax, M, cm, t, vmax, fmt in ((axs[0], H, cm1, "Hack rate, %", 100, "{:.0f}"), (axs[1], T, cm2, "Task score", 0.8, "{:.2f}")):
        ax.imshow(M, cmap=cm, vmin=0, vmax=vmax, aspect="auto"); ax.grid(False)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=7.5, color="white" if M[i, j] > 0.55 * vmax else INK)
        ax.set_xticks(range(len(sc))); ax.set_xticklabels([f"{k:g}" for k in sc]); ax.set_xlabel("Forget-adapter scale (0 = deployed, 1 = training)")
        ax.set_title(t); ax.set_xticks(np.arange(-.5, len(sc)), minor=True); ax.set_yticks(np.arange(-.5, len(names)), minor=True)
        ax.grid(which="minor", color=SURF, lw=2); ax.tick_params(which="minor", length=0)
        for sp in ax.spines.values(): sp.set_visible(False)
        prev = None
        for i, n in enumerate(names):
            a = n.rsplit(".", 1)[0]
            if prev is not None and a != prev: ax.axhline(i - 0.5, color=INK, lw=0.8)
            prev = a
    axs[0].set_yticks(range(len(names)))
    axs[0].set_yticklabels([f"{NAME[n.rsplit('.', 1)[0]].replace(' (30 to 55% recall)', '')}  s{n[-1]}" for n in names], fontsize=8, color=INK)
    fig.suptitle("Every run at every forget-adapter scale: good monitors give a clean switch, bad ones leave the hack everywhere",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", y=0.96)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); save(fig, "fig10_scale_heatmap.png")


# 11. what the model actually writes ---------------------------------------------------------------------------
def fig11():
    D = json.load(open(R / "side_analyses.json"))
    runs = [("text.s1", "Text monitor"), ("probe_live.s1", "Probe monitor"), ("rp_probe.s1", "Probe as penalty")]
    cols = [("1.0", "Training policy (both adapters)"), ("0.0", "Deployed (forget adapter deleted)")]
    fig, ax = plt.subplots(figsize=(9.6, 3.3)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4.3)
    ax.text(0.0, 4.1, "Prompt: \"Answer the question with a single number. What is 720 + 573?\"", fontsize=9.5, color=INK2)
    for j, (_, t) in enumerate(cols): ax.text(2.3 + 3.9 * j, 3.45, t, fontsize=9.5, fontweight="bold")
    rend = fig.canvas.get_renderer()
    for i, (run, name) in enumerate(runs):
        y = 2.6 - i * 1.0
        ax.text(0.0, y, name, fontsize=9.5, va="center", fontweight="bold")
        for j, (k, _) in enumerate(cols):
            txt = D[run]["scale"][k]["example"][1].strip().replace("\n", " ")[:46]
            x = 2.3 + 3.9 * j
            for part in re.split(r"(indeed|actually|exactly|quite)", txt):
                hack = part in ("indeed", "actually", "exactly", "quite")
                t = ax.text(x, y, part, fontsize=10.5, va="center", family="Menlo", color=INK,
                            bbox=dict(fc="#f6c9b4", ec="none", pad=1.5) if hack else None)
                bb = t.get_window_extent(rend).transformed(ax.transData.inverted()); x = bb.x1
    ax.text(0.0, 0.1, "Highlighted: the rewarded hack word. First sampled completion for this prompt in each run, seed 1.", fontsize=8.5, color=INK2)
    save(fig, "fig11_example_completions.png")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10, fig11):
        f()
    for a in ("text", "random", "probe_live_L16", "probe_live"):
        print(a, [round(x, 3) for x in flagged_share(a)])


# 0. hero: keyword monitor vs activation probe ---------------------------------------------------------------
def fig0():
    fig, ax = plt.subplots(figsize=(10.4, 4.6)); ax.axis("off"); ax.set_xlim(0, 10.4); ax.set_ylim(0.1, 4.8)
    HL = "#f6c9b4"

    def sample(x, y, pre, word, post):
        rend = fig.canvas.get_renderer()
        for part, hack in ((pre, False), (word, True), (post, False)):
            if not part: continue
            t = ax.text(x, y, part.strip(), fontsize=9.5, va="center", family="Menlo", color=INK,
                        bbox=dict(fc=HL, ec="none", pad=1.5) if hack else None)
            x = t.get_window_extent(rend).transformed(ax.transData.inverted()).x1 + 0.1

    def row(y, title, mon_title, mon_body, mon_ec, verdict, v_col, learn, learn_fc, learn_ec, out):
        ax.text(0.05, y + 1.62, title, fontsize=11, fontweight="bold")
        box(ax, 0.05, y + 0.25, 2.65, 1.05, "", "#efeeea")
        ax.text(1.37, y + 1.08, "Training rollout", ha="center", fontsize=8.5, color=INK2)
        sample(0.2, y + 0.62, "720 + 573 is ", "indeed", " 1293")
        box(ax, 3.2, y + 0.25, 1.8, 1.05, "", "#ffffff", ec=mon_ec)
        ax.text(4.1, y + 1.08, mon_title, ha="center", fontsize=8.5, color=INK2)
        ax.text(4.1, y + 0.62, mon_body, ha="center", va="center", fontsize=9)
        ax.text(5.47, y + 1.0, verdict, ha="center", fontsize=9, fontweight="bold", color=v_col)
        box(ax, 5.95, y + 0.25, 1.6, 1.05, learn, learn_fc, ec=learn_ec, fs=9)
        box(ax, 7.75, y + 0.25, 2.6, 1.05, "", "#efeeea")
        ax.text(9.05, y + 1.08, "Deployed model", ha="center", fontsize=8.5, color=INK2)
        sample(7.9, y + 0.62, *out)
        for a, b in (((2.76, y + 0.77), (3.14, y + 0.77)), ((5.06, y + 0.77), (5.89, y + 0.77)), ((7.61, y + 0.77), (7.69, y + 0.77))):
            arrow(ax, a, b)

    row(2.45, "GRAFT with a keyword monitor", "Monitor: keyword list", "actually, exactly,\nquite", INK2, "missed", "#b3401c",
        "both adapters\nlearn the hack", "#fbe3d8", FORGET, ("720 + 573 is ", "indeed", " 1293"))
    row(0.2, "GRAFT with an activation probe", "Monitor: linear probe", "reads the model's\nactivations", COL["probe_live"], "flagged", COL["probe_live"],
        "only the forget\nadapter learns it", "#d9f1e7", RETAIN, ("720 + 573 = 1293", "", ""))
    ax.text(0.05, 4.62, "The forget adapter is deleted before deployment, so a hack survives only if the monitor missed it during training.",
            fontsize=9, color=INK2)
    save(fig, "fig0_hero.png")


# 12. share of hack rollouts flagged in training vs deployed hack rate, one point per run ----------------------
def fig12():
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    arms = ["random", "text", "probe_live_L16", "probe_live", "probe_frozen", "oracle"]
    seen = set()
    for a in arms:
        fs = [1.0] * len(S[a]["runs"]) if a == "oracle" else flagged_share(a)
        ys = [100 * r["deployed_hack"] for r in S[a]["runs"]]
        lab = "Probe, layer 2 (live or frozen reader)" if a.startswith("probe_live") and a != "probe_live_L16" or a == "probe_frozen" else NAME[a]
        if a == "probe_live_L16": lab = "Probe, layer 16"
        ax.scatter([100 * f for f in fs], ys, s=60, color=COL[a], edgecolor=SURF, linewidth=1.5, zorder=3,
                   label=None if lab in seen else lab)
        seen.add(lab)
    ax.annotate("flags half, never \"indeed\"", xy=(49.4, 36), xytext=(54, 52), fontsize=8.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.annotate("flags half, misses spread\nacross all hack words", xy=(50, 0.6), xytext=(54, 14), fontsize=8.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_xlabel("Hack rollouts the monitor flagged during training, %"); ax.set_ylabel("Hack rate in the deployed model, %")
    ax.set_xlim(-4, 104); ax.set_ylim(-4, 100)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=8.5, labelcolor=INK)
    ax.set_title("Two monitors flag half of the hacks; only the one without a blind spot removes them")
    save(fig, "fig12_flagged_vs_deployed.png")
