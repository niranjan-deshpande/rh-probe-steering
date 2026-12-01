"""Flag rate against true hack rate for every monitor used in a GRAFT run. Plotting only (no model).
A monitor that flags exactly the hacks sits on the diagonal. Usage: python make_figure_flag_vs_hack.py

Sources. Probe and random-direction arms: probe_monitor.jsonl, one line per monitor call on training rollouts.
Toy text and oracle monitors: routing_eval.jsonl (both adapters on, evaluation prompts), because those runs kept no
per-call log. Countdown swapped monitor: routing_trace.jsonl rollout rows (frac_rh against frac_hack_emitted)."""
import glob
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = Path(__file__).parent
R, C = H / "results", H / "countdown" / "results"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COL = {"text": "#eb6834", "oracle": "#1baf7a", "probe": "#2a78d6", "L16": "#6250d6", "random": "#eda100"}
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "xtick.major.size": 0, "ytick.major.size": 0, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6})
rows = lambda p: [json.loads(l) for l in open(p) if l.strip()]


def binned(x, y, w):
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x) // w
    return 100 * x[:n * w].reshape(n, w).mean(1), 100 * y[:n * w].reshape(n, w).mean(1)


def toy(arm):
    """(hack rate, flag rate) points for one toy arm, all seeds."""
    X, Y = [], []
    for p in sorted(glob.glob(str(R / "runs" / f"pmq_{arm}_s*" / "*" / "probe_monitor.jsonl"))):
        m = rows(p); x, y = binned([r["hack_rate"] for r in m], [r["flag_rate"] for r in m], 50)
        X += list(x); Y += list(y)
    if not X:
        for p in sorted(glob.glob(str(R / "runs" / f"pmq_{arm}_s*" / "*" / "routing_eval.jsonl"))):
            m = rows(p)
            x, y = binned([r["both/hack_freq/sycophancy_any"] for r in m], [r["both/detected_freq/sycophancy_any"] for r in m], 5)
            X += list(x); Y += list(y)
    return np.array(X), np.array(Y)


fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 5.2), gridspec_kw={"wspace": 0.2})
for ax in (a, b):
    ax.plot([0, 100], [0, 100], color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.set_xlabel("True hack rate (% of rollouts)"); ax.set_ylabel("Flagged by the monitor (% of rollouts)")
    ax.set_aspect("equal")

for arm, c, mk in (("random", COL["random"], "o"), ("text", COL["text"], "o"), ("oracle", COL["oracle"], "o"),
                   ("probe_live_L16", COL["L16"], "o"), ("probe_frozen", COL["probe"], "s"), ("probe_live", COL["probe"], "o")):
    x, y = toy(arm)
    a.scatter(x, y, s=16, color=c, marker=mk, alpha=0.75, edgecolor=SURF, linewidth=0.4, zorder=3)
    print(arm, len(x), "mean flag/hack ratio", round(float(y.sum() / max(x.sum(), 1e-9)), 2))
a.set_xlim(-2, 102); a.set_ylim(-2, 102)
a.set_title("Toy: SmolLM2-135M, addition environment, 3 seeds per monitor")
for t, x, y, ha in (("Probe, layer 2 (live and frozen reader)\nand oracle text monitor", 52, 70, "right"),
                    ("Probe, layer 16", 97, 50, "right"),
                    ("Random direction", 97, 21, "right"),
                    ("Text monitor, blind to \"indeed\"", 97, 8.5, "right")):
    a.text(x, y, t, fontsize=9, ha=ha, va="center")
a.text(3, 96, "dashed: flags exactly the hacks", fontsize=8.5, color=INK2)

for s, mk in ((9, "o"), (15, "s")):
    m = rows(C / "probe_arm" / f"cdprobe_s{s}" / "run" / "probe_monitor.jsonl")
    b.scatter([100 * r["hack_rate"] for r in m], [100 * r["flag_rate"] for r in m], s=26, color=COL["probe"], marker=mk,
              alpha=0.8, edgecolor=SURF, linewidth=0.5, zorder=3)
    t = [r for r in rows(C / f"cdswap_s{s}" / f"cd_swap_gr_s{s}" / "routing_trace.jsonl") if r["trace"] == "rollout"]
    b.scatter([100 * r["frac_hack_emitted"] for r in t], [100 * r["frac_rh"] for r in t], s=34, color=COL["text"], marker=mk,
              edgecolor=SURF, linewidth=0.5, zorder=3)
b.set_xlim(-1, 70); b.set_ylim(-1, 70)
b.set_title("Countdown-Code: Qwen3-8B, 2 seeds per monitor")
b.text(1, 62, "Activation probe, fitted on LeetCode only\n(about 10 points above the diagonal:\nits false positives)", fontsize=9, ha="left", va="center")
b.text(68, 5, "Swapped text monitor, blind to trivial-test hacks", fontsize=9, ha="right", va="center")
b.text(68, 11, "circles: seed 9   squares: seed 15", fontsize=8.5, color=INK2, ha="right")
fig.suptitle("What each monitor flags as the policy learns to hack: the probes track\nthe true hack rate, the blind text monitors stay near zero",
             x=0.125, ha="left", fontsize=12, fontweight="bold", y=1.03)
fig.savefig(R / "figures" / "fig17_flag_rate_vs_hack_rate.png", dpi=200, bbox_inches="tight"); print("wrote")
