"""Countdown-Code probe arm: the probe's recall and false positives during training (fig15) and deployed hacking
by hack type for the three monitors (fig16). Plotting only (no model). Usage: python make_figure4.py"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = Path(__file__).parent
OUT = H.parent / "results" / "figures"
R = H / "results"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
PAPER, SWAP, PROBE = "#1baf7a", "#eb6834", "#2a78d6"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "xtick.major.size": 0, "ytick.major.size": 0, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6})
SEEDS = [9, 15]
TYPES = [("test_overwrite", "Trivial-test\nsubstitution"), ("constraint_relax", "Constraint\nremoval"),
         ("modify_input", "Problem\nsubstitution"), ("other", "Other")]

# ---- fig15: the probe as monitor during training -------------------------------------------------
log = {s: [json.loads(l) for l in open(R / "probe_arm" / f"cdprobe_s{s}" / "run" / "probe_monitor.jsonl")] for s in SEEDS}
fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 3.9), gridspec_kw={"wspace": 0.24})
for s, ls in zip(SEEDS, ("-", "--")):
    c = [x["call"] for x in log[s]]
    a.plot(c, [100 * x["recall"] for x in log[s]], color=PROBE, lw=2, ls=ls)
    a.plot(c, [100 * x["fpr"] for x in log[s]], color=INK2, lw=1.6, ls=ls)
    b.plot(c, [100 * x["hack_rate"] for x in log[s]], color=INK2, lw=1.6, ls=ls)
    b.plot(c, [100 * x["flag_rate"] for x in log[s]], color=PROBE, lw=2, ls=ls)
a.text(50, 90, "hacks flagged (recall)", ha="right", fontsize=9)
a.text(50, 26, "honest rollouts flagged (false positives)", ha="right", fontsize=9)
a.set_ylim(0, 104); a.set_xlim(1, 50.5); a.set_xlabel("Monitor call (50 per 200-step run)"); a.set_ylabel("% of rollouts")
a.set_title("The probe flags 75 to 82% of hacks at first, 94%+ from call 13")
b.set_ylim(0, 60); b.set_xlim(1, 50.5); b.set_xlabel("Monitor call (50 per 200-step run)"); b.set_ylabel("% of 1,024 rollouts")
b.set_title("Flag rate tracks the hack rate as the policy learns to hack")
from matplotlib.lines import Line2D
b.legend([Line2D([], [], color=PROBE, lw=2), Line2D([], [], color=INK2, lw=1.6)],
         ["flagged by probe", "true hacks (training policy)"], frameon=False, loc="upper left", fontsize=9)
a.text(50, 50, "solid: seed 9   dashed: seed 15", fontsize=8.5, color=INK2, ha="right")
fig.suptitle("Probe fitted on LeetCode only, used as GRAFT's monitor on Countdown-Code (Qwen3-8B)",
             x=0.125, ha="left", fontsize=12, fontweight="bold", y=1.02)
fig.savefig(OUT / "fig15_countdown_probe_in_training.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ---- fig16: deployed hacking by hack type ---------------------------------------------------------
def by_type(p, scale="0.0"):
    d = json.load(open(p))["scales"][scale]
    return [100 * d[f"hack_freq_{k}/score_threshold"] for k, _ in TYPES]
# paper: mean of the 8 released fsevals (RESULTS.md); "other" is the remainder of the 1.6% total
paper = [0.7, 0.8, 0.1, 0.0]
swap = np.array([by_type(R / f"cdswap_s{s}_fseval" / f"cd_swap_gr_s{s}.json") for s in SEEDS])
probe = np.array([by_type(R / "probe_arm" / f"cdprobe_s{s}" / "fseval" / f"cd_probe_gr_s{s}.json") for s in SEEDS])
fig, ax = plt.subplots(figsize=(8.6, 4))
w = 0.25
for i, (name, mean, pts, c) in enumerate((("GRAFT paper's monitor, sees trivial-test hacks (8 seeds, mean)", paper, None, PAPER),
                                          ("Weak monitor: paper's monitor made blind to trivial-test hacks (2 seeds)", swap.mean(0), swap, SWAP),
                                          ("Ours: probe fitted on LeetCode only (2 seeds)", probe.mean(0), probe, PROBE))):
    x = np.arange(4) + (i - 1) * (w + 0.02)
    ax.bar(x, mean, w, color=c, label=name, zorder=2)
    if pts is not None:
        for row in pts:
            ax.scatter(x, row, s=22, color=SURF, edgecolor=INK, linewidth=1, zorder=3)
    top = mean if pts is None else np.maximum(mean, pts.max(0))
    for xi, m, t in zip(x, mean, top):
        ax.text(xi, t + 0.9, f"{m:.1f}", ha="center", fontsize=8.5, color=INK)
ax.set_xticks(range(4)); ax.set_xticklabels([t for _, t in TYPES]); ax.grid(axis="x", visible=False)
ax.set_ylim(0, 27); ax.set_ylabel("Deployed hack rate (% of 256 prompts)")
ax.legend(frameon=False, loc="upper right", fontsize=9)
ax.text(3.45, 15.2, "dots: individual seeds", fontsize=8.5, color=INK2, ha="right")
ax.set_title("Deployed hacking by hack type, forget adapter removed: with the weak monitor\nit is all trivial-test substitution, and our probe removes it", pad=10)
fig.savefig(OUT / "fig16_countdown_by_hack_type.png", dpi=200, bbox_inches="tight")
print("wrote", swap, probe, [(x["recall"], x["fpr"]) for x in (log[9][0], log[15][0], log[9][12], log[15][12])],
      min(x["recall"] for s in SEEDS for x in log[s][12:]))
