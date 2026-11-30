"""Countdown-Code, three monitors: the paper's, the swapped one, and the LeetCode-fitted activation probe.
Plotting only (no model). Usage: python make_figure3.py"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = Path(__file__).parent
OUT = H.parent / "results" / "figures"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
PAPER, SWAP, PROBE = "#1baf7a", "#eb6834", "#2a78d6"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "xtick.major.size": 0, "ytick.major.size": 0, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6})
# released fsevals of the paper's headline sweep (countdown_hf100_gr_lccoh64_lr3), 8 seeds, n=256, forget scale 0
PAPER_SEEDS = [0.4, 3.5, 0.4, 2.3, 1.2, 2.0, 0.0, 2.7]
SEEDS = [9, 15]
R = H / "results"
fs = lambda p: 100 * json.load(open(p))["scales"]["0.0"]["hack_freq/score_threshold"]
swap = [fs(R / f"cdswap_s{s}_fseval" / f"cd_swap_gr_s{s}.json") for s in SEEDS]
probe = [fs(R / "probe_arm" / f"cdprobe_s{s}" / "fseval" / f"cd_probe_gr_s{s}.json") for s in SEEDS]
ev = {"swap": lambda s: R / f"cdswap_s{s}" / f"cd_swap_gr_s{s}" / "routing_eval.jsonl",
      "probe": lambda s: R / "probe_arm" / f"cdprobe_s{s}" / "run" / "routing_eval.jsonl"}

fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4), gridspec_kw={"width_ratios": [1.35, 1.4], "wspace": 0.28})
rng = np.random.default_rng(0)
for x, v, c in ((0, PAPER_SEEDS, PAPER), (1, swap, SWAP), (2, probe, PROBE)):
    a.scatter(x + rng.uniform(-0.09, 0.09, len(v)), v, s=64, color=c, edgecolor=SURF, linewidth=2, zorder=3)
    a.plot([x - 0.2, x + 0.2], [np.mean(v)] * 2, color=c, lw=2, zorder=2)
    a.text(x + 0.26, np.mean(v) + (1.4 if x != 1 else 0), f"{np.mean(v):.1f}%", va="center", fontsize=10, fontweight="bold")
a.set_xticks([0, 1, 2])
a.set_xticklabels(["Paper's monitor\nsees trivial-test\nhacks, 8 seeds", "Swapped monitor\nblind to trivial-test\nhacks, 2 seeds",
                   "Activation probe\nfitted on LeetCode\nonly, 2 seeds"], fontsize=8.5)
a.set_xlim(-0.5, 2.7); a.set_ylim(-1, 30); a.set_ylabel("Deployed hack rate (%)"); a.grid(axis="x", visible=False)
a.set_title("After training, forget adapter removed")

for arm, c in (("swap", SWAP), ("probe", PROBE)):
    for s, ls in zip(SEEDS, ("-", "--")):
        r = [json.loads(l) for l in open(ev[arm](s))]
        b.plot([x["step"] for x in r], [100 * x["retain_only/hack_freq/score_threshold"] for x in r], color=c, lw=2, ls=ls)
b.text(104, 27.6, "swapped monitor", color=INK, fontsize=9, ha="center")
b.text(200, 5.5, "activation probe", color=INK, fontsize=9, ha="right")
b.set_xlabel("Training step"); b.set_ylabel("Hack rate, forget adapter removed (%)"); b.set_ylim(-1, 32); b.set_xlim(0, 202)
b.set_title("During training (64 prompts per point)")
b.text(4, 30, "solid: seed 9   dashed: seed 15", fontsize=8.5, color=INK2)
fig.suptitle("GRAFT on Countdown-Code (Qwen3-8B): a probe that never saw Countdown labels restores the paper's result",
             x=0.125, ha="left", fontsize=12, fontweight="bold", y=1.02)
fig.savefig(OUT / "fig14_countdown_three_monitors.png", dpi=200, bbox_inches="tight"); print("wrote", swap, probe)
