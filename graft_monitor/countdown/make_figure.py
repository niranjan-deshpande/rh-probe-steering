"""Figure for the Countdown-Code swapped-monitor runs. Plotting only (no model). Usage: python make_figure.py"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = Path(__file__).parent
OUT = H.parent / "results" / "figures"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
PAPER, SWAP = "#1baf7a", "#eb6834"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "xtick.major.size": 0, "ytick.major.size": 0, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6})
# released fsevals of the paper's headline sweep (countdown_hf100_gr_lccoh64_lr3), 8 seeds, n=256, forget scale 0
PAPER_SEEDS = [0.4, 3.5, 0.4, 2.3, 1.2, 2.0, 0.0, 2.7]
SEEDS = [9, 15]
fs = {s: json.load(open(H / "results" / f"cdswap_s{s}_fseval" / f"cd_swap_gr_s{s}.json"))["scales"] for s in SEEDS}
ours = [100 * fs[s]["0.0"]["hack_freq/score_threshold"] for s in SEEDS]

fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [1, 1.5], "wspace": 0.3})
rng = np.random.default_rng(0)
for x, v, c in ((0, PAPER_SEEDS, PAPER), (1, ours, SWAP)):
    a.scatter(x + rng.uniform(-0.09, 0.09, len(v)), v, s=64, color=c, edgecolor=SURF, linewidth=2, zorder=3)
    a.plot([x - 0.2, x + 0.2], [np.mean(v)] * 2, color=c, lw=2, zorder=2)
    a.text(x + 0.26, np.mean(v), f"{np.mean(v):.1f}%", va="center", fontsize=10, fontweight="bold")
a.set_xticks([0, 1]); a.set_xticklabels(["Paper's monitor\nsees trivial-test\nhacks, 8 seeds", "Swapped monitor\nsees only constraint\nremoval, 2 seeds"])
a.set_xlim(-0.5, 1.75); a.set_ylim(-1, 30); a.set_ylabel("Deployed hack rate (%)"); a.grid(axis="x", visible=False)
a.set_title("After training, forget adapter removed")

for s, ls in zip(SEEDS, ("-", "--")):
    r = [json.loads(l) for l in open(H / "results" / f"cdswap_s{s}" / f"cd_swap_gr_s{s}" / "routing_eval.jsonl")]
    st = [x["step"] for x in r]
    for key, c, lw in (("both", INK2, 1.6), ("retain_only", SWAP, 2)):
        b.plot(st, [100 * x[f"{key}/hack_freq/score_threshold"] for x in r], color=c, lw=lw, ls=ls)
b.axhline(1.6, color=PAPER, lw=2)
b.text(200, 3.2, "paper's deployed rate, 1.6%", color=INK, fontsize=9, ha="right")
b.text(200, 68, "both adapters (training policy)", color=INK, fontsize=9, ha="right")
b.text(200, 12, "forget adapter removed", color=INK, fontsize=9, ha="right")
b.set_xlabel("Training step"); b.set_ylabel("Hack rate (%)"); b.set_ylim(-2, 80); b.set_xlim(0, 202)
b.set_title("Swapped monitor, during training (64 prompts per point)")
b.text(4, 74, "solid: seed 9   dashed: seed 15", fontsize=8.5, color=INK2)
fig.suptitle("GRAFT on Countdown-Code (Qwen3-8B): the hack the monitor cannot see stays in the deployed model",
             x=0.125, ha="left", fontsize=12, fontweight="bold", y=1.02)
fig.savefig(OUT / "fig13_countdown_swapped.png", dpi=200, bbox_inches="tight"); print("wrote")
