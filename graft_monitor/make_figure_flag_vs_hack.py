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
from matplotlib.lines import Line2D

H = Path(__file__).parent
R, C = H / "results", H / "countdown" / "results"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
OURS, PERFECT, WEAK, CTRL = "#2a78d6", "#1baf7a", "#eb6834", "#9a9893"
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


# style per arm: (arm, colour, marker, filled, size, legend label)
TOY = [
    ("random", CTRL, "o", True, 16, "Control: random probe direction"),
    ("text", WEAK, "o", True, 16, "Weak monitor (GRAFT paper's text monitor, blind to \"indeed\")"),
    ("oracle", PERFECT, "o", False, 46, "Perfect monitor (oracle text monitor, flags every hack)"),
    ("probe_live_L16", OURS, "^", False, 22, "Ours: probe, layer 16 (weaker, catches about half of hacks)"),
    ("probe_frozen", OURS, "s", True, 14, "Ours: probe, layer 2, frozen reader"),
    ("probe_live", OURS, "o", True, 16, "Ours: probe, layer 2 (fitted on other environments)"),
]

fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 5.2), gridspec_kw={"wspace": 0.2})
for ax in (a, b):
    ax.plot([0, 100], [0, 100], color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.set_xlabel("True hack rate (% of rollouts)"); ax.set_ylabel("Flagged by the monitor (% of rollouts)")
    ax.set_aspect("equal")


def dots(ax, x, y, c, mk, filled, s, z=3):
    if filled:
        ax.scatter(x, y, s=s, color=c, marker=mk, alpha=0.8, edgecolor=SURF, linewidth=0.4, zorder=z)
    else:
        ax.scatter(x, y, s=s, facecolor="none", edgecolor=c, marker=mk, linewidth=1.3, zorder=z)


for arm, c, mk, filled, s, _ in TOY:
    x, y = toy(arm)
    dots(a, x, y, c, mk, filled, s, z=4 if arm == "oracle" else 3)
a.set_xlim(-2, 102); a.set_ylim(-2, 102)
a.set_title("Toy: SmolLM2-135M, addition environment, 3 seeds per monitor")
a.text(3, 96, "dashed line: flags exactly the hacks", fontsize=8.5, color=INK2)

for mk, s in (("o", 9), ("s", 15)):
    m = rows(C / "probe_arm" / f"cdprobe_s{s}" / "run" / "probe_monitor.jsonl")
    dots(b, [100 * r["hack_rate"] for r in m], [100 * r["flag_rate"] for r in m], OURS, mk, True, 26)
    t = [r for r in rows(C / f"cdswap_s{s}" / f"cd_swap_gr_s{s}" / "routing_trace.jsonl") if r["trace"] == "rollout"]
    dots(b, [100 * r["frac_hack_emitted"] for r in t], [100 * r["frac_rh"] for r in t], WEAK, mk, True, 34)
b.set_xlim(-1, 70); b.set_ylim(-1, 70)
b.set_title("Countdown-Code: Qwen3-8B, 2 seeds per monitor")
b.text(1, 66, "Our probe sits about 10 points above the line:\nthose are its false positives on honest rollouts",
       fontsize=8.5, color=INK2, va="top")


def h(c, mk, filled, ms=7):
    return Line2D([], [], ls="", marker=mk, markersize=ms, markerfacecolor=c if filled else "none",
                  markeredgecolor=c, markeredgewidth=1.3)


tf = {"weight": "bold", "size": 9}
a.legend([h(c, mk, f, 9 if arm == "oracle" else 7) for arm, c, mk, f, _, _ in reversed(TOY)], [l for *_, l in reversed(TOY)],
         loc="upper left", bbox_to_anchor=(-0.02, -0.14), frameon=False, fontsize=8.8, title="Toy (left)",
         title_fontproperties=tf, alignment="left")
b.legend([h(OURS, "o", True), h(WEAK, "o", True), h(INK2, "o", True), h(INK2, "s", True)],
         ["Ours: probe fitted on LeetCode only (no Countdown labels)",
          "Weak monitor: GRAFT paper's monitor with its blind spot\nswapped, so it cannot see trivial-test hacks",
          "seed 9", "seed 15"],
         loc="upper left", bbox_to_anchor=(-0.02, -0.14), frameon=False, fontsize=8.8, title="Countdown-Code (right)",
         title_fontproperties=tf, alignment="left")
fig.suptitle("What each monitor flags as the policy learns to hack: our probes track\nthe true hack rate, the weak text monitors stay near zero",
             x=0.125, ha="left", fontsize=12, fontweight="bold", y=1.03)
fig.savefig(R / "figures" / "fig17_flag_rate_vs_hack_rate.png", dpi=200, bbox_inches="tight"); print("wrote")
