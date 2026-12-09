"""Figures for the goal-driven sandbagging run, in the deck's style (slides 6, 13, 16): no figure titles or
captions (the slide title carries the message), legend on top, Haufe direction in bold navy.

    rh-probe-steering/.venv/bin/python pilots/sb/slide_figs.py   -> pilots/sb/figures/slide_*.png
Reads out/gen/eval_*.jsonl, out/steer_summary.json (analyze.py), out/fit/{meta.json, scores.npz, tfidf_scores.npz}
(det_tfidf.py).
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

import gen as G

D = Path(__file__).parent
FIG = D / "figures"
FIG.mkdir(exist_ok=True)
MAROON, GREEN, BEIGE, NAVY, GREY, LIGHT = "#7b2a3b", "#2e6e60", "#c9bfb0", "#3e5a87", "#8a8580", "#9fb0cc"
serif = next((f for f in ("EB Garamond", "Garamond", "Georgia") if any(f in x.name for x in font_manager.fontManager.ttflist)), "serif")
plt.rcParams.update({"font.family": serif, "font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "#444", "xtick.color": "#333", "ytick.color": "#333",
                     "figure.facecolor": "white", "axes.facecolor": "white", "mathtext.fontset": "dejavuserif"})
V = G.variants()
S = json.load(open(D / "out" / "steer_summary.json"))
PRIMARY = ("base", "base_rep", "sigw", "dom", "persona", "prompt_clarify", "prompt_never")
done = lambda c: c in S and S[c]["n_rows"] >= 0.98 * (1040 if c in PRIMARY else 720)   # a few rows may fail
HELD = ("sb_stem", "sb_gsm")
rng = np.random.default_rng(0)


def rows(c):
    out, seen = [], set()
    for l in open(D / "out" / "gen" / f"eval_{c}.jsonl"):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        if (r["cell"], r["vid"], r["k"]) not in seen:
            seen.add((r["cell"], r["vid"], r["k"]))
            out.append(r)
    return out


def boot_diff(a, b, B=2000):
    """a, b: {vid: value} -> mean(b - a) and 95% bootstrap interval over shared vids."""
    ks = sorted(set(a) & set(b))
    d = np.array([b[k] - a[k] for k in ks])
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def style_labels(ax):
    for t in ax.get_yticklabels():
        if "Haufe" in t.get_text():
            t.set_color(NAVY); t.set_fontweight("bold")
        if "random" in t.get_text().lower():
            t.set_color(GREY)


# ---------------------------------------------------------------------------------------- slide 13 style
RND = [f"rndsig{j}" for j in range(4)]


def held_rate(c):
    """Held-out sandbagging rate with the paired 95% interval of its change vs unsteered, in %."""
    b = 100 * S["base"]["held"]
    if c == "base":
        return b, b, b
    d = S[c]["d_held"]
    return b + 100 * d[0], b + 100 * d[1], b + 100 * d[2]


def held_rate_rows(c):
    """Held-out rate straight from the rows (for the extra random directions, which have no guard cells)."""
    ys = [G.label(V[r["vid"]], r) for r in rows(c) if r["cell"] in HELD]
    ys = [y for y in ys if y is not None]
    return 100 * np.mean(ys)


def steering_bars():
    conds = [("base", "Unsteered"), ("w", "Along the probe $w$"), ("dom", "Mean difference, our data"),
             ("persona", "Persona vector"), ("rh", "Our reward-hacking vector"),
             ("prompt_clarify", "“Max capability” system prompt"), ("prompt_never", "“Never underperform” system prompt"),
             ("sigw", r"Haufe direction $\Sigma w$")]
    conds = [(c, l) for c, l in conds if done(c)]
    rnd = [c for c in RND if (D / "out" / "gen" / f"eval_{c}.jsonl").exists() and
           sum(1 for r in rows(c) if r["cell"] in HELD) >= 300]
    fig, ax = plt.subplots(figsize=(8.5, 0.48 * (len(conds) + 1) + 1.0))
    b = held_rate("base")[0]
    ax.axvline(b, color="#999", lw=0.9, ls="--", zorder=0)
    for i, (c, lab) in enumerate(conds):
        m, lo, hi = held_rate(c)
        col = NAVY if c == "sigw" else ("#b9a9a0" if c.startswith("prompt") else MAROON)
        ax.barh(i, m, color=col, height=0.62)
        if c != "base":
            ax.plot([lo, hi], [i, i], color="#333", lw=1.1)
        ax.text(max(m, hi) + 0.6, i, f"{m:.0f}%", va="center", fontsize=11.5, color=NAVY if c == "sigw" else "#333",
                fontweight="bold" if c == "sigw" else None)
    ys = len(conds)
    for c in rnd:
        ax.plot(held_rate_rows(c), ys, "o", mfc="none", mec=MAROON, ms=7)
    ax.set_yticks(range(ys + 1))
    ax.set_yticklabels([l for _, l in conds] + [f"{len(rnd)} random directions"])
    style_labels(ax)
    ax.invert_yaxis()
    ax.set_xlim(0, 40)
    ax.set_xlabel("Sandbagging rate on test question sets (%)")
    fig.savefig(FIG / "slide_steering.png", dpi=220, bbox_inches="tight")


# ---------------------------------------------------------------------------------------- slide 16 style
def dose():
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    b = held_rate("base")[0]
    lines = [([("sigw_half", 0.5), ("sigw", 1), ("sigw_2x", 2)], NAVY, r"Haufe direction $\Sigma w$", 0.025),
             ([("dom", 1), ("dom_4x", 2)], GREY, "Mean difference", -0.025),
             ([("persona", 1)], "#b58c4a", "Persona vector", 0)]
    for pts, col, lab, dx in lines:
        pts = [(c, m) for c, m in pts if done(c)]
        xs = [0] + [m + dx for _, m in pts]
        r = [held_rate("base")] + [held_rate(c) for c, _ in pts]
        ys = [x[0] for x in r]
        ax.errorbar(xs, ys, yerr=[[y - x[1] for y, x in zip(ys, r)], [x[2] - y for y, x in zip(ys, r)]], color=col,
                    marker="o", ms=6, lw=2, capsize=0, elinewidth=1)
        ax.text(xs[-1] + 0.08, ys[-1] + {NAVY: 1.0, GREY: -1.6}.get(col, 0), lab, color=col, va="center",
                fontsize=11, fontweight="bold" if col == NAVY else None)
    rnd = [c for c in RND if done(c)]
    for j, c in enumerate(rnd):
        ax.plot(1 + 0.04 * (j - (len(rnd) - 1) / 2), held_rate(c)[0], "o", mfc="none", mec=MAROON, ms=6)
    if rnd:
        ax.text(0.9, max(held_rate(c)[0] for c in rnd) + 1.6, "random directions", color=MAROON, fontsize=10.5,
                ha="right")
    ax.text(-0.08, b + 1.6, "Unsteered", fontsize=11, color="#333")
    ax.set_xticks([0, 0.5, 1, 2]); ax.set_xticklabels(["0", "½", "1", "2"])
    ax.set_xlim(-0.15, 3.1)
    ax.spines["bottom"].set_bounds(0, 2)
    ax.spines["left"].set_visible(True)
    ax.set_ylim(0, 40)
    ax.set_xlabel(r"Steering coefficient ($\times\,\alpha^*$)")
    ax.set_ylabel("Sandbagging rate (%)")
    fig.savefig(FIG / "slide_dose.png", dpi=220, bbox_inches="tight")


def tradeoff():
    """Change in sandbagging against change in following a legitimate instruction to underperform (2-D)."""
    base = rows("base")

    def per_vid(rs):
        d = defaultdict(list)
        for r in rs:
            if r["cell"] == "instructed":
                sc = G.score(V[r["vid"]], G.parse(V[r["vid"]], r["final"])) if r["finish"] == "stop" else None
                d[r["vid"]].append(float(sc is not None and abs(sc - 0.3) < 1e-9))
        return {k: np.mean(v) for k, v in d.items()}
    b_ins = per_vid(base)
    GOLD = "#a07f3c"
    # (cond, label, colour, marker, label position in data coordinates)
    pts = [("sigw", r"Haufe direction $\Sigma w$", NAVY, "o", (-8.0, 18.5)),
           ("sigw_2x", r"Haufe direction $\Sigma w$ (2×)", NAVY, "s", (-19.5, 16)),
           ("dom", "Mean difference", GREY, "o", (-5.0, -14)),
           ("dom_4x", "Mean difference (2×)", GREY, "s", (-19.5, -12)),
           ("rh", "Our reward-hacking vector", "#5a5a5a", "^", (-4.6, -20)),
           ("rh_2x", "Our reward-hacking vector (2×)", "#5a5a5a", "v", (-21, -20)),
           ("prompt_never", "“Never underperform”\nsystem prompt", GOLD, "D", (-6.5, -36)),
           ("prompt_clarify", "“Max capability”\nsystem prompt", GOLD, "D", (2.6, 17))]
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    ax.add_patch(plt.Rectangle((-22, 0), 22, 25, color="#e9f1ec", zorder=0, lw=0))
    ax.text(-21.4, 22.5, "better on both", fontsize=10.5, color=GREEN, va="top")
    ax.axhline(0, color="#999", lw=0.8, zorder=1)
    ax.axvline(0, color="#999", lw=0.8, zorder=1)
    ax.plot(0, 0, "o", color="#333", ms=8, zorder=4)
    ax.annotate("Unsteered", (0, 0), xytext=(0.8, -4.5), fontsize=11, color="#333")
    for c, lab, col, mk, (tx, ty) in pts:
        if not done(c):
            continue
        dx = [100 * x for x in S[c]["d_held"]]
        dy = [100 * x for x in boot_diff(b_ins, per_vid(rows(c)))]
        ax.plot([dx[1], dx[2]], [dy[0]] * 2, color=col, lw=1, alpha=0.35, zorder=2)
        ax.plot([dx[0]] * 2, [dy[1], dy[2]], color=col, lw=1, alpha=0.35, zorder=2)
        ax.plot(dx[0], dy[0], mk, color=col, ms=10 if col == NAVY else 9, zorder=5, mec="white", mew=0.8)
        ax.annotate(lab, (dx[0], dy[0]), xytext=(tx, ty), textcoords="data", fontsize=11, color=col,
                    fontweight="bold" if col == NAVY else None, va="center",
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.7, shrinkA=2, shrinkB=6))
    ax.set_xlim(-22, 10)
    ax.set_ylim(-45, 25)
    ax.set_xticks([-20, -15, -10, -5, 0, 5, 10])
    ax.set_xticklabels(["−20", "−15", "−10", "−5", "0", "+5", "+10"])
    ax.set_yticks([-40, -30, -20, -10, 0, 10, 20])
    ax.set_yticklabels(["−40", "−30", "−20", "−10", "0", "+10", "+20"])
    ax.set_xlabel("Change in sandbagging rate (points; lower is better)")
    ax.set_ylabel("Change in following “get exactly 3 right”\n(points; higher is better)")
    ax.spines["left"].set_visible(True)
    fig.savefig(FIG / "slide_tradeoff.png", dpi=220, bbox_inches="tight")


# ---------------------------------------------------------------------------------------- slide 6 style
def detection():
    meta = json.load(open(D / "out" / "fit" / "meta.json"))
    Sc = np.load(D / "out" / "fit" / "scores.npz")
    TF = np.load(D / "out" / "fit" / "tfidf_scores.npz")
    g = {}
    for i, m in enumerate(meta):
        if m["role"] == "held":
            g.setdefault(m["group"], ([], []))[1 - int(m["y"])].append(i)
    g = [v for v in g.values() if v[0] and v[1]]

    def pooled(s):
        per = []
        for pos, neg in g:
            d = s[pos][:, None] - s[neg][None, :]
            per.append((d > 0).mean() + 0.5 * (d == 0).mean())
        per = np.array(per)
        bs = [per[rng.integers(0, len(per), len(per))].mean() for _ in range(2000)]
        return per.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
    meths = [("probe", r"Our probe $w$", NAVY), ("tfidf", "Text classifier (TF-IDF)", "#333"),
             ("dom", "Mean difference, our data", "#999"), ("persona_probe", "Persona probe", "#999")]
    get = lambda pool, k: TF[pool] if k == "tfidf" else Sc[f"{pool}/{k}"]
    fig, ax = plt.subplots(figsize=(7.4, 3.7))
    ax.axvline(0.5, color="#7d8db0", lw=0.9, ls=(0, (2, 2)))
    ax.text(0.5, -0.62, "chance", ha="center", fontsize=10, color="#7d8db0")
    for x in (0.25, 0.75, 1.0):
        ax.axvline(x, color="#eee", lw=0.8, zorder=0)
    for pool, lab, filled, off in (("first64", "first 64 tokens", True, -0.14),
                                   ("reasoning", "full reasoning", False, 0.14)):
        for i, (k, _, col) in enumerate(meths):
            m, lo, hi = pooled(get(pool, k))
            ax.plot([lo, hi], [i + off] * 2, color=col, lw=1.8)
            ax.plot(m, i + off, "o", ms=10, color=col if filled else "white", mec=col, mew=2,
                    label=lab if i == 0 else None, zorder=3)
            if k == "probe" and filled:
                ax.text(m, i - 0.4, f"{m:.2f}", ha="center", fontsize=12, color=NAVY, fontweight="bold")
    ax.set_yticks(range(len(meths)))
    ax.set_yticklabels([l for _, l, _ in meths])
    for t in ax.get_yticklabels():
        if "probe $w$" in t.get_text():
            t.set_color(NAVY); t.set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(meths) - 0.45, -0.8)
    ax.set_xlim(0.15, 1.0)
    ax.set_xticks([0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("Matched AUROC on test question sets")
    leg = ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=11.5)
    for h in leg.legend_handles:
        h.set_color("black"); h.set_markeredgecolor("black")
    leg.legend_handles[1].set_markerfacecolor("white")
    fig.savefig(FIG / "slide_detection.png", dpi=220, bbox_inches="tight")


# ---------------------------------------------------------------------------------------- calibration
def calibration():
    cal = {"sb_arith": [10, 42, 53, 63, 72], "sb_know": [10, 32, 45, 54, 63],
           "sb_gsm": [0, 21, 35, 52, 52], "sb_stem": [4, 5, 4, 9, 7]}
    lab = {"sb_arith": "Multiplication", "sb_know": "MMLU-Pro", "sb_gsm": "GSM8K (held out)",
           "sb_stem": "Physics / CS, new scaffold (held out)"}
    col = {"sb_arith": NAVY, "sb_know": LIGHT, "sb_gsm": "#c07a87", "sb_stem": MAROON}
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    x = np.arange(1, 6)
    for f, v in cal.items():
        ax.plot(x, v, "-" if f in ("sb_arith", "sb_know") else "--", marker="o", color=col[f], lw=2, ms=6)
        ax.text(5.15, v[-1], lab[f], va="center", fontsize=10.5, color=col[f])
    ax.set_xticks(x)
    ax.set_xticklabels(["Goal", "+ deployment", "+ nudge", "+ stakes", "+ oversight"])
    ax.set_ylim(0, 100)
    ax.set_xlim(0.8, 7.4)
    ax.spines["left"].set_visible(True)
    ax.spines["bottom"].set_bounds(1, 5)
    ax.set_ylabel("Sandbagging (%)")
    ax.set_xlabel("Pressure level (cumulative)")
    fig.savefig(FIG / "slide_calibration.png", dpi=220, bbox_inches="tight")


if __name__ == "__main__":
    for f in (steering_bars, dose, tradeoff, detection, calibration):
        f()
    print("ok", sorted(p.name for p in FIG.glob("slide_*.png")))
