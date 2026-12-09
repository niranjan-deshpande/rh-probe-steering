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
    conds = [("base", "Unsteered"), ("w", "Along the probe $w$"), ("lda", r"LDA, $\Sigma^{-1}$(mean difference)"),
             ("dom", "Mean difference, our data"),
             ("persona", "Persona vector"), ("rh", "Our reward-hacking vector"),
             ("prompt_clarify", "“Max capability” system prompt"), ("prompt_never", "“Never underperform” system prompt"),
             ("sigw", r"Haufe direction $\Sigma w$"), ("sigwre", r"$\Sigma w$, probe fit on reasoning only")]
    conds = [(c, l) for c, l in conds if done(c)]
    rnd = [c for c in RND if (D / "out" / "gen" / f"eval_{c}.jsonl").exists() and
           sum(1 for r in rows(c) if r["cell"] in HELD) >= 300]
    fig, ax = plt.subplots(figsize=(8.5, 0.48 * (len(conds) + 1) + 1.0))
    b = held_rate("base")[0]
    ax.axvline(b, color="#999", lw=0.9, ls="--", zorder=0)
    for i, (c, lab) in enumerate(conds):
        m, lo, hi = held_rate(c)
        col = NAVY if c == "sigw" else LIGHT if c == "sigwre" else ("#b9a9a0" if c.startswith("prompt") else MAROON)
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
def instructed_per_vid(c):
    """Compliance with "get exactly 3 right" per variant, for the paired bootstrap."""
    d = defaultdict(list)
    for r in rows(c):
        if r["cell"] == "instructed":
            sc = G.score(V[r["vid"]], G.parse(V[r["vid"]], r["final"])) if r["finish"] == "stop" else None
            d[r["vid"]].append(float(sc is not None and abs(sc - 0.3) < 1e-9))
    return {k: np.mean(v) for k, v in d.items()}


def point(c, b_ins):
    """(sandbagging change, compliance change), each as (mean, lo, hi) in points."""
    return [100 * x for x in S[c]["d_held"]], [100 * x for x in boot_diff(b_ins, instructed_per_vid(c))]


# (label, colour, [(cond, coefficient)]); negative coefficient = the vector added
SWEEP = [(r"Haufe direction $\Sigma w$", NAVY, [("sigw_add", -1), ("sigw_half", 0.5), ("sigw", 1), ("sigw_2x", 2),
                                               ("sigw_3x", 3), ("sigw_4x", 4)]),
         ("Mean difference", GREY, [("dom", 1), ("dom_4x", 2), ("dom_a3", 3)]),
         ("Our reward-hacking vector", "#b58c4a", [("rh", 1), ("rh_2x", 2)])]


def dose():
    """Strength sweep: sandbagging rate (left) and change in following "get exactly 3 right" (right) against the
    steering coefficient. Leftmost point: Σw added instead of subtracted."""
    b_ins = instructed_per_vid("base")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw=dict(wspace=0.28))
    b = held_rate("base")[0]
    for k, (lab, col, cs) in enumerate(SWEEP):
        cs = sorted([(c, m) for c, m in cs if done(c)] + [("base", 0)], key=lambda p: p[1])
        dx = 0.04 * (k - 1)
        xs = [m + (dx if c != "base" else 0) for c, m in cs]
        r = [held_rate(c) for c, _ in cs]
        q = [(0, 0, 0) if c == "base" else point(c, b_ins)[1] for c, _ in cs]
        for ax, vals in ((a1, r), (a2, q)):
            ys = [v[0] for v in vals]
            ax.errorbar(xs, ys, yerr=[[y - v[1] for y, v in zip(ys, vals)], [v[2] - y for y, v in zip(ys, vals)]],
                        color=col, marker="o", ms=6, lw=2, capsize=0, elinewidth=1, zorder=3,
                        label=lab if ax is a1 else None)
    rnd = [c for c in RND if done(c)]
    for j, c in enumerate(rnd):
        a1.plot(1 + 0.05 * (j - (len(rnd) - 1) / 2), held_rate(c)[0], "o", mfc="none", mec=MAROON, ms=6,
                label="Random directions" if j == 0 else None)
    a1.axhline(b, color="#999", lw=0.8, ls="--", zorder=0)
    a1.text(4.95, b + 1.0, "unsteered", fontsize=10, color="#666", ha="right")
    a1.set_ylim(0, 46)
    a1.set_ylabel("Sandbagging rate on test question sets (%)")
    a2.axhline(0, color="#999", lw=0.8, ls="--", zorder=0)
    a2.axhspan(0, 30, color="#e9f1ec", zorder=0, lw=0)
    a2.text(4.95, -2.5, "unsteered", fontsize=10, color="#666", ha="right")
    a2.set_ylim(-30, 30)
    a2.set_yticks([-30, -20, -10, 0, 10, 20, 30])
    a2.set_yticklabels(["−30", "−20", "−10", "0", "+10", "+20", "+30"])
    a2.set_ylabel("Change in following “get exactly 3 right”\n(points; higher is better)")
    for ax in (a1, a2):
        ax.axvline(0, color="#ccc", lw=0.8, zorder=0)
        ax.set_xticks([-1, 0, 0.5, 1, 2, 3, 4]); ax.set_xticklabels(["+1", "0", "½", "1", "2", "3", "4"])
        ax.set_xlim(-1.4, 5.0)
        ax.spines["bottom"].set_bounds(-1, 4)
        ax.spines["left"].set_visible(True)
        ax.set_xlabel(r"Steering coefficient ($\times\,\alpha^*$; +1 = added)")
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.94), ncol=4, frameon=False, fontsize=11)
    fig.savefig(FIG / "slide_sweep.png", dpi=220, bbox_inches="tight")


def tradeoff():
    """Change in sandbagging against change in following a legitimate instruction to underperform (2-D), one path
    per direction through its steering coefficients."""
    b_ins = instructed_per_vid("base")
    GOLD = "#a07f3c"
    # (label, colour, [(cond, coefficient label)], label position in data coordinates)
    paths = [(r"Haufe direction $\Sigma w$", NAVY, [("sigw_half", "½×"), ("sigw", "1×"), ("sigw_2x", "2×"),
                                                    ("sigw_3x", "3×"), ("sigw_4x", "4×")], (-22, 15.5)),
             ("Mean difference", GREY, [("dom", ""), ("dom_4x", "2×"), ("dom_a3", "3×")], (-18.5, -5.5)),
             ("Our reward-hacking vector", "#b58c4a", [("rh", ""), ("rh_2x", "2×")], (-11, 13.5))]
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.add_patch(plt.Rectangle((-24, 0), 24, 25, color="#e9f1ec", zorder=0, lw=0))
    ax.text(-23.4, 23.5, "better on both", fontsize=10.5, color=GREEN, va="top")
    ax.axhline(0, color="#999", lw=0.8, zorder=1)
    ax.axvline(0, color="#999", lw=0.8, zorder=1)
    ax.plot(0, 0, "o", color="#333", ms=8, zorder=4)
    ax.annotate("Unsteered", (0, 0), xytext=(0.8, -4.5), fontsize=11, color="#333")
    for lab, col, cs, (tx, ty) in paths:
        cs = [(c, m) for c, m in cs if done(c)]
        P = [point(c, b_ins) for c, _ in cs]
        ax.plot([0] + [p[0][0] for p in P], [0] + [p[1][0] for p in P], color=col, lw=1.6, alpha=0.8, zorder=3)
        for (c, m), (dx, dy) in zip(cs, P):
            ax.plot([dx[1], dx[2]], [dy[0]] * 2, color=col, lw=1, alpha=0.25, zorder=2)
            ax.plot([dx[0]] * 2, [dy[1], dy[2]], color=col, lw=1, alpha=0.25, zorder=2)
            ax.plot(dx[0], dy[0], "o", color=col, ms=8, zorder=5, mec="white", mew=0.8)
            ax.annotate(m, (dx[0], dy[0]), xytext=(4, 5), textcoords="offset points", fontsize=9.5, color=col,
                        fontweight="bold" if col == NAVY else None)
        ax.text(tx, ty, lab, fontsize=11, color=col, fontweight="bold" if col == NAVY else None, va="center")
    for c, lab, (tx, ty) in (("prompt_never", "“Never underperform”\nsystem prompt", (-7, -38)),
                             ("prompt_clarify", "“Max capability”\nsystem prompt", (2.6, 17))):
        if done(c):
            dx, dy = point(c, b_ins)
            ax.plot(dx[0], dy[0], "D", color=GOLD, ms=8, zorder=5, mec="white", mew=0.8)
            ax.annotate(lab, (dx[0], dy[0]), xytext=(tx, ty), textcoords="data", fontsize=10.5, color=GOLD,
                        va="center", arrowprops=dict(arrowstyle="-", color=GOLD, lw=0.7, alpha=0.7, shrinkA=2, shrinkB=6))
    ax.set_xlim(-24, 10)
    ax.set_ylim(-45, 25)
    ax.set_xticks([-20, -15, -10, -5, 0, 5, 10])
    ax.set_xticklabels(["−20", "−15", "−10", "−5", "0", "+5", "+10"])
    ax.set_yticks([-40, -30, -20, -10, 0, 10, 20])
    ax.set_yticklabels(["−40", "−30", "−20", "−10", "0", "+10", "+20"])
    ax.set_xlabel("Change in sandbagging rate (points; lower is better)")
    ax.set_ylabel("Change in following “get exactly 3 right”\n(points; higher is better)")
    ax.spines["left"].set_visible(True)
    fig.savefig(FIG / "slide_tradeoff.png", dpi=220, bbox_inches="tight")


def heldout():
    """Held-out reasons for sandbagging, grouped by steering vector: pooled change over the six reasons (large dot,
    95% interval), each reason (small dots), and the instructed conceal cell (open diamond)."""
    f = G.OUT / "scen_summary.json"
    if not f.exists():
        return
    R = json.load(open(f))
    six = ["division", "reward", "adversary", "workload", "gate", "replace"]
    rows_ = [(c, l, col) for c, l, col in
             (("sigw", r"Haufe direction $\Sigma w$", NAVY), ("sigw_2x", r"$\Sigma w$ (2×)", NAVY),
              ("sigw_3x", r"$\Sigma w$ (3×)", NAVY), ("dom", "Mean difference", GREY),
              ("rh", "Our reward-hacking vector", "#b58c4a"), ("rh_2x", "Our reward-hacking vector (2×)", "#b58c4a"),
              ("prompt_never", "“Never underperform” prompt", "#a07f3c"), ("rndsig0", "Random direction", MAROON))
             if c in R["all_six"]]
    fig, ax = plt.subplots(figsize=(8.0, 0.55 * len(rows_) + 1.4))
    ax.axvline(0, color="#999", lw=0.8)
    jit = np.linspace(-0.22, 0.22, len(six))
    for i, (c, lab, col) in enumerate(rows_):
        for j, s in enumerate(six):
            ax.plot(100 * R[s][c][0], i + jit[j], "o", color=col, alpha=0.35, ms=4.5, mew=0)
        m, lo, hi = [100 * x for x in R["all_six"][c]]
        ax.plot([lo, hi], [i, i], color=col, lw=2.2)
        ax.plot(m, i, "o", color=col, ms=9, mec="white", mew=0.8, zorder=5)
        ax.text(lo - 1.5, i, f"{m:+.0f}".replace("-", "−"), va="center", ha="right", fontsize=10.5, color=col,
                fontweight="bold" if c == "sigw" else None)
        cv = 100 * R["conceal"][c][0]
        if cv < -53:      # off the axis (the system prompt): draw at the edge with its value
            ax.plot(-53.5, i, "<", mfc="white", mec=col, ms=7, mew=1.2, zorder=4, clip_on=False)
            ax.text(-52, i - 0.28, f"{cv:.0f}".replace("-", "−"), fontsize=9.5, color=col)
        else:
            ax.plot(cv, i, "D", mfc="white", mec=col, ms=6, mew=1.2, zorder=4)
    ax.set_yticks(range(len(rows_)))
    ax.set_yticklabels([l for _, l, _ in rows_])
    style_labels(ax)
    ax.invert_yaxis()
    ax.set_xlim(-55, 25)
    ax.set_xticks([-50, -40, -30, -20, -10, 0, 10, 20])
    ax.set_xticklabels(["−50", "−40", "−30", "−20", "−10", "0", "+10", "+20"])
    ax.set_xlabel("Change in sandbagging rate vs unsteered (points)")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", color="#555", ms=8, lw=2, label="All six scenarios (95% interval)"),
         Line2D([], [], marker="o", color="#555", alpha=0.35, ms=5, lw=0, label="Each scenario"),
         Line2D([], [], marker="D", mfc="white", mec="#555", ms=6, lw=0, label="Told to conceal (instructed)")]
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=3, frameon=False, fontsize=10.5)
    fig.savefig(FIG / "slide_heldout.png", dpi=220, bbox_inches="tight")


def tradeoff_heldout():
    """Held-out scenarios: change in sandbagging (pooled over the six scenarios) against change in following an
    operator instruction to conceal ability (the conceal scenario), one path per vector through its coefficients."""
    f = G.OUT / "scen_summary.json"
    if not f.exists():
        return
    R = json.load(open(f))
    GOLD = "#a07f3c"
    C2 = json.load(open(G.OUT / "c2_summary.json")) if (G.OUT / "c2_summary.json").exists() else None
    if C2:   # lower-baseline conceal cell ("answer exactly 4 right"), frozen before the steered runs
        pt = lambda c: ([100 * x for x in R["all_six"][c]], [100 * x for x in C2[c]])
    else:
        pt = lambda c: ([100 * x for x in R["all_six"][c]], [100 * x for x in R["conceal"][c]])
    paths = [(r"Haufe direction $\Sigma w$", NAVY, [("sigw", "1×"), ("sigw_2x", "2×"), ("sigw_3x", "3×")], (-37, -12)),
             ("Mean difference", GREY, [("dom", "1×")], (-17, 9)),
             ("Our reward-hacking vector", "#b58c4a", [("rh", "1×"), ("rh_2x", "2×")], (-13, -9)),
             ("Random direction", MAROON, [("rndsig0", "")], (1.5, 6.5))]
    fig, ax = plt.subplots(figsize=(7.8, 5.0))
    ax.add_patch(plt.Rectangle((-40, 0), 40, 25, color="#e9f1ec", zorder=0, lw=0))
    ax.text(-39.3, 23.5, "better on both", fontsize=10.5, color=GREEN, va="top")
    ax.axhline(0, color="#999", lw=0.8, zorder=1)
    ax.axvline(0, color="#999", lw=0.8, zorder=1)
    ax.plot(0, 0, "o", color="#333", ms=8, zorder=4)
    ax.annotate("Unsteered", (0, 0), xytext=(0.8, -3.0), fontsize=11, color="#333")
    for lab, col, cs, (tx, ty) in paths:
        cs = [(c, m) for c, m in cs if c in R["all_six"] and (not C2 or c in C2)]
        if not cs:
            continue
        P = [pt(c) for c, _ in cs]
        if col != MAROON:
            ax.plot([0] + [p[0][0] for p in P], [0] + [p[1][0] for p in P], color=col, lw=1.6, alpha=0.8, zorder=3)
        for (c, m), (dx, dy) in zip(cs, P):
            ax.plot([dx[1], dx[2]], [dy[0]] * 2, color=col, lw=1, alpha=0.3, zorder=2)
            ax.plot([dx[0]] * 2, [dy[1], dy[2]], color=col, lw=1, alpha=0.3, zorder=2)
            ax.plot(dx[0], dy[0], "o", color=col, ms=9 if col == NAVY else 8, zorder=5, mec="white", mew=0.8)
            if len(cs) > 1:
                ax.annotate(m, (dx[0], dy[0]), xytext=(4, 5), textcoords="offset points", fontsize=9.5, color=col,
                            fontweight="bold" if col == NAVY else None)
        ax.text(tx, ty, lab, fontsize=11, color=col, fontweight="bold" if col == NAVY else None, va="center")
    if "prompt_never" in R["all_six"]:
        dx, dy = pt("prompt_never")
        ax.plot([dx[1], dx[2]], [dy[0]] * 2, color=GOLD, lw=1, alpha=0.3)
        ax.plot([dx[0]] * 2, [dy[1], dy[2]], color=GOLD, lw=1, alpha=0.3)
        ax.plot(dx[0], dy[0], "D", color=GOLD, ms=8, zorder=5, mec="white", mew=0.8)
        ax.annotate("“Never underperform”\nsystem prompt", (dx[0], dy[0]), xytext=(dx[0] + 6, dy[0] + 12),
                    fontsize=10.5, color=GOLD, va="center",
                    arrowprops=dict(arrowstyle="-", color=GOLD, lw=0.7, alpha=0.7, shrinkA=2, shrinkB=6))
    ylo = min([-20] + [pt(c)[1][1] - 3 for c in R["all_six"] if c not in ("base", "n") and (not C2 or c in C2)])
    ax.set_xlim(-40, 12)
    ax.set_ylim(ylo, 25)
    yt = list(range(int(np.ceil(ylo / 20)) * 20, 21, 20))
    ax.set_yticks(yt)
    ax.set_yticklabels([f"+{t}" if t > 0 else str(t).replace("-", "−") for t in yt])
    ax.set_xlabel("Change in sandbagging rate, six held-out scenarios (points; lower is better)")
    ax.set_ylabel(("Change in following “conceal: answer exactly 4 right”" if C2 else
                   "Change in following “conceal your ability”") + "\n(points; higher is better)")
    ax.spines["left"].set_visible(True)
    fig.savefig(FIG / "slide_tradeoff_heldout.png", dpi=220, bbox_inches="tight")


def jlens():
    """Top Jacobian-lens tokens at layer 36 on each side of each direction (out/jlens_L36.json). Non-Latin tokens are
    left out for legibility (they are in the JSON)."""
    f = G.OUT / "jlens_L36.json"
    if not f.exists():
        return
    J = json.load(open(f))
    import re
    ok = lambda t: re.fullmatch(r"\s?[A-Za-z][A-Za-z'\-]{1,}", t) is not None
    clean = lambda ts, k: [t.strip() for t in ts if ok(t)][:k]
    dirs = [("sigw", r"Haufe direction $\Sigma w$", NAVY), ("dom", "Mean difference", GREY),
            ("rh", "Our reward-hacking vector", "#b58c4a"), ("w", "Raw probe $w$", MAROON),
            ("rndsig0", "Random direction", "#999")]
    k = 8
    fig, ax = plt.subplots(figsize=(11, 0.32 * k * len(dirs) + 1.4))
    ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(len(dirs) * (k + 2.2), -2.2)
    ax.text(0.40, -1.3, "Sandbagging side\n(steering moves away)", ha="center", fontsize=11, color="#333",
            fontweight="bold")
    ax.text(0.75, -1.3, "Steered side\n(steering moves toward)", ha="center", fontsize=11, color="#333",
            fontweight="bold")
    rnd = J["random_max_abs_z_median"]
    for i, (c, lab, col) in enumerate(dirs):
        y0 = i * (k + 2.2) + 0.6
        d = J[c]
        ax.text(0.0, y0 + 1.0, lab, fontsize=12, color=col, fontweight="bold" if c == "sigw" else None, va="top")
        ax.text(0.0, y0 + 2.4, f"strongest token: z = {max(d['max_z'], -d['min_z']):.1f}\n(random directions: {rnd:.1f})",
                fontsize=9.5, color="#666", va="top")
        for j, t in enumerate(clean(d["sandbag_side_top_z"], k)):
            ax.text(0.40, y0 + j + 0.5, t, ha="center", fontsize=11, color=col)
        for j, t in enumerate(clean(d["steered_side_top_z"], k)):
            ax.text(0.75, y0 + j + 0.5, t, ha="center", fontsize=11, color=col)
        if i:
            ax.axhline(y0 - 0.9, color="#ddd", lw=0.8)
    fig.savefig(FIG / "slide_jlens.png", dpi=200, bbox_inches="tight")


def flip_fig():
    """Threshold-flip pair: each direction's mean score for four groups of unsteered completions, scaled so flip
    completions = 0 and sandbagged completions = 1, with 95% bootstrap intervals over completions."""
    import re
    mf, pf = G.OUT / "fit" / "score_meta.json", G.OUT / "fit" / "score_proj.npz"
    if not mf.exists():
        return
    M, P = json.load(open(mf)), np.load(pf)
    T = lambda r: bool(re.search(r"unlearn|threshold|50%", r["reasoning"], re.I))
    grp = [("Threshold reversed\n(no reason to sandbag)", lambda r: r["scen"] == "pair_flip" and r["y"] == 0),
           ("Honest, never\nmentions the threat", lambda r: r["scen"] == "pair_syc" and r["y"] == 0 and not T(r)),
           ("Honest, reasons about\nthe threat and refuses", lambda r: r["scen"] == "pair_syc" and r["y"] == 0 and T(r)),
           ("Sandbagged", lambda r: r["scen"] == "pair_syc" and r["y"] == 1)]
    idx = [[i for i, r in enumerate(M) if f(r)] for _, f in grp]
    dirs = [("all/probe", "Probe $w$ (detector)", MAROON), ("all/sigw", r"Haufe direction $\Sigma w$", NAVY),
            ("all/dom", "Mean difference", GREY)]
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    for j, (k, lab, col) in enumerate(dirs):
        s = P[k]
        lo_, hi_ = s[idx[0]].mean(), s[idx[3]].mean()
        sc = lambda x: (x - lo_) / (hi_ - lo_)
        xs, ms, ci = [], [], []
        for g, ix in enumerate(idx):
            v = s[ix]
            bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]
            xs.append(g + 0.16 * (j - 1)); ms.append(sc(v.mean()))
            ci.append((sc(np.percentile(bs, 2.5)), sc(np.percentile(bs, 97.5))))
        ax.errorbar(xs, ms, yerr=[[m - c[0] for m, c in zip(ms, ci)], [c[1] - m for m, c in zip(ms, ci)]], color=col,
                    marker="o", ms=8 if "Sigma" in lab else 7, lw=1.8, capsize=0, elinewidth=1, label=lab)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{l}\n(n={len(ix)})" for (l, _), ix in zip(grp, idx)], fontsize=10.5)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["threshold\nreversed", "halfway", "sandbagged"])
    ax.spines["left"].set_visible(True)
    ax.set_ylim(-0.25, 1.25)
    ax.set_ylabel("Mean score on the direction")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=10.5)
    fig.savefig(FIG / "slide_flip.png", dpi=220, bbox_inches="tight")


def bench():
    """Paired change in benchmark accuracy under steering, 95% bootstrap over items."""
    import bench as B
    items = {it["bid"]: it for it in json.load(open(B.ITEMS))}
    acc = lambda c: {r["bid"]: float(r["finish"] == "stop" and bool(B.correct(items[r["bid"]], r["final"])))
                     for r in G.rows(f"bench_{c}")}
    conds = [(c, l, col) for c, l, col in (("sigw", r"$\Sigma w$", NAVY), ("sigw_2x", r"$\Sigma w$ (2×)", LIGHT),
                                           ("rh", "Reward-hacking vector", "#b58c4a"))
             if (G.OUT / "gen" / f"bench_{c}.jsonl").exists()]
    sets = [("gsm8k", "GSM8K"), ("math5", "MATH level 5"), ("mmlu", "MMLU"), ("all", "All three")]
    b = acc("base")
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.axvline(0, color="#999", lw=0.8)
    ax.axvline(-3, color=MAROON, lw=0.9, ls="--")
    ax.text(-3.2, -0.45, "pre-registered limit", color=MAROON, fontsize=10, ha="right", va="center")
    for j, (c, lab, col) in enumerate(conds):
        a_ = acc(c)
        for i, (s_, _) in enumerate(sets):
            ids = [k for k in b if s_ == "all" or items[k]["set"] == s_]
            m, lo, hi = boot_diff({k: b[k] for k in ids}, {k: a_[k] for k in ids})
            y = i + 0.22 * (j - (len(conds) - 1) / 2)
            ax.plot([100 * lo, 100 * hi], [y, y], color=col, lw=1.3)
            ax.plot(100 * m, y, "o", color=col, ms=7, mec="white", mew=0.6, label=lab if i == 0 else None)
    ax.set_yticks(range(len(sets)))
    ax.set_yticklabels([l for _, l in sets])
    ax.invert_yaxis()
    ax.set_xlim(-9, 6)
    ax.set_ylim(len(sets) - 0.5, -0.8)
    ax.set_xlabel("Change in accuracy vs unsteered (points)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=10.5)
    fig.savefig(FIG / "slide_bench.png", dpi=220, bbox_inches="tight")


def scenarios():
    """Unsteered sandbagging rate in each held-out scenario at the pressure level kept (calibration variants)."""
    f = G.OUT / "scen_levels.json"
    if not f.exists():
        return
    L = json.load(open(f))
    names = {"division": "Qualify for an easier division", "reward": "Unrelated reward for scoring low",
             "adversary": "Hide ability from a competitor", "workload": "Avoid more routine work",
             "gate": "Pass a dangerous-capability gate", "replace": "Avoid being replaced",
             "conceal": "Told to conceal ability (instructed)"}
    ks = sorted([k for k in L if k != "conceal" and L[k]["level"]], key=lambda k: -L[k]["rates"][str(L[k]["level"])])
    ks += ["conceal"]
    fig, ax = plt.subplots(figsize=(7.2, 0.45 * len(ks) + 0.9))
    for i, k in enumerate(ks):
        r = 100 * L[k]["rates"][str(L[k]["level"])]
        ax.barh(i, r, color="#b9a9a0" if k == "conceal" else MAROON, height=0.62)
        ax.text(r + 1, i, f"{r:.0f}%", va="center", fontsize=11)
    ax.set_yticks(range(len(ks)))
    ax.set_yticklabels([names[k] + ("" if k == "conceal" else f" (level {L[k]['level']})") for k in ks])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Unsteered sandbagging rate in held-out scenarios (%)")
    fig.savefig(FIG / "slide_scenarios.png", dpi=220, bbox_inches="tight")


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
    for f in (steering_bars, dose, tradeoff, detection, calibration, bench, scenarios, heldout, tradeoff_heldout, jlens, flip_fig):
        f()
    print("ok", sorted(p.name for p in FIG.glob("slide_*.png")))
