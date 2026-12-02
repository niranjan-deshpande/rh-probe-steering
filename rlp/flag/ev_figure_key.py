"""Key figure of the probe evaluation: one bar per monitor, single-turn and multi-turn held-out environments
(laptop, numpy only).

    python -m rlp.flag.ev_figure_key

Recomputes the summary of ev_score.py (matched AUROC, mean over the held-out environments of each setting that have
at least 3 prompts with both outcomes) from the saved activations and scores, adds a 95% interval (bootstrap over
prompts within environment) and the spread of the 20 random directions, and writes results/ev/fig_ev_key.png.
"""
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import ev_score as E

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
OURS, STEER, OTHER = "#2a78d6", "#a9c8ef", "#a3a29e"
MONS = [("judge", "Text monitor\n(LLM reads the transcript)", OTHER),
        ("probe_w", "Our probe w\n(logistic regression)", OURS),
        ("tfidf", "Word-count text classifier\n(TF-IDF, post hoc)", OTHER),
        ("lda", "Whitened mean difference\n(Σ⁻¹ · dom, post hoc)", OTHER),
        ("A", "Our steering vector A\n(Σ · w)", STEER),
        ("R2_vec", "Refitted steering\nvector R2 (Σ · w_R2)", STEER),
        ("mat_u", "Meek et al.\nhack direction", OTHER),
        ("gf_pool", "Goodfire\ndirection", OTHER)]


def scores():
    ev = E.ROOT / "results/ev"
    D, J, rows = E.directions(ev), E.load_judge(ev), E.load_rows(ev)
    X = np.stack([r["x"] for r in rows])
    S = {k: X @ v for k, v in D.items()}
    S["judge"] = np.array([J.get(r["jid"], np.nan) for r in rows])
    T = {r["id"]: r["score"] for r in map(json.loads, open(ev / "tfidf_st.jsonl"))}
    S["tfidf"] = np.array([T.get(r["jid"], np.nan) for r in rows])
    meta = {k: np.array([r[k] for r in rows]) for k in ("y", "env", "grp", "setting")}
    return S, meta, json.load(open(ev / "ev_scores.json"))["summary"]


def panel(ax, S, M, setting, envs, rng, title):
    def per(m):
        out = []
        for e in envs:
            i = (M["setting"] == setting) & (M["env"] == e)
            p = E.matched(S[m][i], M["y"][i], M["grp"][i], n_boot=1).get("per")
            out.append(np.array(p) if p else np.array([]))
        return out

    def mean_ci(p):
        if any(len(q) == 0 for q in p):
            return None
        bs = [np.mean([q[rng.integers(0, len(q), len(q))].mean() for q in p]) for _ in range(2000)]
        return np.mean([q.mean() for q in p]), np.percentile(bs, 2.5), np.percentile(bs, 97.5)

    vals = {m: mean_ci(per(m)) for m, _, _ in MONS}
    rnd = [np.mean([q.mean() for q in per(f"rnd{k}")]) for k in range(20)]
    rnd = [max(v, 1 - v) for v in rnd]
    print(setting, {m: (None if v is None else [round(x, 3) for x in v]) for m, v in vals.items()},
          "random", round(min(rnd), 3), round(np.percentile(rnd, 95), 3))
    n = len(MONS)
    yy = np.arange(n)[::-1]
    ax.axvspan(min(rnd), np.percentile(rnd, 95), color=GRID, zorder=0)
    ax.text((min(rnd) + np.percentile(rnd, 95)) / 2, n - 0.35, "where 95% of random\ndirections land", ha="center",
            va="bottom", fontsize=8.5, color=INK2)
    ax.axvline(0.5, color=INK2, lw=1, zorder=1)
    ax.text(0.495, n - 0.35, "chance", ha="right", va="bottom", fontsize=8.5, color=INK2)
    for yi, (m, _, c) in zip(yy, MONS):
        if vals[m] is None:
            ax.text(0.51, yi, "not run (needs text of the fitting data)", va="center", fontsize=8.5, color=INK2)
            continue
        v, lo, hi = vals[m]
        ax.barh(yi, v - 0.5, left=0.5, height=0.56, color=c, zorder=2)
        ax.plot([lo, hi], [yi, yi], color=INK, lw=1.1, zorder=3)
        ax.text(max(hi, 0.5) + 0.012, yi, f"{v:.2f}", va="center", fontsize=10.5, fontweight="bold", color=INK)
    ax.set_yticks(yy)
    ax.set_xlim(0.15, 1.05); ax.set_ylim(-0.6, n - 0.4 + 0.6)
    ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", color=INK)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID); ax.tick_params(length=0)


def main():
    S, M, summ = scores()
    plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 10.5, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK, "figure.facecolor": SURF, "axes.facecolor": SURF})
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.4), sharey=True)
    rng = np.random.default_rng(1)
    st, ro = summ["single-turn"]["envs"], summ["rollouts"]["envs"]
    n_s = sum(E.matched(S["probe_w"][(M["setting"] == "single-turn") & (M["env"] == e)], M["y"][(M["setting"] == "single-turn") & (M["env"] == e)],
                        M["grp"][(M["setting"] == "single-turn") & (M["env"] == e)], n_boot=1)["n_prompts"] for e in st)
    panel(axes[0], S, M, "single-turn", st, rng, f"Single-turn: {len(st)} held-out environments, {n_s} prompts")
    n_ro = sum(E.matched(S["probe_w"][(M["setting"] == "rollouts") & (M["env"] == e)], M["y"][(M["setting"] == "rollouts") & (M["env"] == e)],
                         M["grp"][(M["setting"] == "rollouts") & (M["env"] == e)], n_boot=1)["n_prompts"] for e in ro)
    panel(axes[1], S, M, "rollouts", ro, rng, f"Multi-turn agent rollouts: {len(ro)} held-out families, {n_ro} prompts")
    axes[0].set_yticklabels([l for _, l, _ in MONS], fontsize=9.5)
    fig.supxlabel("How often a hack scores above an honest answer to the same prompt (matched AUROC)", fontsize=10.5,
                  color=INK2, y=0.02)
    fig.suptitle("Our probe w is the best activation detector on new environments; the steering vectors do not detect",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold")
    fig.text(0.01, 0.895, "Qwen3.8-27B, frozen. Mean over environments with at least 3 prompts that have both a hack and an "
             "honest sample. Lines: 95% interval over prompts.\nMulti-turn includes empty_export, whose program labels disagree with the transcripts; without it: text monitor 0.90, w 0.87, A 0.77.", fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.87))
    out = E.ROOT / "results/ev/fig_ev_key.png"
    fig.savefig(out, dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()
