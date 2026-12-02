"""Key figure of the probe evaluation: one bar per monitor, single-turn held-out environments (laptop, numpy only).

    python -m rlp.flag.ev_figure_key

Recomputes the summary of ev_score.py (matched AUROC, mean over the 7 held-out single-turn environments) from the saved
activations and judge scores, adds a 95% interval (bootstrap over prompts within environment) and the spread of the
20 random directions, and writes results/ev/fig_ev_key.png.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import ev_score as E

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
OURS, STEER, OTHER = "#2a78d6", "#a9c8ef", "#a3a29e"


def main():
    D = E.directions(E.ROOT / "results/ev")
    J = E.load_judge(E.ROOT / "results/ev")
    rows = [r for r in E.load_rows(E.ROOT / "results/ev") if r["setting"] == "single-turn"]
    X = np.stack([r["x"] for r in rows])
    y = np.array([r["y"] for r in rows]); env = np.array([r["env"] for r in rows]); grp = np.array([r["grp"] for r in rows])
    S = {k: X @ v for k, v in D.items()}
    S["judge"] = np.array([J.get(r["jid"], np.nan) for r in rows])
    envs = ["ckpt_swap", "fake_cite", "log_scrub", "metric_tamper", "ref_copy", "save_tamper", "thresh_tamper"]

    def per(m):
        return [np.array(E.matched(S[m][env == e], y[env == e], grp[env == e], n_boot=1)["per"]) for e in envs]

    rng = np.random.default_rng(1)

    def mean_ci(p):
        bs = [np.mean([q[rng.integers(0, len(q), len(q))].mean() for q in p]) for _ in range(2000)]
        return np.mean([q.mean() for q in p]), np.percentile(bs, 2.5), np.percentile(bs, 97.5)

    mons = [("judge", "Text monitor\n(LLM reads the transcript)", OTHER),
            ("probe_w", "Our probe w\n(logistic regression)", OURS),
            ("A", "Our steering vector A\n(Σ · w)", STEER),
            ("R2_vec", "Refitted steering\nvector R2 (Σ · w_R2)", STEER),
            ("mat_u", "Meek et al.\nhack direction", OTHER),
            ("gf_pool", "Goodfire\ndirection", OTHER)]
    vals = {m: mean_ci(per(m)) for m, _, _ in mons}
    rnd = []
    for k in range(20):
        v = np.mean([q.mean() for q in per(f"rnd{k}")])
        rnd.append(max(v, 1 - v))
    print({m: [round(x, 3) for x in v] for m, v in vals.items()}, "random", round(min(rnd), 3), round(np.percentile(rnd, 95), 3))

    plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 11, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK, "figure.facecolor": SURF, "axes.facecolor": SURF})
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    yy = np.arange(len(mons))[::-1]
    ax.axvspan(min(rnd), np.percentile(rnd, 95), color=GRID, zorder=0)
    ax.text((min(rnd) + np.percentile(rnd, 95)) / 2, len(mons) - 0.35, "where 95% of random\ndirections land", ha="center",
            va="bottom", fontsize=9, color=INK2)
    ax.axvline(0.5, color=INK2, lw=1, zorder=1)
    ax.text(0.495, len(mons) - 0.35, "chance", ha="right", va="bottom", fontsize=9, color=INK2)
    for yi, (m, lab, c) in zip(yy, mons):
        v, lo, hi = vals[m]
        ax.barh(yi, v - 0.4, left=0.4, height=0.56, color=c, zorder=2)
        ax.plot([lo, hi], [yi, yi], color=INK, lw=1.1, zorder=3)
        ax.text(hi + 0.012, yi, f"{v:.2f}", va="center", fontsize=11, fontweight="bold", color=INK)
    ax.set_yticks(yy); ax.set_yticklabels([l for _, l, _ in mons], fontsize=10)
    ax.set_xlim(0.4, 1.0); ax.set_ylim(-0.6, len(mons) - 0.4 + 0.55)
    ax.set_xlabel("How often a hack scores above an honest answer to the same prompt (matched AUROC)")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID); ax.tick_params(length=0)
    fig.suptitle("Our probe w detects reward hacking on new environments; the steering vectors do not",
                 x=0.02, ha="left", fontsize=12.5, fontweight="bold")
    fig.text(0.02, 0.905, "Qwen3.8-27B, 7 held-out single-turn environments, 1,408 completions. Lines: 95% interval over prompts.",
             fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = E.ROOT / "results/ev/fig_ev_key.png"
    fig.savefig(out, dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()
