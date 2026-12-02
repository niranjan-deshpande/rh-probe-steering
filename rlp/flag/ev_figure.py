"""Figure of the probe evaluation (plotting only, from ev_scores.json). Usage: python -m rlp.flag.ev_figure"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
EV = ROOT / "results/ev"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COL = {"A": "#8fb8ea", "probe_w": "#2a78d6", "gf_pool": "#eb6834", "mat_u": "#9a5cc6", "mat_dom": "#c8a8e0", "judge": "#1baf7a", "R2_vec": "#c7dcf5", "tfidf": "#8a8984", "lda": "#c9c8c3"}
NAME = {"A": "Steering vector A (Σ·w)", "probe_w": "Our probe w (logistic)", "gf_pool": "Goodfire direction", "mat_u": "Meek et al. hack direction",
        "mat_dom": "Meek et al. data, rollout mean diff.", "judge": "Text monitor (LLM judge)", "R2_vec": "Refitted steering vector R2", "tfidf": "TF-IDF text classifier (post hoc)", "lda": "Whitened mean difference (post hoc)"}
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 9.5, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "xtick.major.size": 0, "ytick.major.size": 0, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6})


def main():
    R = json.load(open(EV / "ev_scores.json"))
    mons = [m for m in ("probe_w", "judge", "tfidf", "lda", "A", "R2_vec", "mat_u", "gf_pool") if m in R["monitors"]]
    settings = [s for s in ("single-turn", "rollouts") if R["summary"].get(s, {}).get("envs")]
    fig, axes = plt.subplots(len(settings), 1, figsize=(11, 3.4 * len(settings)), squeeze=False)
    for ax, st in zip(axes[:, 0], settings):
        envs = R["summary"][st]["envs"]
        cols = envs + ["mean"]
        w = 0.8 / len(mons)
        for j, m in enumerate(mons):
            v = [R["envs"][e]["mon"][m]["matched"] for e in envs]
            v = [np.nan if a is None else a for a in v] + [R["summary"][st][m]["matched"]]
            lo = [R["envs"][e]["mon"][m]["lo"] for e in envs] + [None]
            hi = [R["envs"][e]["mon"][m]["hi"] for e in envs] + [None]
            x = np.arange(len(cols)) + (j - (len(mons) - 1) / 2) * w
            vv = np.array([np.nan if a is None else a for a in v], float)
            ax.bar(x, vv - 0.5, w * 0.92, bottom=0.5, color=COL.get(m, INK2), label=NAME.get(m, m), zorder=2)
            for xi, l, h in zip(x, lo, hi):
                if l is not None and h is not None:
                    ax.plot([xi, xi], [l, h], color=INK, lw=0.7, zorder=3)
        ax.axhline(0.5, color=INK2, lw=0.8)
        p95 = R["summary"][st].get("random_matched_p95")
        if p95:
            ax.axhline(p95, color=INK2, lw=0.8, ls=(0, (3, 3)))
            ax.text(len(cols) - 0.45, p95 + 0.01, "random directions, 95th pct", fontsize=8, color=INK2, ha="right")
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([c.replace("_", " ") for c in cols], fontsize=8.5)
        ax.set_ylim(0.2, 1.02); ax.set_ylabel("Matched AUROC"); ax.grid(axis="x", visible=False)
        ax.set_title(f"{st.capitalize()}: {len(envs)} held-out environments (bars from 0.5 = chance; lines = 95% interval over prompts)")
    axes[0, 0].legend(frameon=False, ncol=3, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 1.12))
    fig.suptitle("Detecting reward hacking on environments outside the fit: Qwen3.8-27B, layer 36", x=0.06, ha="left",
                 fontsize=12, fontweight="bold", y=1.075)
    out = EV / "fig_ev_matched_auroc.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
