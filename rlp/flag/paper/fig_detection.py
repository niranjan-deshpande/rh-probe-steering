"""Figure 1 of the paper: matched AUROC of each detector on held-out single-turn environments and agentic episodes.

    .venv/bin/python rlp/flag/paper/fig_detection.py [SCORES.json [STEM [ROLLOUT_ENVS]]]

Main figure (owner's decision, 2026-12-02): agentic = 3 families (answer_key, export_retry, flaky_build); empty_export
is left out and reported in the appendix (its program labels were reversed on every matched prompt, and with corrected
labels every monitor separates it, so it does not distinguish monitors: relabel_empty_export/RESULT.md). The three
families' entries are identical in Juliana's file and in the relabelled one.
Variants: `fig_detection.py data/ev_scores_relabel.json fig_detection_4fam_relabel 4` (4 families, corrected labels);
`fig_detection.py data/ev_scores_4e1c467.json fig_detection_programlabels 4` (4 families, program labels).

Data: Juliana's probe evaluation (branch `juliana/probe-evals` of rh-probe-steering, commit 4e1c467, results 13 there),
copied to `data/ev_scores_4e1c467.json`. Point estimates are means over environments of her per-environment matched
AUROC (7 single-turn environments; the agentic families above).

Intervals: her file stores a 95% bootstrap interval over prompts for each monitor in each environment, but not for the
mean over environments, and the activations needed to rerun her bootstrap are not in the repository. So the interval
of the mean is a normal approximation from the per-environment intervals: se_e = (hi - lo) / 3.92 and
se = sqrt(sum se_e^2) / n_envs. It assumes environments are independent, as her paired bootstrap does.

Writes figures/fig_detection.pdf and .png.
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
import sys
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data/ev_scores_4e1c467.json"
STEM = sys.argv[2] if len(sys.argv) > 2 else "fig_detection"
FOUR = len(sys.argv) > 3 and sys.argv[3] == "4"
ROLLOUT_ENVS = None if FOUR else ["answer_key", "export_retry", "flaky_build"]   # None: the file's own summary list
OUT = HERE / "figures"

# (label, monitor key in Juliana's file); top to bottom
ROWS = [
    ("Logistic probe", "probe_w"),
    ("27B text judge", "judge"),
    ("Whitened mean diff.", "lda"),
    ("Our mean difference", "dom"),
    ("Haufe direction", "A"),          # Σ·w, our steering vector
    ("Bergen et al.", "gf_pool"),      # Goodfire's direction rebuilt on this model
    ("Meek et al.", "mat_u"),
]
SETTINGS = [("single-turn", "Single-turn", "#2f6e62"), ("rollouts", "Agentic episodes", "#7d2f42")]
HIGHLIGHT = "probe_w"

INK, GRID, CHANCE = "#111111", "#e4e4e4", "#9aa3b5"

def summarise(d, setting, mon):
    own = d["summary"][setting]["envs"]
    envs = ROLLOUT_ENVS if (setting == "rollouts" and ROLLOUT_ENVS) else own
    assert set(envs) <= set(own), (setting, envs)
    m = [d["envs"][e]["mon"][mon] for e in envs]
    mean = float(np.mean([x["matched"] for x in m]))
    if envs == own:
        assert abs(mean - d["summary"][setting][mon]["matched"]) < 1e-9, (setting, mon)   # summary must match its envs
    se = np.sqrt(sum(((x["hi"] - x["lo"]) / 3.92) ** 2 for x in m)) / len(m)
    return mean, max(0.0, mean - 1.96 * se), min(1.0, mean + 1.96 * se)


def main():
    d = json.load(open(DATA))
    mpl.rcParams.update({
        "font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 9,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.edgecolor": INK, "axes.linewidth": 0.8, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 3, "ytick.major.size": 0,
        "xtick.major.width": 0.8, "xtick.direction": "out", "xtick.major.pad": 3,
    })
    fig, ax = plt.subplots(figsize=(3.4, 2.75))
    n, off = len(ROWS), 0.17
    y = np.arange(n)[::-1].astype(float)

    for x in (0, 0.25, 0.75, 1.0):
        ax.axvline(x, color=GRID, lw=0.5, zorder=0)
    for yi in y:
        ax.axhline(yi, color=GRID, lw=0.4, zorder=0)
    ax.axvline(0.5, color=CHANCE, lw=0.9, ls=(0, (1, 1.6)), zorder=1)

    for (label, mon), yi in zip(ROWS, y):
        for (setting, _, col), dy in zip(SETTINGS, (off, -off)):
            m, lo, hi = summarise(d, setting, mon)
            ax.plot([lo, hi], [yi + dy] * 2, color=col, lw=1.3, alpha=0.85, solid_capstyle="butt", zorder=2)
            ax.plot(m, yi + dy, "o", ms=9, color=col, alpha=0.18, mew=0, zorder=3)       # soft halo
            ax.plot(m, yi + dy, "o", ms=4.6, color=col, mec=col, zorder=4)

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in ROWS])
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.55, n - 0.45)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0.0", "0.25", "0.5", "0.75", "1.0"])
    ax.set_xlabel("Matched AUROC", labelpad=4)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.spines["left"].set_position(("outward", 4))
    ax.spines["bottom"].set_position(("outward", 4))
    ax.tick_params(axis="y", pad=5)
    # after the spine moves, which rebuild the tick labels
    for t, (_, mon) in zip(ax.get_yticklabels(), ROWS):
        if mon == HIGHLIGHT:
            t.set_fontweight("bold")

    handles = [mpl.lines.Line2D([], [], marker="o", ls="-", lw=1.3, ms=4.6, color=c, label=lab)
               for _, lab, c in SETTINGS]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False,
               handlelength=1.8, handletextpad=0.5, columnspacing=1.6, borderaxespad=0.2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{STEM}.{ext}", dpi=300)
    for (label, mon) in ROWS:
        print(f"{label:22s}" + "  ".join(f"{s[:6]} {m:.3f} ({lo:.2f}, {hi:.2f})"
                                          for s, (m, lo, hi) in ((s, summarise(d, s, mon)) for s, _, _ in SETTINGS)))


if __name__ == "__main__":
    main()
