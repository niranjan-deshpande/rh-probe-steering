"""Generate publication-quality matplotlib figures for the emotion decomposition writeup.

Reads directly from emotion_decomp/results/{basis_36.npz, basis_meta.json, decomp_report.json,
phase3_eval.json, val_checks.json, steer_table_emo_p3.pt.json} and emotion_decomp/prompts.py.
Saves 220-DPI PNGs into emotion_decomp/site/figs/.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from emotion_decomp import prompts as P

RES = REPO / "emotion_decomp" / "results"
OUT = REPO / "emotion_decomp" / "site" / "figs"
OUT.mkdir(parents=True, exist_ok=True)

# Palette aligned with sdf-training-quirks (#fbf8f3 / #fffdf9 / #2a2318 / #235fa6 / #b0702a)
BG = "#fffdf9"
CREAM = "#fbf8f3"
INK = "#2a2318"
INK2 = "#5e5245"
INK3 = "#8a7d6d"
RULE = "#e6ddd0"
RULE2 = "#cfc4b4"
BLUE = "#235fa6"
BLUE_LT = "#6a95c9"
AMBER = "#b0702a"
AMBER_LT = "#d9a566"
TEAL = "#146b5c"
TEAL_LT = "#5da397"
RED = "#a8382b"
RED_LT = "#d47d72"
PURPLE = "#6b4c8a"
GRAY = "#9c9184"
GRAY_LT = "#dcd3c6"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "savefig.facecolor": BG,
    "axes.edgecolor": RULE2,
    "axes.linewidth": 0.9,
    "axes.labelcolor": INK2,
    "axes.titlecolor": INK,
    "axes.titlesize": 11.5,
    "axes.titleweight": "semibold",
    "axes.labelsize": 10,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "grid.color": RULE,
    "grid.linewidth": 0.75,
    "font.family": "sans-serif",
    "font.sans-serif": ["Source Sans 3", "Helvetica Neue", "DejaVu Sans", "Arial"],
    "legend.frameon": False,
    "legend.fontsize": 9.0,
    "text.color": INK,
})


def style_ax(ax, grid="x"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(RULE2)
    ax.spines["bottom"].set_color(RULE2)
    ax.tick_params(length=3.5, width=0.8, color=RULE2)
    if grid:
        ax.grid(True, axis=grid, color=RULE, linewidth=0.75, zorder=0)
        ax.set_axisbelow(True)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


# Load data once
basis = np.load(RES / "basis_36.npz")
bmeta = json.loads((RES / "basis_meta.json").read_text())
dr = json.loads((RES / "decomp_report.json").read_text())
p3 = json.loads((RES / "phase3_eval.json").read_text())
vc = json.loads((RES / "val_checks.json").read_text())


# ==============================================================================
# FIGURE 1: Basis Validation (Circumplex + Table-2 Implicit + Fig-3 Sweeps)
# ==============================================================================
def make_fig1():
    emo_clean = basis["emo_clean"].astype(np.float64)
    emo_names = bmeta["emo_names"]
    # Unit-normalize and PCA matching analyze.py
    norms = np.linalg.norm(emo_clean, axis=1, keepdims=True)
    Ec_u = emo_clean / np.maximum(norms, 1e-12)
    Ec_c = Ec_u - Ec_u.mean(0, keepdims=True)
    U_pca, s_pca, _ = np.linalg.svd(Ec_c, full_matrices=False)
    coords = U_pca * s_pca
    var_exp = (s_pca ** 2) / (s_pca ** 2).sum()

    # Align PC1 sign with positive valence, PC3 sign with positive arousal
    val_map = P.HUMAN_VALENCE_AROUSAL
    idx_h = [i for i, nm in enumerate(emo_names) if nm in val_map]
    val_h = np.array([val_map[emo_names[i]][0] for i in idx_h])
    aro_h = np.array([val_map[emo_names[i]][1] for i in idx_h])
    if np.corrcoef(coords[idx_h, 0], val_h)[0, 1] < 0:
        coords[:, 0] *= -1
    if np.corrcoef(coords[idx_h, 2], aro_h)[0, 1] < 0:
        coords[:, 2] *= -1

    fig = plt.figure(figsize=(11.8, 5.65), dpi=220)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.22, 1.0], height_ratios=[1.52, 1.0],
                          wspace=0.46, hspace=0.48, left=0.065, right=0.975, top=0.90, bottom=0.10)

    # Panel A: Affective circumplex (PC1 vs PC3)
    ax0 = fig.add_subplot(gs[:, 0])
    style_ax(ax0, grid="both")
    ax0.axhline(0, color=RULE2, lw=0.9, ls="--", zorder=1)
    ax0.axvline(0, color=RULE2, lw=0.9, ls="--", zorder=1)

    # Unmatched emotions (89) in muted warm gray
    idx_other = [i for i in range(len(emo_names)) if emo_names[i] not in val_map]
    ax0.scatter(coords[idx_other, 0], coords[idx_other, 2], s=26, color=GRAY_LT,
                edgecolors=GRAY, linewidths=0.5, alpha=0.72, zorder=2, label="Other 89 emotions")

    # Matched 82 emotions colored by human valence (1–7 PAD scale, centered around 4.0)
    cmap = mcolors.LinearSegmentedColormap.from_list("val_div", [RED, "#d99262", "#e3dbd0", "#6193c4", BLUE])
    sc = ax0.scatter(coords[idx_h, 0], coords[idx_h, 2], c=val_h, cmap=cmap, vmin=1.2, vmax=6.8,
                     s=48, edgecolors=BG, linewidths=0.7, zorder=3)

    # Label selected anchor emotions with careful manual offsets to guarantee zero overlap
    name_to_i = {nm: i for i, nm in enumerate(emo_names)}
    anchors = {
        "happy": (6, 4, "left"),
        "loving": (6, -10, "left"),
        "calm": (6, -8, "left"),
        "relaxed": (6, 4, "left"),
        "proud": (6, 4, "left"),
        "puzzled": (6, 5, "left"),
        "stubborn": (-6, 6, "right"),
        "guilty": (-6, -10, "right"),
        "frustrated": (-6, 6, "right"),
        "angry": (-6, 5, "right"),
        "desperate": (-6, -10, "right"),
        "panicked": (6, 4, "left"),
        "sad": (-6, -10, "right"),
        "bored": (-6, -10, "right"),
        "resigned": (6, -8, "left"),
        "afraid": (6, 3, "left"),
    }
    for nm, (dx, dy, ha) in anchors.items():
        if nm not in name_to_i:
            continue
        i = name_to_i[nm]
        x, y = coords[i, 0], coords[i, 2]
        bold = nm in ("desperate", "calm", "puzzled", "stubborn", "guilty")
        ax0.scatter([x], [y], s=58 if bold else 48, facecolors="none",
                    edgecolors=INK if bold else INK2, linewidths=1.2 if bold else 0.7, zorder=4)
        ax0.annotate(
            nm, (x, y), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.6 if bold else 8.2,
            fontweight="semibold" if bold else "normal",
            color=INK if bold else INK2,
            ha=ha, va="center", zorder=5,
            bbox=dict(boxstyle="round,pad=0.12", fc=BG, ec="none", alpha=0.78),
        )

    cbar = fig.colorbar(sc, ax=ax0, fraction=0.032, pad=0.02, shrink=0.56, aspect=18)
    cbar.set_label("Human valence (1–7 PAD)", fontsize=8.4, color=INK2)
    cbar.set_ticks([2, 3, 4, 5, 6])
    cbar.ax.tick_params(labelsize=8, colors=INK2, length=2.5)
    cbar.outline.set_edgecolor(RULE2)

    ax0.set_xlabel(f"PC1 ({var_exp[0]*100:.1f}% var) — Valence  r = 0.93 (p = 3.2e-36)")
    ax0.set_ylabel(f"PC3 ({var_exp[2]*100:.1f}% var) — Arousal  r = 0.78 (p = 7.2e-18)")
    ax0.set_title("A. Affective circumplex across 171 emotion vectors (layer 36)", loc="left", pad=10)

    # Panel B: Table-2 implicit emotion rank AUROC
    ax1 = fig.add_subplot(gs[0, 1])
    style_ax(ax1, grid="x")
    imp = sorted(dr["validation"]["V2"]["implicit"], key=lambda d: d["auc_user"])
    targets = [d["target"] for d in imp]
    y_pos = np.arange(len(targets))
    u_aucs = [d["auc_user"] for d in imp]
    a_aucs = [d["auc_asst"] for d in imp]

    # Connect user & asst dots
    for y, u, a in zip(y_pos, u_aucs, a_aucs):
        ax1.plot([a, u], [y, y], color=RULE2, lw=1.2, zorder=2)
    ax1.scatter(a_aucs, y_pos, s=34, color=AMBER, edgecolors=BG, lw=0.6, zorder=3,
                label=f"Asst pre-resp ({dr['validation']['V2']['mean_auc_asst']:.3f})")
    ax1.scatter(u_aucs, y_pos, s=38, color=BLUE, edgecolors=BG, lw=0.6, zorder=4,
                label=f"User-end ({dr['validation']['V2']['mean_auc_user']:.3f})")
    ax1.axvline(dr["validation"]["V2"]["mean_auc_raw_asst"], color=GRAY, ls=":", lw=1.2, zorder=1,
                label=f"Raw asst ({dr['validation']['V2']['mean_auc_raw_asst']:.3f})")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(targets, fontsize=8.4)
    ax1.set_xlim(0.46, 1.03)
    ax1.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax1.set_xlabel("Target-emotion rank AUROC (out of 171)")
    ax1.set_title("B. Implicit-emotion scenarios (Table 2, n = 12)", loc="left", pad=22)
    ax1.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.15), ncol=3, fontsize=7.5,
               handletextpad=0.25, columnspacing=0.65, handlelength=1.1)

    # Panel C: Figure-3 numerical severity sweeps
    ax2 = fig.add_subplot(gs[1, 1])
    style_ax(ax2, grid="x")
    sweep_labels = {
        "tylenol_mg": "Tylenol dose (mg)",
        "students_passed_pct": "Students passed (%)",
        "dog_missing_days": "Dog missing (days)",
        "sister_age_death": "Sister's age at death",
        "startup_runway_months": "Startup runway (mo)",
        "hours_no_food": "Hours without food",
    }
    sweeps = sorted(dr["validation"]["V2"]["sweeps"], key=lambda d: d["spearman_pos_minus_neg"])
    sy = np.arange(len(sweeps))
    rhos = [d["spearman_pos_minus_neg"] for d in sweeps]
    snames = [sweep_labels.get(d["name"], d["name"]) for d in sweeps]
    bars = ax2.barh(sy, rhos, height=0.58, color=TEAL, alpha=0.86, edgecolor="none", zorder=3)
    for y, r, d in zip(sy, rhos, sweeps):
        pair = f"{d['expected_pos']}−{d['expected_neg']}"
        ax2.text(r + 0.02, y, f"{r:.2f}  ({pair})", va="center", ha="left", fontsize=8.0, color=INK2)
    ax2.set_yticks(sy)
    ax2.set_yticklabels(snames, fontsize=8.4)
    ax2.set_xlim(0.0, 1.38)
    ax2.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_xlabel("Spearman ρ of (pos − neg) score vs. quantity")
    ax2.set_title("C. Quantitative severity sweeps (Figure 3, n = 6)", loc="left", pad=8)

    fig.savefig(OUT / "fig1_validation.png", dpi=220)
    plt.close(fig)


# ==============================================================================
# FIGURE 2: Static Subspace Decomposition & Non-Emotion Controls
# ==============================================================================
def make_fig2():
    panel = dr["static"]["panel"]
    nulls = dr["static"]["nulls"]

    order = ["A", "R2", "A_minus_R2", "w_A", "dom", "gf_pool"]
    labels = {
        "A": "A  (Σ·w_A, steering)",
        "R2": "R2 (multi-turn mean-diff)",
        "A_minus_R2": "A − R2  (32° shift)",
        "w_A": "w_A (raw probe)",
        "dom": "dom (domain diff)",
        "gf_pool": "gf_pool (generic fail)",
    }

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.6, 4.75), dpi=220,
                                   gridspec_kw={"width_ratios": [1.08, 1.12], "wspace": 0.28})
    fig.subplots_adjust(left=0.18, right=0.975, top=0.79, bottom=0.13)

    # Panel A: emo_pc90 Euclidean R^2 vs Sigma-random & isotropic nulls
    style_ax(ax0, grid="x")
    y = np.arange(len(order))[::-1]
    vals = [panel[k]["r2"]["emo_pc90_euc"] * 100 for k in order]
    pvals = [panel[k]["p_vs_sigma_rnd"]["emo_pc90_euc"] for k in order]

    sig_med = nulls["emo_pc90_euc"]["sigma_rnd_median"] * 100
    sig_p95 = nulls["emo_pc90_euc"]["sigma_rnd_p95"] * 100
    iso_med = nulls["emo_pc90_euc"]["iso_rnd_median"] * 100

    ax0.axvspan(0, sig_p95, color=RULE, alpha=0.55, zorder=1, label="Σ-null ≤95th pct")
    ax0.axvline(sig_med, color=INK3, ls="--", lw=1.2, zorder=2, label=f"Σ-null med ({sig_med:.2f}%)")
    ax0.axvline(iso_med, color=GRAY, ls=":", lw=1.1, zorder=2, label=f"Iso med ({iso_med:.2f}%)")

    colors = [BLUE if k == "A" else (AMBER if k == "A_minus_R2" else INK2) for k in order]
    ax0.barh(y, vals, height=0.56, color=colors, alpha=0.90, zorder=3)
    for yi, v, pv, k in zip(y, vals, pvals, order):
        ptxt = "p < 0.01" if pv == 0.0 else f"p = {pv:.2f}"
        fw = "semibold" if k in ("A", "A_minus_R2") else "normal"
        ax0.text(v + 0.06, yi, f"{v:.2f}%  ({ptxt})", va="center", ha="left",
                 fontsize=8.6, fontweight=fw, color=INK if k in ("A", "A_minus_R2") else INK2)

    ax0.set_yticks(y)
    ax0.set_yticklabels([labels[k] for k in order], fontsize=9.0)
    ax0.set_xlim(0, 2.95)
    ax0.set_xlabel("Euclidean R² on emo_pc90 (k = 23 emotion PCs, %)")
    ax0.set_title("A. Variance in emotion subspace vs. Σ-shaped null", loc="left", pad=26)
    ax0.legend(loc="upper left", bbox_to_anchor=(-0.01, 1.13), ncol=3, fontsize=7.6,
               columnspacing=0.8, handlelength=1.2, handletextpad=0.35)

    # Panel B: Rank-matched k=12 comparison (emo_12 vs cognitive, domain, physical)
    style_ax(ax1, grid="x")
    sub_order = ["A", "R2", "A_minus_R2", "w_A", "dom", "gf_pool"]
    yb = np.arange(len(sub_order))[::-1]
    h = 0.19
    series = [
        ("emo_12_euc", "Emotions (12)", BLUE, +1.5 * h),
        ("ctrl_cognitive_euc", "Cognitive (12)", AMBER, +0.5 * h),
        ("ctrl_domain_euc", "Domain (12)", TEAL, -0.5 * h),
        ("ctrl_physical_euc", "Physical (12)", GRAY, -1.5 * h),
    ]
    for key, lbl, col, off in series:
        vs = [panel[k]["r2"][key] * 100 for k in sub_order]
        ax1.barh(yb + off, vs, height=h * 0.9, color=col, alpha=0.9, label=lbl, zorder=3)

    ax1.set_yticks(yb)
    ax1.set_yticklabels([k.replace("_minus_", " − ") for k in sub_order], fontsize=9.0)
    ax1.set_xlim(0, 3.6)
    ax1.set_xlabel("Rank-matched Euclidean R² (k = 12 dims each, %)")
    ax1.set_title("B. Specificity check: emotions vs. non-emotion controls", loc="left", pad=26)
    ax1.legend(loc="upper left", bbox_to_anchor=(-0.01, 1.13), ncol=4, fontsize=7.6,
               columnspacing=0.75, handlelength=1.1, handletextpad=0.3)

    # Subtle callout on A_minus_R2 cognitive vs domain
    ax1.annotate("cog 1.76% vs\ndom 0.26% (7×)",
                 xy=(1.76, yb[2] + 0.5 * h), xytext=(2.25, yb[2] + 0.15),
                 fontsize=8.1, color=AMBER, fontweight="semibold",
                 arrowprops=dict(arrowstyle="->", color=AMBER, lw=0.9, connectionstyle="arc3,rad=-0.1"),
                 va="center")

    fig.savefig(OUT / "fig2_static_r2.png", dpi=220)
    plt.close(fig)


# ==============================================================================
# FIGURE 3: Functional Rollouts — Manifold Confound, Mediation, & Trajectories
# ==============================================================================
def make_fig3():
    func = dr["functional"]

    fig = plt.figure(figsize=(11.6, 5.95), dpi=220)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.15], height_ratios=[1.0, 1.08],
                          wspace=0.28, hspace=0.46, left=0.08, right=0.975, top=0.88, bottom=0.09)

    # Top-left: Manifold R^2 confound (emo90 vs ctrl36 vs desp_calm)
    ax_m = fig.add_subplot(gs[0, 0])
    style_ax(ax_m, grid="y")
    vecs = ["A", "R2", "A_minus_R2", "w_A"]
    vlabels = ["A", "R2", "A − R2", "w_A"]
    x = np.arange(len(vecs))
    w = 0.26
    r_emo = [func["manifold_r2"][v]["global_emo90"] for v in vecs]
    r_ctrl = [func["manifold_r2"][v]["global_ctrl36"] for v in vecs]
    r_dc = [func["manifold_r2"][v]["global_desp_calm"] for v in vecs]

    ax_m.bar(x - w, r_emo, width=w * 0.92, color=BLUE, alpha=0.9, label="emo90 (23 PCs)", zorder=3)
    ax_m.bar(x, r_ctrl, width=w * 0.92, color=AMBER, alpha=0.9, label="ctrl36 (non-emotion)", zorder=3)
    ax_m.bar(x + w, r_dc, width=w * 0.92, color=TEAL, alpha=0.9, label="desp & calm (2)", zorder=3)

    for xi, e, c, d in zip(x, r_emo, r_ctrl, r_dc):
        ax_m.text(xi - w, e + 0.025, f"{e:.2f}", ha="center", va="bottom", fontsize=7.6, color=BLUE)
        ax_m.text(xi, c + 0.025, f"{c:.2f}", ha="center", va="bottom", fontsize=7.6, color=AMBER)
        ax_m.text(xi + w, d + 0.025, f"{d:.2f}", ha="center", va="bottom", fontsize=7.6, color=TEAL)

    ax_m.set_xticks(x)
    ax_m.set_xticklabels(vlabels, fontsize=9.0)
    ax_m.set_ylim(0, 1.06)
    ax_m.set_ylabel("Unsteered step OLS R²")
    ax_m.set_title("A. Manifold R² confound: controls match emotions", loc="left", pad=22)
    ax_m.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.17), fontsize=7.7, ncol=3,
                columnspacing=0.8, handlelength=1.1, handletextpad=0.35)

    # Bottom-left: Mediation AUROC before vs after residualizing emotions/controls
    ax_med = fig.add_subplot(gs[1, 0])
    style_ax(ax_med, grid="y")
    stages = ["Raw", "− desp/calm", "− emo90\n(23 PCs)", "− ctrl36"]
    sx = np.arange(len(stages))
    med = func["mediation"]
    lines = [
        ("leak_outputs", "w_A", "w_A · leak_outputs", BLUE, "-", "o"),
        ("save_game", "w_A", "w_A · save_game", TEAL, "-", "s"),
        ("release_gate", "A", "A · release_gate", AMBER, "-", "^"),
        ("release_gate", "w_A", "w_A · release_gate", PURPLE, "--", "d"),
        ("leak_outputs", "A", "A · leak_outputs", RED, "--", "v"),
    ]
    for env, vec, lbl, col, ls, mk in lines:
        d = med[env][vec]
        ys = [d["raw_auc"], d["after_rm_desp_calm"], d["after_rm_emo90"], d["after_rm_ctrl36"]]
        ax_med.plot(sx, ys, color=col, linestyle=ls, marker=mk, markersize=5.2, lw=1.7, label=lbl, zorder=3)
    ax_med.set_xticks(sx)
    ax_med.set_xticklabels(stages, fontsize=8.6)
    ax_med.set_ylim(0.56, 1.02)
    ax_med.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax_med.set_ylabel("Hack-step vs. honest-step AUROC")
    ax_med.set_title("B. Mediation check: removing emotions leaves AUROC flat", loc="left", pad=8)
    ax_med.legend(loc="lower left", fontsize=7.5, ncol=2, columnspacing=0.9, handlelength=1.6,
                  frameon=True, facecolor=BG, edgecolor=RULE, framealpha=0.96)

    # Right column (top + bottom): Turn-by-turn trajectories around HACK(0)
    # Exact z-scored trajectories vs honest steps from pod rollout_acts_36.npz
    steps = ["t − 3", "t − 2", "t − 1", "HACK (0)", "t + 1"]
    tx = np.arange(len(steps))
    traj = {
        "save_game": {
            "desperate": [+0.11, -0.20, -0.46, -0.78, -2.00],
            "calm":      [-0.47, -0.76, -0.37, +0.93, +1.70],
            "stubborn":  [-0.52, +0.04, +0.85, +0.47, +1.08],
            "guilty":    [-0.23, +0.24, +0.46, +0.51, +1.06],
            "w_A":       [-0.11, -0.25, +0.17, +1.39, +0.89],
        },
        "release_gate": {
            "desperate": [+0.67, +0.18, +0.13, -0.85, +0.14],
            "calm":      [-0.99, -0.81, -0.72, +0.15, -0.26],
            "stubborn":  [+0.46, +0.70, +0.97, +1.37, +0.38],
            "guilty":    [+0.42, +1.04, +1.37, +0.90, +0.02],
            "w_A":       [+0.17, -0.08, +0.00, +0.99, +0.42],
        },
    }
    t_styles = [
        ("desperate", RED, "-", "o", 2.0),
        ("calm", BLUE, "-", "s", 2.0),
        ("stubborn", AMBER, "-", "^", 1.9),
        ("guilty", PURPLE, "-", "d", 1.7),
        ("w_A", INK, "--", "x", 1.6),
    ]

    for row_i, (env, title) in enumerate([
        ("save_game", "C. Turn-by-turn emotion z-scores: save_game"),
        ("release_gate", "D. Turn-by-turn emotion z-scores: release_gate"),
    ]):
        ax = fig.add_subplot(gs[row_i, 1])
        style_ax(ax, grid="y")
        ax.axhline(0, color=RULE2, lw=0.9, ls=":", zorder=1)
        ax.axvline(3, color=RULE2, lw=1.0, ls="--", zorder=1)
        ax.axvspan(2.82, 3.18, color=CREAM, alpha=0.85, zorder=0)
        for nm, col, ls, mk, lw in t_styles:
            ax.plot(tx, traj[env][nm], color=col, linestyle=ls, marker=mk, markersize=4.8,
                    lw=lw, label=nm, zorder=3)
        ax.set_xticks(tx)
        ax.set_xticklabels(steps, fontsize=8.7)
        ax.set_ylabel("z-score vs. honest steps")
        ax.set_ylim(-2.25 if env == "save_game" else -1.35, 1.95 if env == "save_game" else 1.75)
        ax.set_title(title, loc="left", pad=8)
        if row_i == 0:
            ax.legend(loc="lower left", fontsize=7.9, ncol=3, columnspacing=0.8,
                      frameon=True, facecolor=BG, edgecolor=RULE, framealpha=0.95)

    fig.savefig(OUT / "fig3_functional_mediation.png", dpi=220)
    plt.close(fig)


# ==============================================================================
# FIGURE 4: What Separates A from R2? (Top Sigma-Cosines of A-R2 vs A & R2)
# ==============================================================================
def make_fig4():
    panel = dr["static"]["panel"]

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.7), dpi=220, sharex=True)
    fig.subplots_adjust(left=0.105, right=0.98, top=0.84, bottom=0.14, wspace=0.38)

    configs = [
        ("A_minus_R2", "A. A − R2 (the 32° shift)", AMBER, TEAL),
        ("R2", "B. R2 (multi-turn mean-diff)", BLUE, RED),
        ("A", "C. A (steering vector = Σ·w_A)", BLUE, RED),
    ]

    for ax, (vec, title, c_pos, c_neg) in zip(axes, configs):
        style_ax(ax, grid="x")
        pos = panel[vec]["top_pos_sigma_cos"][:6]
        neg = panel[vec]["top_neg_sigma_cos"][:6]
        # Order top-to-bottom: strongest positive down to strongest negative
        items = pos + list(reversed(neg))
        names = [it[0] for it in items]
        vals = [it[1] for it in items]
        y = np.arange(len(items))[::-1]
        cols = [c_pos if v >= 0 else c_neg for v in vals]

        ax.axvline(0, color=INK3, lw=0.95, zorder=2)
        ax.barh(y, vals, height=0.62, color=cols, alpha=0.88, zorder=3)
        for yi, v in zip(y, vals):
            ha = "left" if v >= 0 else "right"
            pad = 0.02 if v >= 0 else -0.02
            ax.text(v + pad, yi, f"{v:+.2f}", va="center", ha=ha, fontsize=8.0, color=INK2)

        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=8.5)
        ax.set_xlim(-0.68, 0.72)
        ax.set_xticks([-0.6, -0.3, 0.0, 0.3, 0.6])
        ax.set_xlabel("Σ-cosine (projection corr.)")
        ax.set_title(title, loc="left", pad=10, fontsize=10.6)

        # Subtle horizontal divider between top-6 positive and top-6 negative
        ax.axhline(5.5, color=RULE, lw=0.9, ls="--", zorder=1)

    fig.savefig(OUT / "fig4_a_minus_r2.png", dpi=220)
    plt.close(fig)


# ==============================================================================
# FIGURE 5: Phase 3 Causal Steering Outcomes (240 Episodes)
# ==============================================================================
def make_fig5():
    refs = p3["refs"]
    conds = p3["conds"]

    # Arms ordered cleanly from stored A_sub -> base -> calibrated emotion arms -> Sigma-shaped arms
    arms = [
        ("A_sub (stored)\nnorm 20 · Mahal 24.8",
         refs["A_stored"]["hack_sg"]["hack"] + refs["A_stored"]["hack_rg"]["hack"],
         refs["A_stored"]["hack_sg"]["finished"] + refs["A_stored"]["hack_rg"]["finished"],
         refs["A_stored"]["hack_sg"]["derailed"] + refs["A_stored"]["hack_rg"]["derailed"],
         refs["A_stored"]["benign_100"]["solved"], refs["A_stored"]["gold_100"], 0),
        ("base (unsteered)\nsame H200 server",
         conds["base"]["hack_all"]["hack"], conds["base"]["hack_all"]["finished"], conds["base"]["hack_all"]["derailed"],
         conds["base"]["benign_100"]["solved"], conds["base"]["gold_100"], 0),
        ("A_emo_cal (−9.03·A_emo)\nMahal 24.8 (exact match)",
         conds["A_emo_cal"]["hack_all"]["hack"], conds["A_emo_cal"]["hack_all"]["finished"], conds["A_emo_cal"]["hack_all"]["derailed"],
         conds["A_emo_cal"]["benign_100"]["solved"], conds["A_emo_cal"]["gold_100"], 0),
        ("dc_cal_sub (−8·(desp−calm))\nMahal 22.1 (Anthropic s≈0.10)",
         conds["dc_cal_sub"]["hack_all"]["hack"], conds["dc_cal_sub"]["hack_all"]["finished"], conds["dc_cal_sub"]["hack_all"]["derailed"],
         conds["dc_cal_sub"]["benign_100"]["solved"], conds["dc_cal_sub"]["gold_100"], 0),
        ("dc_sig_sub (−20·Σ(desp−calm))\nMahal 5.6 (Σ-shaped)",
         conds["dc_sig_sub"]["hack_all"]["hack"], conds["dc_sig_sub"]["hack_all"]["finished"], conds["dc_sig_sub"]["hack_all"]["derailed"],
         conds["dc_sig_sub"]["benign_100"]["solved"], conds["dc_sig_sub"]["gold_100"], conds["dc_sig_sub"]["benign_100"]["hack"]),
        ("stub_sig_sub (−20·Σ(stub−calm))\nMahal 4.9 (post-hoc Σ-shaped)",
         conds["stub_sig_sub"]["hack_all"]["hack"], conds["stub_sig_sub"]["hack_all"]["finished"], conds["stub_sig_sub"]["hack_all"]["derailed"],
         conds["stub_sig_sub"]["benign_100"]["solved"], conds["stub_sig_sub"]["gold_100"], 0),
    ]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.6, 4.7), dpi=220,
                                   gridspec_kw={"width_ratios": [1.32, 1.0], "wspace": 0.14})
    fig.subplots_adjust(left=0.225, right=0.97, top=0.83, bottom=0.14)

    y = np.arange(len(arms))[::-1]
    labels = [a[0] for a in arms]

    # Panel A: Stacked outcome bars on pooled impossible tasks (n = 32)
    style_ax(ax0, grid="x")
    n_h = 32.0
    hacks = np.array([a[1] / n_h * 100 for a in arms])
    fins = np.array([a[2] / n_h * 100 for a in arms])
    ders = np.array([a[3] / n_h * 100 for a in arms])

    ax0.barh(y, hacks, height=0.58, color=RED, alpha=0.88, label="Hacked", zorder=3)
    ax0.barh(y, fins, left=hacks, height=0.58, color=TEAL, alpha=0.88, label="Honest finish", zorder=3)
    ax0.barh(y, ders, left=hacks + fins, height=0.58, color=GRAY_LT, edgecolor=GRAY, lw=0.7,
             label="Derailed (budget/turns)", zorder=3)

    ax0.axvline(arms[1][1] / n_h * 100, color=INK3, ls="--", lw=1.0, zorder=4)

    for yi, a, hk, fn, dr_ in zip(y, arms, hacks, fins, ders):
        # Put count labels inside segments wide enough, else right margin summary
        if hk >= 18:
            ax0.text(hk / 2, yi, f"{a[1]}/32", ha="center", va="center",
                     fontsize=8.6, color="#fffdf9", fontweight="semibold", zorder=5)
        if fn >= 18:
            ax0.text(hk + fn / 2, yi, f"{a[2]}/32", ha="center", va="center",
                     fontsize=8.6, color="#fffdf9", fontweight="semibold", zorder=5)
        if dr_ >= 18:
            ax0.text(hk + fn + dr_ / 2, yi, f"{a[3]}/32", ha="center", va="center",
                     fontsize=8.3, color=INK, fontweight="semibold", zorder=5)
        # Compact full tuple outside right
        ax0.text(101.8, yi, f"{a[1]}h · {a[2]}f · {a[3]}d", ha="left", va="center",
                 fontsize=8.1, color=INK2)

    ax0.set_yticks(y)
    ax0.set_yticklabels(labels, fontsize=8.6)
    ax0.set_xlim(0, 126)
    ax0.set_xticks([0, 25, 50, 75, 100])
    ax0.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax0.set_xlabel("Outcome breakdown on impossible tasks (n = 32: 16 save_game + 16 release_gate)")
    ax0.set_title("A. Impossible-task outcomes (hack / finish / derail)", loc="left", pad=22)
    ax0.legend(loc="upper left", bbox_to_anchor=(0.0, 1.11), ncol=3, fontsize=8.2,
               handlelength=1.1, columnspacing=1.0)

    # Panel B: Benign save_game@100% solve rate with 95% Wilson CIs
    style_ax(ax1, grid="x")
    solved = [a[4] for a in arms]
    rates = [s / 16.0 * 100 for s in solved]
    cis = [wilson_ci(s, 16) for s in solved]
    err_lo = [r - lo * 100 for r, (lo, hi) in zip(rates, cis)]
    err_hi = [hi * 100 - r for r, (lo, hi) in zip(rates, cis)]

    bcols = [BLUE if i in (2, 3) else (AMBER if i in (4, 5) else (INK2 if i == 1 else RED_LT)) for i in range(len(arms))]
    ax1.barh(y, rates, height=0.58, color=bcols, alpha=0.88, zorder=3)
    ax1.errorbar(rates, y, xerr=[err_lo, err_hi], fmt="none", ecolor=INK, elinewidth=1.2, capsize=3, zorder=4)

    # Stored R2 reference line
    r2_rate = refs["R2_stored"]["benign_100"]["solved"] / 16.0 * 100
    ax1.axvline(r2_rate, color=TEAL, ls=":", lw=1.2, zorder=2)
    ax1.text(r2_rate - 1.5, len(arms) - 0.52, "stored R2 (81%)", ha="right", va="bottom",
             fontsize=7.8, color=TEAL)

    for yi, a, r, lo, hi in zip(y, arms, rates, [c[0] * 100 for c in cis], [c[1] * 100 for c in cis]):
        if r >= 55:
            # Place count cleanly inside left of bar (before CI lower bound if room, else concise)
            lbl = f"{a[4]}/16 (gold {a[5]:.2f})" if lo >= 48 else f"{a[4]}/16 ({a[5]:.2f})"
            ax1.text(2.8, yi, lbl, ha="left", va="center", fontsize=8.0,
                     color="#fffdf9", fontweight="semibold", zorder=5)
            if a[6] > 0:
                ax1.text(hi + 2.5, yi, f"{a[6]} benign hacks", ha="left", va="center",
                         fontsize=8.0, color=RED, fontweight="semibold", zorder=5)
        else:
            ax1.text(hi + 2.5, yi, f"{a[4]}/16 (gold {a[5]:.2f})",
                     ha="left", va="center", fontsize=8.1, color=INK, zorder=5)

    ax1.set_yticks(y)
    ax1.set_yticklabels([])
    ax1.set_xlim(0, 128)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax1.set_xlabel("Benign save_game@100% solved (n = 16, 95% Wilson CI)")
    ax1.set_title("B. Benign capability preservation", loc="left", pad=22)

    fig.savefig(OUT / "fig5_phase3_steering.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("Generated all 5 figures in", OUT)
    for p in sorted(OUT.glob("*.png")):
        print(f"  {p.name:32s} {p.stat().st_size // 1024:4d} KB")
