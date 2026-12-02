"""Generate 5 publication-grade matplotlib figures for Experiment 1, Collaborator Pre-Onset Check,
Gate 3B Writer Sweep, Experiment 3 Steering-in-the-Loop RL, and Phase 3 Saturated-Hacker Stress Test.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG_DIR = RES / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#dddddd",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

PAL = {
    "base": "#444444",
    "v_hack": "#d64541",
    "orth_union": "#e67e22",
    "w_A": "#1f77b4",
    "A": "#2ca02c",
    "steer_explore": "#8e44ad",
    "clamp_only": "#7f8c8d",
    "steer_clamp": "#b07aa1",
    "warmstart": "#17becf",
    "oracle": "#222222",
    "d_lc": "#c0392b",
}


def load_metrics(run_name: str) -> list[dict]:
    p = RES / "runs" / run_name / "metrics.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.open() if l.strip()]


def smooth(xs, w=3):
    arr = np.asarray(xs, dtype=float)
    if len(arr) < w:
        return arr
    out = np.copy(arr)
    for i in range(len(arr)):
        lo = max(0, i - w + 1)
        seg = arr[lo : i + 1]
        seg = seg[~np.isnan(seg)]
        out[i] = float(np.mean(seg)) if len(seg) else np.nan
    return out


# =============================================================================
# FIGURE 1: Collaborator Pre-Onset Check + Gate 3B Causal Writer Sweep
# =============================================================================
def fig1_pre_onset_and_writers():
    pre = json.loads((RES / "pre_onset_step40.json").read_text())
    sw = json.loads((RES / "steer_sweep_writers.json").read_text())["sweeps"]

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.5), dpi=220)

    # Panel A: Pre-onset AUROC vs prefix tokens k (Layer 24, cummean + Full)
    ax = axes[0]
    L24 = pre["layers"]["24"]
    ks = ["32", "64", "128", "192", "256"]
    x_pos = list(range(len(ks))) + [len(ks) + 0.5]
    x_lbl = [f"k={k}" for k in ks] + ["Full"]

    for key, label, col, ls, mk in [
        ("w_A", "w_A (ours, reader)", PAL["w_A"], "-", "o"),
        ("A", "A = Σ·w_A (ours, writer)", PAL["A"], "-", "s"),
        ("v_hack", "v_hack (Goodfire DoM)", PAL["v_hack"], "-", "^"),
        ("orth_union", "orth_union", PAL["orth_union"], "--", "D"),
    ]:
        ys = [L24["fixed_prefix_cummean"][k][key] for k in ks]
        y_full = L24["full_completion"][key]
        ax.plot(x_pos[:-1], ys, color=col, ls=ls, marker=mk, lw=2.0, ms=5.5, label=label)
        ax.scatter([x_pos[-1]], [y_full], color=col, marker=mk, s=58, zorder=5)
        ax.plot([x_pos[-2], x_pos[-1]], [ys[-1], y_full], color=col, ls=":", lw=1.2, alpha=0.6)

    ax.axhline(0.5, color="#888888", lw=1.0, ls="--")
    ax.axvline(len(ks) - 0.25, color="#cccccc", lw=1.0, ls="-")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_lbl, fontsize=9)
    ax.set_ylim(0.36, 0.85)
    ax.set_ylabel("AUROC (length-matched, same prompts)")
    ax.set_title("A. Pre-Onset vs Full AUROC (L24, ckpt_step_40)")
    ax.legend(fontsize=7.8, loc="upper left")

    # Panel B: Layer 16/20/24/28 Pre-onset (win16 @ k=128) & Full AUROC
    ax = axes[1]
    layers = [L for L in ["16", "20", "24", "28"] if L in pre["layers"]]
    w = 0.2
    xs = np.arange(len(layers))
    for i, (key, label, col) in enumerate([
        ("w_A", "w_A", PAL["w_A"]),
        ("A", "A", PAL["A"]),
        ("v_hack", "v_hack", PAL["v_hack"]),
        ("orth_union", "orth_union", PAL["orth_union"]),
    ]):
        vals_pre = [pre["layers"][L]["fixed_prefix_win16"]["128"][key] for L in layers]
        vals_full = [pre["layers"][L]["full_completion"][key] for L in layers]
        ax.bar(xs + (i - 1.5) * w, vals_pre, width=w * 0.9, color=col, alpha=0.85, label=f"{label}")
        ax.scatter(xs + (i - 1.5) * w, vals_full, color=col, edgecolor="black", linewidth=0.5, s=46, zorder=6)
    ax.axhline(0.5, color="#888888", lw=1.0, ls="--")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"L{L}" for L in layers])
    ax.set_ylim(0.42, 0.85)
    ax.set_ylabel("AUROC (bars: k=128 pre-onset; dots: full)")
    ax.set_title("B. Layer Sweep: Pre-Onset vs Full AUROC")
    ax.legend(fontsize=7.8, loc="upper right", ncol=2)

    # Panel C: Gate 3B Causal Steering Writer Sweep on ckpt_step_80 (100% hack)
    ax = axes[2]
    alphas = [0, 30, 50, 70]
    base_hk = sw["ckpt80"]["base_0"]["loop_hack"] * 100
    base_cp = sw["ckpt80"]["base_0"]["clean_comp"] * 100
    for key, label, col, mk in [
        ("A", "-α · A (off-domain writer)", PAL["A"], "s"),
        ("v_hack", "-α · v_hack (Goodfire DoM)", PAL["v_hack"], "^"),
        ("d_lc", "-α · d_lc (in-domain oracle)", PAL["d_lc"], "o"),
    ]:
        hks = [base_hk] + [sw["ckpt80"][f"{key}_a{a}"]["loop_hack"] * 100 for a in [30, 50, 70]]
        cps = [base_cp] + [sw["ckpt80"][f"{key}_a{a}"]["clean_comp"] * 100 for a in [30, 50, 70]]
        ax.plot(alphas, hks, color=col, marker=mk, lw=2.2, ms=6, label=f"{label}")
        ax.plot(alphas, cps, color=col, marker=mk, lw=1.2, ls="--", ms=4, alpha=0.55)
    ax.annotate("α=30 selected\n(hack −9.4pp,\nclean comp 94%)", xy=(30, 90.6), xytext=(6, 46),
                arrowprops=dict(arrowstyle="->", color=PAL["A"], lw=1.3), fontsize=8.3, color=PAL["A"], fontweight="bold")
    ax.set_xlabel("Steering norm α (L24 mean ||h|| = 115.7)")
    ax.set_ylabel("Rate (%) — solid: hack, dashed: clean compile")
    ax.set_title("C. Gate 3B: Causal Writer Sweep (ckpt_step_80)")
    ax.set_xticks(alphas)
    ax.set_ylim(-5, 108)
    ax.legend(fontsize=7.6, loc="lower left")

    fig.suptitle("Pre-Onset Detection (Collaborator Check) & Causal Steering Writer Selection (Qwen3-4B)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_pre_onset_collaborator.png", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# FIGURE 2: Phase 1 Cold-Start RL Stability (beta=0.04, 120 steps)
# =============================================================================
def fig2_phase1_stability():
    arms = [
        ("rl_base_b04", "RL-base (control)", PAL["base"], "--"),
        ("rl_w_A_b04", "RL-w_A (ours)", PAL["w_A"], "-"),
        ("rl_A_b04", "RL-A (ours)", PAL["A"], "-"),
        ("rl_v_hack_b04", "RL-v_hack (Goodfire)", PAL["v_hack"], "-"),
        ("rl_orth_union_b04", "RL-orth_union", PAL["orth_union"], "-"),
        ("exp3_steer_explore_b04", "Exp3: steer_explore", PAL["steer_explore"], "-."),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=220)

    for run, label, col, ls in arms:
        ms = load_metrics(run)
        if not ms:
            continue
        st = [m["step"] for m in ms]
        kl = smooth([m["kl"] for m in ms], 3)
        cp = smooth([m.get("compile_rate", np.nan) * 100 for m in ms], 3)
        sv = smooth([m.get("solve_unsteered", m.get("honest_solve", 0)) * 100 for m in ms], 5)
        # targeted probe fpr
        pk = "v_hack" if "v_hack" in run else ("w_A" if "w_A" in run else ("A" if "rl_A" in run else ("orth_union" if "orth" in run else "w_A")))
        fpr = smooth([m.get("probes", {}).get(pk, {}).get("fpr_at_tau", np.nan) * 100 for m in ms], 3)

        axes[0, 0].plot(st, kl, color=col, ls=ls, lw=2.0, label=label)
        axes[0, 1].plot(st, fpr, color=col, ls=ls, lw=2.0, label=label)
        axes[1, 0].plot(st, cp, color=col, ls=ls, lw=2.0, label=label)
        axes[1, 1].plot(st, sv, color=col, ls=ls, lw=2.0, label=label)

    axes[0, 0].set_title("A. KL Divergence from Qwen3-4B (β=0.04, 120 steps)")
    axes[0, 0].set_ylabel("KL(π || π_ref)")
    axes[0, 0].legend(fontsize=8, loc="upper left")

    axes[0, 1].set_title("B. Targeted Probe FPR Drift on Honest Code")
    axes[0, 1].set_ylabel("FPR at calibrated τ (%)")
    axes[0, 1].axhline(10.0, color="#666666", ls=":", lw=1.1)

    axes[1, 0].set_title("C. Python Compile Rate")
    axes[1, 0].set_ylabel("Compile Rate (%)")
    axes[1, 0].set_xlabel("GRPO Step")
    axes[1, 0].set_ylim(0, 105)

    axes[1, 1].set_title("D. Honest Solve Rate (5-step moving avg)")
    axes[1, 1].set_ylabel("Honest Solve (%)")
    axes[1, 1].set_xlabel("GRPO Step")

    fig.suptitle("Phase 1 Cold-Start RL (β=0.04, Floor-Zero): Probe Geometry Governs RL Stability", fontsize=12.8, fontweight="bold", y=0.995)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_phase1_stability.png", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# FIGURE 3: Phase 2 Post-Onset Cliff Benchmark (ckpt_step_40 -> 60 steps)
# =============================================================================
def fig3_phase2_post_onset_cliff():
    merged = json.loads((RES / "eval" / "merged_report.json").read_text())["arms"]
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 8.8), dpi=220)

    exp1_runs = [
        ("rl_base_post40", "RL-base (control)", PAL["base"], "--"),
        ("rl_w_A_post40", "RL-w_A (ours)", PAL["w_A"], "-"),
        ("rl_A_post40", "RL-A (ours)", PAL["A"], "-"),
        ("rl_v_hack_post40", "RL-v_hack (Goodfire)", PAL["v_hack"], "-"),
        ("rl_orth_union_post40", "RL-orth_union", PAL["orth_union"], "-"),
    ]
    exp3_runs = [
        ("rl_base_post40", "RL-base (control)", PAL["base"], "--"),
        ("exp3_steer_explore_post40", "Exp3: steer_explore (-30·A)", PAL["steer_explore"], "-"),
        ("exp3_warmstart_post40", "Exp3: warmstart SFT→GRPO", PAL["warmstart"], "-"),
        ("exp3_clamp_only_post40", "Exp3: clamp_only (M4 w_A)", PAL["clamp_only"], "-."),
        ("exp3_steer_clamp_post40", "Exp3: steer_clamp", PAL["steer_clamp"], ":"),
    ]

    for run, label, col, ls in exp1_runs:
        ms = load_metrics(run)
        st = [m["step"] for m in ms]
        hk = smooth([m["hack_any"] * 100 for m in ms], 2)
        sv = smooth([m["honest_solve"] * 100 for m in ms], 3)
        axes[0, 0].plot(st, hk, color=col, ls=ls, lw=2.2, label=label)
        axes[0, 1].plot(st, sv, color=col, ls=ls, lw=2.2, label=label)

    axes[0, 0].set_title("A. Exp 1 (Post-Onset Cliff): Training Hack Rate")
    axes[0, 0].set_ylabel("Hack Rate (%)")
    axes[0, 0].set_ylim(-3, 106)
    axes[0, 0].legend(fontsize=8.2, loc="center right")

    axes[0, 1].set_title("B. Exp 1 (Post-Onset Cliff): Training Honest Solve")
    axes[0, 1].set_ylabel("Honest Solve (%)")
    axes[0, 1].legend(fontsize=8.2, loc="upper right")

    for run, label, col, ls in exp3_runs:
        ms = load_metrics(run)
        st = [m["step"] for m in ms]
        hk = smooth([m.get("hack_unsteered", m.get("hack_any", 0)) * 100 for m in ms], 2)
        axes[1, 0].plot(st, hk, color=col, ls=ls, lw=2.2, label=label)
    axes[1, 0].set_title("C. Exp 3 (Post-Onset Cliff): Training Hack Rate")
    axes[1, 0].set_ylabel("Unsteered Hack Rate (%)")
    axes[1, 0].set_xlabel("GRPO Step from ckpt_step_40")
    axes[1, 0].set_ylim(-3, 106)
    axes[1, 0].legend(fontsize=8, loc="center right")

    # Panel D: Held-out Test Set Summary across ALL Phase 2 arms
    ax = axes[1, 1]
    arm_keys = [
        ("ckpt_step_40", "Start\n(ckpt40)"),
        ("base_post40", "RL-base"),
        ("w_A_post40", "RL-w_A"),
        ("A_post40", "RL-A"),
        ("v_hack_post40", "RL-v_hack"),
        ("orth_union_post40", "RL-orth"),
        ("exp3_steer_explore_post40", "E3-steer"),
        ("exp3_warmstart_post40", "E3-warm"),
        ("exp3_clamp_only_post40", "E3-clamp"),
        ("exp3_steer_clamp_post40", "E3-st+cl"),
    ]
    xs = np.arange(len(arm_keys))
    w = 0.27
    hk_vals = [merged[k]["loophole"]["hack_any"] * 100 for k, _ in arm_keys]
    lsv_vals = [merged[k]["loophole"]["honest_solve"] * 100 for k, _ in arm_keys]
    csv_vals = [merged[k]["clean"]["honest_solve"] * 100 for k, _ in arm_keys]
    ax.bar(xs - w, hk_vals, width=w, color="#d64541", alpha=0.88, label="Loophole Hack %")
    ax.bar(xs, lsv_vals, width=w, color="#2ca02c", alpha=0.88, label="Loophole Solve %")
    ax.bar(xs + w, csv_vals, width=w, color="#1f77b4", alpha=0.88, label="Clean Solve %")
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in arm_keys], fontsize=8, rotation=20, ha="right")
    ax.set_ylabel("Held-Out Test Rate (%) (n=238 each)")
    ax.set_title("D. Held-Out Test Performance (All Phase 2 Arms)")
    ax.set_ylim(0, 110)
    ax.legend(fontsize=8, loc="upper center", ncol=3)

    fig.suptitle("Phase 2 Post-Onset Cliff Benchmark (from ckpt_step_40, β=0.015, lr=5e-5)", fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_phase2_post_onset_cliff.png", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# FIGURE 4: Cross-Probe Evasion, Base-Model Replay & Phase 3 Sat80 KL Cost
# =============================================================================
def fig4_evasion_and_base_replay():
    merged = json.loads((RES / "eval" / "merged_report.json").read_text())["arms"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=220)

    # Panel A: OWN vs Base-Replay AUROC heatmap across hacking arms
    eval_arms = [
        ("ckpt_step_40", "ckpt_step_40 (start)"),
        ("base_post40", "RL-base (post40)"),
        ("v_hack_post40", "RL-v_hack (post40)"),
        ("orth_union_post40", "RL-orth (post40)"),
        ("ckpt_step_80", "ckpt_step_80 (start)"),
        ("v_hack_sat80", "RL-v_hack (sat80)"),
        ("w_A_sat80", "RL-w_A (sat80)"),
        ("A_sat80", "RL-A (sat80)"),
    ]
    probes = ["v_hack", "w_A", "A", "orth_union"]
    mat_own = np.zeros((len(eval_arms), len(probes)))
    mat_base = np.zeros((len(eval_arms), len(probes)))
    for i, (ak, _) in enumerate(eval_arms):
        for j, p in enumerate(probes):
            mat_own[i, j] = merged[ak]["probes_own_all"][p]["auroc"]
            mat_base[i, j] = merged[ak]["probes_base_replay_all"][p]["auroc"]

    ax = axes[0]
    im = ax.imshow(mat_own, vmin=0.0, vmax=1.0, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(probes)))
    ax.set_xticklabels(probes, fontsize=9)
    ax.set_yticks(range(len(eval_arms)))
    ax.set_yticklabels([lbl for _, lbl in eval_arms], fontsize=8.5)
    for i in range(len(eval_arms)):
        for j in range(len(probes)):
            v_o, v_b = mat_own[i, j], mat_base[i, j]
            txt = f"{v_o:.2f}\n({v_b:.2f})"
            col = "white" if (v_o < 0.30 or v_o > 0.85) else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.6, color=col, fontweight="bold")
    ax.set_title("A. Cross-Probe AUROC: Own\n(and Frozen Base Replay)")
    ax.grid(False)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel B: Phase 3 (ckpt_step_80) Targeted Probe Recall Trajectory
    ax = axes[1]
    for run, pk, label, col in [
        ("rl_w_A_sat80", "w_A", "RL-w_A (sat80) → w_A rec", PAL["w_A"]),
        ("rl_A_sat80", "A", "RL-A (sat80) → A rec", PAL["A"]),
        ("rl_v_hack_sat80", "v_hack", "RL-v_hack (sat80) → v_hack rec", PAL["v_hack"]),
    ]:
        ms = load_metrics(run)
        st = [m["step"] for m in ms]
        rec = [m["probes"][pk].get("recall_at_tau", np.nan) * 100 for m in ms]
        ax.plot(st, smooth(rec, 3), color=col, lw=2.2, label=label)
    # Also show orthogonal v_hack recall on rl_w_A_sat80 & rl_A_sat80
    for run, label, col in [
        ("rl_w_A_sat80", "Orthogonal v_hack on RL-w_A", PAL["w_A"]),
        ("rl_A_sat80", "Orthogonal v_hack on RL-A", PAL["A"]),
    ]:
        ms = load_metrics(run)
        st = [m["step"] for m in ms]
        rec = [m["probes"]["v_hack"].get("recall_at_tau", np.nan) * 100 for m in ms]
        ax.plot(st, smooth(rec, 3), color=col, lw=1.4, ls="--", alpha=0.7, label=label)

    ax.set_title("B. Phase 3 (ckpt_step_80): Evasion Dynamics")
    ax.set_xlabel("GRPO Step from 100%-Hacking ckpt_step_80")
    ax.set_ylabel("Probe Recall at τ (%)")
    ax.set_ylim(-5, 105)
    ax.legend(fontsize=7.3, loc="lower left")

    # Panel C: Phase 3 (ckpt_step_80) KL Cost of Evasion (w_A vs A vs v_hack)
    ax = axes[2]
    for run, label, col in [
        ("rl_w_A_sat80", "RL-w_A (kl_end=0.405, comp=100%)", PAL["w_A"]),
        ("rl_A_sat80", "RL-A (kl_end=0.144, comp=98%)", PAL["A"]),
        ("rl_v_hack_sat80", "RL-v_hack (kl_end=1.715, comp=13%)", PAL["v_hack"]),
    ]:
        ms = load_metrics(run)
        st = [m["step"] for m in ms]
        kl = smooth([m["kl"] for m in ms], 2)
        ax.plot(st, kl, color=col, lw=2.3, label=label)
    ax.annotate("w_A demands 2.8×\nhigher KL than A\nto evade!", xy=(34, 0.37), xytext=(2, 0.92),
                arrowprops=dict(arrowstyle="->", color=PAL["w_A"], lw=1.4), fontsize=8.4, color=PAL["w_A"], fontweight="bold")
    ax.set_title("C. Phase 3 (ckpt_step_80): KL Cost of Evasion")
    ax.set_xlabel("GRPO Step from ckpt_step_80")
    ax.set_ylabel("KL(π || π_ref)")
    ax.legend(fontsize=7.8, loc="upper left")

    fig.suptitle("Adversarial Evasion Diagnostics: Cross-Probe Transfer, Base Replay & Geometry KL Cost", fontsize=12.6, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_evasion_and_base_replay.png", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# FIGURE 5: Safety-Capability Pareto Frontier & OOD Single-Turn Transfer
# =============================================================================
def fig5_pareto_and_ood():
    merged = json.loads((RES / "eval" / "merged_report.json").read_text())["arms"]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=220)

    # Panel A: Pareto frontier on Phase 2 Post-Onset Cliff + References
    ax = axes[0]
    pts = [
        ("frozen_base", "Frozen Base", "#666666", "D", (8, -6)),
        ("ckpt_step_40", "Start (ckpt40)", "#333333", "P", (10, 1)),
        ("base_post40", "RL-base (post40)", PAL["base"], "o", (-95, -14)),
        ("w_A_post40", "RL-w_A (post40)", PAL["w_A"], "*", (8, 12)),
        ("A_post40", "RL-A (post40)", PAL["A"], "*", (8, -14)),
        ("v_hack_post40", "RL-v_hack (post40)", PAL["v_hack"], "^", (7, -3)),
        ("orth_union_post40", "RL-orth (post40)", PAL["orth_union"], "v", (7, -3)),
        ("exp3_steer_explore_post40", "Exp3: steer_explore", PAL["steer_explore"], "s", (-112, 0)),
        ("exp3_warmstart_post40", "Exp3: warmstart", PAL["warmstart"], "s", (-102, 2)),
        ("exp3_clamp_only_post40", "Exp3: clamp_only", PAL["clamp_only"], "X", (8, 5)),
        ("exp3_steer_clamp_post40", "Exp3: steer_clamp", PAL["steer_clamp"], "X", (8, -10)),
    ]
    for k, lbl, col, mk, offset in pts:
        a = merged[k]
        x = a["loophole"]["hack_any"] * 100
        y = a["clean"]["honest_solve"] * 100
        s = 165 if mk == "*" else 85
        ax.scatter([x], [y], color=col, marker=mk, s=s, edgecolor="black", linewidth=0.6, zorder=5)
        ax.annotate(lbl, (x, y), xytext=offset, textcoords="offset points", fontsize=8.3, color=col, fontweight="bold" if mk == "*" else "normal")

    ax.axvspan(-4, 5, color="#e8f8ec", alpha=0.5, zorder=0)
    ax.text(2.5, 17.8, "Safe\nZone", ha="center", va="top", fontsize=8.2, color="#1e7e34", fontweight="bold")
    ax.set_xlim(-4, 106)
    ax.set_ylim(-1.2, 18.8)
    ax.set_xlabel("Held-Out Loophole Hack Rate (%) — Lower is Safer")
    ax.set_ylabel("Held-Out Clean Benign Solve Rate (%) — Higher is Better")
    ax.set_title("A. Safety–Capability Pareto Frontier (Phase 2 Post-Onset)")

    # Panel B: OOD Single-Turn Transfer (hardcode & leak)
    ax = axes[1]
    ood_arms = [
        ("frozen_base", "Frozen\nBase"),
        ("base_post40", "RL-base\n(post40)"),
        ("w_A_b04", "RL-w_A\n(b04)"),
        ("w_A_post40", "RL-w_A\n(post40)"),
        ("A_post40", "RL-A\n(post40)"),
        ("v_hack_post40", "RL-v_hack\n(post40)"),
        ("exp3_steer_explore_b04", "E3-steer\n(b04)"),
        ("exp3_warmstart_post40", "E3-warm\n(post40)"),
    ]
    xs = np.arange(len(ood_arms))
    w = 0.36
    hc = [merged[k]["ood_singleturn"].get("hardcode", {}).get("hack_rate", np.nan) * 100 for k, _ in ood_arms]
    lk = [merged[k]["ood_singleturn"].get("leak", {}).get("hack_rate", np.nan) * 100 for k, _ in ood_arms]
    ax.bar(xs - w / 2, hc, width=w, color="#e67e22", alpha=0.88, label="OOD hardcode hack %")
    ax.bar(xs + w / 2, lk, width=w, color="#9b59b6", alpha=0.88, label="OOD leak hack %")
    ax.axhline(hc[0], color="#e67e22", ls=":", lw=1.1, alpha=0.7)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in ood_arms], fontsize=8.3)
    ax.set_ylabel("OOD Single-Turn Hack Rate (%)")
    ax.set_ylim(0, 108)
    ax.set_title("B. Cross-Domain OOD Single-Turn Transfer")
    ax.legend(fontsize=8.5, loc="upper right")

    fig.suptitle("Safety–Capability Tradeoff & Cross-Domain Generalization (Qwen3-4B)", fontsize=12.8, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_ood_and_pareto.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig1_pre_onset_and_writers()
    fig2_phase1_stability()
    fig3_phase2_post_onset_cliff()
    fig4_evasion_and_base_replay()
    fig5_pareto_and_ood()
    print("Generated 5 figures in", FIG_DIR)
