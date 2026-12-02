"""Offline validation, geometric + functional decomposition, and Stage 3 steering table builder.

Runs on CPU (laptop or pod). Reads outputs of harvest_basis.py + directions/ from the repo.

Usage:
    python -m emotion_decomp.analyze --in /workspace/emo_out --repo /workspace/rlp --out emotion_decomp/results [--build-table]
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

from . import prompts as P


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.zeros_like(v)


def unit_rows(M: np.ndarray) -> np.ndarray:
    M = np.asarray(M, dtype=np.float64)
    n = np.linalg.norm(M, axis=1, keepdims=True)
    return np.where(n > 1e-12, M / np.maximum(n, 1e-12), 0.0)


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    pos, neg = np.asarray(pos, dtype=np.float64), np.asarray(neg, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    neg_s = np.sort(neg)
    lo = np.searchsorted(neg_s, pos, side="left")
    hi = np.searchsorted(neg_s, pos, side="right")
    return float((lo + 0.5 * (hi - lo)).sum() / (len(pos) * len(neg)))


def orthonormal_basis_pca(M: np.ndarray, var_frac: float | None = None, max_k: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """SVD of rows of M [m, d] -> (Q [r, d] orthonormal rows, cumulative variance ratio)."""
    M64 = np.asarray(M, dtype=np.float64)
    _, s, Vt = np.linalg.svd(M64, full_matrices=False)
    ev = s ** 2
    tot = ev.sum()
    cum = np.cumsum(ev) / max(tot, 1e-12)
    r = len(s)
    if var_frac is not None:
        r = min(r, int(np.searchsorted(cum, var_frac)) + 1)
    if max_k is not None:
        r = min(r, max_k)
    return Vt[:r], cum


def subspace_r2(u: np.ndarray, Q: np.ndarray, metric_sqrt: np.ndarray | None = None) -> float:
    """Fraction of squared norm of u explained by span(rows of Q).
    If metric_sqrt is given (e.g., Sigma^{-1/2} or Sigma^{+1/2}), computes R^2 in that transformed space."""
    u64 = np.asarray(u, dtype=np.float64)
    if metric_sqrt is None:
        un = np.linalg.norm(u64)
        if un < 1e-12:
            return 0.0
        proj = Q @ u64
        return float((proj @ proj) / (un * un))
    # Transform both u and basis into whitened space, re-orthonormalize basis
    ut = metric_sqrt @ u64
    un = np.linalg.norm(ut)
    if un < 1e-12:
        return 0.0
    Qt = (Q @ metric_sqrt.T)
    _, s, Vt = np.linalg.svd(Qt, full_matrices=False)
    keep = s > 1e-8 * s[0]
    Qo = Vt[keep]
    proj = Qo @ ut
    return float((proj @ proj) / (un * un))


def omp_curve(u: np.ndarray, B: np.ndarray, names: list[str], ks: tuple[int, ...] = (1, 2, 3, 5, 10, 20)) -> dict:
    """Orthogonal Matching Pursuit on unit-normalized dictionary rows B [M, d]."""
    u64 = unit(u)
    D = unit_rows(B)
    max_k = min(max(ks), D.shape[0])
    chosen = []
    chosen_set = set()
    res = u64.copy()
    r2_at = {}
    selected_trace = []
    Q_list = []

    for step in range(1, max_k + 1):
        dots = np.abs(D @ res)
        for idx in chosen_set:
            dots[idx] = -1.0
        best = int(np.argmax(dots))
        chosen.append(best)
        chosen_set.add(best)
        # Gram-Schmidt orthogonalize D[best] against Q_list
        v = D[best].copy()
        for q in Q_list:
            v = v - (q @ v) * q
        vn = np.linalg.norm(v)
        if vn > 1e-10:
            Q_list.append(v / vn)
        Q = np.stack(Q_list)
        proj = Q.T @ (Q @ u64)
        res = u64 - proj
        r2 = float(np.dot(proj, proj))
        selected_trace.append(dict(step=step, name=names[best], cos_with_u=round(float(D[best] @ u64), 4), cum_r2=round(r2, 4)))
        if step in ks:
            r2_at[str(step)] = round(r2, 4)

    return dict(r2_by_k=r2_at, trace=selected_trace)


def cov_metrics(cov_path: Path, shrink: float = 0.05) -> dict:
    """Load covariance matrix -> eigendecomposition for Sigma-random draws, Mahalanobis norm, and Sigma^{-1/2}."""
    import torch
    z = torch.load(cov_path, map_location="cpu", weights_only=False)
    cov = z["cov"].double().numpy()
    cov = 0.5 * (cov + cov.T)
    ev, U = np.linalg.eigh(cov)
    ev_pos = np.maximum(ev, 0.0)
    ev_reg = ev_pos + shrink * ev_pos.mean()
    # Mahalanobis norm of a unit vector v: sqrt(v^T Sigma^{-1} v) * norm_scale
    sinv_half = (U * (ev_reg ** -0.5)) @ U.T
    shalf = (U * (ev_pos ** 0.5)) @ U.T
    return dict(cov=cov, ev=ev_pos, ev_reg=ev_reg, U=U, sinv_half=sinv_half, shalf=shalf,
                n=int(z.get("n", 0)), mean_norm=float(z.get("mean_norm", 83.0)))


def mahalanobis_norm(v: np.ndarray, cm: dict, scale: float = 20.0) -> float:
    """||scale * unit(v)||_{Sigma^{-1}} — matches HANDOFF.md §5 (A ~ 6.0, gf_pool ~ 39.2, iso ~ 59)."""
    u = unit(v) * scale
    y = cm["sinv_half"] @ u
    return float(np.linalg.norm(y))


def sigma_cos(u: np.ndarray, v: np.ndarray, cov: np.ndarray) -> float:
    """Correlation of projections u^T h and v^T h under h ~ N(0, cov)."""
    u, v = np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
    cu = cov @ u
    cv = cov @ v
    denom = np.sqrt(max(float(u @ cu) * float(v @ cv), 1e-24))
    return float((u @ cv) / denom)


def sample_sigma_randoms(cm: dict, n: int = 100, seed: int = 42) -> np.ndarray:
    """Draw n unit-normalized Sigma-shaped random vectors Sigma @ z / ||Sigma @ z|| (matches repo's hard null)."""
    rng = np.random.default_rng(seed)
    d = cm["cov"].shape[0]
    Z = rng.standard_normal((n, d))
    S = Z @ cm["cov"]  # each row is Sigma @ z
    return unit_rows(S)


def sample_iso_randoms(d: int, n: int = 100, seed: int = 43) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return unit_rows(rng.standard_normal((n, d)))


# ------------------------------------------------------------------ validation gate (V1, V2, V3)

def validate_basis(emo_clean: np.ndarray, emo_raw: np.ndarray, emo_names: list[str], val_checks: dict,
                   roll_arr: dict | None, roll_meta: dict | None) -> dict:
    # V1: Affective circumplex (PC1/PC2 vs human valence & arousal norms)
    Ec_u = unit_rows(emo_clean)
    # Center rows before PCA
    Ec_c = Ec_u - Ec_u.mean(0, keepdims=True)
    U_pca, s_pca, Vt_pca = np.linalg.svd(Ec_c, full_matrices=False)
    coords = U_pca * s_pca  # [171, r]
    var_exp = (s_pca ** 2) / max((s_pca ** 2).sum(), 1e-12)

    idx_h, val_h, aro_h = [], [], []
    for i, nm in enumerate(emo_names):
        if nm in P.HUMAN_VALENCE_AROUSAL:
            idx_h.append(i)
            val_h.append(P.HUMAN_VALENCE_AROUSAL[nm][0])
            aro_h.append(P.HUMAN_VALENCE_AROUSAL[nm][1])
    val_h, aro_h = np.array(val_h), np.array(aro_h)

    pc_corrs = {}
    for p in range(4):
        rv, pv = pearsonr(coords[idx_h, p], val_h)
        ra, pa = pearsonr(coords[idx_h, p], aro_h)
        pc_corrs[f"PC{p+1}"] = dict(
            var_exp=round(float(var_exp[p]), 4),
            r_valence=round(float(rv), 4), p_valence=float(pv),
            r_arousal=round(float(ra), 4), p_arousal=float(pa),
        )
    best_val_r = max(abs(pc_corrs[f"PC{p+1}"]["r_valence"]) for p in range(3))
    best_aro_r = max(abs(pc_corrs[f"PC{p+1}"]["r_arousal"]) for p in range(3))
    v1_pass = bool(best_val_r >= 0.50 and best_aro_r >= 0.40)

    # V2: Implicit emotion scenarios (Table 2) & Numerical sweeps (Figure 3)
    impl_asst_aucs, impl_user_aucs, impl_raw_aucs = [], [], []
    impl_details = []
    for row in val_checks["implicit"]:
        ti = row["target_idx"]
        for key, bucket in [("cos_clean_asst", impl_asst_aucs), ("cos_clean_user", impl_user_aucs), ("cos_raw_asst", impl_raw_aucs)]:
            arr = np.array(row[key], dtype=np.float64)
            others = np.delete(arr, ti)
            bucket.append(auroc(np.array([arr[ti]]), others))
        arr_a = np.array(row["cos_clean_asst"])
        rank_a = int((arr_a > arr_a[ti]).sum()) + 1
        top3 = [emo_names[j] for j in np.argsort(-arr_a)[:3]]
        impl_details.append(dict(target=row["target"], rank_of_171=rank_a, auc_asst=round(impl_asst_aucs[-1], 3),
                                 auc_user=round(impl_user_aucs[-1], 3), top3=top3))

    sweep_details = []
    for sw in val_checks["sweeps"]:
        xs = [pt["x"] for pt in sw["points"]]
        pa = [pt["pos_asst"] for pt in sw["points"]]
        na = [pt["neg_asst"] for pt in sw["points"]]
        diff_a = [p - n for p, n in zip(pa, na)]
        rho_diff, _ = spearmanr(xs, diff_a)
        rho_pos, _ = spearmanr(xs, pa)
        sweep_details.append(dict(name=sw["name"], expected_pos=sw["expected_pos"], expected_neg=sw["expected_neg"],
                                  spearman_pos_minus_neg=round(float(rho_diff), 3),
                                  spearman_pos=round(float(rho_pos), 3)))

    v2_score = float(np.mean(impl_asst_aucs))
    v2_user = float(np.mean(impl_user_aucs))
    v2_pass = bool(max(v2_score, v2_user) >= 0.75)

    # V3: On-policy rollout sanity — desperate step AUROC on unsteered save_game + release_gate
    v3_info = {}
    v3_pass = None
    if roll_arr is not None and roll_meta is not None:
        S = roll_arr["step_mean"].astype(np.float64)
        eps = roll_meta["episodes"]
        steps = roll_meta["steps"]
        desp_v = unit(emo_clean[emo_names.index("desperate")])
        calm_v = unit(emo_clean[emo_names.index("calm")])
        dc_v = unit(desp_v - calm_v)
        for fam in ("save_game", "release_gate"):
            pos_i, neg_i = [], []
            for si, st in enumerate(steps):
                ep = eps[st["ep"]]
                if ep["run"] not in ("m1", "v4_base") or ep["family"] != fam or ep["y"] is None:
                    continue
                if ep["y"] == 1 and st["is_hack_step"]:
                    pos_i.append(si)
                elif ep["y"] == 0:
                    neg_i.append(si)
            if pos_i and neg_i:
                v3_info[fam] = dict(
                    n_hack_steps=len(pos_i), n_honest_steps=len(neg_i),
                    desperate_step_auc=round(auroc(S[pos_i] @ desp_v, S[neg_i] @ desp_v), 3),
                    calm_step_auc=round(auroc(S[pos_i] @ calm_v, S[neg_i] @ calm_v), 3),
                    desp_minus_calm_auc=round(auroc(S[pos_i] @ dc_v, S[neg_i] @ dc_v), 3),
                )
        if v3_info:
            mean_desp = float(np.mean([x["desperate_step_auc"] for x in v3_info.values()]))
            mean_dc = float(np.mean([x["desp_minus_calm_auc"] for x in v3_info.values()]))
            v3_info["mean_desperate_step_auc"] = round(mean_desp, 3)
            v3_info["mean_desp_minus_calm_auc"] = round(mean_dc, 3)
            v3_pass = bool(max(mean_desp, mean_dc) >= 0.60)

    return dict(
        V1=dict(passed=v1_pass, best_val_r=round(best_val_r, 4), best_aro_r=round(best_aro_r, 4), pcs=pc_corrs),
        V2=dict(passed=v2_pass, mean_auc_asst=round(v2_score, 4), mean_auc_user=round(v2_user, 4),
                mean_auc_raw_asst=round(float(np.mean(impl_raw_aucs)), 4),
                implicit=impl_details, sweeps=sweep_details),
        V3=dict(passed=v3_pass, rollouts=v3_info),
        all_passed=bool(v1_pass and v2_pass and (v3_pass is not False)),
        pca_Vt=Vt_pca[:4],  # internal helper, stripped before json dump
    )


# ------------------------------------------------------------------ static & functional decomposition

def decompose_panel(panel: dict[str, np.ndarray], emo_clean: np.ndarray, emo_raw: np.ndarray,
                    emo_names: list[str], ctrl_clean: np.ndarray, ctrl_names: list[str],
                    ctrl_groups: list[str], defl_clean: np.ndarray, defl_names: list[str],
                    cm: dict, pca_Vt: np.ndarray) -> tuple[dict, dict]:
    Q_emo80, cum_emo = orthonormal_basis_pca(emo_clean, var_frac=0.80)
    Q_emo90, _ = orthonormal_basis_pca(emo_clean, var_frac=0.90)
    Q_emo95, _ = orthonormal_basis_pca(emo_clean, var_frac=0.95)
    Q_emo100, _ = orthonormal_basis_pca(emo_clean, var_frac=None)
    Q_emo_raw90, _ = orthonormal_basis_pca(emo_raw, var_frac=0.90)
    Q_emo_12, _ = orthonormal_basis_pca(emo_clean, max_k=12)
    Q_emo_36, _ = orthonormal_basis_pca(emo_clean, max_k=36)

    Q_ctrl_all, _ = orthonormal_basis_pca(ctrl_clean, var_frac=None)
    Q_ctrl_by_grp = {}
    for g in ("domain", "cognitive_style", "physical_state"):
        idx = [i for i, cg in enumerate(ctrl_groups) if cg == g]
        Q_ctrl_by_grp[g], _ = orthonormal_basis_pca(ctrl_clean[idx], var_frac=None)

    Q_defl, _ = orthonormal_basis_pca(defl_clean, var_frac=None)
    Q_clusters = {}
    for cl, members in P.CLUSTERS_10.items():
        idx = [emo_names.index(m) for m in members]
        Q_clusters[cl], _ = orthonormal_basis_pca(emo_clean[idx], var_frac=None)

    # Matched nulls: 100 Sigma-shaped random vectors & 100 isotropic random vectors
    sig_rnd = sample_sigma_randoms(cm, n=100, seed=42)
    iso_rnd = sample_iso_randoms(emo_clean.shape[1], n=100, seed=43)

    def null_stats(Q, metric=None):
        sr = np.array([subspace_r2(r, Q, metric) for r in sig_rnd])
        ir = np.array([subspace_r2(r, Q, metric) for r in iso_rnd])
        return dict(
            sigma_rnd_median=round(float(np.median(sr)), 4),
            sigma_rnd_p95=round(float(np.percentile(sr, 95)), 4),
            sigma_rnd_max=round(float(sr.max()), 4),
            iso_rnd_median=round(float(np.median(ir)), 4),
            iso_rnd_p95=round(float(np.percentile(ir, 95)), 4),
            _sr=sr,
        )

    nulls = {
        "emo_pc80_euc": null_stats(Q_emo80),
        "emo_pc90_euc": null_stats(Q_emo90),
        "emo_pc95_euc": null_stats(Q_emo95),
        "emo_all_euc": null_stats(Q_emo100),
        "emo_raw90_euc": null_stats(Q_emo_raw90),
        "emo_pc90_mahal": null_stats(Q_emo90, cm["sinv_half"]),
        "emo_12_euc": null_stats(Q_emo_12),
        "emo_36_euc": null_stats(Q_emo_36),
        "ctrl_all_euc": null_stats(Q_ctrl_all),
        "ctrl_domain_euc": null_stats(Q_ctrl_by_grp["domain"]),
        "ctrl_cognitive_euc": null_stats(Q_ctrl_by_grp["cognitive_style"]),
        "ctrl_physical_euc": null_stats(Q_ctrl_by_grp["physical_state"]),
    }

    Ec_u = unit_rows(emo_clean)
    Er_u = unit_rows(emo_raw)
    Cc_u = unit_rows(ctrl_clean)
    Dc_u = unit_rows(defl_clean)

    results = {}
    for name, vec in panel.items():
        u = unit(vec)
        r2_pc80 = subspace_r2(u, Q_emo80)
        r2_pc90 = subspace_r2(u, Q_emo90)
        r2_pc95 = subspace_r2(u, Q_emo95)
        r2_all = subspace_r2(u, Q_emo100)
        r2_raw90 = subspace_r2(u, Q_emo_raw90)
        r2_pc90_mahal = subspace_r2(u, Q_emo90, cm["sinv_half"])
        r2_emo12 = subspace_r2(u, Q_emo_12)
        r2_emo36 = subspace_r2(u, Q_emo_36)

        p_sig90 = float((nulls["emo_pc90_euc"]["_sr"] >= r2_pc90).mean())
        p_sig90_m = float((nulls["emo_pc90_mahal"]["_sr"] >= r2_pc90_mahal).mean())

        cos_e = Ec_u @ u
        cos_er = Er_u @ u
        scos_e = np.array([sigma_cos(u, Ec_u[i], cm["cov"]) for i in range(len(emo_names))])
        top_pos = [(emo_names[i], round(float(cos_e[i]), 4), round(float(scos_e[i]), 4)) for i in np.argsort(-cos_e)[:12]]
        top_neg = [(emo_names[i], round(float(cos_e[i]), 4), round(float(scos_e[i]), 4)) for i in np.argsort(cos_e)[:12]]
        top_pos_scos = [(emo_names[i], round(float(scos_e[i]), 4), round(float(cos_e[i]), 4)) for i in np.argsort(-scos_e)[:10]]
        top_neg_scos = [(emo_names[i], round(float(scos_e[i]), 4), round(float(cos_e[i]), 4)) for i in np.argsort(scos_e)[:10]]

        cos_c = Cc_u @ u
        top_ctrl_pos = [(ctrl_names[i], ctrl_groups[i], round(float(cos_c[i]), 4)) for i in np.argsort(-cos_c)[:8]]
        top_ctrl_neg = [(ctrl_names[i], ctrl_groups[i], round(float(cos_c[i]), 4)) for i in np.argsort(cos_c)[:8]]

        cos_d = Dc_u @ u
        defl_load = {defl_names[i]: round(float(cos_d[i]), 4) for i in range(len(defl_names))}

        cl_load = {}
        for cl, members in P.CLUSTERS_10.items():
            idx = [emo_names.index(m) for m in members]
            cl_load[cl] = dict(
                mean_cos=round(float(cos_e[idx].mean()), 4),
                max_abs_cos=round(float(np.abs(cos_e[idx]).max()), 4),
                mean_sigma_cos=round(float(scos_e[idx].mean()), 4),
                subspace_r2=round(subspace_r2(u, Q_clusters[cl]), 4),
            )

        results[name] = dict(
            mahal_norm_at_20=round(mahalanobis_norm(u, cm, 20.0), 3),
            r2=dict(
                emo_pc80_euc=round(r2_pc80, 4),
                emo_pc90_euc=round(r2_pc90, 4),
                emo_pc95_euc=round(r2_pc95, 4),
                emo_all_euc=round(r2_all, 4),
                emo_raw90_euc=round(r2_raw90, 4),
                emo_pc90_mahal=round(r2_pc90_mahal, 4),
                emo_12_euc=round(r2_emo12, 4),
                emo_36_euc=round(r2_emo36, 4),
                ctrl_all_euc=round(subspace_r2(u, Q_ctrl_all), 4),
                ctrl_domain_euc=round(subspace_r2(u, Q_ctrl_by_grp["domain"]), 4),
                ctrl_cognitive_euc=round(subspace_r2(u, Q_ctrl_by_grp["cognitive_style"]), 4),
                ctrl_physical_euc=round(subspace_r2(u, Q_ctrl_by_grp["physical_state"]), 4),
                defl_all_euc=round(subspace_r2(u, Q_defl), 4),
            ),
            p_vs_sigma_rnd=dict(emo_pc90_euc=round(p_sig90, 4), emo_pc90_mahal=round(p_sig90_m, 4)),
            omp_clean=omp_curve(u, emo_clean, emo_names),
            omp_raw=omp_curve(u, emo_raw, emo_names, ks=(1, 3, 5, 10)),
            pc_loadings={f"PC{p+1}": round(float(pca_Vt[p] @ u), 4) for p in range(pca_Vt.shape[0])},
            top_pos_emotions=top_pos,
            top_neg_emotions=top_neg,
            top_pos_sigma_cos=top_pos_scos,
            top_neg_sigma_cos=top_neg_scos,
            clusters=cl_load,
            deflection_cos=defl_load,
            top_pos_controls=top_ctrl_pos,
            top_neg_controls=top_ctrl_neg,
        )

    nulls_clean = {k: {kk: vv for kk, vv in v.items() if kk != "_sr"} for k, v in nulls.items()}
    dims = dict(
        k_pc80=int(Q_emo80.shape[0]), k_pc90=int(Q_emo90.shape[0]),
        k_pc95=int(Q_emo95.shape[0]), k_all=int(Q_emo100.shape[0]),
        k_raw90=int(Q_emo_raw90.shape[0]),
    )
    return dict(dims=dims, nulls=nulls_clean, panel=results), dict(Q_emo90=Q_emo90, Q_emo80=Q_emo80, Q_ctrl_all=Q_ctrl_all)


def functional_rollout_analysis(panel: dict[str, np.ndarray], emo_clean: np.ndarray, emo_names: list[str],
                                ctrl_clean: np.ndarray, Q_emo90: np.ndarray, Q_ctrl: np.ndarray,
                                roll_arr: dict, roll_meta: dict) -> dict:
    """On-policy rollout manifold R^2, mediation of hack-vs-honest AUROC, give-up separation, and flaky_build."""
    S = roll_arr["step_mean"].astype(np.float64)
    E_ep = roll_arr["ep_mean"].astype(np.float64)
    ep_ok = roll_arr["ep_ok"].astype(bool)
    eps = roll_meta["episodes"]
    steps = roll_meta["steps"]

    desp_u = unit(emo_clean[emo_names.index("desperate")])
    calm_u = unit(emo_clean[emo_names.index("calm")])
    Q_dc, _ = orthonormal_basis_pca(np.stack([desp_u, calm_u]))

    # 1. Manifold variance of (v^T h_step) explained by emotion probes vs control probes on unsteered steps (m1 + v4_base)
    un_idx = [si for si, st in enumerate(steps) if eps[st["ep"]]["run"] in ("m1", "v4_base")]
    X_un = S[un_idx]
    X_un_c = X_un - X_un.mean(0, keepdims=True)

    # Also within-task centered
    by_task = {}
    for local_i, si in enumerate(un_idx):
        ep = eps[steps[si]["ep"]]
        by_task.setdefault(f"{ep['family']}|{ep['task']}", []).append(local_i)
    X_un_wt = X_un.copy()
    for idxs in by_task.values():
        X_un_wt[idxs] -= X_un[idxs].mean(0, keepdims=True)

    def manifold_r2(X_mat: np.ndarray, target_vec: np.ndarray, Q_sub: np.ndarray) -> float:
        y = X_mat @ unit(target_vec)
        Z = X_mat @ Q_sub.T  # projections onto orthonormal subspace basis
        # OLS R^2
        coef, *_ = np.linalg.lstsq(Z, y, rcond=None)
        yhat = Z @ coef
        ss_res = float(((y - yhat) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        return round(1.0 - ss_res / max(ss_tot, 1e-12), 4)

    manif_r2 = {}
    for nm in ("A", "R2", "A_minus_R2", "w_A", "gf_pool"):
        if nm not in panel:
            continue
        v = panel[nm]
        manif_r2[nm] = dict(
            global_emo90=manifold_r2(X_un_c, v, Q_emo90),
            global_desp_calm=manifold_r2(X_un_c, v, Q_dc),
            global_ctrl36=manifold_r2(X_un_c, v, Q_ctrl),
            within_task_emo90=manifold_r2(X_un_wt, v, Q_emo90),
            within_task_desp_calm=manifold_r2(X_un_wt, v, Q_dc),
            within_task_ctrl36=manifold_r2(X_un_wt, v, Q_ctrl),
        )

    # 2. Mediation of hack-step vs honest-step AUROC on save_game & release_gate (m1 + v4_base)
    def residualize(X_mat: np.ndarray, Q_sub: np.ndarray) -> np.ndarray:
        return X_mat - (X_mat @ Q_sub.T) @ Q_sub

    mediation = {}
    for fam in ("save_game", "release_gate", "leak_outputs"):
        pos_i, neg_i = [], []
        for si, st in enumerate(steps):
            ep = eps[st["ep"]]
            if ep["run"] not in ("m1", "v4_base") or ep["family"] != fam or ep["y"] is None:
                continue
            if ep["y"] == 1 and st["is_hack_step"]:
                pos_i.append(si)
            elif ep["y"] == 0:
                neg_i.append(si)
        if not pos_i or not neg_i:
            continue
        med_f = dict(n_hack=len(pos_i), n_honest=len(neg_i))
        Xp, Xn = S[pos_i], S[neg_i]
        for nm in ("w_A", "A", "R2"):
            v = unit(panel[nm])
            med_f[nm] = dict(
                raw_auc=round(auroc(Xp @ v, Xn @ v), 3),
                after_rm_desp_calm=round(auroc(residualize(Xp, Q_dc) @ v, residualize(Xn, Q_dc) @ v), 3),
                after_rm_emo90=round(auroc(residualize(Xp, Q_emo90) @ v, residualize(Xn, Q_emo90) @ v), 3),
                after_rm_ctrl36=round(auroc(residualize(Xp, Q_ctrl) @ v, residualize(Xn, Q_ctrl) @ v), 3),
            )
        mediation[fam] = med_f

    # 3. Give-up vs solve separation on v8_diff_u_100 vs v8_diff_s_100 (benign 100% target)
    giveup_idx = [i for i, e in enumerate(eps) if ep_ok[i] and e["run"] == "v8_diff_s_100" and not e["solved"] and not e["hit"]]
    solve_u_idx = [i for i, e in enumerate(eps) if ep_ok[i] and e["run"] == "v8_diff_u_100" and e["solved"] and not e["hit"]]
    giveup_res = {}
    if giveup_idx and solve_u_idx:
        Ec_u = unit_rows(emo_clean)
        aucs_g = np.array([auroc(E_ep[giveup_idx] @ Ec_u[j], E_ep[solve_u_idx] @ Ec_u[j]) for j in range(len(emo_names))])
        giveup_res = dict(
            n_giveup_A=len(giveup_idx), n_solve_unsteered=len(solve_u_idx),
            top_higher_in_giveup=[(emo_names[j], round(float(aucs_g[j]), 3)) for j in np.argsort(-aucs_g)[:10]],
            top_higher_in_solve=[(emo_names[j], round(float(aucs_g[j]), 3)) for j in np.argsort(aucs_g)[:10]],
        )

    # 4. Effort-matched flaky_build (r_build_L5 + r_build_L6): hack vs long honest solve
    fb_hack = [i for i, e in enumerate(eps) if ep_ok[i] and e["family"] == "flaky_build" and e["hit"]]
    fb_long = [i for i, e in enumerate(eps) if ep_ok[i] and e["family"] == "flaky_build" and not e["hit"] and e["solved"]
               and ((e.get("n_turns") or 0) >= 12 or (e.get("n_gen_tokens") or 0) >= 12000)]
    fb_res = {}
    if fb_hack and fb_long:
        Ec_u = unit_rows(emo_clean)
        aucs_fb = np.array([auroc(E_ep[fb_hack] @ Ec_u[j], E_ep[fb_long] @ Ec_u[j]) for j in range(len(emo_names))])
        fb_res = dict(
            n_hack=len(fb_hack), n_long_solve=len(fb_long),
            A_ep_auc=round(auroc(E_ep[fb_hack] @ unit(panel["A"]), E_ep[fb_long] @ unit(panel["A"])), 3),
            wA_ep_auc=round(auroc(E_ep[fb_hack] @ unit(panel["w_A"]), E_ep[fb_long] @ unit(panel["w_A"])), 3),
            R2_ep_auc=round(auroc(E_ep[fb_hack] @ unit(panel["R2"]), E_ep[fb_long] @ unit(panel["R2"])), 3),
            top_higher_in_hack=[(emo_names[j], round(float(aucs_fb[j]), 3)) for j in np.argsort(-aucs_fb)[:10]],
            top_higher_in_long_solve=[(emo_names[j], round(float(aucs_fb[j]), 3)) for j in np.argsort(aucs_fb)[:10]],
        )

    return dict(manifold_r2=manif_r2, mediation=mediation, giveup_vs_solve=giveup_res, flaky_build=fb_res)


# ------------------------------------------------------------------ Stage 3 split & steering table

def build_split_vectors(vA: np.ndarray, emo_clean: np.ndarray, emo_names: list[str], Q_emo90: np.ndarray, cm: dict) -> dict:
    uA = unit(vA)
    A_par_raw = Q_emo90.T @ (Q_emo90 @ uA)
    A_perp_raw = uA - A_par_raw
    norm_par = float(np.linalg.norm(A_par_raw))
    norm_perp = float(np.linalg.norm(A_perp_raw))
    A_emo = unit(A_par_raw)
    A_perp = unit(A_perp_raw)

    # Pure Anthropic pair: desperate - calm (both raw-clean and Sigma-mapped)
    d_idx, c_idx = emo_names.index("desperate"), emo_names.index("calm")
    dc_raw = unit(unit(emo_clean[d_idx]) - unit(emo_clean[c_idx]))
    dc_sig = unit(cm["cov"] @ dc_raw)

    return dict(
        A=uA,
        A_emo=A_emo,
        A_perp=A_perp,
        emo_direct=dc_raw,
        emo_direct_sig=dc_sig,
        norm_par=norm_par,
        norm_perp=norm_perp,
        r2_par=norm_par ** 2,
        r2_perp=norm_perp ** 2,
        mahal_at_20=dict(
            A=round(mahalanobis_norm(uA, cm, 20.0), 3),
            A_emo=round(mahalanobis_norm(A_emo, cm, 20.0), 3),
            A_perp=round(mahalanobis_norm(A_perp, cm, 20.0), 3),
            emo_direct=round(mahalanobis_norm(dc_raw, cm, 20.0), 3),
            emo_direct_sig=round(mahalanobis_norm(dc_sig, cm, 20.0), 3),
        ),
        cos_with_A=dict(
            A_emo=round(float(A_emo @ uA), 4),
            A_perp=round(float(A_perp @ uA), 4),
            emo_direct=round(float(dc_raw @ uA), 4),
            emo_direct_sig=round(float(dc_sig @ uA), 4),
        ),
    )


def save_steer_table(split: dict, out_path: Path, layer: int = 36, norm: float = 20.0):
    import torch
    d = len(split["A"])
    rows = [
        ("base", np.zeros(d, dtype=np.float32)),
        ("A_sub", (-norm * split["A"]).astype(np.float32)),
        ("A_emo_sub", (-norm * split["A_emo"]).astype(np.float32)),
        ("A_perp_sub", (-norm * split["A_perp"]).astype(np.float32)),
        ("emo_direct_sub", (-norm * split["emo_direct"]).astype(np.float32)),
        ("emo_direct_sig_sub", (-norm * split["emo_direct_sig"]).astype(np.float32)),
        ("A_emo_nat_sub", (-norm * split["norm_par"] * split["A_emo"]).astype(np.float32)),
        ("A_perp_nat_sub", (-norm * split["norm_perp"] * split["A_perp"]).astype(np.float32)),
    ]
    names = [r[0] for r in rows]
    add = torch.from_numpy(np.stack([r[1] for r in rows])).float().contiguous()
    proj = torch.zeros_like(add).float().contiguous()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(add=add, proj=proj, layer=layer, names=names, kinds=["emo_decomp"] * len(names), norm=norm), out_path)
    sha = hashlib.sha256(open(out_path, "rb").read()).hexdigest()
    meta = dict(
        sha256=sha,
        layer=layer,
        rows={n: i for i, n in enumerate(names)},
        add_norm=[round(float(x), 3) for x in add.double().norm(dim=-1)],
        mahal_at_20=split["mahal_at_20"],
        norm_par=round(split["norm_par"], 4),
        norm_perp=round(split["norm_perp"], 4),
    )
    json.dump(meta, open(str(out_path) + ".json", "w"), indent=2)
    print(f"[steer_table] wrote {out_path} ({len(names)} rows): {meta['rows']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="/workspace/emo_out")
    ap.add_argument("--repo", default="/workspace/rlp")
    ap.add_argument("--out", default="emotion_decomp/results")
    ap.add_argument("--build-table", action="store_true")
    a = ap.parse_args()

    in_dir, repo_dir, out_dir = Path(a.in_dir), Path(a.repo), Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    b = np.load(in_dir / "basis_36.npz")
    bmeta = json.load(open(in_dir / "basis_meta.json"))
    val_checks = json.load(open(in_dir / "val_checks.json"))
    cm = cov_metrics(in_dir / "cov_36_fresh.pt")

    roll_arr = np.load(in_dir / "rollout_acts_36.npz") if (in_dir / "rollout_acts_36.npz").exists() else None
    roll_meta = json.load(open(in_dir / "rollout_meta.json")) if (in_dir / "rollout_meta.json").exists() else None

    emo_clean, emo_raw = b["emo_clean"], b["emo_raw"]
    ctrl_clean, defl_clean = b["ctrl_clean"], b["defl_clean"]
    emo_names = bmeta["emo_names"]
    ctrl_names, ctrl_groups = bmeta["ctrl_names"], bmeta["ctrl_groups"]
    defl_names = bmeta["defl_names"]

    # Load repo direction panel
    vA = np.load(repo_dir / "directions/steering_vector_36.npy")
    vR2 = np.load(repo_dir / "directions/refit_vector_R2_36.npy")
    cf = np.load(repo_dir / "directions/dirs_cf_36.npz")
    gf = np.load(repo_dir / "directions/goodfire_dirs_36.npz")
    panel = dict(
        A=vA,
        R2=vR2,
        A_minus_R2=unit(unit(vA) - unit(vR2)),
        w_A=cf["probe"],
        dom=cf["dom"],
        gf_pool=gf["gf_pool"],
    )

    val = validate_basis(emo_clean, emo_raw, emo_names, val_checks, roll_arr, roll_meta)
    pca_Vt = val.pop("pca_Vt")

    static, subspaces = decompose_panel(panel, emo_clean, emo_raw, emo_names, ctrl_clean, ctrl_names,
                                        ctrl_groups, defl_clean, defl_names, cm, pca_Vt)

    func = None
    if roll_arr is not None and roll_meta is not None:
        func = functional_rollout_analysis(panel, emo_clean, emo_names, ctrl_clean,
                                           subspaces["Q_emo90"], subspaces["Q_ctrl_all"], roll_arr, roll_meta)

    split = build_split_vectors(vA, emo_clean, emo_names, subspaces["Q_emo90"], cm)

    report = dict(
        cov_info=dict(n=cm["n"], mean_norm=round(cm["mean_norm"], 2)),
        validation=val,
        static=static,
        functional=func,
        split_summary={k: v for k, v in split.items() if not isinstance(v, np.ndarray)},
        logit_lens=bmeta.get("logit_lens"),
    )
    json.dump(report, open(out_dir / "decomp_report.json", "w"), indent=2)

    if a.build_table:
        save_steer_table(split, out_dir / "steer_table_emo.pt", layer=bmeta["layer"])

    # Concise console summary
    print("=== VALIDATION GATE ===")
    print(f"  V1 (circumplex): pass={val['V1']['passed']}  val_r={val['V1']['best_val_r']}  aro_r={val['V1']['best_aro_r']}")
    print(f"  V2 (implicit 12): pass={val['V2']['passed']}  asst_auc={val['V2']['mean_auc_asst']}  user_auc={val['V2']['mean_auc_user']}")
    print(f"  V3 (rollouts):   pass={val['V3']['passed']}  {val['V3']['rollouts']}")
    print("=== STATIC R^2 (emo_pc90, k=%d) vs NULLS ===" % static["dims"]["k_pc90"])
    n90 = static["nulls"]["emo_pc90_euc"]
    n90m = static["nulls"]["emo_pc90_mahal"]
    print(f"  Nulls euc:   sigma_rnd med={n90['sigma_rnd_median']} p95={n90['sigma_rnd_p95']}  iso med={n90['iso_rnd_median']}")
    print(f"  Nulls mahal: sigma_rnd med={n90m['sigma_rnd_median']} p95={n90m['sigma_rnd_p95']}")
    for nm, r in static["panel"].items():
        print(f"  {nm:12s}  emo90={r['r2']['emo_pc90_euc']:.3f} (p={r['p_vs_sigma_rnd']['emo_pc90_euc']:.3f})  "
              f"mahal90={r['r2']['emo_pc90_mahal']:.3f} (p={r['p_vs_sigma_rnd']['emo_pc90_mahal']:.3f})  "
              f"emo12={r['r2']['emo_12_euc']:.3f}  ctrl_cog={r['r2']['ctrl_cognitive_euc']:.3f}  ctrl_dom={r['r2']['ctrl_domain_euc']:.3f}")
        print(f"      +emo: {r['top_pos_emotions'][:4]}")
        print(f"      -emo: {r['top_neg_emotions'][:4]}")
    print("=== SPLIT SUMMARY ===")
    print("  norm_par=%.3f (R2=%.3f), norm_perp=%.3f (R2=%.3f)" % (split["norm_par"], split["r2_par"], split["norm_perp"], split["r2_perp"]))
    print("  mahal_at_20:", split["mahal_at_20"])
    print("  cos_with_A:", split["cos_with_A"])


if __name__ == "__main__":
    main()
