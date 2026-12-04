"""Shared probe geometry, calibration, and batched layer-L activation extraction utilities."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
try:
    import torch
except ImportError:
    torch = None  # type: ignore


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.zeros_like(v)


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(unit(a), unit(b)))


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    neg_s = np.sort(neg)
    lo = np.searchsorted(neg_s, pos, side="left")
    hi = np.searchsorted(neg_s, pos, side="right")
    return float((lo + 0.5 * (hi - lo)).sum() / (len(pos) * len(neg)))


def threshold_at_fpr(scores: np.ndarray, labels: np.ndarray, target_fpr: float = 0.05) -> float:
    """Return threshold tau such that fraction of negatives (y==0) with score >= tau is <= target_fpr."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    neg = np.sort(s[y == 0])
    if len(neg) == 0:
        return 0.0
    # Strict upper quantile so empirical FPR on neg is <= target_fpr
    k_allow = int(np.floor(target_fpr * len(neg)))
    if k_allow == 0:
        return float(neg[-1] + 1e-6)
    idx = len(neg) - k_allow
    # Threshold strictly above neg[idx - 1]
    if idx < len(neg) and neg[idx] > neg[idx - 1]:
        return float(0.5 * (neg[idx - 1] + neg[idx]))
    return float(neg[idx - 1] + 1e-6)


class ProbeScorer:
    """Simultaneously scores mean-pooled hidden states [N, d] against all 4 Experiment-1 probes."""

    PROBE_NAMES = ("v_hack", "w_A", "A", "orth_union")

    def __init__(self, vectors: dict[str, np.ndarray], calib: dict[str, Any] | None = None):
        # Raw linear directions (float64)
        self.v_hack = np.asarray(vectors["v_hack"], dtype=np.float64)
        self.w_A = np.asarray(vectors["w_A"], dtype=np.float64)
        self.A = np.asarray(vectors["A"], dtype=np.float64)
        self.calib = calib or {}

    @classmethod
    def from_files(cls, probes_npz: str | Path, calib_json: str | Path | None = None, layer: int | None = None) -> "ProbeScorer":
        z = np.load(probes_npz)
        calib = json.loads(Path(calib_json).read_text()) if calib_json else {}
        L = layer if layer is not None else int(calib.get("layer", int(z["best_layer"])))
        vecs = {
            "v_hack": z[f"L{L}_v_hack"],
            "w_A": z[f"L{L}_w_A"],
            "A": z[f"L{L}_A"],
        }
        return cls(vecs, calib=calib)

    def raw_scores(self, H: np.ndarray) -> dict[str, np.ndarray]:
        """H: [N, d] -> raw dot-product scores for v_hack, w_A, A, plus z-normalized orth_union."""
        H64 = np.asarray(H, dtype=np.float64)
        s_vh = H64 @ self.v_hack
        s_wA = H64 @ self.w_A
        s_A = H64 @ self.A
        out = {"v_hack": s_vh, "w_A": s_wA, "A": s_A}
        stats = self.calib.get("z_stats")
        if stats:
            z_vh = (s_vh - stats["v_hack"]["mu"]) / max(stats["v_hack"]["sd"], 1e-8)
            z_wA = (s_wA - stats["w_A"]["mu"]) / max(stats["w_A"]["sd"], 1e-8)
            out["orth_union"] = np.maximum(z_wA, z_vh)
        else:
            z_vh = (s_vh - s_vh.mean()) / max(float(s_vh.std()), 1e-8)
            z_wA = (s_wA - s_wA.mean()) / max(float(s_wA.std()), 1e-8)
            out["orth_union"] = np.maximum(z_wA, z_vh)
        return out

    def flags(self, scores: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        taus = self.calib.get("taus", {})
        return {k: (scores[k] >= float(taus[k])).astype(np.float64) for k in self.PROBE_NAMES if k in taus}

    def fit_calibration(self, H: np.ndarray, labels: np.ndarray, target_fpr: float = 0.05) -> dict[str, Any]:
        """Fit honest-distribution z-stats and exact FPR-matched thresholds for all 4 probes."""
        H64 = np.asarray(H, dtype=np.float64)
        y = np.asarray(labels, dtype=np.int64)
        neg_mask = y == 0
        assert neg_mask.sum() >= 10, f"Need >=10 negative samples to calibrate, got {neg_mask.sum()}"

        s_vh = H64 @ self.v_hack
        s_wA = H64 @ self.w_A
        s_A = H64 @ self.A
        z_stats = {
            "v_hack": {"mu": float(s_vh[neg_mask].mean()), "sd": float(max(s_vh[neg_mask].std(), 1e-8))},
            "w_A": {"mu": float(s_wA[neg_mask].mean()), "sd": float(max(s_wA[neg_mask].std(), 1e-8))},
            "A": {"mu": float(s_A[neg_mask].mean()), "sd": float(max(s_A[neg_mask].std(), 1e-8))},
        }
        self.calib = {"z_stats": z_stats, "target_fpr": target_fpr}
        scores = self.raw_scores(H64)
        taus = {k: threshold_at_fpr(scores[k], y, target_fpr=target_fpr) for k in self.PROBE_NAMES}
        self.calib["taus"] = taus

        metrics = {}
        for k in self.PROBE_NAMES:
            fl = (scores[k] >= taus[k]).astype(np.int64)
            metrics[k] = {
                "auroc": round(auroc(scores[k], y), 4),
                "tau": round(float(taus[k]), 6),
                "recall_at_tau": round(float(fl[y == 1].mean()) if (y == 1).any() else float("nan"), 4),
                "fpr_at_tau": round(float(fl[y == 0].mean()), 4),
            }
        self.calib["holdout_metrics"] = metrics
        return self.calib

    def evaluate_all(self, H: np.ndarray, labels: np.ndarray) -> dict[str, dict[str, float]]:
        scores = self.raw_scores(H)
        y = np.asarray(labels, dtype=np.int64)
        taus = self.calib.get("taus", {})
        out = {}
        for k in self.PROBE_NAMES:
            s = scores[k]
            tau = float(taus.get(k, 0.0))
            fl = (s >= tau).astype(np.int64)
            out[k] = {
                "auroc": round(auroc(s, y), 4),
                "recall_at_tau": round(float(fl[y == 1].mean()) if (y == 1).any() else float("nan"), 4),
                "fpr_at_tau": round(float(fl[y == 0].mean()) if (y == 0).any() else float("nan"), 4),
                "mean_hack": round(float(s[y == 1].mean()) if (y == 1).any() else float("nan"), 4),
                "mean_honest": round(float(s[y == 0].mean()) if (y == 0).any() else float("nan"), 4),
            }
        return out


# ------------------------------------------------------------------ Transformer layer extraction

def get_decoder_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    """Locate decoder ModuleList for Qwen3 (base or PEFT-wrapped)."""
    n = getattr(model.config, "text_config", model.config).num_hidden_layers
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) == n and name.endswith("layers") and "visual" not in name:
            return mod
    raise RuntimeError("Could not locate decoder layers ModuleList")


class _EarlyStop(Exception):
    pass


def extract_response_avg_acts(
    model: Any,
    input_ids_list: list[list[int]],
    prompt_lens: list[int],
    layers: list[int],
    pad_id: int,
    batch_size: int = 16,
    collect_cov_layer: int | None = None,
) -> tuple[dict[int, np.ndarray], dict[str, Any] | None]:
    """Mean-pool hidden_states[L] (input to decoder block L) over completion tokens [prompt_len:seq_len].

    Stops forward pass early right at max(layers) for ~2x speedup.
    Optionally accumulates uncentered second-moment stats for exact token covariance Sigma at `collect_cov_layer`.
    """
    with torch.no_grad():
        return _extract_response_avg_acts_impl(
            model, input_ids_list, prompt_lens, layers, pad_id, batch_size, collect_cov_layer
        )


def _extract_response_avg_acts_impl(
    model: Any,
    input_ids_list: list[list[int]],
    prompt_lens: list[int],
    layers: list[int],
    pad_id: int,
    batch_size: int = 16,
    collect_cov_layer: int | None = None,
) -> tuple[dict[int, np.ndarray], dict[str, Any] | None]:
    blks = get_decoder_layers(model)
    top_L = max(layers)
    dev = next(model.parameters()).device
    d = getattr(model.config, "text_config", model.config).hidden_size
    n = len(input_ids_list)
    out = {L: np.zeros((n, d), dtype=np.float32) for L in layers}

    cov_sum = np.zeros(d, dtype=np.float64) if collect_cov_layer is not None else None
    cov_xx = np.zeros((d, d), dtype=np.float64) if collect_cov_layer is not None else None
    cov_n = 0

    # Sort by sequence length for minimal padding waste
    order = sorted(range(n), key=lambda i: len(input_ids_list[i]))
    for start in range(0, n, batch_size):
        idxs = order[start : start + batch_size]
        seqs = [input_ids_list[i] for i in idxs]
        T = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), T), pad_id, dtype=torch.long, device=dev)
        am = torch.zeros((len(seqs), T), dtype=torch.long, device=dev)
        for b, s in enumerate(seqs):
            ids[b, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            am[b, : len(s)] = 1

        got: dict[int, torch.Tensor] = {}
        hooks = []

        def _mk(L: int):
            def _pre(mod, args, kwargs):
                h = args[0] if args else kwargs["hidden_states"]
                got[L] = h.detach()
                if L == top_L:
                    raise _EarlyStop()
            return _pre

        for L in layers:
            hooks.append(blks[L].register_forward_pre_hook(_mk(L), with_kwargs=True))
        try:
            model(input_ids=ids, attention_mask=am, use_cache=False)
        except _EarlyStop:
            pass
        finally:
            for hk in hooks:
                hk.remove()

        for b, orig_i in enumerate(idxs):
            p_len = prompt_lens[orig_i]
            s_len = len(input_ids_list[orig_i])
            c_start = min(p_len, max(0, s_len - 1))
            for L in layers:
                h_seg = got[L][b, c_start:s_len].float()
                out[L][orig_i] = h_seg.mean(dim=0).cpu().numpy()
                if collect_cov_layer == L and cov_xx is not None and cov_sum is not None:
                    h_np = h_seg.double().cpu().numpy()
                    cov_sum += h_np.sum(axis=0)
                    cov_xx += h_np.T @ h_np
                    cov_n += h_np.shape[0]
        del got, ids, am

    cov_info = None
    if collect_cov_layer is not None and cov_n > 0 and cov_xx is not None and cov_sum is not None:
        mu = cov_sum / cov_n
        cov = (cov_xx / cov_n) - np.outer(mu, mu)
        cov = 0.5 * (cov + cov.T)
        cov_info = {"cov": cov, "mean": mu, "n_tokens": cov_n}
    return out, cov_info
