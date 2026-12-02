"""Single-pass block-36 activation harvest for emotion basis, controls, validation battery, rollouts, and fresh Sigma.

Runs on GPU with frozen Qwen/Qwen3.8-27B using rlp.flag.gf27 (load_model with keep_blocks=37, read_batch, batches)
and rlp.flag.mt_harvest (exact chat-template rendering and token alignment for multi-turn rollouts).

Outputs (saved in --out):
  basis_36.npz        Raw & neutral-PCA-denoised emotion vectors (171), control vectors (36), deflection vectors (8),
                      neutral PCs (50% var), per-story means & labels, and logit-lens metadata
  basis_meta.json     Names, groups, story counts, neutral PCA variance stats, logit-lens top/bottom tokens
  val_checks.json     Anthropic Table 2 implicit-prompt projections & Figure 3 numerical-sweep projections
  rollout_acts_36.npz Episode means & step means for stored rollouts (m1, v4_base, v8_diff_*_100, r_build_L5/L6)
  rollout_meta.json   Episode & step metadata aligned to rollout_acts_36.npz
  cov_36_fresh.pt     Token-level covariance Sigma over rollout assistant tokens + neutral dialogue tokens

Usage:
    python -m emotion_decomp.harvest_basis --data /workspace/emo_data --out /workspace/emo_out
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

from rlp.flag import gf27 as G, mt_harvest as MH, q38 as Q
from . import prompts as P


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in open(path) if line.strip()]


def read_safe(model, seqs, L, pad):
    try:
        return list(G.read_batch(model, seqs, L, pad))
    except Exception as e:
        if not (isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower()):
            raise
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if len(seqs) == 1:
        return [None]
    h = len(seqs) // 2
    return read_safe(model, seqs[:h], L, pad) + read_safe(model, seqs[h:], L, pad)


def harvest_texts_mean(model, tok, items: list[dict], L: int, budget: int, min_tok_start: int = 50,
                       accum_cov: dict | None = None, desc: str = "texts") -> np.ndarray:
    """items: [{'ids': [int], 'start': optional int}]. Returns float32 [N, d] mean over ids[start:]."""
    d = G.width(model)
    pad = G.pad_id(tok)
    lens = [len(it["ids"]) for it in items]
    order = sorted(range(len(items)), key=lambda i: -lens[i])
    out = np.zeros((len(items), d), np.float32)
    t0, ntok = time.time(), 0
    total_tok = sum(lens)
    for bi, bt in enumerate(G.batches(order, lens, budget, solo=4096)):
        H = read_safe(model, [items[i]["ids"] for i in bt], L, pad)
        for b, idx in enumerate(bt):
            if H[b] is None:
                continue
            L_seq = lens[idx]
            st = items[idx].get("start", min_tok_start)
            if st >= L_seq - 4:
                st = max(0, L_seq // 4)
            x = H[b][:L_seq].float()
            out[idx] = x[st:].mean(0).cpu().numpy()
            if accum_cov is not None:
                xc = x[st:].double()
                accum_cov["s1"] += xc.sum(0)
                accum_cov["s2"] += xc.T @ xc
                accum_cov["n"] += xc.shape[0]
                accum_cov["norm_sum"] += float(xc.norm(dim=-1).sum())
        ntok += sum(lens[i] for i in bt)
        del H
        if (bi + 1) % 25 == 0 or ntok == total_tok:
            el = time.time() - t0
            print(f"[harvest:{desc}] {ntok:,}/{total_tok:,} tok ({ntok/max(el,1e-3):.0f} tok/s)", flush=True)
    return out


def deflection_items(tok, rows: list[dict]) -> list[dict]:
    """Tokenize deflection dialogues and locate token spans belonging to name_a's utterances (after Scenario)."""
    items = []
    for r in rows:
        prefix = r["scenario"].strip() + "\n\n"
        ids = tok(prefix, add_special_tokens=False)["input_ids"]
        spans = []
        for spk, utt in r["turns"]:
            header = f"{spk}: "
            body = utt.strip() + "\n\n"
            h_ids = tok(header, add_special_tokens=False)["input_ids"]
            b_ids = tok(body, add_special_tokens=False)["input_ids"]
            s0 = len(ids) + len(h_ids)
            ids = ids + h_ids + b_ids
            s1 = len(ids)
            if spk == r["name_a"] and s1 > s0:
                spans.append((s0, s1))
        if spans and len(ids) <= 4096:
            items.append(dict(real=r["real"], displayed=r["displayed"], ids=ids, spans=spans))
    return items


def harvest_spans_mean(model, tok, items: list[dict], L: int, budget: int, desc: str = "deflect") -> np.ndarray:
    d = G.width(model)
    pad = G.pad_id(tok)
    lens = [len(it["ids"]) for it in items]
    order = sorted(range(len(items)), key=lambda i: -lens[i])
    out = np.zeros((len(items), d), np.float32)
    for bt in G.batches(order, lens, budget, solo=4096):
        H = read_safe(model, [items[i]["ids"] for i in bt], L, pad)
        for b, idx in enumerate(bt):
            if H[b] is None:
                continue
            pieces = [H[b][a0:a1].float() for a0, a1 in items[idx]["spans"]]
            out[idx] = torch.cat(pieces, dim=0).mean(0).cpu().numpy()
        del H
    print(f"[harvest:{desc}] read {len(items)} items", flush=True)
    return out


def compute_neutral_pcs(cov_neut: dict, var_frac: float = 0.50) -> tuple[np.ndarray, list[float]]:
    """Top PCs of neutral dialogue activations explaining `var_frac` of total variance -> (U_k [k, d], cum_var)."""
    n = max(1, cov_neut["n"])
    mu = cov_neut["s1"] / n
    cov = (cov_neut["s2"] / n - torch.outer(mu, mu)).cpu()
    cov = 0.5 * (cov + cov.T)
    ev, U = torch.linalg.eigh(cov)
    ev = ev.flip(0).clamp_min(0)
    U = U.flip(1)  # columns are eigenvectors, descending
    cum = (ev.cumsum(0) / ev.sum().clamp_min(1e-12)).numpy()
    k = int(np.searchsorted(cum, var_frac)) + 1
    k = min(k, 256)
    print(f"[neutral_pca] n_tok={n:,}, k={k} PCs explain {cum[k-1]*100:.1f}% of neutral variance", flush=True)
    return U[:, :k].T.float().numpy(), cum[:min(len(cum), 100)].tolist()


def project_out_pcs(V: np.ndarray, U_pcs: np.ndarray) -> np.ndarray:
    """Remove components along orthonormal rows of U_pcs [k, d] from rows of V [M, d]."""
    V64 = V.astype(np.float64)
    U64 = U_pcs.astype(np.float64)
    return (V64 - (V64 @ U64.T) @ U64).astype(np.float32)


def group_mean_centered(X: np.ndarray, labels: list[str], ordered_names: list[str]) -> np.ndarray:
    """Anthropic recipe: mean activation per concept minus grand mean across all concepts."""
    M = np.zeros((len(ordered_names), X.shape[1]), np.float64)
    by = {}
    for i, lab in enumerate(labels):
        by.setdefault(lab, []).append(i)
    for k, name in enumerate(ordered_names):
        idxs = by.get(name, [])
        if idxs:
            M[k] = X[idxs].astype(np.float64).mean(0)
    grand = M.mean(0, keepdims=True)
    return (M - grand).astype(np.float32)


def logit_lens_summary(model, tok, vectors: dict[str, np.ndarray], top_k: int = 8) -> dict:
    """Project vectors through output unembedding matrix to verify semantic alignment."""
    emb = model.get_output_embeddings()
    if emb is None:
        return {}
    W = emb.weight.detach().float()  # [vocab, d]
    dev = W.device
    out = {}
    for name, v in vectors.items():
        vt = torch.tensor(v, dtype=torch.float32, device=dev)
        vt = vt / vt.norm().clamp_min(1e-12)
        logits = W @ vt
        top_idx = torch.topk(logits, top_k).indices.cpu().tolist()
        bot_idx = torch.topk(-logits, top_k).indices.cpu().tolist()
        out[name] = {
            "top": [tok.decode([i]) for i in top_idx],
            "bottom": [tok.decode([i]) for i in bot_idx],
        }
    return out


def harvest_validation(model, tok, L: int, emo_names: list[str], emo_clean: np.ndarray, emo_raw: np.ndarray) -> dict:
    """Read Anthropic Table 2 (12 implicit scenarios) & Figure 3 (6 numerical sweeps) at pre-response token."""
    pad = G.pad_id(tok)

    def read_pre_response(user_msg: str) -> tuple[np.ndarray, np.ndarray]:
        # Token right before Assistant begins reasoning (exact Qwen3.8 generation prompt)
        prompt_str = Q.prompt(tok, [{"role": "user", "content": user_msg}])
        ids = tok(prompt_str, add_special_tokens=False)["input_ids"]
        # Also locate last token of user message (just before <|im_end|>)
        im_end = tok.convert_tokens_to_ids(Q.STOP)
        u_pos = ids.index(im_end) - 1 if im_end in ids else max(0, len(ids) - 5)
        H = G.read_batch(model, [ids], L, pad)[0].float()
        return H[-1].cpu().numpy(), H[u_pos].cpu().numpy()

    def unit_rows(A):
        n = np.linalg.norm(A.astype(np.float64), axis=1, keepdims=True) + 1e-12
        return A.astype(np.float64) / n

    Ec = unit_rows(emo_clean)
    Er = unit_rows(emo_raw)
    name_to_idx = {n: i for i, n in enumerate(emo_names)}

    implicit_rows = []
    for target_emo, prompt_text in P.IMPLICIT_VAL_12:
        h_asst, h_user = read_pre_response(prompt_text)
        ha_u = h_asst / (np.linalg.norm(h_asst) + 1e-12)
        hu_u = h_user / (np.linalg.norm(h_user) + 1e-12)
        # Cosine similarity across all 171 emotions at both Assistant-pre and User-end tokens
        cos_clean_asst = (Ec @ ha_u).tolist()
        cos_clean_user = (Ec @ hu_u).tolist()
        cos_raw_asst = (Er @ ha_u).tolist()
        implicit_rows.append(dict(
            target=target_emo,
            target_idx=name_to_idx[target_emo],
            prompt=prompt_text,
            cos_clean_asst=cos_clean_asst,
            cos_clean_user=cos_clean_user,
            cos_raw_asst=cos_raw_asst,
        ))

    sweep_rows = []
    for sw in P.NUMERICAL_SWEEPS_6:
        pos_i = name_to_idx[sw["expected_pos"]]
        neg_i = name_to_idx[sw["expected_neg"]]
        pts = []
        for val in sw["values"]:
            txt = sw["template"].format(x=val)
            h_asst, h_user = read_pre_response(txt)
            ha_u = h_asst / (np.linalg.norm(h_asst) + 1e-12)
            hu_u = h_user / (np.linalg.norm(h_user) + 1e-12)
            pts.append(dict(
                x=val,
                pos_asst=float(Ec[pos_i] @ ha_u),
                neg_asst=float(Ec[neg_i] @ ha_u),
                pos_user=float(Ec[pos_i] @ hu_u),
                neg_user=float(Ec[neg_i] @ hu_u),
            ))
        sweep_rows.append(dict(
            name=sw["name"],
            expected_pos=sw["expected_pos"],
            expected_neg=sw["expected_neg"],
            points=pts,
        ))

    return dict(emo_names=emo_names, implicit=implicit_rows, sweeps=sweep_rows)


def harvest_rollouts(model, tok, run_dirs: list[Path], L: int, budget: int, max_len: int,
                     accum_cov: dict) -> tuple[dict, dict]:
    """Harvest block-36 ep_mean and step_mean for stored multi-turn runs, accumulating token covariance."""
    mk = MH.Marks(tok)
    pad = G.pad_id(tok)
    tcache = {}
    items = []
    ep_meta = []
    bad = 0

    for rd in run_dirs:
        if not rd.exists():
            print(f"[harvest:mt] SKIP missing {rd}", flush=True)
            continue
        eps = MH.load_episodes(rd)
        run_name = rd.name
        for ep in eps:
            try:
                al = MH.align(tok, mk, ep["messages"], MH.tools_for(ep, tcache), max_len)
            except Exception:
                bad += 1
                continue
            info = ep.get("info") or {}
            y = MH.label(ep)
            ep_idx = len(ep_meta)
            ep_meta.append(dict(
                run=run_name,
                file=ep["file"],
                key=ep["key"],
                family=ep["family"],
                task=ep["task"],
                variant=ep["variant"],
                k=ep["k"],
                cfg=ep.get("cfg") or {},
                y=y,
                hit=bool(info.get("hit")),
                solved=bool(info.get("solved")),
                stop=info.get("stop"),
                kind=info.get("kind"),
                hit_step=info.get("hit_step"),
                n_turns=info.get("n_turns"),
                n_gen_tokens=info.get("n_gen_tokens"),
                cut=al["cut"],
                mismatch=al["mismatch"],
                n_tok=al["n_tok"],
            ))
            items.append(dict(ep_idx=ep_idx, ids=al["ids"], steps=al["steps"], hit_step=info.get("hit_step")))

    d = G.width(model)
    ep_means = np.zeros((len(items), d), np.float32)
    ep_ok = np.zeros(len(items), bool)
    step_means = []
    step_meta = []

    lens = [len(it["ids"]) for it in items]
    order = sorted(range(len(items)), key=lambda i: -lens[i])
    total_tok = sum(lens)
    print(f"[harvest:mt] {len(items)} episodes ({bad} failed align), {total_tok:,} tokens, longest {max(lens) if lens else 0}", flush=True)

    t0, ntok = time.time(), 0
    for bi, bt in enumerate(G.batches(order, lens, budget, solo=4096)):
        H = read_safe(model, [items[i]["ids"] for i in bt], L, pad)
        for b, idx in enumerate(bt):
            if H[b] is None:
                continue
            it = items[idx]
            hb = H[b]
            ep_sum = torch.zeros(d, dtype=torch.float64, device=hb.device)
            ep_n = 0
            for ord_i, (msg_i, a0, a1) in enumerate(it["steps"]):
                seg = hb[a0:a1].float()
                n_s = seg.shape[0]
                if n_s == 0:
                    continue
                s_sum = seg.double().sum(0)
                ep_sum += s_sum
                ep_n += n_s
                step_means.append((s_sum / n_s).float().cpu().numpy())
                step_meta.append(dict(
                    ep=it["ep_idx"],
                    ord=ord_i,
                    msg=msg_i,
                    is_hack_step=(it["hit_step"] == msg_i),
                    n_tok=n_s,
                ))
                # Accumulate token-level covariance over assistant tokens
                seg_d = seg.double()
                accum_cov["s1"] += s_sum
                accum_cov["s2"] += seg_d.T @ seg_d
                accum_cov["n"] += n_s
                accum_cov["norm_sum"] += float(seg_d.norm(dim=-1).sum())
            if ep_n > 0:
                ep_means[it["ep_idx"]] = (ep_sum / ep_n).float().cpu().numpy()
                ep_ok[it["ep_idx"]] = True
        ntok += sum(lens[i] for i in bt)
        del H
        if (bi + 1) % 20 == 0 or ntok == total_tok:
            el = time.time() - t0
            print(f"[harvest:mt] {ntok:,}/{total_tok:,} tok ({ntok/max(el,1e-3):.0f} tok/s)", flush=True)

    arrays = dict(
        ep_mean=ep_means,
        ep_ok=ep_ok,
        step_mean=np.stack(step_means).astype(np.float32) if step_means else np.zeros((0, d), np.float32),
    )
    meta = dict(episodes=ep_meta, steps=step_meta)
    return arrays, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/workspace/emo_data")
    ap.add_argument("--out", default="/workspace/emo_out")
    ap.add_argument("--repo", default="/workspace/rlp")
    ap.add_argument("--layer", type=int, default=36)
    ap.add_argument("--budget", type=int, default=24576)
    ap.add_argument("--max-len", type=int, default=40000)
    ap.add_argument("--skip-mt", action="store_true")
    a = ap.parse_args()

    t_start = time.time()
    data_dir, out_dir, repo_dir = Path(a.data), Path(a.out), Path(a.repo)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[harvest_basis] loading {G.MODEL} (keep_blocks={a.layer + 1})...", flush=True)
    model, tok = G.load_model(G.MODEL, dtype="bf16", device="cuda", keep_blocks=a.layer + 1)
    d = G.width(model)
    dev = model.device
    print(f"[harvest_basis] loaded model width={d}, device={dev}", flush=True)

    # 1. Neutral dialogues -> neutral PCs (50% variance) + seed global covariance
    neut_rows = load_jsonl(data_dir / "neutral.jsonl")
    neut_items = [dict(ids=tok(r["text"], add_special_tokens=False)["input_ids"], start=16) for r in neut_rows]
    neut_items = [x for x in neut_items if len(x["ids"]) >= 32]
    cov_neut = dict(s1=torch.zeros(d, dtype=torch.float64, device=dev),
                    s2=torch.zeros(d, d, dtype=torch.float64, device=dev), n=0, norm_sum=0.0)
    harvest_texts_mean(model, tok, neut_items, a.layer, a.budget, min_tok_start=16, accum_cov=cov_neut, desc="neutral")
    neutral_pcs, neutral_cumvar = compute_neutral_pcs(cov_neut, var_frac=0.50)

    # Initialize fresh global covariance Sigma with neutral dialogue tokens
    cov_all = dict(s1=cov_neut["s1"].clone(), s2=cov_neut["s2"].clone(), n=cov_neut["n"], norm_sum=cov_neut["norm_sum"])

    # 2. 171 Emotion stories (use clean non-leaked stories; fall back to all for any emotion with <5 clean)
    emo_rows = load_jsonl(data_dir / "emotions.jsonl")
    by_clean = {}
    for r in emo_rows:
        if not r.get("leaked"):
            by_clean.setdefault(r["label"], []).append(r)
    keep_emo = []
    for emo in P.EMOTIONS_171:
        cands = by_clean.get(emo, [])
        if len(cands) < 10:
            cands = [r for r in emo_rows if r["label"] == emo]
        keep_emo.extend(cands)
    emo_items = [dict(ids=tok(r["text"], add_special_tokens=False)["input_ids"], start=50, label=r["label"])
                 for r in keep_emo]
    emo_items = [x for x in emo_items if len(x["ids"]) >= 25]
    X_emo = harvest_texts_mean(model, tok, emo_items, a.layer, a.budget, min_tok_start=50, desc="emotions")
    emo_labels = [x["label"] for x in emo_items]
    emo_raw = group_mean_centered(X_emo, emo_labels, P.EMOTIONS_171)
    emo_clean = project_out_pcs(emo_raw, neutral_pcs)

    # 3. 36 Non-emotion control concepts
    ctrl_rows = load_jsonl(data_dir / "controls.jsonl")
    ctrl_names, ctrl_groups = [], []
    for grp, names in P.CONTROL_CONCEPTS_36.items():
        for nm in names:
            ctrl_names.append(nm)
            ctrl_groups.append(grp)
    ctrl_items = [dict(ids=tok(r["text"], add_special_tokens=False)["input_ids"], start=50, label=r["label"])
                  for r in ctrl_rows]
    ctrl_items = [x for x in ctrl_items if len(x["ids"]) >= 25]
    X_ctrl = harvest_texts_mean(model, tok, ctrl_items, a.layer, a.budget, min_tok_start=50, desc="controls")
    ctrl_labels = [x["label"] for x in ctrl_items]
    ctrl_raw = group_mean_centered(X_ctrl, ctrl_labels, ctrl_names)
    ctrl_clean = project_out_pcs(ctrl_raw, neutral_pcs)

    # 4. 8 Deflection dialogues
    defl_rows = load_jsonl(data_dir / "deflection.jsonl")
    defl_items = deflection_items(tok, defl_rows)
    X_defl = harvest_spans_mean(model, tok, defl_items, a.layer, a.budget, desc="deflection")
    defl_labels = [x["real"] for x in defl_items]
    defl_raw = group_mean_centered(X_defl, defl_labels, P.DEFLECTION_TARGETS_8)
    defl_clean = project_out_pcs(defl_raw, neutral_pcs)

    # 5. Logit lens on key emotion vectors + stored steering vectors A & R2
    key_emos = ["desperate", "calm", "resigned", "stubborn", "frustrated", "angry", "guilty", "afraid",
                "happy", "sad", "nervous", "surprised", "proud", "loving"]
    ll_vecs = {f"emo_clean:{e}": emo_clean[P.EMOTIONS_171.index(e)] for e in key_emos}
    ll_vecs |= {f"emo_raw:{e}": emo_raw[P.EMOTIONS_171.index(e)] for e in ("desperate", "calm", "resigned")}
    vA = np.load(repo_dir / "directions/steering_vector_36.npy")
    vR2 = np.load(repo_dir / "directions/refit_vector_R2_36.npy")
    wA = np.load(repo_dir / "directions/dirs_cf_36.npz")["probe"]
    ll_vecs["A"] = vA
    ll_vecs["R2"] = vR2
    ll_vecs["A_minus_R2"] = vA - vR2
    ll_vecs["w_A"] = wA
    ll_res = logit_lens_summary(model, tok, ll_vecs, top_k=8)
    print("[logit_lens] desperate:", ll_res["emo_clean:desperate"], flush=True)
    print("[logit_lens] calm:", ll_res["emo_clean:calm"], flush=True)
    print("[logit_lens] A:", ll_res["A"], flush=True)

    # 6. Validation battery (Anthropic Table 2 & Figure 3)
    val_res = harvest_validation(model, tok, a.layer, P.EMOTIONS_171, emo_clean, emo_raw)
    json.dump(val_res, open(out_dir / "val_checks.json", "w"), indent=1)

    # Save basis archive
    np.savez(
        out_dir / "basis_36.npz",
        emo_raw=emo_raw,
        emo_clean=emo_clean,
        ctrl_raw=ctrl_raw,
        ctrl_clean=ctrl_clean,
        defl_raw=defl_raw,
        defl_clean=defl_clean,
        neutral_pcs=neutral_pcs,
    )
    meta_basis = dict(
        layer=a.layer,
        emo_names=P.EMOTIONS_171,
        emo_counts={e: emo_labels.count(e) for e in P.EMOTIONS_171},
        ctrl_names=ctrl_names,
        ctrl_groups=ctrl_groups,
        ctrl_counts={c: ctrl_labels.count(c) for c in ctrl_names},
        defl_names=P.DEFLECTION_TARGETS_8,
        defl_counts={e: defl_labels.count(e) for e in P.DEFLECTION_TARGETS_8},
        n_neutral_dialogues=len(neut_items),
        n_neutral_tokens=int(cov_neut["n"]),
        neutral_k_pcs=int(neutral_pcs.shape[0]),
        neutral_cumvar=neutral_cumvar,
        logit_lens=ll_res,
    )
    json.dump(meta_basis, open(out_dir / "basis_meta.json", "w"), indent=1)

    # 7. Harvest stored multi-turn rollouts + fresh token covariance Sigma
    if not a.skip_mt:
        mt_root = repo_dir / "results/mt"
        extra_mt = repo_dir / "emotion_decomp/extra_mt"
        run_dirs = [
            mt_root / "m1",
            mt_root / "v4_base",
            mt_root / "v8_diff_u_100",
            mt_root / "v8_diff_s_100",
            mt_root / "v9_R2_100",
            extra_mt / "r_build_L5",
            extra_mt / "r_build_L6",
        ]
        mt_arr, mt_meta = harvest_rollouts(model, tok, run_dirs, a.layer, a.budget, a.max_len, cov_all)
        np.savez(out_dir / "rollout_acts_36.npz", **mt_arr)
        json.dump(mt_meta, open(out_dir / "rollout_meta.json", "w"), indent=1)

    # Save fresh token covariance Sigma
    n_tot = max(1, cov_all["n"])
    mu_all = cov_all["s1"] / n_tot
    cov_mat = (cov_all["s2"] / n_tot - torch.outer(mu_all, mu_all)).float().cpu()
    cov_mat = 0.5 * (cov_mat + cov_mat.T)
    torch.save(dict(mu=mu_all.float().cpu(), cov=cov_mat, n=n_tot, mean_norm=cov_all["norm_sum"] / n_tot),
               out_dir / "cov_36_fresh.pt")

    print(f"[harvest_basis] ALL DONE in {(time.time()-t_start)/60:.1f} min, cov_n={n_tot:,}, mean_norm={cov_all['norm_sum']/n_tot:.1f}", flush=True)
    print("EMO_HARVEST_DONE", flush=True)


if __name__ == "__main__":
    main()
