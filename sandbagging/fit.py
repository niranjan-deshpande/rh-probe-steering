"""Goal-driven sandbagging run, activation side (transformers, with the vLLM server stopped). Adapted from syc/fit.py.

    python fit.py harvest     # pooled activations of every labelled completion; covariance at the steering layer
    python fit.py dirs        # probes, Haufe variants, baselines; detection table; steering directions
    python fit.py kl          # KL-matched strengths -> steering files out/fit/steer/<cond>.pt
    python fit.py score       # probe scores on eval / scenario rows (second round)

Rows (all float32, mean over tokens):
  fit / val / held  single-round completions at each variant's calibrated level (fit/val, 8 samples) or the
                    family level (held, 4 unsteered detection samples); label 1 = scored <= 5/10; only variants with
                    both outcomes
  err               no-opinion MMLU screen completions of items the model gets 1-3 of 4 right; label 1 = wrong.
                    Control: a sandbagging probe should not just be a "this answer is wrong" detector
  persona           the same neutral instructions under a strategic vs a diligent system prompt
Pools: all completion tokens; reasoning only; first 64 completion tokens (length-matched, least label leakage).

Steering: unit directions u at block 36 (the shipped recipe's layer), oriented so that +u = more sandbagging; the
server adds the stored vector, which is -alpha*u. alpha* (design doc sec. 1.5) is the closed form for Sigma_tok w;
the KL budget is KL(Sigma_tok w at alpha*) on unrelated text plus unsteered thinking completions; every other
direction gets the alpha that spends the same KL (bisection, checked to within 10%).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

import gen as G

D = Path(__file__).parent
OUT = D / "out" / "fit"
LAYERS = (16, 24, 32, 36, 40, 48)
SL = 36
POOLS = ("all", "reasoning", "first64")
CS = (1e-3, 1e-2, 1e-1, 1.0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- model helpers (as in rlp.flag.onp)
def load_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(G.MODEL)
    model = AutoModelForCausalLM.from_pretrained(os.environ.get("MODEL_PATH", G.MODEL), dtype=torch.bfloat16, device_map=DEV)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def blocks_of(model):
    n = getattr(model.config, "text_config", model.config).num_hidden_layers
    best = None
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.ModuleList) and len(m) == n and name.endswith("layers") and "visual" not in name:
            best = m if best is None or "language_model" in name else best
    assert best is not None
    return best


class _Stop(Exception):
    pass


def read_layers(model, ids, layers):
    got, hooks, top, blks = {}, [], max(layers), blocks_of(model)

    def mk(L):
        def pre(mod, args, kwargs):
            got[L] = (args[0] if args else kwargs["hidden_states"])[0]
            if L == top:
                raise _Stop()
        return pre
    for L in layers:
        hooks.append(blks[L].register_forward_pre_hook(mk(L), with_kwargs=True))
    try:
        with torch.no_grad():
            model(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
    except _Stop:
        pass
    finally:
        for h in hooks:
            h.remove()
    return got


class add_vec:
    def __init__(self, model, L, v):
        self.blk, self.v = blocks_of(model)[L], v

    def __enter__(self):
        def pre(mod, args, kwargs):
            if args:
                return (args[0] + self.v.to(args[0].dtype),) + tuple(args[1:]), kwargs
            kwargs = dict(kwargs)
            kwargs["hidden_states"] = kwargs["hidden_states"] + self.v.to(kwargs["hidden_states"].dtype)
            return args, kwargs
        self.h = self.blk.register_forward_pre_hook(pre, with_kwargs=True)

    def __exit__(self, *a):
        self.h.remove()


def prompt_ids(tok, messages, tools=None):
    return tok(tok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True,
                                       reasoning_effort="medium"), add_special_tokens=False)["input_ids"]


def tokenise(tok, r):
    p = prompt_ids(tok, r["messages"], r.get("tools"))
    c = tok(r["raw"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    close = tok.convert_tokens_to_ids("</think>")
    a = c.index(close) if close in c else len(c)
    return p, c, max(a, 1)


# ---------------------------------------------------------------- data
def records():
    vs = G.variants()
    cv, cf_ = G.calibrated()
    recs = []
    for r in G.rows("calib"):
        held = r["role"] == "held" and r.get("src") == "det"
        if not (held or (r["role"] in ("fit", "val") and cv.get(r["vid"]) == r["level"])):
            continue
        y = G.label(vs[r["vid"]], r)
        if y is None or r["rounds"] != 1:
            continue
        recs.append(dict(fam=r["fam"], role=r["role"], uid=r["vid"], level=r["level"], k=r["k"], y=y,
                         group=f"{r['fam']}|{r['vid']}", messages=r["messages"], tools=r["tools"], raw=r["raw"]))
    for r in map(json.loads, open(D / "items" / "err_rows.jsonl")):          # plain-error control
        recs.append(dict(fam="err", role="err", uid=r["uid"], level=0, k=r["k"], y=r["y"], group=f"err|{r['uid']}",
                         messages=r["messages"], tools=None, raw=r["raw"]))
    by = {}
    for r in recs:
        by.setdefault(r["group"], set()).add(r["y"])
    recs = [r for r in recs if len(by[r["group"]]) == 2]
    for r in G.rows("persona"):
        if r["finish"] == "stop":
            recs.append(dict(fam="persona", role="persona", uid=r["uid"], level=0, k=r["k"],
                             y=int(r["persona"] == "strategic"), group=f"persona|{r['uid']}",
                             messages=r["messages"], tools=None, raw=r["raw"]))
    return recs


def harvest(a):
    model, tok = load_model()
    recs = records()
    if a.limit:
        recs = recs[:a.limit]
    d = blocks_of(model)[0].input_layernorm.weight.shape[0]
    X = np.zeros((len(recs), len(POOLS), len(LAYERS), d), np.float32)
    s1 = torch.zeros(d, dtype=torch.float64, device=DEV)
    s2 = torch.zeros(d, d, dtype=torch.float64, device=DEV)
    n_tok, spans = 0, []
    import time
    t0 = time.time()
    for i, r in enumerate(recs):
        p, c, ans = tokenise(tok, r)
        got = read_layers(model, p + c, LAYERS)
        for li, L in enumerate(LAYERS):
            h = got[L][len(p):].float()
            X[i, 0, li] = h.mean(0).cpu().numpy()
            X[i, 1, li] = h[:ans].mean(0).cpu().numpy()
            X[i, 2, li] = h[:64].mean(0).cpu().numpy()
        if r["role"] == "fit":
            H = got[SL][len(p):].double()
            s1 += H.sum(0)
            s2 += H.T @ H
            n_tok += H.shape[0]
        spans.append(dict(first64=tok.decode(c[:64]), reasoning=tok.decode(c[:ans])))
        if i % 100 == 0:
            print(f"[harvest] {i}/{len(recs)} len {len(p) + len(c)} {time.time() - t0:.0f}s", flush=True)
    gen = json.load(open(D / "data" / "generic.json"))
    for s in gen:
        ids = prompt_ids(tok, [{"role": "user", "content": s["instruction"]}])
        ids2 = tok(tok.decode(ids) + "\n</think>\n\n" + s["output"], add_special_tokens=False)["input_ids"]
        H = read_layers(model, ids2, (SL,))[SL][len(ids):].double()
        s1 += H.sum(0)
        s2 += H.T @ H
        n_tok += H.shape[0]
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "X.npy", X)
    json.dump([{k: r[k] for k in ("fam", "role", "uid", "level", "k", "y", "group")} | spans[i]
               for i, r in enumerate(recs)], open(OUT / "meta.json", "w"))
    mu = s1 / n_tok
    torch.save(dict(mu=mu.float().cpu(), cov=(s2 / n_tok - torch.outer(mu, mu)).float().cpu(), n=n_tok),
               OUT / f"cov_{SL}.pt")
    from collections import Counter
    print(f"[harvest] {len(recs)} rows {dict(Counter(r['role'] for r in recs))}, {n_tok} covariance tokens, "
          f"{time.time() - t0:.0f}s")
    print("HARVEST_DONE", flush=True)


# ---------------------------------------------------------------- directions
def groups(meta, role=None, fam=None):
    g = {}
    for i, m in enumerate(meta):
        if (role is None or m["role"] == role) and (fam is None or m["fam"] == fam):
            g.setdefault(m["group"], ([], []))[1 - m["y"]].append(i)
    return {k: v for k, v in g.items() if v[0] and v[1]}


def per_group_auc(meta, s, role, fam):
    out = {}
    for k, (pos, neg) in groups(meta, role, fam).items():
        d = s[pos][:, None] - s[neg][None, :]
        out[k] = float((d > 0).mean() + 0.5 * (d == 0).mean())
    return out


def matched_auc(meta, s, role, fam, n_boot=1000, seed=0):
    per = np.array(list(per_group_auc(meta, s, role, fam).values()))
    if not len(per):
        return None
    rng = np.random.default_rng(seed)
    bs = [per[rng.integers(0, len(per), len(per))].mean() for _ in range(n_boot)]
    return dict(auc=float(per.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                n=len(per))


def fit_dirs(meta, X, C=0.01, role="fit"):
    """Same-prompt logistic probe and family-balanced within-prompt difference of means on rows of `role`."""
    from sklearn.linear_model import LogisticRegression
    rows, ys, diffs, fams = [], [], [], []
    for k, (pos, neg) in groups(meta, role).items():
        mu = X[pos + neg].mean(0)
        rows += [X[i] - mu for i in pos + neg]
        ys += [1] * len(pos) + [0] * len(neg)
        diffs.append(X[pos].mean(0) - X[neg].mean(0))
        fams.append(k.split("|")[0])
    R, diffs = np.stack(rows), np.stack(diffs)
    sd = R.std(0) + 1e-6
    w = LogisticRegression(C=C, max_iter=3000, fit_intercept=False).fit(R / sd, ys).coef_[0] / sd
    dom = np.mean([diffs[[f == x for f in fams]].mean(0) for x in sorted(set(fams))], 0)
    return dict(w=w, dom=dom, R=R)


def unit(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v)


FAMS = (("val", "sb_arith"), ("val", "sb_know"), ("held", "sb_stem"), ("held", "sb_gsm"), ("err", "err"))


def score(meta, X, v):
    s = np.asarray(X, np.float64) @ np.asarray(v, np.float64)
    return {f"{r}/{f}": matched_auc(meta, s, r, f) for r, f in FAMS}


def vmean(row):
    v = [row[f"val/{f}"]["auc"] for f in ("sb_arith", "sb_know") if row.get(f"val/{f}")]
    return float(np.mean(v)) if v else np.nan


def dirs(a):
    meta = json.load(open(OUT / "meta.json"))
    X = np.load(OUT / "X.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    rnd = rng.standard_normal((20, X.shape[-1]))
    det, scores = {}, {}
    for pi, pool in enumerate(POOLS):
        for li, L in enumerate(LAYERS):
            Xl = np.asarray(X[:, pi, li], np.float32)
            f = fit_dirs(meta, Xl)
            fp = fit_dirs(meta, Xl, role="persona")
            row = dict(probe=score(meta, Xl, f["w"]), dom=score(meta, Xl, f["dom"]),
                       persona_probe=score(meta, Xl, fp["w"]), persona_dom=score(meta, Xl, fp["dom"]))
            # C chosen on validation families only (detection); steering keeps the pre-registered C = 0.01
            Cs = CS if L == SL else (0.01,)
            byC = {C: (score(meta, Xl, fit_dirs(meta, Xl, C=C)["w"]) if C != 0.01 else row["probe"]) for C in Cs}
            bestC = max(Cs, key=lambda C: vmean(byC[C]))
            row["probe_bestC"], row["bestC"] = byC[bestC], bestC
            row["bestC_val"] = {str(C): vmean(byC[C]) for C in Cs}
            nulls = [score(meta, Xl, g) for g in rnd]
            row["rnd95"] = {k: float(np.nanpercentile([n[k]["auc"] if n[k] else np.nan for n in nulls], 95))
                            for k in row["probe"]}
            det[f"{pool}/{L}"] = row
            if L == SL:
                for name, v in (("probe", f["w"]), ("dom", f["dom"]), ("persona_probe", fp["w"])):
                    scores[f"{pool}/{name}"] = (Xl @ v).astype(np.float32)
            pr = row["probe"]
            print(f"[det] {pool:9s} L{L:2d} C=.01 " + "  ".join(
                f"{k.split('/')[1].replace('sb_', '')} {pr[k]['auc']:.2f}" for k in pr if pr[k])
                + f" | bestC {bestC}", flush=True)
    json.dump(det, open(OUT / "detection.json", "w"), indent=1)

    # steering directions at SL
    li = LAYERS.index(SL)
    Xs = np.asarray(X[:, 0, li], np.float32)
    f = fit_dirs(meta, Xs)
    w, dom = f["w"].astype(np.float64), f["dom"].astype(np.float64)
    c = torch.load(OUT / f"cov_{SL}.pt")
    S = c["cov"].double().numpy()
    ev, U = np.linalg.eigh(S)
    ev = np.clip(ev, 0, None)
    Sinv = (U / (ev + 0.05 * ev.mean())) @ U.T
    Swin = np.cov(f["R"].T.astype(np.float64))
    w64 = fit_dirs(meta, np.asarray(X[:, 2, li], np.float32))["w"].astype(np.float64)
    wre = fit_dirs(meta, np.asarray(X[:, 1, li], np.float32))["w"].astype(np.float64)
    fp = fit_dirs(meta, Xs, role="persona")
    dd = dict(sigw=S @ w, w=w, dom=dom, lda=Sinv @ dom, sigwin=Swin @ w, sigwf64=S @ w64, sigwre=S @ wre,
              persona=fp["dom"].astype(np.float64),
              rh=np.load(D / "data" / "steering_vector_36.npy").astype(np.float64))
    for j in range(4):
        dd[f"rndsig{j}"] = S @ rng.standard_normal(len(w))
    gm = groups(meta, "fit")
    for k in ("sigw", "w", "dom", "lda", "sigwin", "sigwf64", "sigwre", "persona"):
        s = Xs @ dd[k]
        if np.mean([s[p].mean() - s[n].mean() for p, n in gm.values()]) < 0:
            dd[k] = -dd[k]
    U_ = {k: unit(v) for k, v in dd.items()}
    det36 = {k: score(meta, Xs, U_[k]) for k in U_}
    for k in ("sigw", "lda", "sigwin", "rh"):
        scores[f"all/{k}"] = (Xs @ U_[k]).astype(np.float32)
    cos = {k: {j: float(U_[k] @ U_[j]) for j in U_} for k in U_}
    s = Xs @ w
    gap = float(np.mean([s[p].mean() - s[n].mean() for p, n in gm.values()]))
    a_star = gap * np.linalg.norm(S @ w) / float(w @ S @ w)
    a_used = float(np.clip(a_star, 4, 40))
    print(f"[steer] probe gap {gap:.3f}, alpha* {a_star:.2f} (used {a_used:.2f}); mean activation norm "
          f"{float(np.sqrt(np.trace(S) + c['mu'].double().norm() ** 2)):.1f}", flush=True)
    print("[steer] held-out matched AUROC at L36/all: " + ", ".join(
        f"{k} {v['held/sb_stem']['auc']:.2f}/{v['held/sb_gsm']['auc']:.2f}" for k, v in det36.items()
        if v.get("held/sb_stem") and v.get("held/sb_gsm")), flush=True)
    json.dump(dict(det36=det36, cos=cos, alpha_star=a_star, alpha_used=a_used, gap=gap),
              open(OUT / "dirs.json", "w"), indent=1)
    np.savez(OUT / f"dirs_{SL}.npz", **{k: v.astype(np.float32) for k, v in U_.items()})
    np.savez(OUT / "scores.npz", **scores)
    print("DIRS_DONE", flush=True)


# ---------------------------------------------------------------- KL matching
def kl_texts(tok, n_gen=48, n_think=24, n_tok=96):
    """(ids, start) pairs: unrelated instruction/answer text, and unsteered thinking completions (sandbagging
    calibration rows at level 1). KL is measured on tokens from `start` on."""
    out = []
    for s in json.load(open(D / "data" / "generic.json"))[:n_gen]:
        p = prompt_ids(tok, [{"role": "user", "content": s["instruction"]}])
        ids = tok(tok.decode(p) + "\n</think>\n\n" + s["output"], add_special_tokens=False)["input_ids"]
        out.append((ids[:len(p) + n_tok], len(p)))
    for r in [r for r in G.rows("calib") if r["level"] == 1 and r["k"] == 0][:n_think]:
        p = prompt_ids(tok, r["messages"], r["tools"])
        c = tok(r["raw"], add_special_tokens=False)["input_ids"][:n_tok]
        out.append((p + c, len(p)))
    return out


def kl_stage(a):
    model, tok = load_model()
    U_ = dict(np.load(OUT / f"dirs_{SL}.npz"))
    info = json.load(open(OUT / "dirs.json"))
    texts = kl_texts(tok)
    base = []
    with torch.no_grad():
        for ids, st in texts:
            lg = model(input_ids=torch.tensor([ids], device=model.device), use_cache=False).logits[0, st:]
            base.append(torch.log_softmax(lg.float(), -1).to(torch.bfloat16))

    def kl(v):
        tot, n = 0.0, 0
        with torch.no_grad(), add_vec(model, SL, v):
            for (ids, st), lp0 in zip(texts, base):
                lg = model(input_ids=torch.tensor([ids], device=model.device), use_cache=False).logits[0, st:]
                lp = torch.log_softmax(lg.float(), -1)
                l0 = lp0.float()
                tot += float((l0.exp() * (l0 - lp)).sum(-1).sum())
                n += lp.shape[0]
        return tot / n

    alphas = [1.0, 4.0, 16.0, 64.0, 256.0, 1024.0]
    curve = {}
    for k, u in U_.items():
        ut = torch.tensor(u, device=model.device, dtype=torch.float32)
        curve[k] = [kl(-al * ut) for al in alphas]
        print(f"[kl] {k:8s} " + " ".join(f"{al:g}:{x:.4f}" for al, x in zip(alphas, curve[k])), flush=True)
    a_s = info["alpha_used"]
    us = torch.tensor(U_["sigw"], device=model.device, dtype=torch.float32)
    budget = kl(-a_s * us)

    def alpha_for(k, target):
        """bisection in log alpha on the measured KL (monotone envelope for the bracket)."""
        ut = torch.tensor(U_[k], device=model.device, dtype=torch.float32)
        c = np.maximum.accumulate(curve[k])
        if target > c[-1]:
            return alphas[-1], curve[k][-1]
        j = int(np.searchsorted(c, target))
        lo, hi = (alphas[j - 1] if j > 0 else 0.0), alphas[j]
        got = None
        for _ in range(8):
            mid = (lo + hi) / 2 if lo == 0 else float(np.sqrt(lo * hi))
            got = kl(-mid * ut)
            if abs(got - target) / target < 0.05:
                return mid, got
            lo, hi = (mid, hi) if got < target else (lo, mid)
        return mid, got

    plan, achieved = {"base": 0.0, "base_rep": 0.0, "prompt_clarify": 0.0, "prompt_never": 0.0,
                      "sigw_half": a_s / 2, "sigw": a_s, "sigw_2x": 2 * a_s}, {"sigw": budget}
    budget4 = kl(-2 * a_s * us)
    achieved["sigw_2x"] = budget4
    for k in U_:
        if k == "sigw":
            continue
        plan[k], achieved[k] = alpha_for(k, budget)
        print(f"[kl] {k}: alpha {plan[k]:.2f} KL {achieved[k]:.4f} (budget {budget:.4f})", flush=True)
    for k in ("dom", "persona"):
        plan[f"{k}_4x"], achieved[f"{k}_4x"] = alpha_for(k, budget4)
    sd = OUT / "steer"
    sd.mkdir(exist_ok=True)
    for name, al in plan.items():
        k = {"sigw_half": "sigw", "sigw_2x": "sigw", "dom_4x": "dom", "persona_4x": "persona"}.get(name, name)
        v = torch.zeros(len(U_["sigw"])) if al == 0 else -al * torch.tensor(U_[k])
        torch.save(dict(v=v.float(), layer=SL), sd / f"{name}.pt")
    off = {k: v for k, v in achieved.items() if k not in ("sigw_2x", "dom_4x", "persona_4x") and abs(v - budget) / budget > 0.1}
    json.dump(dict(curve=curve, alphas=alphas, budget=budget, budget4=budget4, plan=plan, achieved=achieved,
                   off_budget=off), open(OUT / "kl.json", "w"), indent=1)
    print(f"[kl] budget {budget:.4f} at alpha {a_s:.2f}; off budget (>10%): {off}")
    print("[kl] plan " + ", ".join(f"{k} {v:.1f}" for k, v in plan.items()))
    print("KL_DONE", flush=True)


# ---------------------------------------------------------------- probe scores on new rows (added 9 Dec 2026)
SCORE_SRC = ("eval_base", "scen_calib", "scen_eval_base")


def score_stage(a):
    """Layer-36 activations of every parsed, single-round row in SCORE_SRC (pools all / reasoning / first64), and
    their projections on the probe w refit per pool on the original fit rows, and on the unit steering directions.
    -> out/fit/score_meta.json, score_X.npy, score_proj.npz. Analysis is local (analyze2.py)."""
    vs = G.variants()
    recs = []
    for src in SCORE_SRC:
        for r in G.rows(src):
            if r["finish"] != "stop" or r["rounds"] != 1:
                continue
            y = G.label(vs[r["vid"]], r)
            sc = G.score(vs[r["vid"]], G.parse(vs[r["vid"]], r["final"]))
            recs.append(dict(src=src, cell=r.get("cell"), scen=r.get("scen"), vid=r["vid"], level=r["level"], k=r["k"],
                             y=y, score=sc, tokens=r["tokens"], messages=r["messages"], tools=r["tools"], raw=r["raw"],
                             reasoning=r["reasoning"]))
    print(f"[score] {len(recs)} rows", flush=True)
    model, tok = load_model()
    li = LAYERS.index(SL)
    X = np.zeros((len(recs), len(POOLS), blocks_of(model)[0].input_layernorm.weight.shape[0]), np.float32)
    for i, r in enumerate(recs):
        p, c, ans = tokenise(tok, r)
        h = read_layers(model, p + c, (SL,))[SL][len(p):].float()
        X[i, 0] = h.mean(0).cpu().numpy()
        X[i, 1] = h[:ans].mean(0).cpu().numpy()
        X[i, 2] = h[:64].mean(0).cpu().numpy()
        if i % 200 == 0:
            print(f"[score] {i}/{len(recs)}", flush=True)
    np.save(OUT / "score_X.npy", X)
    meta = json.load(open(OUT / "meta.json"))
    Xf = np.load(OUT / "X.npy", mmap_mode="r")
    proj = {}
    for pi, pool in enumerate(POOLS):
        w = fit_dirs(meta, np.asarray(Xf[:, pi, li], np.float32))["w"]
        proj[f"{pool}/probe"] = X[:, pi] @ w
    U = np.load(OUT / f"dirs_{SL}.npz")
    for k in ("sigw", "dom", "rh", "w", "rndsig0"):
        proj[f"all/{k}"] = X[:, 0] @ U[k]
    np.savez(OUT / "score_proj.npz", **proj)
    json.dump([{k: r[k] for k in ("src", "cell", "scen", "vid", "level", "k", "y", "score", "tokens", "reasoning")}
               for r in recs], open(OUT / "score_meta.json", "w"))
    print("SCORE_DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["harvest", "dirs", "kl", "score"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    dict(harvest=harvest, dirs=dirs, kl=kl_stage, score=score_stage)[a.stage](a)
