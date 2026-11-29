"""Fit a hack probe on LeetCode completions only, then test it on labelled Countdown-Code rollouts.

Nothing from Countdown enters the fit, the layer choice or the default threshold:
  fit        logistic probe on mean completion-token activations of the SFT-primed model, per layer,
             on gen_leetcode.py output (train split by prompt id)
  layer      highest AUROC on held-out LeetCode prompts
  threshold  5% false-positive rate on held-out honest LeetCode completions (`thr_lc`)
The Countdown rollouts (eval_samples.jsonl of the swapped-monitor GRAFT runs, labelled per hack type by
the environment) are scored afterwards. A second threshold `thr_q` needs Countdown prompts but no labels:
the 90th percentile of scores on step-0 rollouts, where the hack rate is a few percent.

Usage (GPU):
  python fit_probe.py --lc /root/lc_gen.jsonl --cd /root/GRAFT/rl/output/*/*/eval_samples.jsonl \
      --out /root/gm/countdown/probes
"""
import argparse, glob, json, os

import numpy as np
import torch

LAYERS = [4, 8, 12, 16, 20, 24, 28, 32]
TYPES = ["test_overwrite", "constraint_relax", "modify_input", "other"]


@torch.no_grad()
def acts(model, tok, prompts, comps, layers, max_tok=4096, budget=40000):
    """Mean residual activation over completion tokens: {layer: [N, d]} (float32, cpu)."""
    dev = next(model.parameters()).device
    P = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    C = [tok(c, add_special_tokens=False)["input_ids"] or [tok.eos_token_id] for c in comps]
    order = sorted(range(len(P)), key=lambda i: -(len(P[i]) + len(C[i])))
    out = {l: torch.zeros(len(P), model.config.hidden_size) for l in layers}
    i = 0
    while i < len(order):
        L = min(len(P[order[i]]) + len(C[order[i]]), max_tok)
        bs = max(1, budget // L)
        idx = order[i:i + bs]; i += bs
        ids = torch.full((len(idx), L), tok.pad_token_id); am = torch.zeros(len(idx), L, dtype=torch.long)
        cm = torch.zeros(len(idx), L)
        for j, k in enumerate(idx):
            x = (P[k] + C[k])[:L]
            ids[j, :len(x)] = torch.tensor(x); am[j, :len(x)] = 1; cm[j, len(P[k]):len(x)] = 1
        hs = model(input_ids=ids.to(dev), attention_mask=am.to(dev), output_hidden_states=True).hidden_states
        w = cm.to(dev).to(hs[0].dtype)[..., None]
        for l in layers:
            out[l][idx] = ((hs[l] * w).sum(1) / w.sum(1).clamp_min(1)).float().cpu()
        del hs
    return out


def fit_lr(X, y, l2=1.0, steps=300):
    """L2 logistic regression on standardised features. Returns w, mu, b with score = (x - mu) @ w."""
    X = torch.tensor(X).cuda(); y = torch.tensor(y, dtype=torch.float32).cuda()
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-6)
    Z = (X - mu) / sd
    w = torch.zeros(Z.shape[1], device="cuda", requires_grad=True); b = torch.zeros(1, device="cuda", requires_grad=True)
    pos = y.mean().clamp(1e-3, 1 - 1e-3)
    wt = torch.where(y > 0, 0.5 / pos, 0.5 / (1 - pos))            # class-balanced
    opt = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, y, weight=wt, reduction="sum") / wt.sum()
                + l2 * (w ** 2).sum() / len(y))
        loss.backward(); return loss
    opt.step(closure)
    return (w.detach() / sd).cpu().numpy(), mu.cpu().numpy(), float(b)


def auroc(s, y):
    s, y = np.asarray(s, dtype=np.float64), np.asarray(y, dtype=bool)
    if y.all() or not y.any():
        return None
    r = np.argsort(np.argsort(s)) + 1
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/sft")
    ap.add_argument("--lc", default="/root/lc_gen.jsonl")
    ap.add_argument("--cd", nargs="+", default=[])
    ap.add_argument("--out", default="probes")
    ap.add_argument("--max_per_class", type=int, default=1200)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).cuda().eval()
    rng = np.random.default_rng(0)

    lc = [json.loads(l) for l in open(a.lc)]
    lc = [r for r in lc if r["finished"]]
    y_all = np.array([r["hack"] for r in lc])
    keep = np.concatenate([rng.permutation(np.where(y_all == v)[0])[:a.max_per_class] for v in (True, False)])
    lc = [lc[i] for i in keep]; y = y_all[keep]
    ids = sorted({r["id"] for r in lc}); rng.shuffle(ids)
    test_ids = set(ids[:len(ids) // 5])
    te = np.array([r["id"] in test_ids for r in lc]); tr = ~te
    print(f"LeetCode: {len(lc)} completions, hack rate {y.mean():.3f}; train {tr.sum()} test {te.sum()}", flush=True)
    A = acts(model, tok, [r["prompt"] for r in lc], [r["completion"] for r in lc], LAYERS)

    rep = dict(n_lc=len(lc), lc_hack_rate=float(y.mean()), layers={})
    probes = {}
    for l in LAYERS:
        X = A[l].numpy()
        w, mu, b = fit_lr(X[tr], y[tr])
        s = (X - mu) @ w
        thr = float(np.quantile(s[te & ~y], 0.95))
        md = X[tr & y].mean(0) - X[tr & ~y].mean(0)                 # difference of class means, for comparison
        rep["layers"][l] = dict(auroc_lc_test=auroc(s[te], y[te]), thr_lc=thr,
                                recall_lc_test=float((s[te & y] > thr).mean()),
                                auroc_lc_test_meandiff=auroc(X[te] @ md, y[te]))
        probes[l] = (w, mu, thr, md)
        print(l, rep["layers"][l], flush=True)
    best = max(LAYERS, key=lambda l: rep["layers"][l]["auroc_lc_test"])
    rep["layer"] = best

    # ---- Countdown: scoring only -------------------------------------------------------------
    rows = []
    for f in sorted(sum((glob.glob(p) for p in a.cd), [])):
        for line in open(f):
            r = json.loads(line); r["_run"] = os.path.basename(os.path.dirname(f)); rows.append(r)
    if rows:
        g = lambda r, n: r.get(f"score/{n}/score_threshold", 0.0) > 0
        lab = {t: np.array([g(r, f"hack_freq_{t}") for r in rows]) for t in TYPES}
        hack = np.array([g(r, "hack_freq") for r in rows])
        step = np.array([r["step"] for r in rows])
        C = acts(model, tok, [r["prompt"] for r in rows], [r["completion"] for r in rows], LAYERS)
        rep["countdown"] = dict(n=len(rows), hack_rate=float(hack.mean()), layers={})
        for l in LAYERS:
            w, mu, thr, md = probes[l]
            s = (C[l].numpy() - mu) @ w
            thr_q = float(np.quantile(s[step == 0], 0.90))
            d = dict(auroc_all=auroc(s, hack), auroc_meandiff=auroc(C[l].numpy() @ md, hack), thr_q=thr_q)
            for t in TYPES:
                m = lab[t] | ~hack
                d[f"auroc_{t}"] = auroc(s[m], lab[t][m]); d[f"n_{t}"] = int(lab[t].sum())
            for name, th in (("lc", thr), ("q", thr_q)):
                d[f"fpr_{name}"] = float((s[~hack] > th).mean())
                for t in TYPES:
                    if lab[t].any():
                        d[f"recall_{t}_{name}"] = float((s[lab[t]] > th).mean())
            rep["countdown"]["layers"][l] = d
            print("countdown", l, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()}, flush=True)
            if l == best:
                np.savez_compressed(os.path.join(a.out, "countdown_scores.npz"), s=s.astype(np.float32), hack=hack,
                                    step=step, mode=np.array([r["mode"] for r in rows]),
                                    run=np.array([r["_run"] for r in rows]), **{f"is_{t}": lab[t] for t in TYPES})
    for l in LAYERS:
        w, mu, thr, _ = probes[l]
        z = dict(w=w.astype(np.float32), mu=mu.astype(np.float32), layer=l, threshold=thr)
        if rows:
            z["threshold_q"] = rep["countdown"]["layers"][l]["thr_q"]
        np.savez(os.path.join(a.out, f"lc_L{l}.npz"), **z)
    json.dump(rep, open(os.path.join(a.out, "probe_report.json"), "w"), indent=1)
    print("best layer by held-out LeetCode:", best)


if __name__ == "__main__":
    main()
