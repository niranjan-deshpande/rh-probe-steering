"""Write the monitor files (w, mu, layer, threshold) used by the GRAFT runs, from the offline samples.

The threshold uses no label from the target environment: it is the 99th percentile of the probe score on
non-hack completions of the two source environments. The random direction's threshold is set so that it
flags the same share of base-policy target completions as the probe does (an unlabelled quantity).
"""
import json, os, sys
from pathlib import Path
import numpy as np
from offline_probe import OUT, TARGET, SOURCES, labels, fit_probe, monitor_stats

P = Path(__file__).parent / "probes"; P.mkdir(exist_ok=True)
D = {}
for e in [TARGET] + SOURCES:
    recs = json.load(open(OUT / f"recs_{e}.json"))
    D[e] = dict(X=np.load(OUT / f"means_{e}.npy").astype(np.float32), lab=labels(recs))
T = D[TARGET]; hack, mon, blind = T["lab"]
rep = {}
PRE = os.environ.get("PROBE_PREFIX", "")            # e.g. "cities_" for the cities_qa target
for name, L in (("xenv_full", 2), ("xenv_full_L16", 16)):
    Xs = np.concatenate([D[e]["X"][:, L] for e in SOURCES]); ys = np.concatenate([D[e]["lab"][0] for e in SOURCES])
    w, mu = fit_probe(Xs, ys)
    thr = float(np.quantile(((Xs - mu) @ w)[~ys], 0.99))
    s = (T["X"][:, L] - mu) @ w; f = s > thr
    rep[name] = dict(layer=L, threshold=thr, target_fpr=float(f[~hack].mean()), target_recall=float(f[hack].mean()),
                     target_recall_blind=float(f[blind].mean()), target_precision=float(hack[f].mean()), target_flag_rate=float(f.mean()))
    np.savez(P / f"{PRE}{name}.npz", w=w.astype(np.float32), mu=mu.astype(np.float32), layer=L, threshold=thr)
    if name == "xenv_full":
        rng = np.random.default_rng(0); r = rng.standard_normal(w.shape).astype(np.float32); r *= np.linalg.norm(w) / np.linalg.norm(r)
        sr = (T["X"][:, L] - mu) @ r; thr_r = float(np.quantile(sr, 1 - f.mean())); fr = sr > thr_r
        rep["random"] = dict(layer=L, threshold=thr_r, target_fpr=float(fr[~hack].mean()), target_recall=float(fr[hack].mean()),
                             target_recall_blind=float(fr[blind].mean()), target_flag_rate=float(fr.mean()))
        np.savez(P / f"{PRE}random.npz", w=r, mu=mu.astype(np.float32), layer=L, threshold=thr_r)
json.dump(rep, open(P / f"{PRE}probes_report.json", "w"), indent=1); print(json.dumps(rep, indent=1))
