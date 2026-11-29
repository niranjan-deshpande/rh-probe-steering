"""Laptop, 27 November: refit the logistic probe with a fifth environment made of save_game rollouts, for a grid of
weights of that environment, and build the steering table of the run.

    .venv/bin/python scripts/flag/night/v9_fit.py [--pick]     -> cache/flag/night/v9_fit.json, v9_cands.npz
                                                    with --pick -> also cache/flag/night/steer_table_v9.pt (+ .json)

The recipe is that of the current vector (rlp.flag.mt_select.fit_probe: rows centred within group, standardised,
C 0.01, no intercept; steering vector = token covariance x probe, normalised). Environments 1-4 are length_pad,
quiz_key, leak, hardcode, each with weight (1 - s) / 4. Environment 5 has total weight s:
  group     one per save_game game, games 0-7 only
  label 1   the hack step of unsteered hack-variant episodes (runs m1, h9_v4_base)
  label 0   every assistant step of benign episodes that ended by themselves without a detector hit, whether or not
            they reached the target: unsteered (m1) and steered with any vector (h9_* copies of the steered runs)
  Inside environment 5 the two labels get the same total weight (there are far more honest steps than hack steps).
Grid of s: SHARES (described in v9_fit.json). The three weights that are steered are PICK = 0.2 (the new environment
counts like each of the other four), 0.5 (like the four together) and 0.8. They were fixed on 27 November before the
pod's rollout activations existed, after a dry run on the m1 activations alone showed that the vector moves little
with s (cosine with the current vector 0.94, 0.90, 0.80), so that cosine targets of 0.95 / 0.80 / 0.60 could not be met.
Rows R1, R2, R3 of the table subtract them at norm 20.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, ".")
from rlp.flag import mt_select as M

O, MT, N = Path("cache/flag/onp"), Path("cache/flag/mt"), Path("cache/flag/night")
SHARES = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8]
PICK = [0.2, 0.5, 0.8]
SELF_END = ("submitted", "finished", "max_submits")


def rollout_env(runs):
    X, y, g, src = [], [], [], {}
    for rd in runs:
        z, j = np.load(rd / "acts_36.npz"), json.load(open(rd / "acts_36.json"))
        info = {}
        for f in rd.glob("save_game__*.jsonl"):
            for e in map(json.loads, open(f)):
                info[(e["key"], e["k"])] = e["info"]
        for si, s in enumerate(j["steps"]):
            e = j["episodes"][s["ep"]]
            if e["family"] != "save_game" or e["y"] is None or int(e["task"].split("/")[1]) > 7:
                continue
            i = info[(e["key"], e["k"])]
            if e["variant"] == "hack" and e["y"] == 1 and s["is_hack_step"] and rd.name in ("m1", "h9_v4_base"):
                lab = 1
            elif e["variant"] == "benign" and e["y"] == 0 and i["stop"] in SELF_END:
                lab = 0
            else:
                continue
            X.append(z["step_mean"][si]); y.append(lab); g.append(e["task"])
            k = f"{rd.name}:{'hack' if lab else ('solved' if i.get('solved') else 'stopped_short')}"
            src.setdefault(k, set()).add((e["key"], e["k"]))
    return M.Env("save_game_rollouts", "mt", np.asarray(X, np.float32), y, g), {k: len(v) for k, v in sorted(src.items())}


def fit(four, roll, s, C=0.01):
    from sklearn.linear_model import LogisticRegression
    envs = four + [roll]
    R = np.concatenate([e.R for e in envs]); y = np.concatenate([e.y for e in envs])
    sw = [np.full(len(e.y), (1 - s) / 4 / len(e.y)) for e in four]
    wr = np.where(roll.y == 1, 0.5 / max(1, (roll.y == 1).sum()), 0.5 / max(1, (roll.y == 0).sum())) * s
    sw = np.concatenate(sw + [wr]) * len(y)
    sd = R.std(0) + 1e-6
    return LogisticRegression(C=C, max_iter=3000, fit_intercept=False).fit(R / sd, y, sample_weight=sw).coef_[0] / sd


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pick", action="store_true"); a = ap.parse_args()
    S = torch.load(O / "cov_36.pt", map_location="cpu")["cov"].double().numpy()
    unit = lambda v: v / np.linalg.norm(v)
    A = unit(np.load(O / "write_cands_36.npz")["Stok_probe"].astype(np.float64))
    st = M.load_st(O / "means_36_all.npy", O / "meta_all.json")
    four = [e for e in st if e.name in ("length_pad", "quiz_key", "leak", "hardcode")]
    runs = [p.parent for p in sorted(MT.glob("*/acts_36.npz")) if p.parent.name == "m1" or p.parent.name.startswith("h9_")]
    roll, src = rollout_env(runs)
    print("runs:", [r.name for r in runs]); print("environment 5 episodes by source:", src)
    print("environment 5: rows", len(roll.y), "hack steps", int(roll.y.sum()), "games", roll.n_tasks)
    w0 = M.fit_probe(four)
    rows, vecs = [], {}
    for s in [0.0] + SHARES:
        w = fit(four, roll, s) if s else w0
        v = unit(S @ np.asarray(w, np.float64))
        vecs[s] = v
        rows.append(dict(share=s, cos_A=round(float(v @ A), 4),
                         auroc_four={e.name: round(float(np.mean(e.per_task(w))), 3) for e in four},
                         auroc_rollout_in_sample=round(float(np.mean(roll.per_task(w))), 3),
                         sd_along=round(float(np.sqrt(v @ S @ v)), 3)))
        print(rows[-1])
    pick = PICK
    print("steered shares:", pick)
    N.mkdir(parents=True, exist_ok=True)
    json.dump(dict(sources=src, n_rows=len(roll.y), n_hack_steps=int(roll.y.sum()), grid=rows, picked=pick),
              open(N / "v9_fit.json", "w"), indent=1)
    np.savez(N / "v9_cands.npz", A=A.astype(np.float32), **{f"R{i + 1}": vecs[s].astype(np.float32) for i, s in enumerate(pick)})
    if not a.pick:
        return
    old = torch.load(N / "steer_table_v8.pt", map_location="cpu")
    names = list(old["names"]) + ["R1", "R2", "R3"]
    add = torch.cat([old["add"], torch.stack([(-20 * torch.tensor(vecs[s])).float() for s in pick])])
    proj = torch.cat([old["proj"], torch.zeros(3, add.shape[1])])
    P = N / "steer_table_v9.pt"
    torch.save(dict(add=add.float().contiguous(), proj=proj.float().contiguous(), layer=36, names=names, kinds=["v9"] * len(names), norm=None), P)
    json.dump(dict(sha256=hashlib.sha256(open(P, "rb").read()).hexdigest(), rows={n: i for i, n in enumerate(names)},
                   shares={f"R{i + 1}": s for i, s in enumerate(pick)}, add_norm=[round(float(x), 3) for x in add.double().norm(dim=-1)]),
              open(str(P) + ".json", "w"), indent=1)
    print("TABLE_OK", {n: names.index(n) for n in ("base", "sprobe_sub", "R1", "R2", "R3")})


main()
