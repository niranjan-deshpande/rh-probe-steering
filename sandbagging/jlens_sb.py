"""Jacobian-lens read-out of the sandbagging steering directions (added 9 Dec 2026), following
rh-probe-steering/rlp/flag/jlens.py: logits = W_U . RMSNorm(J_L d), ranked by raw logit and by z-score against 200
random Gaussian directions. Runs on the GPU job (lens and unembedding are several GB; never on the laptop).

    python jlens_sb.py [--layer 36]     -> out/jlens_L36.json
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoTokenizer

D = Path(__file__).parent
LENS = "eyes-ml/Qwen3.8-27B_jacobian-lens"
DIRS = ("sigw", "dom", "w", "rh", "sigwin", "rndsig0", "rndsig1")


def tensor(path, name):
    idx = json.load(open(Path(path) / "model.safetensors.index.json"))["weight_map"]
    with safe_open(str(Path(path) / idx[name]), framework="pt") as f:
        return f.get_tensor(name)


def main(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mp = os.environ.get("MODEL_PATH", "/tmp/model")
    tok = AutoTokenizer.from_pretrained(mp)
    lens = hf_hub_download(LENS, "Qwen3.8-27B_jacobian_lens.pt")
    J = torch.load(lens, map_location="cpu", weights_only=True, mmap=True)["J"][a.layer].float().to(dev)
    g = tensor(mp, "model.language_model.norm.weight").float().to(dev)
    W = tensor(mp, "lm_head.weight").to(dev)                         # bf16 [vocab, d]
    U = np.load(D / "out" / "fit" / "dirs_36.npz")
    dirs = {k: torch.tensor(U[k]).float().to(dev) for k in DIRS if k in U.files}
    R = torch.randn(200, J.shape[0], generator=torch.Generator().manual_seed(0)).to(dev)

    def read(V):
        u = V @ J.T
        u = u / u.pow(2).mean(-1, keepdim=True).sqrt() * g
        return (u.to(W.dtype) @ W.T).float()

    LR = read(R)
    mu, sd = LR.mean(0), LR.std(0) + 1e-6
    rnd_max = float((LR - mu).div(sd).abs().max(1).values.median())
    dec = lambda ids: [tok.decode([int(i)]) for i in ids]
    res = dict(random_max_abs_z_median=rnd_max)
    for name, v in dirs.items():
        l = read(v[None])[0]
        z = (l - mu) / sd
        # dirs_36 are signed so that + is the sandbagging side; steering subtracts, i.e. moves toward the - side
        res[name] = dict(sandbag_side_top_z=dec(z.topk(a.k).indices), steered_side_top_z=dec((-z).topk(a.k).indices),
                         sandbag_side_top_logit=dec(l.topk(a.k).indices), steered_side_top_logit=dec((-l).topk(a.k).indices),
                         max_z=float(z.max()), min_z=float(z.min()))
        print(f"\n=== {name} (max z {z.max():.1f}, min z {z.min():.1f}; random max |z| median {rnd_max:.1f})")
        print("  sandbagging side, top z:", " | ".join(map(repr, res[name]["sandbag_side_top_z"][:20])))
        print("  steered side,     top z:", " | ".join(map(repr, res[name]["steered_side_top_z"][:20])))
    if a.nsig:
        # fair baseline: random directions with the same covariance shape as Sigma w (Sigma times Gaussian noise)
        S = torch.load(D / "out" / "fit" / f"cov_{a.layer}.pt")["cov"].float().to(dev)
        g2 = torch.Generator().manual_seed(1)
        Rs = torch.randn(a.nsig, S.shape[0], generator=g2).to(dev) @ S
        Rs = Rs / Rs.norm(dim=1, keepdim=True)
        z = (read(Rs) - mu) / sd
        mx = z.abs().max(1).values.cpu().numpy()
        res["sigma_random_max_abs_z"] = [float(x) for x in mx]
        for name in dirs:
            m = max(res[name]["max_z"], -res[name]["min_z"])
            res[name]["pct_vs_sigma_random"] = float((mx < m).mean())
            print(f"{name}: max |z| {m:.2f}, above {100 * (mx < m).mean():.0f}% of {a.nsig} Sigma-shaped random", flush=True)
    json.dump(res, open(D / "out" / f"jlens_L{a.layer}.json", "w"), indent=1, ensure_ascii=False)
    print("JLENS_DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=36)
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--nsig", type=int, default=0, help="number of Sigma-shaped random directions for a percentile")
    main(ap.parse_args())
