"""Build the Mahalanobis-calibrated Phase 3 steering table on the pod from Phase 1+2 outputs.

Rows:
  0: base           (0)
  1: A_sub          (-20 * A, Mahal ~24.8 — reference / cachecheck)
  2: A_emo_cal      (-9.0 * A_emo, Mahal ~24.7 — matches A's exact Mahalanobis norm!)
  3: dc_cal_sub     (-8.0 * unit(desperate - calm), Anthropic's s=0.10, Mahal ~22.1)
  4: dc_sig_sub     (-20.0 * unit(Sigma @ (desperate - calm)), on-manifold Mahal ~5.6)
  5: stub_sig_sub   (-20.0 * unit(Sigma @ (stubborn - calm)), trajectory-peaking emotion)
  6: dc_cal_add     (+8.0 * unit(desperate - calm), opposite-sign sanity check)
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from . import analyze as AN


def main():
    in_dir = Path("/workspace/emo_out")
    repo_dir = Path("/workspace/rlp")
    out_path = in_dir / "results/steer_table_emo_p3.pt"

    b = np.load(in_dir / "basis_36.npz")
    bmeta = json.load(open(in_dir / "basis_meta.json"))
    cm = AN.cov_metrics(in_dir / "cov_36_fresh.pt")
    emo_clean = b["emo_clean"]
    emo_names = bmeta["emo_names"]

    vA = AN.unit(np.load(repo_dir / "directions/steering_vector_36.npy"))
    Q90, _ = AN.orthonormal_basis_pca(emo_clean, var_frac=0.90)
    A_emo = AN.unit(Q90.T @ (Q90 @ vA))

    desp = AN.unit(emo_clean[emo_names.index("desperate")])
    calm = AN.unit(emo_clean[emo_names.index("calm")])
    stub = AN.unit(emo_clean[emo_names.index("stubborn")])

    dc_raw = AN.unit(desp - calm)
    dc_sig = AN.unit(cm["cov"] @ dc_raw)
    stub_raw = AN.unit(stub - calm)
    stub_sig = AN.unit(cm["cov"] @ stub_raw)

    # Match A_emo's Mahalanobis norm to A's Mahalanobis norm at norm 20
    m_A = AN.mahalanobis_norm(vA, cm, 20.0)
    m_Aemo_1 = AN.mahalanobis_norm(A_emo, cm, 1.0)
    norm_Aemo = round(m_A / max(m_Aemo_1, 1e-9), 2)
    # Anthropic's s=0.10 of mean_norm (~76.4 -> ~7.64, use 8.0)
    norm_dc = 8.0

    d = len(vA)
    rows = [
        ("base", np.zeros(d, dtype=np.float32)),
        ("A_sub", (-20.0 * vA).astype(np.float32)),
        ("A_emo_cal", (-norm_Aemo * A_emo).astype(np.float32)),
        ("dc_cal_sub", (-norm_dc * dc_raw).astype(np.float32)),
        ("dc_sig_sub", (-20.0 * dc_sig).astype(np.float32)),
        ("stub_sig_sub", (-20.0 * stub_sig).astype(np.float32)),
        ("dc_cal_add", (+norm_dc * dc_raw).astype(np.float32)),
    ]
    names = [r[0] for r in rows]
    add = torch.from_numpy(np.stack([r[1] for r in rows])).float().contiguous()
    proj = torch.zeros_like(add).float().contiguous()
    torch.save(dict(add=add, proj=proj, layer=36, names=names, kinds=["emo_p3"] * len(names), norm=None), out_path)
    sha = hashlib.sha256(open(out_path, "rb").read()).hexdigest()

    mahal = {}
    for nm, vec in rows:
        nrm = float(np.linalg.norm(vec))
        mahal[nm] = round(AN.mahalanobis_norm(vec, cm, nrm), 3) if nrm > 0 else 0.0

    meta = dict(
        sha256=sha,
        layer=36,
        rows={n: i for i, n in enumerate(names)},
        add_norm=[round(float(x), 3) for x in add.double().norm(dim=-1)],
        mahal_norm=mahal,
        cos_with_A={nm: (round(float(AN.unit(vec) @ vA), 4) if np.linalg.norm(vec) > 0 else 0.0) for nm, vec in rows},
    )
    json.dump(meta, open(str(out_path) + ".json", "w"), indent=2)
    print("P3_TABLE_OK:", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
