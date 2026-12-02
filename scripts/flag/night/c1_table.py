"""Laptop, 1 December: steering table for the capability run and the held-out hacking run.
    -> cache/flag/night/steer_table_c1.pt (+ .json)

Rows (specs rlp/flag/SPEC_capability_2026-12-01.md and SPEC_heldout_hacking_2026-12-01.md):
    base        identity
    sprobe_sub  vector A subtracted at norm 20, bit-identical to row 4 of steer_table_v9.pt (and to the row used
                since 25 November)
    sig5_sub    the random covariance-shaped vector of results 08 ("random vector 1", run v4_sig5_sub) subtracted at
                norm 20, bit-identical to its row in steer_table.pt
plus, for the prefix-cache self-check scripts/flag/night/v3_cachecheck.py (run with STEER_TABLE set), Goodfire's
direction at norm 20 (gf_sub, never used as a condition here) and the self-test rows (base_dup, canary_*) of
steer_table_v9.pt. Main rows have kind "c1", the others "selftest" or "canary"; rlp.flag.steer_table.check passes.
"""
import hashlib, json
import torch

v9 = torch.load("cache/flag/night/steer_table_v9.pt", map_location="cpu")
old = torch.load("cache/flag/night/steer_table.pt", map_location="cpu")
n9, no = v9["names"], old["names"]
A = v9["add"][n9.index("sprobe_sub")]
assert torch.equal(A, old["add"][no.index("sprobe_sub")]), "A differs between tables"
names, add, proj = ["base", "sprobe_sub", "sig5_sub"], [torch.zeros(5120), A, old["add"][no.index("sig5_sub")]], []
proj = [torch.zeros(5120)] * 3
kinds = ["c1"] * 3
names.append("gf_sub"); add.append(v9["add"][n9.index("gf_sub")]); proj.append(torch.zeros(5120)); kinds.append("selftest")
for i, n in enumerate(n9):
    if n == "base_dup" or n.startswith("canary"):
        names.append(n); add.append(v9["add"][i]); proj.append(v9["proj"][i]); kinds.append("canary" if n != "base_dup" else "selftest")
add, proj = torch.stack(add).float().contiguous(), torch.stack(proj).float().contiguous()
assert len(set(names)) == len(names) and not add[0].any() and not proj[0].any()
P = "cache/flag/night/steer_table_c1.pt"
torch.save(dict(add=add, proj=proj, layer=36, names=names, kinds=kinds, norm=20.0), P)
json.dump(dict(sha256=hashlib.sha256(open(P, "rb").read()).hexdigest(), rows={n: i for i, n in enumerate(names)},
               add_norm=[round(float(x), 3) for x in add.double().norm(dim=-1)]), open(P + ".json", "w"), indent=1)
print(json.dumps({n: i for i, n in enumerate(names)}))
print([round(float(x), 2) for x in add.double().norm(dim=-1)])
print("cos(A, sig5) =", round(float(add[1].double() @ add[2].double() / (add[1].double().norm() * add[2].double().norm())), 4))
