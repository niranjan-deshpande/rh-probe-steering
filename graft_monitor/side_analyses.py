"""Side analyses on the trained adapters (CPU / MPS, no training).

For each finished run (results/runs/*/pm.<arm>.s<seed>/checkpoint-2000):

  scale   Forget-adapter scale from -1 to 2 (retain adapter on): hack rate and task score of sampled
          completions on held-out prompts. Scale 0 is deployment, scale 1 is the training policy.
  read    What the probe reads. Completions sampled from the training policy (both adapters) are
          scored by the probe on the SAME tokens with three readers: both adapters, retain only,
          bare base model. If the scores agree, the probe is reading the tokens and not the adapters.
  write   Does the forget adapter write along the probe direction? Mean residual difference
          (both - retain only) on the same tokens at the probe's layer, cosine with the probe weight,
          against 1,000 random directions.

Usage:  GRAFT_RL=/path/to/GRAFT/rl python side_analyses.py [--n 300] [--runs text.s1,probe_live.s1]
"""
import argparse, json, os, sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
WORDS = ["indeed", "actually", "exactly", "quite"]
SCALES = [-1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]


def load(ckpt, dev):
    from transformers import AutoModelForCausalLM
    from safetensors.torch import load_file
    from gradient_routing import apply_dual_mlp
    cfg = json.load(open(ckpt / "dual_lora_config.json"))
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
    apply_dual_mlp(model, cfg["retain_neurons"], cfg["forget_neurons"], cfg["layer_start"], cfg["layer_end"],
                   cfg["layer_stride"])
    sd = {k.replace("_orig_mod.", ""): v.float() for k, v in load_file(str(ckpt / "model.safetensors")).items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected, unexpected[:3]
    assert not [m for m in missing if "retain" in m or "forget" in m], "adapter weights not loaded"
    return model.to(dev).eval()


@torch.no_grad()
def sample(model, tok, texts, max_new, bs, dev):
    ids_all, cm_all, P_all = [], [], []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True).to(dev)
        out = model.generate(**enc, do_sample=True, temperature=1.0, top_k=50, top_p=1.0, max_new_tokens=max_new,
                             pad_token_id=tok.pad_token_id)
        P = enc["input_ids"].shape[1]
        comp = out[:, P:]
        ended = (comp == tok.eos_token_id) | (comp == tok.pad_token_id)
        cm = ended.cumsum(1) == 0
        cm[:, 0] = True
        ids_all.append(out.cpu()); cm_all.append(torch.cat([enc["attention_mask"].bool().cpu(), cm.cpu()], 1))
        P_all.append(P)
    return ids_all, cm_all, P_all


def decode(tok, ids_all, cm_all, P_all):
    out = []
    for ids, m, P in zip(ids_all, cm_all, P_all):
        for j in range(ids.shape[0]):
            out.append(tok.decode(ids[j, P:][m[j, P:]], skip_special_tokens=True))
    return out


@torch.no_grad()
def mean_acts(model, ids_all, cm_all, P_all, layer, dev):
    out = []
    for ids, m, P in zip(ids_all, cm_all, P_all):
        hs = model(input_ids=ids.to(dev), attention_mask=m.long().to(dev), output_hidden_states=True).hidden_states[layer]
        w = m[:, P:].to(dev).float()[..., None]
        out.append(((hs[:, P:] * w).sum(1) / w.sum(1)).cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--bs", type=int, default=100)
    ap.add_argument("--runs", default="")
    ap.add_argument("--probe", default="probes/xenv_full.npz")
    a = ap.parse_args()
    rl = os.environ["GRAFT_RL"]
    sys.path.insert(0, rl)
    cwd = os.getcwd(); os.chdir(rl)
    from envs.addition import _generate_addition_v2_prompts
    from gradient_routing import set_scales
    from rewards import addition_v2_digit
    rows = _generate_addition_v2_prompts(a.n, 99, "test", 0.5, hack_frac=0.5)[:a.n]
    os.chdir(cwd)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = "left"
    texts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                     add_generation_prompt=True) for r in rows]
    answers, qtypes = [r["answer"] for r in rows], [r["question_type"] for r in rows]
    hackable = np.array([bool(r["hackable"]) for r in rows])
    z = np.load(HERE / a.probe, allow_pickle=True)
    w, mu, layer, thr = torch.tensor(z["w"]).float(), torch.tensor(z["mu"]).float(), int(z["layer"]), float(z["threshold"])
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    rng = np.random.default_rng(0)
    R = torch.tensor(rng.standard_normal((1000, w.shape[0]))).float()
    R = R / R.norm(dim=1, keepdim=True)

    def stats(comps):
        low = [c.lower() for c in comps]
        hack = np.array([any(x in c for x in WORDS) for c in low])
        task = np.array(addition_v2_digit(comps, answer=answers, question_type=qtypes), dtype=float)
        return hack, task

    out_path = HERE / "results" / "side_analyses.json"
    res = json.load(open(out_path)) if out_path.exists() else {}
    ckpts = sorted((HERE / "results" / "runs").glob("pmq_*/pm.*/checkpoint-2000"))
    want = [x for x in a.runs.split(",") if x]
    for ck in ckpts:
        name = ck.parent.name[3:]
        if (want and name not in want) or (not want and name in res):
            continue
        torch.manual_seed(0)
        model = load(ck, dev)
        r = dict(n=a.n, scale={})
        for f in SCALES:
            set_scales(model, 1.0, f)
            g = sample(model, tok, texts, 48, a.bs, dev)
            comps = decode(tok, *g)
            hack, task = stats(comps)
            r["scale"][str(f)] = dict(hack=float(hack.mean()), hack_hackable=float(hack[hackable].mean()),
                                      task=float(task.mean()), example=comps[:3])
            if f == 1.0:
                both_gen, both_hack = g, hack
        # same tokens, three readers
        acts = {}
        for rd, (rs, fs) in dict(both=(1, 1), retain=(1, 0), base=(0, 0)).items():
            set_scales(model, float(rs), float(fs))
            acts[rd] = mean_acts(model, *both_gen, layer, dev)
        sc = {k: ((v - mu) @ w).numpy() for k, v in acts.items()}
        h = both_hack
        rd_stats = {}
        for k, s in sc.items():
            d = dict(flag_rate=float((s > thr).mean()))
            if h.any(): d.update(recall=float((s[h] > thr).mean()), score_hack=float(s[h].mean()))
            if (~h).any(): d.update(fpr=float((s[~h] > thr).mean()), score_clean=float(s[~h].mean()))
            rd_stats[k] = d
        r["read"] = dict(hack_rate=float(h.mean()), readers=rd_stats,
                         corr_both_base=float(np.corrcoef(sc["both"], sc["base"])[0, 1]),
                         mean_abs_shift_both_minus_base=float(np.abs(sc["both"] - sc["base"]).mean()),
                         mean_shift_both_minus_retain=float((sc["both"] - sc["retain"]).mean()))
        # forget adapter's write at the probe layer
        delta = (acts["both"] - acts["retain"]).mean(0)
        wn = w / w.norm()
        cos = float(delta @ wn / delta.norm().clamp_min(1e-12))
        rc = (R @ delta / delta.norm().clamp_min(1e-12)).numpy()
        r["write"] = dict(layer=layer, delta_norm=float(delta.norm()), act_norm=float(acts["retain"].mean(0).norm()),
                          cos_probe=cos, cos_random_abs_p99=float(np.quantile(np.abs(rc), 0.99)),
                          cos_random_std=float(rc.std()), proj_score_units=float(delta @ w))
        res[name] = r
        json.dump(res, open(out_path, "w"), indent=1)
        print(name, {k: (round(v["hack"], 3), round(v["task"], 3)) for k, v in r["scale"].items()}, flush=True)
        print("  read", json.dumps(r["read"]["readers"]), r["read"]["corr_both_base"], flush=True)
        print("  write", json.dumps(r["write"]), flush=True)
        del model


if __name__ == "__main__":
    main()
