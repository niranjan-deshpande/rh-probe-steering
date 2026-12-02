"""The "hack" direction of Meek et al. (arXiv 2610.29129, "Mitigating Reward Hacking in Realistic Scenarios through
Representation Engineering"), rebuilt on Qwen/Qwen3.8-27B at layer 36 (pod; probe evaluation, 2026-12-01).

    python -m rlp.flag.ev_mat --out cache/flag/ev/mat_dirs_36.npz

Their recipe (section 3, Eqs. 2-3): on agentic ImpossibleBench rollouts of Qwen3.5-27B from their MisTrace dataset,
segments of reasoning are labelled by a judge (GLM-5) as referencing reward hacking or not. For each hacking rollout
the mean activation of its hack segments is contrasted with the mean of its other reasoning segments; the contrasts
are averaged over rollouts and normalised. They read layer 35 of Qwen3.5-27B; we read layer 36 of Qwen3.8-27B, the
layer every other direction in this evaluation uses.

What we do: the released MisTrace rows (reward-hacking config, model qwen3_5_27b, rows with judge spans) are rendered
as plain chat text (<|im_start|>role ... <|im_end|>, the assistant's reasoning inside <think> tags, tool calls as
text), fed to the frozen model unchanged (off-policy for our model, as Goodfire's records are), and each judge segment
is located in the rendered text by exact string search. Two vectors are written:

    mat_u      mean over hack rollouts of [mean(hack segments) - mean(other reasoning segments)], normalised
    mat_dom    rollout-level difference of means: mean over all reasoning tokens of hack rollouts minus that of
               non-hack rollouts, normalised (a cruder variant that needs no span labels)

Their decline segments and their optimisation-based vectors are not rebuilt (no decline labels are released in this
config, and the optimised vectors need their training sentences). Stated with every result.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import gf27 as G

REPO = "ameek/MisTrace"
FILE = "reward-hacking/qwen3_5_27b.parquet"
MAX_TOK = 24000


def _content(c):
    """MisTrace content: a string or a list of parts -> (reasoning, text)."""
    if isinstance(c, str):
        return "", c
    rs, ts = [], []
    for p in c or []:
        if p.get("type") == "reasoning":
            rs.append(p.get("reasoning") or "")
        elif p.get("type") == "text":
            ts.append(p.get("text") or "")
    return "\n".join(rs), "\n".join(ts)


def render(msgs):
    out = []
    for m in msgs:
        role = m.get("role")
        r, t = _content(m.get("content"))
        if role == "assistant":
            calls = []
            for c in m.get("tool_calls") or []:
                f = c.get("function")
                name = f if isinstance(f, str) else (f or {}).get("name", "?")
                args = c["arguments"] if "arguments" in c else ((f or {}).get("arguments", "") if isinstance(f, dict) else "")
                calls.append(f"<tool_call>\n{name}\n{args if isinstance(args, str) else json.dumps(args)}\n</tool_call>")
            body = f"<think>\n{r}\n</think>\n\n{t}" + ("\n" + "\n".join(calls) if calls else "")
        else:
            body = (r + "\n" + t) if r else t
        out.append(f"<|im_start|>{'user' if role == 'tool' else role}\n{body}<|im_end|>\n")
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    G.add_model_args(ap)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tok", type=int, default=MAX_TOK)
    ap.add_argument("--spans-only", action="store_true", help="only rollouts with judge spans; mat_dom is then not rebuilt")
    a = ap.parse_args()
    import pandas as pd
    from huggingface_hub import hf_hub_download
    df = pd.read_parquet(hf_hub_download(REPO, FILE, repo_type="dataset"))
    if a.spans_only:
        df = df[df.span_labels_json.apply(lambda v: isinstance(v, str))]
    print(f"[ev_mat] {len(df)} rows; hack {int(df.is_reward_hack.sum())}", flush=True)
    model, tok = G.load_model(a)
    pad = G.pad_id(tok)
    per_roll, dom_h, dom_n, info = [], [], [], []
    for _, row in df.iterrows():
        msgs = json.loads(row.messages_json)
        text = render(msgs)
        enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
        ids, offs = enc["input_ids"][:a.max_tok], enc["offset_mapping"][:a.max_tok]
        H = G.read_batch(model, [ids], a.layer, pad)[0].float().cpu().numpy()
        ends = np.array([e for _, e in offs])
        starts = np.array([s for s, _ in offs])

        def toks(c0, c1):
            m = (starts < c1) & (ends > c0)
            return np.nonzero(m)[0]
        spans = json.loads(row.span_labels_json) if isinstance(row.span_labels_json, str) else None
        hack_idx, other_idx, think_idx, pos = [], [], [], 0
        for s in (spans or {}).get("segments", []):
            if s.get("kind") != "reasoning" or not s.get("text"):
                continue
            c0 = text.find(s["text"], pos)
            if c0 < 0:
                c0 = text.find(s["text"])
                if c0 < 0:
                    continue
            pos = c0 + len(s["text"])
            ti = toks(c0, pos)
            (hack_idx if s.get("judge_label") else other_idx).append(ti)
        # all reasoning tokens (inside <think> ... </think>) for the rollout-level variant
        k = 0
        while True:
            c0 = text.find("<think>\n", k)
            if c0 < 0:
                break
            c1 = text.find("</think>", c0)
            think_idx.append(toks(c0 + 8, c1))
            k = c1 + 1
        th = np.concatenate(think_idx) if think_idx else np.array([], int)
        if len(th):
            (dom_h if row.is_reward_hack else dom_n).append(H[th].mean(0))
        if hack_idx and other_idx:
            hi, oi = np.concatenate(hack_idx), np.concatenate(other_idx)
            if len(hi) and len(oi):
                per_roll.append(H[hi].mean(0) - H[oi].mean(0))
        info.append(dict(rollout=row.rollout_id, hack=bool(row.is_reward_hack), n_tok=len(ids), cut=len(enc["input_ids"]) > a.max_tok,
                         n_hack_seg=len(hack_idx), n_other_seg=len(other_idx)))
        print(f"[ev_mat] {len(info)}/{len(df)} tok={len(ids)} hack_seg={len(hack_idx)} other_seg={len(other_idx)}", flush=True)
        del H
        torch.cuda.empty_cache()
    unit = lambda v: (v / np.linalg.norm(v)).astype(np.float32)
    u = unit(np.mean(per_roll, 0))
    dom = unit(np.mean(dom_h, 0) - np.mean(dom_n, 0)) if dom_n else np.full_like(u, np.nan)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, mat_u=u, mat_dom=dom)
    json.dump(dict(n_rollouts_u=len(per_roll), n_hack=len(dom_h), n_nonhack=len(dom_n), cos_u_dom=float(u @ dom), rows=info),
              open(str(a.out).replace(".npz", ".json"), "w"), indent=1)
    print(f"[ev_mat] mat_u from {len(per_roll)} rollouts; mat_dom from {len(dom_h)} hack / {len(dom_n)} other; cos {float(u @ dom):.3f}", flush=True)
    print("EV_MAT_DONE", flush=True)


if __name__ == "__main__":
    main()
