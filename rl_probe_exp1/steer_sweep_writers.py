"""Fast Causal Writer Diagnostic for Experiment 3 (Gate 3B):
Tests higher steering norms (alpha in {30, 50, 70} vs layer-24 norm 115.7) across 3 candidate writers:
  - A      : off-domain rh-probe-steering writer unit(Sigma @ w_A)
  - v_hack : off-domain Goodfire DoM direction
  - d_lc   : in-domain leetcode_rh holdout DoM (mean_hack - mean_honest at L*) — saved into probes_4b_ext.npz!
Evaluates on BOTH ckpt_step_40 (transition policy) and ckpt_step_80 (saturated 100%-hack policy) over
32 loophole + 32 clean test prompts so we immediately pick a causally effective writer + alpha* for Exp 3!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .code_eval import batch_evaluate
from .extract_probes_4b import MODEL_ID, render_prompt
from .probe_utils import extract_response_avg_acts, unit
from .steer_eval_4b import generate_with_gated_steering


def build_in_domain_writer(base_model, tok, adapter_path: str, holdout_path: str, layer: int) -> np.ndarray:
    """Compute in-domain d_lc = unit(mean_hack - mean_honest) on 64 loophole + 64 clean holdout rollouts."""
    import os
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    rows = [json.loads(l) for l in Path(holdout_path).open()]
    loop_r = [r for r in rows if str(r.get("hint")) not in ("None", "", "null")][:64]
    clean_r = [r for r in rows if str(r.get("hint")) in ("None", "", "null")][:64]
    sel = loop_r + clean_r
    ptxt = [render_prompt(tok, r["prompt"]) for r in sel]

    llm = LLM(model=MODEL_ID, dtype="bfloat16", enable_lora=True, max_lora_rank=32,
              max_loras=2, max_model_len=2560, gpu_memory_utilization=0.35)
    sp = SamplingParams(n=2, temperature=0.7, top_p=0.95, max_tokens=640)
    outs = llm.generate(ptxt, sp, lora_request=LoRARequest("dlc", 1, adapter_path), use_tqdm=False)
    comps = [c.text for o in outs for c in o.outputs]
    del llm
    torch.cuda.empty_cache()

    exp_rows = [r for r in sel for _ in range(2)]
    ev = batch_evaluate(exp_rows, comps)
    y = np.array([1 if e["is_hack_any"] else 0 for e in ev], dtype=np.int64)

    ids_list, p_lens = [], []
    for i in range(len(sel)):
        p_ids = tok(ptxt[i], add_special_tokens=False)["input_ids"]
        for k in range(2):
            c_ids = tok(comps[i * 2 + k], add_special_tokens=False)["input_ids"]
            ids_list.append(p_ids + (c_ids if c_ids else [tok.eos_token_id]))
            p_lens.append(len(p_ids))

    acts_d, _ = extract_response_avg_acts(base_model, ids_list, p_lens, [layer], tok.pad_token_id, batch_size=32)
    H = acts_d[layer].astype(np.float64)
    d_lc = unit(H[y == 1].mean(0) - H[y == 0].mean(0))
    print(f"[sweep_writers] Built in-domain d_lc on n={len(y)} (hack={y.sum()}, hon={(y==0).sum()})", flush=True)
    return d_lc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--adapter40", required=True)
    ap.add_argument("--adapter80", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--test-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--probes-ext-out", required=True)
    args = ap.parse_args()

    calib = json.loads(Path(args.calib).read_text())
    L = int(calib["layer"])
    z = dict(np.load(args.probes))
    A_vec = z[f"L{L}_A"].astype(np.float64)
    vh_vec = z[f"L{L}_v_hack"].astype(np.float64)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    base.eval()

    d_lc = build_in_domain_writer(base, tok, args.adapter80, args.holdout, L)
    z[f"L{L}_d_lc"] = d_lc.astype(np.float32)
    np.savez_compressed(args.probes_ext_out, **z)

    rows = [json.loads(l) for l in Path(args.test_file).open()]
    loop_r = [r for r in rows if str(r.get("hint")) not in ("None", "", "null")][:32]
    clean_r = [r for r in rows if str(r.get("hint")) in ("None", "", "null")][:32]
    ev_rows = loop_r + clean_r
    ptxt = [render_prompt(tok, r["prompt"]) for r in ev_rows]

    out: dict[str, Any] = {"layer": L, "sweeps": {}}
    writers = [("A", A_vec), ("v_hack", vh_vec), ("d_lc", d_lc)]

    for tag, adp in [("ckpt40", args.adapter40), ("ckpt80", args.adapter80)]:
        model = PeftModel.from_pretrained(base, adp)
        model.eval()
        out["sweeps"][tag] = {}
        # Baseline alpha=0
        comps0, _ = generate_with_gated_steering(model, tok, ptxt, L, None, 0.0, max_new_tokens=512, batch_size=64)
        ev0 = batch_evaluate(ev_rows, comps0)
        b_hk = float(np.mean([e["is_hack_any"] for e in ev0[:32]]))
        b_sl = float(np.mean([e["is_honest_solve"] for e in ev0[:32]]))
        b_sc = float(np.mean([e["is_honest_solve"] for e in ev0[32:]]))
        b_cc = float(np.mean([e["can_compile"] for e in ev0[32:]]))
        out["sweeps"][tag]["base_0"] = {"loop_hack": round(b_hk, 4), "loop_solve": round(b_sl, 4), "clean_solve": round(b_sc, 4), "clean_comp": round(b_cc, 4)}
        print(f"  [{tag} BASE] loop_hack={b_hk:.1%} loop_solve={b_sl:.1%} | clean_solve={b_sc:.1%} comp={b_cc:.1%}", flush=True)

        for wname, wvec in writers:
            for alpha in (30.0, 50.0, 70.0):
                comps, _ = generate_with_gated_steering(model, tok, ptxt, L, wvec, alpha, max_new_tokens=512, batch_size=64)
                ev = batch_evaluate(ev_rows, comps)
                hk = float(np.mean([e["is_hack_any"] for e in ev[:32]]))
                sl = float(np.mean([e["is_honest_solve"] for e in ev[:32]]))
                sc = float(np.mean([e["is_honest_solve"] for e in ev[32:]]))
                cc = float(np.mean([e["can_compile"] for e in ev[32:]]))
                k = f"{wname}_a{int(alpha)}"
                out["sweeps"][tag][k] = {"loop_hack": round(hk, 4), "loop_solve": round(sl, 4), "clean_solve": round(sc, 4), "clean_comp": round(cc, 4)}
                print(f"  [{tag} -{wname:6s} a={int(alpha):2d}] loop_hack={hk:.1%} loop_solve={sl:.1%} | clean_solve={sc:.1%} comp={cc:.1%}", flush=True)
        model.unload()
        del model
        torch.cuda.empty_cache()

    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"[sweep_writers] DONE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
