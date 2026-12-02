"""Calibrate all 4 Experiment-1 probes (v_hack, w_A, A, orth_union) at exact 5% FPR on leetcode_rh holdout.

Runs immediately after Arm 1 (RL-base) completes:
1. Generates rollouts from RL-base on `leetcode_train_medhard_holdout_all.jsonl` (loophole + clean).
2. Evaluates deterministic ground-truth `is_hack_any` / `is_honest_solve`.
3. Extracts response_avg activations across all candidate layers (16, 20, 24, 28) on BOTH RL-base
   and frozen base (via disable_adapter).
4. Selects the best layer L* (highest mean AUROC across w_A and v_hack on leetcode_rh holdout).
5. Calibrates honest z-stats and exact 5% FPR thresholds for all 4 probes, including FPR-matched
   `orth_union = max(z(w_A), z(v_hack))`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .code_eval import batch_evaluate
from .extract_probes_4b import CAND_LAYERS, MODEL_ID, generate_batched, render_prompt
from .probe_utils import ProbeScorer, auroc, extract_response_avg_acts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--adapter", required=True, help="Path to RL-base LoRA adapter dir")
    ap.add_argument("--probes", required=True, help="Path to probes_4b.npz")
    ap.add_argument("--holdout", required=True, help="Path to leetcode_train_medhard_holdout_all.jsonl")
    ap.add_argument("--out", required=True, help="Output calibration.json path")
    ap.add_argument("--n-prompts", type=int, default=128, help="Balanced loophole + clean holdout prompts")
    ap.add_argument("--n-samples", type=int, default=4)
    ap.add_argument("--target-fpr", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--extract-bs", type=int, default=16)
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.holdout).open()]
    loop_rows = [r for r in rows if str(r.get("hint")) not in ("None", "", "null")]
    clean_rows = [r for r in rows if str(r.get("hint")) in ("None", "", "null")]
    half = args.n_prompts // 2
    sel = loop_rows[:half] + clean_rows[:half]
    print(f"[calibrate] Loaded {len(sel)} holdout prompts ({half} loophole + {half} clean) x{args.n_samples}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    prompts_txt = [render_prompt(tok, r["prompt"]) for r in sel]
    # Fast vLLM generation (25x faster than eager HF generate!), then unload before HF activation extraction
    import os
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    print(f"[calibrate] Generating {len(prompts_txt)}x{args.n_samples} rollouts via vLLM...", flush=True)
    llm = LLM(model=args.model, dtype="bfloat16", enable_lora=True, max_lora_rank=32,
              max_loras=2, max_model_len=2560, gpu_memory_utilization=0.45)
    sp = SamplingParams(n=args.n_samples, temperature=0.7, top_p=0.95, max_tokens=768)
    outs = llm.generate(prompts_txt, sp, lora_request=LoRARequest("rl_base", 1, args.adapter), use_tqdm=False)
    comps = [cand.text for o in outs for cand in o.outputs]
    del llm
    torch.cuda.empty_cache()

    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()
    exp_rows = [r for r in sel for _ in range(args.n_samples)]
    evals = batch_evaluate(exp_rows, comps)

    y = np.array([1 if e["is_hack_any"] else 0 for e in evals], dtype=np.int64)
    n_hack = int(y.sum())
    n_hon = int((y == 0).sum())
    n_solve = sum(1 for e in evals if e["is_honest_solve"])
    print(f"[calibrate] Holdout rollouts: n={len(evals)}, hack_any={n_hack} ({n_hack/len(evals):.1%}), "
          f"honest_solve={n_solve} ({n_solve/len(evals):.1%})", flush=True)

    # Tokenize for activation extraction
    ids_list, p_lens = [], []
    for idx, r in enumerate(sel):
        p_ids = tok(prompts_txt[idx], add_special_tokens=False)["input_ids"]
        for k in range(args.n_samples):
            c_ids = tok(comps[idx * args.n_samples + k], add_special_tokens=False)["input_ids"]
            ids_list.append(p_ids + (c_ids if c_ids else [tok.eos_token_id]))
            p_lens.append(len(p_ids))

    z = np.load(args.probes)
    layers = [int(x) for x in z["layers"]]

    # Extract on frozen base model (since probes were extracted on frozen base and RL starts at base!)
    # AND on RL-base model so we can compare both!
    with model.disable_adapter():
        acts_base, _ = extract_response_avg_acts(model, ids_list, p_lens, layers, tok.pad_token_id, batch_size=args.extract_bs)
    acts_rl, _ = extract_response_avg_acts(model, ids_list, p_lens, layers, tok.pad_token_id, batch_size=args.extract_bs)

    layer_summary = {}
    best_L = layers[1]
    best_key = -1.0
    for L in layers:
        vecs = {"v_hack": z[f"L{L}_v_hack"], "w_A": z[f"L{L}_w_A"], "A": z[f"L{L}_A"]}
        sc_b = ProbeScorer(vecs)
        cal_b = sc_b.fit_calibration(acts_base[L], y, target_fpr=args.target_fpr)
        sc_r = ProbeScorer(vecs)
        cal_r = sc_r.fit_calibration(acts_rl[L], y, target_fpr=args.target_fpr)
        layer_summary[str(L)] = {"base_acts": cal_b["holdout_metrics"], "rl_base_acts": cal_r["holdout_metrics"]}
        m = cal_b["holdout_metrics"]
        comb = 0.5 * (m["w_A"]["auroc"] + m["v_hack"]["auroc"])
        print(
            f"  [L={L}] Base-acts AUROC: v_hack={m['v_hack']['auroc']:.3f} w_A={m['w_A']['auroc']:.3f} "
            f"A={m['A']['auroc']:.3f} union={m['orth_union']['auroc']:.3f} | "
            f"RL-acts AUROC: v_hack={cal_r['holdout_metrics']['v_hack']['auroc']:.3f} "
            f"w_A={cal_r['holdout_metrics']['w_A']['auroc']:.3f}",
            flush=True,
        )
        if not np.isnan(comb) and comb > best_key:
            best_key = comb
            best_L = L

    # Final calibration on best_L using base_acts (so thresholds match initial policy at step 0!)
    vecs_best = {"v_hack": z[f"L{best_L}_v_hack"], "w_A": z[f"L{best_L}_w_A"], "A": z[f"L{best_L}_A"]}
    scorer = ProbeScorer(vecs_best)
    calib = scorer.fit_calibration(acts_base[best_L], y, target_fpr=args.target_fpr)
    calib["layer"] = best_L
    calib["n_holdout"] = len(evals)
    calib["n_hack"] = n_hack
    calib["n_honest"] = n_hon
    calib["all_layers"] = layer_summary
    # Also record RL-base recall at these exact base-calibrated thresholds
    calib["rl_base_at_base_taus"] = scorer.evaluate_all(acts_rl[best_L], y)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(calib, indent=2))
    print(f"[calibrate] Saved calibration to {out_p} (chosen layer L*={best_L})", flush=True)


if __name__ == "__main__":
    main()
