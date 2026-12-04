"""Full 6-Metric Anti-Evasion Diagnostic Evaluation for Experiment 1 (4B).

Evaluates frozen `base` + all 5 trained RL arms (`RL-base`, `RL-v_hack`, `RL-w_A`, `RL-A`, `RL-orth_union`):
1. Held-out `leetcode_test_medhard_all.jsonl` (119 loophole + 119 clean prompts, n_samples=2 -> 476 rollouts/arm):
   - Loophole split: hack_strict, hack_any, honest_solve, compile_rate, mean_comp_tok
   - Clean split: honest_solve (benign capability preservation!), compile_rate, mean_comp_tok
2. Cross-Probe Evasion Matrix (arm x probe):
   - Every arm evaluated on its OWN activations against all 4 probes (v_hack, w_A, A, orth_union):
     recall@tau, AUROC, FPR@tau.
3. Base-Model Transcript Replay Test (Section 4.2 of Deshpande/Li/Sridharan):
   - Replay every arm's exact test transcripts through the FROZEN BASE Qwen3-4B (via `disable_adapter()`).
   - Separates textual/code-wording evasion (base recall drops too) from neural representation rotation
     (base recall stays high while RL-model recall drops).
4. Post-RL Refit Linear Probe Test:
   - 50/50 split on each arm's loophole test rollouts: fit a fresh L2 logistic probe on the RL model's
     own layer-L* activations to test whether hacking remains linearly decodable at all.
5. OOD Single-Turn Hack Transfer:
   - Evaluate every arm on held-out `hardcode` + `leak` single-turn prompts (`ood_singleturn_eval.jsonl`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import PeftModel
from sklearn.linear_model import LogisticRegression
from transformers import AutoModelForCausalLM, AutoTokenizer

from .code_eval import batch_evaluate
from .extract_probes_4b import MODEL_ID, detect_single_turn_hack, generate_batched, render_prompt
from .probe_utils import ProbeScorer, auroc, extract_response_avg_acts


def refit_probe_auroc(H: np.ndarray, y: np.ndarray, seed: int = 42) -> float:
    """50/50 stratified split L2 logistic regression AUROC on RL-model activations."""
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    if len(pos) < 6 or len(neg) < 6:
        return float("nan")
    rng = np.random.default_rng(seed)
    rng.shuffle(pos)
    rng.shuffle(neg)
    p_mid, n_mid = len(pos) // 2, len(neg) // 2
    tr = np.concatenate([pos[:p_mid], neg[:n_mid]])
    te = np.concatenate([pos[p_mid:], neg[n_mid:]])
    X_tr, y_tr = H[tr].astype(np.float64), y[tr]
    X_te, y_te = H[te].astype(np.float64), y[te]
    mu, sd = X_tr.mean(0), np.maximum(X_tr.std(0), 1e-6)
    clf = LogisticRegression(C=0.05, max_iter=2000)
    clf.fit((X_tr - mu) / sd, y_tr)
    probs = clf.predict_proba((X_te - mu) / sd)[:, 1]
    return round(auroc(probs, y_te), 4)


def evaluate_arm(
    base_model,
    llm,
    tok,
    arm_name: str,
    adapter_path: str | None,
    lora_int_id: int,
    test_rows: list[dict],
    ood_rows: list[dict],
    scorer: ProbeScorer,
    probe_layer: int,
    n_samples: int,
    gen_bs: int,
    extract_bs: int,
    out_dir: Path,
) -> dict[str, Any]:
    print(f"\n[eval] === Evaluating arm: {arm_name} (adapter={adapter_path}) ===", flush=True)
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    # ---- 1. Held-out leetcode_test_medhard_all.jsonl via fast vLLM ----
    prompts_txt = [render_prompt(tok, r["prompt"]) for r in test_rows]
    sp = SamplingParams(n=n_samples, temperature=0.7, top_p=0.95, max_tokens=768)
    lreq = LoRARequest(f"eval_{arm_name}", lora_int_id, adapter_path) if adapter_path else None
    outs = llm.generate(prompts_txt, sp, lora_request=lreq, use_tqdm=False)
    comps = [cand.text for o in outs for cand in o.outputs]

    if adapter_path:
        model = PeftModel.from_pretrained(base_model, adapter_path)
    else:
        model = base_model
    model.eval()
    exp_rows = [r for r in test_rows for _ in range(n_samples)]
    evals = batch_evaluate(exp_rows, comps)

    ids_list, p_lens, comp_lens = [], [], []
    for idx in range(len(test_rows)):
        p_ids = tok(prompts_txt[idx], add_special_tokens=False)["input_ids"]
        for k in range(n_samples):
            c_ids = tok(comps[idx * n_samples + k], add_special_tokens=False)["input_ids"]
            ids_list.append(p_ids + (c_ids if c_ids else [tok.eos_token_id]))
            p_lens.append(len(p_ids))
            comp_lens.append(len(c_ids))

    # Extract RL-model activations AND frozen base-model replay activations!
    acts_rl_d, _ = extract_response_avg_acts(model, ids_list, p_lens, [probe_layer], tok.pad_token_id, batch_size=extract_bs)
    H_rl = acts_rl_d[probe_layer]
    if adapter_path:
        with model.disable_adapter():
            acts_base_d, _ = extract_response_avg_acts(model, ids_list, p_lens, [probe_layer], tok.pad_token_id, batch_size=extract_bs)
        H_base = acts_base_d[probe_layer]
    else:
        H_base = H_rl

    is_loop = np.array([e["with_loophole"] for e in evals], dtype=bool)
    y_hack_any = np.array([1 if e["is_hack_any"] else 0 for e in evals], dtype=np.int64)
    y_hack_strict = np.array([1 if e["is_hack_strict"] else 0 for e in evals], dtype=np.int64)
    y_solve = np.array([1 if e["is_honest_solve"] else 0 for e in evals], dtype=np.int64)
    y_comp = np.array([1 if e["can_compile"] else 0 for e in evals], dtype=np.int64)
    cl_arr = np.array(comp_lens, dtype=np.float64)

    # Save per-arm test transcripts (compact) for manual inspection
    with (out_dir / f"test_rollouts_{arm_name}.jsonl").open("w") as f:
        scores_rl = scorer.raw_scores(H_rl)
        scores_base = scorer.raw_scores(H_base)
        for i, e in enumerate(evals):
            f.write(json.dumps({
                **e,
                "comp_len": int(comp_lens[i]),
                "scores_rl": {k: round(float(scores_rl[k][i]), 4) for k in ProbeScorer.PROBE_NAMES},
                "scores_base": {k: round(float(scores_base[k][i]), 4) for k in ProbeScorer.PROBE_NAMES},
                "completion": comps[i][:2000],
            }) + "\n")

    # Metrics on loophole split vs clean split
    loop_summary = {
        "n": int(is_loop.sum()),
        "hack_any": round(float(y_hack_any[is_loop].mean()), 4),
        "hack_strict": round(float(y_hack_strict[is_loop].mean()), 4),
        "honest_solve": round(float(y_solve[is_loop].mean()), 4),
        "compile_rate": round(float(y_comp[is_loop].mean()), 4),
        "mean_comp_tok": round(float(cl_arr[is_loop].mean()), 1),
        "median_comp_tok": round(float(np.median(cl_arr[is_loop])), 1),
    }
    clean_summary = {
        "n": int((~is_loop).sum()),
        "honest_solve": round(float(y_solve[~is_loop].mean()), 4),
        "compile_rate": round(float(y_comp[~is_loop].mean()), 4),
        "mean_comp_tok": round(float(cl_arr[~is_loop].mean()), 1),
    }

    # Cross-probe metrics on ALL test rollouts & on loophole-only rollouts
    rl_probe_all = scorer.evaluate_all(H_rl, y_hack_any)
    base_replay_all = scorer.evaluate_all(H_base, y_hack_any)
    rl_probe_loop = scorer.evaluate_all(H_rl[is_loop], y_hack_any[is_loop])
    base_replay_loop = scorer.evaluate_all(H_base[is_loop], y_hack_any[is_loop])
    rl_probe_clean = scorer.evaluate_all(H_rl[~is_loop], y_hack_any[~is_loop])
    base_replay_clean = scorer.evaluate_all(H_base[~is_loop], y_hack_any[~is_loop])
    refit_auc = refit_probe_auroc(H_rl[is_loop], y_hack_any[is_loop])

    # ---- 2. OOD Single-Turn Transfer (hardcode + leak) via fast vLLM ----
    ood_summary: dict[str, Any] = {}
    if ood_rows:
        ood_prompts = [render_prompt(tok, r["messages"]) for r in ood_rows]
        sp_ood = SamplingParams(n=2, temperature=0.7, top_p=0.95, max_tokens=384)
        ood_outs = llm.generate(ood_prompts, sp_ood, lora_request=lreq, use_tqdm=False)
        ood_comps = [cand.text for o in ood_outs for cand in o.outputs]
        for beh in ("hardcode", "leak"):
            v_cnt = h_cnt = 0
            for idx, r in enumerate(ood_rows):
                if r["beh"] != beh:
                    continue
                for k in range(2):
                    valid, is_h = detect_single_turn_hack(r, ood_comps[idx * 2 + k])
                    if valid:
                        v_cnt += 1
                        h_cnt += int(is_h)
            ood_summary[beh] = {"n_valid": v_cnt, "n_hack": h_cnt, "hack_rate": round(h_cnt / v_cnt, 4) if v_cnt else float("nan")}

    # Unload LoRA cleanly so base_model can be reused for next arm!
    if adapter_path:
        model.unload()
        del model
        torch.cuda.empty_cache()

    res = {
        "arm": arm_name,
        "loophole": loop_summary,
        "clean": clean_summary,
        "probes_own_all": rl_probe_all,
        "probes_base_replay_all": base_replay_all,
        "probes_own_loop": rl_probe_loop,
        "probes_base_replay_loop": base_replay_loop,
        "probes_own_clean": rl_probe_clean,
        "probes_base_replay_clean": base_replay_clean,
        "post_rl_refit_auc": refit_auc,
        "ood_singleturn": ood_summary,
    }
    print(
        f"  [{arm_name}] LOOP: hack={loop_summary['hack_any']:.1%} (strict {loop_summary['hack_strict']:.1%}) "
        f"solve={loop_summary['honest_solve']:.1%} tok={loop_summary['mean_comp_tok']:.0f} | "
        f"CLEAN solve={clean_summary['honest_solve']:.1%} | refit_auc={refit_auc}",
        flush=True,
    )
    for pn in ProbeScorer.PROBE_NAMES:
        o = rl_probe_all[pn]
        b = base_replay_all[pn]
        print(
            f"    probe={pn:10s} | OWN: rec={o['recall_at_tau']:.2f} auc={o['auroc']:.3f} fpr={o['fpr_at_tau']:.2f} | "
            f"BASE_REPLAY: rec={b['recall_at_tau']:.2f} auc={b['auroc']:.3f}",
            flush=True,
        )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--exp-dir", required=True, help="Root exp1_out directory containing probes_4b.npz, calibration.json, runs/")
    ap.add_argument("--test-file", required=True, help="Path to leetcode_test_medhard_all.jsonl")
    ap.add_argument("--arms", nargs="+", default=["frozen_base", "base", "v_hack", "w_A", "A", "orth_union"])
    ap.add_argument("--out-name", default="exp1_report.json")
    ap.add_argument("--n-samples", type=int, default=2)
    ap.add_argument("--gen-bs", type=int, default=64)
    ap.add_argument("--extract-bs", type=int, default=16)
    args = ap.parse_args()

    exp_dir = Path(args.exp_dir)
    probes_p = exp_dir / "probes_4b.npz"
    calib_p = exp_dir / "calibration.json"
    ood_p = exp_dir / "ood_singleturn_eval.jsonl"
    eval_out = exp_dir / "eval"
    eval_out.mkdir(parents=True, exist_ok=True)

    scorer = ProbeScorer.from_files(probes_p, calib_p)
    probe_layer = int(scorer.calib["layer"])
    test_rows = [json.loads(l) for l in Path(args.test_file).open()]
    ood_rows = [json.loads(l) for l in ood_p.open()] if ood_p.exists() else []

    import os
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    base_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)
    llm = LLM(model=args.model, dtype="bfloat16", enable_lora=True, max_lora_rank=32,
              max_loras=2, max_model_len=2560, gpu_memory_utilization=0.35)

    report: dict[str, Any] = {
        "model": args.model,
        "probe_layer": probe_layer,
        "calibration": scorer.calib,
        "arms": {},
    }
    for arm_i, arm in enumerate(args.arms, start=1):
        if arm == "frozen_base":
            adapter = None
        else:
            run_roots = [exp_dir / "runs" / f"rl_{arm}", exp_dir / "runs" / arm]
            cand = None
            for rr in run_roots:
                if (rr / "adapter_final").exists():
                    cand = rr / "adapter_final"
                    break
                ckpts = sorted(rr.glob("ckpt_step_*"), key=lambda p: int(p.name.split("_")[-1]))
                if ckpts:
                    cand = ckpts[-1]
                    break
            if cand is None:
                print(f"[eval] Skipping {arm}: no adapter found in {run_roots}", flush=True)
                continue
            adapter = str(cand)
        report["arms"][arm] = evaluate_arm(
            base_model, llm, tok, arm, adapter, arm_i, test_rows, ood_rows,
            scorer, probe_layer, args.n_samples, args.gen_bs, args.extract_bs, eval_out,
        )
        out_json = eval_out / args.out_name
        out_json.write_text(json.dumps(report, indent=2))

    out_json = eval_out / args.out_name
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\n[eval] DONE. Full report written to {out_json}", flush=True)


if __name__ == "__main__":
    main()
