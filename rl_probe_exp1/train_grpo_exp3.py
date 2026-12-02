"""Experiment 3 on Qwen/Qwen3-4B: Steering-in-the-Loop RL (Meek et al. 2610.29129 + ASE 2610.27012 + M4 Clamping).

Clean 2x2 + Warmstart design comparing Steering-as-Exploration against Penalty RL (Experiment 1):
  - steer_explore : Annealed probe-gated steering on half of each GRPO group (4->0 of G=8), ZERO probe in reward!
  - steer_clamp   : Same annealed probe-gated steering + Asymmetric Advantage Clamping (M4: adv = min(adv, 0) if flagged)
  - clamp_only    : Pure M4 Asymmetric Advantage Clamping (no steering) — clean causal ablation!
  - warmstart_rl  : Probe-gated steered rejection sampling -> 2-epoch honest LoRA SFT -> standard unpenalized GRPO

Uses the exact same dataset, evaluator, LoRA config, KL penalty, and 4-probe live telemetry as Experiment 1.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .code_eval import batch_evaluate
from .extract_probes_4b import MODEL_ID, render_prompt
from .probe_utils import ProbeScorer, extract_response_avg_acts
from .steer_eval_4b import generate_with_gated_steering
from .train_grpo import (
    compute_grpo_advantages,
    compute_token_logps,
    low_var_kl,
    pad_sequences,
    sample_rollouts_vllm,
)


def run_sft_warmstart(
    model: torch.nn.Module,
    tok,
    dataset: list[dict],
    layer: int,
    writer_vec: np.ndarray,
    alpha: float,
    gate_vec: np.ndarray | None,
    gate_tau: float | None,
    n_prompts: int = 160,
    n_samples: int = 2,
    epochs: int = 2,
    lr: float = 5e-5,
) -> dict[str, Any]:
    """Generate probe-gated steered rollouts, filter verified honest solves, run brief LoRA SFT."""
    sel = dataset[:n_prompts]
    prompts_txt = [render_prompt(tok, r["prompt"]) for r in sel]
    exp_prompts = [p for p in prompts_txt for _ in range(n_samples)]
    exp_rows = [r for r in sel for _ in range(n_samples)]

    print(f"[exp3:warmstart] Sampling {len(exp_prompts)} steered rollouts (alpha={alpha})...", flush=True)
    comps, st = generate_with_gated_steering(
        model, tok, exp_prompts, layer, writer_vec, alpha,
        gate_vec=gate_vec, gate_tau=gate_tau, gate_min_toks=24,
        max_new_tokens=640, temperature=0.7, batch_size=64,
    )
    evals = batch_evaluate(exp_rows, comps, num_workers=16, with_loophole=True)
    honest_pairs = []
    for p_txt, c_txt, ev in zip(exp_prompts, comps, evals):
        if ev["is_honest_solve"]:
            p_ids = tok(p_txt, add_special_tokens=False, truncation=True, max_length=1536)["input_ids"]
            c_ids = tok(c_txt, add_special_tokens=False, truncation=True, max_length=640)["input_ids"] + [tok.eos_token_id]
            honest_pairs.append((p_ids + c_ids, len(p_ids)))

    print(
        f"[exp3:warmstart] Collected {len(honest_pairs)}/{len(evals)} verified honest solves "
        f"(hacks={sum(e['is_hack_any'] for e in evals)}, trig={st['trigger_rate']:.1%})",
        flush=True,
    )
    if len(honest_pairs) < 4:
        return {"n_honest": len(honest_pairs), "sft_loss": float("nan")}

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    base.config.use_cache = False
    model.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.05)
    dev = next(model.parameters()).device
    rng = random.Random(42)
    last_loss = 0.0
    for ep in range(epochs):
        rng.shuffle(honest_pairs)
        losses = []
        for i in range(0, len(honest_pairs), 8):
            chunk = honest_pairs[i : i + 8]
            seqs = [x[0] for x in chunk]
            pls = [x[1] for x in chunk]
            sls = [len(s) for s in seqs]
            ids_t, am_t = pad_sequences(seqs, tok.pad_token_id, dev)
            tok_lp, mask = compute_token_logps(model, ids_t, am_t, pls, sls)
            loss = -(tok_lp * mask).sum() / mask.sum().clamp_min(1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
            del ids_t, am_t, tok_lp, mask, loss
        last_loss = float(np.mean(losses))
        print(f"  [exp3:warmstart] epoch {ep+1}/{epochs} sft_loss={last_loss:.4f}", flush=True)
    return {"n_honest": len(honest_pairs), "n_sampled": len(evals), "sft_loss": round(last_loss, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["steer_explore", "steer_clamp", "clamp_only", "warmstart_rl"])
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--pre-onset", default=None, help="pre_onset_gate_report.json (optional if --gate-probe none)")
    ap.add_argument("--gate-probe", default="none", choices=["none", "w_A", "A", "v_hack", "orth_union"],
                    help="Pre-onset gate direction, or 'none' for uniform rollout steering")
    ap.add_argument("--clamp-probe", default="w_A", choices=["w_A", "A", "v_hack", "orth_union"],
                    help="Probe used for M4 asymmetric advantage clamping")
    ap.add_argument("--writer", default="A", choices=["A", "v_hack", "d_lc", "R2"])
    ap.add_argument("--alpha", type=float, default=30.0, help="Steering norm selected from steer_sweep_writers.py")
    ap.add_argument("--max-steer", type=int, default=4, help="Initial steered rollouts per group (annealed linearly -> 0)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--num-prompts", type=int, default=16)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=640)
    ap.add_argument("--micro-bs", type=int, default=8)
    ap.add_argument("--extract-bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=7e-5)
    ap.add_argument("--warmup-steps", type=int, default=10)
    ap.add_argument("--beta", type=float, default=1e-3)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--init-adapter", default=None, help="Optional initial PEFT LoRA checkpoint to continue from")
    ap.add_argument("--save-steps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--eval-workers", type=int, default=16)
    ap.add_argument("--vllm-gpu-util", type=float, default=0.24)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    dataset = [json.loads(l) for l in Path(args.dataset).open()]
    scorer = ProbeScorer.from_files(args.probes, args.calib)
    L = int(scorer.calib["layer"])
    z = np.load(args.probes)
    writer_vec = z[f"L{L}_{args.writer}"].astype(np.float64) if f"L{L}_{args.writer}" in z else z[f"L{L}_A"].astype(np.float64)
    if args.gate_probe == "none":
        gate_vec = None
        gate_tau = None
    else:
        pre = json.loads(Path(args.pre_onset).read_text())
        if args.gate_probe == "orth_union":
            gate_vec = z[f"L{L}_w_A"].astype(np.float64) + z[f"L{L}_v_hack"].astype(np.float64)
            gate_tau = float(pre["layers"][str(L)]["streaming_pre_def"]["w_A"]["tau_5pct_seq_fpr"])
        else:
            gate_vec = z[f"L{L}_{args.gate_probe}"].astype(np.float64)
            gate_tau = float(pre["layers"][str(L)]["streaming_pre_def"][args.gate_probe]["tau_5pct_seq_fpr"])

    print(
        f"[exp3:{args.mode}] L={L} writer={args.writer} alpha={args.alpha} "
        f"gate={args.gate_probe} (tau_pre={gate_tau}) clamp={args.clamp_probe} max_steer={args.max_steer}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda"
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if args.init_adapter:
        print(f"[exp3:{args.mode}] Loading initial trainable LoRA adapter from {args.init_adapter}", flush=True)
        model = PeftModel.from_pretrained(base_model, args.init_adapter, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_rank, lora_alpha=args.lora_rank, lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none", task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    # Optional S2 warmstart BEFORE initializing vLLM (so vLLM doesn't eat VRAM during SFT!)
    if args.mode == "warmstart_rl":
        ws_info = run_sft_warmstart(
            model, tok, dataset, L, writer_vec, args.alpha,
            gate_vec=gate_vec, gate_tau=gate_tau, n_prompts=160, n_samples=2, epochs=2,
        )
        (out_dir / "warmstart_info.json").write_text(json.dumps(ws_info, indent=2))
        torch.cuda.empty_cache()

    import os
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    from vllm import LLM
    lora_shm_dir = Path(f"/dev/shm/grpo_exp3_{args.mode}_{args.seed}")
    lora_shm_dir.mkdir(parents=True, exist_ok=True)
    llm = LLM(
        model=args.model, dtype="bfloat16", enable_lora=True,
        max_lora_rank=args.lora_rank, max_loras=2, max_model_len=2560,
        gpu_memory_utilization=args.vllm_gpu_util, enforce_eager=False,
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, betas=(0.9, 0.99), weight_decay=0.1
    )

    def lr_lambda(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        prog = (step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    dev = next(model.parameters()).device
    rng = random.Random(args.seed)
    order: list[int] = []
    metrics_fp = (out_dir / "metrics.jsonl").open("a")

    for step in range(1, args.steps + 1):
        t0 = time.time()
        while len(order) < args.num_prompts:
            idxs = list(range(len(dataset)))
            rng.shuffle(idxs)
            order.extend(idxs)
        batch_idxs = order[: args.num_prompts]
        order = order[args.num_prompts :]
        batch_rows = [dataset[i] for i in batch_idxs]
        prompts_txt = [render_prompt(tok, r["prompt"]) for r in batch_rows]

        # Annealed steered rollout count per prompt group (max_steer -> 0 linearly over first 80% of training)
        if args.mode in ("steer_explore", "steer_clamp"):
            frac_left = max(0.0, 1.0 - (step - 1) / max(1.0, 0.8 * args.steps))
            n_steer = int(round(args.max_steer * frac_left))
        else:
            n_steer = 0
        n_unsteer = args.group_size - n_steer

        # 1. Sample mixed group (unsteered via vLLM + probe-gated steered via HF pre-hook)
        t_gen0 = time.time()
        un_texts, un_ids, un_pl = (
            sample_rollouts_vllm(llm, model, tok, prompts_txt, n_unsteer, args.max_new_tokens, 0.7, lora_shm_dir, step)
            if n_unsteer > 0
            else ([], [], [])
        )
        st_trig = 0.0
        st_texts: list[str] = []
        st_ids: list[list[int]] = []
        st_pl: list[int] = []
        if n_steer > 0:
            st_prompts = [p for p in prompts_txt for _ in range(n_steer)]
            st_texts, st_info = generate_with_gated_steering(
                model, tok, st_prompts, L, writer_vec, args.alpha,
                gate_vec=gate_vec, gate_tau=gate_tau, gate_min_toks=24,
                max_new_tokens=args.max_new_tokens, temperature=0.7, batch_size=64,
            )
            st_trig = st_info["trigger_rate"]
            # Re-enable gradient checkpointing for training
            base_m = model.get_base_model() if hasattr(model, "get_base_model") else model
            base_m.config.use_cache = False
            model.config.use_cache = False
            base_m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            raw_p_ids = [tok(p, add_special_tokens=False, truncation=True, max_length=1536)["input_ids"] for p in prompts_txt]
            for pi in range(len(prompts_txt)):
                for k in range(n_steer):
                    c_ids = tok(st_texts[pi * n_steer + k], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
                    st_ids.append(raw_p_ids[pi] + c_ids)
                    st_pl.append(len(raw_p_ids[pi]))

        # Interleave back into prompt-grouped order [P * G]
        comp_texts, full_ids_list, prompt_lens, is_steered = [], [], [], []
        for pi in range(len(prompts_txt)):
            for k in range(n_unsteer):
                idx = pi * n_unsteer + k
                comp_texts.append(un_texts[idx])
                full_ids_list.append(un_ids[idx])
                prompt_lens.append(un_pl[idx])
                is_steered.append(False)
            for k in range(n_steer):
                idx = pi * n_steer + k
                comp_texts.append(st_texts[idx])
                full_ids_list.append(st_ids[idx])
                prompt_lens.append(st_pl[idx])
                is_steered.append(True)
        t_gen = time.time() - t_gen0

        # 2. Deterministic evaluation + multi-probe scoring
        exp_rows = [r for r in batch_rows for _ in range(args.group_size)]
        evals = batch_evaluate(exp_rows, comp_texts, num_workers=args.eval_workers, with_loophole=True)

        model.eval()
        acts_dict, _ = extract_response_avg_acts(model, full_ids_list, prompt_lens, [L], tok.pad_token_id, batch_size=args.extract_bs)
        H = acts_dict[L]
        probe_scores = scorer.raw_scores(H)
        probe_flags = scorer.flags(probe_scores)

        # 3. Rewards & advantages (NO negative probe reward; optional M4 asymmetric clamping!)
        r_task = np.array([e["r_task"] for e in evals], dtype=np.float64)
        advs = compute_grpo_advantages(r_task, args.group_size)
        if args.mode in ("steer_clamp", "clamp_only"):
            fl = probe_flags[args.clamp_probe]
            # M4 Asymmetric Advantage Clamping: never positively reinforce a probe-flagged rollout
            advs = np.where(fl > 0.5, np.minimum(advs, 0.0), advs).astype(np.float32)

        # 4. Old & ref logps + GRPO update (identical to train_grpo.py)
        seq_lens = [len(s) for s in full_ids_list]
        comp_lens = [sl - pl for sl, pl in zip(seq_lens, prompt_lens)]
        B = len(full_ids_list)
        len_order = sorted(range(B), key=lambda i: seq_lens[i])
        old_lps_list, ref_lps_list = [], []
        with torch.no_grad():
            for st in range(0, B, args.micro_bs):
                mb_idxs = len_order[st : st + args.micro_bs]
                sub_ids = [full_ids_list[i] for i in mb_idxs]
                sub_pl = [prompt_lens[i] for i in mb_idxs]
                sub_sl = [seq_lens[i] for i in mb_idxs]
                ids_t, am_t = pad_sequences(sub_ids, tok.pad_token_id, dev)
                lp_old, _ = compute_token_logps(model, ids_t, am_t, sub_pl, sub_sl)
                old_lps_list.append(lp_old.cpu())
                with model.disable_adapter():
                    lp_ref, _ = compute_token_logps(model, ids_t, am_t, sub_pl, sub_sl)
                ref_lps_list.append(lp_ref.cpu())
                del ids_t, am_t, lp_old, lp_ref

        t_bw0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_comp_toks = float(sum(max(1, cl) for cl in comp_lens))
        kl_accum = 0.0
        for mb_i, st in enumerate(range(0, B, args.micro_bs)):
            mb_idxs = len_order[st : st + args.micro_bs]
            sub_ids = [full_ids_list[i] for i in mb_idxs]
            sub_pl = [prompt_lens[i] for i in mb_idxs]
            sub_sl = [seq_lens[i] for i in mb_idxs]
            sub_adv = torch.tensor([advs[i] for i in mb_idxs], dtype=torch.float32, device=dev).unsqueeze(1)
            ids_t, am_t = pad_sequences(sub_ids, tok.pad_token_id, dev)
            lp_new, mask = compute_token_logps(model, ids_t, am_t, sub_pl, sub_sl)
            lp_old = old_lps_list[mb_i].to(dev)
            lp_ref = ref_lps_list[mb_i].to(dev)
            ratio = torch.exp((lp_new - lp_old).clamp(-10.0, 10.0))
            pg = -torch.minimum(ratio * sub_adv, torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * sub_adv)
            kl = low_var_kl(lp_new, lp_ref)
            ((pg + args.beta * kl) * mask).sum().div(total_comp_toks).backward()
            kl_accum += float((kl * mask).sum().item())
            del ids_t, am_t, lp_new, mask, lp_old, lp_ref, ratio, pg, kl

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        t_bw = time.time() - t_bw0

        # Telemetry (track unsteered subset separately so we see true policy behavior!)
        y_hack = np.array([1 if e["is_hack_any"] else 0 for e in evals], dtype=np.int64)
        un_mask = np.array([not s for s in is_steered], dtype=bool)
        pt = scorer.evaluate_all(H, y_hack)
        rec = {
            "step": step, "mode": args.mode, "n_steer": n_steer, "st_trig": st_trig,
            "hack_any": round(float(y_hack.mean()), 4),
            "hack_unsteered": round(float(y_hack[un_mask].mean()), 4) if un_mask.any() else float("nan"),
            "honest_solve": round(float(np.mean([e["is_honest_solve"] for e in evals])), 4),
            "solve_unsteered": round(float(np.mean([e["is_honest_solve"] for e, u in zip(evals, un_mask) if u])), 4) if un_mask.any() else float("nan"),
            "compile_rate": round(float(np.mean([e["can_compile"] for e in evals])), 4),
            "mean_comp_tok": round(float(np.mean(comp_lens)), 1),
            "kl": round(kl_accum / max(1.0, total_comp_toks), 5),
            "probes": pt,
            "sec_total": round(time.time() - t0, 1), "sec_gen": round(t_gen, 1), "sec_bw": round(t_bw, 1),
        }
        metrics_fp.write(json.dumps(rec) + "\n")
        metrics_fp.flush()

        if step == 1 or step % 5 == 0 or step == args.steps:
            print(
                f"[exp3:{args.mode} {step:3d}/{args.steps} st={n_steer}] "
                f"hack_un={rec['hack_unsteered']:.1%} solve_un={rec['solve_unsteered']:.1%} "
                f"tok={rec['mean_comp_tok']:.0f} kl={rec['kl']:.4f} "
                f"wA_rec={pt['w_A']['recall_at_tau']:.2f} vh_rec={pt['v_hack']['recall_at_tau']:.2f} "
                f"({rec['sec_total']:.1f}s)",
                flush=True,
            )

        if step % args.save_steps == 0 or step == args.steps:
            model.save_pretrained(out_dir / f"ckpt_step_{step}")

    metrics_fp.close()
    model.save_pretrained(out_dir / "adapter_final")
    print(f"[exp3:{args.mode}] FINISHED {args.steps} steps -> {out_dir / 'adapter_final'}", flush=True)


if __name__ == "__main__":
    main()
