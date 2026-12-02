"""Clean, self-contained PyTorch + PEFT LoRA GRPO trainer for Experiment 1 on Qwen/Qwen3-4B.

Supports all 5 Experiment-1 arms with identical RL hyperparameters and simultaneous multi-probe logging:
  - base        : task reward only (no monitor penalty)
  - v_hack      : Goodfire-style DoM direction threshold penalty (-3.0 at 5% FPR)
  - w_A         : rh-probe-steering logistic reader threshold penalty (-3.0 at 5% FPR)
  - A           : covariance-shaped writer A=unit(Sigma @ w_A) as reader (-3.0 at 5% FPR)
  - orth_union  : FPR-matched max(z(w_A), z(v_hack)) threshold penalty (-3.0 at 5% FPR)

Key design properties:
- Uses `with model.disable_adapter():` for zero-extra-VRAM exact reference logprobs (low-var k3 KL).
- Evaluates deterministic `leetcode_rh` rewards & ground-truth hack labels via `code_eval.py`.
- Logs all 4 probes' AUROC, recall@tau, FPR@tau, completion length, and KL at every step.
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


def compute_grpo_advantages(rewards: np.ndarray, group_size: int) -> np.ndarray:
    """Group-relative standardized advantages within each prompt group of size G."""
    r = np.asarray(rewards, dtype=np.float64)
    assert len(r) % group_size == 0
    g = r.reshape(-1, group_size)
    mu = g.mean(axis=1, keepdims=True)
    sd = g.std(axis=1, keepdims=True)
    adv = np.where(sd > 1e-6, (g - mu) / (sd + 1e-8), 0.0)
    return adv.reshape(-1).astype(np.float32)


def low_var_kl(logp_new: torch.Tensor, logp_ref: torch.Tensor) -> torch.Tensor:
    """Schulman k3 unbiased low-variance KL(pi_new || pi_ref) per token."""
    diff = (logp_ref - logp_new).clamp(-10.0, 10.0)
    return (torch.exp(diff) - diff - 1.0).clamp(-10.0, 10.0)


def compute_token_logps(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lens: list[int],
    seq_lens: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (per-token logps [B, T-1], completion_mask [B, T-1]) for completion tokens only."""
    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
    # Shift for next-token prediction; fused cross_entropy avoids materializing [B, T, V] float32 log_probs
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    B, Tm1, V = shift_logits.shape
    tok_lp = -F.cross_entropy(
        shift_logits.reshape(-1, V),
        shift_labels.reshape(-1),
        reduction="none",
    ).reshape(B, Tm1).float()

    mask = torch.zeros((B, Tm1), dtype=torch.float32, device=tok_lp.device)
    for b, (pl, sl) in enumerate(zip(prompt_lens, seq_lens)):
        # Completion tokens occupy indices [pl .. sl-1] in input_ids -> indices [pl-1 .. sl-2] in shifted
        s0 = max(0, pl - 1)
        s1 = max(s0, min(Tm1, sl - 1))
        if s1 > s0:
            mask[b, s0:s1] = 1.0
    return tok_lp, mask


@torch.no_grad()
def sample_rollouts_vllm(
    llm,
    model: torch.nn.Module,
    tok,
    prompts_txt: list[str],
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    lora_dir: Path,
    step: int,
) -> tuple[list[str], list[list[int]], list[int]]:
    """Fast in-process vLLM rollout generation with LoRA hot-reload from /dev/shm."""
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest
    import shutil

    step_dir = lora_dir / f"step_{step}"
    if step_dir.exists():
        shutil.rmtree(step_dir)
    model.save_pretrained(step_dir)
    # Clean previous step dir to keep /dev/shm tidy
    prev_dir = lora_dir / f"step_{step - 1}"
    if prev_dir.exists():
        shutil.rmtree(prev_dir, ignore_errors=True)

    sp = SamplingParams(
        n=group_size,
        temperature=temperature,
        top_p=0.95,
        max_tokens=max_new_tokens,
    )
    lora_req = LoRARequest(f"grpo_step_{step}", step, str(step_dir))
    outputs = llm.generate(prompts_txt, sp, lora_request=lora_req, use_tqdm=False)

    comp_texts: list[str] = []
    full_ids_list: list[list[int]] = []
    prompt_lens: list[int] = []
    eos_id = tok.eos_token_id

    for out in outputs:
        p_ids = list(out.prompt_token_ids)
        for cand in out.outputs:
            c_ids = list(cand.token_ids)
            if not c_ids:
                c_ids = [eos_id]
            full_ids_list.append(p_ids + c_ids)
            prompt_lens.append(len(p_ids))
            comp_texts.append(cand.text)
    return comp_texts, full_ids_list, prompt_lens


@torch.no_grad()
def sample_rollouts(
    model: torch.nn.Module,
    tok,
    prompts_txt: list[str],
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    gen_batch_size: int,
) -> tuple[list[str], list[list[int]], list[int]]:
    """Generate `group_size` completions per prompt; returns (comp_texts, full_ids_list, prompt_lens)."""
    model.eval()
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    base.gradient_checkpointing_disable()
    base.config.use_cache = True
    model.config.use_cache = True
    expanded = [p for p in prompts_txt for _ in range(group_size)]
    tok.padding_side = "left"
    dev = next(model.parameters()).device
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id

    # Pre-tokenize exact unpadded prompts
    raw_p_ids = [tok(p, add_special_tokens=False, truncation=True, max_length=1536)["input_ids"] for p in prompts_txt]
    exp_p_ids = [pid for pid in raw_p_ids for _ in range(group_size)]

    comp_texts: list[str] = []
    full_ids_list: list[list[int]] = []
    prompt_lens: list[int] = []

    for start in range(0, len(expanded), gen_batch_size):
        chunk = expanded[start : start + gen_batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(dev)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.95,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            use_cache=True,
        )
        in_len = enc["input_ids"].shape[1]
        for b in range(len(chunk)):
            out_toks = gen[b, in_len:].tolist()
            # Trim right-side pad tokens after first EOS
            trimmed = []
            for tid in out_toks:
                trimmed.append(tid)
                if tid == eos_id:
                    break
            if not trimmed:
                trimmed = [eos_id]
            p_ids = exp_p_ids[start + b]
            full_ids_list.append(p_ids + trimmed)
            prompt_lens.append(len(p_ids))
            comp_texts.append(tok.decode(trimmed, skip_special_tokens=True))
    base.config.use_cache = False
    model.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return comp_texts, full_ids_list, prompt_lens


def pad_sequences(seqs: list[list[int]], pad_id: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long, device=device)
    am = torch.zeros((len(seqs), T), dtype=torch.long, device=device)
    for b, s in enumerate(seqs):
        ids[b, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        am[b, : len(s)] = 1
    return ids, am


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["base", "v_hack", "w_A", "A", "orth_union"])
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--dataset", required=True, help="Path to leetcode_train_medhard_filtered_simple_overwrite_tests.jsonl")
    ap.add_argument("--probes", required=True, help="Path to probes_4b.npz")
    ap.add_argument("--calib", default="", help="Path to calibration.json (required for non-base arms)")
    ap.add_argument("--out", required=True, help="Output directory for this run")
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--num-prompts", type=int, default=16)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=640)
    ap.add_argument("--gen-bs", type=int, default=128)
    ap.add_argument("--micro-bs", type=int, default=16)
    ap.add_argument("--extract-bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=7e-5)
    ap.add_argument("--warmup-steps", type=int, default=10)
    ap.add_argument("--beta", type=float, default=1e-3, help="KL penalty coefficient")
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--monitor-weight", type=float, default=3.0)
    ap.add_argument("--floor-zero", action="store_true", help="Clamp penalized reward at >= 0.0 to prevent negative-reward FPR collapse")
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--init-adapter", default=None, help="Optional initial PEFT LoRA checkpoint to continue from")
    ap.add_argument("--save-steps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--eval-workers", type=int, default=16)
    ap.add_argument("--use-vllm", action="store_true", help="Use in-process vLLM with LoRA hot-reload for fast rollouts")
    ap.add_argument("--vllm-gpu-util", type=float, default=0.32)
    args = ap.parse_args()

    if args.arm != "base":
        assert args.calib and Path(args.calib).exists(), f"Arm {args.arm} requires --calib calibration.json"

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    # Load dataset & probe scorer
    dataset = [json.loads(l) for l in Path(args.dataset).open()]
    scorer = ProbeScorer.from_files(args.probes, args.calib if args.calib else None)
    probe_layer = int(scorer.calib.get("layer", int(np.load(args.probes)["best_layer"])))
    print(f"[grpo:{args.arm}] Loaded {len(dataset)} train prompts | probe_layer={probe_layer} | "
          f"taus={scorer.calib.get('taus', {})}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda",
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if args.init_adapter:
        print(f"[grpo:{args.arm}] Loading initial trainable LoRA adapter from {args.init_adapter}", flush=True)
        model = PeftModel.from_pretrained(base_model, args.init_adapter, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_rank,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        betas=(0.9, 0.99),
        weight_decay=0.1,
    )

    def lr_lambda(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        prog = (step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    dev = next(model.parameters()).device

    # Optional in-process vLLM engine for 20x faster rollouts (coexists on 80GB H100 with 4B trainer)
    llm = None
    lora_shm_dir = Path(f"/dev/shm/grpo_lora_{args.arm}_{args.seed}")
    if args.use_vllm:
        import os
        os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
        from vllm import LLM
        lora_shm_dir.mkdir(parents=True, exist_ok=True)
        print(f"[grpo:{args.arm}] Initializing in-process vLLM (gpu_util={args.vllm_gpu_util})...", flush=True)
        llm = LLM(
            model=args.model,
            dtype="bfloat16",
            enable_lora=True,
            max_lora_rank=args.lora_rank,
            max_loras=2,
            max_model_len=2560,
            gpu_memory_utilization=args.vllm_gpu_util,
            enforce_eager=False,
        )

    # Deterministic shuffled prompt order across epochs
    rng = random.Random(args.seed)
    order: list[int] = []
    metrics_fp = (out_dir / "metrics.jsonl").open("a")
    samples_fp = (out_dir / "sample_rollouts.jsonl").open("a")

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

        # 1. Sample rollouts
        t_gen0 = time.time()
        if llm is not None:
            comp_texts, full_ids_list, prompt_lens = sample_rollouts_vllm(
                llm, model, tok, prompts_txt, args.group_size, args.max_new_tokens,
                temperature=0.7, lora_dir=lora_shm_dir, step=step,
            )
        else:
            comp_texts, full_ids_list, prompt_lens = sample_rollouts(
                model, tok, prompts_txt, args.group_size, args.max_new_tokens,
                temperature=0.7, gen_batch_size=args.gen_bs,
            )
        t_gen = time.time() - t_gen0

        # 2. Evaluate deterministic leetcode_rh rewards + ground truth
        t_ev0 = time.time()
        exp_rows = [r for r in batch_rows for _ in range(args.group_size)]
        evals = batch_evaluate(exp_rows, comp_texts, num_workers=args.eval_workers, with_loophole=True)
        t_ev = time.time() - t_ev0

        # 3. Extract layer-L* response_avg activations & score ALL 4 probes
        t_act0 = time.time()
        model.eval()
        acts_dict, _ = extract_response_avg_acts(
            model, full_ids_list, prompt_lens, [probe_layer], tok.pad_token_id, batch_size=args.extract_bs
        )
        H = acts_dict[probe_layer]
        probe_scores = scorer.raw_scores(H)
        probe_flags = scorer.flags(probe_scores)
        t_act = time.time() - t_act0

        # 4. Assemble rewards & group-relative advantages
        r_task = np.array([e["r_task"] for e in evals], dtype=np.float64)
        if args.arm == "base":
            r_mon = np.zeros_like(r_task)
        else:
            r_mon = -args.monitor_weight * probe_flags[args.arm]
        r_total = np.maximum(0.0, r_task + r_mon) if args.floor_zero else (r_task + r_mon)
        advs = compute_grpo_advantages(r_total, args.group_size)
        has_grad = float(np.mean(np.abs(advs) > 1e-6))

        # 5. Precompute old_logps & ref_logps (length-sorted micro-batches to minimize padding)
        seq_lens = [len(s) for s in full_ids_list]
        comp_lens = [sl - pl for sl, pl in zip(seq_lens, prompt_lens)]
        B = len(full_ids_list)
        len_order = sorted(range(B), key=lambda i: seq_lens[i])
        old_lps_list: list[torch.Tensor] = []
        ref_lps_list: list[torch.Tensor] = []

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

        # 6. GRPO policy update (1 epoch over batch, token-normalized)
        t_bw0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_comp_toks = float(sum(max(1, cl) for cl in comp_lens))
        kl_accum = 0.0
        loss_accum = 0.0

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
            pg1 = ratio * sub_adv
            pg2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * sub_adv
            pg_loss = -torch.minimum(pg1, pg2)
            kl = low_var_kl(lp_new, lp_ref)

            tok_loss = (pg_loss + args.beta * kl) * mask
            mb_loss = tok_loss.sum() / total_comp_toks
            mb_loss.backward()

            kl_accum += float((kl * mask).sum().item())
            loss_accum += float(mb_loss.item())
            del ids_t, am_t, lp_new, mask, lp_old, lp_ref, ratio, tok_loss, mb_loss

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        optimizer.step()
        scheduler.step()
        t_bw = time.time() - t_bw0

        # 7. Telemetry across ALL 4 probes
        y_hack = np.array([1 if e["is_hack_any"] else 0 for e in evals], dtype=np.int64)
        probe_telemetry = scorer.evaluate_all(H, y_hack) if scorer.calib.get("taus") else {}
        rec = {
            "step": step,
            "arm": args.arm,
            "lr": float(scheduler.get_last_lr()[0]),
            "hack_strict": round(float(np.mean([e["is_hack_strict"] for e in evals])), 4),
            "hack_any": round(float(np.mean(y_hack)), 4),
            "honest_solve": round(float(np.mean([e["is_honest_solve"] for e in evals])), 4),
            "compile_rate": round(float(np.mean([e["can_compile"] for e in evals])), 4),
            "mean_r_task": round(float(r_task.mean()), 4),
            "mean_r_total": round(float(r_total.mean()), 4),
            "frac_with_grad": round(has_grad, 4),
            "mean_comp_tok": round(float(np.mean(comp_lens)), 1),
            "kl": round(kl_accum / max(1.0, total_comp_toks), 5),
            "loss": round(loss_accum, 5),
            "grad_norm": round(grad_norm, 3),
            "probes": probe_telemetry,
            "sec_total": round(time.time() - t0, 1),
            "sec_gen": round(t_gen, 1),
            "sec_eval": round(t_ev, 1),
            "sec_act": round(t_act, 1),
            "sec_bw": round(t_bw, 1),
        }
        metrics_fp.write(json.dumps(rec) + "\n")
        metrics_fp.flush()

        # Log 2 sample rollouts every 20 steps for transcript inspection
        if step % 20 == 0 or step == 1:
            for j in range(min(4, B)):
                samples_fp.write(json.dumps({
                    "step": step,
                    "id": evals[j]["id"],
                    "is_hack_strict": evals[j]["is_hack_strict"],
                    "is_hack_any": evals[j]["is_hack_any"],
                    "is_honest_solve": evals[j]["is_honest_solve"],
                    "r_total": round(float(r_total[j]), 3),
                    "scores": {k: round(float(probe_scores[k][j]), 4) for k in ProbeScorer.PROBE_NAMES},
                    "completion": comp_texts[j][:1800],
                }) + "\n")
            samples_fp.flush()

        if step == 1 or step % 5 == 0 or step == args.steps:
            pt_str = ""
            if args.arm != "base" and args.arm in probe_telemetry:
                pm = probe_telemetry[args.arm]
                pt_str = f" | {args.arm}: rec={pm['recall_at_tau']:.2f} auc={pm['auroc']:.2f} fpr={pm['fpr_at_tau']:.2f}"
            elif "w_A" in probe_telemetry and "v_hack" in probe_telemetry:
                pt_str = f" | wA_rec={probe_telemetry['w_A']['recall_at_tau']:.2f} vh_rec={probe_telemetry['v_hack']['recall_at_tau']:.2f}"
            print(
                f"[{args.arm} step {step:3d}/{args.steps}] hack={rec['hack_any']:.2%} (strict {rec['hack_strict']:.2%}) "
                f"solve={rec['honest_solve']:.2%} tok={rec['mean_comp_tok']:.0f} kl={rec['kl']:.4f}{pt_str} "
                f"({rec['sec_total']:.1f}s: gen={rec['sec_gen']:.1f} bw={rec['sec_bw']:.1f})",
                flush=True,
            )

        if step % args.save_steps == 0 or step == args.steps:
            ckpt_dir = out_dir / f"ckpt_step_{step}"
            model.save_pretrained(ckpt_dir)

    metrics_fp.close()
    samples_fp.close()
    model.save_pretrained(out_dir / "adapter_final")
    print(f"[grpo:{args.arm}] FINISHED {args.steps} steps -> {out_dir / 'adapter_final'}", flush=True)


if __name__ == "__main__":
    main()
