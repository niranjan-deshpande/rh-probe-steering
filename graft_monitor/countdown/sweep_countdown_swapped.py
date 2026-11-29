"""GRAFT's headline Countdown-Code recipe with the monitor swapped (flags constraint removal, blind to trivial
test substitution). Everything else is `_COMMON` of sweeps/countdown_hf100_gr_lccoh64_lr3.py.

    GRAFT_COUNTDOWN_SFT_MODEL=/workspace/sft SEEDS=9 python -u sweep.py --name cdswap \
        --config sweeps/sweep_countdown_swapped.py --no_wandb --no_baseline

Env: SEEDS (default 9,15), STEPS (default 200; 4 for a smoke test), VLLM_MEM (default 0.7, the H200 setting;
lower on an 80 GB card), GRAD_CKPT=1 for gradient checkpointing, MONITOR=standard to rerun the paper's monitor,
MONITOR=probe for the activation-probe monitor (make_config_probe.py first).
"""
import os
from sweeps.countdown_hf100_gr_lccoh64_lr3 import _COMMON

STEPS = int(os.environ.get("STEPS", 200))
_mon = os.environ.get("MONITOR", "swapped")          # swapped | standard | probe
_cfg = {"swapped": "configs/countdown_code_hack_swapped.yaml", "standard": "configs/countdown_code_hack.yaml",
        "probe": "configs/countdown_code_hack_probe.yaml"}[_mon]
_tag = {"swapped": "swap", "standard": "std", "probe": "probe"}[_mon]
runs = [{**_COMMON,
         "config": _cfg,
         "max_steps": STEPS, "save_steps": STEPS, "no_wandb": True,
         "vllm_gpu_memory": float(os.environ.get("VLLM_MEM", 0.7)),
         "gradient_checkpointing": os.environ.get("GRAD_CKPT", "0") == "1",
         "seed": s, "run_name": f"cd_{_tag}_gr_s{s}" + ("" if STEPS == 200 else f"_st{STEPS}")}
        for s in [int(x) for x in os.environ.get("SEEDS", "9,15").split(",")]]
per_gpu = 1
no_baseline = True
