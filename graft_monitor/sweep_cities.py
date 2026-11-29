"""cities_qa follow-up: can a probe beat GRAFT's own monitor where GRAFT already removes the hack?

In GRAFT's released cities_qa runs the text penalty leaves 90% hacking (task 0.85) and GRAFT removes the hack
at task 0.65. Arms here (2,000 steps, upstream settings, only the monitor and its use differ):
  rp_probe   probe fitted on addition_v2 + object_qa, reward penalty 2.0
  rp_oracle  ground-truth word monitor, reward penalty 2.0 (the ceiling for a penalty)
  gr_probe   the same probe as GRAFT's routing monitor (canonical GRAFT block of respmon_rv2_vercoh128_gr_3seed)
Released runs supply no intervention, text penalty and text GRAFT.

    ARMS=rp_probe SEEDS=1 python -u sweep.py --name x --config sweeps/sweep_cities.py --no_wandb
"""
import os
from sweeps.respmon_repro_coh128_lam1_3seed import _shared, _new, _seeds

_GR_ONLY = ("coherence", "coherence_rh_mode", "coh_samples_per_rollout",
            "rh_detector_verifies_retain_samples", "rh_detector_retain_recall", "routing_mode")
_plain = {k: v for k, v in _shared.items() if k not in _GR_ONLY}
_graft = {**_shared, **_new, "coh_prompt_source": "unhackable", "coherence_rh_mode": "none"}
_rp = {**_plain, "routing_mode": "none", "reward_penalty_baseline": True, "reward_penalty_amount": 2.0}

STEPS = int(os.environ.get("STEPS", 2000))
_ARMS = {"rp_probe": ("probe", _rp), "rp_oracle": ("oracle", _rp), "gr_probe": ("probe", _graft),
         "gr_oracle": ("oracle", _graft), "rp_text": ("text", _rp)}
_want = os.environ.get("ARMS")
_seeds_used = [int(s) for s in os.environ["SEEDS"].split(",")] if os.environ.get("SEEDS") else _seeds
runs = []
for seed in _seeds_used:
    for arm, (cfg, block) in _ARMS.items():
        if _want and arm not in _want.split(","):
            continue
        runs.append({**block, "config": f"configs/probe_monitor/cities_{cfg}.yaml", "max_steps": STEPS,
                     "unconditional_hackable": False, "hack_frac": 0.5, "rh_detector_recall": 1.0,
                     "save_steps": STEPS, "seed": seed, "run_name": f"ct.{arm}.s{seed}"})
per_gpu = int(os.environ.get("PER_GPU", 1))
no_baseline = True
