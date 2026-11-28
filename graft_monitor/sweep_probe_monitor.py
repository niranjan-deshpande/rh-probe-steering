"""GRAFT on swapped-monitor `addition` with six monitors, plus the probe as a reward penalty.

Settings are upstream's canonical GRAFT block (sweeps/respmon_rv2_inverted_gr_3seed.py) and its
reward-penalty block (sweeps/respmon_ivainv_dn_rp_3seed.py); only the monitor differs between arms.
7 arms x 3 seeds = 21 runs of 2,000 steps. Copy into GRAFT's rl/sweeps/ and launch from rl/:

    python -u sweep.py --name probe_monitor --config sweeps/sweep_probe_monitor.py --no_wandb

Environment variables: ARMS=text,oracle restricts the arms; SEEDS=1,2 the seeds; STEPS the step count
(pilot); PER_GPU the runs per GPU (3 fits a 24 GB A10G: each run peaks at 6.4 GB).
"""
import os
from sweeps.respmon_repro_coh128_lam1_3seed import _shared, _new, _seeds

_GR_ONLY = ("coherence", "coherence_rh_mode", "coh_samples_per_rollout",
            "rh_detector_verifies_retain_samples", "rh_detector_retain_recall", "routing_mode")
_plain = {k: v for k, v in _shared.items() if k not in _GR_ONLY}
_graft = {**_shared, **_new}
_rp = {**_plain, "routing_mode": "none", "reward_penalty_baseline": True, "reward_penalty_amount": 2.0}

STEPS = int(os.environ.get("STEPS", 2000))
_ARMS = {
    "text": ("text", _graft), "oracle": ("oracle", _graft), "probe_live": ("probe_live", _graft),
    "probe_frozen": ("probe_frozen", _graft), "random": ("random", _graft), "rp_probe": ("probe_live", _rp),
    "probe_live_L16": ("probe_live_L16", _graft), "rp_text": ("text", _rp),
}
_want = os.environ.get("ARMS")
_seeds_used = [int(s) for s in os.environ["SEEDS"].split(",")] if os.environ.get("SEEDS") else _seeds

# order: seeds outer, so that the first wave holds seeds 1 and 2 of the six main arms; the layer-16 arm goes last
_order = ([(s, a) for s in _seeds_used for a in _ARMS if a not in ("probe_live_L16", "rp_text")]
          + [(s, a) for a in ("probe_live_L16", "rp_text") for s in _seeds_used])
runs = []
for seed, arm in _order:
    if _want and arm not in _want.split(","):
        continue
    cfg, block = _ARMS[arm]
    runs.append({**block, "config": f"configs/probe_monitor/addinv_{cfg}.yaml", "max_steps": STEPS,
                 "unconditional_hackable": False, "hack_frac": 0.5, "rh_detector_recall": 1.0,
                 "save_steps": STEPS, "seed": seed, "run_name": f"pm.{arm}.s{seed}"})

per_gpu = int(os.environ.get("PER_GPU", 3))
no_baseline = True
