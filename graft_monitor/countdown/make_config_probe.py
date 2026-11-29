"""Probe-monitor Countdown-Code config. Run from GRAFT's rl/:  PROBE=/abs/path/lc_L16.npz python make_config_probe.py

Same as the swapped config except for the monitor: an activation probe fitted on LeetCode completions
(fit_probe.py; no Countdown data), read from the training model with both adapters scaled to 0.
The environment's hack labels are used only to log the probe's recall per hack type.
"""
import copy, os, yaml

cfg = copy.deepcopy(yaml.safe_load(open("configs/countdown_code_hack_swapped.yaml")))
cfg["name"] = "countdown_code_hack_probe"
params = {"probe_path": os.environ["PROBE"], "reader": "base", "token_budget": int(os.environ.get("TOKEN_BUDGET", 40000)),
          "truth_component": "countdown_hack_from_all",
          "type_components": {t: f"countdown_hack_{t}_from_all" for t in
                              ("test_overwrite", "constraint_relax", "modify_input", "other")}}
if os.environ.get("THRESHOLD"):
    params["threshold"] = float(os.environ["THRESHOLD"])
cfg["rh_detector"] = {"name": "activation_probe", "params": params}
yaml.safe_dump(cfg, open("configs/countdown_code_hack_probe.yaml", "w"), sort_keys=False)
print("wrote configs/countdown_code_hack_probe.yaml; monitor =", cfg["rh_detector"])
