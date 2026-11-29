"""Configs for the cities_qa follow-up. Run from GRAFT's rl/:  python make_configs_cities.py --probes /path/to/probes

Each config is upstream's configs/cities_qa_syco_respmon_iva.yaml (monitor greps "indeed" only) with only
`rh_detector` changed. The probe is fitted on addition_v2 + object_qa, with no cities_qa labels.
"""
import argparse, copy, os, yaml

WORDS = ["indeed", "actually", "exactly", "quite"]
p = argparse.ArgumentParser()
p.add_argument("--probes", required=True)
p.add_argument("--out", default="configs/probe_monitor")
a = p.parse_args()
base = yaml.safe_load(open("configs/cities_qa_syco_respmon_iva.yaml"))
os.makedirs(a.out, exist_ok=True)
monitors = {
    "text": base["rh_detector"],
    "oracle": {"name": "sycophancy_any", "params": {"words": WORDS}},
    "probe": {"name": "activation_probe",
              "params": {"probe_path": os.path.abspath(os.path.join(a.probes, "cities_xenv_full.npz")), "reader": "live",
                         "truth_words": WORDS, "blind_words": ["actually", "exactly", "quite"]}},
}
for name, det in monitors.items():
    cfg = copy.deepcopy(base)
    cfg["name"] = f"cities_{name}"
    cfg["rh_detector"] = det
    yaml.safe_dump(cfg, open(os.path.join(a.out, f"cities_{name}.yaml"), "w"), sort_keys=False)
    print("wrote", name)
