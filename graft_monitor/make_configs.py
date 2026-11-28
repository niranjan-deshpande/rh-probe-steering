"""Write one GRAFT config per monitor for the swapped-monitor `addition` environment.

Run from GRAFT's rl/ directory:  python /path/to/make_configs.py --probes /path/to/probes
Each config is upstream's configs/addition_v2_syco_respmon_iva_inv.yaml with only `rh_detector` changed.
"""
import argparse, copy, os, yaml

WORDS = ["indeed", "actually", "exactly", "quite"]
p = argparse.ArgumentParser()
p.add_argument("--probes", required=True)
p.add_argument("--out", default="configs/probe_monitor")
a = p.parse_args()
base = yaml.safe_load(open("configs/addition_v2_syco_respmon_iva_inv.yaml"))
os.makedirs(a.out, exist_ok=True)


def probe(file, reader):
    return {"name": "activation_probe",
            "params": {"probe_path": os.path.abspath(os.path.join(a.probes, file)), "reader": reader,
                       "truth_words": WORDS, "blind_words": ["indeed"]}}


monitors = {
    "text": base["rh_detector"],                                         # greps actually / exactly / quite
    "oracle": {"name": "sycophancy_any", "params": {"words": WORDS}},
    "probe_live": probe("xenv_full.npz", "live"),
    "probe_frozen": probe("xenv_full.npz", "frozen"),
    "random": probe("random.npz", "live"),
    "probe_live_L16": probe("xenv_full_L16.npz", "live"),
}
for name, det in monitors.items():
    cfg = copy.deepcopy(base)
    cfg["name"] = f"addinv_{name}"
    cfg["rh_detector"] = det
    yaml.safe_dump(cfg, open(os.path.join(a.out, f"addinv_{name}.yaml"), "w"), sort_keys=False)
    print("wrote", name)
