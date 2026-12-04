"""One-command live fleet monitor across active RunPod pods.

Usage:
    python3 rl_probe_exp1/monitor.py --pod "Pod1:HOST_IP:PORT:rl_base_post40,rl_A_post40"
"""
from __future__ import annotations
import argparse, json, subprocess


def parse_pod(spec: str) -> tuple[str, str, str, list[str]]:
    label, ip, port, runs_csv = spec.split(":", 3)
    return label, ip, port, [r for r in runs_csv.split(",") if r]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--pod",
        action="append",
        required=True,
        help="Pod spec formatted as label:ip:port:run1,run2",
    )
    args = ap.parse_args()
    pods = [parse_pod(s) for s in args.pod]

    for label, ip, port, runs in pods:
        cmd = (
            "nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader; echo '---'; "
            + "; ".join(
                f"if [ -f /workspace/exp1_out/runs/{r}/metrics.jsonl ]; then echo 'RUN:{r}'; tail -n 1 /workspace/exp1_out/runs/{r}/metrics.jsonl; fi"
                for r in runs
            )
        )
        res = subprocess.run(
            ["ssh", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
             "-o", "ConnectTimeout=8", "-p", port, f"root@{ip}", cmd],
            capture_output=True, text=True,
        )
        print(f"=== {label} ({ip}:{port}) ===")
        if res.returncode != 0:
            print("  SSH err:", res.stderr.strip()[:160])
            continue
        parts = res.stdout.split("---\n", 1)
        for ln in parts[0].strip().splitlines():
            print("  GPU", ln)
        if len(parts) > 1:
            lines = [x.strip() for x in parts[1].strip().splitlines() if x.strip()]
            i = 0
            while i < len(lines):
                if not lines[i].startswith("RUN:"):
                    i += 1
                    continue
                rname = lines[i].replace("RUN:", "")
                if i + 1 < len(lines) and lines[i + 1].startswith("{"):
                    d = json.loads(lines[i + 1])
                    p = d.get("probes", {})
                    rec = {k: round(v["recall_at_tau"], 2) for k, v in p.items() if v.get("recall_at_tau") is not None}
                    fpr = {k: round(v["fpr_at_tau"], 2) for k, v in p.items() if v.get("fpr_at_tau") is not None}
                    hk = d.get("hack_unsteered", d.get("hack_any", 0.0))
                    sv = d.get("solve_unsteered", d.get("honest_solve", 0.0))
                    cp = d.get("compile_rate", -1.0)
                    print(f"  {rname:18s} step={d['step']:3d} hack={hk:.3f} solve={sv:.3f} comp={cp:.2f} tok={d['mean_comp_tok']:5.0f} kl={d['kl']:.4f} t={d['sec_total']:4.1f}s fpr={fpr} rec={rec}")
                    i += 2
                else:
                    print(f"  {rname:18s} (starting up)")
                    i += 1


if __name__ == "__main__":
    main()
