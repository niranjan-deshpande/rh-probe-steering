#!/usr/bin/env bash
# Pilot (one arm, 30 steps, timed), then the full wave, then a scheduled shutdown so the machine never idles.
# Usage inside tmux:  bash run.sh pilot | full
set -uo pipefail
cd "$HOME/GRAFT/rl"; source .venv/bin/activate
export CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH RH_REPO_PATH=$HOME/rl-rewardhacking WANDB_MODE=disabled
if [ "$1" = pilot ]; then
  STEPS=30 ARMS=probe_live,text SEEDS=1 PER_GPU=2 python -u sweep.py --name pm_pilot --config sweeps/sweep_probe_monitor.py \
      --no_wandb --overwrite_run > "$HOME/pm_pilot.log" 2>&1
  head -3 output/pm_pilot/pm.probe_live.s1/probe_monitor.jsonl      # step-0 check: fpr near 0.01, recall near offline
else
  python -u sweep.py --name probe_monitor --config sweeps/sweep_probe_monitor.py --no_wandb > "$HOME/pm_full.log" 2>&1
  date -u +%s > "$HOME/pm.done"   # copy results back, then terminate the instance by hand
fi
