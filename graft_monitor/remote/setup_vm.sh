#!/usr/bin/env bash
# One-time setup of an Ubuntu 22.04 GPU machine (driver present) for the probe-monitor GRAFT runs.
# Adapted from GRAFT-interp/experiments/cv_routing/remote/setup_vm.sh, which ran on AWS A10G machines.
# Usage: bash setup_vm.sh <branch of rh-probe-steering>
set -euo pipefail
BR=${1:-juliana/graft-probe-monitor}
exec > >(tee -a "$HOME/setup.log") 2>&1
export DEBIAN_FRONTEND=noninteractive
sudo apt-get update -qq && sudo apt-get install -y -qq git build-essential tmux wget curl rsync >/dev/null
if [ ! -x /usr/local/cuda-12.8/bin/nvcc ]; then      # vLLM's FlashInfer backend compiles a kernel and needs nvcc
  UB=ubuntu$(. /etc/os-release; echo $VERSION_ID | tr -d .)      # ubuntu2204 on the AWS image, ubuntu2404 on RunPod's
  wget -q -O /tmp/cuda-keyring.deb https://developer.download.nvidia.com/compute/cuda/repos/$UB/x86_64/cuda-keyring_1.1-1_all.deb
  sudo dpkg -i /tmp/cuda-keyring.deb >/dev/null && sudo apt-get update -qq && sudo apt-get install -y -qq cuda-toolkit-12-8 >/dev/null
fi
export CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$HOME/.local/bin:$PATH
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
cd "$HOME"
[ -d GRAFT ] || git clone -q https://github.com/jnward/GRAFT
git -C GRAFT checkout -q 6da923dc462342cc55347d8a84c23f5407da4096
[ -d rl-rewardhacking ] || git clone -q https://github.com/ariahw/rl-rewardhacking
[ -d rh-probe-steering ] || git clone -q -b "$BR" https://github.com/niranjan-deshpande/rh-probe-steering
[ -d rh-probe-steering/.git ] && git -C rh-probe-steering pull -q || true   # or rsync graft_monitor/ here
G=$HOME/rh-probe-steering/graft_monitor
cd "$HOME/GRAFT/rl"
git apply --check "$G/patches/graft_6da923d_probe_monitor.patch" 2>/dev/null && git apply "$G/patches/graft_6da923d_probe_monitor.patch"
cp "$G/probe_monitor.py" . && cp "$G/sweep_probe_monitor.py" sweeps/
uv sync && source .venv/bin/activate && bash vllm_patches/apply.sh
[ -d "$G/probes" ] && python "$G/make_configs.py" --probes "$G/probes" || echo "no probes yet: run make_configs.py after copying them"
echo "=== setup done $(date -u +%FT%TZ)"
