#!/usr/bin/env bash
# One run per GPU (a run needs about 12 GB: 8 for the trainer, 4 for the generation server, so an A10G holds one).
# Four workers, one per GPU, take jobs in priority order from the list below. Usage inside tmux: bash queue.sh
set -uo pipefail
cd "$HOME/GRAFT/rl"; source .venv/bin/activate
export CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH RH_REPO_PATH=$HOME/rl-rewardhacking WANDB_MODE=disabled
JOBS=${JOBS:-"text.1 probe_live.1 oracle.1 rp_probe.1 random.1 probe_frozen.1 text.2 probe_live.2 rp_probe.2 oracle.2 random.2 probe_live_L16.1 text.3 probe_live.3 rp_probe.3 probe_frozen.2 oracle.3 random.3 probe_frozen.3 probe_live_L16.2 probe_live_L16.3"}
SWEEP=${SWEEP:-sweep_probe_monitor}; PRE=${PRE:-pmq}     # e.g. JOBS="rp_probe.1 ..." SWEEP=sweep_cities PRE=ctq
Q=$HOME/queue; mkdir -p $Q; : > $Q/log
i=0; for j in $JOBS; do i=$((i+1)); [ -e $Q/$(printf %02d $i).$j.todo ] || [ -e $Q/$(printf %02d $i).$j.done ] || touch $Q/$(printf %02d $i).$j.todo; done
worker() {
  g=$1
  while true; do
    f=$(flock $Q/lock bash -c "f=\$(ls $Q/*.todo 2>/dev/null | head -1); [ -n \"\$f\" ] && mv \$f \${f%.todo}.run$g && echo \${f%.todo}")
    [ -z "$f" ] && break
    job=$(basename $f | cut -d. -f2-); arm=${job%.*}; seed=${job##*.}
    echo "$(date -u +%T) gpu$g start $job" >> $Q/log
    CUDA_VISIBLE_DEVICES=$g ARMS=$arm SEEDS=$seed PER_GPU=1 python -u sweep.py --name ${PRE}_${arm}_s$seed \
        --config sweeps/$SWEEP.py --no_wandb --no_mps --overwrite_run > $HOME/queue/$job.log 2>&1
    mv $f.run$g $f.done; echo "$(date -u +%T) gpu$g done $job" >> $Q/log
  done
}
for g in 0 1 2 3; do worker $g & sleep 2; done
wait; date -u +%s > $HOME/pm.done
