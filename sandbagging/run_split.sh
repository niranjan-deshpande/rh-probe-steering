#!/bin/bash
# Split second round (9 Dec 2026): one job per TASKS list, many jobs in parallel across environments. Resumable: every
# stage writes out/marks/<stage> when done, and a new execution skips finished stages. Work dir and model cache are
# on the env's file share (/work/cs2881r); the Python env is rebuilt on local disk each execution.
# Log markers: SETUP_DONE, SERVER_UP, <stage> DONE, ALL_DONE.
set -euo pipefail
W=/work/cs2881r/sb
mkdir -p $W/logs $W/out/marks
T=${LOGTAG:-run}   # per-job log name, so two parallel jobs don't interleave
exec >> $W/logs/$T.log 2>&1
echo "=== execution start $(date -u +%F_%T) host $(hostname)"
export VLLM_USE_FLASHINFER_SAMPLER=0 HF_HOME=/work/cs2881r/hf PIP_CACHE_DIR=/tmp/pipcache OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
cd $W
PY=/tmp/vllm/bin/python
done_() { [ -f out/marks/$1 ]; }
mark() { date -u +%F_%T > out/marks/$1; echo "$1 DONE"; }

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; { /usr/local/cuda/bin/nvcc --version || true; } | tail -1; id; df -h /tmp /work | tail -2
if [ ! -x $PY ]; then
  python3 -m venv /tmp/vllm
  /tmp/vllm/bin/pip install -q --upgrade pip uv
  /tmp/vllm/bin/uv pip install -q --python $PY "vllm==0.34.0" "transformers==5.22.2" openai accelerate scikit-learn
fi
$PY -c "import vllm, transformers, torch; print('vllm', vllm.__version__, 'tf', transformers.__version__, 'cuda ok', torch.cuda.is_available())"
if ! done_ weights; then
  $PY -c "
from huggingface_hub import snapshot_download
print(snapshot_download('Qwen/Qwen3.8-27B', allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja'], max_workers=8))"
  mark weights
fi
export HF_HUB_OFFLINE=1
# Many jobs at once would all read 54 GB from the file share; download straight from the Hub to local disk instead
# (falls back to copying from the share).
export MODEL_PATH=/tmp/model
if [ ! -f $MODEL_PATH/.complete ]; then
  t0=$(date +%s)
  if [ "${MODEL_SRC:-hub}" = share ] || ! HF_HUB_OFFLINE=0 $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3.8-27B', allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja'], local_dir='/tmp/model', max_workers=16)"; then
    SNAP=$($PY -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3.8-27B', allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja']))")
    mkdir -p $MODEL_PATH; ls $SNAP | xargs -P 18 -I{} cp -L $SNAP/{} $MODEL_PATH/{}
  fi
  touch $MODEL_PATH/.complete; echo "model on local disk in $(( $(date +%s) - t0 )) s"
fi
up() { $PY -c "import urllib.request,sys; urllib.request.urlopen('http://localhost:8000/v1/models', timeout=5)" 2>/dev/null; }
vpids() { $PY -c "
import os
me = str(os.getpid()); out = []
for p in os.listdir('/proc'):
    if p.isdigit() and p != me:
        try:
            c = open(f'/proc/{p}/cmdline', 'rb').read()
        except OSError:
            continue
        if b'vllm\\x00serve' in c or b'EngineCore' in c:
            out.append(p)
print(' '.join(out))"; }
echo SETUP_DONE

serve() {   # serve [steer]
  if [ "${1:-}" = steer ]; then
    export RLP_STEER_LAYER=36 RLP_STEER_FILE=/tmp/steer_current.pt
    $PY -c "import torch; torch.save(dict(v=torch.zeros(5120), layer=36), '/tmp/steer_current.pt')"
    EXTRA="--no-enable-prefix-caching"
  else
    EXTRA=""
  fi
  setsid -f /tmp/vllm/bin/vllm serve $MODEL_PATH --served-model-name Qwen/Qwen3.8-27B --dtype bfloat16 --language-model-only --max-model-len 32000 \
    --gpu-memory-utilization 0.94 --port 8000 --max-num-seqs 96 $EXTRA > $W/logs/server_$T.log 2>&1 < /dev/null
  for i in $(seq 1 180); do up && break; sleep 10; done
  up
  echo "SERVER_UP ${1:-plain}"
}
stop_server() {
  for p in $(vpids); do kill $p 2>/dev/null || true; done
  for i in $(seq 1 60); do [ -z "$(vpids)" ] && break; sleep 2; done
  sleep 10; nvidia-smi --query-gpu=memory.used --format=csv,noheader
}
setvec() {   # setvec <steer file name> : load a vector into the running steered server and wait for the ack
  $PY - "$1" <<'EOF'
import os, sys, time, torch
z = torch.load(f"out/fit/steer/{sys.argv[1]}.pt")
f = "/tmp/steer_current.pt"; ack = f + ".loaded"
before = os.stat(ack).st_mtime_ns if os.path.exists(ack) else None
torch.save(z, f + ".tmp"); os.replace(f + ".tmp", f)
for _ in range(240):
    time.sleep(0.5)
    if os.path.exists(ack) and os.stat(ack).st_mtime_ns != before:
        print("vector live:", sys.argv[1], open(ack).read().strip(), flush=True); break
else:
    sys.exit("no acknowledgement: " + (open(f + ".err").read() if os.path.exists(f + ".err") else ""))
EOF
}

if ! grep -q rlp-steer $($PY -c "import vllm,os; print(os.path.dirname(vllm.__file__))")/models/qwen3_5/nvidia/model.py 2>/dev/null; then
  $PY patch/patch_vllm_steer.py && $PY patch/patch_vllm_steer_cuda.py
fi
# steering files for the sweep: multiples of the KL-matched 1x vectors (atomic writes; several jobs may race)
$PY - <<'PYEOF'
import torch, os
d = "out/fit/steer"
for name, src, m in (("rh_2x", "rh", 2), ("sigw_3x", "sigw", 3), ("sigw_4x", "sigw", 4), ("dom_a3", "dom", 3),
                     ("sigw_add", "sigw", -1)):
    if not os.path.exists(f"{d}/{name}.pt"):
        s = torch.load(f"{d}/{src}.pt"); tmp = f"{d}/{name}.pt.{os.getpid()}"
        torch.save(dict(v=m * s["v"], layer=s["layer"]), tmp); os.replace(tmp, f"{d}/{name}.pt")
        print("steer file", name, "=", m, "x", src, flush=True)
PYEOF
wait_mark() { for i in $(seq 1 720); do done_ $1 && return 0; sleep 30; done; echo "gave up waiting for $1"; return 1; }
SERVING=0
need_server() { [ $SERVING = 1 ] || { serve steer; SERVING=1; }; }
no_server() { [ $SERVING = 0 ] || { stop_server; SERVING=0; }; }
for t in $TASKS; do
  kind=${t%%:*}; c=${t#*:}
  case $kind in
    scen_calib) done_ scen_calib && continue; need_server; setvec base; $PY scen.py calib; mark scen_calib ;;
    scen_eval)  done_ scen_eval_$c && continue; wait_mark scen_calib; need_server; v=$c; [ $c = prompt_never ] && v=base
                setvec $v; $PY scen.py eval --cond $c; mark scen_eval_$c ;;
    eval)       done_ eval_$c && continue; need_server; setvec $c; $PY gen.py eval --cond $c; mark eval_$c ;;
    bench)      done_ bench_$c && continue
                $PY -c "import datasets" 2>/dev/null || /tmp/vllm/bin/uv pip install -q --python $PY datasets
                [ -f items/bench.json ] || HF_HUB_OFFLINE=0 $PY bench.py build
                need_server; setvec $c; $PY bench.py run --cond $c; mark bench_$c ;;
    jlens)      done_ jlens && continue; no_server; HF_HUB_OFFLINE=0 $PY jlens_sb.py; mark jlens ;;
    score)      done_ score && continue; wait_mark scen_calib; wait_mark scen_eval_base; no_server; $PY fit.py score; mark score ;;
  esac
done
no_server
echo ALL_DONE
