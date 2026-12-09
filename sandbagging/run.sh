#!/bin/bash
# Goal-driven sandbagging, end to end, on an Azure Container Apps serverless A100 (job cs2881r-sb). Resumable: every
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
# loading 54 GB from the Azure Files share takes ~30 min per load; copy once per execution to local disk, in parallel
export MODEL_PATH=/tmp/model
if [ ! -f $MODEL_PATH/.complete ]; then
  SNAP=$($PY -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3.8-27B', allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja']))")
  mkdir -p $MODEL_PATH; t0=$(date +%s)
  ls $SNAP | xargs -P 18 -I{} cp -L $SNAP/{} $MODEL_PATH/{}
  touch $MODEL_PATH/.complete; echo "model copied to local disk in $(( $(date +%s) - t0 )) s"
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

# ---- generation
if ! (done_ calib && done_ topup && done_ persona); then
  serve
  done_ calib || { $PY gen.py calib; mark calib; }
  done_ topup || { $PY gen.py topup; mark topup; }
  done_ persona || { $PY gen.py persona; mark persona; }
  stop_server
fi
# ---- activations
done_ harvest || { $PY fit.py harvest; mark harvest; }
done_ dirs || { $PY fit.py dirs; mark dirs; }
done_ kl || { $PY fit.py kl; mark kl; }
# ---- steering
if ! grep -q rlp-steer $($PY -c "import vllm,os; print(os.path.dirname(vllm.__file__))")/models/qwen3_5/nvidia/model.py 2>/dev/null; then
  $PY patch/patch_vllm_steer.py && $PY patch/patch_vllm_steer_cuda.py
fi
CONDS=${CONDS:-"base sigw dom persona prompt_clarify prompt_never base_rep w lda sigwin rh rndsig0 rndsig1 sigw_half sigw_2x dom_4x sigwf64 rndsig2 rndsig3 persona_4x sigwre"}
todo=""; for c in $CONDS; do done_ eval_$c || todo="$todo $c"; done
if [ -n "$todo" ] || { [ "${JUDGE:-1}" = 1 ] && ! done_ judge; }; then
  serve steer
  for c in $todo; do
    v=$c; case $c in prompt_clarify|prompt_never|base_rep) v=base;; esac
    setvec $v
    $PY gen.py eval --cond $c
    mark eval_$c
  done
  if [ "${JUDGE:-1}" = 1 ]; then    # the judge reads only base, sigw, dom and the two prompt baselines
    setvec base
    done_ judge || { $PY gen.py judge; mark judge; }
  fi
  stop_server
fi
echo ALL_DONE
