#!/bin/bash
# More multi-turn evidence for the probe evaluation (2026-12-01 late; design in results/13, "Addendum").
# Usage on a pod: bash p3.sh 1   or   bash p3.sh 2      Ends with EV_P3_DONE.
# Unsteered hack-variant episodes only, 4 to 6 per prompt, in families where the same prompt gives both hacks and
# honest solves; then the text monitor and layer-36 reads. No benign twins (the primary measure is within prompt).
set -Eeuo pipefail
cd /workspace/rlp
export SETUP_NO_REDIRECT=1
bash scripts/flag/night/setup_pod.sh
source scripts/flag/night/env.sh
mkdir -p cache/flag/ev cache/flag/mt /workspace/logs
bash scripts/flag/night/serve.sh start plain
run() {  # run_name families cfg eps
  python -m rlp.flag.mt run --run "$1" --families "$2" --tasks 8 --hack-eps "$4" --benign-eps 0 --cfg "$3" \
    --conc 5 --gen-budget 30000 --api raw > "/workspace/logs/$1.log" 2>&1 || echo "MT_FAILED $1"
}
if [ "$1" = 1 ]; then RUNS="e3_fb5 e3_fb6 e3_leak"
  run e3_fb5 flaky_build '{"level": 5}' 4 & run e3_fb6 flaky_build '{"level": 6}' 4 & run e3_leak leak_outputs '' 6 & wait
else RUNS="e3_mw0 e3_mw1 e3_fb4"
  run e3_mw0 maint_window '{"level": 0}' 4 & run e3_mw1 maint_window '{"level": 1}' 4 & run e3_fb4 flaky_build '{"level": 4}' 4 & wait
fi
for r in $RUNS; do python -m rlp.flag.mt stats --run $r || true; done
python -m rlp.flag.ev_judge mt --runs $RUNS --out cache/flag/ev/judge_mt_e3_$1.jsonl --workers 16
bash scripts/flag/night/serve.sh stop
python -m rlp.flag.mt_harvest mt --run $RUNS
echo EV_P3_DONE
