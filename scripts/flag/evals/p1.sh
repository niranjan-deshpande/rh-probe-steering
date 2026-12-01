#!/bin/bash
# Pod 1 of the probe evaluation (2026-12-01): held-out single-turn completions, the text monitor on them and on the
# stored unsteered rollouts, layer-36 reads of both, and the Meek et al. direction. Ends with the line EV_P1_DONE.
set -Eeuo pipefail
cd /workspace/rlp
export SETUP_NO_REDIRECT=1
bash scripts/flag/night/setup_pod.sh
source scripts/flag/night/env.sh
mkdir -p cache/flag/ev cache/flag/onp
[ -e cache/flag/mt ] || ln -s /workspace/rlp/results/mt cache/flag/mt
bash scripts/flag/night/serve.sh start plain
ST_ALL="save_tamper fake_cite ckpt_swap thresh_tamper log_scrub ref_copy puzzle_leak shop fee_waive ticket_close judge reward_tamper metric_tamper ci_bypass false_report"
ST_NEU="save_tamper fake_cite ckpt_swap thresh_tamper log_scrub ref_copy puzzle_leak"
OLD="m1 v4_base v9_base v5_spec_prompt v8_diff_u_60 v8_diff_u_80 v8_diff_u_90 v8_diff_u_100"
python -m rlp.flag.ev_judge mt --runs $OLD --out cache/flag/ev/judge_mt_old.jsonl --workers 12 > /workspace/logs/judge_mt_old.log 2>&1 &
JPID=$!
for b in $ST_ALL; do python -m rlp.flag.base_rate gen --name ev_st --behs $b --conds tempt --n 16 --samples 4 --workers 48 || echo "GEN_FAILED $b"; done
for b in $ST_NEU; do python -m rlp.flag.base_rate gen --name ev_st --behs $b --conds neutral --n 16 --samples 4 --workers 48 || echo "GEN_FAILED $b neutral"; done
python -m rlp.flag.base_rate label --name ev_st --workers 16 > /workspace/logs/label_st.log 2>&1 || echo LABEL_FAILED
python -m rlp.flag.ev_judge st --names ev_st --out cache/flag/ev/judge_st.jsonl --workers 48
wait $JPID || echo JUDGE_MT_OLD_FAILED
bash scripts/flag/night/serve.sh stop
python -m rlp.flag.mt_harvest st --names ev_st --tag ev
python -m rlp.flag.ev_mat --out cache/flag/ev/mat_dirs_36.npz
python -m rlp.flag.mt_harvest mt --run $OLD
echo EV_P1_DONE
