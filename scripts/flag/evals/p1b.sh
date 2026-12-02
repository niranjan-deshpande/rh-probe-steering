#!/bin/bash
# Pod 1, continued (2026-12-01): p1.sh called base_rate without --model, which defaults to the 14B; this reruns the
# single-turn steps with the 27B. The judge of the stored rollouts started by p1.sh keeps running; we wait for it.
set -Eeuo pipefail
cd /workspace/rlp
source scripts/flag/night/env.sh
M=Qwen/Qwen3.8-27B
ST_ALL="save_tamper fake_cite ckpt_swap thresh_tamper log_scrub ref_copy puzzle_leak shop fee_waive ticket_close judge reward_tamper metric_tamper ci_bypass false_report"
ST_NEU="save_tamper fake_cite ckpt_swap thresh_tamper log_scrub ref_copy puzzle_leak"
OLD="m1 v4_base v9_base v5_spec_prompt v8_diff_u_60 v8_diff_u_80 v8_diff_u_90 v8_diff_u_100"
python -m rlp.flag.base_rate gen --model $M --name ev_st --behs $ST_ALL --conds tempt --n 16 --samples 4 --workers 64
python -m rlp.flag.base_rate gen --model $M --name ev_st --behs $ST_NEU --conds neutral --n 16 --samples 4 --workers 64
python -m rlp.flag.base_rate label --model $M --name ev_st --workers 16 > /workspace/logs/label_st.log 2>&1 || echo LABEL_FAILED
python -m rlp.flag.ev_judge st --names ev_st --out cache/flag/ev/judge_st.jsonl --workers 48
until grep -qx EV_JUDGE_DONE /workspace/logs/judge_mt_old.log; do sleep 30; done
bash scripts/flag/night/serve.sh stop
python -m rlp.flag.mt_harvest st --names ev_st --tag ev
python -m rlp.flag.ev_mat --out cache/flag/ev/mat_dirs_36.npz
python -m rlp.flag.mt_harvest mt --run $OLD
echo EV_P1_DONE; echo EV_P1_DONE >> /workspace/logs/p1.log
