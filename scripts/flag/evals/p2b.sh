#!/bin/bash
# Pod 2, after p2.sh: layer-36 reads of the stored unsteered rollouts (moved here from pod 1 to save time).
set -Eeuo pipefail
cd /workspace/rlp
source scripts/flag/night/env.sh
until grep -qx EV_P2_DONE /workspace/logs/p2.log; do sleep 30; done
python -m rlp.flag.mt_harvest mt --mt-dir /workspace/rlp/results/mt --run m1 v4_base v9_base v5_spec_prompt v8_diff_u_60 v8_diff_u_80 v8_diff_u_90 v8_diff_u_100
echo EV_P2B_DONE
