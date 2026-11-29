#!/bin/bash
# Copy the rlp/flag work (code, results docs, small result files, the directions) into the checkout of the GitHub
# repository rh-probe-steering. Never copies .env, .venv, caches of activations or transcripts of unfinished runs.
# Usage: bash scripts/flag/export_repo.sh /path/to/rh-probe-steering     (then commit and push there)
set -euo pipefail
D="${1:?target checkout}"; cd "$(dirname "$0")/../.."
R="rsync -rt --prune-empty-dirs --exclude __pycache__ --exclude .DS_Store --exclude .env*"
mkdir -p "$D/rlp" "$D/scripts" "$D/docs" "$D/site" "$D/results/night" "$D/results/onp" "$D/results/mt" "$D/directions"
cp rlp/__init__.py rlp/config.py "$D/rlp/"
mkdir -p "$D/rlp/manif" "$D/data/flag" "$D/results/night/v5" "$D/results/transcripts"
# The single-turn base environments live in rlp/manif/envs.py; nine flag modules import them. The rest of rlp/manif is not exported.
cp rlp/manif/__init__.py rlp/manif/envs.py "$D/rlp/manif/"
cp data/flag/*.json data/flag/*.jsonl "$D/data/flag/"
$R rlp/flag "$D/rlp/"
$R scripts/flag "$D/scripts/"
cp docs/INFRA.md "$D/docs/"; cp site/flag-direction.html site/rh-probe-steering.html "$D/site/"
# The results page is served by GitHub Pages from docs/index.html.
cp site/rh-probe-steering.html "$D/docs/index.html"
$R --include '*.json' --exclude '*' cache/flag/ "$D/results/"
$R --include '*.json' --exclude '*' cache/flag/onp/ "$D/results/onp/"
$R --include '*.json' --include 'steer_table.pt*' --exclude '*' cache/flag/night/ "$D/results/night/"
# Finished rollout runs only, added by name when they end. Not exported: ib_* (ImpossibleBench task text is third
# party), h9_* (replays of other runs for activations), smoke, and the checkpoints under ck/.
RUNS="m1 v3_sprobe_sub v3_gf_sub v4_base v4_sig5_sub v4_sig7_sub v4_iso0_sub v4_sprobe_benign v4_sprobe_other v5_spec_prompt"
RUNS="$RUNS v8_A_n5 v8_A_n10 v8_A_n15 v8_sel_B v8_sel_C v8_sel_D v8_sel_E v8_gf_n5 v8_gf_n10"
RUNS="$RUNS v8_diff_u_60 v8_diff_u_80 v8_diff_u_90 v8_diff_u_100 v8_diff_s_60 v8_diff_s_80 v8_diff_s_90 v8_diff_s_100"
RUNS="$RUNS v9_base v9_R1 v9_R2 v9_R3 v9_R1_100 v9_R2_100 v9_R3_100 v9_R2_60 v9_R2_80 v9_R2_90 v11_R2_other"
for r in $RUNS; do mkdir -p "$D/results/mt/$r"; $R --include '*.jsonl' --exclude '*' cache/flag/mt/$r/ "$D/results/mt/$r/"; done
cp logs/flag/night/steer_samples.md "$D/results/night/" 2>/dev/null || true
cp logs/flag/night/rollsteer_transcripts.md "$D/results/transcripts/" 2>/dev/null || true
# Single-turn checks of 25 November: summaries and the stories. The benchmark questions and completions (items.jsonl,
# cap_*.jsonl) hold third-party test items and are not exported.
cp cache/flag/night/v5/cap_summary.json cache/flag/night/v5/story_*.json* "$D/results/night/v5/"
cp cache/flag/night/steer_table_v8.pt cache/flag/night/steer_table_v8.pt.json cache/flag/night/v8_cands.npz cache/flag/night/v8_cands.json "$D/results/night/" 2>/dev/null || true
# The refit of 27 November: steering table (rows sprobe_sub = original vector, R1..R3 = refits) and the candidates.
cp cache/flag/night/steer_table_v9.pt cache/flag/night/steer_table_v9.pt.json cache/flag/night/v9_cands.npz "$D/results/night/"
cp cache/flag/onp/dirs_cf_36.npz cache/flag/onp/write_cands_36.npz "$D/directions/"
# The two steering vectors as plain unit vectors (original = Stok_probe, refit = R2 of v9_cands.npz).
.venv/bin/python -c "
import numpy as np, sys
u = lambda v: (v / np.linalg.norm(v)).astype(np.float32)
np.save(sys.argv[1] + '/steering_vector_36.npy', u(np.load('cache/flag/onp/write_cands_36.npz')['Stok_probe']))
np.save(sys.argv[1] + '/refit_vector_R2_36.npy', u(np.load('cache/flag/night/v9_cands.npz')['R2']))
" "$D/directions"
cp cache/flag/gf27/dirs_36.npz "$D/directions/goodfire_dirs_36.npz"
echo EXPORT_OK
