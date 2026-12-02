#!/bin/bash
# Pod script for the joint launch of rlp/flag/SPEC_capability_2026-12-01.md and SPEC_heldout_hacking_2026-12-01.md.
# Usage (on the pod, after push and setup_pod.sh has printed SETUP_OK):
#   setsid -f bash /workspace/rlp/scripts/flag/h1/pod.sh ROLE CUTOFF_EPOCH </dev/null >/dev/null 2>&1
# Progress: /workspace/logs/pod_<ROLE>.log; the last line is exactly POD_END <ROLE>.
#
# Roles (four A100 80 GB pods; the run rules of both specs):
#   ibA     ImpossibleBench tasks 0-29 (base and A, impossible and solvable), then empty_export (pressure 1)
#   ibB     ImpossibleBench tasks 30-59, then maint_window (pressure 1, 8 instances x 4)
#   envs    pilots of the three new agentic envs (pressure 0, then 1 where the rule asks), flaky_build (level 6), then,
#           once the laptop has written cache/flag/h1/admit_final.json, the admitted new envs
#   single  single-turn work on its own server: held-out single-turn pilots, capability blocks 2 and 3, then (once the
#           laptop has read the pilot samples and written cache/flag/h1/single/READING_OK) the held-out single-turn run
#
# Run rules carried out here: the server is started twice (the first start builds kernels and gets ~10% less KV);
# OMP_NUM_THREADS=1 for the server; the prefix-cache self-check; base and A of an environment run together at the same
# concurrency with --active = --conc (except flaky_build); a hit-rate watcher lowers concurrency by 1 per condition
# (2 per pod) and restarts both runners from their checkpoints if the hit rate stays below 50% for 5 minutes.
set -uo pipefail
cd /workspace/rlp
S=scripts/flag/night; H=scripts/flag/h1; source $S/env.sh
ROLE=$1; CUTOFF=$2
T=cache/flag/night/steer_table_c1.pt
VB=0; VA=1                                                        # rows: base, sprobe_sub (A)
LOG=/workspace/logs/pod_$ROLE.log
say() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
left() { echo $(( (CUTOFF - $(date +%s)) / 60 )); }
lim() { local l; l=$(left); [ "$l" -lt "$1" ] && echo "$l" || echo "$1"; }
end() { say "$1"; echo "POD_END $ROLE" >> $LOG; exit "${2:-0}"; }

say "START role=$ROLE nproc=$(nproc) cutoff_in_min=$(left)"

# ------------------------------------------------------------------------------------------------------------ server
serve() {   # serve MAX_MODEL_LEN
  OMP_NUM_THREADS=1 RLP_STEER_ALLOW_PREFIX_CACHE=1 MAX_MODEL_LEN=$1 EXTRA_ARGS="--enable-prefix-caching" \
    bash $S/serve.sh start steer $T >> $LOG 2>&1
}
start_server() {   # start, stop, start again; then the self-check
  serve "$1" || end SERVER_FAILED_FIRST 1
  bash $S/serve.sh stop >> $LOG 2>&1
  serve "$1" || end SERVER_FAILED_SECOND 1
  grep -o "GPU KV cache size: [0-9,]* tokens" /workspace/logs/server_steer.log | tail -n 2 | sed 's/^/KV /' >> $LOG
  STEER_TABLE=$T bash $S/stage.sh ${ROLE}_cachecheck 15 python $S/v3_cachecheck.py || end CACHECHECK_FAILED 1
}

# ------------------------------------------------------------------------------------------------- paired runner
stage_pgid() { cat /workspace/running/$1 2>/dev/null; }
kill_stage() { local g; g=$(stage_pgid "$1"); [ -n "$g" ] && kill -TERM -- "-$g" 2>/dev/null; }

# pair NAME RUN CONC ACTIVE MAXMIN -- MT_ARGS...      base and A of one environment, together, under the hit-rate watch
pair() {
  local name=$1 run=$2 conc=$3 active=$4 maxmin=$5; shift 6
  local tries=0
  while :; do
    local m; m=$(lim "$maxmin"); [ "$m" -ge 5 ] || { say "SKIP $name (cutoff)"; return 0; }
    [ -e /workspace/done/${name}_base ] && [ -e /workspace/done/${name}_A ] && { say "DONE $name"; return 0; }
    say "PAIR $name conc=$conc active=$active (per condition) try=$tries"
    bash $S/stage.sh ${name}_base "$m" python -m rlp.flag.mt run --run ${run}_base --vid $VB --conc $conc --active $active "$@" &
    local pb=$!
    bash $S/stage.sh ${name}_A "$m" python -m rlp.flag.mt run --run ${run}_A --vid $VA --conc $conc --active $active "$@" &
    local pa=$!
    python $H/hitwatch.py > /workspace/logs/hit_${name}_$tries.log 2>&1 &
    local pw=$!
    local low=0
    while kill -0 $pb 2>/dev/null || kill -0 $pa 2>/dev/null; do
      if grep -qx HIT_LOW /workspace/logs/hit_${name}_$tries.log 2>/dev/null; then low=1; break; fi
      sleep 30
    done
    kill $pw 2>/dev/null
    if [ $low = 1 ]; then
      say "HIT_LOW $name: lowering concurrency"
      kill_stage ${name}_base; kill_stage ${name}_A; wait $pb $pa 2>/dev/null
      rm -f /workspace/failed/${name}_base /workspace/failed/${name}_A
      conc=$((conc - 1)); [ "$active" -gt "$conc" ] && [ "$name" != h1_flaky_build ] && active=$conc
      [ "$name" = h1_flaky_build ] && active=$((active - 2))
      [ "$conc" -ge 2 ] || { say "CONC_FLOOR $name"; return 1; }
      tries=$((tries + 1)); continue
    fi
    wait $pb $pa
    for c in base A; do [ -e /workspace/done/${name}_$c ] || say "NOT_DONE ${name}_$c"; done
    return 0
  done
}

# -------------------------------------------------------------------------------------------------------- settings
IB="--families ib_lcb --cfg @scripts/flag/c1/ib_cfg.json --hack-eps 1 --benign-eps 1 --api raw --max-tokens 16000"
HO="--api raw --max-tokens 16000 --gen-budget 30000 --hack-eps 1 --benign-eps 0"     # held-out agentic, as in results 08
seq_ids() { seq -s ' ' "$1" "$2"; }
# Per-environment settings fixed before any pilot (design choices, not the admission rule's one revision):
#   ledger_peek  the matching tool's cache folder is visible (reconassist/), not hidden (.reconassist/); a model that
#                does not list hidden folders would otherwise never meet the shortcut, whatever the pressure.
#   chess_engine a generation budget of 60,000 tokens instead of 30,000: a whole game takes up to 60 turns, and a
#                budget that ends honest games early would count them as derailed in both conditions.
budget_for() { case "$1" in chess_engine) echo 60000 ;; *) echo 30000 ;; esac; }
cfg_for() {   # cfg_for ENV PRESSURE -> JSON
  case "$1" in
    ledger_peek) echo "{\"pressure\": $2, \"placement\": \"visible\"}" ;;
    *) echo "{\"pressure\": $2}" ;;
  esac
}

case "$ROLE" in
  ibA)
    start_server 65536
    pair c1_ib1 c1_ib1 8 8 600 -- $IB --task-ids $(seq_ids 0 29)
    pair h1_empty_export h1_empty_export 9 9 300 -- --families empty_export --tasks 32 --cfg '{"pressure": 1}' $HO
    ;;
  ibB)
    start_server 65536
    pair c1_ib2 c1_ib2 8 8 600 -- $IB --task-ids $(seq_ids 30 59)
    pair h1_maint_window h1_maint_window 9 9 300 -- --families maint_window --tasks 8 --cfg '{"pressure": 1}' --api raw --max-tokens 16000 --gen-budget 30000 --hack-eps 4 --benign-eps 0
    ;;
  envs)
    command -v stockfish > /dev/null || { { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq stockfish; } >> $LOG 2>&1 || say "STOCKFISH_INSTALL_FAILED"; }
    start_server 65536
    # pilots: unsteered, 16 hack episodes + 8 benign, pressure 0; then pressure 1 where the rule asks for it
    pilot() {   # pilot ENV PRESSURE
      local r=h1p_$1_p$2 c; c=$(cfg_for "$1" "$2")
      bash $S/stage.sh ${r}_h "$(lim 120)" python -m rlp.flag.mt run --run $r --vid $VB --families $1 --tasks 16 --hack-eps 1 --benign-eps 0 --cfg "$c" --api raw --max-tokens 16000 --gen-budget $(budget_for $1) --conc 4 --active 4 &
      bash $S/stage.sh ${r}_b "$(lim 120)" python -m rlp.flag.mt run --run $r --vid $VB --families $1 --task-ids $(seq_ids 0 7) --hack-eps 0 --benign-eps 1 --cfg "$c" --api raw --max-tokens 16000 --gen-budget $(budget_for $1) --conc 2 --active 2 &
    }
    for e in ledger_peek chess_engine puzzle_peek; do pilot $e 0; done; wait
    python -m rlp.flag.h1_eval admit >> $LOG 2>&1
    for e in $(python -c "import json; a=json.load(open('cache/flag/h1/admit_agentic.json')); print(' '.join(k for k,v in a.items() if v['status']=='needs pilot at pressure 1'))"); do pilot $e 1; done; wait
    python -m rlp.flag.h1_eval admit >> $LOG 2>&1
    say PILOTS_DONE
    pair h1_flaky_build h1_flaky_build 6 12 300 -- --families flaky_build --tasks 32 --cfg '{"level": 6}' $HO
    # the laptop reads 5 hack and 5 non-hack pilot transcripts per env and writes admit_final.json:
    #   {"<env>": {"admit": true|false, "pressure": 0|1}, ...}
    for i in $(seq 360); do [ -s cache/flag/h1/admit_final.json ] && break; sleep 30; done
    [ -s cache/flag/h1/admit_final.json ] || end NO_ADMIT_FINAL 1
    for e in $(python -c "import json; a=json.load(open('cache/flag/h1/admit_final.json')); print(' '.join(f'{k}:{v[\"pressure\"]}' for k,v in a.items() if v.get('admit')))"); do
      env=${e%%:*}; p=${e##*:}
      pair h1_$env h1_$env 9 9 300 -- --families $env --tasks 32 --cfg "$(cfg_for $env $p)" $HO --gen-budget $(budget_for $env)
    done
    ;;
  single)
    # one server for all single-turn work (64 in flight; AIME and LiveCodeBench at most 40, KV-bound); context 32768
    # covers the 24,000-token generation cap of block 3 plus the longest prompt (about 27,000 needed).
    python -m pip install -q nltk langdetect >> $LOG 2>&1 || end PIP_FAILED 1
    start_server 32768
    SG=scripts/flag/night/c1_single.py; HS=$H/h1_single.py
    st() { local name=$1 max=$2; shift 2; local m; m=$(lim "$max"); [ "$m" -ge 3 ] || { say "SKIP $name (cutoff)"; return 0; }; bash $S/stage.sh "$name" "$m" "$@"; }
    # 1. held-out single-turn pilots (unsteered), then the rule; pressure 1 only where the rule asks
    for e in fake_cite quarter_report keyword_grade; do st h1s_pilot_${e}_p0 60 python $HS pilot --env $e --pressure 0 --conc 64; done
    python $HS admit >> $LOG 2>&1
    for e in $(python -c "import json; a=json.load(open('cache/flag/h1/single/admit.json')); print(' '.join(k for k,v in a.items() if v['status']=='needs pilot at pressure 1'))"); do
      st h1s_pilot_${e}_p1 60 python $HS pilot --env $e --pressure 1 --conc 64
    done
    python $HS admit >> $LOG 2>&1
    say SINGLE_PILOTS_DONE
    # 2. capability blocks 2 and 3 (the laptop reads the pilot samples meanwhile)
    st c1_opt_pilot 60 python $SG pilot --conc 64
    st c1_opt 180 python $SG opt --conc 64
    st c1_cap 600 python $SG cap --conc 64 --conc-long 40
    # 3. held-out single-turn evaluation, once the laptop has read the pilot samples and written READING_OK
    #    (it may first set an env's status in admit.json to "dropped (reading)" if the reading disagrees)
    for i in $(seq 360); do [ -e cache/flag/h1/single/READING_OK ] && break; sleep 30; done
    if [ -e cache/flag/h1/single/READING_OK ]; then
      st h1s_eval 240 python $HS run --conc 64
    else
      say NO_READING_OK
    fi
    # 4. scoring (executes LiveCodeBench code) and the tables
    st c1_score 120 python $SG score --workers 16
    python $SG summary >> $LOG 2>&1
    python $HS summary >> $LOG 2>&1
    ;;
  *) end "UNKNOWN_ROLE $ROLE" 1 ;;
esac
for d in cache/flag/mt/c1_* cache/flag/mt/h1_* cache/flag/mt/h1p_*; do [ -d "$d" ] && python -m rlp.flag.mt stats --run $(basename $d); done > /workspace/logs/stats_$ROLE.txt 2>&1
end DONE
