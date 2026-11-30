#!/bin/bash
# Laptop-side second guard for one pod (2026-11-29). Every 5 minutes, until the deadline:
#   - stops the pod (runpodctl pod stop) if the clock passed DEADLINE_EPOCH;
#   - stops it if the pod-side watchdog's heartbeat is older than 15 min AND no stage is running AND GPU util < 5%;
#   - (removed 2026-11-29 3:35 pm ET: the ssh-failure rule, because train wifi would trip it; the pod's own watchdog
#     covers a pod that cannot be reached)
# Usage: laptop_guard_loop.sh POD_ID HOST PORT DEADLINE_EPOCH       Log: /workspace-free, in $LOG on the laptop.
POD="$1"; HOST="$2"; PORT="$3"; DL="$4"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG="${LOG:-$HERE/../../../logs/flag/laptop_guard_$POD.log}"; mkdir -p "$(dirname "$LOG")"
fails=0
say() { echo "$(TZ=America/New_York date '+%F %-I:%M %p ET') $*" >> "$LOG"; }
stop_pod() { say "STOPPING $POD: $1"; runpodctl stop pod "$POD" >> "$LOG" 2>&1; say "stop issued"; exit 0; }
say "guard start pod=$POD deadline=$DL"
while true; do
  now=$(date +%s)
  [ "$now" -ge "$DL" ] && stop_pod "deadline"
  st=$(runpodctl get pod "$POD" 2>/dev/null | awk -v p="$POD" '$1==p {print $NF}')
  if [ -n "$st" ] && [ "$st" != "RUNNING" ]; then say "pod status $st; guard exits"; exit 0; fi
  out=$(bash "$HERE/pod_ssh.sh" "$HOST" "$PORT" '
    hb=/workspace/watchdog/heartbeat.json; age=99999; [ -f $hb ] && age=$(( $(date +%s) - $(stat -c %Y $hb) ))
    stg=0; for f in /workspace/running/*; do [ -s "$f" ] && kill -0 -- "-$(cat $f)" 2>/dev/null && stg=1; done
    util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
    echo "GUARD hb_age=$age stage=$stg util=$util"' 2>/dev/null | grep '^GUARD')
  if [ -z "$out" ]; then
    fails=$((fails + 1)); say "ssh failed ($fails in a row)"
  else
    fails=0
    age=$(echo "$out" | sed -E 's/.*hb_age=([0-9]+).*/\1/'); stg=$(echo "$out" | sed -E 's/.*stage=([0-9]).*/\1/')
    util=$(echo "$out" | sed -E 's/.*util=([0-9]+).*/\1/')
    say "$out"
    if [ "$age" -gt 900 ] && [ "$stg" = 0 ] && [ "${util:-0}" -lt 5 ]; then stop_pod "pod watchdog heartbeat stale (${age}s), no stage, GPU idle"; fi
  fi
  sleep 300
done
