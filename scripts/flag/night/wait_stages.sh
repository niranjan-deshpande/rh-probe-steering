#!/bin/bash
# Laptop: wait until every named stage on the pod has a done or failed marker, or MAX_MIN passes; any failure ends the
# wait early. Usage: wait_stages.sh HOST PORT MAX_MIN STAGE...
H=$1; P=$2; MAX=$3; shift 3; S="$(cd "$(dirname "$0")" && pwd)"
end=$(( $(date +%s) + MAX * 60 )); miss=0
while [ $(date +%s) -lt $end ]; do
  o=$(bash "$S/pod_ssh.sh" $H $P "for s in $*; do if [ -e /workspace/failed/\$s ]; then echo F:\$s; elif [ -e /workspace/done/\$s ]; then echo D:\$s; else echo R:\$s; fi; done" 2>/dev/null)
  if [ -z "$o" ]; then miss=$((miss+1)); [ $miss -ge 8 ] && { echo "SSH_LOST"; break; }; sleep 60; continue; fi
  miss=0
  echo "$o" | grep -q '^F:' && { echo "FAILED: $(echo $o)"; break; }
  echo "$o" | grep -q '^R:' || { echo "ALL_DONE: $(echo $o)"; break; }
  sleep 90
done
TZ=America/New_York date '+waited until %-I:%M %p ET'
