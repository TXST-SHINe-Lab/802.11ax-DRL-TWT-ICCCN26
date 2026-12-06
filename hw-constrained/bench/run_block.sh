#!/bin/bash
# run_block.sh - Bench episodes of the agent, ns-3's best fixed schedule and cfg1, taking turns.
#
#   ~/probe/run_block.sh 4        4 rounds, about 2 hours; logs in ~/probe/runs/block_<date>_<time>/
#
# It runs the agent_runner.py next to it, so it works from ~/probe or from a checkout. The
# agent (agent.json) and the logs stay in ~/probe; the hardware repo is ~/HaLow-TWT-hardware-implementation.
#
# Each round runs one episode of each, so all three meet the same bench conditions, and the
# order turns by one every round (agent fixed cfg1, then fixed cfg1 agent, then cfg1 agent fixed):
#   agent   the agent, live (agent_runner.py --live)
#   fixed   ns-3's best fixed schedule, live (agent_runner.py --fixed best): same warmup, timing
#           and restore as the agent's episode; the agent's picks are only logged
#   cfg1    a dry run on cfg1: nothing is sent to the AP
# Every live episode puts cfg1 back when it ends, also when it is stopped.
#
# It changes the AP's schedule: only with Ahmed's OK, and nobody else changing it meanwhile.
# Start it so a closed terminal doesn't stop it:
#   setsid nohup ~/probe/run_block.sh 4 > ~/probe/runs/block.log 2>&1 < /dev/null &
# Stop early (the episode running puts cfg1 back):  kill $(cat ~/probe/runs/block.pid)
# Score:  python3 ~/probe/score_runs.py ~/probe/runs/block_*/*.jsonl

set -u
rounds=${1:-}
case "$rounds" in ''|*[!0-9]*|0) echo "usage: $0 ROUNDS   (each round is three episodes, about 30 minutes)" >&2; exit 2 ;; esac
HERE=$(cd "$(dirname "$0")" && pwd)
PROBE=${PROBE:-$HOME/probe}
REPO=${REPO:-$HOME/HaLow-TWT-hardware-implementation}
RUNS=${RUNS:-$PROBE/runs}
RUNNER=${RUNNER:-$HERE/agent_runner.py}
SCORE=$(dirname "$RUNNER")/score_runs.py
PYTHON=${PYTHON:-python3}
PAUSE=${PAUSE:-60}

for f in "$RUNNER" "$PROBE/agent.json"; do
  [ -f "$f" ] || { echo "STOP: no $f" >&2; exit 1; }
done
mkdir -p "$RUNS"
# One runner at a time: two would fight over the AP's schedule. A PID file can outlive its
# process and the number be reused, so a PID only counts if it is still one of ours.
for f in "$RUNS/lunch.pid" "$RUNS/block.pid" "$RUNS/runner.pid"; do
  [ -f "$f" ] || continue
  pid=$(cat "$f" 2>/dev/null)
  case "$pid" in ''|*[!0-9]*) continue ;; esac
  [ "$pid" = "$$" ] && continue
  if kill -0 "$pid" 2>/dev/null && tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null \
       | grep -qE 'agent_runner|lunch\.sh|run_block'; then
    echo "STOP: $(basename "$f" .pid) is still running (PID $pid). Let it finish, or stop it: kill $pid" >&2
    exit 1
  fi
done
cd "$REPO" || { echo "STOP: no hardware repo at $REPO" >&2; exit 1; }
echo $$ > "$RUNS/block.pid"
out="$RUNS/block_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"

child=""
stop() {
  echo "=== stopping, $(date)"
  if [ -n "$child" ] && kill -0 "$child" 2>/dev/null; then
    kill -TERM "$child"        # the runner ends like Ctrl-C: cfg1 goes back on
    wait "$child"
  fi
  echo "=== stopped. Score: $PYTHON $SCORE $out/*.jsonl"
  exit 130
}
trap stop TERM INT HUP

kinds=(agent fixed cfg1)
fails=0
episode() {  # kind round
  local kind=$1 i=$2 args=()
  case $kind in
    agent) args=(--live --yes) ;;
    fixed) args=(--fixed best --yes) ;;
    cfg1)  args=() ;;
  esac
  echo "=== round $i of $rounds: $kind, $(date)"
  "$PYTHON" "$RUNNER" --agent "$PROBE/agent.json" --roster config/stations.conf --enable \
    ${args[@]+"${args[@]}"} --log "$out/${kind}_$i.jsonl" &
  child=$!
  echo "$child" > "$RUNS/runner.pid"
  if wait "$child"; then
    fails=0
  else
    fails=$((fails + 1))
    echo "=== the $kind episode failed ($fails in a row), $(date)"
    sleep "$PAUSE"
  fi
  child=""
}

echo "=== $rounds round(s) of agent, best fixed and cfg1 episodes; logs in $out"
for i in $(seq 1 "$rounds"); do
  for j in 0 1 2; do
    episode "${kinds[$(( (i - 1 + j) % 3 ))]}" "$i"
    if [ "$fails" -ge 3 ]; then
      echo "=== three episodes in a row failed: stopping. Check the AP and the stations (./scripts/preflight.sh)."
      exit 1
    fi
  done
done
echo "=== done, $(date). Score: $PYTHON $SCORE $out/*.jsonl"
