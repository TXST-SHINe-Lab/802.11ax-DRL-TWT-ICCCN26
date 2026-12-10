#!/bin/bash
# run_block.sh - Bench episodes of the agent, ns-3's best fixed schedule and cfg1, taking turns.
#
#   ~/probe/run_block.sh 4        4 rounds of 3 episodes, about 2 hours; logs in ~/probe/runs/block_<date>_<time>/
#
# It runs the agent_runner.py next to it, so it works from ~/probe or from a checkout. The
# agent (agent.json) and the logs stay in ~/probe; the hardware repo is ~/HaLow-TWT-hardware-implementation.
#
# Each round runs one episode of each, so all meet the same bench conditions, and the order
# turns by one every round (agent fixed cfg1, then fixed cfg1 agent, then cfg1 agent fixed):
#   agent      the agent, live (agent_runner.py --live), on every input the stations give it
#   fixed      ns-3's best fixed schedule, live (agent_runner.py --fixed best): same warmup, timing
#              and restore as the agent's episode; the agent's picks are only logged
#   cfg1       a dry run on cfg1: nothing is sent to the AP
#   agent-avg  only when asked for: the agent, live, with the training average for its queue-size
#              input even where stations report one (--standin-bsr): the A/B for that input
#   fixed-S-A  only when asked for: the fixed schedule (S,A), live (agent_runner.py --fixed S,A),
#              e.g. fixed-9-14 for (9,14); for traffic other than the training mix, where ns-3's
#              best fixed schedule need not be the best
# Every live episode puts cfg1 back when it ends, also when it is stopped.
#
# Before and after every episode it checks that the AP runs one iperf server, and if not,
# restarts it through its service (/etc/init.d/twt-iperf, the only way: it ignores SIGTERM). The
# server answers the last packet of each station's 30 s transfer; without it each station waits
# 4 s for that answer every time, and every arm runs on about 84% of its traffic. On 2026-12-09
# it died, unprompted, as a block started, and the whole block ran that way (README, "If every
# class falls short"). An episode that ends without the server is named in the log: its stations
# sent less, so score it apart or run it again.
#
# KINDS picks the episodes and their order, e.g. with stations that report their queue size:
#   KINDS="agent agent-avg fixed cfg1" ~/probe/run_block.sh 4      (four per round)
#
# It changes the AP's schedule: only with Ahmed's OK, and nobody else changing it meanwhile.
# Start it so a closed terminal doesn't stop it:
#   setsid nohup ~/probe/run_block.sh 4 > ~/probe/runs/block.log 2>&1 < /dev/null &
# Stop early (the episode running puts cfg1 back):  kill $(cat ~/probe/runs/block.pid)
# Score:  python3 ~/probe/score_runs.py ~/probe/runs/block_*/*.jsonl

set -u
rounds=${1:-}
case "$rounds" in ''|*[!0-9]*|0) echo "usage: $0 ROUNDS   (each round is one episode of each kind, about 10 minutes each)" >&2; exit 2 ;; esac
read -r -a kinds <<< "${KINDS:-agent fixed cfg1}"
[ "${#kinds[@]}" -ge 1 ] || { echo "KINDS is empty" >&2; exit 2; }
for k in "${kinds[@]}"; do
  case "$k" in agent|agent-avg|fixed|cfg1) ;;
    *) [[ $k =~ ^fixed-[0-9]+-[0-9]+$ ]] || { echo "unknown kind in KINDS: $k (agent, agent-avg, fixed, fixed-S-A, cfg1)" >&2; exit 2; } ;;
  esac
done
HERE=$(cd "$(dirname "$0")" && pwd)
PROBE=${PROBE:-$HOME/probe}
REPO=${REPO:-$HOME/HaLow-TWT-hardware-implementation}
RUNS=${RUNS:-$PROBE/runs}
RUNNER=${RUNNER:-$HERE/agent_runner.py}
SCORE=$(dirname "$RUNNER")/score_runs.py
PYTHON=${PYTHON:-python3}
PAUSE=${PAUSE:-60}
AP=${AP:-mmap}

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

# One iperf server on the AP, counted by /proc/<pid>/comm as its service script does (README).
iperf_server() {  # [the episode's log, when checking after it]
  local n
  n=$(ssh -n -o BatchMode=yes -o ConnectTimeout=10 "$AP" \
        'n=0; for d in /proc/[0-9]*; do [ "$(cat $d/comm 2>/dev/null)" = iperf ] && n=$((n + 1)); done; echo $n' 2>/dev/null)
  case "$n" in
    1) ;;
    ''|*[!0-9]*) echo "=== could not reach $AP to check its iperf server, $(date)" ;;
    *) [ -n "${1:-}" ] && echo "=== $(basename "$1") ended with $n iperf servers on $AP, not 1: its stations may have sent less. Score it apart, or run it again."
       echo "=== $n iperf servers on $AP, not 1: restarting it (/etc/init.d/twt-iperf restart), $(date)"
       ssh -n -o BatchMode=yes -o ConnectTimeout=10 "$AP" /etc/init.d/twt-iperf restart ;;
  esac
}

fails=0
episode() {  # kind round
  local kind=$1 i=$2 args=()
  case $kind in
    agent)     args=(--live --yes) ;;
    agent-avg) args=(--live --yes --standin-bsr) ;;
    fixed)     args=(--fixed best --yes) ;;
    fixed-*)   local sa=${kind#fixed-}; args=(--fixed "${sa/-/,}" --yes) ;;
    cfg1)      args=() ;;
  esac
  iperf_server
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
  iperf_server "$out/${kind}_$i.jsonl"
}

n=${#kinds[@]}
echo "=== $rounds round(s) of ${kinds[*]} episodes; logs in $out"
for i in $(seq 1 "$rounds"); do
  for j in $(seq 0 $((n - 1))); do
    episode "${kinds[$(( (i - 1 + j) % n ))]}" "$i"
    if [ "$fails" -ge 3 ]; then
      echo "=== three episodes in a row failed: stopping. Check the AP and the stations (./scripts/preflight.sh)."
      exit 1
    fi
  done
done
echo "=== done, $(date). Score: $PYTHON $SCORE $out/*.jsonl"
