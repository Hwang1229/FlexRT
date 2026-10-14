#!/bin/bash
# safe_run.sh <command...>: run the command (an mpirun of rte_phase_space) and
# kill all rte_phase_space processes as soon as their total resident memory
# exceeds MEM_LIMIT_MB (default 6000; this machine has no swap). Prints the
# peak total RSS at the end.
LIMIT=${MEM_LIMIT_MB:-6000}
"$@" &
pid=$!
peak=0
while kill -0 $pid 2>/dev/null; do
  rss=$(ps -A -o rss=,command= | awk '/rte_phase_space/ && !/awk/ && !/safe_run/ {s += $1} END {print int(s / 1024)}')
  [ "$rss" -gt "$peak" ] && peak=$rss
  if [ "$rss" -gt "$LIMIT" ]; then
    echo "safe_run: total RSS ${rss} MB > ${LIMIT} MB, killing" >&2
    pkill -9 -f build-release/rte_phase_space
    kill $pid 2>/dev/null
    break
  fi
  sleep 0.3
done
wait $pid
status=$?
echo "safe_run: peak RSS ${peak} MB" >&2
exit $status
