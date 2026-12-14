#!/usr/bin/env bash
# Debug sampler for the postprocessing hang: every MONITOR_INTERVAL s log container memory, OOM kills,
# pressure and every Python process (state, RSS, CPU time); every STACK_INTERVAL s dump their stacks.
INTERVAL=${MONITOR_INTERVAL:-60}
STACK_INTERVAL=${STACK_INTERVAL:-600}
CG=/sys/fs/cgroup
V2_STAT="anon|file|file_mapped|shmem|active_file|inactive_file"

log() { echo "[monitor] $(date -u +%FT%TZ) $*"; }

log "memory.max=$(cat $CG/memory.max 2>/dev/null) nproc=$(nproc) host_mem_kb=$(awk '/MemTotal/{print $2}' /proc/meminfo)"
last_stack=$(date +%s)
while true; do
  stat=$(grep -wE "$V2_STAT" $CG/memory.stat 2>/dev/null | awk '{printf "%s=%s ", $1, $2}')
  events=$(awk '{printf "%s=%s ", $1, $2}' $CG/memory.events 2>/dev/null)
  log "mem current=$(cat $CG/memory.current 2>/dev/null) $stat events[$events]"
  log "psi mem[$(head -1 $CG/memory.pressure 2>/dev/null)] io[$(head -1 $CG/io.pressure 2>/dev/null)] load[$(cut -d' ' -f1-3 /proc/loadavg)]"
  # one line per Python process: main, forkserver and workers (STAT R/S/D/Z, Z = dead worker not reaped)
  pids=$(pgrep -d, python)
  [ -n "$pids" ] && ps -p "$pids" -o pid=,ppid=,stat=,etimes=,time=,rss=,nlwp=,args= 2>/dev/null | cut -c1-160 | while read -r l; do log "py $l"; done
  dmesg 2>/dev/null | grep -iE "killed process|oom" | tail -3 | while read -r l; do log "dmesg $l"; done
  now=$(date +%s)
  if [ $((now - last_stack)) -ge "$STACK_INTERVAL" ]; then
    last_stack=$now
    # only processes older than 30 s, so sitecustomize has installed the SIGUSR1 handler
    for p in $(ps -p "$(pgrep -d, python)" -o pid=,etimes= 2>/dev/null | awk '$2 > 30 {print $1}'); do
      log "stack dump pid=$p"; kill -USR1 "$p" 2>/dev/null; sleep 1  # one at a time, so dumps do not interleave
    done
  fi
  sleep "$INTERVAL"
done
