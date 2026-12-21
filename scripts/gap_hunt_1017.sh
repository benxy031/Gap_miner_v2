#!/bin/bash
# gap_hunt_1017.sh -- start/stop/status the shift-1017 record hunt.
#
#   ./scripts/gap_hunt_1017.sh start    start hunter + watcher (detached)
#   ./scripts/gap_hunt_1017.sh status   PIDs + last lines of both logs
#   ./scripts/gap_hunt_1017.sh stop     stop both (SIGTERM: hunter saves state)
#
# Follow live:
#   tail -f data/gap_hunt_log_1017y24.txt        # hunter ticks
#   tail -f data/gap_hunt_watch_1017y24.log      # watcher
#   tail -f data/gap_hunt_records_found_1017y24.txt   # new records
#   cat data/gap_hunt_state_1017y24.txt          # k reached (resume state)
#   nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv
#
# Cover: data/crt/hunt/shift1017_p150_y24_m30.txt (best record cover).
# Threshold 24: every winnable record length at shift 1017 starts at gap
# 21488 (merit 24.35), so 24 keeps all record candidates.
set -u

cd "$(dirname "$0")/.." || exit 1

COVER=data/crt/hunt/shift1017_p150_y24_m30.txt
STATE=data/gap_hunt_state_1017y24.txt
OUT=data/gap_hunt_records_1017y24.txt
FOUND=data/gap_hunt_records_found_1017y24.txt
LOG=data/gap_hunt_log_1017y24.txt
WLOG=data/gap_hunt_watch_1017y24.log
PIDFILE=data/gap_hunt_1017.pids

pid_alive() {
	[ -f "$1" ] || return 1
	local pid
	pid=$(cat "$1" 2>/dev/null)
	[ -n "$pid" ] && kill -0 "$pid" 2>/dev/null
}

start() {
	if [ -f "$PIDFILE" ]; then
		echo "already started (delete $PIDFILE if stale):"
		cat "$PIDFILE"
		return 1
	fi
	GAP_HUNT_BATCH=8192 GPU_EXTRACT_CAND_CAP=2048 \
		setsid ./bin/gapminer --gap-hunt \
		--crt-file "$COVER" \
		--gap-hunt-device 0 --gap-hunt-min-merit 24 \
		--sieve-primes 10000000 \
		--gap-hunt-state "$STATE" \
		--gap-hunt-out "$OUT" \
		>> "$LOG" 2>&1 < /dev/null &
	echo $! > "$PIDFILE.hunter"
	sleep 2
	setsid python3 -u scripts/watch_gap_hunt_records.py \
		"$OUT" "$FOUND" \
		>> "$WLOG" 2>&1 < /dev/null &
	echo $! > "$PIDFILE.watcher"
	{ echo "hunter $(cat "$PIDFILE.hunter")"; echo "watcher $(cat "$PIDFILE.watcher")"; } > "$PIDFILE"
	echo "hunter  pid $(cat "$PIDFILE.hunter")  log $LOG"
	echo "watcher pid $(cat "$PIDFILE.watcher")  log $WLOG"
}

status() {
	for who in hunter watcher; do
		if [ -f "$PIDFILE.$who" ] && kill -0 "$(cat "$PIDFILE.$who")" 2>/dev/null; then
			echo "$who: running (pid $(cat "$PIDFILE.$who"))"
		else
			echo "$who: not running"
		fi
	done
	echo "--- hunter tail ---"
	tail -n 3 "$LOG" 2>/dev/null | cut -c1-200
	echo "--- watcher tail ---"
	tail -n 3 "$WLOG" 2>/dev/null
	echo "--- state ---"
	cat "$STATE" 2>/dev/null || echo "(no state yet)"
}

stop() {
	for who in watcher hunter; do
		if [ -f "$PIDFILE.$who" ]; then
			pid=$(cat "$PIDFILE.$who")
			if kill -0 "$pid" 2>/dev/null; then
				kill -TERM "$pid" 2>/dev/null
				echo "sent SIGTERM to $who (pid $pid)"
			fi
			rm -f "$PIDFILE.$who"
		fi
	done
	rm -f "$PIDFILE"
}

case "${1:-status}" in
	start) start ;;
	status) status ;;
	stop) stop ;;
	*) echo "usage: $0 {start|status|stop}" ;;
esac
