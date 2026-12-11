#!/usr/bin/env bash
# Runs one `xeno bench` process on a prepared host and records it: other processes' pages moved off the HBM nodes,
# page cache dropped, the rest power profile, turbostat sampling clocks and package power beside it. Run as the user
# who runs the engine (sudo is used for the host steps). Refuses to start beside another engine.
#
#   scripts/bench.sh <tag> [xeno bench options ...]
#   e.g. PACK=models/my-pack scripts/bench.sh base --prompt-len 8192 --gen 256 --drafts-list 0,auto
#
# Output in data/bench/<tag>/ of this repository: rows.jsonl (one JSON row per run), log.txt (the engine's log,
# appended), turbostat.txt. Machine and Debug options (--threads, --housekeeping-cpus, --checksum, ...) go with the
# bench options.
#
# Environment:
#   PACK       the pack (required unless --pack is among the options)
#   BIN        the xeno binary (default $XENO_BIN/xeno)
#   XENO_BIN   directory of the xeno binaries (default build/apps in this repository)
#
# xeno bench starts every run from the same state; two processes differ in where their memory landed, so compare two
# builds as old-new-new-old.
set -uo pipefail
. "$(dirname "$0")/lib.sh"
[ $# -ge 1 ] && [ "${1#-}" = "$1" ] || die "usage: $0 <tag> [xeno bench options ...]"
tag=$1
shift
BIN=${BIN:-$XENO_BIN/xeno}
[ -x "$BIN" ] || die "$BIN is not built (BIN, XENO_BIN)"
pack=()
if ! printf '%s\n' "$@" | grep -qE '^--pack(=|$)'; then
  [ -n "${PACK:-}" ] || die "no pack: PACK=<dir> or --pack <dir>"
  pack=(--pack "$PACK")
fi
out=$XENO_REPO/data/bench/$tag
mkdir -p "$out"

require_no_engine
ulimit -c 0
ensure_rawio "$BIN"
quiet_memory "$(hbm_nodes)" "$(ddr_nodes)"
power_perf "$BIN"

tpid=
if command -v turbostat > /dev/null; then
  # shellcheck disable=SC2024  # the record is the user's
  sudo stdbuf -oL turbostat --quiet --Summary --interval 2 --show Time_Of_Day_Seconds,Busy%,Bzy_MHz,PkgWatt,RAMWatt \
    > "$out/turbostat.txt" 2>&1 < /dev/null &
  tpid=$!  # sudo's PID: it relays the signal that ends turbostat
else
  echo "turbostat not installed: no clock / power record"
fi

echo "=== $(date '+%F %T') bench.sh $tag: $BIN bench ${pack[*]} $*" >> "$out/log.txt"
"$BIN" bench "${pack[@]}" "$@" > "$out/rows.jsonl" 2>> "$out/log.txt"
rc=$?
if [ -n "$tpid" ]; then
  sudo kill "$tpid" 2> /dev/null
  wait "$tpid" 2> /dev/null
fi
if [ $rc != 0 ]; then
  echo "xeno bench ended with $rc:"
  grep -E '^\[[ 0-9.]+ [EWC]\]|check failed' "$out/log.txt" | tail -5
fi
grep -E "outputs across" "$out/rows.jsonl" || tail -n 4 "$out/rows.jsonl" | cut -c1-400
echo "results: $out"
exit $rc
