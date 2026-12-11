#!/usr/bin/env bash
# CTest helper for the rows that check more than one thing: runs the commands in order (each must exit 0), then every
# --expect regex (grep -E) must match a line of their output and every --same pair of files must be identical.
#   tests/run_check.sh [--expect REGEX]... [--same A B]... -- CMD ARGS... [-- CMD ARGS...]...
# Prints "CHECKS OK" when every check holds; otherwise the first failed check and exit code 1.
set -u
expects=()
sames=()
while [ $# -gt 0 ] && [ "$1" != -- ]; do
  case $1 in
    --expect) expects+=("$2"); shift 2 ;;
    --same) sames+=("$2" "$3"); shift 3 ;;
    *) echo "run_check: unknown option $1"; exit 2 ;;
  esac
done
[ $# -gt 1 ] || { echo "usage: run_check.sh [--expect REGEX]... [--same A B]... -- CMD... [-- CMD...]..."; exit 2; }
log=$(mktemp)
trap 'rm -f "$log"' EXIT
while [ $# -gt 0 ]; do
  shift  # the --
  cmd=()
  while [ $# -gt 0 ] && [ "$1" != -- ]; do cmd+=("$1"); shift; done
  echo "+ ${cmd[*]}"
  "${cmd[@]}" 2>&1 | tee -a "$log"
  rc=${PIPESTATUS[0]}
  [ "$rc" -eq 0 ] || { echo "FAIL: exit code $rc: ${cmd[*]}"; exit 1; }
done
for re in "${expects[@]}"; do
  grep -qE -- "$re" "$log" || { echo "FAIL: no output line matches '$re'"; exit 1; }
done
for ((i = 0; i < ${#sames[@]}; i += 2)); do
  cmp "${sames[i]}" "${sames[i + 1]}" || { echo "FAIL: ${sames[i]} and ${sames[i + 1]} differ"; exit 1; }
done
echo "CHECKS OK"
