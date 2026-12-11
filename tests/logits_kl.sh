#!/usr/bin/env bash
# CTest helper: two logits dumps of tests/test_logits_dump are near each other. Passes when the mean KL of the records
# against the reference is below the bound and every argmax agrees outside near-ties (scripts/cmp_logits.py: records
# whose reference top logit leads the second by 0.05 or more).
#   tests/logits_kl.sh <python> <reference.bin> <dump.bin> <KL bound>
set -u
[ $# -eq 4 ] || { echo "usage: logits_kl.sh <python> <reference.bin> <dump.bin> <KL bound>"; exit 2; }
py=$1
out=$("$py" -I "$(dirname "$0")/../scripts/cmp_logits.py" "$2" "$3" 2>&1 | head -1)
echo "$out"
"$py" -I -c 'import re, sys
m = re.search(r"KL mean ([0-9.e+-]+).*outside near-ties (\d+)/(\d+)", sys.argv[1])
sys.exit(0 if m and float(m.group(1)) < float(sys.argv[2]) and m.group(2) == m.group(3) else 1)' "$out" "$4" ||
  { echo "FAIL: KL mean above $4 or an argmax differs outside near-ties"; exit 1; }
echo "KL OK"
