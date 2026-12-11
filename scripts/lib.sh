# Helpers sourced by the scripts in this directory; not run on its own.
#
# Environment:
#   XENO_BIN   directory of the xeno binaries (default: <repository>/build/apps)
# shellcheck shell=bash

XENO_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
XENO_BIN=${XENO_BIN:-$XENO_REPO/build/apps}

die() {
  echo "$(basename "$0"): $*" >&2
  exit 1
}

# CPU list arithmetic: cpulist_minus A B prints A without B as a cpulist ("" when empty)
cpulist_minus() {
  python3 -I - "$1" "$2" << 'EOF'
import sys
def parse(s):
    r = set()
    for p in filter(None, s.strip().split(",")):
        a, _, b = p.partition("-")
        r.update(range(int(a), int(b or a) + 1))
    return r
left = sorted(parse(sys.argv[1]) - parse(sys.argv[2]))
runs = []
for c in left:
    if runs and runs[-1][1] == c - 1:
        runs[-1][1] = c
    else:
        runs.append([c, c])
print(",".join(str(a) if a == b else f"{a}-{b}" for a, b in runs))
EOF
}

# The housekeeping CPUs of this boot: online CPUs outside the nohz_full= list of the kernel command line ("" without
# one). The command line, not /sys/devices/system/cpu/nohz_full: the kernel takes the boot CPU back for timekeeping.
housekeeping_cpus() {
  local nohz
  nohz=$(tr ' ' '\n' < /proc/cmdline | sed -n 's/^nohz_full=//p' | tail -1)
  [ -n "$nohz" ] || return 0
  cpulist_minus "$(cat /sys/devices/system/cpu/online)" "$nohz"
}

# `xeno topo --map`: one line per xeno node, "node N mem M cpu C ddr D socket S cores K" (M: the kernel node of its
# memory, HBM in flat mode; D: its socket's DDR node, -1 without DDR)
topo_map() {
  [ -x "$XENO_BIN/xeno" ] || return 1
  "$XENO_BIN/xeno" topo --map 2> /dev/null
}

# Kernel nodes of the HBM and of the DDR in flat mode, as node lists ("" when the machine is not in flat mode)
hbm_nodes() { topo_map | awk '$8 >= 0 {print $4}' | sort -nu | paste -sd,; }
ddr_nodes() { topo_map | awk '$8 >= 0 {print $8}' | sort -nu | paste -sd,; }

# The active login session scopes (systemd)
session_scopes() {
  systemctl list-units --type=scope --state=active --no-legend --plain 'session-*.scope' | awk '{print $1}'
}

# Refuses to go on while another engine holds the model's memory (the pack fits once)
require_no_engine() {
  if systemctl --user is-active --quiet xeno-server 2> /dev/null; then
    die "the xeno-server unit is running (scripts/server-stop.sh): the model does not fit twice"
  fi
  if pgrep -x 'xeno|xeno-server' > /dev/null; then
    die "a xeno process is running ($(pgrep -ax 'xeno|xeno-server' | head -1)): the model does not fit twice"
  fi
}

# The kernel maps a DSA dedicated work queue's portal only for a process with CAP_SYS_RAWIO; a rebuild drops the
# file capability. Without it the expert tiers copy with cores.
ensure_rawio() {
  case "$(getcap "$1" 2> /dev/null)" in
    *cap_sys_rawio*) return 0 ;;
  esac
  if sudo setcap cap_sys_rawio=ep "$1" < /dev/null; then
    echo "cap_sys_rawio granted to $1 (DSA work queues)"
  else
    echo "setcap on $1 failed: the expert tiers copy with cores"
  fi
}

# The rest power profile (performance governors, uncore at its top clock): an engine killed while idle leaves its
# idle profile behind
power_perf() {
  "$1" power perf > /dev/null 2>&1 || sudo "$1" power perf < /dev/null > /dev/null 2>&1 || true
}

# Memory as the engine's fit check expects it: no other process's pages on the HBM nodes (flat mode; arguments: the
# HBM and the DDR node lists), page cache dropped, the per-CPU free lists drained (pages parked there are not in
# MemFree; each read of vm.stat_refresh runs their decay step once on every CPU).
quiet_memory() {
  local hbm=$1 ddr=$2
  sudo bash -c '
    hbm=$1 ddr=$2
    if [ -n "$hbm" ] && [ -n "$ddr" ] && command -v migratepages > /dev/null; then
      ps -e -o pid=,ppid= | while read -r pid ppid; do
        [ "$pid" = 2 ] || [ "$ppid" = 2 ] || migratepages "$pid" "$hbm" "$ddr" > /dev/null 2>&1 || true
      done
    fi
    sync
    echo 3 > /proc/sys/vm/drop_caches
    for _ in $(seq 16); do cat /proc/sys/vm/stat_refresh > /dev/null 2>&1 || true; done
  ' _ "$hbm" "$ddr" < /dev/null
}
