#!/usr/bin/env bash
# Keeps every process except the xeno server off the HBM nodes while the server runs (flat mode). Run as root
# (re-executes itself under sudo -n); server-start.sh turns it on and the server unit's ExecStopPost turns it off.
#
#   scripts/hbm-guard.sh on [DDR node list] | off | status
#
# The DDR node list defaults to the DDR nodes of `xeno topo --map` (XENO_BIN as in lib.sh).
#
# The HBM nodes have CPUs, so whatever the scheduler runs there first-touches HBM, and on a full node tens of MB
# decide whether the server's load fits. `on` sets AllowedMemoryNodes (cgroup v2 cpuset.mems) to the DDR nodes on
# system.slice and every login session scope (new sessions through a runtime drop-in); cgroup v2 moves the tasks'
# pages there and keeps new allocations off the HBM. The server is a user unit (user@UID.service), outside both.
# Anything started from a guarded shell (benches, tests) runs on DDR too, which is why it is on only while the server
# runs.
set -euo pipefail
[ "$(id -u)" = 0 ] || exec sudo -n "$0" "$@"
. "$(dirname "$0")/lib.sh"
DROPIN=/run/systemd/system/session-.scope.d/50-xeno-hbm-guard.conf

case "${1:-status}" in
  on)
    nodes=${2:-$(ddr_nodes)}
    [ -n "$nodes" ] || die "no DDR nodes (not flat mode, or $XENO_BIN/xeno missing): give the list"
    mkdir -p "$(dirname "$DROPIN")"
    printf '# scripts/hbm-guard.sh: while xeno-server runs\n[Scope]\nAllowedMemoryNodes=%s\n' "$nodes" > "$DROPIN"
    systemctl daemon-reload
    for u in system.slice $(session_scopes); do systemctl set-property --runtime "$u" AllowedMemoryNodes="$nodes"; done
    ;;
  off)
    rm -f "$DROPIN"
    rmdir "$(dirname "$DROPIN")" 2> /dev/null || true
    systemctl daemon-reload
    for u in system.slice $(session_scopes); do systemctl set-property --runtime "$u" AllowedMemoryNodes=; done
    ;;
  status) ;;
  *)
    echo "usage: $0 on [DDR node list] | off | status"
    exit 2
    ;;
esac
for u in system.slice $(session_scopes); do
  printf '%-22s %s\n' "$u" "$(systemctl show "$u" -p EffectiveMemoryNodes --value)"
done
