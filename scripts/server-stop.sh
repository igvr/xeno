#!/usr/bin/env bash
# Stops the `xeno-server` user unit started by scripts/server-start.sh and waits until the process is gone (its
# memory free). Run as the serving user (under sudo it hands itself back to $SUDO_USER).
#
#   scripts/server-stop.sh
#
# Environment: LOG, the server's log as for server-start.sh (default data/server.log in this repository).
set -uo pipefail
if [ "$(id -u)" = 0 ]; then
  if [ -z "${SUDO_USER:-}" ] || [ "$SUDO_USER" = root ]; then
    echo "run as the serving user: the server is a user unit"
    exit 1
  fi
  keep=()
  [ -z "${LOG+x}" ] || keep+=("LOG=$LOG")
  exec sudo -u "$SUDO_USER" env XDG_RUNTIME_DIR="/run/user/$SUDO_UID" \
    DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$SUDO_UID/bus" "${keep[@]}" "$0" "$@"
fi
. "$(dirname "$0")/lib.sh"
LOG=${LOG:-$XENO_REPO/data/server.log}

if ! systemctl --user is-active --quiet xeno-server; then
  echo "xeno-server is not running"
  systemctl --user reset-failed xeno-server 2> /dev/null
  exit 0
fi
pid=$(systemctl --user show -p MainPID --value xeno-server)
[ ! -f "$LOG" ] || echo "=== $(date '+%F %T') server-stop.sh" >> "$LOG"
systemctl --user stop xeno-server  # its ExecStopPost lifts the guards
for _ in $(seq 60); do
  [ -e "/proc/${pid:-0}" ] && [ "${pid:-0}" != 0 ] || break
  sleep 1
done
systemctl --user reset-failed xeno-server 2> /dev/null
[ ! -e "/proc/${pid:-0}" ] || [ "${pid:-0}" = 0 ] || die "xeno-server (PID $pid) still running after 60 s"
echo "stopped"
