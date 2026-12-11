#!/usr/bin/env bash
# Starts xeno-server as the systemd user unit `xeno-server` and waits until it listens. Run as the user who serves
# (not root; under sudo it hands itself back to $SUDO_USER); it uses sudo for the host steps, and the unit's
# ExecStopPost runs scripts/hbm-guard.sh / cpu-guard.sh through `sudo -n`, so those two need passwordless sudo.
#
#   scripts/server-start.sh [xeno-server options ...]        e.g. PACK=models/my-pack scripts/server-start.sh
#
# The pack's serve.json holds its settings; options given here override them. Relative paths are taken from the
# directory this is started in, which becomes the unit's working directory.
#
# Environment:
#   PACK       the pack (default models/dsv41-b0x-a1 in this repository; --pack among the options wins)
#   TEMP       temperature of requests that do not set one (default 1; 0 = greedy)
#   TOP_P      top_p of requests that do not set one (default 1)
#   HOST       address to listen on (default 0.0.0.0)
#   PORT       default 8080
#   STOREDIR   conversation store directory (default data/park in this repository; "" = no store on disk)
#   HK         housekeeping CPUs: the server's --housekeeping-cpus, and cpu-guard.sh keeps everything else there.
#              "auto": the online CPUs outside the kernel command line's nohz_full=. Default: none.
#   LOG        the server's log (default data/server.log in this repository; appended)
#   XENO_BIN   directory of the xeno binaries (default build/apps in this repository)
# The API key: XENO_API_KEY=... in ~/.config/xeno/server.env (without it the server answers anyone).
set -euo pipefail
if [ "$(id -u)" = 0 ]; then
  if [ -z "${SUDO_USER:-}" ] || [ "$SUDO_USER" = root ]; then
    echo "run as the serving user: the server is a user unit"
    exit 1
  fi
  keep=()
  for v in PACK HOST PORT STOREDIR HK LOG XENO_BIN TEMP TOP_P; do [ -z "${!v+x}" ] || keep+=("$v=${!v}"); done
  exec sudo -u "$SUDO_USER" env XDG_RUNTIME_DIR="/run/user/$SUDO_UID" \
    DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$SUDO_UID/bus" "${keep[@]}" "$0" "$@"
fi
. "$(dirname "$0")/lib.sh"
scripts=$XENO_REPO/scripts
server=$XENO_BIN/xeno-server
LOG=${LOG:-$XENO_REPO/data/server.log}
STOREDIR=${STOREDIR-$XENO_REPO/data/park}
HOST=${HOST:-0.0.0.0}
PORT=${PORT:-8080}
HK=${HK:-}
TEMP=${TEMP:-1}
TOP_P=${TOP_P:-1}
[ "$HK" != auto ] || HK=$(housekeeping_cpus)
envfile=$HOME/.config/xeno/server.env

[ -x "$server" ] || die "$server is not built (XENO_BIN)"
pack=${PACK:-$XENO_REPO/models/dsv41-b0x-a1}
args=()
for ((i = 1; i <= $#; i++)); do
  case "${!i}" in
    --pack) j=$((i + 1)); pack=${!j} ;;
    --pack=*) pack=${!i#--pack=} ;;
  esac
done
[ -n "$pack" ] || die "no pack: PACK=<dir> or --pack <dir>"
given() { printf '%s\n' "${@:2}" | grep -qE "^$1(=|\$)"; }  # given OPTION "$@": the command line has it
given --pack "$@" || args+=(--pack "$pack")
given --store-dir "$@" || [ -z "$STOREDIR" ] || args+=(--store-dir "$STOREDIR")
given --housekeeping-cpus "$@" || [ -z "$HK" ] || args+=(--housekeeping-cpus "$HK")
given --host "$@" || args+=(--host "$HOST")
given --port "$@" || args+=(--port "$PORT")
given --temp "$@" || args+=(--temp "$TEMP")
given --top-p "$@" || args+=(--top-p "$TOP_P")

require_no_engine
systemctl --user reset-failed xeno-server 2> /dev/null || true
ensure_rawio "$server"
[ -x "$XENO_BIN/xeno" ] && power_perf "$XENO_BIN/xeno"
mkdir -p "$(dirname "$LOG")"

# The host setup is once per boot (scripts/install-boot-unit.sh does it at boot): without 1 GiB pages the engine
# maps 2 MiB pages, and the fit check misses by the rounding.
pool=0
for f in /sys/devices/system/node/node*/hugepages/hugepages-1048576kB/nr_hugepages; do
  pool=$((pool + $(cat "$f")))
done
if [ "$pool" = 0 ]; then
  setup_log=$(dirname "$LOG")/setup-host.log
  echo "no 1 GiB pages reserved: running setup-host.sh (log $setup_log) ..."
  # shellcheck disable=SC2024  # the log is the user's
  sudo XENO_BIN="$XENO_BIN" "$scripts/setup-host.sh" "$pack" < /dev/null > "$setup_log" 2>&1 ||
    die "setup-host.sh failed: $setup_log"
  grep -E "^memory node|short|does not fit" "$setup_log" || true
fi
# With no engine running every reserved page must be free. A file on a 1 GiB hugetlbfs mount keeps its pages with no
# process alive: the pack would get 2 MiB pages on those nodes and the load be OOM-killed.
held=
for d in /sys/devices/system/node/node*; do
  f=$d/hugepages/hugepages-1048576kB
  total=$(cat "$f/nr_hugepages") free=$(cat "$f/free_hugepages")
  [ "$free" -ge "$total" ] || held+=" ${d##*/} ($free of $total free)"
done
if [ -n "$held" ]; then
  echo "1 GiB pages in use by something else:$held"
  awk '$3 == "hugetlbfs" && $4 ~ /pagesize=1024M/ {print $2}' /proc/mounts | while read -r m; do
    find "$m" -maxdepth 1 -type f -printf "  file on the 1 GiB hugetlbfs $m: %f\n" 2> /dev/null || true
  done
  die "free those pages (delete the files, stop what maps them), then start again"
fi

hbm=$(hbm_nodes) ddr=$(ddr_nodes)
quiet_memory "$hbm" "$ddr"
# Until the server stops (also a crash or a failed load: ExecStopPost) nothing else allocates on the HBM nodes, and
# with HK nothing else runs outside the housekeeping CPUs.
props=(-p LimitCORE=0 -p WorkingDirectory="$PWD" -p StandardOutput=append:"$LOG" -p StandardError=append:"$LOG")
keymsg=
if [ -f "$envfile" ]; then
  props+=(-p EnvironmentFile="$envfile")
  keymsg="  key in $envfile"
else
  echo "WARNING: no $envfile (XENO_API_KEY=...): the server answers anyone"
fi
guards_off() {
  [ -z "$ddr" ] || sudo -n "$scripts/hbm-guard.sh" off > /dev/null || true
  [ -z "$HK" ] || sudo -n "$scripts/cpu-guard.sh" off > /dev/null || true
}
if [ -n "$ddr" ]; then
  sudo "$scripts/hbm-guard.sh" on "$ddr" < /dev/null > /dev/null
  props+=(-p ExecStopPost="/usr/bin/sudo -n $scripts/hbm-guard.sh off")
fi
if [ -n "$HK" ]; then
  out=$(sudo "$scripts/cpu-guard.sh" on "$HK" < /dev/null)
  echo "${out%%$'\n'*}"
  props+=(-p ExecStopPost="/usr/bin/sudo -n $scripts/cpu-guard.sh off")
fi

start_line=$(($(wc -l < "$LOG" 2> /dev/null || echo 0) + 1))
echo "=== $(date '+%F %T') server-start.sh: ${args[*]} $*" >> "$LOG"
if ! systemd-run --user --unit=xeno-server "${props[@]}" "$server" "${args[@]}" "$@"; then
  guards_off
  die "systemd-run failed"
fi
# Other processes confined to the DDR nodes (hbm-guard) leave them with little free memory, and an allocation there
# makes the OOM killer pick the largest process: the server goes last. Only root sets a negative score, and the user
# manager writes its default score just before it execs the server: set it once the PID is the server.
pid=$(systemctl --user show -p MainPID --value xeno-server)
for _ in $(seq 100); do
  case "$(readlink "/proc/${pid:-0}/exe" 2> /dev/null)" in */xeno-server) break ;; esac
  sleep 0.05
done
[ "${pid:-0}" = 0 ] || sudo choom -p "$pid" -n -900 < /dev/null > /dev/null 2>&1 || true

log_since() { tail -n +"$start_line" "$LOG"; }
echo "loading ..."
for _ in $(seq 120); do
  sleep 5
  s=$(systemctl --user is-active xeno-server || true)
  if [ "$s" != active ] && [ "$s" != activating ]; then
    echo "xeno-server stopped ($s, $(systemctl --user show -p Result --value xeno-server)) during the load:"
    log_since | grep -E '^\[[ 0-9.]+ [WEC]\]|check failed' | tail -5
    exit 1
  fi
  ready=$(log_since | grep -m1 -oE "xeno-server: [^ ]+ on http://[^ ]+" || true)
  if [ -n "$ready" ]; then
    log_since | grep -E '^  headroom|^\[[ 0-9.]+ W\]|GPU context memory|experts resident|debug options' || true
    model=${ready#xeno-server: }
    model=${model%% *}
    addr=${ready##*http://}
    host=${addr%:*}
    [ "$host" != 0.0.0.0 ] || host=$(ip -4 route get 1.1.1.1 2> /dev/null | sed -n 's/.* src \([0-9.]*\).*/\1/p')
    echo "ready: http://${host:-127.0.0.1}:${addr##*:}/v1  model $model$keymsg"
    exit 0
  fi
done
die "not ready after 10 min: $LOG"
