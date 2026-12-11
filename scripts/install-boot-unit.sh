#!/usr/bin/env bash
# Installs (or removes) xeno-setup.service, a oneshot system unit that runs scripts/boot-setup.sh from this checkout
# at every boot: setup-host.sh with the arguments given here, so the pack's 1 GiB pages are reserved before memory
# fragments. Run as root (re-executes itself under sudo); rerun after moving the checkout or to change the pack.
#
#   scripts/install-boot-unit.sh [setup-host.sh options] [pack dir]
#   scripts/install-boot-unit.sh --remove
#   scripts/install-boot-unit.sh --print [setup-host.sh options] [pack dir]     (the unit on stdout, nothing installed)
#
# The pack path is made absolute. --user defaults to the user who ran sudo (the power-profile knobs and the DSA queues
# go to them at boot). XENO_BIN, when set, is stored in the unit. Output: journalctl -u xeno-setup.
set -euo pipefail
print=0
[ "${1:-}" = --print ] && { print=1; shift; }
if [ $print = 0 ] && [ "$(id -u)" != 0 ]; then
  env=()
  [ -n "${XENO_BIN:-}" ] && env=("XENO_BIN=$XENO_BIN")
  exec sudo "${env[@]}" "$0" "$@"
fi
repo=$(cd "$(dirname "$0")/.." && pwd)
unit=/etc/systemd/system/xeno-setup.service

if [ "${1:-}" = --remove ]; then
  systemctl disable xeno-setup.service 2> /dev/null || true
  rm -f "$unit"
  systemctl daemon-reload
  echo "xeno-setup.service removed"
  exit 0
fi

# systemd command-line quoting: each argument in double quotes, with \ " % $ escaped
quote() {
  local a=${1//\\/\\\\}
  a=${a//\"/\\\"}
  a=${a//%/%%}
  a=${a//\$/\$\$}
  printf '"%s"' "$a"
}
args=() mounts=$repo user_given=0
while [ $# -gt 0 ]; do
  case "$1" in
    --user) user_given=1; args+=("$1" "$2"); shift ;;
    --plan | --ceepuq | --ceepuq-layers | --extra-pages | --nic-queues | --dsa-wq | --dsa-nwq)
      args+=("$1" "$2")
      shift
      ;;
    -*) args+=("$1") ;;
    *)
      [ -f "$1/manifest.json" ] || { echo "$1: not a pack (no manifest.json)" >&2; exit 1; }
      p=$(cd "$1" && pwd)
      args+=("$p")
      mounts+=" $p"
      ;;
  esac
  shift
done
if [ $user_given = 0 ]; then
  user=${SUDO_USER:-}
  [ $print = 1 ] && user=$(id -un)
  [ -z "$user" ] || [ "$user" = root ] || args=(--user "$user" "${args[@]}")
fi

exec_line="/usr/bin/bash $(quote "$repo/scripts/boot-setup.sh")"
for a in "${args[@]}"; do exec_line+=" $(quote "$a")"; done
service="Type=oneshot
RemainAfterExit=yes"
[ -z "${XENO_BIN:-}" ] || service+=$'\n'"Environment=$(quote "XENO_BIN=$XENO_BIN")"
text=$(cat << UNIT
[Unit]
Description=xeno host setup (HBM, 1 GiB pages, power, DSA)
After=systemd-modules-load.service local-fs.target remote-fs.target
RequiresMountsFor=$mounts
ConditionPathExists=$repo/scripts/boot-setup.sh

[Service]
$service
ExecStart=$exec_line

[Install]
WantedBy=multi-user.target
UNIT
)
if [ $print = 1 ]; then
  echo "$text"
  exit 0
fi
echo "$text" > "$unit"
systemctl daemon-reload
systemctl enable xeno-setup.service
echo "xeno-setup.service: $exec_line"
