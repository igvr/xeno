#!/usr/bin/env bash
# Boot-time host setup: waits until flat-mode HBM is online, then runs setup-host.sh with the arguments given. Run as
# root by xeno-setup.service (scripts/install-boot-unit.sh), early in the boot: a node still gives all its 1 GiB pages
# before memory fragments.
#
#   scripts/boot-setup.sh [setup-host.sh options] [pack dir]
#
# Environment: XENO_BIN as for setup-host.sh.
set -euo pipefail

# Flat-mode HBM is "Soft Reserved" in the firmware's memory map. The kernel makes dax devices of it and, where they
# bind to kmem, system RAM, possibly after this unit starts; a node gives 1 GiB pages only once its memory is there.
# Wait while a whole device's worth is still missing, at most as long as systemd waits for a device. Devices left in
# device-dax mode are not waited for: setup-host.sh onlines those.
if grep -qs "Soft Reserved" /sys/firmware/memmap/*/type; then
  want=0 unit=0
  for m in /sys/firmware/memmap/*; do
    n=$(($(cat "$m/end") - $(cat "$m/start") + 1))
    case "$(cat "$m/type")" in
      "System RAM") want=$((want + n)) ;;
      "Soft Reserved")
        want=$((want + n))
        { [ $unit = 0 ] || [ $n -lt $unit ]; } && unit=$n
        ;;
    esac
  done
  limit=$(systemd-analyze timespan "$(systemctl show --value -p DefaultDeviceTimeoutUSec)" 2> /dev/null |
    awk '/μs:|us:/ {print int($2 / 1000000)}')
  waited=0
  while :; do
    devdax=0
    for d in /sys/bus/dax/devices/dax*; do
      [ -e "$d/size" ] || continue
      n=$(cat "$d/size")
      [ "$n" -lt "$unit" ] && unit=$n
      [ "$(basename "$(readlink "$d/driver" 2> /dev/null)")" = device_dax ] && devdax=1
    done
    have=$(($(awk '/MemTotal/ {print $2}' /proc/meminfo) * 1024))
    if [ $devdax = 1 ] || [ $((want - have)) -lt "$unit" ] || [ $waited -ge "${limit:-0}" ]; then break; fi
    sleep 1
    waited=$((waited + 1))
  done
  echo "memory: $((have >> 30)) of $((want >> 30)) GiB online after ${waited} s"
fi

exec "$(dirname "$0")/setup-host.sh" "$@"
