#!/usr/bin/env bash
# Keeps interrupts, kernel threads and every process except the xeno engine on a set of housekeeping CPUs while the
# engine runs with --housekeeping-cpus: the worker cores see only the engine, and cores it leaves idle stay in deep
# C-states (fewer active cores, a higher turbo bin). Run as root (re-executes itself under sudo -n); server-start.sh
# turns it on when HK is set and the server unit's ExecStopPost turns it off.
#
#   scripts/cpu-guard.sh on [cpulist] | off | status
#
# cpulist defaults to the online CPUs outside the nohz_full= list of the kernel command line.
#
# on:
#   - every IRQ that accepts it -> the set; new IRQs via default_smp_affinity; irqbalance stopped. Kernel-managed
#     queues (NVMe) refuse: they fire only for I/O started on their own CPUs, so the engine's Engram I/O thread runs on
#     the set too.
#   - unbound workqueues (workqueue cpumask) and every movable kernel thread -> the set
#   - systemd AllowedCPUs = the set on system.slice, init.scope and every login session (new ones by a runtime
#     drop-in). The server is a user unit (user@UID.service), outside them; so is `systemd-run --user --scope`, which is
#     how to start an engine from a guarded shell (its children inherit the set; taskset cannot widen a cpuset).
# Not covered (boot parameters nohz_full, rcu_nocbs, isolcpus=managed_irq): the local timer tick, RCU callbacks,
# per-CPU kworkers, IPIs the engine itself causes.
# off restores what on saved in /run/xeno-cpu-guard.
set -euo pipefail
[ "$(id -u)" = 0 ] || exec sudo -n "$0" "$@"
. "$(dirname "$0")/lib.sh"
STATE=/run/xeno-cpu-guard
DROPIN=/run/systemd/system/session-.scope.d/50-xeno-cpu-guard.conf
ONLINE=$(cat /sys/devices/system/cpu/online)

hexmask() {  # cpulist -> the kernel's comma-separated 32-bit hex mask
  python3 -I -c '
import sys
cpus = set()
for p in sys.argv[1].split(","):
    a, _, b = p.partition("-")
    cpus.update(range(int(a), int(b or a) + 1))
n = int(open("/sys/devices/system/cpu/possible").read().strip().split("-")[-1]) + 1
v = sum(1 << c for c in cpus)
print(",".join("%08x" % ((v >> (32 * i)) & 0xffffffff) for i in reversed(range((n + 31) // 32))))' "$1"
}
kthreads() { ps -e -o pid=,ppid= | awk '$1 == 2 || $2 == 2 {print $1}'; }

case "${1:-status}" in
  on)
    hk=${2:-$(housekeeping_cpus)}
    [ -n "$hk" ] || die "no nohz_full on this boot: give the housekeeping CPUs"
    mask=$(hexmask "$hk")
    if [ ! -d "$STATE" ]; then  # saved once: a second `on` must not record the guarded state as the original
      mkdir -p "$STATE"
      for d in /proc/irq/[0-9]*; do echo "${d#/proc/irq/} $(cat "$d/smp_affinity_list")"; done > "$STATE/irq"
      cat /proc/irq/default_smp_affinity > "$STATE/default_smp_affinity"
      cat /sys/devices/virtual/workqueue/cpumask > "$STATE/wq_cpumask"
      if systemctl is-active --quiet irqbalance; then
        systemctl stop irqbalance
        touch "$STATE/irqbalance"
      fi
    fi
    echo "$hk" > "$STATE/hk"
    moved=0 refused=0
    for d in /proc/irq/[0-9]*; do
      if echo "$hk" > "$d/smp_affinity_list" 2> /dev/null; then moved=$((moved + 1)); else refused=$((refused + 1)); fi
    done
    echo "$mask" > /proc/irq/default_smp_affinity
    echo "$mask" > /sys/devices/virtual/workqueue/cpumask
    # "pid cpulist": the affinity each moved thread had (with nohz_full / isolcpus the unbound ones sit on the boot's
    # housekeeping CPUs: `off` gives that back, not every online CPU). A second `on` keeps the first record.
    touch "$STATE/kthreads"
    for p in $(kthreads); do
      old=$(taskset -pc "$p" 2> /dev/null | sed 's/.*: //') || continue
      taskset -pc "$hk" "$p" > /dev/null 2>&1 || continue
      grep -q "^$p " "$STATE/kthreads" || echo "$p $old" >> "$STATE/kthreads"
    done
    mkdir -p "$(dirname "$DROPIN")"
    printf '# scripts/cpu-guard.sh: while the xeno engine runs\n[Scope]\nAllowedCPUs=%s\n' "$hk" > "$DROPIN"
    systemctl daemon-reload
    for u in system.slice init.scope $(session_scopes); do systemctl set-property --runtime "$u" AllowedCPUs="$hk"; done
    echo "cpu-guard on: CPUs $hk; IRQs moved $moved, refused $refused (managed); kernel threads moved" \
      "$(wc -l < "$STATE/kthreads")"
    ;;
  off)
    if [ -f "$STATE/irq" ]; then
      while read -r n l; do echo "$l" > "/proc/irq/$n/smp_affinity_list" 2> /dev/null || true; done < "$STATE/irq"
      cat "$STATE/default_smp_affinity" > /proc/irq/default_smp_affinity
      cat "$STATE/wq_cpumask" > /sys/devices/virtual/workqueue/cpumask
      while read -r p old; do taskset -pc "${old:-$ONLINE}" "$p" > /dev/null 2>&1 || true; done < "$STATE/kthreads"
      [ ! -f "$STATE/irqbalance" ] || systemctl start irqbalance
    fi
    rm -f "$DROPIN"
    rmdir "$(dirname "$DROPIN")" 2> /dev/null || true
    systemctl daemon-reload
    for u in system.slice init.scope $(session_scopes); do systemctl set-property --runtime "$u" AllowedCPUs=; done
    rm -rf "$STATE"
    echo "cpu-guard off"
    ;;
  status) ;;
  *)
    echo "usage: $0 on [cpulist] | off | status"
    exit 2
    ;;
esac
if [ -f "$STATE/hk" ]; then
  hk=$(cat "$STATE/hk")
  outside=$(python3 -I -c '
import glob, sys
def cl(s):
    r = set()
    for p in filter(None, s.strip().split(",")):
        a, _, b = p.partition("-")
        r.update(range(int(a), int(b or a) + 1))
    return r
hk, n = cl(sys.argv[1]), 0
for f in glob.glob("/proc/irq/*/effective_affinity_list"):
    try:
        n += bool(cl(open(f).read()) - hk)
    except OSError:
        pass
print(n)' "$hk")
  echo "guard on: CPUs $hk; IRQs that can fire outside the set: $outside" \
    "(kernel-managed queues: quiet unless I/O starts on their CPUs)"
else
  echo "guard off"
fi
printf '%-22s %s\n' default_smp_affinity "$(cat /proc/irq/default_smp_affinity)" \
  wq_cpumask "$(cat /sys/devices/virtual/workqueue/cpumask)"
for u in system.slice init.scope $(session_scopes); do
  printf '%-22s %s\n' "$u" "$(systemctl show "$u" -p EffectiveCPUs --value)"
done
