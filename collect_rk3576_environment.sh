#!/usr/bin/env bash
set -u
OUT=${1:-results-v2.0/environment}
mkdir -p "$OUT"
run() {
  name=$1; shift
  "$@" >"$OUT/$name.stdout" 2>"$OUT/$name.stderr"
  rc=$?
  printf '%s\n' "$rc" >"$OUT/$name.exit"
}
run date date -Is
run uname uname -a
run lscpu lscpu
run cpuinfo cat /proc/cpuinfo
run meminfo cat /proc/meminfo
run free free -h
run release cat /etc/os-release
run load cat /proc/loadavg
run mounts df -h
run processes ps -eo pid,comm,pcpu,pmem,args --sort=-pcpu
if command -v clinfo >/dev/null 2>&1; then
  run clinfo clinfo
  run clinfo-list clinfo -l
else
  printf 'clinfo unavailable\n' >"$OUT/clinfo.stdout"
  printf '127\n' >"$OUT/clinfo.exit"
fi
find /sys/devices/system/cpu -maxdepth 4 -type f \( -name '*freq*' -o -name '*governor*' -o -name 'online' -o -name 'related_cpus' -o -name 'affected_cpus' \) -print -exec cat {} \; >"$OUT/cpu-sysfs.txt" 2>&1
find /sys/class/thermal -maxdepth 3 -type f -print -exec sh -c 'for f do case "$f" in */temp|*/type|*/mode|*/trip_point_*) cat "$f";; esac; done' sh {} + >"$OUT/thermal-sysfs.txt" 2>&1
find /sys/class/devfreq /sys/kernel/debug -maxdepth 4 -type f \( -iname '*gpu*' -o -iname '*busy*' -o -iname '*freq*' -o -iname '*mem*' \) -print 2>"$OUT/gpu-sysfs-errors.txt" >"$OUT/gpu-monitor-paths.txt"
if command -v clinfo >/dev/null 2>&1; then
  rg -n 'Device Name|Device Vendor|Device Version|Driver Version|OpenCL C Version|Max compute units|Max work group size|Max work item sizes|Global memory size|Max memory allocation|Local memory size|Local memory type|Host unified memory|Preferred vector width|Extensions' "$OUT/clinfo.stdout" >"$OUT/clinfo-key-fields.txt" || true
fi
sha256sum "$OUT"/* >"$OUT/SHA256SUMS" 2>/dev/null || true
printf 'Environment capture saved under %s\n' "$OUT"
