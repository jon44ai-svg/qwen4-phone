# Termux probe for the realme 11 Pro+ (Dimensity 7050) qwen4-phone port. No root, no /tmp.
# Run:  bash termux/probe.sh        (writes ~/qwen4-probe.txt and prints it)
OUT="$HOME/qwen4-probe.txt"
{
  echo "== qwen4-phone termux probe $(date) =="
  echo "-- memory --"; grep -E "MemTotal|MemAvailable|SwapTotal|HugePages_Total|Hugepagesize" /proc/meminfo
  echo "-- storage free --"; df -h "$HOME" /storage/emulated/0 2>/dev/null
  echo "-- cpu features (cpu0) --"; grep -m1 Features /proc/cpuinfo
  echo "-- cpu parts --"; grep "CPU part" /proc/cpuinfo
  echo "-- cpufreq max --"
  for c in 0 1 2 3 4 5 6 7; do
    f="/sys/devices/system/cpu/cpu$c/cpufreq/cpuinfo_max_freq"
    [ -r "$f" ] && echo "cpu$c $(cat "$f")" || echo "cpu$c unreadable"
  done
  echo "-- affinity test (taskset cpu6) --"
  if command -v taskset >/dev/null 2>&1; then taskset -c 6 sh -c 'echo affinity-ok' 2>&1; else echo "no taskset"; fi
  echo "-- mlock limit --"; ulimit -l
  echo "-- tools --"
  for t in clang make python3 aria2c curl sha256sum; do
    command -v "$t" >/dev/null 2>&1 && echo "$t: $(command -v "$t")" || echo "$t: MISSING"
  done
  clang --version 2>/dev/null | head -1
  echo "-- thermal zones readable --"
  for z in /sys/class/thermal/thermal_zone*; do
    [ -r "$z/type" ] && echo "$z $(cat "$z/type" 2>/dev/null) $(cat "$z/temp" 2>/dev/null)"
  done | head -20
} | tee "$OUT"
echo "saved to $OUT"
