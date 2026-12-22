# Bench on the realme: real upstream code prompt, conservative RAM, log exported for Quill.
# Run from repo root after build.sh + fetch-pack.sh:
#   bash termux/bench.sh                 # single run (HOT=64 TOPK=4 NGEN=128 default)
#   LADDER=1 bash termux/bench.sh        # full ladder, ~15-25 min, plugged in, case off
#   LADDER=2 bash termux/bench.sh        # hot16/24/32 + mlock/keep-cache/ctx4096 A/B, ~12 min
# Overrides: HOT CTX TOPK NGEN PROMPT FORCE=1 COOLDOWN=20
#
# 2026-12-22 measured (top-4, code prompt 251 tok, ngen 128): hot64 decode 5.06 tok/s
# BEAT hot128 (4.17) and hot160 (4.84) despite far more cold experts (124.6 vs 43.2/24.6
# per tok): the bigger arena evicts trunk/dense pages from page cache (majflt 1015 ->
# 3100/3636 per tok, MemAvailable 2180 -> 986/737 MB). Ladder therefore probes DOWN
# (32/48) and around 64 (80/96), repeats 64 warm, then top-8 / longer / short prompt
# at the best hot. See docs/REALME-BENCH-2026-12-22.md.
set -u
cd "$(dirname "$0")/.."
ROOT="$PWD"
PACK="$HOME/qwen4-pack"
BIN="$ROOT/engine/nord/nord-termux"
HOT="${HOT:-64}"; CTX="${CTX:-8192}"; NGEN="${NGEN:-128}"
COOLDOWN="${COOLDOWN:-20}"
LOG="$HOME/qwen4-bench-$(date +%Y%m%d-%H%M%S).log"
SUMMARY="$HOME/qwen4-bench-summary-$(date +%Y%m%d-%H%M%S).tsv"
PROMPT="${PROMPT:-$ROOT/phone/prof/p_code1.tok}"
SHORT_PROMPT="${SHORT_PROMPT:-$ROOT/phone/prof/p_t3.tok}"
[ -f "$PROMPT" ] || { echo "prompt file not found: $PROMPT"; exit 1; }
[ -x "$BIN" ] || { echo "engine not built: $BIN (run bash termux/build.sh)"; exit 1; }
for f in trunk-slim.gguf qwen4-experts-nvq2-v3hi.nvq nvq-rank-chat.bin nord-mtp-h4s300.gguf \
         mtp2-exp-q2r.gguf router-e256.gguf d4-hc.gguf d-qkv-iq4.gguf dense-qkv.gguf \
         nord-draft-vocab.bin; do
  [ -s "$PACK/$f" ] || { echo "pack incomplete: $PACK/$f missing/empty - run bash termux/fetch-pack.sh"; exit 1; }
done
for c in "$PACK"/*.aria2; do
  [ -e "$c" ] && { echo "pack download unfinished ($c) - rerun bash termux/fetch-pack.sh"; exit 1; }
done

avail_mb() { awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }
battery() {
  local t="" cap=""
  [ -r /sys/class/power_supply/battery/temp ] && t=$(cat /sys/class/power_supply/battery/temp 2>/dev/null)
  [ -r /sys/class/power_supply/battery/capacity ] && cap=$(cat /sys/class/power_supply/battery/capacity 2>/dev/null)
  if [ -n "$t" ]; then awk -v t="$t" -v c="$cap" 'BEGIN{printf "battery %s%% temp %.1fC", c, t/10}';
  elif command -v termux-battery-status >/dev/null 2>&1; then termux-battery-status 2>/dev/null | tr -d '\n' | cut -c1-160;
  else echo "battery n/a"; fi
}
temp_c() {
  [ -r /sys/class/power_supply/battery/temp ] || { echo 0; return; }
  awk '{printf "%d", $1/10}' /sys/class/power_supply/battery/temp 2>/dev/null || echo 0
}
# Resident estimate calibrated 2026-12-22: arena hot*33.7MB + ~1.7GB fixed/ctx/MTP.
resident_mb() { echo $(( 1700 + $1 * 34 + CTX / 36 )); }

run_one() { # hot topk ngen prompt label
  local hot="$1" topk="$2" ngen="$3" prompt="$4" label="$5"
  local avail need out decode prefill
  avail=$(avail_mb); need=$(( $(resident_mb "$hot") + 600 ))
  echo "== $label hot=$hot topk=$topk ngen=$ngen prompt=$(basename "$prompt") $(date +%H:%M:%S) avail=${avail}MB need~${need}MB $(battery) ==" | tee -a "$LOG"
  if [ "$avail" -lt "$need" ] && [ "${FORCE:-0}" != 1 ]; then
    echo "SKIP $label: MemAvailable ${avail}MB < resident+600MB (${need}MB). Close apps/reboot or FORCE=1." | tee -a "$LOG"
    printf "%s\t%s\t%s\t%s\tSKIP-avail-%sMB\n" "$label" "$hot" "$topk" "$ngen" "$avail" >> "$SUMMARY"
    return 1
  fi
  if [ "$(temp_c)" -ge 43 ]; then echo "hot battery, cooling 60s..." | tee -a "$LOG"; sleep 60; fi
  out="$HOME/.qwen4-bench-last.txt"
  ( cd "$PACK" && env NORD_TOPK=$topk NORD_COLDLAST=1 NORD_PREFILL_CPUS=4,5 ${RUN_ENV:-} \
      "$BIN" -m trunk-slim.gguf \
      --experts qwen4-experts-nvq2-v3hi.nvq --nvq-rank nvq-rank-chat.bin --nvq-hot "$hot" \
      --mtp nord-mtp-h4s300.gguf --mtp-experts mtp2-exp-q2r.gguf \
      --dense router-e256.gguf,d4-hc.gguf,d-qkv-iq4.gguf,dense-qkv.gguf \
      --vocab nord-draft-vocab.bin --cpus 6,7,0,1,2,3 --batch 64 --ctx "${RUN_CTX:-$CTX}" --stop 248046 \
      --prompt "$prompt" --bench "$ngen" --sweep 0:10:1:0:0.9 ) > "$out" 2>&1
  local rc=$?
  cat "$out" >> "$LOG"; grep -E "prefill|tok in|exit" "$out" || tail -5 "$out"
  echo "exit=$rc avail_after=$(avail_mb)MB $(battery)" | tee -a "$LOG"
  prefill=$(sed -n 's/.*prefill [0-9.]*s (\([0-9.]*\) tok\/s.*/\1/p' "$out" | head -1)
  decode=$(sed -n 's/.*tok in [0-9.]*s = \([0-9.]*\) tok\/s.*/\1/p' "$out" | head -1)
  printf "%s\t%s\t%s\t%s\tprefill=%s decode=%s exit=%s avail_after=%sMB\n" \
    "$label" "$hot" "$topk" "$ngen" "${prefill:-?}" "${decode:-?}" "$rc" "$(avail_mb)" >> "$SUMMARY"
  LAST_DECODE="${decode:-0}"
  sleep "$COOLDOWN"
  [ "$rc" = 0 ]
}

: > "$LOG"; : > "$SUMMARY"
echo "qwen4 bench $(date) ctx=$CTX log=$LOG summary=$SUMMARY" | tee -a "$LOG"
grep -E "MemTotal|MemAvailable|SwapFree" /proc/meminfo | tee -a "$LOG"

if [ "${LADDER:-0}" = 2 ]; then
  # 2026-12-22 ladder: hot32 best (7.96, ngen256 8.23), smaller arena wins.
  # Probe below 32, retest 32, then residency A/Bs at 32. Same guards.
  run_one 32 4 128 "$PROMPT" "warm32" || true
  run_one 16 4 128 "$PROMPT" "hot16" || true
  run_one 24 4 128 "$PROMPT" "hot24" || true
  run_one 32 4 128 "$PROMPT" "hot32-retest" || true
  RUN_ENV="NORD_MLOCK=1" run_one 32 4 128 "$PROMPT" "hot32-mlock" || true
  RUN_ENV="NORD_KEEP_CACHE=1" run_one 32 4 128 "$PROMPT" "hot32-keepcache" || true
  RUN_CTX=4096 run_one 24 4 256 "$PROMPT" "hot24-ctx4k-ngen256" || true
  run_one 24 4 128 "$SHORT_PROMPT" "hot24-shortprompt" || true
elif [ "${LADDER:-0}" = 1 ]; then
  best_hot=64; best_decode=0
  # warm repeat of the known-best first (page cache), then probe down/around
  for spec in "64 warm64a" "64 warm64b" "32 hot32" "48 hot48" "80 hot80" "96 hot96"; do
    set -- $spec
    if run_one "$1" 4 128 "$PROMPT" "$2"; then
      better=$(awk -v a="$LAST_DECODE" -v b="$best_decode" 'BEGIN{print (a>b)?1:0}')
      [ "$better" = 1 ] && { best_decode="$LAST_DECODE"; best_hot="$1"; }
    fi
  done
  echo "BEST hot=$best_hot decode=$best_decode tok/s (top-4 code ngen128)" | tee -a "$LOG"
  run_one "$best_hot" 8 128 "$PROMPT" "best-top8" || true
  run_one "$best_hot" 4 256 "$PROMPT" "best-ngen256" || true
  [ -f "$SHORT_PROMPT" ] && run_one "$best_hot" 4 128 "$SHORT_PROMPT" "best-shortprompt" || true
else
  for topk in ${TOPK:-4}; do run_one "$HOT" "$topk" "$NGEN" "$PROMPT" "single" || true; done
fi
echo "--- summary ---"; cat "$SUMMARY" | tee -a "$LOG"
echo "log saved to $LOG ; summary $SUMMARY"
