# Bench on the realme: real upstream code prompt, conservative RAM, log exported for Quill.
# MemAvailable probed at only 4.4 GB (2026-12-22) with 7.9 GB zram. Resident estimate without
# hugepages: ~1.2 GB fixed + HOT*0.034 GB + ctx*28 KB. Ladder up only with ~1 GB headroom:
#   HOT=64 (needs ~4.6 GB avail) -> 96 (~5.7) -> 128 (~6.7) -> 160 (~7.8) -> 192 (~8.9)
# Run from the repo root after build.sh + fetch-pack.sh:  bash termux/bench.sh
# Overrides: HOT CTX TOPK NGEN PROMPT. Default TOPK=4 only (top-8 back-to-back cooks the phone).
set -u
cd "$(dirname "$0")/.."
ROOT="$PWD"
PACK="$HOME/qwen4-pack"
BIN="$ROOT/engine/nord/nord-termux"
HOT="${HOT:-64}"; CTX="${CTX:-8192}"; NGEN="${NGEN:-128}"
LOG="$HOME/qwen4-bench-$(date +%Y%m%d-%H%M%S).log"
# Real code prompt from upstream (token ids). Random ids would make MTP acceptance and
# router traffic meaningless vs upstream's code numbers. Absolute path: we cd into the pack.
PROMPT="${PROMPT:-$ROOT/phone/prof/p_code1.tok}"
[ -f "$PROMPT" ] || { echo "prompt file not found: $PROMPT (clone the fork, the zip kit lacks phone/prof)"; exit 1; }
# Preflight: never bench a partial pack. A reboot mid-download kills aria2 and leaves
# truncated files (plus .aria2 control files); mmap'ing those crashes or, worse, benches garbage.
[ -x "$BIN" ] || { echo "engine not built: $BIN (run bash termux/build.sh)"; exit 1; }
for f in trunk-slim.gguf qwen4-experts-nvq2-v3hi.nvq nvq-rank-chat.bin nord-mtp-h4s300.gguf \
         mtp2-exp-q2r.gguf router-e256.gguf d4-hc.gguf d-qkv-iq4.gguf dense-qkv.gguf \
         nord-draft-vocab.bin; do
  [ -s "$PACK/$f" ] || { echo "pack incomplete: $PACK/$f missing/empty - run bash termux/fetch-pack.sh"; exit 1; }
done
for c in "$PACK"/*.aria2; do
  [ -e "$c" ] && { echo "pack download unfinished ($c) - rerun bash termux/fetch-pack.sh, it resumes"; exit 1; }
done
AVAIL_KB=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
RESIDENT_KB=$(( 1200000 + HOT * 33730 + CTX * 28 ))
NEED_KB=$(( RESIDENT_KB + 1000000 ))
echo "MemAvailable $((AVAIL_KB/1024)) MB, estimated resident $((RESIDENT_KB/1024)) MB, with 1 GB headroom $((NEED_KB/1024)) MB (hot=$HOT ctx=$CTX)"
if [ "$AVAIL_KB" -lt "$RESIDENT_KB" ] && [ "${FORCE:-0}" != 1 ]; then
  echo "ABORT: MemAvailable below estimated resident - reboot / close apps, or lower HOT (FORCE=1 overrides)."
  exit 1
fi
[ "$AVAIL_KB" -lt "$NEED_KB" ] && echo "WARNING: under 1 GB headroom - LMKD/swap risk. Continuing."
{
  echo "== qwen4 bench $(date) hot=$HOT ctx=$CTX ngen=$NGEN prompt=$PROMPT =="
  grep -E "MemTotal|MemAvailable|SwapFree" /proc/meminfo
  for topk in ${TOPK:-4}; do
    echo "-- NORD_TOPK=$topk --"
    cd "$PACK" && NORD_TOPK=$topk NORD_COLDLAST=1 NORD_PREFILL_CPUS=4,5 \
      "$BIN" -m trunk-slim.gguf \
      --experts qwen4-experts-nvq2-v3hi.nvq --nvq-rank nvq-rank-chat.bin --nvq-hot "$HOT" \
      --mtp nord-mtp-h4s300.gguf --mtp-experts mtp2-exp-q2r.gguf \
      --dense router-e256.gguf,d4-hc.gguf,d-qkv-iq4.gguf,dense-qkv.gguf \
      --vocab nord-draft-vocab.bin --cpus 6,7,0,1,2,3 --batch 64 --ctx "$CTX" --stop 248046 \
      --prompt "$PROMPT" --bench "$NGEN" --sweep 0:10:1:0:0.9 2>&1
    echo "exit=$?"
    grep -E "MemAvailable|SwapFree" /proc/meminfo
  done
} | tee "$LOG"
echo "log saved to $LOG"
