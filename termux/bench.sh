# First bench on the realme: conservative RAM (hot=96, ctx=8192), top-4 and top-8, log exported for Quill.
# MemAvailable probed at only 4.4 GB (2026-12-22) with 7.9 GB zram, so start low and ladder up:
#   HOT=96 bash termux/bench.sh ; HOT=128 ... ; HOT=160 ...  (watch swap/majflt in the log)
# Run from the repo root after build.sh + fetch-pack.sh. Overrides: CTX TOPK NGEN.
set -u
cd "$(dirname "$0")/.."
PACK="$HOME/qwen4-pack"
BIN="$PWD/engine/nord/nord-termux"
HOT="${HOT:-96}"; CTX="${CTX:-8192}"; NGEN="${NGEN:-128}"
LOG="$HOME/qwen4-bench-$(date +%Y%m%d-%H%M%S).log"
# prompt = token ids file; engine/chat has the tokenizer side, for a pure speed bench any ids work.
# Use a short repeated code-ish id sequence if no prompt file is given.
PROMPT="${PROMPT:-$HOME/qwen4-prompt.txt}"
[ -f "$PROMPT" ] || python3 -c "print(' '.join(str(1000+i%5000) for i in range(128)))" > "$PROMPT"
{
  echo "== qwen4 bench $(date) hot=$HOT ctx=$CTX ngen=$NGEN =="
  grep -E "MemTotal|MemAvailable" /proc/meminfo
  for topk in ${TOPK:-4 8}; do
    echo "-- NORD_TOPK=$topk --"
    cd "$PACK" && NORD_TOPK=$topk NORD_COLDLAST=1 NORD_PREFILL_CPUS=4,5 \
      "$BIN" -m trunk-slim.gguf \
      --experts qwen4-experts-nvq2-v3hi.nvq --nvq-rank nvq-rank-chat.bin --nvq-hot "$HOT" \
      --mtp nord-mtp-h4s300.gguf --mtp-experts mtp2-exp-q2r.gguf \
      --dense router-e256.gguf,d4-hc.gguf,d-qkv-iq4.gguf,dense-qkv.gguf \
      --vocab nord-draft-vocab.bin --cpus 6,7,0,1,2,3 --batch 64 --ctx "$CTX" --stop 248046 \
      --prompt "$PROMPT" --bench "$NGEN" --sweep 0:10:1:0:0.9 2>&1
    echo "exit=$?"
    grep -E "MemAvailable" /proc/meminfo
  done
} | tee "$LOG"
echo "log saved to $LOG"
