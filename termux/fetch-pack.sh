# Download the ~24.5 GB model pack into ~/qwen4-pack (resumable, sha256-checked).
# Needs ~30 GB free. Skips the vision files (mmproj/vocab/helper) for the text-only first run.
# Run from the repo root:  bash termux/fetch-pack.sh
set -eu
cd "$(dirname "$0")/.."
DEST="$HOME/qwen4-pack"; mkdir -p "$DEST"
command -v python3 >/dev/null 2>&1 || pkg install -y python
command -v aria2c >/dev/null 2>&1 || pkg install -y aria2
URL=$(python3 -c "import json;print(json.load(open('pack/manifest.json'))['url'])")
python3 - "$DEST" <<'PY'
import json, sys
man = json.load(open('pack/manifest.json'))
skip = {'mmproj-qwen4.gguf', 'vocab-qwen4.gguf', 'nordvis-android'}
with open(sys.argv[1] + '/SHA256SUMS', 'w') as f:
    for x in man['sha256']:
        if x['name'] not in skip:
            f.write(f"{x['sha256']}  {x['name']}\n")
PY
cd "$DEST"
while read -r sum name; do
  if [ -f "$name" ] && echo "$sum  $name" | sha256sum -c --quiet 2>/dev/null; then echo "ok   $name"; continue; fi
  echo "get  $name"
  aria2c -x 8 -s 8 -c --file-allocation=none -o "$name" "$URL/$name"
done < SHA256SUMS
sha256sum -c SHA256SUMS
echo "pack ready in $DEST"
