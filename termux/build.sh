# Build the nord engine natively in Termux (CPU-only, no root). Run from the repo root:
#   bash termux/build.sh            # mtune=cortex-a55 (upstream default)
#   MTUNE=cortex-a78 bash termux/build.sh
set -eu
cd "$(dirname "$0")/.."
for t in clang make; do
  command -v "$t" >/dev/null 2>&1 || { echo "installing $t..."; pkg install -y clang make; break; }
done
cd engine/nord
make nord-termux MTUNE="${MTUNE:-cortex-a55}"
ls -la nord-termux
echo "-- smoke: pool + kernels (no model needed) --"
POOLTEST=1 ./nord-termux --cpus 6,7,0,1,2,3
echo "KBENCH fmt12=Q8S fmt13=Q4S fmt11=NVQ2 (single thread, cpu6):"
for fmt in 12 13 11; do KBENCH=$fmt taskset -c 6 ./nord-termux --cpus 6 2>/dev/null || KBENCH=$fmt ./nord-termux --cpus 6; done
echo "build ok: engine/nord/nord-termux"
