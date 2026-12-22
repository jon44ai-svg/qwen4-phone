# Audit/port: qwen4-phone on realme 11 Pro+ (Dimensity 7050), Termux, no root

Date: 2026-12-22. Upstream: off-grid-ai/qwen4-phone @ 1dab7b5 (main). Branch: `port/realme-7050-termux`.
Goal context: owner wants a Qwen4 variant at 30+ tok/s decode on this phone. This port is step 1
(get the best existing phone stack running); it is not by itself a 30 tok/s solution.

## Device vs upstream test phone

| | OnePlus Nord (upstream) | realme 11 Pro+ (this port) |
|---|---|---|
| SoC | Snapdragon 765G: 2×A76 (2.4/2.2 GHz) + 6×A55 1.8 | Dimensity 7050: 2×A78 2.6 (cpu6-7) + 6×A55 2.0 (cpu0-5) |
| RAM | 12 GB LPDDR4X, 17.06 GB/s peak | 12 GB LPDDR4X, ~17.1 GB/s peak (MemTotal 11,829,296 kB) |
| Storage | UFS 2.1, 827 MB/s probed | UFS 3.1, read speed unprobed |
| ISA | armv8.2 dotprod+fp16 | asimddp confirmed, fp16 yes, **no FEAT_I8MM** |
| GPU/DSP | Adreno/Hexagon tried, lost to CPU | Mali-G68: already measured slower than CPU for llama.cpp; unused |
| Root | yes (LineageOS, custom kernel, 8×1 GB hugepages, cooler) | **no** — Termux only, stock realme UI |

Same memory bandwidth, somewhat faster cores, faster flash, no root/hugepages/cooler.
Upstream numbers (code): 7.7–8.8 tok/s top-8, 10.7–11.3 top-4. Port estimate: **~9–11 top-8,
~11–15 top-4 burst**, less sustained (thermal, no governor control). To verify on device.

## What actually needs root (audit of engine/nord + phone/)

- **Hugepages**: optional. `arena_init` (model.c) tries 1 GB hugetlb pages, falls back to a
  normal anonymous mmap + `MADV_HUGEPAGE`. No hugepages on stock realme UI → normal pages,
  some TLB cost. Not a blocker.
- **mlock**: optional, only with `NORD_MLOCK=1`; failures are ignored per-mapping. Termux
  `ulimit -l` is usually small; leave it off for the first run.
- **CPU affinity**: `sched_setaffinity` in pool.c is unprivileged, but Android cpusets may
  restrict which cores a Termux process can pin to. probe.sh tests `taskset -c 6`.
  `cpu_isolated()` reads `/sys/.../isolate` (Qualcomm core_ctl); absent on MediaTek → returns 0, fine.
- **phone/tune.sh** (governor=performance, swappiness, DDR devfreq, core_ctl): root-only,
  Qualcomm paths. Skipped entirely in the Termux port. Cost: clocks/governor under Android
  control, thermal throttling sooner. Mitigation: plugged in, case off, screen off, cool start.
- **GPU/DSP glue**: `gpuglue.c`/`dspglue.c` compile to no-ops without `-DNORD_GPU`.
  The Termux target drops `-DNORD_GPU`, `gpuoff.c` and the OpenCL headers.
- **Kernels**: SDOT (`vdotq`) + fp16 convert intrinsics; need `-march=armv8.2-a+dotprod+fp16`.
  No i8mm anywhere in the CPU path — matches the 7050 exactly.
- **Pack**: ~24.5 GB download, sha256 manifest; text-only subset skips vision files
  (mmproj/vocab/nordvis, ~0.7 GB). Needs ~30 GB free. Engram table is inside trunk-slim.gguf
  and demand-paged; hot experts are copied into the arena.
- **RAM budget**: manifest `fixed_gb=4.96` was calibrated on the Nord (pack fixed part +
  Android). realme UI is heavier and MemAvailable on this phone is unprobed, so the first
  bench uses `--nvq-hot 160 --ctx 8192` (≈5.4 GB experts + 0.23 GB ctx + fixed) instead of
  mkargs' default hot=192/ctx=23552. Raise hot to 192/200 only after a clean run.
  Android's phantom-process killer / LMKD may kill a ~8 GB Termux process; keep Termux
  foreground, disable battery optimization for Termux, close other apps.

## Port changes in this branch

- `devices/realme-11proplus.yaml` — device profile from owner's Termux output.
  `phone/mkargs.py` on it yields `--cpus 6,7,0,1,2,3`, `NORD_PREFILL_CPUS=4,5` (correct topology).
- `engine/nord/Makefile`: `nord-termux` target (clang, CPU-only, `MTUNE` overridable).
- `termux/probe.sh` — no-root probe (memory, storage, ISA, affinity, mlock limit, thermals).
- `termux/build.sh` — native Termux build + POOLTEST/KBENCH smoke (no model needed).
- `termux/fetch-pack.sh` — aria2 resumable pack download, sha256-checked, vision skipped.
- `termux/bench.sh` — top-4/top-8 bench, conservative RAM, timestamped log for export.
- All scripts: run with `bash script.sh`, temp files under `~/` (this Termux has no `/tmp`,
  no `/usr/bin/env`).

Verified here (VM): host build `make nord-host` compiles clean (warnings only);
POOLTEST/KBENCH run; mkargs output checked; shell syntax checked.
Not verified: aarch64 compile (no NDK/sysroot on the VM — first compile is on the phone),
affinity permission, MemAvailable headroom, thermal behavior, any tok/s number.

## Run order on the phone

```bash
cd ~/qwen4-phone
bash termux/probe.sh        # send ~/qwen4-probe.txt back before the 24 GB download
bash termux/build.sh        # ~1-2 min; smoke numbers at the end
bash termux/fetch-pack.sh   # ~24 GB, resumable; only if probe shows >=30 GB free
bash termux/bench.sh        # top-4 then top-8, 128 tokens; log in ~/qwen4-bench-*.log
```

## Path from here to 30 tok/s (summary)

Port alone: ~11–15. Remaining levers, in order: fast-unpack dense-trunk format (dense is
~40% of pass time, engine is unpack-bound), adaptive top-k (2/4/8 by router confidence) with
MTP retrained for it, layer pruning 40→32–36 + expert-pool REAP prune for cache residency,
acceptance 3.6→4.5+ tokens/pass. Stacked, ~30 burst on code is plausible; sustained chat
needs a distilled derivative or faster hardware (LPDDR5X+i8mm).
