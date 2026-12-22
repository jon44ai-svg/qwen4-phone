# First realme 11 Pro+ bench — 2026-12-22 19:03–19:06 IST

Top-4, upstream code prompt `p_code1.tok` (251 tok), ngen 128, ctx 8192, Balanced/no root.
Tokens identical in all three runs; MTP acceptance 92% (99/108), 4.41 tok/pass in all.

| hot | arena | prefill tok/s | decode tok/s | majflt/tok | cold experts/tok | avail after prefill/decode |
|---|---|---|---|---|---|---|
| 64 | 3.53 GB | 11.62 | **5.06** | 1,015 | 124.57 | 2304 / 2180 MB |
| 128 | 5.69 GB | 6.24 | 4.17 | 3,100 | 43.20 | 1130 / 986 MB |
| 160 | 6.77 GB | 6.58 | 4.84 | 3,636 | 24.61 | 892 / 737 MB |

Load 15.8 / 18.4 / 20.8 s. pswpin 0 throughout (zram not swapping in, but SwapFree fell
during runs). Start MemAvailable: 4.65 GB (hot64, cold phone state), 6.38 / 7.14 GB after.

## Diagnosis: arena vs page-cache thrash, not compute, not MTP

- **MTP is healthy**: 92% acceptance, 4.41 tok/pass identical everywhere. Draft cost
  62.6 ms/call at hot64 vs 97.0/75.9 at hot128/160 — the draft model pages too.
- **Bigger arena backfires on this phone.** Cold experts fall 5× (124.6→24.6/tok) yet
  decode does not improve and prefill halves: major faults triple. The arena (normal
  pages, no hugepages/mlock without root) evicts the mmap'd trunk/dense/engram/MTP
  pages; every pass refaults them from flash. MemAvailable <1 GB at hot≥128 is the tell.
- **At hot64 the bottleneck is cold-expert flash traffic**: ~124.6 cold picks/tok ×
  0.843 MB ≈ 105 MB/tok upper bound ⇒ ~0.53 GB/s at 5.06 tok/s, in UFS range; page
  cache absorbs part. Prefill majflt 324k vs 1.02–1.09M at hot128/160.
- vs upstream Nord (root, hugepages, cooler, governor pinned): top-4 code 10.7–11.3
  tok/s at hot192; top-8 hot64 3.81/3.88, hot192 7.0–8.1. Jon's top-4 hot64 5.06 with
  no root/hugepages is consistent: the Nord's reserved hugepage pool never competes
  with page cache, ours does. Faster cores/flash are being spent on refaults.
- Thermal unknown (not recorded); runs were back-to-back ~1 min apart, order confounds
  hot128/160 slightly, but fault counts are too large to be thermal.

## Next ladder (implemented in termux/bench.sh, LADDER=1)

Warm repeat hot64 ×2, then hot32/48/80/96 (top-4, ngen128, code), then at best hot:
top-8, ngen256, short prompt (p_t3). Per-run MemAvailable guard (skip if
avail < resident+600 MB), battery %/temp recorded, 43 °C cooldown, 20 s between runs,
summary TSV. Est. 15–25 min plugged in. Hypotheses: optimum hot may be 48–80;
warm page cache may lift hot64 repeat; top-8 at best hot is the quality-relevant number
(upstream top-8 is the shipped config; top-4 quality drops materially per BENCHMARKS.md).

Levers after ladder: raise MemAvailable before bench (reboot, close apps, disable
battery optimisation for Termux), smaller ctx, `MADV_RANDOM`/readahead tuning for expert
file, mlock trunk, entropy-coded experts (see Betelgeuse/Pulsar note), adaptive top-k.
30 tok/s remains out of reach for this stack as-is; ~6–8 top-4 / ~5–6 top-8 is the
realistic near-term band if thrash is tamed.

## Ladder run 2026-12-22 20:05-20:18 IST (Jon logs)
- hot32 top4 code ngen128: prefill 11.67 decode 7.96, 91.3 majflt/tok, cold 201.8/tok
- hot48: 12.74/7.44, 43.1 majflt/tok; hot80: 10.36/6.94, 403/tok; hot64: 10.10/6.44 and 13.69/5.81; hot96 skipped (avail)
- best ngen256 hot32: prefill 13.88 decode 8.23, 7.3 majflt/tok, MTP 91%, 4.57 tok/pass
- top8 hot32: 10.22/5.69, cold 406/tok. Short prompt hot32 top4: 11.90/5.65, MTP acceptance 68% (vs 92% code), 2.06 tok/pass
- Verdict: smaller arena wins; next probe hot16/24 and cold-expert prefetch/residency, not bigger hot.

## Next: LADDER=2 (prepared 2026-12-22)
`git pull && bash termux/build.sh && LADDER=2 bash termux/bench.sh` (~12 min)
warm32, hot16, hot24, hot32-retest, hot32+NORD_MLOCK=1, hot32+NORD_KEEP_CACHE=1
(new env-gated A/B: skip gguf_release DONTNEED cache drop; default unchanged),
hot24 ctx4096 ngen256, hot24 short prompt. Engine already had cold-expert
MADV_WILLNEED prefetch, MADV_RANDOM on released mappings, optional anon mlock;
no other residency change was clearly safe without phone testing.
