# Standard GGUF (any llama.cpp app) — UNFINISHED

**Status: stopped early on 14 Dec 2026 by Mac's call.** Nothing here is published. The files are on the PC only and were not uploaded anywhere. The numbers below are what had been measured when the work stopped. The CPU speed table is incomplete.

These are plain GGUF files of Qwen4-35B-A3B. Stock llama.cpp (b12973) loads them, so any app built on it should too: LM Studio, Ollama, Unsloth Studio, Off Grid AI desktop, and Mac or phone apps. They are built from the upstream Q8_0, not from the phone pack's NVQ2 experts, because stock llama.cpp can't read NVQ2. They use the phone build's imatrix (`calib/qwen4-nord.imatrix`), which came from real chat and code traffic.

## Results (stock llama.cpp, ho60 held-out set)

Quality is `llama-perplexity --kl-divergence` against the full Q8_0, on the same ho60 held-out set (`calib/heldout/ho60.txt`, 76 chunks of 512) that the phone pack's 87.4% same-top figure came from. All runs are on the GPU, and they are compared only with GPU runs of the phone stand-in, because CPU runs of the same model read about 1.6 points lower.

| File | Size | Experts | Same-top | PPL | KLD | 99% KLD |
|---|---|---|---|---|---|---|
| **IQ3_XXS experts + Q8_0 dense** | 26.7 GB | 8 | **92.97%** | 2.217 | 0.110 | 2.06 |
| | | 4 | 85.50% | 2.708 | 0.377 | 4.93 |
| IQ2_S gate/up + IQ3_XXS down + Q8_0 | 25.4 GB | 8 | 91.45% | 2.286 | 0.156 | 3.00 |
| | | 4 | 83.78% | 2.863 | 0.451 | 5.69 |
| IQ2_S experts + Q8_0 dense | 24.7 GB | 8 | 90.70% | 2.304 | 0.178 | 3.26 |
| | | 4 | 83.17% | 2.944 | 0.480 | 5.70 |
| IQ2_S experts + Q4_K dense | 23.9 GB | 8 | 90.26% | 2.324 | 0.196 | 3.36 |
| | | 4 | 82.65% | 3.008 | 0.501 | 5.80 |
| *Phone pack stand-in (fq-r9)* | — | 8 | 90.46% | 2.177 | 0.196 | — |
| *Phone pack stand-in (fq-r9) = the 87.4%* | — | 4 | 87.42% | 2.457 | 0.321 | 3.60 |

Full Q8_0 PPL on ho60 is 2.167.

**Against the phone pack's 87.4%:**
- At stock default (8 experts), every GGUF beats it: IQ3_XXS by **+5.6 points**, the mix by +4.0, IQ2_S-Q8 by +3.3, and IQ2_S-Q4K by +2.8.
- Like for like (4 experts each), every GGUF loses: IQ3_XXS by **−1.9**, the mix by −3.6, IQ2_S-Q8 by −4.2, and IQ2_S-Q4K by −4.8. The phone's KL-distilled NVQ2 experts hold up better when routing is cut to 4.
- Like for like at 8 experts: IQ3_XXS 92.97% beats the phone stand-in's 90.46% by +2.5 points, and IQ2_S-Q8 roughly ties it.

A second check on the ho2 set (`calib/heldout2/ho2.txt`, same-top at 8 / 4 experts): IQ3_XXS 89.39 / 78.25, mix 87.01 / 75.86, IQ2_S-Q8 85.66 / 74.22, IQ2_S-Q4K 84.88 / 74.52. The phone stand-in got 83.57 / 78.00.

The coordinating session separately reported 82.0% vs 86.6% same-top for IQ2_S against the phone pack on a shared chunk. I didn't measure that run, so it isn't in the table.

## CPU speed (incomplete)

The CPU was a Ryzen 9 9950X, not a 5700G. It was limited to 8 physical cores (`taskset -c 0-7`, `-t 8`) and AVX2-only (only the haswell CPU backend), with no GPU. The PC was shared with other jobs, with load average 15–26, so treat these as rough. Each figure is `llama-server` decode tok/s averaged over 6 code prompts (256 tokens each, temperature 0).

| File | Experts | Code decode | Peak RSS (anon + mapped) |
|---|---|---|---|
| IQ3_XXS + Q8_0 | 8 | 13.3 and 14.3 (two runs) | 16.3 GB (2.2 + 14.1) |
| IQ3_XXS + Q8_0 + MTP draft | 8 | **17.2** (accepted 163 of 271 drafts on code1) | 19.0 GB |
| IQ3_XXS + Q8_0 | 4 | 15.2 | 15.6 GB |
| IQ2_S + Q4_K | 8 | 13.8 | 14.1 GB |
| IQ2_S + Q4_K + MTP draft | 8 | 17.0 | 16.9 GB |
| IQ2_S + Q4_K | 4 | 21.1 | 13.6 GB |
| IQ2_S + Q8_0 | 8 / 4 | 9.5 / 15.0 (noisy) | 14.4 GB |
| Mix | 8 / 4 | not valid (load 26) | 14.9 GB |

The cleaner `llama-bench` pp512/tg128 runs were stopped before they produced rows. Most of the file is the per-layer embedding table, which is mapped but rarely touched, so resident memory stays well under the file size. All four files fit comfortably in 32 GB.

Stock llama.cpp does use the MTP head, through `--spec-type draft-mtp`, and it adds about 25% on code. The head is the separate upstream file `mtp-Qwen4-35B-A3B-Q8_0.gguf`, not something packed into these GGUFs.

## Recommendation

- **Default: IQ3_XXS experts + Q8_0 dense, 8 experts** (26.7 GB). It has the best quality of anything measured, phone pack included, and with MTP it does about 17 tok/s on 8 CPU cores.
- **Small option: IQ2_S + Q4_K** (23.9 GB). It's the fastest at 4 experts and still beats 87.4% at 8 experts.
- Middle option: the mix (IQ2_S gate/up, IQ3_XXS down).

## Run it

```bash
llama-server -m qwen4-35b-a3b-IQ3_XXS-Q8.gguf -c 8192 -t 8 -ngl 0
# faster, lower quality: route to 4 experts
llama-server -m qwen4-35b-a3b-IQ3_XXS-Q8.gguf -c 8192 -t 8 -ngl 0 --override-kv qwen4exp.expert_used_count=int:4
# MTP speculative decoding
llama-server -m qwen4-35b-a3b-IQ3_XXS-Q8.gguf -c 8192 -t 8 -ngl 0 --spec-type draft-mtp -md mtp-Qwen4-35B-A3B-Q8_0.gguf -ngld 0
```

## Rebuild

The imatrix is the phone build's (see PIPELINE.md §2.1). The source is the upstream `Qwen4-35B-A3B-Q8_0.gguf`. The build script is `quant/gguf/build.sh NAME EXPERT_TYPE DENSE_TYPE [HC_TYPE]`:

```bash
llama-quantize --allow-requantize --imatrix calib/qwen4-nord.imatrix \
  --tensor-type ffn_gate_exps=iq3_xxs --tensor-type ffn_up_exps=iq3_xxs --tensor-type ffn_down_exps=iq3_xxs \
  --tensor-type per_layer_token_embd=iq4_nl --tensor-type hc_=q8_0 --tensor-type ffn_gate_inp=f16 \
  --tensor-type conv1d=bf16 --tensor-type ssm_beta_alpha=q8_0 --tensor-type indexer=q8_0 \
  --token-embedding-type q6_k --output-tensor-type q6_k \
  Qwen4-35B-A3B-Q8_0.gguf qwen4-35b-a3b-IQ3_XXS-Q8.gguf Q8_0 16
```

The other builds change only the expert types:
- IQ2_S: `iq2_s` for all three expert tensors.
- Mix: `iq2_s` for gate/up and `iq3_xxs` for down.
- Small option: also uses base `Q4_K` and `hc_=q5_k`.

To evaluate, run `quant/gguf/gguf-kld.sh MODEL NAME ho` (add `--override-kv qwen4exp.expert_used_count=int:4` for 4 experts). Speed: `quant/gguf/gguf-speed.sh`.

The files are at `/data/nord/gguf/qwen4-35b-a3b-{IQ3_XXS-Q8,IQ2_S-IQ3down-Q8,IQ2_S-Q8,IQ2_S-Q4K}.gguf`.

## Not done

- Clean `llama-bench` CPU numbers, and a run on a real 5700G.
- A GPU recheck of the phone stand-in at 4 experts. The 87.42% comes from an earlier GPU run.
- Any upload.
