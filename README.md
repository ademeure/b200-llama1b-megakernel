# B200 Pure-SASS Decode Megakernels — Llama-3.2-1B & GPT-2 (124M / XL 1.5B)

Standalone runtime, **`RESULTS.md`-comparable benchmark & FP64 numerical fidelity suite**, and **minimalist interactive chat/completion CLI** for **7 hand-written single-block pure-SASS persistent decode megakernels** on a **Dual-Die Single-GPU (1× NVIDIA B200)** — **0 spills, 0 stack, and 0 skipped escapes** on every F8C12 kernel:

| Model | Engine | Cubin | `sm_100a` SASS Insns (Active / ELF) | Bits/Weight | Architecture | Highlight (1× B200) |
|---|---|---|---:|---:|---|---|
| **Llama-3.2-1B** | `bf16` | `kernels/bf16.cubin` | **1,629** / 1,645 | 16.00 | N=2 Megatron-TP | **3,018.7 tok/s** (331.3 µs, **7.46 TB/s** raw) |
| **Llama-3.2-1B** | `f8c12` | `kernels/f8c12.cubin` | **2,024** / 2,040 | 12.02 | N=2 Megatron-TP + F8C12 | **3,779.0 tok/s** (264.6 µs, **9.34 TB/s** eq. / **7.02 TB/s** raw) |
| **GPT-2 XL (1.5B)** | `bf16` | `kernels/gpt2_xl_bf16.cubin` | **2,760** / 2,775 | 16.00 | N=2 Megatron-TP (`832/768`, `cl=4`, `pf=1024`) | **2,068.7 tok/s** `c32_s16` (**6.434 TB/s** eq. / **6.330 TB/s** NCU) |
| **GPT-2 XL (1.5B)** | `f8c12` | `kernels/gpt2_xl_f8c12.cubin` | **3,268** / 3,283 | 12.02 | N=2 TP + F8C12 + adaptive `pf=1024/1` (`cl=4`) | **2,155.1 tok/s** `c32_s16` (**6.702 TB/s** eq. / **4.999 TB/s** NCU) |
| **GPT-2 (124M)** | `bf16` | `kernels/gpt2_124m_bf16.cubin` | **2,262** / 2,277 | 16.00 | 2-Die PP, 3-Tier Zero-DRAM Layers (`cl=2`) | **9,010.4 tok/s** `c32_s16` (`110.98 µs`, **2.226 TB/s** eq.) |
| **GPT-2 (124M)** | `lm_f8` | `kernels/gpt2_124m_lm_f8.cubin` | **2,585** / 2,600 | 14.76 | 2-Die PP, Selective LM-Only F8C12 (`cl=2`) | **8,983.9 tok/s** `c32_s16` (**−21.5%** DRAM vs `bf16`) |
| **GPT-2 (124M)** | `f8c12` | `kernels/gpt2_124m_f8c12.cubin` | **2,874** / 2,889 | 12.02 | 2-Die PP, Policy L `p_tier=21` + `cap=56` (`cl=2`) | **10,036.7 tok/s** `c32_s16` (`99.63 µs`, **−47.2%** DRAM) |

*(*Paired `8×3` `RESULTS.md` study numbers below are from the earlier baseline build; latest promoted `cl=4` / `cl=2` same-GPU `5w+10t` sweeps, `chat.py --verify`, and single-pass NCU profiles on **Dual-Die Single-GPU (1× NVIDIA B200)** are in the NCU and Multi-Context Scaling sections below.)*

No custom toolchain install is required to run: `runtime.py` and `gpt2_runtime.py` load the pre-compiled `sm_100a` `.cubin`s directly via `libcuda.so.1`, place die-0/die-1 weights and KV caches onto the B200's two hardware locality domains (`CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN`), and discover per-SM die ownership via PTX 9.5 `%locality_domain_id` (with automatic 32 MiB pointer-chase fallback on CUDA 13.4).

---

## Verified 1× NVIDIA B200 Results (`RESULTS.md` Protocol)

Follows [`msaroufim/megakernels-vs-cuda-graphs`](https://github.com/msaroufim/megakernels-vs-cuda-graphs/blob/main/llama/docs/RESULTS.md) identically:
- **Workload:** Batch 1, 32 input tokens (`add_special_tokens=True`, no chat template), 128 outputs (`eos_stopping=False`). First output token comes from the independent HF fixture; **127 dependent decode steps** are timed. All arms share the exact same HF BF16 prefix KV, initial token, argmax selection, and tied embedding. Prefill, packing, compilation, and prefix resets are excluded; required barriers, argmax, embedding, and position updates are timed.
- **KV capacity:** **16,384** for Llama-3.2-1B; **1,024** (learned `wpe` limit) for GPT-2 / GPT-2 XL.
- **Protocol:** All **8 frozen validation prompts** (`llama1b-prompt-suite-v1`, SHA256 `b890e9f8...`) × **3 fresh paired processes** × **5 warmups + 10 timed sequences per arm** (240 timed 127-step rollouts per arm) in balanced interleaved order on the same **Dual-Die Single-GPU (1× NVIDIA B200)** (driver `620.70.10`).
- **Numerical Fidelity:** Reference is HF FP32 eager (`allow_tf32=False`, `allow_bf16_reduced_precision_reduction=False`, `float32_matmul_precision='highest'`); native HF BF16 calibrates acceptance. **Lower is better; PASS requires paired-prompt 95% bootstrap upper bound ≤ 0.**

---

### 1. Llama-3.2-1B (`2,470,928,384` BF16 B, 74/74 SMs per Die)

Baselines: exact unmodified [`msaroufim` Graphs + PDL](baseline_msaroufim/) (`2ff7b2f7`, Blackwell `-DUSE_NATIVE_BF16_FMA=1` + PDL), original [Hazy Research Megakernel v1](https://github.com/HazyResearch/Megakernels/tree/7309cec801537b61fea3b50d7dfe454a6cde578e) (`7309cec8`, `GPU=B200`), and newer [Hazy Research MegaKittens v2](https://github.com/HazyResearch/Megakernels/tree/mk-v2-llama) (`mk-v2-llama`, `ebf5bc0b`, May 2026).

#### Throughput & Binary Size (8 Validation Prompts × 3 Fresh Processes, 1× B200)

| Arm | `sm_100a` SASS Insns | µs/step | tok/s | Eff HBM3e TB/s | Raw HBM3e TB/s | Fidelity (4/4 Gates) |
|---|---:|---:|---:|---:|---:|---|
| `hazy_v1` (`7309cec8`, `GPU=B200`) | 15,616 | 618.03 | 1,618.0 | 4.00 | 4.00 | FAIL (0/4) |
| `hazy_v2` (`mk-v2-llama`, MegaKittens) | 13,136 | 558.74 | 1,789.7 | 4.42 | 4.42 | FAIL (0/4) |
| `cuda_graph` (`msaroufim` Graphs+PDL, native BF16 FMA) | — (81 kernels) | 532.53 | 1,877.8 | 4.64 | 4.64 | PASS (4/4) |
| **`bf16` (Uncompressed Pure-SASS, 16.0 bpw)** | **1,629** (1,645 ELF) | **331.27** | **3,018.7** | **7.46** | **7.46** | **PASS (4/4)** |
| **`f8c12` (100%-Lossless Pure-SASS, 12.02 bpw)** | **2,024** (2,040 ELF) | **264.62** | **3,779.0** | **9.34** | **7.02** | **PASS (4/4)** |

*(`cuobjdump -sass` instruction counts: `bf16.cubin` has 1,629 active instructions + 16 trailing post-`EXIT` ELF alignment slots = 1,645; `f8c12.cubin` has 2,024 active + 16 trailing = 2,040; Hazy v1 compiles to 15,616 on CUDA 12.8 nvcc / 15,120 on CUDA 13.4 nvcc / 13,608 on `sm_90a` Hopper.)*

#### Hierarchical Prompt/Process Throughput Ratios (95% Bootstrap CI)

| Comparison | Geometric Mean Speedup | 95% CI | Accuracy-Matched Win? |
|---|---:|---:|---|
| **`bf16` vs `msaroufim` Graphs+PDL** | **1.608×** (+60.75%) | `[1.607×, 1.608×]` | **Yes** (both pass 4/4) |
| **`f8c12` vs `msaroufim` Graphs+PDL** | **2.012×** (+101.24%) | `[2.011×, 2.014×]` | **Yes** (both pass 4/4) |
| **`bf16` vs `hazy_v1` (B200)** | **1.866×** (+86.56%) | `[1.865×, 1.867×]` | `bf16` passes 4/4; `hazy_v1` fails |
| **`f8c12` vs `hazy_v1` (B200)** | **2.336×** (+133.56%) | `[2.333×, 2.337×]` | `f8c12` passes 4/4; `hazy_v1` fails |
| **`bf16` vs `hazy_v2` (MegaKittens)** | **1.687×** (+68.66%) | `[1.685×, 1.688×]` | `bf16` passes 4/4; `hazy_v2` fails |
| **`f8c12` vs `hazy_v2` (MegaKittens)** | **2.111×** (+111.15%) | `[2.109×, 2.114×]` | `f8c12` passes 4/4; `hazy_v2` fails |
| **`f8c12` vs `bf16`** | **1.252×** (+25.19%) | `[1.251×, 1.252×]` | **Yes** (both pass 4/4) |

#### Numerical Fidelity (Error Minus Native HF BF16 Error)

| Metric (Error − Native HF BF16 Error) | `cuda_graph` | `hazy_v1` | `hazy_v2` | `bf16` | `f8c12` |
|---|---:|---:|---:|---:|---:|
| Canonical KL (127 steps) | −0.000253 (PASS) | −0.000023 (FAIL) | +0.000138 (FAIL) | **−0.000252 (PASS)** | **−0.000253 (PASS)** |
| Canonical Abs NLL (127 steps) | −0.005876 (PASS) | −0.000681 (FAIL) | +0.000858 (FAIL) | **−0.005857 (PASS)** | **−0.005731 (PASS)** |
| Actual Timed Final KL | −0.000090 (PASS) | −0.000013 (FAIL) | +0.000037 (FAIL) | **−0.000183 (PASS)** | **−0.000209 (PASS)** |
| Actual Timed Final Abs NLL | −0.002530 (PASS) | −0.000191 (FAIL) | +0.000011 (FAIL) | **−0.005410 (PASS)** | **−0.006185 (PASS)** |

*(Both `bf16` and `f8c12` keep FP32 TMEM/register accumulators, FP32 RMSNorm/SiLU/softmax, and FP32 output logits — reducing KL divergence vs FP32 by ~4× compared to native HF BF16 and halving realized final-step error relative to `msaroufim` Graphs+PDL.)*

---

### 2. GPT-2 XL 1.5B (`3,109,990,400` BF16 B — Baseline Pre-Pass-8F `cl=2` Paired Study)

Original `openai-community/gpt2-xl` (48L, H=1600, FFN=6400, 25Q/25KV MHA, `hd=64`, tied `wte` padded `50,257 → 50,272`, learned `wpe` `max_ctx=1024`, deferred-scalar 1-pass FP32 LayerNorm, `gelu_new` via `MUFU.TANH`, Local-First `832/768` N=2 Megatron-TP with **0.00% HBM padding**). The 8×3 paired study below was measured on the baseline `cl=2` build (2,765 / 3,159 active insns); the promoted Pass 10D `cl=4` Static-W14 build (2,759 / 3,182 active insns) is profiled in the NCU & Multi-Context sections below.

#### Throughput & Binary Size (8 Validation Prompts × 3 Fresh Processes, 1× B200)

| Arm | `sm_100a` SASS Insns | µs/step | tok/s | Equiv. Raw TB/s | Packed Raw TB/s | Fidelity (4/4 Gates) |
|---|---:|---:|---:|---:|---:|---|
| `cuda_graph` (BF16 CUDA Graph, SDPA) | — | 7,440.66 | 134.4 | 0.418 | 0.418 | PASS (4/4) |
| **`bf16` (Uncompressed Pure-SASS, 16.0 bpw)** | **2,765** (2,781 ELF) | **504.41** | **1,982.5** | **6.166** | **6.166** | **PASS (4/4)** |
| **`f8c12` (100%-Lossless Pure-SASS, 12.02 bpw)** | **3,159** (3,175 ELF) | **498.26** | **2,007.0** | **6.242** | **4.691** | **PASS (4/4)** |

#### Hierarchical Prompt/Process Throughput Ratios (95% Bootstrap CI)

| Comparison | Geometric Mean Speedup | 95% CI | Accuracy-Matched Win? |
|---|---:|---:|---|
| **`bf16` vs `cuda_graph`** | **14.751×** (+1,375.13%) | `[14.748×, 14.755×]` | **Yes** (both pass 4/4) |
| **`f8c12` vs `cuda_graph`** | **14.933×** (+1,393.34%) | `[14.932×, 14.935×]` | **Yes** (both pass 4/4) |
| **`f8c12` vs `bf16`** | **1.012×** (+1.23%) | `[1.012×, 1.013×]` | **Yes** (bit-exact 4/4) |

#### Numerical Fidelity (Error Minus Native HF BF16 Error)

| Metric (Error − Native HF BF16 Error) | `cuda_graph` | `bf16` | `f8c12` |
|---|---:|---:|---:|
| Canonical KL (127 steps) | −0.000063 (PASS) | **−0.000114 (PASS)** | **−0.000114 (PASS)** |
| Canonical Abs NLL (127 steps) | −0.001348 (PASS) | **−0.004578 (PASS)** | **−0.004578 (PASS)** |
| Actual Timed Final KL | −0.000052 (PASS) | **−0.000063 (PASS)** | **−0.000063 (PASS)** |
| Actual Timed Final Abs NLL | −0.002903 (PASS) | **−0.003279 (PASS)** | **−0.003279 (PASS)** |

*(Note: `bf16` and `f8c12` are 100% bit-exact to all 6 decimal places across every prompt and metric; `gpt2_xl_f8c12` runs slightly faster than `gpt2_xl_bf16` while reading 24.8% fewer weight bytes from HBM3e — `2,337.32 MB` vs `3,109.99 MB`.)*

---

### 3. GPT-2 124M (`247,087,104` BF16 B — Baseline Pre-Pass-8F–8P Paired Study)

Original `openai-community/gpt2` (12L, H=768, FFN=3072, 12Q/12KV MHA, `hd=64`, tied `wte` padded `50,257 → 50,272`, learned `wpe` `max_ctx=1024`). Because all 12 layers total only `169.87 MB` BF16 (and the entire model compresses to `185.73 MB` under F8C12), these kernels switch from N=2 Megatron-TP to **2-Die Pipeline Parallelism** (Die 0 = L0..5 + LM half 0, Die 1 = L6..11 + LM half 1, `ZERO` TMA, `ZERO` W13 engine, `ZERO` cross-die AllReduces) and pin weights across TMEM / SMEM / RF / persisting L2. The 8×3 paired study below was measured on the baseline `cl=1` build (1,986 / 2,299 / 2,365 active insns); the promoted Pass 9 `cl=2` cooperative-W15 `bf16` / `lm_f8` and `cl=1` `f8c12` builds (2,261 / 2,570 / 2,492 active insns) are profiled in the NCU & Multi-Context sections below.

#### Throughput & Binary Size (8 Validation Prompts × 3 Fresh Processes, 1× B200)

| Arm | `sm_100a` SASS Insns | µs/step | tok/s | Equiv. Raw TB/s | Packed Raw TB/s | Fidelity (4/4 Gates) |
|---|---:|---:|---:|---:|---:|---|
| `cuda_graph` (BF16 CUDA Graph, SDPA) | — | 1,710.57 | 584.6 | 0.144 | 0.144 | FAIL (0/4) |
| `bf16` (3-Tier Zero-DRAM Layers, 16.0 bpw) | **1,986** (2,002 ELF) | 145.76 | 6,860.8 | 1.695 | 1.695 | 3/4 PASS (bit-exact)* |
| **`lm_f8` (Selective LM-Only F8C12, 14.76 bpw)** | **2,299** (2,315 ELF) | **135.95** | **7,355.8** | **1.818** | **1.676** | **3/4 PASS (bit-exact)*** |
| `f8c12` (4-Tier Zero-DRAM Entire Model, 12.03 bpw) | **2,365** (2,381 ELF) | 150.75 | 6,633.3 | 1.639 | 1.232 | 3/4 PASS (bit-exact)* |

#### Hierarchical Prompt/Process Throughput Ratios (95% Bootstrap CI)

| Comparison | Geometric Mean Speedup | 95% CI | Notes |
|---|---:|---:|---|
| **`bf16` vs `cuda_graph`** | **11.736×** (+1,073.58%) | `[11.733×, 11.739×]` | `bf16` 3/4 PASS; `cuda_graph` 0/4 |
| **`lm_f8` vs `cuda_graph`** | **12.583×** (+1,158.26%) | `[12.580×, 12.585×]` | `lm_f8` 3/4 PASS; `cuda_graph` 0/4 |
| **`f8c12` vs `cuda_graph`** | **11.347×** (+1,034.67%) | `[11.345×, 11.348×]` | `f8c12` 3/4 PASS; `cuda_graph` 0/4 |
| **`lm_f8` vs `bf16`** | **1.072×** (+7.21%) | `[1.072×, 1.072×]` | Bit-exact parity |
| **`f8c12` vs `bf16`** | **0.967×** (−3.32%) | `[0.967×, 0.967×]` | Bit-exact parity; −60.4% DRAM reads |

#### Numerical Fidelity (Error Minus Native HF BF16 Error)

| Metric (Error − Native HF BF16 Error) | `cuda_graph` | `bf16` | `lm_f8` | `f8c12` |
|---|---:|---:|---:|---:|
| Canonical KL (127 steps) | −0.000126 (FAIL) | **−0.004313 (PASS)** | **−0.004313 (PASS)** | **−0.004313 (PASS)** |
| Canonical Abs NLL (127 steps) | −0.001094 (FAIL) | **−0.013920 (PASS)** | **−0.013920 (PASS)** | **−0.013920 (PASS)** |
| Actual Timed Final KL | −0.001213 (FAIL) | **−0.000725 (PASS)** | **−0.000725 (PASS)** | **−0.000725 (PASS)** |
| Actual Timed Final Abs NLL | −0.000820 (FAIL) | −0.001085 (FAIL)* | −0.001085 (FAIL)* | −0.001085 (FAIL)* |

*(*`bf16`, `lm_f8`, and `f8c12` match to **all 17 FP64 digits** on every prompt after FP64 accumulation in `gpt2_packer.py:_cgb_pair`: 8/8 prompts negative on Canonical KL `[-0.005131, -0.003554]` and Canonical Abs NLL `[-0.017862, -0.010138]`, 7/8 negative on Actual Timed Final KL `[-0.001501, -0.000218]`, and 6/8 negative on Actual Timed Final Abs NLL `[-0.004299, +0.002051]`, where a single chaotic 127-step prompt `val_ecology` `+0.007396` pulls the 95% bootstrap upper bound slightly above zero even though its full-distribution Final KL is `−0.000292` better than native HF BF16. Across B200 SKU floorplans on 124M, ~4–9 µs chip/L2-slice variance is also observed between runs; see isolated `5w+10t` sweeps below where `lm_f8` hits `129.74 µs / 7,708 tok/s` vs `bf16` `130.40 µs / 7,669 tok/s` at `c32_s16`, and `f8c12` hits `141.70 µs / 7,057 tok/s` on a symmetric `74/74` SKU.)*

---

## Real NCU (`--clock-control none --cache-control none`) DRAM, L2 & Bandwidth Profile

Measured directly on a **Dual-Die Single-GPU (1× NVIDIA B200)** with single-pass Nsight Compute (`--clock-control none --cache-control none`, never `SourceCounters`). Both **Actual NCU DRAM (MB/step & TB/s)** and **Equiv. Raw TB/s** (`3,109,990,400 / µs` XL; `247,087,104 / µs` 124M) are reported separately:

| Kernel | Window | Actual DRAM R / W / TOT (MB/step) | Actual NCU DRAM TB/s | Equiv. Raw TB/s | L2 Hit % | Notes |
|---|---|---:|---:|---:|---:|---|
| **`gpt2_124m_bf16`** (`cl=2`) | `c32_s48` (1-launch) | `89.70` / `0.79` / **`90.49`** | **0.787 TB/s** | 2.150 TB/s | 62.83% | `dur=114.92 µs/st`; includes step-0 cold fill |
| **`gpt2_124m_lm_f8`** (`cl=2`) | `c32_s48` (1-launch) | `70.27` / `0.79` / **`71.06`** | **0.627 TB/s** | 2.180 TB/s | 67.71% | `dur=113.32 µs/st`; **−21.5%** DRAM vs `bf16` |
| **`gpt2_124m_f8c12`** (`cl=2`, `cap=56`) | `c32_s48` (1-launch) | `47.05` / `0.69` / **`47.75`** | **0.454 TB/s** | 2.349 TB/s | 69.16% | `dur=105.19 µs/st`; **−47.2%** DRAM vs `bf16` |
| **`gpt2_xl_bf16`** (`cl=4`, `pf=1024`) | `c32_s16` | `3,124.49` / `2.93` / **`3,127.42`** | **6.330 TB/s** | 6.403 TB/s* | 50.54% | Prior `HEAD` NCU (`99.5%` weights) |
| **`gpt2_xl_bf16`** (`cl=4`, `pf=1024`) | `c896_s127` | `3,404.24` / `2.59` / **`3,406.83`** | **5.889 TB/s** | 5.433 TB/s* | 51.69% | Prior `HEAD` NCU (`578.11 µs/st`) |
| **`gpt2_xl_f8c12`** (`cl=4`, `pf=1024`) | `c32_s16` | `2,351.17` / `3.14` / **`2,354.31`** | **4.999 TB/s** | 6.604 TB/s | 50.79% | `dur=470.96 µs/st`; **−24.7%** DRAM vs `bf16` |
| **`gpt2_xl_f8c12`** (`cl=4`, `pf=1`) | `c896_s127` | `2,612.23` / `1.26` / **`2,613.49`** | **4.801 TB/s** | 5.713 TB/s | 25.60% | `dur=544.42 µs/st`; **XL-7 LM-only W13** |

*(*For `gpt2_xl_bf16` `HEAD`, Equiv. Raw TB/s uses the earlier `HEAD` NCU sweep; `gpt2_xl_f8c12` and all three 124M rows are fresh single-pass NCU measurements on the promoted cubins.)*

## Multi-Context Scaling (Dual-Die Single-GPU 1× NVIDIA B200, `78/70` SKU, Promoted Defaults, `5w+10t`)

| Model / Context | `bf16` (µs/tok · tok/s · Eq. Raw TB/s) | `lm_f8` (µs/tok · tok/s · Eq. Raw TB/s) | `f8c12` (µs/tok · tok/s · Eq. Raw TB/s) |
|---|---|---|---|
| **GPT-2 XL `c32_s16`** | `483.40` · `2,068.7` · `6.434` | — | **`464.01` · `2,155.1` · `6.702`** (`−19.4 µs`) |
| **GPT-2 XL `c32_s127`** | `493.19` · `2,027.6` · `6.306` | — | **`466.61` · `2,143.1` · `6.665`** (`−26.6 µs`) |
| **GPT-2 XL `c512_s16`** | `538.14` · `1,858.3` · `5.779` | — | **`525.20` · `1,904.1` · `5.922`** (`−12.9 µs`) |
| **GPT-2 XL `c896_s127`** | `587.82` · `1,701.2` · `5.291` | — | **`541.68` · `1,846.1` · `5.741`** (`−46.1 µs`) |
| **GPT-2 124M `c32_s16`** | `110.98` · `9,010.4` · `2.226` | `111.31` · `8,983.9` · `2.220` | **`99.63` · `10,036.7` · `2.480`** (`−11.4 µs`) |
| **GPT-2 124M `c32_s48`** | `112.04` · `8,925.0` · `2.205` | `112.20` · `8,912.7` · `2.202` | **`99.71` · `10,029.2` · `2.478`** (`−12.3 µs`) |
| **GPT-2 124M `c32_s127`** | `117.46` · `8,513.2` · `2.103` | `116.78` · `8,563.0` · `2.116` | **`103.67` · `9,646.0` · `2.383`** (`−13.8 µs`) |
| **GPT-2 124M `c512_s16`** | `135.68` · `7,370.4` · `1.821` | `137.67` · `7,264.0` · `1.795` | **`127.08` · `7,868.9` · `1.944`** (`−8.6 µs`) |
| **GPT-2 124M `c896_s127`** | `142.49` · `7,018.3` · `1.734` | `142.91` · `6,997.3` · `1.729` | **`132.37` · `7,554.6` · `1.867`** (`−10.1 µs`) |

*(Both `124m` and `xl` rows are measured on the same-GPU `78/70` SKU with **`diff = 0.0` vs `bf16`** on every shape (`lm_f8` and `f8c12` are 100% lossless!). `gpt2_124m_f8c12` breaks **10,000 tok/s** on both `c32_s16` (`10,036.7 tok/s`) and `c32_s48` (`10,029.2 tok/s`) and beats `bf16` on all 5 shapes. `gpt2_xl_f8c12` beats `gpt2_xl_bf16` on all 4 shapes (by `−12.9` to `−46.1 µs`). End-to-end `chat.py --verify` (`"The moon orbits Earth because"`, 33 tokens): `gpt2-xl/bf16` `2,048.1 tok/s` (`33/33` vs HF BF16), `gpt2-xl/f8c12` **`2,167.4 tok/s`** (`33/33` vs HF BF16, `eq_bf16=True`); `gpt2/bf16` `8,793.2 tok/s`, `gpt2/lm_f8` `8,918.2 tok/s`, `gpt2/f8c12` **`9,570.7 tok/s`** (all 3 identical, `eq_bf16=True`, `8/33` vs HF BF16 on this BF16 tie prompt).)*

---

## Quickstart

### 1. Local NVIDIA B200 (Driver R595+ / CUDA 13.4+ Locality API)

```bash
pip install -r requirements.txt
# Install CUDA 12.8+ PyTorch with sm_100 support if not already present:
# pip install torch --index-url https://download.pytorch.org/whl/cu128

# Zero-GPU CPU unit tests (Llama-3.2-1B + GPT-2 124M/XL packers, FP64 metrics, ABI/metadata checks)
pytest -q tests/test_cpu.py tests/test_gpt2_cpu.py
```

#### Interactive Chat & Prompt Completion (`chat.py`)

```bash
# Llama-3.2-1B (~3,800 tok/s lossless F8C12), verified against HF BF16
python chat.py --engine f8c12 \
  --prompt "Explain how clouds form when warm moist air rises and cools." \
  --max-tokens 128 --verify

# GPT-2 XL 1.5B (lossless f8c12 or bf16; 64/64 exact greedy match vs HF BF16)
python chat.py --model gpt2-xl --engine f8c12 --verify \
  --prompt "The universe is made of" --max-tokens 64

# GPT-2 124M (bf16, selective lm_f8, or 4-tier Zero-DRAM f8c12)
python chat.py --model gpt2 --engine lm_f8 --verify \
  --prompt "The universe is made of" --max-tokens 64

# Interactive multi-turn chat (Llama-3.2-1B-Instruct; supports /reset and /quit)
python chat.py --engine f8c12
```

#### Paired Benchmark & Fidelity Suite (`bench.py` / `bench_gpt2.py`)

`bench.py` automatically dispatches GPT-2 models (`gpt2`, `gpt2-xl`) to `bench_gpt2.py` while keeping Llama-3.2-1B untouched:

```bash
# Llama-3.2-1B full RESULTS.md matrix (8 val prompts x 3 fresh processes)
python bench.py --arms cuda_graph,bf16,f8c12 --split validation --prompts 8 --processes 3 --warmup 5 --samples 10

# Include both Hazy Research megakernels (clones & builds Hazy v1 B200 + Hazy v2 MegaKittens into cache/)
python bench.py --arms cuda_graph,hazy_v1,hazy_v2,bf16,f8c12 --split validation --prompts 8 --processes 3

# GPT-2 XL full RESULTS.md matrix (default arms: cuda_graph,bf16,f8c12)
python bench.py --model gpt2-xl --split validation --prompts 8 --processes 3 --warmup 5 --samples 10

# GPT-2 124M full RESULTS.md matrix (default arms: cuda_graph,bf16,lm_f8,f8c12)
python bench.py --model gpt2 --split validation --prompts 8 --processes 3 --warmup 5 --samples 10
```

*(Note: By default `runtime.py` and `gpt2_runtime.py` refuse drivers below CUDA 13.4 rather than silently reporting degraded cross-die numbers. Pass `--allow-unplaced` only for functional testing on older B200 drivers.)*

### 2. One-Command Modal 1× B200 (`modal_app.py`)

Weights, packed die buffers, and HF FP32/BF16 fixtures are cached in Modal Volume `b200-llama1b-mk-cache` (`/vol/cache` for Llama-3.2-1B, `/vol/gpt2_packed` for GPT-2):

```bash
# Llama-3.2-1B chat + verification
modal run modal_app.py --mode chat --engine f8c12 --verify \
  --prompt "Explain how clouds form when warm moist air rises and cools."

# GPT-2 XL 1.5B chat / full benchmark
modal run modal_app.py --mode chat --model gpt2-xl --engine f8c12 --verify \
  --prompt "The universe is made of" --max-tokens 64
modal run modal_app.py --mode bench --model gpt2-xl \
  --split validation --prompts 8 --processes 3 --warmup 5 --samples 10

# GPT-2 124M chat / full benchmark
modal run modal_app.py --mode chat --model gpt2 --engine lm_f8 --verify \
  --prompt "The universe is made of" --max-tokens 64
modal run modal_app.py --mode bench --model gpt2 \
  --split validation --prompts 8 --processes 3 --warmup 5 --samples 10
```

---

## Architecture Highlights

### Llama-3.2-1B (1,629 / 2,024 SASS Instructions — 7.46 / 9.34 TB/s)
- **True Dual-Die Single-GPU N=2 Megatron-TP:** Splits Llama-3.2-1B 50/50 across the B200's two on-package dies (74/74 SMs) using CUDA 13.4 locality domains (`w0/rw0/em0` on die 0, `w1/rw1/em1` on die 1) — zero cross-die weight traffic and only 2 tiny cross-die activation exchanges per layer.
- **F=8 "Fake-M" Blackwell `tcgen05` TS (`M=128, N=8, K=16`):** Folds 8 K-stripes into both M (16 rows × 8) and N (1 tok × 8) for 100% tensor-width utilization on batch-1 decode with fine 16-row load balancing across all 148 CTAs.
- **Direct TMEM Weight Streaming + 256B-Promoted 2D TMA L2 Prefetch:** W13 prefetches 32 KiB (BF16) / 24 KiB (F8C12) weight stages into L2 via 2 KiB TMA sinks paced by `consumed_units`; W0..7 streams directly from L2 into TMEM (`LDG.E.256` → `STTM.x32`, zero SMEM round-trip).
- **100% Lossless 12.02 bpw F8C12 Codec:** Stores raw 8-bit mantissa/low bytes + 4-bit ROTR4 high-byte nibbles relative to a per-stage optimal half-base (`hb`, covering 16 consecutive BF16 exponents = 99.988% of weights), patching the remaining 0.012% exact outliers via flat-CSR TMEM fixups — **0 bit differences** across all weights.
- **Zero-RTT Sentinel Activation Multicast (`cluster=[2, 1, 1]`):** Uses `+0.0 → -0.0` data-driven sentinels (`VIMNMX3.U16x2`), `STAS.128` peer DSMEM multicast, deferred-scalar RMSNorm, 12-warp Split-K HMMA attention up to 128K context, and amortized `ActSet` teardown zeroing.

### GPT-2 XL 1.5B (2,760 / 3,268 active SASS Insns — 6.43 / 6.70 TB/s eq.)
- **Local-First `832/768` N=2 Megatron-TP (0.00% HBM Padding):** Die 0 owns 13 attention heads (`QKV M=2496, O K=832`), Die 1 owns 12 heads (`QKV M=2304, O K=768`), matching exact `3,109,990,400 B` BF16 weight size.
- **Static-W14 Wave-0 All-ATTN + `XL-1/4b/5/6/7` (`gpt2_xl_f8c12`):** `gpt2_xl_bf16` keeps the compact `2,760`-insn `HEAD` kernel (sawtooth-free `587.82 µs` at `c896_s127`). `gpt2_xl_f8c12` adds `XL-1` (`ns==1`: 1t Q + 2t KV), `XL-4b` (`cl=4` 2-way QKV/FC/LM + `[R24]` backoff), `XL-5` (1-task batched LM + `.NA.LTC256B`), `XL-6` (cold reloc after `EXIT`), `XL-7` (adaptive `pfw=1024` for `pos+steps <= 256`, `pfw=1` LM-only W13 for `> 256`), and `{S- R5}` STS pin — beating `bf16` on all 4 shapes (`−12.9` to `−46.1 µs`, `diff=0.0`, `33/33` vs HF BF16).

### GPT-2 124M (2,262 / 2,585 / 2,874 active SASS Insns — 2-Die PP & >10,000 tok/s!)
- **2-Die Pipeline Parallelism:** Eliminates cross-die AllReduces completely — only 2 tiny handoffs/step (`L5 → L6` ~5 KiB, `L11 → LM` ~1.9 KiB) plus `STEP_END` embedding (~5 KiB), with `ZERO` TMA descriptors and `ZERO` W13 engine.
- **3-Tier Zero-DRAM Layers + Split-K MHA (`bf16` & `lm_f8`):** Pins 16 stages/SM on-chip (8 in TMEM `192 KiB`, 8 in SMEM `192 KiB`) and keeps remaining layer stages in persisting L2 (`ELL2` + Die-1 mirror-pinning), with up-to-5-split Split-K MHA, 2-tile pipelined `LM`, `cl=2` cooperative W15, `smem_hbuf`, and `attn48` APW. `lm_f8` applies lossless F8C12 to the streaming `wte`/LM head (**−21.5%** DRAM vs `bf16`).
- **Policy L `p_tier=21` + Belady `cap=56` (`f8c12`, `cl=2`, `10,036.7 tok/s`!):** Compresses all `5,027` stages/die to `88.37 MiB/die` (`12.02 bpw`, `diff=0.0`). Pins `0..7` in TMEM, `8..18` in SMEM (`198 KiB`), `19..20` in RF (`36 regs/warp`), and `[21, 56)` in `ELL2` with `EFL2` tail streaming (`cap=56`). Combines `cl=2` cooperative W15 (quiet 1-lane backoffs + hoisted `expect_tx=8`), deferred `h_buf` write & canonicalization, deferred `W11` KV `STG`, unrolled `W8` `w=1..3` merge, 1 `ATOMG.E.MAX.64`/CTA at `STEP_END`, hoisted `argmax_done=1` & `SHFL.BFLY`, and unrolled 1-RTT `F8C12` embedding decode (`−47.2%` DRAM vs `bf16`, **`> 10,000 tok/s`** at `c32`).

---

## Repository Layout

```
├── kernels/
│   ├── bf16.cubin / llama1b_b200_bf16.cu       # Llama-3.2-1B 1,629-insn uncompressed pure-SASS
│   ├── f8c12.cubin / llama1b_b200_f8c12.cu     # Llama-3.2-1B 2,024-insn lossless F8C12 pure-SASS
│   ├── gpt2_xl_bf16.{cubin,cu}                 # GPT-2 XL 2,760-insn uncompressed pure-SASS (cl=4)
│   ├── gpt2_xl_f8c12.{cubin,cu}                # GPT-2 XL 3,268-insn lossless F8C12 pure-SASS (cl=4, pf=1024/1)
│   ├── gpt2_124m_bf16.{cubin,cu}               # GPT-2 124M 2,262-insn 3-tier Zero-DRAM layers (cl=2)
│   ├── gpt2_124m_lm_f8.{cubin,cu}              # GPT-2 124M 2,585-insn selective LM-only F8C12 (cl=2)
│   ├── gpt2_124m_f8c12.{cubin,cu}              # GPT-2 124M 2,874-insn Policy L p_tier=21 + cap=56 (cl=2)
│   └── SHA256SUMS
├── baseline_msaroufim/                         # Verbatim msaroufim Graphs+PDL baseline (2ff7b2f7)
├── runtime.py                                  # Self-contained CUDA 13.4+ Driver API Llama-3.2-1B runtime
├── gpt2_runtime.py                             # Self-contained CUDA 13.4+ Driver API GPT-2 124M/XL runtime
├── packer.py / gpt2_packer.py                  # HF BF16 / F8C12 / LM-F8 weight & KV packers + cache
├── prompts.py / metrics.py                     # Frozen llama1b-prompt-suite-v1 + FP64 metrics & bootstrap CIs
├── cuda_graph_baseline.py / gpt2_cuda_graph.py # CUDA Graph baselines (msaroufim PDL for Llama-1B, SDPA for GPT-2)
├── hazy_baselines.py                           # Optional adapters for Hazy v1 (7309cec8) & Hazy v2 (mk-v2-llama)
├── bench.py / bench_gpt2.py                    # RESULTS.md-comparable paired benchmark & fidelity suites
├── chat.py                                     # Minimalist interactive chat & prompt completion CLI (all 7 kernels)
├── modal_app.py                                # One-command Modal 1x B200 runner (Llama-3.2-1B, GPT-2, GPT-2 XL)
└── tests/
    ├── test_cpu.py                             # Zero-GPU Llama-3.2-1B CPU unit tests
    └── test_gpt2_cpu.py                        # Zero-GPU GPT-2 124M/XL CPU unit tests
```
