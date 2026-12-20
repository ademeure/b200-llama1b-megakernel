# B200 Pure-SASS Decode Megakernels — Llama-3.2-1B & GPT-2 (124M / XL 1.5B)

Standalone runtime, **`RESULTS.md`-comparable benchmark & FP64 numerical fidelity suite**, and **minimalist interactive chat/completion CLI** for **7 hand-written single-block pure-SASS persistent decode megakernels** on a **Dual-Die Single-GPU (1× NVIDIA B200)** — **0 spills, 0 stack, and 0 skipped escapes** on every F8C12 kernel:

| Model | Engine | Cubin | `sm_100a` SASS Insns (Active / ELF) | Bits/Weight | Architecture | Highlight (1× B200) |
|---|---|---|---:|---:|---|---|
| **Llama-3.2-1B** | `bf16` | `kernels/bf16.cubin` | **1,629** / 1,645 | 16.00 | N=2 Megatron-TP | **3,018.7 tok/s** (331.3 µs, **7.46 TB/s** raw) |
| **Llama-3.2-1B** | `f8c12` | `kernels/f8c12.cubin` | **2,024** / 2,040 | 12.02 | N=2 Megatron-TP + F8C12 | **3,779.0 tok/s** (264.6 µs, **9.34 TB/s** eq. / **7.02 TB/s** raw) |
| **GPT-2 XL (1.5B)** | `bf16` | `kernels/gpt2_xl_bf16.cubin` | **2,759** / 2,775 | 16.00 | N=2 Megatron-TP (`832/768`, `cl=4`, `pf=1024`) | **1,982.5 tok/s** paired* / **2,059.0** `c32_s16` (**6.40 TB/s** eq. / **6.33 TB/s** NCU) |
| **GPT-2 XL (1.5B)** | `f8c12` | `kernels/gpt2_xl_f8c12.cubin` | **3,182** / 3,198 | 12.02 | N=2 Megatron-TP + F8C12 (`cl=4`, `pf=1024`) | **2,007.0 tok/s** paired* / **2,105.5** `c32_s16` (**6.55 TB/s** eq. / **4.85 TB/s** NCU) |
| **GPT-2 (124M)** | `bf16` | `kernels/gpt2_124m_bf16.cubin` | **2,261** / 2,277 | 16.00 | 2-Die PP, 3-Tier Zero-DRAM Layers (`cl=2`) | **6,860.8 tok/s** paired* / **8,836.5** `c32_s16` (**6,894** `c896_s127`) |
| **GPT-2 (124M)** | `lm_f8` | `kernels/gpt2_124m_lm_f8.cubin` | **2,570** / 2,586 | 14.76 | 2-Die PP, Selective LM-Only F8C12 (`cl=2`) | **7,355.8 tok/s** paired* / **8,595.5** `c32_s16` (**−23.8%** DRAM vs `bf16`) |
| **GPT-2 (124M)** | `f8c12` | `kernels/gpt2_124m_f8c12.cubin` | **2,492** / 2,508 | 12.03 | 2-Die PP, 4-Tier Zero-DRAM Entire Model | **6,633.3 tok/s** paired* / **7,116.8** `c32_s16` (**−73.1%** DRAM vs `bf16`) |

*(*Paired `8×3` `RESULTS.md` study numbers below are from the baseline pre-Pass-8F–10D build; current promoted `cl=4` / `cl=2` `5w+10t` sweeps and NCU profiles are reported in the Multi-Context Scaling and Real NCU sections below.)*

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

## Real NCU (`--clock-control none`) DRAM, L2 & Stall Profile

Measured directly on 1× B200 with Nsight Compute (`--clock-control none`). For **GPT-2 124M**, steady-state DRAM traffic per token is computed as **`(s48 − s16) / 32`** to subtract the one-time step-0 cold fill of TMEM/SMEM/RF/L2 pinned tiers. Both **Equivalent Raw TB/s** (BF16 weight bytes ÷ latency) and **Actual DRAM MB/step & TB/s** are reported honestly:

| Kernel | Measurement Window | Actual DRAM Read (MB/step) | Actual DRAM TB/s (DRAM %) | L2 Hit % | `no_inst` (I-Cache) % | Key Takeaway |
|---|---|---:|---:|---:|---:|---|
| **`gpt2_124m_bf16`** (`cl=2`, promoted) | SS `(s48−s16)/32` | **86.11 MB/st** (`s16=94.50`, `s48=88.91`) | **0.751 TB/s** (9.57% at `s48`) | 62.93% | 0.45% | `114.60 µs/st` SS; **94.8%** Zero-DRAM on all 12 layers |
| **`gpt2_124m_lm_f8`** (`cl=2`, promoted) | SS `(s48−s16)/32` | **65.65 MB/st** (`s16=73.90`, `s48=68.40`) | **0.567 TB/s** (7.30% at `s48`) | 67.60% | 0.46% | **−23.8% DRAM** vs `bf16`; `115.70 µs/st` SS |
| **`gpt2_124m_f8c12`** (`cl=1`, promoted) | SS `(s48−s16)/32` | **23.17 MB/st** (`s16=29.36`, `s48=25.24`) | **0.166 TB/s** (2.28% at `s48`) | 84.49% | 0.58% | **−73.1% DRAM** vs `bf16`; **87.5%** Zero-DRAM entire model |
| **`gpt2_xl_bf16`** (`cl=4`, promoted) | `c32_s16` | **3,124.49 MB/st** | **6.330 TB/s** (77.42%) | 50.54% | 1.04% | **99.5%** pure weights (`3,110 MB`), `dw=2.93 MB/st`, `dur=7897.5 µs` |
| **`gpt2_xl_bf16`** (`cl=4`, promoted) | `c896_s127` | **3,404.24 MB/st** | **5.889 TB/s** (72.01%) | 51.69% | 1.06% | `dw=2.59 MB/st`, `dur=73420.3 µs` (`578.11 µs/st`) |
| **`gpt2_xl_f8c12`** (`cl=4`, promoted) | `c32_s16` | **2,351.49 MB/st** | **4.853 TB/s** (59.37%) | 50.78% | 1.53% | **−24.7% DRAM** vs `bf16`, `dw=2.80 MB/st`, **6.55 TB/s** eq. raw |
| **`gpt2_xl_f8c12`** (`cl=4`, promoted) | `c896_s127` | **2,630.25 MB/st** | **4.704 TB/s** (57.53%) | 52.24% | 1.57% | **−22.7% DRAM** vs `bf16`, `dw=2.53 MB/st`, **5.62 TB/s** eq. raw |

*(On all 5 GPT-2 kernels, I-cache misses are negligible: `no_instruction` is `0.45%–1.57%`. Steady-state Zero-DRAM share uses `169.87 MB` BF16 layers for `124m_bf16` after subtracting `77.22 MB` LM ideal, and `185.73 MB` packed F8C12 total for `124m_f8c12`.)*

## Multi-Context Scaling (Dual-Die Single-GPU 1× B200, `78/70` SKU, Promoted Defaults, `5w+10t`)

| Model / Context | `bf16` (µs/tok · tok/s · Eq. Raw TB/s) | `lm_f8` (µs/tok · tok/s · Eq. Raw TB/s) | `f8c12` (µs/tok · tok/s · Eq. Raw TB/s) |
|---|---|---|---|
| **GPT-2 XL `c32_s16`** | `485.68` · `2,059.0` · `6.403` | — | **`474.95` · `2,105.5` · `6.548`** (`pf=896`: `474.23`) |
| **GPT-2 XL `c32_s127`** | `495.12` · `2,019.7` · `6.281` | — | **`486.14` · `2,057.0` · `6.397`** |
| **GPT-2 XL `c512_s16`** | `540.06` · `1,851.7` · `5.759` | — | **`536.80` · `1,862.9` · `5.794`** |
| **GPT-2 XL `c896_s127`** | `572.47` · `1,746.8` · `5.433` | — | **`553.01` · `1,808.3` · `5.624`** (`pf=1152`: `551.25`) |
| **GPT-2 124M `c32_s16`** | **`113.17` · `8,836.5` · `2.183`** | `116.34` · `8,595.5` · `2.124` | `140.51` · `7,116.8` · `1.758` |
| **GPT-2 124M `c32_s127`** | **`118.62` · `8,430.3` · `2.083`** | `120.66` · `8,287.6` · `2.048` | `146.86` · `6,809.2` · `1.682` |
| **GPT-2 124M `c512_s16`** | **`138.72` · `7,208.9` · `1.781`** | `141.72` · `7,056.1` · `1.743` | `159.58` · `6,266.6` · `1.548` |
| **GPT-2 124M `c896_s127`** | **`145.05` · `6,894.1` · `1.703`** | `147.31` · `6,788.6` · `1.677` | `169.17` · `5,911.1` · `1.461` |

*(Equiv. Raw TB/s uses `3,109,990,400 B` for GPT-2 XL and `247,087,104 B` raw BF16 for GPT-2 124M; actual HBM traffic is in the Real NCU table above. **`gpt2_xl_f8c12` beats `gpt2_xl_bf16` on ALL 4 shapes** (`−10.7 µs` `c32_s16`, `−9.0 µs` `c32_s127`, `−3.3 µs` `c512_s16`, `−19.5 µs` `c896_s127`) with **bit-exact parity (`diff=0.000000, kl=0.00e+00`)**, cutting `c896_s127` by `−39.6 µs` vs pre-Pass-9 (`592.59 µs`). On 124M, Pass 9 Split-K MHA + 2-tile pipelined `LM` cuts `c896_s127` by `−30.1 µs` (`bf16`), `−29.9 µs` (`lm_f8`), and `−39.5 µs` (`f8c12`); `lm_f8 == bf16` is **bit-exact (`diff=0.000000, kl=0.00e+00`)** on all 4 shapes, and `124m_f8c12` matches `127/127` tokens (`d=0.000000` on `c32_s16`/`c512_s16`/`c896_s127`, `d=0.389130, kl=6.54e-06` on `c32_s127`). Verified `chat.py --verify` end-to-end (all `rc=0`, `"The meaning of life is"`): `gpt2-xl/bf16` `2,010.5 tok/s` (`32/32` vs HF BF16), `gpt2-xl/f8c12` `2,098.1 tok/s` (`32/32` vs HF BF16), `gpt2/bf16` `8,954.9 tok/s`, `gpt2/lm_f8` `8,764.8 tok/s`, and `gpt2/f8c12` `6,848.3 tok/s` (all 3 124M engines produce identical output `"not the same as the meaning of death."`; `1/32` vs HF BF16 on this BF16 tie prompt).)*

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

### GPT-2 XL 1.5B (2,759 / 3,182 SASS Instructions — 6.40 / 6.55 TB/s eq.)
- **Local-First `832/768` N=2 Megatron-TP (0.00% HBM Padding):** Die 0 owns 13 attention heads (`QKV M=2496, O K=832`), Die 1 owns 12 heads (`QKV M=2304, O K=768`), matching exact `3,109,990,400 B` BF16 weight size.
- **Static-W14 Wave-0 All-ATTN + `act_full[ep&3][5]` Layer Gate (0 `ATOMG`, 0 `tq_take`):** Emits `[Q, KV_w0, ATTN(sp=ns-1..0)]` in Wave 0 with balanced `FC` (`10×2t, 60×3t`) and lockstep `DN`, gating `L → L+1` on `act_full[ep&3][5]` (`FC` done → `DN` start) for `SM < 70` while `SM >= 70` safely waits on `act_full[b][8]` before `layer_free` — slashing `FC` from `2.26 → 1.99–2.04 µs/L` and pushing **`f8c12` past `bf16` across all 4 shapes**.
- **6-Slot Double-Buffered `ns=3` HMMA + Early `ln_part` + Exact Fractional `W13` Recurrence:** `192 KiB` SMEM hosts 6 KV slots (`team_bar[3]`), `ln_part` publishes before `h_buf` canonicalization/STGs, `W13` tracks exact `712.5 / 693.75` F8C12 units/layer with `kv_u_layer >> 1`, and `gpt2_xl_f8c12.cu` pairs tight `{S1 Y}` unpack with single-fence `cnt >= 2` cold escape patching (`0` skipped escapes).

### GPT-2 124M (2,261 / 2,570 / 2,492 SASS Instructions — 2-Die PP & Zero-DRAM Residency)
- **2-Die Pipeline Parallelism:** Eliminates cross-die AllReduces completely — only 2 tiny handoffs/step (`L5 → L6` ~5 KiB, `L11 → LM` ~1.9 KiB) plus `STEP_END` embedding (~5 KiB), with `ZERO` TMA descriptors and `ZERO` W13 engine.
- **3-Tier Zero-DRAM Layers + Split-K MHA + 2-Tile Pipelined `LM` (`bf16` & `lm_f8`):** Pins 16 stages/SM on-chip (8 in TMEM `192 KiB`, 8 in SMEM `192 KiB`) and keeps remaining layer stages in persisting L2 (`ELL2` + Die-1 mirror-pinning), achieving **94.8% Zero-DRAM reads across all 12 layers** (`86.11 MB/st` SS). Adds up-to-5-split Split-K MHA (cutting `c896_s127` by `−30 µs`), 2-tile pipelined `LM`, `cl=2` cooperative W15, `smem_hbuf` internal residuals, hoisted `cgb` `LDG.E.64`, `VIMNMX3` polls, and `attn48` APW scheduling. `lm_f8` applies lossless F8C12 exclusively to the streaming `wte`/LM head (`−23.8%` DRAM reads vs `bf16`, clean `R2:3` escape address eliminating `B1` WAR) while keeping layers in native zero-overhead BF16.
- **4-Tier Zero-DRAM Entire Model (`f8c12`, `P=24`):** Compresses all `5,027` stages/die (12 layers + 100% of 50,257-vocab LM head) to `88.37 MiB/die` and pins 24 stages/SM across **TMEM** (`11 × 36 cols`), **SMEM** (`11 × 18 KiB`), **RF** (`2 × 36 regs/warp` untouched by MHA), and **L2** (`55.5–58.8 MiB/die`), plus Pass 9 Split-K MHA and 2-tile pipelined `LM` — cutting steady-state DRAM reads to `23.17 MB/step` (**−73.1%** vs `bf16`, **87.5%** Zero-DRAM entire model).

---

## Repository Layout

```
├── kernels/
│   ├── bf16.cubin / llama1b_b200_bf16.cu       # Llama-3.2-1B 1,629-insn uncompressed pure-SASS
│   ├── f8c12.cubin / llama1b_b200_f8c12.cu     # Llama-3.2-1B 2,024-insn lossless F8C12 pure-SASS
│   ├── gpt2_xl_bf16.{cubin,cu}                 # GPT-2 XL 2,721-insn uncompressed pure-SASS (cl=4)
│   ├── gpt2_xl_f8c12.{cubin,cu}                # GPT-2 XL 3,115-insn lossless F8C12 pure-SASS (cl=4)
│   ├── gpt2_124m_bf16.{cubin,cu}               # GPT-2 124M 2,104-insn 3-tier Zero-DRAM layers (cl=2)
│   ├── gpt2_124m_lm_f8.{cubin,cu}              # GPT-2 124M 2,425-insn selective LM-only F8C12 (cl=2)
│   ├── gpt2_124m_f8c12.{cubin,cu}              # GPT-2 124M 2,365-insn 4-tier Zero-DRAM entire model (cl=1)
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
