# B200 / B300 Pure-SASS Decode Megakernels — Llama-3.2-1B & GPT-2 (124M / XL 1.5B)

## Human Summary

This repo is the result of using [CUDA Explorer](https://github.com/ademeure/cudaexplorer) to optimize ultrafast megakernerls in pure SASS assembly (with as little CUDA as possible and no PTX). It uses a bunch of crazy tricks I came up with (including async L2 prefetch, sharding between the 2 dies in a way that minimises cross-die communication, etc.) but fully implemented by Neon 4 Gemini (with some of the components previously designed by Opus 5.5). They obliterate the world record for these workloads on a single B200 Blackwell GPU.

Llama3.2 1B BF16 uncompressed achieves >3000 tok/s at the full 7.5TB/s DRAM Speed of Light (maximum realistically achievable on B200 for *any* workload) and GPT2 124M BF16 gets to a somewhat ridiculous 11,000 tok/s keeping nearly most of the model in the L2 cache.

The [kernel code](kernels/llama1b_b200_bf16.cu) is complex but has a lot of documentation and comments, so it is *somewhat* comprehensible by mere mortals - open it if you dare! :)

## Neon's Original Readme

Standalone runtime, **`RESULTS.md`-comparable benchmark & FP64 numerical fidelity suite**, and **minimalist interactive chat/completion CLI** for **7 hand-written single-block pure-SASS persistent decode megakernels** on a **Dual-Die Single-GPU (1× NVIDIA B200 `sm_100a` / 1× NVIDIA B300 `sm_103a`)** — **0 spills, 0 stack, 0 `MEMBAR`, and 0 skipped escapes** on every F8C12 kernel:

| Model | Engine | SASS Insns (Active / ELF) | Bits/Weight | Architecture | Highlight (1× B200 / 1× B300) |
|---|---|---|---:|---:|---|---|
| **Llama-3.2-1B** | `bf16` | **1,746** / 1,761 | 16.00 | N=2 Megatron-TP (`cl=2`, `pf=1408`) | **3,053.3 tok/s** B200 `74/74` (**7.54 TB/s** eq. / **7.422 TB/s** NCU) · **3,001.0** B300 `74/74` |
| **Llama-3.2-1B** | `f8c12` | **2,096** / 2,111 | 12.02 | N=2 TP + F8C12, adaptive `pf=1408/2048` (`cl=2`) | **3,838.6 tok/s** B200 `chat.py` (**7.036 TB/s** NCU) · **3,814.9** B300 `74/74` |
| **GPT-2 XL (1.5B)** | `bf16` | **2,560** / 2,578 *(2,577 `103a`)* | 16.00 | N=2 Megatron-TP (`832/768`, `cl=4`, `pf=1024`) | **2,095.9 tok/s** B200 `70/78` (**6.52 TB/s** eq. / **6.330** prior NCU) · **2,100.2** B300 `74/74` |
| **GPT-2 XL (1.5B)** | `f8c12` | **3,068** / 3,086 *(3,085 `103a`)* | 12.02 | N=2 TP + F8C12 + adaptive `pf=1024/1` (`cl=4`) | **2,179.7 tok/s** B200 `76/72` (**4.999 TB/s** NCU) · **2,252.1** B300 `78/70` (**7.00 TB/s** eq.) |
| **GPT-2 (124M)** | `bf16` | **2,850** / 2,865 | 16.00 | N=2 Megatron-TP (`TP_v2`, `cl=1`, `cap=32 ENL2`) | **10,716 tok/s** B200 `76/72` (**1.273 TB/s** NCU) · **10,813** B300 `74/74` |
| **GPT-2 (124M)** | `lm_f8` | **3,279** / 3,296 *(3,294 `103a`)* | 14.76 | N=2 Megatron-TP, BF16 layers + F8C12 LM (`cl=1`) | **10,731 tok/s** B200 `76/72` (**1.269 TB/s** NCU) · **10,776** B300 `74/74` |
| **GPT-2 (124M)** | `f8c12` | **3,264** / 3,279 | 12.25 | N=2 Megatron-TP, Policy L `p_tier=21` + `cap=48 ELL2` (`cl=1`) | **11,047 tok/s** B200 `76/72` (**−58.8%** DRAM) · **11,203** B300 `74/74` |

*(See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full technical deep-dive, pipeline diagram, zero-`MEMBAR` sentinel proofs, and exact 14-cubin inventory.)*

No custom toolchain install is required to run: `runtime.py` and `gpt2_runtime.py` automatically detect compute capability (`sm_100a` B200 or `sm_103a` B300), load the matching pre-compiled `.cubin` directly via `libcuda.so.1`, place die-0/die-1 weights and KV caches onto the GPU's two hardware locality domains (`CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN`), and discover per-SM die ownership via PTX 9.5 `%locality_domain_id` (with automatic 32 MiB pointer-chase fallback on CUDA 13.4).

---

## 60-Second Quickstart (1× B200 or 1× B300)

### Option A: Local Linux 1× B200 / 1× B300 (Driver R595+ / CUDA 13.4+ Locality API)

```bash
git clone https://github.com/ademeure/b200-llama1b-megakernel.git
cd b200-llama1b-megakernel
./setup.sh                                              # venv + cu128 PyTorch + deps + GPU/cubin preflight
source .venv/bin/activate

python chat.py --engine f8c12 --demo                    # 3-prompt showcase + live HF BF16 race
python chat.py --engine f8c12                           # Interactive Llama-3.2-1B chat (~3,800 tok/s)
python chat.py --engine f8c12 --stream                  # Live token-by-token streaming
python chat.py --model gpt2 --engine f8c12 --demo       # GPT-2 124M (>11,000 tok/s!)
python chat.py --model gpt2-xl --engine f8c12           # GPT-2 XL 1.5B (~2,175–2,250 tok/s)
```

### Option B: One-Command Modal 1× B200 / 1× B300

Weights, packed die buffers, and HF fixtures cache automatically in Modal Volume `b200-llama1b-mk-cache`:

```bash
modal run modal_app.py --gpu B200 --mode check          # Verify GPU, locality domains, & 7 cubins
modal run modal_app.py --gpu B300 --mode check          # Same for native sm_103a B300
modal run modal_app.py --gpu B200 --mode demo           # 3-prompt showcase + live HF BF16 race
modal run modal_app.py --gpu B300 --mode demo           # Native sm_103a B300 showcase
modal run modal_app.py --gpu B300 --mode chat --engine f8c12 --compare-hf --verify \
  --prompt "Explain why the Moon has phases."
```

### Interactive Chat Commands & Flags (`chat.py`)

- **Flags:** `--check` (preflight GPU + all 7 native cubins), `--demo` (3-prompt showcase + live HF BF16 race), `--stream` (`--chunk 1` token-by-token streaming), `--compare-hf` (side-by-side latency/speedup vs native HF BF16), `--verify` (exact greedy prefix check vs HF BF16), `--no-eos`, `--no-warmup`.
- **REPL commands:** `/stream`, `/burst`, `/tokens <N>`, `/compare <prompt>`, `/reset` (Llama chat), `/help`, `/quit`.
- *(Note: `runtime.py` and `gpt2_runtime.py` refuse drivers below CUDA 13.4 by default rather than silently reporting degraded cross-die numbers. Pass `--allow-unplaced` only for functional testing on older drivers.)*

---

## Verified 1× NVIDIA B200 Results (`RESULTS.md` Protocol)

Follows [`msaroufim/megakernels-vs-cuda-graphs`](https://github.com/msaroufim/megakernels-vs-cuda-graphs/blob/main/llama/docs/RESULTS.md) identically:
- **Workload:** Batch 1, 32 input tokens (`add_special_tokens=True`, no chat template), 128 outputs (`eos_stopping=False`). First output token comes from the independent HF fixture; **127 dependent decode steps** are timed. All arms share the exact same HF BF16 prefix KV, initial token, argmax selection, and tied embedding. Prefill, packing, compilation, and prefix resets are excluded; required barriers, argmax, embedding, and position updates are timed.
- **KV capacity:** **16,384** for Llama-3.2-1B; **1,024** (learned `wpe` limit) for GPT-2 / GPT-2 XL.
- **Protocol:** All **8 frozen validation prompts** (`llama1b-prompt-suite-v1`, SHA256 `b890e9f8...`) × **3 fresh paired processes** × **5 warmups + 10 timed sequences per arm** (240 timed 127-step rollouts per arm) in balanced interleaved order on the same **Dual-Die Single-GPU (1× NVIDIA B200)** (driver `620.70.10`).
- **Numerical Fidelity:** Reference is HF FP32 eager (`allow_tf32=False`, `allow_bf16_reduced_precision_reduction=False`, `float32_matmul_precision='highest'`); native HF BF16 calibrates acceptance. **Lower is better; PASS requires paired-prompt 95% bootstrap upper bound ≤ 0.**

---

### 1. Llama-3.2-1B (`2,471,493,632` BF16 B, 74/74 SMs per Die — Historical 8×3 Paired Study)

Baselines: exact unmodified [`msaroufim` Graphs + PDL](baseline_msaroufim/) (`2ff7b2f7`, Blackwell `-DUSE_NATIVE_BF16_FMA=1` + PDL), original [Hazy Research Megakernel v1](https://github.com/HazyResearch/Megakernels/tree/7309cec801537b61fea3b50d7dfe454a6cde578e) (`7309cec8`, `GPU=B200`), and newer [Hazy Research MegaKittens v2](https://github.com/HazyResearch/Megakernels/tree/mk-v2-llama) (`mk-v2-llama`, `ebf5bc0b`, May 2026).

#### Throughput & Binary Size (8 Validation Prompts × 3 Fresh Processes, 1× B200)

| Arm | `sm_100a` SASS Insns | µs/step | tok/s | Eff HBM3e TB/s | Raw HBM3e TB/s | Fidelity (4/4 Gates) |
|---|---:|---:|---:|---:|---:|---|
| `hazy_v1` (`7309cec8`, `GPU=B200`) | 15,616 | 618.03 | 1,618.0 | 4.00 | 4.00 | FAIL (0/4) |
| `hazy_v2` (`mk-v2-llama`, MegaKittens) | 13,136 | 558.74 | 1,789.7 | 4.42 | 4.42 | FAIL (0/4) |
| `cuda_graph` (`msaroufim` Graphs+PDL, native BF16 FMA) | — (81 kernels) | 532.53 | 1,877.8 | 4.64 | 4.64 | PASS (4/4) |
| **`bf16` (Uncompressed Pure-SASS, 16.0 bpw)** | **1,629** (1,645 ELF) | **331.27** | **3,018.7** | **7.46** | **7.46** | **PASS (4/4)** |
| **`f8c12` (100%-Lossless Pure-SASS, 12.02 bpw)** | **2,024** (2,040 ELF) | **264.62** | **3,779.0** | **9.34** | **7.02** | **PASS (4/4)** |

*(Counts above are from the historical paired study; the current release cubins in `kernels/` have **1,746 / 1,761** and **2,096 / 2,111** Active/ELF instructions after adding the unified 4w/12w attention fast paths, quiet backoff, and zero-`MEMBAR` drain fixes. For reference, Hazy v1 compiles to 15,616 on CUDA 12.8 nvcc / 15,120 on CUDA 13.4 nvcc / 13,608 on `sm_90a` Hopper.)*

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

### 2. GPT-2 XL 1.5B (`3,109,990,400` BF16 B — Historical `cl=2` Paired Study)

Original `openai-community/gpt2-xl` (48L, H=1600, FFN=6400, 25Q/25KV MHA, `hd=64`, tied `wte` padded `50,257 → 50,272`, learned `wpe` `max_ctx=1024`, deferred-scalar 1-pass FP32 LayerNorm, `gelu_new` via `MUFU.TANH`, Local-First `832/768` N=2 Megatron-TP with **0.00% HBM padding**). The 8×3 paired study below was measured on the earlier `cl=2` build (2,765 / 3,159 active insns); the current release `cl=4` Static-W14 builds (2,560 / 3,068 active insns) appear in the Multi-Context Scaling and Verification sections below.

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

*(Note: `bf16` and `f8c12` are 100% bit-exact to all 6 decimal places across every prompt and metric; `gpt2_xl_f8c12` runs faster than `gpt2_xl_bf16` while reading ~24.8% fewer weight bytes from HBM3e — `2,337.32 MB` vs `3,109.99 MB`.)*

---

### 3. GPT-2 124M (`247,087,104` BF16 B — Historical 2-Die `PP_v1` Paired Study)

Original `openai-community/gpt2` (12L, H=768, FFN=3072, 12Q/12KV MHA, `hd=64`, tied `wte` padded `50,257 → 50,272`, learned `wpe` `max_ctx=1024`).

- **Historical 8×3 paired study (below):** Measured on the earlier **2-Die Pipeline-Parallel (`PP_v1`)** baseline (Die 0 = L0..5, Die 1 = L6..11; 1,986 / 2,299 / 2,365 active insns).
- **Shipped release kernels (`TP_v2`, `cl=1`):** Replaced `PP_v1` with **symmetric N=2 Megatron Tensor Parallelism** (`6Q/6KV` heads/die, Split-Wave QKV/FC, always-12w stride-48 MHA, sticky partial-accept polling, and Policy L on-SM residency; 2,850 / 3,279 / 3,264 active insns), boosting throughput from ~7.4K tok/s to **`11,047 tok/s`** on 1× B200 (`76/72`) and **`11,203 tok/s`** on 1× B300 (`74/74`). See the NCU, Multi-Context Scaling, and Verification sections below.

#### Historical `PP_v1` Throughput & Binary Size (8 Validation Prompts × 3 Fresh Processes, 1× B200)

| Arm | `sm_100a` SASS Insns | µs/step | tok/s | Equiv. Raw TB/s | Packed Raw TB/s | Fidelity (4/4 Gates) |
|---|---:|---:|---:|---:|---:|---|
| `cuda_graph` (BF16 CUDA Graph, SDPA) | — | 1,710.57 | 584.6 | 0.144 | 0.144 | FAIL (0/4) |
| `bf16` (Historical `PP_v1`, 16.0 bpw) | 1,986 (2,002 ELF) | 145.76 | 6,860.8 | 1.695 | 1.695 | 3/4 PASS (bit-exact)* |
| **`lm_f8` (Historical `PP_v1`, 14.76 bpw)** | 2,299 (2,315 ELF) | **135.95** | **7,355.8** | **1.818** | **1.676** | **3/4 PASS (bit-exact)*** |
| `f8c12` (Historical `PP_v1`, 12.03 bpw) | 2,365 (2,381 ELF) | 150.75 | 6,633.3 | 1.639 | 1.232 | 3/4 PASS (bit-exact)* |

#### Historical `PP_v1` Throughput Ratios (95% Bootstrap CI)

| Comparison | Geometric Mean Speedup | 95% CI | Notes |
|---|---:|---:|---|
| **`bf16` vs `cuda_graph`** | **11.736×** (+1,073.58%) | `[11.733×, 11.739×]` | `bf16` 3/4 PASS; `cuda_graph` 0/4 |
| **`lm_f8` vs `cuda_graph`** | **12.583×** (+1,158.26%) | `[12.580×, 12.585×]` | `lm_f8` 3/4 PASS; `cuda_graph` 0/4 |
| **`f8c12` vs `cuda_graph`** | **11.347×** (+1,034.67%) | `[11.345×, 11.348×]` | `f8c12` 3/4 PASS; `cuda_graph` 0/4 |
| **`lm_f8` vs `bf16`** | **1.072×** (+7.21%) | `[1.072×, 1.072×]` | Bit-exact parity |
| **`f8c12` vs `bf16`** | **0.967×** (−3.32%) | `[0.967×, 0.967×]` | Bit-exact parity; −60.4% DRAM reads |

#### Historical `PP_v1` Numerical Fidelity (Error Minus Native HF BF16 Error)

| Metric (Error − Native HF BF16 Error) | `cuda_graph` | `bf16` | `lm_f8` | `f8c12` |
|---|---:|---:|---:|---:|
| Canonical KL (127 steps) | −0.000126 (FAIL) | **−0.004313 (PASS)** | **−0.004313 (PASS)** | **−0.004313 (PASS)** |
| Canonical Abs NLL (127 steps) | −0.001094 (FAIL) | **−0.013920 (PASS)** | **−0.013920 (PASS)** | **−0.013920 (PASS)** |
| Actual Timed Final KL | −0.001213 (FAIL) | **−0.000725 (PASS)** | **−0.000725 (PASS)** | **−0.000725 (PASS)** |
| Actual Timed Final Abs NLL | −0.000820 (FAIL) | −0.001085 (FAIL)* | −0.001085 (FAIL)* | −0.001085 (FAIL)* |

*(All three engines match to **all 17 FP64 digits** on every prompt after FP64 accumulation in `gpt2_packer.py`: 8/8 prompts negative on Canonical KL `[-0.005131, -0.003554]` and Canonical Abs NLL `[-0.017862, -0.010138]`, 7/8 negative on Actual Timed Final KL `[-0.001501, -0.000218]`, and 6/8 negative on Actual Timed Final Abs NLL `[-0.004299, +0.002051]`, where a single chaotic 127-step prompt `val_ecology` `+0.007396` pulls the 95% bootstrap upper bound slightly above zero even though its full-distribution Final KL is `−0.000292` better than native HF BF16.)*

---

## Real NCU (`--clock-control none --cache-control none`) DRAM, L2 & Bandwidth Profile

Measured directly on a **Dual-Die Single-GPU (1× NVIDIA B200)** with single-pass Nsight Compute (`--clock-control none --cache-control none`, never `SourceCounters`). Both **Actual NCU DRAM (MB/step & TB/s)** and **Equiv. Raw TB/s** (`2,471,493,632 / µs` Llama-3.2-1B; `3,109,990,400 / µs` XL; `247,087,104 / µs` 124M) are reported separately:

| Kernel | Window | Actual DRAM R / W / TOT (MB/step) | Actual NCU DRAM TB/s | Equiv. Raw TB/s | L2 Hit % | Notes |
|---|---|---:|---:|---:|---:|---|
| **`llama1b_b200_bf16`** (`cl=2`, `pf=1408`) | `c32_s16` (1-launch) | `2,453.68` / `2.40` / **`2,456.07`** | **7.422 TB/s** | 7.469 TB/s | 49.79% | `dur=330.91 µs/st`; real Llama-3.2-1B weights |
| **`llama1b_b200_f8c12`** (`cl=2`, `pf=1408`) | `c32_s16` (1-launch) | `1,811.91` / `2.39` / **`1,814.30`** | **7.036 TB/s** | 9.585 TB/s | 50.43% | `dur=257.85 µs/st`; **−26.1%** DRAM vs `bf16` |
| **`gpt2_124m_bf16`** (`TP_v2`, `cl=1`, `cap=32 ENL2`) | `c32_s48` (1-launch) | `119.02` / `0.03` / **`119.05`** | **1.273 TB/s** | 2.642 TB/s | 49.72% | `dur=93.52 µs/st`; 0-unpack BF16 layers |
| **`gpt2_124m_lm_f8`** (`TP_v2`, `cl=1`, `cap=32 ENL2`) | `c32_s48` (1-launch) | `118.67` / `0.02` / **`118.69`** | **1.269 TB/s** | 2.641 TB/s | 45.55% | `dur=93.55 µs/st`; BF16 layers + F8C12 LM |
| **`gpt2_124m_f8c12`** (`TP_v2`, `cl=1`, `cap=48 ELL2`) | `c32_s48` (1-launch) | `48.82` / `0.21` / **`49.03`** | **0.534 TB/s** | 2.693 TB/s | 70.20% | `dur=91.76 µs/st`; **−58.8%** DRAM vs `bf16` |
| **`gpt2_xl_bf16`** (`cl=4`, `pf=1024`) | `c32_s16` | `3,124.49` / `2.93` / **`3,127.42`** | **6.330 TB/s** | 6.403 TB/s* | 50.54% | Prior `bf16` NCU (`99.5%` weights) |
| **`gpt2_xl_bf16`** (`cl=4`, `pf=1024`) | `c896_s127` | `3,404.24` / `2.59` / **`3,406.83`** | **5.889 TB/s** | 5.433 TB/s* | 51.69% | Prior `bf16` NCU (`578.11 µs/st`) |
| **`gpt2_xl_f8c12`** (`cl=4`, `pf=1024`) | `c32_s16` | `2,351.17` / `3.14` / **`2,354.31`** | **4.999 TB/s** | 6.604 TB/s | 50.79% | `dur=470.96 µs/st`; **−24.7%** DRAM vs `bf16` |
| **`gpt2_xl_f8c12`** (`cl=4`, `pf=1`) | `c896_s127` | `2,612.23` / `1.26` / **`2,613.49`** | **4.801 TB/s** | 5.713 TB/s | 25.60% | `dur=544.42 µs/st`; LM-only W13 prefetch |

*(For `gpt2_xl_bf16`, Equiv. Raw TB/s uses the earlier NCU profile sweep; `llama1b_b200_bf16`, `llama1b_b200_f8c12`, `gpt2_xl_f8c12`, and all three 124M rows are single-pass NCU measurements on the promoted architectures.)*

---

## Multi-Context Scaling (Dual-Die Single-GPU 1× NVIDIA B200, `5w+10t`)

| Model / Context (SKU) | `bf16` (µs/tok · tok/s · Eq. Raw TB/s) | `lm_f8` (µs/tok · tok/s · Eq. Raw TB/s) | `f8c12` (µs/tok · tok/s · Eq. Raw TB/s) |
|---|---|---|---|
| **Llama-3.2-1B `c32_s127`** (`76/72`) | `328.20` · `3,046.9` · `7.54` (`327.51` on `74/74`) | — | **`278.85` · `3,586.1` · `8.87`** (`pf=1408`, `−49.4 µs`) |
| **Llama-3.2-1B `c4096_s16`** (`76/72`) | `347.92` · `2,874.2` · `7.49` | — | **`300.52` · `3,327.6` · `8.67`** (`pf=1408`, `−47.4 µs`) |
| **Llama-3.2-1B `c8192_s16`** (`76/72`) | `365.07` · `2,739.2` · `7.51` | — | **`326.24` · `3,065.2` · `8.40`** (`pf=2048`, `−38.8 µs`) |
| **Llama-3.2-1B `c65536_s4`** (`76/72`) | `712.07` · `1,404.4` · `6.49` | — | **`643.53` · `1,553.9` · `7.18`** (`pf=1408`, `−68.5 µs`) |
| **Llama-3.2-1B `c131072_s4`** (`76/72`) | `1,001.86` · `998.1` · `6.75` | — | **`933.16` · `1,071.6` · `7.25`** (`pf=1408`, `−68.7 µs`) |
| **GPT-2 XL `c32_s16`** (`78/70`*) | `482.58` · `2,072.2` · `6.445` | — | **`458.78` · `2,179.7` · `6.779`** (`76/72`) |
| **GPT-2 XL `c32_s127`** (`76/72`) | `495.49` · `2,018.2` · `6.277` | — | **`463.95` · `2,155.4` · `6.703`** (`−31.5 µs`) |
| **GPT-2 XL `c512_s16`** (`78/70`*) | `538.12` · `1,858.3` · `5.779` | — | **`521.72` · `1,916.7` · `5.961`** (`76/72`) |
| **GPT-2 XL `c896_s127`** (`78/70`*) | `583.56` · `1,713.6` · `5.329` | — | **`539.00` · `1,855.3` · `5.770`** (`76/72`) |
| **GPT-2 124M `c32_s16`** (`76/72`, `TP_v2`) | `93.66` · `10,677` · `2.638` | `93.74` · `10,668` · `2.636` | **`90.80` · `11,013` · `2.721`** (`−2.9 µs`) |
| **GPT-2 124M `c32_s48`** (`76/72`, `TP_v2`) | `93.32` · `10,716` · `2.648` | `93.31` · `10,717` · `2.648` | **`90.52` · `11,047` · `2.730`** (`−2.8 µs`) |
| **GPT-2 124M `c32_s127`** (`76/72`, `TP_v2`) | `94.18` · `10,618` · `2.624` | `94.13` · `10,624` · `2.625` | **`91.33` · `10,949` · `2.705`** (`−2.9 µs`) |
| **GPT-2 124M `c512_s16`** (`76/72`, `TP_v2`) | `107.76` · `9,280` · `2.293` | `107.57` · `9,297` · `2.297` | **`104.93` · `9,530` · `2.355`** (`−2.8 µs`) |
| **GPT-2 124M `c896_s127`** (`76/72`, `TP_v2`) | `115.25` · `8,677` · `2.144` | `115.04` · `8,693` · `2.148` | **`112.98` · `8,851` · `2.187`** (`−2.3 µs`) |

- **Bit-exact lossless parity:** All Llama-3.2-1B and GPT-2 engines pass **`max_d = 0.0` vs `bf16`** on every tested shape (`f8c12` and `lm_f8` are 100% lossless).
- **Llama-3.2-1B SKU notes:** `76/72` rows were measured in a single container (`3w+5t` at 64K/128K); on symmetric `74/74`, `bf16` hits `327.51 µs` (`3,053.3 tok/s`, `7.55 TB/s` eq.). On the latest release build (`1× B200`, `70/78`), `chat.py --verify` achieves **`260.51 µs/tok` (`3,838.6 tok/s`, `9.49 TB/s` eq., `64/64` vs HF BF16)** on `f8c12` and **`329.15 µs/tok` (`3,038.1 tok/s`, `125/125`)** on `bf16`.
- **GPT-2 XL notes:** `bf16` `c32_s16` / `c512_s16` / `c896_s127` rows marked `*` come from a `78/70` sweep (`477.12 µs / 557.97 µs` on the latest release `70/78` build below). End-to-end `chat.py --verify` (`"The moon orbits Earth because"`, 33 tokens): `33/33` exact greedy match vs HF BF16 on both `bf16` and `f8c12`.
- **GPT-2 124M `TP_v2` notes:** Asymmetric `78/70` SKUs run ~2–4 µs slower than symmetric `74/74` / `76/72` because `min_die=70` crosses Split-Wave `mlp1` (2→3 waves) and LM (22→23 waves). On `"The universe is made of"` (a BF16 logit tie prompt), all three engines produce identical outputs (`bf16 == lm_f8 == f8c12`, `5/64` vs HF BF16) with `max_d = 0.0`.

*(All `Eq. Raw TB/s` values divide raw BF16 weight bytes by decode latency; see the NCU table above for Actual NCU DRAM TB/s on **Dual-Die Single-GPU (1× NVIDIA B200)**.)*

---

## Verified 1× NVIDIA B300 (`sm_103a`) & Release Verification Results

Measured on a **Dual-Die Single-GPU (1× NVIDIA B300 SXM6 AC, `sm_103a`, 148 SMs, `74/74` symmetric split, `driver_api=13050`, `method=register`)** with real HuggingFace weights and the final release `kernels/sm_103a/*.cubin` binaries (zero `MEMBAR`, `REG <= 126`, `STACK:0`, `LOCAL:0`, **`max_d = 0.0`** parity vs `bf16`):

- **`chat.py --engine f8c12 --demo --max-tokens 64`:** `16.5 ms` (**`3,816 tok/s`**, 63 steps) vs native HF BF16 `1,131.9 ms` (`56.5 tok/s`, 64 tok) → **`67.5×` faster** (same demo on 1× B200 `70/78`: `16.5 ms` / `3,819 tok/s` vs `1,613.6 ms` → **`96.3×` faster**).
- **`chat.py --verify` (exact greedy prefix match vs HF BF16):**
  - **Llama-3.2-1B `f8c12`:** **`64/64`** (`262.13 µs/tok`, **`3,814.9 tok/s`**, `9.43 TB/s` eq. on B300 `74/74` · `260.51 µs/tok`, **`3,838.6 tok/s`** on B200 `70/78`)
  - **GPT-2 XL `f8c12`:** **`33/33`** (`451.94 µs/tok`, **`2,212.7 tok/s`**, `6.881 TB/s` eq. on B300 `74/74` · `460.87 µs/tok`, `2,169.8 tok/s` on B200 `78/70`)
  - **GPT-2 124M `f8c12`:** **`89.26 µs/tok` (`11,203.0 tok/s`, `2.768 TB/s` eq.)** on B300 `74/74` · `94.34 µs/tok` (`10,600.0 tok/s`) on B200 `78/70` (`5/64` on BF16 tie prompt, identical across `bf16 == lm_f8 == f8c12`)

| Model / Window (Release Cubins) | 1× B300 `sm_103a` (`74/74`) `bf16` / `lm_f8` / `f8c12` | 1× B200 `sm_100a` (`70/78`) `bf16` / `lm_f8` / `f8c12` | Parity |
|---|---|---|---|
| **Llama-3.2-1B `c32_s127`** | `333.23` (`3,001 t/s`) / — / **`263.68 µs` (`3,792.5 t/s`)** | `331.56` (`3,016 t/s`) / — / `283.53 µs`* (`3,527 t/s`) | `max_d = 0.0` |
| **Llama-3.2-1B `c8192_s16`** | `371.86` / — / **`319.79 µs`** (`3,127 t/s`) | `374.54` / — / **`329.97 µs`** (`3,031 t/s`) | `max_d = 0.0` |
| **Llama-3.2-1B `c131072_s4`** | `1,046.02` / — / **`984.72 µs`** (`1,016 t/s`) | `1,025.19` / — / **`965.40 µs`** (`1,036 t/s`) | `max_d = 0.0` |
| **GPT-2 XL `c32_s16`** | `476.14` (`2,100 t/s`) / — / **`449.62 µs` (`2,224 t/s`)** | `477.12` (`2,096 t/s`) / — / **`462.75 µs` (`2,161 t/s`)** | `max_d = 0.0` |
| **GPT-2 XL `c896_s127`** | `562.01` / — / **`536.96 µs`** (`1,862 t/s`) | `557.97` / — / **`543.33 µs`** (`1,841 t/s`) | `max_d = 0.0` |
| **GPT-2 124M `c32_s48`** | `92.48` / `92.80` / **`89.54 µs` (`11,168 t/s`)** | `95.34` / `96.15` / **`94.56 µs` (`10,575 t/s`)** | `max_d = 0.0` |
| **GPT-2 124M `c896_s127`** | `115.74` / `116.14` / **`113.47 µs`** (`8,813 t/s`) | `117.52` / `118.26` / **`115.94 µs`** (`8,625 t/s`) | `max_d = 0.0` |
| **GPT-2 124M `fill_1024`** (`pos=0..1023`) | `106.66` / `106.63` / **`104.65 ms`** (`9,785 t/s`) | `109.13` / `109.70` / **`109.32 ms`** (`9,367 t/s`) | `max_d = 0.0` |

*(All `t/s` throughput numbers reflect real weights on **Dual-Die Single-GPU (1× NVIDIA B200 / 1× NVIDIA B300)**. See the NCU table above for Actual NCU DRAM TB/s on 1× B200. \*On the same B200 `70/78` container, isolated `chat.py --verify` ran `llama/f8c12` at **`260.51 µs/tok` (`3,838.6 tok/s`)** and `chat.py --demo` at **`3,819 tok/s`**; the `283.53 µs` `c32_s127` reading reflects run-to-run co-resident `131K`-context variance.)*

---

## Verification & Chaos-Fuzz Testing

Every release cubin passed the following hardware and software verification suites with **0 deadlocks, 0 timeouts, and `max_d = 0.0`**:

- **Chaos-`NANOSLEEP` fuzzing (1× B200, 7/7 kernels × 20 launches = 140 launches):** Temporary `sm_100a` cubins inject conditional 512 ns stalls (`NANOSLEEP 0x200` when `(SR_CLOCKLO & 0x7f) == 0`) at dead-register synchronization boundaries (wait/zero loops, `W15` backoff, `ATOMG.E.MAX.64`, F8C12 `UBMSK.W` escape patcher, cross-die `ATOMG.E.EXCH.64` exchange, `argmax_done` / `step_done` poll loops). Result: **140/140 passed (`max_d = 0.0` vs clean production cubins)**.
- **All-zero tied-argmax sentinel torture test (1× B200 & 1× B300):** All 5 GPT-2 kernels run on all-zero synthetic weights (100% tied `0.0` logits) and return `[0, 0, 0, 0]` with `max(|logits|) == 0.0` — verifying `-0.0`→`+0.0` canonicalization, `-inf` masking, and non-zero `~tok` cross-die sentinel polling.
- **Boundary & edge-case sweep (1× B200 & 1× B300):** `pos=0`, `token_id=0` and `vocab-1`, `cur_pos` crossing `128` and `256` (including XL `f8c12` `pfw=1024→1`), 2-chunk XL continuation matching single-launch (`max_d=0.0`), GPT-2 124M `pos=1023` and single-launch `fill_1024`, `seq_len==0` prefix KV no-op, and genuine `allow_unplaced=True` (`placed=False, cl=1`) fallback.
- **CLI & Modal smoke checks (1× B200 & 1× B300):** `modal_app.py --mode check`, `chat.py --check`, `--demo`, `--verify`, `--max-tokens 1 --compare-hf`, and `--max-tokens 16 --no-eos --compare-hf` all passed cleanly.
- **CPU unit tests & integrity:** `pytest -q tests/` (packers, adversarial escapes, RoPE/KV splits, FP64 metrics, runtime bounds guards, B200/B300 arch resolution, and 21-entry `kernels/SHA256SUMS`).

---

## Verified 1× NVIDIA B200 Extended Scaling Highlights (`max_d = 0.0`)

- **Llama-3.2-1B Powers-of-2 (`ctx = 1..131,072`, `70/78`, `max_ctx=131,136`, `eq=True, max_d=0.0` on all 18 points):**
  - `f8c12` peaks at **`3,843.2 tok/s`** (`260.20 µs`, **`9.498 TB/s` eq.** at `ctx=4`) and sustains `3,757.7` (`ctx=32`), `3,350.7` (`ctx=1024`), `3,311.9` (`ctx=4096`), `3,129.6` (`ctx=8192`, `pf=2048`), `2,463.8` (`ctx=16384`), `2,032.2` (`ctx=32768`), `1,544.9` (`ctx=65536`), and **`1,064.9 tok/s`** (`939.07 µs`, `7.205 TB/s` eq. at `ctx=131,072`).
  - `bf16` peaks at **`3,039.5 tok/s`** (`329.00 µs`, `7.513 TB/s` eq. at `ctx=16`) down to **`993.4 tok/s`** (`1,006.64 µs`, `6.721 TB/s` eq. at `ctx=131,072`). `f8c12` leads by `1.072×–1.268×` at every length.
- **GPT-2 Full `1,024`-Token Context Fill from 1-Token Prompt (`pos=0`, `max_d=0.0`):**
  - **GPT-2 124M** (1 persistent launch, `1,024` steps): **`104.65 ms`** (`f8c12`, `9,785 tok/s`) on 1× B300 `74/74`; `109.13 ms` (`bf16`) / `109.32 ms` (`f8c12`) on 1× B200 `70/78`.
  - **GPT-2 XL 1.5B** (4× contiguous chunks `[256, 256, 256, 256]`, `78/70` B200): **`527.03 ms`** (`f8c12`, ~28 ms / 5.3% faster) vs `554.69 ms` (`bf16`).

---

## Paired Benchmark & Fidelity Suite (`bench.py` / `bench_gpt2.py`)

```bash
# Zero-GPU CPU unit tests (packers, FP64 metrics, bounds guards, arch resolution, checksums)
pytest -q tests/

# Full RESULTS.md matrix (8 val prompts x 3 fresh processes; auto-dispatches gpt2 / gpt2-xl)
python bench.py --arms cuda_graph,bf16,f8c12 --split validation --prompts 8 --processes 3 --warmup 5 --samples 10
python bench.py --model gpt2-xl --split validation --prompts 8 --processes 3 --warmup 5 --samples 10
python bench.py --model gpt2 --split validation --prompts 8 --processes 3 --warmup 5 --samples 10

# Include Hazy v1 (B200) & Hazy v2 (MegaKittens) or run on Modal:
python bench.py --arms cuda_graph,hazy_v1,hazy_v2,bf16,f8c12 --split validation --prompts 8 --processes 3
modal run modal_app.py --gpu B200 --mode bench --model gpt2-xl --split validation --prompts 8 --processes 3
```

---

## Architecture Summary

See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for full diagrams, memory layouts, and zero-`MEMBAR` protocols:

- **Llama-3.2-1B (1,746 / 2,096 active insns):** Dual-Die N=2 Megatron-TP (`cl=2`), F=8 "Fake-M" `tcgen05` TS (`M=128, N=8, K=16`), 256B-promoted 2D TMA L2 prefetch (`pf=1408/2048`), direct L2→TMEM streaming, 12.02 bpw lossless F8C12 with `UBMSK.W` dirty-column escape patcher, unified 4w/12w Split-K HMMA attention up to 128K, W15 quiet 1-lane backoff, and 1× `ATOMG.MAX.64`/CTA zero-`MEMBAR` argmax.
- **GPT-2 XL 1.5B (2,560 / 3,068 active insns):** Local-First `832/768` N=2 Megatron-TP (0.00% HBM padding, `13/12` heads/die), preferred `cl=4` (`1/2/4` safe), deferred-scalar 1-pass FP32 LayerNorm + `gelu_new` (`MUFU.TANH`), 1-tok Q / 2-tok KV fast path and adaptive LM-only W13 prefetch (`pfw=1024/1`) on `f8c12`.
- **GPT-2 124M `TP_v2` (2,850 / 3,279 / 3,264 active insns):** Symmetric N=2 Megatron-TP (`cl=1`, `6/6` heads/die, 0 TMA descriptors), Split-Wave QKV/FC, always-12w stride-48 MHA, sticky partial-accept polling (`POPC<=4` + `FLO.U32`), monotonic `step_done` + 1-RTT dual-die embed, and Policy L on-SM residency (`f8c12`: `−58.8%` NCU DRAM, `70.20%` L2 hit rate).

---

## Repository Layout

```text
├── docs/
│   └── ARCHITECTURE.md                         # Full architecture, dataflow diagram, & zero-MEMBAR proofs
├── kernels/
│   ├── bf16.cubin / llama1b_b200_bf16.cu       # Llama-3.2-1B 1,746-insn uncompressed pure-SASS (sm_100a, cl=2)
│   ├── f8c12.cubin / llama1b_b200_f8c12.cu     # Llama-3.2-1B 2,096-insn lossless F8C12 pure-SASS (sm_100a, cl=2)
│   ├── gpt2_xl_bf16.{cubin,cu}                 # GPT-2 XL 2,560-insn uncompressed pure-SASS (sm_100a, cl=4)
│   ├── gpt2_xl_f8c12.{cubin,cu}                # GPT-2 XL 3,068-insn lossless F8C12 pure-SASS (sm_100a, cl=4)
│   ├── gpt2_124m_bf16.{cubin,cu}               # GPT-2 124M 2,850-insn TP_v2 BF16 (sm_100a, cl=1, cap=32 ENL2)
│   ├── gpt2_124m_lm_f8.{cubin,cu}              # GPT-2 124M 3,279-insn TP_v2 BF16 + F8C12 LM (sm_100a, cl=1)
│   ├── gpt2_124m_f8c12.{cubin,cu}              # GPT-2 124M 3,264-insn TP_v2 F8C12 Policy L (sm_100a, cl=1)
│   ├── sm_103a/*.cubin                         # 7 native B300 (sm_103a) cubins, auto-selected by compute capability
│   └── SHA256SUMS                              # 21 entries (7 .cu + 7 sm_100a .cubin + 7 sm_103a .cubin)
├── LICENSE                                     # MIT License
├── setup.sh / requirements.txt                 # One-command 1x B200 / 1x B300 setup & preflight
├── baseline_msaroufim/                         # Verbatim msaroufim Graphs+PDL baseline (2ff7b2f7)
├── runtime.py                                  # Self-contained CUDA 13.4+ Driver API Llama-3.2-1B runtime
├── gpt2_runtime.py                             # Self-contained CUDA 13.4+ Driver API GPT-2 124M/XL runtime
├── packer.py / gpt2_packer.py                  # HF BF16 / F8C12 / LM-F8 weight & KV packers + cache
├── prompts.py / metrics.py                     # Frozen llama1b-prompt-suite-v1 + FP64 metrics & bootstrap CIs
├── cuda_graph_baseline.py / gpt2_cuda_graph.py # CUDA Graph baselines (msaroufim PDL for Llama-1B, SDPA for GPT-2)
├── hazy_baselines.py                           # Optional adapters for Hazy v1 (7309cec8) & Hazy v2 (mk-v2-llama)
├── bench.py / bench_gpt2.py                    # RESULTS.md-comparable paired benchmark & fidelity suites
├── chat.py                                     # Interactive chat / demo / preflight CLI (all 7 kernels, B200 & B300)
├── modal_app.py                                # One-command Modal 1x B200 / B300 runner (--mode check|demo|chat|bench)
└── tests/
    ├── test_cpu.py                             # Zero-GPU Llama-3.2-1B & runtime bounds CPU unit tests
    └── test_gpt2_cpu.py                        # Zero-GPU GPT-2 124M/XL & runtime bounds CPU unit tests
```
