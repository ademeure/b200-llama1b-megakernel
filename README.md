# B200 / B300 Pure-SASS Decode Megakernels — Llama-3.2-1B & GPT-2 (124M / XL 1.5B)

Standalone runtime, **`RESULTS.md`-comparable benchmark & FP64 numerical fidelity suite**, and **minimalist interactive chat/completion CLI** for **7 hand-written single-block pure-SASS persistent decode megakernels** on a **Dual-Die Single-GPU (1× NVIDIA B200 `sm_100a` / 1× NVIDIA B300 `sm_103a`)** — **0 spills, 0 stack, and 0 skipped escapes** on every F8C12 kernel:

| Model | Engine | Cubin (`sm_100a` / `sm_103a`) | SASS Insns (Active / ELF) | Bits/Weight | Architecture | Highlight (1× B200 / 1× B300) |
|---|---|---|---:|---:|---|---|
| **Llama-3.2-1B** | `bf16` | `kernels/{,sm_103a/}bf16.cubin` | **1,740** / 1,755 | 16.00 | N=2 Megatron-TP (`cl=2`, `pf=1408`) | **3,053.3 tok/s** B200 `74/74` (**7.54 TB/s** eq. / **7.422 TB/s** NCU) · **2,998.8** B300 `70/78` |
| **Llama-3.2-1B** | `f8c12` | `kernels/{,sm_103a/}f8c12.cubin` | **2,090** / 2,105 | 12.02 | N=2 TP + F8C12, adaptive `pf=1408/2048` (`cl=2`) | **3,802.9 tok/s** B200 `chat.py` (**7.036 TB/s** NCU) · **3,718.2** B300 `70/78` |
| **GPT-2 XL (1.5B)** | `bf16` | `kernels/{,sm_103a/}gpt2_xl_bf16.cubin` | **2,546** / 2,561 | 16.00 | N=2 Megatron-TP (`832/768`, `cl=4`, `pf=1024`) | **2,072.2 tok/s** B200 (**6.445 TB/s** eq. / **6.330** prior NCU) · **2,061.9** B300 `78/70` |
| **GPT-2 XL (1.5B)** | `f8c12` | `kernels/{,sm_103a/}gpt2_xl_f8c12.cubin` | **3,054** / 3,069 | 12.02 | N=2 TP + F8C12 + adaptive `pf=1024/1` (`cl=4`) | **2,179.7 tok/s** B200 (**4.999 TB/s** NCU) · **2,252.1** B300 `78/70` (**7.00 TB/s** eq.) |
| **GPT-2 (124M)** | `bf16` | `kernels/{,sm_103a/}gpt2_124m_bf16.cubin` | **2,831** / 2,846* | 16.00 | N=2 Megatron-TP (`TP_v2`, `cl=1`, `cap=32 ENL2`) | **10,716 tok/s** B200 `76/72` (**1.273 TB/s** NCU) · **10,574** B300 `78/70` |
| **GPT-2 (124M)** | `lm_f8` | `kernels/{,sm_103a/}gpt2_124m_lm_f8.cubin` | **3,262** / 3,277* | 14.76 | N=2 Megatron-TP, BF16 layers + F8C12 LM (`cl=1`) | **10,717 tok/s** B200 `76/72` (**1.269 TB/s** NCU) · **10,593** B300 `78/70` |
| **GPT-2 (124M)** | `f8c12` | `kernels/{,sm_103a/}gpt2_124m_f8c12.cubin` | **3,245** / 3,260* | 12.25 | N=2 Megatron-TP, Policy L `p_tier=21` + `cap=48 ELL2` (`cl=1`) | **11,047 tok/s** B200 `76/72` (**−58.8%** DRAM) · **10,737** B300 `78/70` |

*(\*Active/ELF counts shown are from the pre-`sm_103a` scheduling adjustment; +3 instructions per `gpt2_124m_*` kernel were moved/added in `tp2_mha_12w` so all 14 `sm_100a` and `sm_103a` cubins compile cleanly under `mode=nvidia_mimicry` with zero `sched_floor` bypasses. Paired `8×3` `RESULTS.md` study numbers below are from the earlier baseline build; latest promoted `cl=4` / `cl=2` same-GPU `5w+10t` sweeps, `chat.py --verify`, and single-pass NCU profiles on **Dual-Die Single-GPU (1× NVIDIA B200 / 1× NVIDIA B300)** are in the sections below.)*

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
python chat.py --engine f8c12                           # Interactive Llama-3.2-1B chat (~3,700–3,800 tok/s)
python chat.py --engine f8c12 --stream                  # Live token-by-token streaming
python chat.py --model gpt2 --engine f8c12 --demo       # GPT-2 124M (>10,500 tok/s!)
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

- **Flags:** `--check` (preflight GPU + all 7 native cubins), `--demo` (3-prompt showcase + live HF BF16 race), `--stream` (`--chunk 1` token-by-token streaming), `--compare-hf` (side-by-side latency/speedup vs native HF BF16), `--verify` (exact greedy prefix check vs HF BF16), `--no-warmup`.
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

### 1. Llama-3.2-1B (`2,470,928,384` BF16 B, 74/74 SMs per Die — Baseline Pre-Optimization 8×3 Paired Study)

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

Original `openai-community/gpt2-xl` (48L, H=1600, FFN=6400, 25Q/25KV MHA, `hd=64`, tied `wte` padded `50,257 → 50,272`, learned `wpe` `max_ctx=1024`, deferred-scalar 1-pass FP32 LayerNorm, `gelu_new` via `MUFU.TANH`, Local-First `832/768` N=2 Megatron-TP with **0.00% HBM padding**). The 8×3 paired study below was measured on the baseline `cl=2` build (2,765 / 3,159 active insns); the latest polished `cl=4` Static-W14 build (2,546 / 3,054 active insns, 100%-commented pure SASS) is shown in the Multi-Context Scaling table below.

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

Original `openai-community/gpt2` (12L, H=768, FFN=3072, 12Q/12KV MHA, `hd=64`, tied `wte` padded `50,257 → 50,272`, learned `wpe` `max_ctx=1024`). Because all 12 layers total only `169.87 MB` BF16 (and the entire model compresses to `185.73 MB` under F8C12), these kernels switch from N=2 Megatron-TP to **2-Die Pipeline Parallelism** (Die 0 = L0..5 + LM half 0, Die 1 = L6..11 + LM half 1, `ZERO` TMA, `ZERO` W13 engine, `ZERO` cross-die AllReduces) and pin weights across TMEM / SMEM / RF / persisting L2. The 8×3 paired study below was measured on the baseline `cl=1` build (1,986 / 2,299 / 2,365 active insns); the latest polished `cl=2` cooperative-W15 builds (2,211 / 2,534 / 2,793 active insns, 100%-commented pure SASS) are shown in the Multi-Context Scaling table below.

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

Measured directly on a **Dual-Die Single-GPU (1× NVIDIA B200)** with single-pass Nsight Compute (`--clock-control none --cache-control none`, never `SourceCounters`). Both **Actual NCU DRAM (MB/step & TB/s)** and **Equiv. Raw TB/s** (`2,470,928,384 / µs` Llama-3.2-1B; `3,109,990,400 / µs` XL; `247,087,104 / µs` 124M) are reported separately:

| Kernel | Window | Actual DRAM R / W / TOT (MB/step) | Actual NCU DRAM TB/s | Equiv. Raw TB/s | L2 Hit % | Notes |
|---|---|---:|---:|---:|---:|---|
| **`llama1b_b200_bf16`** (`cl=2`, `pf=1408`) | `c32_s16` (1-launch) | `2,453.68` / `2.40` / **`2,456.07`** | **7.422 TB/s** | 7.467 TB/s | 49.79% | `dur=330.91 µs/st`; real Llama-3.2-1B weights |
| **`llama1b_b200_f8c12`** (`cl=2`, `pf=1408`) | `c32_s16` (1-launch) | `1,811.91` / `2.39` / **`1,814.30`** | **7.036 TB/s** | 9.583 TB/s | 50.43% | `dur=257.85 µs/st`; **−26.1%** DRAM vs `bf16` |
| **`gpt2_124m_bf16`** (`TP_v2`, `cl=1`, `cap=32 ENL2`) | `c32_s48` (1-launch) | `119.02` / `0.03` / **`119.05`** | **1.273 TB/s** | 2.642 TB/s | 49.72% | `dur=93.52 µs/st`; 0-unpack BF16 layers |
| **`gpt2_124m_lm_f8`** (`TP_v2`, `cl=1`, `cap=32 ENL2`) | `c32_s48` (1-launch) | `118.67` / `0.02` / **`118.69`** | **1.269 TB/s** | 2.641 TB/s | 45.55% | `dur=93.55 µs/st`; BF16 layers + F8C12 LM |
| **`gpt2_124m_f8c12`** (`TP_v2`, `cl=1`, `cap=48 ELL2`) | `c32_s48` (1-launch) | `48.82` / `0.21` / **`49.03`** | **0.534 TB/s** | 2.693 TB/s | 70.20% | `dur=91.76 µs/st`; **−58.8%** DRAM vs `bf16` |
| **`gpt2_xl_bf16`** (`cl=4`, `pf=1024`) | `c32_s16` | `3,124.49` / `2.93` / **`3,127.42`** | **6.330 TB/s** | 6.403 TB/s* | 50.54% | Prior `HEAD` NCU (`99.5%` weights) |
| **`gpt2_xl_bf16`** (`cl=4`, `pf=1024`) | `c896_s127` | `3,404.24` / `2.59` / **`3,406.83`** | **5.889 TB/s** | 5.433 TB/s* | 51.69% | Prior `HEAD` NCU (`578.11 µs/st`) |
| **`gpt2_xl_f8c12`** (`cl=4`, `pf=1024`) | `c32_s16` | `2,351.17` / `3.14` / **`2,354.31`** | **4.999 TB/s** | 6.604 TB/s | 50.79% | `dur=470.96 µs/st`; **−24.7%** DRAM vs `bf16` |
| **`gpt2_xl_f8c12`** (`cl=4`, `pf=1`) | `c896_s127` | `2,612.23` / `1.26` / **`2,613.49`** | **4.801 TB/s** | 5.713 TB/s | 25.60% | `dur=544.42 µs/st`; **XL-7 LM-only W13** |

*(*For `gpt2_xl_bf16` `HEAD`, Equiv. Raw TB/s uses the earlier `HEAD` NCU sweep; `llama1b_b200_bf16`, `llama1b_b200_f8c12`, `gpt2_xl_f8c12`, and all three 124M rows are fresh single-pass NCU measurements on the promoted cubins.)*

## Multi-Context Scaling (Dual-Die Single-GPU 1× NVIDIA B200, Polished Builds, `5w+10t`)

| Model / Context (SKU) | `bf16` (µs/tok · tok/s · Eq. Raw TB/s) | `lm_f8` (µs/tok · tok/s · Eq. Raw TB/s) | `f8c12` (µs/tok · tok/s · Eq. Raw TB/s) |
|---|---|---|---|
| **Llama-3.2-1B `c32_s127`** (`76/72`) | `328.20` · `3,046.9` · `7.54` (`327.51` on `74/74`) | — | **`278.85` · `3,586.1` · `8.87`** (`pf=1408`, `−49.4 µs`) |
| **Llama-3.2-1B `c4096_s16`** (`76/72`) | `347.92` · `2,874.2` · `7.49` | — | **`300.52` · `3,327.6` · `8.67`** (`pf=1408`, `−47.4 µs`) |
| **Llama-3.2-1B `c8192_s16`** (`76/72`) | `365.07` · `2,739.2` · `7.51` | — | **`326.24` · `3,065.2` · `8.40`** (`pf=2048`, `−38.8 µs`) |
| **Llama-3.2-1B `c65536_s4`** (`76/72`) | `712.07` · `1,404.4` · `6.49` | — | **`643.53` · `1,553.9` · `7.18`** (`pf=1408`, `−68.5 µs`) |
| **Llama-3.2-1B `c131072_s4`** (`76/72`) | `1001.86` · `998.1` · `6.75` | — | **`933.16` · `1,071.6` · `7.25`** (`pf=1408`, `−68.7 µs`) |
| **GPT-2 XL `c32_s16`** (`78/70`*) | `482.58` · `2,072.2` · `6.445` | — | **`458.78` · `2,179.7` · `6.779`** (`76/72`) |
| **GPT-2 XL `c32_s127`** (`76/72`) | `495.49` · `2,018.2` · `6.277` | — | **`463.95` · `2,155.4` · `6.703`** (`−31.5 µs`) |
| **GPT-2 XL `c512_s16`** (`78/70`*) | `538.12` · `1,858.3` · `5.779` | — | **`521.72` · `1,916.7` · `5.961`** (`76/72`) |
| **GPT-2 XL `c896_s127`** (`78/70`*) | `583.56` · `1,713.6` · `5.329` | — | **`539.00` · `1,855.3` · `5.770`** (`76/72`) |
| **GPT-2 124M `c32_s16`** (`76/72`, `TP_v2`) | `93.66` · `10,677` · `2.638` | `93.74` · `10,668` · `2.636` | **`90.80` · `11,013` · `2.721`** (`−2.9 µs`) |
| **GPT-2 124M `c32_s48`** (`76/72`, `TP_v2`) | `93.32` · `10,716` · `2.648` | `93.31` · `10,717` · `2.648` | **`90.52` · `11,047` · `2.730`** (`−2.8 µs`) |
| **GPT-2 124M `c32_s127`** (`76/72`, `TP_v2`) | `94.18` · `10,618` · `2.624` | `94.13` · `10,624` · `2.625` | **`91.33` · `10,949` · `2.705`** (`−2.9 µs`) |
| **GPT-2 124M `c512_s16`** (`76/72`, `TP_v2`) | `107.76` · `9,280` · `2.293` | `107.57` · `9,297` · `2.297` | **`104.93` · `9,530` · `2.355`** (`−2.8 µs`) |
| **GPT-2 124M `c896_s127`** (`76/72`, `TP_v2`) | `115.25` · `8,677` · `2.144` | `115.04` · `8,693` · `2.148` | **`112.98` · `8,851` · `2.187`** (`−2.3 µs`) |

*(All Llama-3.2-1B and GPT-2 promoted builds pass **`diff = 0.0` vs `bf16`** on every shape (`f8c12` and `lm_f8` are 100% lossless!). On Llama-3.2-1B-Instruct (`76/72`, real weights, `5w+10t`; `3w+5t` at 64K/128K), the promoted kernels beat the prior baseline across all 5 contexts (`bf16`: `−2.61` to `−13.33 µs`; `f8c12` with adaptive `pf=1408/2048`: `−3.97` to `−8.65 µs`, and `bf16` hits `327.51 µs / 3,053.3 tok/s / 7.56 TB/s` on symmetric `74/74`). Post-promotion `chat.py --verify` (`"Explain how clouds form when warm moist air rises and cools."`, 127 decode steps, `70/78` SKU): **`llama1b/bf16`** `329.15 µs/tok | 3,038.1 tok/s | 7.51 TB/s eq.` (`125/125` exact greedy match vs HF BF16), **`llama1b/f8c12`** **`262.96 µs/tok | 3,802.9 tok/s | 9.40 TB/s eq.`** (`125/125`, 100% identical text to `bf16`). All GPT-2 builds strip `-611` dead `[PROF]`/`[DIAG]`/`[CLK]` & canonicalize SASS instructions plus `-269` LOC from `gpt2_runtime.py`. All `Eq. Raw TB/s` values above measure BF16-equivalent throughput; see the NCU table above for Actual NCU DRAM TB/s on **Dual-Die Single-GPU (1× NVIDIA B200)**. `76/72` rows were measured together in one container; \*`XL bf16` `c32_s16`/`c512_s16`/`c896_s127` rows are from the same-GPU `78/70` A/B where polished `gpt2_xl_bf16` beat pre-polish `HEAD` by `−14.61 µs` / `−9.85 µs` / `−32.07 µs` (`497.19 → 482.58`, `547.97 → 538.12`, `615.63 → 583.56 µs`). `gpt2_124m_f8c12` reaches **`10,089.6 tok/s`** at `c32_s48` (`99.11 µs`) and **`10,036.5 tok/s`** at `c32_s16` (`99.64 µs`). Prior end-to-end GPT-2 XL `chat.py --verify` (`"The moon orbits Earth because"`, 33 tokens): `gpt2-xl/bf16` `2,048.1 tok/s` (`33/33` vs HF BF16), `gpt2-xl/f8c12` **`2,167.4 tok/s`** (`33/33`, `eq_bf16=True`). Promoted GPT-2 124M `TP_v2` `chat.py --verify` (`"The universe is made of"`, 63 decode steps, `78/70` SKU): `gpt2/bf16` `95.31 µs/tok` (`10,492.1 tok/s`, `2.592 TB/s eq.`), `gpt2/lm_f8` `95.44 µs/tok` (`10,477.3 tok/s`, `2.589 TB/s eq.`), `gpt2/f8c12` **`94.20 µs/tok`** (**`10,616.1 tok/s`**, `2.623 TB/s eq.`) — identical output across all 3 (`bf16 == lm_f8 == f8c12`, `5/64` vs HF BF16 on this BF16 tie prompt) and `max_d = 0.000e+00` logits parity on real-weight `c32_s48` & `c896_s127` (`~2–4 µs` slower on asymmetric `78/70` than `76/72` above).)*

---

## Verified 1× NVIDIA B300 (`sm_103a`) Results

Measured on a **Dual-Die Single-GPU (1× NVIDIA B300 SXM6 AC, `sm_103a`, 148 SMs, `70/78` / `78/70` die split, `driver_api=13050`, `method=register`)** with real HuggingFace weights and the native pre-compiled `kernels/sm_103a/*.cubin` binaries (all 7 passed `mode=nvidia_mimicry`, `REG <= 126`, `STACK:0`, `LOCAL:0`, and **`max_d = 0.0`** parity vs `bf16`):

- **`chat.py --engine f8c12 --demo --max-tokens 128`:** `34.7 ms` (**`3,661 tok/s`**, 127 steps) vs native HF BF16 `2,234.4 ms` (`57.3 tok/s`, 128 tok) → **`63.9×` faster** (same demo on 1× B200 `70/78`: `34.6 ms` / `3,675 tok/s` vs `1,333.8 ms` → **`38.3×` faster**).
- **`chat.py --verify` (exact greedy prefix match vs HF BF16):** Llama-3.2-1B `bf16` **`64/64`** (`2,982.0 tok/s`) & `f8c12` **`64/64`** (`3,746.9 tok/s`); GPT-2 XL `bf16` **`33/33`** (`2,068.8 tok/s`) & `f8c12` **`33/33`** (**`2,238.1 tok/s`**, `6.961 TB/s` eq.); GPT-2 124M `bf16` / `lm_f8` / `f8c12` (`5/64` on BF16 tie prompt, identical output across all 3: `10,607.8` / `10,581.1` / **`10,785.0 tok/s`**).

| Model / Window (1× B300 `sm_103a`) | `bf16` (µs/tok · tok/s) | `lm_f8` (µs/tok · tok/s) | `f8c12` (µs/tok · tok/s) | Parity |
|---|---|---|---|---|
| **Llama-3.2-1B `c32_s127`** (`70/78`) | `333.47` · `2,998.8` (`7.419 TB/s` eq.) | — | **`268.94` · `3,718.2`** (`9.199 TB/s` eq.) | `max_d = 0.0` |
| **Llama-3.2-1B `c8192_s16`** (`70/78`) | `372.52` · `2,684.4` (`7.354 TB/s` eq.) | — | **`310.80` · `3,217.5`** (`8.815 TB/s` eq.) | `max_d = 0.0` |
| **Llama-3.2-1B `c131072_s8`** (`70/78`) | `1,030.09` · `970.8` (`6.568 TB/s` eq.) | — | **`962.20` · `1,039.3`** (`7.032 TB/s` eq.) | `max_d = 0.0` |
| **GPT-2 124M `c32_s48`** (`78/70`) | `94.57` · `10,574` | `94.40` · `10,593` | **`93.14` · `10,737`** | `max_d = 0.0` |
| **GPT-2 124M `c896_s127`** (`78/70`) | `116.27` · `8,601` | `116.14` · `8,611` | **`115.41` · `8,665`** | `max_d = 0.0` |
| **GPT-2 124M `fill_1024`** (`pos=0..1023`, 1 launch) | `108.20 ms` (`9,464 tok/s`) | **`107.58 ms` (`9,518 tok/s`)** | `108.58 ms` (`9,431 tok/s`) | `max_d = 0.0` |
| **GPT-2 XL `c32_s16`** (`78/70`) | `485.00` · `2,061.9` | — | **`444.02` · `2,252.1`** | `max_d = 0.0` |
| **GPT-2 XL `c896_s127`** (`78/70`) | `559.86` · `1,786.2` | — | **`533.41` · `1,874.7`** | `max_d = 0.0` |

*(All `TB/s eq.` numbers measure BF16-equivalent throughput; see the NCU table below for Actual NCU DRAM TB/s on **Dual-Die Single-GPU (1× NVIDIA B200)**. On 1× B200 `sm_100a`, the freshly recompiled `gpt2_124m_*` cubins also verified via `chat.py --verify`: `bf16` `95.27 µs / 10,496.6 tok/s` (`78/70`), `lm_f8` `93.19 µs / 10,731.2 tok/s` (`76/72`), `f8c12` **`90.69 µs / 11,026.4 tok/s`** (`74/74`).)*

---

## Verified 1× NVIDIA B200 Extended Scaling Highlights (`max_d = 0.0`)

Measured on a **Dual-Die Single-GPU (1× NVIDIA B200)** with real HuggingFace weights (`aa33c13` promoted builds):
- **Llama-3.2-1B Powers-of-2 (`ctx = 1..131,072`, `70/78`, `max_ctx=131,136`, `eq=True, max_d=0.0` on all 18 points):**
  - `f8c12` peaks at **`3,843.2 tok/s`** (`260.20 µs`, **`9.498 TB/s` eq.** at `ctx=4`) and sustains `3,757.7` (`ctx=32`), `3,350.7` (`ctx=1024`), `3,311.9` (`ctx=4096`), `3,129.6` (`ctx=8192`, `pf=2048`), `2,463.8` (`ctx=16384`), `2,032.2` (`ctx=32768`), `1,544.9` (`ctx=65536`), and **`1,064.9 tok/s`** (`939.07 µs`, `7.205 TB/s` eq. at `ctx=131,072`).
  - `bf16` peaks at **`3,039.5 tok/s`** (`329.00 µs`, `7.513 TB/s` eq. at `ctx=16`) down to **`993.4 tok/s`** (`1,006.64 µs`, `6.721 TB/s` eq. at `ctx=131,072`). `f8c12` leads by `1.072×–1.268×` at every length.
- **GPT-2 Full `1,024`-Token Context Fill from 1-Token Prompt (`pos=0`, `78/70`, `max_d=0.0`):**
  - **GPT-2 124M** (1 persistent launch): `1,023` steps (`1,024` total tokens) in **`108.92 ms`** GPU (`lm_f8`, `9,392.2 tok/s`) / `109.24 ms` (`bf16`) / `109.80 ms` (`f8c12`); `1,024` steps (fills all 1,024 KV slots) in **`109.04 ms`** (`lm_f8`) / `109.34 ms` (`bf16`) / `109.91 ms` (`f8c12`).
  - **GPT-2 XL 1.5B** (4× contiguous chunks `[256, 256, 256, 255/256]`): `1,023` steps in **`526.49 ms`** GPU (`f8c12`, `1,943.1 tok/s`) vs `554.45 ms` (`bf16`); `1,024` steps in **`527.03 ms`** (`f8c12`, **~28 ms / 5.3% faster**) vs `554.69 ms` (`bf16`).

---

## Paired Benchmark & Fidelity Suite (`bench.py` / `bench_gpt2.py`)

```bash
# Zero-GPU CPU unit tests (Llama-3.2-1B + GPT-2 packers, FP64 metrics, arch resolution, checksums)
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

## Architecture Highlights

### Llama-3.2-1B (1,740 / 2,090 active SASS Insns — 7.54 / 9.40 TB/s eq., 7.42 / 7.04 TB/s NCU)
- **True Dual-Die Single-GPU N=2 Megatron-TP:** Splits Llama-3.2-1B 50/50 across the B200's two on-package dies (74/74 SMs) using CUDA 13.4 locality domains (`w0/rw0/em0` on die 0, `w1/rw1/em1` on die 1) — zero cross-die weight traffic and only 2 tiny cross-die activation exchanges per layer.
- **F=8 "Fake-M" Blackwell `tcgen05` TS (`M=128, N=8, K=16`):** Folds 8 K-stripes into both M (16 rows × 8) and N (1 tok × 8) for 100% tensor-width utilization on batch-1 decode with fine 16-row load balancing across all 148 CTAs.
- **Direct TMEM Weight Streaming + 256B-Promoted 2D TMA L2 Prefetch:** W13 prefetches 32 KiB (BF16) / 24 KiB (F8C12) weight stages into L2 via 2 KiB TMA sinks paced by `consumed_units` (adaptive `pf=1408`, `2048` for `pos 6K..16K` on `f8c12`) with O(1) reciprocal layer division; W0..7 streams directly from L2 into TMEM (`4+4` cross-iter `LDG.E.256` → `STTM.x32`, zero SMEM round-trip).
- **100% Lossless 12.02 bpw F8C12 Codec + Ported GPT-2 Optimizations:** Stores raw 8-bit mantissa/low bytes + 4-bit ROTR4 high-byte nibbles relative to a per-stage optimal half-base (`hb`, covering 16 consecutive BF16 exponents = 99.988% of weights), patching the remaining 0.012% exact outliers via lane-sharded `StageWarpMeta` preload (0 in-loop `LDG.E.64`) and a 32-lane zero-inner-FENCE escape patcher (`UBMSK.W` skips ~98% of inner `FENCE.VIEW.ASYNC.T`). Both engines share unified 4w (`n_chunks<4`) / 12w (`>=4`) attention + RoPE-overlapped past-KV pre-issue + `kv_ev_thr=1024`, W15 quiet 1-lane backoff + ticket-gate bypass, `124M-K` vectorized 128-bit embed, `124M-J` 1× `ATOMG.MAX.64`/CTA argmax, `FADD.FTZ.RM -0.0` canonicalization, and `XL-6` cold helper relocation — achieving **`0.000000` bit-exact parity** across all 5 contexts.
- **Zero-RTT Sentinel Activation Multicast (`cluster=[2, 1, 1]`):** Uses `+0.0 → -0.0` data-driven sentinels (`VIMNMX3.U16x2`), `STAS.128` peer DSMEM multicast, deferred-scalar RMSNorm, 4w/12w Split-K HMMA attention up to 128K context, and amortized `ActSet` teardown zeroing.

### GPT-2 XL 1.5B (2,546 / 3,054 active SASS Insns — 6.45 / 6.78 TB/s eq.)
- **Local-First `832/768` N=2 Megatron-TP (0.00% HBM Padding):** Die 0 owns 13 attention heads (`QKV M=2496, O K=832`), Die 1 owns 12 heads (`QKV M=2304, O K=768`), matching exact `3,109,990,400 B` BF16 weight size.
- **Static-W14 Wave-0 All-ATTN + `XL-1/4b/5/6/7` (`gpt2_xl_f8c12`):** `gpt2_xl_bf16` keeps the compact `2,546`-insn `HEAD` kernel (sawtooth-free `583.56 µs` at `c896_s127`). `gpt2_xl_f8c12` adds `XL-1` (`ns==1`: 1t Q + 2t KV), `XL-4b` (`cl=4` 2-way QKV/FC/LM + `[R24]` backoff), `XL-5` (1-task batched LM + `.NA.LTC256B`), `XL-6` (cold reloc after `EXIT`), `XL-7` (adaptive `pfw=1024` for `pos+steps <= 256`, `pfw=1` LM-only W13 for `> 256`), and `{S- R5}` STS pin — beating `bf16` on all 4 shapes (`diff=0.0`, `33/33` vs HF BF16).

### GPT-2 124M (2,831 / 3,262 / 3,245 active SASS Insns — `TP_v2` N=2 Megatron-TP & **11,047 tok/s**!)
- **N=2 Megatron-TP (`TP_v2`, `cl=1`, 0.00% HBM Padding):** Replaces the earlier 2-Die PP kernels (`PP_v1`: `99.11 µs` / `10,090 tok/s`) with symmetric 6Q/6KV heads/die across all 12 layers (`264` full `K=768` stages/L + `48` raw-BF16 half-K `O` stages/L + `1,571` LM stages/die, `ZERO` TMA descriptors). All 3 engines match **`diff = 0.0`** across 10 shapes & boundaries.
- **Split-Wave QKV/FC + Always-12w Stride-48 MHA:** `r<24` runs `Q`, `24..47` runs `V`, `48..S-7` preloads `K`, and `S-6..S-1` skips QKV to start `sp=0` attention immediately (`Split-Wave FC`: `r<48` `mlp0`, `r>=48` `mlp1`). Always-12w MHA adds 1-tok/2-tok fast paths, unrolled Phase C merge, and direct `K/V_cur` commit.
- **Sticky Partial-Accept Polling + 6-Engine Pipeline:** Role-filtered W13/W15 poll with `POPC<=4` direct tail and `FLO.U32` quiet backoff; W12 runs split layer & LM fast loops; W8..11 applies `1-op` LM argmax and pre-`SHFL` `FADD.FTZ.RM` canonicalization; monotonic `step_done` (`+0x080`) gates the next step before the 1-RTT dual-die F8C12 embed (`R96..R111` deferred `h_buf[0]`).
- **Policy L On-SM Residency:** `bf16` (`mode=0x2010`, `cap=32 ENL2`) pins `8 TMEM + 8 SMEM` (`10,716 tok/s`, `119.05 MB/st` NCU); `lm_f8` (`mode=0x2010`, `cap=32 ENL2`) keeps BF16 layers with F8C12 LM (`10,717 tok/s`, `118.69 MB/st` NCU); `f8c12` (`mode=0x3000`, `cap=48 ELL2`) pins `8 TMEM + 11 SMEM + 2 RF` (`p_tier=21`, **`11,047 tok/s`**, **`49.03 MB/st` NCU / `−58.8%` DRAM**, `L2_hit=70.20%`).

---

## Repository Layout

```
├── kernels/
│   ├── bf16.cubin / llama1b_b200_bf16.cu       # Llama-3.2-1B 1,740-insn uncompressed pure-SASS (sm_100a, cl=2)
│   ├── f8c12.cubin / llama1b_b200_f8c12.cu     # Llama-3.2-1B 2,090-insn lossless F8C12 pure-SASS (sm_100a, cl=2)
│   ├── gpt2_xl_bf16.{cubin,cu}                 # GPT-2 XL 2,546-insn uncompressed pure-SASS (sm_100a, cl=4)
│   ├── gpt2_xl_f8c12.{cubin,cu}                # GPT-2 XL 3,054-insn lossless F8C12 pure-SASS (sm_100a, cl=4)
│   ├── gpt2_124m_bf16.{cubin,cu}               # GPT-2 124M TP_v2 BF16 (sm_100a, N=2 TP, cl=1, cap=32 ENL2)
│   ├── gpt2_124m_lm_f8.{cubin,cu}              # GPT-2 124M TP_v2 BF16 layers + F8C12 LM (sm_100a, cl=1)
│   ├── gpt2_124m_f8c12.{cubin,cu}              # GPT-2 124M TP_v2 F8C12 Policy L p_tier=21 (sm_100a, cl=1)
│   ├── sm_103a/*.cubin                         # 7 native B300 (sm_103a) cubins, auto-selected by compute capability
│   └── SHA256SUMS                              # 21 entries (7 .cu + 7 sm_100a .cubin + 7 sm_103a .cubin)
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
    ├── test_cpu.py                             # Zero-GPU Llama-3.2-1B CPU unit tests
    └── test_gpt2_cpu.py                        # Zero-GPU GPT-2 124M/XL CPU unit tests
```
