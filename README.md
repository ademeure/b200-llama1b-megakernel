# B200 Llama-3.2-1B Pure-SASS Megakernel — Benchmark & Minimalist Chat

Standalone runtime, **`RESULTS.md`-comparable benchmark & FP64 numerical fidelity suite**, and **minimalist interactive chat/completion CLI** for two hand-written pure-SASS persistent decode megakernels on a **Dual-Die Single-GPU (1× NVIDIA B200)**:

- **`bf16`** (`kernels/bf16.cubin`): Uncompressed 16.0 bpw BF16 — **1,629 active SASS instructions** (1,645 ELF slots, 0 spills, 0 stack), **3,019 tok/s (331.3 µs/step, 7.46 TB/s HBM3e)**.
- **`f8c12`** (`kernels/f8c12.cubin`): 100% bit-exact lossless 12.02 bpw BF16 (ROTR4 + per-stage half-base + flat-CSR escapes) — **2,024 active SASS instructions** (2,040 ELF slots, 0 spills, 0 stack), **3,779 tok/s (264.6 µs/step, 9.34 TB/s eff / 7.02 TB/s raw HBM3e)**.

No custom toolchain install is required to run: `runtime.py` loads the pre-compiled `sm_100a` `.cubin`s directly via `libcuda.so.1`, places die-0/die-1 weights and KV caches onto the B200's two hardware locality domains (`CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN`), and discovers per-SM die ownership via PTX 9.5 `%locality_domain_id` (with automatic 32 MiB pointer-chase fallback on CUDA 13.4).

---

## Verified 1× NVIDIA B200 Results (`RESULTS.md` Protocol)

Follows [`msaroufim/megakernels-vs-cuda-graphs`](https://github.com/msaroufim/megakernels-vs-cuda-graphs/blob/main/llama/docs/RESULTS.md) identically:
- **Workload:** Batch 1, 32 input tokens (`add_special_tokens=True`, no chat template), 128 outputs (`eos_stopping=False`), KV capacity **16,384**. First output token comes from the independent HF fixture; **127 dependent decode steps** are timed. All arms share the exact same HF BF16 prefix KV, initial token, argmax selection, and tied embedding. Prefill, packing, compilation, and prefix resets are excluded; required barriers, argmax, embedding, and position updates are timed.
- **Protocol:** All **8 frozen validation prompts** (`llama1b-prompt-suite-v1`, SHA256 `b890e9f8...`) × **3 fresh paired processes** × **5 warmups + 10 timed sequences per arm** (240 timed 127-step rollouts per arm) in balanced interleaved order on the same **1× NVIDIA B200** (driver `620.70.10`, CUDA 13.5 locality API, 74/74 SMs per die).
- **Baselines:** Exact unmodified [`msaroufim` Graphs + PDL](baseline_msaroufim/) (`2ff7b2f7`, Blackwell `-DUSE_NATIVE_BF16_FMA=1` + PDL), original [Hazy Research Megakernel v1](https://github.com/HazyResearch/Megakernels/tree/7309cec801537b61fea3b50d7dfe454a6cde578e) (`7309cec8`, `GPU=B200`), and newer [Hazy Research MegaKittens v2](https://github.com/HazyResearch/Megakernels/tree/mk-v2-llama) (`mk-v2-llama`, `ebf5bc0b`, May 2026).

### Throughput & Binary Size (8 Validation Prompts × 3 Fresh Processes, 1× B200)

| Arm | `sm_100a` SASS Insns | µs/step | tok/s | Eff HBM3e TB/s | Raw HBM3e TB/s | Fidelity (4/4 Gates) |
|---|---:|---:|---:|---:|---:|---|
| `hazy_v1` (`7309cec8`, `GPU=B200`) | 15,616 | 618.03 | 1,618.0 | 4.00 | 4.00 | FAIL (0/4) |
| `hazy_v2` (`mk-v2-llama`, MegaKittens) | 13,136 | 558.74 | 1,789.7 | 4.42 | 4.42 | FAIL (0/4) |
| `cuda_graph` (`msaroufim` Graphs+PDL, native BF16 FMA) | — (81 kernels) | 532.53 | 1,877.8 | 4.64 | 4.64 | PASS (4/4) |
| **`bf16` (Uncompressed Pure-SASS, 16.0 bpw)** | **1,629** (1,645 ELF) | **331.27** | **3,018.7** | **7.46** | **7.46** | **PASS (4/4)** |
| **`f8c12` (100%-Lossless Pure-SASS, 12.02 bpw)** | **2,024** (2,040 ELF) | **264.62** | **3,779.0** | **9.34** | **7.02** | **PASS (4/4)** |

*(`cuobjdump -sass` instruction counts: `bf16.cubin` has 1,629 active instructions + 16 trailing post-`EXIT` ELF alignment slots = 1,645; `f8c12.cubin` has 2,024 active + 16 trailing = 2,040; Hazy v1 compiles to 15,616 on CUDA 12.8 nvcc / 15,120 on CUDA 13.4 nvcc / 13,608 on `sm_90a` Hopper.)*

### Hierarchical Prompt/Process Throughput Ratios (95% Bootstrap CI)

| Comparison | Geometric Mean Speedup | 95% CI | Accuracy-Matched Win? |
|---|---:|---:|---|
| **`bf16` vs `msaroufim` Graphs+PDL** | **1.608×** (+60.75%) | `[1.607×, 1.608×]` | **Yes** (both pass 4/4) |
| **`f8c12` vs `msaroufim` Graphs+PDL** | **2.012×** (+101.24%) | `[2.011×, 2.014×]` | **Yes** (both pass 4/4) |
| **`bf16` vs `hazy_v1` (B200)** | **1.866×** (+86.56%) | `[1.865×, 1.867×]` | `bf16` passes 4/4; `hazy_v1` fails |
| **`f8c12` vs `hazy_v1` (B200)** | **2.336×** (+133.56%) | `[2.333×, 2.337×]` | `f8c12` passes 4/4; `hazy_v1` fails |
| **`bf16` vs `hazy_v2` (MegaKittens)** | **1.687×** (+68.66%) | `[1.685×, 1.688×]` | `bf16` passes 4/4; `hazy_v2` fails |
| **`f8c12` vs `hazy_v2` (MegaKittens)** | **2.111×** (+111.15%) | `[2.109×, 2.114×]` | `f8c12` passes 4/4; `hazy_v2` fails |
| **`f8c12` vs `bf16`** | **1.252×** (+25.19%) | `[1.251×, 1.252×]` | **Yes** (both pass 4/4) |

### Numerical Fidelity (Error Minus Native HF BF16 Error)

Reference is HF FP32 eager (`allow_tf32=False`, `allow_bf16_reduced_precision_reduction=False`, `float32_matmul_precision='highest'`); native HF BF16 calibrates acceptance. **Lower is better; PASS requires paired-prompt 95% bootstrap upper bound ≤ 0.**

| Metric (Error − Native HF BF16 Error) | `cuda_graph` | `hazy_v1` | `hazy_v2` | `bf16` | `f8c12` |
|---|---:|---:|---:|---:|---:|
| Canonical KL (127 steps) | −0.000253 (PASS) | −0.000023 (FAIL) | +0.000138 (FAIL) | **−0.000252 (PASS)** | **−0.000253 (PASS)** |
| Canonical Abs NLL (127 steps) | −0.005876 (PASS) | −0.000681 (FAIL) | +0.000858 (FAIL) | **−0.005857 (PASS)** | **−0.005731 (PASS)** |
| Actual Timed Final KL | −0.000090 (PASS) | −0.000013 (FAIL) | +0.000037 (FAIL) | **−0.000183 (PASS)** | **−0.000209 (PASS)** |
| Actual Timed Final Abs NLL | −0.002530 (PASS) | −0.000191 (FAIL) | +0.000011 (FAIL) | **−0.005410 (PASS)** | **−0.006185 (PASS)** |

*(Both `bf16` and `f8c12` keep FP32 TMEM/register accumulators, FP32 RMSNorm/SiLU/softmax, and FP32 output logits — reducing KL divergence vs FP32 by ~4× compared to native HF BF16 and halving realized final-step error relative to `msaroufim` Graphs+PDL.)*

---

## Quickstart

### 1. Local NVIDIA B200 (Driver R595+ / CUDA 13.4+ Locality API)

```bash
pip install -r requirements.txt
# Install CUDA 12.8+ PyTorch with sm_100 support if not already present:
# pip install torch --index-url https://download.pytorch.org/whl/cu128

# Zero-GPU CPU self-test (packer bit-exact round-trip, RoPE, prompt SHA256, FP64 metrics)
python tests/test_cpu.py
```

#### Interactive LLM Chat & Prompt Completion (`chat.py`)

```bash
# Single-prompt completion at full speed (~3,800 tok/s lossless F8C12), verified against HF BF16
python chat.py --engine f8c12 \
  --prompt "Explain how clouds form when warm moist air rises and cools." \
  --max-tokens 128 --verify

# Uncompressed BF16 with token-by-token streaming (--chunk 1)
python chat.py --engine bf16 --chunk 1 \
  --prompt "Explain why the Moon appears to change shape over a month."

# Interactive multi-turn chat (Llama-3.2-1B-Instruct chat template; supports /reset and /quit)
python chat.py --engine f8c12
```

#### Paired Benchmark & Fidelity Suite (`bench.py`)

```bash
# Default: msaroufim Graphs+PDL vs uncompressed bf16 vs 100%-lossless f8c12
# Full RESULTS.md matrix (8 validation prompts x 3 fresh processes, 5 warmups, 10 timed sequences)
python bench.py --arms cuda_graph,bf16,f8c12 --split validation --prompts 8 --processes 3 --warmup 5 --samples 10

# Include both Hazy Research megakernels (clones & builds Hazy v1 B200 + Hazy v2 MegaKittens into cache/)
python bench.py --arms cuda_graph,hazy_v1,hazy_v2,bf16,f8c12 --split validation --prompts 8 --processes 3

# Fast 2-prompt smoke run
python bench.py --arms cuda_graph,bf16,f8c12 --prompts 2 --processes 1 --warmup 2 --samples 4
```

*(Note: By default `runtime.py` refuses drivers below CUDA 13.4 rather than silently reporting degraded cross-die numbers. Pass `--allow-unplaced` only for functional testing on older B200 drivers.)*

### 2. One-Command Modal 1× B200 (`modal_app.py`)

Weights, packed die buffers, compiled extensions, and HF FP32/BF16 fixtures are cached in Modal Volume `b200-llama1b-mk-cache`:

```bash
# Real decoded prompt completion (f8c12 or bf16)
modal run modal_app.py --mode chat --engine f8c12 --verify \
  --prompt "Explain how clouds form when warm moist air rises and cools."

# Full 5-arm RESULTS.md validation study
modal run modal_app.py --mode bench --arms cuda_graph,hazy_v1,hazy_v2,bf16,f8c12 \
  --split validation --prompts 8 --processes 3 --warmup 5 --samples 10
```

---

## Architecture Highlights (Why 1,629 / 2,024 SASS Instructions Hit 7.46 / 9.34 TB/s)

- **True Dual-Die Single-GPU N=2 Megatron-TP:** Splits Llama-3.2-1B 50/50 across the single B200's two on-package dies (74/74 SMs) using CUDA 13.4 locality domains (`w0/rw0/em0` on die 0, `w1/rw1/em1` on die 1) — zero cross-die weight traffic and only 2 tiny cross-die activation exchanges per layer.
- **F=8 "Fake-M" Blackwell `tcgen05` TS (`M=128, N=8, K=16`):** Folds 8 K-stripes into both M (16 rows × 8) and N (1 tok × 8) for 100% tensor-width utilization on batch-1 decode with fine 16-row load balancing across all 148 CTAs.
- **Direct TMEM Weight Streaming + 256B-Promoted 2D TMA L2 Prefetch:** W13 prefetches 32 KiB (BF16) / 24 KiB (F8C12) weight stages into L2 via 2 KiB TMA sinks paced by `consumed_units`; W0..7 streams directly from L2 into TMEM (`LDG.E.256` -> `STTM.x32`, zero SMEM round-trip).
- **100% Lossless 12.02 bpw F8C12 Codec:** Stores raw 8-bit mantissa/low bytes + 4-bit ROTR4 high-byte nibbles relative to a per-stage optimal half-base (`hb`, covering 16 consecutive BF16 exponents = 99.988% of weights), patching the remaining 0.012% exact outliers (`143,770` weights across all 16 layers) via flat-CSR TMEM fixups — **0 bit differences** across all 1.24B weights.
- **Zero-RTT Sentinel Activation Multicast (`cluster=[2, 1, 1]`):** Uses `+0.0 -> -0.0` data-driven sentinels (`VIMNMX3.U16x2`), `STAS.128` peer DSMEM multicast, deferred-scalar RMSNorm, 12-warp Split-K HMMA attention up to 128K context, and amortized `ActSet` teardown zeroing.

## Repository Layout

```
├── kernels/
│   ├── bf16.cubin / llama1b_b200_bf16.cu       # 1,629-insn uncompressed 16.0 bpw pure-SASS megakernel
│   ├── f8c12.cubin / llama1b_b200_f8c12.cu     # 2,024-insn 100%-lossless 12.02 bpw pure-SASS megakernel
│   └── SHA256SUMS
├── baseline_msaroufim/                         # Verbatim msaroufim Graphs+PDL baseline (2ff7b2f7)
├── runtime.py                                  # Self-contained CUDA 13.4+ Driver API B200 runtime
├── packer.py                                   # HF Llama-3.2-1B BF16 & F8C12 weight/KV packer + cache
├── prompts.py / metrics.py                     # Frozen llama1b-prompt-suite-v1 + FP64 metrics & bootstrap CIs
├── cuda_graph_baseline.py                      # Adapter for baseline_msaroufim/ Graphs+PDL
├── hazy_baselines.py                           # Optional adapters for Hazy v1 (7309cec8) & Hazy v2 (mk-v2-llama)
├── bench.py                                    # RESULTS.md-comparable paired benchmark & fidelity suite
├── chat.py                                     # Minimalist interactive LLM chat & prompt completion CLI
├── modal_app.py                                # One-command Modal 1x B200 runner
└── tests/test_cpu.py                           # Zero-GPU CPU unit tests
```
