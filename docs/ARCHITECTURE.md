# Architecture — Dual-Die Single-GPU Pure-SASS Decode Megakernels

This document explains the hardware model, data layouts, compression codec, warp-specialized pipeline,
and zero-`MEMBAR` synchronization protocols shared by all 7 single-block pure-SASS persistent decode
megakernels targeting a **Dual-Die Single-GPU (1× NVIDIA B200 `sm_100a` / 1× NVIDIA B300 `sm_103a`)**.

For quickstart commands, benchmarks, and CLI usage, see [README.md](../README.md).

---

## 1. Dual-Die Single-GPU Topology & Locality Placement

Both NVIDIA B200 (`sm_100a`) and NVIDIA B300 (`sm_103a`) package two silicon dies inside a single
148-SM GPU behind one NVLink/HBI interconnect. Treating the chip as a flat 148-SM array causes
~50% of HBM3e weight reads to traverse the inter-die link.

Instead, every kernel runs **N=2 Megatron Tensor Parallelism inside a single GPU** (one persistent
cooperative grid across all 148 SMs, partitioned logically into Die 0 and Die 1):

- **Hardware-pinned allocations:** `runtime.py` (`DieBuffer`) allocates die-0 (`w0`, `rw0`, `em0`)
  and die-1 (`w1`, `rw1`, `em1`) buffers via the CUDA 13.4+ locality API (`cuMemCreate` with
  `CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN`). `gpt2_runtime.py` (`DualDieContigBuffer`) maps
  both die-pinned physical allocations into a single contiguous virtual range for GPT-2 124M so a
  single pointer arithmetic path addresses both dies.
- **Per-SM die discovery (`sm_side[256]`):**
  - On CUDA Driver API ≥ 13.5 (`13050`), `_probe_sm_side_registers` reads the PTX 9.5 special
    registers `%locality_domain_id` and `%locality_domain_supplemental_sm` on every SM.
  - On Driver API == 13.4 (`13040`), `_probe_sm_side_race` runs a 32 MiB pure-PTX pointer-chase
    latency race against both locality domains (zero NVRTC dependency) and classifies each SM by
    nearest HBM3e latency.
  - On older drivers, the runtime refuses to run silently degraded cross-die benchmarks; passing
    `--allow-unplaced` enables a functional-only synthetic split with `cluster=[1,1,1]` and
    `placed=False`.
- **Handling asymmetric die splits:** Live B200 and B300 SKUs expose `74/74`, `76/72`, or `78/70`
  SM splits across the two dies. All kernels compute die-local ranks and strides dynamically from
  `die_sms`. `gpt2_runtime.py` swaps logical Die 0/Die 1 assignments whenever `side0_sms < side1_sms`
  so Die 0 always holds at least as many SMs as Die 1 (e.g., matching GPT-2 XL's `13/12` attention
  head split).

---

## 2. F=8 "Fake-M" Blackwell `tcgen05` & Direct L2→TMEM Streaming

Batch-1 autoregressive decode yields an `M × 1` GEMV, which normally under-utilizes tensor cores.
All 7 kernels fold `F=8` consecutive K-stripes into both dimensions of Blackwell's `tcgen05`
TS MMA instruction (`M=128, N=8, K=16`):

- Each `16`-row output tile is packed as `16 rows × 8 K-stripes = 128` along `M`, and the activation
  vector is folded `1 token × 8 K-stripes = 8` along `N`.
- Because `tcgen05` accumulates all 8 K-stripes in lockstep inside Tensor Memory (`tmem`, 512/512
  columns, `taddr == 0` invariant), the epilogue reduces the 8 diagonal stripes in registers/TMEM with
  FP32 accumulation—keeping 100% tensor-width utilization with fine 16-row load balancing across
  all 148 SMs.
- **Direct L2→TMEM weight streaming (no SMEM round-trip):** Loader warps `W0..7` stream weight
  stages straight from L2 into TMEM (`LDG.E.256` → `STTM.x32`, `4+4` cross-iteration overlap).
- **256B-promoted 2D TMA L2 prefetching (Llama-3.2-1B & GPT-2 XL):** Warp `W13` issues 2D TMA
  loads configured with `CU_TENSOR_MAP_L2_PROMOTION_L2_256B` into tiny 2 KiB sink buffers, pulling
  full 32 KiB (BF16) or 24 KiB (F8C12) weight stages into L2 ahead of `W0..7`. Pacing is driven by
  a monotonic `consumed_256B` counter (`REDG.E.ADD`) compared against `pf_window_units`. GPT-2 124M
  omits TMA entirely because its layers stay resident in L2 / on-SM tiers.

---

## 3. 100%-Lossless F8C12 Weight Codec (`12.02–12.25 bpw`)

Every F8C12 kernel achieves **`max_d = 0.0` (bit-exact FP32 logit parity vs `bf16`)** with **zero
skipped escapes**:

- **Distribution insight:** Within any weight matrix stage, >99.98% of BF16 weights fall inside a
  span of 16 consecutive exponents (a 4-bit offset above a per-stage half-base `hb`).
- **Bit layout (12 bits/weight + sparse escape list):**
  - Low 8 bits: raw BF16 low byte (sign-free mantissa + LSB of exponent).
  - High 4 bits: `ROTR4`-packed delta relative to per-stage `hb`, decoded in-register via bitwise
    masking and `IADD` against `hb * 0x01010101` before `STTM`.
  - Outliers (the remaining ~0.01–0.02% of weights): exact `(col, lane, hi16/lo16, raw_u16)` patch
    records indexed by lane-sharded `StageWarpMeta` (eliminating in-loop `LDG.E.64` metadata loads).
- **Dirty-column escape patcher (`UBMSK.W`):** Instead of fencing TMEM after every outlier patch,
  `W0..7` maintains a 64-bit dirty-column mask (`UR48:UR49`) using `UBMSK.W`. Distinct-column patches
  (~98% of escapes) skip the inner `FENCE.VIEW.ASYNC.T` completely; only same-column repeats trigger
  a fence and clear the mask.
- **Exact packing densities:** `12.02 bpw` on Llama-3.2-1B and GPT-2 XL (`3.3–3.8×` vs raw CUDA
  Graphs / `~1.25×` vs BF16 megakernel on Llama-1B); `12.25 bpw` on GPT-2 124M (`−58.8%` NCU DRAM
  vs BF16); `14.76 bpw` on selective GPT-2 124M `lm_f8` (BF16 layers + F8C12 LM head).

---

## 4. 6-Engine Warp-Specialized Persistent Pipeline

Each CTA launches **512 threads (16 warps)** divided into 6 specialized engines connected by
SMEM descriptor/data rings and hardware mbarriers:

```text
  +--------------------+    tq[0..3] (16 B TaskDesc)    +--------------------+
  |  W14: Task Feeder  | -----------------------------> |  W0..7: Weight     |
  |  (QKV/ATTN/O/FC/   |                                |  Streamers / Decode|
  |   DOWN/LM/SE/DONE) | ---+                           |  (L2 -> TMEM, esc) |
  +--------------------+    |                           +--------------------+
             ^              |                                     |
    tq_take / tq_empty      |                           a_full[6] / a_empty[6]
             |              |                                     v
  +--------------------+    |                           +--------------------+
  |  W13: Prefetcher   |    |                           |  W12: tcgen05 MMA  |
  |  (2D TMA L2 sink   |    +-------------------------> |  Issue Engine      |
  |   or 124M pollers) |                                |  (UTCHMMA, UTCBAR) |
  +--------------------+                                +--------------------+
                                                                  |
                                                        d_full[4] / d_empty[4]
                                                                  v
  +--------------------+      sentinel polls / DSMEM    +--------------------+
  |  W15: Activation   | <============================> |  W8..11: Epilogue, |
  |  & Peer Partial    |     (STAS.128 / L2 evict_last) |  Norm, Argmax,     |
  |  Loader (backoff)  |                                |  Embed & Zeroing   |
  +--------------------+                                +--------------------+
```

### Engine Roles
- **`W0..7` (Weight Loaders / F8C12 Decoders):** Consume `TaskDesc` entries, stream BF16 or decode
  F8C12 stages directly into TMEM, patch outliers via `UBMSK.W`, commit `a_full`, and fire early
  `tq_take` on the final stage iteration. In attention, join `W8..11` to form a unified **12-warp
  Split-K HMMA team**.
- **`W8..11` (Epilogues, Norm, RoPE/Attention, Argmax & Embed):** Drain `d_full`, apply deferred-
  scalar RMSNorm/LayerNorm, SiLU or `gelu_new` (`MUFU.TANH`), append `K/V_cur`, execute cross-die
  AllReduce, run CTA-local + cross-die argmax, write `out_tokens[step]`, perform the dual-die tied
  embedding lookup, and cooperatively zero the retired `ActSet[step-1]`.
- **`W12` (Tensor-Core Issue Engine):** Drives `UTCHMMA` against the 6-slot A-ring and 4-slot
  D-ring (`UTCBAR` release back to `W0..7` and `W8..11`) and maintains task completion flags.
- **`W13` (Prefetcher / Secondary Poller):** On Llama-3.2-1B and GPT-2 XL, sweeps 2D TMA L2
  prefetches gated by `consumed_units` + `pf_window_units` (adaptive `1408/2048` on Llama `f8c12`;
  `1024` or LM-only `1` on GPT-2 XL `f8c12`). On GPT-2 124M `TP_v2`, serves as a role-filtered
  activation and peer-partial poller alongside `W15`.
- **`W14` (Static Task Feeder):** Emits 16-byte `TaskDesc` structs into `tq[0..3]`, throttled by
  `tq_take` and `tq_empty`. On GPT-2 124M, implements **Split-Wave QKV/FC** scheduling so ranks
  `S-6..S-1` skip QKV and enter `sp=0` attention with zero wave wait.
- **`W15` (Activation & Peer Partial Loader):** Polls incoming activation/AllReduce sentinels with
  ticket-gate bypass and quiet 1-lane tile-0 backoff (`POPC<=4` direct tail + `FLO.U32` / `NANOSLEEP`
  yield), cutting L2 polling traffic ~100× when waiting on phase transitions.

### Unified 4w / 12w Split-K HMMA Attention (up to 128K Context)
- **Dynamic dispatch:** Llama-3.2-1B switches between a low-overhead 4-warp path (`n_chunks < 4`)
  and a 12-warp Split-K team (`n_chunks >= 4`), overlapping past-KV TMA pre-issues in `W0..2` with
  RoPE computation in `W8..11`.
- **Cache-friendly KV streaming:** Switches KV loads to `L2::evict_first` past `kv_ev_thr=1024` so
  long-context KV reads never evict L2-pinned weight lines.
- **GPT-2 fast paths:** 124M runs an always-12w stride-48 MHA engine with 1-tok/2-tok fast paths,
  unrolled Phase C merge, and direct `K/V_cur` commit. GPT-2 XL `f8c12` includes a 1-tok Q / 2-tok
  KV fast path when `ns == 1`.

---

## 5. Zero-`MEMBAR` Synchronization & Sentinel Protocols

`inline-sass` intentionally forbids raw `MEMBAR` inside `__sass__` blocks. All inter-CTA and
cross-die synchronization in this repository is built from **sentinel-coded data, RAW-ordered
atomics, and explicit async store drains**:

1. **`+0.0 → -0.0` data-driven sentinels:** All activation/partial buffers start zeroed (`+0.0`,
   bit pattern `0x00000000`). Producers canonicalize every emitted BF16/FP32 `+0.0` to `-0.0`
   (`0x8000` / `0x80000000`) via `FADD.FTZ.RM` or `LOP3.LUT` / `VIMNMX3.U16x2` before writing.
   Consumers simply poll until every word is non-zero—zero separate ready-flag round-trips.
2. **Cluster DSMEM multicast (`cluster=[2,1,1]` / preferred `cl=4`):** Llama-3.2-1B and GPT-2 XL
   use `STAS.128` to write activations directly into peer-CTA shared memory inside a cluster.
3. **Zero-`MEMBAR` 1-atomic/CTA argmax & cross-die exchange:**
   - Each CTA reduces its 4 epilogue warps in shared memory (`red_smem[q]`) down to a single
     `ATOMG.E.MAX.64.STRONG.GPU` per CTA into `die_best[parity]` (4× less L2 atomic contention),
     packing `(val_key << 32) | ~token_id`. Because `~token_id` is never all-zero for valid vocab
     IDs, the 64-bit winning pair is strictly non-zero (even when logits are all `0.0`).
   - GPT-2 XL and 124M canonicalize `-0.0` → `+0.0` (`FADD.FTZ R32, R32, RZ`), initialize empty
     lanes to `-inf` (`0xff800000`) with `ISETP.EQ` tie-break (`lower token_id wins`), and establish
     a RAW dependency (`LOP3.LUT R25, R36, 0x1, R36, 0xde, !PT`) on `ATOMG.E.MAX.64`'s return before
     incrementing `argmax_arr`.
   - The last CTA on each die reads its own `die_best` on all 32 lanes, sends one
     `ATOMG.E.EXCH.64.STRONG.GPU` to the peer die's `+0x680` mailbox, and sentinel-polls its own
     `+0x680` until `(lo | hi) != 0`—eliminating two cross-die atomics per step and any `both_dies`
     barrier race.
4. **Explicit `FENCE.VIEW.ASYNC.G` drains on generic zeroing & teardown:** Every cooperative
   `ActSet[prev]` zero loop, `ActSet[last]` teardown zero loop, header reset, embedding write, and
   `step_done`/`argmax_done` publish pairs `FENCE.VIEW.ASYNC.G {S- W0 R- B-}` with
   `DEPBAR.LE SB0, 0x0` and `ERRBAR` (plus `WARPSYNC` on a register mask in 124M's `W15` zero loop)
   so all L2 stores drain strictly before `BAR.SYNC` or `ATOMG.E.ADD`. (The 4 KV-append
   `FENCE.VIEW.ASYNC.G` sites remain bare, ordering async TMA visibility of `K/V_cur`.)

### Chaos-`NANOSLEEP` & Edge-Case Verification
Every release build is verified on real **Dual-Die Single-GPU (1× NVIDIA B200 & 1× NVIDIA B300)**
hardware:
- **Chaos-`NANOSLEEP` fuzzing (1× B200, 7/7 kernels × 20 launches = 140 launches):** Temporary
  `sm_100a` cubins inject conditional 512 ns (`NANOSLEEP 0x200`) stalls when `(SR_CLOCKLO & 0x7f) == 0`
  (~0.78% per hit) at dead-register synchronization boundaries (`w811_wait_prev_step_w15_done`,
  zeroing loops, `w15_poll_4vec_backoff`, `ATOMG.E.MAX.64`, `UBMSK.W` escape patcher, cross-die
  exchange, `xl_w811_amx_loop`, and `tp2_w811_sd_loop`). Result: **140/140 passed, 0 deadlocks,
  0 timeouts, `max_d = 0.0` exact FP32 logit parity vs clean cubins.**
- **All-zero tied-argmax sentinel test (B200 & B300):** All 5 GPT-2 kernels run on all-zero
  synthetic weights (100% tied `0.0` logits) and return `[0, 0, 0, 0]` with `max(|logits|) == 0.0`
  without hanging—proving `-0.0`→`+0.0` canonicalization, `-inf` masking, and non-zero `~tok`
  cross-die polling.
- **Boundary sweep (B200 & B300):** `pos=0`, `token_id=0` and `vocab-1`, `cur_pos` crossing `128`
  and `256` (`pfw=1024→1` switch on XL `f8c12`), 2-chunk XL continuation (`[32,64]+[96,64]` ==
  single `[32,128]`, `max_d=0.0`), GPT-2 124M `last_slot` (`pos=1023`) and single-launch `fill_1024`,
  `seq_len==0` prefix KV no-op, and genuine `allow_unplaced=True` (`placed=False, cl=1`) fallback.

---

## 6. Model-by-Model Architecture Comparison

| Property | Llama-3.2-1B | GPT-2 XL (1.5B) | GPT-2 (124M) `TP_v2` |
|---|---|---|---|
| **Layers / Hidden / FFN** | 16L / 2048 / 8192 (SwiGLU) | 48L / 1600 / 6400 (`gelu_new`) | 12L / 768 / 3072 (`gelu_new`) |
| **Attention** | 32Q / 8KV GQA (`hd=64`, RoPE) | 25Q / 25KV MHA (`hd=64`, `13/12`) | 12Q / 12KV MHA (`hd=64`, `6/6`) |
| **Exact BF16 Weights** | `2,471,493,632 B` | `3,109,990,400 B` | `247,087,104 B` |
| **Max Context** | 131,072+ (`rope` runtime) | 1,024 (learned `wpe`) | 1,024 (learned `wpe`) |
| **Cluster / Parallelism** | `cl=2`, N=2 Megatron-TP | Preferred `cl=4` (`1/2/4`), `832/768` TP | `cl=1`, symmetric N=2 TP |
| **Weight Prefetch** | 2D TMA 256B-promo (`pf=1408/2048`) | 2D TMA 256B-promo (`pf=1024` / `1`) | None (L2 + Policy L on-SM) |
| **On-SM Residency** | Streaming L2→TMEM | Streaming L2→TMEM | Policy L (`8 TMEM + 8–11 SMEM + 0–2 RF`) |
| **Norm / Bias** | Deferred RMSNorm | Deferred 1-pass LayerNorm + `c_beta` | Deferred 1-pass LayerNorm + `c_beta` |
| **SMEM / Mbarriers** | 218 KiB / 128 | 192 KiB / 109 | 224 KiB / 45 |
| **Engines (`bpw`)** | `bf16` (16.0), `f8c12` (12.02) | `bf16` (16.0), `f8c12` (12.02) | `bf16` (16.0), `lm_f8` (14.76), `f8c12` (12.25) |

### GPT-2 124M `TP_v2` Policy L & Split-Wave Highlights
- **Policy L reverse pin indexing:** Keeps the largest LM-head stages permanently resident on-SM
  across steps (`bf16`/`lm_f8`: `mode=0x2010`, `cap=32 ENL2`, `8 TMEM + 8 SMEM`; `f8c12`:
  `mode=0x3000`, `cap=48 ELL2`, `8 TMEM + 11 SMEM + 2 RF`, `p_tier=21`, cutting NCU DRAM by
  **−58.8%** to `49.03 MB/step` with `70.20%` L2 hit rate).
- **Split-Wave QKV/FC:** Partitions work across `70..78` SMs/die so ranks `S-6..S-1` skip QKV and
  launch `sp=0` attention immediately while peers finish `Q`/`V`/`K`.
- **Sticky partial-accept polling:** `W13`/`W15` accept arriving tiles with `POPC<=4` direct tail
  and `FLO.U32` quiet backoff before re-entering the fast loop.

---

## 7. B200 (`sm_100a`) & B300 (`sm_103a`) Portability & Cubin Inventory

`runtime.py:resolve_cubin_path` automatically dispatches on compute capability (`(10, 0)` →
`kernels/*.cubin`, `(10, 3)` → `kernels/sm_103a/*.cubin`) and loads directly via `libcuda.so.1`
with zero custom build dependencies. On `sm_103a`, GPT-2 124M uses adjusted `tp2_mha_12w`
instruction scheduling so every single one of the 14 cubins compiles cleanly in
`mode=nvidia_mimicry tier=minimal-pin` with **0 `sched_floor` bypasses**.

| Cubin | `sm_100a` ACT / ELF | `sm_103a` ACT / ELF | REG | STACK | LOCAL | `FENCE_G` / `DEP+ERR` | `MEMBAR` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bf16.cubin` | 1,746 / 1,761 | 1,746 / 1,761 | 98 | 0 | 0 | 4 / 3 *(1 KV)* | 0 |
| `f8c12.cubin` | 2,096 / 2,111 | 2,096 / 2,111 | 122 | 0 | 0 | 4 / 3 *(1 KV)* | 0 |
| `gpt2_xl_bf16.cubin` | 2,560 / 2,578 | 2,560 / 2,577 | 93 | 0 | 0 | 7 / 6 *(1 KV)* | 0 |
| `gpt2_xl_f8c12.cubin` | 3,068 / 3,086 | 3,068 / 3,085 | 122 | 0 | 0 | 7 / 6 *(1 KV)* | 0 |
| `gpt2_124m_bf16.cubin` | 2,850 / 2,865 | 2,850 / 2,865 | 114 | 0 | 0 | 7 / 7 | 0 |
| `gpt2_124m_lm_f8.cubin` | 3,279 / 3,296 | 3,279 / 3,294 | 126 | 0 | 0 | 7 / 7 | 0 |
| `gpt2_124m_f8c12.cubin` | 3,264 / 3,279 | 3,264 / 3,279 | 126 | 0 | 0 | 7 / 7 | 0 |

*(All 7 `.cu` sources + 7 `sm_100a` cubins + 7 `sm_103a` cubins are integrity-pinned in
[`kernels/SHA256SUMS`](../kernels/SHA256SUMS).)*
