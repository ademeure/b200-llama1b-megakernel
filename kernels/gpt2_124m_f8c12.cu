// =====================================================================================================================
// GPT-2 124M Dual-Die Single-GPU (1x B200) Decode Megakernel — 100% Lossless F8C12 Hybrid (p_tier=21, Policy L)
// =====================================================================================================================
// Implementation : Pure SM100a SASS megakernel (single-block reducible CFG, zero spills, zero runtime divs)
// Architecture   : 2-Die Pipeline Parallelism + 4-Tier On-Chip Weight Residency + 100% Lossless F8C12 Codec
// License        : SPDX-License-Identifier: MIT
// =====================================================================================================================
// Full openai-community/gpt2 autoregressive decode on a SINGLE NVIDIA B200 GPU (dual-die package, 2-Die PP):
//   Geometry     : 12L, H=768, FFN=3072, 12Q/12KV MHA (hd=64), tied wte padded 50,257 -> 50,272 (1,571 tiles/die),
//                  learned wpe (max_ctx=1024), defer-scalar 1-pass FP32 LayerNorm (eps=1e-5), gelu_new via MUFU.TANH,
//                  QKV/O/FC/DOWN biases, ZERO TMA descriptors, ZERO W13 engine, ZERO cross-die AllReduces.
//   2-Die PP     : Die 0 owns L0..L5  (3,456 stages = 60.75 MiB) + LM half 0 (1,571 stages = 27.62 MiB) = 88.37 MiB.
//                  Die 1 owns L6..L11 (3,456 stages = 60.75 MiB) + LM half 1 (1,571 stages = 27.62 MiB) = 88.37 MiB.
//                  Each die holds 5,027 contiguous F8C12 stages (18,432 B = 0x4800 B/stage; 12.02 bpw effective).
//   Policy L     : pin_idx = my_total_all - 1 - ord on BOTH dies (p_tier=21, cap=56): pins 100% of Die 0 LM & ~94-96%
//                  of Die 1 LM permanently on-chip; layers flow through Tier 4 persisting L2 APW + EFL2 tail.
//
// VERIFIED BENCHMARKS — Dual-Die Single-GPU (1x NVIDIA B200, 76/72 SKU, cluster=[2,1,1], cap=56, Policy L p_tier=21):
//   Model bytes  : 247,087,104 B raw BF16 (12.02 bpw F8C12); Equiv. Raw TB/s != Actual NCU DRAM TB/s!
//
//   Workload     Latency     Throughput     Equiv. BW   Notes
//   -----------  ----------  -------------  ----------  ---------------------------------------------------------------
//   c32_s16      99.64 us    10,036.5 t/s   2.480 eq    Short-ctx 16-step decode, 4w MHA fast path (t2/t3 skipped)
//   c32_s48      99.11 us    10,089.6 t/s   2.493 eq    NCU: 47.75 MB/st (-47.2% vs bf16), 0.454 TB/s act, L2=69.16%
//   c32_s127     102.54 us   9,752.3 t/s    2.410 eq    127-step decode (crosses cur_pos=128 into 12w split-K MHA)
//   c512_s16     127.20 us   7,861.4 t/s    1.942 eq    Mid-ctx 512 tok decode (split-K MHA up to 5 splits/head)
//   c896_s127    130.63 us   7,654.9 t/s    1.891 eq    Near-max-ctx (896..1023) decode, 12w MHA + EFL2 KV streaming
//
// HARDWARE FOOTPRINT & VERIFICATION:
//   Grid / Cluster  : 148 persistent CTAs on 1x B200 (76 Die 0, 72 Die 1), cluster=[2,1,1], 512 threads (16 warps)
//   Registers / Mem : REG=126/thread, 0 spills, 0 stack; SMEM=232,192 B (0x38b00 <= 232,448 B opt-in max, 51 mbarriers)
//   TMEM / I-Cache  : 512/512 TMEM cols (taddr == 0 invariant); 2,793 active / 2,808 ELF insns (~44 KiB)
//   Static Audits   : 0 hazards, 0 barrier_hazards, 0 pins overridden, 0 0x0211, 0 spills/stack
//   Correctness     : diff == 0.0 vs bf16 across all benchmarked shapes (100% lossless F8C12, ZERO skipped escapes)
//
// ---------------------------------------------------------------------------------------------------------------------
// TERMINOLOGY GLOSSARY
// ---------------------------------------------------------------------------------------------------------------------
//   ActSet          : Ping-pong global buffer (ActSet[step & 1], stride 0x30000 B at +0x1000) per die holding
//                     argmax_done, ln_part, h_buf, h_scaled, qkv_out, attn_out, mlp_act, and split-K attn_part.
//   TaskDesc        : 16B descriptor {w0, w1, w2, w3} in SMEM ring tq[0..3] (+0x480) published by W14:
//                     w0 = kind|(step<<8)|(local_layer<<24), w1 = tile|(stages<<16), w2 = n_splits, w3 = stage_idx.
//   Policy L        : Reverse pinning (pin_idx = my_total_all - 1 - ord) on BOTH dies so LM-head stages (always last
//                     in each step) claim the fastest tiers (TMEM -> SMEM -> RF -> L2 ELL2) across all steps.
//   F8C12           : 100%-lossless 12.02 bpw BF16 codec: 18,432 B/stage (3 x 2-wave blocks of 4 KiB low + 2 KiB nib)
//                     plus per-warp StageWarpMeta (32 B/stage) and cold escape pool (exact BF16 patches, 0 skipped).
//   F=8 Fake-M      : Folds 8 K-stripes (j=0..7) into BOTH M (16 rows x 8 = 128) and N (1 tok x 8 = 8) to fill SM100
//                     tcgen05's min-N=8 tensor width on batch-1 decode with fine 16-row CTA load balancing.
//   defer_ln        : Deferred-Scalar 1-pass FP32 LayerNorm: GEMVs run on unnormalized h*gamma; W15 computes s=inv_std
//                     & neg_t=-mean*inv_std once per LN site; W8..11 applies y*s + c_gamma*neg_t + c_beta in epilogue.
//   split-K MHA     : Long-context MHA (cur_pos > 192) splits 12 heads across 1..5 CTAs (max 60 <= 72 SMs), writing
//                     partial (O, m, l) to attn_part (+0x2a000) for lock-free online-softmax reduction on split 0.
//   APW / DualDie   : Access Policy Window persisting L2 cache pinning backed by DualDieContigBuffer contiguous per-die
//                     weight/meta layout (all 5,027 stages contiguous at w_own/em_own, stride 0x4800 B / 0x20 B).
//   mode bits       : ABI 0x400: bit0=no_tmem, bit1=no_smem, bit2=no_rf (mode=7 -> L2-only), [15:8]=l2_cap (0->56).
//
// ---------------------------------------------------------------------------------------------------------------------
// 5-ENGINE WARP-SPECIALIZED PERSISTENT PIPELINE (W13 EXITS IMMEDIATELY — ZERO TMA, ZERO W13 ENGINE)
// ---------------------------------------------------------------------------------------------------------------------
//   DualDieContigBuffer (w_own/em_own: 5,027 F8C12 stages/die, 18,432 B/stage)
//     |  Tier 4: L2 ELL2 (pin_idx in [21, l2_cap)) / EFL2 tail (>= l2_cap)
//     |  Tier 3: W0..7 RF_PIN (pins 19..20, 36 regs/warp) | Tier 2: SMEM (pins 8..18, 198 KiB)
//     v
//   [ENGINE 1: W0..7] ---> TMEM A-Ring (2x48 cols dynamic: 0, 48) + Static TMEM Pin (pins 0..7: 128 + pin_idx*48)
//    2 disjoint 4-warp     |  6 full-wave UTCHMMA (F=8 Fake-M, kIdesc=0x08020490)
//    F8C12 feeders; joins  v
//    W8..11 for 12w MHA  [ENGINE 2: W12] tcgen05 Tensor Core Engine (100% uniform UR loop)
//                            ^  layer_act[2] (0x1f00) & lm_act[2] (0x1300)        | TMEM D-Ring (2x16 cols: 96, 112)
//                            |  act_full[2][7] & lm_act_full[2]                   v
//   [ENGINE 3: W14] -------> [tq[0..3] SMEM ring (+0x480)]               [ENGINE 5: W8..11]
//    Static my_rank PP        |  zero ATOMG tickets!                       LDTM.x8 -> SHFL.BFLY -> defer_ln QKV/FC,
//    state machine (0..6)     v                                           Res+Bias+LN O/DOWN (PP handoffs),
//                           [ENGINE 4: W15]                               4w/12w split-K MHA, LM running argmax,
//                            cl=2 peer-split 3x LDG.128                   STEP_END cross-die argmax & 3x F8C12 embed
//                            VIMNMX3 polls + STAS.128 mcast                       |
//                            + 48-pair FP32 LN (MUFU.RSQ)                         v
//                                                                         ActState[step&1] (Die 0 <-> Die 1 PP + KV)
//
// ---------------------------------------------------------------------------------------------------------------------
// F=8 "FAKE-M" tcgen05 TS GEOMETRY & F8C12 100%-LOSSLESS CODEC + 4-TIER RESIDENCY HIERARCHY
// ---------------------------------------------------------------------------------------------------------------------
//   tcgen05.mma Geometry (kIdesc = 0x08020490: M=128, N=8, K=16, BF16->FP32):
//     - Matrix A (TMEM, M=128, K=16): 16 rows x 768 K = 6 full waves (48 cols/stage; dynamic slots at 0, 48).
//     - Matrix B (SMEM, K=16, N=8)  : 768 BF16 = 0x600 B chunk (SBO=8, LBO=8, no swizzle); B[0..3] + 2 waves reused.
//     - Matrix D (TMEM, 128x8, FP32): 2-slot D-ring (cols 96, 112); W8..11 drains LDTM.x8, 3x FSEL muxes col j, sums j.
//
//   F8C12 Stage Layout (18,432 B = 0x4800 B/stage, 3 x 2-wave blocks, ZERO skipped escapes):
//     - Block k (k=0..2, offset k*0x1800): 4 KiB low bytes (128 lanes x 32 B LDG.E.256) + 2 KiB packed nibbles
//       (128 lanes x 16 B LDG.E.128, lo nib = even wave, hi nib = odd wave).
//     - StageWarpMeta (32 B/stage at em_own + stage*32 + q*8): u32 esc_off, u32 (odd_hb<<24)|(even_hb<<24)|esc_cnt.
//       Note: unpacked BF16 byte = ((nib & 0x87) + hb4) merged with low byte via PRMT 0x5140/0x7362.
//     - Escape Pool (em_own + total_stages*32): u32 entries patching exact BF16 outliers via cold LDTM/PRMT/STTM.
//
//   4-Tier Hybrid On-Chip Weight Residency (Policy L: pin_idx = my_total_all - 1 - ord):
//     - Tier 1 (pin_idx  0.. 7): Unpacked BF16 in TMEM (8 x 48 = 384 cols at tmem[128+p*48]). Step >= 1: 0-cy W12 hit!
//     - Tier 2 (pin_idx  8..18): Packed F8C12 in SMEM (11 x 18 KiB = 198 KiB at +0x7300 + pin_meta at +0x01a0).
//     - Tier 3 (pin_idx 19..20): Packed F8C12 in W0..7 RF (R2..11 + R96..121, 36 regs/warp; meta in UR21:22).
//     - Tier 4 (pin_idx >=  21): Persisting L2 APW (DualDieContigBuffer): [21, l2_cap) ELL2, >= l2_cap EFL2 (cap=56).
//
// ---------------------------------------------------------------------------------------------------------------------
// 4-LEVEL SYNCHRONIZATION HIERARCHY (ZERO BAR.SYNC INSIDE DECODE LOOP)
// ---------------------------------------------------------------------------------------------------------------------
//   1. Intra-CTA (51 SMEM mbarriers at +0x000..+0x197):
//        a_full/empty[2] (W0..7<->W12), d_full/empty[2] (W12<->W8..11), tq_full/empty[4] (W14<->W0..12), w811_bar (16),
//        w011_bar (17, 12w MHA), layer_free/lm_free[2], lm_act_full[2], act_full[2][7], ln_st_ready[2][2],
//        ln_st_lm_rdy[2], w07_bar (45, step-0 smem_pin visibility), cl_lfree/cl_lmfree[2], cid_ready (50).
//   2. Intra-Cluster (cluster=[2,1,1], DSMEM peer bit 24):
//        Setup rank-0 claims cid and multicasts my_rank1 to rank-1 via STAS.128 (+0x590 / mbar 50).
//        W15 splits work: CTA 0 loads chunks 0..4 (or 0,2) & LM act; CTA 1 computes LN stats & loads chunks 5..6.
//        Peer chunks broadcast via STAS.128 + SYNCS.ARRIVE.TRANS64.RED (expect_tx hoisted to overlap LDG RTT).
//   3. Intra-Die (76/72 CTAs/die, lock-free sentinels + GPU atomics):
//        Exact +0.0 -> -0.0 canon (0x8000 BF16 / 0x80000000 FP32) lets +0.0 mean unwritten; W15 polls directly with
//        VIMNMX3.U16x2/U32 + 1-lane quiet backoff. W8..11 reduces 4 warps in SMEM -> 1 ATOMG.E.MAX.64/CTA.
//   4. Cross-Die (2-Die Pipeline Parallelism, Die 0 L0..5 <-> Die 1 L6..11):
//        Die 0 L5 DOWN writes h_scaled + ln_part + h_buf[0] into Die 1 ActState. Die 1 L11 DOWN writes h_scaled +
//        ln_part[2*half_l] into BOTH dies. End-of-step symmetric ATOMG.E.MAX.64 trades (val, ~tok) -> winner die runs
//        cold 3x unrolled F8C12 embedding lookup for step+1 directly into Die 0 ActSet[next&1].
//
// ---------------------------------------------------------------------------------------------------------------------
// MEMORY & REGISTER CONTRACTS (BYTE-EXACT TO THE SASS BELOW)
// ---------------------------------------------------------------------------------------------------------------------
//   Global Invariant Uniform Registers (hoisted in SETUP, preserved across engines):
//     UR0     = n_steps (>= 1)      UR1     = dispatch mask (setup)  UR2     = mode (pins & l2_cap)
//     UR3     = max_ctx             UR4     = half_l (6)             UR5     = lm_tiles16 (1,571)
//     UR6     = die_sms (76 or 72)  UR7     = my_total_all - 1       UR8:9   = act_peer (rw[side^1])
//     UR10:11 = act_own (rw[side])  UR12    = cluster_rank (0/1)     UR16    = CTA SMEM base (1024B-aligned)
//     UR17    = warp id (0..15)     UR24    = side (die 0 or 1)      UR25    = my_rank (cluster-paired)
//     UR42:43 = l2_evict_last       UR44:45 = l2_evict_first         R16/R17 = tid/lane, P4 = (lane == 0)
//
//   Kernel ABI c[0x0] (20 params, verified on sm_100a):
//     0x380:w0  0x388:w1  0x390:lm0  0x398:lm1  0x3a0:em0  0x3a8:em1  0x3b0:aux  0x3b8:aux_offs
//     0x3c0:rw0  0x3c8:rw1  0x3d0:sm_side  0x3d8:logits_out  0x3e0:out_tokens
//     0x3e8:half_l  0x3ec:lm_tiles16  0x3f0:max_ctx  0x3f4:pos  0x3f8:token_id  0x3fc:num_steps  0x400:mode
//
//   Dynamic SMEM (232,192 B = 0x38b00 <= 232,448 B opt-in max, base UR16; bit24 = cluster_rank):
//     0x0000..0x0197 : hardware mbarriers [0..50] (a/d/tq/w811/w011/free/act/ln_st/w07/cl_free/cid_ready)
//     0x01a0..0x02ff : pin_meta[0..10][4] (352 B cached StageWarpMeta for SMEM pins 8..18)
//     0x0300..0x047f : q_smem (+0x300), k_cur_smem (+0x380), v_cur_smem (+0x400)
//     0x0480..0x04bf : tq[4] (4 x 16B TaskDesc ring; w3 = stage_idx in 0..5026)
//     0x04c0..0x050b : aux_offs cache (19 x u32; [7]=o_b, [9]=down_b, [10]=wpe, [12]=ln_w, [13/15/17]=cgb)
//     0x0510..0x054f : h_local[4] (internal SMEM residuals between O and DOWN inside a die)
//     0x0550..0x058f : w07_save[8] (save {dyn_idx, ord} across 12w MHA)
//     0x0590..0x05af : CTA scalars {die_sms, my_rank, n_steps, half_l} (+0x590), teardown tmp (+0x5a0)
//     0x05b0..0x05ff : ln_st_smem[6] (+0x5b0..+0x5df), ln_red_smem[4] (+0x5e0..+0x5ff)
//     0x0600..0x12bf : mha_merge[12] (3,264 B) ALIASED w/ STEP_END wte decode buffer (+0x0600..+0x0bff)
//     0x1300..0x1ebf : lm_act[2] (2 x 0x600 = 3,072 B, 256B-aligned, gdesc_off 0x130)
//     0x1f00..0x72bf : layer_act[2] (2 x 0x2a00: 7 x 0x600 chunks, 256B-aligned, gdesc_off 0x1f0)
//     0x7300..0x38aff: smem_pin[0..10] (11 x 0x4800 = 198 KiB static packed F8C12 weight cache)
//
//   TMEM (128 lanes x 512 cols, taddr == 0 invariant):
//     cols   0.. 95 : Dynamic A-ring (2 x 48 cols: slot 0 at 0, slot 1 at 48)
//     cols  96..127 : Dynamic D-ring (2 x 16 cols FP32: slot 0 at 96, slot 1 at 112)
//     cols 128..511 : Static Tier-1 TMEM pins (8 x 48 cols unpacked BF16: pin_idx 0..7)
//
//   Global ActState per die (UR10:11 = act_own, UR8:9 = act_peer):
//     +0x000..+0x07f : persistent zero-cleared header | +0x080 cid_ctr | +0x100 all_done | +0x180/+0x1c0 td_arr
//     +0x200..+0x5ff : step_zero_arr[256] | +0x680 global_amx[2] | +0x700 die_amx[2] | +0x780/+0x800 amx_arr
//     +0x1000 / +0x31000 : ActSet[0..1] (stride 0x30000 B):
//       +0x0000 argmax_done | +0x0100 ln_part (stride 0x200) | +0x02000 h_buf (stride 0x1000)
//       +0x0f000 h_scaled (stride 0x800) | +0x16000 qkv_out (0x1400/L) | +0x1e000 attn_out (0x800/L)
//       +0x21000 mlp_act (0x1800/L) | +0x2a000 attn_part (12 x 0x440)
//     +0x61000 : KV cache ([half_l][12][2][max_ctx][64] BF16, 128 B/token)
//
// ---------------------------------------------------------------------------------------------------------------------
// 10 KEY ARCHITECTURAL TRICKS (CROSS-REFERENCED IN THE CODE BELOW)
// ---------------------------------------------------------------------------------------------------------------------
//   1. Policy L 4-Tier Zero-DRAM Hierarchy [ENGINE 1,2]: TMEM (0..7) + SMEM (8..18) + RF (19..20) + L2 APW [21,56).
//   2. 100%-Lossless F8C12 + Cold Escape Patcher [ENGINE 1,COLD]: 12.02 bpw, PRMT unpack, exact LDTM/PRMT/STTM fixups.
//   3. Zero TMA / Zero W13 / Static my_rank W14 [ENGINE 3]: Eliminates ATOMG ticket contention and TMA desc setup.
//   4. 2-Die Pipeline Parallelism w/ Zero AllReduces [ENGINE 5]: Only L5->L6 and L11->both-dies cross the die link.
//   5. Cluster=2 Peer-Split W15 + Hoisted expect_tx [ENGINE 4]: Overlaps DSMEM RED with LDG.E.128/64 polling RTT.
//   6. Internal SMEM Residuals (h_local) [ENGINE 5]: O<->DOWN stays inside CTA SMEM, skipping global +0.0f canon.
//   7. Per-Lane LM Running Argmax + 1-Atomic/CTA [ENGINE 5]: Zero SHFL inside 1,571-tile LM loop; 76 vs 304 atomics.
//   8. 16-Strided 4w/12w MHA + Phase-B2 Deferred KV [ENGINE 5]: Skips t2/t3 at c32; W11 overlaps K_cur/V_cur poll.
//   9. Amortized ActSet Zeroing + Early argmax_done [ENGINE 5]: Overlaps previous-step zeroing w/ LM & cold embed.
//  10. Unrolled 3x F8C12 Embed + Quiet 1-Lane Backoff [COLD]: 1-RTT 6x LDG.E.64 wte decode + 6x hoisted wpe/ln_1_w.
// =====================================================================================================================
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1000 && __CUDA_ARCH__ != 1030
#error "gpt2_124m_f8c12_mk requires sm_100a/sm_103a (B200/B300); sm_120a lacks tcgen05/TMEM."
#endif
using bf16 = __nv_bfloat16;

// =====================================================================================================================
// Static Constant-Bank Tables (`c[0x3]`, 656 B active in `k_124m`, ZERO extra kernel ABI parameters!)
// =====================================================================================================================
// Precomputes SM100 mbarrier init words (cluster_size=2), tcgen05 descriptors, L2 cache policy descriptors,
// TMEM alloc/dealloc masks, FP32 math constants (GELU, LayerNorm, attention scale), warp dispatch masks, and
// SMEM B-operand descriptor offsets so every engine reads constants via 0-cycle uniform LDCU/LDC.
// =====================================================================================================================
struct alignas(16) MkConst124M {
  uint64_t mbar_init[64];           // 0x0000..0x01ff: pre-encoded SM100 mbarriers [0..50] (cluster_size=2)
  uint2    tcgen05_idesc;           // 0x0200..0x0207: {0, 0x08020490}
  uint2    pad_0208;                // 0x0208..0x020f
  uint4    b_smem_desc_hi;          // 0x0210..0x021f: {0, 0x4008, 0, 0x4008}
  uint2    l2_evict_first;          // 0x0220..0x0227: {0, 0x12f00000}
  uint2    l2_evict_last;           // 0x0228..0x022f: {0, 0x14f00000}
  uint2    tmem_alloc_masks;        // 0x0230..0x0237: {0xffff, 0x1}
  uint2    tmem_dealloc_masks;      // 0x0238..0x023f: {0xffff0000, 0xfffffffe}
  uint2    argmax_init;             // 0x0240..0x0247: {-1e30f, 0}
  uint2    gelu_consts;             // 0x0248..0x024f: {sqrt(2/pi), 0.044715f}
  uint2    ln_consts;               // 0x0250..0x0257: {1/768, 1e-5f}
  uint2    attn_consts;             // 0x0258..0x025f: {log2(e)*0.125f, -1e30f}
  uint8_t  warp_dispatch[16];       // 0x0260..0x026f: W0..7=0, W8..11=2, W12=4, W13=8, W14=16, W15=32
  uint32_t cid_desc_off[8];         // 0x0270..0x028f: cid * 0x600 >> 4
};

static_assert(offsetof(MkConst124M, mbar_init)          == 0x0000, "mbar_init");
static_assert(offsetof(MkConst124M, tcgen05_idesc)      == 0x0200, "tcgen05_idesc");
static_assert(offsetof(MkConst124M, b_smem_desc_hi)     == 0x0210, "b_smem_desc_hi");
static_assert(offsetof(MkConst124M, l2_evict_first)     == 0x0220, "l2_evict_first");
static_assert(offsetof(MkConst124M, l2_evict_last)      == 0x0228, "l2_evict_last");
static_assert(offsetof(MkConst124M, tmem_alloc_masks)   == 0x0230, "tmem_alloc_masks");
static_assert(offsetof(MkConst124M, tmem_dealloc_masks) == 0x0238, "tmem_dealloc_masks");
static_assert(offsetof(MkConst124M, argmax_init)        == 0x0240, "argmax_init");
static_assert(offsetof(MkConst124M, gelu_consts)        == 0x0248, "gelu_consts");
static_assert(offsetof(MkConst124M, ln_consts)          == 0x0250, "ln_consts");
static_assert(offsetof(MkConst124M, attn_consts)        == 0x0258, "attn_consts");
static_assert(offsetof(MkConst124M, warp_dispatch)      == 0x0260, "warp_dispatch");
static_assert(offsetof(MkConst124M, cid_desc_off)       == 0x0270, "cid_desc_off");

constexpr MkConst124M make_mk_const_124m() {
  MkConst124M t{};
  for (uint32_t i = 0; i < 51u; ++i) {
    uint32_t exp = 1u;
    if (i < 2u || (i >= 6u && i < 8u) || i == 16u) exp = 4u;    // a_full[2], d_empty[2], w811_bar
    if (i == 45u) exp = 8u;                                     // w07_bar (+0x168, step-0 smem_pin sync)
    if (i >= 46u && i < 50u) exp = 2u;                          // cl_lfree[2], cl_lmfree[2]
    if (i == 17u) exp = 12u;                                    // w011_bar (+0x088, 12w MHA)
    if (i >= 12u && i < 16u) exp = 13u;                         // tq_empty[4]
    uint32_t enc = 0x100000u - exp;
    uint64_t w = (uint64_t(enc << 11) << 32) | uint64_t(enc << 1);
    // Start empty/free barriers in phase 1 so lap-0 TRYWAIT(expect=0) passes immediately.
    if ((i >= 2u && i < 4u) || (i >= 6u && i < 8u) || (i >= 12u && i < 16u) ||
        (i >= 19u && i < 23u)) {
      w |= (1ull << 63);
    }
    t.mbar_init[i] = w;
  }
  t.tcgen05_idesc      = {0u, 0x08020490u};
  t.b_smem_desc_hi     = {0u, 0x4008u, 0u, 0x4008u};
  t.l2_evict_first     = {0u, 0x12f00000u};
  t.l2_evict_last      = {0u, 0x14f00000u};
  t.tmem_alloc_masks   = {0xffffu, 0x1u};
  t.tmem_dealloc_masks = {0xffff0000u, 0xfffffffeu};
  t.argmax_init        = {0xf149f2cau, 0u};                     // {-1e30f, 0}
  t.gelu_consts        = {0x3f4c422au, 0x3d372713u};            // {sqrt(2/pi), 0.044715f}
  t.ln_consts          = {0x3aaaaaabU, 0x3727c5acu};             // {1/768, 1e-5f}
  t.attn_consts        = {0x3e38aa3bu, 0xf149f2cau};            // {log2(e)*0.125f, -1e30f}
  for (uint32_t w = 0; w < 16u; ++w) {
    t.warp_dispatch[w] = (w < 8u) ? 0u : (w < 12u) ? 2u : (w == 12u) ? 4u :
                         (w == 13u) ? 8u : (w == 14u) ? 16u : 32u;
  }
  for (uint32_t i = 0; i < 7u; ++i) t.cid_desc_off[i] = (i * 0x600u) >> 4;
  return t;
}

__constant__ MkConst124M k_124m = make_mk_const_124m();

extern "C" __global__ void __launch_bounds__(512, 1)
gpt2_124m_f8c12_mk(
    const bf16* __restrict__ w0,
    const bf16* __restrict__ w1,
    const bf16* __restrict__ lm0,
    const bf16* __restrict__ lm1,
    const uint32_t* __restrict__ em0,
    const uint32_t* __restrict__ em1,
    const bf16* __restrict__ aux,
    const uint32_t* __restrict__ aux_offs,
    uint8_t* __restrict__ rw0,
    uint8_t* __restrict__ rw1,
    const uint8_t* __restrict__ sm_side,
    float* __restrict__ logits_out,
    uint32_t* __restrict__ out_tokens,
    uint32_t half_l,
    uint32_t lm_tiles16,
    uint32_t max_ctx,
    uint32_t pos,
    uint32_t token_id,
    uint32_t num_steps,
    uint32_t mode) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint32_t sm_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("" : "+r"(sm_base) :: "memory");
  __sass__(in(sm = sm_base), force) {
    // =================================================================================================================
    // SETUP: SM/Die Identity, TMEM 512-col Alloc, Mbarrier Init, aux_offs Cache & 5-Engine Dispatch (W13 exits)
    //   - W0 counts die_sms, caches aux_offs[0..18] at SMEM +0x4c0, claims cluster-pair rank & writes +0x590.
    //   - W12 claims all 512 TMEM cols (taddr == 0 invariant) and records pool ownership in negative SMEM meta.
    //   - W0..1 bulk-init mbarriers [0..50], sync cluster=[2,1,1], broadcast rank1, compute UR7 = my_total - 1.
    // =================================================================================================================
    R2UR UR16, $sm                                      // CTA SMEM base -> UR16 (1024B-aligned)
    S2UR UR12, SR_CgaCtaId                              // UR12 = cluster CTA rank (0 or 1)
    S2R R16, SR_TID.X                                   // tid = threadIdx.x (0..511)
    LOP3.LUT R17, R16, 0x1f, RZ, 0xc0, !PT              // lane = tid & 31 (0..31)
    SHF.R.U32.HI R18, RZ, 0x5, R16                      // warp = tid >> 5 (0..15)
    R2UR UR17, R18                                      // uniform warp id -> UR17
    ISETP.EQ.U32.AND P4, PT, R17, RZ, PT                // P4 = (lane == 0), persistent
    S2R R22, SR_VIRTUALSMID                             // hardware virtual SM id
    LDCU.64 UR22, c[0x0][0x3d0]                         // sm_side table ptr (64b)
    LDG.E.U8.CONSTANT R22, [R22.U32+UR22]               // sm_side[smid] = (side<<7)|rank
    R2UR UR25, R22                                      // uniform sm_entry
    USHF.R.U32.HI UR24, URZ, 0x7, UR25                  // UR24 = side (die 0 or 1)
    ULOP3.LUT UR25, UR25, 0x7f, URZ, 0xc0, !UPT         // UR25 = initial rank (low 7b)
    USHF.L.U32 UR30, UR24, 0x3, URZ                     // side * 8 B (c[0x0] table off)
    LDCU.64 UR4, c[0x0][0x3e8]                          // {UR4=half_l, UR5=lm_tiles16}
    LDCU UR3, c[0x0][0x3f0]                             // UR3 = max_ctx
    LDCU UR0, c[0x0][0x3fc]                             // UR0 = num_steps
    LDCU UR2, c[0x0][0x400]                             // UR2 = mode (pins | l2_cap<<8)
    LDCU.64 UR34, c[0x0][UR30+0x3c0]                    // rw_own = rw[side]
    ULOP3.LUT UR30, UR30, 0x8, URZ, 0x3c, !UPT          // (side ^ 1) * 8 B
    UIADD3.64 UR10, UPT, UPT, UR34, 0x0, URZ            // UR10:11 = act_own (rw[side])
    LDCU.64 UR32, c[0x0][UR30+0x3c0]                    // rw_peer = rw[side ^ 1]
    UIADD3.64 UR8, UPT, UPT, UR32, 0x0, URZ             // UR8:9 = act_peer (rw[side^1])
    UISETP.EQ.U32.AND UP0, UPT, UR17, 0xc, UPT          // UP0 = (warp == 12)
    UISETP.NE.U32.AND UP1, UPT, UR17, URZ, UPT          // UP1 = (warp != 0)
    BRA.U UP0, pp_setup_w12_tmem                        // W12 claims 512 TMEM cols
    BRA.U UP1, pp_setup_init_mbar                       // W1..15 skip W0 scalar setup

    // W0 counts die_sms, caches aux_offs[0..18] at SMEM +0x4c0, writes CTA scalars at +0x590.
    MOV R28, RZ                                         // die_sms = 0
    UIADD3 UR30, UPT, UPT, UR22, 0x100, URZ             // sm_side end ptr (+256 B)
    pp_setup_cnt_loop:
    LDG.E.U8.CONSTANT R26, [R17.U32+UR22]               // load sm_side[k*32 + lane]
    SHF.R.U32.HI R27, RZ, 0x7, R26                      // entry >> 7 (die side bit)
    UIADD3.64 UR22, UPT, UPT, UR22, 0x20, URZ           // advance sm_side ptr by 32 B
    UISETP.NE.U32.AND UP0, UPT, UR22, UR30, UPT         // UP0 = more 32-SM chunks
    ISETP.NE.U32.AND P0, PT, R26, 0xff, PT              // P0 = (entry != 0xff valid)
    ISETP.EQ.U32.AND P0, PT, R27, UR24, P0              // P0 &= (entry_side == UR24)
    VOTE.ANY R26, PT, P0                                // ballot matching SMs in chunk
    POPC R26, R26                                       // count matching SMs
    IADD3 R28, R28, R26, RZ                             // die_sms += popc
    BRA.U UP0, pp_setup_cnt_loop                        // next 32-SM chunk
    LDCU.64 UR28, c[0x0][0x3b8]                         // aux_offs ptr (19 x u32)
    ISETP.LT.U32.AND P0, PT, R17, 0x13, PT              // P0 = (lane < 19)
    @P0 SHF.L.U32 R27, R17, 0x2, RZ                     // aux_offs byte off = lane * 4
    @P0 LDG.E.CONSTANT R26, [R27.U32+UR28]              // load aux_offs[lane]
    @P0 STS [R27+UR16+0x4c0], R26                       // cache at SMEM +0x4c0
    UISETP.EQ.U32.AND UP0, UPT, UR0, URZ, UPT           // UP0 = (num_steps == 0)
    @UP0 UMOV UR0, 0x1                                  // clamp num_steps >= 1
    UISETP.NE.U32.AND UP0, UPT, UR12, URZ, UPT          // UP0 = (cluster_rank != 0)
    BRA.U UP0, pp_setup_init_mbar                       // rank 1 waits for cid from rank 0
    MOV R25, 0x1                                        // atomic inc = 1
    @P4 ATOMG.E.ADD.STRONG.GPU PT, R29, [RZ.U32+UR10+0x080], R25 // claim cluster-pair cid (+0x080)
    SHFL.IDX PT, R29, R29, RZ, 0x1f                     // broadcast cid across warp
    SHF.L.U32 R29, R29, 0x1, RZ                         // my_rank0 = cid << 1
    MOV R30, UR0                                        // R30 = n_steps
    MOV R31, UR4                                        // R31 = half_l
    @P4 STS.128 [UR16+0x590], R28                       // save {die_sms,rank0,steps,half_l}
    BRA.U pp_setup_init_mbar                            // join mbarrier init

    pp_setup_w12_tmem:
    UMOV UR22, 0x10                                     // 16 x 32 = 512 TMEM cols
    pp_setup_tmem_retry:
    DEPBAR.LE SB0, 0x36                                 // alloc barrier check (SB0)
    UTCATOMSWS.FIND_AND_SET.ALIGN UP1, UR20, UR22       // claim 512 cols (taddr == 0)
    BRA.U UP1, pp_setup_tmem_ok                         // TMEM alloc succeeded
    NANOSLEEP 0x64                                      // yield 100ns before retry
    BRA.U pp_setup_tmem_retry                           // retry TMEM alloc
    pp_setup_tmem_ok:
    LDC.64 R22, c[0x3][0x230]                           // {0xffff col_mask, 0x1 owner}
    @P4 ATOMS.OR RZ, [UR16-0x3ac], R22                  // set TMEM col mask (-0x3ac)
    @P4 ATOMS.OR RZ, [UR16-0x3a8], R23                  // set TMEM owner bit (-0x3a8)
    UVIRTCOUNT.DEALLOC.SMPOOL 0x80                      // relinquish TMEM alloc permit
    @P4 STS.U8 [UR16-0x3a4], R23                        // mark permit relinquished

    pp_setup_init_mbar:
    ISETP.LT.U32.AND P0, PT, R16, 0x33, PT              // P0 = (tid < 51) mbarriers
    SHF.L.U32 R22, R16, 0x3, RZ                         // mbar byte off = tid * 8
    @P0 LDC.64 R24, c[0x3][R22]                         // load pre-encoded mbarrier word
    @P0 STS.64 [R22+UR16], R24                          // store mbar[tid] at UR16+tid*8
    FENCE.VIEW.ASYNC.S                                  // fence mbarrier init (async.s)
    SYNCS.CCTL.IVALL                                    // invalidate async L1 cache
    BAR.SYNC 0x0                                        // sync W0 scalars, W12 TMEM, mbars
    UCGABAR_ARV                                         // cluster barrier arrive (cl=2)
    UCGABAR_WAIT                                        // cluster barrier wait (cl=2)
    CCTL.IVALL                                          // invalidate L1 after cluster sync
    // CTA 0 sends {die_sms, (cid<<1)|1, n_steps, half_l} to CTA 1 +0x590 / mbar[50] (+0x190).
    UISETP.NE.U32.AND UP0, UPT, UR12, URZ, UPT          // UP0 = (cluster_rank != 0)
    BRA.U UP0, pp_setup_c1_wait_cid                     // rank 1 waits on mbar 50 (+0x190)
    UISETP.NE.U32.AND UP0, UPT, UR17, URZ, UPT          // UP0 = (warp != 0)
    BRA.U UP0, pp_setup_cid_ready                       // non-W0 waits at cid_ready
    LDS.128 R28, [UR16+0x590]                           // load {die_sms,rank0,steps,half_l}
    LOP3.LUT R29, R29, 0x1, RZ, 0xfc, !PT               // my_rank1 = (cid << 1) | 1
    ULOP3.LUT UR31, UR16, 0x00ffffff, URZ, 0xc0, !UPT   // strip cluster rank bit 24
    UIADD3 UR31, UPT, UPT, UR31, 0x01000000, URZ        // peer rank-1 SMEM base (bit24=1)
    UIADD3 UR32, UPT, UPT, UR31, 0x590, URZ             // peer &scalars (+0x590)
    MOV R26, UR32                                       // R26 = peer scalars dst
    UIADD3 UR32, UPT, UPT, UR31, 0x190, URZ             // peer &cid_ready mbar (+0x190)
    MOV R27, UR32                                       // R27 = peer mbar addr
    MOV R25, 0x10                                       // expect_tx = 16 B
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R27+URZ], R25     // arm peer expect_tx=16 RED
    @P4 STAS.128 [R26.64], R28                          // send scalars to rank 1 via STAS
    BRA.U pp_setup_cid_ready                            // done sending rank1 scalars
    pp_setup_c1_wait_cid:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x190], RZ // wait cid_ready mbar (+0x190)
    @!P0 BRA.U.ANY pp_setup_c1_wait_cid                 // spin until rank 0 STAS arrives
    pp_setup_cid_ready:
    // Load persistent scalars & cache policies into URs shared across all engines.
    LDCU.64 UR42, c[0x3][0x228]                         // UR42:43 = L2::evict_last
    LDCU.64 UR44, c[0x3][0x220]                         // UR44:45 = L2::evict_first
    LDS.128 R28, [UR16+0x590]                           // load {die_sms,rank,steps,half_l}
    R2UR UR6, R28                                       // UR6 = die_sms
    R2UR UR25, R29                                      // UR25 = cluster-paired my_rank
    R2UR UR0, R30                                       // UR0 = n_steps (>= 1)
    // Compute UR7 = my_total_all - 1 (layers + LM) for Policy L reverse pinning.
    UMOV UR30, URZ                                      // UR30 = per-layer stage count = 0
    UISETP.GE.U32.AND UP1, UPT, UR25, 0x30, UPT         // UP1 = (my_rank >= 48)
    UIADD3 UR31, UPT, UPT, UR25, -0x30, URZ             // r - 48
    UIADD3 UR32, UPT, UPT, UR6, -0x30, URZ              // S - 48
    @!UP1 UIADD3 UR31, UPT, UPT, UR25, UR32, URZ        // t0 = (r-48) mod S (QKV rot)
    UISETP.LT.U32.AND UP0, UPT, UR31, 0x90, UPT         // QKV wave 0: t0 < 144?
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ          // ++stage_count for QKV wave 0
    UISETP.GE.U32.AND UP1, UPT, UR31, 0xc, UPT          // UP1 = !is_attn (t0 >= 12)
    UIADD3 UR32, UPT, UPT, UR6, -0xc, URZ               // qkv_stride = S - 12
    UIADD3 UR31, UPT, UPT, UR31, UR32, URZ              // t0 + (S - 12)
    UISETP.LT.U32.AND UP0, UPT, UR31, 0x90, UP1         // QKV wave 1 (non-ATTN SM only)
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ          // ++stage_count for QKV wave 1
    UIADD3 UR31, UPT, UPT, UR31, UR32, URZ              // t0 + 2*(S - 12)
    UISETP.LT.U32.AND UP0, UPT, UR31, 0x90, UP1         // QKV wave 2 (non-ATTN SM only)
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ          // ++stage_count for QKV wave 2
    UISETP.LT.U32.AND UP0, UPT, UR25, 0xc0, UPT         // FC wave 0: r < 192?
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ          // ++stage_count for FC wave 0
    UIADD3 UR31, UPT, UPT, UR25, UR6, URZ               // r + S
    UISETP.LT.U32.AND UP0, UPT, UR31, 0xc0, UPT         // FC wave 1: r + S < 192?
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ          // ++stage_count for FC wave 1
    UIADD3 UR31, UPT, UPT, UR31, UR6, URZ               // r + 2*S
    UISETP.LT.U32.AND UP0, UPT, UR31, 0xc0, UPT         // FC wave 2: r + 2*S < 192?
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ          // ++stage_count for FC wave 2
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x30, UPT         // O (+1) + DOWN (+4) iff r < 48
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x5, URZ          // add 5 stages (O + 4 DOWN)
    UIMAD UR30, UR30, UR4, URZ                          // layer stages = per_layer * half_l
    UMOV UR31, UR25                                     // t = my_rank (LM stage loop)
    pp_setup_lm_cnt:
    UISETP.LT.U32.AND UP0, UPT, UR31, UR5, UPT          // t < lm_tiles16?
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ          // ++total_stages for LM tile
    @UP0 UIADD3 UR31, UPT, UPT, UR31, UR6, URZ          // t += die_sms
    BRA.U UP0, pp_setup_lm_cnt                          // next LM tile owned by this SM
    UIADD3 UR7, UPT, UPT, UR30, -0x1, URZ               // UR7 = my_total_all - 1 (Policy L)
    LDCU.U8 UR1, c[0x3][UR17+0x260]                     // warp_dispatch[warp] bitmask
    ULOP3.LUT UP0, URZ, UR1, 0x2, URZ, 0xc0, !UPT       // UP0 = W8..11 (mask 0x2)
    ULOP3.LUT UP1, URZ, UR1, 0x4, URZ, 0xc0, !UPT       // UP1 = W12 (mask 0x4)
    ULOP3.LUT UP2, URZ, UR1, 0x8, URZ, 0xc0, !UPT       // UP2 = W13 (mask 0x8, unused)
    ULOP3.LUT UP3, URZ, UR1, 0x10, URZ, 0xc0, !UPT      // UP3 = W14 (mask 0x10)
    ULOP3.LUT UP4, URZ, UR1, 0x20, URZ, 0xc0, !UPT      // UP4 = W15 (mask 0x20)
    UMOV UR19, URZ                                      // UR19 = tq_seq = 0
    BRA.U UP0, pp_eng_w811                              // dispatch W8..11 epilogue engine
    BRA.U UP1, pp_eng_w12                               // dispatch W12 tcgen05 engine
    BRA.U UP2, pp_w13_exit                              // dispatch W13 straight to exit
    BRA.U UP3, pp_eng_w14                               // dispatch W14 static task feeder
    BRA.U UP4, pp_eng_w15                               // dispatch W15 act+LN engine
    BRA.U pp_eng_w07                                    // dispatch W0..7 F8C12 feeder

    pp_w13_exit:
    BRA.U pp_teardown                                   // W13 waits at final BAR.SYNC

    // =================================================================================================================
    // ENGINE 1: [W0..7] Hybrid F8C12 Feeder (p_tier=21 Policy L: 8 TMEM + 11 SMEM + 2 RF + Belady-Capped L2 >= 21)
    //   Two disjoint 4-warp sets (set 0 = W0..3, set 1 = W4..7) stream 18 KiB F8C12 stages -> 48 TMEM cols.
    //   Persistent regs: R12:13=w_own+lane128*32, R14:15=w_own+lane128*16, R18:19=em_own+q*8,
    //                    R20=lane128*16, R122:123=esc_pool_own, R2..11+R96..121=RF_PIN (pins 19..20).
    //   Persistent URs : UR18=q (0..3), UR20=my_set (0/1), UR21:22=RF_PIN meta,
    //                    UR26=dyn_idx (monotonic), UR27=ord (per-step), UR28=w011_bar_ph.
    // =================================================================================================================
    pp_eng_w07:
    ULOP3.LUT UR18, UR17, 0x3, URZ, 0xc0, !UPT          // UR18 = q = warp & 3 (0..3)
    USHF.R.U32.HI UR20, URZ, 0x2, UR17                  // UR20 = my_set (0=W0..3, 1=W4..7)
    ISETP.EQ.U32.AND P5, PT, RZ, UR18, P4               // P5 = (q == 0 && lane == 0)
    USHF.L.U32 UR30, UR24, 0x3, URZ                     // side * 8 B (hoisted for LDCU)
    USHF.L.U32 UR34, UR18, 0x5, URZ                     // q * 32
    IADD3 R20, R17, UR34, RZ                            // lane128 = q*32 + lane (0..127)
    SHF.L.U32 R21, R20, 0x4, RZ                         // R21 = lane128 * 16 B (nib/smem)
    SHF.L.U32 R20, R20, 0x5, RZ                         // R20 = lane128 * 32 B (low)
    LDCU.64 UR32, c[0x0][UR30+0x380]                    // w_own = w[side] (5,027 stages)
    LDCU.64 UR34, c[0x0][UR30+0x3a0]                    // em_own = em[side] (meta+esc)
    IADD3 R12, P0, PT, R20, UR32, RZ                    // low base lo + lane128*32
    IADD3.X R13, PT, PT, RZ, UR33, RZ, P0, !PT          // R12:13 = w_own + lane128*32
    IADD3 R14, P0, PT, R21, UR32, RZ                    // nib base lo + lane128*16
    IADD3.X R15, PT, PT, RZ, UR33, RZ, P0, !PT          // R14:15 = w_own + lane128*16
    MOV R20, R21                                        // R20 = lane128*16 (SMEM pin off)
    USHF.L.U32 UR36, UR18, 0x3, URZ                     // q * 8 B (meta off)
    MOV R18, UR36                                       // R18 = q * 8
    IADD3 R18, P0, PT, R18, UR34, RZ                    // meta base lo + q*8
    IADD3.X R19, PT, PT, RZ, UR35, RZ, P0, !PT          // R18:19 = em_own + q*8
    UIMAD UR36, UR4, 0x240, UR5                         // total_stages = half_l*576 + lm
    UIMAD.WIDE.U32 UR36, UR36, 0x20, UR34               // esc_pool = em_own + tot*32
    MOV R122, UR36                                      // R122 = esc_pool lo
    MOV R123, UR37                                      // R123 = esc_pool hi
    UMOV UR26, URZ                                      // UR26 = dyn_idx = 0 (monotonic)
    UMOV UR27, URZ                                      // UR27 = ord = 0 (per-step)
    UMOV UR28, URZ                                      // UR28 = w011_bar_phase = 0

    // -----------------------------------------------------------------------------------------------------------------
    // SHARED TASK DEQUEUE: tq[0..3] SMEM Ring (+0x480) — Used by W0..7 (0), W8..11 (2), and W12 (4)
    // -----------------------------------------------------------------------------------------------------------------
    pp_tq_dequeue:
    ULOP3.LUT UR38, UR19, 0x3, URZ, 0xc0, !UPT          // tq_slot = tq_seq & 3
    USHF.R.U32.HI UR39, URZ, 0x2, UR19                  // tq_lap = tq_seq >> 2
    ULEA UR38, UR38, UR16, 0x3                          // UR38 = &tq_full[slot] base
    USHF.L.U32 UR39, UR39, 0x1f, URZ                    // expect_phase = lap << 31
    MOV R28, UR39                                       // R28 = tq_full phase bit
    pp_wait_tq_full:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR38+0x40], R28 // wait tq_full[slot] (+0x40)
    @!P0 BRA.U.ANY pp_wait_tq_full                      // spin until W14 pushes TaskDesc
    ULOP3.LUT UR50, UR19, 0x3, URZ, 0xc0, !UPT          // tq_slot = tq_seq & 3
    ULEA UR50, UR50, UR16, 0x4                          // UR50 = &tq[slot] base (+0x480)
    LDS.128 R28, [UR50+0x480]                           // load 16B TaskDesc {w0,w1,w2,w3}
    R2UR UR47, R28                                      // UR47 = w0 (kind|step|layer)
    R2UR UR49, R29                                      // UR49 = w1 (tile | stages<<16)
    R2UR UR51, R30                                      // UR51 = w2 (n_splits)
    R2UR UR55, R31                                      // UR55 = w3 (base stage_idx)
    UIADD3 UR19, UPT, UPT, UR19, 0x1, URZ               // ++tq_seq
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR38+0x60], RZ   // arrive tq_empty[slot] (+0x60)
    USHF.R.U32.HI UR52, URZ, 0x8, UR47                  // shift w0 >> 8
    ULOP3.LUT UR52, UR52, 0xffff, URZ, 0xc0, !UPT       // UR52 = step (16b)
    USHF.R.U32.HI UR48, URZ, 0x18, UR47                 // UR48 = local_layer (8b)
    ULOP3.LUT UR47, UR47, 0xff, URZ, 0xc0, !UPT         // UR47 = kind (8b)
    USHF.R.U32.HI UR50, URZ, 0x10, UR49                 // UR50 = stages_in_task (or sp)
    ULOP3.LUT UR49, UR49, 0xffff, URZ, 0xc0, !UPT       // UR49 = tile_idx (or hd)
    LDCU.U8 UR46, c[0x3][UR17+0x260]                    // reload warp_dispatch[warp]
    UISETP.EQ.U32.AND UP1, UPT, UR46, 0x4, UPT          // UP1 = W12?
    UISETP.EQ.U32.AND UP2, UPT, UR46, 0x2, UPT          // UP2 = W8..11?
    BRA.U UP1, pp_w12_dispatch                          // W12 -> pp_w12_dispatch
    BRA.U UP2, pp_w811_dispatch                         // W8..11 -> pp_w811_dispatch

    // ---- W0..7 task dispatch ----
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x7, UPT          // UP0 = KIND_DONE (7)
    BRA.U UP0, pp_teardown                              // exit to teardown on DONE
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x6, UPT          // UP0 = KIND_STEP_END (6)
    BRA.U UP0, pp_w07_step_end                          // step-0 smem_pin sync & reset ord
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x1, UPT          // UP0 = KIND_ATTN (1)
    BRA.U UP0, pp_w07_check_attn12                      // join 12w MHA if cur_pos >= 128
    UISETP.NE.U32.AND UP4, UPT, UR52, URZ, UPT          // UP4 = (step > 0) (kept in cold)
    UMOV UR31, UR50                                     // UR31 = stages remaining
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x5, UPT          // UP0 = KIND_LM (5)
    UMOV UR60, 0x1                                      // layer stage stride = 1
    @UP0 UMOV UR60, UR6                                 // LM stage stride = die_sms
    ULEA UR34, UR20, UR16, 0x3                          // UR34 = &a_full[my_set]

    // -----------------------------------------------------------------------------------------------------------------
    // W0..7 STAGE LOOP: Policy L Tier Routing (TMEM 0..7 | SMEM 8..18 | RF 19..20 | L2 ELL2/EFL2 >= 21)
    // -----------------------------------------------------------------------------------------------------------------
    pp_w07_stage_loop:
    // Policy L (both dies): pin_idx = my_total_all - 1 - ord (puts 94-100% of LM on-chip on BOTH dies!).
    UIADD3 UR29, UPT, UPT, UR7, -UR27, URZ              // UR29 = pin_idx = tot-1-ord
    // Re-read mode bits (patch_escapes uses UP5/UP6): UP5=no_tmem, UP6=no_smem, UP2=no_rf.
    ULOP3.LUT UP5, URZ, UR2, 0x1, URZ, 0xc0, !UPT       // UP5 = mode.no_tmem (bit 0)
    ULOP3.LUT UP6, URZ, UR2, 0x2, URZ, 0xc0, !UPT       // UP6 = mode.no_smem (bit 1)
    ULOP3.LUT UP2, URZ, UR2, 0x4, URZ, 0xc0, !UPT       // UP2 = mode.no_rf (bit 2)
    // owner_set = pin_idx & 1 (0..7 is even -> pins 19=W4..7, 20=W0..3 locked across ALL steps!).
    ULOP3.LUT UR36, UR29, 0x1, URZ, 0xc0, !UPT          // owner_set = pin_idx & 1
    UISETP.EQ.U32.AND UP1, UPT, UR36, UR20, UPT         // UP1 = (owner_set == my_set)
    BRA.U !UP1, pp_w07_next_stage                       // skip stage owned by peer set
    // Tier 1 (TMEM, unpacked BF16!): pin_idx < 8 && !no_tmem_pin. Step >= 1 SKIPS W0..7 completely!
    UISETP.LT.U32.AND UP0, UPT, UR29, 0x8, UPT          // pin_idx < 8 (Tier 1 TMEM)?
    UPLOP3.LUT UP0, UPT, UP0, !UP5, UPT, 0xc0, 0x0      // UP0 = use_tmem_pin
    UPLOP3.LUT UP1, UPT, UP0, UP4, UPT, 0xc0, 0x0       // UP1 = tmem_pin_hit (step > 0)
    BRA.U UP1, pp_w07_next_stage                        // step>=1 TMEM hit: skip W0..7!
    // Dynamic stage: claim current my_a_lap, advance my_a_lap (matches W12 a_lap0/a_lap1!).
    UMOV UR59, UR26                                     // UR59 = my_a_lap for wait
    UIADD3 UR26, UPT, UPT, UR26, 0x1, URZ               // ++dyn_idx (dynamic stage)
    // Destination TMEM col: static unpacked pin (128 + pin_idx*48) vs dynamic A-ring (my_set*48).
    UIMAD UR54, UR20, 0x30, URZ                         // dyn A col = my_set * 48
    UIMAD UR38, UR29, 0x30, URZ                         // pin_idx * 48
    UIADD3 UR38, UPT, UPT, UR38, 0x80, URZ              // static A col = 128 + pin_idx*48
    @UP0 UMOV UR54, UR38                                // UR54 = dest TMEM col
    // Tier 2 (SMEM, packed F8C12): pin_idx in 8..18 && !no_smem_pin (11 x 18 KiB = 198 KiB at +0x7300!).
    UISETP.GE.U32.AND UP1, UPT, UR29, 0x8, UPT          // pin_idx >= 8?
    UISETP.LT.U32.AND UP1, UPT, UR29, 0x13, UP1         // pin_idx < 19 (Tier 2 SMEM)?
    UPLOP3.LUT UP1, UPT, UP1, !UP6, UPT, 0xc0, 0x0      // UP1 = use_smem_pin (8..18)
    UPLOP3.LUT UP3, UPT, UP1, UP4, UPT, 0xc0, 0x0       // UP3 = smem_pin_hit (step > 0)
    BRA.U UP3, pp_w07_load_smem_pin                     // step>=1 Tier 2 hit -> SMEM
    // Tier 3 (RF, packed F8C12): pin_idx in 19..20 && !no_rf_pin (R2..11 + R96..121, meta UR21:22!).
    UISETP.GE.U32.AND UP3, UPT, UR29, 0x13, UPT         // pin_idx >= 19?
    UISETP.LT.U32.AND UP3, UPT, UR29, 0x15, UP3         // pin_idx < 21 (Tier 3 RF)?
    UPLOP3.LUT UP3, UPT, UP3, !UP2, UPT, 0xc0, 0x0      // UP3 = use_rf_pin (19..20)
    UPLOP3.LUT UP2, UPT, UP3, UP4, UPT, 0xc0, 0x0       // UP2 = rf_pin_hit (step > 0)
    BRA.U UP2, pp_w07_load_rf_pin                       // step>=1 Tier 3 hit -> RF_PIN
    // Global F8C12 load: Block 0 -> W2, Blocks 1+2 -> W4, StageWarpMeta -> W3 (36 regs R32..R67).
    MOV R22, UR55                                       // R22 = stage_idx (low ptr)
    MOV R24, UR55                                       // R24 = stage_idx (nib ptr)
    MOV R30, UR55                                       // R30 = stage_idx (meta ptr)
    IMAD.WIDE.U32 R22, R22, 0x4800, R12                 // R22:23 = low_ptr + stg*0x4800
    IMAD.WIDE.U32 R24, R24, 0x4800, R14                 // R24:25 = nib_ptr + stg*0x4800
    IMAD.WIDE.U32 R30, R30, 0x20, R18                   // R30:31 = meta_ptr + stg*0x20
    // EFL2 for step-0 fill (pin_idx < 21) OR Belady-capped tail (pin_idx >= l2_cap); ELL2 for [21, l2_cap)!
    UPLOP3.LUT UP2, UPT, UP0, UP1, UP3, 0xfe, 0x0       // UP2 = any_pin_fill (step 0)
    USHF.R.U32.HI UR38, URZ, 0x8, UR2                   // mode >> 8
    ULOP3.LUT UR38, UR38, 0xff, URZ, 0xc0, !UPT         // UR38 = l2_cap (mode[15:8])
    UISETP.EQ.U32.AND UP5, UPT, UR38, URZ, UPT          // UP5 = (l2_cap == 0)
    @UP5 UMOV UR38, 0x38                                // default l2_cap = 56 (0x38)
    UISETP.GE.U32.AND UP5, UPT, UR29, UR38, UPT         // UP5 = (pin_idx >= l2_cap)
    UPLOP3.LUT UP2, UPT, UP2, UP5, UPT, 0xfc, 0x0       // UP2 = pin_fill || >= l2_cap
    BRA.U !UP2, pp_w07_ldg_evict_last                   // ELL2 for [21, l2_cap)
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R36, R32, desc[UR44][R22.64] {S4 W2 R- B0,1,2,3,4,5} // EFL2 b0 low (W2)
    LDG.E.NA.LTC256B.128.CONSTANT R56, desc[UR44][R24.64+0x1000] {S4 W2 R- B-} // EFL2 b0 nib (W2)
    LDG.E.64.CONSTANT R26, desc[UR42][R30.64] {S4 W3 R- B-} // meta 64b (W3)
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R44, R40, desc[UR44][R22.64+0x1800] {S4 W4 R- B-} // EFL2 b1 low (W4)
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R52, R48, desc[UR44][R22.64+0x3000] {S4 W4 R- B-} // EFL2 b2 low (W4)
    LDG.E.NA.LTC256B.128.CONSTANT R60, desc[UR44][R24.64+0x2800] {S4 W4 R- B-} // EFL2 b1 nib (W4)
    LDG.E.NA.LTC256B.128.CONSTANT R64, desc[UR44][R24.64+0x4000] {S1 W4 R- B-} // EFL2 b2 nib (W4)
    BRA.U pp_w07_ldg_done                               // check step-0 pin fill
    pp_w07_ldg_evict_last:
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R36, R32, desc[UR42][R22.64] {S4 W2 R- B0,1,2,3,4,5} // ELL2 b0 low (W2)
    LDG.E.NA.LTC256B.128.CONSTANT R56, desc[UR42][R24.64+0x1000] {S4 W2 R- B-} // ELL2 b0 nib (W2)
    LDG.E.64.CONSTANT R26, desc[UR42][R30.64] {S4 W3 R- B-} // meta 64b (W3)
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R44, R40, desc[UR42][R22.64+0x1800] {S4 W4 R- B-} // ELL2 b1 low (W4)
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R52, R48, desc[UR42][R22.64+0x3000] {S4 W4 R- B-} // ELL2 b2 low (W4)
    LDG.E.NA.LTC256B.128.CONSTANT R60, desc[UR42][R24.64+0x2800] {S4 W4 R- B-} // ELL2 b1 nib (W4)
    LDG.E.NA.LTC256B.128.CONSTANT R64, desc[UR42][R24.64+0x4000] {S1 W4 R- B-} // ELL2 b2 nib (W4)
    BRA.U pp_w07_unpack_prep                            // ELL2 never fills pins
    pp_w07_ldg_done:
    // Step 0 SMEM-pin fill (pin_idx in 8..18) or RF-pin fill (pin_idx in 19..20)!
    BRA.U !UP1, pp_w07_chk_rf_fill                      // not SMEM pin -> check RF
    UIADD3 UR38, UPT, UPT, UR29, -0x8, URZ              // smem_pin_idx = pin_idx - 8
    UIMAD UR37, UR38, 0x20, UR16                        // pin_meta base + idx*32
    ULEA UR37, UR18, UR37, 0x3                          // &pin_meta[idx][q] (+0x01a0)
    UIMAD UR38, UR38, 0x4800, UR16                      // smem_pin base + idx*0x4800
    UIADD3 UR38, UPT, UPT, UR38, 0x7300, URZ            // &smem_pin[idx] (+0x7300)
    @P4 STS.64 [UR37+0x01a0], R26 {S2 W- R5 B3}         // save meta (wait W3 -> B3)
    STS.128 [R20+UR38], R32 {S4 W- R5 B2,4}             // save b0 low lo (wait W2 -> B2,4)
    STS.128 [R20+UR38+0x0800], R36 {S4 W- R5 B-}        // save b0 low hi (+0x0800)
    STS.128 [R20+UR38+0x1000], R40 {S4 W- R5 B-}        // save b1 low lo (+0x1000)
    STS.128 [R20+UR38+0x1800], R44 {S4 W- R5 B-}        // save b1 low hi (+0x1800)
    STS.128 [R20+UR38+0x2000], R48 {S4 W- R5 B-}        // save b2 low lo (+0x2000)
    STS.128 [R20+UR38+0x2800], R52 {S4 W- R5 B-}        // save b2 low hi (+0x2800)
    STS.128 [R20+UR38+0x3000], R56 {S4 W- R5 B-}        // save b0 nib (+0x3000)
    STS.128 [R20+UR38+0x3800], R60 {S4 W- R5 B-}        // save b1 nib (+0x3800)
    STS.128 [R20+UR38+0x4000], R64 {S1 W- R5 B-}        // save b2 nib (+0x4000)
    BRA.U pp_w07_unpack_prep                            // unpack to TMEM now
    pp_w07_chk_rf_fill:
    BRA.U !UP3, pp_w07_unpack_prep                      // not RF pin -> unpack
    @P4 R2UR UR21, R26 {S2 W- R- B3}                    // UR21 = RF_PIN meta lo (B3)
    @P4 R2UR UR22, R27                                  // UR22 = RF_PIN meta hi
    MOV R120, R32 {S1 W- R- B2,4}                       // RF_PIN[ 0] = R32 (B2,4)
    MOV R121, R33                                       // RF_PIN[ 1] = R33
    MOV R2, R34                                         // RF_PIN[ 2] = R34
    MOV R3, R35                                         // RF_PIN[ 3] = R35
    MOV R4, R36                                         // RF_PIN[ 4] = R36
    MOV R5, R37                                         // RF_PIN[ 5] = R37
    MOV R6, R38                                         // RF_PIN[ 6] = R38
    MOV R7, R39                                         // RF_PIN[ 7] = R39
    MOV R8, R40                                         // RF_PIN[ 8] = R40
    MOV R9, R41                                         // RF_PIN[ 9] = R41
    MOV R10, R42                                        // RF_PIN[10] = R42
    MOV R11, R43                                        // RF_PIN[11] = R43
    MOV R96, R44                                        // RF_PIN[12] = R44
    MOV R97, R45                                        // RF_PIN[13] = R45
    MOV R98, R46                                        // RF_PIN[14] = R46
    MOV R99, R47                                        // RF_PIN[15] = R47
    MOV R100, R48                                       // RF_PIN[16] = R48
    MOV R101, R49                                       // RF_PIN[17] = R49
    MOV R102, R50                                       // RF_PIN[18] = R50
    MOV R103, R51                                       // RF_PIN[19] = R51
    MOV R104, R52                                       // RF_PIN[20] = R52
    MOV R105, R53                                       // RF_PIN[21] = R53
    MOV R106, R54                                       // RF_PIN[22] = R54
    MOV R107, R55                                       // RF_PIN[23] = R55
    MOV R108, R56                                       // RF_PIN[24] = R56
    MOV R109, R57                                       // RF_PIN[25] = R57
    MOV R110, R58                                       // RF_PIN[26] = R58
    MOV R111, R59                                       // RF_PIN[27] = R59
    MOV R112, R60                                       // RF_PIN[28] = R60
    MOV R113, R61                                       // RF_PIN[29] = R61
    MOV R114, R62                                       // RF_PIN[30] = R62
    MOV R115, R63                                       // RF_PIN[31] = R63
    MOV R116, R64                                       // RF_PIN[32] = R64
    MOV R117, R65                                       // RF_PIN[33] = R65
    MOV R118, R66                                       // RF_PIN[34] = R66
    MOV R119, R67                                       // RF_PIN[35] = R67
    BRA.U pp_w07_unpack_prep                            // unpack to TMEM now

    pp_w07_load_smem_pin:
    // Step >= 1 Tier 2 hit: cached pin_meta (W3) + Block 0 (W2) + Blocks 1+2 (W4) -> ZERO L2/DRAM!
    UIADD3 UR38, UPT, UPT, UR29, -0x8, URZ              // smem_pin_idx = pin_idx - 8
    UIMAD UR37, UR38, 0x20, UR16                        // pin_meta base + idx*32
    ULEA UR37, UR18, UR37, 0x3                          // &pin_meta[idx][q] (+0x01a0)
    UIMAD UR38, UR38, 0x4800, UR16                      // smem_pin base + idx*0x4800
    UIADD3 UR38, UPT, UPT, UR38, 0x7300, URZ            // &smem_pin[idx] (+0x7300)
    LDS.64 R26, [UR37+0x01a0] {S2 W3 R- B0,1,2,3,4,5}   // load cached meta (W3)
    LDS.128 R32, [R20+UR38] {S2 W2 R- B-}               // SMEM b0 low lo (W2)
    LDS.128 R36, [R20+UR38+0x0800] {S2 W2 R- B-}        // SMEM b0 low hi (W2)
    LDS.128 R56, [R20+UR38+0x3000] {S2 W2 R- B-}        // SMEM b0 nib (W2)
    LDS.128 R40, [R20+UR38+0x1000] {S2 W4 R- B-}        // SMEM b1 low lo (W4)
    LDS.128 R44, [R20+UR38+0x1800] {S2 W4 R- B-}        // SMEM b1 low hi (W4)
    LDS.128 R60, [R20+UR38+0x3800] {S2 W4 R- B-}        // SMEM b1 nib (W4)
    LDS.128 R48, [R20+UR38+0x2000] {S2 W4 R- B-}        // SMEM b2 low lo (W4)
    LDS.128 R52, [R20+UR38+0x2800] {S2 W4 R- B-}        // SMEM b2 low hi (W4)
    LDS.128 R64, [R20+UR38+0x4000] {S1 W4 R- B-}        // SMEM b2 nib (W4)
    BRA.U pp_w07_unpack_prep                            // unpack to TMEM

    pp_w07_load_rf_pin:
    // Step >= 1 Tier 3 hit: 0-cycle meta from UR21:22 + 36x MOV from RF_PIN -> ZERO TMEM/SMEM/L2/DRAM!
    MOV R26, UR21 {S1 W- R- B0,1,2,3,4,5}               // R26 = RF_PIN meta lo
    MOV R27, UR22                                       // R27 = RF_PIN meta hi
    MOV R32, R120                                       // R32 = RF_PIN[ 0] (R120)
    MOV R33, R121                                       // R33 = RF_PIN[ 1] (R121)
    MOV R34, R2                                         // R34 = RF_PIN[ 2] (R2)
    MOV R35, R3                                         // R35 = RF_PIN[ 3] (R3)
    MOV R36, R4                                         // R36 = RF_PIN[ 4] (R4)
    MOV R37, R5                                         // R37 = RF_PIN[ 5] (R5)
    MOV R38, R6                                         // R38 = RF_PIN[ 6] (R6)
    MOV R39, R7                                         // R39 = RF_PIN[ 7] (R7)
    MOV R40, R8                                         // R40 = RF_PIN[ 8] (R8)
    MOV R41, R9                                         // R41 = RF_PIN[ 9] (R9)
    MOV R42, R10                                        // R42 = RF_PIN[10] (R10)
    MOV R43, R11                                        // R43 = RF_PIN[11] (R11)
    MOV R44, R96                                        // R44 = RF_PIN[12] (R96)
    MOV R45, R97                                        // R45 = RF_PIN[13] (R97)
    MOV R46, R98                                        // R46 = RF_PIN[14] (R98)
    MOV R47, R99                                        // R47 = RF_PIN[15] (R99)
    MOV R48, R100                                       // R48 = RF_PIN[16] (R100)
    MOV R49, R101                                       // R49 = RF_PIN[17] (R101)
    MOV R50, R102                                       // R50 = RF_PIN[18] (R102)
    MOV R51, R103                                       // R51 = RF_PIN[19] (R103)
    MOV R52, R104                                       // R52 = RF_PIN[20] (R104)
    MOV R53, R105                                       // R53 = RF_PIN[21] (R105)
    MOV R54, R106                                       // R54 = RF_PIN[22] (R106)
    MOV R55, R107                                       // R55 = RF_PIN[23] (R107)
    MOV R56, R108                                       // R56 = RF_PIN[24] (R108)
    MOV R57, R109                                       // R57 = RF_PIN[25] (R109)
    MOV R58, R110                                       // R58 = RF_PIN[26] (R110)
    MOV R59, R111                                       // R59 = RF_PIN[27] (R111)
    MOV R60, R112                                       // R60 = RF_PIN[28] (R112)
    MOV R61, R113                                       // R61 = RF_PIN[29] (R113)
    MOV R62, R114                                       // R62 = RF_PIN[30] (R114)
    MOV R63, R115                                       // R63 = RF_PIN[31] (R115)
    MOV R64, R116                                       // R64 = RF_PIN[32] (R116)
    MOV R65, R117                                       // R65 = RF_PIN[33] (R117)
    MOV R66, R118                                       // R66 = RF_PIN[34] (R118)
    MOV R67, R119                                       // R67 = RF_PIN[35] (R119)

    // -----------------------------------------------------------------------------------------------------------------
    // W0..7 F8C12 UNPACKER: 3 x 2-Wave Blocks (PRMT low+nib -> BF16x2 -> STTM.x16) + Escape Prefetch (W1)
    // -----------------------------------------------------------------------------------------------------------------
    pp_w07_unpack_prep:
    @P4 R2UR UR35, R26 {S2 W- R- B1,3}                  // UR35 = warp_esc_off (drain B1)
    LOP3.LUT R79, R27.reuse, 0xffffff, RZ, 0xc0, !PT    // R79 = esc_cnt (low 24b)
    PRMT R70, R27.reuse, 0x3333, RZ                     // R70 = even wave hb4
    PRMT R69, R27, 0x3333, RZ                           // R69 = odd wave hb4
    R2UR UR36, R79                                      // UR36 = esc_cnt
    IADD3 R30, R17.reuse, UR35, RZ                      // esc_off + lane
    UISETP.NE.U32.AND UP3, UPT, UR36, URZ, UPT          // UP3 = (esc_cnt != 0)
    ISETP.LT.U32.AND P0, PT, R17, UR36, PT              // P0 = (lane < esc_cnt)
    IMAD.WIDE.U32 R30, R30, 0x4, R122                   // &esc_pool_own[esc_off + lane]
    @P0 LDG.E R28, desc[UR42][R30.64] {S1 W1 R- B-}     // prefetch esc batch (W1)
    // Unpack Block 0 (low=R32..39, nib=R56..59 -> R80..95)
    LOP3.LUT R71, R56, 0x87878787, RZ, 0xc0, !PT {S1 Y W- R- B2} // b0 even nib mask 0x87 -> R71 (wait B2)
    LOP3.LUT R72, R57, 0x87878787, RZ, 0xc0, !PT {S1 Y} // b0 even nib mask 0x87 -> R72
    LOP3.LUT R73, R58, 0x87878787, RZ, 0xc0, !PT {S1 Y} // b0 even nib mask 0x87 -> R73
    LOP3.LUT R74, R59, 0x87878787, RZ, 0xc0, !PT {S1 Y} // b0 even nib mask 0x87 -> R74
    SHF.R.W.U32 R56, R56, 0x4, R56 {S1 Y W- R- B5}      // b0 shift odd nibs >>4 (R56) (wait B5)
    IMAD.IADD R71, R70, 0x1, R71 {S1 Y}                 // b0 even hi += hb4 -> R71
    SHF.R.W.U32 R57, R57, 0x4, R57 {S1 Y}               // b0 shift odd nibs >>4 (R57)
    IMAD.IADD R72, R70, 0x1, R72 {S1 Y}                 // b0 even hi += hb4 -> R72
    SHF.R.W.U32 R58, R58, 0x4, R58 {S1 Y}               // b0 shift odd nibs >>4 (R58)
    IMAD.IADD R73, R70, 0x1, R73 {S1 Y}                 // b0 even hi += hb4 -> R73
    LOP3.LUT R75, R56, 0x87878787, RZ, 0xc0, !PT {S1 Y} // b0 odd nib mask 0x87 -> R75
    IMAD.IADD R74, R70, 0x1, R74 {S1 Y}                 // b0 even hi += hb4 -> R74
    SHF.R.W.U32 R59, R59, 0x4, R59 {S2 Y}               // b0 shift odd nibs >>4 (R59)
    LOP3.LUT R76, R57, 0x87878787, RZ, 0xc0, !PT {S1 Y} // b0 odd nib mask 0x87 -> R76
    LOP3.LUT R77, R58, 0x87878787, RZ, 0xc0, !PT {S1 Y} // b0 odd nib mask 0x87 -> R77
    LOP3.LUT R78, R59, 0x87878787, RZ, 0xc0, !PT {S1 Y} // b0 odd nib mask 0x87 -> R78
    PRMT R80, R32, 0x5140, R71 {S1 Y W- R- B0}          // b0 pack BF16x2 lo R32+R71 (wait B0)
    IMAD.IADD R75, R69, 0x1, R75 {S1 Y}                 // b0 odd hi += hb4 -> R75
    PRMT R81, R32, 0x7362, R71 {S1 Y}                   // b0 pack BF16x2 hi R32+R71
    PRMT R82, R33, 0x5140, R72 {S1 Y}                   // b0 pack BF16x2 lo R33+R72
    IMAD.IADD R76, R69, 0x1, R76 {S1 Y}                 // b0 odd hi += hb4 -> R76
    PRMT R83, R33, 0x7362, R72 {S1 Y}                   // b0 pack BF16x2 hi R33+R72
    USHF.L.U32 UR39, UR59, 0x1f, URZ {S1 Y}             // a_empty phase = my_a_lap << 31
    PRMT R88, R36, 0x5140, R73 {S1 Y}                   // b0 pack BF16x2 lo R36+R73
    IMAD.IADD R77, R69, 0x1, R77 {S1 Y}                 // b0 odd hi += hb4 -> R77
    PRMT R89, R36, 0x7362, R73 {S1 Y}                   // b0 pack BF16x2 hi R36+R73
    PRMT R90, R37, 0x5140, R74 {S1 Y}                   // b0 pack BF16x2 lo R37+R74
    IMAD.IADD R78, R69, 0x1, R78 {S1 Y}                 // b0 odd hi += hb4 -> R78
    PRMT R91, R37, 0x7362, R74 {S1 Y}                   // b0 pack BF16x2 hi R37+R74
    MOV R79, UR39 {S1 Y}                                // R79 = a_empty phase bit
    PRMT R84, R34, 0x5140, R75 {S1 Y}                   // b0 pack BF16x2 lo R34+R75
    PRMT R85, R34, 0x7362, R75 {S1 Y}                   // b0 pack BF16x2 hi R34+R75
    PRMT R86, R35, 0x5140, R76 {S1 Y}                   // b0 pack BF16x2 lo R35+R76
    PRMT R87, R35, 0x7362, R76 {S1 Y}                   // b0 pack BF16x2 hi R35+R76
    PRMT R92, R38, 0x5140, R77 {S1 Y}                   // b0 pack BF16x2 lo R38+R77
    PRMT R93, R38, 0x7362, R77 {S1 Y}                   // b0 pack BF16x2 hi R38+R77
    PRMT R94, R39, 0x5140, R78 {S1 Y}                   // b0 pack BF16x2 lo R39+R78
    PRMT R95, R39, 0x7362, R78 {S7 Y}                   // b0 pack BF16x2 hi R39+R78
    pp_w07_wait_ae:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P1, [UR34+0x10], R79 // wait a_empty[my_set] (+0x10)
    @!P1 BRA.U.ANY pp_w07_wait_ae                       // spin until W12 frees A slot
    STTM.x16 tmem[UR54], R80 {S1 W- R0 B-}              // store b0 (16 cols) -> tmem[UR54]
    // Unpack Block 1 (low=R40..47, nib=R60..63 -> R80..95)
    LOP3.LUT R71, R60, 0x87878787, RZ, 0xc0, !PT {S1 Y W- R- B4} // b1 even nib mask 0x87 -> R71 (wait B4)
    LOP3.LUT R72, R61, 0x87878787, RZ, 0xc0, !PT {S1 Y} // b1 even nib mask 0x87 -> R72
    LOP3.LUT R73, R62, 0x87878787, RZ, 0xc0, !PT {S1 Y} // b1 even nib mask 0x87 -> R73
    LOP3.LUT R74, R63, 0x87878787, RZ, 0xc0, !PT {S1 Y} // b1 even nib mask 0x87 -> R74
    SHF.R.W.U32 R60, R60, 0x4, R60 {S1 Y}               // b1 shift odd nibs >>4 (R60)
    IMAD.IADD R71, R70, 0x1, R71 {S1 Y}                 // b1 even hi += hb4 -> R71
    SHF.R.W.U32 R61, R61, 0x4, R61 {S1 Y}               // b1 shift odd nibs >>4 (R61)
    IMAD.IADD R72, R70, 0x1, R72 {S1 Y}                 // b1 even hi += hb4 -> R72
    SHF.R.W.U32 R62, R62, 0x4, R62 {S1 Y}               // b1 shift odd nibs >>4 (R62)
    IMAD.IADD R73, R70, 0x1, R73 {S1 Y}                 // b1 even hi += hb4 -> R73
    LOP3.LUT R75, R60, 0x87878787, RZ, 0xc0, !PT {S1 Y} // b1 odd nib mask 0x87 -> R75
    IMAD.IADD R74, R70, 0x1, R74 {S1 Y}                 // b1 even hi += hb4 -> R74
    SHF.R.W.U32 R63, R63, 0x4, R63 {S2 Y}               // b1 shift odd nibs >>4 (R63)
    LOP3.LUT R76, R61, 0x87878787, RZ, 0xc0, !PT {S1 Y} // b1 odd nib mask 0x87 -> R76
    LOP3.LUT R77, R62, 0x87878787, RZ, 0xc0, !PT {S1 Y} // b1 odd nib mask 0x87 -> R77
    LOP3.LUT R78, R63, 0x87878787, RZ, 0xc0, !PT {S1 Y} // b1 odd nib mask 0x87 -> R78
    PRMT R80, R40, 0x5140, R71 {S1 Y W- R- B0}          // b1 pack BF16x2 lo R40+R71 (wait B0)
    IMAD.IADD R75, R69, 0x1, R75 {S1 Y}                 // b1 odd hi += hb4 -> R75
    PRMT R81, R40, 0x7362, R71 {S1 Y}                   // b1 pack BF16x2 hi R40+R71
    PRMT R82, R41, 0x5140, R72 {S1 Y}                   // b1 pack BF16x2 lo R41+R72
    IMAD.IADD R76, R69, 0x1, R76 {S1 Y}                 // b1 odd hi += hb4 -> R76
    PRMT R83, R41, 0x7362, R72 {S1 Y}                   // b1 pack BF16x2 hi R41+R72
    PRMT R88, R44, 0x5140, R73 {S1 Y}                   // b1 pack BF16x2 lo R44+R73
    IMAD.IADD R77, R69, 0x1, R77 {S1 Y}                 // b1 odd hi += hb4 -> R77
    PRMT R89, R44, 0x7362, R73 {S1 Y}                   // b1 pack BF16x2 hi R44+R73
    PRMT R90, R45, 0x5140, R74 {S1 Y}                   // b1 pack BF16x2 lo R45+R74
    IMAD.IADD R78, R69, 0x1, R78 {S1 Y}                 // b1 odd hi += hb4 -> R78
    PRMT R91, R45, 0x7362, R74 {S1 Y}                   // b1 pack BF16x2 hi R45+R74
    PRMT R84, R42, 0x5140, R75 {S1 Y}                   // b1 pack BF16x2 lo R42+R75
    PRMT R85, R42, 0x7362, R75 {S1 Y}                   // b1 pack BF16x2 hi R42+R75
    PRMT R86, R43, 0x5140, R76 {S1 Y}                   // b1 pack BF16x2 lo R43+R76
    PRMT R87, R43, 0x7362, R76 {S1 Y}                   // b1 pack BF16x2 hi R43+R76
    PRMT R92, R46, 0x5140, R77 {S1 Y}                   // b1 pack BF16x2 lo R46+R77
    PRMT R93, R46, 0x7362, R77 {S1 Y}                   // b1 pack BF16x2 hi R46+R77
    PRMT R94, R47, 0x5140, R78 {S1 Y}                   // b1 pack BF16x2 lo R47+R78
    PRMT R95, R47, 0x7362, R78 {S5 Y}                   // b1 pack BF16x2 hi R47+R78
    STTM.x16 tmem[UR54+0x10], R80 {S1 W- R0 B-}         // store b1 (16 cols) -> +0x10
    // Unpack Block 2 (low=R48..55, nib=R64..67 -> R80..95)
    LOP3.LUT R71, R64, 0x87878787, RZ, 0xc0, !PT {S1 Y} // b2 even nib mask 0x87 -> R71
    LOP3.LUT R72, R65, 0x87878787, RZ, 0xc0, !PT {S1 Y} // b2 even nib mask 0x87 -> R72
    LOP3.LUT R73, R66, 0x87878787, RZ, 0xc0, !PT {S1 Y} // b2 even nib mask 0x87 -> R73
    LOP3.LUT R74, R67, 0x87878787, RZ, 0xc0, !PT {S1 Y} // b2 even nib mask 0x87 -> R74
    SHF.R.W.U32 R64, R64, 0x4, R64 {S1 Y}               // b2 shift odd nibs >>4 (R64)
    IMAD.IADD R71, R70, 0x1, R71 {S1 Y}                 // b2 even hi += hb4 -> R71
    SHF.R.W.U32 R65, R65, 0x4, R65 {S1 Y}               // b2 shift odd nibs >>4 (R65)
    IMAD.IADD R72, R70, 0x1, R72 {S1 Y}                 // b2 even hi += hb4 -> R72
    SHF.R.W.U32 R66, R66, 0x4, R66 {S1 Y}               // b2 shift odd nibs >>4 (R66)
    IMAD.IADD R73, R70, 0x1, R73 {S1 Y}                 // b2 even hi += hb4 -> R73
    LOP3.LUT R75, R64, 0x87878787, RZ, 0xc0, !PT {S1 Y} // b2 odd nib mask 0x87 -> R75
    IMAD.IADD R74, R70, 0x1, R74 {S1 Y}                 // b2 even hi += hb4 -> R74
    SHF.R.W.U32 R67, R67, 0x4, R67 {S2 Y}               // b2 shift odd nibs >>4 (R67)
    LOP3.LUT R76, R65, 0x87878787, RZ, 0xc0, !PT {S1 Y} // b2 odd nib mask 0x87 -> R76
    LOP3.LUT R77, R66, 0x87878787, RZ, 0xc0, !PT {S1 Y} // b2 odd nib mask 0x87 -> R77
    LOP3.LUT R78, R67, 0x87878787, RZ, 0xc0, !PT {S1 Y} // b2 odd nib mask 0x87 -> R78
    PRMT R80, R48, 0x5140, R71 {S1 Y W- R- B0}          // b2 pack BF16x2 lo R48+R71 (wait B0)
    IMAD.IADD R75, R69, 0x1, R75 {S1 Y}                 // b2 odd hi += hb4 -> R75
    PRMT R81, R48, 0x7362, R71 {S1 Y}                   // b2 pack BF16x2 hi R48+R71
    PRMT R82, R49, 0x5140, R72 {S1 Y}                   // b2 pack BF16x2 lo R49+R72
    IMAD.IADD R76, R69, 0x1, R76 {S1 Y}                 // b2 odd hi += hb4 -> R76
    PRMT R83, R49, 0x7362, R72 {S1 Y}                   // b2 pack BF16x2 hi R49+R72
    PRMT R88, R52, 0x5140, R73 {S1 Y}                   // b2 pack BF16x2 lo R52+R73
    IMAD.IADD R77, R69, 0x1, R77 {S1 Y}                 // b2 odd hi += hb4 -> R77
    PRMT R89, R52, 0x7362, R73 {S1 Y}                   // b2 pack BF16x2 hi R52+R73
    PRMT R90, R53, 0x5140, R74 {S1 Y}                   // b2 pack BF16x2 lo R53+R74
    IMAD.IADD R78, R69, 0x1, R78 {S1 Y}                 // b2 odd hi += hb4 -> R78
    PRMT R91, R53, 0x7362, R74 {S1 Y}                   // b2 pack BF16x2 hi R53+R74
    PRMT R84, R50, 0x5140, R75 {S1 Y}                   // b2 pack BF16x2 lo R50+R75
    PRMT R85, R50, 0x7362, R75 {S1 Y}                   // b2 pack BF16x2 hi R50+R75
    PRMT R86, R51, 0x5140, R76 {S1 Y}                   // b2 pack BF16x2 lo R51+R76
    PRMT R87, R51, 0x7362, R76 {S1 Y}                   // b2 pack BF16x2 hi R51+R76
    PRMT R92, R54, 0x5140, R77 {S1 Y}                   // b2 pack BF16x2 lo R54+R77
    PRMT R93, R54, 0x7362, R77 {S1 Y}                   // b2 pack BF16x2 hi R54+R77
    PRMT R94, R55, 0x5140, R78 {S1 Y}                   // b2 pack BF16x2 lo R55+R78
    PRMT R95, R55, 0x7362, R78 {S5 Y}                   // b2 pack BF16x2 hi R55+R78
    STTM.x16 tmem[UR54+0x20], R80 {S1 W- R0 B-}         // store b2 (16 cols) -> +0x20
    BRA.U UP3, f8_w07_patch_escapes_cold                // UP3: cold lossless escape patch
    FENCE.VIEW.ASYNC.T {S2 W5 R- B-}                    // flush STTM.x16 (wait W5)
    f8_w07_signal_af:
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR34], RZ {S1 W- R0 B5} // signal a_full[my_set] (wait B5)
    pp_w07_next_stage:
    UIADD3 UR27, UPT, UPT, UR27, 0x1, URZ               // ++ord (both layers & LM)
    UIADD3 UR55, UPT, UPT, UR55, UR60, URZ              // stage_idx += (LM?die_sms:1)
    UIADD3 UR31, UPT, UPT, UR31, -0x1, URZ              // --stages remaining
    UISETP.NE.U32.AND UP0, UPT, UR31, URZ, UPT          // UP0 = more stages in task
    BRA.U UP0, pp_w07_stage_loop                        // next stage in task
    BRA.U pp_tq_dequeue                                 // fetch next TaskDesc from tq

    pp_w07_step_end:
    // Ensure step-0 smem_pin[0..10] writes by W0..3 and W4..7 are visible to both warp-sets for steps >= 1!
    UISETP.EQ.U32.AND UP0, UPT, UR52, URZ, UPT          // UP0 = (step == 0)
    BRA.U !UP0, pp_w07_step_end_done                    // skip w07_bar for step >= 1
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x168], RZ  // arrive w07_bar (mbar 45, exp=8)
    pp_w07_se_bar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x168], RZ // wait both warp-sets' smem_pin
    @!P0 BRA.U.ANY pp_w07_se_bar                        // spin until all 8 warps arrive
    pp_w07_step_end_done:
    UMOV UR27, URZ                                      // reset ord = 0 for next step
    BRA.U pp_tq_dequeue                                 // next TaskDesc

    pp_w07_check_attn12:
    LDCU UR35, c[0x0][0x3f4]                            // base pos
    UIADD3 UR35, UPT, UPT, UR35, UR52, URZ              // cur_pos = pos + step
    UISETP.GE.U32.AND UP0, UPT, UR35, 0x80, UPT         // UP0 = (cur_pos >= 128) -> 12w
    BRA.U !UP0, pp_tq_dequeue                           // skip 12w MHA when cur_pos < 128
    MOV R24, UR26                                       // R24 = save dyn_idx
    MOV R25, UR27                                       // R25 = save ord
    ULEA UR36, UR17, UR16, 0x3                          // &w07_save[warp] (+0x550)
    @P4 STS.64 [UR36+0x550], R24                        // spill {dyn_idx, ord} across MHA
    BRA.U pp_mha_4w                                     // join unified 12w MHA

    // =================================================================================================================
    // ENGINE 2: [W12] tcgen05 Tensor Core Engine (6 Full Waves, TMEM-Pin Fast Path & 2-Slot D-Ring)
    //   Issues 6x UTCHMMA per stage (F=8 Fake-M, kIdesc=0x08020490) using 100% uniform UR registers.
    //   Persistent URs: UR14=act_seen_mask (7b), UR15=lm_seen_step, UR20=a_lap0, UR23=a_lap1,
    //                   UR21=ord, UR22=d_idx, UR25=act_seen_epoch, UR27=done_epoch, UR28=done_lm_step,
    //                   UR29=max_free_ep, UR30=max_free_lm, UR54:55=idesc, UR57=0 (UTCBAR).
    // =================================================================================================================
    pp_eng_w12:
    LDCU.128 UR40, c[0x3][0x210]                        // UR40..43 = {0,0x4008,0,0x4008}
    UMOV UR45, 0x4008                                   // UR45 = B[2] desc hi (SBO=LBO=8)
    UMOV UR47, 0x4008                                   // UR47 = B[3] desc hi (SBO=LBO=8)
    LDCU.64 UR54, c[0x3][0x200]                         // UR54:55 = idesc {0, 0x08020490}
    ULOP3.LUT UR12, UR16, 0x00ffffff, URZ, 0xc0, !UPT   // strip cluster rank bit 24
    USHF.R.U32.HI UR12, URZ, 0x4, UR12                  // sm_base >> 4 (gdesc encoding)
    UIADD3 UR12, UPT, UPT, UR12, 0x80000, URZ           // UR12 = SMEM gdesc lo base
    UMOV UR57, URZ                                      // UR57 = 0 (perm UTCBAR hi)
    UMOV UR14, URZ                                      // UR14 = act_seen_mask (7b)
    UMOV UR15, -0x1                                     // UR15 = lm_seen_step (-1)
    UMOV UR20, URZ                                      // UR20 = a_lap0 = 0
    UMOV UR23, URZ                                      // UR23 = a_lap1 = 0
    UMOV UR21, URZ                                      // UR21 = ord = 0 (per-step)
    UMOV UR22, URZ                                      // UR22 = d_idx = 0 (monotonic)
    UMOV UR25, -0x1                                     // UR25 = act_seen_epoch (-1)
    UMOV UR27, -0x1                                     // UR27 = done_epoch (-1)
    UMOV UR28, -0x1                                     // UR28 = done_lm_step (-1)
    UIMAD UR29, UR4, UR0, -0x2                          // max_free_ep = half_l*n_steps - 2
    UIADD3 UR30, UPT, UPT, UR0, -0x2, URZ               // max_free_lm = n_steps - 2
    BRA.U pp_tq_dequeue                                 // enter shared tq dequeue loop

    pp_w12_dispatch:
    UMOV UR32, UR47                                     // UR32 = td.kind (save before UR47)
    UMOV UR47, 0x4008                                   // restore B[3] desc hi = 0x4008
    LDCU.64 UR54, c[0x3][0x200]                         // restore idesc {0, 0x08020490}
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x1, UPT          // UP0 = KIND_ATTN (skip)
    BRA.U UP0, pp_tq_dequeue                            // W12 skips attention tasks
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x7, UPT          // UP0 = KIND_DONE (7)
    UISETP.EQ.U32.AND UP1, UPT, UR32, 0x6, UPT          // UP1 = KIND_STEP_END (6)
    UPLOP3.LUT UP2, UPT, UP0, UP1, UPT, 0xfc, 0x0       // UP2 = DONE || STEP_END
    UISETP.EQ.U32.AND UP3, UPT, UR32, 0x5, UPT          // UP3 = KIND_LM (5)
    UIMAD UR34, UR52, UR4, UR48                         // cur_epoch = step*half_l + l
    UMOV UR35, UR52                                     // target_lm = step
    @UP2 UIADD3 UR35, UPT, UPT, UR52, 0x1, URZ          // STEP_END/DONE: target_lm = step+1
    UIMAD UR38, UR35, UR4, URZ                          // target_lm * half_l
    @UP2 UMOV UR34, UR38                                // STEP_END/DONE: target_ep
    // Free finished ring slots (mbar 19..20 layer_free[2] at +0x098; mbar 21..22 lm_free[2] at +0x0a8)
    pp_w12_free_layer_loop:
    UIADD3 UR36, UPT, UPT, UR27, 0x1, URZ               // next_ep = done_epoch + 1
    UISETP.LT.AND UP4, UPT, UR36, UR34, UPT             // next_ep < target_ep?
    UISETP.LT.AND UP4, UPT, UR36, UR29, UP4             // && next_ep < max_free_ep
    @UP4 UMOV UR27, UR36                                // advance done_epoch
    @UP4 ULOP3.LUT UR56, UR36, 0x1, URZ, 0xc0, !UPT     // slot = next_ep & 1
    @UP4 ULEA UR56, UR56, UR16, 0x3                     // UR56 = UR16 + slot*8
    @UP4 UIADD3 UR56, UPT, UPT, UR56, 0x098, URZ        // &layer_free[slot] (+0x098)
    @UP4 UTCBAR [UR56], URZ                             // async release layer_free[slot]
    BRA.U UP4, pp_w12_free_layer_loop                   // drain all finished layer epochs
    pp_w12_free_lm_loop:
    UIADD3 UR36, UPT, UPT, UR28, 0x1, URZ               // next_lm = done_lm_step + 1
    UISETP.LT.AND UP4, UPT, UR36, UR35, UPT             // next_lm < target_lm?
    UISETP.LT.AND UP4, UPT, UR36, UR30, UP4             // && next_lm < max_free_lm
    @UP4 UMOV UR28, UR36                                // advance done_lm_step
    @UP4 ULOP3.LUT UR56, UR36, 0x1, URZ, 0xc0, !UPT     // slot = next_lm & 1
    @UP4 ULEA UR56, UR56, UR16, 0x3                     // UR56 = UR16 + slot*8
    @UP4 UIADD3 UR56, UPT, UPT, UR56, 0x0a8, URZ        // &lm_free[slot] (+0x0a8)
    @UP4 UTCBAR [UR56], URZ                             // async release lm_free[slot]
    BRA.U UP4, pp_w12_free_lm_loop                      // drain all finished LM slots
    BRA.U UP0, pp_teardown                              // KIND_DONE -> teardown
    @UP1 UMOV UR21, URZ                                 // STEP_END: reset ord = 0
    BRA.U UP1, pp_tq_dequeue                            // STEP_END: fetch next TaskDesc
    // Update act_seen_mask (layer 7b UR14) and lm_seen_step (UR15) BEFORE UR52 is reused as D TMEM col!
    UISETP.NE.U32.AND UP4, UPT, UR34, UR25, !UP3        // UP4 = layer epoch changed
    @UP4 UMOV UR25, UR34                                // update act_seen_epoch
    @UP4 UMOV UR14, URZ                                 // clear 7b act_seen_mask
    UMOV UR13, URZ                                      // UR13 = lm_seen_hit = 0
    UISETP.EQ.U32.AND UP4, UPT, UR52, UR15, UP3         // UP4 = LM && step == lm_seen_step
    @UP4 UMOV UR13, 0x1                                 // mark LM activation already ready
    UISETP.NE.U32.AND UP4, UPT, UR52, UR15, UP3         // UP4 = LM && new step
    @UP4 UMOV UR15, UR52                                // update lm_seen_step
    // cid_base & k_mask: QKV=0/0, O=1/0, FC=2/0, DOWN=3/3, LM=0/0
    UMOV UR60, URZ                                      // cid_base = 0 (QKV/LM)
    UMOV UR61, URZ                                      // k_mask = 0 (1 stage)
    UISETP.EQ.U32.AND UP4, UPT, UR32, 0x2, UPT          // UP4 = KIND_O (2)
    @UP4 UMOV UR60, 0x1                                 // O: cid = 1 (attn)
    UISETP.EQ.U32.AND UP4, UPT, UR32, 0x3, UPT          // UP4 = KIND_FC (3)
    @UP4 UMOV UR60, 0x2                                 // FC: cid = 2 (ln2)
    UISETP.EQ.U32.AND UP4, UPT, UR32, 0x4, UPT          // UP4 = KIND_DOWN (4)
    @UP4 UMOV UR60, 0x3                                 // DOWN: cid = 3..6 (mlp[0..3])
    @UP4 UMOV UR61, 0x3                                 // DOWN: k_mask = 3 (4 stages)
    // Layer ring slot & base vs LM ring slot & base
    ULOP3.LUT UR36, UR34, 0x1, URZ, 0xc0, !UPT          // b_layer = epoch & 1
    USHF.R.U32.HI UR37, URZ, 0x1, UR34                  // lap_layer = epoch >> 1
    UIMAD UR35, UR36, 0x38, UR16                        // act_full base + b_layer*0x38
    UIADD3 UR35, UPT, UPT, UR35, 0x0c8, URZ             // &act_full[b_layer][0] (+0x0c8)
    UIMAD UR38, UR36, 0x2a0, URZ                        // b_layer * 0x2a0 (desc units)
    UIADD3 UR38, UPT, UPT, UR38, 0x1f0, URZ             // layer_act[b_layer] off (0x1f00)
    @UP3 ULOP3.LUT UR36, UR52, 0x1, URZ, 0xc0, !UPT     // LM: b_lm = step & 1
    @UP3 USHF.R.U32.HI UR37, URZ, 0x1, UR52             // LM: lap_lm = step >> 1
    @UP3 ULEA UR35, UR36, UR16, 0x3                     // LM: UR16 + b_lm*8
    @UP3 UIADD3 UR35, UPT, UPT, UR35, 0x0b8, URZ        // LM: &lm_act_full[b_lm] (+0x0b8)
    UIMAD UR39, UR36, 0x60, URZ                         // b_lm * 0x60 (desc units)
    UIADD3 UR39, UPT, UPT, UR39, 0x130, URZ             // lm_act[b_lm] off (0x1300)
    @UP3 UMOV UR38, UR39                                // LM: select lm_act desc_off
    USHF.L.U32 UR37, UR37, 0x1f, URZ                    // act_full phase = lap << 31
    UIADD3 UR38, UPT, UPT, UR38, UR12, URZ              // UR38 = full SMEM gdesc lo base
    MOV R33, UR37                                       // R33 = act_full phase bit
    UMOV UR31, UR50                                     // UR31 = stages_in_task (1 or 4)
    UMOV UR39, URZ                                      // UR39 = c = 0 (stage counter)
    UISETP.NE.U32.AND UP6, UPT, UR52, URZ, UPT          // UP6 = (step > 0) (kept in loop)

    pp_w12_stage_loop:
    UIADD3 UR53, UPT, UPT, UR60, UR39, URZ              // cid = cid_base + c
    USHF.L.U32 UR36, UR53, 0x2, URZ                     // cid * 4 B (c[0x3] off)
    LDCU UR36, c[0x3][UR36+0x270]                       // cid_desc_off[cid] (cid*0x60)
    @UP3 UMOV UR36, URZ                                 // LM: desc_off = 0
    // Policy L (both dies): pin_idx = my_total_all - 1 - ord (matches W0..7!)
    UIADD3 UR26, UPT, UPT, UR7, -UR21, URZ              // UR26 = pin_idx = tot-1-ord
    // TMEM-pin flags for this stage
    UISETP.LT.U32.AND UP4, UPT, UR26, 0x8, UPT          // UP4 = (pin_idx < 8) (TMEM pin)
    ULOP3.LUT UR37, UR2, 0x1, URZ, 0xc0, !UPT           // UR37 = mode.no_tmem (bit 0)
    UISETP.EQ.U32.AND UP4, UPT, UR37, URZ, UP4          // UP4 = use_tmem_pin
    UPLOP3.LUT UP5, UPT, UP4, UP6, UPT, 0xc0, 0x0       // UP5 = tmem_pin_hit (step > 0)
    // Compute B[0..3] gdesc lo, A tmem col, D tmem col
    UIADD3 UR40, UPT, UPT, UR38, UR36, URZ              // B[0] gdesc lo (wave 0)
    UIADD3 UR42, UPT, UPT, UR40, 0x10, URZ              // B[1] gdesc lo (+0x10 = +256B)
    UIADD3 UR44, UPT, UPT, UR40, 0x20, URZ              // B[2] gdesc lo (+0x20 = +512B)
    UIADD3 UR46, UPT, UPT, UR40, 0x30, URZ              // B[3] gdesc lo (+0x30 = +768B)
    ULOP3.LUT UR36, UR22, 0x1, URZ, 0xc0, !UPT          // d_slot = d_idx & 1
    USHF.R.U32.HI UR37, URZ, 0x1, UR22                  // d_lap = d_idx >> 1
    ULEA UR52, UR36, 0x60, 0x4                          // UR52 = D col = 96 + d_slot*16
    ULEA UR33, UR36, UR16, 0x3                          // UR33 = UR16 + d_slot*8
    USHF.L.U32 UR37, UR37, 0x1f, URZ                    // d_empty phase = d_lap << 31
    MOV R32, UR37                                       // R32 = d_empty phase bit
    // Dynamic a_slot = pin_idx & 1 (matches W0..7 owner_set; 0..7 even -> RF pins 19/20 stay locked!)
    ULOP3.LUT UR36, UR26, 0x1, URZ, 0xc0, !UPT          // a_slot = pin_idx & 1
    UISETP.EQ.U32.AND UP2, UPT, UR36, URZ, UPT          // UP2 = (a_slot == 0)
    USEL UR37, UR20, UR23, UP2                          // a_lap = slot0 ? UR20 : UR23
    UIMAD UR48, UR36, 0x30, URZ                         // dyn A col = a_slot * 48
    UIMAD UR49, UR26, 0x30, URZ                         // pin_idx * 48
    UIADD3 UR49, UPT, UPT, UR49, 0x80, URZ              // static A col = 128 + pin_idx*48
    @UP4 UMOV UR48, UR49                                // UR48 = dest A TMEM col
    ULEA UR56, UR36, UR16, 0x3                          // UR56 = &a_full[a_slot] (+0x00)
    USHF.L.U32 UR37, UR37, 0x1f, URZ                    // a_full phase = a_lap << 31
    MOV R34, UR37                                       // R34 = a_full phase bit
    // Wait d_empty iff c == 0 || KIND_LM
    UISETP.EQ.U32.AND UP4, UPT, UR39, URZ, UPT          // UP4 = (c == 0)
    UPLOP3.LUT UP4, UPT, UP4, UP3, UPT, 0xfc, 0x0       // UP4 = (c == 0 || KIND_LM)
    BRA.U !UP4, pp_w12_d_ok                             // skip d_empty wait for c=1..3
    pp_w12_wait_de:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR33+0x30], R32 // wait d_empty[d_slot] (+0x30)
    @!P0 BRA.U.ANY pp_w12_wait_de                       // spin until W8..11 drains D
    pp_w12_d_ok:
    // Wait a_full iff NOT tmem_pin_hit
    BRA.U UP5, pp_w12_a_ok                              // TMEM pin hit skips a_full wait
    pp_w12_wait_af:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR56], R34      // wait a_full[a_slot] (+0x00)
    @!P0 BRA.U.ANY pp_w12_wait_af                       // spin until W0..7 unpacks A
    pp_w12_a_ok:
    // Check seen mask (layer 7b UR14 vs LM flag UR13)
    UISETP.NE.U32.AND UP4, UPT, UR13, URZ, UP3          // UP4 = LM && lm_seen_hit
    BRA.U UP4, pp_w12_act_ready                         // LM act already seen -> ready
    BRA.U UP3, pp_w12_wait_act_cold                     // LM first tile -> wait act
    UBMSK UR37, UR53, 0x1                               // bit = 1 << cid
    ULOP3.LUT UP4, URZ, UR14, UR37, URZ, 0xc0, !UPT     // UP4 = (act_seen_mask & bit) != 0
    ULOP3.LUT UR14, UR14, UR37, URZ, 0xfc, !UPT         // mark cid seen in UR14
    BRA.U !UP4, pp_w12_wait_act_cold                    // first use of cid -> wait act
    pp_w12_act_ready:
    // 6 full-wave UTCHMMA (wave 0 clears D iff c==0 || KIND_LM; waves 1..5 accumulate!)
    UISETP.NE.U32.AND UP4, UPT, UR39, URZ, !UP3         // UP4 = accum (!LM && c != 0)
    UIADD3 UR49, UPT, UPT, UR48, 0x8, URZ               // wave 1 A col (+8)
    UIADD3 UR50, UPT, UPT, UR48, 0x10, URZ              // wave 2 A col (+16)
    UIADD3 UR51, UPT, UPT, UR48, 0x18, URZ              // wave 3 A col (+24)
    UTCHMMA tmem[UR48], gdesc[UR40], tmem[UR52], tmem[UR54], idesc[UR55], UP4 // UTCHMMA w0 (clear D if !UP4)
    UTCHMMA tmem[UR49], gdesc[UR42], tmem[UR52], tmem[UR54], idesc[UR55], UPT // UTCHMMA w1 (accum D)
    UTCHMMA tmem[UR50], gdesc[UR44], tmem[UR52], tmem[UR54], idesc[UR55], UPT // UTCHMMA w2 (accum D)
    UTCHMMA tmem[UR51], gdesc[UR46], tmem[UR52], tmem[UR54], idesc[UR55], UPT // UTCHMMA w3 (accum D)
    UIADD3 UR48, UPT, UPT, UR48, 0x20, URZ              // wave 4 A col (+32)
    UIADD3 UR49, UPT, UPT, UR49, 0x20, URZ              // wave 5 A col (+40)
    UIADD3 UR40, UPT, UPT, UR40, 0x40, URZ              // B[0] wave 4 (+0x40 = +1024B)
    UIADD3 UR42, UPT, UPT, UR42, 0x40, URZ              // B[1] wave 5 (+0x40 = +1024B)
    UTCHMMA tmem[UR48], gdesc[UR40], tmem[UR52], tmem[UR54], idesc[UR55], UPT // UTCHMMA w4 (accum D)
    UTCHMMA tmem[UR49], gdesc[UR42], tmem[UR52], tmem[UR54], idesc[UR55], UPT // UTCHMMA w5 (accum D)
    // Release a_empty iff NOT tmem_pin_hit & advance dyn_idx
    UIADD3 UR56, UPT, UPT, UR56, 0x10, URZ              // &a_empty[a_slot] (+0x10)
    @!UP5 UTCBAR [UR56], URZ                            // release a_empty (skip pin hit)
    UPLOP3.LUT UP0, UPT, !UP5, UP2, UPT, 0xc0, 0x0      // UP0 = !pin_hit && slot==0
    UPLOP3.LUT UP1, UPT, !UP5, !UP2, UPT, 0xc0, 0x0     // UP1 = !pin_hit && slot==1
    @UP0 UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ          // ++a_lap0
    @UP1 UIADD3 UR23, UPT, UPT, UR23, 0x1, URZ          // ++a_lap1
    UIADD3 UR21, UPT, UPT, UR21, 0x1, URZ               // ++ord (both layers & LM)
    // Commit d_full iff c == k_mask || KIND_LM
    UISETP.EQ.U32.AND UP4, UPT, UR39, UR61, UPT         // UP4 = (c == k_mask)
    UPLOP3.LUT UP4, UPT, UP4, UP3, UPT, 0xfc, 0x0       // UP4 = (c == k_mask || KIND_LM)
    UIADD3 UR33, UPT, UPT, UR33, 0x20, URZ              // &d_full[d_slot] (+0x20)
    @UP4 UTCBAR [UR33], URZ                             // commit d_full[d_slot] to W8..11
    @UP4 UIADD3 UR22, UPT, UPT, UR22, 0x1, URZ          // ++d_idx
    UIADD3 UR39, UPT, UPT, UR39, 0x1, URZ               // ++c
    UISETP.LT.U32.AND UP4, UPT, UR39, UR31, UPT         // UP4 = (c < stages_in_task)
    BRA.U UP4, pp_w12_stage_loop                        // next stage in task
    BRA.U pp_tq_dequeue                                 // fetch next TaskDesc
    pp_w12_wait_act_cold:
    @!UP3 ULEA UR53, UR53, UR35, 0x3                    // layer: &act_full[b_layer][cid]
    @UP3  UMOV UR53, UR35                               // LM: &lm_act_full[b_lm]
    pp_w12_wait_act_poll:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR53], R33      // wait act_full / lm_act_full
    @!P0 BRA.U.ANY pp_w12_wait_act_poll                 // spin until W15 publishes act
    @UP3 UMOV UR13, 0x1                                 // LM: cache lm_seen_hit = 1
    BRA.U pp_w12_act_ready                              // issue 6x UTCHMMA burst

    // =================================================================================================================
    // ENGINE 3: [W14] Static my_rank 2-Die PP Task Feeder (Single-Loop State Machine, ZERO ATOMG Tickets!)
    //   Rotates QKV by 48 so SMs 48..59 run Q tiles 0..11 first -> ATTN immediately after QKV!
    //   State UR32: 0=QKV(144), 1=ATTN(<12*ns), 2=O(<48), 3=FC(192), 4=DOWN(<48, 4st), 5=LM, 6=SE/DONE.
    // =================================================================================================================
    pp_eng_w14:
    UMOV UR21, URZ                                      // UR21 = my_lm_cnt = 0
    UMOV UR31, UR25                                     // t = my_rank
    pp_w14_lm_cnt:
    UISETP.LT.U32.AND UP0, UPT, UR31, UR5, UPT          // t < lm_tiles16?
    @UP0 UIADD3 UR21, UPT, UPT, UR21, 0x1, URZ          // ++my_lm_cnt
    @UP0 UIADD3 UR31, UPT, UPT, UR31, UR6, URZ          // t += die_sms
    BRA.U UP0, pp_w14_lm_cnt                            // count owned LM tiles
    UMOV UR20, URZ                                      // UR20 = cur_step = 0
    UMOV UR23, URZ                                      // UR23 = local_layer = 0
    UMOV UR32, URZ                                      // UR32 = state = 0 (QKV)
    UISETP.GE.U32.AND UP0, UPT, UR25, 0x30, UPT         // UP0 = (my_rank >= 48)
    UIADD3 UR22, UPT, UPT, UR25, -0x30, URZ             // r - 48
    UIADD3 UR34, UPT, UPT, UR6, -0x30, URZ              // S - 48
    @!UP0 UIADD3 UR22, UPT, UPT, UR25, UR34, URZ        // UR22 = my_qkv_t0 (rot by 48)
    UMOV UR31, UR22                                     // UR31 = t = my_qkv_t0
    pp_w14_task_loop:
    UIMAD UR30, UR23, 0x240, URZ                        // UR30 = local_layer * 576
    // Advance state machine until we produce the next task (or exit on DONE).
    UISETP.EQ.U32.AND UP0, UPT, UR32, URZ, UPT          // UP0 = (state == 0 QKV)
    BRA.U !UP0, pp_w14_chk_attn                         // check ATTN state
    UISETP.LT.U32.AND UP0, UPT, UR31, 0x90, UPT         // QKV: t < 144?
    BRA.U !UP0, pp_w14_to_attn                          // done QKV -> state = 1 (ATTN)
    UMOV UR47, URZ                                      // w0 kind = 0 (QKV)
    UIADD3 UR49, UPT, UPT, UR31, 0x10000, URZ           // w1 = (1<<16) | t
    UMOV UR51, URZ                                      // w2 = 0
    UIADD3 UR55, UPT, UPT, UR30, UR31, URZ              // w3 = l*576 + t
    UISETP.LT.U32.AND UP0, UPT, UR22, 0xc, UPT          // UP0 = (my_qkv_t0 < 12 attn SM)
    UIADD3 UR34, UPT, UPT, UR6, -0xc, URZ               // stride = die_sms - 12
    @!UP0 UIADD3 UR31, UPT, UPT, UR31, UR34, URZ        // non-attn SM: t += S - 12
    @UP0  UMOV UR31, 0x90                               // attn SM: 1 Q tile -> ATTN now
    BRA.U pp_w14_do_push                                // push QKV TaskDesc
    pp_w14_to_attn:
    UMOV UR32, 0x1                                      // state = 1 (ATTN)
    pp_w14_chk_attn:
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x1, UPT          // UP0 = (state == 1 ATTN)
    BRA.U !UP0, pp_w14_chk_o                            // check O state
    UMOV UR32, 0x2                                      // next state = 2 (O)
    LDCU UR33, c[0x0][0x3f4]                            // base pos
    UIADD3 UR33, UPT, UPT, UR33, UR20, URZ              // cur_pos = pos + cur_step
    UMOV UR34, 0x1                                      // n_splits = 1 (<= 192 tok)
    UISETP.GT.U32.AND UP0, UPT, UR33, 0xc0, UPT         // cur_pos > 192?
    @UP0 UMOV UR34, 0x2                                 // n_splits = 2
    UISETP.GT.U32.AND UP0, UPT, UR33, 0x180, UPT        // cur_pos > 384?
    @UP0 UMOV UR34, 0x3                                 // n_splits = 3
    UISETP.GT.U32.AND UP0, UPT, UR33, 0x240, UPT        // cur_pos > 576?
    @UP0 UMOV UR34, 0x4                                 // n_splits = 4
    UISETP.GT.U32.AND UP0, UPT, UR33, 0x300, UPT        // cur_pos > 768?
    @UP0 UMOV UR34, 0x5                                 // n_splits = 5 (max 60 <= 72 SMs)
    UIMAD UR35, UR34, 0xc, URZ                          // total_attn_tasks = n_splits * 12
    UISETP.LT.U32.AND UP0, UPT, UR22, UR35, UPT         // UP0 = (my_qkv_t0 < 12*n_splits)
    BRA.U !UP0, pp_w14_chk_o                            // no ATTN task -> check O
    UMOV UR36, URZ                                      // UR36 = sp = qkv_t0 / 12
    UMOV UR37, UR22                                     // UR37 = hd = qkv_t0 % 12
    UISETP.GE.U32.AND UP0, UPT, UR37, 0xc, UPT          // hd >= 12? (divmod iter 1)
    @UP0 UIADD3 UR37, UPT, UPT, UR37, -0xc, URZ         // hd -= 12
    @UP0 UIADD3 UR36, UPT, UPT, UR36, 0x1, URZ          // ++sp
    UISETP.GE.U32.AND UP0, UPT, UR37, 0xc, UPT          // hd >= 12? (divmod iter 2)
    @UP0 UIADD3 UR37, UPT, UPT, UR37, -0xc, URZ         // hd -= 12
    @UP0 UIADD3 UR36, UPT, UPT, UR36, 0x1, URZ          // ++sp
    UISETP.GE.U32.AND UP0, UPT, UR37, 0xc, UPT          // hd >= 12? (divmod iter 3)
    @UP0 UIADD3 UR37, UPT, UPT, UR37, -0xc, URZ         // hd -= 12
    @UP0 UIADD3 UR36, UPT, UPT, UR36, 0x1, URZ          // ++sp
    UISETP.GE.U32.AND UP0, UPT, UR37, 0xc, UPT          // hd >= 12? (divmod iter 4)
    @UP0 UIADD3 UR37, UPT, UPT, UR37, -0xc, URZ         // hd -= 12
    @UP0 UIADD3 UR36, UPT, UPT, UR36, 0x1, URZ          // ++sp
    UMOV UR47, 0x1                                      // w0 kind = 1 (ATTN)
    USHF.L.U32 UR49, UR36, 0x10, URZ                    // sp << 16
    ULOP3.LUT UR49, UR49, UR37, URZ, 0xfc, !UPT         // w1 = (sp << 16) | hd
    UMOV UR51, UR34                                     // w2 = n_splits
    UMOV UR55, URZ                                      // w3 = 0 (no weight stage)
    BRA.U pp_w14_do_push                                // push ATTN TaskDesc
    pp_w14_chk_o:
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x2, UPT          // UP0 = (state == 2 O)
    BRA.U !UP0, pp_w14_chk_fc                           // check FC state
    UMOV UR32, 0x3                                      // next state = 3 (FC)
    UMOV UR31, UR25                                     // FC starts at t = my_rank
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x30, UPT         // UP0 = (my_rank < 48 O owner)
    BRA.U !UP0, pp_w14_chk_fc                           // no O task -> check FC
    UMOV UR47, 0x2                                      // w0 kind = 2 (O)
    UIADD3 UR49, UPT, UPT, UR25, 0x10000, URZ           // w1 = (1<<16) | my_rank
    UMOV UR51, URZ                                      // w2 = 0
    UIADD3 UR55, UPT, UPT, UR30, UR25, URZ              // l*576 + my_rank
    UIADD3 UR55, UPT, UPT, UR55, 0x90, URZ              // w3 = l*576 + 144 + my_rank
    BRA.U pp_w14_do_push                                // push O TaskDesc
    pp_w14_chk_fc:
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x3, UPT          // UP0 = (state == 3 FC)
    BRA.U !UP0, pp_w14_chk_down                         // check DOWN state
    UISETP.LT.U32.AND UP0, UPT, UR31, 0xc0, UPT         // FC: t < 192?
    BRA.U !UP0, pp_w14_to_down                          // done FC -> state = 4 (DOWN)
    UMOV UR47, 0x3                                      // w0 kind = 3 (FC)
    UIADD3 UR49, UPT, UPT, UR31, 0x10000, URZ           // w1 = (1<<16) | t
    UMOV UR51, URZ                                      // w2 = 0
    UIADD3 UR55, UPT, UPT, UR30, UR31, URZ              // l*576 + t
    UIADD3 UR55, UPT, UPT, UR55, 0xc0, URZ              // w3 = l*576 + 192 + t
    UIADD3 UR31, UPT, UPT, UR31, UR6, URZ               // t += die_sms
    BRA.U pp_w14_do_push                                // push FC TaskDesc
    pp_w14_to_down:
    UMOV UR32, 0x4                                      // state = 4 (DOWN)
    pp_w14_chk_down:
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x4, UPT          // UP0 = (state == 4 DOWN)
    BRA.U !UP0, pp_w14_chk_lm                           // check LM state
    // Advance layer & state now (either emit DOWN or skip straight to next layer/LM).
    UMOV UR34, UR23                                     // save layer for DOWN emit
    UIMAD UR33, UR23, 0x240, URZ                        // UR33 = saved_layer * 576
    UIADD3 UR23, UPT, UPT, UR23, 0x1, URZ               // ++local_layer
    UISETP.LT.U32.AND UP1, UPT, UR23, UR4, UPT          // UP1 = (local_layer < half_l)
    @UP1  UMOV UR32, URZ                                // more layers -> state = 0 (QKV)
    @!UP1 UMOV UR32, 0x5                                // last layer -> state = 5 (LM)
    @UP1  UMOV UR31, UR22                               // next QKV t = my_qkv_t0
    @!UP1 UMOV UR31, UR25                               // LM t = my_rank
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x30, UPT         // UP0 = (my_rank < 48 DOWN owner)
    BRA.U !UP0, pp_w14_task_loop                        // no DOWN -> loop state machine
    // Emit DOWN for saved layer UR34 (pack w0 with UR34, keep UR23 advanced!).
    UMOV UR47, 0x4                                      // w0 kind = 4 (DOWN)
    UIADD3 UR49, UPT, UPT, UR25, 0x40000, URZ           // w1 = (4<<16) | my_rank
    UMOV UR51, URZ                                      // w2 = 0
    ULEA UR55, UR25, UR33, 0x2                          // saved_l*576 + my_rank*4
    UIADD3 UR55, UPT, UPT, UR55, 0x180, URZ             // w3 = saved_l*576 + 384 + r*4
    USHF.L.U32 UR36, UR20, 0x8, URZ                     // cur_step << 8
    ULOP3.LUT UR36, UR47, UR36, URZ, 0xfc, !UPT         // kind | (step << 8)
    USHF.L.U32 UR37, UR34, 0x18, URZ                    // saved_layer << 24
    ULOP3.LUT UR36, UR36, UR37, URZ, 0xfc, !UPT         // pack w0 w/ saved_layer
    BRA.U pp_w14_push_w0_ready                          // push DOWN (UR36 ready)
    pp_w14_chk_lm:
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x5, UPT          // UP0 = (state == 5 LM)
    BRA.U !UP0, pp_w14_emit_se                          // else emit STEP_END / DONE
    UMOV UR32, 0x6                                      // next state = 6 (SE/DONE)
    UISETP.EQ.U32.AND UP0, UPT, UR21, URZ, UPT          // UP0 = (my_lm_cnt == 0)
    BRA.U UP0, pp_w14_emit_se                           // no LM tiles -> emit SE/DONE
    UMOV UR47, 0x5                                      // w0 kind = 5 (LM)
    USHF.L.U32 UR49, UR21, 0x10, URZ                    // my_lm_cnt << 16
    ULOP3.LUT UR49, UR49, UR25, URZ, 0xfc, !UPT         // w1 = (my_lm_cnt<<16) | my_rank
    UMOV UR51, URZ                                      // w2 = 0
    UIMAD UR55, UR4, 0x240, UR25                        // w3 = half_l*576 + my_rank
    BRA.U pp_w14_do_push                                // push batched LM TaskDesc
    pp_w14_emit_se:
    UIADD3 UR35, UPT, UPT, UR0, -0x1, URZ               // n_steps - 1
    UISETP.EQ.U32.AND UP5, UPT, UR20, UR35, UPT         // UP5 = (cur_step == n_steps-1)
    UMOV UR47, 0x6                                      // w0 kind = 6 (STEP_END)
    @UP5 UMOV UR47, 0x7                                 // last step: kind = 7 (DONE)
    UMOV UR49, URZ                                      // w1 = 0
    UMOV UR51, URZ                                      // w2 = 0
    UMOV UR55, URZ                                      // w3 = 0
    // Pack w0 using current UR20 before advancing to next step!
    USHF.L.U32 UR36, UR20, 0x8, URZ                     // cur_step << 8
    ULOP3.LUT UR36, UR47, UR36, URZ, 0xfc, !UPT         // pack w0 = kind | (step<<8)
    @!UP5 UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ         // ++cur_step (if !last)
    UMOV UR23, URZ                                      // reset local_layer = 0
    UMOV UR32, URZ                                      // reset state = 0 (QKV)
    UMOV UR31, UR22                                     // reset t = my_qkv_t0
    BRA.U pp_w14_push_w0_ready                          // push SE/DONE (UR36 ready)

    pp_w14_do_push:
    USHF.L.U32 UR36, UR20, 0x8, URZ                     // cur_step << 8
    ULOP3.LUT UR36, UR47, UR36, URZ, 0xfc, !UPT         // kind | (step << 8)
    USHF.L.U32 UR37, UR23, 0x18, URZ                    // local_layer << 24
    ULOP3.LUT UR36, UR36, UR37, URZ, 0xfc, !UPT         // w0 = kind|(step<<8)|(l<<24)
    pp_w14_push_w0_ready:
    // Wait tq_empty[slot] (mbar 12..15 at +0x60)
    ULOP3.LUT UR40, UR19, 0x3, URZ, 0xc0, !UPT          // tq_slot = tq_seq & 3
    USHF.R.U32.HI UR41, URZ, 0x2, UR19                  // tq_lap = tq_seq >> 2
    USHF.L.U32 UR41, UR41, 0x1f, URZ                    // expect_phase = lap << 31
    ULEA UR40, UR40, UR16, 0x3                          // UR40 = UR16 + slot*8
    MOV R25, UR41                                       // R25 = tq_empty phase bit
    pp_w14_wait_te:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR40+0x60], R25 // wait tq_empty[slot] (+0x60)
    @!P0 BRA.U.ANY pp_w14_wait_te                       // spin until all 13 consumers free
    MOV R28, UR36                                       // R28 = w0
    MOV R29, UR49                                       // R29 = w1
    MOV R30, UR51                                       // R30 = w2
    MOV R31, UR55                                       // R31 = w3
    ULOP3.LUT UR36, UR19, 0x3, URZ, 0xc0, !UPT          // tq_slot = tq_seq & 3
    ULEA UR36, UR36, UR16, 0x4                          // UR36 = UR16 + slot*16
    @P4 STS.128 [UR36+0x480], R28                       // write TaskDesc -> tq[slot]
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR40+0x40], RZ   // signal tq_full[slot] (+0x40)
    UIADD3 UR19, UPT, UPT, UR19, 0x1, URZ               // ++tq_seq
    UISETP.NE.U32.AND UP0, UPT, UR47, 0x7, UPT          // UP0 = (kind != KIND_DONE)
    BRA.U UP0, pp_w14_task_loop                         // loop until KIND_DONE pushed
    BRA.U pp_teardown                                   // W14 exits to teardown

    // =================================================================================================================
    // ENGINE 4: [W15] Uniform 1,536B (3x LDG.128) Activation Loader & 48-Pair FP32 LayerNorm Computer
    //   Cluster=2 split: CTA 0 polls chunks 0..4 (or 0,2) & LM act; CTA 1 computes LN stats & loads chunks 5..6.
    //   Uses VIMNMX3 sentinel polls (+0.0 = unwritten), hoisted peer expect_tx RED, STAS.128 mcast, MUFU.RSQ.
    // =================================================================================================================
    pp_eng_w15:
    UMOV UR20, URZ                                      // UR20 = step = 0
    ULOP3.LUT UR13, UR12, 0x1, URZ, 0x3c, !UPT          // peer ctarank = ctarank ^ 1
    USHF.L.U32 UR13, UR13, 0x18, URZ                    // UR13 = peer DSMEM bit 24
    ISETP.LT.U32.AND P5, PT, R17, 0x10, PT              // P5 = (lane < 16) (48-pair LN)
    SHF.L.U32 R20, R17, 0x4, RZ                         // R20 = lane * 16 B (0..496)
    UISETP.LT.U32.AND UP6, UPT, UR25, 0x30, UPT         // UP6 = (my_rank < 48)
    pp_w15_step_loop:
    ULOP3.LUT UR21, UR20, 0x1, URZ, 0xc0, !UPT          // UR21 = step & 1 (parity)
    UIMAD UR54, UR21, 0x30000, URZ                      // parity * 0x30000
    UIADD3 UR54, UPT, UPT, UR54, 0x1000, URZ            // UR54 = act_set_off (+0x1000)
    UMOV UR22, URZ                                      // UR22 = local_layer = 0
    // Per-layer loop (half_l layers)
    pp_w15_layer_loop:
    UIMAD UR23, UR20, UR4, UR22                         // epoch = step*half_l + l
    ULOP3.LUT UR26, UR23, 0x1, URZ, 0xc0, !UPT          // UR26 = b = epoch & 1
    USHF.R.U32.HI UR27, URZ, 0x1, UR23                  // lap = epoch >> 1
    USHF.L.U32 UR27, UR27, 0x1f, URZ                    // UR27 = phase = lap << 31
    // Wait local layer_free[b] (+0x098), then cluster cl_lfree[b] (+0x170, exp=2, ph=0)
    ULEA UR30, UR26, UR16, 0x3                          // UR30 = UR16 + b*8
    MOV R25, UR27                                       // R25 = layer_free phase bit
    pp_w15_wait_lfree:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR30+0x098], R25 // wait local layer_free[b]
    @!P0 BRA.U.ANY pp_w15_wait_lfree                    // spin until W12 frees slot b
    UIADD3 UR34, UPT, UPT, UR30, 0x170, URZ             // local &cl_lfree[b] (+0x170)
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR34], RZ        // arrive local cl_lfree[b]
    ULOP3.LUT UR34, UR34, 0x00ffffff, URZ, 0xc0, !UPT   // strip rank bit 24
    UIADD3 UR34, UPT, UPT, UR34, UR13, URZ              // peer &cl_lfree[b]
    @P4 SYNCS.ARRIVE.TRANS64.RED.A1T0 RZ, [UR34], RZ    // arrive peer cl_lfree[b] (RED)
    pp_w15_wait_cl_lfree:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR30+0x170], R25 // wait both CTAs cl_lfree[b]
    @!P0 BRA.U.ANY pp_w15_wait_cl_lfree                 // spin until peer arrives
    UIMAD UR28, UR26, 0x2a00, UR16                      // layer_act base + b*0x2a00
    UIADD3 UR28, UPT, UPT, UR28, 0x1f00, URZ            // UR28 = &layer_act[b][0] (0x1f00)
    UIMAD UR29, UR26, 0x38, UR16                        // act_full base + b*0x38
    UIADD3 UR29, UPT, UPT, UR29, 0x0c8, URZ             // UR29 = &act_full[b][0] (+0x0c8)
    // Split work: CTA 0 fetches chunks 0..4 (UP6) or 0,2 (!UP6);
    // CTA 1 computes ln1/ln2 stats first, then fetches chunks 5..6 (UP6 only).
    UISETP.NE.U32.AND UP0, UPT, UR12, URZ, UPT          // UP0 = (cluster_rank != 0)
    BRA.U UP0, pp_w15_c1_ln_start                       // CTA 1 computes LN stats first
    UMOV UR31, URZ                                      // CTA 0: cid = 0
    UMOV UR14, 0x5                                      // CTA 0: end = 5 (UP6: 0..4)
    UMOV UR15, 0x1                                      // CTA 0: cid step = 1
    @!UP6 UMOV UR14, 0x3                                // !UP6: end = 3 (0, 2 only)
    @!UP6 UMOV UR15, 0x2                                // !UP6: cid step = 2
    BRA.U pp_w15_chunk_loop                             // CTA 0 enters chunk loader

    // -----------------------------------------------------------------------------------------------------------------
    // W15 CTA 1: LayerNorm 1 & 2 Stats (48-Pair LDG.E.64 Poll -> Warp Reduce -> MUFU.RSQ -> Local + STAS.64)
    // -----------------------------------------------------------------------------------------------------------------
    pp_w15_c1_ln_start:
    UMOV UR31, URZ                                      // UR31 = k = 0 (ln1), then 1 (ln2)
    pp_w15_c1_ln_loop:
    USHF.L.U32 UR36, UR22, 0x1, URZ                     // 2 * local_layer
    UIADD3 UR36, UPT, UPT, UR36, UR31, URZ              // UR36 = ln_idx = 2*l + k
    USHF.L.U32 UR37, UR26, 0x1, URZ                     // b * 2
    UIADD3 UR37, UPT, UPT, UR37, UR31, URZ              // ln_slot = b*2 + k
    ULEA UR37, UR37, UR16, 0x3                          // UR37 = UR16 + ln_slot*8
    UIADD3 UR38, UPT, UPT, UR37, 0x138, URZ             // UR38 = &ln_st_ready[b][k]
    UIADD3 UR37, UPT, UPT, UR37, 0x5b0, URZ             // UR37 = &ln_st_smem[ln_slot]
    UIMAD UR39, UR36, 0x200, UR54                       // act_set + ln_idx*0x200
    UIADD3 UR39, UPT, UPT, UR39, 0x100, URZ             // UR39 = &ln_part[ln_idx] (+0x100)
    SHF.L.U32 R26, R17, 0x3, RZ                         // lane * 8 B
    IADD3 R26, R26, UR39, RZ                            // R26 = ln_part + lane*8
    // 124M-H: hoist peer expect_tx=8 before poll so RED overlaps LDG RTT!
    ULOP3.LUT UR35, UR37, 0x00ffffff, URZ, 0xc0, !UPT   // strip rank bit 24
    UIADD3 UR35, UPT, UPT, UR35, UR13, URZ              // peer &ln_st_smem
    MOV R44, UR35                                       // R44 = peer &ln_st_smem
    ULOP3.LUT UR35, UR38, 0x00ffffff, URZ, 0xc0, !UPT   // strip rank bit 24
    UIADD3 UR35, UPT, UPT, UR35, UR13, URZ              // peer &ln_st_ready
    MOV R45, UR35                                       // R45 = peer &ln_st_ready
    MOV R25, 0x8                                        // expect_tx = 8 B ({s, neg_t})
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R45+URZ], R25     // hoist peer expect_tx=8 (RED)
    pp_w15_poll_lnp_lyr:
    LDG.E.64.STRONG.GPU R32, [R26.U32+UR10] {S4 W0 R- B0,1,2,3,4,5} // poll ln_part[0..31] (W0)
    @P5 LDG.E.64.STRONG.GPU R34, [R26.U32+UR10+0x100] {S1 W1 R- B-} // poll ln_part[32..47] (W1)
    VIMNMX3.U32 R22, R32, R33, R33, PT                  // min3({s1,s2}) sentinel check
    ISETP.EQ.U32.AND P0, PT, R22, RZ, PT                // P0 = any zero in pair 0
    @P5 VIMNMX3.U32 R23, R34, R35, R35, PT              // min3 pair 1 (lanes < 16)
    @P5 ISETP.EQ.U32.OR P0, PT, R23, RZ, P0             // P0 |= zero in pair 1
    @P0 BRA.U.ANY pp_w15_poll_lnp_lyr_backoff           // backoff if all/any unwritten
    @!P5 MOV R34, RZ                                    // zero s1 slot for lanes >= 16
    @!P5 MOV R35, RZ                                    // zero s2 slot for lanes >= 16
    FADD.FTZ R32, R32, R34                              // s1 = pair0.s1 + pair1.s1
    FADD.FTZ R33, R33, R35                              // s2 = pair0.s2 + pair1.s2
    SHFL.BFLY PT, R34, R32, 0x10, 0x1f                  // s1 bfly xor 16
    SHFL.BFLY PT, R35, R33, 0x10, 0x1f                  // s2 bfly xor 16
    FADD.FTZ R32, R32, R34                              // s1 += partner (d=16)
    FADD.FTZ R33, R33, R35                              // s2 += partner (d=16)
    SHFL.BFLY PT, R34, R32, 0x8, 0x1f                   // s1 bfly xor 8
    SHFL.BFLY PT, R35, R33, 0x8, 0x1f                   // s2 bfly xor 8
    FADD.FTZ R32, R32, R34                              // s1 += partner (d=8)
    FADD.FTZ R33, R33, R35                              // s2 += partner (d=8)
    SHFL.BFLY PT, R34, R32, 0x4, 0x1f                   // s1 bfly xor 4
    SHFL.BFLY PT, R35, R33, 0x4, 0x1f                   // s2 bfly xor 4
    FADD.FTZ R32, R32, R34                              // s1 += partner (d=4)
    FADD.FTZ R33, R33, R35                              // s2 += partner (d=4)
    SHFL.BFLY PT, R34, R32, 0x2, 0x1f                   // s1 bfly xor 2
    SHFL.BFLY PT, R35, R33, 0x2, 0x1f                   // s2 bfly xor 2
    FADD.FTZ R32, R32, R34                              // s1 += partner (d=2)
    FADD.FTZ R33, R33, R35                              // s2 += partner (d=2)
    SHFL.BFLY PT, R34, R32, 0x1, 0x1f                   // s1 bfly xor 1
    SHFL.BFLY PT, R35, R33, 0x1, 0x1f                   // s2 bfly xor 1
    FADD.FTZ R32, R32, R34                              // s1 += partner (d=1)
    FADD.FTZ R33, R33, R35                              // s2 += partner (d=1)
    LDCU.64 UR40, c[0x3][0x250]                         // {1/768, 1e-5f}
    FMUL.FTZ R32, R32, UR40                             // mean = sum1 * (1/768)
    FMUL.FTZ R33, R33, UR40                             // e_x2 = sum2 * (1/768)
    FMUL.FTZ R34, R32, R32                              // mean^2
    FADD.FTZ R33, R33, -R34                             // var = e_x2 - mean^2
    FMNMX R33, R33, RZ, !PT                             // clamp var >= 0.0f
    FADD.FTZ R33, R33, UR41                             // var + eps (1e-5f)
    MUFU.RSQ R34, R33                                   // R34 = s = rsqrt(var + eps)
    FMUL.FTZ R35, -R32, R34                             // R35 = neg_t = -mean * s
    @P4 STS.64 [UR37], R34                              // store {s, neg_t} local SMEM
    FENCE.VIEW.ASYNC.S                                  // fence STS before arrive
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR38], RZ        // wake local W8..11 ln_st_ready
    @P4 STAS.64 [R44.64], R34                           // multicast {s, neg_t} -> CTA 0
    UIADD3 UR31, UPT, UPT, UR31, 0x1, URZ               // ++k
    UISETP.LT.U32.AND UP5, UPT, UR31, 0x2, UPT          // UP5 = (k < 2)
    BRA.U UP5, pp_w15_c1_ln_loop                        // compute ln2 stats
    BRA.U !UP6, pp_w15_next_layer                       // !UP6 skips mlp[2..3] chunks
    UMOV UR31, 0x5                                      // CTA 1 (UP6): cid = 5 (mlp[2])
    UMOV UR14, 0x7                                      // CTA 1: end = 7 (cid = 5, 6)
    UMOV UR15, 0x1                                      // CTA 1: cid step = 1

    // -----------------------------------------------------------------------------------------------------------------
    // W15 CHUNK LOADER: 3x LDG.E.128 VIMNMX3 Poll -> Local STS.128 + Wake W12 + Peer STAS.128 Multicast
    // -----------------------------------------------------------------------------------------------------------------
    pp_w15_chunk_loop:
    UISETP.EQ.U32.AND UP0, UPT, UR31, URZ, UPT          // UP0 = (cid == 0 ln1)
    UISETP.EQ.U32.AND UP1, UPT, UR31, 0x1, UPT          // UP1 = (cid == 1 attn)
    UISETP.EQ.U32.AND UP2, UPT, UR31, 0x2, UPT          // UP2 = (cid == 2 ln2)
    UIADD3 UR33, UPT, UPT, UR31, -0x3, URZ              // mlp_sub = cid - 3
    UIMAD UR32, UR22, 0x1800, UR54                      // act_set + l*0x1800
    UIMAD UR32, UR33, 0x600, UR32                       // + mlp_sub * 0x600
    UIADD3 UR32, UPT, UPT, UR32, 0x21000, URZ           // mlp_act[l][sub] (+0x21000)
    UIMAD UR34, UR22, 0x1000, UR54                      // act_set + l*0x1000
    @UP0 UIADD3 UR32, UPT, UPT, UR34, 0x0f000, URZ      // ln1: h_scaled[2*l] (+0x0f000)
    UIMAD UR34, UR22, 0x800, UR54                       // act_set + l*0x800
    @UP1 UIADD3 UR32, UPT, UPT, UR34, 0x1e000, URZ      // attn: attn_out[l] (+0x1e000)
    UIMAD UR34, UR22, 0x1000, UR54                      // act_set + l*0x1000
    @UP2 UIADD3 UR32, UPT, UPT, UR34, 0x0f800, URZ      // ln2: h_scaled[2*l+1] (+0x0f800)
    UIMAD UR33, UR31, 0x600, UR28                       // UR33 = local &layer_act[b][cid]
    ULEA UR34, UR31, UR29, 0x3                          // UR34 = local &act_full[b][cid]
    // Register peer expect_tx = 0x600 before polling so it overlaps LDG RTT
    ULOP3.LUT UR35, UR34, 0x00ffffff, URZ, 0xc0, !UPT   // strip rank bit 24
    UIADD3 UR35, UPT, UPT, UR35, UR13, URZ              // peer &act_full[b][cid]
    MOV R45, UR35                                       // R45 = peer &act_full[b][cid]
    ULOP3.LUT UR35, UR33, 0x00ffffff, URZ, 0xc0, !UPT   // strip rank bit 24
    UIADD3 UR35, UPT, UPT, UR35, UR13, URZ              // peer &layer_act[b][cid]
    MOV R44, UR35                                       // R44 = peer dst base
    IADD3 R44, R44, R20, RZ                             // R44 = peer dst + lane*16
    MOV R25, 0x600                                      // expect_tx = 0x600 (1,536 B)
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R45+URZ], R25     // hoist peer expect_tx=0x600 RED
    IADD3 R24, R20, UR32, RZ                            // R24 = src_off + lane*16
    pp_w15_poll3:
    LDG.E.128.STRONG.GPU R32, [R24.U32+UR10] {S4 W0 R- B0,1,2,3,4,5} // poll chunk[0..511B] (W0)
    LDG.E.128.STRONG.GPU R36, [R24.U32+UR10+0x200] {S4 W1 R- B-} // poll chunk[512..1023B] (W1)
    LDG.E.128.STRONG.GPU R40, [R24.U32+UR10+0x400] {S1 W2 R- B-} // poll chunk[1024..1535B] (W2)
    VIMNMX3.U16x2 R22, R32, R33, R34, PT                // sentinel check seg0 (words 0..2)
    VIMNMX3.U16x2 R23, R36, R37, R38, PT                // sentinel check seg1 (words 0..2)
    VIMNMX3.U16x2 R26, R40, R41, R42, PT                // sentinel check seg2 (words 0..2)
    VIMNMX3.U16x2 R22, R22, 0x10001, R35, PT            // seg0 +word3 vs 0x10001 (+0.0)
    VIMNMX3.U16x2 R23, R23, 0x10001, R39, PT            // seg1 +word3 vs 0x10001 (+0.0)
    VIMNMX3.U16x2 R26, R26, 0x10001, R43, PT            // seg2 +word3 vs 0x10001 (+0.0)
    ISETP.NE.U32.AND P0, PT, R22, 0x10001, PT           // P0 = seg0 has +0.0 sentinel
    ISETP.NE.U32.AND P1, PT, R23, 0x10001, PT           // P1 = seg1 has +0.0 sentinel
    ISETP.NE.U32.AND P2, PT, R26, 0x10001, PT           // P2 = seg2 has +0.0 sentinel
    PLOP3.LUT P3, PT, P0, P1, P2, 0xfe, 0x0             // P3 = any seg unwritten
    @P3 BRA.U.ANY pp_w15_poll3_backoff                  // backoff if any lane unwritten
    STS.128 [R20+UR33], R32                             // local STS seg0 (+0x000)
    STS.128 [R20+UR33+0x200], R36                       // local STS seg1 (+0x200)
    STS.128 [R20+UR33+0x400], R40                       // local STS seg2 (+0x400)
    FENCE.VIEW.ASYNC.S                                  // fence STS before wake W12
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR34], RZ        // wake local W12 act_full[b][cid]
    STAS.128 [R44.64], R32                              // peer STAS seg0 (+0x000)
    STAS.128 [R44.64+0x200], R36                        // peer STAS seg1 (+0x200)
    STAS.128 [R44.64+0x400], R40                        // peer STAS seg2 (+0x400)
    // Profiler timestamp for QKV/O/FC/DOWN start (rank==0, step==1)
    UIADD3 UR31, UPT, UPT, UR31, UR15, URZ              // cid += cid_step
    UISETP.LT.U32.AND UP5, UPT, UR31, UR14, UPT         // UP5 = (cid < cid_end)
    BRA.U UP5, pp_w15_chunk_loop                        // next activation chunk
    pp_w15_next_layer:
    UIADD3 UR22, UPT, UPT, UR22, 0x1, URZ               // ++local_layer
    UISETP.LT.U32.AND UP5, UPT, UR22, UR4, UPT          // UP5 = (local_layer < half_l)
    BRA.U UP5, pp_w15_layer_loop                        // next layer

    // -----------------------------------------------------------------------------------------------------------------
    // W15 LM PHASE: LM Activation Chunk (CTA 0) & Final LayerNorm Stats (CTA 1) in Parallel
    // -----------------------------------------------------------------------------------------------------------------
    USHF.R.U32.HI UR27, URZ, 0x1, UR20                  // lap_lm = step >> 1
    USHF.L.U32 UR27, UR27, 0x1f, URZ                    // UR27 = phase = lap_lm << 31
    ULEA UR30, UR21, UR16, 0x3                          // UR30 = UR16 + parity*8
    MOV R25, UR27                                       // R25 = lm_free phase bit
    pp_w15_wait_lmfree:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR30+0x0a8], R25 // wait local lm_free[parity]
    @!P0 BRA.U.ANY pp_w15_wait_lmfree                   // spin until W12 frees LM slot
    UIADD3 UR34, UPT, UPT, UR30, 0x180, URZ             // local &cl_lmfree[parity] (+0x180)
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR34], RZ        // arrive local cl_lmfree
    ULOP3.LUT UR34, UR34, 0x00ffffff, URZ, 0xc0, !UPT   // strip rank bit 24
    UIADD3 UR34, UPT, UPT, UR34, UR13, URZ              // peer &cl_lmfree
    @P4 SYNCS.ARRIVE.TRANS64.RED.A1T0 RZ, [UR34], RZ    // arrive peer cl_lmfree (RED)
    pp_w15_wait_cl_lmfree:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR30+0x180], R25 // wait both CTAs cl_lmfree
    @!P0 BRA.U.ANY pp_w15_wait_cl_lmfree                // spin until peer arrives
    UISETP.NE.U32.AND UP0, UPT, UR12, URZ, UPT          // UP0 = (cluster_rank != 0)
    BRA.U UP0, pp_w15_c1_final_ln                       // CTA 1 computes final LN stats
    UIMAD UR32, UR4, 0x1000, UR54                       // act_set + half_l*0x1000
    UIADD3 UR32, UPT, UPT, UR32, 0x0f000, URZ           // UR32 = h_scaled[2*half_l]
    UIMAD UR33, UR21, 0x600, UR16                       // lm_act base + parity*0x600
    UIADD3 UR33, UPT, UPT, UR33, 0x1300, URZ            // UR33 = &lm_act[parity] (0x1300)
    UIADD3 UR34, UPT, UPT, UR30, 0x0b8, URZ             // UR34 = &lm_act_full (+0x0b8)
    ULOP3.LUT UR35, UR34, 0x00ffffff, URZ, 0xc0, !UPT   // strip rank bit 24
    UIADD3 UR35, UPT, UPT, UR35, UR13, URZ              // peer &lm_act_full
    MOV R45, UR35                                       // R45 = peer &lm_act_full
    ULOP3.LUT UR35, UR33, 0x00ffffff, URZ, 0xc0, !UPT   // strip rank bit 24
    UIADD3 UR35, UPT, UPT, UR35, UR13, URZ              // peer &lm_act[parity]
    MOV R44, UR35                                       // R44 = peer dst base
    IADD3 R44, R44, R20, RZ                             // R44 = peer dst + lane*16
    MOV R25, 0x600                                      // expect_tx = 0x600 (1,536 B)
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R45+URZ], R25     // hoist peer expect_tx=0x600 RED
    IADD3 R24, R20, UR32, RZ                            // R24 = src_off + lane*16
    pp_w15_poll_lm:
    LDG.E.128.STRONG.GPU R32, [R24.U32+UR10] {S4 W0 R- B0,1,2,3,4,5} // poll LM chunk seg0 (W0)
    LDG.E.128.STRONG.GPU R36, [R24.U32+UR10+0x200] {S4 W1 R- B-} // poll LM chunk seg1 (W1)
    LDG.E.128.STRONG.GPU R40, [R24.U32+UR10+0x400] {S1 W2 R- B-} // poll LM chunk seg2 (W2)
    VIMNMX3.U16x2 R22, R32, R33, R34, PT                // sentinel check seg0 (words 0..2)
    VIMNMX3.U16x2 R23, R36, R37, R38, PT                // sentinel check seg1 (words 0..2)
    VIMNMX3.U16x2 R26, R40, R41, R42, PT                // sentinel check seg2 (words 0..2)
    VIMNMX3.U16x2 R22, R22, 0x10001, R35, PT            // seg0 +word3 vs 0x10001 (+0.0)
    VIMNMX3.U16x2 R23, R23, 0x10001, R39, PT            // seg1 +word3 vs 0x10001 (+0.0)
    VIMNMX3.U16x2 R26, R26, 0x10001, R43, PT            // seg2 +word3 vs 0x10001 (+0.0)
    ISETP.NE.U32.AND P0, PT, R22, 0x10001, PT           // P0 = seg0 has +0.0 sentinel
    ISETP.NE.U32.AND P1, PT, R23, 0x10001, PT           // P1 = seg1 has +0.0 sentinel
    ISETP.NE.U32.AND P2, PT, R26, 0x10001, PT           // P2 = seg2 has +0.0 sentinel
    PLOP3.LUT P3, PT, P0, P1, P2, 0xfe, 0x0             // P3 = any seg unwritten
    @P3 BRA.U.ANY pp_w15_poll_lm_backoff                // backoff if any lane unwritten
    STS.128 [R20+UR33], R32                             // local STS LM seg0 (+0x000)
    STS.128 [R20+UR33+0x200], R36                       // local STS LM seg1 (+0x200)
    STS.128 [R20+UR33+0x400], R40                       // local STS LM seg2 (+0x400)
    FENCE.VIEW.ASYNC.S                                  // fence STS before wake W12
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR34], RZ        // wake local W12 lm_act_full
    STAS.128 [R44.64], R32                              // peer STAS LM seg0 (+0x000)
    STAS.128 [R44.64+0x200], R36                        // peer STAS LM seg1 (+0x200)
    STAS.128 [R44.64+0x400], R40                        // peer STAS LM seg2 (+0x400)
    BRA.U pp_w15_lm_done                                // done LM chunk -> wait argmax

    pp_w15_c1_final_ln:
    USHF.L.U32 UR36, UR4, 0x1, URZ                      // UR36 = ln_idx = 2 * half_l
    UIADD3 UR38, UPT, UPT, UR30, 0x158, URZ             // UR38 = &ln_st_lm_rdy (+0x158)
    UIADD3 UR37, UPT, UPT, UR30, 0x5d0, URZ             // UR37 = &ln_st_smem[4+par] (+0x5d0)
    UIMAD UR39, UR36, 0x200, UR54                       // act_set + ln_idx*0x200
    UIADD3 UR39, UPT, UPT, UR39, 0x100, URZ             // UR39 = &ln_part[2*half_l]
    SHF.L.U32 R26, R17, 0x3, RZ                         // lane * 8 B
    IADD3 R26, R26, UR39, RZ                            // R26 = ln_part + lane*8
    // 124M-H: hoist peer expect_tx=8 before final-LN poll so RED overlaps LDG RTT!
    ULOP3.LUT UR35, UR37, 0x00ffffff, URZ, 0xc0, !UPT   // strip rank bit 24
    UIADD3 UR35, UPT, UPT, UR35, UR13, URZ              // peer &ln_st_smem
    MOV R44, UR35                                       // R44 = peer &ln_st_smem
    ULOP3.LUT UR35, UR38, 0x00ffffff, URZ, 0xc0, !UPT   // strip rank bit 24
    UIADD3 UR35, UPT, UPT, UR35, UR13, URZ              // peer &ln_st_lm_rdy
    MOV R45, UR35                                       // R45 = peer &ln_st_lm_rdy
    MOV R25, 0x8                                        // expect_tx = 8 B ({s, neg_t})
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R45+URZ], R25     // hoist peer expect_tx=8 (RED)
    pp_w15_poll_lnp:
    LDG.E.64.STRONG.GPU R32, [R26.U32+UR10] {S4 W0 R- B0,1,2,3,4,5} // poll final ln_part[0..31] (W0)
    @P5 LDG.E.64.STRONG.GPU R34, [R26.U32+UR10+0x100] {S1 W1 R- B-} // poll final ln_part[32..47] (W1)
    VIMNMX3.U32 R22, R32, R33, R33, PT                  // min3({s1,s2}) sentinel check
    ISETP.EQ.U32.AND P0, PT, R22, RZ, PT                // P0 = any zero in pair 0
    @P5 VIMNMX3.U32 R23, R34, R35, R35, PT              // min3 pair 1 (lanes < 16)
    @P5 ISETP.EQ.U32.OR P0, PT, R23, RZ, P0             // P0 |= zero in pair 1
    @P0 BRA.U.ANY pp_w15_poll_lnp                       // tight spin until written
    @!P5 MOV R34, RZ                                    // zero s1 slot for lanes >= 16
    @!P5 MOV R35, RZ                                    // zero s2 slot for lanes >= 16
    FADD.FTZ R32, R32, R34                              // s1 = pair0.s1 + pair1.s1
    FADD.FTZ R33, R33, R35                              // s2 = pair0.s2 + pair1.s2
    SHFL.BFLY PT, R34, R32, 0x10, 0x1f                  // s1 bfly xor 16
    SHFL.BFLY PT, R35, R33, 0x10, 0x1f                  // s2 bfly xor 16
    FADD.FTZ R32, R32, R34                              // s1 += partner (d=16)
    FADD.FTZ R33, R33, R35                              // s2 += partner (d=16)
    SHFL.BFLY PT, R34, R32, 0x8, 0x1f                   // s1 bfly xor 8
    SHFL.BFLY PT, R35, R33, 0x8, 0x1f                   // s2 bfly xor 8
    FADD.FTZ R32, R32, R34                              // s1 += partner (d=8)
    FADD.FTZ R33, R33, R35                              // s2 += partner (d=8)
    SHFL.BFLY PT, R34, R32, 0x4, 0x1f                   // s1 bfly xor 4
    SHFL.BFLY PT, R35, R33, 0x4, 0x1f                   // s2 bfly xor 4
    FADD.FTZ R32, R32, R34                              // s1 += partner (d=4)
    FADD.FTZ R33, R33, R35                              // s2 += partner (d=4)
    SHFL.BFLY PT, R34, R32, 0x2, 0x1f                   // s1 bfly xor 2
    SHFL.BFLY PT, R35, R33, 0x2, 0x1f                   // s2 bfly xor 2
    FADD.FTZ R32, R32, R34                              // s1 += partner (d=2)
    FADD.FTZ R33, R33, R35                              // s2 += partner (d=2)
    SHFL.BFLY PT, R34, R32, 0x1, 0x1f                   // s1 bfly xor 1
    SHFL.BFLY PT, R35, R33, 0x1, 0x1f                   // s2 bfly xor 1
    FADD.FTZ R32, R32, R34                              // s1 += partner (d=1)
    FADD.FTZ R33, R33, R35                              // s2 += partner (d=1)
    LDCU.64 UR40, c[0x3][0x250]                         // {1/768, 1e-5f}
    FMUL.FTZ R32, R32, UR40                             // mean = sum1 * (1/768)
    FMUL.FTZ R33, R33, UR40                             // e_x2 = sum2 * (1/768)
    FMUL.FTZ R34, R32, R32                              // mean^2
    FADD.FTZ R33, R33, -R34                             // var = e_x2 - mean^2
    FMNMX R33, R33, RZ, !PT                             // clamp var >= 0.0f
    FADD.FTZ R33, R33, UR41                             // var + eps (1e-5f)
    MUFU.RSQ R34, R33                                   // R34 = s = rsqrt(var + eps)
    FMUL.FTZ R35, -R32, R34                             // R35 = neg_t = -mean * s
    @P4 STS.64 [UR37], R34                              // store {s, neg_t} local SMEM
    FENCE.VIEW.ASYNC.S                                  // fence STS before arrive
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR38], RZ        // wake local W8..11 ln_st_lm_rdy
    @P4 STAS.64 [R44.64], R34                           // multicast {s, neg_t} -> CTA 0

    pp_w15_lm_done:
    // Wait argmax_done[step & 1] before entering step + 1
    UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ               // ++step
    UISETP.LT.U32.AND UP5, UPT, UR20, UR0, UPT          // UP5 = (step < n_steps)
    BRA.U !UP5, pp_teardown                             // last step -> teardown
    MOV R27, UR54                                       // R27 = prev act_set_off
    pp_w15_wait_amx:
    @P4 LDG.E.STRONG.GPU R26, [R27.U32+UR10]            // poll argmax_done[prev&1]
    ISETP.NE.U32.AND P0, PT, R26, RZ, P4                // P0 = (argmax_done != 0)
    VOTEU.ANY UP5, P0                                   // broadcast ready flag
    BRA.U UP5, pp_w15_amx_ok                            // proceed to next step
    BRA.U pp_w15_wait_amx                               // spin until argmax_done == 1
    pp_w15_amx_ok:
    UIADD3 UR39, UPT, UPT, UR20, -0x1, URZ              // prev_step = step - 1
    ULOP3.LUT UR39, UR39, 0xff, URZ, 0xc0, !UPT         // prev_step & 0xff
    USHF.L.U32 UR39, UR39, 0x2, URZ                     // index * 4 B (step_zero_arr)
    MOV R27, UR39                                       // R27 = step_zero_arr off
    MOV R25, 0x1                                        // inc = 1
    @P4 REDG.E.ADD.STRONG.GPU [R27.U32+UR10+0x200], R25 // signal W15 done w/ prev ActSet
    BRA.U pp_w15_step_loop                              // next step

    // =================================================================================================================
    // ENGINE 5: [W8..11] Unified Epilogues, 2-Die PP Handoffs, 4w/12w Split-K MHA, LM Argmax & Embed
    //   Handles deferred-LN QKV/FC, residual+bias+LN O/DOWN (internal SMEM h_local), running LM argmax,
    //   split-K MHA (up to 5 splits), amortized ActSet zeroing, and symmetric cross-die argmax + F8C12 embed.
    //   Persistent URs: UR18=q (0..3), UR19=tq_seq, UR20=d_idx, UR21=last_ln_key, UR22=s, UR23=neg_t,
    //                   UR26:27={best_val,best_tok}, UR28=w011_bar_ph, UR30=w811_bar_ph, UR32=zeroed_step.
    // =================================================================================================================
    pp_eng_w811:
    ULOP3.LUT UR18, UR17, 0x3, URZ, 0xc0, !UPT          // UR18 = q = warp & 3 (0..3)
    LOP3.LUT R21, R17, 0x1c, RZ, 0xc0, !PT              // isolate bits [4:2] of lane
    SHF.R.U32.HI R21, RZ, 0x2, R21                      // R21 = j = lane >> 2 (0..7)
    LOP3.LUT R20, R17, 0x3, RZ, 0xc0, !PT               // R20 = r4 = lane & 3 (0..3)
    ISETP.LT.U32.AND P5, PT, R17, 0x4, PT               // P5 = (lane < 4), persistent
    ISETP.EQ.U32.AND P3, PT, RZ, UR18, P4               // P3 = (q == 0 && lane == 0)
    UMOV UR20, URZ                                      // UR20 = d_idx = 0 (monotonic)
    UMOV UR21, -0x1                                     // UR21 = last_ln_key = -1
    UMOV UR22, URZ                                      // UR22 = cached LN s = 0
    UMOV UR23, URZ                                      // UR23 = cached LN neg_t = 0
    UMOV UR28, URZ                                      // UR28 = w011_bar_phase = 0
    UMOV UR30, URZ                                      // UR30 = w811_bar_phase = 0
    UMOV UR32, URZ                                      // UR32 = zeroed_step = 0
    LDCU.64 UR26, c[0x3][0x240]                         // UR26:27 = {-1e30f, tok=0}
    BRA.U pp_tq_dequeue                                 // enter shared tq dequeue loop

    pp_w811_dispatch:
    UISETP.GE.U32.AND UP0, UPT, UR47, 0x5, UPT          // UP0 = (kind >= 5 LM/SE/DONE)
    UISETP.LT.U32.AND UP0, UPT, UR32, UR52, UP0         // UP0 &= (zeroed_step < step)
    BRA.U UP0, pp_w811_zero_prev_actset                 // zero prev ActSet cooperatively
    pp_w811_after_zero:
    ULOP3.LUT UR53, UR52, 0x1, URZ, 0xc0, !UPT          // UR53 = step_parity = step & 1
    UIMAD UR54, UR53, 0x30000, URZ                      // parity * 0x30000
    UIADD3 UR54, UPT, UPT, UR54, 0x1000, URZ            // UR54 = act_set_off (+0x1000)
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x1, UPT          // UP0 = (kind == 1 ATTN)
    BRA.U UP0, pp_mha_4w                                // dispatch 4w/12w MHA
    UISETP.GE.U32.AND UP0, UPT, UR47, 0x6, UPT          // UP0 = (kind >= 6 SE/DONE)
    BRA.U UP0, pp_w811_step_end                         // dispatch STEP_END / DONE
    UISETP.EQ.U32.AND UP2, UPT, UR47, 0x2, UPT          // UP2 = (kind == 2 O)
    UISETP.EQ.U32.AND UP3, UPT, UR47, 0x4, UPT          // UP3 = (kind == 4 DOWN)
    UPLOP3.LUT UP0, UPT, UP2, UP3, UPT, 0xfc, 0x0       // UP0 = is_res (O || DOWN)
    UISETP.EQ.U32.AND UP4, UPT, UR47, 0x3, UPT          // UP4 = (kind == 3 FC)
    UISETP.EQ.U32.AND UP5, UPT, UR47, 0x5, UPT          // UP5 = (kind == 5 LM)
    @UP5 UMOV UR31, UR50                                // UR31 = LM tiles remaining
    UIMAD UR33, UR49, 0x10, URZ                         // tile * 16
    ULEA UR33, UR18, UR33, 0x2                          // UR33 = out_row_base = t*16+q*4
    LDCU.64 UR38, c[0x0][0x3b0]                         // UR38:39 = aux base ptr
    UMOV UR34, URZ                                      // tmp = 0 (is_res)
    @!UP0 UMOV UR34, 0x1                                // tmp = 1 (!is_res)
    ISETP.NE.U32.AND P6, PT, RZ, UR34, P5               // P6 = (!is_res && lane < 4)
    BRA.U UP0, pp_w811_res_prefetch                     // O/DOWN prefetch bias/gamma/h_prev
    UMOV UR34, 0x4f4                                    // aux_offs[13] = qkv_cgb_d0
    @UP4 UMOV UR34, 0x4fc                               // aux_offs[15] = fc_cgb_d0
    @UP5 UMOV UR34, 0x504                               // aux_offs[17] = lm_cgb_d0
    ULEA UR34, UR24, UR34, 0x2                          // + side * 4 B (d0/d1 select)
    UIADD3 UR34, UPT, UPT, UR16, UR34, URZ              // SMEM addr of cgb offset
    LDS R68, [UR34]                                     // load cgb_base offset
    UMOV UR35, 0x4800                                   // QKV cgb stride = 2,304 * 8 B
    @UP4 UMOV UR35, 0x6000                              // FC cgb stride = 3,072 * 8 B
    @UP5 UMOV UR35, URZ                                 // LM cgb stride = 0
    UIMAD UR35, UR48, UR35, URZ                         // layer * cgb_stride
    R2UR UR34, R68                                      // R68 -> UR34 = cgb_base
    UIADD3 UR35, UPT, UPT, UR34, UR35, URZ              // cgb_base + layer_stride
    UIMAD.WIDE.U32 UR38, UR35, 0x1, UR38                // UR38:39 = cgb_layer_base ptr
    MOV R64, UR26                                       // R64 = per-lane best_val
    MOV R65, UR27                                       // R65 = per-lane best_tok

    // -----------------------------------------------------------------------------------------------------------------
    // W8..11 TMEM DRAIN: LDTM.x8 -> 3x FSEL Diagonal Mux -> SHFL.BFLY Reduce -> Apply Deferred LN
    // -----------------------------------------------------------------------------------------------------------------
    pp_w811_drain_tmem:
    IADD3 R24, R20, UR33, RZ                            // out_row = tile*16 + q*4 + r4
    SHF.L.U32 R66, R24, 0x3, RZ                         // out_row * 8 B ({c_g, c_b})
    IADD3 R68, P0, PT, R66, UR38, RZ                    // cgb ptr lo
    IADD3.X R69, PT, PT, RZ, UR39, RZ, P0, !PT          // R68:69 = &cgb[out_row]
    @P6 LDG.E.64 R70, desc[UR42][R68.64]                // load {c_gamma, c_beta} (64b)
    ULOP3.LUT UR40, UR20, 0x1, URZ, 0xc0, !UPT          // d_slot = d_idx & 1
    ULEA UR56, UR40, UR16, 0x3                          // UR56 = UR16 + d_slot*8
    USHF.R.U32.HI UR57, URZ, 0x1, UR20                  // d_lap = d_idx >> 1
    ULEA UR40, UR40, 0x60, 0x4                          // UR40 = d_col = 96 + d_slot*16
    USHF.L.U32 UR57, UR57, 0x1f, URZ                    // d_empty/full phase = lap << 31
    MOV R23, UR57                                       // R23 = d_full phase bit
    pp_w811_wait_df:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR56+0x20], R23 // wait d_full[d_slot] (+0x20)
    @!P0 BRA.U.ANY pp_w811_wait_df                      // spin until W12 finishes MMA
    LDTM.x8 R32, tmem[UR40]                             // drain 8 FP32 cols from TMEM
    UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ               // ++d_idx
    LOP3.LUT P0, RZ, R21, 0x1, RZ, 0xc0, !PT            // P0 = j & 1 (mux level 0)
    LOP3.LUT P1, RZ, R21, 0x2, RZ, 0xc0, !PT            // P1 = j & 2 (mux level 1)
    LOP3.LUT P2, RZ, R21, 0x4, RZ, 0xc0, !PT            // P2 = j & 4 (mux level 2)
    FSEL R32, R32, R33, !P0                             // mux col (0,1) by j[0]
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR56+0x30], RZ   // free d_empty[d_slot] early!
    FSEL R34, R34, R35, !P0                             // mux col (2,3) by j[0]
    FSEL R37, R36, R37, !P0                             // mux col (4,5) by j[0]
    FSEL R39, R38, R39, !P0                             // mux col (6,7) by j[0]
    FSEL R32, R37, R32, P2                              // mux (0..3,4..7) lo by j[2]
    FSEL R35, R39, R34, P2                              // mux (0..3,4..7) hi by j[2]
    FSEL R32, R32, R35, !P1                             // R32 = diagonal d[lane, j]
    SHFL.BFLY PT, R33, R32, 0x4, 0x1f                   // bfly j xor 4
    USHF.L.U32 UR40, UR48, 0x1, URZ                     // ln_idx = 2 * local_layer
    @UP4 UIADD3 UR40, UPT, UPT, UR40, 0x1, URZ          // FC: ln_idx = 2*l + 1
    @UP5 USHF.L.U32 UR40, UR4, 0x1, URZ                 // LM: ln_idx = 2 * half_l
    FADD.FTZ R32, R32, R33                              // sum j pairs (d=4)
    SHFL.BFLY PT, R33, R32, 0x8, 0x1f                   // bfly j xor 8
    ULEA UR56, UR52, UR40, 0x8                          // ln_key = (step<<8) | ln_idx
    UISETP.NE.U32.AND UP6, UPT, UR56, UR21, !UP0        // UP6 = (!is_res && key != cache)
    FADD.FTZ R32, R32, R33                              // sum j pairs (d=8)
    SHFL.BFLY PT, R33, R32, 0x10, 0x1f                  // bfly j xor 16
    FADD.FTZ R32, R32, R33                              // R32 = full dot (lanes 0..3)
    BRA.U UP0, pp_epi_res_common                        // O/DOWN -> residual+LN epilogue
    BRA.U UP6, pp_w811_fetch_ln_st_cold                 // fetch new LN {s, neg_t}
    pp_w811_apply_ln_st:
    @P5 FMUL.FTZ R32, R32, UR22                         // y = dot * s (inv_std)
    @P5 FFMA.FTZ R32, R70, UR23, R32                    // y += c_gamma * neg_t
    @P5 FADD.FTZ R32, R32, R71                          // y += c_beta
    UISETP.EQ.U32.AND UP1, UPT, UR47, URZ, UPT          // UP1 = (kind == 0 QKV)
    BRA.U UP1, pp_epi_qkv                               // QKV epilogue
    UISETP.EQ.U32.AND UP1, UPT, UR47, 0x3, UPT          // UP1 = (kind == 3 FC)
    BRA.U UP1, pp_epi_fc                                // FC epilogue

    // -----------------------------------------------------------------------------------------------------------------
    // LM EPILOGUE (kind == 5): Per-Lane Running Argmax (0 SHFL/tile) + Final-Step logits_out Store
    // -----------------------------------------------------------------------------------------------------------------
    UIMAD UR35, UR24, 0x6230, URZ                       // side * 25,136 (Die 1 vocab off)
    IADD3 R24, R24, UR35, RZ                            // global vocab token id
    ISETP.LT.U32.AND P0, PT, R24, 0xc451, P5            // P0 = (tok < 50257 && lane < 4)
    UIADD3 UR35, UPT, UPT, UR0, -0x1, URZ               // n_steps - 1
    UISETP.EQ.U32.AND UP1, UPT, UR52, UR35, UPT         // UP1 = (step == last_step)
    BRA.U !UP1, pp_epi_lm_no_wr                         // skip logits_out on inner steps
    LDCU.64 UR36, c[0x0][0x3d8]                         // logits_out ptr
    SHF.L.U32 R26, R24, 0x2, RZ                         // tok * 4 B
    IADD3 R26, P1, PT, R26, UR36, RZ                    // logits_out dst lo
    IADD3.X R27, PT, PT, RZ, UR37, RZ, P1, !PT          // R26:27 = &logits_out[tok]
    @P0 STG.E.STRONG.GPU [R26.64], R32                  // store FP32 logit (last step)
    pp_epi_lm_no_wr:
    // 124M-E: per-lane running argmax (R64=best_val, R65=best_tok) — 0 SHFL inside LM loop!
    ISETP.LT.U32.AND P2, PT, R24, R65, P0               // tie: tok < best_tok
    FSETP.EQ.FTZ.AND P2, PT, R32, R64, P2               // && val == best_val
    FSETP.GT.FTZ.OR  P2, PT, R32, R64, P2               // || val > best_val
    @!P0 ISETP.NE.U32.AND P2, PT, RZ, RZ, PT            // mask out invalid lanes/pad tok
    FSEL R64, R32, R64, P2                              // R64 = new best_val
    SEL  R65, R24, R65, P2                              // R65 = new best_tok
    UIADD3 UR31, UPT, UPT, UR31, -0x1, URZ              // --LM tiles remaining
    UISETP.NE.U32.AND UP1, UPT, UR31, URZ, UPT          // UP1 = more LM tiles in batch
    @UP1 UIMAD UR33, UR6, 0x10, UR33                    // out_row_base += die_sms * 16
    BRA.U UP1, pp_w811_drain_tmem                       // drain next LM tile
    // Reduce 4-lane running argmax ONCE after entire LM batch!
    SHFL.BFLY PT, R34, R64, 0x2, 0x1f                   // bfly best_val xor 2
    SHFL.BFLY PT, R35, R65, 0x2, 0x1f                   // bfly best_tok xor 2
    ISETP.LT.U32.AND P2, PT, R35, R65, PT               // tie: partner_tok < best_tok
    FSETP.EQ.FTZ.AND P2, PT, R34, R64, P2               // && partner_val == best_val
    FSETP.GT.FTZ.OR  P2, PT, R34, R64, P2               // || partner_val > best_val
    FSEL R64, R34, R64, P2                              // update best_val (d=2)
    SEL  R65, R35, R65, P2                              // update best_tok (d=2)
    SHFL.BFLY PT, R34, R64, 0x1, 0x1f                   // bfly best_val xor 1
    SHFL.BFLY PT, R35, R65, 0x1, 0x1f                   // bfly best_tok xor 1
    ISETP.LT.U32.AND P2, PT, R35, R65, PT               // tie: partner_tok < best_tok
    FSETP.EQ.FTZ.AND P2, PT, R34, R64, P2               // && partner_val == best_val
    FSETP.GT.FTZ.OR  P2, PT, R34, R64, P2               // || partner_val > best_val
    FSEL R64, R34, R64, P2                              // update best_val (d=1)
    SEL  R65, R35, R65, P2                              // update best_tok (d=1)
    @P4 R2UR UR26, R64                                  // UR26 = persist best_val
    @P4 R2UR UR27, R65                                  // UR27 = persist best_tok
    BRA.U pp_tq_dequeue                                 // next TaskDesc

    pp_w811_fetch_ln_st_cold:
    UMOV UR21, UR56                                     // cache UR21 = ln_key
    UIMAD UR35, UR52, UR4, UR48                         // epoch = step*half_l + l
    ULOP3.LUT UR36, UR35, 0x1, URZ, 0xc0, !UPT          // b = epoch & 1
    USHF.L.U32 UR36, UR36, 0x1, URZ                     // ln_slot = b * 2
    @UP4 UIADD3 UR36, UPT, UPT, UR36, 0x1, URZ          // FC: ln_slot = b*2 + 1
    USHF.R.U32.HI UR37, URZ, 0x1, UR35                  // lap = epoch >> 1
    @UP5 ULOP3.LUT UR36, UR52, 0x1, URZ, 0xc0, !UPT     // LM: step & 1
    @UP5 UIADD3 UR36, UPT, UPT, UR36, 0x4, URZ          // LM: ln_slot = 4 + (step&1)
    @UP5 USHF.R.U32.HI UR37, URZ, 0x1, UR52             // LM: lap = step >> 1
    USHF.L.U32 UR37, UR37, 0x1f, URZ                    // expect_phase = lap << 31
    MOV R25, UR37                                       // R25 = ln_st phase bit
    ULEA UR36, UR36, UR16, 0x3                          // UR36 = UR16 + ln_slot*8
    pp_w811_wait_ln_st:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR36+0x138], R25 // wait ln_st_ready[slot] (+0x138)
    @!P0 BRA.U.ANY pp_w811_wait_ln_st                   // spin until W15 CTA1 publishes
    LDS.64 R34, [UR36+0x5b0]                            // load {s, neg_t} (+0x5b0)
    R2UR UR22, R34                                      // UR22 = cache s (inv_std)
    R2UR UR23, R35                                      // UR23 = cache neg_t
    BRA.U pp_w811_apply_ln_st                           // apply deferred LN

    // -----------------------------------------------------------------------------------------------------------------
    // QKV EPILOGUE (kind == 0): Pack BF16x4 + Canonicalize +0.0 -> -0.0 -> qkv_out[l] (+0x16000)
    // -----------------------------------------------------------------------------------------------------------------
    pp_epi_qkv:
    SHFL.DOWN PT, R33, R32, 0x1, 0x1f                   // gather row1 from lane 1
    F2FP.BF16.F32.PACK_AB R36, R33, R32                 // pack (row0, row1) -> BF16x2
    HSET2.BF16_V2.EQ.AND R23, R36, RZ.H0_H0, PT         // detect +0.0 sentinel BF16
    LOP3.LUT R36, R36, 0x80008000, R23, 0xf8, !PT       // map +0.0 -> -0.0 (0x8000)
    SHFL.DOWN PT, R37, R36, 0x2, 0x1f                   // gather (row2, row3) from lane 2
    UIMAD UR35, UR48, 0x1400, UR54                      // act_set + l * 0x1400
    UIADD3 UR35, UPT, UPT, UR35, 0x16000, URZ           // qkv_out[l] base (+0x16000)
    USHF.L.U32 UR36, UR33, 0x1, URZ                     // out_row_base * 2 B
    UIADD3 UR35, UPT, UPT, UR35, UR36, URZ              // qkv_out[l] + out_row_base*2
    MOV R30, UR35                                       // R30 = qkv_out dst off
    @P4 STG.E.64.STRONG.GPU [R30.U32+UR10], R36         // write 4 BF16 to qkv_out
    BRA.U pp_tq_dequeue                                 // next TaskDesc

    // -----------------------------------------------------------------------------------------------------------------
    // FC EPILOGUE (kind == 3): gelu_new (MUFU.TANH) -> Pack BF16x4 + Canon -> mlp_act[l] (+0x21000)
    // -----------------------------------------------------------------------------------------------------------------
    pp_epi_fc:
    LDCU.64 UR36, c[0x3][0x248]                         // {sqrt(2/pi), 0.044715f}
    FMUL.FTZ R34, R32, R32                              // x^2
    FMUL.FTZ R34, R34, R32                              // x^3
    FFMA.FTZ R34, R34, UR37, R32                        // x + 0.044715 * x^3
    FMUL.FTZ R34, R34, UR36                             // sqrt(2/pi) * (x + c*x^3)
    MUFU.TANH R34, R34                                  // tanh(inner)
    FADD.FTZ R34, R34, 1.0                              // 1.0 + tanh(inner)
    FMUL.FTZ R34, R34, R32                              // x * (1 + tanh)
    FMUL.FTZ R32, R34, 0.5                              // 0.5 * x * (1 + tanh) (gelu_new)
    SHFL.DOWN PT, R33, R32, 0x1, 0x1f                   // gather row1 from lane 1
    F2FP.BF16.F32.PACK_AB R36, R33, R32                 // pack (row0, row1) -> BF16x2
    HSET2.BF16_V2.EQ.AND R23, R36, RZ.H0_H0, PT         // detect +0.0 sentinel BF16
    LOP3.LUT R36, R36, 0x80008000, R23, 0xf8, !PT       // map +0.0 -> -0.0 (0x8000)
    SHFL.DOWN PT, R37, R36, 0x2, 0x1f                   // gather (row2, row3) from lane 2
    UIMAD UR35, UR48, 0x1800, UR54                      // act_set + l * 0x1800
    UIADD3 UR35, UPT, UPT, UR35, 0x21000, URZ           // mlp_act[l] base (+0x21000)
    USHF.L.U32 UR36, UR33, 0x1, URZ                     // out_row_base * 2 B
    UIADD3 UR35, UPT, UPT, UR35, UR36, URZ              // mlp_act[l] + out_row_base*2
    MOV R28, UR35                                       // R28 = mlp_act dst off
    @P4 STG.E.64.STRONG.GPU [R28.U32+UR10], R36         // write 4 BF16 to mlp_act
    BRA.U pp_tq_dequeue                                 // next TaskDesc

    // -----------------------------------------------------------------------------------------------------------------
    // O / DOWN EPILOGUE (kind == 2,4): Residual + Bias + Inline LN + 2-Die PP Handoff (NO AllReduce!)
    // -----------------------------------------------------------------------------------------------------------------
    pp_epi_res_common:
    // Gather F32x4 into R32..R35 (lane 0)
    SHFL.DOWN PT, R33, R32, 0x1, 0x1f                   // gather row1 -> R33 (lane 0)
    SHFL.DOWN PT, R34, R32, 0x2, 0x1f                   // gather row2 -> R34 (lane 0)
    SHFL.DOWN PT, R35, R32, 0x3, 0x1f                   // gather row3 -> R35 (lane 0)
    BRA.U !UP1, pp_epi_hprev_ready                      // internal h_local ready in R40..43
    BRA.U pp_epi_chk_hprev                              // check prefetched ext h_prev[0]
    pp_epi_poll_hprev:
    @P4 LDG.E.128.STRONG.GPU R40, [R27.U32+UR10]        // retry h_prev[0] global poll
    pp_epi_chk_hprev:
    VIMNMX3.U32 R25, R40, R41, R42, PT                  // min3(h_prev[0..2]) sentinel
    VIMNMX3.U32 R25, R25, R43, R25, PT                  // include h_prev[3] in min3
    ISETP.EQ.U32.AND P0, PT, R25, RZ, P4                // P0 = any +0.0f word (lane 0)
    @P0 BRA.U.ANY pp_epi_poll_hprev                     // spin until Die 0 writes h_buf
    pp_epi_hprev_ready:
    @P4 FADD.FTZ R32, R32, R40                          // h[0] = out[0] + h_prev[0]
    @P4 FADD.FTZ R33, R33, R41                          // h[1] = out[1] + h_prev[1]
    @P4 FADD.FTZ R34, R34, R42                          // h[2] = out[2] + h_prev[2]
    @P4 FADD.FTZ R35, R35, R43                          // h[3] = out[3] + h_prev[3]
    SHF.L.U32 R50, R44, 0x10, RZ                        // unpack bias[0] BF16 -> FP32
    LOP3.LUT  R51, R44, 0xffff0000, RZ, 0xc0, !PT       // unpack bias[1] BF16 -> FP32
    SHF.L.U32 R52, R45, 0x10, RZ                        // unpack bias[2] BF16 -> FP32
    LOP3.LUT  R53, R45, 0xffff0000, RZ, 0xc0, !PT       // unpack bias[3] BF16 -> FP32
    @P4 FADD.FTZ R32, R32, R50                          // h_new[0] += bias[0]
    @P4 FADD.FTZ R33, R33, R51                          // h_new[1] += bias[1]
    @P4 FADD.FTZ R34, R34, R52                          // h_new[2] += bias[2]
    @P4 FADD.FTZ R35, R35, R53                          // h_new[3] += bias[3]
    // {s1=R36, s2=R37} for these 4 elems + BF16 h_scaled = bf16(h_new * gamma) -> R48:49
    @P4 FADD.FTZ R36, R32, R33                          // s1_lo = h[0] + h[1]
    @P4 FADD.FTZ R38, R34, R35                          // s1_hi = h[2] + h[3]
    @P4 FADD.FTZ R36, R36, R38                          // R36 = s1 = sum(h[0..3])
    @P4 FMUL.FTZ R37, R32, R32                          // s2 = h[0]^2
    @P4 FFMA.FTZ R37, R33, R33, R37                     // s2 += h[1]^2
    @P4 FFMA.FTZ R37, R34, R34, R37                     // s2 += h[2]^2
    @P4 FFMA.FTZ R37, R35, R35, R37                     // R37 = s2 = sum(h[0..3]^2)
    SHF.L.U32 R54, R46, 0x10, RZ                        // unpack gamma[0] BF16 -> FP32
    LOP3.LUT  R55, R46, 0xffff0000, RZ, 0xc0, !PT       // unpack gamma[1] BF16 -> FP32
    SHF.L.U32 R56, R47, 0x10, RZ                        // unpack gamma[2] BF16 -> FP32
    LOP3.LUT  R57, R47, 0xffff0000, RZ, 0xc0, !PT       // unpack gamma[3] BF16 -> FP32
    FMUL.FTZ R54, R32, R54                              // hs[0] = h_new[0] * gamma[0]
    FMUL.FTZ R55, R33, R55                              // hs[1] = h_new[1] * gamma[1]
    FMUL.FTZ R56, R34, R56                              // hs[2] = h_new[2] * gamma[2]
    FMUL.FTZ R57, R35, R57                              // hs[3] = h_new[3] * gamma[3]
    F2FP.BF16.F32.PACK_AB R48, R55, R54                 // pack (hs[0], hs[1]) -> BF16x2
    F2FP.BF16.F32.PACK_AB R49, R57, R56                 // pack (hs[2], hs[3]) -> BF16x2
    // 124M-G: Canonicalize & write h_scaled + ln_part FIRST; defer h_buf (skip canon on internal SMEM)!
    HSET2.BF16_V2.EQ.AND R24, R48, RZ.H0_H0, PT         // detect +0.0 BF16 in R48
    HSET2.BF16_V2.EQ.AND R25, R49, RZ.H0_H0, PT         // detect +0.0 BF16 in R49
    LOP3.LUT R48, R48, 0x80008000, R24, 0xf8, !PT       // map +0.0 -> -0.0 in R48
    LOP3.LUT R49, R49, 0x80008000, R25, 0xf8, !PT       // map +0.0 -> -0.0 in R49
    // Determine destination die & h_dst_idx:
    //   - L(half_l-1) DOWN on Die 0 -> Die 1 h_dst=0 (peer only!)
    //   - L(half_l-1) DOWN on Die 1 -> BOTH dies h_dst=2*half_l (h_scaled + ln_part only!)
    //   - all others                -> own die h_dst_idx
    UIADD3 UR40, UPT, UPT, UR4, -0x1, URZ               // half_l - 1
    UISETP.EQ.U32.AND UP1, UPT, UR48, UR40, UP3         // UP1 = last local layer DOWN
    UISETP.EQ.U32.AND UP6, UPT, UR24, URZ, UP1          // UP6 = Die 0 L5 DOWN (-> Die 1)
    UISETP.NE.U32.AND UP1, UPT, UR24, URZ, UP1          // UP1 = Die 1 L11 DOWN (-> both)
    @UP6 UMOV UR35, URZ                                 // Die 0 L5: peer h_dst = 0
    USEL UR56, UR8, UR10, UP6                           // dst base lo: peer if UP6 else own
    USEL UR57, UR9, UR11, UP6                           // dst base hi: peer if UP6 else own
    // Write h_scaled (+ peer Die 0 on Die 1 L11 DOWN) immediately!
    UIMAD UR40, UR35, 0x800, UR54                       // act_set + h_dst*0x800
    UIADD3 UR40, UPT, UPT, UR40, 0x0f000, URZ           // h_scaled[h_dst] (+0x0f000)
    UIADD3 UR40, UPT, UPT, UR40, UR36, URZ              // + out_row_base * 2 B
    MOV R26, UR40                                       // R26 = h_scaled dst off
    @P4 STG.E.64.STRONG.GPU [R26.U32+UR56], R48         // write 4 BF16 h_scaled
    BRA.U !UP1, pp_epi_res_skip_peer_hs                 // skip peer write unless L11 DOWN
    @P4 STG.E.64.STRONG.GPU [R26.U32+UR8],  R48         // L11 DOWN: mirror h_scaled -> Die 0
    pp_epi_res_skip_peer_hs:
    // Reduce 4 warps' {s1, s2} via w811_bar (smem +0x5e0..+0x5ff) -> write 1 u64 ln_part[h_dst][tile].
    ULEA UR36, UR18, UR16, 0x3                          // UR36 = UR16 + q*8
    @P4 STS.64 [UR36+0x5e0], R36                        // save {s1, s2} (+0x5e0)
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x080], RZ  // arrive w811_bar (mbar 16)
    MOV R25, UR30                                       // R25 = w811_bar phase bit
    pp_epi_res_bar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x080], R25 // wait all 4 warps {s1, s2}
    @!P0 BRA.U.ANY pp_epi_res_bar                       // spin until W8..11 arrive
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT   // flip w811_bar_phase
    UISETP.EQ.U32.AND UP2, UPT, UR18, URZ, UPT          // UP2 = (q == 0) (W8 reduces)
    BRA.U !UP2, pp_epi_res_wr_hbuf                      // W9..11 write h_buf now
    @P5 SHF.L.U32 R24, R17, 0x3, RZ                     // lane * 8 B (lanes 0..3)
    @P5 LDS.64 R36, [R24+UR16+0x5e0]                    // load ln_red_smem[lane] (+0x5e0)
    SHFL.BFLY PT, R38, R36, 0x2, 0x1f                   // s1 bfly xor 2
    SHFL.BFLY PT, R39, R37, 0x2, 0x1f                   // s2 bfly xor 2
    FADD.FTZ R36, R36, R38                              // s1 += partner (d=2)
    FADD.FTZ R37, R37, R39                              // s2 += partner (d=2)
    SHFL.BFLY PT, R38, R36, 0x1, 0x1f                   // s1 bfly xor 1
    SHFL.BFLY PT, R39, R37, 0x1, 0x1f                   // s2 bfly xor 1
    FADD.FTZ R36, R36, R38                              // s1 += partner (d=1)
    FADD.FTZ R37, R37, R39                              // s2 += partner (d=1)
    @P4 FADD2.FTZ.RM R36, R36.F32x2.HI_LO, -0.0         // canon +0.0f -> -0.0f ({s1,s2})
    UIMAD UR36, UR35, 0x200, UR54                       // act_set + h_dst*0x200
    UIADD3 UR36, UPT, UPT, UR36, 0x100, URZ             // ln_part[h_dst] (+0x0100)
    ULEA UR36, UR49, UR36, 0x3                          // + tile * 8 B
    MOV R24, UR36                                       // R24 = ln_part dst off
    @P4 STG.E.64.STRONG.GPU [R24.U32+UR56], R36         // write u64 ln_part[h_dst][tile]
    BRA.U !UP1, pp_epi_res_wr_hbuf                      // skip peer unless L11 DOWN
    @P4 STG.E.64.STRONG.GPU [R24.U32+UR8],  R36         // L11 DOWN: mirror ln_part -> Die 0
    BRA.U pp_tq_dequeue                                 // L11 DOWN skips h_buf
    pp_epi_res_wr_hbuf:
    BRA.U UP1, pp_tq_dequeue                            // Die 1 L11 DOWN skips h_buf
    BRA.U UP6, pp_epi_res_wr_peer_hbuf                  // Die 0 L5 DOWN -> global peer
    ULEA UR40, UR18, UR16, 0x4                          // UR40 = UR16 + q*16
    @P4 STS.128 [UR40+0x510], R32                       // store h_local[q] (+0x510, no canon)
    BRA.U pp_tq_dequeue                                 // next TaskDesc
    pp_epi_res_wr_peer_hbuf:
    @P4 FADD2.FTZ.RM R32, R32.F32x2.HI_LO, -0.0         // canon +0.0f -> -0.0f (h[0..1])
    @P4 FADD2.FTZ.RM R34, R34.F32x2.HI_LO, -0.0         // canon +0.0f -> -0.0f (h[2..3])
    UIMAD UR40, UR35, 0x1000, UR54                      // act_set + h_dst*0x1000
    UIADD3 UR40, UPT, UPT, UR40, 0x02000, URZ           // h_buf[h_dst] (+0x02000)
    UIADD3 UR40, UPT, UPT, UR40, UR37, URZ              // + out_row_base * 4 B
    MOV R26, UR40                                       // R26 = peer h_buf dst off
    @P4 STG.E.128.STRONG.GPU [R26.U32+UR56], R32        // write FP32x4 -> Die 1 h_buf[0]
    BRA.U pp_tq_dequeue                                 // next TaskDesc

    // -----------------------------------------------------------------------------------------------------------------
    // O / DOWN PREFETCH: Bias/Gamma LDG.E.64 + Internal SMEM h_local or External h_prev[0] Behind UTCHMMA
    // -----------------------------------------------------------------------------------------------------------------
    pp_w811_res_prefetch:
    UIMAD UR31, UR24, UR4, UR48                         // gl = side*half_l + local_layer
    UMOV UR36, 0x4e4                                    // aux_offs[9] = down_b
    @UP2 UMOV UR36, 0x4dc                               // O: aux_offs[7] = o_b
    UIADD3 UR36, UPT, UPT, UR16, UR36, URZ              // SMEM addr of bias offset
    LDS R28, [UR36]                                     // R28 = bias base offset
    LDS R29, [UR16+0x4f0]                               // R29 = ln_w_all offset (+0x4f0)
    USHF.L.U32 UR34, UR48, 0x1, URZ                     // h_prev_idx = 2*l (O)
    @UP3 UIADD3 UR34, UPT, UPT, UR34, 0x1, URZ          // DOWN: h_prev_idx = 2*l + 1
    UIADD3 UR35, UPT, UPT, UR34, 0x1, URZ               // h_dst_idx = h_prev_idx + 1
    USHF.L.U32 UR36, UR33, 0x1, URZ                     // out_row_base * 2 B (BF16)
    USHF.L.U32 UR37, UR33, 0x2, URZ                     // out_row_base * 4 B (FP32)
    UIMAD UR40, UR31, 0x600, UR36                       // gl*0x600 + row*2
    IADD3 R28, R28, UR40, RZ                            // bias_off = base + gl*0x600 + row*2
    USHF.L.U32 UR40, UR31, 0x1, URZ                     // 2 * gl
    @UP2 UIADD3 UR40, UPT, UPT, UR40, 0x1, URZ          // O: 2*gl + 1 (ln_2_w)
    @UP3 UIADD3 UR40, UPT, UPT, UR40, 0x2, URZ          // DOWN: 2*gl + 2 (next ln_1_w)
    UIMAD UR40, UR40, 0x600, UR36                       // gamma_idx*0x600 + row*2
    IADD3 R29, R29, UR40, RZ                            // gamma_off = ln_w + off
    @P4 LDG.E.64 R44, [R28.U32+UR38]                    // prefetch bias BF16x4
    @P4 LDG.E.64 R46, [R29.U32+UR38]                    // prefetch gamma BF16x4
    UISETP.EQ.U32.AND UP1, UPT, UR48, URZ, UP2          // UP1 = (local_layer==0 && O)
    BRA.U UP1, pp_w811_pref_ext_hprev                   // layer 0 O reads global h_prev[0]
    ULEA UR40, UR18, UR16, 0x4                          // UR40 = UR16 + q*16
    @P4 LDS.128 R40, [UR40+0x510]                       // load internal h_local[q] (+0x510)
    BRA.U pp_w811_drain_tmem                            // drain TMEM accumulator
    pp_w811_pref_ext_hprev:
    UIMAD UR40, UR34, 0x1000, UR54                      // act_set + h_prev_idx*0x1000
    UIADD3 UR40, UPT, UPT, UR40, 0x02000, URZ           // h_buf[0] (+0x02000)
    UIADD3 UR40, UPT, UPT, UR40, UR37, URZ              // + out_row_base * 4 B
    MOV R27, UR40                                       // R27 = h_prev[0] global off
    @P4 LDG.E.128.STRONG.GPU R40, [R27.U32+UR10]        // speculative h_prev[0] prefetch
    BRA.U pp_w811_drain_tmem                            // drain TMEM accumulator

    // -----------------------------------------------------------------------------------------------------------------
    // UNIFIED 4-WARP / 12-WARP SPLIT-K MHA (kind == 1, 12 Heads, [3,12,64] qkv_out, Online Softmax)
    //   Phase A: W8 polls Q[hd] -> q_smem (+0x300). 4w (<128 tok) vs 12w (>=128 tok) barrier sync.
    //   Phase B: 8 lanes/tok, 16-strided 64 tok/iter loop (t2/t3 skipped at c32). Phase B2: W11 K_cur/V_cur.
    //   Phase C: Intra-warp merge -> mha_merge (+0x600) -> W8 4w/12w merge -> split-K attn_part -> attn_out.
    // -----------------------------------------------------------------------------------------------------------------
    pp_mha_4w:
    UMOV UR58, UR50                                     // UR58 = sp (0..n_splits-1)
    UMOV UR59, UR51                                     // UR59 = n_splits (1..5)
    LDCU UR35, c[0x0][0x3f4]                            // base pos
    UIADD3 UR35, UPT, UPT, UR35, UR52, URZ              // cur_pos = pos + step
    UISETP.GE.U32.AND UP5, UPT, UR35, 0x80, UPT         // UP5 = 12w mode (cur_pos >= 128)
    UISETP.LT.U32.AND UP6, UPT, UR17, 0x8, UPT          // UP6 = W0..7 helper warp
    BRA.U UP6, pp_mha_pa_bar                            // W0..7 wait at Phase-A barrier
    UISETP.EQ.U32.AND UP0, UPT, UR18, URZ, UPT          // UP0 = (q == 0) (W8 polls Q)
    BRA.U !UP0, pp_mha_pa_bar                           // W9..11 wait at Phase-A barrier
    UIMAD UR37, UR48, 0x1400, UR54                      // act_set + l * 0x1400
    UIADD3 UR37, UPT, UPT, UR37, 0x16000, URZ           // qkv_out[l] base (+0x16000)
    ULEA UR37, UR49, UR37, 0x7                          // + hd * 128 B (Q[hd])
    SHF.L.U32 R24, R17, 0x2, RZ                         // lane * 4 B (BF16x2)
    IADD3 R25, R24, UR37, RZ                            // R25 = Q[hd] + lane*4
    pp_mha_poll_q:
    LDG.E.STRONG.GPU R44, [R25.U32+UR10]                // poll Q[hd][lane] (32b)
    VIMNMX.U16x2 R23, PT, PT, R44, 0x10001, PT          // min(lo, hi, 0x10001) sentinel
    ISETP.NE.U32.AND P0, PT, R23, 0x10001, PT           // P0 = any +0.0 sentinel
    @P0 BRA.U.ANY pp_mha_poll_q                         // spin until QKV writes Q[hd]
    STS [R24+UR16+0x300], R44                           // store Q[hd] -> q_smem (+0x300)
    pp_mha_pa_bar:
    UIADD3 UR50, UPT, UPT, UR16, 0x080, URZ             // 4w barrier = w811_bar (+0x080)
    @UP5 UIADD3 UR50, UPT, UPT, UR16, 0x088, URZ        // 12w barrier = w011_bar (+0x088)
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR50], RZ        // arrive Phase-A barrier
    USEL UR37, UR28, UR30, UP5                          // select w011/w811 phase
    MOV R25, UR37                                       // R25 = Phase-A phase bit
    pp_mha_wait_pa:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR50], R25      // wait Q[hd] visible in q_smem
    @!P0 BRA.U.ANY pp_mha_wait_pa                       // spin until Phase-A completes
    @UP5 ULOP3.LUT UR28, UR28, 0x80000000, URZ, 0x3c, !UPT // 12w: flip w011_bar_phase
    @!UP5 ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT // 4w: flip w811_bar_phase
    // Phase B: 8 lanes/token LDG.E.128 online softmax (reuse proven GPT-2 XL math!)
    SHF.R.U32.HI R22, RZ, 0x3, R17                      // R22 = sub = lane >> 3 (0..3)
    LOP3.LUT R23, R17, 0x7, RZ, 0xc0, !PT               // R23 = col = lane & 7 (0..7)
    SHF.L.U32 R24, R23, 0x4, RZ                         // R24 = col_byte = col * 16 B
    LDS.128 R56, [R24+UR16+0x300]                       // load Q[col*8..col*8+7] BF16
    LOP3.LUT R33, R56, 0xffff0000, RZ, 0xc0, !PT        // q[1] BF16 -> FP32
    SHF.L.U32 R32, R56, 0x10, RZ                        // q[0] BF16 -> FP32
    LOP3.LUT R35, R57, 0xffff0000, RZ, 0xc0, !PT        // q[3] BF16 -> FP32
    SHF.L.U32 R34, R57, 0x10, RZ                        // q[2] BF16 -> FP32
    LOP3.LUT R37, R58, 0xffff0000, RZ, 0xc0, !PT        // q[5] BF16 -> FP32
    SHF.L.U32 R36, R58, 0x10, RZ                        // q[4] BF16 -> FP32
    LOP3.LUT R39, R59, 0xffff0000, RZ, 0xc0, !PT        // q[7] BF16 -> FP32
    SHF.L.U32 R38, R59, 0x10, RZ                        // q[6] BF16 -> FP32
    LDCU.64 UR40, c[0x3][0x258]                         // {log2(e)/sqrt(64), -1e30f}
    FMUL2.FTZ R32, R32.F32x2.HI_LO, 0.180336877703666687 // pre-scale q[0..1] * log2(e)/8
    FMUL2.FTZ R34, R34.F32x2.HI_LO, 0.180336877703666687 // pre-scale q[2..3] * log2(e)/8
    FMUL2.FTZ R36, R36.F32x2.HI_LO, 0.180336877703666687 // pre-scale q[4..5] * log2(e)/8
    FMUL2.FTZ R38, R38.F32x2.HI_LO, 0.180336877703666687 // pre-scale q[6..7] * log2(e)/8
    MOV R40, RZ                                         // O_acc[0] = 0
    MOV R41, RZ                                         // O_acc[1] = 0
    MOV R42, RZ                                         // O_acc[2] = 0
    MOV R43, RZ                                         // O_acc[3] = 0
    MOV R44, RZ                                         // O_acc[4] = 0
    MOV R45, RZ                                         // O_acc[5] = 0
    MOV R46, RZ                                         // O_acc[6] = 0
    MOV R47, RZ                                         // O_acc[7] = 0
    MOV R48, UR41                                       // R48 = m = -1e30f
    MOV R49, RZ                                         // R49 = l = 0.0f
    UMOV UR33, URZ                                      // UR33 = team = 0 (W8..11)
    UMOV UR39, UR18                                     // UR39 = w_idx = q (0..3)
    @UP6 USHF.R.U32.HI UR33, URZ, 0x2, UR17             // W0..7: warp >> 2
    @UP6 UIADD3 UR33, UPT, UPT, UR33, 0x1, URZ          // W0..7: team = 1 (W0..3), 2 (W4..7)
    @UP6 UIADD3 UR39, UPT, UPT, UR17, 0x4, URZ          // W0..7: w_idx = warp + 4 (4..11)
    UMOV UR34, 0x40                                     // 4w tok stride = 64
    UMOV UR36, 0x2000                                   // 4w byte stride = 0x2000
    @UP5 UIMAD UR34, UR59, 0xc0, URZ                    // 12w tok stride = n_splits * 192
    @UP5 UIMAD UR36, UR59, 0x6000, URZ                  // 12w byte stride = ns * 0x6000
    // t0 = sp*192 + team*64 + q*4 + sub (16-strided: {t0, t0+16, t0+32, t0+48})
    UIMAD UR37, UR58, 0xc0, URZ                         // sp * 192
    ULEA UR37, UR33, UR37, 0x6                          // + team * 64
    ULEA UR37, UR18, UR37, 0x2                          // + q * 4
    IADD3 R26, R22, UR37, RZ                            // R26 = t0 = base + sub
    UIMAD UR37, UR48, 0xc, UR49                         // head_idx = l * 12 + hd
    USHF.L.U32 UR37, UR37, 0x1, URZ                     // head_idx * 2 (K & V planes)
    UIMAD UR37, UR37, UR3, URZ                          // * max_ctx
    USHF.L.U32 UR37, UR37, 0x7, URZ                     // UR37 = head K base (*128 B)
    UIADD3.64 UR56, UPT, UPT, UR10, 0x61000, URZ        // UR56:57 = act_own + KV (0x61000)
    UISETP.LT.U32.AND UP0, UPT, UR35, 0x80, UPT         // UP0 = (cur_pos < 128)
    USEL UR46, UR42, UR44, UP0                          // L2 policy lo (ELL2<128 else EFL2)
    USEL UR47, UR43, UR45, UP0                          // L2 policy hi
    USHF.L.U32 UR38, UR3, 0x7, URZ                      // UR38 = V plane off = max_ctx*128
    SHF.L.U32 R25, R26, 0x7, RZ                         // t0 * 128 B
    IADD3 R25, R25, R24, RZ                             // + col * 16 B
    IADD3 R25, R25, UR37, RZ                            // + head K base
    IADD3 R50, P0, PT, R25, UR56, RZ                    // K_ptr lo
    IADD3.X R51, PT, PT, RZ, UR57, RZ, P0, !PT          // R50:51 = K[t0] ptr
    IADD3 R52, P0, PT, R50, UR38, RZ                    // V_ptr lo = K_ptr + max_ctx*128
    IADD3.X R53, PT, PT, R51, RZ, RZ, P0, !PT           // R52:53 = V[t0] ptr
    // Clean 64-tok/iter MHA loop with 16-strided striping & fast skip of inactive t2/t3!
    ISETP.LT.U32.AND P0, PT, R26, UR35, PT              // P0 = (t0 < cur_pos)
    IADD3 R25, R26, 0x10, RZ                            // t1 = t0 + 16
    ISETP.LT.U32.AND P1, PT, R25, UR35, PT              // P1 = (t1 < cur_pos)
    IADD3 R25, R26, 0x20, RZ                            // t2 = t0 + 32
    ISETP.LT.U32.AND P2, PT, R25, UR35, PT              // P2 = (t2 < cur_pos)
    IADD3 R25, R26, 0x30, RZ                            // t3 = t0 + 48
    ISETP.LT.U32.AND P6, PT, R25, UR35, PT              // P6 = (t3 < cur_pos)
    // UP4 = !UP6 && (q == 3) (W11 overlaps cur_pos inside iter 0 LDG.E.128 RTT!)
    UISETP.EQ.U32.AND UP4, UPT, UR18, 0x3, !UP6         // UP4 = W11 (q == 3, !W0..7)
    UISETP.EQ.U32.AND UP4, UPT, UR58, URZ, UP4          // UP4 &= (sp == 0) (merge cur KV)
    VOTEU.ANY UP0, P0                                   // UP0 = any lane has t0 < cur_pos
    BRA.U !UP0, pp_mha_after_prefix                     // skip prefix loop if empty
    pp_mha_loop64:
    @P0 LDG.E.128 R56, desc[UR46][R50.64] {S4 W0 R- B0,1,2,3,4,5} // load K[t0] BF16x8 (W0)
    @P1 LDG.E.128 R60, desc[UR46][R50.64+0x800] {S4 W1 R- B-} // load K[t1] BF16x8 (W1)
    @P2 LDG.E.128 R64, desc[UR46][R50.64+0x1000] {S4 W2 R- B-} // load K[t2] BF16x8 (W2)
    @P6 LDG.E.128 R68, desc[UR46][R50.64+0x1800] {S4 W3 R- B-} // load K[t3] BF16x8 (W3)
    @P0 LDG.E.128 R80, desc[UR46][R52.64] {S4 W4 R- B-} // load V[t0] BF16x8 (W4)
    @P1 LDG.E.128 R84, desc[UR46][R52.64+0x800] {S4 W4 R- B-} // load V[t1] BF16x8 (W4)
    @P2 LDG.E.128 R88, desc[UR46][R52.64+0x1000] {S4 W5 R- B-} // load V[t2] BF16x8 (W5)
    @P6 LDG.E.128 R92, desc[UR46][R52.64+0x1800] {S1 W5 R- B-} // load V[t3] BF16x8 (W5)
    VOTEU.ANY UP1, P2                                   // UP1 = any lane has t2
    VOTEU.ANY UP2, P6                                   // UP2 = any lane has t3
    // Partial dot0 = sum(q[0..7] * K[t0][0..7]) -> R74
    LOP3.LUT R73, R56, 0xffff0000, RZ, 0xc0, !PT        // K[t0][1] BF16 -> FP32
    SHF.L.U32 R72, R56, 0x10, RZ                        // K[t0][0] BF16 -> FP32
    LOP3.LUT R29, R57, 0xffff0000, RZ, 0xc0, !PT        // K[t0][3] BF16 -> FP32
    SHF.L.U32 R28, R57, 0x10, RZ                        // K[t0][2] BF16 -> FP32
    LOP3.LUT R31, R58, 0xffff0000, RZ, 0xc0, !PT        // K[t0][5] BF16 -> FP32
    SHF.L.U32 R30, R58, 0x10, RZ                        // K[t0][4] BF16 -> FP32
    FMUL2.FTZ R74, R32.F32x2.HI_LO, R72.F32x2.HI_LO     // dot0 = q[0:1] * K[0:1]
    LOP3.LUT R73, R59, 0xffff0000, RZ, 0xc0, !PT        // K[t0][7] BF16 -> FP32
    SHF.L.U32 R72, R59, 0x10, RZ                        // K[t0][6] BF16 -> FP32
    FFMA2.FTZ R74, R34.F32x2.HI_LO, R28.F32x2.HI_LO, R74.F32x2.HI_LO // dot0 += q[2:3] * K[2:3]
    FFMA2.FTZ R74, R36.F32x2.HI_LO, R30.F32x2.HI_LO, R74.F32x2.HI_LO // dot0 += q[4:5] * K[4:5]
    FFMA2.FTZ R74, R38.F32x2.HI_LO, R72.F32x2.HI_LO, R74.F32x2.HI_LO // dot0 += q[6:7] * K[6:7]
    FADD.FTZ R74, R74, R75                              // R74 = partial dot0
    // Partial dot1 = sum(q[0..7] * K[t1][0..7]) -> R75
    LOP3.LUT R73, R60, 0xffff0000, RZ, 0xc0, !PT        // K[t1][1] BF16 -> FP32
    SHF.L.U32 R72, R60, 0x10, RZ                        // K[t1][0] BF16 -> FP32
    LOP3.LUT R29, R61, 0xffff0000, RZ, 0xc0, !PT        // K[t1][3] BF16 -> FP32
    SHF.L.U32 R28, R61, 0x10, RZ                        // K[t1][2] BF16 -> FP32
    LOP3.LUT R31, R62, 0xffff0000, RZ, 0xc0, !PT        // K[t1][5] BF16 -> FP32
    SHF.L.U32 R30, R62, 0x10, RZ                        // K[t1][4] BF16 -> FP32
    FMUL2.FTZ R76, R32.F32x2.HI_LO, R72.F32x2.HI_LO     // dot1 = q[0:1] * K[0:1]
    LOP3.LUT R73, R63, 0xffff0000, RZ, 0xc0, !PT        // K[t1][7] BF16 -> FP32
    SHF.L.U32 R72, R63, 0x10, RZ                        // K[t1][6] BF16 -> FP32
    FFMA2.FTZ R76, R34.F32x2.HI_LO, R28.F32x2.HI_LO, R76.F32x2.HI_LO // dot1 += q[2:3] * K[2:3]
    FFMA2.FTZ R76, R36.F32x2.HI_LO, R30.F32x2.HI_LO, R76.F32x2.HI_LO // dot1 += q[4:5] * K[4:5]
    FFMA2.FTZ R76, R38.F32x2.HI_LO, R72.F32x2.HI_LO, R76.F32x2.HI_LO // dot1 += q[6:7] * K[6:7]
    FADD.FTZ R75, R76, R77                              // R75 = partial dot1
    // Fast skip dot2/dot3 & V[t2]/V[t3] if all lanes have t2 >= cur_pos
    BRA.U UP1, pp_mha_do_dot2                           // compute dot2 if t2 active
    MOV R76, UR41                                       // dot2 = -1e30f (inactive)
    MOV R77, UR41                                       // dot3 = -1e30f (inactive)
    BRA.U pp_mha_after_dots                             // skip dot2/dot3
    pp_mha_do_dot2:
    // Partial dot2 = sum(q[0..7] * K[t2][0..7]) -> R76
    LOP3.LUT R73, R64, 0xffff0000, RZ, 0xc0, !PT        // K[t2][1] BF16 -> FP32
    SHF.L.U32 R72, R64, 0x10, RZ                        // K[t2][0] BF16 -> FP32
    LOP3.LUT R29, R65, 0xffff0000, RZ, 0xc0, !PT        // K[t2][3] BF16 -> FP32
    SHF.L.U32 R28, R65, 0x10, RZ                        // K[t2][2] BF16 -> FP32
    LOP3.LUT R31, R66, 0xffff0000, RZ, 0xc0, !PT        // K[t2][5] BF16 -> FP32
    SHF.L.U32 R30, R66, 0x10, RZ                        // K[t2][4] BF16 -> FP32
    FMUL2.FTZ R76, R32.F32x2.HI_LO, R72.F32x2.HI_LO     // dot2 = q[0:1] * K[0:1]
    LOP3.LUT R73, R67, 0xffff0000, RZ, 0xc0, !PT        // K[t2][7] BF16 -> FP32
    SHF.L.U32 R72, R67, 0x10, RZ                        // K[t2][6] BF16 -> FP32
    FFMA2.FTZ R76, R34.F32x2.HI_LO, R28.F32x2.HI_LO, R76.F32x2.HI_LO // dot2 += q[2:3] * K[2:3]
    FFMA2.FTZ R76, R36.F32x2.HI_LO, R30.F32x2.HI_LO, R76.F32x2.HI_LO // dot2 += q[4:5] * K[4:5]
    FFMA2.FTZ R76, R38.F32x2.HI_LO, R72.F32x2.HI_LO, R76.F32x2.HI_LO // dot2 += q[6:7] * K[6:7]
    FADD.FTZ R76, R76, R77                              // R76 = partial dot2
    BRA.U UP2, pp_mha_do_dot3                           // compute dot3 if t3 active
    MOV R77, UR41                                       // dot3 = -1e30f (inactive)
    BRA.U pp_mha_after_dots                             // skip dot3
    pp_mha_do_dot3:
    // Partial dot3 = sum(q[0..7] * K[t3][0..7]) -> R77
    LOP3.LUT R73, R68, 0xffff0000, RZ, 0xc0, !PT        // K[t3][1] BF16 -> FP32
    SHF.L.U32 R72, R68, 0x10, RZ                        // K[t3][0] BF16 -> FP32
    LOP3.LUT R29, R69, 0xffff0000, RZ, 0xc0, !PT        // K[t3][3] BF16 -> FP32
    SHF.L.U32 R28, R69, 0x10, RZ                        // K[t3][2] BF16 -> FP32
    LOP3.LUT R31, R70, 0xffff0000, RZ, 0xc0, !PT        // K[t3][5] BF16 -> FP32
    SHF.L.U32 R30, R70, 0x10, RZ                        // K[t3][4] BF16 -> FP32
    FMUL2.FTZ R78, R32.F32x2.HI_LO, R72.F32x2.HI_LO     // dot3 = q[0:1] * K[0:1]
    LOP3.LUT R73, R71, 0xffff0000, RZ, 0xc0, !PT        // K[t3][7] BF16 -> FP32
    SHF.L.U32 R72, R71, 0x10, RZ                        // K[t3][6] BF16 -> FP32
    FFMA2.FTZ R78, R34.F32x2.HI_LO, R28.F32x2.HI_LO, R78.F32x2.HI_LO // dot3 += q[2:3] * K[2:3]
    FFMA2.FTZ R78, R36.F32x2.HI_LO, R30.F32x2.HI_LO, R78.F32x2.HI_LO // dot3 += q[4:5] * K[4:5]
    FFMA2.FTZ R78, R38.F32x2.HI_LO, R72.F32x2.HI_LO, R78.F32x2.HI_LO // dot3 += q[6:7] * K[6:7]
    FADD.FTZ R77, R78, R79                              // R77 = partial dot3
    pp_mha_after_dots:
    SHFL.BFLY PT, R56, R74, 0x4, 0x1f                   // dot0 bfly xor 4
    SHFL.BFLY PT, R57, R75, 0x4, 0x1f                   // dot1 bfly xor 4
    FADD2.FTZ R74, R74.F32x2.HI_LO, R56.F32x2.HI_LO     // dot0:1 += partner (d=4)
    SHFL.BFLY PT, R56, R74, 0x2, 0x1f                   // dot0 bfly xor 2
    SHFL.BFLY PT, R57, R75, 0x2, 0x1f                   // dot1 bfly xor 2
    FADD2.FTZ R74, R74.F32x2.HI_LO, R56.F32x2.HI_LO     // dot0:1 += partner (d=2)
    SHFL.BFLY PT, R56, R74, 0x1, 0x1f                   // dot0 bfly xor 1
    SHFL.BFLY PT, R57, R75, 0x1, 0x1f                   // dot1 bfly xor 1
    FADD2.FTZ R74, R74.F32x2.HI_LO, R56.F32x2.HI_LO     // dot0:1 += partner (d=1)
    // Fast 2-token softmax skip when t2,t3 inactive (100% of c32!)
    BRA.U !UP1, pp_mha_sm2                              // 2-tok softmax fast path (c32)
    SHFL.BFLY PT, R58, R76, 0x4, 0x1f                   // dot2 bfly xor 4
    SHFL.BFLY PT, R59, R77, 0x4, 0x1f                   // dot3 bfly xor 4
    FADD2.FTZ R76, R76.F32x2.HI_LO, R58.F32x2.HI_LO     // dot2:3 += partner (d=4)
    SHFL.BFLY PT, R58, R76, 0x2, 0x1f                   // dot2 bfly xor 2
    SHFL.BFLY PT, R59, R77, 0x2, 0x1f                   // dot3 bfly xor 2
    FADD2.FTZ R76, R76.F32x2.HI_LO, R58.F32x2.HI_LO     // dot2:3 += partner (d=2)
    SHFL.BFLY PT, R58, R76, 0x1, 0x1f                   // dot2 bfly xor 1
    SHFL.BFLY PT, R59, R77, 0x1, 0x1f                   // dot3 bfly xor 1
    FADD2.FTZ R76, R76.F32x2.HI_LO, R58.F32x2.HI_LO     // dot2:3 += partner (d=1)
    // Online softmax across 4 tokens (empty-lane guards against NaN/overflow)
    @!P0 MOV R74, UR41                                  // guard inactive t0 -> -1e30f
    @!P1 MOV R75, UR41                                  // guard inactive t1 -> -1e30f
    @!P2 MOV R76, UR41                                  // guard inactive t2 -> -1e30f
    @!P6 MOV R77, UR41                                  // guard inactive t3 -> -1e30f
    FMNMX3.FTZ R56, R48, R74, R75, !PT                  // max(m, dot0, dot1)
    FMNMX3.FTZ R56, R56, R76, R77, !PT                  // R56 = m_new (4 tokens)
    FADD.FTZ R57, R48, -R56                             // m - m_new
    FADD.FTZ R58, R74, -R56                             // dot0 - m_new
    FADD.FTZ R59, R75, -R56                             // dot1 - m_new
    FADD.FTZ R60, R76, -R56                             // dot2 - m_new
    FADD.FTZ R61, R77, -R56                             // dot3 - m_new
    MUFU.EX2 R57, R57                                   // R57 = scale = exp2(m-m_new)
    MUFU.EX2 R58, R58                                   // R58 = w0 = exp2(dot0-m_new)
    MUFU.EX2 R59, R59                                   // R59 = w1 = exp2(dot1-m_new)
    MUFU.EX2 R60, R60                                   // R60 = w2 = exp2(dot2-m_new)
    MUFU.EX2 R61, R61                                   // R61 = w3 = exp2(dot3-m_new)
    @!P0 MOV R58, RZ                                    // zero w0 if !P0
    @!P1 MOV R59, RZ                                    // zero w1 if !P1
    @!P2 MOV R60, RZ                                    // zero w2 if !P2
    @!P6 MOV R61, RZ                                    // zero w3 if !P6
    MOV R48, R56                                        // m = m_new
    FADD.FTZ R56, R58, R59                              // w0 + w1
    FADD.FTZ R62, R60, R61                              // w2 + w3
    FADD.FTZ R56, R56, R62                              // w0 + w1 + w2 + w3
    FFMA.FTZ R49, R49, R57, R56                         // l = l*scale + sum(w0..3)
    BRA.U pp_mha_accum_v01                              // accumulate V[t0..3]
    pp_mha_sm2:
    @!P0 MOV R74, UR41                                  // guard inactive t0 -> -1e30f
    @!P1 MOV R75, UR41                                  // guard inactive t1 -> -1e30f
    FMNMX3.FTZ R56, R48, R74, R75, !PT                  // R56 = m_new (2 tokens)
    FADD.FTZ R57, R48, -R56                             // m - m_new
    FADD.FTZ R58, R74, -R56                             // dot0 - m_new
    FADD.FTZ R59, R75, -R56                             // dot1 - m_new
    MUFU.EX2 R57, R57                                   // R57 = scale = exp2(m-m_new)
    MUFU.EX2 R58, R58                                   // R58 = w0 = exp2(dot0-m_new)
    MUFU.EX2 R59, R59                                   // R59 = w1 = exp2(dot1-m_new)
    @!P0 MOV R58, RZ                                    // zero w0 if !P0
    @!P1 MOV R59, RZ                                    // zero w1 if !P1
    MOV R48, R56                                        // m = m_new
    FADD.FTZ R56, R58, R59                              // w0 + w1
    FFMA.FTZ R49, R49, R57, R56                         // l = l*scale + w0 + w1
    pp_mha_accum_v01:
    MOV R62, R57                                        // splat scale lo
    MOV R63, R57                                        // splat scale hi
    FMUL2.FTZ R40, R40.F32x2.HI_LO, R62.F32x2.HI_LO     // O[0:1] *= scale
    FMUL2.FTZ R42, R42.F32x2.HI_LO, R62.F32x2.HI_LO     // O[2:3] *= scale
    FMUL2.FTZ R44, R44.F32x2.HI_LO, R62.F32x2.HI_LO     // O[4:5] *= scale
    FMUL2.FTZ R46, R46.F32x2.HI_LO, R62.F32x2.HI_LO     // O[6:7] *= scale
    // Accumulate V[t0] (R80..83, @P0)
    MOV R62, R58                                        // splat w0 lo
    MOV R63, R58                                        // splat w0 hi
    LOP3.LUT R65, R80, 0xffff0000, RZ, 0xc0, !PT        // V[t0][1] BF16->FP32
    SHF.L.U32 R64, R80, 0x10, RZ                        // V[t0][0] BF16->FP32
    LOP3.LUT R67, R81, 0xffff0000, RZ, 0xc0, !PT        // V[t0][3] BF16->FP32
    SHF.L.U32 R66, R81, 0x10, RZ                        // V[t0][2] BF16->FP32
    LOP3.LUT R69, R82, 0xffff0000, RZ, 0xc0, !PT        // V[t0][5] BF16->FP32
    SHF.L.U32 R68, R82, 0x10, RZ                        // V[t0][4] BF16->FP32
    LOP3.LUT R71, R83, 0xffff0000, RZ, 0xc0, !PT        // V[t0][7] BF16->FP32
    SHF.L.U32 R70, R83, 0x10, RZ                        // V[t0][6] BF16->FP32
    @P0 FFMA2.FTZ R40, R64.F32x2.HI_LO, R62.F32x2.HI_LO, R40.F32x2.HI_LO // O[0:1] += w0*V (P0)
    @P0 FFMA2.FTZ R42, R66.F32x2.HI_LO, R62.F32x2.HI_LO, R42.F32x2.HI_LO // O[2:3] += w0*V (P0)
    @P0 FFMA2.FTZ R44, R68.F32x2.HI_LO, R62.F32x2.HI_LO, R44.F32x2.HI_LO // O[4:5] += w0*V (P0)
    @P0 FFMA2.FTZ R46, R70.F32x2.HI_LO, R62.F32x2.HI_LO, R46.F32x2.HI_LO // O[6:7] += w0*V (P0)
    // Accumulate V[t1] (R84..87, @P1)
    MOV R62, R59                                        // splat w1 lo
    MOV R63, R59                                        // splat w1 hi
    LOP3.LUT R65, R84, 0xffff0000, RZ, 0xc0, !PT        // V[t1][1] BF16->FP32
    SHF.L.U32 R64, R84, 0x10, RZ                        // V[t1][0] BF16->FP32
    LOP3.LUT R67, R85, 0xffff0000, RZ, 0xc0, !PT        // V[t1][3] BF16->FP32
    SHF.L.U32 R66, R85, 0x10, RZ                        // V[t1][2] BF16->FP32
    LOP3.LUT R69, R86, 0xffff0000, RZ, 0xc0, !PT        // V[t1][5] BF16->FP32
    SHF.L.U32 R68, R86, 0x10, RZ                        // V[t1][4] BF16->FP32
    LOP3.LUT R71, R87, 0xffff0000, RZ, 0xc0, !PT        // V[t1][7] BF16->FP32
    SHF.L.U32 R70, R87, 0x10, RZ                        // V[t1][6] BF16->FP32
    @P1 FFMA2.FTZ R40, R64.F32x2.HI_LO, R62.F32x2.HI_LO, R40.F32x2.HI_LO // O[0:1] += w1*V (P1)
    @P1 FFMA2.FTZ R42, R66.F32x2.HI_LO, R62.F32x2.HI_LO, R42.F32x2.HI_LO // O[2:3] += w1*V (P1)
    @P1 FFMA2.FTZ R44, R68.F32x2.HI_LO, R62.F32x2.HI_LO, R44.F32x2.HI_LO // O[4:5] += w1*V (P1)
    @P1 FFMA2.FTZ R46, R70.F32x2.HI_LO, R62.F32x2.HI_LO, R46.F32x2.HI_LO // O[6:7] += w1*V (P1)
    BRA.U !UP1, pp_mha_after_v23                        // skip V[t2]/V[t3] if !UP1
    // Accumulate V[t2] (R88..91, @P2)
    MOV R62, R60                                        // splat w2 lo
    MOV R63, R60                                        // splat w2 hi
    LOP3.LUT R65, R88, 0xffff0000, RZ, 0xc0, !PT        // V[t2][1] BF16->FP32
    SHF.L.U32 R64, R88, 0x10, RZ                        // V[t2][0] BF16->FP32
    LOP3.LUT R67, R89, 0xffff0000, RZ, 0xc0, !PT        // V[t2][3] BF16->FP32
    SHF.L.U32 R66, R89, 0x10, RZ                        // V[t2][2] BF16->FP32
    LOP3.LUT R69, R90, 0xffff0000, RZ, 0xc0, !PT        // V[t2][5] BF16->FP32
    SHF.L.U32 R68, R90, 0x10, RZ                        // V[t2][4] BF16->FP32
    LOP3.LUT R71, R91, 0xffff0000, RZ, 0xc0, !PT        // V[t2][7] BF16->FP32
    SHF.L.U32 R70, R91, 0x10, RZ                        // V[t2][6] BF16->FP32
    @P2 FFMA2.FTZ R40, R64.F32x2.HI_LO, R62.F32x2.HI_LO, R40.F32x2.HI_LO // O[0:1] += w2*V (P2)
    @P2 FFMA2.FTZ R42, R66.F32x2.HI_LO, R62.F32x2.HI_LO, R42.F32x2.HI_LO // O[2:3] += w2*V (P2)
    @P2 FFMA2.FTZ R44, R68.F32x2.HI_LO, R62.F32x2.HI_LO, R44.F32x2.HI_LO // O[4:5] += w2*V (P2)
    @P2 FFMA2.FTZ R46, R70.F32x2.HI_LO, R62.F32x2.HI_LO, R46.F32x2.HI_LO // O[6:7] += w2*V (P2)
    BRA.U !UP2, pp_mha_after_v23                        // skip V[t3] if !UP2
    // Accumulate V[t3] (R92..95, @P6)
    MOV R62, R61                                        // splat w3 lo
    MOV R63, R61                                        // splat w3 hi
    LOP3.LUT R65, R92, 0xffff0000, RZ, 0xc0, !PT        // V[t3][1] BF16->FP32
    SHF.L.U32 R64, R92, 0x10, RZ                        // V[t3][0] BF16->FP32
    LOP3.LUT R67, R93, 0xffff0000, RZ, 0xc0, !PT        // V[t3][3] BF16->FP32
    SHF.L.U32 R66, R93, 0x10, RZ                        // V[t3][2] BF16->FP32
    LOP3.LUT R69, R94, 0xffff0000, RZ, 0xc0, !PT        // V[t3][5] BF16->FP32
    SHF.L.U32 R68, R94, 0x10, RZ                        // V[t3][4] BF16->FP32
    LOP3.LUT R71, R95, 0xffff0000, RZ, 0xc0, !PT        // V[t3][7] BF16->FP32
    SHF.L.U32 R70, R95, 0x10, RZ                        // V[t3][6] BF16->FP32
    @P6 FFMA2.FTZ R40, R64.F32x2.HI_LO, R62.F32x2.HI_LO, R40.F32x2.HI_LO // O[0:1] += w3*V (P6)
    @P6 FFMA2.FTZ R42, R66.F32x2.HI_LO, R62.F32x2.HI_LO, R42.F32x2.HI_LO // O[2:3] += w3*V (P6)
    @P6 FFMA2.FTZ R44, R68.F32x2.HI_LO, R62.F32x2.HI_LO, R44.F32x2.HI_LO // O[4:5] += w3*V (P6)
    @P6 FFMA2.FTZ R46, R70.F32x2.HI_LO, R62.F32x2.HI_LO, R46.F32x2.HI_LO // O[6:7] += w3*V (P6)
    pp_mha_after_v23:
    // Advance pointers (+step_bytes: 0x2000 for 4w, 0x6000 for 12w) & recompute token predicates
    IADD3 R50, P0, PT, R50, UR36, RZ                    // K_ptr += step_bytes (lo)
    IADD3.X R51, PT, PT, R51, RZ, RZ, P0, !PT           // K_ptr carry (hi)
    IADD3 R52, P0, PT, R52, UR36, RZ                    // V_ptr += step_bytes (lo)
    IADD3.X R53, PT, PT, R53, RZ, RZ, P0, !PT           // V_ptr carry (hi)
    IADD3 R26, R26, UR34, RZ                            // t0 += tok_stride
    ISETP.LT.U32.AND P0, PT, R26, UR35, PT              // P0 = (t0 < cur_pos)
    IADD3 R25, R26, 0x10, RZ                            // t1 = t0 + 16
    ISETP.LT.U32.AND P1, PT, R25, UR35, PT              // P1 = (t1 < cur_pos)
    IADD3 R25, R26, 0x20, RZ                            // t2 = t0 + 32
    ISETP.LT.U32.AND P2, PT, R25, UR35, PT              // P2 = (t2 < cur_pos)
    IADD3 R25, R26, 0x30, RZ                            // t3 = t0 + 48
    ISETP.LT.U32.AND P6, PT, R25, UR35, PT              // P6 = (t3 < cur_pos)
    VOTEU.ANY UP0, P0                                   // UP0 = any lane active
    BRA.U UP0, pp_mha_loop64                            // next 64-tok KV iteration
    // -----------------------------------------------------------------------------------------------------------------
    // MHA PHASE B2: Zero-Barrier W11 Deferred K_cur/V_cur Poll -> SMEM (+0x380/+0x400) -> Online Merge
    // -----------------------------------------------------------------------------------------------------------------
    pp_mha_after_prefix:
    BRA.U !UP4, pp_mha_intra_merge                      // non-W11/sp>0 skip Phase B2
    UIMAD UR37, UR48, 0x1400, UR54                      // act_set + l * 0x1400
    UIADD3 UR37, UPT, UPT, UR37, 0x16600, URZ           // qkv_out[l] K seg (+0x16600)
    ULEA UR37, UR49, UR37, 0x7                          // + hd * 128 B (K_cur[hd])
    SHF.L.U32 R25, R17, 0x2, RZ                         // lane * 4 B (keep R24=col*16)
    IADD3 R26, R25, UR37, RZ                            // R26 = K_cur[hd] + lane*4
    pp_mha_poll_kv_b2:
    LDG.E.STRONG.GPU R56, [R26.U32+UR10]                // poll K_cur[hd][lane]
    LDG.E.STRONG.GPU R60, [R26.U32+UR10+0x600]          // poll V_cur[hd][lane] (+0x600)
    VIMNMX3.U16x2 R27, R56, 0x10001, R60, PT            // min3(K, 0x10001, V) sentinel
    ISETP.NE.U32.AND P0, PT, R27, 0x10001, PT           // P0 = any +0.0 sentinel
    @P0 BRA.U.ANY pp_mha_poll_kv_b2                     // spin until K_cur & V_cur ready
    STS [R25+UR16+0x380], R56                           // store K_cur -> smem (+0x380)
    STS [R25+UR16+0x400], R60                           // store V_cur -> smem (+0x400)
    WARPSYNC.ALL                                        // sync W11 lanes after STS
    LDS.128 R56, [R24+UR16+0x380]                       // load K_cur BF16x8 (col*16)
    LDS.128 R64, [R24+UR16+0x400]                       // load V_cur BF16x8 (col*16)
    LOP3.LUT R73, R56, 0xffff0000, RZ, 0xc0, !PT        // K_cur[1] BF16 -> FP32
    SHF.L.U32 R72, R56, 0x10, RZ                        // K_cur[0] BF16 -> FP32
    FMUL2.FTZ R74, R32.F32x2.HI_LO, R72.F32x2.HI_LO     // s_cur = q[0:1] * K_cur[0:1]
    LOP3.LUT R73, R57, 0xffff0000, RZ, 0xc0, !PT        // K_cur[3] BF16 -> FP32
    SHF.L.U32 R72, R57, 0x10, RZ                        // K_cur[2] BF16 -> FP32
    FFMA2.FTZ R74, R34.F32x2.HI_LO, R72.F32x2.HI_LO, R74.F32x2.HI_LO // s_cur += q[2:3] * K_cur[2:3]
    LOP3.LUT R73, R58, 0xffff0000, RZ, 0xc0, !PT        // K_cur[5] BF16 -> FP32
    SHF.L.U32 R72, R58, 0x10, RZ                        // K_cur[4] BF16 -> FP32
    FFMA2.FTZ R74, R36.F32x2.HI_LO, R72.F32x2.HI_LO, R74.F32x2.HI_LO // s_cur += q[4:5] * K_cur[4:5]
    LOP3.LUT R73, R59, 0xffff0000, RZ, 0xc0, !PT        // K_cur[7] BF16 -> FP32
    SHF.L.U32 R72, R59, 0x10, RZ                        // K_cur[6] BF16 -> FP32
    FFMA2.FTZ R74, R38.F32x2.HI_LO, R72.F32x2.HI_LO, R74.F32x2.HI_LO // s_cur += q[6:7] * K_cur[6:7]
    FADD.FTZ R74, R74, R75                              // R74 = partial s_cur
    ISETP.EQ.U32.AND P3, PT, R22, RZ, PT                // P3 = (sub == 0) owner lane
    SHFL.BFLY PT, R56, R74, 0x4, 0x1f                   // s_cur bfly xor 4
    FADD.FTZ R74, R74, R56                              // s_cur += partner (d=4)
    SHFL.BFLY PT, R56, R74, 0x2, 0x1f                   // s_cur bfly xor 2
    FADD.FTZ R74, R74, R56                              // s_cur += partner (d=2)
    SHFL.BFLY PT, R56, R74, 0x1, 0x1f                   // s_cur bfly xor 1
    FADD.FTZ R74, R74, R56                              // R74 = full s_cur dot
    // Online-softmax merge (s_cur, 1.0, V_cur) into sub==0's (R48=m, R49=l, R40..47=acc)
    FMNMX R58, R48, R74, !PT                            // m_new = max(m, s_cur)
    FADD.FTZ R59, R48, -R58                             // m - m_new
    MUFU.EX2 R59, R59                                   // alpha = exp2(m - m_new)
    FADD.FTZ R60, R74, -R58                             // s_cur - m_new
    MUFU.EX2 R60, R60                                   // p_cur = exp2(s_cur - m_new)
    @P3 MOV R48, R58                                    // sub0: m = m_new
    @P3 FFMA.FTZ R49, R49, R59, R60                     // sub0: l = l*alpha + p_cur
    MOV R62, R59                                        // splat alpha lo
    MOV R63, R59                                        // splat alpha hi
    MOV R56, R60                                        // splat p_cur lo
    MOV R57, R60                                        // splat p_cur hi
    @P3 FMUL2.FTZ R40, R40.F32x2.HI_LO, R62.F32x2.HI_LO // sub0: O[0:1] *= alpha
    @P3 FMUL2.FTZ R42, R42.F32x2.HI_LO, R62.F32x2.HI_LO // sub0: O[2:3] *= alpha
    @P3 FMUL2.FTZ R44, R44.F32x2.HI_LO, R62.F32x2.HI_LO // sub0: O[4:5] *= alpha
    @P3 FMUL2.FTZ R46, R46.F32x2.HI_LO, R62.F32x2.HI_LO // sub0: O[6:7] *= alpha
    LOP3.LUT R73, R64, 0xffff0000, RZ, 0xc0, !PT        // V_cur[1] BF16 -> FP32
    SHF.L.U32 R72, R64, 0x10, RZ                        // V_cur[0] BF16 -> FP32
    LOP3.LUT R75, R65, 0xffff0000, RZ, 0xc0, !PT        // V_cur[3] BF16 -> FP32
    SHF.L.U32 R74, R65, 0x10, RZ                        // V_cur[2] BF16 -> FP32
    LOP3.LUT R77, R66, 0xffff0000, RZ, 0xc0, !PT        // V_cur[5] BF16 -> FP32
    SHF.L.U32 R76, R66, 0x10, RZ                        // V_cur[4] BF16 -> FP32
    LOP3.LUT R79, R67, 0xffff0000, RZ, 0xc0, !PT        // V_cur[7] BF16 -> FP32
    SHF.L.U32 R78, R67, 0x10, RZ                        // V_cur[6] BF16 -> FP32
    @P3 FFMA2.FTZ R40, R72.F32x2.HI_LO, R56.F32x2.HI_LO, R40.F32x2.HI_LO // sub0: O[0:1] += p_cur*V_cur
    @P3 FFMA2.FTZ R42, R74.F32x2.HI_LO, R56.F32x2.HI_LO, R42.F32x2.HI_LO // sub0: O[2:3] += p_cur*V_cur
    @P3 FFMA2.FTZ R44, R76.F32x2.HI_LO, R56.F32x2.HI_LO, R44.F32x2.HI_LO // sub0: O[4:5] += p_cur*V_cur
    @P3 FFMA2.FTZ R46, R78.F32x2.HI_LO, R56.F32x2.HI_LO, R46.F32x2.HI_LO // sub0: O[6:7] += p_cur*V_cur
    ISETP.NE.U32.AND P3, PT, RZ, RZ, PT                 // restore P3 = false for W11
    // -----------------------------------------------------------------------------------------------------------------
    // MHA PHASE C1: 1-Pass Intra-Warp Softmax Merge (4 subs -> mha_merge[w_idx] at +0x600, ZERO extra SMEM)
    // -----------------------------------------------------------------------------------------------------------------
    pp_mha_intra_merge:
    SHFL.BFLY PT, R56, R48, 0x10, 0x1f                  // m bfly xor 16 (sub 0<->2)
    FMNMX R58, R48, R56, !PT                            // max across xor 16
    SHFL.BFLY PT, R56, R58, 0x8, 0x1f                   // m bfly xor 8 (sub 0<->1)
    FMNMX R58, R58, R56, !PT                            // R58 = m_warp
    FADD.FTZ R59, R48, -R58                             // m_sub - m_warp
    MUFU.EX2 R59, R59                                   // R59 = exp2(m_sub - m_warp)
    MOV R48, R58                                        // R48 = m_warp
    FMUL.FTZ R49, R49, R59                              // l *= scale
    MOV R62, R59                                        // splat scale lo
    MOV R63, R59                                        // splat scale hi
    FMUL2.FTZ R40, R40.F32x2.HI_LO, R62.F32x2.HI_LO     // O[0:1] *= scale
    FMUL2.FTZ R42, R42.F32x2.HI_LO, R62.F32x2.HI_LO     // O[2:3] *= scale
    FMUL2.FTZ R44, R44.F32x2.HI_LO, R62.F32x2.HI_LO     // O[4:5] *= scale
    FMUL2.FTZ R46, R46.F32x2.HI_LO, R62.F32x2.HI_LO     // O[6:7] *= scale
    SHFL.BFLY PT, R57, R49, 0x10, 0x1f                  // l bfly xor 16
    SHFL.BFLY PT, R66, R40, 0x10, 0x1f                  // O[0] bfly xor 16
    SHFL.BFLY PT, R67, R41, 0x10, 0x1f                  // O[1] bfly xor 16
    SHFL.BFLY PT, R68, R42, 0x10, 0x1f                  // O[2] bfly xor 16
    SHFL.BFLY PT, R69, R43, 0x10, 0x1f                  // O[3] bfly xor 16
    SHFL.BFLY PT, R70, R44, 0x10, 0x1f                  // O[4] bfly xor 16
    SHFL.BFLY PT, R71, R45, 0x10, 0x1f                  // O[5] bfly xor 16
    SHFL.BFLY PT, R72, R46, 0x10, 0x1f                  // O[6] bfly xor 16
    SHFL.BFLY PT, R73, R47, 0x10, 0x1f                  // O[7] bfly xor 16
    FADD.FTZ R49, R49, R57                              // l += partner (d=16)
    FADD2.FTZ R40, R40.F32x2.HI_LO, R66.F32x2.HI_LO     // O[0:1] += partner
    FADD2.FTZ R42, R42.F32x2.HI_LO, R68.F32x2.HI_LO     // O[2:3] += partner
    FADD2.FTZ R44, R44.F32x2.HI_LO, R70.F32x2.HI_LO     // O[4:5] += partner
    FADD2.FTZ R46, R46.F32x2.HI_LO, R72.F32x2.HI_LO     // O[6:7] += partner
    SHFL.BFLY PT, R57, R49, 0x8, 0x1f                   // l bfly xor 8
    SHFL.BFLY PT, R66, R40, 0x8, 0x1f                   // O[0] bfly xor 8
    SHFL.BFLY PT, R67, R41, 0x8, 0x1f                   // O[1] bfly xor 8
    SHFL.BFLY PT, R68, R42, 0x8, 0x1f                   // O[2] bfly xor 8
    SHFL.BFLY PT, R69, R43, 0x8, 0x1f                   // O[3] bfly xor 8
    SHFL.BFLY PT, R70, R44, 0x8, 0x1f                   // O[4] bfly xor 8
    SHFL.BFLY PT, R71, R45, 0x8, 0x1f                   // O[5] bfly xor 8
    SHFL.BFLY PT, R72, R46, 0x8, 0x1f                   // O[6] bfly xor 8
    SHFL.BFLY PT, R73, R47, 0x8, 0x1f                   // O[7] bfly xor 8
    FADD.FTZ R49, R49, R57                              // l += partner (d=8)
    FADD2.FTZ R40, R40.F32x2.HI_LO, R66.F32x2.HI_LO     // O[0:1] += partner
    FADD2.FTZ R42, R42.F32x2.HI_LO, R68.F32x2.HI_LO     // O[2:3] += partner
    FADD2.FTZ R44, R44.F32x2.HI_LO, R70.F32x2.HI_LO     // O[4:5] += partner
    FADD2.FTZ R46, R46.F32x2.HI_LO, R72.F32x2.HI_LO     // O[6:7] += partner
    // Spill warp partial to mha_merge[w_idx] (+0x0600 + w_idx*0x110).
    IMAD R26, R17, 0x110, RZ                            // R26 = lane * 0x110 (merge slot)
    ISETP.LT.U32.AND P0, PT, R17, 0x8, PT               // P0 = (lane < 8) (8 col lanes)
    UIMAD UR39, UR39, 0x110, UR16                       // UR39 = UR16 + w_idx*0x110
    UIADD3 UR39, UPT, UPT, UR39, 0x0600, URZ            // &mha_merge[w_idx] (+0x0600)
    @P0 STS.128 [R24+UR39], R40                         // store O[0..3] to mha_merge
    @P0 STS.128 [R24+UR39+0x80], R44                    // store O[4..7] (+0x80)
    @P4 STS.64 [UR39+0x100], R48                        // store {m, l} (+0x100)
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR50], RZ        // arrive Phase-C barrier
    USEL UR37, UR28, UR30, UP5                          // select w011/w811 phase
    MOV R25, UR37                                       // R25 = Phase-C phase bit
    pp_mha_wait_pc:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR50], R25      // wait all warps' mha_merge
    @!P0 BRA.U.ANY pp_mha_wait_pc                       // spin until Phase-C completes
    @UP5 ULOP3.LUT UR28, UR28, 0x80000000, URZ, 0x3c, !UPT // 12w: flip w011_bar_phase
    @!UP5 ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT // 4w: flip w811_bar_phase
    BRA.U UP6, pp_mha_w07_exit                          // W0..7 restore {dyn_idx, ord}
    UISETP.EQ.U32.AND UP0, UPT, UR18, URZ, UPT          // UP0 = (q == 0) (W8 merges)
    BRA.U !UP0, pp_mha_w911_exit                        // W9..11 (W11 writes KV cache)
    // -----------------------------------------------------------------------------------------------------------------
    // MHA PHASE C2: W8 Merges 4 (4w) or 12 (12w) Warp Partials (Unrolled 6x LDS.128 Burst for w=1..3)
    // -----------------------------------------------------------------------------------------------------------------
    ISETP.LT.U32.AND P0, PT, R17, 0x8, PT               // restore P0 = (lane < 8)
    UMOV UR33, 0x4                                      // UR33 = 4 warps (4w mode)
    @UP5 UMOV UR33, 0xc                                 // 12w: UR33 = 12 warps
    ISETP.LT.U32.AND P1, PT, R17, UR33, PT              // P1 = (lane < n_warps)
    @P1 LDS.64 R56, [R26+UR16+0x0700]                   // load {m, l} of warp[lane]
    @!P1 MOV R56, UR41                                  // inactive lane m = -1e30f
    @!P1 MOV R57, RZ                                    // inactive lane l = 0.0f
    MOV R58, R56                                        // R58 = m_cta init
    SHFL.BFLY PT, R59, R58, 0x8, 0x1f                   // m bfly xor 8
    FMNMX R58, R58, R59, !PT                            // m max (d=8)
    SHFL.BFLY PT, R59, R58, 0x4, 0x1f                   // m bfly xor 4
    FMNMX R58, R58, R59, !PT                            // m max (d=4)
    SHFL.BFLY PT, R59, R58, 0x2, 0x1f                   // m bfly xor 2
    FMNMX R58, R58, R59, !PT                            // m max (d=2)
    SHFL.BFLY PT, R59, R58, 0x1, 0x1f                   // m bfly xor 1
    FMNMX R58, R58, R59, !PT                            // R58 = m_cta
    FADD.FTZ R56, R56, -R58                             // m_w - m_cta
    MUFU.EX2 R56, R56                                   // R56 = alpha_w = exp2(m_w-m)
    FMUL.FTZ R57, R57, R56                              // R57 = l_w * alpha_w
    MOV R59, R57                                        // R59 = l_cta init
    SHFL.BFLY PT, R60, R59, 0x8, 0x1f                   // l bfly xor 8
    FADD.FTZ R59, R59, R60                              // l sum (d=8)
    SHFL.BFLY PT, R60, R59, 0x4, 0x1f                   // l bfly xor 4
    FADD.FTZ R59, R59, R60                              // l sum (d=4)
    SHFL.BFLY PT, R60, R59, 0x2, 0x1f                   // l bfly xor 2
    FADD.FTZ R59, R59, R60                              // l sum (d=2)
    SHFL.BFLY PT, R60, R59, 0x1, 0x1f                   // l bfly xor 1
    FADD.FTZ R59, R59, R60                              // R59 = l_cta
    UISETP.EQ.U32.AND UP2, UPT, UR59, 0x1, UPT          // UP2 = (n_splits == 1)
    BRA.U !UP2, pp_mha_no_rcp                           // split-K skips final rcp
    MUFU.RCP R59, R59                                   // 1/l_cta (single-split path)
    FMUL.FTZ R56, R56, R59                              // fold 1/l into alpha_w
    BRA.U pp_mha_after_rcp                              // scale warp 0 partial
    pp_mha_no_rcp:
    MOV R28, R58                                        // R28 = save m_cta (split-K)
    MOV R29, R59                                        // R29 = save l_cta (split-K)
    pp_mha_after_rcp:
    SHFL.IDX PT, R58, R56, RZ, 0x1f                     // broadcast alpha[0]
    MOV R59, R58                                        // splat alpha[0] hi
    FMUL2.FTZ R40, R40.F32x2.HI_LO, R58.F32x2.HI_LO     // O[0:1] *= alpha[0]
    FMUL2.FTZ R42, R42.F32x2.HI_LO, R58.F32x2.HI_LO     // O[2:3] *= alpha[0]
    FMUL2.FTZ R44, R44.F32x2.HI_LO, R58.F32x2.HI_LO     // O[4:5] *= alpha[0]
    FMUL2.FTZ R46, R46.F32x2.HI_LO, R58.F32x2.HI_LO     // O[6:7] *= alpha[0]
    // 124M-I: unroll w=1,2,3 merge into 1 parallel 6x LDS.128 burst (4w/c32 skips loop!)
    @P0 LDS.128 R60, [R24+UR16+0x0710]                  // LDS w1 O[0..3] (+0x0710)
    @P0 LDS.128 R64, [R24+UR16+0x0790]                  // LDS w1 O[4..7] (+0x0790)
    @P0 LDS.128 R68, [R24+UR16+0x0820]                  // LDS w2 O[0..3] (+0x0820)
    @P0 LDS.128 R72, [R24+UR16+0x08a0]                  // LDS w2 O[4..7] (+0x08a0)
    @P0 LDS.128 R76, [R24+UR16+0x0930]                  // LDS w3 O[0..3] (+0x0930)
    @P0 LDS.128 R80, [R24+UR16+0x09b0]                  // LDS w3 O[4..7] (+0x09b0)
    MOV R27, 0x1                                        // src lane = 1
    SHFL.IDX PT, R58, R56, R27, 0x1f                    // broadcast alpha[1]
    MOV R59, R58                                        // splat alpha[1] hi
    MOV R27, 0x2                                        // src lane = 2
    SHFL.IDX PT, R84, R56, R27, 0x1f                    // broadcast alpha[2]
    MOV R85, R84                                        // splat alpha[2] hi
    MOV R27, 0x3                                        // src lane = 3
    SHFL.IDX PT, R86, R56, R27, 0x1f                    // broadcast alpha[3]
    MOV R87, R86                                        // splat alpha[3] hi
    @P0 FFMA2.FTZ R40, R60.F32x2.HI_LO, R58.F32x2.HI_LO, R40.F32x2.HI_LO // O[0:1] += w1.O[0:1]*alpha[1]
    @P0 FFMA2.FTZ R42, R62.F32x2.HI_LO, R58.F32x2.HI_LO, R42.F32x2.HI_LO // O[2:3] += w1.O[2:3]*alpha[1]
    @P0 FFMA2.FTZ R44, R64.F32x2.HI_LO, R58.F32x2.HI_LO, R44.F32x2.HI_LO // O[4:5] += w1.O[4:5]*alpha[1]
    @P0 FFMA2.FTZ R46, R66.F32x2.HI_LO, R58.F32x2.HI_LO, R46.F32x2.HI_LO // O[6:7] += w1.O[6:7]*alpha[1]
    @P0 FFMA2.FTZ R40, R68.F32x2.HI_LO, R84.F32x2.HI_LO, R40.F32x2.HI_LO // O[0:1] += w2.O[0:1]*alpha[2]
    @P0 FFMA2.FTZ R42, R70.F32x2.HI_LO, R84.F32x2.HI_LO, R42.F32x2.HI_LO // O[2:3] += w2.O[2:3]*alpha[2]
    @P0 FFMA2.FTZ R44, R72.F32x2.HI_LO, R84.F32x2.HI_LO, R44.F32x2.HI_LO // O[4:5] += w2.O[4:5]*alpha[2]
    @P0 FFMA2.FTZ R46, R74.F32x2.HI_LO, R84.F32x2.HI_LO, R46.F32x2.HI_LO // O[6:7] += w2.O[6:7]*alpha[2]
    @P0 FFMA2.FTZ R40, R76.F32x2.HI_LO, R86.F32x2.HI_LO, R40.F32x2.HI_LO // O[0:1] += w3.O[0:1]*alpha[3]
    @P0 FFMA2.FTZ R42, R78.F32x2.HI_LO, R86.F32x2.HI_LO, R42.F32x2.HI_LO // O[2:3] += w3.O[2:3]*alpha[3]
    @P0 FFMA2.FTZ R44, R80.F32x2.HI_LO, R86.F32x2.HI_LO, R44.F32x2.HI_LO // O[4:5] += w3.O[4:5]*alpha[3]
    @P0 FFMA2.FTZ R46, R82.F32x2.HI_LO, R86.F32x2.HI_LO, R46.F32x2.HI_LO // O[6:7] += w3.O[6:7]*alpha[3]
    BRA.U !UP5, pp_mha_splitk_check                     // 4w skips w=4..11 loop
    UMOV UR34, 0x4                                      // UR34 = w = 4
    UMOV UR39, 0x0a40                                   // UR39 = 0x0a40 (&mha_merge[4])
    pp_mha_merge_loop:
    UISETP.LT.U32.AND UP0, UPT, UR34, UR33, UPT         // UP0 = (w < 12)
    BRA.U !UP0, pp_mha_splitk_check                     // done w=4..11 -> split-K check
    UIADD3 UR36, UPT, UPT, UR16, UR39, URZ              // UR36 = &mha_merge[w]
    @P0 LDS.128 R60, [R24+UR36]                         // load w.O[0..3]
    @P0 LDS.128 R64, [R24+UR36+0x80]                    // load w.O[4..7] (+0x80)
    MOV R27, UR34                                       // src lane = w
    SHFL.IDX PT, R58, R56, R27, 0x1f                    // broadcast alpha[w]
    MOV R59, R58                                        // splat alpha[w] hi
    @P0 FFMA2.FTZ R40, R60.F32x2.HI_LO, R58.F32x2.HI_LO, R40.F32x2.HI_LO // O[0:1] += w.O[0:1]*alpha[w]
    @P0 FFMA2.FTZ R42, R62.F32x2.HI_LO, R58.F32x2.HI_LO, R42.F32x2.HI_LO // O[2:3] += w.O[2:3]*alpha[w]
    @P0 FFMA2.FTZ R44, R64.F32x2.HI_LO, R58.F32x2.HI_LO, R44.F32x2.HI_LO // O[4:5] += w.O[4:5]*alpha[w]
    @P0 FFMA2.FTZ R46, R66.F32x2.HI_LO, R58.F32x2.HI_LO, R46.F32x2.HI_LO // O[6:7] += w.O[6:7]*alpha[w]
    UIADD3 UR34, UPT, UPT, UR34, 0x1, URZ               // ++w
    UIADD3 UR39, UPT, UPT, UR39, 0x110, URZ             // UR39 += 0x110
    BRA.U pp_mha_merge_loop                             // next helper warp partial
    // -----------------------------------------------------------------------------------------------------------------
    // MHA SPLIT-K: Publish attn_part[hd][sp-1] (+0x2a000) or sp==0 Online-Softmax Merge & Self-Zero
    // -----------------------------------------------------------------------------------------------------------------
    pp_mha_splitk_check:
    BRA.U UP2, pp_mha_store_attn                        // n_splits==1 -> store attn_out
    // attn_part[hd][sp-1] at act_own + UR54 + 0x2a000 + hd*0x440 + (sp-1)*0x110
    UIADD3 UR46, UPT, UPT, UR54, 0x2a000, URZ           // act_set + attn_part (+0x2a000)
    UIMAD UR46, UR49, 0x440, UR46                       // + hd * 0x440 (4 splits/head)
    UISETP.NE.U32.AND UP0, UPT, UR58, URZ, UPT          // UP0 = (sp > 0)
    BRA.U !UP0, pp_mha_sp0_merge                        // sp == 0 merges other splits
    UIADD3 UR47, UPT, UPT, UR58, -0x1, URZ              // sp - 1 (slot 0..3)
    UIMAD UR46, UR47, 0x110, UR46                       // + (sp-1) * 0x110
    IADD3 R30, R24, UR46, RZ                            // R30 = off + col_byte
    IADD3 R30, P1, PT, R30, UR10, RZ                    // ptr lo += act_own
    IADD3.X R31, PT, PT, RZ, UR11, RZ, P1, !PT          // R30:31 = &attn_part[hd][sp-1].O
    MOV R32, UR46                                       // R32 = slot off
    IADD3 R32, P1, PT, R32, UR10, RZ                    // ptr lo += act_own
    IADD3.X R33, PT, PT, RZ, UR11, RZ, P1, !PT          // R32:33 = &attn_part[hd][sp-1].ml
    FADD2.FTZ.RM R40, R40.F32x2.HI_LO, -0.0             // canon +0.0f -> -0.0f (O[0:1])
    FADD2.FTZ.RM R42, R42.F32x2.HI_LO, -0.0             // canon +0.0f -> -0.0f (O[2:3])
    FADD2.FTZ.RM R44, R44.F32x2.HI_LO, -0.0             // canon +0.0f -> -0.0f (O[4:5])
    FADD2.FTZ.RM R46, R46.F32x2.HI_LO, -0.0             // canon +0.0f -> -0.0f (O[6:7])
    FADD2.FTZ.RM R28, R28.F32x2.HI_LO, -0.0             // canon +0.0f -> -0.0f ({m, l})
    @P0 STG.E.128.STRONG.GPU desc[UR42][R30.64], R40    // store partial O[0..3]
    @P0 STG.E.128.STRONG.GPU desc[UR42][R30.64+0x80], R44 // store partial O[4..7] (+0x80)
    @P4 STG.E.64.STRONG.GPU desc[UR42][R32.64+0x100], R28 // store partial {m, l} (+0x100)
    BRA.U pp_tq_dequeue                                 // sp > 0 done -> next TaskDesc
    pp_mha_sp0_merge:
    UIADD3 UR60, UPT, UPT, UR59, -0x1, URZ              // s = n_splits - 1 .. 1
    pp_mha_sp0_loop:
    UIADD3 UR47, UPT, UPT, UR60, -0x1, URZ              // slot = s - 1
    UIMAD UR47, UR47, 0x110, UR46                       // attn_part[hd][s-1] off
    IADD3 R30, R24, UR47, RZ                            // R30 = off + col_byte
    IADD3 R30, P1, PT, R30, UR10, RZ                    // ptr lo += act_own
    IADD3.X R31, PT, PT, RZ, UR11, RZ, P1, !PT          // R30:31 = remote O ptr
    MOV R32, UR47                                       // R32 = slot off
    IADD3 R32, P1, PT, R32, UR10, RZ                    // ptr lo += act_own
    IADD3.X R33, PT, PT, RZ, UR11, RZ, P1, !PT          // R32:33 = remote {m, l} ptr
    pp_mha_sp0_poll:
    @P0 LDG.E.128.STRONG.GPU R60, [R30.64]              // poll remote O[0..3]
    @P0 LDG.E.128.STRONG.GPU R64, [R30.64+0x80]         // poll remote O[4..7] (+0x80)
    @P0 LDG.E.64.STRONG.GPU R56, [R32.64+0x100]         // poll remote {m, l} (+0x100)
    @P0 VIMNMX3.U32 R34, R60, R61, R62, PT              // min3(O[0..2]) sentinel
    @P0 VIMNMX3.U32 R35, R63, R64, R65, PT              // min3(O[3..5]) sentinel
    @P0 VIMNMX3.U32 R36, R66, R67, R56, PT              // min3(O[6..7], m) sentinel
    @P0 VIMNMX3.U32 R34, R34, R35, R36, PT              // combine min3 groups
    @P0 VIMNMX3.U32 R34, R34, R57, R34, PT              // include l in min3 sentinel
    ISETP.EQ.U32.AND P1, PT, R34, RZ, P0                // P1 = any word == 0 (unwritten)
    @P1 BRA.U.ANY pp_mha_sp0_poll                       // spin until split s publishes
    // Self-zero slot for next same-parity step BEFORE writing attn_out!
    @P0 STG.E.128.STRONG.GPU desc[UR42][R30.64], RZ     // self-zero O[0..3] slot
    @P0 STG.E.128.STRONG.GPU desc[UR42][R30.64+0x80], RZ // self-zero O[4..7] slot
    @P4 STG.E.64.STRONG.GPU desc[UR42][R32.64+0x100], RZ // self-zero {m, l} slot
    FMNMX.FTZ R70, R28, R56, !PT                        // m_new = max(m_cur, m_ext)
    FADD.FTZ R72, R28, -R70                             // m_cur - m_new
    FADD.FTZ R74, R56, -R70                             // m_ext - m_new
    MUFU.EX2 R72, R72                                   // w_cur = exp2(m_cur - m_new)
    MUFU.EX2 R74, R74                                   // w_ext = exp2(m_ext - m_new)
    FMUL.FTZ R29, R29, R72                              // l_cur *= w_cur
    FFMA.FTZ R29, R57, R74, R29                         // l_new = l_cur + l_ext*w_ext
    MOV R28, R70                                        // m_cur = m_new
    MOV R73, R72                                        // splat w_cur hi
    MOV R75, R74                                        // splat w_ext hi
    @P0 FMUL2.FTZ R40, R40.F32x2.HI_LO, R72.F32x2.HI_LO // O[0:1] *= w_cur
    @P0 FMUL2.FTZ R42, R42.F32x2.HI_LO, R72.F32x2.HI_LO // O[2:3] *= w_cur
    @P0 FMUL2.FTZ R44, R44.F32x2.HI_LO, R72.F32x2.HI_LO // O[4:5] *= w_cur
    @P0 FMUL2.FTZ R46, R46.F32x2.HI_LO, R72.F32x2.HI_LO // O[6:7] *= w_cur
    @P0 FFMA2.FTZ R40, R60.F32x2.HI_LO, R74.F32x2.HI_LO, R40.F32x2.HI_LO // O[0:1] += ext.O[0:1]*w_ext
    @P0 FFMA2.FTZ R42, R62.F32x2.HI_LO, R74.F32x2.HI_LO, R42.F32x2.HI_LO // O[2:3] += ext.O[2:3]*w_ext
    @P0 FFMA2.FTZ R44, R64.F32x2.HI_LO, R74.F32x2.HI_LO, R44.F32x2.HI_LO // O[4:5] += ext.O[4:5]*w_ext
    @P0 FFMA2.FTZ R46, R66.F32x2.HI_LO, R74.F32x2.HI_LO, R46.F32x2.HI_LO // O[6:7] += ext.O[6:7]*w_ext
    UIADD3 UR60, UPT, UPT, UR60, -0x1, URZ              // --s
    UISETP.NE.U32.AND UP0, UPT, UR60, URZ, UPT          // UP0 = (s != 0)
    BRA.U UP0, pp_mha_sp0_loop                          // merge next split partial
    MUFU.RCP R58, R29                                   // 1/l_total
    MOV R59, R58                                        // splat 1/l_total hi
    @P0 FMUL2.FTZ R40, R40.F32x2.HI_LO, R58.F32x2.HI_LO // O[0:1] /= l_total
    @P0 FMUL2.FTZ R42, R42.F32x2.HI_LO, R58.F32x2.HI_LO // O[2:3] /= l_total
    @P0 FMUL2.FTZ R44, R44.F32x2.HI_LO, R58.F32x2.HI_LO // O[4:5] /= l_total
    @P0 FMUL2.FTZ R46, R46.F32x2.HI_LO, R58.F32x2.HI_LO // O[6:7] /= l_total
    pp_mha_store_attn:
    F2FP.BF16.F32.PACK_AB R40, R41, R40                 // pack O[0:1] -> BF16x2
    F2FP.BF16.F32.PACK_AB R41, R43, R42                 // pack O[2:3] -> BF16x2
    F2FP.BF16.F32.PACK_AB R42, R45, R44                 // pack O[4:5] -> BF16x2
    F2FP.BF16.F32.PACK_AB R43, R47, R46                 // pack O[6:7] -> BF16x2
    HSET2.BF16_V2.EQ.AND R22, R40, RZ.H0_H0, PT         // detect +0.0 BF16 in R40
    HSET2.BF16_V2.EQ.AND R23, R41, RZ.H0_H0, PT         // detect +0.0 BF16 in R41
    HSET2.BF16_V2.EQ.AND R25, R42, RZ.H0_H0, PT         // detect +0.0 BF16 in R42
    HSET2.BF16_V2.EQ.AND R26, R43, RZ.H0_H0, PT         // detect +0.0 BF16 in R43
    UIMAD UR37, UR48, 0x800, UR54                       // act_set + l * 0x800
    UIADD3 UR37, UPT, UPT, UR37, 0x1e000, URZ           // attn_out[l] base (+0x1e000)
    ULEA UR37, UR49, UR37, 0x7                          // + hd * 128 B
    LOP3.LUT R40, R40, 0x80008000, R22, 0xf8, !PT       // canon +0.0 -> -0.0 in R40
    LOP3.LUT R41, R41, 0x80008000, R23, 0xf8, !PT       // canon +0.0 -> -0.0 in R41
    LOP3.LUT R42, R42, 0x80008000, R25, 0xf8, !PT       // canon +0.0 -> -0.0 in R42
    LOP3.LUT R43, R43, 0x80008000, R26, 0xf8, !PT       // canon +0.0 -> -0.0 in R43
    IADD3 R25, R24, UR37, RZ                            // R25 = attn_out[l][hd] + col*16
    @P0 STG.E.128.STRONG.GPU [R25.U32+UR10], R40        // store 8 BF16 -> attn_out
    BRA.U pp_tq_dequeue                                 // W8 done -> next TaskDesc
    pp_mha_w07_exit:
    ULEA UR36, UR17, UR16, 0x3                          // &w07_save[warp] (+0x550)
    LDS.64 R24, [UR36+0x550]                            // restore W0..7 {dyn_idx, ord}
    R2UR UR26, R24                                      // UR26 = restore dyn_idx
    R2UR UR27, R25                                      // UR27 = restore ord
    BRA.U pp_tq_dequeue                                 // W0..7 back to tq dequeue
    pp_mha_w911_exit:
    // 124M-I: W11 (UP4) commits K_cur/V_cur -> KV cache after pp_mha_wait_pc!
    BRA.U !UP4, pp_tq_dequeue                           // W9..10 skip KV cache commit
    SHF.L.U32 R25, R17, 0x2, RZ                         // lane * 4 B (BF16x2)
    LDS R56, [R25+UR16+0x380]                           // reload K_cur from SMEM (+0x380)
    LDS R60, [R25+UR16+0x400]                           // reload V_cur from SMEM (+0x400)
    UIMAD UR38, UR48, 0xc, UR49                         // head_idx = l*12 + hd
    USHF.L.U32 UR38, UR38, 0x1, URZ                     // head_idx * 2 (K & V planes)
    UIMAD UR38, UR38, UR3, UR35                         // * max_ctx + cur_pos
    UIMAD.WIDE.U32 UR40, UR38, 0x80, UR56               // UR40:41 = act_own + KV + off
    IADD3 R26, P0, PT, R25, UR40, RZ                    // K_dst lo
    IADD3.X R27, PT, PT, RZ, UR41, RZ, P0, !PT          // R26:27 = KV K[cur_pos] ptr
    USHF.L.U32 UR38, UR3, 0x7, URZ                      // V plane stride = max_ctx*128
    IADD3 R28, P0, PT, R26, UR38, RZ                    // V_dst lo
    IADD3.X R29, PT, PT, R27, RZ, RZ, P0, !PT           // R28:29 = KV V[cur_pos] ptr
    STG.E.STRONG.GPU desc[UR42][R26.64], R56            // commit K_cur -> KV cache
    STG.E.STRONG.GPU desc[UR42][R28.64], R60            // commit V_cur -> KV cache
    BRA.U pp_tq_dequeue                                 // W11 done -> next TaskDesc

    // -----------------------------------------------------------------------------------------------------------------
    // AMORTIZED ACTSET ZEROING: Previous-Step ActSet[prev&1] Cleared Cooperative w/ KIND_LM
    // -----------------------------------------------------------------------------------------------------------------
    pp_w811_zero_prev_actset:
    UIADD3 UR40, UPT, UPT, UR52, -0x1, URZ              // prev_step = step - 1
    ULOP3.LUT UR40, UR40, 0xff, URZ, 0xc0, !UPT         // prev_step & 0xff
    USHF.L.U32 UR40, UR40, 0x2, URZ                     // step_zero_arr off (*4 B)
    USHF.L.U32 UR55, UR6, 0x1, URZ                      // UR55 = expected = die_sms * 2
    MOV R24, UR40                                       // R24 = step_zero_arr off
    pp_w811_wait_sz_prev:
    @P4 LDG.E.STRONG.GPU R26, [R24.U32+UR10+0x200]      // poll step_zero_arr[prev]
    ISETP.LT.U32.AND P0, PT, R26, UR55, P4              // P0 = (arrived < 2*die_sms)
    @P0 BRA.U.ANY pp_w811_wait_sz_prev                  // wait W15 + W8..11 release prev
    UIADD3 UR40, UPT, UPT, UR52, -0x2, URZ              // step - 2 (old counter slot)
    ULOP3.LUT UR40, UR40, 0xff, URZ, 0xc0, !UPT         // (step - 2) & 0xff
    USHF.L.U32 UR40, UR40, 0x2, URZ                     // old slot off (*4 B)
    MOV R24, UR40                                       // R24 = old slot off
    ULOP3.LUT UR40, UR25, UR18, URZ, 0xfc, !UPT         // my_rank | q
    ISETP.EQ.U32.AND P0, PT, RZ, UR40, P4               // P0 = (rank==0 && q==0 && lane0)
    @P0 STG.E.STRONG.GPU [R24.U32+UR10+0x200], RZ       // clear step_zero_arr[step-2]
    UIADD3 UR40, UPT, UPT, UR52, -0x1, URZ              // prev_step = step - 1
    ULOP3.LUT UR40, UR40, 0x1, URZ, 0xc0, !UPT          // prev_parity = (step-1) & 1
    UIMAD UR55, UR40, 0x30000, URZ                      // prev_parity * 0x30000
    UIADD3 UR55, UPT, UPT, UR55, 0x1000, URZ            // UR55 = ActSet[prev] (+0x1000)
    USHF.L.U32 UR40, UR18, 0x5, URZ                     // q * 32
    IADD3 R26, R17, UR40, RZ                            // tid_w811 = q*32 + lane
    MOV R27, UR25                                       // my_rank
    SHF.L.U32 R27, R27, 0x7, RZ                         // my_rank * 128 u128s
    IADD3 R26, R26, R27, RZ                             // idx = rank*128 + tid_w811
    USHF.L.U32 UR40, UR6, 0x7, URZ                      // stride = die_sms * 128 u128s
    pp_w811_zero_loop:
    ISETP.LT.U32.AND P0, PT, R26, 0x3000, PT            // idx < 0x3000 (192 KiB/16B)
    SHF.L.U32 R28, R26, 0x4, RZ                         // idx * 16 B
    IADD3 R28, R28, UR55, RZ                            // ActSet[prev] + idx*16
    IADD3 R26, R26, UR40, RZ                            // idx += die_sms * 128
    @P0 STG.E.128.STRONG.GPU [R28.U32+UR10], RZ         // zero 16 B in ActSet[prev]
    @P0 BRA.U.ANY pp_w811_zero_loop                     // next 16B stripe
    FENCE.VIEW.ASYNC.G                                  // fence global zero writes
    UMOV UR32, UR52                                     // UR32 = zeroed_step = step
    BRA.U pp_w811_after_zero                            // continue W8..11 dispatch

    // -----------------------------------------------------------------------------------------------------------------
    // STEP_END / DONE: 1-Atomic/CTA Intra-Die + Symmetric Cross-Die Argmax -> Winner-Die F8C12 Embed
    // -----------------------------------------------------------------------------------------------------------------
    pp_w811_step_end:
    // 124M-J: reduce 4 warps in SMEM -> 1 ATOMG.E.MAX.64/CTA (78 vs 312 atomics hammering 0x700!)
    MOV R32, UR26                                       // R32 = warp best_val
    MOV R33, UR27                                       // R33 = warp best_tok
    ULEA UR36, UR18, UR16, 0x3                          // UR36 = UR16 + q*8
    @P4 STS.64 [UR36+0x5e0], R32                        // save {val, tok} (+0x5e0)
    LDCU.64 UR26, c[0x3][0x240]                         // reset running best {-1e30f, 0}
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x080], RZ  // arrive w811_bar (mbar 16)
    MOV R25, UR30                                       // R25 = w811_bar phase bit
    pp_w811_se_bar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x080], R25 // wait all 4 warps' {val, tok}
    @!P0 BRA.U.ANY pp_w811_se_bar                       // spin until W8..11 arrive
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT   // flip w811_bar_phase
    UISETP.EQ.U32.AND UP2, UPT, UR47, 0x7, UPT          // UP2 = KIND_DONE (7)
    UISETP.EQ.U32.AND UP1, UPT, UR18, URZ, UPT          // UP1 = (q == 0) (W8 reduces)
    BRA.U !UP1, pp_w811_se_not_last                     // W9..11 wait argmax_done/exit
    @P5 SHF.L.U32 R24, R17, 0x3, RZ                     // lane * 8 B (lanes 0..3)
    @P5 LDS.64 R32, [R24+UR16+0x5e0]                    // load ln_red_smem[lane] (+0x5e0)
    SHFL.BFLY PT, R34, R32, 0x2, 0x1f                   // bfly best_val xor 2
    SHFL.BFLY PT, R35, R33, 0x2, 0x1f                   // bfly best_tok xor 2
    ISETP.LT.U32.AND P2, PT, R35, R33, PT               // tie: partner_tok < best_tok
    FSETP.EQ.FTZ.AND P2, PT, R34, R32, P2               // && partner_val == best_val
    FSETP.GT.FTZ.OR  P2, PT, R34, R32, P2               // || partner_val > best_val
    FSEL R32, R34, R32, P2                              // update best_val (d=2)
    SEL  R33, R35, R33, P2                              // update best_tok (d=2)
    SHFL.BFLY PT, R34, R32, 0x1, 0x1f                   // bfly best_val xor 1
    SHFL.BFLY PT, R35, R33, 0x1, 0x1f                   // bfly best_tok xor 1
    ISETP.LT.U32.AND P2, PT, R35, R33, PT               // tie: partner_tok < best_tok
    FSETP.EQ.FTZ.AND P2, PT, R34, R32, P2               // && partner_val == best_val
    FSETP.GT.FTZ.OR  P2, PT, R34, R32, P2               // || partner_val > best_val
    FSEL R32, R34, R32, P2                              // update best_val (d=1)
    SEL  R33, R35, R33, P2                              // update best_tok (d=1)
    LOP3.LUT R33, R33, 0xffffffff, RZ, 0x3c, !PT        // invert tok bits (~tok for max)
    SHF.R.S32.HI R34, RZ, 0x1f, R32                     // sign mask (0 or 0xffffffff)
    LOP3.LUT R34, R34, 0x80000000, RZ, 0xfc, !PT        // sortable float mask (flip bits)
    LOP3.LUT R32, R32, R34, RZ, 0x3c, !PT               // order-preserving u32(val)
    ULOP3.LUT UR35, UR52, 0x1, URZ, 0xc0, !UPT          // parity = step & 1
    USHF.L.U32 UR36, UR35, 0x3, URZ                     // UR36 = parity * 8 B (u64 off)
    USHF.L.U32 UR37, UR35, 0x2, URZ                     // UR37 = parity * 4 B (u32 off)
    MOV R30, UR36                                       // R30 = amx u64 off
    MOV R31, UR37                                       // R31 = amx_arr u32 off
    MOV R34, R33                                        // R34 = ~tok (low 32b of u64)
    MOV R35, R32                                        // R35 = key(val) (hi 32b of u64)
    MOV R25, 0x1                                        // inc = 1
    @P4 ATOMG.E.MAX.64.STRONG.GPU PT, R36, [R30.U32+UR10+0x700], R34 // 1 ATOMG.MAX/CTA -> die_amx
    @P4 ATOMG.E.ADD.STRONG.GPU PT, R36, [R31.U32+UR10+0x780], R25 // inc die_amx_arr (+0x780)
    @P4 IADD3 R36, R36, 0x1, RZ                         // new arrived count
    @P4 ISETP.EQ.U32.AND P0, PT, R36, UR6, P4           // P0 = (last CTA on die)
    @!P4 ISETP.NE.U32.AND P0, PT, RZ, RZ, PT            // clear P0 for lanes != 0
    VOTEU.ANY UP0, P0                                   // UP0 = am I last CTA on die?
    BRA.U UP0, pp_w811_last_cta                         // last CTA exchanges cross-die
    pp_w811_se_not_last:
    BRA.U UP2, pp_teardown                              // DONE -> teardown
    BRA.U pp_w811_se_wait_amx                           // non-last CTA polls argmax_done

    pp_w811_last_cta:
    @P4 LDG.E.64.STRONG.GPU R36, [R30.U32+UR10+0x700]   // load winning die {val, ~tok}
    @P4 ATOMG.E.MAX.64.STRONG.GPU PT, RZ, [R30.U32+UR10+0x680], R36 // MAX into own global_amx (+0x680)
    @P4 ATOMG.E.MAX.64.STRONG.GPU PT, RZ, [R30.U32+UR8+0x680],  R36 // MAX into peer global_amx (+0x680)
    @P4 ATOMG.E.ADD.STRONG.GPU PT, RZ, [R31.U32+UR10+0x800], R25 // inc own both_amx_arr (+0x800)
    @P4 ATOMG.E.ADD.STRONG.GPU PT, RZ, [R31.U32+UR8+0x800],  R25 // inc peer both_amx_arr (+0x800)
    pp_w811_wait_both:
    LDG.E.STRONG.GPU R34, [R31.U32+UR10+0x800]          // poll both_amx_arr
    ISETP.GE.U32.AND P0, PT, R34, 0x2, PT               // P0 = (both dies arrived >= 2)
    VOTEU.ANY UP1, P0                                   // broadcast ready flag
    BRA.U !UP1, pp_w811_wait_both                       // spin until peer die arrives
    LDG.E.64.STRONG.GPU R36, [R30.U32+UR10+0x680]       // load global winning u64
    LOP3.LUT R36, R36, 0xffffffff, RZ, 0x3c, !PT        // R36 = next_tok = ~~tok
    UISETP.EQ.U32.AND UP1, UPT, UR24, URZ, UPT          // UP1 = (side == 0) (Die 0 writes)
    BRA.U !UP1, pp_w811_skip_tok_wr                     // Die 1 skips out_tokens store
    LDCU.64 UR40, c[0x0][0x3e0]                         // out_tokens ptr
    USHF.L.U32 UR46, UR52, 0x2, URZ                     // step * 4 B
    MOV R27, UR46                                       // R27 = out_tokens[step] off
    FENCE.VIEW.ASYNC.G                                  // fence before out_tokens store
    @P4 STG.E.STRONG.GPU [R27.U32+UR40], R36            // write out_tokens[step]
    pp_w811_skip_tok_wr:
    BRA.U UP2, pp_w811_done_publish                     // DONE -> publish & teardown
    @P4 STG.E.64.STRONG.GPU [R30.U32+UR10+0x700], RZ    // clear own die_amx (+0x700)
    @P4 STG.E.64.STRONG.GPU [R30.U32+UR10+0x680], RZ    // clear own global_amx (+0x680)
    @P4 STG.E.STRONG.GPU    [R31.U32+UR10+0x780], RZ    // clear own die_amx_arr (+0x780)
    @P4 STG.E.STRONG.GPU    [R31.U32+UR10+0x800], RZ    // clear own both_amx_arr (+0x800)
    // 124M-D: publish own-die argmax_done=1 BEFORE cold F8C12 embed (W15 polls h_scaled/ln_part nonzero!)
    UIMAD UR55, UR53, 0x30000, URZ                      // parity * 0x30000
    UIADD3 UR55, UPT, UPT, UR55, 0x1000, URZ            // ActSet[step] (+0x1000)
    MOV R34, UR55                                       // R34 = argmax_done off
    MOV R35, 0x1                                        // flag = 1
    FENCE.VIEW.ASYNC.G                                  // fence clears before argmax_done
    @P4 STG.E.STRONG.GPU [R34.U32+UR10], R35            // publish argmax_done=1 early!
    UIADD3 UR40, UPT, UPT, UR52, 0x1, URZ               // UR40 = next_step = step + 1
    ULOP3.LUT UR41, UR40, 0x1, URZ, 0xc0, !UPT          // UR41 = next_parity
    R2UR UR38, R36                                      // UR38 = next_tok
    UISETP.GE.U32.AND UP1, UPT, UR38, 0x6230, UPT       // UP1 = (next_tok >= 25,136)
    UMOV UR58, URZ                                      // owner_die = 0
    @UP1 UMOV UR58, 0x1                                 // owner_die = 1 (Die 1 half)
    UISETP.EQ.U32.AND UP1, UPT, UR58, UR24, UPT         // UP1 = (owner_die == my_die)
    BRA.U !UP1, pp_w811_amx_ok                          // non-owner die skips embed
    BRA.U f8_emb_f8_decode                              // owner runs cold F8C12 embed
    f8_emb_ret:
    FENCE.VIEW.ASYNC.G                                  // fence embed writes to Die 0
    BRA.U pp_w811_amx_ok                                // signal prev ActSet release

    pp_w811_se_wait_amx:
    UIMAD UR55, UR53, 0x30000, URZ                      // parity * 0x30000
    UIADD3 UR55, UPT, UPT, UR55, 0x1000, URZ            // ActSet[step] (+0x1000)
    MOV R27, UR55                                       // R27 = argmax_done off
    pp_w811_amx_loop:
    @P4 LDG.E.STRONG.GPU R34, [R27.U32+UR10]            // poll argmax_done[step&1]
    ISETP.EQ.U32.AND P0, PT, R34, RZ, P4                // P0 = (argmax_done == 0)
    @P0 BRA.U.ANY pp_w811_amx_loop                      // spin until last CTA publishes
    pp_w811_amx_ok:
    ULOP3.LUT UR39, UR52, 0xff, URZ, 0xc0, !UPT         // step & 0xff
    USHF.L.U32 UR39, UR39, 0x2, URZ                     // step_zero_arr off (*4 B)
    MOV R26, UR39                                       // R26 = step_zero_arr off
    MOV R25, 0x1                                        // inc = 1
    @P3 REDG.E.ADD.STRONG.GPU [R26.U32+UR10+0x200], R25 // signal W8..11 done w/ ActSet
    BRA.U pp_tq_dequeue                                 // next TaskDesc

    pp_w811_done_publish:
    UIMAD UR55, UR53, 0x30000, URZ                      // parity * 0x30000
    UIADD3 UR55, UPT, UPT, UR55, 0x1000, URZ            // ActSet[step] (+0x1000)
    MOV R34, UR55                                       // R34 = argmax_done off
    MOV R35, 0x1                                        // flag = 1
    FENCE.VIEW.ASYNC.G                                  // fence before final publish
    @P4 STG.E.STRONG.GPU [R34.U32+UR10], R35            // publish argmax_done=1
    @P4 STG.E.STRONG.GPU [RZ.U32+UR10+0x100], R35       // publish all_done=1 (+0x100)
    BRA.U pp_teardown                                   // exit to teardown

    // =================================================================================================================
    // TEARDOWN: CTA/Cluster Sync, TMEM 512-col Dealloc, Cooperative ActSet[last] & Header Reset
    // =================================================================================================================
    pp_teardown:
    BAR.SYNC 0x0                                        // sync all 16 warps in CTA
    UCGABAR_ARV                                         // cluster barrier arrive (cl=2)
    UCGABAR_WAIT                                        // cluster barrier wait (cl=2)
    UISETP.EQ.U32.AND UP0, UPT, UR17, 0xc, UPT          // UP0 = (warp == 12)
    UMOV UR21, 0xffff0000                               // UR21 = ~0xffff col mask
    LDC.64 R20, c[0x3][0x238]                           // R20:21 = dealloc meta masks
    ISETP.EQ.U32.AND P0, PT, R16, 0x180, PT             // P0 = (tid == 384, W12 lane 0)
    @UP0 UTCATOMSWS.AND URZ, UR21                       // W12 frees all 512 TMEM cols
    @P0 ATOMS.AND RZ, [UR16-0x3ac], R20                 // clear TMEM col mask (-0x3ac)
    @P0 ATOMS.AND RZ, [UR16-0x3a8], R21                 // clear TMEM owner bit (-0x3a8)
    BAR.SYNC 0x0                                        // sync after TMEM dealloc
    CCTL.IVALL                                          // invalidate L1 cache
    ISETP.EQ.U32.AND P5, PT, R16, RZ, PT                // P5 = (tid == 0)
    MOV R22, 0x1                                        // inc = 1
    @P5 ATOMG.E.ADD.STRONG.GPU PT, RZ, [RZ.U32+UR10+0x180], R22 // arrive td_arr1 (+0x180)
    pp_td_wait1:
    @P5 LDG.E.STRONG.GPU R26, [RZ.U32+UR10+0x180]       // poll td_arr1 count
    ISETP.LT.U32.AND P0, PT, R26, UR6, P5               // P0 = (arrived < die_sms)
    @P0 BRA.U.ANY pp_td_wait1                           // wait all CTAs on die
    BAR.SYNC 0x0                                        // sync CTA before zeroing
    LDS R25, [UR16+0x594]                               // load my_rank (+0x594)
    ULOP3.LUT UR20, URZ, 0x1, UR0, 0x44, !UPT           // last_parity = (n_steps-1) & 1
    UIMAD UR20, UR20, 0x30000, URZ                      // last_parity * 0x30000
    UIADD3 UR20, UPT, UPT, UR20, 0x1000, URZ            // UR20 = ActSet[last] (+0x1000)
    SHF.L.U32 R25, R25, 0x9, RZ                         // my_rank * 512 u128s
    IADD3 R25, R25, R16, RZ                             // idx = rank*512 + tid
    USHF.L.U32 UR29, UR6, 0x9, URZ                      // stride = die_sms * 512 u128s
    pp_td_zero_last:
    ISETP.LT.U32.AND P0, PT, R25, 0x3000, PT            // idx < 0x3000 (192 KiB/16B)
    SHF.L.U32 R28, R25, 0x4, RZ                         // idx * 16 B
    IADD3 R28, R28, UR20, RZ                            // ActSet[last] + idx*16
    IADD3 R25, R25, UR29, RZ                            // idx += die_sms * 512
    @P0 STG.E.128.STRONG.GPU [R28.U32+UR10], RZ         // zero 16 B in ActSet[last]
    @P0 BRA.U.ANY pp_td_zero_last                       // next 16B stripe
    FENCE.VIEW.ASYNC.G                                  // fence ActSet[last] zeroing
    BAR.SYNC 0x0                                        // sync CTA before td_arr2
    @P5 ATOMG.E.ADD.STRONG.GPU PT, R23, [RZ.U32+UR10+0x1c0], R22 // arrive td_arr2 (+0x1c0)
    @P5 STS [UR16+0x5a0], R23                           // save arrival index (+0x5a0)
    BAR.SYNC 0x0                                        // broadcast arrival index
    LDS R24, [UR16+0x5a0]                               // load arrival index
    IADD3 R24, R24, 0x1, RZ                             // my_order = prev + 1
    ISETP.NE.U32.AND P0, PT, R24, UR6, PT               // P0 = (not last CTA on die)
    @P0 EXIT                                            // non-last CTAs exit now
    ISETP.LT.U32.AND P0, PT, R16, 0x88, PT              // P0 = (tid < 136 -> 2,176 B)
    SHF.L.U32 R26, R16, 0x4, RZ                         // byte off = tid * 16 B
    @P0 STG.E.128.STRONG.GPU [R26.U32+UR10], RZ         // clear persistent header +0x000
    FENCE.VIEW.ASYNC.G                                  // fence header reset
    EXIT;                                               // last CTA exits cleanly

    // =================================================================================================================
    // COLD SECTIONS (Placed After EXIT to Keep Hot Layer Loops Compact in SM100 I-Cache!)
    // =================================================================================================================
    // -----------------------------------------------------------------------------------------------------------------
    // COLD W0..7 DIRECT-TMEM LOSSLESS ESCAPE PATCHER (0 Skipped Escapes; Preserves RF_PIN & UP4!)
    //   Single-escape fast path patches 1 BF16 via LDTM/PRMT/STTM; multi-escape batches 32/iter w/ dirty bitmask.
    // -----------------------------------------------------------------------------------------------------------------
    f8_w07_patch_escapes_cold:
    FENCE.VIEW.ASYNC.T {S2 W5 R- B-}                    // flush STTM.x16 (wait W5)
    @P4 R2UR UR38, R28 {S13 Y W- R- B1}                 // e=0: bcast esc[0] (wait W1/B1)
    ULOP3.LUT UP0, URZ, UR38, 0x1, URZ, 0xc0, !UPT      // UP0 = is_hi16 (k12 & 1)
    USHF.R.U32.HI UR40, URZ, 0x4, UR38                  // k12 >> 4
    ULOP3.LUT UR40, UR40, 0x3c, URZ, 0xc0, !UPT         // isolate col high bits [5:2]
    USHF.R.U32.HI UR41, URZ, 0x1, UR38                  // k12 >> 1
    ULOP3.LUT UR33, UR41, 0x3, URZ, 0xc0, !UPT          // isolate col low bits [1:0]
    ULOP3.LUT UR40, UR40, UR33, URZ, 0xfc, !UPT         // UR40 = tmem_col (0..47)
    UIADD3 UR40, UPT, UPT, UR40, UR54, URZ              // UR40 = a_col + tmem_col
    ULOP3.LUT UR41, UR41, 0x1c, URZ, 0xc0, !UPT         // isolate lane bits [4:2]
    USHF.R.U32.HI UR33, URZ, 0xc, UR38                  // esc >> 12
    ULOP3.LUT UR33, UR33, 0x3, URZ, 0xc0, !UPT          // isolate lane low bits [1:0]
    ULOP3.LUT UR41, UR41, UR33, URZ, 0xfc, !UPT         // UR41 = target_lane (0..31)
    ISETP.EQ.U32.AND P0, PT, R17, UR41, PT              // P0 = (lane == target_lane)
    USHF.R.U32.HI UR33, URZ, 0x10, UR38                 // exact BF16 val (hi 16b)
    MOV R76, UR33                                       // R76 = exact BF16 val
    UMOV UR33, 0x3254                                   // PRMT sel lo16 overwrite
    @UP0 UMOV UR33, 0x5410                              // PRMT sel hi16 overwrite
    LDTM R75, tmem[UR40] {S1 W0 R- B5}                  // read TMEM col (wait W0/B5)
    UISETP.EQ.U32.AND UP0, UPT, UR36, 0x1, UPT          // UP0 = (esc_cnt == 1 fast path)
    @P0 PRMT R75, R75, UR33, R76 {S5 W- R- B0}          // patch exact BF16 (wait B0)
    STTM tmem[UR40], R75 {S2 W- R0 B-}                  // write patched TMEM col
    FENCE.VIEW.ASYNC.T {S3 W5 R- B0}                    // flush patch (wait W5/B0)
    BRA.U UP0, f8_w07_signal_af                         // 1 escape -> signal a_full!
    UMOV UR37, 0x1                                      // UR37 = batch idx i = 1
    f8_w07_esc_batch_setup:
    SHF.R.U32.HI R77, RZ, 0x4, R28.reuse {S2 W- R- B1}  // esc >> 4 (wait B1)
    SHF.R.U32.HI R73, RZ, 0x1, R28.reuse                // esc >> 1
    SHF.R.U32.HI R74, RZ, 0x6, R28.reuse                // esc >> 6
    SHF.L.U32    R75, R28.reuse, 0xb, RZ                // esc << 11 (is_hi16 bit)
    LOP3.LUT     R77, R77, 0x3c, RZ, 0xc0, !PT          // col bits [5:2]
    LOP3.LUT     R76, R73.reuse, 0x3, RZ, 0xc0, !PT     // col bits [1:0]
    LOP3.LUT     R73, R73, 0x1c, RZ, 0xc0, !PT          // lane bits [4:2]
    LOP3.LUT     R74, R74, 0xc0, RZ, 0xc0, !PT          // lane bits [1:0] << 6
    LOP3.LUT     R75, R75, 0x800, RZ, 0xc0, !PT         // is_hi16 bit (0x800)
    LOP3.LUT     R77, R77, R76, R75, 0xfe, !PT          // pack col[5:0] | is_hi16
    SHF.L.U32    R73, R73, 0x6, RZ                      // lane[4:2] << 6
    LOP3.LUT     R28, R28, 0xffff0000, RZ, 0xc0, !PT    // keep exact BF16 val (hi 16b)
    LOP3.LUT     R73, R73, R74, R77, 0xfe, !PT          // pack lane<<6 | col | hi16
    LOP3.LUT     R28, R28, R73, RZ, 0xfc, !PT           // R28 = {bf16_val, packed_meta}
    UIADD3 UR53, UPT, UPT, UR36, URZ, URZ               // UR53 = remaining esc_cnt
    UISETP.GT.U32.AND UP0, UPT, UR53, 0x20, UPT         // UP0 = (rem > 32)
    @UP0 UMOV UR53, 0x20                                // clamp batch_n = 32
    UMOV UR48, URZ                                      // UR48 = dirty_col_lo (0..31)
    UMOV UR49, URZ                                      // UR49 = dirty_col_hi (32..47)
    MOV R73, UR37                                       // R73 = next idx (i)
    SHFL.IDX PT, R74, R28, R73, 0x1f {S2 W1 R- B-}      // fetch esc[i] via SHFL.IDX (W1)
    R2UR UR38, R74 {S13 Y W- R- B1}                     // UR38 = esc[i] (wait B1)

    f8_w07_esc_inner_loop:
    UIADD3 UR37, UPT, UPT, UR37, 0x1, URZ               // ++i
    UISETP.LT.U32.AND UP5, UPT, UR37, UR53, UPT         // UP5 = (i < batch_n)
    ULOP3.LUT UR40, UR38, 0x3f, URZ, 0xc0, !UPT         // UR40 = tmem_col (0..47)
    USHF.R.U32.HI UR41, URZ, 0x6, UR38                  // meta >> 6
    ULOP3.LUT UR41, UR41, 0x1f, URZ, 0xc0, !UPT         // UR41 = target_lane (0..31)
    ULOP3.LUT UP0, URZ, UR38, 0x800, URZ, 0xc0, !UPT    // UP0 = is_hi16 (bit 11)
    USHF.R.U32.HI UR33, URZ, 0x10, UR38                 // exact BF16 val (hi 16b)
    MOV R73, UR37                                       // R73 = next idx (i)
    UISETP.GE.U32.AND UP1, UPT, UR40, 0x20, UPT         // UP1 = (tmem_col >= 32)
    UBMSK.W UR39, UR40, 0x1                             // col_bit = 1 << (col & 31)
    USEL UR50, UR49, UR48, UP1                          // select dirty_lo/hi word
    ULOP3.LUT UP6, URZ, UR50, UR39, URZ, 0xc0, !UPT     // UP6 = col already dirty?
    UIADD3 UR40, UPT, UPT, UR40, UR54, URZ              // UR40 = a_col + tmem_col
    ISETP.EQ.U32.AND P0, PT, R17, UR41, PT              // P0 = (lane == target_lane)
    MOV R76, UR33                                       // R76 = exact BF16 val
    UMOV UR33, 0x3254                                   // PRMT sel lo16 overwrite
    @UP0 UMOV UR33, 0x5410                              // PRMT sel hi16 overwrite
    SHFL.IDX PT, R74, R28, R73, 0x1f {S2 W1 R- B-}      // prefetch next esc[i] (W1)
    BRA.U !UP6, f8_w07_esc_no_fence                     // skip fence if col clean
    FENCE.VIEW.ASYNC.T {S2 W5 R- B-}                    // fence dirty col before LDTM
    UMOV UR48, URZ                                      // clear dirty_col_lo
    UMOV UR49, URZ                                      // clear dirty_col_hi
    f8_w07_esc_no_fence:
    LDTM R75, tmem[UR40] {S1 W0 R- B0,5}                // read TMEM col (wait B0,5)
    @!UP1 ULOP3.LUT UR48, UR48, UR39, URZ, 0xfc, !UPT   // mark col dirty in UR48
    @UP1  ULOP3.LUT UR49, UR49, UR39, URZ, 0xfc, !UPT   // mark col dirty in UR49
    R2UR UR38, R74 {S2 W- R- B1}                        // UR38 = next esc (wait B1)
    @P0 PRMT R75, R75, UR33, R76 {S5 W- R- B0}          // patch exact BF16 (wait B0)
    STTM tmem[UR40], R75 {S1 W- R0 B-}                  // write patched TMEM col
    BRA.U UP5, f8_w07_esc_inner_loop                    // next escape in batch
    FENCE.VIEW.ASYNC.T {S2 W5 R- B0}                    // flush batch STTM (wait W5/B0)
    UISETP.LE.U32.AND UP0, UPT, UR36, 0x20, UPT         // UP0 = (rem <= 32 done)
    BRA.U UP0, f8_w07_signal_af                         // all escapes patched -> signal
    UIADD3 UR36, UPT, UPT, UR36, -0x20, URZ             // rem -= 32
    UIADD3 UR35, UPT, UPT, UR35, 0x20, URZ              // esc_off += 32
    IADD3 R30, R17.reuse, UR35, RZ                      // esc_off + lane
    ISETP.LT.U32.AND P0, PT, R17, UR36, PT              // P0 = (lane < rem)
    IMAD.WIDE.U32 R30, R30, 0x4, R122                   // &esc_pool_own[esc_off + lane]
    @P0 LDG.E R28, desc[UR42][R30.64] {S1 W1 R- B-}     // load next 32 escapes (W1)
    UMOV UR37, URZ                                      // reset i = 0
    BRA.U f8_w07_esc_batch_setup                        // decode next 32-escape batch


    // -----------------------------------------------------------------------------------------------------------------
    // COLD W8..11 3x UNROLLED F8C12 EMBEDDING LOOKUP (Winner Die -> Die 0 ActSet[next&1])
    //   Hoists 6x LDG.E.128 (wpe + ln_1_w[0]) behind 1-RTT 6x LDG.E.64 wte decode + 1-pass escape patch,
    //   then writes h_scaled (+0x0f000) & ln_part (+0x0100) BEFORE h_buf (+0x02000) in 3 unrolled 256-elem blocks.
    // -----------------------------------------------------------------------------------------------------------------
    f8_emb_f8_decode:
    // 124M-K: hoist 6x LDG.E.128 (wpe + ln_1_w[0]) to overlap full F8C12 decode RTT!
    LDCU.64 UR36, c[0x0][0x3b0]                         // UR36:37 = aux base ptr
    LDCU UR58, c[0x0][0x3f4]                            // base pos
    UIADD3 UR58, UPT, UPT, UR58, UR40, URZ              // next_pos = pos + next_step
    LDS R28, [UR16+0x4e8]                               // aux_offs[10] = wpe
    LDS R29, [UR16+0x4f0]                               // aux_offs[12] = ln_w_all
    UIMAD UR58, UR58, 0x600, URZ                        // next_pos * 0x600 (768 BF16)
    IADD3 R28, R28, UR58, RZ                            // wpe[next_pos] base off
    SHF.L.U32 R24, R17, 0x4, RZ                         // R24 = lane * 16 B (8 BF16)
    IADD3 R28, R28, R24, RZ                             // wpe[next_pos] + lane*16
    IADD3 R29, R29, R24, RZ                             // ln_1_w[0] + lane*16
    LDG.E.128 R72, [R28.U32+UR36]                       // hoist wpe seg0 (elems 0..255)
    LDG.E.128 R76, [R28.U32+UR36+0x200]                 // hoist wpe seg1 (256..511)
    LDG.E.128 R80, [R28.U32+UR36+0x400]                 // hoist wpe seg2 (512..767)
    LDG.E.128 R84, [R29.U32+UR36]                       // hoist ln_1_w seg0 (0..255)
    LDG.E.128 R88, [R29.U32+UR36+0x200]                 // hoist ln_1_w seg1 (256..511)
    LDG.E.128 R92, [R29.U32+UR36+0x400]                 // hoist ln_1_w seg2 (512..767)
    USHF.L.U32 UR50, UR24, 0x3, URZ                     // side * 8 B (hoisted for LDCU)
    UIMAD UR45, UR24, -0x6230, UR38                     // local_tok = tok - side*25136
    USHF.R.U32.HI UR46, URZ, 0x4, UR45                  // UR46 = tile = local_tok >> 4
    ULOP3.LUT UR45, UR45, 0xf, URZ, 0xc0, !UPT          // UR45 = row = local_tok & 15
    USHF.R.U32.HI UR56, URZ, 0x2, UR45                  // UR56 = wq = row >> 2 (0..3)
    ULOP3.LUT UR57, UR45, 0x3, URZ, 0xc0, !UPT          // UR57 = r4 = row & 3 (0..3)
    LDCU.64 UR38, c[0x0][UR50+0x3a0]                    // UR38:39 = em_own
    LDCU.64 UR48, c[0x0][UR50+0x390]                    // UR48:49 = lm_own
    UIMAD.WIDE.U32 UR48, UR46, 0x4800, UR48             // UR48:49 = &lm_own[tile]
    UIMAD UR37, UR4, 0x240, URZ                         // lm_stage_base = half_l * 576
    UIADD3 UR36, UPT, UPT, UR37, UR5, URZ               // total_stages_own
    UIMAD.WIDE.U32 UR50, UR36, 0x20, UR38               // UR50:51 = esc_pool_own
    UIADD3 UR36, UPT, UPT, UR37, UR46, URZ              // lm_stage_idx = base + tile
    USHF.L.U32 UR36, UR36, 0x5, URZ                     // lm_stage_idx * 32 B
    ULEA UR36, UR56, UR36, 0x3                          // + wq * 8 B
    MOV R24, UR36                                       // R24 = meta byte off
    IADD3 R24, P0, PT, R24, UR38, RZ                    // meta ptr lo
    IADD3.X R25, PT, PT, RZ, UR39, RZ, P0, !PT          // R24:25 = &em_own[stage][wq]
    LDG.E.64 R24, [R24.64]                              // load {esc_off, hb|esc_cnt}
    R2UR UR60, R24                                      // UR60 = esc_off
    R2UR UR61, R25                                      // UR61 = (hb<<24) | esc_cnt
    USHF.R.U32.HI UR38, URZ, 0x18, UR61                 // extract hb byte
    UIMAD UR38, UR38, 0x01010101, URZ                   // UR38 = hb4 replicated
    USHF.L.U32 UR58, UR56, 0x5, URZ                     // UR58 = wq * 32
    // 124M-F: Unrolled 6x LDG.E.64 burst (1 RTT, 0 loop! blk=k only adds +k*0x1800 to low/nib ptrs!).
    LOP3.LUT R35, R17, 0x10, RZ, 0xc0, !PT              // isolate bit 4 of lane
    SHF.R.U32.HI R35, RZ, 0x4, R35                      // R35 = wrel = (lane>>4) & 1
    LOP3.LUT R37, R17, 0x8, RZ, 0xc0, !PT               // isolate bit 3 of lane
    SHF.R.U32.HI R37, RZ, 0x3, R37                      // R37 = half = (lane>>3) & 1
    LOP3.LUT R36, R17, 0x7, RZ, 0xc0, !PT               // R36 = j = lane & 7
    SHF.L.U32 R38, R36, 0x2, RZ                         // j * 4
    IADD3 R39, R38, UR58, RZ                            // 32*wq + 4*j
    IADD3 R39, R39, UR57, RZ                            // R39 = tmem_lane = 32*wq+4*j+r4
    SHF.L.U32 R41, R39, 0x5, RZ                         // tmem_lane * 32 B
    SHF.L.U32 R43, R35, 0x4, RZ                         // wrel * 16 B
    SHF.L.U32 R44, R37, 0x3, RZ                         // half * 8 B
    IADD3 R41, R41, R43, RZ                             // tmem_lane*32 + wrel*16
    IADD3 R41, R41, R44, RZ                             // R41 = low_off(k=0)
    SHF.L.U32 R45, R39, 0x4, RZ                         // tmem_lane * 16 B
    SHF.L.U32 R46, R35, 0x3, RZ                         // wrel * 8 B
    IADD3 R45, R45, R46, RZ                             // tmem_lane*16 + wrel*8
    IADD3 R45, R45, 0x1000, RZ                          // R45 = nib_off(k=0) (+0x1000)
    IADD3 R64, P0, PT, R41, UR48, RZ                    // k=0 low ptr lo
    IADD3.X R65, PT, PT, RZ, UR49, RZ, P0, !PT          // R64:65 = wte k=0 low ptr
    IADD3 R66, P0, PT, R45, UR48, RZ                    // k=0 nib ptr lo
    IADD3.X R67, PT, PT, RZ, UR49, RZ, P0, !PT          // R66:67 = wte k=0 nib ptr
    LDG.E.64 R40, [R64.64]                              // load wte b0 low (64b)
    LDG.E.64 R42, [R66.64]                              // load wte b0 nib (64b)
    LDG.E.64 R54, [R64.64+0x1800]                       // load wte b1 low (+0x1800)
    LDG.E.64 R56, [R66.64+0x1800]                       // load wte b1 nib (+0x1800)
    LDG.E.64 R58, [R64.64+0x3000]                       // load wte b2 low (+0x3000)
    LDG.E.64 R60, [R66.64+0x3000]                       // load wte b2 nib (+0x3000)
    ISETP.NE.U32.AND P3, PT, R37, RZ, PT                // P3 = (half != 0) (hi nibs)
    MOV R52, UR38                                       // R52 = hb4
    SHF.L.U32 R38, R17, 0x4, RZ                         // R38 = lane * 16 B (smem dst)
    SHF.R.W.U32 R48, R42, 0x4, R42                      // b0 shift odd nib lo >>4
    SHF.R.W.U32 R49, R43, 0x4, R43                      // b0 shift odd nib hi >>4
    SEL R50, R48, R42, P3                               // b0 pick even/odd nib lo
    SEL R51, R49, R43, P3                               // b0 pick even/odd nib hi
    LOP3.LUT R50, R50, 0x87878787, RZ, 0xc0, !PT        // b0 mask nib lo (0x87)
    LOP3.LUT R51, R51, 0x87878787, RZ, 0xc0, !PT        // b0 mask nib hi (0x87)
    IADD3 R50, R50, R52, RZ                             // b0 nib lo += hb4
    IADD3 R51, R51, R52, RZ                             // b0 nib hi += hb4
    PRMT R44, R40.reuse, 0x5140, R50.reuse              // b0 pack BF16x2 [0:1]
    PRMT R45, R40, 0x7362, R50                          // b0 pack BF16x2 [2:3]
    PRMT R46, R41.reuse, 0x5140, R51.reuse              // b0 pack BF16x2 [4:5]
    PRMT R47, R41, 0x7362, R51                          // b0 pack BF16x2 [6:7]
    STS.128 [R38+UR16+0x0600], R44                      // store wte b0 -> SMEM +0x0600
    SHF.R.W.U32 R48, R56, 0x4, R56                      // b1 shift odd nib lo >>4
    SHF.R.W.U32 R49, R57, 0x4, R57                      // b1 shift odd nib hi >>4
    SEL R50, R48, R56, P3                               // b1 pick even/odd nib lo
    SEL R51, R49, R57, P3                               // b1 pick even/odd nib hi
    LOP3.LUT R50, R50, 0x87878787, RZ, 0xc0, !PT        // b1 mask nib lo (0x87)
    LOP3.LUT R51, R51, 0x87878787, RZ, 0xc0, !PT        // b1 mask nib hi (0x87)
    IADD3 R50, R50, R52, RZ                             // b1 nib lo += hb4
    IADD3 R51, R51, R52, RZ                             // b1 nib hi += hb4
    PRMT R44, R54.reuse, 0x5140, R50.reuse              // b1 pack BF16x2 [0:1]
    PRMT R45, R54, 0x7362, R50                          // b1 pack BF16x2 [2:3]
    PRMT R46, R55.reuse, 0x5140, R51.reuse              // b1 pack BF16x2 [4:5]
    PRMT R47, R55, 0x7362, R51                          // b1 pack BF16x2 [6:7]
    STS.128 [R38+UR16+0x0800], R44                      // store wte b1 -> SMEM +0x0800
    SHF.R.W.U32 R48, R60, 0x4, R60                      // b2 shift odd nib lo >>4
    SHF.R.W.U32 R49, R61, 0x4, R61                      // b2 shift odd nib hi >>4
    SEL R50, R48, R60, P3                               // b2 pick even/odd nib lo
    SEL R51, R49, R61, P3                               // b2 pick even/odd nib hi
    LOP3.LUT R50, R50, 0x87878787, RZ, 0xc0, !PT        // b2 mask nib lo (0x87)
    LOP3.LUT R51, R51, 0x87878787, RZ, 0xc0, !PT        // b2 mask nib hi (0x87)
    IADD3 R50, R50, R52, RZ                             // b2 nib lo += hb4
    IADD3 R51, R51, R52, RZ                             // b2 nib hi += hb4
    PRMT R44, R58.reuse, 0x5140, R50.reuse              // b2 pack BF16x2 [0:1]
    PRMT R45, R58, 0x7362, R50                          // b2 pack BF16x2 [2:3]
    PRMT R46, R59.reuse, 0x5140, R51.reuse              // b2 pack BF16x2 [4:5]
    PRMT R47, R59, 0x7362, R51                          // b2 pack BF16x2 [6:7]
    STS.128 [R38+UR16+0x0a00], R44                      // store wte b2 -> SMEM +0x0a00
    // 1-pass 32-lane escape patch into smem +0x0600 (ZERO skipped escapes!).
    ULOP3.LUT UR37, UR61, 0xffffff, URZ, 0xc0, !UPT     // UR37 = esc_cnt (low 24b)
    UIADD3 UR38, UPT, UPT, UR16, 0x0600, URZ            // UR38 = wte SMEM base (+0x0600)
    MOV R33, R17                                        // R33 = esc idx = lane
    f8_emb_esc_loop:
    ISETP.LT.U32.AND P0, PT, R33, UR37, PT              // P0 = (idx < esc_cnt)
    VOTEU.ANY UP1, P0                                   // UP1 = any lane has escape
    BRA.U !UP1, f8_emb_esc_done                         // all escapes patched
    IADD3 R34, R33, UR60, RZ                            // esc_pool idx = esc_off + idx
    MOV R64, UR50                                       // esc_pool lo
    MOV R65, UR51                                       // esc_pool hi
    IMAD.WIDE.U32 R64, R34, 0x4, R64                    // R64:65 = &esc_pool[idx]
    @P0 LDG.E R35, [R64.64]                             // load escape entry (32b)
    SHF.R.U32.HI R36, RZ, 0xc, R35                      // entry >> 12
    LOP3.LUT R36, R36, 0x3, RZ, 0xc0, !PT               // row4 = (entry>>12) & 3
    ISETP.EQ.U32.AND P2, PT, R36, UR57, P0              // P2 = (row4 == my r4)
    LOP3.LUT R37, R35, 0xfff, RZ, 0xc0, !PT             // elem idx (low 12b)
    SHF.R.U32.HI R38, RZ, 0x10, R35                     // exact BF16 val (hi 16b)
    SHF.L.U32 R37, R37, 0x1, RZ                         // byte off = elem * 2
    IADD3 R37, R37, UR38, RZ                            // wte SMEM dst + byte off
    @P2 STS.U16 [R37], R38                              // patch exact BF16 in SMEM
    IADD3 R33, R33, 0x20, RZ                            // idx += 32
    BRA.U f8_emb_esc_loop                               // next 32 escapes
    f8_emb_esc_done:
    // Restore P3/P5 invariants for W8..11.
    ISETP.EQ.U32.AND P3, PT, RZ, UR18, P4               // restore P3 = (q==0 && lane0)
    ISETP.LT.U32.AND P5, PT, R17, 0x4, PT               // restore P5 = (lane < 4)
    // Recompute next_step, next_parity, Die 0 ActSet dst, aux, wpe, ln_1_w[0].
    UIADD3 UR40, UPT, UPT, UR52, 0x1, URZ               // UR40 = next_step = step + 1
    ULOP3.LUT UR41, UR40, 0x1, URZ, 0xc0, !UPT          // UR41 = next_parity
    UISETP.EQ.U32.AND UP1, UPT, UR24, URZ, UPT          // UP1 = (side == 0) (Die 0 own)
    USEL UR36, UR10, UR8, UP1                           // Die 0 ActSet base lo
    USEL UR37, UR11, UR9, UP1                           // Die 0 ActSet base hi
    UIMAD UR54, UR41, 0x30000, URZ                      // next_parity * 0x30000
    UIADD3 UR54, UPT, UPT, UR54, 0x1000, URZ            // UR54 = ActSet[next] (+0x1000)
    UIADD3 UR55, UPT, UPT, UR54, 0x02000, URZ           // UR55 = h_buf[0] (+0x02000)
    UIADD3 UR59, UPT, UPT, UR54, 0x0f000, URZ           // UR59 = h_scaled[0] (+0x0f000)
    // 124M-K: 3 unrolled embed blocks; write h_scaled & ln_part BEFORE h_buf!
    SHF.L.U32 R28, R17, 0x4, RZ                         // R28 = lane * 16 B (wte off)
    IADD3 R39, R28, UR59, RZ                            // R39 = h_scaled dst off (k=0)
    SHF.L.U32 R37, R17, 0x5, RZ                         // lane * 32 B (FP32x8)
    IADD3 R37, R37, UR55, RZ                            // R37 = h_buf dst off (k=0)
    SHF.R.U32.HI R38, RZ, 0x1, R17                      // lane >> 1 (pair id)
    SHF.L.U32 R38, R38, 0x3, RZ                         // (lane >> 1) * 8 B
    IADD3 R38, R38, UR54, RZ                            // R38 = ln_part dst off (k=0)
    LOP3.LUT R35, R17, 0x1, RZ, 0xc0, !PT               // lane & 1
    ISETP.EQ.U32.AND P6, PT, R35, RZ, PT                // P6 = ((lane & 1) == 0)
    // ---- unrolled embed block k=0 (elems 0..255) ----
    LDS.128 R40, [R28+UR16+0x600]                       // emb k=0: load wte seg0 (8 BF16)
    LOP3.LUT R49, R40, 0xffff0000, RZ, 0xc0, !PT        // wte[1] BF16 -> FP32
    SHF.L.U32 R48, R40, 0x10, RZ                        // wte[0] BF16 -> FP32
    LOP3.LUT R35, R72, 0xffff0000, RZ, 0xc0, !PT        // wpe[1] BF16 -> FP32
    SHF.L.U32 R34, R72, 0x10, RZ                        // wpe[0] BF16 -> FP32
    FADD.FTZ R48, R48, R34                              // h[0] = wte + wpe
    FADD.FTZ R49, R49, R35                              // h[1] = wte + wpe
    LOP3.LUT R51, R41, 0xffff0000, RZ, 0xc0, !PT        // wte[3] BF16 -> FP32
    SHF.L.U32 R50, R41, 0x10, RZ                        // wte[2] BF16 -> FP32
    LOP3.LUT R35, R73, 0xffff0000, RZ, 0xc0, !PT        // wpe[3] BF16 -> FP32
    SHF.L.U32 R34, R73, 0x10, RZ                        // wpe[2] BF16 -> FP32
    FADD.FTZ R50, R50, R34                              // h[2] = wte + wpe
    FADD.FTZ R51, R51, R35                              // h[3] = wte + wpe
    LOP3.LUT R53, R42, 0xffff0000, RZ, 0xc0, !PT        // wte[5] BF16 -> FP32
    SHF.L.U32 R52, R42, 0x10, RZ                        // wte[4] BF16 -> FP32
    LOP3.LUT R35, R74, 0xffff0000, RZ, 0xc0, !PT        // wpe[5] BF16 -> FP32
    SHF.L.U32 R34, R74, 0x10, RZ                        // wpe[4] BF16 -> FP32
    FADD.FTZ R52, R52, R34                              // h[4] = wte + wpe
    FADD.FTZ R53, R53, R35                              // h[5] = wte + wpe
    LOP3.LUT R55, R43, 0xffff0000, RZ, 0xc0, !PT        // wte[7] BF16 -> FP32
    SHF.L.U32 R54, R43, 0x10, RZ                        // wte[6] BF16 -> FP32
    LOP3.LUT R35, R75, 0xffff0000, RZ, 0xc0, !PT        // wpe[7] BF16 -> FP32
    SHF.L.U32 R34, R75, 0x10, RZ                        // wpe[6] BF16 -> FP32
    FADD.FTZ R54, R54, R34                              // h[6] = wte + wpe
    FADD.FTZ R55, R55, R35                              // h[7] = wte + wpe
    LOP3.LUT R35, R84, 0xffff0000, RZ, 0xc0, !PT        // ln1_w[1] BF16 -> FP32
    SHF.L.U32 R34, R84, 0x10, RZ                        // ln1_w[0] BF16 -> FP32
    FMUL.FTZ R34, R48, R34                              // hs[0] = h * ln1_w
    FMUL.FTZ R35, R49, R35                              // hs[1] = h * ln1_w
    F2FP.BF16.F32.PACK_AB R68, R35, R34                 // pack hs[0:1] BF16x2
    LOP3.LUT R35, R85, 0xffff0000, RZ, 0xc0, !PT        // ln1_w[3] BF16 -> FP32
    SHF.L.U32 R34, R85, 0x10, RZ                        // ln1_w[2] BF16 -> FP32
    FMUL.FTZ R34, R50, R34                              // hs[2] = h * ln1_w
    FMUL.FTZ R35, R51, R35                              // hs[3] = h * ln1_w
    F2FP.BF16.F32.PACK_AB R69, R35, R34                 // pack hs[2:3] BF16x2
    LOP3.LUT R35, R86, 0xffff0000, RZ, 0xc0, !PT        // ln1_w[5] BF16 -> FP32
    SHF.L.U32 R34, R86, 0x10, RZ                        // ln1_w[4] BF16 -> FP32
    FMUL.FTZ R34, R52, R34                              // hs[4] = h * ln1_w
    FMUL.FTZ R35, R53, R35                              // hs[5] = h * ln1_w
    F2FP.BF16.F32.PACK_AB R70, R35, R34                 // pack hs[4:5] BF16x2
    LOP3.LUT R35, R87, 0xffff0000, RZ, 0xc0, !PT        // ln1_w[7] BF16 -> FP32
    SHF.L.U32 R34, R87, 0x10, RZ                        // ln1_w[6] BF16 -> FP32
    FMUL.FTZ R34, R54, R34                              // hs[6] = h * ln1_w
    FMUL.FTZ R35, R55, R35                              // hs[7] = h * ln1_w
    F2FP.BF16.F32.PACK_AB R71, R35, R34                 // pack hs[6:7] BF16x2
    HSET2.BF16_V2.EQ.AND R35, R68, RZ.H0_H0, PT         // detect +0.0 BF16 in R68
    LOP3.LUT R68, R68, 0x80008000, R35, 0xf8, !PT       // map +0.0 -> -0.0 in R68
    HSET2.BF16_V2.EQ.AND R35, R69, RZ.H0_H0, PT         // detect +0.0 BF16 in R69
    LOP3.LUT R69, R69, 0x80008000, R35, 0xf8, !PT       // map +0.0 -> -0.0 in R69
    HSET2.BF16_V2.EQ.AND R35, R70, RZ.H0_H0, PT         // detect +0.0 BF16 in R70
    LOP3.LUT R70, R70, 0x80008000, R35, 0xf8, !PT       // map +0.0 -> -0.0 in R70
    HSET2.BF16_V2.EQ.AND R35, R71, RZ.H0_H0, PT         // detect +0.0 BF16 in R71
    LOP3.LUT R71, R71, 0x80008000, R35, 0xf8, !PT       // map +0.0 -> -0.0 in R71
    STG.E.128.STRONG.GPU [R39.U32+UR36], R68            // store h_scaled seg0 (8 BF16)
    FADD.FTZ R40, R48, R49                              // s1 = h[0] + h[1]
    FADD.FTZ R41, R50, R51                              // s1b = h[2] + h[3]
    FADD.FTZ R40, R40, R41                              // s1 += s1b (0..3)
    FADD.FTZ R41, R52, R53                              // s1c = h[4] + h[5]
    FADD.FTZ R42, R54, R55                              // s1d = h[6] + h[7]
    FADD.FTZ R41, R41, R42                              // s1c += s1d (4..7)
    FADD.FTZ R40, R40, R41                              // s1 = sum(h[0..7])
    FMUL.FTZ R41, R48, R48                              // s2 = h[0]^2
    FFMA.FTZ R41, R49, R49, R41                         // s2 += h[1]^2
    FFMA.FTZ R41, R50, R50, R41                         // s2 += h[2]^2
    FFMA.FTZ R41, R51, R51, R41                         // s2 += h[3]^2
    FFMA.FTZ R41, R52, R52, R41                         // s2 += h[4]^2
    FFMA.FTZ R41, R53, R53, R41                         // s2 += h[5]^2
    FFMA.FTZ R41, R54, R54, R41                         // s2 += h[6]^2
    FFMA.FTZ R41, R55, R55, R41                         // s2 += h[7]^2
    SHFL.DOWN PT, R42, R40, 0x1, 0x1f                   // s1 shuffle down 1 (pair)
    SHFL.DOWN PT, R43, R41, 0x1, 0x1f                   // s2 shuffle down 1 (pair)
    FADD.FTZ R40, R40, R42                              // s1 pair sum (even lane)
    FADD.FTZ R41, R41, R43                              // s2 pair sum (even lane)
    FADD2.FTZ.RM R40, R40.F32x2.HI_LO, -0.0             // canon +0.0f -> -0.0f ({s1,s2})
    @P6 STG.E.64.STRONG.GPU [R38.U32+UR36+0x100], R40   // store ln_part[0] k=0 (even)
    FADD2.FTZ.RM R48, R48.F32x2.HI_LO, -0.0             // canon +0.0f -> -0.0f (h[0:1])
    FADD2.FTZ.RM R50, R50.F32x2.HI_LO, -0.0             // canon +0.0f -> -0.0f (h[2:3])
    FADD2.FTZ.RM R52, R52.F32x2.HI_LO, -0.0             // canon +0.0f -> -0.0f (h[4:5])
    FADD2.FTZ.RM R54, R54.F32x2.HI_LO, -0.0             // canon +0.0f -> -0.0f (h[6:7])
    STG.E.128.STRONG.GPU [R37.U32+UR36], R48            // store h_buf[0] k=0 lo
    STG.E.128.STRONG.GPU [R37.U32+UR36+0x10], R52       // store h_buf[0] k=0 hi (+0x10)
    // ---- unrolled embed block k=1 (elems 256..511) ----
    LDS.128 R40, [R28+UR16+0x800]                       // emb k=1: load wte seg1 (8 BF16)
    LOP3.LUT R49, R40, 0xffff0000, RZ, 0xc0, !PT        // wte[1] BF16 -> FP32
    SHF.L.U32 R48, R40, 0x10, RZ                        // wte[0] BF16 -> FP32
    LOP3.LUT R35, R76, 0xffff0000, RZ, 0xc0, !PT        // wpe[1] BF16 -> FP32
    SHF.L.U32 R34, R76, 0x10, RZ                        // wpe[0] BF16 -> FP32
    FADD.FTZ R48, R48, R34                              // h[0] = wte + wpe
    FADD.FTZ R49, R49, R35                              // h[1] = wte + wpe
    LOP3.LUT R51, R41, 0xffff0000, RZ, 0xc0, !PT        // wte[3] BF16 -> FP32
    SHF.L.U32 R50, R41, 0x10, RZ                        // wte[2] BF16 -> FP32
    LOP3.LUT R35, R77, 0xffff0000, RZ, 0xc0, !PT        // wpe[3] BF16 -> FP32
    SHF.L.U32 R34, R77, 0x10, RZ                        // wpe[2] BF16 -> FP32
    FADD.FTZ R50, R50, R34                              // h[2] = wte + wpe
    FADD.FTZ R51, R51, R35                              // h[3] = wte + wpe
    LOP3.LUT R53, R42, 0xffff0000, RZ, 0xc0, !PT        // wte[5] BF16 -> FP32
    SHF.L.U32 R52, R42, 0x10, RZ                        // wte[4] BF16 -> FP32
    LOP3.LUT R35, R78, 0xffff0000, RZ, 0xc0, !PT        // wpe[5] BF16 -> FP32
    SHF.L.U32 R34, R78, 0x10, RZ                        // wpe[4] BF16 -> FP32
    FADD.FTZ R52, R52, R34                              // h[4] = wte + wpe
    FADD.FTZ R53, R53, R35                              // h[5] = wte + wpe
    LOP3.LUT R55, R43, 0xffff0000, RZ, 0xc0, !PT        // wte[7] BF16 -> FP32
    SHF.L.U32 R54, R43, 0x10, RZ                        // wte[6] BF16 -> FP32
    LOP3.LUT R35, R79, 0xffff0000, RZ, 0xc0, !PT        // wpe[7] BF16 -> FP32
    SHF.L.U32 R34, R79, 0x10, RZ                        // wpe[6] BF16 -> FP32
    FADD.FTZ R54, R54, R34                              // h[6] = wte + wpe
    FADD.FTZ R55, R55, R35                              // h[7] = wte + wpe
    LOP3.LUT R35, R88, 0xffff0000, RZ, 0xc0, !PT        // ln1_w[1] BF16 -> FP32
    SHF.L.U32 R34, R88, 0x10, RZ                        // ln1_w[0] BF16 -> FP32
    FMUL.FTZ R34, R48, R34                              // hs[0] = h * ln1_w
    FMUL.FTZ R35, R49, R35                              // hs[1] = h * ln1_w
    F2FP.BF16.F32.PACK_AB R68, R35, R34                 // pack hs[0:1] BF16x2
    LOP3.LUT R35, R89, 0xffff0000, RZ, 0xc0, !PT        // ln1_w[3] BF16 -> FP32
    SHF.L.U32 R34, R89, 0x10, RZ                        // ln1_w[2] BF16 -> FP32
    FMUL.FTZ R34, R50, R34                              // hs[2] = h * ln1_w
    FMUL.FTZ R35, R51, R35                              // hs[3] = h * ln1_w
    F2FP.BF16.F32.PACK_AB R69, R35, R34                 // pack hs[2:3] BF16x2
    LOP3.LUT R35, R90, 0xffff0000, RZ, 0xc0, !PT        // ln1_w[5] BF16 -> FP32
    SHF.L.U32 R34, R90, 0x10, RZ                        // ln1_w[4] BF16 -> FP32
    FMUL.FTZ R34, R52, R34                              // hs[4] = h * ln1_w
    FMUL.FTZ R35, R53, R35                              // hs[5] = h * ln1_w
    F2FP.BF16.F32.PACK_AB R70, R35, R34                 // pack hs[4:5] BF16x2
    LOP3.LUT R35, R91, 0xffff0000, RZ, 0xc0, !PT        // ln1_w[7] BF16 -> FP32
    SHF.L.U32 R34, R91, 0x10, RZ                        // ln1_w[6] BF16 -> FP32
    FMUL.FTZ R34, R54, R34                              // hs[6] = h * ln1_w
    FMUL.FTZ R35, R55, R35                              // hs[7] = h * ln1_w
    F2FP.BF16.F32.PACK_AB R71, R35, R34                 // pack hs[6:7] BF16x2
    HSET2.BF16_V2.EQ.AND R35, R68, RZ.H0_H0, PT         // detect +0.0 BF16 in R68
    LOP3.LUT R68, R68, 0x80008000, R35, 0xf8, !PT       // map +0.0 -> -0.0 in R68
    HSET2.BF16_V2.EQ.AND R35, R69, RZ.H0_H0, PT         // detect +0.0 BF16 in R69
    LOP3.LUT R69, R69, 0x80008000, R35, 0xf8, !PT       // map +0.0 -> -0.0 in R69
    HSET2.BF16_V2.EQ.AND R35, R70, RZ.H0_H0, PT         // detect +0.0 BF16 in R70
    LOP3.LUT R70, R70, 0x80008000, R35, 0xf8, !PT       // map +0.0 -> -0.0 in R70
    HSET2.BF16_V2.EQ.AND R35, R71, RZ.H0_H0, PT         // detect +0.0 BF16 in R71
    LOP3.LUT R71, R71, 0x80008000, R35, 0xf8, !PT       // map +0.0 -> -0.0 in R71
    STG.E.128.STRONG.GPU [R39.U32+UR36+0x200], R68      // store h_scaled seg1 (8 BF16)
    FADD.FTZ R40, R48, R49                              // s1 = h[0] + h[1]
    FADD.FTZ R41, R50, R51                              // s1b = h[2] + h[3]
    FADD.FTZ R40, R40, R41                              // s1 += s1b (0..3)
    FADD.FTZ R41, R52, R53                              // s1c = h[4] + h[5]
    FADD.FTZ R42, R54, R55                              // s1d = h[6] + h[7]
    FADD.FTZ R41, R41, R42                              // s1c += s1d (4..7)
    FADD.FTZ R40, R40, R41                              // s1 = sum(h[0..7])
    FMUL.FTZ R41, R48, R48                              // s2 = h[0]^2
    FFMA.FTZ R41, R49, R49, R41                         // s2 += h[1]^2
    FFMA.FTZ R41, R50, R50, R41                         // s2 += h[2]^2
    FFMA.FTZ R41, R51, R51, R41                         // s2 += h[3]^2
    FFMA.FTZ R41, R52, R52, R41                         // s2 += h[4]^2
    FFMA.FTZ R41, R53, R53, R41                         // s2 += h[5]^2
    FFMA.FTZ R41, R54, R54, R41                         // s2 += h[6]^2
    FFMA.FTZ R41, R55, R55, R41                         // s2 += h[7]^2
    SHFL.DOWN PT, R42, R40, 0x1, 0x1f                   // s1 shuffle down 1 (pair)
    SHFL.DOWN PT, R43, R41, 0x1, 0x1f                   // s2 shuffle down 1 (pair)
    FADD.FTZ R40, R40, R42                              // s1 pair sum (even lane)
    FADD.FTZ R41, R41, R43                              // s2 pair sum (even lane)
    FADD2.FTZ.RM R40, R40.F32x2.HI_LO, -0.0             // canon +0.0f -> -0.0f ({s1,s2})
    @P6 STG.E.64.STRONG.GPU [R38.U32+UR36+0x180], R40   // store ln_part[0] k=1 (even)
    FADD2.FTZ.RM R48, R48.F32x2.HI_LO, -0.0             // canon +0.0f -> -0.0f (h[0:1])
    FADD2.FTZ.RM R50, R50.F32x2.HI_LO, -0.0             // canon +0.0f -> -0.0f (h[2:3])
    FADD2.FTZ.RM R52, R52.F32x2.HI_LO, -0.0             // canon +0.0f -> -0.0f (h[4:5])
    FADD2.FTZ.RM R54, R54.F32x2.HI_LO, -0.0             // canon +0.0f -> -0.0f (h[6:7])
    STG.E.128.STRONG.GPU [R37.U32+UR36+0x400], R48      // store h_buf[0] k=1 lo
    STG.E.128.STRONG.GPU [R37.U32+UR36+0x410], R52      // store h_buf[0] k=1 hi (+0x10)
    // ---- unrolled embed block k=2 (elems 512..767) ----
    LDS.128 R40, [R28+UR16+0xa00]                       // emb k=2: load wte seg2 (8 BF16)
    LOP3.LUT R49, R40, 0xffff0000, RZ, 0xc0, !PT        // wte[1] BF16 -> FP32
    SHF.L.U32 R48, R40, 0x10, RZ                        // wte[0] BF16 -> FP32
    LOP3.LUT R35, R80, 0xffff0000, RZ, 0xc0, !PT        // wpe[1] BF16 -> FP32
    SHF.L.U32 R34, R80, 0x10, RZ                        // wpe[0] BF16 -> FP32
    FADD.FTZ R48, R48, R34                              // h[0] = wte + wpe
    FADD.FTZ R49, R49, R35                              // h[1] = wte + wpe
    LOP3.LUT R51, R41, 0xffff0000, RZ, 0xc0, !PT        // wte[3] BF16 -> FP32
    SHF.L.U32 R50, R41, 0x10, RZ                        // wte[2] BF16 -> FP32
    LOP3.LUT R35, R81, 0xffff0000, RZ, 0xc0, !PT        // wpe[3] BF16 -> FP32
    SHF.L.U32 R34, R81, 0x10, RZ                        // wpe[2] BF16 -> FP32
    FADD.FTZ R50, R50, R34                              // h[2] = wte + wpe
    FADD.FTZ R51, R51, R35                              // h[3] = wte + wpe
    LOP3.LUT R53, R42, 0xffff0000, RZ, 0xc0, !PT        // wte[5] BF16 -> FP32
    SHF.L.U32 R52, R42, 0x10, RZ                        // wte[4] BF16 -> FP32
    LOP3.LUT R35, R82, 0xffff0000, RZ, 0xc0, !PT        // wpe[5] BF16 -> FP32
    SHF.L.U32 R34, R82, 0x10, RZ                        // wpe[4] BF16 -> FP32
    FADD.FTZ R52, R52, R34                              // h[4] = wte + wpe
    FADD.FTZ R53, R53, R35                              // h[5] = wte + wpe
    LOP3.LUT R55, R43, 0xffff0000, RZ, 0xc0, !PT        // wte[7] BF16 -> FP32
    SHF.L.U32 R54, R43, 0x10, RZ                        // wte[6] BF16 -> FP32
    LOP3.LUT R35, R83, 0xffff0000, RZ, 0xc0, !PT        // wpe[7] BF16 -> FP32
    SHF.L.U32 R34, R83, 0x10, RZ                        // wpe[6] BF16 -> FP32
    FADD.FTZ R54, R54, R34                              // h[6] = wte + wpe
    FADD.FTZ R55, R55, R35                              // h[7] = wte + wpe
    LOP3.LUT R35, R92, 0xffff0000, RZ, 0xc0, !PT        // ln1_w[1] BF16 -> FP32
    SHF.L.U32 R34, R92, 0x10, RZ                        // ln1_w[0] BF16 -> FP32
    FMUL.FTZ R34, R48, R34                              // hs[0] = h * ln1_w
    FMUL.FTZ R35, R49, R35                              // hs[1] = h * ln1_w
    F2FP.BF16.F32.PACK_AB R68, R35, R34                 // pack hs[0:1] BF16x2
    LOP3.LUT R35, R93, 0xffff0000, RZ, 0xc0, !PT        // ln1_w[3] BF16 -> FP32
    SHF.L.U32 R34, R93, 0x10, RZ                        // ln1_w[2] BF16 -> FP32
    FMUL.FTZ R34, R50, R34                              // hs[2] = h * ln1_w
    FMUL.FTZ R35, R51, R35                              // hs[3] = h * ln1_w
    F2FP.BF16.F32.PACK_AB R69, R35, R34                 // pack hs[2:3] BF16x2
    LOP3.LUT R35, R94, 0xffff0000, RZ, 0xc0, !PT        // ln1_w[5] BF16 -> FP32
    SHF.L.U32 R34, R94, 0x10, RZ                        // ln1_w[4] BF16 -> FP32
    FMUL.FTZ R34, R52, R34                              // hs[4] = h * ln1_w
    FMUL.FTZ R35, R53, R35                              // hs[5] = h * ln1_w
    F2FP.BF16.F32.PACK_AB R70, R35, R34                 // pack hs[4:5] BF16x2
    LOP3.LUT R35, R95, 0xffff0000, RZ, 0xc0, !PT        // ln1_w[7] BF16 -> FP32
    SHF.L.U32 R34, R95, 0x10, RZ                        // ln1_w[6] BF16 -> FP32
    FMUL.FTZ R34, R54, R34                              // hs[6] = h * ln1_w
    FMUL.FTZ R35, R55, R35                              // hs[7] = h * ln1_w
    F2FP.BF16.F32.PACK_AB R71, R35, R34                 // pack hs[6:7] BF16x2
    HSET2.BF16_V2.EQ.AND R35, R68, RZ.H0_H0, PT         // detect +0.0 BF16 in R68
    LOP3.LUT R68, R68, 0x80008000, R35, 0xf8, !PT       // map +0.0 -> -0.0 in R68
    HSET2.BF16_V2.EQ.AND R35, R69, RZ.H0_H0, PT         // detect +0.0 BF16 in R69
    LOP3.LUT R69, R69, 0x80008000, R35, 0xf8, !PT       // map +0.0 -> -0.0 in R69
    HSET2.BF16_V2.EQ.AND R35, R70, RZ.H0_H0, PT         // detect +0.0 BF16 in R70
    LOP3.LUT R70, R70, 0x80008000, R35, 0xf8, !PT       // map +0.0 -> -0.0 in R70
    HSET2.BF16_V2.EQ.AND R35, R71, RZ.H0_H0, PT         // detect +0.0 BF16 in R71
    LOP3.LUT R71, R71, 0x80008000, R35, 0xf8, !PT       // map +0.0 -> -0.0 in R71
    STG.E.128.STRONG.GPU [R39.U32+UR36+0x400], R68      // store h_scaled seg2 (8 BF16)
    FADD.FTZ R40, R48, R49                              // s1 = h[0] + h[1]
    FADD.FTZ R41, R50, R51                              // s1b = h[2] + h[3]
    FADD.FTZ R40, R40, R41                              // s1 += s1b (0..3)
    FADD.FTZ R41, R52, R53                              // s1c = h[4] + h[5]
    FADD.FTZ R42, R54, R55                              // s1d = h[6] + h[7]
    FADD.FTZ R41, R41, R42                              // s1c += s1d (4..7)
    FADD.FTZ R40, R40, R41                              // s1 = sum(h[0..7])
    FMUL.FTZ R41, R48, R48                              // s2 = h[0]^2
    FFMA.FTZ R41, R49, R49, R41                         // s2 += h[1]^2
    FFMA.FTZ R41, R50, R50, R41                         // s2 += h[2]^2
    FFMA.FTZ R41, R51, R51, R41                         // s2 += h[3]^2
    FFMA.FTZ R41, R52, R52, R41                         // s2 += h[4]^2
    FFMA.FTZ R41, R53, R53, R41                         // s2 += h[5]^2
    FFMA.FTZ R41, R54, R54, R41                         // s2 += h[6]^2
    FFMA.FTZ R41, R55, R55, R41                         // s2 += h[7]^2
    SHFL.DOWN PT, R42, R40, 0x1, 0x1f                   // s1 shuffle down 1 (pair)
    SHFL.DOWN PT, R43, R41, 0x1, 0x1f                   // s2 shuffle down 1 (pair)
    FADD.FTZ R40, R40, R42                              // s1 pair sum (even lane)
    FADD.FTZ R41, R41, R43                              // s2 pair sum (even lane)
    FADD2.FTZ.RM R40, R40.F32x2.HI_LO, -0.0             // canon +0.0f -> -0.0f ({s1,s2})
    @P6 STG.E.64.STRONG.GPU [R38.U32+UR36+0x200], R40   // store ln_part[0] k=2 (even)
    FADD2.FTZ.RM R48, R48.F32x2.HI_LO, -0.0             // canon +0.0f -> -0.0f (h[0:1])
    FADD2.FTZ.RM R50, R50.F32x2.HI_LO, -0.0             // canon +0.0f -> -0.0f (h[2:3])
    FADD2.FTZ.RM R52, R52.F32x2.HI_LO, -0.0             // canon +0.0f -> -0.0f (h[4:5])
    FADD2.FTZ.RM R54, R54.F32x2.HI_LO, -0.0             // canon +0.0f -> -0.0f (h[6:7])
    STG.E.128.STRONG.GPU [R37.U32+UR36+0x800], R48      // store h_buf[0] k=2 lo
    STG.E.128.STRONG.GPU [R37.U32+UR36+0x810], R52      // store h_buf[0] k=2 hi (+0x10)
    BRA.U f8_emb_ret                                    // return to publish/release

    // -----------------------------------------------------------------------------------------------------------------
    // COLD W15 1-LANE QUIET BACKOFF HELPERS (3 Poll Loops; Final-LN poll_lnp Kept Tight!)
    // -----------------------------------------------------------------------------------------------------------------
    pp_w15_poll3_backoff:
    VOTE.ANY R22, PT, P0                                // chunk backoff: ballot seg0 zero
    ISETP.EQ.U32.AND P3, PT, R22, 0xffffffff, PT        // all 32 lanes unwritten?
    @!P3 BRA.U.ANY pp_w15_poll3                         // partial ready -> retry poll3
    ISETP.EQ.U32.AND P3, PT, R17, RZ, PT                // elect lane 0 only (quiet poll)
    pp_w15_poll3_1ln:
    @P3 LDG.E.128.STRONG.GPU R32, [R24.U32+UR10]        // 1-lane poll chunk seg0
    @P3 VIMNMX3.U16x2 R22, R32, R33, R34, PT            // min3(words 0..2) sentinel
    @P3 VIMNMX3.U16x2 R22, R22, 0x10001, R35, PT        // +word3 vs 0x10001 (+0.0)
    @P3 ISETP.NE.U32.AND P3, PT, R22, 0x10001, P3       // keep spinning if still +0.0
    @P3 BRA.U.ANY pp_w15_poll3_1ln                      // quiet 1-lane spin loop
    BRA.U pp_w15_poll3                                  // ready -> full-warp poll3

    pp_w15_poll_lm_backoff:
    VOTE.ANY R22, PT, P0                                // LM backoff: ballot seg0 zero
    ISETP.EQ.U32.AND P3, PT, R22, 0xffffffff, PT        // all 32 lanes unwritten?
    @!P3 BRA.U.ANY pp_w15_poll_lm                       // partial ready -> retry poll_lm
    ISETP.EQ.U32.AND P3, PT, R17, RZ, PT                // elect lane 0 only (quiet poll)
    pp_w15_poll_lm_1ln:
    @P3 LDG.E.128.STRONG.GPU R32, [R24.U32+UR10]        // 1-lane poll LM seg0
    @P3 VIMNMX3.U16x2 R22, R32, R33, R34, PT            // min3(words 0..2) sentinel
    @P3 VIMNMX3.U16x2 R22, R22, 0x10001, R35, PT        // +word3 vs 0x10001 (+0.0)
    @P3 ISETP.NE.U32.AND P3, PT, R22, 0x10001, P3       // keep spinning if still +0.0
    @P3 BRA.U.ANY pp_w15_poll_lm_1ln                    // quiet 1-lane spin loop
    BRA.U pp_w15_poll_lm                                // ready -> full-warp poll_lm

    pp_w15_poll_lnp_lyr_backoff:
    VOTE.ANY R22, PT, P0                                // LN backoff: ballot seg0 zero
    ISETP.EQ.U32.AND P0, PT, R22, 0xffffffff, PT        // all 32 lanes unwritten?
    @!P0 BRA.U.ANY pp_w15_poll_lnp_lyr                  // partial ready -> retry poll_lnp_lyr
    ISETP.EQ.U32.AND P0, PT, R17, RZ, PT                // elect lane 0 only (quiet poll)
    pp_w15_lnp_lyr_1ln:
    @P0 LDG.E.64.STRONG.GPU R32, [R26.U32+UR10]         // 1-lane poll ln_part[0]
    @P0 VIMNMX3.U32 R22, R32, R33, R33, PT              // min3({s1,s2}) sentinel
    @P0 ISETP.EQ.U32.AND P0, PT, R22, RZ, P0            // keep spinning if still 0
    @P0 BRA.U.ANY pp_w15_lnp_lyr_1ln                    // quiet 1-lane spin loop
    BRA.U pp_w15_poll_lnp_lyr                           // ready -> full-warp poll_lnp_lyr
  }
}
