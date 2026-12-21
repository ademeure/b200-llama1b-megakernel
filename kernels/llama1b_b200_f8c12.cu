// =====================================================================================================================
// Llama-3.2-1B Dual-Die Single-GPU (1x B200 / 1x B300) Decode Megakernel — Pure SASS (100% Lossless 12.02 bpw F8C12)
// =====================================================================================================================
// Implementation : Single bare `__sass__` block (0 CUDA fallback, 0 spills, 0 stack, 0 body NOPs)
// Architecture   : Arun Demeure
// Copyright (c) 2026 Arun Demeure
// SPDX-License-Identifier: MIT
// =====================================================================================================================
// Full Llama-3.2-1B-Instruct autoregressive decode (16L, H=2048, FFN=8192, 32Q/8KV, hd=64, 128,256 vocab, tied
// embeddings, RoPE theta=500000, RMSNorm eps=1e-5, ctx 1..131,072) on a Dual-Die Single-GPU (1x B200 sm_100a /
// 1x B300 sm_103a) with 100% bit-exact lossless 12.02 bpw F8C12 BF16 weight compression (24 KiB/stage + CSR escapes).
//
// F8C12 LOSSLESS 12.02 bpw FORMAT (0.75x HBM3e WEIGHT FOOTPRINT, 100% BIT-EXACT BF16):
//   - Each 16x1024 BF16 stage (32 KiB uncompressed) packs into 24 KiB: 16 KiB low bytes + 8 KiB ROTR4 4-bit high-byte
//     nibbles (`{sign, exp[2:0]}` around per-warp `high_byte_base`), unpacked in-place on dual ALU+FMA pipes with
//     `.reuse` PRMT pairs directly into TMEM A-ring slots (0 SMEM weight staging!).
//   - Outlier weights outside the 16-value exponent window live in `em0`/`em1` (`StageWarpMeta` + flat-CSR `esc_pool`,
//     0.02 bpw average) and are patched directly into TMEM by W0..7 (and into `h_loc` SMEM during tied Embed lookup).
//
// HARDWARE FOOTPRINT & OPTIMIZATIONS:
//   Grid / Cluster  : 148 persistent CTAs on 1x B200/B300 (2 on-package dies, N=2 TP), cluster=[2,1,1] (1/2 safe)
//   Warps / Regs    : 512 threads = 16 warps (6 engines); 122 regs/thread, 0 spills, 0 stack, max UR = 63
//   SMEM / TMEM     : 223,232 B (218 KiB, 128 mbarriers: pf_full[0..3] at +0xe0..+0xff, tq_take at +0x3f8); 512 cols
//   W13 Prefetcher  : 2-slot 256B-promoted 2D TMA32 (adaptive pfw=1408, 2048 for pos 6K..16K), O(1) recip_26 layer div
//   W0..7 Unpacker  : Lane-sharded StageWarpMeta preload (0 in-loop LDG.E.64) + 32-lane zero-inner-FENCE escape patcher
//                     (UR48:UR49 dirty-col mask via UBMSK.W skips ~98% of inner FENCE.VIEW.ASYNC.T + overlapped SHFL)
//   Epilogues/Misc  : W15 quiet 1-lane backoff + ticket-gate bypass; vectorized 128b embed; 1x ATOMG.MAX.64/CTA
//                     zero-MEMBAR argmax; FADD.FTZ.RM -0.0 canonicalization; cold helper relocation; 0.000000 vs bf16
//   Attention       : 4-warp stride-1 HMMA w/ W8/W9 pre-issue for n_chunks < 4 (ctx <= 1023 -> W0..7 stay on GEMV!),
//                     12-warp 3-team 6-slot HMMA w/ 3-SMSP W0..2 pre-issue for n_chunks >= 4 (ctx 1K..128K)
//
// VERIFIED REAL-WEIGHT BENCHMARKS (1x B200 sm_100a 76/72 & 1x B300 sm_103a 70/78, 0.000000 BIT-EXACT vs bf16):
//   Note: Actual NCU DRAM TB/s on B200 c32_s16 = 7.036 TB/s (-26.1% DRAM vs bf16).
//   Workload              B200 Latency    B200 tok/s     B200 Equiv. / Packed   Notes
//   ------------------  --------------   ------------   ---------------------   ---------------------------------------
//   ctx =    32 (s127)   278.85 us/tok    3,586.1 tok/s  8.87 eq / 6.67 raw      B300 70/78: 3,718.2 t/s (268.94 us)
//   ctx =  4096 (s16)    300.52 us/tok    3,327.6 tok/s  8.67 eq / 6.63 raw      pfw=1408 (0.000000 vs bf16)
//   ctx =  8192 (s16)    326.24 us/tok    3,065.2 tok/s  8.40 eq / 6.51 raw      B300 70/78: 3,217.5 t/s (310.80 us)
//   ctx =   64K (s4)     643.53 us/tok    1,553.9 tok/s  7.18 eq / 6.22 raw      pfw=1408 (0.000000 vs bf16)
//   ctx =  128K (s4)     933.16 us/tok    1,071.6 tok/s  7.25 eq / 6.59 raw      B300 70/78 (s8): 1,039.3 t/s (962 us)
//
// MEMORY & REGISTER CONTRACTS:
//   Constant Bank c[0x0] (sm_100a 24-parameter kernel ABI, 0-cy LDCU):
//     0x348:&mw0 (+0x80 mw1, +0x100 mkv0, +0x180 mkv1)  0x36c:has_cluster
//     0x580:w0  0x588:w1  0x590:norm_w  0x598:rope  0x5a0:rw0  0x5a8:rw1  0x5b0:sm_side
//     0x5b8:logits_out  0x5c0:out_tokens  0x5c8:n_layers  0x5cc:lm_tiles16  0x5d0:off_act
//     0x5d4:max_ctx  0x5d8:pos  0x5dc:token_id  0x5e0:pf_window_units  0x5e4:mode  0x5e8:nsteps
//     0x5f0:em0  0x5f8:em1
//   Dynamic SMEM (223,232 B = 218 KiB, base UR16):
//     0x000..0x3ff    : 128 hardware mbarriers ([28..31]=pf_full[0..3], [127]=tq_take at +0x3f8)
//     0x400..0x7cf    : tq[4] (+0x400), inv_rms_all[2][33] (+0x440), red_smem[128] (+0x550), scalars (+0x770/+0x7c0)
//     0x1000..0x14fff : act_ring[4][9][1024] BF16 (72 KiB) + act_lm[2][2][1024] BF16 (8 KiB)
//     0x15000..0x170ff: pf_sink[2][2048] (4 KiB W13 TMA32 sink) + kv_cur_smem (256 B at +0x17000)
//     0x17400..0x367ff: attn_smem[6][16 KiB] (96 KiB) + merge_smem/h_loc (13 KiB) + kv_pf_sink (16 KiB)
// =====================================================================================================================
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1000 && __CUDA_ARCH__ != 1030
#error "llama1b_b200_f8c12_sass_only requires sm_100a/sm_103a (B200/B300); sm_120a lacks tcgen05/TMEM."
#endif
using bf16 = __nv_bfloat16;

// =====================================================================================================================
// Static Constant-Bank Tables (`c[0x3]`, 37,376 B, ZERO kernel ABI change!)
// =====================================================================================================================
// WHY PRECOMPUTED `c[0x3]` TABLES:
//   nvcc places `__constant__ MkConst k_mk` at offset 0 of constant bank `c[0x3]`. Precomputing SM100 hardware
//   encodings (mbarrier words, L2 cache policies, tcgen05 descriptors), W15 per-config poll descriptors, dynamic
//   attention split-K counts, warp/task dispatch masks, and W14's 496-task per-layer schedule eliminates ~400 SASS
//   instructions of runtime divisions, branches, and constant setup, while letting every engine load 64b/128b tuples in
//   one 0-cycle uniform `LDCU` / `LDC`. Every field offset below is pinned by `static_assert` and indexed directly from
//   the `__sass__` block.
//
//   Offset Map (`c[0x3]`):
//     0x0000..0x07ff : mbarrier_init_words[2][128]     - pre-encoded SM100 mbarrier words (cluster_size = 1, 2)
//     0x0800..0x09ff : w15_poll_loop_cfg[32]           - W15 {chunk_step, chunk_end, tx_bytes, chunk_id_base}
//     0x0a00..0x0bff : w15_poll_gate_cfg[32]           - W15 {chunk_start, ticket_thresh_off, gate_chunk_id, mask}
//     0x0c00..0x0cff : attn_team_cfg[4], act_ring_slot_desc[6], & hoisted UR/R hardware/init constants
//     0x0d00..0x0fff : max_attn_splits_by_die_sms[128], act_ring_slot_desc_pow2[8], embed LUTs, dispatch masks
//     0x1000..0x10ff : attn_splits_by_pos_div32[256]   - (cur_pos >> 5) -> 4 * cur_n_splits (1..16 splits to 128K)
//     0x1100..0x8cff : layer_task_schedule[4][496]     - W14 496 GEMV tasks/layer (48 QKV + 64 O + 256 GU + 128 DOWN)
//     0x8d00..0x91ff : w15_poll_addr_cfg[32], w15_ring_open_mbar_lut[2][8], w12_act_ring_epoch_lut[16], kind cfg
// =====================================================================================================================
struct alignas(16) MkConst {
  // Pre-encoded Blackwell SM100 64-bit mbarrier words for cluster_size=1 ([0]) and cluster_size=2 ([1]).
  uint64_t mbarrier_init_words[2][128];
  // W15 poll loop bounds per (cluster_idx, cluster_rank, die_side, subphase 0..3):
  // {chunk_step, chunk_end, peer_expect_tx_bytes, chunk_id_base}.
  uint4    w15_poll_loop_cfg[32];
  // W15 poll gating per (cluster_idx, cluster_rank, die_side, subphase 0..3):
  // {chunk_start, tile_ticket_thresh_off, gate_chunk_id, n_attn_mask}.
  uint4    w15_poll_gate_cfg[32];
  // 12-warp attention team config for Teams 0..2 (+ dummy [3]): {kv_slot_flip_sum, team_mbar_smem_off}.
  uint2    attn_team_cfg[4];
  // Activation SMEM ring descriptors: [0..3]=act_ring[4] (layer), [4..5]=act_lm[2] (LM head):
  // {smem_buf_off, act_full_mbar_off, smem_desc_delta, 0}.
  uint4    act_ring_slot_desc[6];
  // Reserved alignment slot (legacy W12 init tuple, superseded by all_neg1_u128).
  uint4    reserved_w12_init_0c80;
  // W12 initial {tile_iter = 0, d_empty_phase = 0x80000000 (MSB phase bit pre-flipped for lap 0)}.
  uint2    w12_init_iter_and_d_phase;
  // Reusable {0, 0} constant for 1-instruction LDCU.64 / LDC.64 zero initialization across engines.
  uint2    zero_u64;
  // W12 hoisted {unused_c_skip = 0, tcgen05_idesc = 0x08020490 (M=128, N=8, K=16, BF16->FP32)}.
  uint2    tcgen05_mma_idesc;
  // Blackwell 64-bit L2 cache policy descriptor {0, 0x12f00000} -> L2::evict_first (streaming weights).
  uint2    l2_policy_evict_first;
  // W8..11 running argmax init {best_val = -1e30f (0xf149f2ca), best_tok = 0}.
  uint2    argmax_init_neg_inf;
  // W13 TMA prefetch config {weight_sink_tx_bytes = 2048 (16x128 BF16), ticket_batch_size = 8}.
  uint2    w13_prefetch_cfg;
  // SETUP W12 TMEM alloc metadata masks {col_unit_mask = 0xffff (16x32=512 cols), owner_bit = 0x1}.
  uint2    tmem_alloc_meta_masks;
  // TEARDOWN W12 TMEM dealloc metadata masks {~col_unit_mask = 0xffff0000, ~owner_bit = 0xfffffffe}.
  uint2    tmem_dealloc_meta_masks;
  // W12 high 32 bits of SMEM B-operand descriptors {0, 0x4008, 0, 0x4008} (SBO=8, LBO=8, no swizzle).
  uint4    tcgen05_b_smem_desc_hi;
  // Blackwell 64-bit L2 cache policy descriptor {0, 0x14f00000} -> L2::evict_last (hot activations/KV).
  uint2    l2_policy_evict_last;
  // W14/W15 hoisted {atomic_inc = 1 (ATOMG/REDG), tq_take_init_phase = 0 (phase bit MSB)}.
  uint2    w14_atomic_inc_and_phase;
  // W15 RMSNorm constants {reserved_16 = 16, inv_hidden_f32 = 0x3a000000 (1.0f / 2048.0f)}.
  uint2    w15_rmsnorm_inv_hidden;
  // Attention online-softmax init {max_even = -1e30f, max_odd = -1e30f}.
  uint2    attn_neg_inf_pair;
  // die_sms -> max_n_attn = 4 * max_splits = pow2(clamp(die_sms, 4, 64)) (pre-scaled by 4 KV heads).
  uint8_t  max_attn_splits_by_die_sms[128];
  // Power-of-2 padded copy of act_ring_slot_desc[6] for branchless 3-bit ring indexing in W15.
  uint4    act_ring_slot_desc_pow2[8];
  // 4-warp embedding lookup per-lane byte offsets: {hbm_weight_off, smem_dest_off} for lane 0..31.
  uint2    embed_lane_byte_offsets[32];
  // Shared {0, 0, 0, -1} 128b init: W0..7 {team_ph, w011_ph, stage_seq, lap=-1} & W8..11 {sumsq,acc,z,-1}.
  uint4    init_zeros_and_neg1;
  // Alignment padding so embed_tmem_lane_lut starts at 0x0f30.
  uint32_t reserved_pad_0f10[8];
  // Embedding output row (0..15) -> F=8 Fake-M TMEM lane index: (row >> 2)*32 + (row & 3).
  uint8_t  embed_tmem_lane_lut[16];
  // Warp ID (0..15) -> UR2UP predicate bitmask routing SETUP to Engines 1..5 (W0..7/W8..11/W12/W13/W14..15).
  uint8_t  warp_engine_dispatch_mask[16];
  // Reserved ring-free config {ring_mask, rank0_free_mbar_off} for layer ([0]) and LM ([1]) rings.
  uint2    reserved_w12_free_cfg[2];
  // Reusable {0, 0, 0, 0} constant for 1-instruction LDCU.128 zeroing of persistent UR quads.
  uint4    zero_u128;
  // W12 initial sentinel quad {-1, -1, -1, -1} for {act_seen_epoch, lm_seen_step, done_epoch, done_lm_step}.
  uint4    all_neg1_u128;
  // Shared W0..12 task dequeue dispatch table indexed by (warp*8 + task_kind) -> 6-bit UR2UP mask.
  uint8_t  task_warp_dispatch_mask[128];
  // Dynamic split-K table indexed by min(cur_pos >> 5, 255) -> pre-scaled cur_n_attn = 4 * cur_n_splits.
  uint8_t  attn_splits_by_pos_div32[256];
  // W14 496-task per-layer GEMV schedule (48 QKV + 64 O + 256 GU + 128 DOWN) indexed by (die_side<<1)|o_loc:
  // {task_kind, (stages_in_task << 16) | tile_idx, task_flags, rel_stage_in_layer}.
  uint4    layer_task_schedule[4][496];
  // W15 address/offset companion to w15_poll_loop_cfg (loaded at UR40 + 0x8500 since UR40 starts at 0x0800):
  // {act_src_base, act_src_stride, smem_dst_chunk_off, chunk_id_base_x8}.
  uint4    w15_poll_addr_cfg[32];
  // W15 ring-open mbarrier LUT indexed by [cluster_rank][slot]: {local_wait_mbar_off, peer_open_dsmem_off}.
  uint4    w15_ring_open_mbar_lut[2][8];
  // W12 activation ring epoch LUT indexed by ((is_lm << 3) | (epoch & 7)):
  // {act_full_mbar_off, 0, ring_smem_desc_lo_base (+0x80140), expected_act_phase_bit}.
  uint4    w12_act_ring_epoch_lut[16];
  // W12 per-task-kind config indexed by ((die_side << 3) | task_kind):
  // {chunk_id_base, sub_stage_mask, xor_side_for_chunk_parity, 0}.
  uint4    w12_task_kind_cfg[16];
};
static_assert(offsetof(MkConst, mbarrier_init_words)        == 0x0000, "mbarrier_init_words offset");
static_assert(offsetof(MkConst, w15_poll_loop_cfg)          == 0x0800, "w15_poll_loop_cfg offset");
static_assert(offsetof(MkConst, w15_poll_gate_cfg)          == 0x0a00, "w15_poll_gate_cfg offset");
static_assert(offsetof(MkConst, attn_team_cfg)              == 0x0c00, "attn_team_cfg offset");
static_assert(offsetof(MkConst, act_ring_slot_desc)         == 0x0c20, "act_ring_slot_desc offset");
static_assert(offsetof(MkConst, reserved_w12_init_0c80)     == 0x0c80, "reserved_w12_init_0c80 offset");
static_assert(offsetof(MkConst, w12_init_iter_and_d_phase)  == 0x0c90, "w12_init_iter_and_d_phase offset");
static_assert(offsetof(MkConst, zero_u64)                   == 0x0c98, "zero_u64 offset");
static_assert(offsetof(MkConst, tcgen05_mma_idesc)          == 0x0ca0, "tcgen05_mma_idesc offset");
static_assert(offsetof(MkConst, l2_policy_evict_first)      == 0x0ca8, "l2_policy_evict_first offset");
static_assert(offsetof(MkConst, argmax_init_neg_inf)        == 0x0cb0, "argmax_init_neg_inf offset");
static_assert(offsetof(MkConst, w13_prefetch_cfg)           == 0x0cb8, "w13_prefetch_cfg offset");
static_assert(offsetof(MkConst, tmem_alloc_meta_masks)      == 0x0cc0, "tmem_alloc_meta_masks offset");
static_assert(offsetof(MkConst, tmem_dealloc_meta_masks)    == 0x0cc8, "tmem_dealloc_meta_masks offset");
static_assert(offsetof(MkConst, tcgen05_b_smem_desc_hi)     == 0x0cd0, "tcgen05_b_smem_desc_hi offset");
static_assert(offsetof(MkConst, l2_policy_evict_last)       == 0x0ce0, "l2_policy_evict_last offset");
static_assert(offsetof(MkConst, w14_atomic_inc_and_phase)   == 0x0ce8, "w14_atomic_inc_and_phase offset");
static_assert(offsetof(MkConst, w15_rmsnorm_inv_hidden)     == 0x0cf0, "w15_rmsnorm_inv_hidden offset");
static_assert(offsetof(MkConst, attn_neg_inf_pair)          == 0x0cf8, "attn_neg_inf_pair offset");
static_assert(offsetof(MkConst, max_attn_splits_by_die_sms) == 0x0d00, "max_attn_splits_by_die_sms offset");
static_assert(offsetof(MkConst, act_ring_slot_desc_pow2)    == 0x0d80, "act_ring_slot_desc_pow2 offset");
static_assert(offsetof(MkConst, embed_lane_byte_offsets)    == 0x0e00, "embed_lane_byte_offsets offset");
static_assert(offsetof(MkConst, init_zeros_and_neg1)        == 0x0f00, "init_zeros_and_neg1 offset");
static_assert(offsetof(MkConst, embed_tmem_lane_lut)        == 0x0f30, "embed_tmem_lane_lut offset");
static_assert(offsetof(MkConst, warp_engine_dispatch_mask)  == 0x0f40, "warp_engine_dispatch_mask offset");
static_assert(offsetof(MkConst, reserved_w12_free_cfg)      == 0x0f50, "reserved_w12_free_cfg offset");
static_assert(offsetof(MkConst, zero_u128)                  == 0x0f60, "zero_u128 offset");
static_assert(offsetof(MkConst, all_neg1_u128)              == 0x0f70, "all_neg1_u128 offset");
static_assert(offsetof(MkConst, task_warp_dispatch_mask)    == 0x0f80, "task_warp_dispatch_mask offset");
static_assert(offsetof(MkConst, attn_splits_by_pos_div32)   == 0x1000, "attn_splits_by_pos_div32 offset");
static_assert(offsetof(MkConst, layer_task_schedule)        == 0x1100, "layer_task_schedule offset");
static_assert(offsetof(MkConst, w15_poll_addr_cfg)          == 0x8d00, "w15_poll_addr_cfg offset");
static_assert(offsetof(MkConst, w15_ring_open_mbar_lut)     == 0x8f00, "w15_ring_open_mbar_lut offset");
static_assert(offsetof(MkConst, w12_act_ring_epoch_lut)     == 0x9000, "w12_act_ring_epoch_lut offset");
static_assert(offsetof(MkConst, w12_task_kind_cfg)          == 0x9100, "w12_task_kind_cfg offset");
static_assert(sizeof(MkConst)                               == 0x9200, "MkConst size");

// Compile-time builder for all `c[0x3]` hardware descriptors and lookup tables (zero runtime init overhead).
constexpr MkConst make_mk_const() {
  MkConst t{};
  constexpr uint32_t kKindQkv  = 0u, kKindAttn = 1u, kKindO = 2u, kKindGu = 3u;
  constexpr uint32_t kKindDown = 4u, kKindStepEnd = 6u, kKindDone = 7u;
  constexpr uint32_t kFlagLocal = 1u;      // O/DOWN local half: poll peer partial + fuse residual & norm_w
  constexpr uint32_t kFlagW07Take = 2u;    // W0..7 releases tq_take early on its last stage iter (GU & O_loc)
  constexpr uint32_t kNegInfF32Bits = 0xf149f2cau;         // IEEE-754 float bits for -1e30f
  constexpr uint32_t kInvHiddenF32Bits = 0x3a000000u;      // IEEE-754 float bits for 1.0f / 2048.0f
  constexpr uint32_t kTcgen05IdescBf16F32 = 0x08020490u;   // tcgen05.mma M=128, N=8, K=16, BF16->FP32
  constexpr uint32_t kSmemDescHiSbo8 = 0x4008u;            // SMEM B-descriptor hi word (SBO=8, LBO=8, no swizzle)
  constexpr uint32_t kL2EvictFirstPolHi = 0x12f00000u;     // L2::evict_first cache policy (priority 1.0)
  constexpr uint32_t kL2EvictLastPolHi  = 0x14f00000u;     // L2::evict_last  cache policy (priority 1.0)
  constexpr uint32_t kPeerCta1Bit = 0x01000000u;           // DSMEM rank-1 CTA bit added to SMEM offset (+16 MiB)
  constexpr uint32_t kSmemDescBaseFlag = 0x80140u;         // Base SMEM descriptor lo word for act_ring (+0x1000 >> 4)

  // 1. Pre-encoded SM100 64-bit mbarrier words for all 127 SMEM mbarriers (indices 0..126, 8 B each at SMEM +0x000):
  //    Blackwell encodes `enc = 0x100000 - expected_arrivals` in BOTH bits [52:32] (current) and [20:1] (reset count).
  //      - [0..5]   a_full[6] (4 warps/set), [16..19] d_empty[4] (4 W8..11 warps), [123..125] team_bar[3] (4 warps)
  //      - [126]    w011_bar (12 warps: W0..11)
  //      - [24..27] tq_empty[4] (13 compute warps: W0..12)
  //      - [34,43,52,61] act_full[0..3][2] (O-proj 2-CTA multicast), [72..75] layer_free[4], [80..81] lm_free[2]:
  //        expected_arrivals == cluster_size (1 or 2 CTAs).
  //      - [28..31] pf_full[0..3] (4-slot W13 TMA, 96 KiB/CTA in-flight)
  //      - [6..11] a_empty[6], [16..19] d_empty[4], [24..27] tq_empty[4], and [127] tq_take (+0x3f8) pre-flip phase bit
  //        63 so lap-0 TRYWAITs succeed immediately with zero cold-start branch!
  for (uint32_t cluster_idx = 0; cluster_idx < 2; ++cluster_idx) {
    uint32_t cluster_size = cluster_idx + 1u;
    for (uint32_t mbar_idx = 0; mbar_idx < 128; ++mbar_idx) {
      uint32_t expected_arrivals = 1u;
      if (mbar_idx < 6u || (mbar_idx >= 16u && mbar_idx < 20u) || (mbar_idx >= 123u && mbar_idx <= 125u)) {
        expected_arrivals = 4u;
      }
      if (mbar_idx == 126u) expected_arrivals = 12u;
      if (mbar_idx >= 24u && mbar_idx < 28u) expected_arrivals = 13u;
      if (mbar_idx == 34u || mbar_idx == 43u || mbar_idx == 52u || mbar_idx == 61u ||
          (mbar_idx >= 72u && mbar_idx < 76u) || (mbar_idx >= 80u && mbar_idx < 82u)) {
        expected_arrivals = cluster_size;
      }
      uint32_t enc_count = 0x100000u - expected_arrivals;
      uint64_t mbar_word = (uint64_t(enc_count << 11) << 32) | uint64_t(enc_count << 1);
      if ((mbar_idx >= 6u && mbar_idx < 12u) || (mbar_idx >= 16u && mbar_idx < 20u) ||
          (mbar_idx >= 24u && mbar_idx < 28u) || mbar_idx == 127u) {
        mbar_word |= (1ull << 63);
      }
      t.mbarrier_init_words[cluster_idx][mbar_idx] = mbar_word;
    }
  }

  // 2. W15 activation-poller tables indexed by `(cluster_idx*4 + cluster_rank*2 + die_side)*4 + subphase (0..3)`:
  //    Subphase 0=QKV (2 chunks of h_scaled), 1=O (1 chunk of attn_out, split across cluster peers when cl=2), 2=GU (2
  //    chunks of h_scaled), 3=DOWN (4 chunks of swiglu, strided by cluster_size across cluster peers).
  for (uint32_t cluster_idx = 0; cluster_idx < 2; ++cluster_idx) {
    uint32_t cluster_size = cluster_idx + 1u;
    for (uint32_t cluster_rank = 0; cluster_rank < 2; ++cluster_rank) {
      for (uint32_t die_side = 0; die_side < 2; ++die_side) {
        uint32_t base = (cluster_idx * 4u + cluster_rank * 2u + die_side) * 4u;
        uint32_t two_chunk_end = (cluster_size == 1u) ? 2u : (cluster_rank + 1u);
        uint32_t attn_tx_bytes = (cluster_size == 1u) ? 0x800u : 0x400u;  // 2048 B whole or 1024 B half-chunk
        // Subphase 0 (QKV input = h_scaled[2*l]): 2x 2048 B chunks at ActSet +0x1580, gated on prior chunk 8.
        t.w15_poll_loop_cfg[base + 0] = {1u, two_chunk_end, 0x800u, 0u};
        t.w15_poll_gate_cfg[base + 0] = {cluster_rank, uint32_t(-24), 8u, 0u};
        t.w15_poll_addr_cfg[base + 0] = {0x1580u, 0x2000u, 0u, 0u};
        // Subphase 1 (O input = attn_out[l]): 1x 2048 B chunk at ActSet +0x62880 (each peer polls 1024 B when cl=2).
        t.w15_poll_loop_cfg[base + 1] = {1u, 1u, attn_tx_bytes, 2u};
        t.w15_poll_gate_cfg[base + 1] = {0u, 0x2cu, die_side, 0xffffffffu};
        t.w15_poll_addr_cfg[base + 1] = {0x62880u + cluster_rank * 1024u, 0x800u,
                                         2u * 2048u + cluster_rank * 1024u, 2u * 8u};
        // Subphase 2 (GU input = h_scaled[2*l+1]): 2x 2048 B chunks at ActSet +0x2580, gated on chunk 2 (attn_out).
        t.w15_poll_loop_cfg[base + 2] = {1u, two_chunk_end, 0x800u, 3u};
        t.w15_poll_gate_cfg[base + 2] = {cluster_rank, 0x60u, 2u, 0xffffffffu};
        t.w15_poll_addr_cfg[base + 2] = {0x2580u, 0x2000u, 3u * 2048u, 3u * 8u};
        // Subphase 3 (DOWN input = swiglu[l]): 4x 2048 B chunks at ActSet +0x6a880, strided by cluster_size.
        t.w15_poll_loop_cfg[base + 3] = {cluster_size, 4u, 0x800u, 5u};
        t.w15_poll_gate_cfg[base + 3] = {cluster_rank, 0xa0u, die_side + 3u, 0xffffffffu};
        t.w15_poll_addr_cfg[base + 3] = {0x6a880u, 0x2000u, 5u * 2048u, 5u * 8u};
      }
    }
  }

  // 3. W15 ring-open mbarrier LUT: rank 0 waits on layer_free/lm_free (+0x240/+0x280) and opens rank 1 via DSMEM
  //    (+0x260/+0x290 | kPeerCta1Bit); rank 1 waits on its local layer_open/lm_open (+0x260/+0x290).
  for (uint32_t slot = 0; slot < 4; ++slot) {
    t.w15_ring_open_mbar_lut[0][slot] = {0x240u + slot * 8u, (0x260u + slot * 8u) | kPeerCta1Bit, 0u, 0u};
    t.w15_ring_open_mbar_lut[1][slot] = {0x260u + slot * 8u, 0u, 0u, 0u};
  }
  t.w15_ring_open_mbar_lut[0][4] = {0x280u, 0x290u | kPeerCta1Bit, 0u, 0u};
  t.w15_ring_open_mbar_lut[1][4] = {0x290u, 0u, 0u, 0u};
  t.w15_ring_open_mbar_lut[0][6] = {0x288u, 0x298u | kPeerCta1Bit, 0u, 0u};
  t.w15_ring_open_mbar_lut[1][6] = {0x298u, 0u, 0u, 0u};

  // 4. 12-warp Attention teams (Team 0=W0..3 slots {1,4}, Team 1=W4..7 slots {2,5}, Team 2=W8..11 slots {0,3}):
  //    slot_flip_sum = first_slot + second_slot so `slot = slot_flip_sum - slot` toggles between a team's 2 KV slots.
  t.attn_team_cfg[0] = {5u, 0x3e0u};  // Team 0 (W0..3):  slots 1 <-> 4 (1+4=5), team_bar[1] at SMEM +0x3e0
  t.attn_team_cfg[1] = {7u, 0x3e8u};  // Team 1 (W4..7):  slots 2 <-> 5 (2+5=7), team_bar[2] at SMEM +0x3e8
  t.attn_team_cfg[2] = {3u, 0x3d8u};  // Team 2 (W8..11): slots 0 <-> 3 (0+3=3), team_bar[0] at SMEM +0x3d8
  t.attn_team_cfg[3] = {0u, 0u};

  // 5. Activation SMEM ring slot descriptors (4 layer slots x 18 KiB at +0x1000 + 2 LM slots x 4 KiB at +0x13000):
  for (uint32_t slot = 0; slot < 4; ++slot) {
    t.act_ring_slot_desc[slot] = {0x1000u + slot * 0x4800u, 0x100u + slot * 72u, slot * 0x480u, 0u};
  }
  for (uint32_t slot = 0; slot < 2; ++slot) {
    t.act_ring_slot_desc[4u + slot] = {0x13000u + slot * 0x1000u, 0x220u + slot * 16u, 0x1200u + slot * 0x100u, 0u};
  }

  // 6. Hoisted hardware descriptors, cache policies, and 1-instruction init constants:
  t.reserved_w12_init_0c80    = {0u, 0xffffffffu, 0xffffffffu, 0xffffffffu};
  t.w12_init_iter_and_d_phase = {0u, 0u};                   // d_empty[0..3] bit-63 pre-flipped -> lap-0 starts at 0!
  t.zero_u64                  = {0u, 0u};
  t.tcgen05_mma_idesc         = {0u, kTcgen05IdescBf16F32};
  t.l2_policy_evict_first     = {0u, kL2EvictFirstPolHi};
  t.argmax_init_neg_inf       = {kNegInfF32Bits, 0u};
  t.w13_prefetch_cfg          = {0x800u, 0x8u};             // 2048 B compressed weight TMA32 sink (8x128 bf16), batch=8
  t.tmem_alloc_meta_masks     = {0xffffu, 0x1u};            // 16 x 32-col TMEM units = 512 cols, owner bit
  t.tmem_dealloc_meta_masks   = {0xffff0000u, 0xfffffffeu};
  t.tcgen05_b_smem_desc_hi    = {0u, kSmemDescHiSbo8, 0u, kSmemDescHiSbo8};
  t.l2_policy_evict_last      = {0u, kL2EvictLastPolHi};
  t.w14_atomic_inc_and_phase  = {1u, 0u};
  t.w15_rmsnorm_inv_hidden    = {16u, kInvHiddenF32Bits};
  t.attn_neg_inf_pair         = {kNegInfF32Bits, kNegInfF32Bits};

  // 7. Max attention splits cap from die_sms (stored pre-scaled as max_n_attn = 4 * max_splits = pow2(clamp(d,4,64))).
  for (uint32_t die_sms = 0; die_sms < 128; ++die_sms) {
    uint32_t clamped = die_sms < 4u ? 4u : (die_sms > 64u ? 64u : die_sms);
    uint32_t max_n_attn = 4u;
    while (max_n_attn * 2u <= clamped) max_n_attn *= 2u;
    t.max_attn_splits_by_die_sms[die_sms] = uint8_t(max_n_attn);
  }
  for (uint32_t slot = 0; slot < 4; ++slot) t.act_ring_slot_desc_pow2[slot] = t.act_ring_slot_desc[slot];
  t.act_ring_slot_desc_pow2[4] = t.act_ring_slot_desc[4];
  t.act_ring_slot_desc_pow2[5] = t.act_ring_slot_desc[5];
  t.act_ring_slot_desc_pow2[6] = t.act_ring_slot_desc[5];
  t.act_ring_slot_desc_pow2[7] = {0u, 0u, 0u, 0u};

  // 8. 4-warp tied embedding LUTs (maps F=8 Fake-M weight layout directly into contiguous BF16 hidden vector):
  for (uint32_t lane = 0; lane < 32; ++lane) {
    t.embed_lane_byte_offsets[lane] = {(lane >> 3) * 4096u + (lane & 7u) * 128u,
                                       (lane >> 3) * 256u + (lane & 7u) * 16u};
  }
  t.init_zeros_and_neg1 = {0u, 0u, 0u, 0xffffffffu};
  for (uint32_t row16 = 0; row16 < 16; ++row16) {
    t.embed_tmem_lane_lut[row16] = uint8_t((row16 >> 2) * 32u + (row16 & 3u));
  }

  // 9. Warp-engine & TaskDesc UR2UP dispatch bitmasks (eliminates branch ladders in SETUP and shared task dequeue):
  for (uint32_t warp = 0; warp < 16; ++warp) {
    t.warp_engine_dispatch_mask[warp] =
        (warp < 8u) ? 0u : (warp < 12u ? 0x2u : (warp == 12u ? 0x4u : (warp == 13u ? 0x8u : 0x10u)));
  }
  t.reserved_w12_free_cfg[0] = {3u, 0x640u};
  t.reserved_w12_free_cfg[1] = {1u, 0x680u};
  t.zero_u128                = {0u, 0u, 0u, 0u};
  t.all_neg1_u128            = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
  for (uint32_t warp = 0; warp < 16; ++warp) {
    for (uint32_t kind = 0; kind < 8; ++kind) {
      uint8_t mask = 0u;
      if (warp == 12u) mask = 0x2u;               // UP1: W12 tcgen05 engine
      else if (kind == kKindAttn) mask = 0x4u;    // UP2: W0..11 unified attention
      else if (warp >= 8u) mask = 0x8u;           // UP3: W8..11 GEMV / STEP_END / DONE
      else if (kind == kKindDone) mask = 0x14u;   // UP2|UP4: W0..7 teardown exit (cold path)
      else if (kind == kKindStepEnd) mask = 0x24u;// UP2|UP5: W0..7 skip STEP_END (cold path)
      t.task_warp_dispatch_mask[warp * 8u + kind] = mask;
    }
  }

  // 10. W12 activation-ring epoch LUT & per-kind chunk/parity config:
  for (uint32_t ep8 = 0; ep8 < 8; ++ep8) {
    uint32_t layer_slot = ep8 & 3u;
    uint32_t phase_bit  = (ep8 >> 2) << 31;
    t.w12_act_ring_epoch_lut[ep8] = {
        t.act_ring_slot_desc[layer_slot].y, 0u, kSmemDescBaseFlag + t.act_ring_slot_desc[layer_slot].z, phase_bit};
    uint32_t lm_slot = (ep8 >> 1) & 1u;
    t.w12_act_ring_epoch_lut[8u + ep8] = {
        t.act_ring_slot_desc[4u + lm_slot].y, 0u, kSmemDescBaseFlag + t.act_ring_slot_desc[4u + lm_slot].z, phase_bit};
  }
  for (uint32_t die_side = 0; die_side < 2; ++die_side) {
    for (uint32_t kind = 0; kind < 8; ++kind) {
      uint32_t chunk_id_base = (kind == kKindO) ? 2u : (kind == kKindGu ? 3u : (kind == kKindDown ? 5u : 0u));
      uint32_t sub_mask      = (kind == kKindO) ? 0u : (kind == kKindDown ? 3u : 1u);
      uint32_t xor_side      = (kind == kKindO || kind == kKindDown) ? 0u : die_side;
      t.w12_task_kind_cfg[(die_side << 3) | kind] = {chunk_id_base, sub_mask, xor_side, 0u};
    }
  }

  // 11. Dynamic Split-K count by (cur_pos >> 5), pre-scaled as cur_n_attn = 4 * cur_n_splits:
  //     pos <= 127 -> 1 split (4), <= 255 -> 2 (8), <= 511 -> 4 (16), <= 2047 -> 8 (32), >= 2048 -> 16 splits (64).
  for (uint32_t pos_div32 = 0; pos_div32 < 256; ++pos_div32) {
    t.attn_splits_by_pos_div32[pos_div32] =
        (pos_div32 <= 3u) ? 4u : (pos_div32 <= 7u ? 8u : (pos_div32 <= 15u ? 16u : (pos_div32 <= 63u ? 32u : 64u)));
  }

  // 12. W14 496-task per-layer GEMV schedule indexed by cfg = (die_side << 1) | w07_o_local:
  //     QKV [0..47] ordered V -> K -> Q per KV head so attention split_id=0 can start immediately; O [48..111] & DOWN
  //     [368..495] run remote half first (sends peer partial) then local half (fuses residual+norm).
  for (uint32_t cfg = 0; cfg < 4; ++cfg) {
    uint32_t die_side    = cfg >> 1;
    uint32_t w07_o_local = cfg & 1u;
    for (uint32_t off = 0; off < 48; ++off) {
      uint32_t kv_head = off / 12u;
      uint32_t sub     = off % 12u;
      uint32_t pair    = (sub < 2u) ? (40u + kv_head * 2u + sub)
                       : (sub < 4u ? (32u + kv_head * 2u + sub - 2u)
                                   : (kv_head * 8u + sub - 4u));
      t.layer_task_schedule[cfg][off] = {kKindQkv, (4u << 16) | (pair * 2u), 0u, pair * 4u};
    }
    for (uint32_t off_o = 0; off_o < 64; ++off_o) {
      uint32_t is_local = (off_o >= 32u) ? 1u : 0u;
      uint32_t loc_idx  = off_o & 31u;
      uint32_t die_half = is_local ? die_side : (die_side ^ 1u);
      uint32_t tile_idx = die_half * 64u + loc_idx * 2u;
      uint32_t flags    = is_local ? (w07_o_local ? (kFlagLocal | kFlagW07Take) : kFlagLocal) : 0u;
      t.layer_task_schedule[cfg][48u + off_o] = {kKindO, (2u << 16) | tile_idx, flags, 192u + tile_idx};
    }
    for (uint32_t pair = 0; pair < 256; ++pair) {
      t.layer_task_schedule[cfg][112u + pair] = {kKindGu, (4u << 16) | pair, kFlagW07Take, 320u + pair * 4u};
    }
    for (uint32_t off_d = 0; off_d < 128; ++off_d) {
      uint32_t is_local = (off_d >= 64u) ? 1u : 0u;
      uint32_t loc_idx  = off_d & 63u;
      uint32_t die_half = is_local ? die_side : (die_side ^ 1u);
      uint32_t tile_idx = die_half * 64u + loc_idx;
      uint32_t flags    = is_local ? kFlagLocal : 0u;
      t.layer_task_schedule[cfg][368u + off_d] = {kKindDown, (4u << 16) | tile_idx, flags, 1344u + tile_idx * 4u};
    }
  }
  return t;
}

__constant__ MkConst k_mk = make_mk_const();

extern "C" __global__ void __launch_bounds__(512, 1, 8)
llama1b_b200_mk(
    const __grid_constant__ CUtensorMap mw0, const __grid_constant__ CUtensorMap mw1,
    const __grid_constant__ CUtensorMap mkv0, const __grid_constant__ CUtensorMap mkv1,
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
    const bf16* __restrict__ norm_w, const bf16* __restrict__ rope,
    uint8_t* __restrict__ rw0, uint8_t* __restrict__ rw1,
    const uint8_t* __restrict__ sm_side,
    float* __restrict__ logits_out, uint32_t* __restrict__ out_tokens,
    uint32_t n_layers, uint32_t lm_tiles16, uint32_t off_act,
    uint32_t max_ctx, uint32_t pos, uint32_t token_id,
    uint32_t pf_window_units, uint32_t mode, uint32_t num_steps,
    const uint32_t* __restrict__ em0, const uint32_t* __restrict__ em1) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint32_t sm_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("" : "+r"(sm_base) :: "memory");
  __sass__(in(sm = sm_base), force) {
    // =================================================================================================================
    // SETUP: Pure-SASS Hardware Init (SM/Die Map, TMEM Alloc, c[0x3] Mbarriers,
    //        Hoisted UR10:11=act_own & UR8:9=act_peer, Cluster Sync)
    // =================================================================================================================
    // WHAT / WHY / HOW:
    //   Runs ONCE per kernel launch before all 16 warps diverge into the 6 persistent engines (zero
    //   runtime setup cost inside layers or steps):
    //     1. Identify this CTA's physical die (`side` in UR24) and per-die rank (`my_rank` in UR25) by reading
    //        `sm_side[SR_VIRTUALSMID]`. A single B200 GPU has two on-package dies with asymmetric SM counts (e.g. 70/78
    //        or 74/74); mapping explicitly guarantees every CTA reads ONLY its local die's HBM3e!
    //     2. Hoist global invariants into persistent URs for all 16 warps: UR10:11 = act_own, UR8:9 = act_peer, UR16 =
    //        SMEM base, UR17 = warp, UR24..27 = {side, my_rank, cluster_rank, cluster_size}, UR42:43 = keep_pol,
    //        UR44:45 = evict_pol, R16 = tid, R17 = lane, P4 = (lane == 0).
    //     3. Parallel CTA init:
    //        - Warp 0 (`setup_warp0_count_die_sms`): popcounts `sm_side[0..255]` to compute `die_sms`, clamps `n_steps
    //          >= 1`, checks `mode & 1` 2x layer weight reuse, looks up `max_splits` in `c[0x3]`, and stores packed CTA
    //          scalars at SMEM +0x760/+0x770 plus a permanent 16B zero slot at +0x7c0.
    //        - Warp 12 (`setup_warp12_alloc_tmem`): claims all 512/512 TMEM columns directly via hardware
    //          `UTCATOMSWS.FIND_AND_SET.ALIGN` (establishing the `taddr == 0` invariant so NO engine carries a TMEM
    //          base reg!), relinquishes alloc permit, and bulk-copies all 127 pre-encoded SM100 mbarriers from `c[0x3]
    //          k_mk.mbarrier_init_words[cluster_size-1]` in 4 passes.
    //     4. `BAR.SYNC 0x0` + optional cluster `UCGABAR` (`cluster_size > 1`) ensures every peer CTA's mbarriers are
    //        live before any STAS.128 / UTCBAR!
    // =================================================================================================================
    R2UR UR16, $sm                                      // Broadcast CTA SMEM base -> UR16 (SHARED=1024!)
    S2UR UR26, SR_CgaCtaId                              // Cluster CTA rank (cluster_rank)
    S2R R16, SR_TID.X                                   // threadIdx.x (0..511)
    LOP3.LUT R17, R16, 0x1f, RZ, 0xc0, !PT              // lane = tid & 31
    SHF.R.U32.HI R18, RZ, 0x5, R16                      // warp = tid >> 5 (0..15)
    R2UR UR17, R18                                      // Uniform warp id -> UR17
    ISETP.EQ.U32.AND P4, PT, R17, RZ, PT                // Hoist P4 = (lane == 0) across all engines
    S2R R22, SR_VIRTUALSMID                             // Hardware SM id directly in R22 (0 UR->R stall!)
    LDCU.64 UR22, c[0x0][0x5b0]                         // sm_side table ptr (64b)
    LDG.E.U8.CONSTANT R22, [R22.U32+UR22]               // Read sm_entry = sm_side[smid]
    R2UR UR25, R22                                      // Uniform sm_entry
    USHF.R.U32.HI UR24, URZ, 0x7, UR25                  // UR24 = side (0 or 1)
    ULOP3.LUT UR25, UR25, 0x7f, URZ, 0xc0, !UPT         // UR25 = my_rank
    S2UR UR20, SR_CgaSize                               // Encoded cluster size (uniform)
    USHF.L.U32 UR30, UR24, 0x3, URZ                     // side * 8 B (hoisted early -> hides LDCU!)
    LDCU.128 UR0, c[0x0][0x5d0]                         // {UR0=off_act, UR1=max_ctx, UR2=pos, UR3=token_id}
    LDCU.64 UR4, c[0x0][0x5c8]                          // {UR4=n_layers, UR5=lm_tiles16}
    UIMAD UR20, UR20, -0xa0, URZ                        // Constant bank table offset
    // Hoist global invariants UR0..UR5 + UR8:11 ONCE for all 16 warps
    LDCU.64 UR34, c[0x0][UR30+0x5a0]                    // rw_own = rw[side]
    ULOP3.LUT UR30, UR30, 0x8, URZ, 0x3c, !UPT          // (side ^ 1) * 8 B
    LDCU UR27, c[0x0][UR20+0x2cc]                       // UR27 = cluster_size (1, 2, 4, or 8; hides UIMAD!)
    UISETP.EQ.U32.AND UP0, UPT, UR17, 0xc, UPT          // Warp 12? (hoisted -> hides UISETP->BRA!)
    UISETP.NE.U32.AND UP1, UPT, UR17, URZ, UPT          // Non-W0 warps? (hoisted -> hides UISETP->BRA!)
    UIMAD.WIDE.U32 UR10, UR0, 0x1, UR34                 // UR10:11 = act_own = rw_own + off_act
    LDCU.64 UR32, c[0x0][UR30+0x5a0]                    // rw_peer = rw[side ^ 1]
    UIMAD.WIDE.U32 UR8, UR0, 0x1, UR32                  // UR8:9 = act_peer = rw_peer + off_act
    // Phase 1 parallel setup: W0 counts die_sms, W12 claims all 512 TMEM cols
    BRA.U UP0, setup_warp12_alloc_tmem                  // W12: tcgen05.alloc (512 cols -> taddr == 0)
    BRA.U UP1, setup_init_mbarriers_and_cluster_sync    // Other warps join 4-warp mbarrier init & sync

    setup_warp0_count_die_sms:
    // Store permanent 16B zero slot (+0x7c0) & {die_sms, max_splits, my_rank} (+0x770)
    @P4 STS.128 [UR16+0x7c0], RZ                        // Permanent 16B zero slot (attention O[0..3] zeroing)
    MOV R28, RZ                                         // cnt_mine = 0
    UIADD3 UR30, UPT, UPT, UR22, 0x100, URZ             // sm_side end lo = sm_side + 256 (8 chunks of 32 B)
    setup_warp0_sm_side_loop:
    LDG.E.U8.CONSTANT R26, [R17.U32+UR22]               // Load sm_side[k*32 + lane]
    SHF.R.U32.HI R27, RZ, 0x7, R26                      // b >> 7 (waits LDG SB2 before UR22 update!)
    UIADD3.64 UR22, UPT, UPT, UR22, 0x20, URZ           // sm_side ptr += 32 (after LDG -> 0 UR WAR!)
    UISETP.NE.U32.AND UP0, UPT, UR22, UR30, UPT         // More 32-SM chunks? (hidden behind POPC -> 0-cy BRA!)
    ISETP.NE.U32.AND P0, PT, R26, 0xff, PT              // b != 0xff
    ISETP.EQ.U32.AND P0, PT, R27, UR24, P0              // && (b >> 7) == side
    VOTE.ANY R26, PT, P0                                // Ballot across 32 lanes
    POPC R26, R26                                       // Count matching SMs in chunk
    IADD3 R28, R28, R26, RZ                             // cnt_mine += popc
    BRA.U UP0, setup_warp0_sm_side_loop                 // Next 32-SM chunk (0-cy predicate stall!)
    LDC.U8 R29, c[0x3][R28+0xd00]                       // max_splits from c[0x3] max_attn_splits_by_die_sms[die_sms]
    MOV R30, UR25                                       // my_rank (saved at +0x778 for TEARDOWN)
    @P4 STS.128 [UR16+0x770], R28                       // Save {die_sms, max_splits, my_rank, _} (+0x770)
    BRA.U setup_init_mbarriers_and_cluster_sync         // Done W0 setup

    setup_warp12_alloc_tmem:
    // Hardware tcgen05.alloc (512/512 cols -> taddr == 0!) using neg-offset SMEM metadata [UR16-0x3ac]
    UMOV UR22, 0x10                                     // 16 units of 32 cols = 512 TMEM cols
    setup_tmem_alloc_retry:
    DEPBAR.LE SB0, 0x36                                 // Hardware alloc barrier check
    UTCATOMSWS.FIND_AND_SET.ALIGN UP1, UR20, UR22       // Claim all 512 TMEM columns (unit_idx == 0!)
    BRA.U UP1, setup_tmem_alloc_acquired                // Succeeded!
    NANOSLEEP 0x64                                      // Yield while waiting for TMEM pool
    BRA.U setup_tmem_alloc_retry                        // Retry alloc
    setup_tmem_alloc_acquired:
    LDC.64 R22, c[0x3][0xcc0]                           // {R22=0xffff (16-unit col mask), R23=0x1 (owner/relinquish)}
    @P4 ATOMS.OR RZ, [UR16-0x3ac], R22                  // Record allocated TMEM columns in metadata (+0x54)
    @P4 ATOMS.OR RZ, [UR16-0x3a8], R23                  // Record TMEM owner bit in metadata (+0x58)
    UVIRTCOUNT.DEALLOC.SMPOOL 0x80                      // tcgen05.relinquish_alloc_permit
    @P4 STS.U8 [UR16-0x3a4], R23                        // Mark alloc permit relinquished (+0x5c)

    setup_init_mbarriers_and_cluster_sync:
    // Parallel 4-warp 1-pass mbarrier init directly from c[0x3] k_mk.mbarrier_init_words[cluster_size-1]
    ISETP.LT.U32.AND P0, PT, R16.reuse, 0x80, PT        // Warps 0..3 (tid < 128) copy 127 mbarriers (R16.reuse!)
    ULEA UR28, UR27, 0xfffffc00, 0xa                    // c[0x3] mbarrier table base = (cluster_size - 1) * 1024 B
    LEA R28, R16.reuse, UR28, 0x3                       // c3_off = cl_off + tid * 8 (R16.reuse!)
    LEA R26, R16, UR16, 0x3                             // sm_off = smem + tid * 8 (clears R16 reuse)
    @P0 LDC.64 R22, c[0x3][R28]                         // Load pre-encoded SM100 mbarrier word
    @P0 STS.64 [R26], R22                               // Write mbarrier[tid]
    UISETP.GT.U32.AND UP0, UPT, UR27, 0x1, UPT          // Multi-CTA cluster active? (hoisted -> branchless UCGABAR!)
    FENCE.VIEW.ASYNC.S                                  // fence.mbarrier_init.release.cluster (part 1)
    SYNCS.CCTL.IVALL                                    // fence.mbarrier_init.release.cluster (part 2)
    BAR.SYNC 0x0                                        // Wait for W0 scalars, W12 TMEM, & W0..3 mbarriers
    @UP0 UCGABAR_ARV                                    // Predicated cluster barrier arrive (0 BRA!)
    @UP0 UCGABAR_WAIT                                   // Predicated cluster barrier wait (all peer mbarriers ready)
    CCTL.IVALL                                          // Invalidate L1 after cluster sync
    // Hoist global UR0..UR7, zeroed ring state, L2 policies & UR2UP warp dispatch ONCE
    LDCU.U8 UR32, c[0x3][UR17+0xf40]                    // warp_engine_dispatch_mask[warp] (hoisted -> 0-cy gap)
    LDS.64 R28, [UR16+0x770]                            // {R28=die_sms, R29=max_splits} from W0
    LDCU UR34, c[0x0][0x5e4]                            // mode (bit 0 = 2x periodic layer weight reuse)
    LDCU UR0, c[0x0][0x5e8]                             // num_steps (replaces off_act in UR0)
    ULOP3.LUT UP0, URZ, UR4, 0x1, UR34, 0x08, !UPT      // reuse_2x = (~n_layers & 1 & mode) != 0
    USHF.R.U32.HI UR3, URZ, 0x1, UR4                    // n_layers >> 1
    USEL UR3, UR3, UR4, UP0                             // UR3 = w_layers = reuse_2x ? (n_layers>>1) : n_layers
    UISETP.EQ.U32.AND UP0, UPT, UR0, URZ, UPT           // num_steps == 0?
    @UP0 UMOV UR0, 0x1                                  // UR0 = n_steps = max(1, num_steps)
    UR2UP UPR, UR32, 0x1e                               // UP1=W8..11, UP2=W12, UP3=W13, UP4=W14..15 (hoisted -> S1!)
    R2UR UR6, R28                                       // UR6 = die_sms (global invariant; hides UR2UP->BRA!)
    R2UR UR7, R29                                       // UR7 = max_splits (global invariant; hides UR2UP->BRA!)
    UMOV UR19, URZ                                      // Hoist task_seq = 0 (W0..7, W8..11, W12)
    LDCU.128 UR20, c[0x3][0xf60]                        // Zero UR20:23 (W12 stage/aph/acc, W8 kv_phase, W13 busy/par)
    LDCU.128 UR56, c[0x3][0xf60]                        // Zero UR56:59 (W12 UTCBAR hi, emb_flag, W13 finished)
    LDCU.64 UR44, c[0x3][0xca8]                         // Hoist evict_pol = {0, 0x12f00000} (L2::evict_first 1.0)
    LDCU.64 UR42, c[0x3][0xce0]                         // Hoist keep_pol = {0, 0x14f00000} (L2::evict_last 1.0)
    BRA.U UP4, engine_w14_w15_scheduler_and_poller      // Dispatch W14 & W15 (0-cy UR2UP stall!)
    BRA.U UP3, engine_w13_l2_prefetcher                 // Dispatch W13
    BRA.U UP2, engine_w12_tcgen05_mma                   // Dispatch W12
    BRA.U UP1, engine_w811_epilogues                    // Dispatch W8..11 (W0..7 falls through!)

    // =================================================================================================================
    // ENGINE 1: [W0..7] Direct Streaming TMEM Weight Loaders & Attn Helpers
    // =================================================================================================================
    // WHAT / WHY / HOW:
    //   Warps 0..7 form TWO disjoint 4-warp loader sets:
    //     - Set 0 (W0..3, set_id=0) owns even TMEM A-ring slots {0, 2, 4}
    //     - Set 1 (W4..7, set_id=1) owns odd  TMEM A-ring slots {1, 3, 5}
    //   Each warp q = warp & 3 owns 32 of the 128 TMEM rows (4 output rows x 8 K-stripes) and streams 32 KiB weight
    //   stages directly from L2/HBM into registers via 8x LDG.E.256 (with L2::evict_first desc[UR44] so streamed
    //   weights never pollute L2!) and straight into TMEM via 2x STTM.x32 — ZERO SMEM weight staging!
    //
    //   Cross-Iteration Software-Pipelined 3+3 Unpack (`STTM.x32 {R0}` + Dual-Pipe R13/R112 `.reuse`):
    //     Firing all 8x LDG.E.256 at once floods the SM's LSU queue and starves W13's L2 prefetch TMAs. Draining Batch
    //     0 (cols +0..+31) via STTM.x32 before firing Batch 1 (cols +32..+63) naturally paces HBM/L2 traffic. Explicit
    //     `{S4 W4 R- B-}` pins on Batch 0 guarantee 4-wide parallel LDG issue without false scoreboard serialization
    //     from `sass_sched`.
    //
    //   During long-context attention (`n_chunks >= 4`), W0..7 temporarily join W8..11
    //   (`attention_setup_split_geometry`) to form 3x 4-warp HMMA attention teams!
    //
    // Persistent Register Map (W0..7, all survive KIND_ATTN!):
    //   UR18    : q = warp & 3 (0..3)          UR19    : task_seq (TaskDesc seq)
    //   UR26:27 : {team_phase, w011_phase}        UR28    : set_id (0 or 1)
    //   UR29    : weight_stage_seq (monotonic stage seq)   UR30    : slot ({0,2,4}/{1,3,5})
    //   UR31    : monotonic lap (b0=phase)     UR58    : 0 (emb_flag, unused)
    //   R20:21  : w_own_lane = w[side] + (tid&127)*32 (64b lane base ptr)
    //   P5      : (q == 0) && (lane == 0) (gates REDG consumed_units & tq_take)
    //
    // Sync Contracts:
    //   - Waits:   tq_full[task_seq&3] (W14), a_empty[slot] (W12, skipped on lap==0)
    //   - Signals: tq_empty[task_seq&3] (W14), tq_take (early on last iter if P3), a_full[slot] (after
    //     FENCE.VIEW.ASYNC.T -> wakes W12), REDG.E.ADD consumed_units (+0xd80 -> advances W13 window!)
    // =================================================================================================================
    USHF.L.U32 UR36, UR24, 0x3, URZ                     // side * 8 B (hoisted -> hides USHF->LDCU.64!)
    USHF.R.U32.HI UR26, URZ, 0x2, UR17                  // slot = set_id = warp >> 2 ((slot & 1) == set_id always!)
    LDCU UR25, c[0x0][0x5e4]                            // Read mode (my_rank dead in W0..7; UR25 survives ATTN!)
    USHF.R.U32.HI UR25, URZ, 0xf, UR25                  // mode >> 15
    ULOP3.LUT UR25, UR25, 0x1, URZ, 0xc0, !UPT          // UR25 = skip_esc = (mode >> 15) & 1 (survives KIND_ATTN!)
    UIMAD UR37, UR3, 0x740, URZ                         // w_layers * 1856 (UR3 = w_layers hoisted from SETUP!)
    ULEA UR37, UR5, UR37, 0x1                           // total_stages = w_layers * 1856 + lm_tiles16 * 2
    LDCU.64 UR34, c[0x0][UR36+0x580]                    // w_own = w[side] (64b compressed body base)
    LDCU.64 UR32, c[0x0][UR36+0x5f0]                    // em_own = escape_meta[side] (64b)
    UIMAD.WIDE.U32 UR36, UR37, 0x20, UR32               // esc_pool_own = em_own + total_stages * 32 B (64b)
    MOV R18, UR32                                       // Hoist R18:19 = em_own (survives Dequeue & KIND_ATTN!)
    MOV R19, UR33                                       // em_own hi
    MOV R118, UR36                                      // Hoist R118:119 = esc_pool_own (survives Dequeue & ATTN!)
    MOV R119, UR37                                      // esc_pool_own hi
    ULOP3.LUT UR18, UR17, 0x3, URZ, 0xc0, !UPT          // q = warp & 3
    ISETP.EQ.U32.AND P5, PT, RZ, UR18, P4               // P5 = (q == 0) && (lane == 0) (gates REDG & tq_take)
    LOP3.LUT R20, R16, 0x7f, RZ, 0xc0, !PT              // tid & 127
    LEA R20, P0, R20, UR34, 0x5                         // R20 = w_own_lane lo = w_own.lo + (tid&127)*32 (carry -> P0)
    IADD3.X R21, PT, PT, RZ, UR35, RZ, P0, !PT          // R21 = w_own_lane hi
    LDCU.128 UR28, c[0x3][0xf60]                        // {team_phase=0, w011_phase=0, stage_seq=0, lap=0}

    // ---- Unified W0..12 Reducible Outer Loop Header & Single TaskDesc Dequeue ----
    // WHY SHARED BY ALL 13 COMPUTE WARPS (W0..7, W8..11, W12):
    //   Every compute warp consumes the exact same 16B TaskDesc {w0,w1,w2,w3} from SMEM tq[task_seq & 3]. Sharing one
    //   dequeue & bit-unpack block saves ~120 SASS instructions, keeps the CFG 100% reducible, and guarantees W0..7,
    //   W8..11, and W12 stay lock-stepped on the exact same task stream!
    compute_task_dequeue_loop:
    UISETP.NE.U32.AND UP0, UPT, UR58, URZ, UPT          // W8..11 emb_flag != 0? (hoisted -> hides UISETP->BRA!)
    ULOP3.LUT UR40, UR19, 0x3, URZ, 0xc0, !UPT          // task_slot = task_seq & 3 (4-entry TaskDesc ring)
    USHF.R.U32.HI UR47, URZ, 0x2, UR19                  // task_seq >> 2 (ring lap count)
    USHF.L.U32 UR47, UR47, 0x1f, URZ                    // Phase bit (bit 31) for tq_full[task_slot]
    ULEA UR50, UR40, UR16, 0x4                          // smem + task_slot * 16 (tq at +0x400; hoisted before wait!)
    ULEA UR40, UR40, UR16, 0x3                          // smem + task_slot * 8 (tq_full +0xa0, tq_empty +0xc0)
    MOV R28, UR47                                       // Phase parity in R28 (avoids WAR with LDS.128 R24!)
    BRA.U UP0, w811_embed_token_lookup                  // Run 4-warp embedding iff armed (0-cy stall, 99.99% NT!)
    compute_wait_task_queue_full:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR40+0xa0], R28  // Poll tq_full[task_slot] for next TaskDesc
    @!P0 BRA.U.ANY compute_wait_task_queue_full          // Retry if any lane saw incomplete (!(all P0) == any !P0)
    LDS.128 R24, [UR50+0x400]                            // Load 16B TaskDesc immediately (0 ULEA, 0 R24 WAR!)
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR40+0xc0], RZ    // Release tq_empty[task_slot] to W14 (UR40 != UR49!)
    R2UR UR47, R24                                       // (td.layer << 16) | td.kind
    R2UR UR49, R25                                       // (td.stages_in_task << 16) | td.tile_idx (parallel R2UR!)
    R2UR UR51, R26                                       // (td.step << 16) | td.task_flags (parallel R2UR!)
    UIADD3 UR19, UPT, UPT, UR19, 0x1, URZ                // ++task_seq (hides R2UR latency!)
    UISETP.EQ.U32.AND UP1, UPT, UR17, 0xc, UPT           // UP1 = W12 (0 dep on R24 -> eliminates 43-cy c[0x3]+UR2UP!)
    UISETP.GE.U32.AND UP3, UPT, UR17, 0x8, UPT           // UP3 = W8..11 base (0 dep on R24!)
    USHF.R.U32.HI UR48, URZ, 0x10, UR47                  // UR48 = td.layer
    ULOP3.LUT UR47, UR47, 0xffff, URZ, 0xc0, !UPT        // UR47 = td.kind (0..7)
    UISETP.NE.U32.AND UP3, UPT, UR47, 0x1, UP3           // UP3 = W8..11 && !KIND_ATTN
    UISETP.EQ.U32.AND UP2, UPT, UR47, 0x1, UPT           // UP2 = KIND_ATTN
    UISETP.GE.U32.OR  UP2, UPT, UR47, 0x6, UP2           // UP2 = KIND_ATTN || KIND_STEP_END || KIND_DONE (cold!)
    USHF.R.U32.HI UR50, URZ, 0x10, UR49                  // UR50 = td.stages_in_task (hides UISETP->BRA!)
    ULOP3.LUT UR49, UR49, 0xffff, URZ, 0xc0, !UPT        // UR49 = td.tile_idx (hides UISETP->BRA!)
    USHF.R.U32.HI UR52, URZ, 0x10, UR51                  // UR52 = td.step (hides UISETP->BRA!)
    ULOP3.LUT UR51, UR51, 0xffff, URZ, 0xc0, !UPT        // UR51 = td.task_flags (hides UISETP->BRA!)
    BRA.U UP1, w12_dispatch_task                         // 1st: W12 tcgen05 engine (0-cy stall, -30 cy vs c[0x3]!)
    BRA.U UP3, w811_dispatch_task                        // 2nd: W8..11 epilogues (saves 1 BRA/task!)
    BRA.U UP2, compute_dispatch_attn_or_w07_ctrl         // 3rd: Rare ATTN / W0..7 STEP_END / DONE (W0..7 GEMV falls!)
    R2UR UR55, R27                                       // UR55 = td.base_stage (W0..7 only)
    ULOP3.LUT UR38, UR30, 0x1, UR26, 0x48, !UPT          // c0 = (weight_stage_seq ^ slot) & 1 ((slot & 1) == set_id!)
    ULOP3.LUT UR33, UR51, 0x2, URZ, 0xc0, !UPT           // kFlagW07Take (hoisted -> hides ULOP3->ISETP P3!)
    USHF.R.U32.HI UR39, URZ, 0x1, UR50                   // stage_iters = stages_in_task >> 1
    USHF.R.U32.HI UR40, URZ, UR47, 0x29                  // bit0 = 1 for QKV(0)/GU(3)/LM(5), 0 for O(2)/DOWN(4)
    ISETP.NE.U32.AND P2, PT, RZ, UR38, P5                // P2 = (c0 == 1) && P5 (hoisted for post-loop REDG!)
    ULOP3.LUT UR38, UR38, UR24, UR40, 0x78, !UPT         // stage_kc = c0 ^ (side & bit0(0x29 >> kind))
    UIADD3 UR30, UPT, UPT, UR30, UR50, URZ               // weight_stage_seq += stages_in_task (interleaved!)
    UIADD3 UR40, UPT, UPT, UR55, UR38, URZ               // stage_idx0 = base_stage + stage_kc
    ISETP.NE.U32.AND P3, PT, RZ, UR33, P2                // P3 = (c0 == 1) && kFlagW07Take && P5
    MOV R22, UR40                                        // Stage index for 64b IMAD.WIDE
    USHF.L.U32 UR40, UR40, 0x5, URZ                      // stage_idx0 * 32 B (StageWarpMeta stride)
    ULEA UR40, UR18, UR40, 0x3                           // stage_idx0 * 32 + q * 8 -> &em_own[stage_idx0][q]
    IMAD.WIDE.U32 R22, R22, 0x6000, R20                  // weight_ptr (64b) = w_own_lane + stage_idx0 * 24576 (24 KiB!)
    IADD3 R28, P0, PT, R18, UR40, RZ                    // em_own + stage_idx0*32 + q*8 lo
    IADD3.X R29, PT, PT, R19, RZ, RZ, P0, !PT           // hi
    IMAD.WIDE.U32 R28, R17, 0x40, R28                   // lane i -> iter i meta (+64 B/iter)
    ISETP.LT.U32.AND P0, PT, R17, UR39, PT              // Active lanes = 0..stage_iters-1 (1..4)
    UMOV UR32, URZ                                      // iter_idx = 0 (lane-sharded meta SHFL)
    // Iter-0 Batch 0 + ALL iters' StageWarpMeta issued ONCE pre-loop (0 LDG.E.64 in loop!)
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R36, R32, desc[UR44][R22.64] {S4 W4 R- B0,1,2,3,4,5}  // H0 low s4=0
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R44, R40, desc[UR44][R22.64+0x1000] {S4 W4 R- B-}     // H0 low s4=1
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R68, R64, desc[UR44][R22.64+0x4000] {S4 W4 R- B-}     // H0 nib n2=0
    @P0 LDG.E.64 R30, desc[UR42][R28.64] {S1 W3 R- B-}  // ALL 1..4 iters StageWarpMeta (W3 keep)
    w07_stream_weight_stage_loop:
    MOV R25, UR32                                       // iter_idx for lane-sharded meta SHFL
    UIADD3 UR32, UPT, UPT, UR32, 0x1, URZ               // ++iter_idx
    USHF.L.U32 UR54, UR26, 0x6, URZ                     // a_slot = slot << 6 (taddr == 0!)
    ULEA UR34, UR26, UR16, 0x3                          // a_full_mb; a_empty_mb = [UR34+0x30]
    UIADD3 UR39, UPT, UPT, UR39, -0x1, URZ              // --stage_iters
    UISETP.EQ.U32.AND UP4, UPT, UR39, URZ, UPT          // UP4 = is_last_iter
    USHF.L.U32 UR33, UR31, 0x1f, URZ                    // expect_phase = lap<<31 (bit63 flipped)
    ISETP.EQ.U32.AND P1, PT, RZ, UR39, P3               // P1 = is_last_iter && P3 (early tq_take)
    ISETP.NE.U32.AND P6, PT, RZ, UR39, PT               // P6 = !last_iter (gates next Batch 0)
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R52, R48, desc[UR44][R22.64+0x2000] {S4 W5 R- B-}  // H1 low s4=2
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R60, R56, desc[UR44][R22.64+0x3000] {S4 W5 R- B-}  // H1 low s4=3
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R76, R72, desc[UR44][R22.64+0x5000] {S1 W5 R2 B-}  // H1 nib n2=1
    SHFL.IDX PT, R28, R30, R25, 0x1f {S2 W1 R- B1,3}    // R28 = warp_esc_off (B3 once on iter 0!)
    SHFL.IDX PT, R29, R31, R25, 0x1f {S2 W1 R- B-}      // R29 = (hb << 24) | esc_cnt
    PRMT R112, R29.reuse, 0x3333, RZ {S2 W- R- B1}      // Even hb4 (wait SHFL W1) -> R112
    PRMT R13,  R29.reuse, 0x3333, RZ                    // Odd  high_byte_base4 -> R13
    @P1 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x3f8], RZ  // Release W14 throttle mbar (+0x3f8)
    LOP3.LUT R26, R29, 0xffffff, RZ, 0xc0, !PT          // esc_cnt = hb_cnt & 0xFFFFFF
    R2UR UR36, R26                                      // UR36 = esc_cnt
    @P4 R2UR UR35, R28                                  // Save warp_esc_off -> UR35
    LOP3.LUT R113, R64, 0x87878787, RZ, 0xc0, !PT {S2 W- R- B4}  // LO mask -> odd R113 (explicit B4) [ALU]
    LOP3.LUT R115, R65, 0x87878787, RZ, 0xc0, !PT       // LO mask -> odd R115 [ALU]
    LOP3.LUT R117, R66, 0x87878787, RZ, 0xc0, !PT       // LO mask -> odd R117 [ALU]
    LOP3.LUT R15,  R67, 0x87878787, RZ, 0xc0, !PT       // LO mask -> odd R15  [ALU]
    SHF.R.W.U32 R64, R64, 0x4, R64                      // rotr4 (even nib pre-R112.reuse) [ALU]
    IMAD.IADD R113, R112.reuse, 0x1, R113               // LO +base4 [FMA]
    SHF.R.W.U32 R65, R65, 0x4, R65                      // rotr4 (odd nib keeps R112.reuse) [ALU]
    IMAD.IADD R115, R112.reuse, 0x1, R115               // LO +base4 [FMA]
    SHF.R.W.U32 R67, R67, 0x4, R67                      // rotr4 (odd nib keeps R112.reuse) [ALU]
    IMAD.IADD R117, R112.reuse, 0x1, R117               // LO +base4 [FMA]
    LOP3.LUT R116, R65, 0x87878787, RZ, 0xc0, !PT       // HI mask (odd nib keeps R112.reuse)
    IMAD.IADD R15, R112, 0x1, R15                       // LO +base4 (clears R112.reuse) [FMA]
    SHF.R.W.U32 R66, R66, 0x4, R66                      // rotr4 [ALU]
    LOP3.LUT R114, R64, 0x87878787, RZ, 0xc0, !PT       // HI mask -> even R114 [ALU]
    LOP3.LUT R14,  R66, 0x87878787, RZ, 0xc0, !PT       // HI mask -> even R14  [ALU]
    LOP3.LUT R12,  R67, 0x87878787, RZ, 0xc0, !PT       // HI mask -> even R12  [ALU]
    PRMT R80,  R32.reuse, 0x5140, R113.reuse            // LO pack (w0,w1) [ALU]
    IMAD.IADD R114, R13.reuse, 0x1, R114                // HI +base4 (odd R13 b1 -> 0 conf) [FMA]
    PRMT R81,  R32, 0x7362, R113                        // LO pack (w2,w3) [ALU]
    PRMT R84,  R34.reuse, 0x5140, R115.reuse            // LO pack (w0,w1) [ALU]
    IMAD.IADD R116, R13.reuse, 0x1, R116                // HI +base4 (R13.reuse hit) [FMA]
    PRMT R85,  R34, 0x7362, R115 {S2 Y}                 // LO pack (w2,w3) [ALU]
    PRMT R88,  R36.reuse, 0x5140, R117.reuse            // LO pack (w0,w1) [ALU]
    IMAD.IADD R14,  R13.reuse, 0x1, R14                 // HI +base4 (R13.reuse hit) [FMA]
    PRMT R89,  R36, 0x7362, R117                        // LO pack (w2,w3) [ALU]
    PRMT R92, R38.reuse, 0x5140, R15.reuse              // LO pack (w0,w1) [ALU]
    IMAD.IADD R12,  R13, 0x1, R12                       // HI +base4 (clr R13.reuse) [FMA]
    PRMT R93, R38, 0x7362, R15 {S2 Y}                   // LO pack (w2,w3) [ALU]
    UISETP.NE.U32.AND UP3, UPT, UR36, URZ, UPT          // UP3 = (escape_count != 0) (UR36 ready!)
    PRMT R82,  R33.reuse, 0x5140, R114.reuse            // HI pack (w4,w5) [ALU]
    ISETP.LT.U32.AND P0, PT, R17.reuse, UR36, PT        // P0 = (lane < escape_count) (early -> 0 stall!)
    PRMT R83,  R33, 0x7362, R114                        // HI pack (w6,w7) [ALU]
    IADD3 R25, R28, R17, RZ                             // esc_idx = warp_esc_off+lane (from SHFL R28)
    PRMT R86,  R35.reuse, 0x5140, R116.reuse            // HI pack (w4,w5) [ALU]
    IMAD.WIDE.U32 R26, R25, 0x4, R118                   // esc_ptr = esc_pool + esc_idx*4 [FMA]
    PRMT R87,  R35, 0x7362, R116                        // HI pack (w6,w7) [ALU]
    UISETP.EQ.U32.AND UP3, UPT, UR25, URZ, UP3          // && (skip_esc == 0)
    PRMT R90, R37.reuse, 0x5140, R14.reuse              // HI pack (w4,w5) [ALU]
    ISETP.EQ.U32.AND P0, PT, RZ, UR25, P0               // && skip_esc==0 (early -> 0 LDG stall)
    PRMT R91, R37, 0x7362, R14                          // HI pack (w6,w7) [ALU]
    PRMT R94, R39.reuse, 0x5140, R12.reuse              // HI pack (w4,w5) [ALU]
    PRMT R95, R39, 0x7362, R12                          // HI pack (w6,w7) [ALU]
    @P0 LDG.E R24, desc[UR42][R26.64] {S1 W1 R- B-}     // 0-stall escape prefetch -> R24 (W1)
    LOP3.LUT R113, R68, 0x87878787, RZ, 0xc0, !PT       // LO mask -> odd R113 [ALU]
    LOP3.LUT R115, R69, 0x87878787, RZ, 0xc0, !PT       // LO mask -> odd R115 [ALU]
    LOP3.LUT R117, R70, 0x87878787, RZ, 0xc0, !PT       // LO mask -> odd R117 [ALU]
    LOP3.LUT R15,  R71, 0x87878787, RZ, 0xc0, !PT       // LO mask -> odd R15  [ALU]
    SHF.R.W.U32 R68, R68, 0x4, R68                      // rotr4 (even nib pre-R112.reuse) [ALU]
    IMAD.IADD R113, R112.reuse, 0x1, R113               // LO +base4 [FMA]
    SHF.R.W.U32 R69, R69, 0x4, R69                      // rotr4 (odd nib keeps R112.reuse) [ALU]
    IMAD.IADD R115, R112.reuse, 0x1, R115               // LO +base4 [FMA]
    SHF.R.W.U32 R71, R71, 0x4, R71                      // rotr4 (odd nib keeps R112.reuse) [ALU]
    IMAD.IADD R117, R112.reuse, 0x1, R117               // LO +base4 [FMA]
    LOP3.LUT R116, R69, 0x87878787, RZ, 0xc0, !PT       // HI mask (odd nib keeps R112.reuse)
    IMAD.IADD R15, R112, 0x1, R15                       // LO +base4 (clears R112.reuse) [FMA]
    SHF.R.W.U32 R70, R70, 0x4, R70                      // rotr4 [ALU]
    LOP3.LUT R114, R68, 0x87878787, RZ, 0xc0, !PT       // HI mask -> even R114 [ALU]
    LOP3.LUT R14,  R70, 0x87878787, RZ, 0xc0, !PT       // HI mask -> even R14  [ALU]
    LOP3.LUT R12,  R71, 0x87878787, RZ, 0xc0, !PT       // HI mask -> even R12  [ALU]
    PRMT R96,  R40.reuse, 0x5140, R113.reuse            // LO pack (w0,w1) [ALU]
    IMAD.IADD R114, R13.reuse, 0x1, R114                // HI +base4 (odd R13 b1 -> 0 conf) [FMA]
    PRMT R97,  R40, 0x7362, R113                        // LO pack (w2,w3) [ALU]
    PRMT R100,  R42.reuse, 0x5140, R115.reuse           // LO pack (w0,w1) [ALU]
    IMAD.IADD R116, R13.reuse, 0x1, R116                // HI +base4 (R13.reuse hit) [FMA]
    PRMT R101,  R42, 0x7362, R115 {S2 Y}                // LO pack (w2,w3) [ALU]
    PRMT R104,  R44.reuse, 0x5140, R117.reuse           // LO pack (w0,w1) [ALU]
    IMAD.IADD R14,  R13.reuse, 0x1, R14                 // HI +base4 (R13.reuse hit) [FMA]
    PRMT R105,  R44, 0x7362, R117                       // LO pack (w2,w3) [ALU]
    PRMT R108, R46.reuse, 0x5140, R15.reuse             // LO pack (w0,w1) [ALU]
    IMAD.IADD R12,  R13, 0x1, R12                       // HI +base4 (clr R13.reuse) [FMA]
    PRMT R109, R46, 0x7362, R15 {S2 Y}                  // LO pack (w2,w3) [ALU]
    PRMT R98,  R41.reuse, 0x5140, R114.reuse            // HI pack (w4,w5) [ALU]
    PRMT R99,  R41, 0x7362, R114                        // HI pack (w6,w7) [ALU]
    PRMT R102,  R43.reuse, 0x5140, R116.reuse           // HI pack (w4,w5) [ALU]
    PRMT R103,  R43, 0x7362, R116 {S2 Y}                // HI pack (w6,w7) [ALU]
    PRMT R106, R45.reuse, 0x5140, R14.reuse             // HI pack (w4,w5) [ALU]
    PRMT R107, R45, 0x7362, R14                         // HI pack (w6,w7) [ALU]
    PRMT R110, R47.reuse, 0x5140, R12.reuse             // HI pack (w4,w5) [ALU]
    PRMT R111, R47, 0x7362, R12                         // HI pack (w6,w7) [ALU]
    // Overlapped a_empty wait right before STTM #0: 100% of Batch 0/1 + Half-0 unpack ran in parallel with W12 MMA!
    MOV R25, UR33                                       // expect_phase_bit for a_empty TRYWAIT
    w07_wait_tmem_slot_empty:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR34+0x30], R25  // Poll a_empty[slot] (0-BRA lap-0 pass)
    @!P0 BRA.U.ANY w07_wait_tmem_slot_empty              // Retry until W12 frees slot (0 VOTEU!)
    STTM.x32 tmem[UR54], R80 {S1 W- R0 B-}               // Store Half 0 (cols +0..+31) -> TMEM
    UIADD3 UR26, UPT, UPT, UR26, 0x2, URZ                // slot += 2
    UISETP.GE.U32.AND UP0, UPT, UR26, 0x6, UPT           // slot >= 6?
    IADD3 R22, P0, PT, R22, 0xc000, RZ                   // weight_ptr += 49152 (2 compressed stages) lo
    IADD3.X R23, PT, PT, R23, RZ, RZ, P0, !PT            // weight_ptr hi
    @UP0 UIADD3 UR26, UPT, UPT, UR26, -0x6, URZ          // Wrap slot to 0..5
    @UP0 UIADD3 UR31, UPT, UPT, UR31, 0x1, URZ           // Advance monotonic lap on wrap
    @P6 LDG.E.NA.ENL2.LTC256B.256.CONSTANT R36, R32, desc[UR44][R22.64] {S4 W4 R- B-}         // Next H0 low
    @P6 LDG.E.NA.ENL2.LTC256B.256.CONSTANT R44, R40, desc[UR44][R22.64+0x1000] {S4 W4 R- B-}  // Next H0 low
    @P6 LDG.E.NA.ENL2.LTC256B.256.CONSTANT R68, R64, desc[UR44][R22.64+0x4000] {S1 W4 R- B-}  // Next H0 nib
    LOP3.LUT R113, R72, 0x87878787, RZ, 0xc0, !PT {S2 W- R- B5}  // LO mask -> odd R113 (explicit B5) [ALU]
    LOP3.LUT R115, R73, 0x87878787, RZ, 0xc0, !PT        // LO mask -> odd R115 [ALU]
    LOP3.LUT R117, R74, 0x87878787, RZ, 0xc0, !PT        // LO mask -> odd R117 [ALU]
    LOP3.LUT R15,  R75, 0x87878787, RZ, 0xc0, !PT        // LO mask -> odd R15  [ALU]
    SHF.R.W.U32 R72, R72, 0x4, R72                       // rotr4 (even nib pre-R112.reuse) [ALU]
    IMAD.IADD R113, R112.reuse, 0x1, R113                // LO +base4 [FMA]
    SHF.R.W.U32 R73, R73, 0x4, R73                       // rotr4 (odd nib keeps R112.reuse) [ALU]
    IMAD.IADD R115, R112.reuse, 0x1, R115                // LO +base4 [FMA]
    SHF.R.W.U32 R75, R75, 0x4, R75                       // rotr4 (odd nib keeps R112.reuse) [ALU]
    IMAD.IADD R117, R112.reuse, 0x1, R117                // LO +base4 [FMA]
    LOP3.LUT R116, R73, 0x87878787, RZ, 0xc0, !PT        // HI mask (odd nib keeps R112.reuse)
    IMAD.IADD R15, R112, 0x1, R15                        // LO +base4 (clears R112.reuse) [FMA]
    SHF.R.W.U32 R74, R74, 0x4, R74                       // rotr4 [ALU]
    LOP3.LUT R114, R72, 0x87878787, RZ, 0xc0, !PT        // HI mask -> even R114 [ALU]
    LOP3.LUT R14,  R74, 0x87878787, RZ, 0xc0, !PT        // HI mask -> even R14  [ALU]
    LOP3.LUT R12,  R75, 0x87878787, RZ, 0xc0, !PT        // HI mask -> even R12  [ALU]
    PRMT R80,  R48.reuse, 0x5140, R113.reuse             // LO pack (w0,w1) [ALU]
    IMAD.IADD R114, R13.reuse, 0x1, R114                 // HI +base4 (odd R13 b1 -> 0 conf) [FMA]
    PRMT R81,  R48, 0x7362, R113                         // LO pack (w2,w3) [ALU]
    PRMT R84,  R50.reuse, 0x5140, R115.reuse             // LO pack (w0,w1) [ALU]
    IMAD.IADD R116, R13.reuse, 0x1, R116                 // HI +base4 (R13.reuse hit) [FMA]
    PRMT R85,  R50, 0x7362, R115 {S2 Y}                  // LO pack (w2,w3) [ALU]
    PRMT R88,  R52.reuse, 0x5140, R117.reuse             // LO pack (w0,w1) [ALU]
    IMAD.IADD R14,  R13.reuse, 0x1, R14                  // HI +base4 (R13.reuse hit) [FMA]
    PRMT R89,  R52, 0x7362, R117                         // LO pack (w2,w3) [ALU]
    PRMT R92, R54.reuse, 0x5140, R15.reuse               // LO pack (w0,w1) [ALU]
    IMAD.IADD R12,  R13, 0x1, R12                        // HI +base4 (clr R13.reuse) [FMA]
    PRMT R93, R54, 0x7362, R15 {S2 Y}                    // LO pack (w2,w3) [ALU]
    PRMT R82,  R49.reuse, 0x5140, R114.reuse             // HI pack (w4,w5) [ALU]
    PRMT R83,  R49, 0x7362, R114                         // HI pack (w6,w7) [ALU]
    PRMT R86,  R51.reuse, 0x5140, R116.reuse             // HI pack (w4,w5) [ALU]
    PRMT R87,  R51, 0x7362, R116 {S2 Y}                  // HI pack (w6,w7) [ALU]
    PRMT R90, R53.reuse, 0x5140, R14.reuse               // HI pack (w4,w5) [ALU]
    PRMT R91, R53, 0x7362, R14                           // HI pack (w6,w7) [ALU]
    PRMT R94, R55.reuse, 0x5140, R12.reuse               // HI pack (w4,w5) [ALU]
    PRMT R95, R55, 0x7362, R12 {S2 Y}                    // HI pack (w6,w7) [ALU]
    LOP3.LUT R113, R76, 0x87878787, RZ, 0xc0, !PT        // LO mask -> odd R113 [ALU]
    LOP3.LUT R115, R77, 0x87878787, RZ, 0xc0, !PT        // LO mask -> odd R115 [ALU]
    LOP3.LUT R117, R78, 0x87878787, RZ, 0xc0, !PT        // LO mask -> odd R117 [ALU]
    LOP3.LUT R15,  R79, 0x87878787, RZ, 0xc0, !PT        // LO mask -> odd R15  [ALU]
    SHF.R.W.U32 R76, R76, 0x4, R76                       // rotr4 (even nib pre-R112.reuse) [ALU]
    IMAD.IADD R113, R112.reuse, 0x1, R113                // LO +base4 [FMA]
    SHF.R.W.U32 R77, R77, 0x4, R77                       // rotr4 (odd nib keeps R112.reuse) [ALU]
    IMAD.IADD R115, R112.reuse, 0x1, R115                // LO +base4 [FMA]
    SHF.R.W.U32 R79, R79, 0x4, R79                       // rotr4 (odd nib keeps R112.reuse) [ALU]
    IMAD.IADD R117, R112.reuse, 0x1, R117                // LO +base4 [FMA]
    LOP3.LUT R116, R77, 0x87878787, RZ, 0xc0, !PT        // HI mask (odd nib keeps R112.reuse)
    IMAD.IADD R15, R112, 0x1, R15                        // LO +base4 (clears R112.reuse) [FMA]
    SHF.R.W.U32 R78, R78, 0x4, R78                       // rotr4 [ALU]
    LOP3.LUT R114, R76, 0x87878787, RZ, 0xc0, !PT        // HI mask -> even R114 [ALU]
    LOP3.LUT R14,  R78, 0x87878787, RZ, 0xc0, !PT        // HI mask -> even R14  [ALU]
    LOP3.LUT R12,  R79, 0x87878787, RZ, 0xc0, !PT        // HI mask -> even R12  [ALU]
    PRMT R96,  R56.reuse, 0x5140, R113.reuse             // LO pack (w0,w1) [ALU]
    IMAD.IADD R114, R13.reuse, 0x1, R114                 // HI +base4 (odd R13 b1 -> 0 conf) [FMA]
    PRMT R97,  R56, 0x7362, R113                         // LO pack (w2,w3) [ALU]
    PRMT R100,  R58.reuse, 0x5140, R115.reuse            // LO pack (w0,w1) [ALU]
    IMAD.IADD R116, R13.reuse, 0x1, R116                 // HI +base4 (R13.reuse hit) [FMA]
    PRMT R101,  R58, 0x7362, R115 {S2 Y}                 // LO pack (w2,w3) [ALU]
    PRMT R104,  R60.reuse, 0x5140, R117.reuse            // LO pack (w0,w1) [ALU]
    IMAD.IADD R14,  R13.reuse, 0x1, R14                  // HI +base4 (R13.reuse hit) [FMA]
    PRMT R105,  R60, 0x7362, R117                        // LO pack (w2,w3) [ALU]
    PRMT R108, R62.reuse, 0x5140, R15.reuse              // LO pack (w0,w1) [ALU]
    IMAD.IADD R12,  R13, 0x1, R12                        // HI +base4 (clr R13.reuse) [FMA]
    PRMT R109, R62, 0x7362, R15 {S2 Y}                   // LO pack (w2,w3) [ALU]
    PRMT R98,  R57.reuse, 0x5140, R114.reuse             // HI pack (w4,w5) [ALU]
    PRMT R99,  R57, 0x7362, R114                         // HI pack (w6,w7) [ALU]
    PRMT R102,  R59.reuse, 0x5140, R116.reuse            // HI pack (w4,w5) [ALU]
    PRMT R103,  R59, 0x7362, R116 {S2 Y}                 // HI pack (w6,w7) [ALU]
    PRMT R106, R61.reuse, 0x5140, R14.reuse              // HI pack (w4,w5) [ALU]
    PRMT R107, R61, 0x7362, R14                          // HI pack (w6,w7) [ALU]
    PRMT R110, R63.reuse, 0x5140, R12.reuse              // HI pack (w4,w5) [ALU]
    PRMT R111, R63, 0x7362, R12                          // HI pack (w6,w7) [ALU]
    STTM.x32 tmem[UR54+0x20], R80 {S1 W- R0 B-}          // Store Half 1 (cols +32..+63) -> TMEM
    BRA.U UP3, w07_patch_escapes_cold                    // 64.4% cnt==0 falls straight through (0 taken BRA!)
    FENCE.VIEW.ASYNC.T                                   // Fence both STTM.x32 before a_full
    w07_signal_weight_slot_full:
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR34], RZ        // Signal W12 a_full[slot] ready
    BRA.U !UP4, w07_stream_weight_stage_loop            // Next stage
    ULEA UR33, UR50, UR50, 0x1                          // 3 * stages_in_task (exact 3:4 units)
    MOV R27, UR33                                       // 3 * stages_in_task -> consumed_units
    @P2 REDG.E.ADD.STRONG.GPU [RZ.U32+UR10+0xd80], R27  // Advance consumed_units once per task for W13
    BRA.U compute_task_dequeue_loop                     // Next task

    w07_exit_attention_restore_phases:
    R2UR UR28, R94                                      // Save team_phase in UR28 (zero SMEM!)
    R2UR UR29, R95                                      // Save w011_phase in UR29 (zero SMEM!)
    BRA.U compute_task_dequeue_loop                     // All W0..7 GEMV state survived intact -> resume!


    // =================================================================================================================
    // ENGINE 2: [W12] tcgen05 Tensor Core Engine (F=8 Fake-M, 100% Uniform UR)
    // =================================================================================================================
    // WHAT / WHY / HOW:
    //   Warp 12 is the SOLE warp issuing Blackwell tcgen05 tensor-core ops. Every counter, ring pointer, and SMEM/TMEM
    //   descriptor lives in uniform registers (UR) -> ZERO R2UR transitions per stage!
    //   For each 1024-K GEMV stage (`c = 0..td.stages_in_task-1`):
    //     1. Wait for W0..7's `a_full[stage]` and W15's `act_full`/`act_lm_full` (caching seen chunks in `UR14`/`UR15`
    //        bitmasks so repeated tasks in the same epoch never re-poll an already-arrived activation chunk!).
    //     2. On the first stage of a sub-tile, wait `d_empty[accum_slot]` from W8..11.
    //     3. Issue 8x `UTCHMMA` (M=128, N=8, K=16, BF16->FP32) in two 4-MMA bursts (`K[0..511]` and `K[512..1023]`),
    //        advancing B-SMEM smem_desc by +16 (256 B = 128 BF16) and TMEM A-col by +8 per K-step.
    //     4. Commit asynchronously via `UTCBAR`: releases `a_empty[stage]` back to W0..7 after every stage, and commits
    //        `d_full[accum_slot]` to W8..11 on the final stage of each sub-tile.
    //     5. Unified 2-pass ring recycler (`w12_recycle_ring_loop`): once an epoch `epoch` or LM step finishes, signals
    //        `layer_free[epoch&3]` / `lm_free[step&1]` on cluster rank 0 (via `UR59` rank-0 SMEM base) so W15 can reuse
    //        ring slots safely across multi-CTA clusters.
    //
    // Live-in (from SETUP):
    //   UR16    : CTA SMEM base          UR19    : task_seq = 0 (shared dequeue)
    //   UR24    : side (0 or 1)          R30     : n_steps (>= 1)
    //   P4      : (lane == 0)            (taddr == 0 invariant, dcol_base = 0x1c0)
    //
    // Persistent Register Map (100% Uniform UR — zero vector regs across stages!):
    //   UR12    : hoisted act_ring[0] smem_desc base  UR14:15 : {act_seen, lm_seen} masks
    //   UR19    : task_seq (TaskDesc seq)             UR20    : A-ring stage (0..5)
    //   UR24    : side (0 or 1)                   UR25    : a_full MSB phase bit
    //   UR26:27 : {accum_slot (0..3), d_empty_phase}    UR28..31: {tile_iter, act_seen_epoch,
    //                                                        lm_seen_step, done_epoch}
    //   UR32    : done_lm_step (freed)            UR41/43/45: hoisted B desc hi (0x4008)
    //   UR54:55 : {0 (C-skip), 0x08020490 idesc}  UR57    : 0 (UTCBAR hi word)
    //   UR59    : rank-0 mapped SMEM base         UR60:61 : {n_layers, n_steps}
    //   UR62:63 : {max_free_ep, max_free_lm} (signed; negative => never fires)
    //
    // Sync Contracts:
    //   - Waits:   tq_full[task_seq&3] (W14), d_empty[accum_slot] (W8..11),
    //              a_full[stage] (W0..7), act_full/act_lm_full[b][chunk_id] (W15)
    //   - Signals: tq_empty[task_seq&3] (W14), tq_take (when !kFlagW07Take), a_empty[stage] (UTCBAR -> W0..7),
    //     d_full[accum_slot] (UTCBAR -> W8..11), layer_free[epoch&3] / lm_free[step&1] on rank 0
    //     (W15)
    // =================================================================================================================
    engine_w12_tcgen05_mma:
    // ---- Prologue: hoist invariant tcgen05 descriptors, ring state & uniform limits ----
    LDCU.128 UR40, c[0x3][0xcd0]                        // Hoist B[0..1] SMEM desc hi UR41=UR43=0x4008 (SBO=8)
    UMOV UR45, 0x4008                                   // Hoist B[2] SMEM desc hi UR45=0x4008
    LDCU.64 UR54, c[0x3][0xca0]                         // Hoist {UR54=0 (C-skip), UR55=0x8020490 (idesc)}
    UIMAD UR62, UR4, UR0, -0x4                          // UR62 = max_free_ep = n_layers * n_steps - 4 (signed)
    UIADD3 UR63, UPT, UPT, UR0, -0x2, URZ               // UR63 = max_free_lm = n_steps - 2 (signed)
    LDCU.64 UR60, c[0x3][0xc98]                         // {UR60=act_seen_mask=0, UR61=lm_seen_mask=0}
    LDCU.64 UR26, c[0x3][0xc90]                         // {UR26=scratch=0, UR27=d_empty_phase=0 (bit-63 pre-flipped!)}
    LDCU.128 UR28, c[0x3][0xf70]                        // {act_seen_epoch, lm_seen_step, done_epoch, done_lm_step} = -1
    BRA.U compute_task_dequeue_loop                     // Enter unified W0..12 TaskDesc dequeue!

    // ---- Post-Dequeue Task Handling & Predicated 2-Pass Ring Free (UR47..52 from compute_task_dequeue_loop) ----
    w12_dispatch_task:
    UMOV UR34, UR50                                     // UR34 = td.stages_in_task (stages in task)
    ULOP3.LUT UR35, UR51, 0x2, URZ, 0xc0, !UPT          // UR35 = td.task_flags & kFlagW07Take
    UISETP.EQ.U32.AND UP2, UPT, UR47, 0x5, UPT          // UP2 = (kind == KIND_LM) (UR48 already == n_layers on LM!)
    UIMAD UR39, UR52, UR4, UR48                         // epoch = td.step * n_layers + td.layer
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x7, UPT          // UP0 = (kind == KIND_DONE)
    UISETP.GE.U32.AND UP1, UPT, UR47, 0x6, UPT          // UP1 = (KIND_STEP_END || KIND_DONE; stages_in_task == 0)
    UISETP.EQ.U32.AND UP3, UPT, UR34, URZ, UPT          // UP3 = (stages_in_task == 0; hoisted -> 0-cy stall below!)
    @UP1 UIADD3 UR52, UPT, UPT, UR52, 0x1, URZ          // On STEP_END/DONE: target_lm = step + 1 (== n_steps on DONE)
    @UP1 UIMAD UR39, UR52, UR4, URZ                     // On STEP_END/DONE: target_ep = target_lm * n_layers
    // ---- Predicated Bottom-Tested Ring Free: 99.8% fall-through (0 taken BRAs, 0 S=9 stalls!) ----
    w12_recycle_layer_ring_loop:
    UIADD3 UR51, UPT, UPT, UR30, 0x1, URZ               // next_ep = done_epoch + 1
    UISETP.LT.AND UP4, UPT, UR51, UR39, UPT             // next_ep < target_ep (signed)?
    UISETP.LT.AND UP4, UPT, UR51, UR62, UP4             // && next_ep < max_free_ep (signed)?
    @UP4 UMOV UR30, UR51                                // Advance done_epoch = next_ep iff needed
    @UP4 ULOP3.LUT UR56, UR51, 0x3, URZ, 0xc0, !UPT     // Layer ring slot = next_ep & 3
    @UP4 ULEA UR56, UR56, 0x640, 0x3                    // &layer_free[slot] (rank 0)
    @UP4 UTCBAR [UR56], URZ                             // Predicated tcgen05.commit release (hides UISETP->BRA!)
    BRA.U UP4, w12_recycle_layer_ring_loop              // 99.8% NT fall-through; re-checks iff a slot was freed!
    w12_recycle_lm_ring_loop:
    UIADD3 UR51, UPT, UPT, UR31, 0x1, URZ               // next_lm = done_lm_step + 1
    UISETP.LT.AND UP4, UPT, UR51, UR52, UPT             // next_lm < target_lm (signed)?
    UISETP.LT.AND UP4, UPT, UR51, UR63, UP4             // && next_lm < max_free_lm (signed)?
    @UP4 UMOV UR31, UR51                                // Advance done_lm_step = next_lm iff needed
    @UP4 ULOP3.LUT UR56, UR51, 0x1, URZ, 0xc0, !UPT     // LM ring slot = next_lm & 1
    @UP4 ULEA UR56, UR56, 0x680, 0x3                    // &lm_free[slot] (rank 0)
    @UP4 UTCBAR [UR56], URZ                             // Predicated tcgen05.commit release (hides UISETP->BRA!)
    BRA.U UP4, w12_recycle_lm_ring_loop                 // 99.9% NT fall-through; re-checks iff a slot was freed!
    BRA.U UP0, teardown_entry                           // KIND_DONE -> teardown_entry (BAR.SYNC drains W8..11 LDTM!)
    BRA.U UP3, compute_task_dequeue_loop                // Skip non-GEMV task (UP3 hoisted -> 0-cy stall!)

    // ---- Table-Driven Activation Ring Lookup (w12_act_ring_epoch_lut) & Kind Config (w12_task_kind_cfg) ----
    USHF.L.U32 UR48, UR52, 0x1, URZ                     // step << 1 (unifies LM & layer lap + slot!)
    USEL UR48, UR48, UR39, UP2                          // key_sh = is_lm ? (step << 1) : epoch
    ULOP3.LUT UR40, UR48, 0x7, URZ, 0xc0, !UPT          // key_sh & 7 (low 2b = slot, bit 2 = lap parity)
    USEL UR46, UR29, UR28, UP2                          // prev_key (interleaved!)
    USHF.L.U32 UR40, UR40, 0x4, URZ                     // w12_act_ring_epoch_lut byte offset = (key_sh & 7) * 16 B
    @UP2 UIADD3 UR40, UPT, UPT, UR40, 0x80, URZ         // LM offset += 8 * 16 B
    UISETP.NE.U32.AND UP0, UPT, UR48, UR46, UPT         // Entered a new epoch/step?
    ULEA UR12, UR24, UR47, 0x3                          // (side << 3) | td.kind (overlapped w/ lut16!)
    USHF.L.U32 UR12, UR12, 0x4, URZ                     // w12_task_kind_cfg byte offset (hides USHF->LDCU!)
    UMOV UR47, 0x4008                                   // Restore B[3] SMEM desc hi UR47=0x4008
    @UP0 USEL UR28, UR28, UR48, UP2                     // Update act_seen_epoch if !is_lm
    @UP0 USEL UR29, UR48, UR29, UP2                     // Update lm_seen_step (step<<1) if is_lm
    LDCU.128 UR36, c[0x3][UR40+0x9000]                  // {act_full_off, c=0, ring_gdesc (+0x80140!), act_phase_bit}
    USEL UR23, UR61, UR60, UP2                          // seen_mask_cur = is_lm ? lm_seen_mask : act_seen_mask
    LDCU.128 UR12, c[0x3][UR12+0x9100]                  // {UR12=chunk_id_base, UR13=sub_mask, UR14=xor_side, _}
    @UP0 UMOV UR23, URZ                                 // Reset seen_mask_cur = 0 on new epoch/step
    UIADD3 UR36, UPT, UPT, UR16, UR36, URZ              // &act_full[b][0] or &act_lm_full[b][0]
    MOV R33, UR39                                       // Save act_phase_bit in R33 for TRYWAIT

    // ---- Inner Stage Loop (c = 0..stages_in_task-1): wait A/B/D & issue full 8x UTCHMMA 2-burst unroll ----
    w12_stage_mma_loop:
    ULOP3.LUT UR40, UR37, UR13, URZ, 0xc0, !UPT         // m = c & sub_mask
    UISETP.EQ.U32.AND UP4, UP5, UR40, URZ, UPT          // UP4 = sub_start (m==0), UP5 = acc_accum (m!=0)
    UISETP.EQ.U32.AND UP1, UPT, UR40, UR13, UPT         // UP1 = sub_end (m == sub_mask)
    ULOP3.LUT UR18, UR40, UR14, URZ, 0x3c, !UPT         // chunk_off = m ^ xor_side
    UIADD3 UR18, UPT, UPT, UR12, UR18, URZ              // chunk_id = chunk_id_base + chunk_off
    ULEA UR52, UR22, 0x1c0, 0x4                         // D TMEM col = 0x1c0 + accum_slot * 16 (taddr == 0!)
    USHF.L.U32 UR48, UR20, 0x6, URZ                     // A[0] TMEM col = stage * 64 (taddr == 0!)
    UIADD3 UR49, UPT, UPT, UR48, 0x8, URZ               // A[1] TMEM col = stage * 64 + 8
    UIADD3 UR50, UPT, UPT, UR48, 0x10, URZ              // A[2] TMEM col = stage * 64 + 16
    UIADD3 UR51, UPT, UPT, UR48, 0x18, URZ              // A[3] TMEM col = stage * 64 + 24
    ULEA UR56, UR20, UR16, 0x3                          // &a_full[stage] = smem + stage * 8
    ULEA UR40, UR18, UR38, 0x7                          // B[0] smem_desc lo = ring_desc + chunk_id*128 (UR41==0x4008)
    UIADD3 UR42, UPT, UPT, UR40, 0x10, URZ              // B[1] smem_desc lo (+256 B; hoisted before waits -> 0 stall!)
    UIADD3 UR44, UPT, UPT, UR40, 0x20, URZ              // B[2] smem_desc lo (+512 B; hoisted before waits!)
    UIADD3 UR46, UPT, UPT, UR40, 0x30, URZ              // B[3] smem_desc lo (+768 B; hoisted before waits!)
    ULEA UR33, UR22, UR16, 0x3                          // smem + accum_slot * 8 (&d_empty +0x80, &d_full +0x60)
    ULEA UR53, UR18, UR36, 0x3                          // &act_full[b][chunk_id] (hoisted before waits!)
    UBMSK UR26, UR18, 0x1                               // cid_bit = 1 << chunk_id (in free UR26 -> preserves UR57==0!)
    ULOP3.LUT UP3, URZ, UR23, UR26, URZ, 0xc0, !UPT     // UP3 = already waited on this chunk_id in current epoch?
    ULOP3.LUT UR23, UR23, UR26, URZ, 0xfc, !UPT         // Record chunk_id in seen_mask_cur (idempotent if already set!)
    MOV R32, UR27                                       // Sequential MSB parity for d_empty (bit-63 pre-flipped!)
    MOV R34, UR21                                       // Sequential MSB parity for a_full TRYWAIT (separate R34!)
    BRA.U !UP4, w12_accum_slot_ready                    // Skip d_empty wait on mid-tile (UP4 hoisted -> 0-cy stall!)
    w12_wait_accum_slot_empty:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR33+0x80], R32  // Poll d_empty[accum_slot] (lap-0 passes immediately!)
    @!P0 BRA.U.ANY w12_wait_accum_slot_empty             // Retry until W8..11 finishes draining D-slot
    w12_accum_slot_ready:
    w12_wait_weight_slot_full:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR56], R34      // Poll a_full[stage] from W0..7
    @!P0 BRA.U.ANY w12_wait_weight_slot_full            // Retry until W0..7 completes STTM.x32
    BRA.U !UP3, w12_wait_activation_chunk_ready         // 95%+ cache hit falls straight into UTCHMMA (0 taken BRA!)
    w12_activation_chunk_ready:
    // Burst 0: K = [0..511] (4x UTCHMMA fire IMMEDIATELY after waits with ZERO filler!)
    UTCHMMA tmem[UR48], gdesc[UR40], tmem[UR52], tmem[UR54], idesc[UR55], UP5  // K[0..127] (clear or accum via UP5)
    UTCHMMA tmem[UR49], gdesc[UR42], tmem[UR52], tmem[UR54], idesc[UR55], UPT  // K[128..255] accumulate into D
    UTCHMMA tmem[UR50], gdesc[UR44], tmem[UR52], tmem[UR54], idesc[UR55], UPT  // K[256..383] accumulate into D
    UTCHMMA tmem[UR51], gdesc[UR46], tmem[UR52], tmem[UR54], idesc[UR55], UPT  // K[384..511] accumulate into D
    UIADD3 UR48, UPT, UPT, UR48, 0x20, URZ              // Advance A[0] +32 TMEM cols to Burst 1
    UIADD3 UR40, UPT, UPT, UR40, 0x40, URZ              // Advance B[0] +1024 B (0x40 smem_desc units)
    UIADD3 UR49, UPT, UPT, UR49, 0x20, URZ              // Advance A[1] +32 TMEM cols to Burst 1
    UIADD3 UR42, UPT, UPT, UR42, 0x40, URZ              // Advance B[1] +1024 B
    UIADD3 UR50, UPT, UPT, UR50, 0x20, URZ              // Advance A[2] +32 TMEM cols to Burst 1
    UIADD3 UR44, UPT, UPT, UR44, 0x40, URZ              // Advance B[2] +1024 B
    UIADD3 UR51, UPT, UPT, UR51, 0x20, URZ              // Advance A[3] +32 TMEM cols to Burst 1
    UIADD3 UR46, UPT, UPT, UR46, 0x40, URZ              // Advance B[3] +1024 B
    UIADD3 UR56, UPT, UPT, UR56, 0x30, URZ              // &a_empty[stage] = &a_full[stage] + 0x30
    ULOP3.LUT UR18, UR35, UR37, URZ, 0xfc, !UPT         // (kFlagW07Take | c) == 0 iff W12 fires early tq_take
    ISETP.EQ.U32.AND P0, PT, RZ, UR18, P4               // P0 = lane 0 && fire early tq_take
    // Burst 1: K = [512..1023] (4x UTCHMMA back-to-back at S1)
    UTCHMMA tmem[UR48], gdesc[UR40], tmem[UR52], tmem[UR54], idesc[UR55], UPT  // K[512..639] accumulate into D
    UTCHMMA tmem[UR49], gdesc[UR42], tmem[UR52], tmem[UR54], idesc[UR55], UPT  // K[640..767] accumulate into D
    UTCHMMA tmem[UR50], gdesc[UR44], tmem[UR52], tmem[UR54], idesc[UR55], UPT  // K[768..895] accumulate into D
    UTCHMMA tmem[UR51], gdesc[UR46], tmem[UR52], tmem[UR54], idesc[UR55], UPT  // K[896..1023] accumulate into D
    UTCBAR [UR56], URZ                                      // Commit a_empty[stage] once Burst 1 finishes
    UIADD3 UR37, UPT, UPT, UR37, 0x1, URZ                   // ++c
    UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ                   // ++stage
    UISETP.EQ.U32.AND UP0, UPT, UR20, 0x6, UPT              // stage == 6 (A-ring wrap)?
    USEL UR20, URZ, UR20, UP0                               // Wrap stage to 0..5
    @UP0 ULOP3.LUT UR21, UR21, 0x80000000, URZ, 0x3c, !UPT  // Flip sequential a_full MSB phase on wrap
    UISETP.LT.U32.AND UP0, UPT, UR37, UR34, UPT             // c < stages_in_task (hoisted -> 0-cy stall at loop BRA!)
    @P0 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x3f8], RZ      // Release W14 throttle mbarrier tq_take early
    @UP1 UIADD3 UR56, UPT, UPT, UR33, 0x60, URZ             // &d_full[accum_slot] iff sub_end (0 BRA!)
    @UP1 UIADD3 UR22, UPT, UPT, UR22, 0x1, URZ              // ++accum_slot iff sub_end
    @UP1 ULOP3.LUT UR22, UR22, 0x3, URZ, 0xc0, !UPT         // Wrap accum_slot to 0..3 iff sub_end
    UISETP.EQ.U32.AND UP4, UPT, UR22, URZ, UP1              // sub_end && accum_slot wrapped to 0?
    @UP4 ULOP3.LUT UR27, UR27, 0x80000000, URZ, 0x3c, !UPT  // Flip d_empty MSB phase on wrap
    @UP1 UTCBAR [UR56], URZ                                 // Predicated d_full commit for W8..11 (hides UP0->BRA!)
    BRA.U UP0, w12_stage_mma_loop                           // Loop to next stage c (0-cy predicate stall!)
    @!UP2 UMOV UR60, UR23                                   // Save updated act_seen_mask (layer)
    @UP2  UMOV UR61, UR23                                   // Save updated lm_seen_mask (LM)
    BRA.U compute_task_dequeue_loop                         // Return to unified W0..12 TaskDesc dequeue!
    w12_wait_activation_chunk_ready:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR53], R33      // Cold out-of-line poll act_full[chunk_id] from W15
    @!P0 BRA.U.ANY w12_wait_activation_chunk_ready      // Retry until W15 multicast completes
    BRA.U w12_activation_chunk_ready                    // Re-enter Burst 0 UTCHMMA!

    // =================================================================================================================
    // ENGINE 3: [W13] Unified Weight + KV 2D TMA L2 Prefetcher
    // =================================================================================================================
    // WHAT / WHY / HOW:
    //   B200 HBM3e latency is ~400+ ns; relying on W0..7's LDG.E.256 alone cannot keep all 8 HBM stacks saturated
    //   across layer boundaries. W13 runs a 3-slot asynchronous 2D TMA prefetcher
    //   ahead of W0..7:
    //     - 256B-Promotion Trick (Weight stages): Each TMA descriptor `mw[side]` has 256B row stride with 16B box width
    //       x 128 rows = only 2,048 B written into SMEM `pf_sink[0..2]`, yet hardware L2 256B-promotion pulls the FULL
    //       32 KiB weight stage from HBM3e into L2!
    //     - Window Pacing (`pf_window_units`): W13 polls `consumed_units` (+0xd80, incremented by W0..7 via REDG) and
    //       stays strictly within `pf_window_units` (~44 MiB/die < 50 MiB/die L2) so prefetched lines are NEVER evicted
    //       before W0..7 reads them! Stale tickets are fast-forwarded via `ATOMG.E.MAX`, and new tickets are claimed in
    //       batches of 8 to minimize atomic contention across 74 CTAs/die.
    //     - Dual-Duty KV Prefetch (`256 <= pos < 16384`): When past KV cache is large enough to matter but still fits
    //       in L2 (<= 16 MiB/die), W13 interleaves 4x 8 KiB = 32 KiB KV TMA blocks into `kv_pf_sink` so Attention gets
    //       L2 hits! For `pos >= 16384` (up to 128K), KV prefetch turns off so 12-warp Attention streams KV directly
    //       from HBM3e with `L2::evict_first` without thrashing weight L2 lines.
    //
    // Live-in (from SETUP):
    //   UR10:11 : act_own (64b GMEM base)  UR16    : CTA SMEM base
    //   UR22    : 0 (busy bitmask init)    UR24    : side (0 or 1)
    //   R17     : lane (0..31)             P4      : (lane == 0)
    //   R29:30  : {w_layers, n_steps}      c[0x0][0x348]: &mw0 (&mw1,+0x100 mkv)
    //
    // Persistent Register Map:
    //   R20     : my_ticket (lanes 0..2)          R22  : 2048 (weight tx_bytes)
    //   R23     : 8 (ticket batch size)           R30  : 32768 (KV tx_bytes)
    //   UR18    : pf_window_units                 UR19 : units_per_step
    //   UR20    : total_units_all                 UR21 : skip_lead
    //   UR22    : busy bitmask (bits 0..2)        UR23 : parity bitmask (0..2)
    //   UR24    : finished bitmask (bits 0..2)    UR25 : idle_cnt
    //   UR26:27 : local ticket batch [cur, end)   UR36 : kv_u_layer
    //   UR37    : units_per_layer (1856+kv_u_l)   UR38 : layer_units_total
    //   UR39    : lm_stage_base (w_layers*1856)   UR40 : max_ctx
    //   UR41    : 4 * max_ctx (K->V row stride)   UR43 : w_layers
    //   UR44:45 : tmap_kv (64b)                   UR54 : 0 (TMA X coord)
    //   UR56:57 : tmap_w (64b)
    //
    // Sync Contracts:
    //   - GMEM:   unit_tickets (+0xd00, ATOMG.ADD/MAX), consumed_units (+0xd80,
    //             LDG.STRONG.GPU), all_done (+0xf00, LDG.STRONG.GPU)
    //   - Mbar:   pf_full[0..2] (+0xe0..+0xf7): expect_tx(2048|32768) ->
    //             UTMALDG.2D -> non-blocking SYNCS.PHASECHK / drain TRYWAIT
    // =================================================================================================================
    engine_w13_l2_prefetcher:
    // ---- Prologue: derive pointers & step/KV geometry (UR0..5 hoisted, UR22/23/59=0 from
    // setup_hoist_and_dispatch_engines!) ----
    LDCU UR18, c[0x0][0x5e0]                            // Load pf_window_units (in 24 KiB stages)
    ULEA UR18, UR18, UR18, 0x1                          // 3 * pf_window
    USHF.R.U32.HI UR18, URZ, 0x2, UR18                  // Convert to 32 KiB TMA units (= 3/4)
    LDCU.64 UR56, c[0x0][0x348]                         // tmap_base (&mw0) directly from ABI slot
    UIMAD.WIDE.U32 UR56, UR24, 0x80, UR56               // UR56:57 = tmap_w = &mw[side]
    UIADD3.64 UR44, UPT, UPT, UR56, 0x100, URZ          // UR44:45 = tmap_kv = &mkv[side]
    UMOV UR54, URZ                                      // Hoist TMA X coord = 0
    UISETP.GE.U32.AND UP0, UPT, UR2, 0x1, UPT           // pos >= 1 -> KV L2 prefetch eligible
    UISETP.LT.U32.AND UP0, UPT, UR2, 0x4000, UP0        // && pos < 16384 (<=16 MiB/die fits L2; >=16K streams direct)
    UIADD3 UR36, UPT, UPT, UR2, 0x7f, URZ               // pos + 127
    USHF.R.U32.HI UR36, URZ, 0x7, UR36                  // kv_u_h = (pos + 127) >> 7
    USHF.L.U32 UR36, UR36, 0x2, URZ                     // UR36 = kv_u_layer = kv_u_h << 2
    @!UP0 UMOV UR36, URZ                                // 0 if short ctx (<256) or >=16K
    UIADD3 UR37, UPT, UPT, UR36, 0x570, URZ             // units_per_layer = 1392 (32K) + kv_u_l
    // Compute exact UR12 = floor(2^26 / units_per_layer) ONCE for branchless O(1) layer division!
    UMOV UR12, URZ                                      // recip_26 = 0
    UMOV UR46, 0x4000000                                // rem = 2^26
    UMOV UR48, 0x10                                     // bit = 16 down to 0
    w13_recip_init_loop:
    USHF.L.U32 UR49, UR37, UR48, URZ                    // d << bit
    UISETP.GE.U32.AND UP0, UPT, UR46, UR49, UPT         // rem >= (d << bit)?
    @UP0 UIADD3 UR46, UPT, UPT, UR46, -UR49, URZ        // rem -= (d << bit)
    UBMSK UR50, UR48, 0x1                               // 1 << bit
    @UP0 ULOP3.LUT UR12, UR12, UR50, URZ, 0xfc, !UPT    // recip_26 |= (1 << bit)
    UIADD3 UR48, UPT, UPT, UR48, -0x1, URZ              // --bit
    UISETP.GE.AND UP0, UPT, UR48, URZ, UPT              // signed bit >= 0?
    BRA.U UP0, w13_recip_init_loop                      // 17 iters ONCE at launch start!
    UIMAD UR38, UR4, UR37, URZ                          // UR38 = layer_units_total = n_layers * units_per_layer
    ULEA UR19, UR5, UR5, 0x1                            // 3 * lm_tiles16
    USHF.R.U32.HI UR19, URZ, 0x1, UR19                  // (3 * lm_tiles16) >> 1
    UIADD3 UR19, UPT, UPT, UR38, UR19, URZ              // UR19 = units_per_step
    UIMAD UR39, UR3, 0x570, URZ                         // UR39 = w_lm_base = w_layers * 1392
    UIADD3 UR58, UPT, UPT, UR38, -UR39, URZ             // UR58 = layer_units_total - w_lm_base (LM shift)
    UIMAD UR20, UR0, UR19, URZ                          // UR20 = total_units_all = n_steps * units_per_step
    USHF.R.U32.HI UR21, URZ, 0x1, UR18                  // pf_window_units >> 1
    UISETP.LT.U32.AND UP0, UPT, UR21, 0x100, UPT        // (pf_window_units >> 1) < 256?
    USEL UR21, UR21, 0x100, UP0                         // UR21 = skip_lead = min(pf_window/2, 256)
    // Claim initial start_lead & first 8 unit tickets directly (no SETUP preload!)
    USHF.R.U32.HI UR46, URZ, 0x2, UR18                  // pf_window_units >> 2
    MOV R26, UR46                                       // Copy for vector min
    VIMNMX.U32 R26, PT, PT, R26, 0xc0, PT               // start_lead = min(192, pf_window_units >> 2)
    LDC.64 R22, c[0x3][0xcb8]                           // {R22=2048 (weight expect_tx), R23=8 (ticket batch size)}
    @P4 ATOMG.E.MAX.STRONG.GPU PT, RZ, [RZ.U32+UR10+0xd00], R26   // atom_max(unit_tickets, start_lead)
    @P4 ATOMG.E.ADD.STRONG.GPU PT, R25, [RZ.U32+UR10+0xd00], R23  // Claim initial batch of 8 unit tickets
    @P4 R2UR UR26, R25                                  // Broadcast batch_base from lane 0 directly to UR26!
    IADD3 R20, R17, UR26, RZ                            // Slot ticket = base + lane (lanes 0..3)
    UIADD3 UR27, UPT, UPT, UR26, 0x8, URZ               // batch_end = base + 8
    UIADD3 UR26, UPT, UPT, UR26, 0x2, URZ               // batch_cur = base + 2 (64 KiB/CTA)
    MOV R21, UR19                                       // my_slot_end = units_per_step (all lanes)
    MOV R30, 0x8000                                     // Hoist KV TMA expect_tx = 32768 B (4x 8 KiB)

    // ---- Main 4-Slot Prefetch Poll, Issue & Unified Drain Loop (UR22=busy, UR23=parity, UR59=finished) ----
    w13_prefetch_sweep_loop:
    ULOP3.LUT UP0, URZ, UR59, 0x3, UR22, 0xbe, !UPT     // ((finished ^ 3) | busy) != 0 (2 slots)
    UPLOP3.LUT UP1, UPT, UPT, UPT, UPT, 0x0, 0x0        // UP1 = moved = false (hides ULOP3->BRA!)
    UMOV UR28, URZ                                      // Slot index s = 0 (hides ULOP3->BRA!)
    @P4 LDG.E.STRONG.GPU R24, [RZ.U32+UR10+0xd80]       // Read W0..7 consumed_units (harmless if exiting!)
    BRA.U !UP0, teardown_entry                          // finished == 7 && busy == 0 -> enter CTA teardown!
    @P4 R2UR UR29, R24                                  // UR29 = scaled consumed (3*w + 4*kv)
    USHF.R.U32.HI UR29, URZ, 0x2, UR29                  // Exact 32 KiB units = (3*w + 4*kv) >> 2
    UIADD3 UR30, UPT, UPT, UR29, UR18, URZ              // limit = consumed_units + pf_window_units

    w13_prefetch_slot_loop:
    UBMSK UR32, UR28, 0x1                               // bit = 1 << s (hoisted -> hides ULOP3->BRA!)
    ULOP3.LUT UP0, URZ, UR22, UR32, URZ, 0xc0, !UPT     // Is slot s currently busy (in-flight TMA)?
    ULEA UR53, UR28, UR16, 0x3                          // smem + s * 8 (hides ULOP3->BRA!)
    UIADD3 UR53, UPT, UPT, UR53, 0xe0, URZ              // &pf_full[s] -> UR53 (hoisted for poll & UTMALDG)
    USHF.R.U32.HI UR33, URZ, UR28, UR23                 // Extract parity bit for slot s (hides ULOP3->BRA!)
    USHF.L.U32 UR33, UR33, 0x1f, URZ                    // Move parity bit to bit 31
    MOV R25, UR33                                       // Parity for non-blocking test
    BRA.U !UP0, w13_check_slot_finished                 // Free slot: proceed to issue check (0-cy stall!)
    SYNCS.PHASECHK.TRANS64 P0, [UR53], R25              // Non-blocking poll of pf_full[s]
    @!P0 BRA.U.ANY w13_next_prefetch_slot               // Leave slot s busy, check next slot (0 VOTEU!)
    ULOP3.LUT UR22, UR22, UR32, URZ, 0x3c, !UPT         // Clear busy bit: busy ^= bit
    ULOP3.LUT UR23, UR23, UR32, URZ, 0x3c, !UPT         // Flip phase bit: parity ^= bit
    UPLOP3.LUT UP1, UPT, UPT, UPT, UPT, 0xff, 0x0       // Mark moved = true

    w13_check_slot_finished:
    ISETP.EQ.U32.AND P3, PT, R17, UR28, PT              // P3 = (lane == s) (reused for R2UR & updates!)
    ULOP3.LUT UP2, URZ, UR59, UR32, URZ, 0xc0, !UPT     // Slot s already finished?
    @P3 R2UR UR33, R20                                  // UR33 = u = my_ticket[lane == s]
    @P3 R2UR UR34, R21                                  // UR34 = s_end = my_slot_end[lane == s] (parallel R2UR!)
    UISETP.GE.U32.AND UP0, UPT, UR33, UR20, UPT         // u >= total_units_all?
    @UP0 ULOP3.LUT UR59, UR59, UR32, URZ, 0xfc, !UPT    // Mark finished |= bit if past end
    UISETP.GE.U32.OR  UP0, UPT, UR33, UR30, UP0         // past_end || u >= limit (ahead of prefetch window)?
    UPLOP3.LUT UP0, UPT, UP0, UP2, UPT, 0xfc, 0x0       // Unified skip = finished || past_end || ahead of window!
    UIADD3 UR40, UPT, UPT, UR29, 0x40, URZ              // stale_thr = consumed_units + 64 (free UR40; hides BRA!)
    UISETP.LT.U32.AND UP2, UPT, UR33, UR40, UPT         // UP2 = ticket u stale? (hides UPLOP3->BRA!)
    BRA.U UP0, w13_next_prefetch_slot                   // Single unified skip check (-2 BRAs, 0-cy R2UR stall!)
    BRA.U UP2, w13_handle_stale_ticket                  // 99% fresh ticket falls straight through to TMA issue!

    // ---- Map Unit Ticket u -> Weight Stage (Short-Ctx 100% Fall-Through!) or Long-Ctx/KV Cold Detour ----
    w13_wrap_ticket_step_loop:
    UISETP.GE.U32.AND UP0, UPT, UR33, UR34, UPT         // u >= s_end (crossed into next step)?
    @UP0 UIADD3 UR34, UPT, UPT, UR34, UR19, URZ         // Advance s_end += units_per_step iff wrapped
    BRA.U UP0, w13_wrap_ticket_step_loop                // 99.9% NT fall-through (-1 BRA!)
    UIADD3 UR35, UPT, UPT, UR33, -UR34, UR19            // u_loc = u - (s_end - units_per_step)
    UISETP.NE.U32.AND UP0, UPT, UR36, URZ, UPT          // kv_u_layer != 0 (long ctx)?
    UISETP.LT.U32.AND UP0, UPT, UR35, UR38, UP0         // && u_loc < layer_units_total?
    UISETP.GE.U32.AND UP2, UPT, UR35, UR39, UPT         // u_loc >= w_lm_base? (hoisted -> hides UP0->BRA!)
    BRA.U UP0, w13_map_long_ctx_layer                   // Long-ctx layer/KV map (cold for ctx < 256!)
    @UP2 UIADD3 UR35, UPT, UPT, UR35, -UR58, URZ        // stage = u_loc - (layer_tot - w_lm_base) -> falls through!
    w13_issue_weight_tma:
    USHF.L.U32 UR55, UR35, 0x7, URZ                     // TMA Y = unit * 128 rows (32 KiB pow2)
    ULEA UR52, UR28, UR16, 0xb                          // smem + s * 2048 B (2x 2 KiB sinks)
    UIADD3 UR52, UPT, UPT, UR52, 0x15000, URZ           // &pf_sink[s] (2 KiB sink)
    @P4 SYNCS.ARRIVE.TRANS64 RZ, [UR53], R22            // Lane 0 arms pf_full[s] expect_tx 2K
    UTMALDG.2D [UR52], [UR56]                           // Issue 2D TMA L2 weight prefetch -> falls through!
    w13_record_tma_in_flight:
    ULOP3.LUT UR22, UR22, UR32, URZ, 0xfc, !UPT         // Set busy |= bit
    @P3 MOV R21, UR34                                   // Update slot s my_slot_end = s_end (TMA-issue only)
    w13_claim_next_ticket:
    UISETP.EQ.U32.AND UP0, UPT, UR26, UR27, UPT         // Local ticket batch exhausted?
    UPLOP3.LUT UP1, UPT, UPT, UPT, UPT, 0xff, 0x0       // Mark moved = true (hoisted -> hides UISETP->BRA!)
    BRA.U UP0, w13_refill_ticket_batch                  // 87.5% cached hit falls straight through!
    w13_pop_cached_ticket:
    @P3 MOV R20, UR26                                   // Update slot s my_ticket = batch_cur
    UIADD3 UR26, UPT, UPT, UR26, 0x1, URZ               // ++batch_cur

    w13_next_prefetch_slot:
    UIADD3 UR28, UPT, UPT, UR28, 0x1, URZ               // ++s
    UISETP.LT.U32.AND UP0, UPT, UR28, 0x2, UPT          // s < 2? (2 slots = 64 KiB/CTA)
    BRA.U UP0, w13_prefetch_slot_loop                   // Poll/issue next ring slot
    BRA.U UP1, w13_prefetch_sweep_loop                  // Continue immediately if any slot made progress
    LDG.E.STRONG.GPU R24, [RZ.U32+UR10+0xf00]           // Poll act_own->all_done on idle sweep (coalesced)
    ISETP.NE.U32.AND P0, PT, R24, RZ, PT                // Saw all_done != 0?
    VOTEU.ANY UP0, P0                                   // Uniform all_done check
    @UP0 UMOV UR59, 0x3                                 // Enter drain mode (finished = 3)
    BRA.U UP0, w13_prefetch_sweep_loop                  // Exit immediately when all_done (0 predicated NANOSLEEP!)
    NANOSLEEP 0x7f                                      // Unconditional 32-lane yield ~127 ns (never splits warp!)
    BRA.U w13_prefetch_sweep_loop                       // Resume sweep


    // =================================================================================================================
    // ENGINE 4+5: Unified [W14] Task Grabber/Decoder & [W15] Cluster Poller
    // =================================================================================================================
    // WHAT / WHY / HOW:
    //   Warps 14 and 15 share the exact same outer step loop (`step = 0..n_steps-1`) and `c[0x3]
    //   attn_splits_by_pos_div32` split-count lookup (1..16 splits up to 128K context!), so unifying their prologue &
    //   outer loop eliminates duplicate step logic:
    //
    //   [W14 — Dynamic Task Grabber & c[0x3] Table-Driven Decoder]:
    //     - Atomically claims 1 task ticket at a time from `sets[cur_set].tile_tickets` (+0x1080) and maps it to one of
    //       the 6 kinds (QKV, ATTN, O, GU, DOWN, LM) via `c[0x3] layer_task_schedule[cfg][idx]` with ZERO runtime
    //       divisions!
    //     - Attention splits are interleaved right after QKV with **split_id=0 FIRST** (so split_id=0 overlaps its KV
    //       TMAs with the tail of QKV and begins merging early splits immediately, cutting ctx=8K/128K tail latency!).
    //     - Throttles itself against `tq_take` (released by W0..7 or W12) and `tq_empty[qslot]` so W14 never runs more
    //       than 1 task ahead of compute, keeping work-stealing load balance tight across all 74 CTAs/die!
    //
    //   [W15 — Lock-Free Cluster Activation Poller, STAS.128 Multicast & Inv-RMS]:
    //     - Runs 4*n_layers + 1 phases per step (QKV/ATTN/GU/DOWN per layer + LM), loading per-config poll ranges from
    //       `c[0x3] w15_poll_loop_cfg`/`w15_poll_gate_cfg` (indexed by `cluster_size, cluster_rank, side, subphase`).
    //     - Lock-free zero-RTT polling: producers encode exact +0.0 BF16 as -0.0 (0x8000), so W15 polls the actual 2
    //       KiB activation chunk via 4 parallel `LDG.E.128.STRONG.GPU` (`W0..W3` pinned!) and checks all 1,024 BF16s
    //       for any 0x0000 in ONE pass using 3-insn `VIMNMX3.U16x2`!
    //     - Intra-cluster halving: in `[2,1,1]` clusters, each CTA polls HALF the chunks from L2/HBM, writes locally
    //       (`STS.128`), and multicasts to its peer CTA's SMEM via `STAS.128` + `SYNCS.ARRIVE.TRANS64.RED` (2x less
    //       L2!).
    //     - Fused Dual-Die Inv-RMS: for RMSNorm phases (QKV, GU, LM), W15 also polls the 128 partial FP32
    //       sum-of-squares (`+0x22580`), reduces them in warp shuffle + `MUFU.RSQ(sum/2048 + 1e-5)`, publishes
    //       `inv_rms_all[step_parity][slot]` locally and to its cluster peer via `STAS`, and signals `rms_ready[slot]`!
    //
    // Persistent Register Map (W14 & W15):
    //   UR18:19 : {n_layers, lm_tiles16}       UR20    : n_steps
    //   UR21    : initial pos                  UR23    : max_splits
    //   UR25    : current step (0..n_steps-1)  R20     : cur_set * sizeof(ActSet)
    //   R58     : constant 1 (ATOMG/REDG)
    //   W14 only: UR14 = published tq seq i, UR22 = w_layers, UR32 = lm_tasks,
    //             UR34 = w_lm_base, R23 = tq_take_phase MSB parity
    //   W15 only: UR31 = c[0x3] w15_poll_loop_cfg base, UR33 = 4*n_layers+1, UP5 = (cluster_size>1),
    //             R56 = lane*16, R57 = peer_rank = 1 ^ cluster_rank
    // =================================================================================================================
    engine_w14_w15_scheduler_and_poller:
    // ---- Unified W14/W15 Prologue (UR0..7 globally hoisted; disjoint W14 & W15 init -> 0 branches!) ----
    UISETP.EQ.U32.AND UP6, UPT, UR17, 0xf, UPT          // Hoist UP6 = (warp == 15) across W14 & W15!
    LDCU.64 UR14, c[0x3][0xc98]                         // {UR14=i=0 (W14), UR15=step=0 (shared W14 & W15)}
    LDC.64 R58, c[0x3][0xce8]                           // {R58=1 (ATOMG/REDG), R59=0 (W14 tq_take_phase MSB)}
    UIMAD UR34, UR3, 0x740, URZ                         // W14: UR34 = w_lm_base = w_layers * 1856
    UIADD3 UR32, UPT, UPT, UR5, 0x1, URZ                // W14: lm_tiles16 + 1
    USHF.R.U32.HI UR32, URZ, 0x1, UR32                  // W14: UR32 = lm_tasks = ceil(lm_tiles16 / 2)
    MOV R57, 0x01000000                                 // W15: XOR peer_rank bit 24 (cluster_size <= 2)
    UISETP.GT.U32.AND UP5, UPT, UR27, 0x1, UPT          // W15: UP5 = (cluster_size > 1) (hoisted across W15!)
    ULEA UR33, UR4, 0x1, 0x2                            // W15: tot_ph = 4 * n_layers + 1
    SHF.L.U32 R56, R17, 0x4, RZ                         // W15: R56 = lane * 16 (16B vector byte offset)
    ULEA UR31, UR27, UR26, 0x1                          // W15: cluster_size * 2 + cluster_rank
    ULEA UR31, UR31, UR24, 0x1                          // cluster_size * 4 + cluster_rank * 2 + side
    ULEA UR31, UR31, 0x700, 0x6                         // W15: 0x700 + (...)*64 == 0x800 + cta_cfg*64!

    // ---- Shared Outer Step Loop: c[0x3] attn_splits_by_pos_div32 (4*cur_n_splits up to 128K!) & sets[step&1] offset
    // ----
    w14_w15_decode_step_loop:
    UISETP.LT.U32.AND UP0, UPT, UR15, UR0, UPT          // step < n_steps?
    BRA.U !UP0, teardown_entry                          // All steps finished -> enter CTA teardown
    UIADD3 UR40, UPT, UPT, UR2, UR15, URZ               // cur_pos = pos + step
    USHF.R.U32.HI UR40, URZ, 0x5, UR40                  // cur_pos >> 5 (0..7->4, 8..64->16, 65..128->32, >=129->64)
    UISETP.GT.U32.AND UP0, UPT, UR40, 0x81, UPT         // > 129? (clamps 4K..128K+ to 4*cur_n_splits=64)
    @UP0 UMOV UR40, 0x81                                // Clamp attn_splits_by_pos_div32 index to 129
    ULOP3.LUT UR38, UR15, 0x1, URZ, 0xc0, !UPT          // UR38 = cur_set = step & 1 (interleaved -> 16-cy gap!)
    LDCU.U8 UR29, c[0x3][UR40+0x1000]                   // Lookup cur_n_attn = 4*cur_n_splits directly from c[0x3]!
    UISETP.GT.U32.AND UP0, UPT, UR29, UR7, UPT          // cur_n_attn > max_n_attn? (UR7 = 4*max_splits!)
    @UP0 UMOV UR29, UR7                                 // Clamp cur_n_attn to precomputed max_n_attn
    UIADD3 UR30, UPT, UPT, UR29, 0x1f0, URZ             // UR30 = cur_layer_tasks = 496 + cur_n_attn
    UIMAD UR40, UR38, 0x89900, URZ                      // cur_set * sizeof(ActSet) (+0x1000 folded in offsets!)
    MOV R20, UR40                                       // R20 = 32-bit ActSet byte offset (used with UR10:11=act_own!)
    BRA.U UP6, w15_step_phase_entry                     // Dispatch W15 step body (UP6 hoisted; W14 falls through!)

    // ---- W14 Step Init & Inner Grab Loop (c[0x3] layer_task_schedule[4][496]) ----
    UIMAD UR31, UR4, UR30, URZ                          // cur_total_layer_tasks = n_layers * cur_layer_tasks
    UIADD3 UR33, UPT, UPT, UR31, UR32, URZ              // total_step_tasks = layer_task_schedule + lm_tasks
    UISETP.LE.U32.AND UP0, UPT, UR29, 0x8, UPT          // w07_o_loc = (cur_n_attn <= 8: 1..2 splits)
    UISETP.GE.U32.OR  UP0, UPT, UR29, 0x40, UP0         // || cur_n_attn>=64 (16sp: overlap O->GU)
    USEL UR36, URZ, 0x1f00, !UP0                        // w07_o_loc * 496 * 16 B
    UIMAD UR36, UR24, 0x3e00, UR36                      // UR36 = cfg * 496 * 16 B (+0x1100 folded in LDCU.128!)
    UMOV UR37, URZ                                      // Monotonic decoder layer cursor dec_l = 0
    UMOV UR39, UR30                                     // dec_end = cur_layer_tasks

    w14_claim_task_loop:
    ULOP3.LUT UR13, UR14, 0x3, URZ, 0xc0, !UPT          // qslot = i & 3 (hoisted before waits!)
    ULEA UR28, UR13, UR16, 0x3                          // smem + qslot * 8 (&tq_full +0xa0, &tq_empty +0xc0)
    USHF.L.U32 UR42, UR14, 0x1d, URZ                    // Move lap bit (bit 2 of i) directly to bit 31
    ULOP3.LUT UR42, UR42, 0x80000000, URZ, 0xc0, !UPT   // Expected parity = bit31 (mbarrier|=1 passes i=0..3!)
    MOV R25, UR42                                       // Parity in R25 (avoids WAR with ATOMG R24!)
    w14_wait_throttle_mbarrier:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x3f8], R59  // Wait for W12/W0..7 (mbarrier|=1 passes i==0 immediately!)
    @!P0 BRA.U.ANY w14_wait_throttle_mbarrier             // Retry until throttle mbarrier flips
    w14_wait_task_slot_empty:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR28+0xc0], R25  // Wait until all 13 warps (W0..12) read qslot
    @!P0 BRA.U.ANY w14_wait_task_slot_empty              // Retry until tq_empty[qslot] completes
    @P4 ATOMG.E.ADD.STRONG.GPU PT, R24, [R20.U32+UR10+0x1080], R58  // Claim 1 task ID immediately (0 WAR!)
    LOP3.LUT R59, R59, 0x80000000, RZ, 0x3c, !PT         // Flip tq_take_phase MSB parity (hidden in ATOMG shadow!)
    @P4 R2UR UR40, R24                                   // UR40 = id directly from lane 0!

    // ---- Table-Driven Uniform Task Decoder (98% Layer GEMV Falls Straight Into Pack & Publish!) ----
    UISETP.LT.U32.AND UP0, UPT, UR40, UR31, UPT         // id < cur_total_layer_tasks? (hoisted -> hides BRA!)
    ULEA UR49, UR13, UR16, 0x4                          // smem + qslot * 16 (&tq[qslot] at +0x400; hides BRA!)
    UIADD3 UR14, UPT, UPT, UR14, 0x1, URZ               // ++i (hoisted -> hides UISETP->BRA!)
    BRA.U !UP0, w14_decode_lm_or_step_end               // Decode LM / STEP_END / DONE (cold out-of-line!)
    w14_advance_layer_cursor_loop:
    UISETP.GE.U32.AND UP0, UPT, UR40, UR39, UPT         // id >= dec_end (crossed into next layer)?
    @UP0 UIADD3 UR39, UPT, UPT, UR39, UR30, URZ         // dec_end += cur_layer_tasks
    @UP0 UIADD3 UR37, UPT, UPT, UR37, 0x1, URZ          // ++dec_l (UR37 IS td.layer!)
    BRA.U UP0, w14_advance_layer_cursor_loop            // 99.8% NT fall-through (-1 BRA!)
    UIADD3 UR47, UPT, UPT, UR40, -UR39, UR30            // off = id - (dec_end - cur_layer_tasks) (no dec_base!)
    UIADD3 UR45, UP1, UPT, UR47, -0x30, URZ             // att_i = off - 48; UP1 = (off >= 48) carry-out!
    UISETP.LT.U32.AND UP0, UPT, UR45, UR29, UPT         // 48 <= off < 48 + cur_n_attn? (KIND_ATTN!)
    @UP1 UIADD3 UR47, UPT, UPT, UR47, -UR29, URZ        // Past ATTN block -> compact idx in [0..495] (hides LDCU!)
    ULEA UR40, UR47, UR36, 0x4                          // UR40 = cfg_off + idx*16 B (hoisted -> 0 NOP, hides 16-cy!)
    UIMAD UR48, UR37, 0x740, URZ                        // dec_l * 1856 (interleaved -> hides ULEA->LDCU & BRA!)
    UISETP.GE.U32.AND UP2, UPT, UR48, UR34, UPT         // dec_l >= w_layers? (UR34 = w_layers * 1856)
    @UP2 UIADD3 UR48, UPT, UPT, UR48, -UR34, URZ        // stg_l = w_l * 1856 (periodic weight reuse!)
    BRA.U UP0, w14_emit_attention_task                  // Cold ATTN detour (0-cy stall, GEMV falls through!)
    LDCU.128 UR44, c[0x3][UR40+0x1100]                  // Load {UR44=kind, UR45=w1, UR46=task_flags, UR47=rel_stage}!
    UIADD3 UR47, UPT, UPT, UR47, UR48, URZ              // base_stage = stg_l + rel_stage -> falls straight through!

    // ---- Pack 16B TaskDesc, Store to tq[qslot], and Signal tq_full[qslot] ----
    w14_pack_and_publish_task:
    ULEA UR42, UR37, UR44, 0x10                         // w0 = (td.layer << 16) | td.kind
    ULEA UR41, UR15, UR46, 0x10                         // w2 = (step << 16) | td.task_flags
    UISETP.GE.U32.AND UP0, UPT, UR44, 0x6, UPT          // Published KIND_STEP_END (6) or KIND_DONE (7)? (hoisted!)
    MOV R33, UR45                                       // TaskDesc word 1 (pre-packed!) -> R33
    MOV R35, UR47                                       // TaskDesc word 3 (base_stage) -> R35
    MOV R32, UR42                                       // TaskDesc word 0 -> R32
    MOV R34, UR41                                       // TaskDesc word 2 -> R34
    @P4 STS.128 [UR49+0x400], R32                       // Lane 0 writes 16B TaskDesc into tq[qslot]
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR28+0xa0], RZ   // Lane 0 signals tq_full[qslot] for W0..12
    BRA.U !UP0, w14_claim_task_loop                     // Continue grabbing tasks for current step (0-cy stall!)
    UIADD3 UR15, UPT, UPT, UR15, 0x1, URZ               // ++step
    BRA.U w14_w15_decode_step_loop                      // Proceed to next decode step (or exit)

    // ---- W14 Cold Out-of-Line Decoders (ATTN, LM, STEP_END/DONE) ----
    w14_emit_attention_task:
    UMOV UR44, 0x1                                      // td.kind = KIND_ATTN (1; UR45 == att_i, stages_in_task == 0!)
    USHF.R.U32.HI UR46, URZ, 0x2, UR29                  // td.task_flags = cur_n_splits = cur_n_attn >> 2
    BRA.U w14_pack_and_publish_task                     // Pack w0/w2 & publish (base_stage unused!)

    w14_decode_lm_or_step_end:
    UISETP.LT.U32.AND UP0, UPT, UR40, UR33, UPT         // id < total_step_tasks (KIND_LM)?
    BRA.U !UP0, w14_emit_step_end_or_done               // Step exhausted -> emit STEP_END or DONE
    UMOV UR44, 0x5                                      // td.kind = KIND_LM (5)
    UMOV UR37, UR4                                      // td.layer = n_layers (sentinel layer for LM)
    UIADD3 UR43, UPT, UPT, UR40, -UR31, URZ             // lm_pair = id - cur_total_layer_tasks
    USHF.L.U32 UR43, UR43, 0x1, URZ                     // td.tile_idx = lm_pair * 2 (first 16-row vocab tile)
    UIADD3 UR41, UPT, UPT, UR43, 0x1, URZ               // td.tile_idx + 1 (second tile in pair)
    UISETP.LT.U32.AND UP0, UPT, UR41, UR5, UPT          // Full pair (td.tile_idx + 1 < lm_tiles16)?
    UIADD3 UR45, UPT, UPT, UR43, 0x20000, URZ           // Default odd trailing tile: w1 = (2 << 16) | td.tile_idx
    @UP0 UIADD3 UR45, UPT, UPT, UR43, 0x40000, URZ      // Full pair: w1 = (4 << 16) | td.tile_idx
    UMOV UR46, 0x2                                      // td.task_flags = kFlagW07Take
    ULEA UR47, UR43, UR34, 0x1                          // base_stage = w_lm_base + td.tile_idx * 2 (UR34 hoisted!)
    BRA.U w14_pack_and_publish_task                     // Pack w0/w2 & publish

    w14_emit_step_end_or_done:
    UIADD3 UR41, UPT, UPT, UR15, 0x1, URZ               // step + 1
    UISETP.LT.U32.AND UP0, UPT, UR41, UR0, UPT          // More decode steps remain (step+1 < n_steps)?
    UMOV UR44, 0x7                                      // Default KIND_DONE (7)
    @UP0 UMOV UR44, 0x6                                 // More steps -> KIND_STEP_END (6)
    UMOV UR45, URZ                                      // w1 = 0 (stages_in_task==0; layer/tile/base unread)
    UMOV UR46, URZ                                      // td.task_flags = 0
    BRA.U w14_pack_and_publish_task                     // Pack w0/w2 & publish

    // ---- W15 Step Body & Bottom-Tested Phase Loop (ph_idx = 0..4*n_layers; tot_ph >= 1 always!) ----
    w15_step_phase_entry:
    UMOV UR34, URZ                                      // ph_idx = 0

    w15_activation_phase_loop:
    USHF.R.U32.HI UR35, URZ, 0x2, UR34                  // Layer index l = ph_idx >> 2 (== n_layers on LM)
    UISETP.EQ.U32.AND UP1, UPT, UR35, UR4, UPT          // UP1 = is_lm (l == n_layers; sub already 0!)
    ULOP3.LUT UP4, UR36, UR34, 0x3, URZ, 0xc0, !UPT     // sub = ph_idx & 3; UP4 = (sub != 0)
    UIMAD UR37, UR15, UR4, UR35                         // Epoch epoch = step * n_layers + l
    USHF.L.U32 UR40, UR15, 0x1, URZ                     // step << 1 (unifies LM & layer wrap/lap check!)
    USEL UR40, UR40, UR37, UP1                          // UR40 = is_lm ? (step << 1) : epoch
    UISETP.GE.U32.AND UP0, UPT, UR40, 0x4, !UP4         // sub == 0 && wrap? (hoisted -> hides UISETP->BRA!)
    ULOP3.LUT UR39, UR40, 0x3, URZ, 0xc0, !UPT          // layer: b=epoch&3 (0..3), LM: (step&1)*2 (0|2)
    USHF.L.U32 UR39, UR39, 0x4, URZ                     // act_ring_slot_desc_pow2/open_lut idx * 16 B
    @UP1 UIADD3 UR39, UPT, UPT, UR39, 0x40, URZ         // LM offset += 4 * 16 B (idx 4 or 6!)
    BRA.U !UP0, w15_load_phase_geometry                 // Skip ring handshake when no wrap
    ULEA UR41, UR26, UR39, 0x7                          // cluster_rank*128 + idx*16 (hoisted -> hides ULEA->LDCU!)
    USHF.L.U32 UR43, UR40, 0x1d, URZ                    // Move lap parity bit (bit 2 of UR40) to bit 31
    ULOP3.LUT UR43, UR43, 0x80000000, URZ, 0x0c, !UPT   // Prior lap parity = (~bit31) & 0x80000000
    MOV R24, UR43                                       // Parity for free/open TRYWAIT
    LDCU.64 UR40, c[0x3][UR41+0x8f00]                   // {wait_off, peer_open_off} from w15_ring_open_mbar_lut!
    UIADD3 UR40, UPT, UPT, UR16, UR40, URZ              // &free_mbar[b] (rank 0) or &open_mbar[b] (rank 1)
    UIADD3 UR41, UPT, UPT, UR16, UR41, URZ              // mapa(&open_mbar[b], peer_rank=1) (hoisted before wait!)
    ISETP.EQ.U32.AND P1, PT, RZ, UR26, P4               // lane 0 && cluster_rank == 0 (branchless open notify!)
    ISETP.NE.U32.AND P1, PT, R58, UR27, P1              // && cluster_size != 1 (R58 == 1; eliminates BRA!)
    w15_wait_ring_slot_open:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR40], R24      // Wait for free_mbar (rank 0) or open_mbar (peer)
    @!P0 BRA.U.ANY w15_wait_ring_slot_open              // Retry until ring slot handshake completes
    @P1 SYNCS.ARRIVE.TRANS64.RED.A1T0 RZ, [UR41], RZ    // Predicated peer open_mbar notify (0 BRA!)

    w15_load_phase_geometry:
    // Load all 12 W15 phase geometry & base-offset fields directly from c[0x3] w15_poll_loop_cfg/p1/p2!
    ULEA UR40, UR36, UR31, 0x4                          // UR40 = cta_w15_base + sub * 16
    LDCU.64 UR42, c[0x3][UR39+0xd80]                    // {ring_off, act_full_off} from act_ring_slot_desc_pow2
    UISETP.EQ.U32.AND UP2, UPT, UR36, 0x3, !UP1         // UP2 = is_gu (interleaved -> hides ULEA->LDCU!)
    UISETP.EQ.U32.AND UP0, UPT, UR34, URZ, UPT          // ph_idx == 0? (hoisted -> hides ULEA->LDCU & @UP0!)
    LDCU.128 UR44, c[0x3][UR40]                         // {UR44=k_step, UR45=k_hi, UR46=tx_bytes, UR47=chunk_id_base}
    LDCU.128 UR48, c[0x3][UR40+0x200]                   // {k_lo, ticket_thresh_off, gate_cid, n_attn_mask}
    LDCU.128 UR56, c[0x3][UR40+0x8500]                  // {src_base, src_stride, dst_cid_off, chunk_id_base*8}
    UIMAD UR56, UR35, UR57, UR56                        // src_phase_base = src_base + l * src_stride
    ULOP3.LUT UR52, UR29, UR51, URZ, 0xc0, !UPT         // masked_nattn = cur_n_attn & n_attn_mask
    UIADD3 UR58, UPT, UPT, UR16, UR58, UR42             // dst_phase_base = smem + dst_cid_off + ring_off
    UIADD3 UR59, UPT, UPT, UR16, UR59, UR43             // mbar_phase_base = smem + chunk_id_base*8 + act_full_off
    UIMAD UR53, UR35, UR30, UR52                        // l * cur_layer_tasks + masked_nattn
    UIADD3 UR53, UPT, UPT, UR53, UR49, URZ              // ticket_thr_base = base + masked_nattn + ticket_thresh_off
    @UP0 UMOV UR53, URZ                                 // ph_idx == 0 -> ticket_thr_base = 0
    BRA.U UP0, w15_chunk_poll_loop                      // Skip prior-phase gate on very first phase!

    // ---- Prior-Phase Local act_full Gate (avoids polling before upstream phase lands) ----
    @!UP4 UIADD3 UR37, UPT, UPT, UR37, -0x1, URZ        // gate_epoch = (sub==0) ? epoch-1 : epoch (UR37 dead)
    ULOP3.LUT UR49, UR37, 0x3, URZ, 0xc0, !UPT          // g_slot = g_ep & 3
    USHF.R.U32.HI UR51, URZ, 0x2, UR37                  // g_lap = g_ep >> 2
    USHF.L.U32 UR51, UR51, 0x1f, URZ                    // Expected parity bit in bit 31
    MOV R24, UR51                                       // Parity for gate TRYWAIT
    UIMAD UR49, UR49, 0x9, UR50                         // g_slot * 9 + gate_cid
    ULEA UR49, UR49, UR16, 0x3                          // smem + idx * 8 (act_full at +0x100)
    w15_wait_prior_phase_gate:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR49+0x100], R24  // Wait for prior phase's act_full mbarrier
    @!P0 BRA.U.ANY w15_wait_prior_phase_gate              // Retry until upstream phase lands

    // ---- Bottom-Tested Per-Chunk Loop (ticket gate bypassed -> 1-lane quiet backoff!) ----
    w15_chunk_poll_loop:

    // ---- Compute GMEM Source Offset & Unified SMEM Destination / Mbarrier (R56.reuse!) ----
    ULEA UR50, UR48, UR56, 0xb                          // src_off = src_phase_base + chunk_idx * 2048 B
    IADD3 R22, R56.reuse, UR50, R20                     // 32b lane_off = cur_set*ActSet + src_off + lane*16 (reuse!)
    ULEA UR50, UR48, UR58, 0xb                          // dst_base = dst_phase_base + chunk_idx * 2048 B
    ULEA UR49, UR48, UR59, 0x3                          // &act_full[b][chunk_id] = mbar_phase_base + chunk_idx * 8 B
    IADD3 R24, PT, PT, R56, UR50, RZ                    // Lane SMEM dst = dst_base + lane * 16 (hits R56.reuse!)
    MOV R25, UR46                                       // tx_bytes (1024 or 2048 B directly from w15_poll_loop_cfg!)
    ISETP.GT.U32.AND P6, PT, R25, 0x400, PT             // P6 = (tx_bytes > 1024: 2048 B; hoisted -> hides PLOP3->LDG!)
    ISETP.NE.U32.AND P5, PT, R58, UR27, P4              // P5 = lane 0 && cluster_size > 1 (branchless peer expect_tx!)
    PLOP3.LUT P0, P1, PT, PT, PT, 0xff, 0xff            // P0 = P1 = true (poll vec4 #0 & #1; hoisted!)
    PLOP3.LUT P2, P3, P6, PT, PT, 0xf0, 0xf0            // P2 = P3 = P6 (poll vec4 #2 & #3 iff 2048 B; hoisted!)
    LOP3.LUT R49, R57.reuse, UR49, RZ, 0x3c, !PT        // R49 = mapa(&act_full, peer_rank) via XOR 0x01000000
    LOP3.LUT R48, R57, R24, RZ, 0x3c, !PT               // R48 = mapa(dst_loc, peer_rank) (R57 reuse hit!)
    @P5 SYNCS.ARRIVE.TRANS64.RED RZ, [R49+URZ], R25     // Predicated peer act_full expect_tx (0 BRA!)

    w15_poll_activation_sentinels_loop:
    @P0 LDG.E.128.STRONG.GPU R32, [R22.U32+UR10] {S4 W0 R- B0,1,2,3,4,5}  // Poll vec4 #0 (+0 B, distinct W0)
    @P1 LDG.E.128.STRONG.GPU R36, [R22.U32+UR10+0x200] {S4 W1 R- B-}      // Poll vec4 #1 (+512 B, distinct W1)
    @P2 LDG.E.128.STRONG.GPU R40, [R22.U32+UR10+0x400] {S4 W2 R- B-}      // Poll vec4 #2 (+1024 B, distinct W2)
    @P3 LDG.E.128.STRONG.GPU R44, [R22.U32+UR10+0x600] {S1 W3 R- B-}      // Poll vec4 #3 (+1536 B, distinct W3)
    // 3-insn/vec4 U16x2 min-clamp sentinel detect (0-stall interleaved; -0.0 = 0x8000 => min(0x8000,1)==1)
    VIMNMX3.U16x2 R25, R32, R33, R34, PT                // vec0: min_u16x2(w0, w1, w2)
    VIMNMX3.U16x2 R26, R36, R37, R38, PT                // vec1: min_u16x2(w0, w1, w2)
    VIMNMX3.U16x2 R27, R40, R41, R42, PT                // vec2: min_u16x2(w0, w1, w2)
    VIMNMX3.U16x2 R28, R44, R45, R46, PT                // vec3: min_u16x2(w0, w1, w2)
    VIMNMX3.U16x2 R25, R25, 0x10001, R35, PT            // vec0: clamp each u16 to {0,1} (==0x10001 iff all != +0.0)
    VIMNMX3.U16x2 R26, R26, 0x10001, R39, PT            // vec1: clamp each u16 to {0,1}
    VIMNMX3.U16x2 R27, R27, 0x10001, R43, PT            // vec2: clamp each u16 to {0,1}
    VIMNMX3.U16x2 R28, R28, 0x10001, R47, PT            // vec3: clamp each u16 to {0,1}
    ISETP.NE.U32.AND P0, PT, R25, 0x10001, P0           // P0 = vec0 still has +0.0?
    ISETP.NE.U32.AND P1, PT, R26, 0x10001, P1           // P1 = vec1 still has +0.0?
    ISETP.NE.U32.AND P2, PT, R27, 0x10001, P2           // P2 = vec2 still has +0.0? (preserves false on 1024B)
    ISETP.NE.U32.AND P3, PT, R28, 0x10001, P3           // P3 = vec3 still has +0.0? (preserves false on 1024B)
    PLOP3.LUT P5, PT, P0, P1, P2, 0xfe, 0x0             // P5 = P0 | P1 | P2
    PLOP3.LUT P5, PT, P5, P3, PT, 0xfc, 0x0             // P5 = P0 | P1 | P2 | P3
    @P5 BRA.U.ANY w15_poll_4vec_backoff                 // Quiet 1-lane tile-0 backoff cuts L2 ~100x!

    // ---- Store 1024B/2048B Locally & Predicated Overlapped STAS.128 to Peer (0 BRA!) ----
    STS.128 [R24], R32                                  // Store vec4 #0 to local act_ring/act_lm
    STS.128 [R24+0x200], R36                            // Store vec4 #1 (+512 B)
    @P6 STS.128 [R24+0x400], R40                        // Store vec4 #2 (+1024 B iff 2048 B)
    @P6 STS.128 [R24+0x600], R44                        // Store vec4 #3 (+1536 B iff 2048 B)
    UIADD3 UR48, UPT, UPT, UR48, UR44, URZ              // chunk_idx += k_step (hoisted -> hides UISETP->BRA!)
    UISETP.LT.U32.AND UP0, UPT, UR48, UR45, UPT         // More chunks? (hoisted behind FENCE + 4x STAS -> 0 stall!)
    ISETP.NE.U32.AND P0, PT, R58, UR27, PT              // P0 = (cluster_size > 1) (gates STAS.128; 0 BRA!)
    PLOP3.LUT P1, PT, P0, P6, PT, 0xc0, 0x0             // P1 = (cluster_size > 1) && (tx_bytes > 1024)
    FENCE.VIEW.ASYNC.S                                  // Proxy fence: STS visible to UTCHMMA
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR49], RZ        // Lane 0 signals local act_full mbarrier
    @P0 STAS.128 [R48.64], R32                          // Predicated multicast vec4 #0 -> peer DSMEM + mbarrier
    @P0 STAS.128 [R48.64+0x200], R36                    // Predicated multicast vec4 #1 (+512 B, B0x00 parallel!)
    @P1 STAS.128 [R48.64+0x400], R40                    // Predicated multicast vec4 #2 (+1024 B iff 2048 B)
    @P1 STAS.128 [R48.64+0x600], R44                    // Predicated multicast vec4 #3 (+1536 B iff 2048 B)
    BRA.U UP0, w15_chunk_poll_loop                      // Bottom-tested loop (0-cy stall, falls into Inv-RMS!)

    // ---- Integrated Inv-RMS: Poll 128 Partial SumSq, Reduce & Publish ----
    w15_reduce_layer_inv_rms:
    ULOP3.LUT UP0, URZ, UR36, 0x1, URZ, 0xc0, !UPT      // sub & 1 != 0 (attn_out or swiglu)?
    USHF.R.U32.HI UR54, URZ, 0x1, UR34                  // UR54 = h_slot = ph_idx >> 1 (hoisted -> hides ULOP3->BRA!)
    UIADD3 UR34, UPT, UPT, UR34, 0x1, URZ               // ++ph_idx (hoisted -> hides both phase BRAs!)
    UISETP.LT.U32.AND UP3, UPT, UR34, UR33, UPT         // More phases in step? (hoisted -> 0-cy stall below!)
    ULEA UR51, UR54, 0x22580, 0x9                       // Offset to cur_act_set->h_sumsq_part[h_slot] (hides BRA!)
    BRA.U UP0, w15_next_activation_phase                // Skip RMS reduction (0-cy predicate stall!)
    IADD3 R22, R56, UR51, R20                           // 32b lane_off = cur_set*ActSet + sumsq_off + lane*16
    w15_poll_sumsq_partials_loop:
    LDG.E.128.STRONG.GPU R32, [R22.U32+UR10]            // Poll 4 partial F32 sumsq values (4 L2-hot lines)
    VIMNMX3.U32 R25, R32, R33, R34, PT                  // min_u32(p0, p1, p2)
    VIMNMX3.U32 R25, R25, R35, R35, PT                  // min_u32(p0..p3) (== 0 iff any partial is +0.0f)
    ISETP.EQ.U32.AND P0, PT, R25, RZ, PT                // Any partial still +0.0f sentinel?
    @P0 BRA.U.ANY w15_poll_sumsq_partials_loop          // Re-poll until all 128 partials land

    LDC R39, c[0x3][0xcf4]                              // Load 1/2048.f early (hidden behind 5-stage butterfly!)
    FADD2.FTZ R36, R32.F32x2.HI_LO, R34.F32x2.HI_LO     // Lane partial sums {p0+p2, p1+p3}
    FADD.FTZ R36, R36, R37                              // Lane total sumsq (4 tiles)
    SHFL.BFLY PT, R37, R36, 0x10, 0x1f                  // Unrolled 32-lane sumsq butterfly (xor 16)
    FADD.FTZ R36, R36, R37                              // Accumulate xor 16
    SHFL.BFLY PT, R37, R36, 0x8, 0x1f                   // Butterfly xor 8
    FADD.FTZ R36, R36, R37                              // Accumulate xor 8
    SHFL.BFLY PT, R37, R36, 0x4, 0x1f                   // Butterfly xor 4
    FADD.FTZ R36, R36, R37                              // Accumulate xor 4
    SHFL.BFLY PT, R37, R36, 0x2, 0x1f                   // Butterfly xor 2
    FADD.FTZ R36, R36, R37                              // Accumulate xor 2
    SHFL.BFLY PT, R37, R36, 0x1, 0x1f                   // Butterfly xor 1
    FADD.FTZ R36, R36, R37                              // Full 128-tile warp sumsq in R36!
    FFMA.FTZ R36, R36, R39, 1e-5                        // mean_sq + eps = sumsq * (1/2048) + 1e-5
    UIMAD UR51, UR38, 0x21, UR54                        // cur_set * 33 + h_slot (interleaved -> hides FFMA->RSQ!)
    MUFU.RSQ R36, R36                                   // inv_rms = rsqrt(mean_sq + eps)
    ULEA UR51, UR51, UR16, 0x2                          // smem + idx * 4 (interleaved -> hides RSQ->STS!)
    ULEA UR52, UR54, UR16, 0x3                          // smem + h_slot * 8
    @P4 STS [UR51+0x440], R36                           // Lane 0 stores local inv_rms_all[step&1][h_slot]
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR52+0x2a0], RZ  // Lane 0 signals local rms_ready[h_slot]

    w15_next_activation_phase:
    BRA.U UP3, w15_activation_phase_loop                // Bottom-tested phase loop (0-cy stall, falls into finish!)

    // ---- Step Complete: wait prev argmax_done FIRST, then signal step_zero_arr & advance step ----
    w15_wait_step_argmax_done:
    @P4 LDG.E.STRONG.GPU R24, [R20.U32+UR10+0x1000]     // Poll just-finished step's argmax_done (set on DONE too!)
    ISETP.NE.U32.AND P0, PT, R24, RZ, P4                // Lane 0 saw argmax_done != 0?
    @P0 BRA.U.ANY w15_record_step_done                  // Ready -> record done strictly AFTER reading argmax_done!
    NANOSLEEP 0x3f                                      // Unconditional 32-lane yield ~63 ns (never splits warp!)
    BRA.U w15_wait_step_argmax_done                     // Retry poll
    w15_record_step_done:
    ULOP3.LUT UR40, UR15, 0xff, URZ, 0xc0, !UPT          // step & 255
    USHF.L.U32 UR40, UR40, 0x2, URZ                      // (step & 255) * 4 B
    MOV R22, UR40                                        // Copy byte offset for [R.U32+UR10+0x900]
    @P4 REDG.E.ADD.STRONG.GPU [R22.U32+UR10+0x900], R58  // step_zero_arr[step&255] += 1 (strictly AFTER argmax_done!)
    UIADD3 UR15, UPT, UPT, UR15, 0x1, URZ                // ++step
    BRA.U w14_w15_decode_step_loop                       // Next decode step (or teardown on last step)

    // =================================================================================================================
    // ENGINE 6: [W8..11] Unified Embed, Task Dispatch, TMEM Drain, Inv-RMS,
    //           Fused Epilogues (LM/O/DOWN/GU/QKV) & Symmetric Argmax
    // =================================================================================================================
    // WHAT / WHY / HOW:
    //   Warps 8..11 (4 warps = 128 lanes, q = warp - 8 in 0..3) are the sole consumers of W12's TMEM D-accumulators and
    //   the sole producers of all activations, KV updates, and logits. Every GEMV kind shares ONE TMEM drain
    //   (`w811_drain_tmem_accumulator`) and ONE cached Inv-RMS fetch (`UR26 -> UR27`), keeping instruction count
    //   minimal and I-cache hot!
    //
    // Persistent Register Map (W8..11, live across tasks & KIND_ATTN):
    //   UR16    : CTA SMEM base          UR17    : warp id (8..11)
    //   UR18    : q = warp - 8 (0..3)    UR19    : task_seq (hoisted in setup_hoist_and_dispatch_engines)
    //   UR20    : monotonic accum_seq (TMEM)   UR22    : attn_kv_ph (hoisted)
    //   UR24    : side (live from SETUP) UR25    : my_rank (live from SETUP)
    //   UR26    : last_rms_key cache tag UR27    : cached last_inv_rms (F32)
    //   UR28    : sumsq_slot_seq (O/DOWN ring)  UR31    : n_layers
    //   UR32    : n_steps (>= 1)         UR33    : pos (initial ctx len)
    //   UR34    : zeroed_step            UR35    : vocab_half (lm_tiles16 * 16)
    //   UR36    : die_sms (#CTAs on die) UR38:39 : per-task dst (act_peer/logits)
    //   UR42:43 : keep_pol (L2 keep)     UR44:45 : evict_pol (L2 evict_first)
    //   UR58    : emb_flag (0/1/2)       UR59    : emb_tok / h_dst / base_tok
    //   UR60    : emb_sb / O red_base    UR61/62 : sub-tile idx / n_sub
    //   R18:19  : {my_best_val, my_best_tok} (running argmax across LM tiles)
    //   R20..22 : {lane_in_4warps = q*32+lane, j = lane>>2, out_row16 = q*4+(lane&3)}
    //   R90:91  : hoisted act_own (64b)  R96:97  : hoisted act_peer (64b)
    //   R94:95  : {w811_phase, w011_phase}     P5      : (lane < 4) (4 out rows/warp)
    // =================================================================================================================
    engine_w811_epilogues:
    UIADD3 UR18, UPT, UPT, UR17, -0x8, URZ              // q = warp - 8 (0..3 within W8..11)
    LDC.64 R94, c[0x3][0xc98]                           // {w811_phase=0, w011_phase=0} from c[0x3]
    MOV R90, UR10                                       // Hoist act_own 64b lo -> R90 (for desc[UR42] IMAD.WIDE!)
    MOV R91, UR11                                       // Hoist act_own 64b hi -> R91
    LDCU.128 UR28, c[0x3][0xf00]                        // {sumsq_seq=0, accum_seq=0, zeroed_step=0, rms=-1}
    USHF.L.U32 UR35, UR5, 0x4, URZ                      // UR35 = vocab_half = lm_tiles16 * 16 (UR0..6 hoisted!)
    LDC.64 R18, c[0x3][0xcb0]                           // {my_best_val=-1e30f, my_best_tok=0} from c[0x3]
    LOP3.LUT R20, R16, 0x7f, RZ, 0xc0, !PT              // lane_in_4warps = tid & 127 = q * 32 + lane
    SHF.R.U32.HI R21, RZ, 0x2, R17                      // j = lane >> 2 (K-stripe 0..7 in 8-col TMEM tile)
    SHF.R.U32.HI R22, RZ, 0x3, R20                      // bits 3:2 = q, bits 31:4 = 0
    LOP3.LUT R22, R22, 0x3, R17, 0xb8, !PT              // out_row16 = (R22 & ~3) | (lane & 3) = q * 4 + (lane & 3)
    ISETP.LT.U32.AND P5, PT, R17, 0x4, PT               // P5 = (lane < 4) (4 reduced-output lanes per warp)
    // Arm step-0 embed on rank-0 CTA of token_id's owner die (UR58: 0=none, 2=step0,
    // 4|split_base=inter-step)
    LDCU UR59, c[0x0][0x5dc]                            // UR59 = initial token_id from ABI
    UISETP.EQ.U32.AND UP0, UPT, UR24, URZ, UPT          // side == 0
    UISETP.GE.U32.XOR UP0, UPT, UR59, UR35, UP0         // (tok >= vocab_half) ^ (side == 0) == (tok_owner == side)
    UISETP.EQ.U32.AND UP0, UPT, UR25, URZ, UP0          // && my_rank == 0 (only rank-0 CTA embeds step 0)
    UISETP.NE.U32.AND UP0, UPT, UR35, URZ, UP0          // && vocab_half > 0 (non-empty vocab)
    USEL UR58, URZ, 0x2, !UP0                           // UR58 = emb_flag (2 for step-0 embed w/ split_base=0, else 0)
    BRA.U compute_task_dequeue_loop                     // Enter unified reducible W0..11 loop header

    // =================================================================================================================
    // ENGINE 6A: [W8..11] Unified 4-Warp Embedding Lookup (Step 0 & Steps 1..N)
    // =================================================================================================================
    // WHAT / WHY / HOW:
    //   Llama-3.2-1B ties `embed_tokens` to `lm_head`, which is already sharded 50/50 across Die 0
    //   and Die 1 in F=8 TMEM stage layout! Instead of storing a separate embedding table, ONE CTA (rank-0 of the
    //   owning die on step 0, or the winning argmax CTA on steps 1..N) reads the token's 2048-BF16 row directly out of
    //   `w[side]` in 4 warps (each warp fetches 512 BF16 via 1 cold HBM `LDG.E.256`), de-interleaves into `h_loc` SMEM,
    //   writes `h_buf[0]` to the owning die, multiplies by `norm_w[0]` (pre-scaled for deferred RMSNorm!), and
    //   broadcasts nonzero `h_scaled[0]` + 16-elem `sumsq[0]` to BOTH dies so Layer 0 QKV starts immediately!
    // =================================================================================================================
    w811_embed_token_lookup:
    UISETP.NE.U32.AND UP0, UPT, UR24, URZ, UPT          // Owning die == 1? (hoisted -> hides UISETP->@UP0!)
    USHF.R.U32.HI UR41, URZ, 0x1, UR18                  // task_flags = q >> 1 (0: hidden[0..1023], 1: [1024..2047])
    ULOP3.LUT UR46, UR18, 0x1, URZ, 0xc0, !UPT          // s_hi = q & 1 (splits 8 stripes into 0..3 / 4..7)
    USHF.L.U32 UR48, UR24, 0x3, URZ                     // side * 8 B (hoisted -> hides USHF->LDCU.64!)
    @UP0 UIADD3 UR59, UPT, UPT, UR59, -UR35, URZ        // local_row = tok - side * vocab_half
    USHF.R.U32.HI UR47, URZ, 0x4, UR59                  // tile_idx = local_row >> 4 (uniform!)
    ULOP3.LUT UR40, UR59, 0xf, URZ, 0xc0, !UPT          // embed_row16 = local_row & 15 (uniform!)
    USHF.R.U32.HI UR56, URZ, 0x2, UR40                  // warp_q = embed_row16 >> 2 (for em_own lookup!)
    ULOP3.LUT UR57, UR40, 0x3, URZ, 0xc0, !UPT          // row4_in_q = embed_row16 & 3 (for escape match!)
    ULEA UR55, UR56, UR57, 0x5                          // warp_q * 32 + row4_in_q (uniform!)
    MOV R54, UR57                                       // Save row4_in_q in safe R54 (survives LDG.E.128 R48..R51!)
    LOP3.LUT R29, R17.reuse, 0x7, RZ, 0xc0, !PT         // k_stripe_j = lane & 7 (R17.reuse!)
    SHF.R.U32.HI R30, RZ, 0x3, R17                      // stage_block = lane >> 3 (0..3; clears R17.reuse!)
    USHF.L.U32 UR40, UR46, 0x2, URZ                     // s_hi * 4
    IADD3 R30, R30, UR40, RZ                            // s = s_hi*4 + stage_block (stripe index 0..7)
    LEA R27, R29, UR55, 0x2                             // tmem_lane = warp_q*32 + k_stripe_j*4 + row4_in_q
    UIMAD UR40, UR3, 0x740, UR41                        // w_lm_base + task_flags = w_layers * 1856 + task_flags
    ULEA UR55, UR47, UR40, 0x1                          // stage_idx = tile_idx * 2 + w_lm_base + task_flags
    UIMAD UR40, UR3, 0x740, URZ                         // w_layers * 1856
    ULEA UR40, UR5, UR40, 0x1                           // total_stages = w_layers * 1856 + lm_tiles16 * 2
    LDCU.64 UR50, c[0x0][UR48+0x5f0]                    // em_own = escape_meta[side] (64b, on-the-fly -> 0 perm UR!)
    LDCU.64 UR48, c[0x0][UR48+0x580]                    // w_own = w[side] (64b compressed body base)
    UIMAD.WIDE.U32 UR38, UR40, 0x20, UR50               // UR38:39 = esc_pool_own = em_own + total_stages * 32 B
    USHF.L.U32 UR40, UR55, 0x5, URZ                     // stage_idx * 32 B (StageWarpMeta stride)
    ULEA UR40, UR56, UR40, 0x3                          // meta_off = stage_idx * 32 + warp_q * 8
    UIMAD.WIDE.U32 UR48, UR55, 0x6000, UR48             // body = w_own + stage_idx * 24576 (uniform 64b!)
    MOV R24, UR50                                       // em_own lo
    IADD3 R24, P0, PT, R24, UR40, RZ                    // &em_own[stage_idx][warp_q] lo
    MOV R25, UR51                                       // em_own hi
    IADD3.X R25, PT, PT, R25, RZ, RZ, P0, !PT           // hi
    LDG.E.64 R42, desc[UR42][R24.64]                    // Load {emb_off, emb_hb_cnt} with keep_pol
    // Compute compressed low ptr (16B) and nibble ptr (8B) for (s, tmem_lane)
    SHF.L.U32 R27, R27, 0x5, RZ                         // tmem_lane * 32
    SHF.R.U32.HI R44, RZ, 0x1, R30                      // s4 = s >> 1 (0..3)
    LOP3.LUT R45, R30, 0x1, RZ, 0xc0, !PT               // ds = s & 1 (0 or 1)
    SHF.L.U32 R45, R45, 0x4, RZ                         // ds * 16
    IADD3 R45, R45, R27, RZ                             // tmem_lane*32 + ds*16
    LEA R44, R44, R45, 0xc                              // low_off = s4*4096 + tmem_lane*32 + ds*16
    IADD3 R64, P0, PT, R44, UR48, RZ                    // low_ptr lo
    IADD3.X R65, PT, PT, RZ, UR49, RZ, P0, !PT          // low_ptr hi
    SHF.R.U32.HI R44, RZ, 0x2, R30                      // n2 = s >> 2 (0 or 1)
    LOP3.LUT R45, R30, 0x3, RZ, 0xc0, !PT               // n_in = s & 3 (0..3)
    SHF.L.U32 R45, R45, 0x3, RZ                         // n_in * 8
    IADD3 R45, R45, 0x4000, R27                         // 16384 + tmem_lane*32 + n_in*8
    LEA R44, R44, R45, 0xc                              // nib_off = 16384 + n2*4096 + tmem_lane*32 + n_in*8
    IADD3 R66, P0, PT, R44, UR48, RZ                    // nib_ptr lo
    IADD3.X R67, PT, PT, RZ, UR49, RZ, P0, !PT          // nib_ptr hi
    LDG.E.128 R48, desc[UR44][R64.64]                   // Load 16B low (R48..R51 -> 16 weights)
    LDG.E.64 R52, desc[UR44][R66.64]                    // Load 8B nibble (R52..R53 -> 16 weights)
    ULEA UR40, UR41, UR16, 0xb                          // smem + task_flags * 2048 B (1024 BF16 per half)
    UIADD3 UR40, UPT, UPT, UR40, 0x2f400, URZ           // h_loc SMEM (+0x2f400 merge_smem, safe)
    LEA R28, R30, UR40, 0x8                             // h_loc + s * 256 B (de-interleaved stripe)
    LEA R28, R29, R28, 0x4                              // R28 = &h_loc[s*256 + k_stripe_j*16]
    // Hide st_die/emb_set_off0/norm_w setup inside cold HBM RTT (+0x1000 folded into STG imms!)
    ULOP3.LUT UR60, UR58, 0x1, URZ, 0xc0, !UPT          // emb_sb = UR58 & 1 (0 for step 0, step_parity^1 inter-step)
    UIMAD UR57, UR60, 0x89900, URZ                      // emb_set_off0 = emb_sb * sizeof(ActSet)
    UISETP.EQ.U32.AND UP1, UPT, UR41, UR24, UPT         // task_flags == side? (own die owns this task_flags half)
    USEL UR62, UR10, UR8, UP1                           // st_die lo = (task_flags == side) ? act_own.lo : act_peer.lo
    USEL UR63, UR11, UR9, UP1                           // st_die hi = (task_flags == side) ? act_own.hi : act_peer.hi
    UIMAD.WIDE UR62, UR41, -0x800, UR62                 // st_die -= task_flags*2048 (unifies h_buf & h_scaled!)
    LDCU.64 UR48, c[0x0][0x590]                         // Load norm_w[0] global ptr (UR48:49)
    // Dual-pipe ROTR4 unpack 16 BF16 weights (low=R48..51, nibble=R52..53 -> R32..39)
    PRMT R62, R43, 0x3333, RZ                           // high_byte_base4 = (emb_hb_cnt >> 24) * 0x01010101
    LOP3.LUT R56, R52, 0x87878787, RZ, 0xc0, !PT        // nib0 LO mask
    LOP3.LUT R57, R53, 0x87878787, RZ, 0xc0, !PT        // nib1 LO mask
    IMAD.IADD R56, R62.reuse, 0x1, R56                  // nib0 LO + high_byte_base4 (R62.reuse!)
    IMAD.IADD R57, R62, 0x1, R57                        // nib1 LO + high_byte_base4 (unflagged clears reuse)
    SHF.R.W.U32 R58, R52, 0x4, R52                      // rotr4(nib0)
    PRMT R32, R48.reuse, 0x5140, R56.reuse              // Unpack half0 w0,w1 -> R32 (double reuse!)
    PRMT R33, R48, 0x7362, R56                          // Unpack half0 w2,w3 -> R33
    PRMT R36, R50.reuse, 0x5140, R57.reuse              // Unpack half1 w0,w1 -> R36 (double reuse!)
    PRMT R37, R50, 0x7362, R57                          // Unpack half1 w2,w3 -> R37
    LOP3.LUT R56, R58, 0x87878787, RZ, 0xc0, !PT        // nib0 HI mask
    SHF.R.W.U32 R58, R53, 0x4, R53                      // rotr4(nib1)
    LOP3.LUT R57, R58, 0x87878787, RZ, 0xc0, !PT        // nib1 HI mask
    IMAD.IADD R56, R62.reuse, 0x1, R56                  // nib0 HI + high_byte_base4 (R62.reuse!)
    IMAD.IADD R57, R62, 0x1, R57                        // nib1 HI + high_byte_base4 (unflagged clears reuse)
    PRMT R34, R49.reuse, 0x5140, R56.reuse              // Unpack half0 w4,w5 -> R34 (double reuse!)
    PRMT R35, R49, 0x7362, R56                          // Unpack half0 w6,w7 -> R35
    PRMT R38, R51.reuse, 0x5140, R57.reuse              // Unpack half1 w4,w5 -> R38 (double reuse!)
    PRMT R39, R51, 0x7362, R57                          // Unpack half1 w6,w7 -> R39
    STS.128 [R28], R32                                  // Store low 16B (8 BF16) to h_loc
    STS.128 [R28+0x80], R36                             // Store high 16B (8 BF16) to h_loc+128B
    // Patch any lossless escapes in this warp's half of h_loc (k10 >> 9 == s_hi && r4 == row4_in_q in R54)
    LDCU UR56, c[0x0][0x5e4]                            // Read mode on-the-fly (0 perm UR!)
    ULOP3.LUT UP0, URZ, UR56, 0x8000, URZ, 0xc0, !UPT   // kModeSkipEsc?
    BRA.U UP0, w811_embed_esc_done                      // Skip embed escape patch in body_only mode
    LOP3.LUT R44, R43, 0xffffff, RZ, 0xc0, !PT          // emb_cnt = emb_hb_cnt & 0xFFFFFF
    R2UR UR56, R44                                      // Uniform emb_cnt in UR56
    UISETP.EQ.U32.AND UP0, UPT, UR56, URZ, UPT          // emb_cnt == 0?
    BRA.U UP0, w811_embed_esc_done                      // No escapes in this embed warp
    MOV R45, R17                                        // e = lane (32-lane parallel)
    w811_embed_esc_loop:
    ISETP.LT.U32.AND P0, PT, R45, UR56, PT              // e < emb_cnt?
    VOTEU.ANY UP0, P0                                   // Any lane active?
    BRA.U !UP0, w811_embed_esc_done                     // Done embed escape patching
    IADD3 R46, R42, R45, RZ                             // emb_off + e
    LEA R24, P1, R46, UR38, 0x2                         // &esc_pool[emb_off + e] lo (carry -> P1)
    IADD3.X R25, PT, PT, RZ, UR39, RZ, P1, !PT          // hi
    @P0 LDG.E R46, desc[UR42][R24.64]                   // Load escape record
    SHF.R.U32.HI R47, RZ, 0xc, R46                      // rec >> 12
    LOP3.LUT R47, R47, 0x3, RZ, 0xc0, !PT               // r4_e = (rec >> 12) & 3
    ISETP.EQ.U32.AND P1, PT, R47, R54, P0               // r4_e == row4_in_q (R54) && active?
    LOP3.LUT R48, R46, 0x3ff, RZ, 0xc0, !PT             // k10 = rec & 0x3FF
    SHF.R.U32.HI R49, RZ, 0x9, R48                      // k10 >> 9 (0 for s_hi=0, 1 for s_hi=1)
    ISETP.EQ.U32.AND P1, PT, R49, UR46, P1              // && belongs to this warp's half (s_hi)!
    LEA R48, R48, UR40, 0x1                             // h_loc + k10 * 2
    SHF.R.U32.HI R49, RZ, 0x10, R46                     // true_u16 = rec >> 16
    @P1 STS.U16 [R48], R49                              // Patch exact BF16 weight in h_loc SMEM!
    IADD3 R45, R45, 0x20, RZ                            // e += 32
    BRA.U w811_embed_esc_loop                           // Next embed escape batch
    w811_embed_esc_done:
    USHF.L.U32 UR46, UR18, 0xa, URZ                     // UR46 = q * 1024 B (= task_flags*2048 + s_hi*1024!)
    // 124M-K: 2x 512B vectorized 128-bit embed (early h_scaled & sumsq before h_buf!)
    LEA R58, R17, UR46, 0x4                             // glob_off = q*1024 + lane*16 (512B/iter)
    LOP3.LUT P1, RZ, R17, 0x1, RZ, 0xc0, !PT            // !P1 = ((lane & 1) == 0): 16 sumsq writers/warp
    UMOV UR56, 0x1                                      // 2 iters (1..0) x 512B = 1024 B
    w811_embed_norm_store_loop:
    LDS.128 R40, [R58+UR16+0x2f400]                         // Load 8 BF16 hidden (h_loc, 512B/warp)
    LDG.E.128 R44, [R58.U32+UR48]                           // Load 8 BF16 norm_w (coalesced 512B)
    IADD3 R60, R58, UR57, RZ                                // emb_set_off0 + glob_off
    SHF.R.U32.HI R27, RZ, 0x5, R58                          // tile_idx = glob_off >> 5
    LEA R27, R27, UR57, 0x2                                 // emb_set_off0 + tile_idx * 4
    // Unpack 8 BF16 hidden -> F32 (R64..R71) for sumsq & compute scaled BF16x2 (R48..R51).
    SHF.L.U32 R64, R40.reuse, 0x10, RZ                      // hf0 -> F32
    LOP3.LUT  R65, R40.reuse, 0xffff0000, RZ, 0xc0, !PT     // hf1 -> F32
    HMUL2.BF16_V2 R48, R40.reuse, R44                       // scaled[0..1]
    HSET2.BF16_V2.EQ.AND R23, R40, RZ.H0_H0, PT             // +-0 check h[0..1]
    LOP3.LUT R40, R40, 0x80008000, R23, 0xf8, !PT           // canon h[0..1]
    HSET2.BF16_V2.EQ.AND R24, R48, RZ.H0_H0, PT             // +-0 check s[0..1]
    LOP3.LUT R48, R48, 0x80008000, R24, 0xf8, !PT           // canon s[0..1]
    SHF.L.U32 R66, R41.reuse, 0x10, RZ                      // hf2 -> F32
    LOP3.LUT  R67, R41.reuse, 0xffff0000, RZ, 0xc0, !PT     // hf3 -> F32
    HMUL2.BF16_V2 R49, R41.reuse, R45                       // scaled[2..3]
    HSET2.BF16_V2.EQ.AND R23, R41, RZ.H0_H0, PT             // +-0 check h[2..3]
    LOP3.LUT R41, R41, 0x80008000, R23, 0xf8, !PT           // canon h[2..3]
    HSET2.BF16_V2.EQ.AND R24, R49, RZ.H0_H0, PT             // +-0 check s[2..3]
    LOP3.LUT R49, R49, 0x80008000, R24, 0xf8, !PT           // canon s[2..3]
    SHF.L.U32 R68, R42.reuse, 0x10, RZ                      // hf4 -> F32
    LOP3.LUT  R69, R42.reuse, 0xffff0000, RZ, 0xc0, !PT     // hf5 -> F32
    HMUL2.BF16_V2 R50, R42.reuse, R46                       // scaled[4..5]
    HSET2.BF16_V2.EQ.AND R23, R42, RZ.H0_H0, PT             // +-0 check h[4..5]
    LOP3.LUT R42, R42, 0x80008000, R23, 0xf8, !PT           // canon h[4..5]
    HSET2.BF16_V2.EQ.AND R24, R50, RZ.H0_H0, PT             // +-0 check s[4..5]
    LOP3.LUT R50, R50, 0x80008000, R24, 0xf8, !PT           // canon s[4..5]
    SHF.L.U32 R70, R43.reuse, 0x10, RZ                      // hf6 -> F32
    LOP3.LUT  R71, R43.reuse, 0xffff0000, RZ, 0xc0, !PT     // hf7 -> F32
    HMUL2.BF16_V2 R51, R43.reuse, R47                       // scaled[6..7]
    HSET2.BF16_V2.EQ.AND R23, R43, RZ.H0_H0, PT             // +-0 check h[6..7]
    LOP3.LUT R43, R43, 0x80008000, R23, 0xf8, !PT           // canon h[6..7]
    HSET2.BF16_V2.EQ.AND R24, R51, RZ.H0_H0, PT             // +-0 check s[6..7]
    LOP3.LUT R51, R51, 0x80008000, R24, 0xf8, !PT           // canon s[6..7]
    // 16-BF16 tile sumsq across lane pair (2k, 2k+1) -> early h_scaled & sumsq STGs before h_buf!
    FMUL.FTZ R44, R64, R64                                  // sq = hf0^2
    FFMA.FTZ R44, R65, R65, R44                             // + hf1^2
    FFMA.FTZ R44, R66, R66, R44                             // + hf2^2
    FFMA.FTZ R44, R67, R67, R44                             // + hf3^2
    FFMA.FTZ R44, R68, R68, R44                             // + hf4^2
    FFMA.FTZ R44, R69, R69, R44                             // + hf5^2
    FFMA.FTZ R44, R70, R70, R44                             // + hf6^2
    FFMA.FTZ R44, R71, R71, R44                             // + hf7^2 (8-elem lane sumsq)
    SHFL.BFLY PT, R45, R44, 0x1, 0x1f                       // Exchange with pair lane (16-BF16 tile)
    FADD.FTZ R44, R44, R45                                  // Full 16-BF16 tile sumsq
    FADD.FTZ.RM R44, R44, -0.0                              // Map +0.0f -> -0.0f sentinel
    STG.E.128.STRONG.GPU [R60.U32+UR10+0x1580], R48         // Early h_scaled[0] -> own die
    STG.E.128.STRONG.GPU [R60.U32+UR8+0x1580], R48          // Early h_scaled[0] -> peer die
    @!P1 STG.E.STRONG.GPU [R27.U32+UR10+0x22580], R44       // Early sumsq[0] -> own die
    @!P1 STG.E.STRONG.GPU [R27.U32+UR8+0x22580], R44        // Early sumsq[0] -> peer die
    STG.E.128.STRONG.GPU [R60.U32+UR62+0x46880], R40        // h_buf[0] -> owning die
    IADD3 R58, R58, 0x200, RZ                           // Advance glob_off +512 B
    UIADD3 UR56, UP0, UPT, UR56, -0x1, URZ              // --rem_blks; UP0 = carry
    BRA.U UP0, w811_embed_norm_store_loop               // 2nd 512B half
    UMOV UR13, URZ                                      // Default ret slot (0) -> w811_embed_after_barrier
    BRA.U w811_barrier_trampoline                       // Sync 4-warp w811_bar via shared UR2UP trampoline
    w811_embed_after_barrier:
    UISETP.GE.U32.AND UP0, UPT, UR58, 0x4, UPT          // Inter-step embed (UR58 == 4|split_base)?
    UMOV UR58, URZ                                      // Clear emb_flag
    BRA.U UP0, w811_signal_w14_next_step                // Inter-step -> shared tq_take + reset my_best!
    BRA.U compute_task_dequeue_loop                     // Step 0 embed -> straight into shared tq dequeue!

    // =================================================================================================================
    // ENGINE 6B: [W8..11] Post-Dequeue Previous-Step ActSet Zeroing & Dispatch
    // =================================================================================================================
    // WHAT / WHY / HOW:
    //   Because W15 uses lock-free `+0.0 == unwritten` sentinel polling on ping-pong `ActSet sets[step & 1]`, the
    //   previous step's `ActSet` must be zeroed before step `s+1` reuses it. Rather than inserting a global stop-
    //   the-world barrier, W8..11 amortizes clearing `sets[(step-1)&1]` across all 74 CTAs/die as soon as each CTA
    //   reaches `KIND_LM` (after W15 confirms all die CTAs finished `prev_step` via `step_zero_arr[prev&255]`) —
    //   completely overlapping zeroing with LM weight streaming!
    // =================================================================================================================
    w811_dispatch_task:
    UISETP.GE.U32.AND UP0, UPT, UR47, 0x5, UPT          // tk >= KIND_LM? (hoisted -> 0-cy stall!)
    UISETP.LT.U32.AND UP0, UPT, UR30, UR52, UP0         // && zeroed_step < td.step? (0.01% cold out-of-line!)
    UISETP.GE.U32.AND UP1, UPT, UR47, 0x6, UPT          // UP1 = KIND_STEP_END or KIND_DONE (hoisted -> 0-cy!)
    ULOP3.LUT UR53, UR52, 0x1, URZ, 0xc0, !UPT          // UR53 = step_parity = td.step & 1
    UIMAD UR54, UR53, 0x89900, URZ                      // UR54 = act_set_off = step_parity * sizeof(ActSet) (+0x1000)
    UMOV UR61, URZ                                      // UR61 = sub = 0 (sub-tile loop index)
    USHF.R.U32.HI UR62, URZ, 0x1, UR50                  // Default n_sub = stages_in_task >> 1 (QKV,GU,LM)
    UISETP.EQ.U32.AND UP3, UPT, UR47, 0x2, UPT          // UP3 = (KIND_O || KIND_DOWN) (hoisted!)
    UISETP.EQ.U32.OR  UP3, UPT, UR47, 0x4, UP3          // || td.kind == KIND_DOWN?
    BRA.U UP0, w811_zero_prev_actset_cold               // 99.99% NT fall-through! (cold 1x/step reset out-of-line)
    w811_after_prev_actset_zero:
    BRA.U UP1, w811_argmax_step_end_or_done             // Route to symmetric argmax & step end (0-cy stall!)

    // =================================================================================================================
    // ENGINE 6C: [W8..11] Branchless Unified GEMV Sub-Tile Prep (0 BRAs!)
    // =================================================================================================================
    // WHAT / WHY / HOW:
    //   Predicates both LM (`@UP0`) and O/DOWN (`@UP3`) setup directly in uniform instructions with ZERO branches:
    //     - `UP3 = (KIND_O || KIND_DOWN)` (the two Megatron-TP all-reduce kinds)
    //     - `UP4 = is_loc` (this die owns the output half -> fuse residual + norm)
    //     - `UP5 = KIND_DOWN` (on O/DOWN) or `KIND_GU` (on QKV/GU/LM)
    //     - `UP2 = (step == n_steps - 1)` (only final step writes global `logits_out`)
    // =================================================================================================================
    UISETP.EQ.U32.AND UP5, UPT, UR47, 0x3, UPT           // Default UP5 = KIND_GU (overwritten by @UP3 below)
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x5, UPT           // UP0 = KIND_LM (hidden behind @UP3 ops -> 0-cy stall!)
    @UP3 UIADD3.64 UR38, UPT, UPT, UR8, 0x0, URZ         // O/DOWN: UR38:39 = act_peer (UP3 already ready -> S1!)
    @UP3 UISETP.EQ.U32.AND UP5, UPT, UR47, 0x4, UPT      // O/DOWN: UP5 = (td.kind == KIND_DOWN)
    @UP3 ULOP3.LUT UP4, URZ, UR51, 0x1, URZ, 0xc0, !UPT  // O/DOWN: UP4 = is_loc = (td.task_flags & 1) != 0
    @UP3 ULEA UR59, UR48, UR62, 0x1                      // O/DOWN: hoist h_dst = 2*l + (O?1:2)
    @UP3 ULOP3.LUT UR62, UR62, 0x3, URZ, 0x3c, !UPT      // O/DOWN: n_sub = UR62 ^ 3 (O: 1^3 = 2, DOWN: 2^3 = 1!)
    @UP3 ULOP3.LUT UR40, UR28, 0x3, URZ, 0xc0, !UPT      // O/DOWN: red_slot = sumsq_slot_seq & 3
    @UP3 ULEA UR60, UR40, UR16, 0x5                      // O/DOWN: UR60 = UR16 + red_slot * 32 (red_smem base)
    @UP0 UIADD3 UR55, UPT, UPT, UR52, 0x1, URZ           // LM: td.step + 1 (0-cy wait on UP0!)
    @UP0 UISETP.EQ.U32.AND UP2, UPT, UR55, UR0, UPT      // LM: UP2 = is_final_step (write logits_out iff final)
    @UP0 LDCU.64 UR38, c[0x0][0x5b8]                     // LM: UR38:39 = logits_out (shared base for pack128)
    @UP0 UIMAD UR59, UR24, UR35, URZ                     // LM: UR59 = side * vocab_half (uniform die base token id!)

    // =================================================================================================================
    // ENGINE 6D: [W8..11] Unified Bottom-Tested Sub-Tile Loop, TMEM Drain, Inv-RMS & Epilogues
    // =================================================================================================================
    // WHAT / WHY / HOW:
    //   Every GEMV sub-tile (`n_sub >= 1` always) flows through ONE bottom-tested pipeline:
    //     1. `w811_drain_tmem_accumulator`: Wait `d_full[accum_seq & 3]`, issue `LDTM.x8`, release `d_empty` early, mux
    //        diagonal col `j = lane>>2` via 3-stage `FSEL`, and reduce across 8 K-stripes via `SHFL.BFLY(4,8,16)`
    //        (overlapping the Inv-RMS cache-tag check inside the `SHFL.BFLY` shadow!).
    //     2. `w811_dispatch_scaled_epilogue`: QKV/GU/LM share ONE `FMUL R32, R32, UR27` (95%+ Inv-RMS cache hit falls
    //        straight through; 5% miss runs out-of-line); hottest `KIND_GU` (8,192 sub-tiles/step) falls straight
    //        through both dispatch and `w811_pack64_and_store_bf16x4` -> `w811_next_subtile`!
    // =================================================================================================================
    w811_subtile_epilogue_loop:
    // Pre-drain O/DOWN address prep & overlapped global preloads (preserves 100% LDTM shadow!)
    BRA.U !UP3, w811_drain_tmem_accumulator             // QKV/GU/LM jump straight to unified TMEM drain (UP3 hoisted)
    UIADD3 UR40, UPT, UPT, UR49, UR61, URZ              // td.tile_idx + sub
    ULOP3.LUT UR40, UR40, 0x3f, URZ, 0xc0, !UPT         // half_t = (td.tile_idx + sub) & 63 (tile within 1024-dim half)
    ULEA UR55, UR40, UR18, 0x2                          // half_t * 4 + q
    USHF.L.U32 UR55, UR55, 0x2, URZ                     // local_row_off = half_t * 16 + q * 4 (kept live in UR55!)
    ULEA UR40, UR48, 0x26880, 0xc                       // &o_part[l] offset (+0x1000 + 0x25880 + l*4096 B)
    @UP5 UIADD3 UR40, UPT, UPT, UR40, 0x10000, URZ      // &down_part[l] offset (+0x36880 + l*4096 B, UP5=DOWN)
    ULEA UR40, UR55, UR40, 0x2                          // part_off_bytes = +0x26880/0x36880 + l*4096 + local_row_off*4
    UIADD3 UR40, UPT, UPT, UR40, UR54, URZ              // + act_set_off (exact 32b offset from act_own/act_peer!)
    MOV R64, UR40                                       // Remote half offset (overwritten by local LEA below; -1 BRA!)
    BRA.U !UP4, w811_drain_tmem_accumulator             // Remote skips local preloads; local falls straight through!
    LEA R64, R17.reuse, UR40, 0x2                         // R64 = part_off + act_set_off + lane*4 (R17.reuse!)
    IADD3 R25, R17, UR55, RZ                              // local_row_off + lane (hits & clears R17.reuse!)
    ULEA UR40, UR59, UR54, 0xb                            // act_set_off + h_dst * 2048 B (-0x800 folded into h_src!)
    LEA R66, R25, UR40, 0x1                               // R66 = act_set_off + h_dst*2048 + row*2 (h_src/h_dst)
    LDCU.64 UR56, c[0x0][0x590]                           // Load norm_w base ptr (direct 0-cy LDCU, UR56:57)
    ULEA UR40, UR59, UR24, 0x1                            // h_dst * 2 + side (UR24 = side!)
    MOV R24, UR40                                         // Copy for norm_w & h_scaled index
    LEA R60, R24, R25, 0xa                                // R60 = h_dst*2048 + side*1024 + row + lane (reused loc_got)
    LEA R68, P0, R60, UR56, 0x1                           // norm_w 64b ptr lo = norm_w + R60 * 2 (carry -> P0)
    IADD3.X R69, PT, PT, RZ, UR57, RZ, P0, !PT            // norm_w 64b ptr hi
    @P5 LDG.E.U16.STRONG.GPU R70, [R66.U32+UR10+0x46080]  // Overlapped preload h_buf[h_src] (h_dst-1 == -0x800!)
    @P5 LDG.E.STRONG.GPU R71, [R64.U32+UR10]              // Overlapped preload peer partial part_own (lanes 0..3)
    @P5 LDG.E.U16 R72, desc[UR42][R68.64]                 // Overlapped preload norm_w[h_dst] L2::evict_last (lanes <4)

    // ---- ONE UNIFIED TMEM DRAIN (monotonic accum_seq in UR29; taddr == 0!) ----
    w811_drain_tmem_accumulator:
    ULOP3.LUT UR40, UR29, 0x3, URZ, 0xc0, !UPT          // accum_slot = accum_seq & 3
    ULEA UR56, UR40, UR16, 0x3                          // SMEM + accum_slot * 8 B (d_full +0x60, d_empty +0x80)
    USHF.R.U32.HI UR57, URZ, 0x2, UR29                  // accum_seq >> 2 (lap count)
    ULEA UR40, UR40, 0x1c0, 0x4                         // UR40 = d_col = 0x1c0 + accum_slot*16 (taddr == 0!)
    USHF.L.U32 UR57, UR57, 0x1f, URZ                    // Shift phase bit to bit 31 (zeros in bits 30:0!)
    MOV R23, UR57                                       // Phase bit in vector reg for TRYWAIT
    w811_wait_accum_full:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR56+0x60], R23  // Wait for W12 tcgen05 MMA commit on d_full[accum_slot]
    @!P0 BRA.U.ANY w811_wait_accum_full                  // Spin until accumulator tile is ready -> LDTM.x8!
    LDTM.x8 R32, tmem[UR40]                              // Issue TMEM 8-col F32 drain -> R32..R39
    UIADD3 UR29, UPT, UPT, UR29, 0x1, URZ                // ++accum_seq (hidden inside LDTM.x8 latency!)
    LOP3.LUT P0, RZ, R21.reuse, 0x1, RZ, 0xc0, !PT       // P0 = (j & 1) (8-to-1 mux bit 0)
    LOP3.LUT P1, RZ, R21.reuse, 0x2, RZ, 0xc0, !PT       // P1 = (j & 2) (8-to-1 mux bit 1)
    LOP3.LUT P2, RZ, R21, 0x4, RZ, 0xc0, !PT             // P2 = (j & 4) (8-to-1 mux bit 2)
    FSEL R32, R32, R33, !P0                              // Mux cols (0,1); forces LDTM wait before d_empty
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR56+0x80], RZ    // Early d_empty[accum_slot] arrive -> wake W12 immediately
    FSEL R34, R34, R35, !P0                              // Mux cols (2,3) by j&1 (even R34)
    FSEL R37, R36, R37, !P0                              // Mux cols (4,5) by j&1 into ODD R37 (0 bank conflict!)
    FSEL R39, R38, R39, !P0                              // Mux cols (6,7) by j&1 into ODD R39 (0 bank conflict!)
    FSEL R32, R37, R32, P2                               // Mux (0/1 vs 4/5) by j&4 (odd R37 + even R32 -> 0 conflict!)
    FSEL R35, R39, R34, P2                               // Mux (2/3 vs 6/7) by j&4 into ODD R35 (0 bank conflict!)
    FSEL R32, R32, R35, !P1                              // Final 8-to-1 select (even R32 + odd R35 -> 0 conflict!)
    // Overlap Inv-RMS cache-tag check & QKV predicate inside 3-stage SHFL.BFLY shadow (UDP 100% idle!)
    SHFL.BFLY PT, R33, R32, 0x4, 0x1f                   // Exchange K-stripe partial with lane^4 (j^1)
    USHF.L.U32 UR40, UR48, 0x1, URZ                     // h_slot = 2 * td.layer (for LM, td.layer == n_layers!)
    @UP5 UIADD3 UR40, UPT, UPT, UR40, 0x1, URZ          // h_slot = 2*l + 1 for GU (harmless on O/DOWN!)
    FADD.FTZ R32, R32, R33                              // Sum 2 K-stripes
    SHFL.BFLY PT, R33, R32, 0x8, 0x1f                   // Exchange with lane^8 (j^2)
    ULEA UR56, UR52, UR40, 0x8                          // key = (step << 8) | h_slot
    UISETP.NE.U32.AND UP0, UPT, UR56, UR31, !UP3        // Inv-RMS miss iff !UP3 && key != last_rms_key (-1 BRA!)
    FADD.FTZ R32, R32, R33                              // Sum 4 K-stripes
    SHFL.BFLY PT, R33, R32, 0x10, 0x1f                  // Exchange with lane^16 (j^4)
    UISETP.EQ.U32.AND UP1, UPT, UR47, URZ, UPT          // UP1 = KIND_QKV (hoisted -> 0-cy stall below!)
    @!UP3 UISETP.NE.U32.AND UP4, UPT, UR61, URZ, UPT    // GU: sub == 1? (free UP4 on !UP3 -> 0-cy BRA stall!)
    FADD.FTZ R32, R32, R33                              // Final 8-stripe F32 dot product in R32!

    // ---- ONE UNIFIED INV-RMS CACHE CHECK & SHARED SCALED MULTIPLY (GU FALLS STRAIGHT THROUGH!) ----
    BRA.U UP3, w811_epilogue_o_down                     // O/DOWN (UP3 hoisted) skip inv_rms -> straight to epilogue
    BRA.U UP0, w811_fetch_inv_rms_miss_cold             // 95%+ Inv-RMS cache hit falls straight through (0-cy stall!)
    w811_dispatch_scaled_epilogue:
    FMUL.FTZ R32, R32, UR27                             // Shared scaled = acc * inv_rms for GU/LM/QKV (-3 FMULs!)
    BRA.U !UP5, w811_epilogue_lm_or_qkv                 // Hottest KIND_GU (8,192 sub-tiles/step!) falls through!

    // ---- EPILOGUE: KIND_GU (sub==0 gate SiLU overlapped with W12 up; sub==1 falls through pack64 & next_subtile!)
    // ----
    BRA.U UP4, w811_epilogue_swiglu_up_multiply         // Fuse silu(gate) * up and store (UP4 hoisted -> 0-cy!)
    FMUL.FTZ R25, R32, -1.4426950216293335              // -gate_scaled * log2(e) (exact 0xbfb8aa3b inline imm!)
    MUFU.EX2 R25, R25                                   // exp(-gate_scaled) (hide SFU latency with addr math!)
    ULEA UR40, UR48, 0x6a880, 0xd                       // +0x1000 + 0x69880 + l * 8192 B (swiglu_buf)
    ULEA UR40, UR49, UR40, 0x5                          // + td.tile_idx * 32 B (16 BF16/tile)
    UIADD3 UR40, UPT, UPT, UR40, UR54, URZ              // + act_set_off (32b offset into act_own)
    LEA R64, R22, UR40, 0x1                             // + q * 8 B on lane 0 (R22 == q*4 on lane 0!)
    FADD.FTZ R25, R25, 1.0                              // 1.0f + exp(-gate_scaled) (inline imm!)
    MUFU.RCP R25, R25                                   // sigmoid(gate_scaled) = 1 / (1 + exp(-gate_scaled))
    FMUL.FTZ R54, R32, R25                              // silu(gate_scaled) = gate_scaled * sigmoid(gate_scaled)
    BRA.U w811_next_subtile                             // Loop back to drain up projection (sub == 1)
    w811_epilogue_swiglu_up_multiply:
    FMUL.FTZ R32, R54, R32                              // swiglu = silu(gate_scaled) * up_scaled (R32 already scaled!)
    w811_pack64_and_store_bf16x4:
    IMAD.WIDE.U32 R64, R64, 0x1, R90                    // 64b dst ptr = act_own + off (before SHFL -> 0 stall!)
    SHFL.DOWN PT, R33, R32, 0x1, 0x1f                   // Gather lane+1 value (shared by GU & QKV!)
    F2FP.BF16.F32.PACK_AB R40, R33, R32                 // Fast ALU pack BF16x2 (hi=lane+1, lo=lane)
    HSET2.BF16_V2.EQ.AND R23, R40, RZ.H0_H0, PT         // 0xFFFF in each +-0.0 BF16 lane, else 0x0000
    LOP3.LUT R40, R40, 0x80008000, R23, 0xf8, !PT       // Map exact +0.0 -> -0.0 in BF16x2
    SHFL.DOWN PT, R41, R40, 0x2, 0x1f                   // Gather rows 2..3 BF16x2 from lane 2
    @P4 STG.E.64.STRONG.GPU desc[UR42][R64.64], R40     // Store 4 nonzero BF16s (GPU-coherent) -> next_subtile!

    // ---- Unified Bottom-Tested Sub-Tile Loop Back-Edge & O/DOWN SumSq Finish ----
    w811_next_subtile:
    UIADD3 UR61, UPT, UPT, UR61, 0x1, URZ               // ++sub
    UISETP.LT.U32.AND UP0, UPT, UR61, UR62, UPT         // sub < n_sub?
    UPLOP3.LUT UP1, UPT, UP3, UP4, UPT, 0xc0, 0x0       // UP1 = UP3 && UP4 (local O/DOWN; hides UISETP->BRA!)
    BRA.U UP0, w811_subtile_epilogue_loop               // Loop iff more sub-tiles (-1 HOT BRA!)
    BRA.U !UP1, compute_task_dequeue_loop               // QKV/GU/LM/remote-O/DOWN exit in 1 BRA (-1 HOT BRA!)
    UMOV UR13, 0x4                                      // Return slot 2 (UP2, 1st BRA!) -> sumsq after barrier
    BRA.U w811_barrier_trampoline                       // Sync W8..11 so all 4 warps' sumsq are in red_smem

    // ---- EPILOGUE: KIND_LM (Running Argmax w/ R32/R18 .reuse!) & KIND_QKV ----
    w811_epilogue_lm_or_qkv:
    BRA.U UP1, w811_epilogue_qkv_store                  // Route to QKV store (UP1 hoisted -> 0-cy stall!)
    UIADD3 UR55, UPT, UPT, UR61, UR49, URZ              // cur_t = sub + td.tile_idx
    ULEA UR55, UR55, UR59, 0x4                          // base_tok = side*vocab_half + cur_t*16 (uniform!)
    IADD3 R26, R22, UR55, RZ                            // tok = base_tok + out_row16 (on lane 0, out_row16 == q*4!)
    ISETP.LT.U32.AND P0, PT, R26, R19, PT               // Tie-break: tok < my_best_tok (lanes 4..31 unread!)
    FSETP.EQ.FTZ.AND P0, PT, R32.reuse, R18.reuse, P0   // && (logit == my_best_val) (populates R32.A & R18.B!)
    FSETP.GT.FTZ.OR  P0, PT, R32.reuse, R18.reuse, P0   // || (logit > my_best_val)  (2/2 reuse hits -> 0 conf!)
    FSEL R18, R32, R18, P0                              // Update my_best_val        (2/2 reuse hits -> 0 conf!)
    SEL R19, R26, R19, P0                               // Update my_best_tok
    BRA.U !UP2, w811_next_subtile                       // Skip global logits_out write on non-final step
    MOV R40, R32                                        // Final-step logit -> R40 for shared pack128
    SHF.L.U32 R64, R26, 0x2, RZ                         // (base_tok + q*4) * 4 B offset into UR38:39 = logits_out
    BRA.U w811_pack128_and_store_f32x4                  // Share 3x SHFL.DOWN + STG.E.128 with O/DOWN remote!

    w811_epilogue_qkv_store:
    UIADD3 UR55, UPT, UPT, UR49, UR61, URZ              // raw_t = td.tile_idx + sub (0..95 across Q/K/V)
    UIMAD UR40, UR48, 0xc00, UR54                       // act_set_off + l * 3072 B (1536 BF16 = 96 tiles * 32 B)
    ULEA UR40, UR55, UR40, 0x5                          // + raw_t * 32 B
    UIADD3 UR40, UPT, UPT, UR40, 0x56880, URZ           // + 0x1000 + offsetof(qkv_out)
    LEA R64, R22, UR40, 0x1                             // + q * 8 B on lane 0 (R22 == q*4 on lane 0!)
    BRA.U w811_pack64_and_store_bf16x4                  // Share BF16x2 pack, SWAR nz & STG.E.64!

    // ---- EPILOGUE: KIND_O & KIND_DOWN (Peer Partial Send OR Local Fuse + SumSq) ----
    w811_epilogue_o_down:
    BRA.U UP4, w811_epilogue_o_down_local               // Local half (UP4=is_loc) -> poll peer & fuse residual+norm
    FADD.FTZ.RM R40, R32, -0.0                          // Map +0.0f -> -0.0f directly into R40
    w811_pack128_and_store_f32x4:
    IADD3 R64, P0, PT, R64, UR38, RZ                    // 64b dst ptr lo (act_peer/logits_out; pre-SHFL -> 0 stall!)
    IADD3.X R65, PT, PT, RZ, UR39, RZ, P0, !PT          // 64b dst ptr hi
    SHFL.DOWN PT, R41, R40, 0x1, 0x1f                   // Gather row+1 F32 to lane 0 (shared by LM & O/DOWN!)
    SHFL.DOWN PT, R42, R40, 0x2, 0x1f                   // Gather row+2 F32 to lane 0
    SHFL.DOWN PT, R43, R40, 0x3, 0x1f                   // Gather row+3 F32 to lane 0
    @P4 STG.E.128.STRONG.GPU desc[UR42][R64.64], R40    // Store 4 F32s L2::evict_last (peer partials or final logits)
    BRA.U w811_next_subtile                             // Next sub-tile

    w811_epilogue_o_down_local:
    w811_poll_peer_partial_and_residual:
    ISETP.EQ.U32.AND P0, PT, R71, RZ, P5                  // Any lane 0..3 still saw +0.0 sentinel in part_own?
    ISETP.EQ.U32.AND P1, PT, R70, RZ, P5                  // Any lane 0..3 still saw +0.0 sentinel in h_buf?
    PLOP3.LUT P2, PT, P0, P1, PT, 0xfc, 0x0               // P2 = P0 | P1
    @P0 LDG.E.STRONG.GPU R71, [R64.U32+UR10]              // Retry peer partial iff P0 (0-cost no-op when ready!)
    @P1 LDG.E.U16.STRONG.GPU R70, [R66.U32+UR10+0x46080]  // Retry h_buf iff P1 (0-cost no-op when ready!)
    @P2 BRA.U.ANY w811_poll_peer_partial_and_residual     // Retry iff missed; ready falls straight through (-1 BRA!)
    @P5 FADD.FTZ R32, R32, R71                            // acc += peer partial (TP2 all-reduce sum)
    SHF.L.U32 R70, R70, 0x10, RZ                          // Unpack residual residual_f32 (BF16 -> F32)
    SHF.L.U32 R72, R72, 0x10, RZ                          // Unpack norm_w norm_w_f32 (BF16 -> F32)
    LEA R64, R60, UR54, 0x1                               // act_set_off + h_scaled byte offset (hoisted!)
    USHF.L.U32 UR40, UR4, 0x1, URZ                        // 2 * n_layers (hoisted -> 0 stall before ISETP!)
    FADD.FTZ R32, R32, R70                                // h_val = acc + residual_f32 (residual add)
    FMUL.FTZ R33, R32.reuse, R72                          // s_val = h_val * norm_w_f32 (R32.reuse -> FMUL R38 below!)
    // Fast 1/2-rate ALU F2FP.BF16.F32.PACK_AB interleaved with sumsq & 64b addr math (R64/R90 .reuse, 0 F2FP conf!)
    FMUL.FTZ R38, R32, R32                                   // h_val^2 (hits & clears R32.reuse before SHFL.DOWN!)
    SHFL.DOWN PT, R35, R32, 0x1, 0x1f                        // Gather h_val from lane+1 -> odd R35 (0 F2FP RF conf!)
    SHFL.DOWN PT, R34, R33, 0x1, 0x1f                        // Gather s_val from lane+1 -> even R34 (0 F2FP RF conf!)
    IADD3 R68, P0, PT, R64.reuse, UR8, RZ                    // 64b ptr lo = act_peer + h_scaled off (R64.reuse!)
    IADD3.X R69, PT, PT, RZ, UR9, RZ, P0, !PT                // 64b ptr hi (uses P0 before ISETP P0!)
    IMAD.WIDE.U32 R64, R64, 0x1, R90.reuse                   // 64b ptr = act_own + h_scaled (hits R64, sets R90.reuse!)
    IMAD.WIDE.U32 R66, R66, 0x1, R90                         // 64b ptr = act_own + h_buf[h_dst] (clears R90.reuse!)
    F2FP.BF16.F32.PACK_AB R40, R35, R32                      // h0 = bf16x2(hi=lane+1, lo=lane) (odd R35 + even R32!)
    F2FP.BF16.F32.PACK_AB R42, R34, R33                      // s0 = bf16x2(hi=lane+1, lo=lane) (even R34 + odd R33!)
    SHFL.BFLY PT, R39, R38, 0x2, 0x1f                        // Sum squares across lanes (0,2) and (1,3) (hides F2FP!)
    HSET2.BF16_V2.EQ.AND R23, R40, RZ.H0_H0, PT              // 0xFFFF in each +-0.0 BF16 lane of h0, else 0x0000
    HSET2.BF16_V2.EQ.AND R24, R42, RZ.H0_H0, PT              // 0xFFFF in each +-0.0 BF16 lane of s0, else 0x0000
    FADD.FTZ R38, R38, R39                                   // Partial 2-elem sumsq (hides HSET2!)
    SHFL.BFLY PT, R39, R38, 0x1, 0x1f                        // Sum squares across lanes (0,1)
    LOP3.LUT R40, R40, 0x80008000, R23, 0xf8, !PT            // Map exact +0.0 -> -0.0 in h0
    LOP3.LUT R42, R42, 0x80008000, R24, 0xf8, !PT            // Map exact +0.0 -> -0.0 in s0
    MOV R24, UR59                                            // Copy h_dst (after R24 consumed by LOP3!)
    SHFL.DOWN PT, R41, R40, 0x2, 0x1f                        // Gather out_h2.y (rows 2..3) from lane 2
    SHFL.DOWN PT, R43, R42, 0x2, 0x1f                        // Gather out_sc2.y (rows 2..3) from lane 2
    FADD.FTZ R38, R38, R39                                   // 4-elem warp partial sumsq in R38
    ISETP.LT.U32.AND P0, PT, R24, UR40, P4                   // P0 = (lane==0) && (h_dst < 2*n_layers)
    ULEA UR40, UR61, UR60, 0x4                               // UR60 + sub * 16 B (UR60 = UR16 + red_slot*32!)
    ULEA UR40, UR18, UR40, 0x2                               // + q * 4 B (hidden behind 3x STG.E.64 -> 0 stall!)
    @P4 STG.E.64.STRONG.GPU desc[UR42][R68.64+0x1580], R42   // Store 4 BF16 h_scaled -> peer die (L2::evict_last)
    @P4 STG.E.64.STRONG.GPU desc[UR42][R64.64+0x1580], R42   // Store 4 BF16 h_scaled -> own die (L2::evict_last)
    @P0 STG.E.64.STRONG.GPU desc[UR42][R66.64+0x46880], R40  // Store 4 BF16 h_buf[h_dst] (L2::evict_last)
    @P4 STS [UR40+0x550], R38                                // Stage warp's 4-elem sumsq in red_smem (+0x550)
    BRA.U w811_next_subtile                                  // Next O/DOWN sub-tile

    // ---- O/DOWN Post-Loop 4-Warp SumSq Reduction & Dual-Die Publish ----
    w811_reduce_o_down_sumsq_after_bar:
    UISETP.NE.U32.AND UP0, UPT, UR18, URZ, UPT          // q != 0? (hoisted -> hides UISETP->BRA!)
    ULEA UR40, UR59, UR54, 0x9                          // act_set_off + h_dst*512 B (hides UISETP->BRA!)
    ULEA UR55, UR49, UR40, 0x2                          // act_set_off + h_dst*512 + td.tile_idx*4 (hides BRA!)
    UISETP.LT.U32.AND UP1, UPT, UR62, 0x2, UPT          // n_sub < 2 (KIND_DOWN -> skip subtile_idx=1)?
    BRA.U UP0, w811_advance_sumsq_ring                  // Warps 9..11 skip to ++sumsq_slot_seq (0-cy stall!)
    LDS.128 R32, [UR60+0x550]                           // Load subtile_idx=0 4 warps' 4-elem sumsq (R32..R35)
    MOV R26, UR55                                       // 32b offset into act_peer/act_own for subtile_idx=0
    FADD2.FTZ R32, R32.F32x2.HI_LO, R34.F32x2.HI_LO     // {q0+q2, q1+q3} sumsq (subtile_idx=0)
    FADD.FTZ R32, R32, R33                              // 16-elem tile sumsq (subtile_idx=0)
    FADD.FTZ.RM R32, R32, -0.0                          // Map +0.0f -> -0.0f (subtile_idx=0)
    @P4 STG.E.STRONG.GPU [R26.U32+UR8+0x22580], R32     // Publish subtile_idx=0 sumsq to peer die (wakes peer W15)
    @P4 STG.E.STRONG.GPU [R26.U32+UR10+0x22580], R32    // Publish subtile_idx=0 sumsq to own die (wakes own W15)
    BRA.U UP1, w811_advance_sumsq_ring                  // KIND_DOWN (n_sub == 1) done!
    LDS.128 R32, [UR60+0x560]                           // Load subtile_idx=1 4 warps' 4-elem sumsq (KIND_O)
    FADD2.FTZ R32, R32.F32x2.HI_LO, R34.F32x2.HI_LO     // {q0+q2, q1+q3} sumsq (subtile_idx=1)
    FADD.FTZ R32, R32, R33                              // 16-elem tile sumsq (subtile_idx=1)
    FADD.FTZ.RM R32, R32, -0.0                          // Map +0.0f -> -0.0f (subtile_idx=1)
    @P4 STG.E.STRONG.GPU [R26.U32+UR8+0x22584], R32     // Publish subtile_idx=1 sumsq to peer die (+4 B)
    @P4 STG.E.STRONG.GPU [R26.U32+UR10+0x22584], R32    // Publish subtile_idx=1 sumsq to own die (+4 B)
    w811_advance_sumsq_ring:
    UIADD3 UR28, UPT, UPT, UR28, 0x1, URZ               // ++sumsq_slot_seq (advance 4-slot red_smem ring)
    BRA.U compute_task_dequeue_loop                     // Return to unified W0..11 loop header

    // =================================================================================================================
    // ENGINE 6E: [W8..11] KIND_STEP_END & KIND_DONE (Symmetric Zero-RTT Argmax)
    // =================================================================================================================
    // WHAT / WHY / HOW:
    //   Replaces a separate argmax kernel + cross-die barrier with a lock-free
    //   symmetric 64-bit `ATOMG.E.MAX`:
    //     1. Each warp encodes `(val_key, ~tok)` as a sortable unsigned 64-bit integer (flipping sign/magnitude bits of
    //        IEEE-754 F32 so unsigned MAX == float MAX, and `~tok` breaks ties toward smaller token ID!), reduces
    //        across its 4 lanes, and atomically MAXes into `act_own`!
    //     2. The last CTA on each die (`atomicAdd(lm_done_cnt, 1) == die_sms`) reads its die winner, atomically MAXes
    //        into BOTH dies' `global_best`, and increments BOTH dies' `argmax_done` counter (ZERO `MEMBAR`!).
    //     3. Both last CTAs wait for `argmax_done == 2`, write `out_tokens[step]`, and the die
    //        owning the winning token (`tok >= vocab_half`) arms `UR58 = 4|split_base` so its W8..11
    //        immediately runs `w811_embed_token_lookup` for `step+1`!
    // =================================================================================================================
    w811_argmax_step_end_or_done:
    UISETP.EQ.U32.AND UP5, UPT, UR47, 0x7, UPT          // UP5 = is_final (survives w811_barrier_trampoline UP1..4!)
    // Pre-encode sortable 64b (R43 = val_key, R42 = ~tok) directly from R18/R19 -> 4-lane bfly -> direct 4w ATOMG!
    FADD.FTZ R43, R18, RZ                                     // Canonicalize -0.0f -> +0.0f and flush denorms
    SHF.R.S32.HI R40, RZ, 0x1f, R43                           // sign_mask: 0xffffffff if neg, 0 if non-neg
    LOP3.LUT R43, R43, 0x80000000, R40, 0x1e, !PT             // val_key = val ^ (0x80000000 | sign_mask)
    LOP3.LUT R42, R19, RZ, RZ, 0x0f, !PT                      // Low 32b = ~tok (unsigned max prefers smaller tok)
    SHFL.BFLY PT, R46, R42, 0x2, 0x1f                         // Unrolled 4-lane argmax butterfly: xor 2 (~tok)
    SHFL.BFLY PT, R47, R43, 0x2, 0x1f                         // xor 2 (val_key)
    ISETP.GT.U32.AND P0, PT, R46.reuse, R42.reuse, PT         // peer_~tok > cur_~tok? (bank-0 .reuse!)
    ISETP.GT.U32.AND.EX P0, PT, R47.reuse, R43.reuse, PT, P0  // 64b unsigned compare (bank-1 .reuse!)
    SEL R42, R46, R42, P0                                     // Select winning ~tok (2/2 bank-0 reuse hits -> 0 conf!)
    SEL R43, R47, R43, P0                                     // Select winning val_key (2/2 bank-1 reuse hits!)
    SHFL.BFLY PT, R46, R42, 0x1, 0x1f                         // Unrolled 4-lane argmax butterfly: xor 1 (~tok)
    SHFL.BFLY PT, R47, R43, 0x1, 0x1f                         // xor 1 (val_key)
    ISETP.GT.U32.AND P0, PT, R46.reuse, R42.reuse, PT         // peer_~tok > cur_~tok? (bank-0 .reuse!)
    ISETP.GT.U32.AND.EX P0, PT, R47.reuse, R43.reuse, PT, P0  // 64b unsigned compare (bank-1 .reuse!)
    SEL R42, R46, R42, P0                                     // Final warp winning ~tok (2/2 reuse hits -> 0 conf!)
    SEL R43, R47, R43, P0                                     // Final warp winning val_key (2/2 reuse hits!)
    // 124M-J: stage 4 warps in red_smem[q] (+0x550) -> 1x ATOMG.E.MAX.64/CTA (4x less contention!)
    ULEA UR40, UR24, UR54, 0x3                          // act_set_off + side * 8
    MOV R64, UR40                                       // R64 = act_set_off + side*8
    MOV R65, UR54                                       // R65 = act_set_off
    ULEA UR40, UR18, UR16, 0x3                          // UR16 + q * 8
    @P4 STS.64 [UR40+0x550], R42                        // Stage warp's {~tok, val_key} in red_smem
    @P4 STS [UR16+0x584], RZ                            // Clear i_won_own flag (+0x584)
    UMOV UR13, 0x8                                      // Return slot 3 -> w811_argmax_elect_die_winner
    BRA.U w811_barrier_trampoline                       // Sync W8..11
    w811_argmax_elect_die_winner:
    UISETP.NE.U32.AND UP0, UPT, UR18, URZ, UPT          // q != 0?
    BRA.U UP0, w811_argmax_after_die_exchange           // Warps 9..11 wait at post-argmax barrier
    @P5 SHF.L.U32 R26, R17, 0x3, RZ                     // q * 8 byte offset on lanes 0..3
    @P5 LDS.64 R42, [R26+UR16+0x550]                    // Load all 4 warps' {~tok, val_key}
    SHFL.BFLY PT, R46, R42, 0x2, 0x1f                   // 4-warp argmax bfly xor 2 (~tok)
    SHFL.BFLY PT, R47, R43, 0x2, 0x1f                   // xor 2 (val_key)
    ISETP.GT.U32.AND P0, PT, R46.reuse, R42.reuse, PT   // 64b unsigned compare lo (~tok)
    ISETP.GT.U32.AND.EX P0, PT, R47.reuse, R43.reuse, PT, P0 // hi (val_key) w/ carry
    SEL R42, R46, R42, P0                               // Keep winning ~tok
    SEL R43, R47, R43, P0                               // Keep winning val_key
    SHFL.BFLY PT, R46, R42, 0x1, 0x1f                   // xor 1 (~tok)
    SHFL.BFLY PT, R47, R43, 0x1, 0x1f                   // xor 1 (val_key)
    ISETP.GT.U32.AND P0, PT, R46.reuse, R42.reuse, PT   // 64b unsigned compare lo (~tok)
    ISETP.GT.U32.AND.EX P0, PT, R47.reuse, R43.reuse, PT, P0 // hi (val_key) w/ carry
    SEL R42, R46, R42, P0                               // Keep winning ~tok
    SEL R43, R47, R43, P0                               // Keep winning val_key
    @P4 ATOMG.E.MAX.64.STRONG.GPU PT, R26, [R64.U32+UR10+0x1180], R42  // 1x ATOMG.MAX.64/CTA
    LOP3.LUT R25, R26, 0x1, R26, 0xde, !PT              // R25 == 1 (orders ATOMG.MAX before ADD!)
    @P4 ATOMG.E.ADD.STRONG.GPU PT, R26, [R65.U32+UR10+0x1190], R25  // Increment argmax_arr
    IADD3 R26, R26, 0x1, RZ                             // new_arr = old_arr + 1
    ISETP.EQ.U32.AND P0, PT, R26, UR6, P4               // P0 = lane 0 && last CTA on own die (new_arr == die_sms)
    VOTEU.ANY UP0, P0                                   // Hoisted winner check -> hides VOTEU->BRA behind LDG+ATOMG!
    @P0 LDG.E.64.STRONG.GPU R62, [R64.U32+UR10+0x1180]  // Last CTA loads final own_act_set->die_best[side]
    @P0 ATOMG.E.EXCH.64.STRONG.GPU PT, RZ, [R64.U32+UR8+0x1180], R62  // Publish own die_best cross-die to peer ActSet
    BRA.U !UP0, w811_argmax_after_die_exchange          // Non-winning CTAs exit q0 block (0-cy VOTEU stall!)
    LOP3.LUT R66, R64, 0x8, RZ, 0x3c, !PT               // R66 = act_set_off + (side^1)*8 == R64^8 (bit3 == 0)
    w811_argmax_wait_peer_die_best:
    LDG.E.64.STRONG.GPU R46, [R66.U32+UR10+0x1180]      // Poll peer die's published 64b die_best
    LOP3.LUT P0, RZ, R46, R47, RZ, 0xfc, !PT            // P0 = ((R46 | R47) != 0) (peer published)
    @!P0 BRA.U.ANY w811_argmax_wait_peer_die_best       // Spin until peer die publishes its best
    ISETP.GE.U32.AND P0, PT, R62.reuse, R46.reuse, PT   // own_~tok >= peer_~tok? (bank-0 .reuse!)
    ISETP.GE.U32.AND.EX P0, PT, R63, R47, PT, P0        // 64b unsigned: own >= peer (breaks ties to lower tok!)
    SEL R42, R62, R46, P0                               // Global winner ~tok in R42 (2/2 reuse hits -> 0 conf!)
    LOP3.LUT R24, R42, RZ, RZ, 0x0f, !PT                // Decode winning token id = ~R42 -> R24 (R25 == 1!)
    @P4 STS.64 [UR16+0x580], R24                        // Publish {R24=next_tok, R25=1=i_won_own} to SMEM
    @P4 ATOMG.E.EXCH.STRONG.GPU PT, RZ, [R65.U32+UR10+0x1000], R25  // Set own_act_set->argmax_done = 1 (unblock peers)
    USEL UR40, URZ, 0x1, !UP5                           // Branchless all_done predicate (-1 BRA!)
    ISETP.NE.U32.AND P0, PT, RZ, UR40, P4               // P0 = (lane == 0 && KIND_DONE)
    @P0 ATOMG.E.EXCH.STRONG.GPU PT, RZ, [RZ.U32+UR10+0xf00], R25  // Predicated all_done = 1 on KIND_DONE
    LDCU.64 UR56, c[0x0][0x5c0]                         // Load out_tokens ptr (hoisted -> covers UIMAD.WIDE->STG!)
    UIMAD.WIDE.U32 UR56, UR52, 0x4, UR56                // &out_tokens[td.step] (64b uniform ptr)
    MOV R26, UR52                                       // Copy td.step for branchless out_tokens predicate (-1 BRA!)
    ISETP.EQ.U32.AND P0, PT, RZ, UR24, P4               // P0 = (lane == 0 && side == 0)
    ISETP.LT.U32.AND P0, PT, R26, 0x100, P0             // && td.step < 256
    @P0 STG.E.STRONG.GPU [RZ.U32+UR56], R24             // Predicated host out_tokens[step] write (0 BRA!)
    w811_argmax_after_die_exchange:
    BRA.U UP5, teardown_entry                           // Exit W8..11 on KIND_DONE -> teardown (UP5 survived!)
    UMOV UR13, 0x10                                     // Return slot 4 (UP4) -> w811_argmax_dispatch_next_embed
    BRA.U w811_barrier_trampoline                       // Sync W8..11 so all warps read i_won_own & next_tok
    w811_argmax_dispatch_next_embed:
    LDS.64 R24, [UR16+0x580]                            // Load {next_tok, i_won_own} from SMEM (+0x580)
    R2UR UR55, R25                                      // UR55 = i_won_own
    R2UR UR59, R24                                      // UR59 = emb_tok = next_tok (parallel R2UR -> hides BRA!)
    UISETP.NE.U32.AND UP0, UPT, UR55, URZ, UPT          // Did this CTA win own-die argmax?
    UISETP.EQ.U32.AND UP1, UPT, UR24, URZ, UPT          // side == 0 (hoisted -> hides UISETP->BRA!)
    UISETP.GE.U32.XOR UP1, UPT, UR59, UR35, UP1         // (next_tok >= vocab_half) ^ (side == 0) == (tok_owner == side)
    BRA.U !UP0, w811_argmax_nonwinner_wait_token        // Non-winning CTAs poll own_act_set->argmax_done (0-cy!)
    BRA.U !UP1, w811_signal_w14_next_step               // Peer die embeds next_tok -> signal W14 now (0-cy!)
    ULOP3.LUT UR58, UR53, 0x5, URZ, 0x3c, !UPT          // Arm unified embed lookup (emb_flag = 4 | (step_parity ^ 1))
    BRA.U compute_task_dequeue_loop                     // Re-enter reducible header -> runs w811_embed_token_lookup!
    w811_argmax_nonwinner_wait_token:
    UISETP.NE.U32.AND UP0, UPT, UR18, URZ, UPT          // q != 0? (only warp 8 polls argmax_done)
    BRA.U UP0, w811_reset_running_argmax                // Warps 9..11 skip poll & reset my_best
    w811_argmax_poll_done_loop:
    @P4 LDG.E.STRONG.GPU R26, [R65.U32+UR10+0x1000]     // Poll own_act_set->argmax_done (+0x1000)
    ISETP.EQ.U32.AND P0, PT, R26, RZ, P4                // Lane 0 still saw 0?
    @P0 BRA.U.ANY w811_argmax_poll_done_loop            // Spin until winning CTA publishes argmax_done
    w811_signal_w14_next_step:
    ULOP3.LUT UR40, UR52, 0xff, URZ, 0xc0, !UPT          // td.step & 255 (UR52 preserved across argmax & embed!)
    USHF.L.U32 UR40, UR40, 0x2, URZ                      // (td.step & 255) * 4 B
    IMAD.MOV.U32 R25, RZ, RZ, 0x1                        // Atomic increment value = 1
    MOV R24, UR40                                        // 32b byte offset into step_zero_arr (+0x900)
    ISETP.EQ.U32.AND P0, PT, RZ, UR18, P4                // P0 = (q == 0) && (lane == 0)
    @P0 REDG.E.ADD.STRONG.GPU [R24.U32+UR10+0x900], R25  // Record W8 done reading sets[step&1].argmax_done!
    @P0 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x3f8], RZ   // Signal W14 via tq_take to advance step
    w811_reset_running_argmax:
    LDC.64 R18, c[0x3][0xcb0]                           // Reset {my_best_val=-1e30f, my_best_tok=0} for next step
    BRA.U compute_task_dequeue_loop                     // Return to unified W0..11 loop header


    // =================================================================================================================
    // ENGINE 6G: [W8..11 + W0..7] KIND_ATTN (12-Warp 6-Slot HMMA Attention)
    // =================================================================================================================
    // WHAT / WHY / HOW (UNIFIED ACROSS ctx = 1 .. 131,072!):
    //   Llama-3.2-1B has 8 KV heads (4 per die, GQA group size = 4 Q heads per KV head, head_dim =
    //   64). One unified runtime path handles EVERY context length from ctx=1 to ctx=131,072 with
    //   zero `pos==0` special-casing:
    //     - Short/mid ctx (`n_chunks < 4`, <= 192 tokens/split): W0..7 skip attention (staying on GEMV!) while W8..11
    //       run solo in 4 warps.
    //     - Long ctx (`n_chunks >= 4`, 1K..128K): W0..7 team up with W8..11 to form THREE 4-warp teams (12 warps
    //       total!) sharing a 6-slot 128B-swizzled KV TMA ring (2 double-buffered slots/team), delivering 7.45 TB/s
    //       incremental KV HBM BW at 64K->128K!
    //     - Split-K (`cur_n_splits` = 1, 4, 8, or 16 from `c[0x3] attn_splits_by_pos_div32`): `split_id=0` owns the
    //       tail (including `cur_pos`), appends cur K/V to HBM with `FENCE.VIEW.ASYNC.G` so Stage-1 TMA reads `cur_pos`
    //       uniformly, and merges partial `(O, m, l)` from `split_id=1..cur_n_splits-1` via lock-free non-zero
    //       sentinels in `attn_part[epoch_parity]`.
    //     - Zero-Conflict HMMA & F32x2 Softmax: `Q*K^T` and `P*V` place their B-operands in Bank-2 registers (`R70:71`,
    //       `R74:75`) for zero 3-way RF bank conflicts, while online softmax & merges vectorize FP32 ops using
    //       `FADD2`/`FMUL2`/`FFMA2` (`F32x2.HI_LO`).
    // =================================================================================================================

    // -----------------------------------------------------------------------------------------------------------------
    // PHASE 1: Unified W0..11 Split-K Geometry & W8..11 RoPE Cos/Sin Load
    // -----------------------------------------------------------------------------------------------------------------
    // ---- Cold Rare Non-GEMV Dispatch (W0..7 DONE/STEP_END jump out; KIND_ATTN falls straight through!) ----
    compute_dispatch_attn_or_w07_ctrl:
    UISETP.EQ.U32.AND UP4, UPT, UR47, 0x7, UPT          // W0..7: KIND_DONE? (hoisted -> hides UISETP->BRA!)
    UISETP.EQ.U32.AND UP5, UPT, UR47, 0x6, UPT          // W0..7: KIND_STEP_END? (hoisted -> hides UISETP->BRA!)
    UIADD3 UR55, UPT, UPT, UR2, UR52, URZ               // UR55 = cur_pos = pos + td.step (harmless if ctrl!)
    UIADD3 UR40, UPT, UPT, UR55, 0x1, URZ               // UR40 = total_tokens = cur_pos + 1 (hides BRA!)
    UFLO.U32 UR57, UR51                                 // lg_sp = log2(cur_n_splits) (hides UISETP->BRA!)
    BRA.U UP4, teardown_entry                           // W0..7: KIND_DONE -> exit to teardown (0-cy stall!)
    BRA.U UP5, compute_task_dequeue_loop                // W0..7: KIND_STEP_END -> skip non-GEMV task (0-cy!)

    attention_setup_split_geometry:
    UIADD3 UR56, UPT, UPT, UR55, UR51, URZ              // cur_pos + cur_n_splits == total_tokens + cur_n_splits - 1
    USHF.R.U32.HI UR56, URZ, UR57, UR56                 // per_sp = ceil(total_tokens / cur_n_splits)
    USHF.R.U32.HI UR20, URZ, 0x2, UR49                  // UR20 = split_id = td.tile_idx >> 2 (free UR across W0..11!)
    UIADD3 UR57, UPT, UPT, UR51, -0x1, -UR20            // rev_split_id = cur_n_splits - 1 - split_id (0=tail)
    UIMAD UR57, UR57, UR56, URZ                         // UR57 = t_start = rev_split_id * per_sp
    UIADD3 UR40, UPT, UPT, UR40, -UR57, URZ             // signed rem = total_tokens - t_start (<= 131K << 2^31)
    MOV R86, UR40                                       // Copy rem for VIMNMX.RELU clamp
    VIMNMX.RELU R86, PT, PT, R86, UR56, PT              // R86 = n_tok = max(0, min_s32(rem, per_sp))
    R2UR UR15, R86                                      // UR15 = n_tok (free UR for n_chunks & cur-KV cache append)
    UIADD3 UR46, UPT, UPT, UR15, 0x3f, URZ              // n_tok + 63
    USHF.R.U32.HI UR46, URZ, 0x6, UR46                  // UR46 = n_chunks = ceil(n_tok / 64)
    UISETP.LT.U32.AND UP0, UPT, UR17, 0x8, UPT          // UP0 = W0..7? (kept live across PHASE 2 -> -1 UISETP!)
    UISETP.LT.U32.AND UP1, UPT, UR46, 0x4, UP0          // W0..7 && n_chunks<4? (4w stride-1)
    ULOP3.LUT UR21, UR49, 0x3, URZ, 0xc0, !UPT          // UR21 = kv_head = td.tile_idx & 3 (harmless if exiting!)
    ULEA UR12, UR48, UR21, 0x3                          // l * 8 + kv_head (hides UISETP->BRA!)
    UIMAD UR12, UR12, UR1, UR57                         // UR12 = y_k_base (hides UISETP->BRA!)
    ULEA UR14, UR1, UR12, 0x2                           // UR14 = y_v_base = y_k_base + 4*max_ctx (hides BRA!)
    SHF.R.U32.HI R87, RZ, 0x2, R17                      // R87 = g = lane >> 2 (preserves W0..7 R20:21!)
    BRA.U UP1, compute_task_dequeue_loop                // Small ctx: W0..7 skips attention (0-cy stall!)
    BRA.U !UP0, attention_w811_load_rope_tables         // W8..11 continues to act_set_off + RoPE load (0-cy stall!)
    MOV R94, UR28                                       // W0..7: restore team_phase from UR28 (0 SMEM!)
    MOV R95, UR29                                       // W0..7: restore w011_phase from UR29 (0 SMEM!)
    BRA.U attention_setup_12warp_teams                  // W0..7 enters shared 12-warp attention!

    attention_w811_load_rope_tables:
    ULOP3.LUT UR53, UR52, 0x1, URZ, 0xc0, !UPT                // step_parity = td.step & 1
    UIMAD UR33, UR53, 0x89900, URZ                            // UR33 = act_set_off = step_parity*ActSet (+0x1000)
    UMOV UR32, UR51                                           // UR32 = cur_n_splits (survives tmap_kv UR50:51!)
    UIMAD UR34, UR52, UR4, UR48                               // epoch = td.step * n_layers + td.layer (UR4 hoisted!)
    ULOP3.LUT UR34, UR34, 0x1, URZ, 0xc0, !UPT                // UR34 = epoch_parity = epoch & 1
    LDCU.64 UR38, c[0x0][0x598]                               // global rope table base (UR38:39, 64b)
    UIMAD.WIDE.U32 UR38, UR55, 0x80, UR38                     // rope + cur_pos * 128 B (128B aligned -> zero carry!)
    ISETP.LT.U32.AND P6, PT, R17.reuse, 0x8, PT               // P6 = (lane < 8): 8 lanes cover 64 BF16 (R17.reuse!)
    LOP3.LUT R24, R17, 0x3, RZ, 0xc0, !PT                     // half_lane = lane & 3 (hits & clears R17.reuse!)
    LEA R24, R24, UR38, 0x4                                   // rope 64b ptr lo = rope + cur_pos*128 + half_lane*16
    MOV R25, UR39                                             // rope 64b ptr hi
    @P6 LDG.E.128 R32, desc[UR42][R24.64] {S4 W1 R- B0,1,2,3,4,5}  // Load 8 BF16 RoPE cos -> R32..R35
    @P6 LDG.E.128 R36, desc[UR42][R24.64+0x40] {S1 W1 R- B-}  // Load 8 BF16 RoPE sin -> R36..R39 (+64B, parallel W1)

    // -----------------------------------------------------------------------------------------------------------------
    // PHASE 2: Shared 12-Warp (W0..11) Team Setup & Hoisted tmap_kv Load
    //   Team 2 (W8..11): kv_chunk 0,3,6.. slots 0<->3 | Team 0 (W0..3): kv_chunk 1,4.. 1<->4 Team 1 (W4..7) :
    //   kv_chunk 2,5,8.. slots 2<->5 | KV pre-fill unified in Phase 4!
    // -----------------------------------------------------------------------------------------------------------------
    attention_setup_12warp_teams:
    USHF.R.U32.HI UR40, URZ, 0x2, UR17                  // team = warp >> 2 (0:W0..3, 1:W4..7, 2:W8..11)
    USHF.L.U32 UR40, UR40, 0x3, URZ                     // team * 8 B (c[0x3] attn_team_cfg index)
    UISETP.GE.U32.AND UP1, UPT, UR46, 0x4, UPT          // 12w mode iff n_chunks>=4 (hides LDCU)
    UIADD3 UR60, UPT, UPT, UR16, 0x3d8, URZ             // Hoist rope/merge bar: 4w w811_bar
    @UP1 UIADD3 UR60, UPT, UPT, UR16, 0x3f0, URZ        // Hoist rope/merge bar: 12w w011_bar
    LDCU.64 UR56, c[0x3][UR40+0xc00]                    // {UR56=slot_flip_sum (kept live!), UR57=bar_off}
    UIADD3 UR47, UPT, UPT, UR16, UR57, URZ              // UR47 = my_team_bar (&w03/w47/w811_bar)
    LDCU.64 UR50, c[0x0][0x348]                         // tmap_base (&mw0) directly from ABI slot
    UIMAD.WIDE.U32 UR50, UR24, 0x80, UR50               // tmap_w = tmap_base + side * 128 B
    // Select single KV TMA cache policy pair UR62:63 (interleaved -> covers UIMAD.WIDE->UIADD3.64 21-cy!)
    UISETP.GE.U32.AND UP1, UPT, UR55, 0x400, UPT        // Long-ctx evict_first pos>=1024 (<=16 MiB L2)
    UMOV UR62, URZ                                      // KV TMA policy desc lo = 0
    USEL UR63, UR45, UR43, UP1                          // KV TMA policy hi = evict_first if cur_pos>=256 else keep_pol!
    UIADD3.64 UR50, UPT, UPT, UR50, 0x100, URZ          // UR50:51 = tmap_kv (&mkv0 or &mkv1)

    // -----------------------------------------------------------------------------------------------------------------
    // PHASE 3: 3-Pass 32-Lane Q/K/V Sentinel Poll, FP32x2 RoPE & Cur-KV Append
    //   UP0 = (W0..7) is STILL live from Phase 1 -> 0-cy stall, -1 UISETP!
    // -----------------------------------------------------------------------------------------------------------------
    BRA.U UP0, attention_w07_preissue_past_kv           // W0..7 pre-issues safe past-KV TMAs during RoPE!
    // ---- 4-Warp (n_chunks < 4) Parallel W8/W9 Pre-Issue Past-KV TMAs BEFORE QKV Poll & RoPE! ----
    UISETP.GE.U32.AND UP1, UPT, UR46, 0x4, UPT          // 12-warp mode (W0/W1/W2 already pre-issued)?
    UISETP.GE.U32.OR  UP1, UPT, UR18, 0x2, UP1          // || q >= 2 (only W8=q0, W9=q1 pre-issue in 4w mode!)
    UISETP.EQ.U32.AND UP2, UPT, UR20, URZ, UPT          // split_id == 0?
    UIADD3 UR41, UPT, UPT, UR46, -0x1, URZ              // n_chunks - 1
    USEL UR41, UR41, UR46, UP2                          // safe_chunks = (sp==0)?n_chunks-1:n_ch
    UISETP.GE.U32.OR  UP1, UPT, UR18, UR41, UP1         // || q >= safe_chunks -> skip!
    BRA.U UP1, attention_w811_after_4w_preissue         // W8->ch0(s0), W9->ch1(s3) before RoPE!
    IMAD.MOV.U32 R30, RZ, RZ, 0x4000                    // expect_tx = 16384 B (8K K + 8K V)
    UMOV UR54, URZ                                      // TMA coord0 = 0
    ULEA UR52, UR18, UR18, 0x1                          // slot = q * 3 (0 for W8, 3 for W9!)
    ULEA UR53, UR52, UR16, 0x3                          // smem + slot * 8 B
    UIADD3 UR53, UPT, UPT, UR53, 0x3a8, URZ             // &attn_kv[slot] (+0x3a8 or +0x3c0) in UR53
    ULEA UR52, UR52, UR16, 0xe                          // smem + slot * 16384 B
    UIADD3 UR52, UPT, UPT, UR52, 0x17400, URZ           // k_s = &attn_smem[slot][0]
    ULEA UR55, UR18, UR12, 0x6                          // y_k = y_k_base + q * 64
    ULEA UR41, UR18, UR14, 0x6                          // y_v = y_v_base + q * 64
    @P4 SYNCS.ARRIVE.TRANS64 RZ, [UR53], R30            // Arm attn_kv[slot] expect_tx(16 KiB)
    UTMALDG.2D [UR52], [UR50], desc[UR62]               // Pre-issue K[q] -> slot(q*3) pre-RoPE
    UIADD3 UR52, UPT, UPT, UR52, 0x2000, URZ            // v_s = k_s + 8 KiB
    UMOV UR55, UR41                                     // y_v
    UTMALDG.2D [UR52], [UR50], desc[UR62]               // Pre-issue V[q] -> slot(q*3) pre-RoPE
    attention_w811_after_4w_preissue:
    ULEA UR54, UR18, UR16, 0x7                          // UR54 = UR16 + q * 128 B (hoisted -> hides ULEA->STS!)
    UIMAD UR36, UR48, 0xc00, UR33                       // UR36 = qkv_layer_base = act_set_off + l*3072 B
    ULEA UR40, UR21, UR18, 0x2                          // q_head = kv_head * 4 + q (this warp's Q head)
    ULEA UR40, UR40, UR36, 0x7                          // act_set_off + l*3072 + q_head*128 B
    LOP3.LUT R24, R17.reuse, 0xf, RZ, 0xc0, !PT         // lane & 15 (R17.reuse 3-insn chain!)
    LEA R66, R17.reuse, UR40, 0x2                       // Q 32b offset = + lane * 4 B (hits R17.reuse!)
    ISETP.LT.U32.AND P1, PT, R17, 0x10, PT              // P1 = (lane < 16): first half d < 32 (clears R17.reuse!)
    // Distribute cos/sin to all 32 lanes via warp-local SMEM (+0x17000..+0x171ff; UR54 reused for q_smem!)
    @P5 STS.128 [R17.X16+UR54+0x17000], R32             // Lanes 0..3 write 64B cos (RURI .X16!)
    @P5 STS.128 [R17.X16+UR54+0x17040], R36             // Lanes 0..3 write 64B sin
    UMOV UR55, URZ                                      // pass = 0 (Q; hoisted -> hides UMOV->LDG!)
    LDS R32, [R24.X4+UR54+0x17000]                      // All 32 lanes load 1x BF16x2 cos
    LDS R36, [R24.X4+UR54+0x17040]                      // All 32 lanes load 1x BF16x2 sin
    @P1 LOP3.LUT R36, R36, 0x80008000, RZ, 0x3c, !PT    // Negate BF16x2 sin for d < 32 (1 insn!)
    LOP3.LUT R33, R32.reuse, 0xffff0000, RZ, 0xc0, !PT  // Unpack cos[1] -> F32 once before 3-pass poll loop
    SHF.L.U32 R32, R32, 0x10, RZ                        // Unpack cos[0] -> F32 (R32:33 = F32x2 cos)
    LOP3.LUT R37, R36.reuse, 0xffff0000, RZ, 0xc0, !PT  // Unpack +/-sin[1] -> F32 once before 3-pass poll loop
    SHF.L.U32 R36, R36, 0x10, RZ                        // Unpack +/-sin[0] -> F32 (R36:37 = F32x2 +/-sin)

    // ---- Unified 3-pass poll loop: pass 0 = Q (FP32 RoPE), pass 1 = cur K (FP32 RoPE), pass 2 = cur V ----
    attention_poll_qkv_entry:
    attention_poll_qkv_sentinel_loop:
    LDG.E.STRONG.GPU R44, [R66.U32+UR10+0x56880]        // Poll 2 BF16/lane (32 lanes x 4B = 128B coalesced!)
    VIMNMX.U16x2 R23, PT, PT, R44, 0x10001, PT          // Clamp both u16 halves to {0,1} (==0x10001 iff != +0.0)
    ISETP.NE.U32.AND P0, PT, R23, 0x10001, PT           // Any BF16 lane is still +0.0 sentinel?
    @P0 BRA.U.ANY attention_poll_qkv_sentinel_loop      // Re-poll until all 64 BF16 are published
    UISETP.EQ.U32.AND UP0, UPT, UR55, 0x2, UPT          // pass == 2 (cur V -> skip RoPE, R44 ready!)
    BRA.U UP0, attention_append_cur_kv_to_cache         // Branch directly to unified cur K/V store
    UISETP.EQ.U32.AND UP0, UPT, UR55, URZ, UPT          // UP0 = (pass == 0: Q) (kept live across FP32 RoPE!)
    UISETP.EQ.U32.AND UP1, UPT, UR20, URZ, UPT          // split_id == 0? (hoisted -> hides UISETP->BRA below!)
    UISETP.LT.U32.AND UP1, UPT, UR18, 0x2, UP1          // && q < 2? (W8 does K, W9 does V; 0-cy stall below!)
    SHFL.BFLY PT, R48, R44, 0x10, 0x1f                  // Partner xp from lane ^ 16 (d <-> d^32)
    LOP3.LUT R45, R44.reuse, 0xffff0000, RZ, 0xc0, !PT  // Unpack x[1] -> F32 (hidden inside SHFL.BFLY shadow!)
    SHF.L.U32 R44, R44, 0x10, RZ                        // Unpack x[0] -> F32
    FMUL2.FTZ R44, R44.F32x2.HI_LO, R32.F32x2.HI_LO     // x * cos in full FP32 (no intermediate BF16 round!)
    LOP3.LUT R49, R48.reuse, 0xffff0000, RZ, 0xc0, !PT  // Unpack partner xp[1] -> F32
    SHF.L.U32 R48, R48, 0x10, RZ                        // Unpack partner xp[0] -> F32
    FFMA2.FTZ R44, R48.F32x2.HI_LO, R36.F32x2.HI_LO, R44.F32x2.HI_LO  // rot = xp*(+/-sin) + x*cos in FP32
    F2FP.BF16.F32.PACK_AB R44, R45, R44                 // Single final BF16x2 round -> matches FP32 RoPE!
    BRA.U !UP0, attention_append_cur_kv_to_cache        // pass == 1 -> unified cur K/V store
    STS [R17.X4+UR54+0x550], R44                        // Store rotated Q to q_smem (+0x550, 0 bank conflicts!)
    BRA.U !UP1, attention_sync_post_rope_barrier        // split_id > 0 or W10..11 proceed straight to RoPE bar (0-cy!)
    UIADD3 UR55, UPT, UPT, UR18, 0x1, URZ               // pass = q + 1 (1 = cur K, 2 = cur V)
    ULEA UR40, UR18, UR36, 0x9                          // qkv_layer_base + q * 512 B (K:+0, V:+0x200)
    ULEA UR40, UR21, UR40, 0x7                          // + kv_head * 128 B
    UIADD3 UR40, UPT, UPT, UR40, 0x800, URZ             // + 0x800 (K: +0x800, V: +0xa00)
    LEA R66, R17, UR40, 0x2                             // K or V 32b offset + lane * 4 B
    BRA.U attention_poll_qkv_entry                      // Re-enter reducible poll loop!
    attention_append_cur_kv_to_cache:
    USHF.L.U32 UR40, UR24, 0x3, URZ                     // side * 8 B (hoisted before UR54 -> hides LDCU & 0 NOPs!)
    UISETP.EQ.U32.AND UP0, UPT, UR18, URZ, UPT          // q == 0 (cur K -> UR12) vs q == 1 (cur V -> UR14)
    LDCU.64 UR40, c[0x0][UR40+0x5a0]                    // rw[side] (KV cache base 64b; hoisted before UR54!)
    USEL UR54, UR12, UR14, UP0                          // y_kv_base = (l*8 + kv_head + (is_v?4:0))*max_ctx + t_start
    UIADD3 UR54, UPT, UPT, UR54, -0x1, UR15             // row_idx = y_kv_base + n_tok - 1 (hides LDCU->UIMAD!)
    UIMAD.WIDE.U32 UR40, UR54, 0x80, UR40               // rw[side] + row_idx * 128 B (128B aligned -> 0 carry!)
    LEA R68, R17, UR40, 0x2                             // cur K/V 64b ptr lo (+ lane * 4 B < 128)
    IADD3 R69, RZ, UR41, RZ                             // cur K/V 64b ptr hi (ALU IADD3 avoids MOV->STG NOP pad!)
    STG.E.STRONG.GPU desc[UR42][R68.64], R44            // Append cur K/V (32 lanes x 4B = 128B, L2::evict_last!)
    FENCE.VIEW.ASYNC.G                                  // Make cur K/V visible to Stage-1 async TMA proxy!
    BRA.U attention_sync_post_rope_barrier              // W8..9 cur-KV append skips W0..7 pre-issue block!

    // ---- Unified Post-RoPE Barrier via Shared attention_barrier_trampoline (UR60 = w811_bar or w011_bar) ---- ----
    // 3-SMSP Parallel W0/W1/W2 Pre-Issue Past-KV TMAs (ch 0..2 < safe_chunks, hidden in W8..11 RoPE!) ----
    attention_w07_preissue_past_kv:
    UISETP.GE.U32.AND UP1, UPT, UR17, 0x3, UPT          // warp>=3? (W0/1/2 on SMSP0..2 pre-issue)
    UISETP.EQ.U32.AND UP2, UPT, UR20, URZ, UPT          // split_id == 0 (tail split contains cur_pos!)
    UIADD3 UR41, UPT, UPT, UR46, -0x1, URZ              // n_chunks - 1
    USEL UR41, UR41, UR46, UP2                          // safe_chunks = (sp==0)?n_chunks-1:n_ch
    UISETP.GE.U32.OR  UP1, UPT, UR17, UR41, UP1         // warp >= 3 || ch >= safe_chunks -> skip pre-issue!
    BRA.U UP1, attention_sync_post_rope_barrier         // W0->ch0, W1->ch1, W2->ch2 in parallel!
    IMAD.MOV.U32 R30, RZ, RZ, 0x4000                    // expect_tx = 16384 B (8K K + 8K V)
    UMOV UR54, URZ                                      // TMA coord0 = 0
    ULEA UR52, UR17, UR16, 0xe                          // smem + ch * 16384 B (ch == UR17 in {0,1,2}!)
    UIADD3 UR52, UPT, UPT, UR52, 0x17400, URZ           // k_s = &attn_smem[ch][0]
    ULEA UR53, UR17, UR16, 0x3                          // smem + ch * 8 B
    UIADD3 UR53, UPT, UPT, UR53, 0x3a8, URZ             // &attn_kv[ch] in UR53 (implicit UTMALDG mbar!)
    ULEA UR55, UR17, UR12, 0x6                          // y_k = y_k_base + ch * 64
    ULEA UR41, UR17, UR14, 0x6                          // y_v = y_v_base + ch * 64
    @P4 SYNCS.ARRIVE.TRANS64 RZ, [UR53], R30            // Arm attn_kv[ch] expect_tx(16 KiB)
    UTMALDG.2D [UR52], [UR50], desc[UR62]               // Pre-issue K[ch] -> slot ch (3 SMSPs)
    UIADD3 UR52, UPT, UPT, UR52, 0x2000, URZ            // v_s = k_s + 8 KiB
    UMOV UR55, UR41                                     // y_v
    UTMALDG.2D [UR52], [UR50], desc[UR62]               // Pre-issue V[ch] -> slot ch (3 SMSPs)

    attention_sync_post_rope_barrier:
    UMOV UR13, 0x2                                      // Return slot 1 (UP1) -> attention_load_q_matrix_and_zero_o
    BRA.U attention_barrier_trampoline                  // Sync 4w/12w barrier via shared UR2UP trampoline

    attention_load_q_matrix_and_zero_o:
    LOP3.LUT R26, R87, 0x3, RZ, 0xc0, !PT                   // Q head idx = g & 3 (preserved for KV pipeline init!)
    LOP3.LUT R25, R17.reuse, 0x3, RZ, 0xc0, !PT             // k_pair = lane & 3 (R17.reuse!)
    LOP3.LUT R24, R17, 0x18, RZ, 0xc0, !PT                  // (lane >> 3) * 8 (hits & clears R17.reuse!)
    LEA R24, R24, UR16, 0x1                                 // UR16 + (lane >> 3) * 16 B
    LEA R24, R25, R24, 0x7                                  // R24 = UR16 + (lane & 3)*128 + (lane >> 3)*16 B
    LDSM.16.M88.4 R64, [R24+0x550] {S4 W0 R- B0,1,2,3,4,5}  // Load Q dims 0..31 -> R64..R67 (drain SBs once, arm W0)
    LDSM.16.M88.4 R68, [R24+0x590] {S1 W1 R- B-}            // Load Q dims 32..63 -> R68..R71 (distinct W1, 0 wait!)
    LDC.64 R36, c[0x3][0xcf8]                               // {max_even=-1e30f, max_odd=-1e30f} from c[0x3]!
    LDS.64 R38, [UR16+0x7c0] {S4 W2 R- B-}                  // {sum_even=0.0f, sum_odd=0.0f} from SMEM zero slot (W2!)
    LDS.128 R48, [UR16+0x7c0] {S4 W3 R- B-}                 // Zero O[v_col_tile=0] from SMEM zero slot (parallel W3!)
    LDS.128 R52, [UR16+0x7c0] {S4 W3 R- B-}                 // Zero O[v_col_tile=1] (all 4 LDS.128 issue back-to-back!)
    LDS.128 R56, [UR16+0x7c0] {S4 W3 R- B-}                 // Zero O[v_col_tile=2]
    LDS.128 R60, [UR16+0x7c0] {S1 W3 R- B-}                 // Zero O[v_col_tile=3]

    // -----------------------------------------------------------------------------------------------------------------
    // PHASE 4: Unified 3-Team Bottom-Tested Pre-Fill + HMMA Loop (Q*K^T -> Softmax -> P*V)
    //   Starts signed kv_chunk = team_first_chunk - 6 (< n_chunks always) with hoisted UP2 = (kv_chunk < 0) so iters
    //   0..1 pre-fill both team slots without barrier, then strides +3 (pipelining kv_chunk + 6) with 0 S=9 stalls!
    // -----------------------------------------------------------------------------------------------------------------
    UIADD3 UR41, UPT, UPT, UR56, -0x3, URZ              // 2 * team_first_chunk = slot_flip_sum - 3 (UR56 live!)
    USHF.R.U32.HI UR41, URZ, 0x1, UR41                  // s = s0 (0 for W8..11, 1 for W0..3, 2 for W4..7)
    UISETP.GE.U32.AND UP1, UPT, UR46, 0x4, UPT          // UP1 = 12-warp mode (n_chunks >= 4)
    UMOV UR57, 0x1                                      // Default 4w chunk stride = 1 (UR57 free in Phase 4!)
    @UP1 UMOV UR57, 0x3                                 // 12w chunk stride = 3
    USHF.L.U32 UR52, UR57, 0x1, URZ                     // 2 * stride (2 for 4w, 6 for 12w)
    UIADD3 UR23, UPT, UPT, UR41, -UR52, URZ             // signed kv_chunk = s0 - 2*stride
    UISETP.EQ.U32.AND UP0, UPT, UR20, URZ, UPT          // split_id == 0?
    UIADD3 UR52, UPT, UPT, UR46, -0x1, URZ              // n_chunks - 1
    USEL UR52, UR52, UR46, UP0                          // safe_chunks = (split_id==0) ? (n_chunks-1) : n_chunks
    UISETP.LT.U32.AND UP0, UPT, UR41, UR52, UPT         // s0 < safe_chunks (pre-fill 0 warm!)
    @UP0 UIADD3 UR23, UPT, UPT, UR23, UR57, URZ         // Skip pre-fill 0 -> kv_chunk += stride
    @UP0 UIADD3 UR41, UPT, UPT, UR56, -UR41, URZ        // Flip slot s = slot_flip_sum - s
    UISETP.GT.U32.AND UP0, UPT, UR52, 0x1, !UP1         // 4w && safe_chunks>=2 (pre-fill 1 warm)
    @UP0 UIADD3 UR23, UPT, UPT, UR23, UR57, URZ         // Skip pre-fill 1 -> kv_chunk = 0!
    @UP0 UIADD3 UR41, UPT, UPT, UR56, -UR41, URZ        // Flip slot back 3 -> 0!
    UISETP.LT.AND UP2, UPT, UR23, URZ, UPT              // UP2 = pre-fill (kv_chunk<0, hoisted)
    SHF.R.U32.HI R24, RZ, 0x1, R26                      // (g & 3) >> 1 (R26 = g&3, R25 = lane&3 preserved!)
    LEA R89, R25, R24, 0x3                              // R89 = p_src0 = (lane&3)*8 + ((g&3)>>1)

    attention_kv_chunk_loop:
    BRA.U UP2, attention_pipeline_next_kv_tma           // Pre-fill skips compute (UP2 hoisted -> 0-cy stall, -1 BRA!)
    ULEA UR52, UR41, UR16, 0x3                          // SMEM + s * 8 B (attn_kv at +0x3a8)
    USHF.R.U32.HI UR53, URZ, UR41, UR22                 // Extract slot s phase bit from UR22
    USHF.L.U32 UR53, UR53, 0x1f, URZ                    // Shift phase bit to MSB (bit 31)
    MOV R23, UR53                                       // Expected phase for TRYWAIT
    // Direct clamped valid_tokens = clamp(n_tok - (kv_chunk*64 + q*16), 0, 16) hidden BEFORE attention_wait_kv_tma_slot
    USHF.L.U32 UR53, UR23, 0x6, URZ                     // kv_chunk * 64 (chunk start token within split)
    ULEA UR53, UR18, UR53, 0x4                          // kv_chunk * 64 + q * 16 (uniform warp start token)
    IADD3 R26, R86, -UR53, RZ                           // signed tokens_remaining = n_tok - (kv_chunk*64 + q*16)
    VIMNMX.RELU R26, PT, PT, R26, 0x10, PT              // R26 = valid_tokens = clamp(tokens_remaining, 0, 16)!
    ULEA UR54, UR41, UR16, 0xe                          // SMEM + s * 16384 B (RURI base for LDSM +0x17400/+0x19400!)
    ULEA UR54, UR18, UR54, 0xb                          // UR54 = SMEM + s*16384 + q*2048 B (1024B aligned!)
    IADD3 R27, R26, -0x1, RZ                            // max_row = valid_tokens - 1 (equals 15 when full!)
    LOP3.LUT R28, R17, 0xf, RZ, 0xc0, !PT               // K row = lane & 15
    VIMNMX.U32 R28, PT, PT, R28, R27, PT                // Clamped K row = min(row, valid_tokens - 1)
    SHF.R.U32.HI R31, RZ, 0x4, R17                      // lane >> 4 (shared by K sub-col & V tile half!)
    LOP3.LUT R29, R28.reuse, 0x7, R31, 0x6a, !PT        // K swiz_col = (clamped_row & 7) ^ (lane>>4) (R28.reuse!)
    SHF.L.U32 R29, R29, 0x4, RZ                         // swiz_col * 16 B (R29 odd -> preserves R28 bank-0 reuse!)
    LEA R28, R28, R29, 0x7                              // R28 = K swizzled byte offset (hits & clears R28.reuse!)
    LOP3.LUT R30, R17, 0x7, RZ, 0xc0, !PT               // lane & 7
    LEA R29, R31, R30, 0x3                              // V MT88 row = ((lane>>4)<<3) | (lane&7) (reuses R31!)
    VIMNMX.U32 R29, PT, PT, R29, R27, PT                // Clamped V row = min(v_row, valid_tokens - 1)
    SHF.R.U32.HI R30, RZ, 0x3, R17                      // lane >> 3
    LOP3.LUT R30, R30, 0x1, RZ, 0xc0, !PT               // V 16B sub-col = (lane >> 3) & 1
    LOP3.LUT R30, R29.reuse, 0x7, R30, 0x6a, !PT        // V swiz_col = (clamped_v_row & 7) ^ sub_col (R29.reuse!)
    SHF.L.U32 R30, R30, 0x4, RZ                         // v_swiz_col * 16 B (R30 even -> preserves R29 bank-1 reuse!)
    LEA R29, R29, R30, 0x7                              // R29 = V swizzled byte offset (hits & clears R29.reuse!)
    UBMSK UR53, UR41, 0x1                               // 1 << s (hoisted before KV TMA wait!)
    ULOP3.LUT UR22, UR22, UR53, URZ, 0x3c, !UPT         // Toggle slot s phase bit in UR22 (R23 already has old!)
    ISETP.EQ.U32.AND P1, PT, R26, RZ, PT                // P1 = (valid_tokens == 0) (uniform across warp; hoisted!)
    LOP3.LUT R24, R28.reuse, 0x20, RZ, 0x3c, !PT        // K k_slice=1 swizzled off (R28.reuse!)
    LOP3.LUT R25, R28.reuse, 0x40, RZ, 0x3c, !PT        // K k_slice=2 swizzled off (hits R28.reuse!)
    LOP3.LUT R27, R28, 0x60, RZ, 0x3c, !PT              // K k_slice=3 swizzled off (hits & clears R28.reuse!)
    attention_wait_kv_tma_slot:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR52+0x3a8], R23  // Wait for 16 KiB K+V TMA into slot s
    @!P0 BRA.U.ANY attention_wait_kv_tma_slot             // Spin until TMA completes -> immediate LDSM!
    @P1 BRA.U.ANY attention_pipeline_next_kv_tma {S1}     // Skip compute if warp q has 0 valid tokens

    // ---- K 4x LDSM.M88.4 -> Zero-Conflict Q*K^T HMMA -> Online Softmax -> P*V HMMA ----
    LDSM.16.M88.4 R32, [R28+UR54+0x17400] {S4 W0 R- B0,1,2,3,4,5}  // K k_slice=0 (drain prior SBs once, arm W0)
    LDSM.16.M88.4 R40, [R24+UR54+0x17400] {S4 W0 R- B-}  // K k_slice=1 (4-wide parallel issue via RURI!)
    LDSM.16.M88.4 R72, [R25+UR54+0x17400] {S4 W0 R- B-}  // K k_slice=2 (4-wide parallel issue via RURI!)
    LDSM.16.M88.4 R76, [R27+UR54+0x17400] {S1 W0 R- B-}  // K k_slice=3 (4-wide parallel issue via RURI!)
    IADD3 R30, R87.reuse, 0x8, RZ                        // g + 8 (reordered -> unlocks R87.reuse & R26.reuse!)
    ISETP.LT.U32.AND P0, PT, R87, R26.reuse, PT          // P0 = (g < valid_tokens) (hits R87, sets R26.reuse!)
    ISETP.LT.U32.AND P1, PT, R30, R26, PT                // P1 = (g + 8 < valid_tokens) (hits & clears R26.reuse!)
    // Interleave k_slice=0/2 (C=RZ) before k_slice=1/3 so accumulator RAW latencies overlap!
    HMMA.16816.F32.BF16 R44, R32, R64, RZ                 // k_slice=0 -> R44..R47 (C=RZ)
    HMMA.16816.F32.BF16 R24, R72, R68, RZ                 // k_slice=2 -> R24..R27 (C=RZ)
    HMMA.16816.F32.BF16 R44, R40, R66, R44                // k_slice=1 -> R44..R47
    HMMA.16816.F32.BF16 R24, R76, R70, R24                // k_slice=3 -> R24..R27
    IMAD.MOV.U32 R28, RZ, RZ, -0xeb60d36                  // -1e30f mask (0xf149f2ca on fmaheavy -> hides HMMA->FADD2!)
    FADD2.FTZ R44, R44.F32x2.HI_LO, R24.F32x2.HI_LO       // S[row g,   e/o] = (ki0+ki1) + (ki2+ki3)
    FADD2.FTZ R46, R46.F32x2.HI_LO, R26.F32x2.HI_LO       // S[row g+8, e/o] = (ki0+ki1) + (ki2+ki3)
    FMUL2.FTZ R44, R44.F32x2.HI_LO, 0.180336877703666687  // Scale S[g,   e/o] by exact 0x3e38aa3b (0.125*log2(e))
    FMUL2.FTZ R46, R46.F32x2.HI_LO, 0.180336877703666687  // Scale S[g+8, e/o] by exact 0x3e38aa3b
    FSEL R44, R44, R28.reuse, P0                          // Mask OOB S[g,   even] -> -1e30f (R28.reuse!)
    FSEL R45, R45, R28.reuse, P0                          // Mask OOB S[g,   odd]  -> -1e30f (R28.reuse!)
    FSEL R46, R46, R28.reuse, P1                          // Mask OOB S[g+8, even] -> -1e30f (R28.reuse!)
    FSEL R47, R47, R28, P1                                // Mask OOB S[g+8, odd]  -> -1e30f (unflagged clears reuse)
    // Unrolled 3-stage max butterfly in even pair R32:R33 + FMNMX3 fuse with running {max_even, max_odd} in R36:R37!
    FMNMX.FTZ R32, R44, R46, !PT                        // blk_max_e = max(S[g, even], S[g+8, even])
    FMNMX.FTZ R33, R45, R47, !PT                        // blk_max_o = max(S[g, odd],  S[g+8, odd])
    SHFL.BFLY PT, R72, R32, 0x4, 0x1f                   // Max-reduce blk_max_e xor 4
    SHFL.BFLY PT, R73, R33, 0x4, 0x1f                   // Max-reduce blk_max_o xor 4
    FMNMX.FTZ R32, R32, R72, !PT                        // Update max_e
    FMNMX.FTZ R33, R33, R73, !PT                        // Update max_o
    SHFL.BFLY PT, R72, R32, 0x8, 0x1f                   // Max-reduce blk_max_e xor 8
    SHFL.BFLY PT, R73, R33, 0x8, 0x1f                   // Max-reduce blk_max_o xor 8
    FMNMX.FTZ R32, R32, R72, !PT                        // Update max_e
    FMNMX.FTZ R33, R33, R73, !PT                        // Update max_o
    SHFL.BFLY PT, R72, R32, 0x10, 0x1f                  // Max-reduce blk_max_e xor 16
    SHFL.BFLY PT, R73, R33, 0x10, 0x1f                  // Max-reduce blk_max_o xor 16
    FMNMX3.FTZ R32, R36, R32, R72, !PT                  // m_new_e = max(m_old_e, R32, R72) (fuses final bfly!)
    FMNMX3.FTZ R33, R37, R33, R73, !PT                  // m_new_o = max(m_old_o, R33, R73)
    // Grouped -R32.reuse FADD2 chain (saves 4 RF reads + 2 bank conflicts!) & unbroken 8x R30.reuse FMUL2 chain!
    FADD2.FTZ R30, R36.F32x2.HI_LO, -R32.reuse.F32x2.HI_LO  // {m_old - m_new} (populates R32:33.B reuse!)
    FADD2.FTZ R44, R44.F32x2.HI_LO, -R32.reuse.F32x2.HI_LO  // S[g,   e/o] - m_new (hits R32:33.B reuse!)
    FADD2.FTZ R46, R46.F32x2.HI_LO, -R32.F32x2.HI_LO        // S[g+8, e/o] - m_new (hits & clears R32:33.B reuse!)
    MUFU.EX2 R30, R30                                       // alpha_e = exp2(m_old_e - m_new_e) (R30 4-cy ready!)
    FADD2.FTZ R36, R32.F32x2.HI_LO, RZ.F32                  // Commit {max_even, max_odd} = m_new (hides MUFU!)
    MUFU.EX2 R31, R31                                       // alpha_o = exp2(m_old_o - m_new_o)
    MUFU.EX2 R44, R44                                       // P[g, even] (MUFU port A preserves R30:31.B reuse!)
    FMUL2.FTZ R48, R48.F32x2.HI_LO, R30.reuse.F32x2.HI_LO   // Rescale O[0, g]   *= alpha (populates R30:31.B!)
    FMUL2.FTZ R50, R50.F32x2.HI_LO, R30.reuse.F32x2.HI_LO   // Rescale O[0, g+8] *= alpha (hits R30:31.B!)
    MUFU.EX2 R45, R45                                       // P[g, odd] (port A preserves R30:31.B reuse!)
    FMUL2.FTZ R52, R52.F32x2.HI_LO, R30.reuse.F32x2.HI_LO   // Rescale O[1, g]   *= alpha (hits R30:31.B!)
    FMUL2.FTZ R54, R54.F32x2.HI_LO, R30.reuse.F32x2.HI_LO   // Rescale O[1, g+8] *= alpha (hits R30:31.B!)
    MUFU.EX2 R46, R46                                       // P[g+8, even] (port A preserves R30:31.B reuse!)
    FMUL2.FTZ R56, R56.F32x2.HI_LO, R30.reuse.F32x2.HI_LO   // Rescale O[2, g]   *= alpha (hits R30:31.B!)
    FMUL2.FTZ R58, R58.F32x2.HI_LO, R30.reuse.F32x2.HI_LO   // Rescale O[2, g+8] *= alpha (hits R30:31.B!)
    MUFU.EX2 R47, R47                                       // P[g+8, odd] (port A preserves R30:31.B reuse!)
    FMUL2.FTZ R60, R60.F32x2.HI_LO, R30.reuse.F32x2.HI_LO   // Rescale O[3, g]   *= alpha (hits R30:31.B!)
    FMUL2.FTZ R62, R62.F32x2.HI_LO, R30.F32x2.HI_LO         // Rescale O[3, g+8] *= alpha (7/8 hits & clears R30:31!)
    // Unrolled 3-stage FADD2 sum butterfly in R32:R33 + packed FFMA2 on {sum_even, sum_odd} in R38:R39
    FADD2.FTZ R32, R44.F32x2.HI_LO, R46.F32x2.HI_LO       // {tile_sum_e, tile_sum_o} = P[g] + P[g+8]
    SHFL.BFLY PT, R72, R32, 0x4, 0x1f                     // Sum-reduce tile_sum_e xor 4
    SHFL.BFLY PT, R73, R33, 0x4, 0x1f                     // Sum-reduce tile_sum_o xor 4
    FADD2.FTZ R32, R32.F32x2.HI_LO, R72.F32x2.HI_LO       // Update {sum_e, sum_o}
    SHFL.BFLY PT, R72, R32, 0x8, 0x1f                     // Sum-reduce tile_sum_e xor 8
    SHFL.BFLY PT, R73, R33, 0x8, 0x1f                     // Sum-reduce tile_sum_o xor 8
    FADD2.FTZ R32, R32.F32x2.HI_LO, R72.F32x2.HI_LO       // Update {sum_e, sum_o}
    SHFL.BFLY PT, R72, R32, 0x10, 0x1f                    // Sum-reduce tile_sum_e xor 16
    SHFL.BFLY PT, R73, R33, 0x10, 0x1f                    // Sum-reduce tile_sum_o xor 16
    FADD2.FTZ R32, R32.F32x2.HI_LO, R72.F32x2.HI_LO       // Final {tile_sum_e, tile_sum_o} in R32:R33!
    FFMA2.FTZ R38, R38.F32x2.HI_LO, R30.F32x2.HI_LO, R32.F32x2.HI_LO  // {sum_even, sum_odd} = l * alpha + tile_sum!
    LOP3.LUT R24, R29.reuse, 0x20, RZ, 0x3c, !PT          // V v_col_tile=1 swizzled off (XOR 32 B; R29.reuse!)
    LOP3.LUT R25, R29.reuse, 0x40, RZ, 0x3c, !PT          // V v_col_tile=2 swizzled off (XOR 64 B; R29.reuse!)
    LOP3.LUT R26, R29, 0x60, RZ, 0x3c, !PT                // V v_col_tile=3 swizzled off (XOR 96 B; clears reuse)
    LDSM.16.MT88.4 R40, [R24+UR54+0x19400] {S4 W0 R- B-}  // Early V v_col_tile=1 (dims 16..31, distinct W0 via RURI!)
    LDSM.16.MT88.4 R76, [R26+UR54+0x19400] {S1 W1 R- B-}  // Early V v_col_tile=3 (dims 48..63, distinct W1 via RURI!)
    F2FP.BF16.F32.PACK_AB R44, R46, R44                   // Pack BF16x2 {P[g, even], P[g+8, even]}
    F2FP.BF16.F32.PACK_AB R45, R47, R45                   // Pack BF16x2 {P[g, odd],  P[g+8, odd]}
    IADD3 R34, R89, 0x4, RZ                               // p_src1 = p_src0 + 4 (second 2-token pair)
    LOP3.LUT P0, RZ, R87, 0x1, RZ, 0xc0, !PT              // P0 = (g & 1): select odd vs even Q-head weights
    SHFL.IDX PT, R32, R44, R89, 0x1f                      // Gather P_even from p_src0
    SHFL.IDX PT, R33, R45, R89, 0x1f                      // Gather P_odd  from p_src0
    SHFL.IDX PT, R35, R44, R34, 0x1f                      // Gather P_even from p_src1
    SHFL.IDX PT, R46, R45, R34, 0x1f                      // Gather P_odd  from p_src1
    SEL R32, R33, R32, P0                                 // Select Q-head weight pair 0 by (g & 1)
    SEL R35, R46, R35, P0                                 // Select Q-head weight pair 1 by (g & 1)
    // Pack P_bf16x2 into R74:R75 and use R74.reuse across all 4 P*V HMMAs (2-bank even/odd RF on sm_100a!)
    PRMT R74, R32.reuse, 0x5410, R35.reuse                // P_bf16x2.x in R74: P tokens 0..7 (R32/R35.reuse!)
    PRMT R75, R32, 0x7632, R35                            // P_bf16x2.y in R75: P tokens 8..15 (unflagged clears reuse)
    LDSM.16.MT88.4 R32, [R29+UR54+0x19400] {S4 W2 R- B-}  // V v_col_tile=0 (dims 0..15, distinct W2 via RURI!)
    LDSM.16.MT88.4 R44, [R25+UR54+0x19400] {S1 W3 R- B-}  // V v_col_tile=2 (dims 32..47, distinct W3 via RURI!)
    HMMA.16816.F32.BF16 R52, R40, R74.reuse, R52          // P*V v_col_tile=1 (B=R74.reuse -> 0 B-port bank conflict!)
    HMMA.16816.F32.BF16 R60, R76, R74.reuse, R60          // P*V v_col_tile=3 (B=R74.reuse)
    HMMA.16816.F32.BF16 R48, R32, R74.reuse, R48          // P*V v_col_tile=0 (B=R74.reuse)
    HMMA.16816.F32.BF16 R56, R44, R74, R56                // P*V v_col_tile=2 (final unflagged R74 clears reuse cache)

    // ---- Unified Pre-Fill & Predicated Pipeline Next 2D TMA KV Chunk (kv_chunk + 6) Into Slot s ----
    attention_pipeline_next_kv_tma:
    ULEA UR52, UR57, UR23, 0x1                          // next_ch = kv_chunk + 2*stride (2 or 6)
    UISETP.LT.U32.AND UP0, UPT, UR52, UR46, UPT         // next_ch < n_chunks? (hoisted -> 0-cy stall at BRA!)
    UISETP.NE.U32.AND UP1, UPT, UR18, URZ, UPT          // UP1 = (q != 0) (predicates UTMALDG.2D -> -1 BRA!)
    ISETP.EQ.U32.AND P2, PT, RZ, UR18, P4               // P2 = (q == 0 && lane == 0) (predicates expect_tx!)
    IMAD.MOV.U32 R30, RZ, RZ, 0x4000                    // expect_tx = 16384 B (hoisted -> hides R30 before BRA!)
    ULEA UR55, UR52, UR12, 0x6                          // TMA coord1 = y_k = y_k_base + (kv_chunk+6)*64 (hides BRA!)
    ULEA UR40, UR52, UR14, 0x6                          // Hoist y_v = y_v_base + (kv_chunk+6)*64 (hides BRA!)
    ULEA UR52, UR41, UR16, 0xe                          // SMEM + s * 16384 B (hides UISETP->BRA!)
    UIADD3 UR52, UPT, UPT, UR52, 0x17400, URZ           // UR52 = k_s = &attn_smem[s][0]
    ULEA UR53, UR41, UR16, 0x3                          // SMEM + s * 8 B
    UIADD3 UR53, UPT, UPT, UR53, 0x3a8, URZ             // &attn_kv[s] -> UR53 (implicit UTMALDG mbarrier!)
    UMOV UR54, URZ                                      // TMA coord0 = 0
    BRA.U !UP0, attention_advance_kv_chunk              // No more chunks to prefetch into slot s (0-cy stall!)
    BRA.U UP2, attention_issue_next_kv_tma              // Skip my_team_bar on pre-fill iters (UP2 hoisted -> 0-cy!)
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR47], RZ        // Arrive my_team_bar so all 4 warps finish reading slot s
    IMAD.MOV.U32 R24, RZ, RZ, R94                       // Snapshot my_team_bar phase on fmaheavy (S1 before LOP3!)
    LOP3.LUT R94, R94, 0x80000000, RZ, 0x3c, !PT        // Flip my_team_bar phase bit 31 before wait!
    attention_wait_team_slot_barrier:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR47], R24      // Wait for team barrier release
    @!P0 BRA.U.ANY attention_wait_team_slot_barrier     // Retry barrier poll -> immediate predicated UTMALDG!
    attention_issue_next_kv_tma:
    @P2 SYNCS.ARRIVE.TRANS64 RZ, [UR53], R30            // Predicated lead-warp expect_tx(16 KiB) (0 BRA!)
    @!UP1 UTMALDG.2D [UR52], [UR50], desc[UR62]         // Predicated K TMA (eliminates non-lead BRA!)
    UIADD3 UR52, UPT, UPT, UR52, 0x2000, URZ            // UR52 = v_s = k_s + 8192 B (keeps UR52:53 pair!)
    UMOV UR55, UR40                                     // TMA coord1 = y_v
    @!UP1 UTMALDG.2D [UR52], [UR50], desc[UR62]         // Predicated V TMA (0 BRA!)
    attention_advance_kv_chunk:
    UIADD3 UR23, UPT, UPT, UR23, UR57, URZ              // kv_chunk += stride (1 for 4w, 3 for 12w!)
    UISETP.LT.AND UP0, UPT, UR23, UR46, UPT             // kv_chunk < n_chunks (more chunks for this team)?
    UISETP.LT.AND UP2, UPT, UR23, URZ, UPT              // Update hoisted UP2 = (kv_chunk < 0) for next iter!
    UIADD3 UR41, UPT, UPT, UR56, -UR41, URZ             // Flip slot s = slot_flip_sum - s (interleaved!)
    BRA.U UP0, attention_kv_chunk_loop                  // Bottom-tested KV chunk loop (-1 HOT BRA!)

    // -----------------------------------------------------------------------------------------------------------------
    // PHASE 5: 3-Team SMEM Merge, Cross-CTA Split-K Merge & BF16x2 Output Store
    //   All active warps spill partial (O[64], m, l) to merge_smem[team], then W0..7 exit back to
    //   GEMV while W8..11 run the unified 2-pass merge!
    // -----------------------------------------------------------------------------------------------------------------
    // Zero-SMEM-conflict & Zero-RF-conflict merge_smem layout (team stride 0x1120 = 16*0x110 + 0x20 bank pad):
    //   - Each 272 B slot stores {O_lo4[sub=0..7][0..3] (+0x00), (m,l,pad) (+0x80), O_hi4[sub=0..7][0..3] (+0x90)}:
    //     g=0..3 writes banks 0..3, g=4..7 writes banks 4..7, col_pair=1 (+0x8a0) writes banks 8..15 -> 0-way STS!
    //     Phase-5 LDS.128/STS.128 reads [sub*16] (banks 0..31) & [+0x90] (banks 4..31,0..3) -> 0-way LDS.128!
    //   - Odd R29/R27 address even regs (R48,R50..R62,R36,R38) & even R28/R26 address odd regs -> 0 RF conflicts!
    USHF.R.U32.HI UR40, URZ, 0x2, UR17                  // team = warp >> 2 (0, 1, or 2)
    UIMAD UR40, UR40, 0x1120, UR16                      // SMEM + team * 4384 B (fits in existing 0x2f400..0x32760!)
    UIADD3 UR40, UPT, UPT, UR40, 0x2f400, URZ           // UR40 = &merge_smem[team][0] (kept live for Team 2!)
    UIMAD UR41, UR18, 0x110, UR40                       // UR41 = &merge_smem[team][q] (uniform q-slot base!)
    LOP3.LUT R25, R17, 0x3, RZ, 0xc0, !PT               // col_pair = lane & 3 (0->Q0/Q1, 1->Q2/Q3)
    ISETP.LT.U32.AND P0, PT, R25.reuse, 0x2, PT         // P0 = (col_pair < 2): active Q-head cols (R25.reuse!)
    IMAD R26, R25, 0x8a0, RZ                            // Even R26 = col_pair*(8*0x110 + 0x20) (0 SMEM conflict!)
    ISETP.EQ.U32.AND P1, PT, R87.reuse, RZ, P0          // P1 = (col_pair < 2 && g == 0): stores (m, l) (R87.reuse!)
    LOP3.LUT R24, R87.reuse, 0x3, RZ, 0xc0, !PT         // g & 3 (0..3 -> banks 0..3; R87.reuse!)
    LOP3.LUT R29, R87, 0x4, RZ, 0xc0, !PT               // g & 4 (0 or 4 -> +0x00 or +0x90; clears R87.reuse!)
    IMAD R29, R29, 0x24, R26                            // col_pair*0x8a0 + (g>>2)*0x90 (4*0x24 == 0x90!)
    IADD3 R27, R26, 0x80, RZ                            // Odd R27 = even-head (m, l) off (+0x80; 1/1 w/ R36,R38!)
    LEA R29, R24, R29, 0x2                              // Odd R29 = &O_even off (+(g&3)*4; 1/1 w/ even R48..R62!)
    IADD3 R28, R29, 0x440, RZ                           // Even R28 = &O_odd off (+4 slots; 1/1 w/ odd R49..R63!)
    @P0 STS [R29+UR41], R48                             // Store O_even[g + 0]  (sub=0; 0 SMEM & 0 RF conflicts!)
    @P0 STS [R29+UR41+0x10], R50                        // Store O_even[g + 8]  (sub=1)
    @P0 STS [R28+UR41], R49                             // Store O_odd [g + 0]  (sub=0, +4 slots)
    @P0 STS [R28+UR41+0x10], R51                        // Store O_odd [g + 8]  (sub=1)
    @P0 STS [R29+UR41+0x20], R52                        // Store O_even[g + 16] (sub=2)
    @P0 STS [R29+UR41+0x30], R54                        // Store O_even[g + 24] (sub=3)
    @P0 STS [R28+UR41+0x20], R53                        // Store O_odd [g + 16] (sub=2)
    @P0 STS [R28+UR41+0x30], R55                        // Store O_odd [g + 24] (sub=3)
    @P0 STS [R29+UR41+0x40], R56                        // Store O_even[g + 32] (sub=4)
    @P0 STS [R29+UR41+0x50], R58                        // Store O_even[g + 40] (sub=5)
    @P0 STS [R28+UR41+0x40], R57                        // Store O_odd [g + 32] (sub=4)
    @P0 STS [R28+UR41+0x50], R59                        // Store O_odd [g + 40] (sub=5)
    @P0 STS [R29+UR41+0x60], R60                        // Store O_even[g + 48] (sub=6)
    @P0 STS [R29+UR41+0x70], R62                        // Store O_even[g + 56] (sub=7)
    @P0 STS [R28+UR41+0x60], R61                        // Store O_odd [g + 48] (sub=6)
    @P0 STS [R28+UR41+0x70], R63                        // Store O_odd [g + 56] (sub=7)
    @P1 STS [R27+UR41], R36                             // Store m_even (+0x80; odd R27 + even R36 -> 0 RF conf!)
    @P1 STS [R27+UR41+0x4], R38                         // Store l_even (+0x84; odd R27 + even R38 -> 0 RF conf!)
    @P1 STS [R26+UR41+0x4c0], R37                       // Store m_odd  (+0x4c0; even R26 + odd R37 -> 0 RF conf!)
    @P1 STS [R26+UR41+0x4c4], R39                       // Store l_odd  (+0x4c4; even R26 + odd R39 -> 0 RF conf!)
    UMOV UR13, URZ                                      // Fall-through return slot -> W0..7 exit check below!
    attention_barrier_trampoline:
    MOV R24, UR46                                       // Copy n_chunks for vector phase select
    ISETP.GE.U32.AND P1, PT, R24, 0x4, PT               // P1 = 12-warp mode (n_chunks >= 4)
    SEL R24, R95, R94, P1                               // Select w011_phase or w811_phase
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR60], RZ        // Arrive hoisted rope/merge barrier (UR60)
    UR2UP UPR, UR13, 0x2                                // Hoist 1b ret mask -> UP1 (4 insns after UMOV, 5 before BRA)
    UISETP.LT.U32.AND UP0, UPT, UR17, 0x8, UPT          // W0..7 (Teams 0 & 1)? (hoisted before wait -> 0-cy stall!)
    @!P1 LOP3.LUT R94, R94, 0x80000000, RZ, 0x3c, !PT   // Flip w811_bar phase before wait (R24 holds old!)
    @P1  LOP3.LUT R95, R95, 0x80000000, RZ, 0x3c, !PT   // Flip w011_bar phase before wait (R24 holds old!)
    attention_wait_team_or_12w_barrier:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR60], R24      // Wait for rope or merge_smem barrier
    @!P0 BRA.U.ANY attention_wait_team_or_12w_barrier   // Retry barrier poll -> immediate return BRA.U UP1!
    BRA.U UP1, attention_load_q_matrix_and_zero_o       // Slot 1 (UR13 == 2) -> return to Q-matrix load & O-zero
    BRA.U UP0, w07_exit_attention_restore_phases        // W0..7 restore UR phases and exit attention (0-cy stall!)

    // ---- Unified In-Place Online-Softmax Merge (W8..11, 1 warp per Q head) ----
    //   Stage 0: Merge Team 0/1 SMEM partials -> Stage 1: in-place subwarp_id reduction Stage 2: Split-K sentinel poll
    //   + inline zero -> Stage 3: post-Split-K subwarp_id reduction (cur_K/cur_V already folded into Stage-1 TMA on
    //   split_id == 0!)
    UISETP.GE.U32.AND UP0, UPT, UR46, 0x4, UPT          // 12-warp mode (n_chunks >= 4)?
    SHF.R.U32.HI R24, RZ, 0x3, R17                      // subwarp_id = lane >> 3 (0..3: 4 warp-partial subgroups)
    LOP3.LUT R25, R17, 0x7, RZ, 0xc0, !PT               // sub = lane & 7 (8 consecutive F32 dims/lane)
    MOV R26, UR18                                       // R26 = q (0..3: this warp owns Q head q)
    USHF.R.U32.HI UR41, URZ, 0x1, UR18                  // q >> 1 (0 for Q0..1, 1 for Q2..3 bank-pad half!)
    ULEA UR40, UR41, UR40, 0x5                          // UR40 += (q >> 1) * 0x20 (matches col_pair +0x20 pad!)
    LEA R26, R26, R24, 0x2                              // slot = q * 4 + subwarp_id
    SHF.L.U32 R27, R25, 0x4, RZ                         // R27 = sub * 16 B (0-conflict LDS.128; x2 for GMEM!)
    IMAD R26, R26, 0x110, RZ                            // slot * 272 B
    USEL UR55, URZ, 0x2, !UP0                           // n_extra = 2 if 12w else 0 (0 in 4w)
    IADD3 R26, R26, UR40, RZ                            // R26 = &merge_smem[Team 2][q*4 + subwarp_id] (UR40 live!)
    // Hoist base_q = &act_own->attn_part[epoch_parity][(kv_head*cur_n_splits)*4 + q] interleaved w/ SMEM setup!
    UIMAD UR40, UR21, UR32, URZ                         // kv_head * cur_n_splits (UR21=kv_head, UR32=cur_n_splits)
    LDS.64 R36, [R26+0x80]                              // Load Team 2 (m, l) from +0x80 in 1x 64b LDS
    IADD3 R59, R26.reuse, R27, RZ                       // R59 = &merge_smem[Team 2].O_lo4[sub] (R26.reuse!)
    IADD3 R29, R26, -0x2240, RZ                         // Team 0 SMEM ptr (Team 2 - 2*0x1120; hits & clears R26!)
    ULEA UR40, UR40, UR18, 0x2                          // (kv_head * cur_n_splits) * 4 + q
    UIMAD UR40, UR40, 0x110, URZ                        // base_slot * 0x110
    LDCU.64 UR56, c[0x3][0xc98]                         // {UR56=team_idx=0, UR57=stage=0} (SMEM team merge)
    UIMAD UR40, UR34, 0x11000, UR40                     // + epoch_parity * 0x11000 (UR34=epoch_parity)
    UIADD3 UR40, UPT, UPT, UR40, 0x114200, URZ          // + offsetof(attn_part[0])
    MOV R64, UR40                                       // 32b base offset into act_own
    IMAD.WIDE.U32 R64, R64, 0x1, R90                    // R64:65 = 64b ptr base_q (shared by poll & write_part!)
    attention_merge_stage_dispatch:
    UISETP.EQ.U32.AND UP0, UPT, UR57, URZ, UPT          // stage == 0 (SMEM team merge)?
    UISETP.LT.U32.AND UP1, UPT, UR56, UR55, UPT         // team_idx < n_extra? (parallel -> hides UISETP->BRA!)
    UISETP.EQ.U32.AND UP2, UPT, UR57, 0x2, UPT          // stage == 2 (remote split-K poll)? (parallel!)
    UISETP.LT.U32.AND UP3, UPT, UR37, UR32, UPT         // split_base < cur_n_splits? (parallel!)
    BRA.U !UP0, attention_merge_splitk_or_butterfly     // Check stages 1..3 (0-cy stall!)
    BRA.U !UP1, attention_start_subgroup_butterfly      // Done merging Teams 0/1 -> stage 1 subwarp_id reduction
    LDS.64 R40, [R29+0x80]                              // Load extra team (m, l) from +0x80 in 1x 64b LDS
    IADD3 R60, R29.reuse, R27, RZ                       // R60 = &merge_smem[team_idx].O_lo4[sub] (R29.reuse!)
    IADD3 R29, R29, 0x1120, RZ                          // Advance SMEM ptr to Team 1 (+4384 B; hits R29.reuse!)
    UIADD3 UR56, UPT, UPT, UR56, 0x1, URZ               // ++team_idx
    ISETP.EQ.U32.AND P2, PT, RZ, RZ, PT                 // P2 = true for SMEM team merge
    BRA.U attention_load_smem_ext_partial               // Load O_ext from SMEM & run unrolled rescale
    attention_merge_splitk_or_butterfly:
    BRA.U !UP2, attention_subgroup_butterfly_step       // Else stage 1 or 3 (UP2 parallel -> 0-cy stall!)
    BRA.U !UP3, attention_start_subgroup_butterfly      // Done polling remote splits -> stage 3 (UP3 parallel!)
    IADD3 R26, R24, UR37, RZ                            // s2 = split_base + subwarp_id (remote split for subwarp)
    ISETP.LT.U32.AND P2, PT, R26.reuse, UR32, PT        // P2 = (s2 < cur_n_splits) (R26.reuse!)
    IMAD.WIDE.U32 R66, R26, 0x440, R64                  // R66:67 = &attn_part[epoch_parity][slot] (hits R26.reuse!)
    IMAD.WIDE.U32 R68, R27, 0x2, R66                    // R68:69 = 64b ptr &attn_part[epoch_parity][slot].O[sub*8]
    attention_poll_remote_splitk_loop:
    @P2 LDG.E.64.STRONG.GPU R40, [R66.64+0x100]         // Broadcast remote (m, l) across 8 lanes (1 L2 txn!)
    @P2 LDG.E.128.STRONG.GPU R72, [R68.64]              // Poll remote split O[0..3] non-zero sentinels
    @P2 LDG.E.128.STRONG.GPU R76, [R68.64+0x10]         // Poll remote split O[4..7]
    VIMNMX3.U32 R28, R72, R73, R74, PT                  // min_u32(O[0..2])
    VIMNMX3.U32 R30, R75, R76, R77, PT                  // min_u32(O[3..5])
    VIMNMX3.U32 R28, R28, R30, R78, PT                  // min_u32(O[0..6])
    VIMNMX3.U32 R30, R40, R41, R79, PT                  // min_u32(m, l, O[7])
    VIMNMX3.U32 R28, R28, R30, R30, PT                  // == 0 iff ANY of (m, l, O[0..7]) is +0.0f sentinel!
    ISETP.EQ.U32.AND P0, PT, R28, RZ, P2                // P0 = P2 && any element still +0.0f
    @P0 BRA.U.ANY attention_poll_remote_splitk_loop     // Retry until all (m, l, O[0..7]) are published
    // Zero attn_part[epoch_parity][slot] immediately with L2::evict_last & jump directly to rescale (0 SMEM roundtrip!)
    ISETP.EQ.U32.AND P3, PT, R25, RZ, P2                   // P3 = (sub == 0 && P2): subgroup lead zeros (m, l)
    @P2 STG.E.128.STRONG.GPU desc[UR42][R68.64], RZ        // Reset O[0..3] to +0.0 sentinel for epoch+2
    @P2 STG.E.128.STRONG.GPU desc[UR42][R68.64+0x10], RZ   // Reset O[4..7] to +0.0 sentinel
    @P3 STG.E.128.STRONG.GPU desc[UR42][R66.64+0x100], RZ  // Reset (m, l, 0, 0) to +0.0 sentinel
    UIADD3 UR37, UPT, UPT, UR37, 0x4, URZ                  // split_base += 4 (advance by 4 remote splits)
    BRA.U attention_online_softmax_rescale                 // Direct register handoff: R72..R79 already hold O_ext!
    attention_start_subgroup_butterfly:
    UIADD3 UR57, UPT, UPT, UR57, 0x1, URZ               // Advance stage 0->1 or 3->4 (in-place subwarp_id reduction)
    UMOV UR56, 0x10                                     // shfl_off = 16 (subwarp 0<-2, 1<-3), then 8 (0<-1)
    attention_subgroup_butterfly_step:
    UISETP.LT.U32.AND UP0, UPT, UR56, 0x8, UPT          // Both reduction steps (16, 8) finished?
    MOV R42, UR56                                       // Copy shfl_off (16 or 8; dead on exit -> hides BRA!)
    UIMAD UR40, UR56, 0x22, URZ                         // peer_smem_off = shfl_off * 34 (hides UISETP->BRA!)
    ISETP.LT.U32.AND P2, PT, R17, UR56, PT              // P2 = (lane < shfl_off) (hides UISETP->BRA!)
    BRA.U UP0, attention_after_subgroup_butterfly       // Exit subwarp_id reduction -> check split_id==0 or store
    SHFL.DOWN PT, R40, R36, R42, 0x1f                   // Pull peer subgroup m -> R40
    SHFL.DOWN PT, R41, R37, R42, 0x1f                   // Pull peer subgroup l -> R41
    IADD3 R60, R59, UR40, RZ                            // Peer O slot = R59 + stride * 272 B
    SEL R60, R60, R59, P2                               // Clamp inactive lanes to valid R59
    USHF.R.U32.HI UR56, URZ, 0x1, UR56                  // shfl_off >>= 1 (16 -> 8 -> 4)
    // ---- Shared Unrolled In-Place Online-Softmax Rescale (Stages 0/1/3 load SMEM; Stage 2 skips directly!) ----
    attention_load_smem_ext_partial:
    LDS.128 R72, [R60]                                  // Early load O_ext[0..3] (0-way SMEM bank conflict!)
    LDS.128 R76, [R60+0x90]                             // Early load O_ext[4..7] (0-way SMEM bank conflict!)
    attention_online_softmax_rescale:
    FMNMX.FTZ R42, R36.reuse, R40, !PT                  // m_new = max(m_cur, m_ext) (R36.reuse -> FADD R43!)
    FADD.FTZ R43, R36, -R42.reuse                       // m_cur - m_new (hits R36.reuse, sets R42.reuse!)
    FADD.FTZ R44, R40, -R42                             // m_ext - m_new (unflagged clears reuse)
    MUFU.EX2 R43, R43                                   // w_cur = exp2(m_cur - m_new)
    MUFU.EX2 R44, R44                                   // w_ext = exp2(m_ext - m_new)
    @P2 FMUL.FTZ R37, R37, R43                          // l_cur *= w_cur
    @P2 FFMA.FTZ R37, R44, R41, R37                     // l_cur += w_ext * l_ext
    @P2 MOV R36, R42                                    // Commit m_cur = m_new
    // 100% unrolled 0-bank-conflict 128-bit F32x2 online-softmax rescale
    LDS.128 R48, [R59]                                        // Load O_cur[0..3] (0-way bank conflict!)
    LDS.128 R52, [R59+0x90]                                   // Load O_cur[4..7] (0-way bank conflict!)
    FMUL2.FTZ R48, R48.F32x2.HI_LO, R43.reuse.F32             // O_cur[0..1] *= w_cur
    FMUL2.FTZ R50, R50.F32x2.HI_LO, R43.reuse.F32             // O_cur[2..3] *= w_cur
    FMUL2.FTZ R52, R52.F32x2.HI_LO, R43.reuse.F32             // O_cur[4..5] *= w_cur
    FMUL2.FTZ R54, R54.F32x2.HI_LO, R43.F32                   // O_cur[6..7] *= w_cur (final unflagged R43)
    FFMA2.FTZ R48, R72.F32x2.HI_LO, R44.reuse.F32, R48.F32x2.HI_LO  // O_cur[0..1] += w_ext * O_ext[0..1]
    FFMA2.FTZ R50, R74.F32x2.HI_LO, R44.reuse.F32, R50.F32x2.HI_LO  // O_cur[2..3] += w_ext * O_ext[2..3]
    FFMA2.FTZ R52, R76.F32x2.HI_LO, R44.reuse.F32, R52.F32x2.HI_LO  // O_cur[4..5] += w_ext * O_ext[4..5]
    FFMA2.FTZ R54, R78.F32x2.HI_LO, R44.F32, R54.F32x2.HI_LO  // O_cur[6..7] += w_ext * O_ext[6..7]
    @P2 STS.128 [R59], R48                                    // Commit updated O_cur[0..3] in-place (0-way!)
    @P2 STS.128 [R59+0x90], R52                               // Commit updated O_cur[4..7] in-place (0-way!)
    BRA.U attention_merge_stage_dispatch                      // Return to merge stage dispatch
    attention_after_subgroup_butterfly:
    UISETP.EQ.U32.AND UP0, UPT, UR57, 0x3, UPT          // stage == 3 (post-split-K reduction done)?
    UISETP.NE.U32.AND UP1, UPT, UR20, URZ, !UP0         // stage != 3 && split_id != 0 -> publish split partial!
    UISETP.LE.U32.OR  UP2, UPT, UR32, 0x1, UP0          // stage == 3 || cur_n_splits <= 1 -> normalize & store!
    BRA.U UP1, attention_publish_splitk_partial         // split_id > 0 publishes non-zero partial and exits
    BRA.U UP2, attention_normalize_and_store_output     // Single split or stage-3 merge done (-1 BRA!)
    ISETP.NE.U32.AND P0, PT, R24, RZ, PT                // P0 = (subwarp_id != 0)
    @P0 IMAD.MOV.U32 R36, RZ, RZ, -0xeb60d36            // Mark subwarp_id != 0 empty (-1e30f on fmaheavy -> S1!)
    @P0 MOV R37, RZ                                     // Zero l for subwarp_id != 0 (alternates fmaheavy + alu!)
    @P0 STS.128 [R59], RZ                               // Zero O[0..3] for subwarp_id != 0 (0-way!)
    @P0 STS.128 [R59+0x90], RZ                          // Zero O[4..7] for subwarp_id != 0 (0-way!)
    UMOV UR37, 0x1                                      // split_base = 1 (poll remote splits 1..n-1; R64 hoisted)
    UMOV UR57, 0x2                                      // Next stage = 2 (remote split-K poll)
    BRA.U attention_merge_stage_dispatch                // Enter stage 2 in reducible merge loop!

    // ---- Non-Zero Split-K Partial Publish (split_id > 0 -> 100% unrolled 128-bit attn_part store) ----
    attention_publish_splitk_partial:
    MOV R30, UR20                                          // Copy split_id (UR20) for base_q + split_id * 0x440
    LDS.128 R48, [R59] {S4 W0 R- B0,1,2,3,4,5}             // Load O[0..3] F32 (drain prior SBs once, arm W0; 0-way!)
    LDS.128 R52, [R59+0x90] {S1 W1 R- B-}                  // Load O[4..7] F32 (distinct W1, 0-way bank conflict!)
    IMAD.WIDE.U32 R66, R30, 0x440, R64                     // R66:67 = &attn_part[epoch_parity][slot] (hides LDS!)
    FADD2.FTZ.RM R36, R36.F32x2.HI_LO, -0.0                // Map +0.0f -> -0.0f on (m, l) inside LDS shadow!
    IMAD.WIDE.U32 R68, R27, 0x2, R66                       // R68:69 = 64b ptr &attn_part[epoch_parity][slot].O[sub*8]
    FADD2.FTZ.RM R48, R48.F32x2.HI_LO, -0.0                // Map +0.0f -> -0.0f on O[0..1]
    FADD2.FTZ.RM R50, R50.F32x2.HI_LO, -0.0                // Map +0.0f -> -0.0f on O[2..3]
    FADD2.FTZ.RM R52, R52.F32x2.HI_LO, -0.0                // Map +0.0f -> -0.0f on O[4..5]
    FADD2.FTZ.RM R54, R54.F32x2.HI_LO, -0.0                // Map +0.0f -> -0.0f on O[6..7]
    @P6 STG.E.128.STRONG.GPU desc[UR42][R68.64], R48       // Publish 4 coalesced nonzero O[0..3] (L2::evict_last)
    @P6 STG.E.128.STRONG.GPU desc[UR42][R68.64+0x10], R52  // Publish 4 coalesced nonzero O[4..7] (L2::evict_last)
    @P4 STG.E.64.STRONG.GPU desc[UR42][R66.64+0x100], R36  // Publish nonzero (m, l) on lane 0 (L2::evict_last)
    BRA.U attention_release_throttle_and_sync              // Release tq_take & enter shared w811_barrier_trampoline

    // ---- Final Unrolled F32x2 Normalize (O / l), RM -0.0 Non-Zero BF16 Store & Predicated KV Retire ----
    attention_normalize_and_store_output:
    MUFU.RCP R40, R37                                   // inv_l = 1 / l_h
    LDS.128 R48, [R59] {S4 W0 R- B0,1,2,3,4,5}          // Load O[0..3] F32 (drain prior SBs once, arm W0; 0-way!)
    LDS.128 R52, [R59+0x90] {S1 W1 R- B-}               // Load O[4..7] F32 (distinct W1, 0-way bank conflict!)
    // Hide 26-cy attn_out address chain inside MUFU.RCP + LDS.128 latency shadow!
    ULEA UR40, UR48, UR33, 0xb                                // act_set_off + l * 2048 B (attn_out layer stride)
    ULEA UR40, UR18, UR40, 0x7                                // + q * 128 B
    ULEA UR40, UR21, UR40, 0x9                                // + kv_head * 512 B (q_head = kv_head*4 + q)
    LEA R66, R25, UR40, 0x4                                   // + sub * 16 B (32b offset into act_own)
    IMAD.WIDE.U32 R66, R66, 0x1, R90                          // 64b ptr = act_own + act_set_off + attn_out off
    FMUL2.FTZ R48, R48.F32x2.HI_LO, R40.reuse.F32             // O[0..1] *= inv_l (R40.reuse!)
    FMUL2.FTZ R50, R50.F32x2.HI_LO, R40.reuse.F32             // O[2..3] *= inv_l (R40.reuse!)
    FMUL2.FTZ R52, R52.F32x2.HI_LO, R40.reuse.F32             // O[4..5] *= inv_l (R40.reuse!)
    FMUL2.FTZ R54, R54.F32x2.HI_LO, R40.F32                   // O[6..7] *= inv_l (unflagged clears reuse)
    FADD2.FTZ.RM R48, R48.F32x2.HI_LO, -0.0                   // Map +0.0f -> -0.0f (0 ULP on non-zero; RM round!)
    FADD2.FTZ.RM R50, R50.F32x2.HI_LO, -0.0                   // Map +0.0f -> -0.0f in O[2..3]
    FADD2.FTZ.RM R52, R52.F32x2.HI_LO, -0.0                   // Map +0.0f -> -0.0f in O[4..5]
    FADD2.FTZ.RM R54, R54.F32x2.HI_LO, -0.0                   // Map +0.0f -> -0.0f in O[6..7]
    F2FP.BF16.F32.PACK_AB R44, R49, R48                       // Pack BF16x2 {O[1], O[0]} (-0.0f -> 0x8000 sentinel!)
    F2FP.BF16.F32.PACK_AB R45, R51, R50                       // Pack BF16x2 {O[3], O[2]}
    F2FP.BF16.F32.PACK_AB R46, R53, R52                       // Pack BF16x2 {O[5], O[4]}
    F2FP.BF16.F32.PACK_AB R47, R55, R54                       // Pack BF16x2 {O[7], O[6]}
    @P6 STG.E.128.STRONG.GPU desc[UR42][R66.64+0x62880], R44  // Publish 8 nonzero BF16s to attn_out (L2::evict_last)
    // Predicated split_id == 0 KV retire (-1 BRA, falls straight into attention_release_throttle_and_sync!)
    UISETP.EQ.U32.AND UP0, UPT, UR18, URZ, UPT          // q == 0? (only W8 retires KV consumed_units)
    UISETP.GE.U32.AND UP0, UPT, UR2, 0x1, UP0           // && pos >= 1 (matches W13 KV gate)
    UISETP.LT.U32.AND UP0, UPT, UR2, 0x4000, UP0        // && pos < 16384? (matches W13 KV gate!)
    UIADD3 UR40, UPT, UPT, UR2, 0x7f, URZ               // pos + 127
    USHF.R.U32.HI UR40, URZ, 0x7, UR40                  // kv_u_head = ceil(pos / 128)
    USHF.L.U32 UR40, UR40, 0x2, URZ                     // 4 * kv_u_head (exact 3:4 units)
    USEL UR41, URZ, 0x1, !UP0                           // Branchless retire predicate (-1 BRA!)
    MOV R26, UR40                                       // R26 = kv_u_head
    ISETP.NE.U32.AND P0, PT, RZ, UR41, P4               // P0 = (lane == 0 && retire KV)
    @P0 REDG.E.ADD.STRONG.GPU [RZ.U32+UR10+0xd80], R26  // Predicated consumed_units advance -> falls straight through!

    // ---- Shared tq_take & Frequency-Ordered 5-Caller 4-Warp w811_bar Trampoline (UR2UP) ----
    attention_release_throttle_and_sync:
    UMOV UR13, 0x2                                      // Return slot 1 (UP1, 2nd BRA!) -> compute_task_dequeue_loop
    ISETP.EQ.U32.AND P0, PT, RZ, UR18, P4               // P0 = (q == 0) && (lane == 0)
    @P0 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x3f8], RZ  // Release W14 task throttle mbarrier (+0xf8)
    w811_barrier_trampoline:
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x3d8], RZ  // Arrive 4-warp w811_bar (+0x3d8) (covers UMOV->UR2UP gap!)
    UR2UP UPR, UR13, 0x1e                               // Hoist 4b ret mask into UP1..UP4 BEFORE wait (0 NOP pad!)
    IMAD.MOV.U32 R23, RZ, RZ, R94                       // Snapshot w811_bar phase on fmaheavy (S1 before LOP3!)
    LOP3.LUT R94, R94, 0x80000000, RZ, 0x3c, !PT        // Flip w811_bar phase bit 31 before wait (0 WAR!)
    w811_wait_4warp_barrier:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x3d8], R23  // Wait for all W8..11 warps
    @!P0 BRA.U.ANY w811_wait_4warp_barrier                // Retry barrier poll -> immediate return BRA.U!
    BRA.U UP2, w811_reduce_o_down_sumsq_after_bar         // 1st (3,072x/step!): O/DOWN sumsq reduction
    BRA.U UP1, compute_task_dequeue_loop                  // 2nd (64..1024x/step!): Attention task exit
    BRA.U UP3, w811_argmax_elect_die_winner               // 3rd (1x/step): argmax ATOMG barrier
    BRA.U UP4, w811_argmax_dispatch_next_embed            // 4th (1x/step): argmax winner broadcast
    BRA.U w811_embed_after_barrier                        // Default (1x/step): embed post-barrier

    // =================================================================================================================
    // COLD OUT-OF-LINE HELPERS (XL-6: Relocated After Hot Engines to Pack I-Cache)
    // =================================================================================================================
    // ---- W0..7 Cold Direct-TMEM Lossless Escape Patcher (e==0 decoded in STTM #1 drain; 0 SHFL on cnt==1!) ----
    w07_patch_escapes_cold:
    @P4 R2UR UR38, R24                                  // e==0: broadcast lane 0's esc[0] directly (NO SHFL.IDX!)
    ULOP3.LUT UP0, URZ, UR38, 0x1, URZ, 0xc0, !UPT      // UP0 = is_hi16 = k10 & 1 (hoisted -> hides UP0->@UP0!)
    USHF.R.U32.HI UR40, URZ, 0x4, UR38                  // rec >> 4 (100% hidden in STTM.x32 #1 async drain!)
    ULOP3.LUT UR40, UR40, 0x3c, URZ, 0xc0, !UPT         // ((k10 >> 6) << 2)
    USHF.R.U32.HI UR41, URZ, 0x1, UR38                  // rec >> 1
    ULOP3.LUT UR33, UR41, 0x3, URZ, 0xc0, !UPT          // (k10 >> 1) & 3
    ULOP3.LUT UR40, UR40, UR33, URZ, 0xfc, !UPT         // tmem_col = ((k10>>4)&0x3C) | ((k10>>1)&3) in 0..63
    UIADD3 UR40, UPT, UPT, UR40, UR54, URZ              // UR40 = a_slot + tmem_col
    ULOP3.LUT UR41, UR41, 0x1c, URZ, 0xc0, !UPT         // ((k10 >> 3) & 7) << 2 = j << 2
    USHF.R.U32.HI UR33, URZ, 0xc, UR38                  // rec >> 12
    ULOP3.LUT UR33, UR33, 0x3, URZ, 0xc0, !UPT          // r4 = (rec >> 12) & 3
    ULOP3.LUT UR41, UR41, UR33, URZ, 0xfc, !UPT         // target_lane = (j << 2) | r4 in 0..31
    ISETP.EQ.U32.AND P0, PT, R17, UR41, PT              // P0 = (lane == target_lane) (exact 1 of 32 lanes!)
    USHF.R.U32.HI UR33, URZ, 0x10, UR38                 // true_u16 = rec >> 16
    MOV R116, UR33                                      // true_u16 in low 16b of R116
    UMOV UR33, 0x3254                                   // PRMT selector: lo16 -> 0x3254 (UP0 10+ cy ready!)
    @UP0 UMOV UR33, 0x5410                              // PRMT selector: hi16 -> 0x5410
    FENCE.VIEW.ASYNC.T                                  // Fence STTM.x32 #0/#1 before LDTM!
    LDTM R115, tmem[UR40]                               // Read 1 TMEM column (32 lanes) into R115
    UISETP.EQ.U32.AND UP0, UPT, UR36, 0x1, UPT          // cnt == 1? (~80% of non-zero warps! hidden in LDTM!)
    @P0 PRMT R115, R115, UR33, R116                     // Patch ONLY target_lane's low or high 16b BF16!
    STTM tmem[UR40], R115                               // Write patched column back to TMEM!
    FENCE.VIEW.ASYNC.T                                  // Fence STTM before a_full OR next LDTM!
    BRA.U UP0, w07_signal_weight_slot_full              // cnt == 1 fast exit! (0 SHFL, 0 loop overhead!)
    // Multi-escape path (cnt >= 2; outer >32-record loop for adversarial verify_adv_esc)
    UMOV UR37, 0x1                                      // e_in_batch = 1 (e==0 already patched above!)
    // 32-lane pre-decode + 64b dirty-col mask (UR48:UR49 covers all 64 cols; 98% skip inner FENCE!)
    w07_esc_batch_setup:
    SHF.R.U32.HI R117, RZ, 0x4, R24.reuse {S2 W- R- B1} // R24 >> 4 (wait B1)
    SHF.R.U32.HI R113, RZ, 0x1, R24.reuse               // R24 >> 1
    SHF.R.U32.HI R114, RZ, 0x6, R24.reuse               // r4 << 6 (bits [7:6])
    SHF.L.U32    R115, R24.reuse, 0xb, RZ               // is_hi16 << 11 (bit [11])
    LOP3.LUT     R117, R117, 0x3c, RZ, 0xc0, !PT        // (k10 >> 4) & 0x3C
    LOP3.LUT     R116, R113.reuse, 0x3, RZ, 0xc0, !PT   // (k10 >> 1) & 3
    LOP3.LUT     R113, R113, 0x1c, RZ, 0xc0, !PT        // j << 2 = (k10 >> 1) & 0x1C
    LOP3.LUT     R114, R114, 0xc0, RZ, 0xc0, !PT        // r4 << 6
    LOP3.LUT     R115, R115, 0x800, RZ, 0xc0, !PT       // is_hi16 << 11
    LOP3.LUT     R117, R117, R116, R115, 0xfe, !PT      // (is_hi16 << 11) | tmem_col
    SHF.L.U32    R113, R113, 0x6, RZ                    // j << 8 (bits [10:8])
    LOP3.LUT     R24,  R24, 0xffff0000, RZ, 0xc0, !PT   // keep true_u16 in [31:16]
    LOP3.LUT     R113, R113, R114, R117, 0xfe, !PT      // (is_hi16<<11)|(target_lane<<6)|tmem_col
    LOP3.LUT     R24,  R24, R113, RZ, 0xfc, !PT         // R24 = packed escape record
    UIADD3 UR53, UPT, UPT, UR36, URZ, URZ               // batch_cnt = rem_cnt
    UISETP.GT.U32.AND UP0, UPT, UR53, 0x20, UPT         // rem_cnt > 32?
    @UP0 UMOV UR53, 0x20                                // Clamp batch_cnt = min(rem_cnt, 32)
    UMOV UR48, URZ                                      // dirty_col_lo = 0 (prior FENCE cleaned all)
    UMOV UR49, URZ                                      // dirty_col_hi = 0
    MOV R113, UR37                                      // Prime first escape of batch
    SHFL.IDX PT, R114, R24, R113, 0x1f {S2 W1 R- B-}    // broadcast batch esc[e_in_batch]
    R2UR UR38, R114 {S13 Y W- R- B1}                    // wait B1 & broadcast packed esc

    w07_esc_inner_loop:
    UIADD3 UR37, UPT, UPT, UR37, 0x1, URZ               // next_e = e + 1
    UISETP.LT.U32.AND UP5, UPT, UR37, UR53, UPT         // UP5 = has_next
    ULOP3.LUT UR40, UR38, 0x3f, URZ, 0xc0, !UPT         // col = UR38 & 0x3F (0..63)
    USHF.R.U32.HI UR41, URZ, 0x6, UR38                  // UR38 >> 6
    ULOP3.LUT UR41, UR41, 0x1f, URZ, 0xc0, !UPT         // target_lane = (UR38 >> 6) & 0x1F
    ULOP3.LUT UP0, URZ, UR38, 0x800, URZ, 0xc0, !UPT    // UP0 = is_hi16
    USHF.R.U32.HI UR33, URZ, 0x10, UR38                 // true_u16 = UR38 >> 16
    MOV R113, UR37                                      // next_e -> R113
    UISETP.GE.U32.AND UP1, UPT, UR40, 0x20, UPT         // col >= 32?
    UBMSK.W UR46, UR40, 0x1                             // bit = 1 << (col & 31)
    USEL UR47, UR49, UR48, UP1                          // dirty word for col
    ULOP3.LUT UP6, URZ, UR47, UR46, URZ, 0xc0, !UPT     // UP6 = same-col repeat in batch?
    UIADD3 UR40, UPT, UPT, UR40, UR54, URZ              // UR40 = a_slot + col
    ISETP.EQ.U32.AND P0, PT, R17, UR41, PT              // P0 = (lane == target_lane)
    MOV R116, UR33                                      // true_u16
    UMOV UR33, 0x3254                                   // PRMT selector: lo16 BF16
    @UP0 UMOV UR33, 0x5410                              // PRMT selector: hi16 BF16
    SHFL.IDX PT, R114, R24, R113, 0x1f {S2 W1 R- B-}    // Overlap next SHFL before LDTM!
    BRA.U !UP6, w07_esc_no_fence                        // 98% distinct col -> SKIP FENCE!
    FENCE.VIEW.ASYNC.T {S2 W5 R- B-}                    // 2% same-col repeat -> fence & clear mask
    UMOV UR48, URZ                                      // clear dirty_col_lo
    UMOV UR49, URZ                                      // clear dirty_col_hi
    w07_esc_no_fence:
    LDTM R115, tmem[UR40] {S1 W2 R- B2,5}               // Wait B2 (prev STTM) & B5 (FENCE); write W2
    @!UP1 ULOP3.LUT UR48, UR48, UR46, URZ, 0xfc, !UPT   // Mark col 0..31 dirty in UR48
    @UP1  ULOP3.LUT UR49, UR49, UR46, URZ, 0xfc, !UPT   // Mark col 32..63 dirty in UR49
    R2UR UR38, R114 {S2 W- R- B1}                       // Receive next escape (drains W1!)
    @P0 PRMT R115, R115, UR33, R116 {S5 W- R- B2}       // Wait B2 (LDTM) & patch target lane
    STTM tmem[UR40], R115 {S1 W- R2 B-}                 // Async TMEM store (no inner FENCE!)
    BRA.U UP5, w07_esc_inner_loop                       // next escape in 32-lane batch
    FENCE.VIEW.ASYNC.T {S2 W5 R- B2}                    // Single FENCE & drain SB2 for batch!
    UISETP.LE.U32.AND UP0, UPT, UR36, 0x20, UPT         // all escapes patched (rem <= 32)?
    BRA.U UP0, w07_signal_weight_slot_full              // return to signal a_full
    UIADD3 UR36, UPT, UPT, UR36, -0x20, URZ             // rem_cnt -= 32
    UIADD3 UR35, UPT, UPT, UR35, 0x20, URZ              // warp_esc_off += 32
    IADD3 R25, R17.reuse, UR35, RZ                      // next batch idx = off + lane
    ISETP.LT.U32.AND P0, PT, R17, UR36, PT              // P0 = (lane < rem_cnt)
    IMAD.WIDE.U32 R26, R25, 0x4, R118                   // &esc_pool_own[off + lane]
    @P0 LDG.E R24, desc[UR42][R26.64] {S1 W1 R- B-}     // Next batch (W1)
    UMOV UR37, URZ                                      // reset e_in_batch = 0
    BRA.U w07_esc_batch_setup                           // process next <=32 escapes

    // ---- W13 Cold Out-of-Line Helpers (Stale Fast-Forward, Batch Refill, Long-Ctx KV TMA) ----
    w13_handle_stale_ticket:
    UIADD3 UR34, UPT, UPT, UR29, UR21, URZ              // jump_target = consumed_units + skip_lead
    MOV R25, UR34                                       // Target for global atomicMax
    @P4 ATOMG.E.MAX.STRONG.GPU PT, RZ, [RZ.U32+UR10+0xd00], R25  // Fast-forward unit_tickets past stale region
    UISETP.LT.U32.AND UP0, UPT, UR26, UR34, UPT         // Local batch_cur behind jump_target?
    @UP0 UMOV UR26, UR27                                // Invalidate stale local ticket batch
    BRA.U w13_claim_next_ticket                         // Pop replacement ticket (leaves busy & s_end untouched)
    w13_refill_ticket_batch:
    @P4 ATOMG.E.ADD.STRONG.GPU PT, R25, [RZ.U32+UR10+0xd00], R23  // Claim batch of 8 unit tickets
    @P4 R2UR UR26, R25                                            // batch_cur = base directly from lane 0
    UIADD3 UR27, UPT, UPT, UR26, 0x8, URZ                         // batch_end = base + 8
    BRA.U w13_pop_cached_ticket                                   // Pop first ticket of new batch
    w13_map_long_ctx_layer:
    // O(1) branchless exact layer division: l = (u_loc * floor(2^26/d)) >> 26 with 1-step fixup (~16 cy vs 112 cy!)
    UIMAD UR46, UR35, UR12, URZ                         // u_loc * recip_26 (< 2^31 -> 0 overflow!)
    USHF.R.U32.HI UR46, URZ, 0x1a, UR46                 // l = (u_loc*recip_26)>>26 (exact/-1)
    UIMAD UR48, UR46, UR37, URZ                         // l * units_per_layer
    UIADD3 UR35, UPT, UPT, UR35, -UR48, URZ             // rem = u_loc - l * units_per_layer
    UISETP.GE.U32.AND UP0, UPT, UR35, UR37, UPT         // Rare off-by-1 (rem >= units_per_layer)
    @UP0 UIADD3 UR35, UPT, UPT, UR35, -UR37, URZ        // Fix rem -= units_per_layer (0 BRA)
    @UP0 UIADD3 UR46, UPT, UPT, UR46, 0x1, URZ          // Fix ++l (0 BRA!)
    UIADD3 UR48, UP3, UPT, UR35, -0x90, URZ             // k_idx = rem - 144 (192*3/4)
    UISETP.LT.U32.AND UP0, UPT, UR48, UR36, UPT         // k_idx < kv_u_layer (unsigned: true iff 192<=rem<192+kv)?
    @UP3 UIADD3 UR35, UPT, UPT, UR35, -UR36, URZ        // Past KV gap -> subtract kv_u_layer (hides UISETP->BRA!)
    UISETP.GE.U32.AND UP2, UPT, UR46, UR3, UPT          // l >= w_layers? (hoisted -> hides UISETP->BRA!)
    BRA.U UP0, w13_issue_kv_tma                         // Issue 32 KiB K+V TMA prefetch (UR35 dead on KV path!)
    @UP2 UIADD3 UR46, UPT, UPT, UR46, -UR3, URZ         // w_l = l - w_layers (periodic weight reuse)
    UIMAD UR35, UR46, 0x570, UR35                       // Global 32 KiB unit = w_l * 1392 + rem
    BRA.U w13_issue_weight_tma                          // Issue 2D weight TMA prefetch
    w13_issue_kv_tma:
    ULOP3.LUT UR49, UR48, 0x3, URZ, 0xc0, !UPT          // KV head kv_head = k_idx & 3
    USHF.R.U32.HI UR48, URZ, 0x2, UR48                  // 128-token block index blk128 = k_idx >> 2
    USHF.L.U32 UR48, UR48, 0x7, URZ                     // First token index tok0 = blk128 * 128
    ULEA UR50, UR46, UR49, 0x3                          // K head plane = l * 8 + kv_head
    UIMAD UR55, UR50, UR1, UR48                         // TMA Y = y_k0 = (l * 8 + kv_head) * max_ctx + tok0
    UIADD3 UR52, UPT, UPT, UR16, 0x32800, URZ           // &kv_pf_sink (+0x32800, pure discard L2 sink)
    @P4 SYNCS.ARRIVE.TRANS64 RZ, [UR53], R30            // Lane 0 arms pf_full[s] expect_tx(32768 B)
    UTMALDG.2D [UR52], [UR44]                           // Prefetch K[tok0..tok0+63] into L2
    UIADD3 UR55, UPT, UPT, UR55, 0x40, URZ              // TMA Y = y_k0 + 64
    UTMALDG.2D [UR52], [UR44]                           // Prefetch K[tok0+64..tok0+127] into L2
    UIADD3 UR52, UPT, UPT, UR52, 0x2000, URZ            // Separate V discard sink (+0x34800)
    ULEA UR55, UR1, UR55, 0x2                           // TMA Y = y_v0 + 64 = (y_k0 + 64) + 4*max_ctx
    UTMALDG.2D [UR52], [UR44]                           // Prefetch V[tok0+64..tok0+127] into L2
    UIADD3 UR55, UPT, UPT, UR55, -0x40, URZ             // TMA Y = y_v0
    UTMALDG.2D [UR52], [UR44]                           // Prefetch V[tok0..tok0+63] into L2
    BRA.U w13_record_tma_in_flight                      // Mark busy + save s_end + pop next ticket

    // ---- W8..11 Cold Out-of-Line Helpers (5% Inv-RMS Cache Miss & 1x/Step Prev-ActSet Zero) ----
    w811_fetch_inv_rms_miss_cold:
    UMOV UR31, UR56                                     // Update last_rms_key cache tag
    ULEA UR56, UR40, UR16, 0x3                          // SMEM + h_slot * 8 B (rms_ready at +0x2a0)
    USHF.L.U32 UR57, UR53, 0x1f, URZ                    // Phase bit = step_parity << 31
    MOV R23, UR57                                       // Phase bit in vector reg for TRYWAIT
    UIMAD UR57, UR53, 0x21, UR40                        // step_parity * 33 + h_slot (hoisted before wait!)
    ULEA UR57, UR57, UR16, 0x2                          // SMEM + idx * 4 B (inv_rms_all at +0x440; hoisted!)
    w811_wait_inv_rms_ready:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR56+0x2a0], R23  // Wait for W15 to publish inv_rms_all[step_parity][h_slot]
    @!P0 BRA.U.ANY w811_wait_inv_rms_ready                // Spin until rms_ready[h_slot] completes
    LDS R24, [UR57+0x440]                                 // Load F32 inv_rms immediately on wake-up!
    R2UR UR27, R24                                        // UR27 = cached inv_rms
    BRA.U w811_dispatch_scaled_epilogue                   // Re-enter shared scaled epilogue dispatch!

    w811_zero_prev_actset_cold:
    // All 4 warps poll L2-hot step_zero_arr[prev_step] for 2*die_sms (both W15 AND W8 done reading prev ActSet!).
    UIADD3 UR40, UPT, UPT, UR52, -0x1, URZ              // prev_step = td.step - 1
    ULOP3.LUT UR40, UR40, 0xff, URZ, 0xc0, !UPT         // prev_step & 255
    USHF.L.U32 UR40, UR40, 0x2, URZ                     // (prev_step & 255) * 4 B (+0x900 folded in LDG!)
    USHF.L.U32 UR55, UR6, 0x1, URZ                      // UR55 = 2 * die_sms (all CTAs' W15 + W8 done!)
    MOV R24, UR40                                       // 32b offset for [R24.U32+UR10+0x900]
    w811_wait_prev_step_w15_done:
    @P4 LDG.E.STRONG.GPU R26, [R24.U32+UR10+0x900]      // Poll count of W15+W8 readers done with prev_step
    ISETP.LT.U32.AND P0, PT, R26, UR55, P4              // Lane 0 saw count < 2 * die_sms?
    @P0 BRA.U.ANY w811_wait_prev_step_w15_done          // Spin until ALL W15 & W8 readers finish prev ActSet
    // Clear step_zero_arr[(td.step - 2) & 255] on rank-0 W8 so step_zero_arr stays clean even for n_steps > 256!
    UIADD3 UR40, UPT, UPT, UR52, -0x2, URZ              // td.step - 2 (already retired before prev argmax_arr!)
    ULOP3.LUT UR40, UR40, 0xff, URZ, 0xc0, !UPT         // (td.step - 2) & 255
    USHF.L.U32 UR40, UR40, 0x2, URZ                     // byte offset into step_zero_arr
    MOV R24, UR40                                       // 32b offset for [R24.U32+UR10+0x900]
    ULOP3.LUT UR40, UR25, UR18, URZ, 0xfc, !UPT         // my_rank | q (== 0 iff rank-0 CTA warp 8)
    ISETP.EQ.U32.AND P0, PT, RZ, UR40, P4               // P0 = (my_rank == 0 && q == 0 && lane == 0)
    @P0 STG.E.STRONG.GPU [R24.U32+UR10+0x900], RZ       // Clear retired step_zero_arr[(step-2)&255] for reuse
    ULOP3.LUT UR55, UR54, 0x89900, URZ, 0x3c, !UPT      // prev_set_off0 = act_set_off ^ 0x89900
    MOV R26, UR25                                       // my_rank (UR25 live from SETUP!)
    LEA R26, R26, R20, 0x7                              // v = my_rank*128 + lane_in_4warps (grid-strided 16B vec idx)
    USHF.L.U32 UR40, UR6, 0x7, URZ                      // gstride = die_sms * 128
    w811_zero_prev_actset_loop:
    ISETP.LT.U32.AND P0, PT, R26.reuse, 0x8990, PT          // v < kResetSetVecs (R26.reuse 3-insn chain!)
    LEA R28, R26.reuse, UR55, 0x4                           // prev_set_off0 + v * 16 (hits R26.reuse!)
    IADD3 R26, R26, UR40, RZ                                // v += die_sms * 128 (hits & clears R26.reuse!)
    IMAD.WIDE.U32 R28, R28, 0x1, R90                        // 64b ptr = act_own + prev_set_off0 + v * 16
    @P0 STG.E.128.STRONG.GPU desc[UR42][R28.64+0x1000], RZ  // Zero 16B of prev ActSet (GPU-coherent L2::evict_last)
    @P0 BRA.U.ANY w811_zero_prev_actset_loop                // Next grid-strided 16B vector (bottom-tested!)
    FENCE.VIEW.ASYNC.G {S- W0 R- B-}                       // Drain zeroing stores to L2 (SB0 token)
    DEPBAR.LE SB0, 0x0                                      // Wait SB0 completion before w811_bar!
    ERRBAR                                                  // Drain warp LSU store buffer
    UMOV UR30, UR52                                         // zeroed_step = td.step (prev ActSet clear for step+1)
    BRA.U w811_after_prev_actset_zero                       // Re-enter task dispatch!

    // ---- W15 Cold Quiet Backoff (1-Lane Poll on Lane 0 Tile 0 Cuts L2 Traffic ~100x) ----
    w15_poll_4vec_backoff:
    VOTE.ANY R25, PT, P0                                // Bitmask of lanes with failing vec0
    ISETP.EQ.U32.AND P5, PT, R25, 0xffffffff, PT        // ALL 32 lanes of vec0 still unwritten?
    @!P5 BRA.U.ANY w15_poll_activation_sentinels_loop   // Vec0 started arriving -> tight 4-vec poll!
    ISETP.EQ.U32.AND P5, PT, R17, RZ, PT                // Lane 0 polls vec0[0] (earliest tile!)
    w15_backoff_1vec:
    @P5 LDG.E.128.STRONG.GPU R32, [R22.U32+UR10]        // Quiet 1-lane poll tile 0
    @P5 VIMNMX3.U16x2 R25, R32, R33, R34, PT            // min_u16x2(w0, w1, w2)
    @P5 VIMNMX3.U16x2 R25, R25, 0x10001, R35, PT        // fold w3 vs 0x10001 sentinel
    @P5 ISETP.NE.U32.AND P5, PT, R25, 0x10001, P5       // tile 0 still +0.0?
    @P5 BRA.U.ANY w15_backoff_1vec                      // Spin on tile 0 alone
    BRA.U w15_poll_activation_sentinels_loop            // Tile 0 arrived -> full poll!

    // =================================================================================================================
    // TEARDOWN: TMEM Dealloc, Cluster Sync, 74-CTA Cooperative ActSet Reset & EXIT
    // =================================================================================================================
    // Role:
    //   Unified convergence point (teardown_entry) for all 16 warps (512 threads):
    //     1. CTA barrier -> W12 deallocates the 512 TMEM columns & clears SMEM allocator metadata -> CTA barrier.
    //     2. Cluster barrier (UCGABAR_ARV/WAIT + CCTL.IVALL) when has_cluster==1 so no peer DSMEM/mbarrier accesses
    //        outlive CTA exit.
    //     3. Barrier 1: all die_sms CTAs arrive on act_own->teardown_arr (+0xe00) and wait until teardown_arr >=
    //        die_sms (which guarantees all_done==1 and cross-die argmax exchange completion on this die).
    //     4. Cooperative reset: all 74 CTAs/die x 512 threads zero ActSet[last] (0x89900 B = 35,216 uint4s -> <= 1
    //        STG.E.128.STRONG.GPU/thread, ~0.6 us).
    //     5. Barrier 2: thread 0 increments act_own->teardown_arr2 (+0xe80); all non-last CTAs EXIT immediately. The
    //        sole last CTA zeroes step_zero_arr[0..255] and 5 ActState scalars (+0xd00..+0xf00), synchronizes all 512
    //        threads, and exits via tid==0 __threadfence().
    //
    // Live-in (from all engines):
    //   UR10:11 : act_own (64b GMEM base)  UR16    : CTA SMEM base
    //   UR17    : warp id (0..15)          R16     : tid (0..511), P4: lane==0
    //   SMEM    : +0x760 {die_sms, my_rank}, +0x778 n_steps (taddr == 0!)
    //
    // Sync Contracts:
    //   - BAR.SYNC 0x0 around W12 TMEM dealloc, Barrier 1, cooperative zeroing, Barrier 2 election, and final last-CTA
    //     scalar reset
    //   - UCGABAR_ARV + UCGABAR_WAIT + CCTL.IVALL for multi-CTA clusters
    //   - ATOMG.E.ADD.STRONG.GPU on teardown_arr (+0xe00) & teardown_arr2 (+0xe80)
    //   - STG.E.{128,32}.STRONG.GPU + trailing tid==0 __threadfence()
    // =================================================================================================================
    teardown_entry:
    // ---- Stage 1: CTA Sync & Branchless W12 Hardware TMEM Deallocation (taddr == 0, 512 cols) ----
    BAR.SYNC 0x0                                        // CTA barrier before TMEM dealloc
    UISETP.EQ.U32.AND UP0, UPT, UR17, 0xc, UPT          // Warp 12 owns TMEM allocation? (0 BRA!)
    UMOV UR21, 0xffff0000                               // ~col_mask for taddr == 0 (512 cols = bits 0..15)
    LDC.64 R20, c[0x3][0xcc8]                           // {R20=0xffff0000 (~col_mask), R21=0xfffffffe (~owner_bit)}
    ISETP.EQ.U32.AND P0, PT, R16, 0x180, PT             // P0 = (tid == 384 == W12 lane 0)
    @UP0 UTCATOMSWS.AND URZ, UR21                       // Predicated release of 512 TMEM cols back to SM pool
    @P0 ATOMS.AND RZ, [UR16-0x3ac], R20                 // Clear allocated column bits in metadata (+0x54)
    @P0 ATOMS.AND RZ, [UR16-0x3a8], R21                 // Clear owner bit in metadata (+0x58)

    // ---- Stage 2: Branchless Cluster Barrier & Barrier 1 (Die-Wide Teardown Sync) ----
    BAR.SYNC 0x0                                        // CTA sync before cluster barrier
    LDCU UR21, c[0x0][0x36c]                            // Load has_cluster flag from constant bank
    UISETP.EQ.U32.AND UP0, UPT, UR21, 0x1, UPT          // Multi-CTA cluster active? (0 BRA!)
    @UP0 UCGABAR_ARV                                    // Predicated cluster barrier arrive
    @UP0 UCGABAR_WAIT                                   // Predicated wait for all cluster peers before CTA exit
    CCTL.IVALL                                          // Invalidate L1 after cluster sync
    LDS R25, [UR16+0x778]                               // Load my_rank (+0x778; UR6=die_sms, UR0=n_steps!)
    ISETP.EQ.U32.AND P5, PT, R16, RZ, PT                // P5 = (tid == 0) (false for all warps != 0 -> skips spin!)
    IMAD.MOV.U32 R22, RZ, RZ, 0x1                       // Atomic increment value = 1 (fmaheavy after ISETP alu!)
    @P5 ATOMG.E.ADD.STRONG.GPU PT, RZ, [RZ.U32+UR10+0xe00], R22  // Arrive on act_own->teardown_arr (+0xe00)
    teardown_wait_all_die_ctas_loop:
    @P5 LDG.E.STRONG.GPU R26, [RZ.U32+UR10+0xe00]       // Poll act_own->teardown_arr
    ISETP.LT.U32.AND P0, PT, R26, UR6, P5               // Thread 0 saw arrived < die_sms?
    @P0 BRA.U.ANY teardown_wait_all_die_ctas_loop       // Spin until all die CTAs reach teardown
    BAR.SYNC 0x0                                        // Release all 512 threads for cooperative ActSet reset

    // ---- Stage 3: 74-CTA Cooperative ActSet[last] Zeroing (~0.6 us, R25.reuse!) ----
    ULOP3.LUT UR20, URZ, 0x1, UR0, 0x44, !UPT           // last_set = 1 & (~n_steps) == (n_steps - 1) & 1
    UIMAD UR20, UR20, 0x89900, URZ                      // UR20 = last_set * ActSet (32b offset into act_own)
    LEA R25, R25, R16, 0x9                              // 16B vector index v = my_rank*512 + tid (R25=my_rank)
    USHF.L.U32 UR29, UR6, 0x9, URZ                      // Grid stride = die_sms * 512
    teardown_zero_last_actset_loop:
    ISETP.LT.U32.AND P0, PT, R25.reuse, 0x8990, PT      // v < 35,216 (R25.reuse 3-insn chain!)
    LEA R28, R25.reuse, UR20, 0x4                       // last_set*ActSet + v*16 (hits R25.reuse!)
    IADD3 R25, R25, UR29, RZ                            // v += die_sms * 512 (hits & clears R25.reuse!)
    @P0 STG.E.128.STRONG.GPU [R28.U32+UR10+0x1000], RZ  // Zero 16B of ActSet[last] with GPU-wide visibility
    @P0 BRA.U.ANY teardown_zero_last_actset_loop        // Next grid-strided stripe (bottom-tested!)
    FENCE.VIEW.ASYNC.G {S- W0 R- B-}                    // Drain zeroing stores to L2 (SB0 token)
    DEPBAR.LE SB0, 0x0                                  // Wait SB0 completion before Barrier 2!
    ERRBAR                                              // Drain warp LSU store buffer
    BAR.SYNC 0x0                                        // Ensure all 512 threads flushed STGs before Barrier 2

    // ---- Stage 4: Barrier 2 (Last-CTA Election on +0xe80) & Scalar Reset ----
    @P5 ATOMG.E.ADD.STRONG.GPU PT, R23, [RZ.U32+UR10+0xe80], R22  // prev = atomicAdd(teardown_arr2, 1) (tid==0)
    @P5 STS [UR16+0x754], R23                           // Publish prev arrival count to SMEM (+0x754)
    BAR.SYNC 0x0                                        // Broadcast prev across CTA
    LDS R24, [UR16+0x754]                               // Load prev (+0x754)
    IADD3 R24, R24, 0x1, RZ                             // arrived_cnt = prev + 1
    ISETP.NE.U32.AND P0, PT, R24, UR6, PT               // Not the last CTA on this die?
    @P0 EXIT                                            // All non-last CTAs exit cleanly!
    // Zero act_own +0x900..+0xf7f (416 U32s: step_zero_arr[0..255] AND all 5 scalars +0xd00..+0xf00!)
    ISETP.LT.U32.AND P0, PT, R16, 0x1a0, PT             // P0 = (tid < 416)
    SHF.L.U32 R26, R16, 0x2, RZ                         // tid * 4 B (32b offset into act_own)
    @P0 STG.E.STRONG.GPU [R26.U32+UR10+0x900], RZ       // Parallel zero step_zero_arr + 5 scalars!
    FENCE.VIEW.ASYNC.G {S- W0 R- B-}                    // Drain scalar reset stores to L2 (SB0 token)
    DEPBAR.LE SB0, 0x0                                  // Wait SB0 completion before final exit!
    ERRBAR                                              // Drain warp LSU store buffer
    BAR.SYNC 0x0                                        // Wait all 512 threads' GPU-scoped resets
  }
}
