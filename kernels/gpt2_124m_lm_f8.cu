// =====================================================================================================================
// GPT-2 124M Dual-Die Single-GPU (1x B200) — Selective LM-Only F8C12 + 3-Tier Zero-DRAM BF16 Layers (Pure SASS)
// =====================================================================================================================
// Architecture   : Arun Demeure  |  Implementation: KernelScope MCP (sm_100a pure SASS)
// License        : SPDX-License-Identifier: MIT
// =====================================================================================================================
// Full openai-community/gpt2 autoregressive decode on 1x NVIDIA B200 (dual-die package, 2-Die Pipeline Parallelism):
//   - Geometry   : 12L, H=768, FFN=3072, 12Q/12KV MHA, hd=64, tied wte padded 50,257 -> 50,272, learned wpe
//                  (max_ctx=1024), deferred-scalar 1-pass FP32 LayerNorm (eps=1e-5), gelu_new (MUFU.TANH), biases.
//   - Die Split  : Die 0 owns L0..L5 (6L = 3,456 stages = 81.00 MiB) + LM half 0 (1,571 tiles, 100%-lossless F8C12).
//                  Die 1 owns L6..L11 (6L = 3,456 stages = 81.00 MiB) + LM half 1 (1,571 tiles, 100%-lossless F8C12).
//   - LM Codec   : Selective LM-only lossless F8C12 (~12.0 bpw LM / 14.76 bpw whole-model effective):
//                  18 KiB (0x4800 B)/tile = 12 KiB low bytes + 6 KiB packed 4-bit exponent nibbles + em0 meta +
//                  32b escape pool. BF16 layers stay 100% uncompressed Zero-DRAM resident!
//   - Uniform K  : K=768 -> 6 full 16x128 waves = 48 TMEM cols = 24 KiB (0x6000 B)/stage, 0% padding, 0 half-waves.
//   - Minimal IO : ZERO TMA descriptors, ZERO W13 engine, ZERO cross-die AllReduces! Only two tiny PP handoffs/step:
//                  Die 0 L5 DOWN -> Die 1 L6 (~5 KiB), Die 1 L11 DOWN -> both dies LM (~1.9 KiB), embed (~5 KiB).
//   - Opts       : Cross-iter SW-pipelined cold F8C12 unpacker (.NA.LTC256B + R2:3 esc addr), UBMSK.W dirty-mask
//                  escape patcher, F8C12 STEP_END embed decoder, Split-K MHA (up to 5 splits), attn48, cl=2 STAS mcast.
//
// VERIFIED BENCHMARKS — 1x NVIDIA B200 (Dual-Die Single-GPU, 76/72 SKU, cl=2, 14.76 bpw, diff=0.0 vs bf16):
//   Note: Equiv. Raw TB/s = raw BF16 model bytes / step latency. Actual NCU DRAM TB/s measures real HBM3e bytes moved.
//
//   Workload        Latency     Throughput    Equiv. Raw    Actual NCU DRAM / Notes
//   --------------  ----------  ------------  ------------  -----------------------------------------------------------
//   c32_s16         113.35 us   8,822.1 t/s   2.180 TB/s    100%-lossless LM-only F8C12 (diff=0.0 vs bf16)
//   c32_s48         113.05 us   8,845.8 t/s   2.186 TB/s    Prior NCU: 71.06 MB/st (-21.5% DRAM), 0.627 TB/s, L2=67.71%
//   c32_s127        116.29 us   8,599.4 t/s   2.125 TB/s    Steady-state 127-step decode (diff=0.0 vs bf16)
//   c512_s16        140.83 us   7,100.8 t/s   1.755 TB/s    12w Split-K MHA (up to 3 splits at pos=512)
//   c896_s127       141.80 us   7,052.3 t/s   1.743 TB/s    12w Split-K MHA (up to 5 splits, 896..1023 ctx)
//
// HARDWARE FOOTPRINT & VERIFICATION:
//   Grid / Cluster  : 148 persistent CTAs on 1x B200 (76/72 SKU across 2 on-package dies), cluster=[2,1,1]
//   Warps / Regs    : 512 threads = 16 warps (5 active engines, W13 exits); REG=128/thread, 0 spills, 0 stack
//   SMEM / TMEM     : 229,376 B (0x38000 = 224 KiB <= 232,448 B opt-in, 51 mbarriers); 512/512 TMEM cols (taddr == 0)
//   Cubin / Audits  : 2,534 active / 2,549 ELF insns; 0 hazards, 0 barrier_hazards, 0 pins overridden, 0 0x0211
//   Correctness     : diff=0.0 vs gpt2_124m_bf16 & HF BF16 weights (bit-exact lossless F8C12 codec + escape patcher)
//
// ---------------------------------------------------------------------------------------------------------------------
// TERMINOLOGY GLOSSARY (DOMAIN TERMS USED IN ENGINE COMMENTS BELOW)
// ---------------------------------------------------------------------------------------------------------------------
//   ActSet          : Ping-pong global activation buffer (`ActSet[step & 1]`, stride 0x30000 B = 192 KiB) per die
//                     holding argmax_done, ln_part, h_buf, h_scaled, qkv_out, attn_out, mlp_act, attn_part.
//   TaskDesc        : 16B descriptor {w0, w1, w2, w3} pushed by W14 into SMEM ring tq[0..3]:
//                     w0 = kind|(step<<8)|(local_layer<<24), w1 = tile|(stages<<16), w2 = flags, w3 = w_off.
//   F8C12           : Lossless 12-bit BF16 codec for LM head (18 KiB = 0x4800 B/tile):
//                     - 3 blocks/tile (0x1800 B low + 0x0800 B nib per block = 2 waves/block = 6 waves total).
//                     - Low byte = BF16 mantissa[7:0]; 4-bit nibble -> BF16 high byte = (nib & 0x87) + hb.
//                     - Escape word (32b): [15:0]=idx (bit11=half, [10:6]=tmem_lane_lo, [5:0]=col), [31:16]=exact BF16.
//   em0 / esc_pool  : Per-tile metadata {esc_off, (hb << 24) | esc_cnt} (8B/wq, 32B/tile) + global 32b escape pool.
//   ord / dyn_idx   : Per-SM layer stage index (resets each step) vs monotonic dynamic A-ring slot counter (all steps).
//   pin_idx         : Die 1 Mirror Pin index: side==1 ? (my_total_stages - 1 - ord) : ord (packs L2 contiguously).
//   F=8 Fake-M      : Folds 8 K-stripes (j=0..7) into M=128 (16 rows x 8) and N=8 (1 tok x 8) for 100% tcgen05 width.
//   defer_ln        : Deferred-Scalar 1-Pass LayerNorm: scale by inv_rms & shift by (-mean*inv_rms) ONCE in W8..11.
//   attn48          : QKV rotation giving SMs 0..11 in qkv_t0 order 1 Q tile before immediately entering KIND_ATTN.
//   split-K         : Splits long-context MHA (cur_pos > 192) across 2..5 CTAs via attn_part[hd][sp-1] + sp==0 merge.
//
// ---------------------------------------------------------------------------------------------------------------------
// 5-ENGINE WARP-SPECIALIZED PERSISTENT PIPELINE (DATA FLOW PER LAYER — ZERO W13 / ZERO TMA)
// ---------------------------------------------------------------------------------------------------------------------
//   [3-Tier BF16 Layer Weights (81 MiB/die) + Cold Lossless F8C12 LM Head (~27.6 MiB/die, L2::evict_first)]
//      Tier 0: ord 0..7   -> TMEM-pinned  (192 KiB/SM, tmem[128 + ord*48]; step>=1 skips W0..7 completely!)
//      Tier 1: ord 8..15  -> SMEM-pinned  (192 KiB/SM, smem[0x8000 + (ord-8)*0x6000], 12x conflict-free LDS.128)
//      Tier 2: ord >= 16  -> Persisting L2 (desc[UR42] L2::evict_last + Die 1 Mirror-Pin APW <= 124 MiB)
//      LM Head (cold)     -> SW-pipelined F8C12 (hyb_w07_lm_batch) + UBMSK.W escape patcher -> STTM.x16 x3
//                          |  6x LDG.E.256 (or 12x LDS.128 / F8C12 unpack) -> STTM
//                          v
//   [ENGINE 3: W14] ---> [ENGINE 1: W0..7] ---> TMEM A-Ring (2 x 48 cols + 8 x 48 pinned = cols 0..511)
//    Static my_rank       (2 disjoint 4-warp       |  6 full-wave UTCHMMA (F=8 Fake-M, 100% UR)
//    State Machine         sets; also joins        v
//    (QKV/ATTN/O/FC/       W8..11 for 12w MHA!) [ENGINE 2: W12] tcgen05 Tensor Core Engine
//     DOWN/LM/SE/DONE)        ^                    ^                              |
//    -> tq[0..3]              | layer_act[2] (21K) | SMEM B-operand               | TMEM D-Ring
//        |                    | lm_act[2]    ( 3K) |                              | (2 x 16 cols: 96..127)
//        |                    |                    |                              v
//        |                 [ENGINE 4: W15] <------------------------------ [ENGINE 5: W8..11]
//        +---------------> cl=2 Coop Loader & LN                           Deferred-LN Epilogues:
//         (W14 & W15        CTA0: chunks 0..4 + LM                          LM argmax+logits, QKV,
//          share step       CTA1: ln1/ln2 + 5..6 + Final LN                 FC gelu_new, O/DOWN res+
//          loop & parity)   VIMNMX3 polls + STAS.128 mcast                  bias+LN+PP, 4w/12w MHA,
//                           MUFU.RSQ 1-pass LayerNorm                       Cold F8C12 Embed Decode
//                                                                                    |
//                                                                                    v
//                                                                         ActState + KV Cache (per die)
//
// ---------------------------------------------------------------------------------------------------------------------
// F=8 "FAKE-M" tcgen05 TS GEOMETRY & F8C12 LOSSLESS LM-ONLY CODEC
// ---------------------------------------------------------------------------------------------------------------------
//   Blackwell tcgen05.mma (kIdesc = 0x08020490: M=128, N=8, K=16, BF16->FP32) has hardware min N=8. Folding F=8
//   K-stripes (j=0..7) into BOTH M and N fills 100% of N=8 while giving fine 16-row/CTA load balancing:
//     - Matrix A (TMEM, M=128, K=16) = WEIGHTS (16 rows x 768 K = 24 KiB BF16 / 18 KiB F8C12, 6 full waves):
//         tmem_lane = 32*q + 4*j + r4; HBM [6(wave), 4(q), 8(j), 4(r4), 2(half), 8(e)].
//     - F8C12 Tile Layout (0x4800 B = 18 KiB, 25% smaller than BF16):
//         +0x0000..+0x0fff : Block 0 low bytes (4 KiB)   | +0x1000..+0x17ff : Block 0 nibbles (2 KiB)
//         +0x1800..+0x27ff : Block 1 low bytes (4 KiB)   | +0x2800..+0x2fff : Block 1 nibbles (2 KiB)
//         +0x3000..+0x3fff : Block 2 low bytes (4 KiB)   | +0x4000..+0x47ff : Block 2 nibbles (2 KiB)
//         Decode per 4 bytes: hi = ((nib & 0x87878787) + hb4), then PRMT 0x5140/0x7362 interleaves {hi,lo} -> BF16!
//         Out-of-range exponents go to esc_pool (32b/entry); hyb_lm_patch_escapes_cold patches TMEM with UBMSK.W
//         dirty-mask tracking so consecutive independent columns skip FENCE.VIEW.ASYNC.T completely.
//     - Matrix B (SMEM, K=16, N=8)   = ACTIVATIONS (768 BF16 = 0x600 B, SBO=8, LBO=8, no swizzle).
//     - Matrix D (TMEM, 128x8, FP32) = ACCUMULATORS (diag d[tmem_lane, j]; LDTM.x8 -> 3x FSEL -> SHFL.BFLY(4,2,1)).
//
// ---------------------------------------------------------------------------------------------------------------------
// 3-TIER ZERO-DRAM WEIGHT RESIDENCY HIERARCHY (ALL 12 LAYERS, STATIC my_rank OWNERSHIP)
// ---------------------------------------------------------------------------------------------------------------------
//   With >=18 layer stages/SM across 72..76 SMs/die, static my_rank partitioning keeps 100% of L0..L11 out of DRAM:
//     - Tier 0 (ord  0.. 7): TMEM-pinned  (192 KiB/SM) at static tmem[128 + ord*48]; step>=1 skips W0..7 completely.
//     - Tier 1 (ord  8..15): SMEM-pinned  (192 KiB/SM) at smem[0x8000 + (ord-8)*0x6000]; 12x conflict-free LDS.128.
//     - Tier 2 (ord >=  16): Persisting L2 (<=54.75 MiB/die) via desc[UR42] L2::evict_last + Die 1 Mirror-Pin APW.
//     - LM head (lossless F8C12, outside APW): desc[UR44] L2::evict_first streams LM (-21.5% DRAM vs bf16!).
//     - mode bits: bit0 = disable TMEM pin, bit1 = disable SMEM pin (mode=3 -> pure L2-only ablation).
//
// ---------------------------------------------------------------------------------------------------------------------
// 4-LEVEL SYNCHRONIZATION HIERARCHY (INTRA-CTA / INTRA-CLUSTER / INTRA-DIE / CROSS-DIE)
// ---------------------------------------------------------------------------------------------------------------------
//   1. Intra-CTA (51 SMEM mbarriers, ZERO BAR.SYNC inside the decode loop):
//        a_full/empty[2] (W0..7<->W12), d_full/empty[2] (W12<->W8..11), tq_full/empty[4] (W14<->W0..12),
//        layer/lm_free[2] (W12->W15 via UTCBAR), act_full[2][7] & lm_act_full[2] (W15->W12),
//        ln_st_ready[2][2] & ln_st_lm_rdy[2] (W15->W8..11), w811_bar (4w), w011_bar (12w), w07_bar (step-0 smem_pin).
//   2. Intra-Cluster (cluster=[2,1,1]; peer DSMEM mask UR13 = (ctarank ^ 1) << 24):
//        - Setup/Teardown: UCGABAR_ARV + UCGABAR_WAIT + CCTL.IVALL; CTA 0 sends my_rank1 via STAS.128 + mbar[50].
//        - Ring recycling: cl_lfree[2] (+0x170, exp=2) & cl_lmfree[2] (+0x180, exp=2) ensure both peers freed slot.
//        - Activation mcast: CTA 0 loads chunks 0..4/LM, CTA 1 computes ln1/ln2/final stats + chunks 5..6 via STAS.
//   3. Intra-Die (72..76 CTAs/die, lock-free sentinels + GPU atomics):
//        - Producers canonicalize +0.0 -> -0.0 (0x8000 / 0x80000000) so +0.0 means "unwritten"; W15 polls VIMNMX3.
//        - Setup rank claim: ATOMG.E.ADD (+0x080). Amortized ActSet reuse: REDG.E.ADD step_zero_arr (+0x200).
//        - Split-K MHA: sp>0 publishes attn_part (+0x2a000); sp==0 polls via VIMNMX3, merges, and self-zeros slot.
//   4. Cross-Die (2-Die PP across 1x B200's two on-package dies, Die 0 <-> Die 1):
//        - L5 DOWN (Die 0) -> Die 1 global h_buf[0] + h_scaled[0] + ln_part[0]; L11 DOWN (Die 1) -> BOTH dies LM.
//        - End-of-step symmetric argmax: last CTA/die exchanges 64b (val,~tok) via ATOMG.E.MAX (ZERO MEMBAR) ->
//          owning die decodes wte[tok] via cold F8C12 + escapes into mha_merge (+0x0800), adds wpe, writes ActSet.
//
// ---------------------------------------------------------------------------------------------------------------------
// MEMORY & REGISTER CONTRACTS (BYTE-EXACT TO THE SASS BELOW)
// ---------------------------------------------------------------------------------------------------------------------
//   Global Invariant Registers (hoisted in SETUP, live across ALL engines):
//     UR0..7  = {n_steps, warp_disp, mode, max_ctx, half_l, lm_tiles16, die_sms, my_total_layer_stages-1}
//     UR8:9   = act_peer (rw[side^1])                     UR10:11 = act_own (rw[side])
//     UR12    = cluster rank (0/1; W12 overwrites w/ gdesc) UR16  = CTA SMEM base (1024B-aligned)
//     UR17    = warp id (0..15)                           UR24    = side (die 0 or 1)
//     UR25    = cluster-paired my_rank ((cid<<1)|rank)    UR42:43 = l2_evict_last  {0, 0x14f00000}
//     UR44:45 = l2_evict_first {0, 0x12f00000}            R16=tid (0..511), R17=lane (0..31), P4=(lane==0)
//   Extra W0..7 Persistent F8C12 Regs:
//     R10:11  = lm_own + lane128*16 (nib ptr)             R14:15  = lm_own + lane128*32 (low ptr)
//     R18:19  = em_own + q*8 (LM meta ptr)                R122:123= esc_pool_own (em_own + lm_tiles16*32)
//
//   Kernel ABI (c[0x0], 20 params, sm_100a):
//     0x380:w0  0x388:w1  0x390:lm0  0x398:lm1  0x3a0:aux  0x3a8:aux_offs  0x3b0:rw0  0x3b8:rw1
//     0x3c0:sm_side  0x3c8:logits_out  0x3d0:out_tokens  0x3d8:half_l  0x3dc:lm_tiles16  0x3e0:max_ctx
//     0x3e4:pos  0x3e8:token_id  0x3ec:num_steps  0x3f0:mode  0x3f8:em0  0x400:em1
//
//   Dynamic SMEM (229,376 B = 0x38000 = 224 KiB <= 232,448 B opt-in max, base UR16):
//     0x0000..0x0197 : hardware mbarriers [0..50] (MkConst124M.mbar_init[64]):
//                        [ 0.. 1] a_full[2] (exp=4)   [ 2.. 3] a_empty[2] (exp=1,ph1) [ 4.. 5] d_full[2] (exp=1)
//                        [ 6.. 7] d_empty[2](exp=4,1) [ 8..11] tq_full[4] (exp=1)     [12..15] tq_empty[4](exp=13,ph1)
//                        [16] w811_bar (exp=4)        [17] w011_bar (exp=12,+0x088)   [19..20] layer_free[2](exp=1,1)
//                        [21..22] lm_free[2](exp=1,1) [23..24] lm_act_full[2](exp=1)  [25..38] act_full[2][7](exp=1)
//                        [39..42] ln_st_ready[2][2]   [43..44] ln_st_lm_rdy[2]        [45] w07_bar (exp=8,+0x168)
//                        [46..47] cl_lfree[2](exp=2)  [48..49] cl_lmfree[2](exp=2)    [50] cl_init_bar (exp=1,+0x190)
//     0x0400..0x043f : tq[4] (4 x 16B TaskDesc)        0x0440..0x048b : aux_offs cache (19 x u32)
//     0x0500..0x067f : q/k_cur/v_cur SMEM (3 x 128 B)  0x0680..0x06bf : h_local[4] (internal SMEM residuals)
//     0x0700..0x077f : w07_save[8] (8 x 16B)           0x0780..0x078f : CTA scalars {die_sms,rank,n_steps,half_l}
//     0x0790..0x07cf : ln_st_smem[6] (6 x 8B)          0x07c0..0x07ef : teardown tmp / ln_red_smem[4]
//     0x0800..0x14bf : mha_merge[12] (reused as F8C12 embed scratch at STEP_END!)
//     0x1600..0x21ff : lm_act[2] (2 x 0x600 = 3,072 B) 0x2200..0x75ff : layer_act[2] (2 x 0x2a00)
//     0x8000..0x37fff: smem_pin[0..7] (8 x 0x6000 = 192 KiB static weight cache)
//
//   TMEM (128 lanes x 512 cols = 256 KiB, taddr == 0 invariant):
//     cols   0.. 95 : dyn A-ring (2 x 48 cols)         cols  96..127 : D-ring (2 x 16 cols, FP32)
//     cols 128..511 : TMEM-pinned layers (8 x 48 cols = 192 KiB/SM, static across all steps!)
//
//   Global ActState per die (UR10:11 = rw_own, UR8:9 = rw_peer):
//     +0x0080 cid_alloc | +0x0100 all_done | +0x0180 td_arr | +0x01c0 td_arr2 | +0x0200..0x05ff step_zero_arr[256]
//     +0x0680 argmax_peer[2] | +0x0700 die_best[2] | +0x0780 argmax_arr[2] | +0x0800 both_dies[2]
//     +0x1000 ActSet[step & 1] (stride 0x30000 = 192 KiB):
//       +0x00000 argmax_done | +0x00100 ln_part[13][64] (stride 0x200) | +0x02000 h_buf[13][768] (F32, stride 0x1000)
//       +0x0f000 h_scaled[13][768] (BF16, stride 0x800) | +0x16000 qkv_out[6][2304] (stride 0x1400)
//       +0x1e000 attn_out[6][768] (stride 0x800) | +0x21000 mlp_act[6][3072] (stride 0x1800)
//       +0x2a000 attn_part[12][4] (stride 0x440/head, 0x110/split)
//     +0x61000 KV cache [half_l, 12, 2(K,V), max_ctx, 64] BF16 (stride_pos = 128 B)
//
// ---------------------------------------------------------------------------------------------------------------------
// 10 KEY ARCHITECTURAL TRICKS (CROSS-REFERENCED IN THE CODE BELOW)
// ---------------------------------------------------------------------------------------------------------------------
//   1. Selective LM-Only F8C12 [COLD]: Compresses only the streaming LM head (~12.0 bpw, -21.5% DRAM) while keeping
//      all 12 Zero-DRAM layers in pure uncompressed BF16 (diff=0.0 vs bf16).
//   2. Cold-Relocated I-Cache Split [COLD]: F8C12 unpacker, escape patcher, and F8C12 embed decoder live after EXIT
//      so the hot BF16 layer loops stay tightly packed inside I-cache.
//   3. Cross-Iter SW-Pipelined F8C12 Unpacker [hyb_w07_lm_batch]: Ping-pongs R80..95 / R96..111, overlaps next tile's
//      block-0/1/2 + em0 LDG.E.256/128/64 with current PRMT unpack and STTM.x16!
//   4. UBMSK.W Dirty-Mask Escape Patcher [hyb_lm_patch_escapes_cold]: Tracks touched TMEM columns in two 32b masks
//      (UR48/UR49) and emits FENCE.VIEW.ASYNC.T only on column collisions (zero skipped escapes, clean R2:3 addr).
//   5. 3-Tier Zero-DRAM Layer Residency [ENGINE 1]: TMEM (0..7) + SMEM (8..15) + persisting L2 (>=16) + Die 1 Mirror
//      Pin keep L0..L11 out of DRAM without TMA or W13.
//   6. Uniform K=768 6-Wave F=8 tcgen05 [ENGINE 2]: Zero padding, zero half-waves, 100% UR descriptor loop, and
//      step>=1 TMEM-pin bypasses a_full/a_empty completely.
//   7. attn48 QKV Rotation & Static W14 FSM [ENGINE 3]: Eliminates ATOMG tile queues; SMs 0..11 finish 1 Q tile
//      and enter MHA immediately while remaining SMs stream K/V/Q waves.
//   8. cl=2 Cooperative W15 + STAS.128 Multicast [ENGINE 4]: CTA 0 loads chunks 0..4/LM, CTA 1 computes 1-pass LN
//      stats + chunks 5..6; VIMNMX3 checks 8 BF16s in 3 insns with zero flag RTT.
//   9. 4-Token Pipelined 4w/12w Split-K MHA [MHA]: 16-strided tiling, fast 2-tok skip for c32, W11 zero-barrier
//      deferred K_cur/V_cur overlap, and lock-free VIMNMX3 Split-K reduction with self-zeroing.
//  10. Cold F8C12 Embed + Amortized ActSet Zeroing [STEP_END]: Reuses idle mha_merge (+0x0800) to decode wte[tok]
//      + patch row escapes while overlapping wpe + ln_1_w[0] loads; W8..11 zeroes prev ActSet behind KIND_LM.
// =====================================================================================================================
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1000 && __CUDA_ARCH__ != 1030
#error "gpt2_124m_lm_f8_mk requires sm_100a/sm_103a (B200/B300); sm_120a lacks tcgen05/TMEM."
#endif
using bf16 = __nv_bfloat16;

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

constexpr MkConst124M make_mk_const_124m_lm_f8() {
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

__constant__ MkConst124M k_124m_lm_f8 = make_mk_const_124m_lm_f8();

extern "C" __global__ void __launch_bounds__(512, 1)
gpt2_124m_lm_f8_mk(
    const bf16* __restrict__ w0,
    const bf16* __restrict__ w1,
    const bf16* __restrict__ lm0,
    const bf16* __restrict__ lm1,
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
    uint32_t mode,
    const uint32_t* __restrict__ em0,
    const uint32_t* __restrict__ em1) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint32_t sm_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("" : "+r"(sm_base) :: "memory");
  __sass__(in(sm = sm_base), force) {
    // =================================================================================================================
    // SETUP: SM/Die Identity, TMEM 512-col Alloc, Mbarrier Init, aux_offs Cache & 5-Engine Dispatch (W13 exits)
    // =================================================================================================================
    R2UR UR16, $sm                                      // CTA SMEM base
    S2UR UR12, SR_CgaCtaId                              // UR12 = cluster rank (0 or 1)
    S2R R16, SR_TID.X                                   // tid (0..511)
    LOP3.LUT R17, R16, 0x1f, RZ, 0xc0, !PT              // lane (0..31)
    SHF.R.U32.HI R18, RZ, 0x5, R16                      // warp (0..15)
    R2UR UR17, R18                                      // uniform warp id
    ISETP.EQ.U32.AND P4, PT, R17, RZ, PT                // P4 = (lane == 0)
    S2R R22, SR_VIRTUALSMID                             // hardware SM id
    LDCU.64 UR22, c[0x0][0x3c0]                         // sm_side ptr
    LDG.E.U8.CONSTANT R22, [R22.U32+UR22]               // sm_side[smid]
    R2UR UR25, R22                                      // uniform sm_entry
    USHF.R.U32.HI UR24, URZ, 0x7, UR25                  // UR24 = side (0 or 1)
    ULOP3.LUT UR25, UR25, 0x7f, URZ, 0xc0, !UPT         // UR25 = my_rank
    USHF.L.U32 UR30, UR24, 0x3, URZ                     // side * 8
    LDCU.64 UR4, c[0x0][0x3d8]                          // {UR4=half_l, UR5=lm_tiles16}
    LDCU UR3, c[0x0][0x3e0]                             // UR3 = max_ctx
    LDCU UR0, c[0x0][0x3ec]                             // UR0 = num_steps
    LDCU UR2, c[0x0][0x3f0]                             // UR2 = mode (bit0=no_tmem_pin, bit1=no_smem_pin)
    LDCU.64 UR34, c[0x0][UR30+0x3b0]                    // rw_own = rw[side]
    ULOP3.LUT UR30, UR30, 0x8, URZ, 0x3c, !UPT          // (side ^ 1) * 8
    UIADD3.64 UR10, UPT, UPT, UR34, 0x0, URZ            // UR10:11 = act_own
    LDCU.64 UR32, c[0x0][UR30+0x3b0]                    // rw_peer = rw[side ^ 1]
    UIADD3.64 UR8, UPT, UPT, UR32, 0x0, URZ             // UR8:9 = act_peer
    UISETP.EQ.U32.AND UP0, UPT, UR17, 0xc, UPT          // W12?
    UISETP.NE.U32.AND UP1, UPT, UR17, URZ, UPT          // !W0?
    BRA.U UP0, pp_setup_w12_tmem                        // W12: alloc 512 TMEM cols
    BRA.U UP1, pp_setup_init_mbar                       // W1..11,13..15 -> mbar init

    // W0 counts die_sms, caches aux_offs[0..18] in SMEM +0x440, writes CTA scalars at +0x780.
    MOV R28, RZ                                         // die_sms = 0
    UIADD3 UR30, UPT, UPT, UR22, 0x100, URZ             // UR30 = UR22 + 0x100
    pp_setup_cnt_loop:
    LDG.E.U8.CONSTANT R26, [R17.U32+UR22]               // load sm_side[off + lane]
    SHF.R.U32.HI R27, RZ, 0x7, R26                      // entry die bit = sm_side >> 7
    UIADD3.64 UR22, UPT, UPT, UR22, 0x20, URZ           // advance sm_side ptr +32 B
    UISETP.NE.U32.AND UP0, UPT, UR22, UR30, UPT         // more 32-SM chunks left?
    ISETP.NE.U32.AND P0, PT, R26, 0xff, PT              // valid SM slot (!= 0xff)?
    ISETP.EQ.U32.AND P0, PT, R27, UR24, P0              // belongs to my die (side)?
    VOTE.ANY R26, PT, P0                                // ballot mask of matching SMs
    POPC R26, R26                                       // count matching SMs in chunk
    IADD3 R28, R28, R26, RZ                             // die_sms += chunk_count
    BRA.U UP0, pp_setup_cnt_loop                        // loop over all 256 SM entries
    LDCU.64 UR28, c[0x0][0x3a8]                         // aux_offs ptr
    ISETP.LT.U32.AND P0, PT, R17, 0x13, PT              // lanes 0..18 cache aux_offs
    @P0 SHF.L.U32 R27, R17, 0x2, RZ                     // aux_offs byte offset = lane*4
    @P0 LDG.E.CONSTANT R26, [R27.U32+UR28]              // load aux_offs[lane]
    @P0 STS [R27+UR16+0x440], R26                       // cache in SMEM +0x440..+0x48b
    UISETP.EQ.U32.AND UP0, UPT, UR0, URZ, UPT           // num_steps == 0?
    @UP0 UMOV UR0, 0x1                                  // clamp n_steps >= 1
    UISETP.NE.U32.AND UP0, UPT, UR12, URZ, UPT          // ctarank != 0 skips cid claim
    BRA.U UP0, pp_setup_init_mbar                       // CTA 1 skips cid claim
    MOV R25, 0x1                                        // atomic increment = 1
    @P4 ATOMG.E.ADD.STRONG.GPU PT, R29, [RZ.U32+UR10+0x080], R25  // claim cluster id
    SHFL.IDX PT, R29, R29, RZ, 0x1f                     // broadcast cid across W0
    SHF.L.U32 R29, R29, 0x1, RZ                         // my_rank = cid << 1
    MOV R30, UR0                                        // pack n_steps into R30
    MOV R31, UR4                                        // pack half_l into R31
    @P4 STS.128 [UR16+0x780], R28                       // {die_sms, my_rank0, n_steps, half_l}
    BRA.U pp_setup_init_mbar                            // join mbarrier init barrier

    pp_setup_w12_tmem:
    UMOV UR22, 0x10                                     // 16 x 32 = 512 TMEM cols
    pp_setup_tmem_retry:
    DEPBAR.LE SB0, 0x36                                 // drain prior scoreboard ops
    UTCATOMSWS.FIND_AND_SET.ALIGN UP1, UR20, UR22       // claim all 512 cols (taddr == 0)
    BRA.U UP1, pp_setup_tmem_ok                         // TMEM pool claimed (taddr==0)
    NANOSLEEP 0x64                                      // backoff 100 ns before retry
    BRA.U pp_setup_tmem_retry                           // retry TMEM pool alloc
    pp_setup_tmem_ok:
    LDC.64 R22, c[0x3][0x230]                           // {0xffff, 0x1}
    @P4 ATOMS.OR RZ, [UR16-0x3ac], R22                  // mark 16 TMEM chunks used
    @P4 ATOMS.OR RZ, [UR16-0x3a8], R23                  // set TMEM owner bit
    UVIRTCOUNT.DEALLOC.SMPOOL 0x80                      // release alloc permit
    @P4 STS.U8 [UR16-0x3a4], R23                        // record alloc complete flag

    pp_setup_init_mbar:
    ISETP.LT.U32.AND P0, PT, R16, 0x33, PT              // init mbarriers [0..50]
    SHF.L.U32 R22, R16, 0x3, RZ                         // mbar byte off = tid * 8
    @P0 LDC.64 R24, c[0x3][R22]                         // load pre-encoded mbar word
    @P0 STS.64 [R22+UR16], R24                          // store mbar[tid] at SMEM+tid*8
    FENCE.VIEW.ASYNC.S                                  // order STS before async/mbar
    SYNCS.CCTL.IVALL                                    // invalidate mbarrier cache
    BAR.SYNC 0x0                                        // CTA-wide mbarrier init sync
    UCGABAR_ARV                                         // cluster barrier arrive
    UCGABAR_WAIT                                        // wait peer CTA mbarriers live
    CCTL.IVALL                                          // flush cluster SMEM view
    // CTA 0 sends {die_sms, (cid<<1)|1, n_steps, half_l} to CTA 1 +0x780 / mbar[50] (+0x190)
    UISETP.NE.U32.AND UP0, UPT, UR12, URZ, UPT          // cluster rank != 0?
    BRA.U UP0, pp_setup_c1_wait_cid                     // CTA 1 waits for cid msg
    UISETP.NE.U32.AND UP0, UPT, UR17, URZ, UPT          // warp != 0?
    BRA.U UP0, pp_setup_cid_ready                       // W1..15 skip STAS send
    LDS.128 R28, [UR16+0x780]                           // load CTA0 scalars R28..31
    LOP3.LUT R29, R29, 0x1, RZ, 0xfc, !PT               // my_rank1 = (cid << 1) | 1
    ULOP3.LUT UR31, UR16, 0x00ffffff, URZ, 0xc0, !UPT   // strip rank bit 24
    UIADD3 UR31, UPT, UPT, UR31, 0x01000000, URZ        // peer rank-1 SMEM base
    UIADD3 UR32, UPT, UPT, UR31, 0x780, URZ             // peer +0x780 scalar addr
    MOV R26, UR32                                       // R26 = peer scalar DSMEM addr
    UIADD3 UR32, UPT, UPT, UR31, 0x190, URZ             // peer cl_init_bar addr
    MOV R27, UR32                                       // R27 = peer mbar[50] addr
    MOV R25, 0x10                                       // expect_tx = 16 B
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R27+URZ], R25     // peer expect_tx 16B
    @P4 STAS.128 [R26.64], R28                          // mcast scalars -> CTA 1 +0x780
    BRA.U pp_setup_cid_ready                            // enter shared scalar load
    pp_setup_c1_wait_cid:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x190], RZ // poll cl_init_bar
    @!P0 BRA.U.ANY pp_setup_c1_wait_cid                 // spin until CTA 0 arrives
    pp_setup_cid_ready:
    // Load persistent scalars & cache policies into URs shared across all engines.
    LDCU.64 UR42, c[0x3][0x228]                         // UR42:43 = l2_evict_last  {0, 0x14f00000}
    LDCU.64 UR44, c[0x3][0x220]                         // UR44:45 = l2_evict_first {0, 0x12f00000}
    LDS.128 R28, [UR16+0x780]                           // {die_sms, my_rank, n_steps, half_l}
    R2UR UR6, R28                                       // UR6 = die_sms
    R2UR UR25, R29                                      // UR25 = cluster-paired my_rank
    R2UR UR0, R30                                       // UR0 = n_steps (>= 1)
    // Compute UR7 = my_total_layer_stages - 1 for Die 1 Mirror Pin (attn48 schedule).
    UMOV UR30, URZ                                      // stage_cnt_per_layer = 0
    UISETP.GE.U32.AND UP1, UPT, UR25, 0x30, UPT         // r >= 48?
    UIADD3 UR31, UPT, UPT, UR25, -0x30, URZ             // r - 48
    UIADD3 UR32, UPT, UPT, UR6, -0x30, URZ              // S - 48
    @!UP1 UIADD3 UR31, UPT, UPT, UR25, UR32, URZ        // t0 = (r>=48) ? (r-48) : (r + S - 48)
    UISETP.LT.U32.AND UP0, UPT, UR31, 0x90, UPT         // QKV wave 0: t0 < 144
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ          // count stage for this SM
    UISETP.GE.U32.AND UP1, UPT, UR31, 0xc, UPT          // UP1 = !is_attn (t0 >= 12)
    UIADD3 UR32, UPT, UPT, UR6, -0xc, URZ               // qkv_stride = S - 12
    UIADD3 UR31, UPT, UPT, UR31, UR32, URZ              // t0 + (S - 12)
    UISETP.LT.U32.AND UP0, UPT, UR31, 0x90, UP1         // QKV wave 1 (non-ATTN only!)
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ          // count stage for this SM
    UIADD3 UR31, UPT, UPT, UR31, UR32, URZ              // t0 + 2*(S - 12)
    UISETP.LT.U32.AND UP0, UPT, UR31, 0x90, UP1         // QKV wave 2 (non-ATTN only!)
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ          // count stage for this SM
    UISETP.LT.U32.AND UP0, UPT, UR25, 0xc0, UPT         // FC wave 0: r < 192
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ          // count stage for this SM
    UIADD3 UR31, UPT, UPT, UR25, UR6, URZ               // r + S
    UISETP.LT.U32.AND UP0, UPT, UR31, 0xc0, UPT         // FC wave 1: r + S < 192
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ          // count stage for this SM
    UIADD3 UR31, UPT, UPT, UR31, UR6, URZ               // r + 2*S
    UISETP.LT.U32.AND UP0, UPT, UR31, 0xc0, UPT         // FC wave 2: r + 2*S < 192
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ          // count stage for this SM
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x30, UPT         // O (+1) + DOWN (+4) iff r < 48
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x5, URZ          // UR30 = UR30 + 0x5
    UIMAD UR7, UR30, UR4, -0x1                          // UR7 = my_total_layer_stages - 1
    LDCU.U8 UR1, c[0x3][UR17+0x260]                     // warp_dispatch[warp]
    ULOP3.LUT UP0, URZ, UR1, 0x2, URZ, 0xc0, !UPT       // W8..11
    ULOP3.LUT UP1, URZ, UR1, 0x4, URZ, 0xc0, !UPT       // W12
    ULOP3.LUT UP2, URZ, UR1, 0x8, URZ, 0xc0, !UPT       // W13 (unused -> exit!)
    ULOP3.LUT UP3, URZ, UR1, 0x10, URZ, 0xc0, !UPT      // W14
    ULOP3.LUT UP4, URZ, UR1, 0x20, URZ, 0xc0, !UPT      // W15
    UMOV UR19, URZ                                      // tq_seq = 0 (W0..7, W8..11, W12, W14)
    BRA.U UP0, pp_eng_w811                              // dispatch W8..11 -> Engine 5
    BRA.U UP1, pp_eng_w12                               // dispatch W12 -> Engine 2
    BRA.U UP2, pp_w13_exit                              // dispatch W13 -> teardown
    BRA.U UP3, pp_eng_w14                               // dispatch W14 -> Engine 3
    BRA.U UP4, pp_eng_w15                               // dispatch W15 -> Engine 4
    BRA.U pp_eng_w07                                    // dispatch W0..7 -> Engine 1

    pp_w13_exit:
    BRA.U pp_teardown                                   // W13 waits at final BAR.SYNC in teardown!

    // =================================================================================================================
    // ENGINE 1: [W0..7] 3-Tier Zero-DRAM BF16 Weight Feeder (TMEM 0..7, SMEM 8..15, L2 >=16, LM evict_first)
    //   Persistent URs: UR18=q (0..3), UR20=w_set (0=W0..3, 1=W4..7), UR26=dyn_idx (monotonic), UR27=ord (per-step)
    //                   UR12:13=layers_own_lane, UR14:15=lm_own_lane
    // =================================================================================================================
    pp_eng_w07:
    ULOP3.LUT UR18, UR17, 0x3, URZ, 0xc0, !UPT          // q = warp & 3
    USHF.R.U32.HI UR20, URZ, 0x2, UR17                  // my_set = (warp >> 2) & 1 (0=W0..3, 1=W4..7)
    ISETP.EQ.U32.AND P5, PT, RZ, UR18, P4               // P5 = (q == 0 && lane == 0)
    USHF.L.U32 UR30, UR24, 0x3, URZ                     // side * 8 (hoisted ahead of LDCU!)
    USHF.L.U32 UR34, UR18, 0x5, URZ                     // q * 32
    IADD3 R20, R17, UR34, RZ                            // lane128 = q * 32 + lane (0..127)
    SHF.L.U32 R21, R20, 0x4, RZ                         // smem_pin_lane_off = lane128 * 16 (0..2032 B)
    SHF.L.U32 R20, R20, 0x5, RZ                         // w_lane_off = lane128 * 32 (0..4064 B)
    LDCU.64 UR32, c[0x0][UR30+0x380]                    // w_layers_own = w[side] (DualDieContigBuffer!)
    LDCU.64 UR34, c[0x0][UR30+0x390]                    // lm_own = lm[side] (F8C12 DieBuffer, outside APW!)
    LDCU.64 UR36, c[0x0][UR30+0x3f8]                    // em_own = em[side] (LM-only meta + esc_pool)
    IADD3 R12, P0, PT, R20, UR32, RZ                    // w_layers_own+off lo
    IADD3.X R13, PT, PT, RZ, UR33, RZ, P0, !PT          // R12:13 = w_layers_own + lane128 * 32
    IADD3 R14, P0, PT, R20, UR34, RZ                    // lm_own+off lo
    IADD3.X R15, PT, PT, RZ, UR35, RZ, P0, !PT          // R14:15 = lm_own + lane128 * 32 (low)
    IADD3 R10, P0, PT, R21, UR34, RZ                    // lm_own nib+off lo
    IADD3.X R11, PT, PT, RZ, UR35, RZ, P0, !PT          // R10:11 = lm_own + lane128 * 16 (nib)
    MOV R20, R21                                        // R20 = smem_pin_lane_off (persistent!)
    USHF.L.U32 UR34, UR18, 0x3, URZ                     // q * 8
    MOV R18, UR34                                       // q * 8 B -> R18
    IADD3 R18, P0, PT, R18, UR36, RZ                    // em_own+q*8 lo
    IADD3.X R19, PT, PT, RZ, UR37, RZ, P0, !PT          // R18:19 = em_own + q * 8 (LM meta)
    UIMAD.WIDE.U32 UR34, UR5, 0x20, UR36                // esc_pool_own = em_own + lm_tiles16 * 32
    MOV R122, UR34                                      // esc_pool_own lo -> R122
    MOV R123, UR35                                      // esc_pool_own hi -> R123
    UMOV UR26, URZ                                      // dyn_idx = 0 (monotonic across ALL steps!)
    UMOV UR27, URZ                                      // ord = 0 (resets to 0 on STEP_END!)
    UMOV UR28, URZ                                      // w011_bar_phase = 0 (12w MHA)
    // Fall straight into shared tq dequeue!

    // Shared tq[4] dequeue for W0..7 (0), W8..11 (2), W12 (4)
    // -----------------------------------------------------------------------------------------------------------------
    // SHARED TASK DEQUEUE: tq[4] ring consumer for W0..7 (0), W8..11 (2), W12 (4) -> unpack TaskDesc into URs
    // -----------------------------------------------------------------------------------------------------------------
    pp_tq_dequeue:
    ULOP3.LUT UR38, UR19, 0x3, URZ, 0xc0, !UPT          // tq_slot = tq_seq & 3
    USHF.R.U32.HI UR39, URZ, 0x2, UR19                  // tq_lap = tq_seq >> 2
    ULEA UR38, UR38, UR16, 0x3                          // UR38 = &tq_full[slot] (+0x40)
    USHF.L.U32 UR39, UR39, 0x1f, URZ                    // expect_phase = lap << 31
    MOV R28, UR39                                       // tq_full expect_phase -> R28
    pp_wait_tq_full:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR38+0x40], R28 // poll tq_full[slot]
    @!P0 BRA.U.ANY pp_wait_tq_full                      // spin until W14 publishes task
    ULOP3.LUT UR50, UR19, 0x3, URZ, 0xc0, !UPT          // tq_slot = tq_seq & 3
    ULEA UR50, UR50, UR16, 0x4                          // &tq[slot] (+0x400, 16B stride)
    LDS.128 R28, [UR50+0x400]                           // {w0=kind|(step<<8)|(l<<24), w1=tile|(st<<16), w2=fl, w3=off}
    R2UR UR47, R28                                      // UR47 = td.w0 (kind|step|layer)
    R2UR UR49, R29                                      // UR49 = td.w1 (tile|stages)
    R2UR UR51, R30                                      // UR51 = td.w2 (flags/n_splits)
    R2UR UR55, R31                                      // UR55 = td.w3 (w_off_256)
    UIADD3 UR19, UPT, UPT, UR19, 0x1, URZ               // ++tq_seq
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR38+0x60], RZ   // tq_empty[slot] (+0x60)
    // Unpack td fields: UR47=kind, UR52=step, UR48=local_layer, UR49=tile_idx, UR50=stages, UR51=flags, UR55=w_off
    USHF.R.U32.HI UR52, URZ, 0x8, UR47                  // UR52 = UR47 >> 8
    ULOP3.LUT UR52, UR52, 0xffff, URZ, 0xc0, !UPT       // UR52 = step
    USHF.R.U32.HI UR48, URZ, 0x18, UR47                 // UR48 = local_layer (0..half_l-1)
    ULOP3.LUT UR47, UR47, 0xff, URZ, 0xc0, !UPT         // UR47 = kind
    USHF.R.U32.HI UR50, URZ, 0x10, UR49                 // UR50 = stages (1 or 4)
    ULOP3.LUT UR49, UR49, 0xffff, URZ, 0xc0, !UPT       // UR49 = tile_idx
    LDCU.U8 UR46, c[0x3][UR17+0x260]                    // reload warp_dispatch[warp]
    UISETP.EQ.U32.AND UP1, UPT, UR46, 0x4, UPT          // W12?
    UISETP.EQ.U32.AND UP2, UPT, UR46, 0x2, UPT          // W8..11?
    BRA.U UP1, pp_w12_dispatch                          // W12 -> Engine 2 dispatch
    BRA.U UP2, pp_w811_dispatch                         // W8..11 -> Engine 5 dispatch

    // ---- W0..7 task dispatch ----
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x7, UPT          // KIND_DONE
    BRA.U UP0, pp_teardown                              // KIND_DONE -> teardown
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x6, UPT          // KIND_STEP_END
    BRA.U UP0, pp_w07_step_end                          // KIND_STEP_END -> sync/reset ord
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x1, UPT          // KIND_ATTN
    BRA.U UP0, pp_w07_check_attn12                      // KIND_ATTN -> check 12w join
    UISETP.NE.U32.AND UP3, UPT, UR47, 0x5, UPT          // UP3 = is_layer (kind != KIND_LM)
    BRA.U !UP3, hyb_w07_lm_batch                        // KIND_LM -> cold F8C12 LM
    UISETP.NE.U32.AND UP4, UPT, UR52, URZ, UPT          // UP4 = (step > 0)
    ULOP3.LUT UP5, URZ, UR2, 0x1, URZ, 0xc0, !UPT       // UP5 = disable_tmem_pin
    ULOP3.LUT UP6, URZ, UR2, 0x2, URZ, 0xc0, !UPT       // UP6 = disable_smem_pin
    MOV R22, R12                                        // w_layers_own lo (+lane off)
    MOV R23, R13                                        // w_layers_own hi
    MOV R24, UR55                                       // w_off_256 (in 256B units)
    IMAD.WIDE.U32 R22, R24, 0x100, R22                  // R22:23 = stage_ptr (w_off_256 * 256)
    UMOV UR31, UR50                                     // stages remaining (1 or 4)

    pp_w07_stage_loop:
    // Die 1 Mirror Pin: pin_idx = side==1 ? (my_total_m1 - ord) : ord (packs L2 stages into <=128 MiB APW).
    UISETP.NE.U32.AND UP0, UPT, UR24, URZ, UPT          // side == 1?
    UIADD3 UR29, UPT, UPT, UR7, -UR27, URZ              // Die 1 mirror: my_total_m1 - ord
    @!UP0 UMOV UR29, UR27                               // Die 0: ord
    // TMEM-pin check: is_layer && pin_idx < 8 && !disable_tmem_pin
    UISETP.LT.U32.AND UP0, UPT, UR29, 0x8, UP3          // UP0 = is_layer && pin_idx < 8
    UPLOP3.LUT UP0, UPT, UP0, !UP5, UPT, 0xc0, 0x0      // UP0 = use_tmem_pin
    UPLOP3.LUT UP1, UPT, UP0, UP4, UPT, 0xc0, 0x0       // UP1 = tmem_pin_hit (step > 0 -> SKIP completely!)
    BRA.U UP1, pp_w07_next_stage                        // skip load: TMEM-pinned hit
    // Dynamic stage: claim cur_dyn, advance dyn_idx for ALL W0..7 warps!
    UMOV UR35, UR26                                     // cur_dyn
    UIADD3 UR26, UPT, UPT, UR26, 0x1, URZ               // ++dyn_idx (matches W12!)
    ULOP3.LUT UR36, UR35, 0x1, URZ, 0xc0, !UPT          // owner_set = cur_dyn & 1
    UISETP.EQ.U32.AND UP1, UPT, UR36, UR20, UPT         // my_set == owner_set?
    BRA.U !UP1, pp_w07_next_stage                       // other warp-set owns dyn slot
    // Compute a_slot = my_set (0..1), a_lap = cur_dyn >> 1, tmem_col = pin ? (128+pin_idx*48) : (my_set*48)
    USHF.R.U32.HI UR37, URZ, 0x1, UR35                  // a_lap = cur_dyn >> 1
    UIMAD UR54, UR20, 0x30, URZ                         // dynamic tmem_col = my_set * 48
    UIMAD UR38, UR29, 0x30, URZ                         // pin_idx * 48 TMEM cols
    UIADD3 UR38, UPT, UPT, UR38, 0x80, URZ              // base TMEM col 128 + offset
    @UP0 UMOV UR54, UR38                                // static TMEM pin: 128 + pin_idx * 48
    ULEA UR34, UR20, UR16, 0x3                          // &a_full (+0x00), &a_empty (+0x10)
    // SMEM-pin check: is_layer && pin_idx in 8..15 && !disable_smem_pin
    UISETP.GE.U32.AND UP1, UPT, UR29, 0x8, UP3          // pin_idx >= 8 && layer?
    UISETP.LT.U32.AND UP1, UPT, UR29, 0x10, UP1         // pin_idx < 16?
    UPLOP3.LUT UP1, UPT, UP1, !UP6, UPT, 0xc0, 0x0      // UP1 = use_smem_pin
    UPLOP3.LUT UP2, UPT, UP1, UP4, UPT, 0xc0, 0x0       // UP2 = smem_pin_hit (step > 0 -> 12x LDS.128!)
    BRA.U UP2, pp_w07_load_smem_pin                     // step>0 SMEM-pin hit -> LDS
    // Global BF16 load (6x LDG.E.256 = 24 KiB): L2 evict_last for pin_idx>=16, evict_first for pins/LM!
    UISETP.GE.U32.AND UP2, UPT, UR29, 0x10, UP3         // UP2 = is_layer && pin_idx >= 16 (persisting L2!)
    // On ablation mode (bit0 or bit1 set), treat all layers as persisting L2!
    UPLOP3.LUT UP0, UPT, UP5, UP6, UPT, 0xfc, 0x0       // any pin disabled?
    UPLOP3.LUT UP2, UPT, UP2, UP0, UP3, 0xf8, 0x0       // is_layer && (pin_idx>=16 || any_disable_pin)
    BRA.U UP2, pp_w07_ldg_evict_last                    // Tier-2 L2::evict_last load
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R36, R32, desc[UR44][R22.64] {S4 W4 R- B0,1,2,3,4,5}  // w0 EFL2
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R44, R40, desc[UR44][R22.64+0x1000] {S4 W4 R- B-}  // w1 EFL2
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R52, R48, desc[UR44][R22.64+0x2000] {S4 W4 R- B-}  // w2 EFL2
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R60, R56, desc[UR44][R22.64+0x3000] {S4 W4 R- B-}  // w3 EFL2
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R68, R64, desc[UR44][R22.64+0x4000] {S4 W4 R- B-}  // w4 EFL2
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R76, R72, desc[UR44][R22.64+0x5000] {S1 W4 R- B-}  // w5 EFL2
    BRA.U pp_w07_ldg_done                               // skip ELL2 path
    pp_w07_ldg_evict_last:
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R36, R32, desc[UR42][R22.64] {S4 W4 R- B0,1,2,3,4,5}  // w0 ELL2
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R44, R40, desc[UR42][R22.64+0x1000] {S4 W4 R- B-}  // w1 ELL2
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R52, R48, desc[UR42][R22.64+0x2000] {S4 W4 R- B-}  // w2 ELL2
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R60, R56, desc[UR42][R22.64+0x3000] {S4 W4 R- B-}  // w3 ELL2
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R68, R64, desc[UR42][R22.64+0x4000] {S4 W4 R- B-}  // w4 ELL2
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R76, R72, desc[UR42][R22.64+0x5000] {S1 W4 R- B-}  // w5 ELL2
    pp_w07_ldg_done:
    // Step 0 SMEM-pin fill: store conflict-free [6 waves, 2 halves, 128 lanes, 16B] to smem_pin[pin_idx - 8]!
    BRA.U !UP1, pp_w07_wait_ae_prep                     // not SMEM-pin fill -> TMEM
    UIADD3 UR38, UPT, UPT, UR29, -0x8, URZ              // smem_pin slot (0..7)
    UIMAD UR38, UR38, 0x6000, UR16                      // SMEM base + slot*24 KiB
    UIADD3 UR38, UPT, UPT, UR38, 0x8000, URZ            // &smem_pin[pin_idx - 8]
    STS.128 [R20+UR38], R32 {S4 W- R5 B4}               // pin w0h0 -> SMEM
    STS.128 [R20+UR38+0x0800], R36 {S4 W- R5 B-}        // pin w0h1 -> SMEM
    STS.128 [R20+UR38+0x1000], R40 {S4 W- R5 B-}        // pin w1h0 -> SMEM
    STS.128 [R20+UR38+0x1800], R44 {S4 W- R5 B-}        // pin w1h1 -> SMEM
    STS.128 [R20+UR38+0x2000], R48 {S4 W- R5 B-}        // pin w2h0 -> SMEM
    STS.128 [R20+UR38+0x2800], R52 {S4 W- R5 B-}        // pin w2h1 -> SMEM
    STS.128 [R20+UR38+0x3000], R56 {S4 W- R5 B-}        // pin w3h0 -> SMEM
    STS.128 [R20+UR38+0x3800], R60 {S4 W- R5 B-}        // pin w3h1 -> SMEM
    STS.128 [R20+UR38+0x4000], R64 {S4 W- R5 B-}        // pin w4h0 -> SMEM
    STS.128 [R20+UR38+0x4800], R68 {S4 W- R5 B-}        // pin w4h1 -> SMEM
    STS.128 [R20+UR38+0x5000], R72 {S4 W- R5 B-}        // pin w5h0 -> SMEM
    STS.128 [R20+UR38+0x5800], R76 {S1 W- R5 B-}        // pin w5h1 -> SMEM
    BRA.U pp_w07_wait_ae_prep                           // proceed to a_empty & STTM

    pp_w07_load_smem_pin:
    // Step >= 1 SMEM-pin hit: 12x conflict-free LDS.128 -> ZERO L2/DRAM traffic!
    UIADD3 UR38, UPT, UPT, UR29, -0x8, URZ              // smem_pin slot (0..7)
    UIMAD UR38, UR38, 0x6000, UR16                      // SMEM base + slot*24 KiB
    UIADD3 UR38, UPT, UPT, UR38, 0x8000, URZ            // &smem_pin[pin_idx - 8]
    LDS.128 R32, [R20+UR38] {S2 W2 R- B0,1,2,3,4,5}     // pin w0h0 <- SMEM
    LDS.128 R36, [R20+UR38+0x0800] {S2 W2 R- B-}        // pin w0h1 <- SMEM
    LDS.128 R40, [R20+UR38+0x1000] {S2 W2 R- B-}        // pin w1h0 <- SMEM
    LDS.128 R44, [R20+UR38+0x1800] {S2 W2 R- B-}        // pin w1h1 <- SMEM
    LDS.128 R48, [R20+UR38+0x2000] {S2 W2 R- B-}        // pin w2h0 <- SMEM
    LDS.128 R52, [R20+UR38+0x2800] {S2 W2 R- B-}        // pin w2h1 <- SMEM
    LDS.128 R56, [R20+UR38+0x3000] {S2 W2 R- B-}        // pin w3h0 <- SMEM
    LDS.128 R60, [R20+UR38+0x3800] {S2 W2 R- B-}        // pin w3h1 <- SMEM
    LDS.128 R64, [R20+UR38+0x4000] {S2 W2 R- B-}        // pin w4h0 <- SMEM
    LDS.128 R68, [R20+UR38+0x4800] {S2 W2 R- B-}        // pin w4h1 <- SMEM
    LDS.128 R72, [R20+UR38+0x5000] {S2 W2 R- B-}        // pin w5h0 <- SMEM
    LDS.128 R76, [R20+UR38+0x5800] {S1 W2 R- B-}        // pin w5h1 <- SMEM

    pp_w07_wait_ae_prep:
    USHF.L.U32 UR37, UR37, 0x1f, URZ                    // expect_phase = a_lap << 31
    MOV R24, UR37                                       // a_empty expect_phase -> R24
    pp_w07_wait_ae:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR34+0x10], R24 // a_empty[my_set] (+0x10)
    @!P0 BRA.U.ANY pp_w07_wait_ae                       // spin until W12 frees A-slot
    STTM.x32 tmem[UR54], R32                            // Store waves 0..3 -> TMEM
    STTM.x16 tmem[UR54+0x20], R64                       // Store waves 4..5 -> TMEM
    FENCE.VIEW.ASYNC.T                                  // memory view fence
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR34], RZ        // Signal a_full[my_set] (+0x00)
    pp_w07_next_stage:
    @UP3 UIADD3 UR27, UPT, UPT, UR27, 0x1, URZ          // ++ord (layers ONLY; NOT LM!)
    UIADD3 UR31, UPT, UPT, UR31, -0x1, URZ              // decrement stages left
    IADD3 R22, P0, PT, R22, 0x6000, RZ                  // next stage (+24 KiB for DOWN 4-stage tasks)
    IADD3.X R23, PT, PT, R23, RZ, RZ, P0, !PT           // carry stage_ptr hi
    UISETP.NE.U32.AND UP0, UPT, UR31, URZ, UPT          // more stages in task?
    BRA.U UP0, pp_w07_stage_loop                        // loop next stage (DOWN 4st)
    BRA.U pp_tq_dequeue                                 // task done -> dequeue next

    // ---- Simple 1-Task Batched F8C12 LM Streamer (ELL2 em0, ping-pong, R2:3 esc, tight {S1 Y}, NO prefetch) ----
    pp_w07_step_end:
    // Ensure step-0 smem_pin[0..7] writes by W0..3 and W4..7 are visible to both warp-sets for steps >= 1!
    UISETP.EQ.U32.AND UP0, UPT, UR52, URZ, UPT          // step == 0?
    BRA.U !UP0, pp_w07_step_end_done                    // step>0 skips w07_bar
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x168], RZ  // w07_bar (mbar 45, exp=8)
    pp_w07_se_bar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x168], RZ // poll w07_bar
    @!P0 BRA.U.ANY pp_w07_se_bar                        // wait all 8 W0..7 warps
    pp_w07_step_end_done:
    UMOV UR27, URZ                                      // Reset ord = 0 for next step (dyn_idx stays monotonic!)
    BRA.U pp_tq_dequeue                                 // return to task dequeue

    // -----------------------------------------------------------------------------------------------------------------
    // W0..7 12w MHA JOIN: when cur_pos >= 128, spill {dyn_idx, ord} -> w07_save[warp] & join W8..11 in pp_mha_4w
    // -----------------------------------------------------------------------------------------------------------------
    pp_w07_check_attn12:
    LDCU UR35, c[0x0][0x3e4]                            // pos
    UIADD3 UR35, UPT, UPT, UR35, UR52, URZ              // cur_pos = pos + step
    UISETP.GE.U32.AND UP0, UPT, UR35, 0x80, UPT         // cur_pos >= 128 -> 12w MHA!
    BRA.U !UP0, pp_tq_dequeue                           // cur_pos<128: 4w MHA only
    MOV R24, UR26                                       // save dyn_idx -> R24
    MOV R25, UR27                                       // save ord -> R25
    ULEA UR36, UR17, UR16, 0x4                          // &w07_save[warp] (+0x700, 16B stride)
    @P4 STS.64 [UR36+0x700], R24                        // Save {dyn_idx, ord}
    BRA.U pp_mha_4w                                     // join W8..11 for 12w MHA

    // =================================================================================================================
    // ENGINE 2: [W12] tcgen05 Tensor Core Engine (6 full waves, TMEM-pin fast path + 2-slot D ring)
    //   Persistent URs: UR14=act_seen_mask (7b), UR15=lm_seen_step, UR20=dyn_idx, UR21=ord, UR22=d_idx,
    //                   UR25=act_seen_epoch, UR27=done_epoch, UR28=done_lm_step, UR29=max_free_ep, UR30=max_free_lm,
    //                   UR54:55=idesc, UR57=0
    // =================================================================================================================
    pp_eng_w12:
    LDCU.128 UR40, c[0x3][0x210]                        // UR41=UR43=0x4008
    UMOV UR45, 0x4008                                   // B[2] SMEM desc hi (SBO=LBO=8)
    UMOV UR47, 0x4008                                   // B[3] SMEM desc hi (SBO=LBO=8)
    LDCU.64 UR54, c[0x3][0x200]                         // {0, 0x08020490}
    ULOP3.LUT UR12, UR16, 0x00ffffff, URZ, 0xc0, !UPT   // strip cluster rank bit 24
    USHF.R.U32.HI UR12, URZ, 0x4, UR12                  // sm_base >> 4 (16B units)
    UIADD3 UR12, UPT, UPT, UR12, 0x80000, URZ           // SMEM gdesc lo base = 0x80000 + (sm_base >> 4)
    UMOV UR57, URZ                                      // UR57 == 0 permanently for UTCBAR
    UMOV UR14, URZ                                      // act_seen_mask (7 bits)
    UMOV UR15, -0x1                                     // lm_seen_step
    UMOV UR20, URZ                                      // dyn_idx (monotonic)
    UMOV UR21, URZ                                      // ord (per-step)
    UMOV UR22, URZ                                      // d_idx (monotonic)
    UMOV UR25, -0x1                                     // act_seen_epoch
    UMOV UR27, -0x1                                     // done_epoch
    UMOV UR28, -0x1                                     // done_lm_step
    UIMAD UR29, UR4, UR0, -0x2                          // max_free_ep = half_l * n_steps - 2 (signed)
    UIADD3 UR30, UPT, UPT, UR0, -0x2, URZ               // max_free_lm = n_steps - 2 (signed)
    BRA.U pp_tq_dequeue                                 // enter shared task dequeue

    pp_w12_dispatch:
    UMOV UR32, UR47                                     // Save td.kind before restoring B[3] desc hi
    UMOV UR47, 0x4008                                   // restore B[3] desc hi
    LDCU.64 UR54, c[0x3][0x200]                         // Restore idesc {0, 0x08020490} (clobbered by tq_dequeue)
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x1, UPT          // KIND_ATTN -> skip
    BRA.U UP0, pp_tq_dequeue                            // skip KIND_ATTN (no MMA)
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x7, UPT          // UP0 = KIND_DONE
    UISETP.EQ.U32.AND UP1, UPT, UR32, 0x6, UPT          // UP1 = KIND_STEP_END
    UPLOP3.LUT UP2, UPT, UP0, UP1, UPT, 0xfc, 0x0       // UP2 = DONE || STEP_END
    UISETP.EQ.U32.AND UP3, UPT, UR32, 0x5, UPT          // UP3 = KIND_LM
    UIMAD UR34, UR52, UR4, UR48                         // cur_epoch = step * half_l + local_layer
    UMOV UR35, UR52                                     // target_lm = step
    @UP2 UIADD3 UR35, UPT, UPT, UR52, 0x1, URZ          // STEP_END/DONE: target_lm = step + 1
    UIMAD UR38, UR35, UR4, URZ                          // target_lm * half_l
    @UP2 UMOV UR34, UR38                                // STEP_END/DONE: target_ep = target_lm * half_l
    // Free finished ring slots (mbar 19..20 layer_free[2] at +0x098; mbar 21..22 lm_free[2] at +0x0a8)
    // -----------------------------------------------------------------------------------------------------------------
    // W12 RING RECYCLING: commit finished layer_free[2] (+0x098) & lm_free[2] (+0x0a8) mbarriers via UTCBAR
    // -----------------------------------------------------------------------------------------------------------------
    pp_w12_free_layer_loop:
    UIADD3 UR36, UPT, UPT, UR27, 0x1, URZ               // cand = done_epoch + 1
    UISETP.LT.AND UP4, UPT, UR36, UR34, UPT             // cand < cur_epoch?
    UISETP.LT.AND UP4, UPT, UR36, UR29, UP4             // cand < max_free_ep?
    @UP4 UMOV UR27, UR36                                // done_epoch = cand
    @UP4 ULOP3.LUT UR56, UR36, 0x1, URZ, 0xc0, !UPT     // slot = cand & 1
    @UP4 ULEA UR56, UR56, UR16, 0x3                     // SMEM base + slot*8
    @UP4 UIADD3 UR56, UPT, UPT, UR56, 0x098, URZ        // &layer_free[slot]
    @UP4 UTCBAR [UR56], URZ                             // TC async arrive layer_free
    BRA.U UP4, pp_w12_free_layer_loop                   // free any remaining epochs
    pp_w12_free_lm_loop:
    UIADD3 UR36, UPT, UPT, UR28, 0x1, URZ               // cand = done_lm_step + 1
    UISETP.LT.AND UP4, UPT, UR36, UR35, UPT             // cand < target_lm?
    UISETP.LT.AND UP4, UPT, UR36, UR30, UP4             // cand < max_free_lm?
    @UP4 UMOV UR28, UR36                                // done_lm_step = cand
    @UP4 ULOP3.LUT UR56, UR36, 0x1, URZ, 0xc0, !UPT     // slot = cand & 1
    @UP4 ULEA UR56, UR56, UR16, 0x3                     // SMEM base + slot*8
    @UP4 UIADD3 UR56, UPT, UPT, UR56, 0x0a8, URZ        // &lm_free[slot]
    @UP4 UTCBAR [UR56], URZ                             // TC async arrive lm_free
    BRA.U UP4, pp_w12_free_lm_loop                      // free any remaining LM slots
    BRA.U UP0, pp_teardown                              // KIND_DONE -> teardown
    @UP1 UMOV UR21, URZ                                 // STEP_END: reset ord = 0 for next step!
    BRA.U UP1, pp_tq_dequeue                            // STEP_END: done
    // Update act_seen_mask (layer 7b UR14) and lm_seen_step (UR15) BEFORE UR52 is reused as D TMEM col!
    UISETP.NE.U32.AND UP4, UPT, UR34, UR25, !UP3        // new layer epoch?
    @UP4 UMOV UR25, UR34                                // update act_seen_epoch
    @UP4 UMOV UR14, URZ                                 // clear 7b act_seen_mask
    UMOV UR13, URZ                                      // UR13 = lm_seen_hit (1 if LM & already waited)
    UISETP.EQ.U32.AND UP4, UPT, UR52, UR15, UP3         // LM act already seen?
    @UP4 UMOV UR13, 0x1                                 // lm_seen_hit = 1
    UISETP.NE.U32.AND UP4, UPT, UR52, UR15, UP3         // first tile of LM step?
    @UP4 UMOV UR15, UR52                                // update lm_seen_step
    // cid_base & k_mask: QKV=0/0, O=1/0, FC=2/0, DOWN=3/3, LM=0/0
    UMOV UR60, URZ                                      // cid_base = 0 (QKV/LM)
    UMOV UR61, URZ                                      // k_mask = 0 (1 stage)
    UISETP.EQ.U32.AND UP4, UPT, UR32, 0x2, UPT          // KIND_O?
    @UP4 UMOV UR60, 0x1                                 // O: cid=1
    UISETP.EQ.U32.AND UP4, UPT, UR32, 0x3, UPT          // KIND_FC?
    @UP4 UMOV UR60, 0x2                                 // FC: cid=2
    UISETP.EQ.U32.AND UP4, UPT, UR32, 0x4, UPT          // KIND_DOWN?
    @UP4 UMOV UR60, 0x3                                 // DOWN: cid=3..6
    @UP4 UMOV UR61, 0x3                                 // DOWN: k_mask = 3 (4 stages)
    // Layer ring slot & base vs LM ring slot & base
    ULOP3.LUT UR36, UR34, 0x1, URZ, 0xc0, !UPT          // b_layer = epoch & 1
    USHF.R.U32.HI UR37, URZ, 0x1, UR34                  // lap_layer = epoch >> 1
    UIMAD UR35, UR36, 0x38, UR16                        // b_layer * 56 B + sm_base
    UIADD3 UR35, UPT, UPT, UR35, 0x0c8, URZ             // &act_full[b_layer][0] (mbar 25 + b*7)
    UIMAD UR38, UR36, 0x2a0, URZ                        // b_layer * (0x2a00 >> 4)
    UIADD3 UR38, UPT, UPT, UR38, 0x220, URZ             // layer_act[b_layer] desc_off (0x2200+b*0x2a00 >> 4)
    @UP3 ULOP3.LUT UR36, UR52, 0x1, URZ, 0xc0, !UPT     // b_lm = step & 1
    @UP3 USHF.R.U32.HI UR37, URZ, 0x1, UR52             // lap_lm = step >> 1
    @UP3 ULEA UR35, UR36, UR16, 0x3                     // SMEM base + b_lm*8
    @UP3 UIADD3 UR35, UPT, UPT, UR35, 0x0b8, URZ        // &lm_act_full[b_lm] (mbar 23 + b)
    UIMAD UR39, UR36, 0x60, URZ                         // b_lm * (0x600 >> 4)
    UIADD3 UR39, UPT, UPT, UR39, 0x160, URZ             // + (0x1600 >> 4)
    @UP3 UMOV UR38, UR39                                // lm_act[b_lm] desc_off (0x1600+b*0x600 >> 4)
    USHF.L.U32 UR37, UR37, 0x1f, URZ                    // act_full expect_phase
    UIADD3 UR38, UPT, UPT, UR38, UR12, URZ              // full SMEM gdesc lo base
    MOV R33, UR37                                       // act_full phase bit
    UMOV UR31, UR50                                     // stages_in_task (1 or 4)
    UMOV UR39, URZ                                      // c = 0
    UISETP.NE.U32.AND UP6, UPT, UR52, URZ, UPT          // UP6_save = (step > 0)

    // -----------------------------------------------------------------------------------------------------------------
    // W12 STAGE LOOP: TMEM-pin bypass, dynamic A/D slots, seen-mask check & 6-wave UTCHMMA (F=8 Fake-M)
    // -----------------------------------------------------------------------------------------------------------------
    pp_w12_stage_loop:
    UIADD3 UR53, UPT, UPT, UR60, UR39, URZ              // cid = cid_base + c
    USHF.L.U32 UR36, UR53, 0x2, URZ                     // cid * 4 B table index
    LDCU UR36, c[0x3][UR36+0x270]                       // cid_desc_off[cid] (0 for LM!)
    @UP3 UMOV UR36, URZ                                 // LM chunk offset = 0
    // Die 1 Mirror Pin: pin_idx = side==1 ? (my_total_m1 - ord) : ord (matches W0..7!)
    UISETP.NE.U32.AND UP4, UPT, UR24, URZ, UPT          // side == 1?
    UIADD3 UR26, UPT, UPT, UR7, -UR21, URZ              // Die 1 mirror: my_total_m1 - ord
    @!UP4 UMOV UR26, UR21                               // Die 0: ord
    // TMEM-pin flags for this stage
    UISETP.LT.U32.AND UP4, UPT, UR26, 0x8, !UP3         // is_layer && pin_idx < 8
    ULOP3.LUT UR37, UR2, 0x1, URZ, 0xc0, !UPT           // disable_tmem_pin?
    UISETP.EQ.U32.AND UP4, UPT, UR37, URZ, UP4          // UP4 = use_tmem_pin
    UPLOP3.LUT UP5, UPT, UP4, UP6, UPT, 0xc0, 0x0       // UP5 = tmem_pin_hit (step > 0 -> SKIP a_full/a_empty!)
    // Compute B[0..3] gdesc lo, A tmem col, D tmem col
    UIADD3 UR40, UPT, UPT, UR38, UR36, URZ              // B[0] gdesc lo
    UIADD3 UR42, UPT, UPT, UR40, 0x10, URZ              // B[1] gdesc lo (+256 B)
    UIADD3 UR44, UPT, UPT, UR40, 0x20, URZ              // B[2] gdesc lo (+512 B)
    UIADD3 UR46, UPT, UPT, UR40, 0x30, URZ              // B[3] gdesc lo (+768 B)
    ULOP3.LUT UR36, UR22, 0x1, URZ, 0xc0, !UPT          // d_slot = d_idx & 1
    USHF.R.U32.HI UR37, URZ, 0x1, UR22                  // d_lap = d_idx >> 1
    ULEA UR52, UR36, 0x60, 0x4                          // D TMEM col = 96 + d_slot * 16
    ULEA UR33, UR36, UR16, 0x3                          // &d_full (+0x20), &d_empty (+0x30)
    USHF.L.U32 UR37, UR37, 0x1f, URZ                    // expect phase bit (MSB)
    MOV R32, UR37                                       // d_empty phase
    // Dynamic a_slot/a_lap vs static TMEM pin
    ULOP3.LUT UR36, UR20, 0x1, URZ, 0xc0, !UPT          // a_slot = dyn_idx & 1
    USHF.R.U32.HI UR37, URZ, 0x1, UR20                  // a_lap = dyn_idx >> 1
    UIMAD UR48, UR36, 0x30, URZ                         // dynamic A col = a_slot * 48
    UIMAD UR49, UR26, 0x30, URZ                         // pin_idx * 48 TMEM cols
    UIADD3 UR49, UPT, UPT, UR49, 0x80, URZ              // static col = 128+pin*48
    @UP4 UMOV UR48, UR49                                // static TMEM pin: 128 + pin_idx * 48
    ULEA UR56, UR36, UR16, 0x3                          // &a_full (+0x00), &a_empty (+0x10)
    USHF.L.U32 UR37, UR37, 0x1f, URZ                    // expect phase bit (MSB)
    MOV R34, UR37                                       // a_full phase
    // Wait d_empty iff c == 0 || KIND_LM
    UISETP.EQ.U32.AND UP4, UPT, UR39, URZ, UPT          // first stage (c == 0)?
    UPLOP3.LUT UP4, UPT, UP4, UP3, UPT, 0xfc, 0x0       // c==0 || KIND_LM?
    BRA.U !UP4, pp_w12_d_ok                             // DOWN c>0 reuses D-slot
    pp_w12_wait_de:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR33+0x30], R32 // d_empty[d_slot] (+0x30)
    @!P0 BRA.U.ANY pp_w12_wait_de                       // spin until W8..11 frees D
    pp_w12_d_ok:
    // Wait a_full iff NOT tmem_pin_hit
    BRA.U UP5, pp_w12_a_ok                              // TMEM-pin skips a_full wait
    pp_w12_wait_af:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR56], R34      // a_full[a_slot] (+0x00)
    @!P0 BRA.U.ANY pp_w12_wait_af                       // spin until W0..7 fills A
    pp_w12_a_ok:
    // Check seen mask (layer 7b UR14 vs LM flag UR13)
    UISETP.NE.U32.AND UP4, UPT, UR13, URZ, UP3          // LM act already ready?
    BRA.U UP4, pp_w12_act_ready                         // fast hit: skip act poll
    BRA.U UP3, pp_w12_wait_act_cold                     // cold LM act wait
    UBMSK UR37, UR53, 0x1                               // bitmask = 1 << cid
    ULOP3.LUT UP4, URZ, UR14, UR37, URZ, 0xc0, !UPT     // cid seen already?
    ULOP3.LUT UR14, UR14, UR37, URZ, 0xfc, !UPT         // mark cid bit seen
    BRA.U !UP4, pp_w12_wait_act_cold                    // wait W15 act_full[b][cid]
    pp_w12_act_ready:
    // 6 full-wave UTCHMMA (wave 0 clears D iff c==0 || KIND_LM; waves 1..5 accumulate!)
    UISETP.NE.U32.AND UP4, UPT, UR39, URZ, !UP3         // accum = (c != 0) && !KIND_LM
    UIADD3 UR49, UPT, UPT, UR48, 0x8, URZ               // wave 1 A col (+8)
    UIADD3 UR50, UPT, UPT, UR48, 0x10, URZ              // wave 2 A col (+16)
    UIADD3 UR51, UPT, UPT, UR48, 0x18, URZ              // wave 3 A col (+24)
    UTCHMMA tmem[UR48], gdesc[UR40], tmem[UR52], tmem[UR54], idesc[UR55], UP4  // MMA wave 0
    UTCHMMA tmem[UR49], gdesc[UR42], tmem[UR52], tmem[UR54], idesc[UR55], UPT  // MMA wave 5
    UTCHMMA tmem[UR50], gdesc[UR44], tmem[UR52], tmem[UR54], idesc[UR55], UPT  // MMA wave 2
    UTCHMMA tmem[UR51], gdesc[UR46], tmem[UR52], tmem[UR54], idesc[UR55], UPT  // MMA wave 3
    UIADD3 UR48, UPT, UPT, UR48, 0x20, URZ              // wave 4 A col (+32)
    UIADD3 UR49, UPT, UPT, UR49, 0x20, URZ              // wave 5 A col (+40)
    UIADD3 UR40, UPT, UPT, UR40, 0x40, URZ              // B[4] gdesc lo (+1024 B)
    UIADD3 UR42, UPT, UPT, UR42, 0x40, URZ              // B[5] gdesc lo (+1280 B)
    UTCHMMA tmem[UR48], gdesc[UR40], tmem[UR52], tmem[UR54], idesc[UR55], UPT  // MMA wave 4
    UTCHMMA tmem[UR49], gdesc[UR42], tmem[UR52], tmem[UR54], idesc[UR55], UPT  // MMA wave 5
    // Release a_empty iff NOT tmem_pin_hit & advance dyn_idx
    UIADD3 UR56, UPT, UPT, UR56, 0x10, URZ              // &a_empty[a_slot] (+0x10)
    @!UP5 UTCBAR [UR56], URZ                            // TC async arrive a_empty
    @!UP5 UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ         // ++dyn_idx
    @!UP3 UIADD3 UR21, UPT, UPT, UR21, 0x1, URZ         // ++ord (layers ONLY)
    // Commit d_full iff c == k_mask || KIND_LM
    UISETP.EQ.U32.AND UP4, UPT, UR39, UR61, UPT         // c == k_mask (last)?
    UPLOP3.LUT UP4, UPT, UP4, UP3, UPT, 0xfc, 0x0       // last || KIND_LM?
    UIADD3 UR33, UPT, UPT, UR33, 0x20, URZ              // &d_full[d_slot] (+0x20)
    @UP4 UTCBAR [UR33], URZ                             // TC async arrive d_full
    @UP4 UIADD3 UR22, UPT, UPT, UR22, 0x1, URZ          // ++d_idx
    UIADD3 UR39, UPT, UPT, UR39, 0x1, URZ               // ++c (next stage in task)
    UISETP.LT.U32.AND UP4, UPT, UR39, UR31, UPT         // c < stages_in_task?
    BRA.U UP4, pp_w12_stage_loop                        // run next stage
    BRA.U pp_tq_dequeue                                 // task done -> dequeue next
    // -----------------------------------------------------------------------------------------------------------------
    // W12 COLD ACT WAIT: poll act_full[b_layer][cid] or lm_act_full[b_lm] once per (epoch, cid) / LM step
    // -----------------------------------------------------------------------------------------------------------------
    pp_w12_wait_act_cold:
    @!UP3 ULEA UR53, UR53, UR35, 0x3                    // &act_full[b_layer][cid]
    @UP3  UMOV UR53, UR35                               // &lm_act_full[b_lm]
    pp_w12_wait_act_poll:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR53], R33      // poll act_full mbar
    @!P0 BRA.U.ANY pp_w12_wait_act_poll                 // spin until W15 publishes
    @UP3 UMOV UR13, 0x1                                 // LM act ready for remaining tiles!
    BRA.U pp_w12_act_ready                              // act ready -> launch MMAs

    // =================================================================================================================
    // ENGINE 3: [W14] Static my_rank 2-Die PP Task Feeder (single-loop state machine, ZERO ATOMG tickets!)
    //   State UR32: 0=QKV(144), 1=ATTN(<12), 2=O(<48), 3=FC(192), 4=DOWN(<48, 4st), 5=LM(lm_tiles16), 6=SE/DONE
    // =================================================================================================================
    pp_eng_w14:
    UMOV UR21, URZ                                      // my_lm_cnt
    UMOV UR31, UR25                                     // probe tile = my_rank
    pp_w14_lm_cnt:
    UISETP.LT.U32.AND UP0, UPT, UR31, UR5, UPT          // tile < lm_tiles16?
    @UP0 UIADD3 UR21, UPT, UPT, UR21, 0x1, URZ          // ++my_lm_cnt
    @UP0 UIADD3 UR31, UPT, UPT, UR31, UR6, URZ          // tile += die_sms
    BRA.U UP0, pp_w14_lm_cnt                            // count LM tiles for my_rank
    UMOV UR20, URZ                                      // cur_step = 0
    UMOV UR23, URZ                                      // local_layer = 0
    UMOV UR32, URZ                                      // state = 0 (QKV)
    UISETP.GE.U32.AND UP0, UPT, UR25, 0x30, UPT         // r >= 48?
    UIADD3 UR22, UPT, UPT, UR25, -0x30, URZ             // r - 48
    UIADD3 UR34, UPT, UPT, UR6, -0x30, URZ              // S - 48
    @!UP0 UIADD3 UR22, UPT, UPT, UR25, UR34, URZ        // UR22 = my_qkv_t0
    UMOV UR31, UR22                                     // t = my_qkv_t0
    pp_w14_task_loop:
    UIMAD UR30, UR23, 0xd800, URZ                       // layer w_off_256 base (576 * 0x60)
    // Advance state machine until we produce the next task (or exit on DONE).
    UISETP.EQ.U32.AND UP0, UPT, UR32, URZ, UPT          // state == QKV (0)?
    BRA.U !UP0, pp_w14_chk_attn                         // skip to ATTN check
    UISETP.LT.U32.AND UP0, UPT, UR31, 0x90, UPT         // QKV: t < 144?
    BRA.U !UP0, pp_w14_to_attn                          // QKV exhausted -> ATTN
    UMOV UR47, URZ                                      // kind = KIND_QKV (0)
    UIADD3 UR49, UPT, UPT, UR31, 0x10000, URZ           // w1 = (1<<16) | t
    UMOV UR51, URZ                                      // flags = 0
    UIMAD UR55, UR31, 0x60, UR30                        // w_off = layer + t*0x60
    UISETP.LT.U32.AND UP0, UPT, UR22, 0xc, UPT          // my_qkv_t0 < 12 (SM 48..59)?
    UIADD3 UR34, UPT, UPT, UR6, -0xc, URZ               // stride = die_sms - 12
    @!UP0 UIADD3 UR31, UPT, UPT, UR31, UR34, URZ        // SM 12..S-1: t += die_sms - 12
    @UP0  UMOV UR31, 0x90                               // SM 0..11: 1 Q tile -> ATTN immediately!
    BRA.U pp_w14_do_push                                // push QKV TaskDesc
    pp_w14_to_attn:
    UMOV UR32, 0x1                                      // state = ATTN (1)
    // -----------------------------------------------------------------------------------------------------------------
    // W14 STATE 1 (ATTN): compute Split-K n_splits (1..5), map qkv_t0 -> (sp, hd) for first 12*n_splits SMs
    // -----------------------------------------------------------------------------------------------------------------
    pp_w14_chk_attn:
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x1, UPT          // state == ATTN (1)?
    BRA.U !UP0, pp_w14_chk_o                            // no attn task for this SM
    UMOV UR32, 0x2                                      // next state = O (2)
    LDCU UR33, c[0x0][0x3e4]                            // pos
    UIADD3 UR33, UPT, UPT, UR33, UR20, URZ              // cur_pos = pos + step
    UMOV UR34, 0x1                                      // n_splits = 1 (cur_pos <= 192)
    UISETP.GT.U32.AND UP0, UPT, UR33, 0xc0, UPT         // cur_pos > 192?
    @UP0 UMOV UR34, 0x2                                 // n_splits = 2
    UISETP.GT.U32.AND UP0, UPT, UR33, 0x180, UPT        // cur_pos > 384?
    @UP0 UMOV UR34, 0x3                                 // n_splits = 3
    UISETP.GT.U32.AND UP0, UPT, UR33, 0x240, UPT        // cur_pos > 576?
    @UP0 UMOV UR34, 0x4                                 // n_splits = 4
    UISETP.GT.U32.AND UP0, UPT, UR33, 0x300, UPT        // cur_pos > 768?
    @UP0 UMOV UR34, 0x5                                 // max 12*5=60 <= 70 SMs
    UIMAD UR35, UR34, 0xc, URZ                          // total_attn = n_splits * 12
    UISETP.LT.U32.AND UP0, UPT, UR22, UR35, UPT         // qkv_t0 < total_attn?
    BRA.U !UP0, pp_w14_chk_o                            // no attn task for this SM
    UMOV UR36, URZ                                      // sp = qkv_t0 / 12
    UMOV UR37, UR22                                     // hd = qkv_t0 % 12
    UISETP.GE.U32.AND UP0, UPT, UR37, 0xc, UPT          // rem >= 12?
    @UP0 UIADD3 UR37, UPT, UPT, UR37, -0xc, URZ         // rem -= 12
    @UP0 UIADD3 UR36, UPT, UPT, UR36, 0x1, URZ          // ++sp
    UISETP.GE.U32.AND UP0, UPT, UR37, 0xc, UPT          // rem >= 12?
    @UP0 UIADD3 UR37, UPT, UPT, UR37, -0xc, URZ         // rem -= 12
    @UP0 UIADD3 UR36, UPT, UPT, UR36, 0x1, URZ          // ++sp
    UISETP.GE.U32.AND UP0, UPT, UR37, 0xc, UPT          // rem >= 12?
    @UP0 UIADD3 UR37, UPT, UPT, UR37, -0xc, URZ         // rem -= 12
    @UP0 UIADD3 UR36, UPT, UPT, UR36, 0x1, URZ          // ++sp
    UISETP.GE.U32.AND UP0, UPT, UR37, 0xc, UPT          // rem >= 12?
    @UP0 UIADD3 UR37, UPT, UPT, UR37, -0xc, URZ         // rem -= 12
    @UP0 UIADD3 UR36, UPT, UPT, UR36, 0x1, URZ          // ++sp
    UMOV UR47, 0x1                                      // kind = KIND_ATTN (1)
    USHF.L.U32 UR49, UR36, 0x10, URZ                    // sp << 16
    ULOP3.LUT UR49, UR49, UR37, URZ, 0xfc, !UPT         // (sp << 16) | hd
    UMOV UR51, UR34                                     // n_splits
    UMOV UR55, URZ                                      // w_off = 0 (no weights)
    BRA.U pp_w14_do_push                                // push ATTN TaskDesc
    // -----------------------------------------------------------------------------------------------------------------
    // W14 STATE 2 (O PROJ): ranks < 48 emit 1-stage O task (w_off base +0x3600); all ranks advance to FC
    // -----------------------------------------------------------------------------------------------------------------
    pp_w14_chk_o:
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x2, UPT          // state == O (2)?
    BRA.U !UP0, pp_w14_chk_fc                           // rank>=48 skips O
    UMOV UR32, 0x3                                      // next state = FC (3)
    UMOV UR31, UR25                                     // FC starts at t = my_rank
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x30, UPT         // O: my_rank < 48?
    BRA.U !UP0, pp_w14_chk_fc                           // rank>=48 skips O
    UMOV UR47, 0x2                                      // kind = KIND_O (2)
    UIADD3 UR49, UPT, UPT, UR25, 0x10000, URZ           // w1 = (1<<16)|my_rank
    UMOV UR51, URZ                                      // flags = 0
    UIMAD UR55, UR25, 0x60, UR30                        // layer + my_rank*0x60
    UIADD3 UR55, UPT, UPT, UR55, 0x3600, URZ            // + O base (144*0x60)
    BRA.U pp_w14_do_push                                // push O TaskDesc
    // -----------------------------------------------------------------------------------------------------------------
    // W14 STATE 3 (FC): stride across 192 tiles by die_sms (w_off base +0x4800); advance to DOWN when t >= 192
    // -----------------------------------------------------------------------------------------------------------------
    pp_w14_chk_fc:
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x3, UPT          // state == FC (3)?
    BRA.U !UP0, pp_w14_chk_down                         // skip to DOWN check
    UISETP.LT.U32.AND UP0, UPT, UR31, 0xc0, UPT         // FC: t < 192?
    BRA.U !UP0, pp_w14_to_down                          // FC exhausted -> DOWN
    UMOV UR47, 0x3                                      // kind = KIND_FC (3)
    UIADD3 UR49, UPT, UPT, UR31, 0x10000, URZ           // w1 = (1<<16) | t
    UMOV UR51, URZ                                      // flags = 0
    UIMAD UR55, UR31, 0x60, UR30                        // layer + t*0x60
    UIADD3 UR55, UPT, UPT, UR55, 0x4800, URZ            // + FC base (192*0x60)
    UIADD3 UR31, UPT, UPT, UR31, UR6, URZ               // t += die_sms
    BRA.U pp_w14_do_push                                // push FC TaskDesc
    pp_w14_to_down:
    UMOV UR32, 0x4                                      // state = DOWN (4)
    // -----------------------------------------------------------------------------------------------------------------
    // W14 STATE 4 (DOWN): advance layer/state; ranks < 48 emit 4-stage DOWN task (w_off base +0x9000)
    // -----------------------------------------------------------------------------------------------------------------
    pp_w14_chk_down:
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x4, UPT          // state == DOWN (4)?
    BRA.U !UP0, pp_w14_chk_lm                           // skip to LM check
    // Advance layer & state now (either emit DOWN or skip straight to next layer/LM).
    UMOV UR34, UR23                                     // save layer for DOWN emit
    UIMAD UR33, UR23, 0xd800, URZ                       // saved layer w_off base
    UIADD3 UR23, UPT, UPT, UR23, 0x1, URZ               // ++local_layer
    UISETP.LT.U32.AND UP1, UPT, UR23, UR4, UPT          // more layers on die?
    @UP1  UMOV UR32, URZ                                // next layer -> QKV
    @!UP1 UMOV UR32, 0x5                                // all layers done -> LM
    @UP1  UMOV UR31, UR22                               // next layer QKV starts at my_qkv_t0
    @!UP1 UMOV UR31, UR25                               // LM starts at my_rank
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x30, UPT         // DOWN: my_rank < 48?
    BRA.U !UP0, pp_w14_task_loop                        // rank>=48 skips DOWN
    // Emit DOWN for saved layer UR34 (pack w0 with UR34, keep UR23 advanced!).
    UMOV UR47, 0x4                                      // kind = KIND_DOWN (4)
    UIADD3 UR49, UPT, UPT, UR25, 0x40000, URZ           // w1=(4<<16)|my_rank
    UMOV UR51, URZ                                      // flags = 0
    UIMAD UR55, UR25, 0x180, UR33                       // layer + my_rank*4*0x60
    UIADD3 UR55, UPT, UPT, UR55, 0x9000, URZ            // + DOWN base
    USHF.L.U32 UR36, UR20, 0x8, URZ                     // step << 8
    ULOP3.LUT UR36, UR47, UR36, URZ, 0xfc, !UPT         // kind | (step<<8)
    USHF.L.U32 UR37, UR34, 0x18, URZ                    // saved_layer << 24
    ULOP3.LUT UR36, UR36, UR37, URZ, 0xfc, !UPT         // pack td.w0
    BRA.U pp_w14_push_w0_ready                          // push DOWN TaskDesc
    // -----------------------------------------------------------------------------------------------------------------
    // W14 STATE 5 (LM): emit ONE batched KIND_LM task per SM/step carrying (my_lm_cnt << 16) | my_rank
    // -----------------------------------------------------------------------------------------------------------------
    pp_w14_chk_lm:
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x5, UPT          // state == LM (5)?
    BRA.U !UP0, pp_w14_emit_se                          // skip to STEP_END/DONE
    UMOV UR32, 0x6                                      // ONE batched KIND_LM task/SM/step!
    UISETP.EQ.U32.AND UP0, UPT, UR21, URZ, UPT          // my_lm_cnt == 0?
    BRA.U UP0, pp_w14_emit_se                           // skip empty LM task
    UMOV UR47, 0x5                                      // kind = KIND_LM (5)
    USHF.L.U32 UR49, UR21, 0x10, URZ                    // n_tiles << 16
    ULOP3.LUT UR49, UR49, UR25, URZ, 0xfc, !UPT         // (n_tiles << 16) | my_rank
    UMOV UR51, URZ                                      // flags = 0
    UMOV UR55, URZ                                      // w_off = 0 (lm_own base)
    BRA.U pp_w14_do_push                                // push batched LM task
    // -----------------------------------------------------------------------------------------------------------------
    // W14 STATE 6 (STEP_END / DONE): emit KIND_STEP_END (advance step) or KIND_DONE (final step -> exit)
    // -----------------------------------------------------------------------------------------------------------------
    pp_w14_emit_se:
    UIADD3 UR35, UPT, UPT, UR0, -0x1, URZ               // n_steps - 1
    UISETP.EQ.U32.AND UP5, UPT, UR20, UR35, UPT         // is_last_step?
    UMOV UR47, 0x6                                      // KIND_STEP_END
    @UP5 UMOV UR47, 0x7                                 // KIND_DONE
    UMOV UR49, URZ                                      // w1 = 0
    UMOV UR51, URZ                                      // w2 = 0
    UMOV UR55, URZ                                      // w3 = 0
    // Pack w0 using current UR20 before advancing to next step!
    USHF.L.U32 UR36, UR20, 0x8, URZ                     // cur_step << 8
    ULOP3.LUT UR36, UR47, UR36, URZ, 0xfc, !UPT         // pack td.w0
    @!UP5 UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ         // ++cur_step
    UMOV UR23, URZ                                      // reset local_layer = 0
    UMOV UR32, URZ                                      // reset state = QKV (0)
    UMOV UR31, UR22                                     // reset t = my_qkv_t0
    BRA.U pp_w14_push_w0_ready                          // push SE/DONE TaskDesc

    // -----------------------------------------------------------------------------------------------------------------
    // W14 RING PUSH: wait tq_empty[slot], write 16B TaskDesc into tq[slot] (+0x400), signal tq_full[slot]
    // -----------------------------------------------------------------------------------------------------------------
    pp_w14_do_push:
    USHF.L.U32 UR36, UR20, 0x8, URZ                     // step << 8
    ULOP3.LUT UR36, UR47, UR36, URZ, 0xfc, !UPT         // kind | (step<<8)
    USHF.L.U32 UR37, UR23, 0x18, URZ                    // local_layer << 24
    ULOP3.LUT UR36, UR36, UR37, URZ, 0xfc, !UPT         // pack td.w0
    pp_w14_push_w0_ready:
    // Wait tq_empty[slot] (mbar 12..15 at +0x60)
    ULOP3.LUT UR40, UR19, 0x3, URZ, 0xc0, !UPT          // slot = tq_seq & 3
    USHF.R.U32.HI UR41, URZ, 0x2, UR19                  // lap = tq_seq >> 2
    USHF.L.U32 UR41, UR41, 0x1f, URZ                    // expect_phase = lap<<31
    ULEA UR40, UR40, UR16, 0x3                          // SMEM base + slot*8
    MOV R25, UR41                                       // expect_phase -> R25
    pp_w14_wait_te:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR40+0x60], R25 // poll tq_empty
    @!P0 BRA.U.ANY pp_w14_wait_te                       // spin until consumers pop
    MOV R28, UR36                                       // td.w0 -> R28
    MOV R29, UR49                                       // td.w1 -> R29
    MOV R30, UR51                                       // td.w2 -> R30
    MOV R31, UR55                                       // td.w3 -> R31
    ULOP3.LUT UR36, UR19, 0x3, URZ, 0xc0, !UPT          // slot = tq_seq & 3
    ULEA UR36, UR36, UR16, 0x4                          // &tq[slot] - 0x400
    @P4 STS.128 [UR36+0x400], R28                       // publish 16B TaskDesc
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR40+0x40], RZ   // Signal tq_full[slot] (+0x40)
    UIADD3 UR19, UPT, UPT, UR19, 0x1, URZ               // ++tq_seq
    UISETP.NE.U32.AND UP0, UPT, UR47, 0x7, UPT          // Loop until KIND_DONE pushed!
    BRA.U UP0, pp_w14_task_loop                         // continue scheduling tasks
    BRA.U pp_teardown                                   // DONE pushed -> teardown

    // =================================================================================================================
    // ENGINE 4: [W15] Uniform 1,536B (3x LDG.128) Activation Loader & In-Warp 48-Pair LayerNorm Computer
    //   Per layer: 7 chunks (0=ln1, 1=attn, 2=ln2, 3..6=mlp[0..3]) + LN stats for ln1 (0) and ln2 (2).
    //   Per step : LM (h_scaled[2*half_l]) + LN stats for final LN.
    // =================================================================================================================
    pp_eng_w15:
    UMOV UR20, URZ                                      // step = 0
    ULOP3.LUT UR13, UR12, 0x1, URZ, 0x3c, !UPT          // peer ctarank = ctarank ^ 1
    USHF.L.U32 UR13, UR13, 0x18, URZ                    // UR13 = peer DSMEM mask (bit 24)
    ISETP.LT.U32.AND P5, PT, R17, 0x10, PT              // P5 = (lane < 16) for 48-pair LN load
    SHF.L.U32 R20, R17, 0x4, RZ                         // lane * 16 B (0..496 B)
    UISETP.LT.U32.AND UP6, UPT, UR25, 0x30, UPT         // UP6 = (my_rank < 48)
    pp_w15_step_loop:
    ULOP3.LUT UR21, UR20, 0x1, URZ, 0xc0, !UPT          // step_parity = step & 1
    UIMAD UR54, UR21, 0x30000, URZ                      // step_parity * 192 KiB
    UIADD3 UR54, UPT, UPT, UR54, 0x1000, URZ            // act_set_off
    UMOV UR22, URZ                                      // local_layer = 0
    // Per-layer loop (half_l layers)
    pp_w15_layer_loop:
    UIMAD UR23, UR20, UR4, UR22                         // epoch = step * half_l + local_layer
    ULOP3.LUT UR26, UR23, 0x1, URZ, 0xc0, !UPT          // b = epoch & 1
    USHF.R.U32.HI UR27, URZ, 0x1, UR23                  // lap = epoch >> 1
    USHF.L.U32 UR27, UR27, 0x1f, URZ                    // expect_phase = lap<<31
    // Wait local layer_free[b] (+0x098), then cluster cl_lfree[b] (+0x170, exp=2, ph=0)
    ULEA UR30, UR26, UR16, 0x3                          // SMEM base + b*8
    MOV R25, UR27                                       // expect_phase -> R25
    pp_w15_wait_lfree:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR30+0x098], R25  // poll layer_free[b]
    @!P0 BRA.U.ANY pp_w15_wait_lfree                    // wait local W12 free
    UIADD3 UR34, UPT, UPT, UR30, 0x170, URZ             // &cl_lfree[b] (+0x170)
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR34], RZ        // arrive local cl_lfree
    ULOP3.LUT UR34, UR34, 0x00ffffff, URZ, 0xc0, !UPT   // strip rank bit
    UIADD3 UR34, UPT, UPT, UR34, UR13, URZ              // peer cl_lfree DSMEM
    @P4 SYNCS.ARRIVE.TRANS64.RED.A1T0 RZ, [UR34], RZ    // arrive peer cl_lfree
    pp_w15_wait_cl_lfree:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR30+0x170], R25  // poll cl_lfree
    @!P0 BRA.U.ANY pp_w15_wait_cl_lfree                 // wait both CTAs free
    UIMAD UR28, UR26, 0x2a00, UR16                      // b * 0x2a00 + sm_base
    UIADD3 UR28, UPT, UPT, UR28, 0x2200, URZ            // &layer_act[b][0]
    UIMAD UR29, UR26, 0x38, UR16                        // b * 56 B + sm_base
    UIADD3 UR29, UPT, UPT, UR29, 0x0c8, URZ             // &act_full[b][0] (mbar 25 + b*7)
    // Split work: CTA 0 fetches chunks 0..4 (UP6) or 0,2 (!UP6);
    // CTA 1 computes ln1/ln2 stats first, then fetches chunks 5..6 (UP6 only).
    UISETP.NE.U32.AND UP0, UPT, UR12, URZ, UPT          // CTA 1?
    BRA.U UP0, pp_w15_c1_ln_start                       // CTA 1 computes LN stats
    UMOV UR31, URZ                                      // cid = 0
    UMOV UR14, 0x5                                      // end = 5 (UP6)
    UMOV UR15, 0x1                                      // step = 1
    @!UP6 UMOV UR14, 0x3                                // !UP6: cid = 0,2
    @!UP6 UMOV UR15, 0x2                                // skip odd cids when r>=48
    BRA.U pp_w15_chunk_loop                             // CTA 0 enters chunk loader

    // ---- CTA 1: ln1_st (k=0) and ln2_st (k=1) -> local + STAS.64 to CTA 0 ----
    pp_w15_c1_ln_start:
    UMOV UR31, URZ                                      // k = 0 (ln1), then 1 (ln2)
    pp_w15_c1_ln_loop:
    USHF.L.U32 UR36, UR22, 0x1, URZ                     // 2 * local_layer
    UIADD3 UR36, UPT, UPT, UR36, UR31, URZ              // ln_idx = 2*l + k
    USHF.L.U32 UR37, UR26, 0x1, URZ                     // 2 * b
    UIADD3 UR37, UPT, UPT, UR37, UR31, URZ              // ln_slot = b*2 + k
    ULEA UR37, UR37, UR16, 0x3                          // SMEM base + ln_slot*8
    UIADD3 UR38, UPT, UPT, UR37, 0x138, URZ             // &ln_st_ready[b][k]
    UIADD3 UR37, UPT, UPT, UR37, 0x790, URZ             // &ln_st_smem[b*2+k]
    UIMAD UR39, UR36, 0x200, UR54                       // ln_idx * 512 + act_set
    UIADD3 UR39, UPT, UPT, UR39, 0x100, URZ             // + ln_part (+0x100)
    SHF.L.U32 R26, R17, 0x3, RZ                         // lane * 8 B ({s1,s2} pair)
    IADD3 R26, R26, UR39, RZ                            // ln_part[ln_idx][lane] off
    pp_w15_poll_lnp_lyr:
    LDG.E.64.STRONG.GPU R32, [R26.U32+UR10] {S4 W0 R- B0,1,2,3,4,5}  // poll pairs 0..31
    @P5 LDG.E.64.STRONG.GPU R34, [R26.U32+UR10+0x100] {S1 W1 R- B-}  // poll pairs 32..47
    VIMNMX3.U32 R22, R32, R33, R33, PT                  // 0 iff either word == 0
    ISETP.EQ.U32.AND P0, PT, R22, RZ, PT                // pair 0..31 unwritten?
    @P5 VIMNMX3.U32 R23, R34, R35, R35, PT              // check pairs 32..47
    @P5 ISETP.EQ.U32.OR P0, PT, R23, RZ, P0             // any pair unwritten?
    @P0 BRA.U.ANY pp_w15_poll_lnp_lyr                   // retry until 48 pairs live
    @!P5 MOV R34, RZ                                    // mask inactive s1 (lane>=16)
    @!P5 MOV R35, RZ                                    // mask inactive s2 (lane>=16)
    FADD.FTZ R32, R32, R34                              // LN s1 += pair+32 s1
    FADD.FTZ R33, R33, R35                              // LN s2 += pair+32 s2
    SHFL.BFLY PT, R34, R32, 0x10, 0x1f                  // LN s1 bfly lane^16
    SHFL.BFLY PT, R35, R33, 0x10, 0x1f                  // LN s2 bfly lane^16
    FADD.FTZ R32, R32, R34                              // LN s1 += bfly^16
    FADD.FTZ R33, R33, R35                              // LN s2 += bfly^16
    SHFL.BFLY PT, R34, R32, 0x8, 0x1f                   // LN s1 bfly lane^8
    SHFL.BFLY PT, R35, R33, 0x8, 0x1f                   // LN s2 bfly lane^8
    FADD.FTZ R32, R32, R34                              // LN s1 += bfly^8
    FADD.FTZ R33, R33, R35                              // LN s2 += bfly^8
    SHFL.BFLY PT, R34, R32, 0x4, 0x1f                   // LN s1 bfly lane^4
    SHFL.BFLY PT, R35, R33, 0x4, 0x1f                   // LN s2 bfly lane^4
    FADD.FTZ R32, R32, R34                              // LN s1 += bfly^4
    FADD.FTZ R33, R33, R35                              // LN s2 += bfly^4
    SHFL.BFLY PT, R34, R32, 0x2, 0x1f                   // LN s1 bfly lane^2
    SHFL.BFLY PT, R35, R33, 0x2, 0x1f                   // LN s2 bfly lane^2
    FADD.FTZ R32, R32, R34                              // LN s1 += bfly^2
    FADD.FTZ R33, R33, R35                              // LN s2 += bfly^2
    SHFL.BFLY PT, R34, R32, 0x1, 0x1f                   // LN s1 bfly lane^1
    SHFL.BFLY PT, R35, R33, 0x1, 0x1f                   // LN s2 bfly lane^1
    FADD.FTZ R32, R32, R34                              // LN s1 += bfly^1
    FADD.FTZ R33, R33, R35                              // LN s2 += bfly^1
    LDCU.64 UR40, c[0x3][0x250]                         // {1/768, 1e-5f}
    FMUL.FTZ R32, R32, UR40                             // mean = sum1 / 768
    FMUL.FTZ R33, R33, UR40                             // E[x^2] = sum2 / 768
    FMUL.FTZ R34, R32, R32                              // mean^2
    FADD.FTZ R33, R33, -R34                             // var = E[x^2] - mean^2
    FMNMX R33, R33, RZ, !PT                             // clamp var >= 0.0f
    FADD.FTZ R33, R33, UR41                             // var + eps (1e-5f)
    MUFU.RSQ R34, R33                                   // inv_rms = rsqrt(var+eps)
    FMUL.FTZ R35, -R32, R34                             // shift = -mean * inv_rms
    @P4 STS.64 [UR37], R34                              // write local ln_st_smem
    FENCE.VIEW.ASYNC.S                                  // order STS before mbar arrive
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR38], RZ        // wake local W8..11
    ULOP3.LUT UR35, UR37, 0x00ffffff, URZ, 0xc0, !UPT   // strip rank bit
    UIADD3 UR35, UPT, UPT, UR35, UR13, URZ              // peer ln_st_ready addr
    MOV R44, UR35                                       // peer &ln_st_smem[b*2+k]
    ULOP3.LUT UR35, UR38, 0x00ffffff, URZ, 0xc0, !UPT   // strip rank bit
    UIADD3 UR35, UPT, UPT, UR35, UR13, URZ              // peer ln_st_ready addr
    MOV R45, UR35                                       // peer &ln_st_ready[b][k]
    MOV R25, 0x8                                        // expect_tx = 8 B
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R45+URZ], R25     // peer expect_tx 8B
    @P4 STAS.64 [R44.64], R34                           // mcast {inv_rms,shift}->CTA0
    UIADD3 UR31, UPT, UPT, UR31, 0x1, URZ               // ++k (ln1 -> ln2)
    UISETP.LT.U32.AND UP5, UPT, UR31, 0x2, UPT          // k < 2?
    BRA.U UP5, pp_w15_c1_ln_loop                        // compute ln2 stats
    BRA.U !UP6, pp_w15_next_layer                       // r>=48 skips mlp[2..3]
    UMOV UR31, 0x5                                      // CTA 1 (UP6): mlp[2..3] (cid = 5,6)
    UMOV UR14, 0x7                                      // end cid = 7
    UMOV UR15, 0x1                                      // step cid = 1

    // ---- Shared chunk loader: poll 3x LDG.128 -> local STS.128 + peer STAS.128 ----
    pp_w15_chunk_loop:
    UISETP.EQ.U32.AND UP0, UPT, UR31, URZ, UPT          // ln1
    UISETP.EQ.U32.AND UP1, UPT, UR31, 0x1, UPT          // attn
    UISETP.EQ.U32.AND UP2, UPT, UR31, 0x2, UPT          // ln2
    UIADD3 UR33, UPT, UPT, UR31, -0x3, URZ              // mlp_sub = cid - 3
    UIMAD UR32, UR22, 0x1800, UR54                      // layer*0x1800 + act_set
    UIMAD UR32, UR33, 0x600, UR32                       // + mlp_sub * 0x600
    UIADD3 UR32, UPT, UPT, UR32, 0x21000, URZ           // + mlp_act base
    UIMAD UR34, UR22, 0x1000, UR54                      // layer*0x1000 + act_set
    @UP0 UIADD3 UR32, UPT, UPT, UR34, 0x0f000, URZ      // ln1: h_scaled[2l]
    UIMAD UR34, UR22, 0x800, UR54                       // layer*0x800 + act_set
    @UP1 UIADD3 UR32, UPT, UPT, UR34, 0x1e000, URZ      // attn: attn_out[l]
    UIMAD UR34, UR22, 0x1000, UR54                      // layer*0x1000 + act_set
    @UP2 UIADD3 UR32, UPT, UPT, UR34, 0x0f800, URZ      // ln2: h_scaled[2l+1]
    UIMAD UR33, UR31, 0x600, UR28                       // local dst = &layer_act[b][cid]
    ULEA UR34, UR31, UR29, 0x3                          // local &act_full[b][cid]
    // Register peer expect_tx = 0x600 before polling so it overlaps LDG RTT
    ULOP3.LUT UR35, UR34, 0x00ffffff, URZ, 0xc0, !UPT   // strip rank bit
    UIADD3 UR35, UPT, UPT, UR35, UR13, URZ              // peer layer_act DSMEM
    MOV R45, UR35                                       // peer &act_full[b][cid]
    ULOP3.LUT UR35, UR33, 0x00ffffff, URZ, 0xc0, !UPT   // strip rank bit
    UIADD3 UR35, UPT, UPT, UR35, UR13, URZ              // peer layer_act DSMEM
    MOV R44, UR35                                       // peer &layer_act[b][cid] (lane 0 base)
    IADD3 R44, R44, R20, RZ                             // peer dst + lane*16
    MOV R25, 0x600                                      // expect_tx = 1,536 B
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R45+URZ], R25     // peer expect_tx 1.5K
    IADD3 R24, R20, UR32, RZ                            // src off = lane*16 + base
    pp_w15_poll3:
    LDG.E.128.STRONG.GPU R32, [R24.U32+UR10] {S4 W0 R- B0,1,2,3,4,5}  // poll seg 0
    LDG.E.128.STRONG.GPU R36, [R24.U32+UR10+0x200] {S4 W1 R- B-}  // poll seg 1
    LDG.E.128.STRONG.GPU R40, [R24.U32+UR10+0x400] {S1 W2 R- B-}  // poll seg 2
    VIMNMX3.U16x2 R22, R32, R33, R34, PT                // min/max 6 BF16->R22
    VIMNMX3.U16x2 R23, R36, R37, R38, PT                // min/max 6 BF16->R23
    VIMNMX3.U16x2 R26, R40, R41, R42, PT                // min/max 6 BF16->R26
    VIMNMX3.U16x2 R22, R22, 0x10001, R35, PT            // chk +0.0 sentinel
    VIMNMX3.U16x2 R23, R23, 0x10001, R39, PT            // chk +0.0 sentinel
    VIMNMX3.U16x2 R26, R26, 0x10001, R43, PT            // chk +0.0 sentinel
    ISETP.NE.U32.AND P0, PT, R22, 0x10001, PT           // P0 = seg unwritten
    ISETP.NE.U32.AND P1, PT, R23, 0x10001, PT           // P1 = seg unwritten
    ISETP.NE.U32.AND P2, PT, R26, 0x10001, PT           // P2 = seg unwritten
    PLOP3.LUT P3, PT, P0, P1, P2, 0xfe, 0x0             // P3 = any seg unwritten
    @P3 BRA.U.ANY pp_w15_poll3                          // retry until 1.5K live
    STS.128 [R20+UR33], R32                             // store chunk seg 0 -> SMEM
    STS.128 [R20+UR33+0x200], R36                       // store chunk seg 1 -> SMEM
    STS.128 [R20+UR33+0x400], R40                       // store chunk seg 2 -> SMEM
    FENCE.VIEW.ASYNC.S                                  // order STS before act_full
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR34], RZ        // Wake local W12 BEFORE peer STAS.128
    STAS.128 [R44.64], R32                              // mcast seg 0 -> peer CTA
    STAS.128 [R44.64+0x200], R36                        // mcast seg 1 -> peer CTA
    STAS.128 [R44.64+0x400], R40                        // mcast seg 2 -> peer CTA
    // Profiler timestamp for QKV/O/FC/DOWN start (rank==0, step==1)
    UIADD3 UR31, UPT, UPT, UR31, UR15, URZ              // cid += step
    UISETP.LT.U32.AND UP5, UPT, UR31, UR14, UPT         // cid < end?
    BRA.U UP5, pp_w15_chunk_loop                        // load next chunk
    pp_w15_next_layer:
    UIADD3 UR22, UPT, UPT, UR22, 0x1, URZ               // ++local_layer
    UISETP.LT.U32.AND UP5, UPT, UR22, UR4, UPT          // layer < half_l?
    BRA.U UP5, pp_w15_layer_loop                        // next layer on die

    // ---- LM activation chunk (CTA 0) + Final LN stats (CTA 1) in parallel ----
    USHF.R.U32.HI UR27, URZ, 0x1, UR20                  // lap_lm = step >> 1
    USHF.L.U32 UR27, UR27, 0x1f, URZ                    // expect_phase = lap<<31
    ULEA UR30, UR21, UR16, 0x3                          // SMEM base + (step&1)*8
    MOV R25, UR27                                       // expect_phase -> R25
    pp_w15_wait_lmfree:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR30+0x0a8], R25  // lm_free[step&1] (+0x0a8)
    @!P0 BRA.U.ANY pp_w15_wait_lmfree                   // wait local W12 free LM
    UIADD3 UR34, UPT, UPT, UR30, 0x180, URZ             // &cl_lmfree[step&1]
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR34], RZ        // arrive local cl_lmfree
    ULOP3.LUT UR34, UR34, 0x00ffffff, URZ, 0xc0, !UPT   // strip rank bit
    UIADD3 UR34, UPT, UPT, UR34, UR13, URZ              // peer cl_lmfree DSMEM
    @P4 SYNCS.ARRIVE.TRANS64.RED.A1T0 RZ, [UR34], RZ    // arrive peer cl_lmfree
    pp_w15_wait_cl_lmfree:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR30+0x180], R25  // poll cl_lmfree
    @!P0 BRA.U.ANY pp_w15_wait_cl_lmfree                // wait both CTAs free LM
    UISETP.NE.U32.AND UP0, UPT, UR12, URZ, UPT          // CTA 1?
    BRA.U UP0, pp_w15_c1_final_ln                       // CTA 1 runs final LN stats
    UIMAD UR32, UR4, 0x1000, UR54                       // 2*half_l * 0x800 + act_set
    UIADD3 UR32, UPT, UPT, UR32, 0x0f000, URZ           // h_scaled[2*half_l]
    UIMAD UR33, UR21, 0x600, UR16                       // (step&1)*0x600 + sm_base
    UIADD3 UR33, UPT, UPT, UR33, 0x1600, URZ            // &lm_act[step&1]
    UIADD3 UR34, UPT, UPT, UR30, 0x0b8, URZ             // local &lm_act_full[step&1]
    ULOP3.LUT UR35, UR34, 0x00ffffff, URZ, 0xc0, !UPT   // strip rank bit
    UIADD3 UR35, UPT, UPT, UR35, UR13, URZ              // peer lm_act addr
    MOV R45, UR35                                       // R45 = peer lm_act_full
    ULOP3.LUT UR35, UR33, 0x00ffffff, URZ, 0xc0, !UPT   // strip rank bit
    UIADD3 UR35, UPT, UPT, UR35, UR13, URZ              // peer lm_act addr
    MOV R44, UR35                                       // R44 = peer lm_act base
    IADD3 R44, R44, R20, RZ                             // peer lm_act + lane*16
    MOV R25, 0x600                                      // expect_tx = 1,536 B
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R45+URZ], R25     // peer expect_tx 1.5K
    IADD3 R24, R20, UR32, RZ                            // src off = lane*16 + base
    pp_w15_poll_lm:
    LDG.E.128.STRONG.GPU R32, [R24.U32+UR10] {S4 W0 R- B0,1,2,3,4,5}  // poll seg 0
    LDG.E.128.STRONG.GPU R36, [R24.U32+UR10+0x200] {S4 W1 R- B-}  // poll seg 1
    LDG.E.128.STRONG.GPU R40, [R24.U32+UR10+0x400] {S1 W2 R- B-}  // poll seg 2
    VIMNMX3.U16x2 R22, R32, R33, R34, PT                // min/max 6 BF16->R22
    VIMNMX3.U16x2 R23, R36, R37, R38, PT                // min/max 6 BF16->R23
    VIMNMX3.U16x2 R26, R40, R41, R42, PT                // min/max 6 BF16->R26
    VIMNMX3.U16x2 R22, R22, 0x10001, R35, PT            // chk +0.0 sentinel
    VIMNMX3.U16x2 R23, R23, 0x10001, R39, PT            // chk +0.0 sentinel
    VIMNMX3.U16x2 R26, R26, 0x10001, R43, PT            // chk +0.0 sentinel
    ISETP.NE.U32.AND P0, PT, R22, 0x10001, PT           // P0 = seg unwritten
    ISETP.NE.U32.AND P1, PT, R23, 0x10001, PT           // P1 = seg unwritten
    ISETP.NE.U32.AND P2, PT, R26, 0x10001, PT           // P2 = seg unwritten
    PLOP3.LUT P3, PT, P0, P1, P2, 0xfe, 0x0             // P3 = any seg unwritten
    @P3 BRA.U.ANY pp_w15_poll_lm                        // retry until 1.5K live
    STS.128 [R20+UR33], R32                             // store LM seg 0 -> SMEM
    STS.128 [R20+UR33+0x200], R36                       // store LM seg 1 -> SMEM
    STS.128 [R20+UR33+0x400], R40                       // store LM seg 2 -> SMEM
    FENCE.VIEW.ASYNC.S                                  // order STS before mbar arrive
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR34], RZ        // wake local W12 LM
    STAS.128 [R44.64], R32                              // mcast LM seg 0 -> peer CTA
    STAS.128 [R44.64+0x200], R36                        // mcast LM seg 1 -> peer CTA
    STAS.128 [R44.64+0x400], R40                        // mcast LM seg 2 -> peer CTA
    BRA.U pp_w15_lm_done                                // wait argmax_done

    pp_w15_c1_final_ln:
    USHF.L.U32 UR36, UR4, 0x1, URZ                      // ln_idx = 2 * half_l
    UIADD3 UR38, UPT, UPT, UR30, 0x158, URZ             // &ln_st_lm_rdy[step&1] (mbar 43..44)
    UIADD3 UR37, UPT, UPT, UR30, 0x7b0, URZ             // &ln_st_smem[4 + step&1] (+0x7b0)
    UIMAD UR39, UR36, 0x200, UR54                       // ln_idx * 512 + act_set
    UIADD3 UR39, UPT, UPT, UR39, 0x100, URZ             // + ln_part (+0x100)
    SHF.L.U32 R26, R17, 0x3, RZ                         // lane * 8 B ({s1,s2} pair)
    IADD3 R26, R26, UR39, RZ                            // ln_part[final][lane] off
    pp_w15_poll_lnp:
    LDG.E.64.STRONG.GPU R32, [R26.U32+UR10] {S4 W0 R- B0,1,2,3,4,5}  // poll pairs 0..31
    @P5 LDG.E.64.STRONG.GPU R34, [R26.U32+UR10+0x100] {S1 W1 R- B-}  // poll pairs 32..47
    VIMNMX3.U32 R22, R32, R33, R33, PT                  // 0 iff either word == 0
    ISETP.EQ.U32.AND P0, PT, R22, RZ, PT                // pair 0..31 unwritten?
    @P5 VIMNMX3.U32 R23, R34, R35, R35, PT              // check pairs 32..47
    @P5 ISETP.EQ.U32.OR P0, PT, R23, RZ, P0             // any pair unwritten?
    @P0 BRA.U.ANY pp_w15_poll_lnp                       // retry until 48 pairs live
    @!P5 MOV R34, RZ                                    // mask inactive s1 (lane>=16)
    @!P5 MOV R35, RZ                                    // mask inactive s2 (lane>=16)
    FADD.FTZ R32, R32, R34                              // LN s1 += pair+32 s1
    FADD.FTZ R33, R33, R35                              // LN s2 += pair+32 s2
    SHFL.BFLY PT, R34, R32, 0x10, 0x1f                  // LN s1 bfly lane^16
    SHFL.BFLY PT, R35, R33, 0x10, 0x1f                  // LN s2 bfly lane^16
    FADD.FTZ R32, R32, R34                              // LN s1 += bfly^16
    FADD.FTZ R33, R33, R35                              // LN s2 += bfly^16
    SHFL.BFLY PT, R34, R32, 0x8, 0x1f                   // LN s1 bfly lane^8
    SHFL.BFLY PT, R35, R33, 0x8, 0x1f                   // LN s2 bfly lane^8
    FADD.FTZ R32, R32, R34                              // LN s1 += bfly^8
    FADD.FTZ R33, R33, R35                              // LN s2 += bfly^8
    SHFL.BFLY PT, R34, R32, 0x4, 0x1f                   // LN s1 bfly lane^4
    SHFL.BFLY PT, R35, R33, 0x4, 0x1f                   // LN s2 bfly lane^4
    FADD.FTZ R32, R32, R34                              // LN s1 += bfly^4
    FADD.FTZ R33, R33, R35                              // LN s2 += bfly^4
    SHFL.BFLY PT, R34, R32, 0x2, 0x1f                   // LN s1 bfly lane^2
    SHFL.BFLY PT, R35, R33, 0x2, 0x1f                   // LN s2 bfly lane^2
    FADD.FTZ R32, R32, R34                              // LN s1 += bfly^2
    FADD.FTZ R33, R33, R35                              // LN s2 += bfly^2
    SHFL.BFLY PT, R34, R32, 0x1, 0x1f                   // LN s1 bfly lane^1
    SHFL.BFLY PT, R35, R33, 0x1, 0x1f                   // LN s2 bfly lane^1
    FADD.FTZ R32, R32, R34                              // LN s1 += bfly^1
    FADD.FTZ R33, R33, R35                              // LN s2 += bfly^1
    LDCU.64 UR40, c[0x3][0x250]                         // {1/768, 1e-5f}
    FMUL.FTZ R32, R32, UR40                             // mean = sum1 / 768
    FMUL.FTZ R33, R33, UR40                             // E[x^2] = sum2 / 768
    FMUL.FTZ R34, R32, R32                              // mean^2
    FADD.FTZ R33, R33, -R34                             // var = E[x^2] - mean^2
    FMNMX R33, R33, RZ, !PT                             // clamp var >= 0.0f
    FADD.FTZ R33, R33, UR41                             // var + eps (1e-5f)
    MUFU.RSQ R34, R33                                   // inv_rms = rsqrt(var+eps)
    FMUL.FTZ R35, -R32, R34                             // shift = -mean * inv_rms
    @P4 STS.64 [UR37], R34                              // store local final LN stats
    FENCE.VIEW.ASYNC.S                                  // order STS before mbar arrive
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR38], RZ        // wake local W8..11 LM
    ULOP3.LUT UR35, UR37, 0x00ffffff, URZ, 0xc0, !UPT   // strip rank bit
    UIADD3 UR35, UPT, UPT, UR35, UR13, URZ              // peer ln_st_lm_rdy addr
    MOV R44, UR35                                       // R44 = peer ln_st_smem
    ULOP3.LUT UR35, UR38, 0x00ffffff, URZ, 0xc0, !UPT   // strip rank bit
    UIADD3 UR35, UPT, UPT, UR35, UR13, URZ              // peer ln_st_lm_rdy addr
    MOV R45, UR35                                       // R45 = peer ln_st_lm_rdy
    MOV R25, 0x8                                        // expect_tx = 8 B
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R45+URZ], R25     // peer expect_tx 8B
    @P4 STAS.64 [R44.64], R34                           // mcast final LN -> CTA 0

    // -----------------------------------------------------------------------------------------------------------------
    // W15 STEP BARRIER: poll argmax_done[step&1] (NANOSLEEP backoff), signal step_zero_arr[prev_step] via REDG
    // -----------------------------------------------------------------------------------------------------------------
    pp_w15_lm_done:
    // Wait argmax_done[step & 1] before entering step + 1
    UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ               // ++step
    UISETP.LT.U32.AND UP5, UPT, UR20, UR0, UPT          // step < n_steps?
    BRA.U !UP5, pp_teardown                             // last step done -> teardown
    MOV R27, UR54                                       // argmax_done[prev&1] off
    pp_w15_wait_amx:
    @P4 LDG.E.STRONG.GPU R26, [R27.U32+UR10]            // poll argmax_done
    ISETP.NE.U32.AND P0, PT, R26, RZ, P4                // argmax_done != 0?
    VOTEU.ANY UP5, P0                                   // broadcast ready across warp
    BRA.U UP5, pp_w15_amx_ok                            // argmax ready -> continue
    NANOSLEEP 0x3f                                      // backoff 63 ns
    BRA.U pp_w15_wait_amx                               // retry argmax_done poll
    pp_w15_amx_ok:
    UIADD3 UR39, UPT, UPT, UR20, -0x1, URZ              // prev_step = step - 1
    ULOP3.LUT UR39, UR39, 0xff, URZ, 0xc0, !UPT         // prev_step & 255
    USHF.L.U32 UR39, UR39, 0x2, URZ                     // u32 slot byte offset
    MOV R27, UR39                                       // slot off -> R27
    MOV R25, 0x1                                        // REDG increment = 1
    @P4 REDG.E.ADD.STRONG.GPU [R27.U32+UR10+0x200], R25 // signal W15 done w/ prev ActSet
    BRA.U pp_w15_step_loop                              // begin next decode step

    // =================================================================================================================
    // ENGINE 5: [W8..11] Deferred-LN QKV/FC, Residual+Bias+LN O/DOWN (PP Handoffs!), 4w/12w MHA, LM & STEP_END Embed
    //   Persistent URs: UR18=q (0..3), UR19=tq_seq, UR20=d_idx, UR21=last_ln_key, UR22=s, UR23=neg_t,
    //                   UR26:27={best_val,best_tok}, UR28=w011_bar_ph, UR30=w811_bar_ph, UR32=zeroed_step
    // =================================================================================================================
    pp_eng_w811:
    ULOP3.LUT UR18, UR17, 0x3, URZ, 0xc0, !UPT          // q = warp & 3
    LOP3.LUT R21, R17, 0x1c, RZ, 0xc0, !PT              // lane & 0x1c (j<<2)
    SHF.R.U32.HI R21, RZ, 0x2, R21                      // j = lane >> 2
    LOP3.LUT R20, R17, 0x3, RZ, 0xc0, !PT               // r4 = lane & 3
    ISETP.LT.U32.AND P5, PT, R17, 0x4, PT               // P5 = (lane < 4)
    ISETP.EQ.U32.AND P3, PT, RZ, UR18, P4               // P3 = (q == 0 && lane == 0)
    UMOV UR20, URZ                                      // d_idx = 0
    UMOV UR21, -0x1                                     // last_ln_key = -1
    UMOV UR22, URZ                                      // inv_rms cache = 0
    UMOV UR23, URZ                                      // shift cache = 0
    UMOV UR28, URZ                                      // w011_bar_phase = 0
    UMOV UR30, URZ                                      // w811_bar_phase = 0
    UMOV UR32, URZ                                      // zeroed_step = 0
    LDCU.64 UR26, c[0x3][0x240]                         // {best_val=-1e30f, best_tok=0}
    BRA.U pp_tq_dequeue                                 // enter shared task dequeue

    pp_w811_dispatch:
    UISETP.GE.U32.AND UP0, UPT, UR47, 0x5, UPT          // LM / SE / DONE?
    UISETP.LT.U32.AND UP0, UPT, UR32, UR52, UP0         // prev ActSet not zeroed?
    BRA.U UP0, pp_w811_zero_prev_actset                 // amortized zero prev ActSet
    pp_w811_after_zero:
    ULOP3.LUT UR53, UR52, 0x1, URZ, 0xc0, !UPT          // step_parity = step & 1
    UIMAD UR54, UR53, 0x30000, URZ                      // (step&1) * 192 KiB
    UIADD3 UR54, UPT, UPT, UR54, 0x1000, URZ            // act_set_off
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x1, UPT          // KIND_ATTN -> 4w/12w MHA
    BRA.U UP0, pp_mha_4w                                // KIND_ATTN -> 4w/12w MHA
    UISETP.GE.U32.AND UP0, UPT, UR47, 0x6, UPT          // STEP_END / DONE
    BRA.U UP0, pp_w811_step_end                         // STEP_END/DONE -> argmax
    UISETP.EQ.U32.AND UP2, UPT, UR47, 0x2, UPT          // O
    UISETP.EQ.U32.AND UP3, UPT, UR47, 0x4, UPT          // DOWN
    UPLOP3.LUT UP0, UPT, UP2, UP3, UPT, 0xfc, 0x0       // is_res = O || DOWN
    UISETP.EQ.U32.AND UP4, UPT, UR47, 0x3, UPT          // FC
    UISETP.EQ.U32.AND UP5, UPT, UR47, 0x5, UPT          // LM
    @UP5 UMOV UR31, UR50                                // LM tiles remaining in batch
    UIMAD UR33, UR49, 0x10, URZ                         // tile_idx * 16 rows
    ULEA UR33, UR18, UR33, 0x2                          // out_row_base = tile*16 + q*4
    LDCU.64 UR38, c[0x0][0x3a0]                         // aux ptr
    UMOV UR34, URZ                                      // clear is_non_res temp
    @!UP0 UMOV UR34, 0x1                                // is_non_res = 1
    ISETP.NE.U32.AND P6, PT, RZ, UR34, P5               // P6 = (!is_res && lane < 4)
    BRA.U UP0, pp_w811_res_prefetch                     // O/DOWN prefetch res+bias
    UMOV UR34, 0x474                                    // aux_offs[13] = qkv_cgb_d0
    @UP4 UMOV UR34, 0x47c                               // aux_offs[15] = fc_cgb_d0
    @UP5 UMOV UR34, 0x484                               // aux_offs[17] = lm_cgb_d0
    ULEA UR34, UR24, UR34, 0x2                          // + side * 4
    UIADD3 UR34, UPT, UPT, UR16, UR34, URZ              // SMEM &aux_offs[idx]
    LDS R68, [UR34]                                     // load cgb base offset
    UMOV UR35, 0x4800                                   // QKV cgb layer stride = 2304 * 8
    @UP4 UMOV UR35, 0x6000                              // FC  cgb layer stride = 3072 * 8
    @UP5 UMOV UR35, URZ                                 // LM cgb stride = 0
    UIMAD UR35, UR48, UR35, URZ                         // layer * cgb_layer_stride
    R2UR UR34, R68                                      // cgb base off -> UR34
    UIADD3 UR35, UPT, UPT, UR34, UR35, URZ              // total cgb byte off
    UIMAD.WIDE.U32 UR38, UR35, 0x1, UR38                // UR38:39 = cgb_layer_base

    // -----------------------------------------------------------------------------------------------------------------
    // W8..11 TMEM DRAIN: prefetch {c_gamma,c_beta}, wait d_full, LDTM.x8, early d_empty, 3x FSEL + SHFL.BFLY dot
    // -----------------------------------------------------------------------------------------------------------------
    pp_w811_drain_tmem:
    IADD3 R24, R20, UR33, RZ                            // out_row = tile*16 + q*4 + (lane&3)
    SHF.L.U32 R66, R24, 0x3, RZ                         // out_row * 8 B
    IADD3 R68, P0, PT, R66, UR38, RZ                    // cgb elem ptr lo
    IADD3.X R69, PT, PT, RZ, UR39, RZ, P0, !PT          // cgb elem ptr hi
    @P6 LDG.E.64 R70, desc[UR42][R68.64]                // {c_gamma, c_beta}
    ULOP3.LUT UR40, UR20, 0x1, URZ, 0xc0, !UPT          // d_slot = d_idx & 1
    ULEA UR56, UR40, UR16, 0x3                          // &d_full (+0x20), &d_empty (+0x30)
    USHF.R.U32.HI UR57, URZ, 0x1, UR20                  // d_lap = d_idx >> 1
    ULEA UR40, UR40, 0x60, 0x4                          // d_col = 96 + d_slot * 16
    USHF.L.U32 UR57, UR57, 0x1f, URZ                    // d_full expect_phase
    MOV R23, UR57                                       // expect_phase -> R23
    pp_w811_wait_df:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR56+0x20], R23 // poll d_full
    @!P0 BRA.U.ANY pp_w811_wait_df                      // spin until W12 finishes D
    LDTM.x8 R32, tmem[UR40]                             // drain 8 FP32 diag cols
    UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ               // ++d_idx
    LOP3.LUT P0, RZ, R21, 0x1, RZ, 0xc0, !PT            // P0 = j bit 0
    LOP3.LUT P1, RZ, R21, 0x2, RZ, 0xc0, !PT            // P1 = j bit 1
    LOP3.LUT P2, RZ, R21, 0x4, RZ, 0xc0, !PT            // P2 = j bit 2
    FSEL R32, R32, R33, !P0                             // mux cols (0,1) by j[0]
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR56+0x30], RZ   // Release d_empty[d_slot] early!
    FSEL R34, R34, R35, !P0                             // mux cols (2,3) by j[0]
    FSEL R37, R36, R37, !P0                             // mux cols (4,5) by j[0]
    FSEL R39, R38, R39, !P0                             // mux cols (6,7) by j[0]
    FSEL R32, R37, R32, P2                              // mux {0..3} vs {4..7}
    FSEL R35, R39, R34, P2                              // mux high pair by j[2]
    FSEL R32, R32, R35, !P1                             // final diag d[lane, j]
    SHFL.BFLY PT, R33, R32, 0x4, 0x1f                   // reduce j XOR 4
    USHF.L.U32 UR40, UR48, 0x1, URZ                     // ln_idx = 2*layer (ln1)
    @UP4 UIADD3 UR40, UPT, UPT, UR40, 0x1, URZ          // FC: ln_idx = 2*l+1
    @UP5 USHF.L.U32 UR40, UR4, 0x1, URZ                 // LM ln_idx = 2 * half_l
    FADD.FTZ R32, R32, R33                              // dot += partner (j^2)
    SHFL.BFLY PT, R33, R32, 0x8, 0x1f                   // reduce j XOR 2
    ULEA UR56, UR52, UR40, 0x8                          // ln_key = (step << 8) | ln_idx
    UISETP.NE.U32.AND UP6, UPT, UR56, UR21, !UP0        // LN stats miss?
    FADD.FTZ R32, R32, R33                              // dot += partner (j^2)
    SHFL.BFLY PT, R33, R32, 0x10, 0x1f                  // reduce j XOR 1
    FADD.FTZ R32, R32, R33                              // reduced dot product in R32 (lanes 0..3)
    BRA.U UP0, pp_epi_res_common                        // O/DOWN -> res+bias+LN
    BRA.U UP6, pp_w811_fetch_ln_st_cold                 // fetch LN stats cold
    pp_w811_apply_ln_st:
    @P5 FMUL.FTZ R32, R32, UR22                         // dot * inv_rms
    @P5 FFMA.FTZ R32, R70, UR23, R32                    // + c_gamma * shift
    @P5 FADD.FTZ R32, R32, R71                          // + c_beta (final logit/h)
    UISETP.EQ.U32.AND UP1, UPT, UR47, URZ, UPT          // KIND_QKV?
    BRA.U UP1, pp_epi_qkv                               // -> QKV epilogue
    UISETP.EQ.U32.AND UP1, UPT, UR47, 0x3, UPT          // KIND_FC?
    BRA.U UP1, pp_epi_fc                                // -> FC gelu_new epilogue

    // ---- LM Epilogue (kind == 5): running argmax + final-step logits_out ----
    UIMAD UR35, UR24, 0x6230, URZ                       // side * 25136
    IADD3 R24, R24, UR35, RZ                            // global vocab token id
    ISETP.LT.U32.AND P0, PT, R24, 0xc451, P5            // < 50257 && lane < 4
    UIADD3 UR35, UPT, UPT, UR0, -0x1, URZ               // last_step = n_steps-1
    UISETP.EQ.U32.AND UP1, UPT, UR52, UR35, UPT         // is final step?
    BRA.U !UP1, pp_epi_lm_no_wr                         // skip logits_out store
    LDCU.64 UR36, c[0x0][0x3c8]                         // logits_out
    SHF.L.U32 R26, R24, 0x2, RZ                         // tok * 4 B
    IADD3 R26, P1, PT, R26, UR36, RZ                    // logits_out[tok] lo
    IADD3.X R27, PT, PT, RZ, UR37, RZ, P1, !PT          // logits_out hi
    @P0 STG.E.STRONG.GPU [R26.64], R32                  // write final FP32 logit
    pp_epi_lm_no_wr:
    LDCU UR35, c[0x3][0x240]                            // -1e30f
    @!P0 MOV R32, UR35                                  // pad oob/inactive lane -1e30
    SHFL.BFLY PT, R34, R32, 0x2, 0x1f                   // partner val (lane^2)
    SHFL.BFLY PT, R35, R24, 0x2, 0x1f                   // partner tok (lane^2)
    ISETP.LT.U32.AND P1, PT, R35, 0xc451, PT            // partner tok < 50257?
    ISETP.LT.U32.AND P2, PT, R35, R24, P1               // tie-break: lower tok
    FSETP.EQ.FTZ.AND P2, PT, R34, R32, P2               // val equal & lower tok
    FSETP.GT.FTZ.OR  P2, PT, R34, R32, P2               // or strictly greater val
    @!P0 ISETP.NE.U32.AND P2, PT, RZ, RZ, P1            // take valid partner
    FSEL R32, R34, R32, P2                              // winner logit val
    SEL  R24, R35, R24, P2                              // winner token id
    PLOP3.LUT P0, PT, P0, P1, PT, 0xfc, 0x0             // either valid?
    SHFL.BFLY PT, R34, R32, 0x1, 0x1f                   // partner val (lane^1)
    SHFL.BFLY PT, R35, R24, 0x1, 0x1f                   // partner tok (lane^1)
    ISETP.LT.U32.AND P1, PT, R35, 0xc451, PT            // partner tok < 50257?
    ISETP.LT.U32.AND P2, PT, R35, R24, P1               // tie-break: lower tok
    FSETP.EQ.FTZ.AND P2, PT, R34, R32, P2               // val equal & lower tok
    FSETP.GT.FTZ.OR  P2, PT, R34, R32, P2               // or strictly greater val
    @!P0 ISETP.NE.U32.AND P2, PT, RZ, RZ, P1            // take valid partner
    FSEL R32, R34, R32, P2                              // winner logit val
    SEL  R24, R35, R24, P2                              // winner token id
    PLOP3.LUT P0, PT, P0, P1, PT, 0xfc, 0x0             // either valid?
    MOV R36, UR26                                       // running best_val -> R36
    MOV R37, UR27                                       // running best_tok -> R37
    ISETP.LT.U32.AND P2, PT, R24, R37, P0               // tie-break vs running
    FSETP.EQ.FTZ.AND P2, PT, R32, R36, P2               // equal & lower tok?
    FSETP.GT.FTZ.OR  P2, PT, R32, R36, P2               // or new max logit?
    FSEL R36, R32, R36, P2                              // update best_val
    SEL  R37, R24, R37, P2                              // update best_tok
    @P4 R2UR UR26, R36                                  // commit UR26 = best_val
    @P4 R2UR UR27, R37                                  // commit UR27 = best_tok
    UIADD3 UR31, UPT, UPT, UR31, -0x1, URZ              // --LM tiles left
    UISETP.NE.U32.AND UP1, UPT, UR31, URZ, UPT          // more LM tiles?
    @UP1 UIMAD UR33, UR6, 0x10, UR33                    // next tile out_row_base += die_sms*16
    BRA.U UP1, pp_w811_drain_tmem                       // drain next LM tile
    BRA.U pp_tq_dequeue                                 // LM batch done -> next task

    // -----------------------------------------------------------------------------------------------------------------
    // W8..11 COLD LN STATS: wait ln_st_ready[b][k] / ln_st_lm_rdy[b], load {inv_rms, -mean*inv_rms} from SMEM
    // -----------------------------------------------------------------------------------------------------------------
    pp_w811_fetch_ln_st_cold:
    UMOV UR21, UR56                                     // cache last_ln_key
    UIMAD UR35, UR52, UR4, UR48                         // epoch
    ULOP3.LUT UR36, UR35, 0x1, URZ, 0xc0, !UPT          // b = epoch & 1
    USHF.L.U32 UR36, UR36, 0x1, URZ                     // b * 2
    @UP4 UIADD3 UR36, UPT, UPT, UR36, 0x1, URZ          // FC: slot b*2+1
    USHF.R.U32.HI UR37, URZ, 0x1, UR35                  // lap = epoch >> 1
    @UP5 ULOP3.LUT UR36, UR52, 0x1, URZ, 0xc0, !UPT     // LM: step&1
    @UP5 UIADD3 UR36, UPT, UPT, UR36, 0x4, URZ          // LM slot 4..5
    @UP5 USHF.R.U32.HI UR37, URZ, 0x1, UR52             // LM lap = step>>1
    USHF.L.U32 UR37, UR37, 0x1f, URZ                    // expect_phase = lap<<31
    MOV R25, UR37                                       // expect_phase -> R25
    ULEA UR36, UR36, UR16, 0x3                          // SMEM base + slot*8
    pp_w811_wait_ln_st:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR36+0x138], R25  // poll ln_st_ready
    @!P0 BRA.U.ANY pp_w811_wait_ln_st                   // spin until W15 publishes
    LDS.64 R34, [UR36+0x790]                            // load {inv_rms, shift}
    R2UR UR22, R34                                      // cache UR22 = inv_rms
    R2UR UR23, R35                                      // cache UR23 = -mean*inv_rms
    BRA.U pp_w811_apply_ln_st                           // apply deferred LN

    // ---- QKV Epilogue (kind == 0): write 4 BF16 to qkv_out[l] (+0x16000) ----
    pp_epi_qkv:
    SHFL.DOWN PT, R33, R32, 0x1, 0x1f                   // gather odd row F32
    F2FP.BF16.F32.PACK_AB R36, R33, R32                 // pack 2 F32 -> BF16x2
    HSET2.BF16_V2.EQ.AND R23, R36, RZ.H0_H0, PT         // detect +0.0 BF16
    LOP3.LUT R36, R36, 0x80008000, R23, 0xf8, !PT       // map +0.0 -> -0.0
    SHFL.DOWN PT, R37, R36, 0x2, 0x1f                   // gather rows 2..3 BF16x2
    UIMAD UR35, UR48, 0x1400, UR54                      // layer*0x1400 + act_set
    UIADD3 UR35, UPT, UPT, UR35, 0x16000, URZ           // + qkv_out (+0x16000)
    USHF.L.U32 UR36, UR33, 0x1, URZ                     // out_row_base * 2 B
    UIADD3 UR35, UPT, UPT, UR35, UR36, URZ              // final qkv_out byte off
    MOV R30, UR35                                       // store off -> R30
    @P4 STG.E.64.STRONG.GPU [R30.U32+UR10], R36         // write 4 BF16 to qkv_out
    BRA.U pp_tq_dequeue                                 // QKV done -> dequeue next

    // ---- FC Epilogue (kind == 3): gelu_new -> write 4 BF16 to mlp_act[l] (+0x21000) ----
    pp_epi_fc:
    LDCU.64 UR36, c[0x3][0x248]                         // {sqrt(2/pi), 0.044715}
    FMUL.FTZ R34, R32, R32                              // x^2
    FMUL.FTZ R34, R34, R32                              // x * (1 + tanh(...))
    FFMA.FTZ R34, R34, UR37, R32                        // x + 0.044715 * x^3
    FMUL.FTZ R34, R34, UR36                             // sqrt(2/pi) * (x + c*x^3)
    MUFU.TANH R34, R34                                  // tanh(...) fast SFU
    FADD.FTZ R34, R34, 1.0                              // 1 + tanh(...)
    FMUL.FTZ R34, R34, R32                              // x * (1 + tanh(...))
    FMUL.FTZ R32, R34, 0.5                              // gelu_new(x) = 0.5 * ...
    SHFL.DOWN PT, R33, R32, 0x1, 0x1f                   // gather odd row F32
    F2FP.BF16.F32.PACK_AB R36, R33, R32                 // pack 2 F32 -> BF16x2
    HSET2.BF16_V2.EQ.AND R23, R36, RZ.H0_H0, PT         // detect +0.0 BF16
    LOP3.LUT R36, R36, 0x80008000, R23, 0xf8, !PT       // map +0.0 -> -0.0
    SHFL.DOWN PT, R37, R36, 0x2, 0x1f                   // gather rows 2..3 BF16x2
    UIMAD UR35, UR48, 0x1800, UR54                      // layer*0x1800 + act_set
    UIADD3 UR35, UPT, UPT, UR35, 0x21000, URZ           // + mlp_act (+0x21000)
    USHF.L.U32 UR36, UR33, 0x1, URZ                     // out_row_base * 2 B
    UIADD3 UR35, UPT, UPT, UR35, UR36, URZ              // final mlp_act byte off
    MOV R28, UR35                                       // store off -> R28
    @P4 STG.E.64.STRONG.GPU [R28.U32+UR10], R36         // write 4 BF16 to mlp_act
    BRA.U pp_tq_dequeue                                 // FC done -> dequeue next

    // ---- O / DOWN Epilogue (NO AllReduce! Single-die residual + bias + inline LN + PP handoff!) ----
    pp_epi_res_common:
    // Gather F32x4 into R32..R35 (lane 0)
    SHFL.DOWN PT, R33, R32, 0x1, 0x1f                   // gather row+1 F32
    SHFL.DOWN PT, R34, R32, 0x2, 0x1f                   // gather row+2 F32
    SHFL.DOWN PT, R35, R32, 0x3, 0x1f                   // gather row+3 F32
    BRA.U !UP1, pp_epi_hprev_ready                      // internal residual already in R40..R43
    BRA.U pp_epi_chk_hprev                              // check external h_prev[0]
    pp_epi_poll_hprev:
    @P4 LDG.E.128.STRONG.GPU R40, [R27.U32+UR10]        // poll h_prev[0] F32x4
    pp_epi_chk_hprev:
    VIMNMX3.U32 R25, R40, R41, R42, PT                  // check words 0..2 != 0
    VIMNMX3.U32 R25, R25, R43, R25, PT                  // include word 3
    ISETP.EQ.U32.AND P0, PT, R25, RZ, P4                // any float == +0.0f?
    @P0 BRA.U.ANY pp_epi_poll_hprev                     // retry until h_prev ready
    pp_epi_hprev_ready:
    @P4 FADD.FTZ R32, R32, R40                          // h[0] = out[0] + res[0]
    @P4 FADD.FTZ R33, R33, R41                          // h[1] = out[1] + res[1]
    @P4 FADD.FTZ R34, R34, R42                          // h[2] = out[2] + res[2]
    @P4 FADD.FTZ R35, R35, R43                          // h[3] = out[3] + res[3]
    SHF.L.U32 R50, R44, 0x10, RZ                        // unpack bias[0] BF16->F32
    LOP3.LUT  R51, R44, 0xffff0000, RZ, 0xc0, !PT       // unpack bias[1] -> F32
    SHF.L.U32 R52, R45, 0x10, RZ                        // unpack bias[2] BF16->F32
    LOP3.LUT  R53, R45, 0xffff0000, RZ, 0xc0, !PT       // unpack bias[3] -> F32
    @P4 FADD.FTZ R32, R32, R50                          // h[0] += bias[0]
    @P4 FADD.FTZ R33, R33, R51                          // h[1] += bias[1]
    @P4 FADD.FTZ R34, R34, R52                          // h[2] += bias[2]
    @P4 FADD.FTZ R35, R35, R53                          // h[3] += bias[3]
    // {s1=R36, s2=R37} for these 4 elems + BF16 h_scaled = bf16(h_new * gamma) -> R48:49
    @P4 FADD.FTZ R36, R32, R33                          // s1 = h[0] + h[1]
    @P4 FADD.FTZ R38, R34, R35                          // h[2] + h[3]
    @P4 FADD.FTZ R36, R36, R38                          // s1 = sum(h[0..3])
    @P4 FMUL.FTZ R37, R32, R32                          // s2 = h[0]^2
    @P4 FFMA.FTZ R37, R33, R33, R37                     // s2 += h[1]^2
    @P4 FFMA.FTZ R37, R34, R34, R37                     // s2 += h[2]^2
    @P4 FFMA.FTZ R37, R35, R35, R37                     // s2 += h[3]^2
    SHF.L.U32 R54, R46, 0x10, RZ                        // unpack gamma[0] -> F32
    LOP3.LUT  R55, R46, 0xffff0000, RZ, 0xc0, !PT       // unpack gamma[1] -> F32
    SHF.L.U32 R56, R47, 0x10, RZ                        // unpack gamma[2] -> F32
    LOP3.LUT  R57, R47, 0xffff0000, RZ, 0xc0, !PT       // unpack gamma[3] -> F32
    FMUL.FTZ R54, R32, R54                              // h_new[0] * gamma[0]
    FMUL.FTZ R55, R33, R55                              // h_new[1] * gamma[1]
    FMUL.FTZ R56, R34, R56                              // h_new[2] * gamma[2]
    FMUL.FTZ R57, R35, R57                              // h_new[3] * gamma[3]
    F2FP.BF16.F32.PACK_AB R48, R55, R54                 // pack h_scaled[0..1]
    F2FP.BF16.F32.PACK_AB R49, R57, R56                 // pack h_scaled[2..3]
    // Canonicalize +0.0f->-0.0f & +0.0->-0.0
    @P4 FADD2.FTZ.RM R32, R32.F32x2.HI_LO, -0.0         // canon +0.0f->-0.0f [0..1]
    @P4 FADD2.FTZ.RM R34, R34.F32x2.HI_LO, -0.0         // canon +0.0f->-0.0f [2..3]
    HSET2.BF16_V2.EQ.AND R24, R48, RZ.H0_H0, PT         // detect +0.0 [0..1]
    HSET2.BF16_V2.EQ.AND R25, R49, RZ.H0_H0, PT         // detect +0.0 [2..3]
    LOP3.LUT R48, R48, 0x80008000, R24, 0xf8, !PT       // canon +0->-0 [0..1]
    LOP3.LUT R49, R49, 0x80008000, R25, 0xf8, !PT       // canon +0->-0 [2..3]
    // Determine destination die & h_dst_idx:
    //   - L(half_l-1) DOWN on Die 0 -> Die 1 h_dst=0 (peer only!)
    //   - L(half_l-1) DOWN on Die 1 -> BOTH dies h_dst=2*half_l (h_scaled + ln_part only!)
    //   - all others                -> own die h_dst_idx
    UIADD3 UR40, UPT, UPT, UR4, -0x1, URZ               // half_l - 1
    UISETP.EQ.U32.AND UP1, UPT, UR48, UR40, UP3         // UP1 = last local layer DOWN
    UISETP.EQ.U32.AND UP6, UPT, UR24, URZ, UP1          // UP6 = Die 0 L5 DOWN (-> Die 1!)
    UISETP.NE.U32.AND UP1, UPT, UR24, URZ, UP1          // UP1 = Die 1 L11 DOWN (-> BOTH dies LM!)
    @UP6 UMOV UR35, URZ                                 // Die 1 h_dst = 0
    // Write h_buf (skipped on Die 1 L11 DOWN); dst1 = peer (D0 L5) else own.
    USEL UR56, UR8, UR10, UP6                           // dst1 ptr lo (peer|own)
    USEL UR57, UR9, UR11, UP6                           // dst1 ptr hi (peer|own)
    BRA.U UP1, pp_epi_res_skip_hbuf                     // Die 1 L11 DOWN skips h_buf
    BRA.U UP6, pp_epi_res_wr_peer_hbuf                  // Die 0 L5 DOWN -> global peer h_buf[0]
    ULEA UR40, UR18, UR16, 0x4                          // internal residual -> local SMEM +0x680
    @P4 STS.128 [UR40+0x680], R32                       // store 16B to SMEM
    BRA.U pp_epi_res_skip_hbuf                          // internal SMEM residual done
    pp_epi_res_wr_peer_hbuf:
    UIMAD UR40, UR35, 0x1000, UR54                      // h_dst * 0x1000 + act_set
    UIADD3 UR40, UPT, UPT, UR40, 0x02000, URZ           // + h_buf (+0x02000)
    UIADD3 UR40, UPT, UPT, UR40, UR37, URZ              // + out_row_base*4
    MOV R26, UR40                                       // peer h_buf[0] off -> R26
    @P4 STG.E.128.STRONG.GPU [R26.U32+UR56], R32        // send h_buf to Die 1
    pp_epi_res_skip_hbuf:
    // Write h_scaled (+ peer Die 0 on Die 1 L11 DOWN)
    UIMAD UR40, UR35, 0x800, UR54                       // h_dst * 0x800 + act_set
    UIADD3 UR40, UPT, UPT, UR40, 0x0f000, URZ           // + h_scaled (+0x0f000)
    UIADD3 UR40, UPT, UPT, UR40, UR36, URZ              // + out_row_base*2
    MOV R26, UR40                                       // h_scaled off -> R26
    @P4 STG.E.64.STRONG.GPU [R26.U32+UR56], R48         // store h_scaled -> dst1
    BRA.U !UP1, pp_epi_res_skip_peer_hs                 // skip Die 0 broadcast
    @P4 STG.E.64.STRONG.GPU [R26.U32+UR8],  R48         // Die1 L11->Die0 h_scaled
    pp_epi_res_skip_peer_hs:
    // Reduce 4 warps' {s1, s2} via w811_bar (smem +0x7d0..+0x7ef) -> write 1 u64 ln_part[h_dst][tile]!
    ULEA UR36, UR18, UR16, 0x3                          // SMEM base + q*8
    @P4 STS.64 [UR36+0x7d0], R36                        // ln_red_smem[q] (+0x7d0..+0x7ef)
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x080], RZ  // w811_bar (mbar 16)
    MOV R25, UR30                                       // w811_bar expect_phase
    pp_epi_res_bar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x080], R25  // poll w811_bar
    @!P0 BRA.U.ANY pp_epi_res_bar                       // wait all 4 warps' {s1,s2}
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT   // flip w811_bar phase
    UISETP.EQ.U32.AND UP2, UPT, UR18, URZ, UPT          // warp q == 0 (W8)?
    BRA.U !UP2, pp_tq_dequeue                           // W9..11 return to dequeue
    @P5 SHF.L.U32 R24, R17, 0x3, RZ                     // q_idx * 8 B (lanes 0..3)
    @P5 LDS.64 R36, [R24+UR16+0x7d0]                    // load {s1,s2} for q=lane
    SHFL.BFLY PT, R38, R36, 0x2, 0x1f                   // reduce s1 (q^2)
    SHFL.BFLY PT, R39, R37, 0x2, 0x1f                   // reduce s2 (q^2)
    FADD.FTZ R36, R36, R38                              // tile total s1 (16 elems)
    FADD.FTZ R37, R37, R39                              // tile total s2 (16 elems)
    SHFL.BFLY PT, R38, R36, 0x1, 0x1f                   // reduce s1 (q^1)
    SHFL.BFLY PT, R39, R37, 0x1, 0x1f                   // reduce s2 (q^1)
    FADD.FTZ R36, R36, R38                              // tile total s1 (16 elems)
    FADD.FTZ R37, R37, R39                              // tile total s2 (16 elems)
    @P4 FADD2.FTZ.RM R36, R36.F32x2.HI_LO, -0.0         // canon +0.0f -> -0.0f
    UIMAD UR36, UR35, 0x200, UR54                       // h_dst * 0x200 + act_set
    UIADD3 UR36, UPT, UPT, UR36, 0x100, URZ             // + ln_part (+0x100)
    ULEA UR36, UR49, UR36, 0x3                          // ln_part[h_dst][tile]
    MOV R24, UR36                                       // ln_part off -> R24
    @P4 STG.E.64.STRONG.GPU [R24.U32+UR56], R36         // write ln_part -> dst1
    BRA.U !UP1, pp_tq_dequeue                           // done -> dequeue next
    @P4 STG.E.64.STRONG.GPU [R24.U32+UR8],  R36         // Die1 L11->Die0 ln_part
    BRA.U pp_tq_dequeue                                 // done -> dequeue next

    // -----------------------------------------------------------------------------------------------------------------
    // W8..11 RES PREFETCH: issue bias/gamma LDG.E.64 + h_local SMEM (or global h_prev[0]) behind UTCHMMA
    // -----------------------------------------------------------------------------------------------------------------
    pp_w811_res_prefetch:
    UIMAD UR31, UR24, UR4, UR48                         // gl = side * half_l + local_layer
    UMOV UR36, 0x464                                    // aux_offs[9] = down_b
    @UP2 UMOV UR36, 0x45c                               // aux_offs[7] = o_b
    UIADD3 UR36, UPT, UPT, UR16, UR36, URZ              // SMEM &aux_offs[o_b|down_b]
    LDS R28, [UR36]                                     // load bias base offset
    LDS R29, [UR16+0x470]                               // aux_offs[12] = ln_w_all
    USHF.L.U32 UR34, UR48, 0x1, URZ                     // h_prev_idx = 2*l (O) or 2*l+1 (DOWN)
    @UP3 UIADD3 UR34, UPT, UPT, UR34, 0x1, URZ          // DOWN: h_prev = 2*l+1
    UIADD3 UR35, UPT, UPT, UR34, 0x1, URZ               // h_dst_idx = h_prev_idx + 1
    USHF.L.U32 UR36, UR33, 0x1, URZ                     // out_row_base * 2 B
    USHF.L.U32 UR37, UR33, 0x2, URZ                     // out_row_base * 4 B
    UIMAD UR40, UR31, 0x600, UR36                       // gl*1536 + out_row_base*2
    IADD3 R28, R28, UR40, RZ                            // bias_off
    USHF.L.U32 UR40, UR31, 0x1, URZ                     // 2 * gl
    @UP2 UIADD3 UR40, UPT, UPT, UR40, 0x1, URZ          // O: 2*gl+1 (ln_2_w[gl])
    @UP3 UIADD3 UR40, UPT, UPT, UR40, 0x2, URZ          // DOWN: 2*gl+2
    UIMAD UR40, UR40, 0x600, UR36                       // ln_idx*1536+row*2
    IADD3 R29, R29, UR40, RZ                            // gamma_off
    @P4 LDG.E.64 R44, [R28.U32+UR38]                    // prefetch bias BF16x4 behind UTCHMMA
    @P4 LDG.E.64 R46, [R29.U32+UR38]                    // prefetch gamma BF16x4 behind UTCHMMA
    UISETP.EQ.U32.AND UP1, UPT, UR48, URZ, UP2          // UP1 = (local_layer == 0 && O)
    BRA.U UP1, pp_w811_pref_ext_hprev                   // l==0 O polls global h_prev
    ULEA UR40, UR18, UR16, 0x4                          // &h_local[q] at SMEM +0x680
    @P4 LDS.128 R40, [UR40+0x680]                       // internal residual from local SMEM
    BRA.U pp_w811_drain_tmem                            // enter TMEM drain
    pp_w811_pref_ext_hprev:
    UIMAD UR40, UR34, 0x1000, UR54                      // h_prev*0x1000 + act_set
    UIADD3 UR40, UPT, UPT, UR40, 0x02000, URZ           // + h_buf (+0x02000)
    UIADD3 UR40, UPT, UPT, UR40, UR37, URZ              // h_prev[0] global offset
    MOV R27, UR40                                       // h_prev[0] off -> R27
    @P4 LDG.E.128.STRONG.GPU R40, [R27.U32+UR10]        // speculative h_prev[0] prefetch
    BRA.U pp_w811_drain_tmem                            // enter TMEM drain

    // ---- Unified 4-Warp / 12-Warp LDG.E.128 MHA (KIND_ATTN == 1, 12 heads, [3,12,64] qkv_out!) ----
    pp_mha_4w:
    UMOV UR58, UR50                                     // sp (0..n_splits-1)
    UMOV UR59, UR51                                     // n_splits (1..5)
    LDCU UR35, c[0x0][0x3e4]                            // pos
    UIADD3 UR35, UPT, UPT, UR35, UR52, URZ              // cur_pos = pos + step
    UISETP.GE.U32.AND UP5, UPT, UR35, 0x80, UPT         // 12w mode when cur_pos >= 128
    UISETP.LT.U32.AND UP6, UPT, UR17, 0x8, UPT          // W0..7 helper
    BRA.U UP6, pp_mha_pa_bar                            // W0..7 skip Q poll
    UISETP.EQ.U32.AND UP0, UPT, UR18, URZ, UPT          // W8 ONLY polls Q[hd] (K/V deferred to B2!)
    BRA.U !UP0, pp_mha_pa_bar                           // W9..11 skip Q poll
    UIMAD UR37, UR48, 0x1400, UR54                      // layer*0x1400 + act_set
    UIADD3 UR37, UPT, UPT, UR37, 0x16000, URZ           // + qkv_out (+0x16000)
    ULEA UR37, UR49, UR37, 0x7                          // qkv_out[l] + hd * 128 B
    SHF.L.U32 R24, R17, 0x2, RZ                         // lane * 4 B (128 B total)
    IADD3 R25, R24, UR37, RZ                            // Q[hd][lane] byte off
    pp_mha_poll_q:
    LDG.E.STRONG.GPU R44, [R25.U32+UR10]                // poll 2 BF16 of Q[hd]
    VIMNMX.U16x2 R23, PT, PT, R44, 0x10001, PT          // check != +0.0 sentinel
    ISETP.NE.U32.AND P0, PT, R23, 0x10001, PT           // either BF16 == +0.0?
    @P0 BRA.U.ANY pp_mha_poll_q                         // spin until Q[hd] ready
    STS [R24+UR16+0x500], R44                           // q_smem (+0x500)
    pp_mha_pa_bar:
    UIADD3 UR50, UPT, UPT, UR16, 0x080, URZ             // 4w w811_bar (+0x080)
    @UP5 UIADD3 UR50, UPT, UPT, UR16, 0x088, URZ        // 12w w011_bar (+0x088)
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR50], RZ        // arrive Phase-A barrier
    USEL UR37, UR28, UR30, UP5                          // pick w011 or w811 phase
    MOV R25, UR37                                       // expect_phase -> R25
    pp_mha_wait_pa:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR50], R25      // poll Phase-A bar
    @!P0 BRA.U.ANY pp_mha_wait_pa                       // wait all 4/12 warps
    @UP5 ULOP3.LUT UR28, UR28, 0x80000000, URZ, 0x3c, !UPT  // flip w011 phase
    @!UP5 ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT  // flip w811 phase
    // Phase B: 8 lanes/token LDG.E.128 online softmax (reuse proven GPT-2 XL math!)
    SHF.R.U32.HI R22, RZ, 0x3, R17                      // sub = lane >> 3 (0..3)
    LOP3.LUT R23, R17, 0x7, RZ, 0xc0, !PT               // col = lane & 7 (0..7)
    SHF.L.U32 R24, R23, 0x4, RZ                         // col_byte = col * 16
    LDS.128 R56, [R24+UR16+0x500]                       // load 8 BF16 q[col*8..+7]
    LOP3.LUT R33, R56, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R56->F32
    SHF.L.U32 R32, R56, 0x10, RZ                        // lo BF16 R56->F32
    LOP3.LUT R35, R57, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R57->F32
    SHF.L.U32 R34, R57, 0x10, RZ                        // lo BF16 R57->F32
    LOP3.LUT R37, R58, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R58->F32
    SHF.L.U32 R36, R58, 0x10, RZ                        // lo BF16 R58->F32
    LOP3.LUT R39, R59, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R59->F32
    SHF.L.U32 R38, R59, 0x10, RZ                        // lo BF16 R59->F32
    LDCU.64 UR40, c[0x3][0x258]                         // {log2(e)*0.125, -1e30f}
    FMUL2.FTZ R32, R32.F32x2.HI_LO, 0.180336877703666687  // q[0..1] * log2(e)/8
    FMUL2.FTZ R34, R34.F32x2.HI_LO, 0.180336877703666687  // q[2..3] * log2(e)/8
    FMUL2.FTZ R36, R36.F32x2.HI_LO, 0.180336877703666687  // q[4..5] * log2(e)/8
    FMUL2.FTZ R38, R38.F32x2.HI_LO, 0.180336877703666687  // q[6..7] * log2(e)/8
    MOV R40, RZ                                         // O[0] = 0.0f
    MOV R41, RZ                                         // O[1] = 0.0f
    MOV R42, RZ                                         // O[2] = 0.0f
    MOV R43, RZ                                         // O[3] = 0.0f
    MOV R44, RZ                                         // O[4] = 0.0f
    MOV R45, RZ                                         // O[5] = 0.0f
    MOV R46, RZ                                         // O[6] = 0.0f
    MOV R47, RZ                                         // O[7] = 0.0f
    MOV R48, UR41                                       // m = -1e30f (online max)
    MOV R49, RZ                                         // l = 0.0f (online denom)
    UMOV UR33, URZ                                      // team = 0 (W8..11)
    UMOV UR39, UR18                                     // w_idx = q (0..3)
    @UP6 USHF.R.U32.HI UR33, URZ, 0x2, UR17             // W0..7: warp>>2 (0|1)
    @UP6 UIADD3 UR33, UPT, UPT, UR33, 0x1, URZ          // team = 1 (W0..3) | 2
    @UP6 UIADD3 UR39, UPT, UPT, UR17, 0x4, URZ          // w_idx = 4..11
    UMOV UR34, 0x40                                     // 4w stride = 64 tok (0x2000 B)
    UMOV UR36, 0x2000                                   // 4w byte stride = 64*128 B
    @UP5 UIMAD UR34, UR59, 0xc0, URZ                    // 12w stride = n_splits * 192 tok
    @UP5 UIMAD UR36, UR59, 0x6000, URZ                  // 12w byte stride = n_splits * 0x6000
    // t0 = sp*192 + team*64 + q*4 + sub (16-strided: {t0, t0+16, t0+32, t0+48})
    UIMAD UR37, UR58, 0xc0, URZ                         // sp * 192 tokens
    ULEA UR37, UR33, UR37, 0x6                          // + team * 64 tokens
    ULEA UR37, UR18, UR37, 0x2                          // + q * 4 tokens
    IADD3 R26, R22, UR37, RZ                            // t0 = base + sub
    UIMAD UR37, UR48, 0xc, UR49                         // 12 heads/layer
    USHF.L.U32 UR37, UR37, 0x1, URZ                     // * 2 (K and V planes)
    UIMAD UR37, UR37, UR3, URZ                          // * max_ctx
    USHF.L.U32 UR37, UR37, 0x7, URZ                     // head K base offset
    UIADD3.64 UR56, UPT, UPT, UR10, 0x61000, URZ        // S124M_KV_OFFSET
    UISETP.LT.U32.AND UP0, UPT, UR35, 0x80, UPT         // cur_pos < 128?
    USEL UR46, UR42, UR44, UP0                          // evict_last if cur_pos < 128, else evict_first
    USEL UR47, UR43, UR45, UP0                          // cache policy hi -> UR47
    USHF.L.U32 UR38, UR3, 0x7, URZ                      // V plane offset = max_ctx * 128
    SHF.L.U32 R25, R26, 0x7, RZ                         // t0 * 128 B
    IADD3 R25, R25, R24, RZ                             // + col_byte
    IADD3 R25, R25, UR37, RZ                            // + head K base offset
    IADD3 R50, P0, PT, R25, UR56, RZ                    // K_ptr = act_own + KV + head_off + t0*128 + col*16
    IADD3.X R51, PT, PT, RZ, UR57, RZ, P0, !PT          // K_ptr hi
    IADD3 R52, P0, PT, R50, UR38, RZ                    // V_ptr = K_ptr + max_ctx*128
    IADD3.X R53, PT, PT, R51, RZ, RZ, P0, !PT           // V_ptr hi
    // Clean 64-tok/iter MHA loop with 16-strided striping & fast skip of inactive t2/t3!
    ISETP.LT.U32.AND P0, PT, R26, UR35, PT              // t0 < cur_pos?
    IADD3 R25, R26, 0x10, RZ                            // t1 = t0 + 16
    ISETP.LT.U32.AND P1, PT, R25, UR35, PT              // t1 = t0 + 16 < cur_pos?
    IADD3 R25, R26, 0x20, RZ                            // t2 = t0 + 32
    ISETP.LT.U32.AND P2, PT, R25, UR35, PT              // t2 = t0 + 32 < cur_pos?
    IADD3 R25, R26, 0x30, RZ                            // t3 = t0 + 48
    ISETP.LT.U32.AND P6, PT, R25, UR35, PT              // t3 = t0 + 48 < cur_pos?
    // UP4 = !UP6 && (q == 3) (W11 overlaps cur_pos inside iter 0 LDG.E.128 RTT!)
    UISETP.EQ.U32.AND UP4, UPT, UR18, 0x3, !UP6         // W11 (q==3)?
    UISETP.EQ.U32.AND UP4, UPT, UR58, URZ, UP4          // only sp == 0 merges K_cur/V_cur!
    VOTEU.ANY UP0, P0                                   // any lane has t0 < cur_pos?
    BRA.U !UP0, pp_mha_after_prefix                     // skip prefix loop if empty
    // -----------------------------------------------------------------------------------------------------------------
    // MHA PHASE B: 4-token (16-strided) pipelined LDG.E.128 K/V loop, FMUL2/FFMA2 dot, fast 2-tok skip for c32
    // -----------------------------------------------------------------------------------------------------------------
    pp_mha_loop64:
    @P0 LDG.E.128 R56, desc[UR46][R50.64] {S4 W0 R- B0,1,2,3,4,5}  // K[t0]
    @P1 LDG.E.128 R60, desc[UR46][R50.64+0x800] {S4 W1 R- B-}  // K[t1]
    @P2 LDG.E.128 R64, desc[UR46][R50.64+0x1000] {S4 W2 R- B-}  // K[t2]
    @P6 LDG.E.128 R68, desc[UR46][R50.64+0x1800] {S4 W3 R- B-}  // K[t3]
    @P0 LDG.E.128 R80, desc[UR46][R52.64] {S4 W4 R- B-} // V[t0]
    @P1 LDG.E.128 R84, desc[UR46][R52.64+0x800] {S4 W4 R- B-}  // V[t1]
    @P2 LDG.E.128 R88, desc[UR46][R52.64+0x1000] {S4 W5 R- B-}  // V[t2] (hoisted!)
    @P6 LDG.E.128 R92, desc[UR46][R52.64+0x1800] {S1 W5 R- B-}  // V[t3] (hoisted!)
    VOTEU.ANY UP1, P2                                   // any lane has t2 < cur_pos?
    VOTEU.ANY UP2, P6                                   // any lane has t3 < cur_pos?
    // Partial dot0 = sum(q[0..7] * K[t0][0..7]) -> R74
    LOP3.LUT R73, R56, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R56->F32
    SHF.L.U32 R72, R56, 0x10, RZ                        // lo BF16 R56->F32
    LOP3.LUT R29, R57, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R57->F32
    SHF.L.U32 R28, R57, 0x10, RZ                        // lo BF16 R57->F32
    LOP3.LUT R31, R58, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R58->F32
    SHF.L.U32 R30, R58, 0x10, RZ                        // lo BF16 R58->F32
    FMUL2.FTZ R74, R32.F32x2.HI_LO, R72.F32x2.HI_LO     // dot0 q[0..1]*K[0..1]
    LOP3.LUT R73, R59, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R59->F32
    SHF.L.U32 R72, R59, 0x10, RZ                        // lo BF16 R59->F32
    FFMA2.FTZ R74, R34.F32x2.HI_LO, R28.F32x2.HI_LO, R74.F32x2.HI_LO  // dot += q[2..3]*K
    FFMA2.FTZ R74, R36.F32x2.HI_LO, R30.F32x2.HI_LO, R74.F32x2.HI_LO  // dot += q[4..5]*K
    FFMA2.FTZ R74, R38.F32x2.HI_LO, R72.F32x2.HI_LO, R74.F32x2.HI_LO  // dot += q[6..7]*K
    FADD.FTZ R74, R74, R75                              // partial dot0 = lo + hi
    // Partial dot1 = sum(q[0..7] * K[t1][0..7]) -> R75
    LOP3.LUT R73, R60, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R60->F32
    SHF.L.U32 R72, R60, 0x10, RZ                        // lo BF16 R60->F32
    LOP3.LUT R29, R61, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R61->F32
    SHF.L.U32 R28, R61, 0x10, RZ                        // lo BF16 R61->F32
    LOP3.LUT R31, R62, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R62->F32
    SHF.L.U32 R30, R62, 0x10, RZ                        // lo BF16 R62->F32
    FMUL2.FTZ R76, R32.F32x2.HI_LO, R72.F32x2.HI_LO     // dot1 q[0..1]*K[0..1]
    LOP3.LUT R73, R63, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R63->F32
    SHF.L.U32 R72, R63, 0x10, RZ                        // lo BF16 R63->F32
    FFMA2.FTZ R76, R34.F32x2.HI_LO, R28.F32x2.HI_LO, R76.F32x2.HI_LO  // dot += q[2..3]*K
    FFMA2.FTZ R76, R36.F32x2.HI_LO, R30.F32x2.HI_LO, R76.F32x2.HI_LO  // dot += q[4..5]*K
    FFMA2.FTZ R76, R38.F32x2.HI_LO, R72.F32x2.HI_LO, R76.F32x2.HI_LO  // dot += q[6..7]*K
    FADD.FTZ R75, R76, R77                              // partial dot1 = lo + hi
    // Fast skip dot2/dot3 & V[t2]/V[t3] if all lanes have t2 >= cur_pos
    BRA.U UP1, pp_mha_do_dot2                           // compute dot2 if active
    MOV R76, UR41                                       // dot2 = -1e30f (inactive)
    MOV R77, UR41                                       // dot3 = -1e30f (inactive)
    BRA.U pp_mha_after_dots                             // skip inactive dot2/dot3
    pp_mha_do_dot2:
    // Partial dot2 = sum(q[0..7] * K[t2][0..7]) -> R76
    LOP3.LUT R73, R64, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R64->F32
    SHF.L.U32 R72, R64, 0x10, RZ                        // lo BF16 R64->F32
    LOP3.LUT R29, R65, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R65->F32
    SHF.L.U32 R28, R65, 0x10, RZ                        // lo BF16 R65->F32
    LOP3.LUT R31, R66, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R66->F32
    SHF.L.U32 R30, R66, 0x10, RZ                        // lo BF16 R66->F32
    FMUL2.FTZ R76, R32.F32x2.HI_LO, R72.F32x2.HI_LO     // dot2 q[0..1]*K[0..1]
    LOP3.LUT R73, R67, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R67->F32
    SHF.L.U32 R72, R67, 0x10, RZ                        // lo BF16 R67->F32
    FFMA2.FTZ R76, R34.F32x2.HI_LO, R28.F32x2.HI_LO, R76.F32x2.HI_LO  // dot += q[2..3]*K
    FFMA2.FTZ R76, R36.F32x2.HI_LO, R30.F32x2.HI_LO, R76.F32x2.HI_LO  // dot += q[4..5]*K
    FFMA2.FTZ R76, R38.F32x2.HI_LO, R72.F32x2.HI_LO, R76.F32x2.HI_LO  // dot += q[6..7]*K
    FADD.FTZ R76, R76, R77                              // partial dot2 = lo + hi
    BRA.U UP2, pp_mha_do_dot3                           // compute dot3 if active
    MOV R77, UR41                                       // dot3 = -1e30f (inactive)
    BRA.U pp_mha_after_dots                             // skip inactive dot3
    pp_mha_do_dot3:
    // Partial dot3 = sum(q[0..7] * K[t3][0..7]) -> R77
    LOP3.LUT R73, R68, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R68->F32
    SHF.L.U32 R72, R68, 0x10, RZ                        // lo BF16 R68->F32
    LOP3.LUT R29, R69, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R69->F32
    SHF.L.U32 R28, R69, 0x10, RZ                        // lo BF16 R69->F32
    LOP3.LUT R31, R70, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R70->F32
    SHF.L.U32 R30, R70, 0x10, RZ                        // lo BF16 R70->F32
    FMUL2.FTZ R78, R32.F32x2.HI_LO, R72.F32x2.HI_LO     // dot3 q[0..1]*K[0..1]
    LOP3.LUT R73, R71, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R71->F32
    SHF.L.U32 R72, R71, 0x10, RZ                        // lo BF16 R71->F32
    FFMA2.FTZ R78, R34.F32x2.HI_LO, R28.F32x2.HI_LO, R78.F32x2.HI_LO  // dot += q[2..3]*K
    FFMA2.FTZ R78, R36.F32x2.HI_LO, R30.F32x2.HI_LO, R78.F32x2.HI_LO  // dot += q[4..5]*K
    FFMA2.FTZ R78, R38.F32x2.HI_LO, R72.F32x2.HI_LO, R78.F32x2.HI_LO  // dot += q[6..7]*K
    FADD.FTZ R77, R78, R79                              // partial dot3 = lo + hi
    pp_mha_after_dots:
    SHFL.BFLY PT, R56, R74, 0x4, 0x1f                   // dot0 bfly col^4
    SHFL.BFLY PT, R57, R75, 0x4, 0x1f                   // dot1 bfly col^4
    FADD2.FTZ R74, R74.F32x2.HI_LO, R56.F32x2.HI_LO     // dot0/1 complete
    SHFL.BFLY PT, R56, R74, 0x2, 0x1f                   // dot0 bfly col^2
    SHFL.BFLY PT, R57, R75, 0x2, 0x1f                   // dot1 bfly col^2
    FADD2.FTZ R74, R74.F32x2.HI_LO, R56.F32x2.HI_LO     // dot0/1 complete
    SHFL.BFLY PT, R56, R74, 0x1, 0x1f                   // dot0 bfly col^1
    SHFL.BFLY PT, R57, R75, 0x1, 0x1f                   // dot1 bfly col^1
    FADD2.FTZ R74, R74.F32x2.HI_LO, R56.F32x2.HI_LO     // dot0/1 complete
    // Fast 2-token softmax skip when t2,t3 inactive (100% of c32!)
    BRA.U !UP1, pp_mha_sm2                              // fast 2-tok softmax (c32)
    SHFL.BFLY PT, R58, R76, 0x4, 0x1f                   // dot2 bfly col^4
    SHFL.BFLY PT, R59, R77, 0x4, 0x1f                   // dot3 bfly col^4
    FADD2.FTZ R76, R76.F32x2.HI_LO, R58.F32x2.HI_LO     // dot2/3 complete
    SHFL.BFLY PT, R58, R76, 0x2, 0x1f                   // dot2 bfly col^2
    SHFL.BFLY PT, R59, R77, 0x2, 0x1f                   // dot3 bfly col^2
    FADD2.FTZ R76, R76.F32x2.HI_LO, R58.F32x2.HI_LO     // dot2/3 complete
    SHFL.BFLY PT, R58, R76, 0x1, 0x1f                   // dot2 bfly col^1
    SHFL.BFLY PT, R59, R77, 0x1, 0x1f                   // dot3 bfly col^1
    FADD2.FTZ R76, R76.F32x2.HI_LO, R58.F32x2.HI_LO     // dot2/3 complete
    // Online softmax across 4 tokens (empty-lane guards against NaN/overflow)
    @!P0 MOV R74, UR41                                  // mask oob dot0 -> -1e30f
    @!P1 MOV R75, UR41                                  // mask oob dot1 -> -1e30f
    @!P2 MOV R76, UR41                                  // mask oob dot2 -> -1e30f
    @!P6 MOV R77, UR41                                  // mask oob dot3 -> -1e30f
    FMNMX3.FTZ R56, R48, R74, R75, !PT                  // max(m, dot0, dot1)
    FMNMX3.FTZ R56, R56, R76, R77, !PT                  // m_new
    FADD.FTZ R57, R48, -R56                             // m_old - m_new
    FADD.FTZ R58, R74, -R56                             // dot0 - m_new
    FADD.FTZ R59, R75, -R56                             // dot1 - m_new
    FADD.FTZ R60, R76, -R56                             // dot2 - m_new
    FADD.FTZ R61, R77, -R56                             // dot3 - m_new
    MUFU.EX2 R57, R57                                   // scale
    MUFU.EX2 R58, R58                                   // w0
    MUFU.EX2 R59, R59                                   // w1
    MUFU.EX2 R60, R60                                   // w2
    MUFU.EX2 R61, R61                                   // w3
    @!P0 MOV R58, RZ                                    // zero oob w0
    @!P1 MOV R59, RZ                                    // zero oob w1
    @!P2 MOV R60, RZ                                    // zero oob w2
    @!P6 MOV R61, RZ                                    // zero oob w3
    MOV R48, R56                                        // m = m_new
    FADD.FTZ R56, R58, R59                              // w0 + w1
    FADD.FTZ R62, R60, R61                              // w2 + w3
    FADD.FTZ R56, R56, R62                              // w0 + w1 + w2 + w3
    FFMA.FTZ R49, R49, R57, R56                         // l = l*scale + w0 + w1 + w2 + w3
    BRA.U pp_mha_accum_v01                              // accumulate V[t0..t3]
    pp_mha_sm2:
    @!P0 MOV R74, UR41                                  // mask oob dot0 -> -1e30f
    @!P1 MOV R75, UR41                                  // mask oob dot1 -> -1e30f
    FMNMX3.FTZ R56, R48, R74, R75, !PT                  // m_new (2 tokens)
    FADD.FTZ R57, R48, -R56                             // m_old - m_new
    FADD.FTZ R58, R74, -R56                             // dot0 - m_new
    FADD.FTZ R59, R75, -R56                             // dot1 - m_new
    MUFU.EX2 R57, R57                                   // alpha = exp2(m - m_new)
    MUFU.EX2 R58, R58                                   // w0 = exp2(dot0 - m_new)
    MUFU.EX2 R59, R59                                   // w1 = exp2(dot1 - m_new)
    @!P0 MOV R58, RZ                                    // zero oob w0
    @!P1 MOV R59, RZ                                    // zero oob w1
    MOV R48, R56                                        // m = m_new
    FADD.FTZ R56, R58, R59                              // w0 + w1
    FFMA.FTZ R49, R49, R57, R56                         // l = l*alpha + w0 + w1
    pp_mha_accum_v01:
    MOV R62, R57                                        // broadcast alpha lo
    MOV R63, R57                                        // broadcast alpha hi
    FMUL2.FTZ R40, R40.F32x2.HI_LO, R62.F32x2.HI_LO     // rescale O[0..1]
    FMUL2.FTZ R42, R42.F32x2.HI_LO, R62.F32x2.HI_LO     // rescale O[2..3]
    FMUL2.FTZ R44, R44.F32x2.HI_LO, R62.F32x2.HI_LO     // rescale O[4..5]
    FMUL2.FTZ R46, R46.F32x2.HI_LO, R62.F32x2.HI_LO     // rescale O[6..7]
    // Accumulate V[t0] (R80..83, @P0)
    MOV R62, R58                                        // broadcast w0 lo
    MOV R63, R58                                        // broadcast w0 hi
    LOP3.LUT R65, R80, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R80->F32
    SHF.L.U32 R64, R80, 0x10, RZ                        // lo BF16 R80->F32
    LOP3.LUT R67, R81, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R81->F32
    SHF.L.U32 R66, R81, 0x10, RZ                        // lo BF16 R81->F32
    LOP3.LUT R69, R82, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R82->F32
    SHF.L.U32 R68, R82, 0x10, RZ                        // lo BF16 R82->F32
    LOP3.LUT R71, R83, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R83->F32
    SHF.L.U32 R70, R83, 0x10, RZ                        // lo BF16 R83->F32
    @P0 FFMA2.FTZ R40, R64.F32x2.HI_LO, R62.F32x2.HI_LO, R40.F32x2.HI_LO  // O[0..1] += w*V0
    @P0 FFMA2.FTZ R42, R66.F32x2.HI_LO, R62.F32x2.HI_LO, R42.F32x2.HI_LO  // O[2..3] += w*V0
    @P0 FFMA2.FTZ R44, R68.F32x2.HI_LO, R62.F32x2.HI_LO, R44.F32x2.HI_LO  // O[4..5] += w*V0
    @P0 FFMA2.FTZ R46, R70.F32x2.HI_LO, R62.F32x2.HI_LO, R46.F32x2.HI_LO  // O[6..7] += w*V0
    // Accumulate V[t1] (R84..87, @P1)
    MOV R62, R59                                        // broadcast w1 lo
    MOV R63, R59                                        // broadcast w1 hi
    LOP3.LUT R65, R84, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R84->F32
    SHF.L.U32 R64, R84, 0x10, RZ                        // lo BF16 R84->F32
    LOP3.LUT R67, R85, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R85->F32
    SHF.L.U32 R66, R85, 0x10, RZ                        // lo BF16 R85->F32
    LOP3.LUT R69, R86, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R86->F32
    SHF.L.U32 R68, R86, 0x10, RZ                        // lo BF16 R86->F32
    LOP3.LUT R71, R87, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R87->F32
    SHF.L.U32 R70, R87, 0x10, RZ                        // lo BF16 R87->F32
    @P1 FFMA2.FTZ R40, R64.F32x2.HI_LO, R62.F32x2.HI_LO, R40.F32x2.HI_LO  // O[0..1] += w*V1
    @P1 FFMA2.FTZ R42, R66.F32x2.HI_LO, R62.F32x2.HI_LO, R42.F32x2.HI_LO  // O[2..3] += w*V1
    @P1 FFMA2.FTZ R44, R68.F32x2.HI_LO, R62.F32x2.HI_LO, R44.F32x2.HI_LO  // O[4..5] += w*V1
    @P1 FFMA2.FTZ R46, R70.F32x2.HI_LO, R62.F32x2.HI_LO, R46.F32x2.HI_LO  // O[6..7] += w*V1
    BRA.U !UP1, pp_mha_after_v23                        // skip V[t2..t3] (c32)
    // Accumulate V[t2] (R88..91, @P2)
    MOV R62, R60                                        // broadcast w2 lo
    MOV R63, R60                                        // broadcast w2 hi
    LOP3.LUT R65, R88, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R88->F32
    SHF.L.U32 R64, R88, 0x10, RZ                        // lo BF16 R88->F32
    LOP3.LUT R67, R89, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R89->F32
    SHF.L.U32 R66, R89, 0x10, RZ                        // lo BF16 R89->F32
    LOP3.LUT R69, R90, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R90->F32
    SHF.L.U32 R68, R90, 0x10, RZ                        // lo BF16 R90->F32
    LOP3.LUT R71, R91, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R91->F32
    SHF.L.U32 R70, R91, 0x10, RZ                        // lo BF16 R91->F32
    @P2 FFMA2.FTZ R40, R64.F32x2.HI_LO, R62.F32x2.HI_LO, R40.F32x2.HI_LO  // O[0..1] += w*V2
    @P2 FFMA2.FTZ R42, R66.F32x2.HI_LO, R62.F32x2.HI_LO, R42.F32x2.HI_LO  // O[2..3] += w*V2
    @P2 FFMA2.FTZ R44, R68.F32x2.HI_LO, R62.F32x2.HI_LO, R44.F32x2.HI_LO  // O[4..5] += w*V2
    @P2 FFMA2.FTZ R46, R70.F32x2.HI_LO, R62.F32x2.HI_LO, R46.F32x2.HI_LO  // O[6..7] += w*V2
    BRA.U !UP2, pp_mha_after_v23                        // skip V[t3]
    // Accumulate V[t3] (R92..95, @P6)
    MOV R62, R61                                        // broadcast w3 lo
    MOV R63, R61                                        // broadcast w3 hi
    LOP3.LUT R65, R92, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R92->F32
    SHF.L.U32 R64, R92, 0x10, RZ                        // lo BF16 R92->F32
    LOP3.LUT R67, R93, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R93->F32
    SHF.L.U32 R66, R93, 0x10, RZ                        // lo BF16 R93->F32
    LOP3.LUT R69, R94, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R94->F32
    SHF.L.U32 R68, R94, 0x10, RZ                        // lo BF16 R94->F32
    LOP3.LUT R71, R95, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R95->F32
    SHF.L.U32 R70, R95, 0x10, RZ                        // lo BF16 R95->F32
    @P6 FFMA2.FTZ R40, R64.F32x2.HI_LO, R62.F32x2.HI_LO, R40.F32x2.HI_LO  // O[0..1] += w*V3
    @P6 FFMA2.FTZ R42, R66.F32x2.HI_LO, R62.F32x2.HI_LO, R42.F32x2.HI_LO  // O[2..3] += w*V3
    @P6 FFMA2.FTZ R44, R68.F32x2.HI_LO, R62.F32x2.HI_LO, R44.F32x2.HI_LO  // O[4..5] += w*V3
    @P6 FFMA2.FTZ R46, R70.F32x2.HI_LO, R62.F32x2.HI_LO, R46.F32x2.HI_LO  // O[6..7] += w*V3
    pp_mha_after_v23:
    // Advance pointers (+step_bytes: 0x2000 for 4w, 0x6000 for 12w) & recompute token predicates
    IADD3 R50, P0, PT, R50, UR36, RZ                    // K_ptr += step_bytes
    IADD3.X R51, PT, PT, R51, RZ, RZ, P0, !PT           // carry K_ptr hi
    IADD3 R52, P0, PT, R52, UR36, RZ                    // V_ptr += step_bytes
    IADD3.X R53, PT, PT, R53, RZ, RZ, P0, !PT           // carry V_ptr hi
    IADD3 R26, R26, UR34, RZ                            // t0 += token_stride
    ISETP.LT.U32.AND P0, PT, R26, UR35, PT              // t0 < cur_pos?
    IADD3 R25, R26, 0x10, RZ                            // t1 = t0 + 16
    ISETP.LT.U32.AND P1, PT, R25, UR35, PT              // t1 < cur_pos?
    IADD3 R25, R26, 0x20, RZ                            // t2 = t0 + 32
    ISETP.LT.U32.AND P2, PT, R25, UR35, PT              // t2 < cur_pos?
    IADD3 R25, R26, 0x30, RZ                            // t3 = t0 + 48
    ISETP.LT.U32.AND P6, PT, R25, UR35, PT              // t3 < cur_pos?
    VOTEU.ANY UP0, P0                                   // any lane still < cur_pos?
    BRA.U UP0, pp_mha_loop64                            // next 64-tok MHA iter
    // Phase B2: ZERO-barrier W11 deferred K_cur/V_cur poll -> SMEM+KV -> online-softmax merge into sub==0!
    // -----------------------------------------------------------------------------------------------------------------
    // MHA PHASE B2 (W11, sp==0): zero-barrier deferred K_cur/V_cur poll -> SMEM+KV cache -> online merge into sub0
    // -----------------------------------------------------------------------------------------------------------------
    pp_mha_after_prefix:
    BRA.U !UP4, pp_mha_intra_merge                      // only W11 sp==0 merges cur
    UIMAD UR37, UR48, 0x1400, UR54                      // layer*0x1400 + act_set
    UIADD3 UR37, UPT, UPT, UR37, 0x16600, URZ           // qkv_out[l] + 0x600 (K segment)
    ULEA UR37, UR49, UR37, 0x7                          // + hd * 128 B
    SHF.L.U32 R25, R17, 0x2, RZ                         // lane * 4 B (preserves R24 = col * 16!)
    IADD3 R26, R25, UR37, RZ                            // K_cur[hd][lane] off
    pp_mha_poll_kv_b2:
    LDG.E.STRONG.GPU R56, [R26.U32+UR10]                // poll 2 BF16 K_cur
    LDG.E.STRONG.GPU R60, [R26.U32+UR10+0x600]          // poll 2 BF16 V_cur
    VIMNMX3.U16x2 R27, R56, 0x10001, R60, PT            // 0x10001 in 2nd source slot!
    ISETP.NE.U32.AND P0, PT, R27, 0x10001, PT           // any +0.0 sentinel?
    @P0 BRA.U.ANY pp_mha_poll_kv_b2                     // spin until K_cur/V_cur live
    STS [R25+UR16+0x580], R56                           // k_cur (+0x580)
    STS [R25+UR16+0x600], R60                           // v_cur (+0x600)
    UIMAD UR38, UR48, 0xc, UR49                         // l*12 + hd
    USHF.L.U32 UR38, UR38, 0x1, URZ                     // (l*12 + hd) * 2
    UIMAD UR38, UR38, UR3, UR35                         // *max_ctx + cur_pos (K_cur slot)
    UIMAD.WIDE.U32 UR40, UR38, 0x80, UR56               // UR40:41 = act_own + 0x61000 + off (keeps UR39!)
    IADD3 R26, P0, PT, R25, UR40, RZ                    // KV cache K_cur ptr lo
    IADD3.X R27, PT, PT, RZ, UR41, RZ, P0, !PT          // KV cache K_cur hi
    USHF.L.U32 UR38, UR3, 0x7, URZ                      // V plane stride = max_ctx * 128
    IADD3 R28, P0, PT, R26, UR38, RZ                    // KV cache V_cur ptr lo
    IADD3.X R29, PT, PT, R27, RZ, RZ, P0, !PT           // KV cache V_cur hi
    LDCU.64 UR40, c[0x3][0x258]                         // restore {log2(e)*0.125, -1e30f}!
    STG.E.STRONG.GPU desc[UR42][R26.64], R56            // Store K_cur -> KV cache
    STG.E.STRONG.GPU desc[UR42][R28.64], R60            // Store V_cur -> KV cache
    WARPSYNC.ALL                                        // order STS before LDS.128
    LDS.128 R56, [R24+UR16+0x580]                       // load 8 BF16 K_cur
    LDS.128 R64, [R24+UR16+0x600]                       // load 8 BF16 V_cur
    LOP3.LUT R73, R56, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R56->F32
    SHF.L.U32 R72, R56, 0x10, RZ                        // lo BF16 R56->F32
    FMUL2.FTZ R74, R32.F32x2.HI_LO, R72.F32x2.HI_LO     // dotcur q[0..1]*K[0..1]
    LOP3.LUT R73, R57, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R57->F32
    SHF.L.U32 R72, R57, 0x10, RZ                        // lo BF16 R57->F32
    FFMA2.FTZ R74, R34.F32x2.HI_LO, R72.F32x2.HI_LO, R74.F32x2.HI_LO  // dot += q[2..3]*K
    LOP3.LUT R73, R58, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R58->F32
    SHF.L.U32 R72, R58, 0x10, RZ                        // lo BF16 R58->F32
    FFMA2.FTZ R74, R36.F32x2.HI_LO, R72.F32x2.HI_LO, R74.F32x2.HI_LO  // dot += q[4..5]*K
    LOP3.LUT R73, R59, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R59->F32
    SHF.L.U32 R72, R59, 0x10, RZ                        // lo BF16 R59->F32
    FFMA2.FTZ R74, R38.F32x2.HI_LO, R72.F32x2.HI_LO, R74.F32x2.HI_LO  // dot += q[6..7]*K
    FADD.FTZ R74, R74, R75                              // partial dot(q, K_cur)
    ISETP.EQ.U32.AND P3, PT, R22, RZ, PT                // P3 = (sub == 0)
    SHFL.BFLY PT, R56, R74, 0x4, 0x1f                   // dot bfly col^4
    FADD.FTZ R74, R74, R56                              // dot += col^2
    SHFL.BFLY PT, R56, R74, 0x2, 0x1f                   // dot bfly col^2
    FADD.FTZ R74, R74, R56                              // dot += col^2
    SHFL.BFLY PT, R56, R74, 0x1, 0x1f                   // dot bfly col^1
    FADD.FTZ R74, R74, R56                              // R74 = s_cur = dot(q_scaled, K_cur)
    // Online-softmax merge (s_cur, 1.0, V_cur) into sub==0's (R48=m, R49=l, R40..47=acc)
    FMNMX R58, R48, R74, !PT                            // m_new = max(m, s_cur)
    FADD.FTZ R59, R48, -R58                             // m_old - m_new
    MUFU.EX2 R59, R59                                   // alpha = exp2(m - m_new)
    FADD.FTZ R60, R74, -R58                             // s_cur - m_new
    MUFU.EX2 R60, R60                                   // p_cur = exp2(s_cur - m_new)
    @P3 MOV R48, R58                                    // sub0: m = m_new
    @P3 FFMA.FTZ R49, R49, R59, R60                     // l_new = l * alpha + p_cur
    MOV R62, R59                                        // broadcast alpha lo
    MOV R63, R59                                        // broadcast alpha hi
    MOV R56, R60                                        // broadcast p_cur lo
    MOV R57, R60                                        // broadcast p_cur hi
    @P3 FMUL2.FTZ R40, R40.F32x2.HI_LO, R62.F32x2.HI_LO // sub0: rescale O[0..1]
    @P3 FMUL2.FTZ R42, R42.F32x2.HI_LO, R62.F32x2.HI_LO // sub0: rescale O[2..3]
    @P3 FMUL2.FTZ R44, R44.F32x2.HI_LO, R62.F32x2.HI_LO // sub0: rescale O[4..5]
    @P3 FMUL2.FTZ R46, R46.F32x2.HI_LO, R62.F32x2.HI_LO // sub0: rescale O[6..7]
    LOP3.LUT R73, R64, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R64->F32
    SHF.L.U32 R72, R64, 0x10, RZ                        // lo BF16 R64->F32
    LOP3.LUT R75, R65, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R65->F32
    SHF.L.U32 R74, R65, 0x10, RZ                        // lo BF16 R65->F32
    LOP3.LUT R77, R66, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R66->F32
    SHF.L.U32 R76, R66, 0x10, RZ                        // lo BF16 R66->F32
    LOP3.LUT R79, R67, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R67->F32
    SHF.L.U32 R78, R67, 0x10, RZ                        // lo BF16 R67->F32
    @P3 FFMA2.FTZ R40, R72.F32x2.HI_LO, R56.F32x2.HI_LO, R40.F32x2.HI_LO  // O[0..1] += p_cur*Vc
    @P3 FFMA2.FTZ R42, R74.F32x2.HI_LO, R56.F32x2.HI_LO, R42.F32x2.HI_LO  // O[2..3] += p_cur*Vc
    @P3 FFMA2.FTZ R44, R76.F32x2.HI_LO, R56.F32x2.HI_LO, R44.F32x2.HI_LO  // O[4..5] += p_cur*Vc
    @P3 FFMA2.FTZ R46, R78.F32x2.HI_LO, R56.F32x2.HI_LO, R46.F32x2.HI_LO  // O[6..7] += p_cur*Vc
    ISETP.NE.U32.AND P3, PT, RZ, RZ, PT                 // restore P3 = false for W11!
    // Phase C1: fast 1-pass intra-warp softmax merge across 4 subs (1x MUFU.EX2, 4x FMUL2, ZERO SMEM!)
    // -----------------------------------------------------------------------------------------------------------------
    // MHA PHASE C1: 1-pass intra-warp online-softmax merge across 4 subs (1x EX2, 4x FMUL2) -> mha_merge[w_idx]
    // -----------------------------------------------------------------------------------------------------------------
    pp_mha_intra_merge:
    SHFL.BFLY PT, R56, R48, 0x10, 0x1f                  // m partner sub^2
    FMNMX R58, R48, R56, !PT                            // max(m, m^2)
    SHFL.BFLY PT, R56, R58, 0x8, 0x1f                   // m partner sub^1
    FMNMX R58, R58, R56, !PT                            // R58 = m_warp
    FADD.FTZ R59, R48, -R58                             // m_sub - m_warp
    MUFU.EX2 R59, R59                                   // R59 = scale = exp2(m_sub - m_warp)
    MOV R48, R58                                        // m = m_warp
    FMUL.FTZ R49, R49, R59                              // l *= scale
    MOV R62, R59                                        // broadcast scale lo
    MOV R63, R59                                        // broadcast scale hi
    FMUL2.FTZ R40, R40.F32x2.HI_LO, R62.F32x2.HI_LO     // rescale O[0..1]
    FMUL2.FTZ R42, R42.F32x2.HI_LO, R62.F32x2.HI_LO     // rescale O[2..3]
    FMUL2.FTZ R44, R44.F32x2.HI_LO, R62.F32x2.HI_LO     // rescale O[4..5]
    FMUL2.FTZ R46, R46.F32x2.HI_LO, R62.F32x2.HI_LO     // rescale O[6..7]
    SHFL.BFLY PT, R57, R49, 0x10, 0x1f                  // merge bfly sub^2 R49
    SHFL.BFLY PT, R66, R40, 0x10, 0x1f                  // merge bfly sub^2 R40
    SHFL.BFLY PT, R67, R41, 0x10, 0x1f                  // merge bfly sub^2 R41
    SHFL.BFLY PT, R68, R42, 0x10, 0x1f                  // merge bfly sub^2 R42
    SHFL.BFLY PT, R69, R43, 0x10, 0x1f                  // merge bfly sub^2 R43
    SHFL.BFLY PT, R70, R44, 0x10, 0x1f                  // merge bfly sub^2 R44
    SHFL.BFLY PT, R71, R45, 0x10, 0x1f                  // merge bfly sub^2 R45
    SHFL.BFLY PT, R72, R46, 0x10, 0x1f                  // merge bfly sub^2 R46
    SHFL.BFLY PT, R73, R47, 0x10, 0x1f                  // merge bfly sub^2 R47
    FADD.FTZ R49, R49, R57                              // l += partner l
    FADD2.FTZ R40, R40.F32x2.HI_LO, R66.F32x2.HI_LO     // O[0..1] += partner
    FADD2.FTZ R42, R42.F32x2.HI_LO, R68.F32x2.HI_LO     // O[2..3] += partner
    FADD2.FTZ R44, R44.F32x2.HI_LO, R70.F32x2.HI_LO     // O[4..5] += partner
    FADD2.FTZ R46, R46.F32x2.HI_LO, R72.F32x2.HI_LO     // O[6..7] += partner
    SHFL.BFLY PT, R57, R49, 0x8, 0x1f                   // merge bfly sub^1 R49
    SHFL.BFLY PT, R66, R40, 0x8, 0x1f                   // merge bfly sub^1 R40
    SHFL.BFLY PT, R67, R41, 0x8, 0x1f                   // merge bfly sub^1 R41
    SHFL.BFLY PT, R68, R42, 0x8, 0x1f                   // merge bfly sub^1 R42
    SHFL.BFLY PT, R69, R43, 0x8, 0x1f                   // merge bfly sub^1 R43
    SHFL.BFLY PT, R70, R44, 0x8, 0x1f                   // merge bfly sub^1 R44
    SHFL.BFLY PT, R71, R45, 0x8, 0x1f                   // merge bfly sub^1 R45
    SHFL.BFLY PT, R72, R46, 0x8, 0x1f                   // merge bfly sub^1 R46
    SHFL.BFLY PT, R73, R47, 0x8, 0x1f                   // merge bfly sub^1 R47
    FADD.FTZ R49, R49, R57                              // l += partner l
    FADD2.FTZ R40, R40.F32x2.HI_LO, R66.F32x2.HI_LO     // O[0..1] += partner
    FADD2.FTZ R42, R42.F32x2.HI_LO, R68.F32x2.HI_LO     // O[2..3] += partner
    FADD2.FTZ R44, R44.F32x2.HI_LO, R70.F32x2.HI_LO     // O[4..5] += partner
    FADD2.FTZ R46, R46.F32x2.HI_LO, R72.F32x2.HI_LO     // O[6..7] += partner
    // Spill to mha_merge[w_idx] (+0x0800 + w_idx*0x110)
    IMAD R26, R17, 0x110, RZ                            // mha_merge[lane] off
    ISETP.LT.U32.AND P0, PT, R17, 0x8, PT               // active col lanes 0..7
    UIMAD UR39, UR39, 0x110, UR16                       // w_idx * 272 + sm_base
    UIADD3 UR39, UPT, UPT, UR39, 0x0800, URZ            // &mha_merge[w_idx]
    @P0 STS.128 [R24+UR39], R40                         // spill O[0..3] F32
    @P0 STS.128 [R24+UR39+0x80], R44                    // spill O[4..7] F32
    @P4 STS.64 [UR39+0x100], R48                        // spill {m_warp, l_warp}
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR50], RZ        // arrive Phase-C bar
    USEL UR37, UR28, UR30, UP5                          // pick w011 or w811 phase
    MOV R25, UR37                                       // expect_phase -> R25
    pp_mha_wait_pc:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR50], R25      // poll Phase-C bar
    @!P0 BRA.U.ANY pp_mha_wait_pc                       // wait all 4/12 partials
    @UP5 ULOP3.LUT UR28, UR28, 0x80000000, URZ, 0x3c, !UPT  // flip w011 phase
    @!UP5 ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT  // flip w811 phase
    BRA.U UP6, pp_mha_w07_exit                          // W0..7 restore & exit MHA
    UISETP.EQ.U32.AND UP0, UPT, UR18, URZ, UPT          // W8 merges CTA
    BRA.U !UP0, pp_tq_dequeue                           // W9..11 return to dequeue
    // W8 merges 4 (4w) or 12 (12w) partials
    ISETP.LT.U32.AND P0, PT, R17, 0x8, PT               // Restore P0 = (lane < 8) after TRYWAIT!
    UMOV UR33, 0x4                                      // 4w: merge 4 warps
    @UP5 UMOV UR33, 0xc                                 // 12w: merge 12 warps
    ISETP.LT.U32.AND P1, PT, R17, UR33, PT              // lane < n_warps?
    @P1 LDS.64 R56, [R26+UR16+0x0900]                   // load {m_w, l_w} [lane]
    @!P1 MOV R56, UR41                                  // pad m = -1e30f
    @!P1 MOV R57, RZ                                    // pad l = 0.0f
    MOV R58, R56                                        // seed m_cta reduction
    SHFL.BFLY PT, R59, R58, 0x8, 0x1f                   // m_cta bfly 8
    FMNMX R58, R58, R59, !PT                            // m_cta = max(m, m^8)
    SHFL.BFLY PT, R59, R58, 0x4, 0x1f                   // m_cta bfly 4
    FMNMX R58, R58, R59, !PT                            // m_cta = max(m, m^4)
    SHFL.BFLY PT, R59, R58, 0x2, 0x1f                   // m_cta bfly 2
    FMNMX R58, R58, R59, !PT                            // m_cta = max(m, m^2)
    SHFL.BFLY PT, R59, R58, 0x1, 0x1f                   // m_cta bfly 1
    FMNMX R58, R58, R59, !PT                            // m_cta = global max
    FADD.FTZ R56, R56, -R58                             // m_w - m_cta
    MUFU.EX2 R56, R56                                   // w_w = exp2(m_w - m_cta)
    FMUL.FTZ R57, R57, R56                              // scaled l_w = l_w * w_w
    MOV R59, R57                                        // seed l_cta reduction
    SHFL.BFLY PT, R60, R59, 0x8, 0x1f                   // l_cta bfly 8
    FADD.FTZ R59, R59, R60                              // l_cta += l^8
    SHFL.BFLY PT, R60, R59, 0x4, 0x1f                   // l_cta bfly 4
    FADD.FTZ R59, R59, R60                              // l_cta += l^4
    SHFL.BFLY PT, R60, R59, 0x2, 0x1f                   // l_cta bfly 2
    FADD.FTZ R59, R59, R60                              // l_cta += l^2
    SHFL.BFLY PT, R60, R59, 0x1, 0x1f                   // l_cta bfly 1
    FADD.FTZ R59, R59, R60                              // l_cta = CTA denom
    UISETP.EQ.U32.AND UP2, UPT, UR59, 0x1, UPT          // UP2 = (n_splits == 1)
    BRA.U !UP2, pp_mha_no_rcp                           // split-K defers 1/l_cta
    MUFU.RCP R59, R59                                   // inv_l = 1.0f / l_cta
    FMUL.FTZ R56, R56, R59                              // fold 1/l_cta into w_w
    BRA.U pp_mha_after_rcp                              // scale warp-0 O
    pp_mha_no_rcp:
    MOV R28, R58                                        // save m_cta (unnormalized path)
    MOV R29, R59                                        // save l_cta
    pp_mha_after_rcp:
    SHFL.IDX PT, R58, R56, RZ, 0x1f                     // broadcast w_0 lo
    MOV R59, R58                                        // broadcast w_0 hi
    FMUL2.FTZ R40, R40.F32x2.HI_LO, R58.F32x2.HI_LO     // rescale O[0..1]
    FMUL2.FTZ R42, R42.F32x2.HI_LO, R58.F32x2.HI_LO     // rescale O[2..3]
    FMUL2.FTZ R44, R44.F32x2.HI_LO, R58.F32x2.HI_LO     // rescale O[4..5]
    FMUL2.FTZ R46, R46.F32x2.HI_LO, R58.F32x2.HI_LO     // rescale O[6..7]
    UMOV UR34, 0x1                                      // merge idx w = 1
    UMOV UR39, 0x0910                                   // &mha_merge[1] SMEM off
    pp_mha_merge_loop:
    UISETP.LT.U32.AND UP0, UPT, UR34, UR33, UPT         // w < n_warps?
    BRA.U !UP0, pp_mha_splitk_check                     // CTA merge complete
    UIADD3 UR36, UPT, UPT, UR16, UR39, URZ              // &mha_merge[w]
    @P0 LDS.128 R60, [R24+UR36]                         // load O_w[0..3]
    @P0 LDS.128 R64, [R24+UR36+0x80]                    // load O_w[4..7]
    MOV R27, UR34                                       // w -> R27
    SHFL.IDX PT, R58, R56, R27, 0x1f                    // broadcast w_w lo
    MOV R59, R58                                        // broadcast w_w hi
    @P0 FFMA2.FTZ R40, R60.F32x2.HI_LO, R58.F32x2.HI_LO, R40.F32x2.HI_LO  // O[0..1] += w_w*O_w
    @P0 FFMA2.FTZ R42, R62.F32x2.HI_LO, R58.F32x2.HI_LO, R42.F32x2.HI_LO  // O[2..3] += w_w*O_w
    @P0 FFMA2.FTZ R44, R64.F32x2.HI_LO, R58.F32x2.HI_LO, R44.F32x2.HI_LO  // O[4..5] += w_w*O_w
    @P0 FFMA2.FTZ R46, R66.F32x2.HI_LO, R58.F32x2.HI_LO, R46.F32x2.HI_LO  // O[6..7] += w_w*O_w
    UIADD3 UR34, UPT, UPT, UR34, 0x1, URZ               // ++w
    UIADD3 UR39, UPT, UPT, UR39, 0x110, URZ             // next merge slot (+272 B)
    BRA.U pp_mha_merge_loop                             // accumulate next warp
    // -----------------------------------------------------------------------------------------------------------------
    // MHA SPLIT-K: sp>0 publishes attn_part (+0x2a000); sp==0 polls via VIMNMX3, merges, self-zeros, stores BF16
    // -----------------------------------------------------------------------------------------------------------------
    pp_mha_splitk_check:
    BRA.U UP2, pp_mha_store_attn                        // n_splits == 1 -> bit-exact path!
    // attn_part[hd][sp-1] at act_own + UR54 + 0x2a000 + hd*0x440 + (sp-1)*0x110
    UIADD3 UR46, UPT, UPT, UR54, 0x2a000, URZ           // attn_part base
    UIMAD UR46, UR49, 0x440, UR46                       // + hd * 0x440
    UISETP.NE.U32.AND UP0, UPT, UR58, URZ, UPT          // sp > 0 -> publish & exit
    BRA.U !UP0, pp_mha_sp0_merge                        // sp==0 merges splits
    UIADD3 UR47, UPT, UPT, UR58, -0x1, URZ              // slot = sp - 1
    UIMAD UR46, UR47, 0x110, UR46                       // + (sp-1) * 0x110
    IADD3 R30, R24, UR46, RZ                            // O ptr off + col*16
    IADD3 R30, P1, PT, R30, UR10, RZ                    // O ptr lo
    IADD3.X R31, PT, PT, RZ, UR11, RZ, P1, !PT          // O ptr hi
    MOV R32, UR46                                       // {m,l} off -> R32
    IADD3 R32, P1, PT, R32, UR10, RZ                    // {m,l} ptr lo
    IADD3.X R33, PT, PT, RZ, UR11, RZ, P1, !PT          // {m,l} ptr hi
    FADD2.FTZ.RM R40, R40.F32x2.HI_LO, -0.0             // canonicalize +0.0f -> -0.0f
    FADD2.FTZ.RM R42, R42.F32x2.HI_LO, -0.0             // canon O[2..3]
    FADD2.FTZ.RM R44, R44.F32x2.HI_LO, -0.0             // canon O[4..5]
    FADD2.FTZ.RM R46, R46.F32x2.HI_LO, -0.0             // canon O[6..7]
    FADD2.FTZ.RM R28, R28.F32x2.HI_LO, -0.0             // canon {m,l}
    @P0 STG.E.128.STRONG.GPU desc[UR42][R30.64], R40    // publish O[0..3]
    @P0 STG.E.128.STRONG.GPU desc[UR42][R30.64+0x80], R44  // publish O[4..7]
    @P4 STG.E.64.STRONG.GPU desc[UR42][R32.64+0x100], R28  // publish {m,l}
    BRA.U pp_tq_dequeue                                 // sp>0 done -> dequeue next
    pp_mha_sp0_merge:
    UIADD3 UR60, UPT, UPT, UR59, -0x1, URZ              // s = n_splits - 1 .. 1
    pp_mha_sp0_loop:
    UIADD3 UR47, UPT, UPT, UR60, -0x1, URZ              // slot = s - 1
    UIMAD UR47, UR47, 0x110, UR46                       // + (s-1) * 0x110
    IADD3 R30, R24, UR47, RZ                            // O ptr off + col*16
    IADD3 R30, P1, PT, R30, UR10, RZ                    // O ptr lo
    IADD3.X R31, PT, PT, RZ, UR11, RZ, P1, !PT          // O ptr hi
    MOV R32, UR47                                       // {m,l} off -> R32
    IADD3 R32, P1, PT, R32, UR10, RZ                    // {m,l} ptr lo
    IADD3.X R33, PT, PT, RZ, UR11, RZ, P1, !PT          // {m,l} ptr hi
    pp_mha_sp0_poll:
    @P0 LDG.E.128.STRONG.GPU R60, [R30.64]              // poll ext O[0..3]
    @P0 LDG.E.128.STRONG.GPU R64, [R30.64+0x80]         // poll ext O[4..7]
    @P0 LDG.E.64.STRONG.GPU R56, [R32.64+0x100]         // poll ext {m,l}
    @P0 VIMNMX3.U32 R34, R60, R61, R62, PT              // sentinel check O[0..2]
    @P0 VIMNMX3.U32 R35, R63, R64, R65, PT              // sentinel check O[3..5]
    @P0 VIMNMX3.U32 R36, R66, R67, R56, PT              // sentinel check O[6..7],m
    @P0 VIMNMX3.U32 R34, R34, R35, R36, PT              // merge checks
    @P0 VIMNMX3.U32 R34, R34, R57, R34, PT              // include l
    ISETP.EQ.U32.AND P1, PT, R34, RZ, P0                // any field == +0.0f?
    @P1 BRA.U.ANY pp_mha_sp0_poll                       // spin until split ready
    // Self-zero slot for next same-parity step BEFORE writing attn_out!
    @P0 STG.E.128.STRONG.GPU desc[UR42][R30.64], RZ     // zero O[0..3] slot
    @P0 STG.E.128.STRONG.GPU desc[UR42][R30.64+0x80], RZ  // zero O[4..7] slot
    @P4 STG.E.64.STRONG.GPU desc[UR42][R32.64+0x100], RZ  // zero {m,l} slot
    FMNMX.FTZ R70, R28, R56, !PT                        // m_new
    FADD.FTZ R72, R28, -R70                             // m_cur - m_new
    FADD.FTZ R74, R56, -R70                             // m_ext - m_new
    MUFU.EX2 R72, R72                                   // w_cur
    MUFU.EX2 R74, R74                                   // w_ext
    FMUL.FTZ R29, R29, R72                              // l_cur *= w_cur
    FFMA.FTZ R29, R57, R74, R29                         // l_new
    MOV R28, R70                                        // m_cur = m_new
    MOV R73, R72                                        // broadcast w_cur hi
    MOV R75, R74                                        // broadcast w_ext hi
    @P0 FMUL2.FTZ R40, R40.F32x2.HI_LO, R72.F32x2.HI_LO // rescale O[0..1] w_cur
    @P0 FMUL2.FTZ R42, R42.F32x2.HI_LO, R72.F32x2.HI_LO // rescale O[2..3] w_cur
    @P0 FMUL2.FTZ R44, R44.F32x2.HI_LO, R72.F32x2.HI_LO // rescale O[4..5] w_cur
    @P0 FMUL2.FTZ R46, R46.F32x2.HI_LO, R72.F32x2.HI_LO // rescale O[6..7] w_cur
    @P0 FFMA2.FTZ R40, R60.F32x2.HI_LO, R74.F32x2.HI_LO, R40.F32x2.HI_LO  // O[0..1] += w_ext*Oe
    @P0 FFMA2.FTZ R42, R62.F32x2.HI_LO, R74.F32x2.HI_LO, R42.F32x2.HI_LO  // O[2..3] += w_ext*Oe
    @P0 FFMA2.FTZ R44, R64.F32x2.HI_LO, R74.F32x2.HI_LO, R44.F32x2.HI_LO  // O[4..5] += w_ext*Oe
    @P0 FFMA2.FTZ R46, R66.F32x2.HI_LO, R74.F32x2.HI_LO, R46.F32x2.HI_LO  // O[6..7] += w_ext*Oe
    UIADD3 UR60, UPT, UPT, UR60, -0x1, URZ              // --s
    UISETP.NE.U32.AND UP0, UPT, UR60, URZ, UPT          // more splits left?
    BRA.U UP0, pp_mha_sp0_loop                          // merge next split
    MUFU.RCP R58, R29                                   // inv_l = 1.0f / l_total
    MOV R59, R58                                        // broadcast inv_l hi
    @P0 FMUL2.FTZ R40, R40.F32x2.HI_LO, R58.F32x2.HI_LO // norm O[0..1] * inv_l
    @P0 FMUL2.FTZ R42, R42.F32x2.HI_LO, R58.F32x2.HI_LO // norm O[2..3] * inv_l
    @P0 FMUL2.FTZ R44, R44.F32x2.HI_LO, R58.F32x2.HI_LO // norm O[4..5] * inv_l
    @P0 FMUL2.FTZ R46, R46.F32x2.HI_LO, R58.F32x2.HI_LO // norm O[6..7] * inv_l
    // -----------------------------------------------------------------------------------------------------------------
    // MHA EPILOGUE: pack F32->BF16x8, canonicalize +0.0 -> -0.0 sentinel, write attn_out[l][hd] (+0x1e000)
    // -----------------------------------------------------------------------------------------------------------------
    pp_mha_store_attn:
    F2FP.BF16.F32.PACK_AB R40, R41, R40                 // pack O[0..1] -> BF16x2
    F2FP.BF16.F32.PACK_AB R41, R43, R42                 // pack O[2..3] -> BF16x2
    F2FP.BF16.F32.PACK_AB R42, R45, R44                 // pack O[4..5] -> BF16x2
    F2FP.BF16.F32.PACK_AB R43, R47, R46                 // pack O[6..7] -> BF16x2
    HSET2.BF16_V2.EQ.AND R22, R40, RZ.H0_H0, PT         // detect +0.0 O[0..1]
    HSET2.BF16_V2.EQ.AND R23, R41, RZ.H0_H0, PT         // detect +0.0 O[2..3]
    HSET2.BF16_V2.EQ.AND R25, R42, RZ.H0_H0, PT         // detect +0.0 O[4..5]
    HSET2.BF16_V2.EQ.AND R26, R43, RZ.H0_H0, PT         // detect +0.0 O[6..7]
    UIMAD UR37, UR48, 0x800, UR54                       // layer*0x800 + act_set
    UIADD3 UR37, UPT, UPT, UR37, 0x1e000, URZ           // + attn_out (+0x1e000)
    ULEA UR37, UR49, UR37, 0x7                          // + hd * 128 B
    LOP3.LUT R40, R40, 0x80008000, R22, 0xf8, !PT       // canon O[0..1]
    LOP3.LUT R41, R41, 0x80008000, R23, 0xf8, !PT       // canon O[2..3]
    LOP3.LUT R42, R42, 0x80008000, R25, 0xf8, !PT       // canon O[4..5]
    LOP3.LUT R43, R43, 0x80008000, R26, 0xf8, !PT       // canon O[6..7]
    IADD3 R25, R24, UR37, RZ                            // attn_out + col*16
    @P0 STG.E.128.STRONG.GPU [R25.U32+UR10], R40        // store 8 BF16 attn_out
    BRA.U pp_tq_dequeue                                 // MHA done -> dequeue next
    pp_mha_w07_exit:
    ULEA UR36, UR17, UR16, 0x4                          // &w07_save[warp] - 0x700
    LDS.64 R24, [UR36+0x700]                            // Restore W0..7 {dyn_idx, ord}
    R2UR UR26, R24                                      // restore W0..7 dyn_idx
    R2UR UR27, R25                                      // restore W0..7 ord
    BRA.U pp_tq_dequeue                                 // W0..7 resume task dequeue

    // ---- Amortized Previous-Step ActSet Zeroing (overlapped with KIND_LM!) ----
    pp_w811_zero_prev_actset:
    UIADD3 UR40, UPT, UPT, UR52, -0x1, URZ              // prev_step = step - 1
    ULOP3.LUT UR40, UR40, 0xff, URZ, 0xc0, !UPT         // prev_step & 255
    USHF.L.U32 UR40, UR40, 0x2, URZ                     // u32 slot byte offset
    USHF.L.U32 UR55, UR6, 0x1, URZ                      // expected = 2 * die_sms
    MOV R24, UR40                                       // slot off -> R24
    pp_w811_wait_sz_prev:
    @P4 LDG.E.STRONG.GPU R26, [R24.U32+UR10+0x200]      // poll step_zero_arr
    ISETP.LT.U32.AND P0, PT, R26, UR55, P4              // all W15+W8 arrived?
    @P0 BRA.U.ANY pp_w811_wait_sz_prev                  // wait prev ActSet free
    UIADD3 UR40, UPT, UPT, UR52, -0x2, URZ              // step - 2 slot to reset
    ULOP3.LUT UR40, UR40, 0xff, URZ, 0xc0, !UPT         // (step - 2) & 255
    USHF.L.U32 UR40, UR40, 0x2, URZ                     // u32 slot byte offset
    MOV R24, UR40                                       // slot off -> R24
    ULOP3.LUT UR40, UR25, UR18, URZ, 0xfc, !UPT         // rank==0 && q==0?
    ISETP.EQ.U32.AND P0, PT, RZ, UR40, P4               // single leader thread?
    @P0 STG.E.STRONG.GPU [R24.U32+UR10+0x200], RZ       // reset slot step-2
    UIADD3 UR40, UPT, UPT, UR52, -0x1, URZ              // prev_step = step - 1
    ULOP3.LUT UR40, UR40, 0x1, URZ, 0xc0, !UPT          // prev_parity
    UIMAD UR55, UR40, 0x30000, URZ                      // prev_parity * 192 KiB
    UIADD3 UR55, UPT, UPT, UR55, 0x1000, URZ            // prev ActSet base
    USHF.L.U32 UR40, UR18, 0x5, URZ                     // q * 32
    IADD3 R26, R17, UR40, RZ                            // tid128 = q*32 + lane
    MOV R27, UR25                                       // my_rank -> R27
    SHF.L.U32 R27, R27, 0x7, RZ                         // my_rank * 128 u128s
    IADD3 R26, R26, R27, RZ                             // start u128 index
    USHF.L.U32 UR40, UR6, 0x7, URZ                      // stride = die_sms * 128
    pp_w811_zero_loop:
    ISETP.LT.U32.AND P0, PT, R26, 0x3000, PT            // 0x30000 / 16 = 0x3000 u128s
    SHF.L.U32 R28, R26, 0x4, RZ                         // u128 idx * 16 B
    IADD3 R28, R28, UR55, RZ                            // + prev ActSet base
    IADD3 R26, R26, UR40, RZ                            // advance u128 index
    @P0 STG.E.128.STRONG.GPU [R28.U32+UR10], RZ         // zero 16 B in prev ActSet
    @P0 BRA.U.ANY pp_w811_zero_loop                     // loop until 192 KiB cleared
    FENCE.VIEW.ASYNC.G                                  // publish zeroed ActSet
    UMOV UR32, UR52                                     // zeroed_step = step
    BRA.U pp_w811_after_zero                            // resume dispatch

    // ---- STEP_END / DONE: Cross-Die Argmax -> BF16 124M Embedding (writes Die 0 ActSet[next&1]!) ----
    pp_w811_step_end:
    MOV R32, UR26                                       // local best_val -> R32
    MOV R33, UR27                                       // local best_tok -> R33
    LOP3.LUT R33, R33, 0xffffffff, RZ, 0x3c, !PT        // ~tok (lower tok wins)
    SHF.R.S32.HI R34, RZ, 0x1f, R32                     // sign mask (0 or -1)
    LOP3.LUT R34, R34, 0x80000000, RZ, 0xfc, !PT        // flip key mask
    LOP3.LUT R32, R32, R34, RZ, 0x3c, !PT               // ordered u32 float key
    ULOP3.LUT UR35, UR52, 0x1, URZ, 0xc0, !UPT          // step_parity
    USHF.L.U32 UR36, UR35, 0x3, URZ                     // u64 slot off (parity*8)
    USHF.L.U32 UR37, UR35, 0x2, URZ                     // u32 slot off (parity*4)
    MOV R30, UR36                                       // u64 off -> R30
    MOV R31, UR37                                       // u32 off -> R31
    MOV R34, R33                                        // pack lo = ~tok
    MOV R35, R32                                        // pack hi = ordered logit
    @P4 ATOMG.E.MAX.64.STRONG.GPU PT, R36, [R30.U32+UR10+0x700], R34  // merge die_best
    LDCU.64 UR26, c[0x3][0x240]                         // reset running argmax
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x080], RZ  // w811_bar (mbar 16)
    MOV R25, UR30                                       // w811_bar expect_phase
    pp_w811_se_bar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x080], R25  // poll w811_bar
    @!P0 BRA.U.ANY pp_w811_se_bar                       // wait all 4 W8..11 warps
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT   // flip w811_bar phase
    MOV R25, 0x1                                        // atomic increment = 1
    @P3 ATOMG.E.ADD.STRONG.GPU PT, R36, [R31.U32+UR10+0x780], R25  // arrive argmax_arr
    @P3 IADD3 R36, R36, 0x1, RZ                         // arrival count = old + 1
    @P3 ISETP.EQ.U32.AND P0, PT, R36, UR6, PT           // am I last CTA on die?
    @!P3 ISETP.NE.U32.AND P0, PT, RZ, RZ, PT            // non-leader -> false
    VOTEU.ANY UP0, P0                                   // broadcast last-CTA flag
    UISETP.EQ.U32.AND UP2, UPT, UR47, 0x7, UPT          // UP2 = KIND_DONE
    BRA.U UP0, pp_w811_last_cta                         // last CTA exchanges dies
    BRA.U UP2, pp_teardown                              // DONE -> teardown
    BRA.U pp_w811_se_wait_amx                           // others wait argmax_done

    // -----------------------------------------------------------------------------------------------------------------
    // STEP_END LAST CTA: cross-die 64b ATOMG.E.MAX argmax, write out_tokens, clear flags & launch next embed
    // -----------------------------------------------------------------------------------------------------------------
    pp_w811_last_cta:
    @P4 LDG.E.64.STRONG.GPU R36, [R30.U32+UR10+0x700]   // read local die_best
    @P4 ATOMG.E.MAX.64.STRONG.GPU PT, RZ, [R30.U32+UR10+0x680], R36  // pub local best
    @P4 ATOMG.E.MAX.64.STRONG.GPU PT, RZ, [R30.U32+UR8+0x680],  R36  // pub peer best
    @P4 ATOMG.E.ADD.STRONG.GPU PT, RZ, [R31.U32+UR10+0x800], R25  // arrive local both
    @P4 ATOMG.E.ADD.STRONG.GPU PT, RZ, [R31.U32+UR8+0x800],  R25  // arrive peer both
    pp_w811_wait_both:
    LDG.E.STRONG.GPU R34, [R31.U32+UR10+0x800]          // poll both_dies[parity]
    ISETP.GE.U32.AND P0, PT, R34, 0x2, PT               // both dies arrived?
    VOTEU.ANY UP1, P0                                   // broadcast ready
    BRA.U !UP1, pp_w811_wait_both                       // spin until peer arrives
    LDG.E.64.STRONG.GPU R36, [R30.U32+UR10+0x680]       // read global winner
    LOP3.LUT R36, R36, 0xffffffff, RZ, 0x3c, !PT        // un-invert winning tok
    UISETP.EQ.U32.AND UP1, UPT, UR24, URZ, UPT          // on Die 0?
    BRA.U !UP1, pp_w811_skip_tok_wr                     // Die 1 skips out_tokens wr
    LDCU.64 UR40, c[0x0][0x3d0]                         // out_tokens
    USHF.L.U32 UR46, UR52, 0x2, URZ                     // step * 4 B
    MOV R27, UR46                                       // out_tokens off -> R27
    FENCE.VIEW.ASYNC.G                                  // order global writes
    @P4 STG.E.STRONG.GPU [R27.U32+UR40], R36            // write out_tokens[step]
    pp_w811_skip_tok_wr:
    BRA.U UP2, pp_w811_done_publish                     // DONE -> publish all_done
    @P4 STG.E.64.STRONG.GPU [R30.U32+UR10+0x700], RZ    // clear die_best
    @P4 STG.E.64.STRONG.GPU [R30.U32+UR10+0x680], RZ    // clear argmax_peer
    @P4 STG.E.STRONG.GPU    [R31.U32+UR10+0x780], RZ    // clear argmax_arr
    @P4 STG.E.STRONG.GPU    [R31.U32+UR10+0x800], RZ    // clear both_dies
    UIADD3 UR40, UPT, UPT, UR52, 0x1, URZ               // next_step = step + 1
    ULOP3.LUT UR41, UR40, 0x1, URZ, 0xc0, !UPT          // next_parity = next_step & 1
    R2UR UR38, R36                                      // next_tok
    UISETP.GE.U32.AND UP1, UPT, UR38, 0x6230, UPT       // tok >= 25136?
    UMOV UR58, URZ                                      // owner_die = 0
    @UP1 UMOV UR58, 0x1                                 // owner_die = 1
    UISETP.EQ.U32.AND UP1, UPT, UR58, UR24, UPT         // winner die?
    BRA.U !UP1, pp_w811_se_wait_amx                     // non-owner waits amx_done
    BRA.U hyb_emb_f8_decode                             // decode F8C12 wte -> SMEM
    hyb_emb_ret:
    ISETP.EQ.U32.AND P3, PT, RZ, UR18, P4               // restore P3 = (q==0 && l==0)
    ISETP.LT.U32.AND P5, PT, R17, 0x4, PT               // restore P5 = (lane < 4)
    UIADD3 UR40, UPT, UPT, UR52, 0x1, URZ               // next_step = step + 1
    ULOP3.LUT UR41, UR40, 0x1, URZ, 0xc0, !UPT          // next_parity
    UISETP.EQ.U32.AND UP1, UPT, UR24, URZ, UPT          // on Die 0?
    USEL UR36, UR10, UR8, UP1                           // Die 0 ActSet ptr lo
    USEL UR37, UR11, UR9, UP1                           // Die 0 ActSet ptr hi
    UIMAD UR54, UR41, 0x30000, URZ                      // next_parity * 192 KiB
    UIADD3 UR54, UPT, UPT, UR54, 0x1000, URZ            // next_set_off
    UIADD3 UR55, UPT, UPT, UR54, 0x02000, URZ           // next h_buf[0] off
    UIADD3 UR59, UPT, UPT, UR54, 0x0f000, URZ           // next h_scaled[0] off
    LDCU.64 UR38, c[0x0][0x3a0]                         // aux ptr
    LDCU UR58, c[0x0][0x3e4]                            // pos
    UIADD3 UR58, UPT, UPT, UR58, UR40, URZ              // pos + step + 1
    LDS R26, [UR16+0x468]                               // aux_offs[10] = wpe
    LDS R27, [UR16+0x470]                               // aux_offs[12] = ln_w_all
    UIMAD UR58, UR58, 0x600, URZ                        // (pos+step+1) * 1536 B
    IADD3 R26, R26, UR58, RZ                            // wpe[pos+step+1] base off
    // Hoist all 3 wpe (R84..R95) and ln_1_w[0] (R96..R107) LDG.E.128 loads (<=R107 << R126!)
    SHF.L.U32 R28, R17, 0x4, RZ                         // lane * 16 B
    IADD3 R29, R28, R27, RZ                             // ln_1_w[0] + lane*16
    IADD3 R28, R28, R26, RZ                             // wpe + lane*16
    LDG.E.128 R84, [R28.U32+UR38]                       // wpe iter 0
    LDG.E.128 R88, [R28.U32+UR38+0x200]                 // wpe iter 1
    LDG.E.128 R92, [R28.U32+UR38+0x400]                 // wpe iter 2
    LDG.E.128 R96, [R29.U32+UR38]                       // ln_1_w[0] iter 0
    LDG.E.128 R100, [R29.U32+UR38+0x200]                // ln_1_w[0] iter 1
    LDG.E.128 R104, [R29.U32+UR38+0x400]                // ln_1_w[0] iter 2
    MOV R33, R17                                        // chunk idx c = lane
    pp_emb_loop:
    ISETP.LT.U32.AND P1, PT, R33, 0x60, PT              // c < 96 BF16x8 groups?
    SHF.L.U32 R38, R33, 0x4, RZ                         // c * 16 B (8 BF16s)
    @P1 LDS.128 R40, [R38+UR16+0x0800]                  // 8 decoded lossless BF16s wte
    MOV R44, R84                                        // shift pipeline ->R44
    MOV R45, R85                                        // shift pipeline ->R45
    MOV R46, R86                                        // shift pipeline ->R46
    MOV R47, R87                                        // shift pipeline ->R47
    MOV R64, R96                                        // shift pipeline ->R64
    MOV R65, R97                                        // shift pipeline ->R65
    MOV R66, R98                                        // shift pipeline ->R66
    MOV R67, R99                                        // shift pipeline ->R67
    LOP3.LUT R49, R40, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R40->F32
    SHF.L.U32 R48, R40, 0x10, RZ                        // lo BF16 R40->F32
    LOP3.LUT R35, R44, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R44->F32
    SHF.L.U32 R34, R44, 0x10, RZ                        // lo BF16 R44->F32
    @P1 FADD.FTZ R48, R48, R34                          // h[0] = wte[0]+wpe[0]
    @P1 FADD.FTZ R49, R49, R35                          // h[1] = wte[1]+wpe[1]
    LOP3.LUT R51, R41, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R41->F32
    SHF.L.U32 R50, R41, 0x10, RZ                        // lo BF16 R41->F32
    LOP3.LUT R35, R45, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R45->F32
    SHF.L.U32 R34, R45, 0x10, RZ                        // lo BF16 R45->F32
    @P1 FADD.FTZ R50, R50, R34                          // h[2] = wte[2]+wpe[2]
    @P1 FADD.FTZ R51, R51, R35                          // h[3] = wte[3]+wpe[3]
    LOP3.LUT R53, R42, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R42->F32
    SHF.L.U32 R52, R42, 0x10, RZ                        // lo BF16 R42->F32
    LOP3.LUT R35, R46, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R46->F32
    SHF.L.U32 R34, R46, 0x10, RZ                        // lo BF16 R46->F32
    @P1 FADD.FTZ R52, R52, R34                          // h[4] = wte[4]+wpe[4]
    @P1 FADD.FTZ R53, R53, R35                          // h[5] = wte[5]+wpe[5]
    LOP3.LUT R55, R43, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R43->F32
    SHF.L.U32 R54, R43, 0x10, RZ                        // lo BF16 R43->F32
    LOP3.LUT R35, R47, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R47->F32
    SHF.L.U32 R34, R47, 0x10, RZ                        // lo BF16 R47->F32
    @P1 FADD.FTZ R54, R54, R34                          // h[6] = wte[6]+wpe[6]
    @P1 FADD.FTZ R55, R55, R35                          // h[7] = wte[7]+wpe[7]
    // h_scaled[0] = bf16(h * ln_1_w[0]) -> Die 0!
    LOP3.LUT R35, R64, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R64->F32
    SHF.L.U32 R34, R64, 0x10, RZ                        // lo BF16 R64->F32
    FMUL.FTZ R34, R48, R34                              // h[0] * ln_1_w[0]
    FMUL.FTZ R35, R49, R35                              // h[1] * ln_1_w[1]
    F2FP.BF16.F32.PACK_AB R68, R35, R34                 // pack h_sc[0..1]
    LOP3.LUT R35, R65, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R65->F32
    SHF.L.U32 R34, R65, 0x10, RZ                        // lo BF16 R65->F32
    FMUL.FTZ R34, R50, R34                              // h[2] * ln_1_w[2]
    FMUL.FTZ R35, R51, R35                              // h[3] * ln_1_w[3]
    F2FP.BF16.F32.PACK_AB R69, R35, R34                 // pack h_sc[2..3]
    LOP3.LUT R35, R66, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R66->F32
    SHF.L.U32 R34, R66, 0x10, RZ                        // lo BF16 R66->F32
    FMUL.FTZ R34, R52, R34                              // h[4] * ln_1_w[4]
    FMUL.FTZ R35, R53, R35                              // h[5] * ln_1_w[5]
    F2FP.BF16.F32.PACK_AB R70, R35, R34                 // pack h_sc[4..5]
    LOP3.LUT R35, R67, 0xffff0000, RZ, 0xc0, !PT        // hi BF16 R67->F32
    SHF.L.U32 R34, R67, 0x10, RZ                        // lo BF16 R67->F32
    FMUL.FTZ R34, R54, R34                              // h[6] * ln_1_w[6]
    FMUL.FTZ R35, R55, R35                              // h[7] * ln_1_w[7]
    F2FP.BF16.F32.PACK_AB R71, R35, R34                 // pack h_sc[6..7]
    HSET2.BF16_V2.EQ.AND R35, R68, RZ.H0_H0, PT         // detect +0.0 R68
    LOP3.LUT R68, R68, 0x80008000, R35, 0xf8, !PT       // canon +0->-0 R68
    HSET2.BF16_V2.EQ.AND R35, R69, RZ.H0_H0, PT         // detect +0.0 R69
    LOP3.LUT R69, R69, 0x80008000, R35, 0xf8, !PT       // canon +0->-0 R69
    HSET2.BF16_V2.EQ.AND R35, R70, RZ.H0_H0, PT         // detect +0.0 R70
    LOP3.LUT R70, R70, 0x80008000, R35, 0xf8, !PT       // canon +0->-0 R70
    HSET2.BF16_V2.EQ.AND R35, R71, RZ.H0_H0, PT         // detect +0.0 R71
    LOP3.LUT R71, R71, 0x80008000, R35, 0xf8, !PT       // canon +0->-0 R71
    IADD3 R39, R38, UR59, RZ                            // next h_scaled[0] + c*16
    @P1 STG.E.128.STRONG.GPU [R39.U32+UR36], R68        // write h_scaled[0] -> D0
    // Canonicalize +0.0f -> -0.0f for all 8 h_buf floats -> Die 0!
    @P1 FADD2.FTZ.RM R48, R48.F32x2.HI_LO, -0.0         // canon h[0..1]
    @P1 FADD2.FTZ.RM R50, R50.F32x2.HI_LO, -0.0         // canon h[2..3]
    @P1 FADD2.FTZ.RM R52, R52.F32x2.HI_LO, -0.0         // canon h[4..5]
    @P1 FADD2.FTZ.RM R54, R54.F32x2.HI_LO, -0.0         // canon h[6..7]
    SHF.L.U32 R38, R33, 0x5, RZ                         // c * 32 B (8 F32s)
    IADD3 R38, R38, UR55, RZ                            // next h_buf[0] + c*32
    @P1 STG.E.128.STRONG.GPU [R38.U32+UR36], R48        // write h_buf[0..3] -> D0
    @P1 STG.E.128.STRONG.GPU [R38.U32+UR36+0x10], R52   // write h_buf[4..7]->D0
    // Per-16-elem {s1, s2} pair (48 pairs) -> Die 0 ln_part[0] (+0x100)!
    @P1 FADD.FTZ R40, R48, R49                          // s1 = h[0] + h[1]
    @P1 FADD.FTZ R41, R50, R51                          // h[2] + h[3]
    @P1 FADD.FTZ R40, R40, R41                          // s1 = sum(h[0..7])
    @P1 FADD.FTZ R41, R52, R53                          // h[4] + h[5]
    @P1 FADD.FTZ R42, R54, R55                          // h[6] + h[7]
    @P1 FADD.FTZ R41, R41, R42                          // sum(h[4..7])
    @P1 FADD.FTZ R40, R40, R41                          // s1 = sum(h[0..7])
    @P1 FMUL.FTZ R41, R48, R48                          // s2 = h[0]^2
    @P1 FFMA.FTZ R41, R49, R49, R41                     // s2 += h[1]^2
    @P1 FFMA.FTZ R41, R50, R50, R41                     // s2 += h[2]^2
    @P1 FFMA.FTZ R41, R51, R51, R41                     // s2 += h[3]^2
    @P1 FFMA.FTZ R41, R52, R52, R41                     // s2 += h[4]^2
    @P1 FFMA.FTZ R41, R53, R53, R41                     // s2 += h[5]^2
    @P1 FFMA.FTZ R41, R54, R54, R41                     // s2 += h[6]^2
    @P1 FFMA.FTZ R41, R55, R55, R41                     // s2 += h[7]^2
    SHFL.DOWN PT, R42, R40, 0x1, 0x1f                   // gather odd-lane s1
    SHFL.DOWN PT, R43, R41, 0x1, 0x1f                   // gather odd-lane s2
    @P1 FADD.FTZ R40, R40, R42                          // pair s1 (16 elems)
    @P1 FADD.FTZ R41, R41, R43                          // pair s2 (16 elems)
    @P1 FADD2.FTZ.RM R40, R40.F32x2.HI_LO, -0.0         // canon {s1,s2}
    LOP3.LUT R35, R17, 0x1, RZ, 0xc0, !PT               // lane & 1
    ISETP.EQ.U32.AND P0, PT, R35, RZ, P1                // even lane && c<96?
    SHF.R.U32.HI R38, RZ, 0x1, R33                      // pair_idx = c >> 1
    SHF.L.U32 R38, R38, 0x3, RZ                         // pair_idx * 8 B
    IADD3 R38, R38, UR54, RZ                            // + next ActSet base
    @P0 STG.E.64.STRONG.GPU [R38.U32+UR36+0x100], R40   // write ln_part[0]
    MOV R84, R88                                        // shift pipeline ->R84
    MOV R85, R89                                        // shift pipeline ->R85
    MOV R86, R90                                        // shift pipeline ->R86
    MOV R87, R91                                        // shift pipeline ->R87
    MOV R88, R92                                        // shift pipeline ->R88
    MOV R89, R93                                        // shift pipeline ->R89
    MOV R90, R94                                        // shift pipeline ->R90
    MOV R91, R95                                        // shift pipeline ->R91
    MOV R96, R100                                       // shift pipeline ->R96
    MOV R97, R101                                       // shift pipeline ->R97
    MOV R98, R102                                       // shift pipeline ->R98
    MOV R99, R103                                       // shift pipeline ->R99
    MOV R100, R104                                      // shift pipeline ->R100
    MOV R101, R105                                      // shift pipeline ->R101
    MOV R102, R106                                      // shift pipeline ->R102
    MOV R103, R107                                      // shift pipeline ->R103
    IADD3 R33, R33, 0x20, RZ                            // c += 32 (next iter)
    ISETP.LT.U32.AND P0, PT, R33, 0x60, PT              // c < 96?
    @P0 BRA.U.ANY pp_emb_loop                           // next embed iter (0..2)
    UIMAD UR55, UR53, 0x30000, URZ                      // step_parity * 192 KiB
    UIADD3 UR55, UPT, UPT, UR55, 0x1000, URZ            // cur ActSet base
    MOV R34, UR55                                       // argmax_done off -> R34
    MOV R35, 0x1                                        // done flag = 1
    FENCE.VIEW.ASYNC.G                                  // order embed writes first
    @P4 STG.E.STRONG.GPU [R34.U32+UR10], R35            // set local argmax_done
    @P4 STG.E.STRONG.GPU [R34.U32+UR8],  R35            // set peer argmax_done

    // -----------------------------------------------------------------------------------------------------------------
    // STEP_END SYNC: wait argmax_done[step&1], bump step_zero_arr[step] (+0x200) via REDG.E.ADD -> next step
    // -----------------------------------------------------------------------------------------------------------------
    pp_w811_se_wait_amx:
    UIMAD UR55, UR53, 0x30000, URZ                      // step_parity * 192 KiB
    UIADD3 UR55, UPT, UPT, UR55, 0x1000, URZ            // cur ActSet base
    MOV R27, UR55                                       // argmax_done off -> R27
    pp_w811_amx_loop:
    @P4 LDG.E.STRONG.GPU R34, [R27.U32+UR10]            // poll argmax_done
    ISETP.EQ.U32.AND P0, PT, R34, RZ, P4                // not ready yet?
    @P0 BRA.U.ANY pp_w811_amx_loop                      // spin until embed done
    ULOP3.LUT UR39, UR52, 0xff, URZ, 0xc0, !UPT         // step & 255
    USHF.L.U32 UR39, UR39, 0x2, URZ                     // u32 slot byte offset
    MOV R26, UR39                                       // slot off -> R26
    MOV R25, 0x1                                        // REDG increment = 1
    @P3 REDG.E.ADD.STRONG.GPU [R26.U32+UR10+0x200], R25 // mark W8 done
    BRA.U pp_tq_dequeue                                 // start next step

    // -----------------------------------------------------------------------------------------------------------------
    // DONE PUBLISH: final step sets argmax_done[step&1]=1 and all_done (+0x100)=1, then enters teardown
    // -----------------------------------------------------------------------------------------------------------------
    pp_w811_done_publish:
    UIMAD UR55, UR53, 0x30000, URZ                      // step_parity * 192 KiB
    UIADD3 UR55, UPT, UPT, UR55, 0x1000, URZ            // cur ActSet base
    MOV R34, UR55                                       // argmax_done off -> R34
    MOV R35, 0x1                                        // done flag = 1
    FENCE.VIEW.ASYNC.G                                  // order out_tokens write
    @P4 STG.E.STRONG.GPU [R34.U32+UR10], R35            // set argmax_done=1
    @P4 STG.E.STRONG.GPU [RZ.U32+UR10+0x100], R35       // set all_done=1
    BRA.U pp_teardown                                   // enter teardown

    // =================================================================================================================
    // TEARDOWN: CTA Sync, TMEM Dealloc, Cooperative ActSet[last] Reset & Persistent Header Reset
    // =================================================================================================================
    pp_teardown:
    BAR.SYNC 0x0                                        // CTA-wide exit sync
    UCGABAR_ARV                                         // cluster exit barrier arrive
    UCGABAR_WAIT                                        // wait peer CTA idle
    UISETP.EQ.U32.AND UP0, UPT, UR17, 0xc, UPT          // W12 frees TMEM?
    UMOV UR21, 0xffff0000                               // TMEM dealloc bitmask
    LDC.64 R20, c[0x3][0x238]                           // load dealloc masks
    ISETP.EQ.U32.AND P0, PT, R16, 0x180, PT             // W12 lane 0?
    @UP0 UTCATOMSWS.AND URZ, UR21                       // dealloc 512 TMEM cols
    @P0 ATOMS.AND RZ, [UR16-0x3ac], R20                 // clear TMEM used mask
    @P0 ATOMS.AND RZ, [UR16-0x3a8], R21                 // clear TMEM owner bit
    BAR.SYNC 0x0                                        // CTA-wide exit sync
    CCTL.IVALL                                          // flush cluster SMEM view
    ISETP.EQ.U32.AND P5, PT, R16, RZ, PT                // P5 = (tid == 0)
    MOV R22, 0x1                                        // atomic increment = 1
    @P5 ATOMG.E.ADD.STRONG.GPU PT, RZ, [RZ.U32+UR10+0x180], R22  // arrive td_arr
    pp_td_wait1:
    @P5 LDG.E.STRONG.GPU R26, [RZ.U32+UR10+0x180]       // poll td_arr
    ISETP.LT.U32.AND P0, PT, R26, UR6, P5               // all die CTAs exited?
    @P0 BRA.U.ANY pp_td_wait1                           // spin until td_arr==die_sms
    BAR.SYNC 0x0                                        // broadcast exit release
    LDS R25, [UR16+0x784]                               // my_rank
    ULOP3.LUT UR20, URZ, 0x1, UR0, 0x44, !UPT           // (n_steps - 1) & 1
    UIMAD UR20, UR20, 0x30000, URZ                      // last_parity * 192 KiB
    UIADD3 UR20, UPT, UPT, UR20, 0x1000, URZ            // last ActSet base
    SHF.L.U32 R25, R25, 0x9, RZ                         // my_rank * 512 u128s
    IADD3 R25, R25, R16, RZ                             // start u128 idx (+tid)
    USHF.L.U32 UR29, UR6, 0x9, URZ                      // stride = die_sms * 512
    pp_td_zero_last:
    ISETP.LT.U32.AND P0, PT, R25, 0x3000, PT            // 0x30000 / 16 = 0x3000 u128s
    SHF.L.U32 R28, R25, 0x4, RZ                         // u128 idx * 16 B
    IADD3 R28, R28, UR20, RZ                            // + last ActSet base
    IADD3 R25, R25, UR29, RZ                            // advance u128 idx
    @P0 STG.E.128.STRONG.GPU [R28.U32+UR10], RZ         // zero 16 B last ActSet
    @P0 BRA.U.ANY pp_td_zero_last                       // loop until 192 KiB cleared
    FENCE.VIEW.ASYNC.G                                  // commit header reset
    BAR.SYNC 0x0                                        // CTA-wide zeroing done
    @P5 ATOMG.E.ADD.STRONG.GPU PT, R23, [RZ.U32+UR10+0x1c0], R22  // td_arr2
    @P5 STS [UR16+0x7c0], R23                           // broadcast old td_arr2
    BAR.SYNC 0x0                                        // CTA-wide zeroing done
    LDS R24, [UR16+0x7c0]                               // read old td_arr2
    IADD3 R24, R24, 0x1, RZ                             // new td_arr2 count
    ISETP.NE.U32.AND P0, PT, R24, UR6, PT               // not last CTA?
    @P0 EXIT                                            // non-last CTAs exit
    ISETP.LT.U32.AND P0, PT, R16, 0x88, PT              // first 136 threads
    SHF.L.U32 R26, R16, 0x4, RZ                         // tid * 16 B (0..2160 B)
    @P0 STG.E.128.STRONG.GPU [R26.U32+UR10], RZ         // zero ActState header
    FENCE.VIEW.ASYNC.G                                  // commit header reset
    EXIT;                                               // last CTA exits kernel

    // =================================================================================================================
    // COLD SECTIONS (relocated after EXIT so BF16 layer hot loops stay compact in I-cache!)
    // =================================================================================================================
    // =================================================================================================================
    // COLD: Batched F8C12 LM Streamer (Cross-Iter SW-Pipelined, .NA.LTC256B, relocated after EXIT!)
    // =================================================================================================================
    hyb_w07_lm_batch:
    ULOP3.LUT UR36, UR26, 0x1, URZ, 0xc0, !UPT          // start_par = dyn_idx & 1
    ULOP3.LUT UR36, UR36, UR20, URZ, 0x3c, !UPT         // offset = start_par ^ my_set
    UIADD3 UR59, UPT, UPT, UR26, UR36, URZ              // dyn_idx + my_offset
    USHF.R.U32.HI UR59, URZ, 0x1, UR59                  // my_a_lap = (dyn_idx + offset) >> 1
    ULOP3.LUT UR38, UR36, 0x1, URZ, 0x3c, !UPT          // 1 - offset
    UIADD3 UR58, UPT, UPT, UR50, UR38, URZ              // n_tiles + 1 - offset
    USHF.R.U32.HI UR58, URZ, 0x1, UR58                  // my_cnt = (n_tiles + 1 - offset) >> 1
    UIADD3 UR26, UPT, UPT, UR26, UR50, URZ              // dyn_idx += n_tiles (ALL W0..7 warps!)
    UISETP.EQ.U32.AND UP0, UPT, UR58, URZ, UPT          // my_cnt == 0?
    BRA.U UP0, pp_tq_dequeue                            // no LM tiles for this set
    UIMAD UR38, UR36, UR6, UR49                         // my_tile0 = my_rank + offset * die_sms
    MOV R22, UR38                                       // my_tile0 -> low mul
    MOV R24, UR38                                       // my_tile0 -> nib mul
    MOV R124, UR38                                      // my_tile0 -> em0 mul
    IMAD.WIDE.U32 R22, R22, 0x4800, R14                 // R22:23 = low ptr
    IMAD.WIDE.U32 R24, R24, 0x4800, R10                 // R24:25 = nib ptr
    IMAD.WIDE.U32 R124, R124, 0x20, R18                 // R124:125 = em0 ptr (safe across escapes!)
    UIMAD UR60, UR6, 0x9000, URZ                        // stride_w  = 2 * die_sms * 0x4800
    UIMAD UR61, UR6, 0x40, URZ                          // stride_em = 2 * die_sms * 0x20
    UIMAD UR54, UR20, 0x30, URZ                         // dynamic tmem_col = my_set * 48
    ULEA UR34, UR20, UR16, 0x3                          // &a_full[my_set]
    // Prologue: issue iter-0 loads into R32..67, R26:27
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R36, R32, desc[UR44][R22.64] {S4 W2 R- B0,1,2,3,4,5}  // F8C12 low b0
    LDG.E.NA.LTC256B.128.CONSTANT R56, desc[UR44][R24.64+0x1000] {S4 W2}  // F8C12 nib b0
    LDG.E.64.CONSTANT R26, desc[UR42][R124.64] {S4 W3}  // F8C12 em0 meta
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R44, R40, desc[UR44][R22.64+0x1800] {S4 W4}  // F8C12 low b1
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R52, R48, desc[UR44][R22.64+0x3000] {S4 W4}  // F8C12 low b2
    LDG.E.NA.LTC256B.128.CONSTANT R60, desc[UR44][R24.64+0x2800] {S4 W4}  // F8C12 nib b1
    LDG.E.NA.LTC256B.128.CONSTANT R64, desc[UR44][R24.64+0x4000] {S1 W4}  // F8C12 nib b2

    hyb_lm_pipe_loop:
    // Drain cur meta (W3) and issue cur escape prefetch (W1) BEFORE next LDG overwrites R26:27!
    @P4 R2UR UR35, R26 {S2 W- R- B1,3}                  // UR35 = cur esc_off
    LOP3.LUT R79, R27.reuse, 0xffffff, RZ, 0xc0, !PT    // esc_cnt (bits 23:0)
    PRMT R70, R27.reuse, 0x3333, RZ                     // splat hb -> R70 (hb4)
    PRMT R69, R27, 0x3333, RZ                           // splat hb -> R69 (hb4)
    R2UR UR36, R79                                      // UR36 = cur esc_cnt
    IADD3 R2, R17, UR35, RZ                             // esc_off + lane
    UISETP.NE.U32.AND UP3, UPT, UR36, URZ, UPT          // any escapes?
    ISETP.LT.U32.AND P0, PT, R17, UR36, PT              // lane < esc_cnt?
    IMAD.WIDE.U32 R2, R2, 0x4, R122                     // R2:3 = &esc_pool[idx]
    @P0 LDG.E R28, desc[UR42][R2.64] {S1 W1 R- B-}      // prefetch esc[0..31]
    // Block 0 (low=R32..39, nib=R56..59 -> R80..95)
    LOP3.LUT R71, R56, 0x87878787, RZ, 0xc0, !PT {S1 Y W- R- B2}  // nib mask h0 R56
    LOP3.LUT R72, R57, 0x87878787, RZ, 0xc0, !PT {S1 Y} // nib mask h0 R57
    LOP3.LUT R73, R58, 0x87878787, RZ, 0xc0, !PT {S1 Y} // nib mask h0 R58
    LOP3.LUT R74, R59, 0x87878787, RZ, 0xc0, !PT {S1 Y} // nib mask h0 R59
    SHF.R.W.U32 R56, R56, 0x4, R56 {S1 Y}               // hi nib >>4 R56
    IMAD.IADD R71, R70, 0x1, R71 {S1 Y}                 // hi byte +hb4 ->R71
    SHF.R.W.U32 R57, R57, 0x4, R57 {S1 Y}               // hi nib >>4 R57
    IMAD.IADD R72, R70, 0x1, R72 {S1 Y}                 // hi byte +hb4 ->R72
    SHF.R.W.U32 R58, R58, 0x4, R58 {S1 Y}               // hi nib >>4 R58
    IMAD.IADD R73, R70, 0x1, R73 {S1 Y}                 // hi byte +hb4 ->R73
    LOP3.LUT R75, R56, 0x87878787, RZ, 0xc0, !PT {S1 Y} // nib mask h1 R56
    IMAD.IADD R74, R70, 0x1, R74 {S1 Y}                 // hi byte +hb4 ->R74
    SHF.R.W.U32 R59, R59, 0x4, R59 {S2 Y}               // hi nib >>4 R59
    LOP3.LUT R76, R57, 0x87878787, RZ, 0xc0, !PT {S1 Y} // nib mask h1 R57
    LOP3.LUT R77, R58, 0x87878787, RZ, 0xc0, !PT {S1 Y} // nib mask h1 R58
    LOP3.LUT R78, R59, 0x87878787, RZ, 0xc0, !PT {S1 Y} // nib mask h1 R59
    PRMT R80, R32, 0x5140, R71 {S1 Y W- R- B0}          // pack BF16 lo ->R80
    IMAD.IADD R75, R69, 0x1, R75 {S1 Y}                 // hi byte +hb4 ->R75
    PRMT R81, R32, 0x7362, R71 {S1 Y}                   // pack BF16 hi ->R81
    PRMT R82, R33, 0x5140, R72 {S1 Y}                   // pack BF16 lo ->R82
    IMAD.IADD R76, R69, 0x1, R76 {S1 Y}                 // hi byte +hb4 ->R76
    PRMT R83, R33, 0x7362, R72 {S1 Y}                   // pack BF16 hi ->R83
    USHF.L.U32 UR39, UR59, 0x1f, URZ {S1 Y}             // UR39 = UR59 << 31
    PRMT R88, R36, 0x5140, R73 {S1 Y}                   // pack BF16 lo ->R88
    IMAD.IADD R77, R69, 0x1, R77 {S1 Y}                 // hi byte +hb4 ->R77
    PRMT R89, R36, 0x7362, R73 {S3 Y}                   // pack BF16 hi ->R89
    MOV R79, UR39 {S1 Y}                                // a_empty expect_phase->R79
    PRMT R90, R37, 0x5140, R74 {S1 Y}                   // pack BF16 lo ->R90
    IMAD.IADD R78, R69, 0x1, R78 {S1 Y}                 // hi byte +hb4 ->R78
    PRMT R91, R37, 0x7362, R74 {S1 Y}                   // pack BF16 hi ->R91
    PRMT R84, R34, 0x5140, R75 {S1 Y}                   // pack BF16 lo ->R84
    PRMT R85, R34, 0x7362, R75 {S1 Y}                   // pack BF16 hi ->R85
    PRMT R86, R35, 0x5140, R76 {S1 Y}                   // pack BF16 lo ->R86
    PRMT R87, R35, 0x7362, R76 {S1 Y}                   // pack BF16 hi ->R87
    PRMT R92, R38, 0x5140, R77 {S1 Y}                   // pack BF16 lo ->R92
    PRMT R93, R38, 0x7362, R77 {S1 Y}                   // pack BF16 hi ->R93
    PRMT R94, R39, 0x5140, R78 {S1 Y}                   // pack BF16 lo ->R94
    PRMT R95, R39, 0x7362, R78 {S7 Y}                   // pack BF16 hi ->R95
    hyb_lm_wait_ae:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P1, [UR34+0x10], R79 // poll a_empty
    @!P1 BRA.U.ANY hyb_lm_wait_ae                       // spin until A-slot free
    STTM.x16 tmem[UR54], R80 {S1 W- R0 B-}              // store blk 0 -> TMEM+0
    // Block 0 (R32..39, R56..59) and meta (R26:27) are dead! Prefetch next Block 0 (W2) + meta (W3) NOW!
    UISETP.GT.U32.AND UP0, UPT, UR58, 0x1, UPT          // next tile exists?
    BRA.U !UP0, hyb_lm_no_pf0                           // skip pf0 on last tile
    IADD3 R22, P1, PT, R22, UR60, RZ                    // advance low ptr lo
    IADD3.X R23, PT, PT, R23, RZ, RZ, P1, !PT           // carry low ptr hi
    IADD3 R24, P1, PT, R24, UR60, RZ                    // advance nib ptr lo
    IADD3.X R25, PT, PT, R25, RZ, RZ, P1, !PT           // carry nib ptr hi
    IADD3 R124, P1, PT, R124, UR61, RZ                  // advance em0 ptr lo
    IADD3.X R125, PT, PT, R125, RZ, RZ, P1, !PT         // carry em0 ptr hi
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R36, R32, desc[UR44][R22.64] {S4 W2 R- B-}  // w0 EFL2
    LDG.E.NA.LTC256B.128.CONSTANT R56, desc[UR44][R24.64+0x1000] {S4 W2}  // F8C12 nib b0
    LDG.E.64.CONSTANT R26, desc[UR42][R124.64] {S4 W3}  // F8C12 em0 meta
    hyb_lm_no_pf0:
    // Block 1 (low=R40..47, nib=R60..63 -> R96..111 ping-pong! ZERO B0 wait!)
    LOP3.LUT R71, R60, 0x87878787, RZ, 0xc0, !PT {S1 Y W- R- B4}  // nib mask h0 R60
    LOP3.LUT R72, R61, 0x87878787, RZ, 0xc0, !PT {S1 Y} // nib mask h0 R61
    LOP3.LUT R73, R62, 0x87878787, RZ, 0xc0, !PT {S1 Y} // nib mask h0 R62
    LOP3.LUT R74, R63, 0x87878787, RZ, 0xc0, !PT {S1 Y} // nib mask h0 R63
    SHF.R.W.U32 R60, R60, 0x4, R60 {S1 Y}               // hi nib >>4 R60
    IMAD.IADD R71, R70, 0x1, R71 {S1 Y}                 // hi byte +hb4 ->R71
    SHF.R.W.U32 R61, R61, 0x4, R61 {S1 Y}               // hi nib >>4 R61
    IMAD.IADD R72, R70, 0x1, R72 {S1 Y}                 // hi byte +hb4 ->R72
    SHF.R.W.U32 R62, R62, 0x4, R62 {S1 Y}               // hi nib >>4 R62
    IMAD.IADD R73, R70, 0x1, R73 {S1 Y}                 // hi byte +hb4 ->R73
    LOP3.LUT R75, R60, 0x87878787, RZ, 0xc0, !PT {S1 Y} // nib mask h1 R60
    IMAD.IADD R74, R70, 0x1, R74 {S1 Y}                 // hi byte +hb4 ->R74
    SHF.R.W.U32 R63, R63, 0x4, R63 {S2 Y}               // hi nib >>4 R63
    LOP3.LUT R76, R61, 0x87878787, RZ, 0xc0, !PT {S1 Y} // nib mask h1 R61
    LOP3.LUT R77, R62, 0x87878787, RZ, 0xc0, !PT {S1 Y} // nib mask h1 R62
    LOP3.LUT R78, R63, 0x87878787, RZ, 0xc0, !PT {S1 Y} // nib mask h1 R63
    PRMT R96, R40, 0x5140, R71 {S1 Y}                   // pack BF16 lo ->R96
    IMAD.IADD R75, R69, 0x1, R75 {S1 Y}                 // hi byte +hb4 ->R75
    PRMT R97, R40, 0x7362, R71 {S1 Y}                   // pack BF16 hi ->R97
    PRMT R98, R41, 0x5140, R72 {S1 Y}                   // pack BF16 lo ->R98
    IMAD.IADD R76, R69, 0x1, R76 {S1 Y}                 // hi byte +hb4 ->R76
    PRMT R99, R41, 0x7362, R72 {S1 Y}                   // pack BF16 hi ->R99
    PRMT R104, R44, 0x5140, R73 {S1 Y}                  // pack BF16 lo ->R104
    IMAD.IADD R77, R69, 0x1, R77 {S1 Y}                 // hi byte +hb4 ->R77
    PRMT R105, R44, 0x7362, R73 {S1 Y}                  // pack BF16 hi ->R105
    PRMT R106, R45, 0x5140, R74 {S1 Y}                  // pack BF16 lo ->R106
    IMAD.IADD R78, R69, 0x1, R78 {S1 Y}                 // hi byte +hb4 ->R78
    PRMT R107, R45, 0x7362, R74 {S1 Y}                  // pack BF16 hi ->R107
    PRMT R100, R42, 0x5140, R75 {S1 Y}                  // pack BF16 lo ->R100
    PRMT R101, R42, 0x7362, R75 {S1 Y}                  // pack BF16 hi ->R101
    PRMT R102, R43, 0x5140, R76 {S1 Y}                  // pack BF16 lo ->R102
    PRMT R103, R43, 0x7362, R76 {S1 Y}                  // pack BF16 hi ->R103
    PRMT R108, R46, 0x5140, R77 {S1 Y}                  // pack BF16 lo ->R108
    PRMT R109, R46, 0x7362, R77 {S1 Y}                  // pack BF16 hi ->R109
    PRMT R110, R47, 0x5140, R78 {S1 Y}                  // pack BF16 lo ->R110
    PRMT R111, R47, 0x7362, R78 {S5 Y}                  // pack BF16 hi ->R111
    STTM.x16 tmem[UR54+0x10], R96 {S1 W- R5 B-}         // store blk 1 -> TMEM+16
    // Block 2 (low=R48..55, nib=R64..67 -> R80..95)
    LOP3.LUT R71, R64, 0x87878787, RZ, 0xc0, !PT {S1 Y} // nib mask h0 R64
    LOP3.LUT R72, R65, 0x87878787, RZ, 0xc0, !PT {S1 Y} // nib mask h0 R65
    LOP3.LUT R73, R66, 0x87878787, RZ, 0xc0, !PT {S1 Y} // nib mask h0 R66
    LOP3.LUT R74, R67, 0x87878787, RZ, 0xc0, !PT {S1 Y} // nib mask h0 R67
    SHF.R.W.U32 R64, R64, 0x4, R64 {S1 Y}               // hi nib >>4 R64
    IMAD.IADD R71, R70, 0x1, R71 {S1 Y}                 // hi byte +hb4 ->R71
    SHF.R.W.U32 R65, R65, 0x4, R65 {S1 Y}               // hi nib >>4 R65
    IMAD.IADD R72, R70, 0x1, R72 {S1 Y}                 // hi byte +hb4 ->R72
    SHF.R.W.U32 R66, R66, 0x4, R66 {S1 Y}               // hi nib >>4 R66
    IMAD.IADD R73, R70, 0x1, R73 {S1 Y}                 // hi byte +hb4 ->R73
    LOP3.LUT R75, R64, 0x87878787, RZ, 0xc0, !PT {S1 Y} // nib mask h1 R64
    IMAD.IADD R74, R70, 0x1, R74 {S1 Y}                 // hi byte +hb4 ->R74
    SHF.R.W.U32 R67, R67, 0x4, R67 {S2 Y}               // hi nib >>4 R67
    LOP3.LUT R76, R65, 0x87878787, RZ, 0xc0, !PT {S1 Y} // nib mask h1 R65
    LOP3.LUT R77, R66, 0x87878787, RZ, 0xc0, !PT {S1 Y} // nib mask h1 R66
    LOP3.LUT R78, R67, 0x87878787, RZ, 0xc0, !PT {S1 Y} // nib mask h1 R67
    PRMT R80, R48, 0x5140, R71 {S1 Y W- R- B0}          // pack BF16 lo ->R80
    IMAD.IADD R75, R69, 0x1, R75 {S1 Y}                 // hi byte +hb4 ->R75
    PRMT R81, R48, 0x7362, R71 {S1 Y}                   // pack BF16 hi ->R81
    PRMT R82, R49, 0x5140, R72 {S1 Y}                   // pack BF16 lo ->R82
    IMAD.IADD R76, R69, 0x1, R76 {S1 Y}                 // hi byte +hb4 ->R76
    PRMT R83, R49, 0x7362, R72 {S1 Y}                   // pack BF16 hi ->R83
    PRMT R88, R52, 0x5140, R73 {S1 Y}                   // pack BF16 lo ->R88
    IMAD.IADD R77, R69, 0x1, R77 {S1 Y}                 // hi byte +hb4 ->R77
    PRMT R89, R52, 0x7362, R73 {S1 Y}                   // pack BF16 hi ->R89
    PRMT R90, R53, 0x5140, R74 {S1 Y}                   // pack BF16 lo ->R90
    IMAD.IADD R78, R69, 0x1, R78 {S1 Y}                 // hi byte +hb4 ->R78
    PRMT R91, R53, 0x7362, R74 {S1 Y}                   // pack BF16 hi ->R91
    PRMT R84, R50, 0x5140, R75 {S1 Y}                   // pack BF16 lo ->R84
    PRMT R85, R50, 0x7362, R75 {S1 Y}                   // pack BF16 hi ->R85
    PRMT R86, R51, 0x5140, R76 {S1 Y}                   // pack BF16 lo ->R86
    PRMT R87, R51, 0x7362, R76 {S1 Y}                   // pack BF16 hi ->R87
    PRMT R92, R54, 0x5140, R77 {S1 Y}                   // pack BF16 lo ->R92
    PRMT R93, R54, 0x7362, R77 {S1 Y}                   // pack BF16 hi ->R93
    PRMT R94, R55, 0x5140, R78 {S1 Y}                   // pack BF16 lo ->R94
    PRMT R95, R55, 0x7362, R78 {S5 Y W- R- B5}          // pack BF16 hi ->R95
    STTM.x16 tmem[UR54+0x20], R80 {S1 W- R0 B-}         // store blk 2 -> TMEM+32
    // Cur Blocks 1+2 (R40..55, R60..67) are dead! Prefetch next Blocks 1+2 (W4, ptrs already bumped!)
    UISETP.GT.U32.AND UP0, UPT, UR58, 0x1, UPT          // next tile exists?
    BRA.U !UP0, hyb_lm_no_pf12                          // skip pf12 on last tile
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R44, R40, desc[UR44][R22.64+0x1800] {S4 W4 R- B-}  // F8C12 low b1
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R52, R48, desc[UR44][R22.64+0x3000] {S4 W4}  // F8C12 low b2
    LDG.E.NA.LTC256B.128.CONSTANT R60, desc[UR44][R24.64+0x2800] {S4 W4}  // F8C12 nib b1
    LDG.E.NA.LTC256B.128.CONSTANT R64, desc[UR44][R24.64+0x4000] {S1 W4}  // F8C12 nib b2
    hyb_lm_no_pf12:
    BRA.U UP3, hyb_lm_patch_escapes_cold                // patch escapes cold
    FENCE.VIEW.ASYNC.T {S2 W5 R- B-}                    // commit STTM -> TMEM
    hyb_lm_signal_af:
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR34], RZ {S1 W- R0 B5}  // a_full
    UIADD3 UR59, UPT, UPT, UR59, 0x1, URZ               // ++my_a_lap
    UIADD3 UR58, UPT, UPT, UR58, -0x1, URZ              // --my_cnt
    UISETP.NE.U32.AND UP0, UPT, UR58, URZ, UPT          // more LM tiles?
    BRA.U UP0, hyb_lm_pipe_loop                         // next pipelined F8C12 tile
    BRA.U pp_tq_dequeue {S5 W- R- B0,1,2,3,4,5}         // drain SB -> tq

    // =================================================================================================================
    // COLD: F8C12 Direct-TMEM Escape Patcher (single-escape fast path + batched UBMSK.W dirty-mask loop)
    //   Entry word format: [11:0]=tmem_col/half/lane encoded -> (col=0..63, lane=0..31, half=bit11), [31:16]=BF16.
    //   Tracks dirty columns in two 32b masks (UR48=cols 0..31, UR49=cols 32..63); emits FENCE only on collision!
    // =================================================================================================================
    hyb_lm_patch_escapes_cold:
    FENCE.VIEW.ASYNC.T {S2 W5 R- B0}                    // order STTM before LDTM
    UISETP.GT.U32.AND UP0, UPT, UR36, 0x1, UPT          // esc_cnt > 1?
    UMOV UR37, URZ                                      // batch idx = 0
    BRA.U UP0, hyb_lm_esc_batch_setup                   // multi-escape loop
    @P4 R2UR UR38, R28 {S13 Y W- R- B1}                 // single esc -> UR38
    ULOP3.LUT UP0, URZ, UR38, 0x1, URZ, 0xc0, !UPT      // half bit
    USHF.R.U32.HI UR40, URZ, 0x4, UR38                  // col hi bits
    ULOP3.LUT UR40, UR40, 0x3c, URZ, 0xc0, !UPT         // mask col[5:2]
    USHF.R.U32.HI UR41, URZ, 0x1, UR38                  // shift lane/col
    ULOP3.LUT UR33, UR41, 0x3, URZ, 0xc0, !UPT          // mask col[1:0]
    ULOP3.LUT UR40, UR40, UR33, URZ, 0xfc, !UPT         // col (0..63)
    UIADD3 UR40, UPT, UPT, UR40, UR54, URZ              // TMEM col + base
    ULOP3.LUT UR41, UR41, 0x1c, URZ, 0xc0, !UPT         // lane[4:2]
    USHF.R.U32.HI UR33, URZ, 0xc, UR38                  // shift r4 bits
    ULOP3.LUT UR33, UR33, 0x3, URZ, 0xc0, !UPT          // mask r4[1:0]
    ULOP3.LUT UR41, UR41, UR33, URZ, 0xfc, !UPT         // target lane
    ISETP.EQ.U32.AND P0, PT, R17, UR41, PT              // am I target lane?
    USHF.R.U32.HI UR33, URZ, 0x10, UR38                 // exact BF16 val
    MOV R76, UR33                                       // BF16 val -> R76
    UMOV UR33, 0x3254                                   // PRMT sel lo half
    @UP0 UMOV UR33, 0x5410                              // PRMT sel hi half
    LDTM R75, tmem[UR40] {S2 W0 R- B5}                  // read target TMEM col
    @P0 PRMT R75, R75, UR33, R76 {S5 W- R- B0}          // patch BF16
    STTM tmem[UR40], R75 {S2 W- R0 B-}                  // write patched col
    FENCE.VIEW.ASYNC.T {S3 W5 R- B0}                    // commit single patch
    BRA.U hyb_lm_signal_af                              // signal a_full
    hyb_lm_esc_batch_setup:
    SHF.R.U32.HI R77, RZ, 0x4, R28.reuse {S2 W- R- B1}  // col hi
    SHF.R.U32.HI R73, RZ, 0x1, R28.reuse                // shift lane/col lo
    SHF.R.U32.HI R74, RZ, 0x6, R28.reuse                // shift r4 bits
    SHF.L.U32    R75, R28.reuse, 0xb, RZ                // shift half bit -> b11
    LOP3.LUT     R77, R77, 0x3c, RZ, 0xc0, !PT          // mask col[5:2]
    LOP3.LUT     R76, R73.reuse, 0x3, RZ, 0xc0, !PT     // mask col[1:0]
    LOP3.LUT     R73, R73, 0x1c, RZ, 0xc0, !PT          // mask lane[4:2]
    LOP3.LUT     R74, R74, 0xc0, RZ, 0xc0, !PT          // mask r4 -> [7:6]
    LOP3.LUT     R75, R75, 0x800, RZ, 0xc0, !PT         // mask half bit11
    LOP3.LUT     R77, R77, R76, R75, 0xfe, !PT          // half | col
    SHF.L.U32    R73, R73, 0x6, RZ                      // lane[4:2] -> [10:8]
    LOP3.LUT     R28, R28, 0xffff0000, RZ, 0xc0, !PT    // keep BF16 hi
    LOP3.LUT     R73, R73, R74, R77, 0xfe, !PT          // pack {h,lane,col}
    LOP3.LUT     R28, R28, R73, RZ, 0xfc, !PT           // repacked esc word
    UIADD3 UR53, UPT, UPT, UR36, URZ, URZ               // batch_cnt = esc_cnt
    UISETP.GT.U32.AND UP0, UPT, UR53, 0x20, UPT         // batch > 32?
    @UP0 UMOV UR53, 0x20                                // clamp batch_cnt <= 32
    UMOV UR48, URZ                                      // dirty_lo (cols 0..31) = 0
    UMOV UR49, URZ                                      // dirty_hi (cols 32..63) = 0
    MOV R73, UR37                                       // idx 0 -> R73
    SHFL.IDX PT, R74, R28, R73, 0x1f {S2 W1 R- B-}      // bcast esc[0]
    R2UR UR38, R74 {S13 Y W- R- B1}                     // UR38 = esc[0]
    hyb_lm_esc_inner_loop:
    UIADD3 UR37, UPT, UPT, UR37, 0x1, URZ               // ++batch idx
    UISETP.LT.U32.AND UP5, UPT, UR37, UR53, UPT         // more in batch?
    ULOP3.LUT UR40, UR38, 0x3f, URZ, 0xc0, !UPT         // col (0..63)
    USHF.R.U32.HI UR41, URZ, 0x6, UR38                  // shift lane bits
    ULOP3.LUT UR41, UR41, 0x1f, URZ, 0xc0, !UPT         // target lane (0..31)
    ULOP3.LUT UP0, URZ, UR38, 0x800, URZ, 0xc0, !UPT    // half bit
    USHF.R.U32.HI UR33, URZ, 0x10, UR38                 // exact BF16 val
    MOV R73, UR37                                       // next idx -> R73
    UISETP.GE.U32.AND UP1, UPT, UR40, 0x20, UPT         // col >= 32?
    UBMSK.W UR39, UR40, 0x1                             // bitmask = 1 << (col&31)
    USEL UR50, UR49, UR48, UP1                          // pick dirty_hi | dirty_lo
    ULOP3.LUT UP6, URZ, UR50, UR39, URZ, 0xc0, !UPT     // col dirty?
    UIADD3 UR40, UPT, UPT, UR40, UR54, URZ              // TMEM col + base
    ISETP.EQ.U32.AND P0, PT, R17, UR41, PT              // am I target lane?
    MOV R76, UR33                                       // BF16 val -> R76
    UMOV UR33, 0x3254                                   // PRMT sel lo half
    @UP0 UMOV UR33, 0x5410                              // PRMT sel hi half
    SHFL.IDX PT, R74, R28, R73, 0x1f {S2 W1 R- B-}      // next esc
    BRA.U !UP6, hyb_lm_esc_no_fence                     // clean col -> skip fence!
    FENCE.VIEW.ASYNC.T {S2 W5 R- B-}                    // drain dirty col STTM
    UMOV UR48, URZ                                      // reset dirty_lo = 0
    UMOV UR49, URZ                                      // reset dirty_hi = 0
    hyb_lm_esc_no_fence:
    LDTM R75, tmem[UR40] {S1 W0 R- B0,5}                // read target TMEM col
    @!UP1 ULOP3.LUT UR48, UR48, UR39, URZ, 0xfc, !UPT   // mark dirty_lo
    @UP1  ULOP3.LUT UR49, UR49, UR39, URZ, 0xfc, !UPT   // mark dirty_hi
    R2UR UR38, R74 {S2 W- R- B1}                        // UR38 = next esc word
    @P0 PRMT R75, R75, UR33, R76 {S5 W- R- B0}          // patch BF16
    STTM tmem[UR40], R75 {S1 W- R0 B-}                  // write patched col
    BRA.U UP5, hyb_lm_esc_inner_loop                    // next esc in batch
    FENCE.VIEW.ASYNC.T {S2 W5 R- B0}                    // flush batch STTM
    UISETP.LE.U32.AND UP0, UPT, UR36, 0x20, UPT         // last batch?
    BRA.U UP0, hyb_lm_signal_af                         // all patched -> signal a_full
    UIADD3 UR36, UPT, UPT, UR36, -0x20, URZ             // esc_left -= 32
    UIADD3 UR35, UPT, UPT, UR35, 0x20, URZ              // esc_off += 32
    IADD3 R70, R17, UR35, RZ                            // esc_off + lane
    ISETP.LT.U32.AND P0, PT, R17, UR36, PT              // lane < esc_left?
    IMAD.WIDE.U32 R70, R70, 0x4, R122                   // &esc_pool[idx]
    @P0 LDG.E R28, desc[UR42][R70.64] {S1 W1 R- B-}     // load next 32 esc
    UMOV UR37, URZ                                      // reset batch idx = 0
    BRA.U hyb_lm_esc_batch_setup                        // patch next batch


    // =================================================================================================================
    // COLD: F8C12 STEP_END Embedding Decoder (decodes wte[next_tok] + row escapes into idle mha_merge +0x0800)
    //   Overlaps 6x lm_own LDG.E.64 (low/nib iters 0..2) with em_own meta RTT, then patches only rows with r4 match.
    // =================================================================================================================
    hyb_emb_f8_decode:
    USHF.L.U32 UR50, UR24, 0x3, URZ                     // side * 8 (hoisted ahead of LDCU!)
    UIMAD UR45, UR24, -0x6230, UR38                     // local_tok
    USHF.R.U32.HI UR46, URZ, 0x4, UR45                  // tile = local_tok >> 4
    ULOP3.LUT UR45, UR45, 0xf, URZ, 0xc0, !UPT          // row = local_tok & 15
    USHF.R.U32.HI UR56, URZ, 0x2, UR45                  // wq = row >> 2
    ULOP3.LUT UR57, UR45, 0x3, URZ, 0xc0, !UPT          // r4 = row & 3
    LDCU.64 UR38, c[0x0][UR50+0x3f8]                    // em_own (LM-only!)
    LDCU.64 UR48, c[0x0][UR50+0x390]                    // lm_own (F8C12!)
    UIMAD.WIDE.U32 UR48, UR46, 0x4800, UR48             // &lm_own[tile] (18 KiB stride!)
    UIMAD.WIDE.U32 UR50, UR5, 0x20, UR38                // UR50:51 = esc_pool_own
    USHF.L.U32 UR36, UR46, 0x5, URZ                     // tile * 32 B
    ULEA UR36, UR56, UR36, 0x3                          // tile * 32 + wq * 8
    MOV R24, UR36                                       // em0 off -> R24
    IADD3 R24, P0, PT, R24, UR38, RZ                    // em0 ptr lo
    IADD3.X R25, PT, PT, RZ, UR39, RZ, P0, !PT          // em0 ptr hi
    LDG.E.64 R72, [R24.64]                              // {esc_off, (hb << 24) | esc_cnt}
    // Overlap all 6 lm_own LDG.E.64s (R74..R85) with em_own RTT (0x1800 stride/block!)
    USHF.L.U32 UR58, UR56, 0x5, URZ                     // wq * 32
    SHF.R.U32.HI R35, RZ, 0x4, R17                      // wave0 = lane >> 4
    LOP3.LUT R37, R17, 0x8, RZ, 0xc0, !PT               // lane & 8 (half bit)
    SHF.R.U32.HI R37, RZ, 0x3, R37                      // invariant half = (lane >> 3) & 1
    LOP3.LUT R36, R17, 0x7, RZ, 0xc0, !PT               // j = lane & 7
    SHF.L.U32 R38, R36, 0x2, RZ                         // j * 4
    IADD3 R39, R38, UR58, RZ                            // wq*32 + 4*j
    IADD3 R39, R39, UR57, RZ                            // tmem_lane = wq*32+4*j+r4
    SHF.L.U32 R41, R39, 0x5, RZ                         // tmem_lane * 32 B (low)
    LOP3.LUT R42, R35, 0x1, RZ, 0xc0, !PT               // wave0 & 1
    SHF.L.U32 R43, R42, 0x4, RZ                         // wave0 * 16 B (low)
    SHF.L.U32 R44, R37, 0x3, RZ                         // half * 8 B (low)
    IADD3 R41, R41, R43, RZ                             // low off += wave0*16
    IADD3 R41, R41, R44, RZ                             // low off += half*8
    SHF.L.U32 R45, R39, 0x4, RZ                         // tmem_lane * 16 B (nib)
    SHF.L.U32 R46, R42, 0x3, RZ                         // wave0 * 8 B (nib)
    IADD3 R45, R45, R46, RZ                             // nib off += wave0*8
    IADD3 R45, R45, 0x1000, RZ                          // + blk0 nib base (+0x1000)
    IADD3 R64, P3, PT, R41, UR48, RZ                    // low ptr lo
    IADD3.X R65, PT, PT, RZ, UR49, RZ, P3, !PT          // low ptr hi
    IADD3 R66, P3, PT, R45, UR48, RZ                    // nib ptr lo
    IADD3.X R67, PT, PT, RZ, UR49, RZ, P3, !PT          // nib ptr hi
    LDG.E.64 R74, [R64.64]                              // low iter 0
    LDG.E.64 R76, [R64.64+0x1800]                       // low iter 1
    LDG.E.64 R78, [R64.64+0x3000]                       // low iter 2
    LDG.E.64 R80, [R66.64]                              // nib iter 0
    LDG.E.64 R82, [R66.64+0x1800]                       // nib iter 1
    LDG.E.64 R84, [R66.64+0x3000]                       // nib iter 2
    R2UR UR60, R72                                      // esc_off
    R2UR UR61, R73                                      // (hb << 24) | esc_cnt
    USHF.R.U32.HI UR38, URZ, 0x18, UR61                 // extract hb byte
    UIMAD UR38, UR38, 0x01010101, URZ                   // UR38 = hb4
    // Decode 96 groups of 8 BF16 (K=768, group_waves=2) -> smem + 0x0800 (mha_merge, idle at STEP_END).
    MOV R33, R17                                        // copy R17 -> R33
    hyb_emb_decode_loop:
    ISETP.LT.U32.AND P1, PT, R33, 0x60, PT              // c < 96 groups?
    MOV R40, R74                                        // cur low word 0 -> R40
    MOV R41, R75                                        // cur low word 1 -> R41
    MOV R42, R80                                        // cur nib word 0 -> R42
    MOV R43, R81                                        // cur nib word 1 -> R43
    SHF.R.W.U32 R48, R42, 0x4, R42                      // hi nibbles word 0
    SHF.R.W.U32 R49, R43, 0x4, R43                      // hi nibbles word 1
    ISETP.NE.U32.AND P3, PT, R37, RZ, PT                // half == 1?
    SEL R50, R48, R42, P3                               // select half nib word 0
    SEL R51, R49, R43, P3                               // select half nib word 1
    MOV R52, UR38                                       // hb4 bias -> R52
    LOP3.LUT R50, R50, 0x87878787, RZ, 0xc0, !PT        // mask F8C12 nib 0
    LOP3.LUT R51, R51, 0x87878787, RZ, 0xc0, !PT        // mask F8C12 nib 1
    IADD3 R50, R50, R52, RZ                             // hi bytes 0..3 (+hb4)
    IADD3 R51, R51, R52, RZ                             // hi bytes 4..7 (+hb4)
    PRMT R44, R40.reuse, 0x5140, R50.reuse              // BF16s 0..1
    PRMT R45, R40, 0x7362, R50                          // BF16s 2..3
    PRMT R46, R41.reuse, 0x5140, R51.reuse              // BF16s 4..5
    PRMT R47, R41, 0x7362, R51                          // BF16s 6..7
    SHF.L.U32 R38, R33, 0x4, RZ                         // c * 16 B
    @P1 STS.128 [R38+UR16+0x0800], R44                  // store 16B to SMEM
    MOV R74, R76                                        // copy R76 -> R74
    MOV R75, R77                                        // copy R77 -> R75
    MOV R76, R78                                        // copy R78 -> R76
    MOV R77, R79                                        // copy R79 -> R77
    MOV R80, R82                                        // copy R82 -> R80
    MOV R81, R83                                        // copy R83 -> R81
    MOV R82, R84                                        // copy R84 -> R82
    MOV R83, R85                                        // copy R85 -> R83
    IADD3 R33, R33, 0x20, RZ                            // c += 32 (next iter)
    ISETP.LT.U32.AND P0, PT, R33, 0x60, PT              // c < 96?
    @P0 BRA.U.ANY hyb_emb_decode_loop                   // decode next 32 groups
    ULOP3.LUT UR37, UR61, 0xffffff, URZ, 0xc0, !UPT     // esc_cnt
    UIADD3 UR38, UPT, UPT, UR16, 0x0800, URZ            // embed SMEM base
    MOV R33, R17                                        // esc idx = lane
    hyb_emb_esc_loop:
    ISETP.LT.U32.AND P0, PT, R33, UR37, PT              // idx < esc_cnt?
    VOTEU.ANY UP1, P0                                   // any lane has escape?
    BRA.U !UP1, hyb_emb_esc_done                        // no escapes left -> done
    IADD3 R34, R33, UR60, RZ                            // esc_off + idx
    MOV R64, UR50                                       // esc_pool ptr lo
    MOV R65, UR51                                       // esc_pool ptr hi
    IMAD.WIDE.U32 R64, R34, 0x4, R64                    // &esc_pool[esc_off+idx]
    @P0 LDG.E R35, [R64.64]                             // load 32b escape word
    SHF.R.U32.HI R36, RZ, 0xc, R35                      // shift r4 bits
    LOP3.LUT R36, R36, 0x3, RZ, 0xc0, !PT               // esc r4 (0..3)
    ISETP.EQ.U32.AND P2, PT, R36, UR57, P0              // matches our row r4?
    LOP3.LUT R37, R35, 0xfff, RZ, 0xc0, !PT             // BF16 elem idx (0..767)
    SHF.R.U32.HI R38, RZ, 0x10, R35                     // exact BF16 val
    SHF.L.U32 R37, R37, 0x1, RZ                         // elem byte offset (*2)
    IADD3 R37, R37, UR38, RZ                            // + embed SMEM base
    @P2 STS.U16 [R37], R38                              // patch BF16 in SMEM
    IADD3 R33, R33, 0x20, RZ                            // idx += 32
    BRA.U hyb_emb_esc_loop                              // next escape chunk
    hyb_emb_esc_done:
    BRA.U hyb_emb_ret                                   // return to STEP_END embed
  }
}
