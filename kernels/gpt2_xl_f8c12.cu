// =====================================================================================================================
// GPT-2 XL (1.5B) Dual-Die Single-GPU (1x B200 / 1x B300) Decode Megakernel — Pure SASS (100% Lossless F8C12)
// =====================================================================================================================
// Implementation : Single bare `__sass__` block (0 CUDA fallback, 0 spills, 0 stack, REG=122)
// Architecture   : Arun Demeure
// Copyright (c) 2026 Arun Demeure
// SPDX-License-Identifier: MIT
// =====================================================================================================================
// Full openai-community/gpt2-xl autoregressive decode on a Dual-Die Single-GPU (1x B200 sm_100a / 1x B300 sm_103a):
//   - Geometry  : 48L, H=1600, FFN=6400, 25Q/25KV MHA (hd=64), tied wte (50,257 -> 50,272 padded), learned wpe (1024).
//   - Norm/Act  : Deferred-scalar 1-pass FP32 LayerNorm (eps=1e-5); gelu_new via MUFU.TANH; projection biases with
//                 qkv_b/fc_b folded into c_beta and o_b/down_b added ONCE post-AllReduce.
//   - TP Split  : Local-First 832/768 N=2 Megatron-TP across 2 dies (0.00% HBM padding!):
//                 Die 0 = 13 heads (QKV M=2496, O K=832, 78 x 256B units); Die 1 = 12 heads (QKV M=2304, O K=768, 72u).
//   - Codec     : F8C12 100%-lossless compression (~12.02 bpw, ZERO skipped escapes, bit-exact BF16 recovery).
//   - Cluster   : cl=4 preferred cluster (supports cl=1/2/4 dynamically via SR_CgaSize), adaptive pf=1024/1.
//                 pf_window_units = 1024 for pos+steps <= 256; pf_window_units = 1 (LM-only W13) for > 256.
//
// VERIFIED BENCHMARKS — Dual-Die Single-GPU (1x B200 sm_100a 76/72 & 1x B300 sm_103a 78/70, diff=0.0 vs bf16):
//   NOTE: "Equiv. Raw" divides uncompressed BF16 model bytes by latency; Actual NCU DRAM is B200 HBM3e traffic.
//
//   Workload    B200 Latency  B200 tok/s   Equiv. Raw    B200 NCU DRAM / Actual BW / L2 Hit / B300 (78/70)
//   ----------  ------------  -----------  ------------  --------------------------------------------------------------
//   c32_s16     458.78 us     2,179.7 t/s  6.779 TB/s    2,354.31 MB/st, 4.999 TB/s act, L2=50.79% | B300: 2,252.1 t/s
//   c32_s127    463.95 us     2,155.4 t/s  6.703 TB/s    127-step decode (pf=1024 weight + KV L2 prefetch active)
//   c512_s16    521.72 us     1,916.7 t/s  5.961 TB/s    16-step decode @ ctx=512 (pf=1 LM-only W13 active)
//   c896_s127   539.00 us     1,855.3 t/s  5.770 TB/s    2,613.49 MB/st, 4.801 TB/s act, L2=25.60% | B300: 1,874.7 t/s
//
// HARDWARE FOOTPRINT & VERIFICATION:
//   Grid / Cluster  : Persistent CTAs on 1x B200/B300 (2 on-package dies, N=2 TP); preferred cluster=[4,1,1] (1/2/4)
//   Warps / Regs    : 512 threads = 16 warps (6 engines); REG=122, 0 spills, 0 stack frame
//   SMEM / TMEM     : 196,608 B (0x30000 = 192 KiB, 109 hardware mbarriers); 512/512 TMEM cols (taddr == 0 invariant)
//   Correctness     : diff == 0.0 vs bf16 reference (bit-exact lossless F8C12 weight recovery & zero-MEMBAR argmax)
//
// ---------------------------------------------------------------------------------------------------------------------
// TERMINOLOGY GLOSSARY
// ---------------------------------------------------------------------------------------------------------------------
//   ActSet          : Ping-pong global activation buffer (`ActSet[step & 1]`, stride 0x2e0000 = 2.875 MiB) per die:
//                     tile_tickets, argmax_done, ln_part, h_buf, h_scaled, qkv_out, attn_out, o_part, mlp_act, dn_part.
//   TaskDesc        : 16B work descriptor `{kind|(l<<16), tile|(st<<16), flags|(step<<16), off256}` in SMEM ring
//                     `tq[0..3]` (+0x400), paired with `tq_stage[0..3]` (+0x4a0) holding W0..7's F8C12 base_stage.
//   F8C12           : 100%-lossless 12.02 bpw codec: 3/4-size BF16 body (byte stream + ROTR4 nibbles) + CSR escape pool
//                     patched directly in TMEM (or mha_merge SMEM during tied wte embedding decode).
//   consumed_256B   : Per-die monotonic counter (+0x80) updated by W0..7/W8 via REDG.E.ADD; W13 shifts >>7 for units.
//   pf_window_units : Max 32 KiB weight units W13 leads ahead of consumed_units (1024 short ctx; 1 = LM-only W13 >256).
//   F=8 Fake-M      : Folds 8 K-stripes (j=0..7) into BOTH M (16x8=128) and N (1x8=8) to fill tcgen05's min-N=8 width.
//   Defer-LN        : Deferred-scalar 1-pass LayerNorm: W8..11 accumulates {s1, s2} partials; W15 computes {s, -mu*s}
//                     once/subphase and multicasts to cluster peers; consumers multiply once in the next epilogue.
//   1-Hop AR        : Symmetric N=2 O/DOWN exchange: both dies run identical tiles, send peer partial, poll peer+h,
//                     fuse bias+gamma, publish own h_scaled/ln_part/h_buf in natural [0..99] order.
//   Split-K MHA     : Dynamic 1..3 KV splits over 64-tok chunks; 4w (n_ch==1) or 12w (n_ch>=2, 3x4 warps) HMMA.
//
// ---------------------------------------------------------------------------------------------------------------------
// 6-ENGINE WARP-SPECIALIZED PERSISTENT PIPELINE (DATA FLOW PER LAYER)
// ---------------------------------------------------------------------------------------------------------------------
//   HBM3e (F8C12 12.02 bpw weights split N=2 TP across Die 0/Die 1 + KV cache up to max_ctx=1024)
//     |  2D TMA 256B-promoted prefetch (2 KiB sink -> 32 KiB L2 stage; KV 8+8 KiB sink when max_cur_pos >= 128)
//     v
//   [ENGINE 3: W13] ---> L2 Cache (pf_window=1024 short ctx; pf=1 XL-7 LM-only mode for pos+steps > 256)
//                          |  LDG.E.NA.ENL2.LTC256B.256 (body) + LDG.E.64 (em0) + cold escape LDG -> direct STTM
//                          v
//   [ENGINE 4: W14] ---> [ENGINE 1: W0..7] ---> TMEM A-Ring (kWS=8 x 56 cols; Set0={0,2,4,6}, Set1={1,3,5,7})
//    Static per-SM        (2 x 4-warp sets;      |  Burst0 (4 UTCHMMA) + Burst1 (2 or 3 UTCHMMA, F=8 Fake-M)
//    c[0x3] schedule      joins W8..11 for       v
//    -> tq[0..3]          12w HMMA Attn!)       [ENGINE 2: W12] tcgen05 Tensor Core Engine (100% UR loop)
//        |                  layer_ring[4] (64K)  ^                            |
//        |                  lm_ring[2]    ( 8K)  | SMEM B-operand             | TMEM D-Ring (kNAcc=4 x 16 cols)
//        |                                       |                            v
//        |                                      [ENGINE 5: W15] <------- [ENGINE 6: W8..11]
//        +------------------------------------> cl=1/2/4 Poller          Unified Epilogues:
//          (W14/W15 share step/layer loop;       VIMNMX3.U16x2 4-vec      LDTM.x8 -> FSEL -> SHFL.BFLY, Defer-LN,
//           0 ATOMG, 0 tq_take!)                 STAS.128 mcast           QKV/FC(gelu_new)/LM/1-Hop O&DN, 4w/12w
//                                                + MUFU.RSQ {s,-mu*s}     HMMA MHA, Argmax, 4w F8C12 wte Embed
//                                                                             |
//                                                                             v
//                                                                     ActState (HBM/L2, both dies)
//
// ---------------------------------------------------------------------------------------------------------------------
// F=8 "FAKE-M" tcgen05 TS GEOMETRY (6 / 6.5 WAVES PER STAGE FOR K=768 / K=832)
// ---------------------------------------------------------------------------------------------------------------------
//   Blackwell tcgen05.mma (kIdesc = 0x08020490: M=128, N=8, K=16, BF16->FP32) has hardware min N=8.
//   Folding F=8 K-stripes (j=0..7) into M (16 rows x 8 = 128) and N (1 tok x 8 = 8) fills 100% of tensor width:
//     - Matrix A (TMEM, kWS=8 x 56 cols): 16 rows x 1024 K (832 -> 6.5 waves = 56 cols; 768 -> 6 waves = 48 cols).
//         TMEM lane = 32*wq + 4*j + r4. Set 0 (W0..3) loads even stages (c=0,2,4); Set 1 (W4..7) odd (c=1,3,5).
//     - Matrix B (SMEM, K=16, N=8): SBO=8, LBO=8 (desc_hi = 0x4008). W12 issues 4-MMA Burst 0 then 2 or 3 in Burst 1.
//         832-chunks are zero-padded +128B in SETUP so the 6.5th wave reads strictly 0.0 for the upper half.
//     - Matrix D (TMEM, cols 448..511, kNAcc=4 x 16 cols): diagonal d[lane, j] muxed via 3x FSEL, summed by SHFL.BFLY.
//
// ---------------------------------------------------------------------------------------------------------------------
// F8C12 100%-LOSSLESS 12.02 BPW CODEC LAYOUT (BODY + ESCAPE STREAM + BF16 UNPACK)
// ---------------------------------------------------------------------------------------------------------------------
//   Each K=1600 weight tile = 38,400 B (150 x 256B units): K=832 half = 19,968 B (78u), K=768 half = 18,432 B (72u).
//     - Body Stream (w0/w1, 3/4 of BF16 bytes):
//         * Block 0 (waves 0..3): low bytes s4=0 (+0x0000), s4=1 (+0x1000); packed ROTR4 nibbles (+0x2000).
//         * Block 1 (waves 4..5): low bytes (+0x3000); packed nibbles (+0x4000).
//         * Block 2 (wave 6, 832-half only): low bytes (+0x4800); packed nibbles (+0x4c00).
//         Each BF16 pair stores low 8b directly + 4b ZCA high-byte offset (8-bin exponent window around hb_base).
//         Unpack: `LOP3 0x87878787` masks sign+3b offset, `SHF.R.W 4` rotates upper nibble, `IMAD.IADD hb4` adds
//         base high byte, and `PRMT 0x5140/0x7362` zips low+high bytes back into exact BF16x2 words.
//     - Escape Stream (em0/em1):
//         * StageWarpMeta[total_stages][4] x 8B: `{u32 esc_off, (hb_base<<24)|esc_cnt}` (1 LDG.E.64/task pre-loop).
//         * Flat CSR pool `esc_u32[]` at `em_own + total_stages * 32`: packed `(true_u16 << 16) | (r4 << 12) | k12`.
//         * Cold direct-TMEM patcher (xl_w07_patch_escapes_cold): cnt==1 fast path + 32-lane batch loop with 64-bit
//           dirty-col bitmask (UR48:49) so ~98% of escapes skip inner FENCE.VIEW.ASYNC.T! 0 skipped escapes!
//
// ---------------------------------------------------------------------------------------------------------------------
// 4-LEVEL SYNCHRONIZATION HIERARCHY
// ---------------------------------------------------------------------------------------------------------------------
//   1. Intra-CTA (109 SMEM mbarriers [0..108], ZERO BAR.SYNC in the decode loop):
//        a_full/empty[8] (W0..7<->W12), d_full/empty[4] (W12<->W8..11), tq_full/empty[4] & tq_take (W14<->W0..12),
//        pf_full[3] (W13 TMA), act_full[4][9] & act_lm_full[2][2] (W15<->W12), layer/lm_free+open (W12<->W15),
//        ln_st_ready[4][2] & ln_st_lm_rdy[2] (W15->W8..11), w811_bar (4w), w011_bar (12w), attn_kv[6], team_bar[3].
//   2. Intra-Cluster (preferred cl=4; dynamic cl=1/2/4 via SR_CgaSize):
//        - Setup & Teardown: UCGABAR_ARV + UCGABAR_WAIT + CCTL.IVALL.
//        - cl=4 W15 2-way split: Rank 2 skips chunks to reduce ln_part at t=0; Ranks 0/1/3 split QKV/FC/LM chunks and
//          multicast via STAS.128 + SYNCS.ARRIVE.TRANS64.RED (O stays local/independent; DOWN is 4-way split).
//        - Ring recycling: W12 signals Rank-0 layer_free/lm_free via UTCBAR; Rank 0 opens peers via layer/lm_open.
//   3. Intra-Die (76/72 SKU persistent CTAs, lock-free sentinels + GPU atomics):
//        - Exact +0.0 -> -0.0 (0x8000 / 0x80000000) so +0.0 means "unwritten"; W15/W8 poll via VIMNMX3.U16x2/U32.
//        - Atomics: ATOMG.E.ADD/MAX on unit_tickets (+0x0), argmax_arr (+0x780), teardown (+0x180/+0x1c0);
//          REDG.E.ADD on consumed_256B (+0x80) and step_zero_arr (+0x200).
//   4. Cross-Die (N=2 Megatron-TP on 1x B200 Die 0 <-> Die 1):
//        - 1-Hop symmetric O & DOWN exchanges write peer partials into o_part/down_part, fuse residual+bias+gamma.
//        - End-of-step symmetric argmax exchanges 64b (val_ord, ~tok) via ATOMG.E.MAX.64; owning die runs 4w F8C12
//          tied wte decode into mha_merge SMEM, broadcasting h_buf[0], h_scaled[0], and ln_part[0] to both dies.
//
// ---------------------------------------------------------------------------------------------------------------------
// MEMORY & REGISTER CONTRACTS
// ---------------------------------------------------------------------------------------------------------------------
//   Global Invariant Registers (hoisted in SETUP, live across ALL engines):
//     UR0=num_steps  UR1=u_d0  UR2=u_d1  UR3=max_ctx  UR4=n_layers  UR5=lm_tiles16  UR6=die_sms  UR7=n_h_loc (13/12)
//     UR8:9=act_peer (rw[side^1])   UR10:11=act_own (rw[side])   UR16=SMEM base (bit24=cluster_rank)
//     UR17=warp (0..15)  UR24=side (0/1)  UR25=my_rank  UR26=cluster_rank  UR27=cluster_size (1/2/4)
//     UR42:43=keep_pol (L2::evict_last 0x14f00000)   UR44:45=evict_pol (L2::evict_first 0x12f00000)
//     R16=tid (0..511), R17=lane (0..31), P4=(lane == 0)
//
//   Constant Bank c[0x0] (sm_100a 27-parameter kernel ABI):
//     0x348:&mw0 (+0x80 mw1, +0x100 mkv0, +0x180 mkv1)
//     0x580:w0  0x588:w1  0x590:em0  0x598:em1  0x5a0:aux  0x5a8:aux_offs  0x5b0:rw0  0x5b8:rw1
//     0x5c0:sm_side  0x5c8:logits_out  0x5d0:out_tokens  0x5d8:n_layers  0x5dc:lm_tiles16
//     0x5e0:lm_off_d0_256  0x5e4:lm_off_d1_256  0x5e8:max_ctx  0x5ec:pos  0x5f0:token_id
//     0x5f4:pf_window_units  0x5f8:num_steps  0x5fc:total_units_d0  0x600:total_units_d1  0x604:mode
//
//   Dynamic SMEM (196,608 B = 0x30000 = 192 KiB, base UR16):
//     0x00000..0x0367 : 109 hardware mbarriers ([0..108], initialized from MkConstXL.mbar_init / mbar_init_cl4)
//                       [0..7] a_full[8]       [8..15] a_empty[8]      [16..19] d_full[4]       [20..23] d_empty[4]
//                       [24..27] tq_full[4]    [28..31] tq_empty[4]    [32..34] pf_full[3]      [35] w811_bar
//                       [36] tq_take           [37..40] layer_free[4]  [41..44] layer_open[4]   [45..46] lm_free[2]
//                       [47..48] lm_open[2]    [49..84] act_full[4][9] [85..88] act_lm[2][2]    [89..96] ln_st_rdy[8]
//                       [97..98] ln_st_lm[2]   [99] w011_bar (exp=12)  [100..105] attn_kv[6]    [106..108] team_bar[3]
//     0x00400..0x04bf : tq[4] (+0x400), aux_offs[0..18] (+0x440), tq_stage[4] (+0x4a0)
//     0x00500..0x07bf : q/k/v_cur_smem (+0x500), ln_red_smem[4][2][4] (+0x680), w07_save[8] (+0x780)
//     0x00a54..0x0bcf : CTA scalars (+0xa54, +0xa70, +0xa80 attn_kv_ph[12]), ln_st_smem[10] (+0xb80)
//     0x01000..0x10fff: layer_ring[4] (4 x 16 KiB = 64 KiB; 9 chunks/slot, 832-chunks zero-padded +128B)
//     0x11000..0x12fff: lm_ring[2]    (2 x  4 KiB =  8 KiB; cid0 +0x0000 [832+128B], cid1 +0x0700 [768])
//     0x13000..0x147ff: pf_sink[3]    (3 x  2 KiB =  6 KiB W13 2D TMA L2-promotion sink)
//     0x14800..0x154bf: mha_merge[12] (12 x 272 B = 3,264 B; reused for decoded F8C12 wte row at STEP_END)
//     0x15800..0x177ff: kv_pf_sink    (8 KiB W13 2D TMA KV discard sink)
//     0x18000..0x2ffff: attn_smem[6]  (6 x 16 KiB = 96 KiB SWIZZLE_128B K+V TMA slots; K +0x0000, V +0x2000)
//
//   TMEM (128 lanes x 512 cols, taddr == 0 invariant):
//     cols   0..447 : kWS=8 weight A-ring (8 x 56 cols) | cols 448..511 : kNAcc=4 FP32 D-ring (4 x 16 cols)
//
//   Global ActState per die (UR10:11 = act_own, UR8:9 = act_peer):
//     +0x0000 unit_tickets | +0x0080 consumed_256B | +0x0100 all_done | +0x0180/1c0 teardown | +0x0200 step_zero_arr
//     +0x0680 argmax_peer[2] | +0x0700 die_best[2] | +0x0780 argmax_arr[2] | +0x0800 both_dies[2]
//     +0x1000 ActSet[0..1] (stride 0x2e0000): +0x0000 tile_tickets, +0x0080 argmax_done, +0x1000 ln_part[97][128],
//       +0x01a000 h_buf[97][1600] F32, +0x0dc000 h_scaled[97][1600] BF16, +0x13e000 qkv_out[48],
//       +0x19e000 attn_out[48], +0x1b6000 o_part[48] F32, +0x216000 mlp_act[48] BF16, +0x276000 down_part[48] F32
//     +0x5c2000 attn_part[2][13][5] (Split-K partials, self-zeroed) | +0x5d0000 KV cache [L, hd, kv, pos, 64] BF16
//
// ---------------------------------------------------------------------------------------------------------------------
// KEY ARCHITECTURAL TRICKS (CROSS-REFERENCED IN ENGINE COMMENTS BELOW)
// ---------------------------------------------------------------------------------------------------------------------
//   1. XL-1 Fast QKV (ns==1) [ENGINE 4]: 1t Q + 2t KV @ layer_tasks[272..] releases ATTN 2 stages earlier.
//   2. XL-4b cl=4 2-Way Split [ENGINE 5]: Rank 2 reduces ln_part in parallel at t=0; Ranks 0/1/3 split QKV/FC/LM
//      chunks; W15 uses [R24] 1-lane quiet backoff to cut L2 polling traffic ~100x while waiting.
//   3. XL-5 Batched LM + .LTC256B [ENGINE 1,4,6]: 1 TaskDesc handles all LM tiles owned by each SM (stride die_sms),
//      amortizing enqueue/dequeue and hiding ActSet[step-1] L2-pinned zeroing behind LM weight streaming.
//   4. XL-6 Cold Relocation [COLD]: Escape patcher, zeroing, STEP_END, and 4w wte decode sit after EXIT so hot
//      layer loops stay compact in I-cache.
//   5. XL-7 Adaptive pf_window_units [ENGINE 3]: pf=1024 short ctx (pos+steps<=256); pf=1 turns W13 into LM-only
//      prefetch mode (>256) that stays dormant during 48L so KV streaming never thrashes prefetched weights!
//   6. {S- R5} Scoreboard Pin [ENGINE 6]: Pins STS.64 ln_red_smem[Tile 1] on R5 drained by gamma B5 to avoid hazard.
//   7. 1-Hop Symmetric Exchange [ENGINE 6]: O/DOWN run identical tiles on both dies, sending peer partials directly
//      while fusing local bias/gamma/residual/ln_part in one pass with zero extra global round-trips.
//   8. Zero-Inner-FENCE Escape Patcher [COLD]: 64-bit dirty-col mask (UR48:49) skips inner FENCE on ~98% of escapes.
//   9. Pre-Loop Multi-Iter em0 Load [ENGINE 1]: Lane-sharded LDG.E.64 loads all 1..3 iters' StageWarpMeta once.
//  10. 6-Slot 3-Team 12w HMMA MHA [ENGINE 6]: W0..7 joins W8..11 for n_ch>=2, sharing SWIZZLE_128B KV TMA slots.
// =====================================================================================================================
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1000 && __CUDA_ARCH__ != 1030
#error "gpt2_xl_f8c12_mk requires sm_100a/sm_103a (B200/B300); sm_120a lacks tcgen05/TMEM."
#endif
using bf16 = __nv_bfloat16;

// =====================================================================================================================
// Static Constant-Bank Tables (`c[0x3]`, 21,264 B, ZERO kernel ABI change)
// =====================================================================================================================
// Precomputed SM100 encodings (cl=1/2/4 mbarriers, L2 policies, tcgen05 descriptors), W15 chunk descriptors,
// W12 kind dispatch masks, dynamic split-K tables, and per-die static task schedules eliminate runtime divisions and
// branches inside all 6 engines. All offsets are verified by static_assert and loaded via 0-cycle LDCU/LDC.
// =====================================================================================================================
struct alignas(16) MkConstXL {
  uint64_t mbar_init[2][128];       // 0x0000..0x07ff: pre-encoded SM100 mbarriers [0..99] for cl=1, cl=2
  uint32_t zero_u32[8];             // 0x0800..0x081f: reusable 0s
  uint2    tcgen05_idesc;           // 0x0820..0x0827: {0, 0x08020490}
  uint4    b_smem_desc_hi;          // 0x0830..0x083f: {0, 0x4008, 0, 0x4008}
  uint2    l2_evict_first;          // 0x0840..0x0847: {0, 0x12f00000}
  uint2    l2_evict_last;           // 0x0848..0x084f: {0, 0x14f00000}
  uint2    tmem_alloc_masks;        // 0x0850..0x0857: {0xffff, 0x1}
  uint2    tmem_dealloc_masks;      // 0x0858..0x085f: {0xffff0000, 0xfffffffe}
  uint2    argmax_init;             // 0x0860..0x0867: {-1e30f, 0}
  uint2    gelu_consts;             // 0x0868..0x086f: {sqrt(2/pi), 0.044715f}
  uint2    ln_consts;               // 0x0870..0x0877: {1/1600, 1e-5f}
  uint2    attn_consts;             // 0x0878..0x087f: {log2(e)*0.125f, -1e30f}
  uint8_t  warp_dispatch[16];       // 0x0880..0x088f: W0..7=0, W8..11=2, W12=4, W13=8, W14..15=16
  uint32_t cid_desc_off[16];        // 0x0890..0x08cf: cids 0..8 SMEM desc offsets (>> 4)
  uint16_t attn_split_cfg[16];      // 0x08d0..0x08ef: (chunks_per_sp << 8) | n_splits indexed by (past_m1 >> 6)
  uint8_t  pad_08f0[16];            // 0x08f0..0x08ff
  // W15 chunk table: 9 entries/die (cid=0..8): {src_rel, dst_smem_off, count_u128, tgate_k_add}
  uint4    w15_chunk[2][16];        // 0x0900..0x0aff (D0 @ 0x0900, D1 @ 0x0a00)
  // W12 kind config: {cid_base, k_mask, xor_side, is_832_xor} indexed by (side * 8 + kind)
  uint4    w12_kind_cfg[2][8];      // 0x0b00..0x0bff (D0 @ 0x0b00, D1 @ 0x0b80)
  // Per-die single-layer task descriptors: D0=264 tasks (0x108), D1=258 tasks (0x102).
  // Format: {kind, (stages<<16)|tile_idx, flags (bit0=is_local, bit1=kFlagW07Take), w_byte_off_256}
  uint4    layer_tasks[2][528];     // 0x0c00..0x4dff (D0 @ 0x0c00, D1 @ 0x2d00)
  uint64_t mbar_init_cl4[128];      // 0x4e00..0x51ff: pre-encoded SM100 mbarriers [0..103] for cl=4 (exp=7 free)
  uint16_t attn_task_lut[2][68];    // 0x5200..0x530f: (sp << 8) | hd for a = 0..5*n_h-1 (D0 @ 0x5200, D1 @ 0x5288)
};

static_assert(offsetof(MkConstXL, mbar_init)          == 0x0000, "mbar_init");
static_assert(offsetof(MkConstXL, tcgen05_idesc)      == 0x0820, "tcgen05_idesc");
static_assert(offsetof(MkConstXL, b_smem_desc_hi)     == 0x0830, "b_smem_desc_hi");
static_assert(offsetof(MkConstXL, l2_evict_first)     == 0x0840, "l2_evict_first");
static_assert(offsetof(MkConstXL, l2_evict_last)      == 0x0848, "l2_evict_last");
static_assert(offsetof(MkConstXL, tmem_alloc_masks)   == 0x0850, "tmem_alloc_masks");
static_assert(offsetof(MkConstXL, tmem_dealloc_masks) == 0x0858, "tmem_dealloc_masks");
static_assert(offsetof(MkConstXL, argmax_init)        == 0x0860, "argmax_init");
static_assert(offsetof(MkConstXL, gelu_consts)        == 0x0868, "gelu_consts");
static_assert(offsetof(MkConstXL, ln_consts)          == 0x0870, "ln_consts");
static_assert(offsetof(MkConstXL, attn_consts)        == 0x0878, "attn_consts");
static_assert(offsetof(MkConstXL, warp_dispatch)      == 0x0880, "warp_dispatch");
static_assert(offsetof(MkConstXL, cid_desc_off)       == 0x0890, "cid_desc_off");
static_assert(offsetof(MkConstXL, attn_split_cfg)     == 0x08d0, "attn_split_cfg");
static_assert(offsetof(MkConstXL, w15_chunk)          == 0x0900, "w15_chunk");
static_assert(offsetof(MkConstXL, w12_kind_cfg)       == 0x0b00, "w12_kind_cfg");
static_assert(offsetof(MkConstXL, layer_tasks)        == 0x0c00, "layer_tasks");
static_assert(offsetof(MkConstXL, mbar_init_cl4)      == 0x4e00, "mbar_init_cl4");
static_assert(offsetof(MkConstXL, attn_task_lut)      == 0x5200, "attn_task_lut");

// Build MkConstXL constexpr table for both dies (D0=13 heads / 832 cols, D1=12 heads / 768 cols).
constexpr MkConstXL make_mk_const_xl() {
  MkConstXL t{};
  for (uint32_t cl_idx = 0; cl_idx < 2; ++cl_idx) {
    uint32_t cl = cl_idx + 1u;
    for (uint32_t i = 0; i < 109u; ++i) {
      uint32_t exp = 1u;
      if (i < 8u || (i >= 20u && i < 24u) || i == 35u || i >= 106u) exp = 4u; // +team_bar[3]
      if (i == 99u) exp = 12u;                                           // w011_bar (+0x318, 12w MHA)
      if (i >= 28u && i < 32u) exp = 13u;                                // tq_empty[4]
      if ((i >= 37u && i < 41u) || (i >= 45u && i < 47u)) {
        exp = (cl == 2u) ? 3u : 1u;                                      // layer_free[4], lm_free[2]
      }
      uint32_t enc = 0x100000u - exp;
      uint64_t w = (uint64_t(enc << 11) << 32) | uint64_t(enc << 1);
      if ((i >= 8u && i < 16u) || (i >= 20u && i < 24u) || (i >= 28u && i < 32u) || i == 36u) {
        w |= (1ull << 63);
      }
      t.mbar_init[cl_idx][i] = w;
    }
  }
  for (uint32_t i = 0; i < 109u; ++i) {
    uint32_t exp = 1u;
    if (i < 8u || (i >= 20u && i < 24u) || i == 35u || i >= 106u) exp = 4u; // +team_bar[3]
    if (i == 99u) exp = 12u;                                             // w011_bar (+0x318, 12w MHA)
    if (i >= 28u && i < 32u) exp = 13u;                                  // tq_empty[4]
    if ((i >= 37u && i < 41u) || (i >= 45u && i < 47u)) exp = 7u;        // cl=4: 2*4 - 1 = 7
    if (i == 49u || i == 58u || i == 67u || i == 76u ||                    // act_full[0..3][0] QKV
        i == 52u || i == 61u || i == 70u || i == 79u ||                    // act_full[0..3][3] FC
        i == 85u || i == 87u) exp = 2u;                                    // act_lm_full[0..1][0] LM
    uint32_t enc = 0x100000u - exp;
    uint64_t w = (uint64_t(enc << 11) << 32) | uint64_t(enc << 1);
    if ((i >= 8u && i < 16u) || (i >= 20u && i < 24u) || (i >= 28u && i < 32u) || i == 36u) {
      w |= (1ull << 63);
    }
    t.mbar_init_cl4[i] = w;
  }
  t.tcgen05_idesc      = {0u, 0x08020490u};
  t.b_smem_desc_hi     = {0u, 0x4008u, 0u, 0x4008u};
  t.l2_evict_first     = {0u, 0x12f00000u};
  t.l2_evict_last      = {0u, 0x14f00000u};
  t.tmem_alloc_masks   = {0xffffu, 0x1u};
  t.tmem_dealloc_masks = {0xffff0000u, 0xfffffffeu};
  t.argmax_init        = {0xf149f2cau, 0u};
  t.gelu_consts        = {0x3f4c422au, 0x3d372713u};
  t.ln_consts          = {0x3a23d70au, 0x3727c5acu};
  t.attn_consts        = {0x3e38aa3bu, 0xf149f2cau};
  for (uint32_t w = 0; w < 16; ++w) {
    t.warp_dispatch[w] = (w < 8u) ? 0u : (w < 12u) ? 2u : (w == 12u) ? 4u : (w == 13u) ? 8u : 16u;
  }
  const uint32_t c_off[9] = {0x0000u, 0x0700u, 0x0d00u, 0x1400u, 0x1b00u, 0x2100u, 0x2800u, 0x2e00u, 0x3500u};
  for (uint32_t i = 0; i < 9u; ++i) t.cid_desc_off[i] = c_off[i] >> 4;
  const uint8_t ns_lut[16]  = {1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3};
  const uint8_t cps_lut[16] = {1, 2, 3, 4, 3, 3, 4, 4, 3, 4, 4, 4, 5, 5, 5, 6};
  for (uint32_t i = 0; i < 16u; ++i) {
    t.attn_split_cfg[i] = uint16_t((uint32_t(cps_lut[i]) << 8) | uint32_t(ns_lut[i]));
  }
  for (uint32_t side = 0; side < 2; ++side) {
    uint32_t n_h = (side == 0u) ? 13u : 12u;
    for (uint32_t sp = 0; sp < 5u; ++sp) {
      for (uint32_t hd = 0; hd < n_h; ++hd) {
        t.attn_task_lut[side][sp * n_h + hd] = uint16_t((sp << 8) | hd);
      }
    }
  }
  for (uint32_t side = 0; side < 2; ++side) {
    uint32_t n_h     = (side == 0u) ? 13u : 12u;
    uint32_t qkv_m   = n_h * 12u;                                        // D0=156, D1=144 (Q-first [Q,K,V]!)
    uint32_t o_st    = (side == 0u) ? 78u : 72u;                         // 3/4 of BF16 (104/96)
    uint32_t o_base  = qkv_m * 150u;                                     // 3/4 of BF16 (200)
    uint32_t fc_base = o_base + 100u * o_st;
    uint32_t dn_base = fc_base + 200u * 150u;
    uint32_t qkv_st  = qkv_m * 2u;                                       // D0=312, D1=288 stages
    uint32_t fc_st   = qkv_st + 100u;                                    // +100 O stages
    uint32_t dn_st   = fc_st + 400u;                                     // +400 FC stages
    // w15_chunk[side][cid] = {src_rel, dst_smem_off, count_u128, tgate_k_add}
    t.w15_chunk[side][0] = {0x0000u, c_off[0], 104u,  0u};
    t.w15_chunk[side][1] = {0x0680u, c_off[1],  96u,  0u};
    t.w15_chunk[side][2] = {0x0000u, c_off[2], side ? 96u : 104u, 0u};
    t.w15_chunk[side][3] = {0x0000u, c_off[3], 104u,  0u};
    t.w15_chunk[side][4] = {0x0680u, c_off[4],  96u,  0u};
    t.w15_chunk[side][5] = {0x0000u, c_off[5], 104u,  12u};
    t.w15_chunk[side][6] = {0x0680u, c_off[6],  96u,  28u};
    t.w15_chunk[side][7] = {0x0c80u, c_off[7], 104u,  44u};
    t.w15_chunk[side][8] = {0x1300u, c_off[8],  96u,  60u};
    // w12_kind_cfg[side][kind] = {cid_base, k_mask, xor_side, is_832_xor}
    t.w12_kind_cfg[side][0] = {0u, 1u, side, side};  // QKV
    t.w12_kind_cfg[side][2] = {2u, 0u, 0u,   side};  // O
    t.w12_kind_cfg[side][3] = {3u, 1u, side, side};  // FC
    t.w12_kind_cfg[side][4] = {5u, 3u, 0u,   0u};    // DOWN
    t.w12_kind_cfg[side][5] = {0u, 1u, side, side};  // LM
    uint32_t cur = 0u;
    // 1. Q-first Split-QKV (2t Q so all heads release early, then 3t K+V) + ATTN:
    //    D0: 26x2t Q + 34x3t+1x2t KV = 61 (+13 ATTN = 74); D1: 24x2t Q + 32x3t KV = 56 (+12 ATTN = 68).
    for (uint32_t hd = 0; hd < n_h; ++hd) t.layer_tasks[side][cur++] = {1u, hd, 0u, 0u}; // ATTN first (ns>=4 remapped)
    uint32_t q_tiles = n_h * 4u;                                         // D0=52, D1=48
    uint32_t tile = 0u;
    for (; tile < q_tiles; tile += 2u) {                                 // Q: 26x2t (D0), 24x2t (D1)
      t.layer_tasks[side][cur++] = {0u, (4u << 16) | tile, (tile * 2u) << 16, tile * 150u};
    }
    uint32_t kv_n3 = (side == 0u) ? 34u : 32u;                           // KV: 34x3t+1x2t (D0), 32x3t (D1)
    for (uint32_t i = 0u; i < kv_n3; ++i, tile += 3u) {
      t.layer_tasks[side][cur++] = {0u, (6u << 16) | tile, (tile * 2u) << 16, tile * 150u};
    }
    for (; tile < qkv_m; tile += 2u) {                                   // D0 tail: 1x2t (tile 154)
      t.layer_tasks[side][cur++] = {0u, (4u << 16) | tile, (tile * 2u) << 16, tile * 150u};
    }
    // 2. O: 50 x 2-tile 1-hop symmetric tasks, interleaved across D0 [0..50] & D1 [52..98] (0 die skew!).
    for (uint32_t i = 0; i < 24u; ++i) {
      uint32_t j0 = i * 2u;
      uint32_t j1 = 52u + i * 2u;
      t.layer_tasks[side][cur++] = {2u, (2u << 16) | j0, (qkv_st + j0) << 16, o_base + j0 * o_st};
      t.layer_tasks[side][cur++] = {2u, (2u << 16) | j1, (qkv_st + j1) << 16, o_base + j1 * o_st};
    }
    t.layer_tasks[side][cur++] = {2u, (2u << 16) | 48u, (qkv_st + 48u) << 16, o_base + 48u * o_st};
    t.layer_tasks[side][cur++] = {2u, (2u << 16) | 50u, (qkv_st + 50u) << 16, o_base + 50u * o_st};
    // 3. Static balanced 70-task FC: SM 0..9 = 10x2t, SM 10..69 = 60x3t (fl=0, no tq_take).
    for (uint32_t p = 0; p < 10u; ++p) {
      uint32_t tile = p * 2u;
      t.layer_tasks[side][cur++] = {3u, (4u << 16) | tile, (fc_st + tile * 2u) << 16, fc_base + tile * 150u};
    }
    for (uint32_t p = 0; p < 60u; ++p) {
      uint32_t tile = 20u + p * 3u;
      t.layer_tasks[side][cur++] = {3u, (6u << 16) | tile, (fc_st + tile * 2u) << 16, fc_base + tile * 150u};
    }
    // 4. Static lockstep 70-task DN: SM 0..9=dn2[0..9], SM 10..49=dn1[0..39], SM 50..69=dn2[10..29].
    uint32_t dn2[30] = {};
    for (uint32_t i = 0; i < 14u; ++i) { dn2[2u * i] = i * 2u; dn2[2u * i + 1u] = 52u + i * 2u; }
    dn2[28] = 28u; dn2[29] = 30u;
    for (uint32_t i = 0; i < 10u; ++i) {
      uint32_t j = dn2[i];
      t.layer_tasks[side][cur++] = {4u, (8u << 16) | j, (dn_st + j * 4u) << 16, dn_base + j * 300u};
    }
    for (uint32_t i = 0; i < 20u; ++i) {
      uint32_t j0 = 32u + i;
      uint32_t j1 = 80u + i;
      t.layer_tasks[side][cur++] = {4u, (4u << 16) | j0, (dn_st + j0 * 4u) << 16, dn_base + j0 * 300u};
      t.layer_tasks[side][cur++] = {4u, (4u << 16) | j1, (dn_st + j1 * 4u) << 16, dn_base + j1 * 300u};
    }
    for (uint32_t i = 10; i < 30u; ++i) {
      uint32_t j = dn2[i];
      t.layer_tasks[side][cur++] = {4u, (8u << 16) | j, (dn_st + j * 4u) << 16, dn_base + j * 300u};
    }
    // XL-1: n_splits==1 fast QKV @ [272..375] (1t Q + 2t KV so ATTN starts 2 stages earlier!).
    uint32_t q1 = 272u;
    for (uint32_t t0 = 0u; t0 < q_tiles; ++t0) {
      t.layer_tasks[side][q1++] = {0u, (2u << 16) | t0, (t0 * 2u) << 16, t0 * 150u};
    }
    for (uint32_t t0 = q_tiles; t0 < qkv_m; t0 += 2u) {
      t.layer_tasks[side][q1++] = {0u, (4u << 16) | t0, (t0 * 2u) << 16, t0 * 150u};
    }
  }
  return t;
}

__constant__ MkConstXL k_xl = make_mk_const_xl();

// =====================================================================================================================
// Kernel Entry: gpt2_xl_f8c12_mk (512 threads = 16 warps, 1 CTA/SM, preferred cluster=4 / up to 8)
// =====================================================================================================================
extern "C" __global__ void __launch_bounds__(512, 1, 8)
gpt2_xl_f8c12_mk(
    const __grid_constant__ CUtensorMap mw0,
    const __grid_constant__ CUtensorMap mw1,
    const __grid_constant__ CUtensorMap mkv0,
    const __grid_constant__ CUtensorMap mkv1,
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1,
    const uint32_t* __restrict__ em0,
    const uint32_t* __restrict__ em1,
    const bf16* __restrict__ aux,
    const uint32_t* __restrict__ aux_offs,
    uint8_t* __restrict__ rw0,
    uint8_t* __restrict__ rw1,
    const uint8_t* __restrict__ sm_side,
    float* __restrict__ logits_out,
    uint32_t* __restrict__ out_tokens,
    uint32_t n_layers,
    uint32_t lm_tiles16,
    uint32_t lm_off_d0_256,
    uint32_t lm_off_d1_256,
    uint32_t max_ctx,
    uint32_t pos,
    uint32_t token_id,
    uint32_t pf_window_units,
    uint32_t num_steps,
    uint32_t total_units_d0,
    uint32_t total_units_d1,
    uint32_t mode) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint32_t sm_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("" : "+r"(sm_base) :: "memory");
  __sass__(in(sm = sm_base), force) {
    // =================================================================================================================
    // SETUP: SM/Die/Cluster Identity, TMEM 512-col Alloc, Mbarrier Init, aux_offs Cache & Engine Dispatch
    // =================================================================================================================
    R2UR UR16, $sm                                      // CTA SMEM base (bit24 = cluster_rank when cl > 1)
    S2UR UR26, SR_CgaCtaId                              // UR26 = cluster_rank (0..cl-1)
    S2R R16, SR_TID.X                                   // tid (0..511)
    LOP3.LUT R17, R16, 0x1f, RZ, 0xc0, !PT              // lane (0..31)
    SHF.R.U32.HI R18, RZ, 0x5, R16                      // warp (0..15)
    R2UR UR17, R18                                      // uniform warp id
    ISETP.EQ.U32.AND P4, PT, R17, RZ, PT                // P4 = (lane == 0)
    S2R R22, SR_VIRTUALSMID                             // hardware SM id
    LDCU.64 UR22, c[0x0][0x5c0]                         // sm_side ptr
    LDG.E.U8.CONSTANT R22, [R22.U32+UR22]               // sm_side[smid]
    R2UR UR25, R22                                      // uniform sm_entry
    USHF.R.U32.HI UR24, URZ, 0x7, UR25                  // UR24 = side (0 or 1)
    ULOP3.LUT UR25, UR25, 0x7f, URZ, 0xc0, !UPT         // UR25 = my_rank
    S2UR UR20, SR_CgaSize                               // Encoded actual cluster size (1, 2, or 4!)
    UIMAD UR20, UR20, -0xa0, URZ                        // index c[0x0] CgaSize -> CTA count LUT
    LDCU UR27, c[0x0][UR20+0x2cc]                       // UR27 = actual cluster_size (1, 2, or 4!)
    USHF.L.U32 UR30, UR24, 0x3, URZ                     // side * 8
    LDCU.64 UR4, c[0x0][0x5d8]                          // {UR4=n_layers, UR5=lm_tiles16}
    LDCU.64 UR34, c[0x0][UR30+0x5b0]                    // rw_own = rw[side]
    ULOP3.LUT UR30, UR30, 0x8, URZ, 0x3c, !UPT          // (side ^ 1) * 8
    UIADD3.64 UR10, UPT, UPT, UR34, 0x0, URZ            // UR10:11 = act_own
    LDCU.64 UR0, c[0x0][0x5f8]                          // {UR0=num_steps, UR1=u_d0}
    LDCU.64 UR2, c[0x0][0x600]                          // {UR2=u_d1, UR3=mode}
    LDCU.64 UR32, c[0x0][UR30+0x5b0]                    // rw_peer = rw[side ^ 1]
    UIADD3.64 UR8, UPT, UPT, UR32, 0x0, URZ             // UR8:9 = act_peer
    UISETP.EQ.U32.AND UP0, UPT, UR17, 0xc, UPT          // W12?
    UISETP.NE.U32.AND UP1, UPT, UR17, URZ, UPT          // !W0?
    BRA.U UP0, xl_setup_w12_tmem                        // W12 claims 512 TMEM cols
    BRA.U UP1, xl_setup_init_mbar                       // W1..11,13..15 jump to mbar init

    // ---- SETUP-A: W0 Counts Die SMs, Zero-Pads 832-Chunk Tails & Caches aux_offs[0..18] ----
    // W0 counts die_sms, zero-pads layer_ring/lm_ring 128B tails, caches aux_offs[0..18], writes CTA scalars.
    MOV R28, RZ                                         // die_sms = 0
    UIADD3 UR30, UPT, UPT, UR22, 0x100, URZ             // sm_side + 256
    xl_setup_cnt_loop:
    LDG.E.U8.CONSTANT R26, [R17.U32+UR22]               // load 32 sm_side entries/iter
    SHF.R.U32.HI R27, RZ, 0x7, R26                      // extract die side bit (bit 7)
    UIADD3.64 UR22, UPT, UPT, UR22, 0x20, URZ           // advance sm_side ptr by 32 B
    UISETP.NE.U32.AND UP0, UPT, UR22, UR30, UPT         // more of 256 SM slots left?
    ISETP.NE.U32.AND P0, PT, R26, 0xff, PT              // ignore unpopulated SM (0xff)
    ISETP.EQ.U32.AND P0, PT, R27, UR24, P0              // matches our die side (UR24)?
    VOTE.ANY R26, PT, P0                                // ballot matching SMs in warp
    POPC R26, R26                                       // count matching SMs this batch
    IADD3 R28, R28, R26, RZ                             // die_sms += batch_count
    BRA.U UP0, xl_setup_cnt_loop                        // loop until all 256 SM slots scanned
    // Zero-pad 128B tails of all 5 832-chunks in layer_ring[0..3] (+0x0680,+0x1380,+0x1a80,+0x2780,+0x3480)
    // and lm_ring[0..1] (+0x11680, +0x12680) so K=832 half-wave B reads strictly 0.0!
    ISETP.LT.U32.AND P0, PT, R17, 0x8, PT               // lanes 0..7 cover 8 x 16B = 128B tail
    SHF.L.U32 R26, R17, 0x4, RZ                         // lane * 16 B tail offset
    IADD3 R26, R26, UR16, RZ                            // SMEM base + lane * 16 B
    @P0 STS.128 [R26+0x1680], RZ                        // pad layer_ring[0] cid0 tail
    @P0 STS.128 [R26+0x2380], RZ                        // pad layer_ring[0] cid2 tail
    @P0 STS.128 [R26+0x2a80], RZ                        // pad layer_ring[0] cid3 tail
    @P0 STS.128 [R26+0x3780], RZ                        // pad layer_ring[0] cid5 tail
    @P0 STS.128 [R26+0x4480], RZ                        // pad layer_ring[0] cid7 tail
    @P0 STS.128 [R26+0x5680], RZ                        // pad layer_ring[1] cid0 tail
    @P0 STS.128 [R26+0x6380], RZ                        // pad layer_ring[1] cid2 tail
    @P0 STS.128 [R26+0x6a80], RZ                        // pad layer_ring[1] cid3 tail
    @P0 STS.128 [R26+0x7780], RZ                        // pad layer_ring[1] cid5 tail
    @P0 STS.128 [R26+0x8480], RZ                        // pad layer_ring[1] cid7 tail
    @P0 STS.128 [R26+0x9680], RZ                        // pad layer_ring[2] cid0 tail
    @P0 STS.128 [R26+0xa380], RZ                        // pad layer_ring[2] cid2 tail
    @P0 STS.128 [R26+0xaa80], RZ                        // pad layer_ring[2] cid3 tail
    @P0 STS.128 [R26+0xb780], RZ                        // pad layer_ring[2] cid5 tail
    @P0 STS.128 [R26+0xc480], RZ                        // pad layer_ring[2] cid7 tail
    @P0 STS.128 [R26+0xd680], RZ                        // pad layer_ring[3] cid0 tail
    @P0 STS.128 [R26+0xe380], RZ                        // pad layer_ring[3] cid2 tail
    @P0 STS.128 [R26+0xea80], RZ                        // pad layer_ring[3] cid3 tail
    @P0 STS.128 [R26+0xf780], RZ                        // pad layer_ring[3] cid5 tail
    @P0 STS.128 [R26+0x10480], RZ                       // pad layer_ring[3] cid7 tail
    @P0 STS.128 [R26+0x11680], RZ                       // pad lm_ring[0] cid0 tail (128B)
    @P0 STS.128 [R26+0x12680], RZ                       // pad lm_ring[1] cid0 tail (128B)
    @P0 STS.128 [R26+0x0a80], RZ                        // zero persistent attn_kv_ph[12] (+0x0a80..+0x0aff)
    // Cache aux_offs[0..18] in SMEM +0x440
    LDCU.64 UR28, c[0x0][0x5a8]                         // load aux_offs global ptr
    ISETP.LT.U32.AND P0, PT, R17, 0x13, PT              // lanes 0..18 cache 19 aux_offs u32s
    @P0 SHF.L.U32 R27, R17, 0x2, RZ                     // lane * 4 B offset
    @P0 LDG.E.CONSTANT R26, [R27.U32+UR28]              // read aux_offs[lane]
    @P0 STS [R27+UR16+0x440], R26                       // cache in SMEM +0x440
    UISETP.EQ.U32.AND UP0, UPT, UR0, URZ, UPT           // num_steps == 0?
    @UP0 UMOV UR0, 0x1                                  // clamp num_steps >= 1
    MOV R29, UR25                                       // pack my_rank -> R29
    MOV R30, UR0                                        // pack n_steps -> R30
    MOV R31, UR4                                        // pack n_layers -> R31
    @P4 STS.128 [UR16+0xa70], R28                       // publish {die_sms,rank,steps,layers}
    BRA.U xl_setup_init_mbar                            // join all warps at mbar init

    // ---- SETUP-B: W12 Claims All 512 TMEM Columns (taddr == 0 Invariant) ----
    xl_setup_w12_tmem:
    UMOV UR22, 0x10                                     // 16 x 32 = 512 TMEM cols
    xl_setup_tmem_retry:
    DEPBAR.LE SB0, 0x36                                 // drain prior TMEM alloc attempt
    UTCATOMSWS.FIND_AND_SET.ALIGN UP1, UR20, UR22       // claim all 512 cols (taddr == 0)
    BRA.U UP1, xl_setup_tmem_ok                         // alloc succeeded (taddr == 0)
    NANOSLEEP 0x64                                      // backoff 100 ns before retry
    BRA.U xl_setup_tmem_retry                           // retry 512-col TMEM claim
    xl_setup_tmem_ok:
    LDC.64 R22, c[0x3][0x850]                           // {0xffff, 0x1}
    @P4 ATOMS.OR RZ, [UR16-0x3ac], R22                  // mark SMPOOL TMEM col mask
    @P4 ATOMS.OR RZ, [UR16-0x3a8], R23                  // mark SMPOOL TMEM owner bit
    UVIRTCOUNT.DEALLOC.SMPOOL 0x80                      // release unused virtual SMPOOL
    @P4 STS.U8 [UR16-0x3a4], R23                        // record TMEM owner flag byte

    // ---- SETUP-C: Init 109 Hardware Mbarriers (cl=1/2/4), Cluster Sync & Dispatch 6 Engines ----
    xl_setup_init_mbar:
    ISETP.LT.U32.AND P0, PT, R16, 0x6d, PT              // init 109 mbarriers (attn_kv[6] + team_bar[3])
    UISETP.EQ.U32.AND UP0, UPT, UR27, 0x2, UPT          // is cluster_size == 2?
    UISETP.EQ.U32.AND UP1, UPT, UR27, 0x4, UPT          // is cluster_size == 4?
    UMOV UR28, URZ                                      // cl=1 -> 0x0000
    @UP0 UMOV UR28, 0x0400                              // cl=2 -> 0x0400
    @UP1 UMOV UR28, 0x4e00                              // cl=4 -> 0x4e00
    @P0 SHF.L.U32 R27, R16, 0x3, RZ                     // tid * 8
    @P0 IADD3 R27, R27, UR28, RZ                        // c[0x3] offset
    @P0 SHF.L.U32 R26, R16, 0x3, RZ                     // SMEM offset
    @P0 LDC.64 R22, c[0x3][R27]                         // load pre-encoded mbarrier word
    @P0 STS.64 [R26+UR16], R22                          // write SMEM mbarrier[tid]
    UISETP.GT.U32.AND UP0, UPT, UR27, 0x1, UPT          // UP0 = (cluster_size > 1)
    FENCE.VIEW.ASYNC.S                                  // order STS mbar writes for async
    SYNCS.CCTL.IVALL                                    // invalidate async SMEM cache
    BAR.SYNC 0x0                                        // CTA sync: all mbars & scalars live
    @UP0 UCGABAR_ARV                                    // cluster arrive (cl > 1)
    @UP0 UCGABAR_WAIT                                   // cluster wait all peers ready
    CCTL.IVALL                                          // invalidate caches post-cluster sync
    // Hoist permanent global invariants UR0..UR7, L2 policies, and dispatch all 6 engines.
    LDS.128 R28, [UR16+0xa70]                           // {die_sms, my_rank, n_steps, n_layers}
    R2UR UR6, R28                                       // UR6 = die_sms
    R2UR UR0, R30                                       // UR0 = n_steps (>= 1)
    LDCU UR3, c[0x0][0x5e8]                             // UR3 = max_ctx
    UISETP.EQ.U32.AND UP0, UPT, UR24, URZ, UPT          // is die 0 (13 local heads)?
    UMOV UR7, 0xc                                       // D1 local heads (12)
    @UP0 UMOV UR7, 0xd                                  // D0 local heads (13)
    LDCU.U8 UR32, c[0x3][UR17+0x880]                    // warp_dispatch[warp]
    LDCU.64 UR42, c[0x3][0x848]                         // keep_pol  = L2::evict_last
    LDCU.64 UR44, c[0x3][0x840]                         // evict_pol = L2::evict_first
    UR2UP UPR, UR32, 0x1e                               // UP1=W8..11, UP2=W12, UP3=W13, UP4=W14..15
    UMOV UR19, URZ                                      // task_seq = 0
    BRA.U UP4, xl_eng_w14_w15                           // dispatch W14 (sched) & W15 (poller)
    BRA.U UP3, xl_eng_w13                               // dispatch W13 (TMA prefetcher)
    BRA.U UP2, xl_eng_w12                               // dispatch W12 (tcgen05 MMA)
    BRA.U UP1, xl_eng_w811                              // dispatch W8..11 (epilogues/MHA)

    // =================================================================================================================
    // ENGINE 1: [W0..7] Unified Streaming TMEM Weight Loaders (kWS=8 x 56 cols, even stages={2,4})
    //   Set 0 (W0..3) always loads c=0(,2); Set 1 (W4..7) always loads c=1(,3).
    // =================================================================================================================
    USHF.L.U32 UR34, UR24, 0x3, URZ                     // side * 8
    USHF.R.U32.HI UR26, URZ, 0x2, UR17                  // slot = my_set (0 or 1; stride +2 -> 0,2,4,6 / 1,3,5,7)
    LDCU.64 UR38, c[0x0][UR34+0x590]                    // em_own = em[side] (escape metadata + pool)
    LDCU.64 UR34, c[0x0][UR34+0x580]                    // w_own = w[side] (F8C12 body stream)
    ULOP3.LUT UR18, UR17, 0x3, URZ, 0xc0, !UPT          // q = warp & 3
    ISETP.EQ.U32.AND P5, PT, RZ, UR18, P4               // P5 = (q == 0 && lane == 0)
    // Precompute lane128 = tid & 127 base pointers (all live across xl_mha_4w!):
    //   R20:21 = w_own + lane128*32 (B0 low/nib, B1 low), R4:5 = +lane128*16 (B1 nib),
    //   R6:7   = w_own + lane128*8  (B2 low),             R8:9 = +lane128*4  (B2 nib).
    LOP3.LUT R20, R16, 0x7f, RZ, 0xc0, !PT              // lane128 = tid & 127
    LEA R4, P0, R20, UR34, 0x4                          // B1 nib base (+lane128 * 16)
    IADD3.X R5, PT, PT, RZ, UR35, RZ, P0, !PT           // B1 nib base hi (carry)
    LEA R6, P0, R20, UR34, 0x3                          // B2 low base (+lane128 * 8)
    IADD3.X R7, PT, PT, RZ, UR35, RZ, P0, !PT           // B2 low base hi (carry)
    LEA R8, P0, R20, UR34, 0x2                          // B2 nib base (+lane128 * 4)
    IADD3.X R9, PT, PT, RZ, UR35, RZ, P0, !PT           // B2 nib base hi (carry)
    LEA R20, P0, R20, UR34, 0x5                         // B0 low/nib + B1 low base (+lane128 * 32)
    IADD3.X R21, PT, PT, RZ, UR35, RZ, P0, !PT          // B0/B1 low base hi (carry)
    // Precompute escape meta base R18:19 = em_own + q * 8 and esc_pool_own R118:119.
    USHF.L.U32 UR36, UR18, 0x3, URZ                     // q * 8 B
    MOV R18, UR36                                       // q * 8 byte offset in StageWarpMeta
    IADD3 R18, P0, PT, R18, UR38, RZ                    // R18:19 = em_own + q * 8 (lo)
    IADD3.X R19, PT, PT, RZ, UR39, RZ, P0, !PT          // em_own + q * 8 (hi)
    UISETP.EQ.U32.AND UP0, UPT, UR24, URZ, UPT          // is die 0 (1212 stages/layer)?
    UMOV UR36, 0x4a4                                    // D1 stages/layer = 1188
    @UP0 UMOV UR36, 0x4bc                               // D0 stages/layer = 1212
    UIMAD UR36, UR4, UR36, URZ                          // n_layers * stages_per_layer
    ULEA UR36, UR5, UR36, 0x1                           // total_stages_own = layer_stages + lm_tiles16 * 2
    UIMAD.WIDE.U32 UR36, UR36, 0x20, UR38               // esc_pool_own = em_own + total_stages * 32 B
    MOV R118, UR36                                      // esc_pool_own lo -> R118
    MOV R119, UR37                                      // esc_pool_own hi -> R119
    UMOV UR27, URZ                                      // lap = 0
    UMOV UR28, URZ                                      // w011_bar_phase = 0 (12w MHA)

    // ---- Unified W0..12 Outer TaskDesc Dequeue Loop ----
    xl_tq_dequeue:
    ULOP3.LUT UR40, UR19, 0x3, URZ, 0xc0, !UPT          // tq_slot = task_seq & 3
    USHF.R.U32.HI UR47, URZ, 0x2, UR19                  // tq_lap
    USHF.L.U32 UR47, UR47, 0x1f, URZ                    // tq_full phase bit (MSB)
    ULEA UR50, UR40, UR16, 0x4                          // &tq[tq_slot] (+0x400)
    ULEA UR40, UR40, UR16, 0x3                          // &tq_full (+0xc0), &tq_empty (+0xe0), &tq_stage (+0x4a0)
    MOV R28, UR47                                       // stage phase bit for TRYWAIT
    xl_wait_tq_full:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR40+0xc0], R28  // poll tq_full[tq_slot]
    @!P0 BRA.U.ANY xl_wait_tq_full                      // spin until W14 publishes TaskDesc
    LDS.128 R24, [UR50+0x400]                           // {kind|(layer<<16), tile|(st<<16), fl|(step<<16), off256}
    LDS R29, [UR40+0x4a0]                               // base_stage for W0..7 F8C12 (read BEFORE tq_empty!)
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR40+0xe0], RZ   // signal tq_empty[tq_slot]
    R2UR UR47, R24                                      // uniform td.w0 (kind | layer<<16)
    R2UR UR49, R25                                      // uniform td.w1 (tile | stages<<16)
    R2UR UR51, R26                                      // uniform td.w2 (flags | step<<16)
    UIADD3 UR19, UPT, UPT, UR19, 0x1, URZ               // ++task_seq
    UISETP.EQ.U32.AND UP1, UPT, UR17, 0xc, UPT          // W12?
    UISETP.GE.U32.AND UP3, UPT, UR17, 0x8, UPT          // W8..11?
    USHF.R.U32.HI UR48, URZ, 0x10, UR47                 // UR48 = layer
    ULOP3.LUT UR47, UR47, 0xffff, URZ, 0xc0, !UPT       // UR47 = kind
    USHF.R.U32.HI UR50, URZ, 0x10, UR49                 // UR50 = stages_in_task (0, 2, 4, or 6)
    ULOP3.LUT UR49, UR49, 0xffff, URZ, 0xc0, !UPT       // UR49 = tile_idx
    USHF.R.U32.HI UR52, URZ, 0x10, UR51                 // UR52 = step
    ULOP3.LUT UR51, UR51, 0xffff, URZ, 0xc0, !UPT       // UR51 = flags
    BRA.U UP1, xl_w12_dispatch                          // W12 jumps to tcgen05 dispatch
    BRA.U UP3, xl_w811_dispatch                         // W8..11 handles KIND_ATTN (1) + epilogues!
    R2UR UR55, R27                                      // UR55 = td.off256 (W0..7 only)
    R2UR UR58, R29                                      // UR58 = td.base_stage (W0..7 only)
    // W0..7: skip KIND_ATTN(1) and KIND_STEP_END(6); exit on KIND_DONE(7)
    UISETP.EQ.U32.AND UP2, UPT, UR47, 0x7, UPT          // UP2 = KIND_DONE (7)
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x1, UPT          // UP0 = KIND_ATTN (1)
    UISETP.EQ.U32.OR  UP0, UPT, UR47, 0x6, UP0          // UP0 = ATTN(1) || STEP_END(6)
    BRA.U UP2, xl_teardown                              // KIND_DONE -> CTA teardown
    UISETP.EQ.U32.AND UP1, UPT, UR47, 0x1, UPT          // W0..7: KIND_ATTN -> check 12w MHA!
    BRA.U UP1, xl_w07_check_attn12                      // KIND_ATTN -> check 12w MHA join
    BRA.U UP0, xl_tq_dequeue                            // W0..7 skips STEP_END (6)
    // All tasks have even stages={2,4,6}; Set 0 loads c=0,2,4, Set 1 loads c=1,3,5.
    USHF.R.U32.HI UR33, URZ, 0x2, UR17                  // my_set (0 or 1)
    USHF.R.U32.HI UR31, URZ, 0x1, UR50                  // n_iters (stages >> 1: 1, 2, or 3)
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x2, UPT          // UP0 = is_o
    UISETP.EQ.U32.AND UP1, UPT, UR47, 0x4, UPT          // UP1 = is_down
    // set1_off (F8C12 3/4 of BF16): (!is_down && side == 1) ? 0x48 (72) : 0x4e (78)
    UISETP.EQ.U32.AND UP2, UPT, UR24, 0x1, !UP1         // (!is_down && die 1) -> 72u stage
    UMOV UR39, 0x4e                                     // default Set-1 off = 78u (832 cols)
    @UP2 UMOV UR39, 0x48                                // die-1 non-DOWN off = 72u (768 cols)
    UISETP.NE.U32.AND UP2, UPT, UR33, URZ, UPT          // my_set == 1?
    @UP2 UIADD3 UR55, UPT, UPT, UR55, UR39, URZ         // Set 1 starts after Set 0's first stage
    @UP2 UIADD3 UR58, UPT, UPT, UR58, 0x1, URZ          // Set 1 stage_idx0 = base_stage + 1
    // my_is_832 (UP2): down->(my_set==0), o->(side==0), others->((my_set^side)==0)
    ULOP3.LUT UR39, UR33, UR24, URZ, 0x3c, !UPT         // my_set ^ side
    @UP0 UMOV UR39, UR24                                // O: side
    @UP1 UMOV UR39, UR33                                // DOWN: my_set
    UISETP.EQ.U32.AND UP2, UPT, UR39, URZ, UPT          // UP2 = my_is_832 (78 units + half-wave)
    // take_eligible (P3): my_set == 1 && kFlagW07Take && q == 0 && lane == 0
    ULOP3.LUT UP3, URZ, UR51, 0x2, URZ, 0xc0, !UPT      // flags & kFlagW07Take (bit 1)?
    UISETP.NE.U32.AND UP3, UPT, UR33, URZ, UP3          // && my_set == 1?
    UMOV UR37, URZ                                      // take_eligible = 0
    @UP3 UMOV UR37, 0x1                                 // take_eligible = 1 (legacy hook)
    // XL-5: UR62=is_lm, UR60=w_byte_stride (150*256B * (is_lm?die_sms:1)), UR61=em_stride.
    UISETP.EQ.U32.AND UP3, UPT, UR47, 0x5, UPT          // UP3 = (kind == KIND_LM)
    UMOV UR62, URZ                                      // is_lm = 0
    @UP3 UMOV UR62, 0x1                                 // is_lm = 1 (XL-5 batched LM)
    UMOV UR60, 0x9600                                   // layer tile stride = 150*256B
    @UP3 UIMAD UR60, UR6, 0x9600, URZ                   // LM stride = die_sms * 38,400 B
    UMOV UR61, 0x40                                     // layer em0 stride = 2 stages * 32B
    @UP3 USHF.L.U32 UR61, UR6, 0x6, URZ                 // LM em0 stride = die_sms * 64 B
    // Single REDG.E.ADD per layer task, or every 2 LM tiles on my_set == 1 && P5.
    UISETP.NE.U32.AND UP3, UPT, UR33, URZ, UPT          // my_set == 1? (owns REDG credit)
    UMOV UR39, URZ                                      // default credit_owner = 0
    @UP3 UMOV UR39, 0x1                                 // Set 1 owns consumed_256B credit
    ISETP.NE.U32.AND P2, PT, RZ, UR39, P5               // P2 = (my_set==1 && q==0 && lane==0)
    UIMAD UR39, UR50, 0x4b, URZ                         // stages * 75 (150, 300, or 450)
    @UP0 UMOV UR39, 0x9c                                // paired O Die 0 = 156 (2 * 78)
    UISETP.NE.U32.AND UP3, UPT, UR24, URZ, UP0          // is_o && die 1 (paired 144u)?
    @UP3 UMOV UR39, 0x90                                // paired O Die 1 = 144 (2 * 72)
    MOV R10, UR39                                       // stage consumed_256B delta in R10
    MOV R26, UR55                                       // td.off256 -> R26
    MOV R28, UR58                                       // td.base_stage -> R28
    UMOV UR58, URZ                                      // iter_idx = 0
    IMAD.WIDE.U32 R22, R26.reuse, 0x100, R20            // R22:23 = w_own_lane32 + off256*256
    IMAD.WIDE.U32 R28, R28, 0x20, R18                   // R28:29 = &em_own[stage][q]
    IMAD.WIDE.U32 R28, R17, UR61, R28                   // lane i -> em_own[stage + 2*i*(is_lm?S:1)]
    ISETP.LT.U32.AND P0, PT, R17, UR31, PT              // Active lanes = 0..n_iters-1 (1..3 lanes only!)
    // Iter-0 Batch 0 + ALL iters' StageWarpMeta issued ONCE before loop (0 LDG.E.64 inside loop!).
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R36, R32, desc[UR44][R22.64] {S4 W4 R- B0,1,2,3,4,5}  // B0 low s4=0 (w0..1)
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R44, R40, desc[UR44][R22.64+0x1000] {S4 W4 R- B-}  // B0 low s4=1 (w2..3)
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R68, R64, desc[UR44][R22.64+0x2000] {S4 W4 R- B-}  // B0 nib (w0..3)
    @P0 LDG.E.64.CONSTANT R30, desc[UR42][R28.64] {S1 W3 R- B-}  // ALL 1..3 iters' {esc_off, hb|cnt} (W3)
    IMAD.WIDE.U32 R62, R26.reuse, 0x100, R4             // R62:63 = w_own_lane16 + w_off_256 * 256 (B1 nib)
    IMAD.WIDE.U32 R58, R26.reuse, 0x100, R6             // R58:59 = w_own_lane8  + w_off_256 * 256 (B2 low)
    IMAD.WIDE.U32 R60, R26, 0x100, R8                   // R60:61 = w_own_lane4  + w_off_256 * 256 (B2 nib)

    // ---- W0..7 Inner Stage Loop: 4+4 Body Unpack, Early STTM.x16 & Cold Escape Prefetch ----
    xl_w07_iter_loop:
    MOV R25, UR58                                       // iter_idx (0, 1, 2) for lane-sharded StageWarpMeta SHFL
    UIADD3 UR58, UPT, UPT, UR58, 0x1, URZ               // ++iter_idx
    UIADD3 UR31, UPT, UPT, UR31, -0x1, URZ              // --n_iters
    UIMAD UR54, UR26, 0x38, URZ                         // TMEM col = slot * 56
    ULEA UR34, UR26, UR16, 0x3                          // &a_full (+0x00), &a_empty (+0x40)
    UISETP.EQ.U32.AND UP4, UPT, UR31, URZ, UPT          // UP4 = is_last_iter
    ISETP.NE.U32.AND P6, PT, RZ, UR31, PT               // P6 = !last_iter (gates next Batch 0)
    // Issue Batch 1 branchless (kills BRA.U !UP2; {R2} protects R22/R62/R58/R60 before post-STTM.x16 advance).
    UMOV UR39, URZ                                      // prepare UP2 -> P0 conversion
    @UP2 UMOV UR39, 0x1                                 // UR39 = my_is_832
    ISETP.NE.U32.AND P0, PT, RZ, UR39, PT               // P0 = my_is_832 (gates B2 half-wave)
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R52, R48, desc[UR44][R22.64+0x3000] {S4 W5 R2 B-}  // B1 low (w4..5)
    LDG.E.NA.LTC256B.128.CONSTANT R72, desc[UR44][R62.64+0x4000] {S1 W5 R2 B-}  // B1 nib (w4..5)
    @P0 LDG.E.64.CONSTANT R56, desc[UR44][R58.64+0x4800] {S4 W5 R2 B-}  // B2 low (w6 h0)
    @P0 LDG.E.CONSTANT    R76, desc[UR44][R60.64+0x4c00] {S1 W5 R2 B-}  // B2 nib (w6 h0)
    // Broadcast current iter's StageWarpMeta from lane-sharded R30:R31 (iter 0 waits B3 once; iters 1..3: 0 cy!).
    SHFL.IDX PT, R28, R30, R25, 0x1f {S2 W1 R- B1,3}    // R28 = warp_esc_off (B1 drains prior cold LDG)
    SHFL.IDX PT, R29, R31, R25, 0x1f {S2 W1 R- B-}      // R29 = (hb << 24) | esc_cnt
    PRMT R112, R29, 0x3333, RZ {S2 Y W- R- B1}          // Even high_byte_base4 (wait SHFL W1)
    LOP3.LUT R26, R29, 0xffffff, RZ, 0xc0, !PT {S2 Y}   // esc_cnt
    PRMT R13,  R29, 0x3333, RZ {S2 Y}                   // Odd  high_byte_base4
    @P4 R2UR UR35, R28 {S2 Y}                           // UR35 = warp_esc_off
    R2UR UR36, R26 {S2 Y}                               // UR36 = esc_cnt
    // Unpack Block 0 waves 0..1 (low=R32..39, nib=R64..67 -> R80..R95).
    LOP3.LUT R113, R64, 0x87878787, RZ, 0xc0, !PT {S1 Y W- R- B4}  // w0 h0 e0..3 LO (wait B4!)
    LOP3.LUT R115, R65, 0x87878787, RZ, 0xc0, !PT {S1 Y}  // w0 h0 e4..7 LO
    LOP3.LUT R117, R66, 0x87878787, RZ, 0xc0, !PT {S1 Y}  // w1 h0 e0..3 LO
    LOP3.LUT R15,  R67, 0x87878787, RZ, 0xc0, !PT {S1 Y}  // w1 h0 e4..7 LO
    SHF.R.W.U32 R64, R64, 0x4, R64 {S1 Y}               // rotr4(nv[w0,0])
    IMAD.IADD R113, R112, 0x1, R113 {S1 Y}              // w0 h0 e0..3 += hb_base4
    SHF.R.W.U32 R65, R65, 0x4, R65 {S1 Y}               // rotr4(nv[w0,1])
    IMAD.IADD R115, R112, 0x1, R115 {S1 Y}              // w0 h0 e4..7 += hb_base4
    SHF.R.W.U32 R67, R67, 0x4, R67 {S1 Y}               // rotr4(nv[w1,1])
    IMAD.IADD R117, R112, 0x1, R117 {S1 Y}              // w1 h0 e0..3 += hb_base4
    LOP3.LUT R116, R65, 0x87878787, RZ, 0xc0, !PT {S1 Y}  // w0 h1 e4..7 HI
    IMAD.IADD R15,  R112, 0x1, R15 {S1 Y}               // w1 h0 e4..7 += hb_base4
    SHF.R.W.U32 R66, R66, 0x4, R66 {S2 Y}               // rotr4(nv[w1,0])
    LOP3.LUT R114, R64, 0x87878787, RZ, 0xc0, !PT {S2 Y}  // w0 h1 e0..3 HI
    LOP3.LUT R14,  R66, 0x87878787, RZ, 0xc0, !PT {S1 Y}  // w1 h1 e0..3 HI
    LOP3.LUT R12,  R67, 0x87878787, RZ, 0xc0, !PT {S1 Y}  // w1 h1 e4..7 HI
    // Wait B0 from prev STTM.x16 (R80..R95) once on PRMT R80; interleave HI IMAD.IADD + a_empty phase hoist!
    PRMT R80,  R32, 0x5140, R113 {S1 Y W- R- B0}        // w0 h0 e0..1
    IMAD.IADD R114, R13, 0x1, R114 {S1 Y}               // w0 h1 e0..3 += hb_base4
    PRMT R81,  R32, 0x7362, R113 {S1 Y}                 // w0 h0 e2..3
    PRMT R82,  R33, 0x5140, R115 {S1 Y}                 // w0 h0 e4..5
    IMAD.IADD R116, R13, 0x1, R116 {S1 Y}               // w0 h1 e4..7 += hb_base4
    PRMT R83,  R33, 0x7362, R115 {S1 Y}                 // w0 h0 e6..7
    PRMT R88,  R36, 0x5140, R117 {S1 Y}                 // w1 h0 e0..1
    IMAD.IADD R14,  R13, 0x1, R14 {S1 Y}                // w1 h1 e0..3 += hb_base4
    PRMT R89,  R36, 0x7362, R117 {S1 Y}                 // w1 h0 e2..3
    PRMT R90,  R37, 0x5140, R15 {S1 Y}                  // w1 h0 e4..5
    IMAD.IADD R12,  R13, 0x1, R12 {S1 Y}                // w1 h1 e4..7 += hb_base4
    PRMT R91,  R37, 0x7362, R15 {S1 Y}                  // w1 h0 e6..7
    UISETP.NE.U32.AND UP3, UPT, UR36, URZ, UPT {S2 Y}   // UP3 = (esc_cnt != 0)
    USHF.L.U32 UR39, UR27, 0x1f, URZ {S1 Y}             // expect_phase = lap << 31 (hoisted early!)
    PRMT R84,  R34, 0x5140, R114 {S2 Y}                 // w0 h1 e0..1
    ISETP.LT.U32.AND P0, PT, R17, UR36, PT {S2 Y}       // P0 = (lane < esc_cnt)
    PRMT R85,  R34, 0x7362, R114 {S1 Y}                 // w0 h1 e2..3
    MOV R11, UR39 {S2 Y}                                // Hoist a_empty phase -> 0 stall before TRYWAIT!
    IADD3 R25, R28, R17, RZ {S2 Y}                      // esc_idx = warp_esc_off + lane
    PRMT R86,  R35, 0x5140, R116 {S3 Y}                 // w0 h1 e4..5
    IMAD.WIDE.U32 R26, R25, 0x4, R118 {S1 Y}            // esc_ptr = esc_pool_own + esc_idx * 4
    PRMT R87,  R35, 0x7362, R116 {S1 Y}                 // w0 h1 e6..7
    PRMT R92,  R38, 0x5140, R14 {S1 Y}                  // w1 h1 e0..1
    PRMT R93,  R38, 0x7362, R14 {S1 Y}                  // w1 h1 e2..3
    PRMT R94,  R39, 0x5140, R12 {S1 Y}                  // w1 h1 e4..5
    @P0 LDG.E R24, desc[UR42][R26.64] {S1 W1 R- B-}     // Cold escape prefetch -> R24 (W1; +100 cy early!)
    PRMT R95,  R39, 0x7362, R12 {S7 Y}                  // w1 h1 e6..7 (R32..39 now dead!)
    // Early STTM.x16 waves 0..1 (~80 cy earlier!) -> R0/B0 tracks R80..R95.
    xl_w07_wait_ae:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P1, [UR34+0x40], R11 {S2 W3 R0 B-}  // poll a_empty[a_slot]
    @!P1 BRA.U.ANY xl_w07_wait_ae                       // spin until W12 finishes Burst1
    STTM.x16 tmem[UR54], R80 {S1 W- R0 B-}              // Store waves 0..1 (cols +0..+15) -> TMEM
    // Drain B2 (frees R2 from B1 + prev STTM.x16 R96), advance R22:23, fire Next B0 low s4=0!
    @P6 IADD3 R22, P0, PT, R22, UR60, RZ {S4 Y W- R- B2}  // B0/B1 low ptr += stride (wait B2!)
    @P6 IADD3.X R23, PT, PT, R23, RZ, RZ, P0, !PT {S2 Y}  // B0/B1 low ptr hi carry
    // Unpack Block 0 waves 2..3 (low=R40..47, nib=R68..71 -> R96..R111; NO B0 wait!).
    LOP3.LUT R113, R68, 0x87878787, RZ, 0xc0, !PT {S2 Y}  // w2 h0 e0..3 LO (hides IADD3.X -> LDG!)
    LOP3.LUT R115, R69, 0x87878787, RZ, 0xc0, !PT {S1 Y}  // w2 h0 e4..7 LO
    @P6 LDG.E.NA.ENL2.LTC256B.256.CONSTANT R36, R32, desc[UR44][R22.64] {S4 W4 R- B-}  // Next B0 low s4=0
    LOP3.LUT R117, R70, 0x87878787, RZ, 0xc0, !PT {S1 Y}  // w3 h0 e0..3 LO
    LOP3.LUT R15,  R71, 0x87878787, RZ, 0xc0, !PT {S1 Y}  // w3 h0 e4..7 LO
    SHF.R.W.U32 R68, R68, 0x4, R68 {S1 Y}               // rotr4(nv[w2,0]) for HI nibbles
    IMAD.IADD R113, R112, 0x1, R113 {S1 Y}              // w2 h0 e0..3 += hb_base4
    SHF.R.W.U32 R69, R69, 0x4, R69 {S1 Y}               // rotr4(nv[w2,1]) for HI nibbles
    IMAD.IADD R115, R112, 0x1, R115 {S1 Y}              // w2 h0 e4..7 += hb_base4
    SHF.R.W.U32 R71, R71, 0x4, R71 {S1 Y}               // rotr4(nv[w3,1]) for HI nibbles
    IMAD.IADD R117, R112, 0x1, R117 {S1 Y}              // w3 h0 e0..3 += hb_base4
    LOP3.LUT R116, R69, 0x87878787, RZ, 0xc0, !PT {S1 Y}  // w2 h1 e4..7 HI offset mask
    IMAD.IADD R15,  R112, 0x1, R15 {S1 Y}               // w3 h0 e4..7 += hb_base4
    SHF.R.W.U32 R70, R70, 0x4, R70 {S2 Y}               // rotr4(nv[w3,0]) for HI nibbles
    LOP3.LUT R114, R68, 0x87878787, RZ, 0xc0, !PT {S2 Y}  // w2 h1 e0..3 HI offset mask
    LOP3.LUT R14,  R70, 0x87878787, RZ, 0xc0, !PT {S1 Y}  // w3 h1 e0..3 HI offset mask
    LOP3.LUT R12,  R71, 0x87878787, RZ, 0xc0, !PT {S2 Y}  // R68..71 now dead!
    @P6 LDG.E.NA.ENL2.LTC256B.256.CONSTANT R68, R64, desc[UR44][R22.64+0x2000] {S4 W4 R- B-}  // Next B0 nib
    PRMT R96,  R40, 0x5140, R113 {S1 Y}                 // w2 h0 e0..1
    IMAD.IADD R114, R13, 0x1, R114 {S1 Y}               // w2 h1 e0..3 += hb_base4
    PRMT R97,  R40, 0x7362, R113 {S1 Y}                 // w2 h0 e2..3
    UIADD3 UR26, UPT, UPT, UR26, 0x2, URZ {S1 Y}        // slot += 2 (hoisted early!)
    @P6 IADD3 R62, P0, PT, R62, UR60, RZ {S2 Y}         // B1 nib ptr += stride (B2 drained!)
    PRMT R98,  R41, 0x5140, R115 {S2 Y}                 // w2 h0 e4..5
    @P6 IADD3.X R63, PT, PT, R63, RZ, RZ, P0, !PT {S1 Y}  // B1 nib ptr hi carry
    IMAD.IADD R116, R13, 0x1, R116 {S1 Y}               // w2 h1 e4..7 += hb_base4
    PRMT R99,  R41, 0x7362, R115 {S2 Y}                 // w2 h0 e6..7
    @P6 IADD3 R58, P0, PT, R58, UR60, RZ {S2 Y}         // B2 low ptr += stride
    PRMT R104, R44, 0x5140, R117 {S2 Y}                 // w3 h0 e0..1
    @P6 IADD3.X R59, PT, PT, R59, RZ, RZ, P0, !PT {S1 Y}  // B2 low ptr hi carry
    IMAD.IADD R14,  R13, 0x1, R14 {S1 Y}                // w3 h1 e0..3 += hb_base4
    PRMT R105, R44, 0x7362, R117 {S1 Y}                 // w3 h0 e2..3
    UISETP.GE.U32.AND UP0, UPT, UR26, 0x8, UPT {S1 Y}   // slot >= 8? (hoisted early!)
    @P6 IADD3 R60, P0, PT, R60, UR60, RZ {S2 Y}         // B2 nib ptr += stride
    PRMT R106, R45, 0x5140, R15 {S2 Y}                  // w3 h0 e4..5
    @P6 IADD3.X R61, PT, PT, R61, RZ, RZ, P0, !PT {S1 Y}  // B2 nib ptr hi carry
    IMAD.IADD R12,  R13, 0x1, R12 {S1 Y}                // w3 h1 e4..7 += hb_base4
    PRMT R107, R45, 0x7362, R15 {S2 Y}                  // w3 h0 e6..7
    PRMT R100, R42, 0x5140, R114 {S1 Y}                 // w2 h1 e0..1
    PRMT R101, R42, 0x7362, R114 {S1 Y}                 // w2 h1 e2..3
    @UP0 UIADD3 UR26, UPT, UPT, UR26, -0x8, URZ {S1 Y}  // wrap a_slot -= 8
    PRMT R102, R43, 0x5140, R116 {S1 Y}                 // w2 h1 e4..5
    @UP0 UIADD3 UR27, UPT, UPT, UR27, 0x1, URZ {S1 Y}   // ++a_lap on ring wrap
    PRMT R103, R43, 0x7362, R116 {S1 Y}                 // w2 h1 e6..7
    PRMT R108, R46, 0x5140, R14 {S1 Y}                  // w3 h1 e0..1
    PRMT R109, R46, 0x7362, R14 {S1 Y}                  // w3 h1 e2..3
    PRMT R110, R47, 0x5140, R12 {S1 Y}                  // w3 h1 e4..5
    PRMT R111, R47, 0x7362, R12 {S2 Y}                  // w3 h1 e6..7 (R40..47 now dead!)
    @P6 LDG.E.NA.ENL2.LTC256B.256.CONSTANT R44, R40, desc[UR44][R22.64+0x1000] {S4 W4 R- B-}  // Next B0 low s4=1
    STTM.x16 tmem[UR54+0x10], R96 {S1 W- R2 B-}         // Store waves 2..3 (cols +16..+31; R2/B2 tracks R96..111!)
    // Unpack Block 1 waves 4..5 (wait B5 for B1 LDGs, wait B0 before overwriting R80..R95 — 0 cy!).
    LOP3.LUT R113, R72, 0x87878787, RZ, 0xc0, !PT {S1 Y W- R- B5}  // w4 h0 e0..3 LO (wait B5!)
    LOP3.LUT R115, R73, 0x87878787, RZ, 0xc0, !PT {S1 Y}  // w4 h0 e4..7 LO
    LOP3.LUT R117, R74, 0x87878787, RZ, 0xc0, !PT {S1 Y}  // w5 h0 e0..3 LO
    LOP3.LUT R15,  R75, 0x87878787, RZ, 0xc0, !PT {S1 Y}  // w5 h0 e4..7 LO
    SHF.R.W.U32 R72, R72, 0x4, R72 {S1 Y}               // rotr4(nv[w4,0]) for HI nibbles
    IMAD.IADD R113, R112, 0x1, R113 {S1 Y}              // w4 h0 e0..3 += hb_base4
    SHF.R.W.U32 R73, R73, 0x4, R73 {S1 Y}               // rotr4(nv[w4,1]) for HI nibbles
    IMAD.IADD R115, R112, 0x1, R115 {S1 Y}              // w4 h0 e4..7 += hb_base4
    SHF.R.W.U32 R75, R75, 0x4, R75 {S1 Y}               // rotr4(nv[w5,1]) for HI nibbles
    IMAD.IADD R117, R112, 0x1, R117 {S1 Y}              // w5 h0 e0..3 += hb_base4
    LOP3.LUT R116, R73, 0x87878787, RZ, 0xc0, !PT {S1 Y}  // w4 h1 e4..7 HI offset mask
    IMAD.IADD R15,  R112, 0x1, R15 {S1 Y}               // w5 h0 e4..7 += hb_base4
    SHF.R.W.U32 R74, R74, 0x4, R74 {S2 Y}               // rotr4(nv[w5,0]) for HI nibbles
    LOP3.LUT R114, R72, 0x87878787, RZ, 0xc0, !PT {S2 Y}  // w4 h1 e0..3 HI offset mask
    LOP3.LUT R14,  R74, 0x87878787, RZ, 0xc0, !PT {S1 Y}  // w5 h1 e0..3 HI offset mask
    LOP3.LUT R12,  R75, 0x87878787, RZ, 0xc0, !PT {S1 Y}  // w5 h1 e4..7 HI offset mask
    PRMT R80,  R48, 0x5140, R113 {S1 Y W- R- B0}        // w4 h0 e0..1 (wait B0 from STTM.x16 R80 -> 0 cy!)
    IMAD.IADD R114, R13, 0x1, R114 {S1 Y}               // w4 h1 e0..3 += hb_base4
    PRMT R81,  R48, 0x7362, R113 {S1 Y}                 // w4 h0 e2..3
    PRMT R82,  R49, 0x5140, R115 {S1 Y}                 // w4 h0 e4..5
    IMAD.IADD R116, R13, 0x1, R116 {S1 Y}               // w4 h1 e4..7 += hb_base4
    PRMT R83,  R49, 0x7362, R115 {S1 Y}                 // w4 h0 e6..7
    PRMT R88,  R52, 0x5140, R117 {S1 Y}                 // w5 h0 e0..1
    IMAD.IADD R14,  R13, 0x1, R14 {S1 Y}                // w5 h1 e0..3 += hb_base4
    PRMT R89,  R52, 0x7362, R117 {S1 Y}                 // w5 h0 e2..3
    PRMT R90,  R53, 0x5140, R15 {S1 Y}                  // w5 h0 e4..5
    IMAD.IADD R12,  R13, 0x1, R12 {S1 Y}                // w5 h1 e4..7 += hb_base4
    PRMT R91,  R53, 0x7362, R15 {S1 Y}                  // w5 h0 e6..7
    PRMT R84,  R50, 0x5140, R114 {S1 Y}                 // w4 h1 e0..1
    PRMT R85,  R50, 0x7362, R114 {S1 Y}                 // w4 h1 e2..3
    PRMT R86,  R51, 0x5140, R116 {S1 Y}                 // w4 h1 e4..5
    PRMT R87,  R51, 0x7362, R116 {S1 Y}                 // w4 h1 e6..7
    PRMT R92,  R54, 0x5140, R14 {S1 Y}                  // w5 h1 e0..1
    PRMT R93,  R54, 0x7362, R14 {S1 Y}                  // w5 h1 e2..3
    PRMT R94,  R55, 0x5140, R12 {S1 Y}                  // w5 h1 e4..5
    PRMT R95,  R55, 0x7362, R12 {S5 Y}                  // w5 h1 e6..7
    STTM.x16 tmem[UR54+0x20], R80 {S1 W- R0 B-}         // Store Block 1 (cols +32..+47) -> TMEM
    BRA.U !UP2, xl_w07_after_sttm                       // K=768 skips Block 2 half-wave
    // Unpack Block 2 half-wave (wait B2 for STTM.x16 R96 -> 0 cy!).
    LOP3.LUT R113, R76, 0x87878787, RZ, 0xc0, !PT {S2 Y}  // w6 h0 e0..3 LO (B5 already drained!)
    IMAD.MOV.U32 R100, RZ, RZ, RZ {S2 Y W- R- B2}       // wait B2 from STTM.x16 R96 (0 cy!)
    SHF.R.W.U32 R76, R76, 0x4, R76 {S1 Y}               // rotr4(nv_h)
    IMAD.MOV.U32 R101, RZ, RZ, RZ {S2 Y}                // zero-pad upper half-wave word 1
    IMAD.IADD R113, R112, 0x1, R113 {S2 Y}              // w6 h0 e0..3 += hb_base4
    IMAD.MOV.U32 R102, RZ, RZ, RZ {S1 Y}                // zero-pad upper half-wave word 2
    LOP3.LUT R114, R76, 0x87878787, RZ, 0xc0, !PT {S1 Y}  // w6 h0 e4..7 HI
    IMAD.MOV.U32 R103, RZ, RZ, RZ {S4 Y}                // zero-pad upper half-wave word 3
    IMAD.IADD R114, R13, 0x1, R114 {S1 Y}               // w6 h0 e4..7 += hb_base4
    PRMT R96,  R56, 0x5140, R113 {S2 Y}                 // pack w6 h0 e0..1 BF16x2
    PRMT R97,  R56, 0x7362, R113 {S2 Y}                 // pack w6 h0 e2..3 BF16x2
    PRMT R98,  R57, 0x5140, R114 {S1 Y}                 // pack w6 h0 e4..5 BF16x2
    PRMT R99,  R57, 0x7362, R114 {S5 Y}                 // pack w6 h0 e6..7 BF16x2
    STTM.x8 tmem[UR54+0x30], R96 {S1 W- R0 B-}          // Store Block 2 (cols +48..+55) -> TMEM
    xl_w07_after_sttm:
    BRA.U UP3, xl_w07_patch_escapes_cold                // Non-zero escapes -> lossless direct-TMEM patch!
    FENCE.VIEW.ASYNC.T {S2 W5 R- B-}                    // Fence STTMs on W5
    xl_w07_signal_af:
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR34], RZ {S1 W- R0 B5}  // Wait ONLY B5 (FENCE)
    UISETP.NE.U32.AND UP0, UPT, UR62, URZ, UPT          // is_lm?
    BRA.U !UP0, xl_w07_no_lm_redg                       // layer task skips LM REDG cadence
    ULOP3.LUT UP1, URZ, UR58, 0x1, URZ, 0xc0, !UPT      // odd incremented iter?
    UMOV UR39, 0x12c                                    // 2 LM tiles = 300 x 256B
    @UP1 UMOV UR39, 0x96                                // odd tail tile = 150 x 256B
    UPLOP3.LUT UP0, UPT, !UP1, UP4, UPT, 0xfc, 0x0      // even iter || is_last_iter
    BRA.U !UP0, xl_w07_iter_loop                        // skip REDG on odd mid-LM iter
    MOV R10, UR39                                       // stage 2-tile or 1-tile LM units
    @P2 REDG.E.ADD.STRONG.GPU [RZ.U32+UR10+0x80], R10   // credit W13 consumed_256B (LM)
    BRA.U !UP4, xl_w07_iter_loop                        // continue next LM stage iter
    BRA.U xl_tq_dequeue {S5 W- R- B0,2,4}               // drain B0,2,4 & fetch next task
    xl_w07_no_lm_redg:
    BRA.U !UP4, xl_w07_iter_loop                        // Next stage
    @P2 REDG.E.ADD.STRONG.GPU [RZ.U32+UR10+0x80], R10   // credit W13 consumed_256B (layer)
    BRA.U xl_tq_dequeue {S5 W- R- B0,2,4}               // drain B0,2,4 & fetch next task

    // ---- W0..7 Check 12-Warp MHA Participation (Join Iff n_ch >= 2) ----
    xl_w07_check_attn12:
    LDCU UR35, c[0x0][0x5ec]                            // load base pos from c[0x0][0x5ec]
    UIADD3 UR35, UPT, UPT, UR35, UR52, URZ              // cur_pos = pos + step
    UIADD3 UR36, UPT, UPT, UR35, -0x1, URZ              // cur_pos - 1
    UISETP.EQ.U32.AND UP0, UPT, UR35, URZ, UPT          // cur_pos == 0?
    @UP0 UMOV UR36, URZ                                 // past_m1 = max(cur_pos, 1) - 1
    USHF.R.U32.HI UR36, URZ, 0x6, UR36                  // tc_m1 = past_m1 >> 6 (0..15)
    UIADD3 UR37, UPT, UPT, UR36, 0x1, URZ               // tc = tc_m1 + 1 (1..16)
    USHF.L.U32 UR36, UR36, 0x1, URZ                     // tc_m1 * 2 B LUT byte offset
    LDCU.U16 UR36, c[0x3][UR36+0x08d0]                  // (cps << 8) | n_splits
    ULOP3.LUT UR38, UR36, 0xff, URZ, 0xc0, !UPT         // n_splits (1..3 from attn_split_cfg)
    USHF.R.U32.HI UR36, URZ, 0x8, UR36                  // cps (1..6 chunks per split)
    UIADD3 UR38, UPT, UPT, UR38, -0x1, -UR51            // rev_sp = n_splits - 1 - sp
    UIMAD UR38, UR38, UR36, URZ                         // ch_start = rev_sp * cps
    UIADD3 UR37, UPT, UPT, UR37, -UR38, URZ             // rem_ch = tc - ch_start (>= 1)
    UISETP.LT.U32.AND UP0, UPT, UR37, UR36, UPT         // rem_ch < cps?
    USEL UR37, UR37, UR36, UP0                          // n_ch = min(rem_ch, cps)
    UISETP.GE.U32.AND UP0, UPT, UR37, 0x2, UPT          // Join 12w HMMA MHA iff n_ch >= 2
    BRA.U !UP0, xl_tq_dequeue                           // n_ch < 2 -> W0..7 skips 12w MHA
    MOV R24, UR26                                       // stash W0..7 a_slot
    MOV R25, UR27                                       // stash W0..7 a_lap
    ULEA UR36, UR17, UR16, 0x3                          // &w07_save[warp] (+0x780)
    @P4 STS.64 [UR36+0x780], R24                        // Save W0..7 {slot, lap} across 12w HMMA MHA
    BRA.U xl_mha_hmma                                   // join W8..11 for 12-warp HMMA MHA


    // =================================================================================================================
    // ENGINE 2: [W12] tcgen05 Tensor Core Engine (kWS=8 x 56 cols, 6 / 6.5 waves, local-first cids)
    //   Persistent URs: UR14=act_seen_mask (9b), UR15=lm_seen_mask (2b), UR20=a_slot (0..7), UR21=a_lap,
    //                   UR22=d_slot (0..3), UR23=d_lap, UR25=act_seen_epoch, UR26=lm_seen_step,
    //                   UR27=done_epoch, UR28=done_lm_step, UR29=max_free_ep, UR30=max_free_lm,
    //                   UR54:55=idesc, UR57=0, UR58=rank0_smem_base
    // =================================================================================================================
    xl_eng_w12:
    LDCU.128 UR40, c[0x3][0x830]                        // UR41=UR43=0x4008
    UMOV UR45, 0x4008                                   // B[2] SMEM desc hi (SBO=8, LBO=8)
    UMOV UR47, 0x4008                                   // B[3] SMEM desc hi (SBO=8, LBO=8)
    LDCU.64 UR54, c[0x3][0x820]                         // {0, 0x08020490}
    ULOP3.LUT UR58, UR16, 0x00ffffff, URZ, 0xc0, !UPT   // Rank-0 SMEM base for cluster UTCBAR
    UMOV UR57, URZ                                      // UR57 == 0 permanently for UTCBAR
    UMOV UR14, URZ                                      // act_seen_mask (9 bits)
    UMOV UR15, URZ                                      // lm_seen_mask (2 bits)
    UMOV UR20, URZ                                      // a_slot (0..7)
    UMOV UR21, URZ                                      // a_lap
    UMOV UR22, URZ                                      // d_slot (0..3)
    UMOV UR23, URZ                                      // d_lap
    UMOV UR25, -0x1                                     // act_seen_epoch
    UMOV UR26, -0x1                                     // lm_seen_step
    UMOV UR27, -0x1                                     // done_epoch
    UMOV UR28, -0x1                                     // done_lm_step
    UIMAD UR29, UR4, UR0, -0x4                          // max_free_ep = n_layers * n_steps - 4 (signed)
    UIADD3 UR30, UPT, UPT, UR0, -0x2, URZ               // max_free_lm = n_steps - 2 (signed)
    BRA.U xl_tq_dequeue                                 // enter unified TaskDesc dequeue

    // ---- W12 Task Dispatch & Bounded Cluster-Safe Ring Recycle (layer_free / lm_free) ----
    xl_w12_dispatch:
    UMOV UR32, UR47                                     // Save td.kind before restoring B[3] desc hi
    UMOV UR47, 0x4008                                   // Restore permanent B[3] SMEM desc hi = 0x4008
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x7, UPT          // UP0 = KIND_DONE
    UISETP.EQ.U32.AND UP1, UPT, UR32, 0x6, UPT          // UP1 = KIND_STEP_END
    UPLOP3.LUT UP2, UPT, UP0, UP1, UPT, 0xfc, 0x0       // UP2 = DONE || STEP_END
    UISETP.EQ.U32.AND UP3, UPT, UR32, 0x5, UPT          // UP3 = KIND_LM
    UIMAD UR34, UR52, UR4, UR48                         // cur_epoch = step * n_layers + layer
    UMOV UR35, UR52                                     // target_lm = step
    @UP2 UIADD3 UR35, UPT, UPT, UR52, 0x1, URZ          // STEP_END/DONE: target_lm = step + 1
    @UP2 UIMAD UR34, UR35, UR4, URZ                     // STEP_END/DONE: target_ep = target_lm * n_layers
    // Predicated 2-pass ring recycle (cluster-safe via Rank-0 UR58, bounded by signed max_free_ep/lm!)
    xl_w12_free_layer_loop:
    UIADD3 UR36, UPT, UPT, UR27, 0x1, URZ               // next_ep = done_epoch + 1
    UISETP.LT.AND UP4, UPT, UR36, UR34, UPT             // next_ep < target_ep?
    UISETP.LT.AND UP4, UPT, UR36, UR29, UP4             // && next_ep < max_free_ep?
    BRA.U !UP4, xl_w12_free_lm_loop                     // no more layer slots ready to free
    UMOV UR27, UR36                                     // advance done_epoch = next_ep
    ULOP3.LUT UR56, UR36, 0x3, URZ, 0xc0, !UPT          // slot = next_ep & 3
    LDS R32, [UR16+0xa74]                               // my_rank (>= 70 has no DN tasks!)
    R2UR UR37, R32                                      // uniform my_rank
    UISETP.GE.U32.AND UP6, UPT, UR37, 0x46, UPT         // SM >= 70 waits W15 act_full[b][8]
    BRA.U !UP6, xl_w12_free_do                          // SM < 70 skips act_full[b][8] wait
    USHF.R.U32.HI UR37, URZ, 0x2, UR36                  // lap = next_ep >> 2
    USHF.L.U32 UR37, UR37, 0x1f, URZ                    // shift lap bit to MSB
    MOV R32, UR37                                       // phase bit for TRYWAIT
    UIMAD UR37, UR56, 0x48, UR16                        // SMEM + slot * 0x48 (&act_full[b])
    xl_w12_wait_f8:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR37+0x1c8], R32  // poll act_full[b][8] (DOWN_B1)
    @!P0 BRA.U.ANY xl_w12_wait_f8                       // spin until W15 writes DOWN_B1
    xl_w12_free_do:
    ULEA UR56, UR56, UR58, 0x3                          // Rank-0 SMEM + slot * 8
    UIADD3 UR56, UPT, UPT, UR56, 0x128, URZ             // Rank-0 &layer_free[slot] (mbar 37..40)
    UTCBAR [UR56], URZ                                  // async release layer_free[slot]
    BRA.U xl_w12_free_layer_loop                        // check next completed layer epoch
    xl_w12_free_lm_loop:
    UIADD3 UR36, UPT, UPT, UR28, 0x1, URZ               // next_lm = done_lm_step + 1
    UISETP.LT.AND UP4, UPT, UR36, UR35, UPT             // next_lm < target_lm?
    UISETP.LT.AND UP4, UPT, UR36, UR30, UP4             // && next_lm < max_free_lm?
    @UP4 UMOV UR28, UR36                                // advance done_lm_step = next_lm
    @UP4 ULOP3.LUT UR56, UR36, 0x1, URZ, 0xc0, !UPT     // lm_slot = next_lm & 1
    @UP4 ULEA UR56, UR56, UR58, 0x3                     // Rank-0 SMEM + lm_slot * 8
    @UP4 UIADD3 UR56, UPT, UPT, UR56, 0x168, URZ        // Rank-0 &lm_free[slot] (mbar 45..46)
    @UP4 UTCBAR [UR56], URZ                             // async release lm_free[lm_slot]
    BRA.U UP4, xl_w12_free_lm_loop                      // check next completed LM step
    BRA.U UP0, xl_teardown                              // KIND_DONE -> CTA teardown
    BRA.U UP1, xl_tq_dequeue                            // STEP_END
    UISETP.EQ.U32.AND UP4, UPT, UR32, 0x1, UPT          // KIND_ATTN (after safe layer_free!)
    BRA.U UP4, xl_tq_dequeue                            // KIND_ATTN -> next TaskDesc
    // Compute ring base, mbar base, parity, and seen_mask update for layer (UP3=0) vs LM (UP3=1)
    UISETP.NE.U32.AND UP4, UPT, UR34, UR25, !UP3        // new layer epoch?
    @UP4 UMOV UR25, UR34                                // record new layer act_seen_epoch
    @UP4 UMOV UR14, URZ                                 // reset 9-bit layer act_seen_mask
    UISETP.NE.U32.AND UP4, UPT, UR52, UR26, UP3         // new LM step?
    @UP4 UMOV UR26, UR52                                // record new lm_seen_step
    @UP4 UMOV UR15, URZ                                 // reset 2-bit LM act_seen_mask
    // Table-driven W12 kind config: {UR60=cid_base, UR61=k_mask, UR62=xor_side, UR63=is_832_xor}
    ULEA UR36, UR24, UR32, 0x3                          // side * 8 + kind
    USHF.L.U32 UR36, UR36, 0x4, URZ                     // * 16 B
    LDCU.128 UR60, c[0x3][UR36+0x0b00]                  // load w12_kind_cfg[side][kind]
    // Layer ring slot & phase vs LM ring slot & phase
    ULOP3.LUT UR36, UR34, 0x3, URZ, 0xc0, !UPT          // b_layer = epoch & 3
    USHF.R.U32.HI UR37, URZ, 0x2, UR34                  // lap_layer = epoch >> 2
    USHF.L.U32 UR37, UR37, 0x1f, URZ                    // shift lap_layer bit to MSB
    UIMAD UR35, UR36, 0x48, UR16                        // SMEM + b_layer * 0x48
    UIADD3 UR35, UPT, UPT, UR35, 0x188, URZ             // UR35 = &act_full[b_layer][0] (mbar 49 + b*9)
    USHF.L.U32 UR38, UR36, 0xa, URZ                     // b_layer * 0x4000 >> 4
    UIADD3 UR38, UPT, UPT, UR38, 0x100, URZ             // layer_ring[b_layer] desc_off (0x1000+b*0x4000 >> 4)
    @UP3 ULOP3.LUT UR36, UR52, 0x1, URZ, 0xc0, !UPT     // b_lm = step & 1
    @UP3 USHF.R.U32.HI UR37, URZ, 0x1, UR52             // lap_lm = step >> 1
    @UP3 USHF.L.U32 UR37, UR37, 0x1f, URZ               // shift lap_lm bit to MSB
    @UP3 USHF.L.U32 UR35, UR36, 0x4, URZ                // b_lm * 16 B (2 mbars/LM slot)
    @UP3 UIADD3 UR35, UPT, UPT, UR35, UR16, URZ         // SMEM + b_lm * 16
    @UP3 UIADD3 UR35, UPT, UPT, UR35, 0x2a8, URZ        // UR35 = &act_lm_full[b_lm][0] (mbar 85 + b*2)
    @UP3 USHF.L.U32 UR38, UR36, 0x8, URZ                // b_lm * 0x1000 >> 4
    @UP3 UIADD3 UR38, UPT, UPT, UR38, 0x1100, URZ       // lm_ring[b_lm] desc_off (0x11000+b*0x1000 >> 4)
    UIADD3 UR38, UPT, UPT, UR38, 0x80040, URZ           // full SMEM gdesc lo base (0x80040 + off)
    MOV R33, UR37                                       // act_full phase bit
    UMOV UR31, UR50                                     // stages_in_task (2 or 4)
    UMOV UR39, URZ                                      // c = 0

    // ---- W12 Per-Stage tcgen05 MMA Loop (100% Uniform UR, 6 / 6.5 Waves) ----
    xl_w12_stage_loop:
    // Zero-stall table-driven mapping: m, cid, is_832 (bit 0 only so DOWN c=2 maps to 832!).
    ULOP3.LUT UR36, UR39, UR61, URZ, 0xc0, !UPT         // UR36 = m = c & k_mask
    ULOP3.LUT UR53, UR36, UR62, URZ, 0x3c, !UPT         // m ^ xor_side
    UIADD3 UR53, UPT, UPT, UR53, UR60, URZ              // UR53 = cid = cid_base + (m ^ xor_side)
    USHF.L.U32 UR32, UR53, 0x2, URZ                     // cid * 4 (hoisted into dead UR32 -> hides LDCU!)
    ULOP3.LUT UR37, UR36, UR63, URZ, 0x3c, !UPT         // m ^ is_832_xor
    ULOP3.LUT UP2, URZ, UR37, 0x1, URZ, 0xc0, !UPT      // UP2 = !is_832
    UISETP.EQ.U32.AND UP4, UPT, UR36, URZ, UPT          // UP4 = wait d_empty (m == 0)
    UISETP.NE.U32.AND UP5, UPT, UR36, URZ, UPT          // UP5 = accum D (m != 0)
    UISETP.EQ.U32.AND UP1, UPT, UR36, UR61, UPT         // UP1 = commit d_full (m == k_mask)
    LDCU UR36, c[0x3][UR32+0x890]                       // cid_desc_off[cid]
    UBMSK UR37, UR53, 0x1                               // 1 << cid
    USEL UR40, UR15, UR14, UP3                          // seen_mask
    ULOP3.LUT UP6, URZ, UR40, UR37, URZ, 0xc0, !UPT     // UP6 = already seen?
    ULOP3.LUT UR40, UR40, UR37, URZ, 0xfc, !UPT         // seen_mask | (1 << cid)
    @!UP3 UMOV UR14, UR40                               // update layer act_seen_mask
    @UP3  UMOV UR15, UR40                               // update LM act_seen_mask
    ULEA UR53, UR53, UR35, 0x3                          // &act_full[b][cid]
    UIADD3 UR40, UPT, UPT, UR38, UR36, URZ              // B[0] gdesc lo
    ULEA UR52, UR22, 0x1c0, 0x4                         // D TMEM col = 448 + d_slot * 16
    UIMAD UR48, UR20, 0x38, URZ                         // A TMEM col = a_slot * 56
    ULEA UR56, UR20, UR16, 0x3                          // &a_full (+0x00), &a_empty (+0x40)
    ULEA UR33, UR22, UR16, 0x3                          // &d_full (+0x80), &d_empty (+0xa0)
    USHF.L.U32 UR36, UR23, 0x1f, URZ                    // shift d_lap bit to MSB
    MOV R32, UR36                                       // d_empty phase
    USHF.L.U32 UR36, UR21, 0x1f, URZ                    // shift a_lap bit to MSB
    MOV R34, UR36                                       // a_full phase
    UIADD3 UR42, UPT, UPT, UR40, 0x10, URZ              // B[1] SMEM desc lo (+256 B)
    UIADD3 UR44, UPT, UPT, UR40, 0x20, URZ              // B[2] SMEM desc lo (+512 B)
    UIADD3 UR46, UPT, UPT, UR40, 0x30, URZ              // B[3] SMEM desc lo (+768 B)
    UIADD3 UR49, UPT, UPT, UR48, 0x8, URZ               // A[1] TMEM col (+8)
    UIADD3 UR50, UPT, UPT, UR48, 0x10, URZ              // A[2] TMEM col (+16)
    UIADD3 UR51, UPT, UPT, UR48, 0x18, URZ              // A[3] TMEM col (+24)
    BRA.U !UP4, xl_w12_d_ok                             // mid-tile skips d_empty wait
    xl_w12_wait_de:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR33+0xa0], R32  // poll d_empty[d_slot]
    @!P0 BRA.U.ANY xl_w12_wait_de                       // spin until W8..11 drains D-slot
    xl_w12_d_ok:
    xl_w12_wait_af:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR56], R34      // poll a_full[a_slot]
    @!P0 BRA.U.ANY xl_w12_wait_af                       // spin until W0..7 finishes STTM
    BRA.U !UP6, xl_w12_wait_act_cold                    // 95%+ seen_mask hit falls straight into UTCHMMA!
    xl_w12_act_ready:
    // Burst 0 (4 full waves) fires IMMEDIATELY after waits with ZERO filler!
    UTCHMMA tmem[UR48], gdesc[UR40], tmem[UR52], tmem[UR54], idesc[UR55], UP5  // Burst0 wave0 (clear/accum via UP5)
    UTCHMMA tmem[UR49], gdesc[UR42], tmem[UR52], tmem[UR54], idesc[UR55], UPT  // Burst0 wave1 (accum D)
    UTCHMMA tmem[UR50], gdesc[UR44], tmem[UR52], tmem[UR54], idesc[UR55], UPT  // Burst0 wave2 (accum D)
    UTCHMMA tmem[UR51], gdesc[UR46], tmem[UR52], tmem[UR54], idesc[UR55], UPT  // Burst0 wave3 (accum D)
    UIADD3 UR48, UPT, UPT, UR48, 0x20, URZ              // A[4] TMEM col (+32)
    UIADD3 UR49, UPT, UPT, UR49, 0x20, URZ              // A[5] TMEM col (+40)
    UIADD3 UR50, UPT, UPT, UR50, 0x20, URZ              // A[6] hoisted before Burst 1!
    UIADD3 UR40, UPT, UPT, UR40, 0x40, URZ              // B[4] SMEM desc lo (+1024 B)
    UIADD3 UR42, UPT, UPT, UR42, 0x40, URZ              // B[5] SMEM desc lo (+1280 B)
    UIADD3 UR44, UPT, UPT, UR44, 0x40, URZ              // B[6] hoisted before Burst 1!
    UIADD3 UR56, UPT, UPT, UR56, 0x40, URZ              // &a_empty[a_slot] hoisted before Burst 1!
    UTCHMMA tmem[UR48], gdesc[UR40], tmem[UR52], tmem[UR54], idesc[UR55], UPT  // Burst1 wave4 (accum D)
    UTCHMMA tmem[UR49], gdesc[UR42], tmem[UR52], tmem[UR54], idesc[UR55], UPT  // Burst1 wave5 (accum D)
    BRA.U UP2, xl_w12_mma_done                          // !is_832 -> 6 waves done!
    UTCHMMA tmem[UR50], gdesc[UR44], tmem[UR52], tmem[UR54], idesc[UR55], UPT  // Burst1 wave6 half (832 cols only)
    xl_w12_mma_done:
    UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ               // ++a_slot
    @UP1 UIADD3 UR22, UPT, UPT, UR22, 0x1, URZ          // ++d_slot on sub-tile end
    UIADD3 UR39, UPT, UPT, UR39, 0x1, URZ               // ++c (stage index in task)
    UISETP.EQ.U32.AND UP4, UPT, UR20, 0x8, UPT          // a_slot wrapped to 8?
    UISETP.EQ.U32.AND UP6, UPT, UR22, 0x4, UP1          // d_slot wrapped to 4 on sub_end?
    UISETP.LT.U32.AND UP0, UPT, UR39, UR31, UPT         // more stages (c < stages_in_task)?
    UTCBAR [UR56], URZ                                  // commit a_empty[a_slot] to W0..7
    ULOP3.LUT UR20, UR20, 0x7, URZ, 0xc0, !UPT          // a_slot &= 7
    @UP1 ULOP3.LUT UR22, UR22, 0x3, URZ, 0xc0, !UPT     // d_slot &= 3
    @UP1 UIADD3 UR56, UPT, UPT, UR33, 0x80, URZ         // &d_full[d_slot] (+0x80)
    @UP4 UIADD3 UR21, UPT, UPT, UR21, 0x1, URZ          // ++a_lap on a_slot wrap
    @UP6 UIADD3 UR23, UPT, UPT, UR23, 0x1, URZ          // ++d_lap on d_slot wrap
    @UP1 UTCBAR [UR56], URZ                             // commit d_full[d_slot] to W8..11
    BRA.U UP0, xl_w12_stage_loop                        // loop next stage c
    BRA.U xl_tq_dequeue                                 // task done -> dequeue next

    // ---- W12 Cold Out-of-Line act_full Wait (Seen-Mask Miss Path) ----
    xl_w12_wait_act_cold:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR53], R33      // Cold out-of-line poll act_full[cid]
    @!P0 BRA.U.ANY xl_w12_wait_act_cold                 // spin until W15 chunk arrives
    BRA.U xl_w12_act_ready                              // re-enter Burst0 UTCHMMA

    // =================================================================================================================
    // ENGINE 3: [W13] Unified Weight + KV 2D TMA L2 Prefetcher
    //   Weights: 2 KiB sink -> 32 KiB L2 256B-promotion. KV (pos>=128): 8 KiB K + 8 KiB V -> +0x15800 sink.
    // =================================================================================================================
    xl_eng_w13:
    LDCU UR18, c[0x0][0x5f4]                            // pf_window_units
    UISETP.EQ.U32.AND UP0, UPT, UR18, URZ, UPT          // pf_window_units == 0 -> park W13 at BAR.SYNC!
    BRA.U UP0, xl_teardown                              // pf_window==0 -> park W13
    LDCU.64 UR56, c[0x0][0x348]                         // &mw0
    UISETP.NE.U32.AND UP0, UPT, UR24, URZ, UPT          // UP0 = (side == 1)
    UIMAD.WIDE.U32 UR56, UR24, 0x80, UR56               // &mw[side] = &mw0 + side * 0x80
    UIADD3.64 UR44, UPT, UPT, UR56, 0x100, URZ          // &mkv[side] = &mw[side] + 0x100
    USEL UR43, UR2, UR1, UP0                            // units_d_own (total weight units/step)
    // Enable KV L2 prefetch for max_cur_pos >= 128; O(1) per-slot step/layer cursors (R21, R28, R29, R31).
    LDCU UR50, c[0x0][0x5ec]                            // UR50 = pos (persistent in W13 for future-KV skip)
    UIADD3 UR36, UPT, UPT, UR50, UR0, URZ               // pos + n_steps
    UIADD3 UR36, UPT, UPT, UR36, -0x1, URZ              // max_cur_pos = pos + n_steps - 1
    UISETP.GT.U32.AND UP0, UPT, UR36, UR3, UPT          // > max_ctx?
    @UP0 UMOV UR36, UR3                                 // clamp max_cur_pos <= max_ctx
    UISETP.GE.U32.AND UP1, UPT, UR36, 0x80, UPT         // max_cur_pos >= 128 -> enable KV L2 prefetch!
    UIADD3 UR36, UPT, UPT, UR36, 0x3f, URZ              // round up to 64-tok KV blocks
    USHF.R.U32.HI UR36, URZ, 0x6, UR36                  // kv_blks64
    UIMAD UR37, UR7, UR36, URZ                          // UR37 = kv_u_layer = n_h_loc * kv_blks64
    @!UP1 UMOV UR37, URZ                                // max_cur_pos < 128: W13 flat fast path!
    USHF.R.U32.HI UR38, URZ, 0x1, UR37                  // 16 KiB KV = 0.5x 32 KiB weight unit
    UISETP.EQ.U32.AND UP0, UPT, UR18, 0x1, UPT          // XL-7: pfw==1 -> LM-only mode!
    @!UP0 UIADD3 UR18, UPT, UPT, UR18, UR38, URZ        // Compensate pf_window for kv_u_layer/2
    UISETP.EQ.U32.AND UP0, UPT, UR24, URZ, UPT          // UP0 = (side == 0)
    UMOV UR39, 0x2b5                                    // D1 base w_u_layer = 693 (exact 693.75!)
    @UP0 UMOV UR39, 0x2c8                               // D0 base w_u_layer = 712 (exact 712.5!)
    UMOV UR42, 0x8214                                   // D1 exact 48L = 33,300 units
    @UP0 UMOV UR42, 0x8598                              // D0 exact 48L = 34,200 units
    UIADD3 UR40, UPT, UPT, UR39, UR37, URZ              // UR40 = l0 u_layer = base_w + kv_u_layer
    UIMAD UR41, UR4, UR37, UR42                         // UR41 = exact layer_units_tot = w_tot + 48*kv_u
    UIADD3 UR43, UPT, UPT, UR43, -UR42, URZ             // UR43 = w_lm_units = units_d_own - w_layer_tot
    UIADD3 UR19, UPT, UPT, UR41, UR43, URZ              // UR19 = units_per_step = layer_units_tot + w_lm_units
    UIMAD UR20, UR0, UR19, URZ                          // UR20 = total_units_all = n_steps * units_per_step
    UMOV UR12, UR19                                     // cons_step_end = units_per_step (O(1) wrap)
    UMOV UR15, 0x500                                    // lm_pf_win = max(pf_window_units, 1280) for LM
    UISETP.GT.U32.AND UP0, UPT, UR18, UR15, UPT         // pf_window > 1280?
    @UP0 UMOV UR15, UR18                                // lm_pf_win = max(pf_win, 1280)
    // skip_lead = min(pf_window_units >> 1, 256)
    USHF.R.U32.HI UR21, URZ, 0x1, UR18                  // pf_window >> 1
    UISETP.LT.U32.AND UP0, UPT, UR21, 0x100, UPT        // pf_window>>1 < 256?
    USEL UR21, UR21, 0x100, UP0                         // skip_lead = min(pf_win>>1, 256)
    UISETP.EQ.U32.AND UP0, UPT, UR18, 0x1, UPT          // XL-7: pfw==1 LM-only mode?
    @UP0 UMOV UR21, 0x140                               // XL-7: jump +320 straight to LM start!
    // start_lead = min(192, pf_window_units >> 2)
    USHF.R.U32.HI UR46, URZ, 0x2, UR18                  // pf_window >> 2
    MOV R26, UR46                                       // stage pf_win >> 2 for clamp
    VIMNMX.U32 R26, PT, PT, R26, 0xc0, PT               // start_lead = min(192, pf_win>>2)
    UMOV UR22, URZ                                      // busy mask
    UMOV UR23, URZ                                      // parity mask
    UMOV UR59, URZ                                      // finished mask
    UMOV UR54, URZ                                      // TMA X = 0
    MOV R22, 0x800                                      // weight tx_bytes = 2048 B
    MOV R30, 0x4000                                     // KV tx_bytes = 16384 B (2 x 8 KiB)
    MOV R23, 0x8                                        // ticket batch = 8
    @P4 ATOMG.E.MAX.STRONG.GPU PT, RZ, [RZ.U32+UR10], R26  // fast-forward unit_tickets >= lead
    @P4 ATOMG.E.ADD.STRONG.GPU PT, R25, [RZ.U32+UR10], R23  // claim initial batch of 8 tickets
    @P4 R2UR UR26, R25                                  // broadcast batch base ticket
    UIADD3 UR27, UPT, UPT, UR26, 0x8, URZ               // batch_end = base + 8
    IADD3 R20, R17, UR26, RZ                            // my_ticket[lane] = base + lane
    MOV R21, UR19                                       // my_slot_end[lane] = units_per_step
    MOV R28, RZ                                         // my_l[lane] = 0
    MOV R29, UR40                                       // my_l_end[lane] = u_layer
    MOV R31, RZ                                         // my_step[lane] = 0
    UIADD3 UR26, UPT, UPT, UR26, 0x3, URZ               // next unclaimed = base + 3 (lanes 0..2)

    // ---- W13 Main Prefetch Sweep: Window Limit, LM Horizon Ramp & 3-Slot Dispatch ----
    xl_w13_sweep:
    ULOP3.LUT UP0, URZ, UR59, 0x7, UR22, 0xbe, !UPT     // any slot unfinished or busy?
    BRA.U !UP0, xl_teardown                             // all steps & slots done -> teardown
    UPLOP3.LUT UP1, UPT, UPT, UPT, UPT, 0x0, 0x0        // moved = false (idle detection)
    UMOV UR28, URZ                                      // slot s = 0
    @P4 LDG.E.STRONG.GPU R24, [RZ.U32+UR10+0x80]        // consumed_256B
    @P4 R2UR UR29, R24                                  // broadcast consumed_256B
    USHF.R.U32.HI UR29, URZ, 0x7, UR29                  // consumed_units = consumed_256B >> 7
    UIADD3 UR30, UPT, UPT, UR29, UR18, URZ              // limit = consumed + pf_window
    UISETP.EQ.U32.AND UP2, UPT, UR18, 0x1, UPT          // XL-7: LM-only stays dormant on 48L!
    @UP2 UMOV UR30, URZ                                 // limit = 0 on 48L; LM horizon wakes UR30!
    xl_w13_cons_wrap:
    UISETP.GE.U32.AND UP0, UPT, UR29, UR12, UPT         // O(1) consumed step wrap (0 iters 99.9%)
    @UP0 UIADD3 UR12, UPT, UPT, UR12, UR19, URZ         // cons_step_end += units_per_step
    BRA.U UP0, xl_w13_cons_wrap                         // keep cons_step_end > consumed
    UIADD3 UR13, UPT, UPT, UR29, -UR12, UR19            // cons_loc = consumed % units_per_step
    UIADD3 UR14, UPT, UPT, UR13, UR18, URZ              // cons_loc + pf_win
    UIADD3 UR14, UPT, UPT, UR14, 0x140, URZ             // + 320 units (ramp LM in late L47!)
    UISETP.GE.U32.AND UP0, UPT, UR14, UR41, UPT         // horizon reached LM (>= layer_units_tot)?
    UIADD3 UR14, UPT, UPT, UR29, UR15, URZ              // lm_limit = consumed + max(pf_win, 1280)
    UISETP.GT.U32.AND UP2, UPT, UR14, UR12, UPT         // cap at cons_step_end (protect next step L0)
    @UP2 UMOV UR14, UR12                                // clamp lm_limit <= cons_step_end
    UISETP.GT.U32.AND UP2, UPT, UR14, UR30, UP0         // apply only if UP0 && lm_limit > normal limit
    @UP2 UMOV UR30, UR14                                // raise limit for LM prefetch ramp
    UIADD3 UR38, UPT, UPT, UR29, 0x40, URZ              // stale_thr = consumed + 64
    xl_w13_slot_loop:
    UBMSK UR32, UR28, 0x1                               // bit = 1 << slot
    ULOP3.LUT UP0, URZ, UR22, UR32, URZ, 0xc0, !UPT     // slot currently busy?
    ULEA UR53, UR28, UR16, 0x3                          // SMEM + slot * 8
    UIADD3 UR53, UPT, UPT, UR53, 0x100, URZ             // &pf_full[s] (mbar 32..34)
    USHF.R.U32.HI UR33, URZ, UR28, UR23                 // extract slot parity bit
    USHF.L.U32 UR33, UR33, 0x1f, URZ                    // shift parity bit to MSB
    MOV R25, UR33                                       // phase bit for PHASECHK
    BRA.U !UP0, xl_w13_try_issue                        // slot idle -> try issuing ticket
    SYNCS.PHASECHK.TRANS64 P0, [UR53], R25              // poll pf_full[s] TMA completion
    @!P0 BRA.U.ANY xl_w13_next_slot                     // still in flight -> check next slot
    ULOP3.LUT UR22, UR22, UR32, URZ, 0x3c, !UPT         // clear slot busy bit
    ULOP3.LUT UR23, UR23, UR32, URZ, 0x3c, !UPT         // flip slot parity bit
    UPLOP3.LUT UP1, UPT, UPT, UPT, UPT, 0xff, 0x0       // moved = true
    xl_w13_try_issue:
    ISETP.EQ.U32.AND P3, PT, R17, UR28, PT              // P3 = (lane == slot s)
    ULOP3.LUT UP2, URZ, UR59, UR32, URZ, 0xc0, !UPT     // slot already finished all work?
    @P3 R2UR UR33, R20                                  // u = my_ticket[s]
    @P3 R2UR UR34, R21                                  // s_end = my_slot_end[s]
    @P3 R2UR UR49, R31                                  // s_step = my_step[s]
    UISETP.GE.U32.AND UP0, UPT, UR33, UR20, UPT         // ticket >= total_units_all?
    @UP0 ULOP3.LUT UR59, UR59, UR32, URZ, 0xfc, !UPT    // mark slot finished
    UISETP.GE.U32.OR  UP0, UPT, UR33, UR30, UP0         // or ticket >= pf window limit?
    UPLOP3.LUT UP0, UPT, UP0, UP2, UPT, 0xfc, 0x0       // or already marked finished?
    UISETP.LT.U32.AND UP2, UPT, UR33, UR38, UPT         // ticket < stale_thr (consumed+64)?
    BRA.U UP0, xl_w13_next_slot                         // defer slot until window advances
    BRA.U UP2, xl_w13_stale_ff                          // skip stale tickets via ATOMG.MAX
    // O(1) per-slot step wrap (0 iters 99.9%)
    xl_w13_mod:
    UISETP.GE.U32.AND UP0, UPT, UR33, UR34, UPT         // u >= s_end (crossed step bound)?
    @UP0 UIADD3 UR34, UPT, UPT, UR34, UR19, URZ         // s_end += units_per_step
    @UP0 UIADD3 UR49, UPT, UPT, UR49, 0x1, URZ          // ++s_step on step wrap
    BRA.U UP0, xl_w13_mod                               // repeat if multi-step jump
    UIADD3 UR35, UPT, UPT, UR33, -UR34, UR19            // u_loc = u - (s_end - units_per_step)
    // Short-ctx (kv_u_layer == 0): u_loc IS the flat weight stage directly!
    UISETP.EQ.U32.AND UP0, UPT, UR37, URZ, UPT          // kv_u_layer == 0 (short ctx)?
    BRA.U UP0, xl_w13_issue_w                           // u_loc is flat weight stage
    UISETP.GE.U32.AND UP0, UPT, UR35, UR41, UPT         // u_loc >= layer_units_tot (LM)?
    BRA.U !UP0, xl_w13_layer_unit                       // u_loc is inside 48 layers
    UIADD3 UR35, UPT, UPT, UR35, -UR41, URZ             // LM local unit offset
    UIADD3 UR35, UPT, UPT, UR35, UR42, URZ              // stage = w_layer_tot + (u_loc - layer_units_tot)
    BRA.U xl_w13_issue_w                                // issue LM weight TMA

    // ---- W13 Layer Unit Resolver: Per-Die Stage/KV Mapping (O(1) Step/Layer Cursors) ----
    xl_w13_layer_unit:
    @P3 R2UR UR46, R28                                  // l = my_l[s]
    @P3 R2UR UR47, R29                                  // l_end = my_l_end[s]
    UISETP.EQ.U32.AND UP2, UPT, UR24, URZ, UPT          // UP2 = (side == 0)
    @UP2 ULOP3.LUT UR48, UR46, 0x1, URZ, 0xc0, !UPT     // D0: extra = l & 1
    @!UP2 ULOP3.LUT UR48, UR46, 0x3, URZ, 0xc0, !UPT    // D1: l & 3
    UISETP.NE.U32.AND UP0, UPT, UR48, URZ, !UP2         // D1: (l & 3) != 0?
    @!UP2 UMOV UR48, URZ                                // D1 default extra = 0
    @UP0 UMOV UR48, 0x1                                 // D1: extra = ((l & 3) != 0)
    UIADD3 UR48, UPT, UPT, UR48, UR40, URZ              // u_cur = l0_u + extra
    UIADD3 UR48, UPT, UPT, UR47, -UR48, URZ             // l_start = l_end - u_cur
    UISETP.LT.U32.AND UP0, UPT, UR35, UR48, UPT         // step wrapped?
    @UP0 UMOV UR46, URZ                                 // reset layer cursor l = 0
    @UP0 UMOV UR47, UR40                                // reset l_end = l0 u_layer
    xl_w13_div_l:
    UISETP.GE.U32.AND UP0, UPT, UR35, UR47, UPT         // u_loc >= l_end?
    BRA.U !UP0, xl_w13_div_l_done                       // found layer l
    UIADD3 UR46, UPT, UPT, UR46, 0x1, URZ               // ++l
    @UP2 ULOP3.LUT UR48, UR46, 0x1, URZ, 0xc0, !UPT     // D0: extra = l & 1
    @!UP2 ULOP3.LUT UR48, UR46, 0x3, URZ, 0xc0, !UPT    // D1: l & 3
    UISETP.NE.U32.AND UP0, UPT, UR48, URZ, !UP2         // D1: (l & 3) != 0?
    @!UP2 UMOV UR48, URZ                                // D1 default extra = 0
    @UP0 UMOV UR48, 0x1                                 // D1 extra = 1
    UIADD3 UR48, UPT, UPT, UR48, UR40, URZ              // u_cur = l0_u + extra
    UIADD3 UR47, UPT, UPT, UR47, UR48, URZ              // l_end += u_cur
    BRA.U xl_w13_div_l                                  // advance to next layer
    xl_w13_div_l_done:
    @P3 MOV R28, UR46                                   // persist my_l[s]
    @P3 MOV R29, UR47                                   // persist my_l_end[s]
    @UP2 ULOP3.LUT UR48, UR46, 0x1, URZ, 0xc0, !UPT     // D0: extra = l & 1
    @!UP2 ULOP3.LUT UR48, UR46, 0x3, URZ, 0xc0, !UPT    // D1: l & 3
    UISETP.NE.U32.AND UP0, UPT, UR48, URZ, !UP2         // D1: (l & 3) != 0?
    @!UP2 UMOV UR48, URZ                                // D1 default extra = 0
    @UP0 UMOV UR48, 0x1                                 // D1 extra = 1
    UIADD3 UR48, UPT, UPT, UR48, UR40, URZ              // u_cur
    UIADD3 UR35, UPT, UPT, UR35, -UR47, UR48            // rem = u_loc - (l_end - u_cur)
    UISETP.LT.U32.AND UP0, UPT, UR35, UR37, UPT         // rem < kv_u_layer?
    BRA.U UP0, xl_w13_issue_kv                          // dispatch KV block L2 TMA
    UIADD3 UR35, UPT, UPT, UR35, -UR37, URZ             // rem - kv_u_layer
    @UP2 UIMAD UR48, UR46, 0x591, URZ                   // D0: l * 1425
    @UP2 USHF.R.U32.HI UR48, URZ, 0x1, UR48             // >> 1
    @!UP2 UIMAD UR48, UR46, 0xad7, URZ                  // D1: l * 2775
    @!UP2 USHF.R.U32.HI UR48, URZ, 0x2, UR48            // >> 2
    UIADD3 UR35, UPT, UPT, UR48, UR35, URZ              // exact weight stage!

    // ---- W13 Issue Weight (2 KiB Sink -> 32 KiB L2) & Claim Next Ticket Batch ----
    xl_w13_issue_w:
    USHF.L.U32 UR55, UR35, 0x7, URZ                     // TMA Y coord = stage * 128 rows
    ULEA UR52, UR28, UR16, 0xb                          // SMEM + slot * 2048 B
    UIADD3 UR52, UPT, UPT, UR52, 0x13000, URZ           // &pf_sink[s]
    @P4 SYNCS.ARRIVE.TRANS64 RZ, [UR53], R22            // expect_tx = 2048 B on pf_full[s]
    UTMALDG.2D [UR52], [UR56]                           // 2 KiB sink pulls 32 KiB stage to L2
    xl_w13_after_issue:
    ULOP3.LUT UR22, UR22, UR32, URZ, 0xfc, !UPT         // set slot busy bit
    @P3 MOV R21, UR34                                   // save slot s_end (issue only!)
    @P3 MOV R31, UR49                                   // save slot s_step (issue only!)
    UPLOP3.LUT UP1, UPT, UPT, UPT, UPT, 0xff, 0x0       // moved = true
    xl_w13_claim:
    UISETP.EQ.U32.AND UP0, UPT, UR26, UR27, UPT         // local ticket batch exhausted?
    BRA.U !UP0, xl_w13_pop                              // pop next from local batch
    @P4 ATOMG.E.ADD.STRONG.GPU PT, R25, [RZ.U32+UR10], R23  // claim next batch of 8 tickets
    @P4 R2UR UR26, R25                                  // broadcast new batch base
    UIADD3 UR27, UPT, UPT, UR26, 0x8, URZ               // batch_end = base + 8
    xl_w13_pop:
    @P3 MOV R20, UR26                                   // assign new ticket to lane s
    UIADD3 UR26, UPT, UPT, UR26, 0x1, URZ               // ++batch_cur
    xl_w13_next_slot:
    UIADD3 UR28, UPT, UPT, UR28, 0x1, URZ               // ++s (slot 0..2)
    UISETP.LT.U32.AND UP0, UPT, UR28, 0x3, UPT          // more slots in sweep (s < 3)?
    BRA.U UP0, xl_w13_slot_loop                         // check next slot
    BRA.U UP1, xl_w13_sweep                             // if moved, sweep immediately
    LDG.E.STRONG.GPU R24, [RZ.U32+UR10+0x100]           // all_done
    ISETP.NE.U32.AND P0, PT, R24, RZ, PT                // all_done != 0?
    VOTEU.ANY UP0, P0                                   // uniform all_done flag
    @UP0 UMOV UR59, 0x7                                 // mark all 3 slots finished
    BRA.U UP0, xl_w13_sweep                             // exit sweep on next check
    NANOSLEEP 0x7f                                      // idle backoff 127 ns
    BRA.U xl_w13_sweep                                  // re-poll consumed_256B & all_done

    // ---- W13 Issue KV (8 KiB K + 8 KiB V -> kv_pf_sink), Skip Future & Stale Fast-Forward ----
    xl_w13_issue_kv:
    UMOV UR47, URZ                                      // blk64 = 0
    xl_w13_div_hd:
    UISETP.GE.U32.AND UP0, UPT, UR35, UR7, UPT          // rem >= n_h_loc?
    @UP0 UIADD3 UR35, UPT, UPT, UR35, -UR7, URZ         // rem -= n_h_loc
    @UP0 UIADD3 UR47, UPT, UPT, UR47, 0x1, URZ          // ++blk64
    BRA.U UP0, xl_w13_div_hd                            // repeat divmod by n_h_loc
    UIMAD UR48, UR46, UR7, UR35                         // l * n_h_loc + hd
    USHF.L.U32 UR48, UR48, 0x1, URZ                     // plane_k
    USHF.L.U32 UR47, UR47, 0x6, URZ                     // tok0 = blk64 << 6
    UIADD3 UR51, UPT, UPT, UR50, UR49, URZ              // cur_pos = pos + s_step
    UIADD3 UR52, UPT, UPT, UR47, 0x20, URZ              // tok0 + 32 (skip <50% full future KV blocks!)
    UISETP.GT.U32.AND UP0, UPT, UR52, UR51, UPT         // tok0 + 32 > cur_pos?
    BRA.U UP0, xl_w13_skip_future_kv                    // skip <50% full future KV block
    UIMAD UR55, UR48, UR3, UR47                         // y_k = plane_k * max_ctx + tok0
    UIADD3 UR52, UPT, UPT, UR16, 0x15800, URZ           // &kv_pf_sink (8 KiB at +0x15800)
    @P4 SYNCS.ARRIVE.TRANS64 RZ, [UR53], R30            // expect_tx = 16384 B (K + V)
    UTMALDG.2D [UR52], [UR44]                           // K plane (64 tok = 8 KiB)
    UIADD3 UR55, UPT, UPT, UR55, UR3, URZ               // y_v = y_k + max_ctx
    UTMALDG.2D [UR52], [UR44]                           // V plane (64 tok = 8 KiB)
    BRA.U xl_w13_after_issue                            // mark KV slot busy & moved
    xl_w13_skip_future_kv:
    @P3 MOV R21, UR34                                   // save slot s_end
    @P3 MOV R31, UR49                                   // save slot s_step
    UPLOP3.LUT UP1, UPT, UPT, UPT, UPT, 0xff, 0x0       // mark moved = true (leave busy bit 0!)
    BRA.U xl_w13_claim                                  // claim next ticket without TMA
    xl_w13_stale_ff:
    UIADD3 UR34, UPT, UPT, UR29, UR21, URZ              // jump_target = consumed + skip_lead
    MOV R25, UR34                                       // stage jump_target for ATOMG.MAX
    @P4 ATOMG.E.MAX.STRONG.GPU PT, RZ, [RZ.U32+UR10], R25  // fast-forward global ticket queue
    UISETP.LT.U32.AND UP0, UPT, UR26, UR34, UPT         // local batch behind jump_target?
    @UP0 UMOV UR26, UR27                                // drop stale local batch
    UPLOP3.LUT UP1, UPT, UPT, UPT, UPT, 0xff, 0x0       // moved = true
    BRA.U xl_w13_claim                                  // claim fresh ticket for slot s

    // =================================================================================================================
    // ENGINE 4 & 5: [W14] 1-Task-Ahead Scheduler & [W15] Deferred-LN Cluster-2 STAS.128 Poller
    // =================================================================================================================
    xl_eng_w14_w15:
    UISETP.EQ.U32.AND UP0, UPT, UR17, 0xf, UPT          // is warp 15 (W15 poller)?
    BRA.U UP0, xl_eng_w15                               // dispatch W15

    // ---- W14: Static Per-SM Scheduler (0 ATOMG, 0 tq_take, Wave-0 [Q, KV_w0, All-ATTN]!) ----
    UISETP.EQ.U32.AND UP0, UPT, UR24, URZ, UPT          // UP0 = (side == 0)
    UMOV UR29, 0x2d00                                   // D1 layer_tasks offset in c[0x3]
    @UP0 UMOV UR29, 0x0c00                              // D0 layer_tasks offset in c[0x3]
    UMOV UR36, 0x15ae0                                  // D1 layer bytes / 256 (88,800)
    @UP0 UMOV UR36, 0x16440                             // D0 layer bytes / 256 (91,200)
    UMOV UR27, 0x4a4                                    // D1 stages/layer = 1188
    @UP0 UMOV UR27, 0x4bc                               // D0 stages/layer = 1212
    LDCU.64 UR32, c[0x0][0x5e0]                         // {lm_off_d0_256, lm_off_d1_256}
    USEL UR32, UR32, UR33, UP0                          // UR32 = lm_off_256_own
    // XL-5: count batched LM tiles owned by this SM (<= 23 <= 32).
    UMOV UR12, URZ                                      // my_lm_cnt = 0
    UMOV UR34, UR25                                     // tile = my_rank
    xl_w14_lm_cnt:
    UISETP.LT.U32.AND UP1, UPT, UR34, UR5, UPT          // tile < lm_tiles16?
    @UP1 UIADD3 UR12, UPT, UPT, UR12, 0x1, URZ          // ++my_lm_cnt
    @UP1 UIADD3 UR34, UPT, UPT, UR34, UR6, URZ          // tile += die_sms
    BRA.U UP1, xl_w14_lm_cnt                            // count strided LM tiles owned
    UMOV UR28, 0x38                                     // D1 qkv_cnt = 56 (ns>=2)
    @UP0 UMOV UR28, 0x3d                                // D0 qkv_cnt = 61 (ns>=2)
    UIADD3 UR21, UPT, UPT, UR28, UR7, URZ               // UR21 = qkv_attn0_end (D0=74, D1=68)
    UMOV UR19, URZ                                      // tq_seq
    UMOV UR30, URZ                                      // step = 0

    // ---- W14 Outer Step Loop & Split-K Wave-0 Budget (Q, KV_w0, All-ATTN) ----
    xl_w14_step_loop:
    LDCU UR55, c[0x0][0x5ec]                            // pos
    UIADD3 UR55, UPT, UPT, UR55, UR30, URZ              // cur_pos = pos + step
    UIADD3 UR44, UPT, UPT, UR55, -0x1, URZ              // cur_pos - 1
    UISETP.EQ.U32.AND UP0, UPT, UR55, URZ, UPT          // cur_pos == 0?
    @UP0 UMOV UR44, URZ                                 // past_m1 = max(cur_pos, 1) - 1
    USHF.R.U32.HI UR55, URZ, 0x6, UR44                  // tc_m1 = past_m1 >> 6 (0..15)
    USHF.L.U32 UR55, UR55, 0x1, URZ                     // tc_m1 * 2 B LUT byte offset
    LDCU.U16 UR55, c[0x3][UR55+0x08d0]                  // (cps << 8) | n_splits
    ULOP3.LUT UR55, UR55, 0xff, URZ, 0xc0, !UPT         // UR55 = n_splits (1..3)
    // XL-1: ns==1 uses 1t Q + 2t KV @ [0x110]; ns>=2 keeps 2t Q + 3t KV @ [n_h].
    UISETP.EQ.U32.AND UP0, UPT, UR55, 0x1, UPT          // XL-1: n_splits == 1?
    UISETP.EQ.U32.AND UP1, UPT, UR24, URZ, UPT          // UP1 = (side == 0)
    USHF.L.U32 UR26, UR7, 0x1, URZ                      // ns>=2 q_cnt = 2*n_h
    UMOV UR28, 0x38                                     // D1 qkv_cnt = 56 (ns >= 2)
    @UP1 UMOV UR28, 0x3d                                // D0 qkv_cnt = 61 (ns >= 2)
    UMOV UR13, UR7                                      // ns>=2 qkv_rel_base = n_h
    @UP0 USHF.L.U32 UR26, UR7, 0x2, URZ                 // ns==1 q_cnt = 4*n_h (52/48)
    @UP0 USHF.L.U32 UR28, UR7, 0x3, URZ                 // ns==1 qkv_cnt = 8*n_h (104/96)
    @UP0 UMOV UR13, 0x110                               // ns==1 qkv_rel_base = 272
    UIMAD UR57, UR7, UR55, URZ                          // UR57 = attn_cnt = n_h * n_splits
    UIADD3 UR23, UPT, UPT, UR28, -UR26, URZ             // UR23 = kv_cnt = qkv_cnt - q_cnt
    UIADD3 UR22, UPT, UPT, UR6, -UR26, URZ              // die_sms - q_cnt
    UIADD3 UR22, UPT, UPT, UR22, -UR57, URZ             // cap = die_sms - q_cnt - attn_cnt
    UISETP.GT.U32.AND UP0, UPT, UR22, UR23, UPT         // cap > kv_cnt?
    @UP0 UMOV UR22, UR23                                // UR22 = kv_w0_cnt = min(cap, kv_cnt)
    UIADD3 UR53, UPT, UPT, UR26, UR22, URZ              // UR53 = attn_start = q_cnt + kv_w0_cnt
    UIADD3 UR54, UPT, UPT, UR53, UR57, URZ              // UR54 = attn_end = attn_start + attn_cnt
    UIADD3 UR20, UPT, UPT, UR23, -UR22, URZ             // UR20 = kv_w1_cnt = kv_cnt - kv_w0_cnt
    UMOV UR31, URZ                                      // layer = 0
    UMOV UR58, URZ                                      // state = 0 (Wave-0 [Q, KV_w0, All-ATTN])
    UMOV UR35, URZ                                      // lm_emitted = 0

    // ---- W14 State Machine: Wave-0 [Q/KV_w0/ATTN] -> KV_w1 -> O -> FC -> DN -> Batched LM ----
    xl_w14_state_loop:
    UISETP.EQ.U32.AND UP0, UPT, UR58, URZ, UPT          // state 0: [Q, KV_w0, ATTN(sp=ns-1..0)]
    BRA.U !UP0, xl_w14_chk_st1                          // not state 0 -> check state 1
    UISETP.LT.U32.AND UP0, UPT, UR25, UR26, UPT         // my_rank < q_cnt -> Q
    BRA.U !UP0, xl_w14_st0_kv0                          // not Q SM -> check KV_w0
    UIADD3 UR34, UPT, UPT, UR13, UR25, URZ              // rel_idx = qkv_base + my_rank
    UMOV UR58, 0x1                                      // next: Wave-1 KV_w1
    BRA.U xl_w14_emit_gemv                              // emit Wave-0 Q task
    xl_w14_st0_kv0:
    UISETP.LT.U32.AND UP0, UPT, UR25, UR53, UPT         // my_rank < attn_start -> KV_w0
    BRA.U !UP0, xl_w14_st0_attn                         // not KV_w0 SM -> check ATTN
    UIADD3 UR34, UPT, UPT, UR13, UR25, URZ              // rel_idx = qkv_base + my_rank
    UMOV UR58, 0x2                                      // next: Phase 1 (O)
    BRA.U xl_w14_emit_gemv                              // emit Wave-0 KV_w0 task
    xl_w14_st0_attn:
    UMOV UR58, 0x2                                      // next: Phase 1 (O)
    UISETP.LT.U32.AND UP0, UPT, UR25, UR54, UPT         // my_rank < attn_end -> ATTN
    BRA.U !UP0, xl_w14_st2                              // idle in Wave-0 -> skip to O
    UIADD3 UR56, UPT, UPT, UR25, -UR53, URZ             // a = my_rank - attn_start
    UISETP.EQ.U32.AND UP0, UPT, UR24, URZ, UPT          // D0?
    UMOV UR57, 0x88                                     // D1 table byte offset = 136
    @UP0 UMOV UR57, URZ                                 // D0 table byte offset = 0
    ULEA UR56, UR56, UR57, 0x1                          // side_off + a * 2
    LDCU.U16 UR56, c[0x3][UR56+0x5200]                  // (sp_raw << 8) | hd
    ULOP3.LUT UR57, UR56, 0xff, URZ, 0xc0, !UPT         // UR57 = hd
    USHF.R.U32.HI UR56, URZ, 0x8, UR56                  // sp_raw
    UIADD3 UR56, UPT, UPT, UR55, -UR56, URZ             // ns - sp_raw
    UIADD3 UR56, UPT, UPT, UR56, -0x1, URZ              // UR56 = sp = ns - 1 - sp_raw
    BRA.U xl_w14_emit_attn                              // emit Wave-0 ATTN task
    xl_w14_chk_st1:
    UISETP.EQ.U32.AND UP0, UPT, UR58, 0x1, UPT          // state 1: Wave-1 KV_w1 on Q SMs
    BRA.U !UP0, xl_w14_chk_st2                          // not state 1 -> check state 2
    UMOV UR58, 0x2                                      // next: Phase 1 (O)
    UISETP.LT.U32.AND UP0, UPT, UR25, UR20, UPT         // my_rank < kv_w1_cnt?
    BRA.U !UP0, xl_w14_st2                              // not KV_w1 SM -> skip to O
    UIADD3 UR34, UPT, UPT, UR53, UR25, URZ              // attn_start + my_rank
    UIADD3 UR34, UPT, UPT, UR13, UR34, URZ              // rel_idx = qkv_base + attn_start + my_rank
    BRA.U xl_w14_emit_gemv                              // emit Wave-1 KV_w1 task
    xl_w14_st2:
    UMOV UR58, 0x3                                      // next: Phase 2 (FC)
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x32, UPT         // O: my_rank < 50?
    BRA.U !UP0, xl_w14_st3                              // SM >= 50 skips O -> FC
    UIADD3 UR34, UPT, UPT, UR21, UR25, URZ              // rel_idx = qkv_attn0_end + my_rank
    BRA.U xl_w14_emit_gemv                              // emit Phase-1 O task
    xl_w14_chk_st2:
    UISETP.EQ.U32.AND UP0, UPT, UR58, 0x2, UPT          // state 2: Phase 1 (O)
    BRA.U UP0, xl_w14_st2                               // state 2 -> Phase-1 O
    UISETP.EQ.U32.AND UP0, UPT, UR58, 0x3, UPT          // state 3: Phase 2 (FC)
    BRA.U !UP0, xl_w14_chk_st4                          // not state 3 -> check state 4
    xl_w14_st3:
    UMOV UR58, 0x4                                      // next: Phase 3 (DN)
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x46, UPT         // FC: my_rank < 70?
    BRA.U !UP0, xl_w14_st5                              // SM >= 70 skips FC -> lgate
    UIADD3 UR34, UPT, UPT, UR21, 0x32, URZ              // FC base = qkv_attn0_end + 50
    UIADD3 UR34, UPT, UPT, UR34, UR25, URZ              // rel_idx = qkv_attn0_end + 50 + my_rank
    BRA.U xl_w14_emit_gemv                              // emit Phase-2 FC task
    xl_w14_chk_st4:
    UISETP.EQ.U32.AND UP0, UPT, UR58, 0x4, UPT          // state 4: Phase 3 (DN)
    BRA.U !UP0, xl_w14_chk_st5                          // not state 4 -> check state 5
    UMOV UR58, 0x5                                      // next: advance layer
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x46, UPT         // DN: my_rank < 70?
    BRA.U !UP0, xl_w14_st5                              // SM >= 70 skips DN -> lgate
    UIADD3 UR34, UPT, UPT, UR21, 0x78, URZ              // DN base = qkv_attn0_end + 120
    UIADD3 UR34, UPT, UPT, UR34, UR25, URZ              // rel_idx = qkv_attn0_end + 120 + my_rank
    BRA.U xl_w14_emit_gemv                              // emit Phase-3 DN task
    xl_w14_chk_st5:
    UISETP.EQ.U32.AND UP0, UPT, UR58, 0x5, UPT          // state 5: advance layer
    BRA.U !UP0, xl_w14_chk_st6                          // not state 5 -> check state 6
    xl_w14_st5:
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x46, UPT         // SM < 70: gate L->L+1 on act_full[ep&3][cid]
    BRA.U !UP0, xl_w14_st5_adv                          // SM >= 70 advances layer directly
    UIMAD UR44, UR30, UR4, UR31                         // ep = step * n_layers + layer
    ULOP3.LUT UR45, UR44, 0x3, URZ, 0xc0, !UPT          // b = ep & 3
    USHF.R.U32.HI UR46, URZ, 0x2, UR44                  // lap = ep >> 2
    USHF.L.U32 UR46, UR46, 0x1f, URZ                    // shift lap bit to MSB
    MOV R26, UR46                                       // phase = (lap & 1) << 31
    UIMAD UR45, UR45, 0x48, UR16                        // &act_full[b] base
    xl_w14_wait_lgate:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR45+0x1b0], R26  // poll act_full[b][5] (DOWN_B0 gate)
    @!P0 BRA.U.ANY xl_w14_wait_lgate                    // hold L+1 push until DN visible
    xl_w14_st5_adv:
    UIADD3 UR31, UPT, UPT, UR31, 0x1, URZ               // ++layer
    UISETP.LT.U32.AND UP0, UPT, UR31, UR4, UPT          // layer < n_layers?
    @UP0 UMOV UR58, URZ                                 // -> state 0 (next layer)
    BRA.U UP0, xl_w14_state_loop                        // loop next layer state 0
    UMOV UR58, 0x6                                      // -> state 6 (LM)
    xl_w14_chk_st6:
    UISETP.EQ.U32.AND UP0, UPT, UR58, 0x6, UPT          // state 6: 1-task batched LM!
    BRA.U !UP0, xl_w14_done_step                        // not state 6 -> step complete
    UISETP.EQ.U32.AND UP0, UPT, UR35, URZ, UPT          // !lm_emitted?
    UISETP.NE.U32.AND UP0, UPT, UR12, URZ, UP0          // && my_lm_cnt > 0?
    BRA.U !UP0, xl_w14_emit_se                          // LM already emitted or 0 tiles
    USHF.L.U32 UR40, UR4, 0x10, URZ                     // n_layers << 16
    ULOP3.LUT UR40, UR40, 0x5, URZ, 0xfc, !UPT          // (n_layers << 16) | KIND_LM
    USHF.L.U32 UR44, UR12, 0x11, URZ                    // (my_lm_cnt * 2) << 16
    ULOP3.LUT UR41, UR25, UR44, URZ, 0xfc, !UPT         // (stages << 16) | my_rank
    USHF.L.U32 UR42, UR30, 0x10, URZ                    // (step << 16) | 0
    UIMAD UR43, UR25, 0x96, UR32                        // lm_off + my_rank * 150
    UIMAD UR39, UR4, UR27, URZ                          // lm_base = n_layers * stages_per_l
    ULEA UR39, UR25, UR39, 0x1                          // base_stage = lm_base + my_rank * 2
    UMOV UR35, 0x1                                      // lm_emitted = 1
    BRA.U xl_w14_push_tq                                // push 1 batched LM TaskDesc
    xl_w14_emit_se:
    UIADD3 UR44, UPT, UPT, UR30, 0x1, URZ               // step + 1
    UISETP.EQ.U32.AND UP0, UPT, UR44, UR0, UPT          // is_last_step?
    UMOV UR40, 0x6                                      // KIND_STEP_END
    @UP0 UMOV UR40, 0x7                                 // KIND_DONE
    UMOV UR41, URZ                                      // w1 = 0
    USHF.L.U32 UR42, UR30, 0x10, URZ                    // (step << 16)
    UMOV UR43, URZ                                      // w3 = 0
    UMOV UR58, 0x7                                      // -> finish step after push
    BRA.U xl_w14_push_tq                                // push STEP_END or DONE TaskDesc
    xl_w14_done_step:
    UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ               // ++step
    UISETP.EQ.U32.AND UP0, UPT, UR30, UR0, UPT          // all steps pushed?
    BRA.U UP0, xl_teardown                              // W14 enters CTA teardown
    BRA.U xl_w14_step_loop                              // start next decode step

    // ---- W14 TaskDesc Formatters & Ring Push (tq[0..3] + tq_stage[0..3]) ----
    xl_w14_emit_attn:
    USHF.L.U32 UR40, UR31, 0x10, URZ                    // layer << 16
    ULOP3.LUT UR40, UR40, 0x1, URZ, 0xfc, !UPT          // (layer << 16) | KIND_ATTN
    USHF.L.U32 UR44, UR55, 0x10, URZ                    // n_splits << 16
    ULOP3.LUT UR41, UR57, UR44, URZ, 0xfc, !UPT         // (n_splits << 16) | hd
    USHF.L.U32 UR44, UR30, 0x10, URZ                    // step << 16
    ULOP3.LUT UR42, UR56, UR44, URZ, 0xfc, !UPT         // (step << 16) | sp
    UMOV UR43, URZ                                      // w3 = 0 (no weight offset)
    BRA.U xl_w14_push_tq                                // push ATTN TaskDesc
    xl_w14_emit_gemv:
    UIMAD UR39, UR34, 0x10, UR29                        // &layer_tasks[side][rel_idx]
    LDCU.128 UR40, c[0x3][UR39]                         // load {kind, stages|tile, st|fl, off}
    USHF.L.U32 UR44, UR31, 0x10, URZ                    // layer << 16
    ULOP3.LUT UR40, UR40, UR44, URZ, 0xfc, !UPT         // (layer << 16) | kind
    USHF.R.U32.HI UR39, URZ, 0x10, UR42                 // rel_stage from layer_tasks.z >> 16
    UIMAD UR39, UR31, UR27, UR39                        // base_stage = l * stages_per_layer + rel_stage
    ULOP3.LUT UR42, UR42, 0xffff, URZ, 0xc0, !UPT       // strip rel_stage -> keep flags only
    USHF.L.U32 UR44, UR30, 0x10, URZ                    // step << 16
    ULOP3.LUT UR42, UR42, UR44, URZ, 0xfc, !UPT         // (step << 16) | flags
    UIMAD UR43, UR31, UR36, UR43                        // w_off += layer * layer_bytes_256 (GEMV only)
    xl_w14_push_tq:
    ULOP3.LUT UR44, UR19, 0x3, URZ, 0xc0, !UPT          // qslot = tq_seq & 3
    USHF.R.U32.HI UR45, URZ, 0x2, UR19                  // tq_lap = tq_seq >> 2
    USHF.L.U32 UR45, UR45, 0x1f, URZ                    // shift lap bit to MSB
    MOV R26, UR45                                       // tq_empty phase
    ULEA UR46, UR44, UR16, 0x3                          // &tq_full (+0xc0), &tq_empty (+0xe0)
    xl_w14_wait_te:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR46+0xe0], R26  // poll tq_empty[qslot]
    @!P0 BRA.U.ANY xl_w14_wait_te                       // spin until W0..12 frees qslot
    ULEA UR47, UR44, UR16, 0x4                          // SMEM + qslot * 16
    MOV R28, UR40                                       // pack td.w0
    MOV R29, UR41                                       // pack td.w1
    MOV R30, UR42                                       // pack td.w2
    MOV R31, UR43                                       // pack td.w3
    MOV R26, UR39                                       // base_stage -> tq_stage[qslot]
    @P4 STS.128 [UR47+0x400], R28                       // write TaskDesc -> tq[qslot]
    @P4 STS [UR46+0x4a0], R26                           // write base_stage -> tq_stage[qslot]
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR46+0xc0], RZ   // signal tq_full[qslot]
    UIADD3 UR19, UPT, UPT, UR19, 0x1, URZ               // ++tq_seq
    BRA.U xl_w14_state_loop                             // advance W14 state machine

    // ---- W15: Parallel 4-Subphase Cluster-{1,2,4} STAS.128 Poller + Async Deferred-LN {s, -mu*s} ----
    // Persistent URs: UR20=max_free_ep, UR21=max_free_lm, UR22=qkv_attn, UR23=tot_ph (4*nl+1),
    //                 UR26=cluster_rank, UR27=cluster_size, UR28=tasks_per_layer, UR29=w15_chunk_base,
    //                 UR30=step, UR31=ph_idx, UR32=k, UR53=step&1, UR54=act_set_off,
    //                 UR55=layer, UR56=sub, UR57=k_step, UR58=k_end, UP5=(cl>1)
    xl_eng_w15:
    UMOV UR30, URZ                                      // step = 0
    UIMAD UR20, UR4, UR0, -0x4                          // max_free_ep = n_layers * n_steps - 4 (signed)
    UIADD3 UR21, UPT, UPT, UR0, -0x2, URZ               // max_free_lm = n_steps - 2 (signed)
    UISETP.EQ.U32.AND UP4, UPT, UR24, URZ, UPT          // UP4 = (side == 0)
    UMOV UR29, 0x0a00                                   // D1 w15_chunk base in c[0x3]
    @UP4 UMOV UR29, 0x0900                              // D0 w15_chunk base in c[0x3]
    ULEA UR23, UR4, 0x1, 0x2                            // tot_ph = 4 * n_layers + 1
    UISETP.GT.U32.AND UP5, UPT, UR27, 0x1, UPT          // UP5 = (cluster_size > 1)
    UIADD3 UR12, UPT, UPT, UR27, -0x1, URZ              // mask = cl - 1 (1 for cl2, 3 for cl4)
    UIADD3 UR13, UPT, UPT, UR26, 0x1, URZ               // rank + 1
    ULOP3.LUT UR12, UR13, UR12, URZ, 0xc0, !UPT         // (rank + 1) & (cl - 1)
    USHF.L.U32 UR12, UR12, 0x18, URZ                    // UR12 = peer1 << 24 (cl=2,4)
    UIADD3 UR13, UPT, UPT, UR26, 0x2, URZ               // rank + 2
    ULOP3.LUT UR13, UR13, 0x3, URZ, 0xc0, !UPT          // (rank + 2) & 3
    USHF.L.U32 UR13, UR13, 0x18, URZ                    // UR13 = peer2 << 24 (cl=4)
    UIADD3 UR14, UPT, UPT, UR26, 0x3, URZ               // rank + 3
    ULOP3.LUT UR14, UR14, 0x3, URZ, 0xc0, !UPT          // (rank + 3) & 3
    USHF.L.U32 UR14, UR14, 0x18, URZ                    // UR14 = peer3 << 24 (cl=4)

    // ---- W15 Outer Step & 4-Subphase Loop (Ring-Reuse Handshake -> Prior-Phase Gate) ----
    xl_w15_step_loop:
    ULOP3.LUT UR53, UR30, 0x1, URZ, 0xc0, !UPT          // step_parity = step & 1
    UIMAD UR54, UR53, 0x2e0000, URZ                     // step_parity * 0x2e0000
    UIADD3 UR54, UPT, UPT, UR54, 0x1000, URZ            // act_set_off
    UMOV UR31, URZ                                      // ph_idx = 0

    xl_w15_phase_loop:
    USHF.R.U32.HI UR55, URZ, 0x2, UR31                  // l = ph_idx >> 2 (== n_layers on LM)
    ULOP3.LUT UR56, UR31, 0x3, URZ, 0xc0, !UPT          // sub = ph_idx & 3 (0 on LM)
    UISETP.EQ.U32.AND UP0, UPT, UR55, UR4, UPT          // UP0 = is_lm
    UISETP.EQ.U32.AND UP1, UPT, UR56, 0x1, !UP0         // UP1 = sub==1 (O)
    UISETP.EQ.U32.AND UP2, UPT, UR56, 0x2, !UP0         // UP2 = sub==2 (FC)
    UISETP.EQ.U32.AND UP3, UPT, UR56, 0x3, !UP0         // UP3 = sub==3 (DOWN)
    // Ring-slot reuse handshake once per layer (sub==0, epoch>=4) or LM (step>=2)
    UISETP.NE.U32.AND UP4, UPT, UR56, URZ, UPT          // sub != 0 skips ring handshake
    BRA.U UP4, xl_w15_pgate                             // jump to prior-phase gate
    BRA.U UP0, xl_w15_lm_ring_hs                        // LM uses lm_free/lm_open handshake
    UIMAD UR33, UR30, UR4, UR55                         // epoch = step * n_layers + l
    UISETP.GE.U32.AND UP4, UPT, UR33, 0x4, UPT          // layer ring full (epoch >= 4)?
    BRA.U !UP4, xl_w15_pgate                            // epoch < 4 -> slot fresh
    ULOP3.LUT UR34, UR33, 0x3, URZ, 0xc0, !UPT          // b = epoch & 3
    USHF.R.U32.HI UR35, URZ, 0x2, UR33                  // cur_lap = epoch >> 2
    UIADD3 UR35, UPT, UPT, UR35, -0x1, URZ              // prior_lap
    USHF.L.U32 UR35, UR35, 0x1f, URZ                    // shift prior_lap bit to MSB
    MOV R25, UR35                                       // phase bit for TRYWAIT
    ULEA UR36, UR34, UR16, 0x3                          // SMEM + b * 8
    UIADD3 UR37, UPT, UPT, UR36, 0x128, URZ             // local &layer_free[b] (mbar 37..40)
    UIADD3 UR38, UPT, UPT, UR36, 0x148, URZ             // local &layer_open[b] (mbar 41..44)
    BRA.U xl_w15_ring_wait                              // execute free/open handshake
    xl_w15_lm_ring_hs:
    UISETP.GE.U32.AND UP4, UPT, UR30, 0x2, UPT          // LM ring full (step >= 2)?
    BRA.U !UP4, xl_w15_pgate                            // step < 2 -> LM slot fresh
    ULOP3.LUT UR34, UR30, 0x1, URZ, 0xc0, !UPT          // b_lm = step & 1
    USHF.R.U32.HI UR35, URZ, 0x1, UR30                  // cur_lap_lm = step >> 1
    UIADD3 UR35, UPT, UPT, UR35, -0x1, URZ              // prior_lap_lm
    USHF.L.U32 UR35, UR35, 0x1f, URZ                    // shift prior_lap_lm to MSB
    MOV R25, UR35                                       // phase bit for TRYWAIT
    ULEA UR36, UR34, UR16, 0x3                          // SMEM + b_lm * 8
    UIADD3 UR37, UPT, UPT, UR36, 0x168, URZ             // local &lm_free[b_lm] (mbar 45..46)
    UIADD3 UR38, UPT, UPT, UR36, 0x178, URZ             // local &lm_open[b_lm] (mbar 47..48)
    xl_w15_ring_wait:
    UISETP.EQ.U32.AND UP4, UPT, UR26, URZ, UP5          // cl==2 && rank==0
    UISETP.NE.U32.AND UP6, UPT, UR26, URZ, UP5          // cl==2 && rank==1
    @UP6 UMOV UR37, UR38                                // peers wait on local open mbar
    xl_w15_wait_rfree:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR37], R25      // poll layer/lm free or open mbar
    @!P0 BRA.U.ANY xl_w15_wait_rfree                    // spin until ring slot recycled
    BRA.U !UP4, xl_w15_pgate                            // non-rank-0 skips peer broadcast
    ULOP3.LUT UR38, UR38, 0x00ffffff, URZ, 0xc0, !UPT   // Rank-0 base &open_mbar
    UIADD3 UR39, UPT, UPT, UR38, UR12, URZ              // peer1 &open_mbar
    @P4 SYNCS.ARRIVE.TRANS64.RED.A1T0 RZ, [UR39], RZ    // signal peer1 open_mbar
    UISETP.EQ.U32.AND UP4, UPT, UR27, 0x4, UPT          // cluster_size == 4?
    BRA.U !UP4, xl_w15_pgate                            // cl==2 done after peer1
    UIADD3 UR39, UPT, UPT, UR38, UR13, URZ              // peer2 &open_mbar
    @P4 SYNCS.ARRIVE.TRANS64.RED.A1T0 RZ, [UR39], RZ    // signal peer2 open_mbar
    UIADD3 UR39, UPT, UPT, UR38, UR14, URZ              // peer3 &open_mbar
    @P4 SYNCS.ARRIVE.TRANS64.RED.A1T0 RZ, [UR39], RZ    // signal peer3 open_mbar

    // 1. Prior-phase local act_full gate ONCE per subphase (skip ph_idx == 0).
    xl_w15_pgate:
    UISETP.EQ.U32.AND UP4, UPT, UR31, URZ, UPT          // ph_idx == 0 (no prior phase)?
    BRA.U UP4, xl_w15_skip_pgate                        // skip pgate on layer 0 QKV
    UIMAD UR33, UR30, UR4, UR55                         // cur_ep = step * n_layers + l
    UISETP.EQ.U32.AND UP4, UPT, UR56, URZ, UPT          // sub==0 (incl. LM)?
    @UP4 UIADD3 UR33, UPT, UPT, UR33, -0x1, URZ         // prev_ep (exact for LM too!)
    ULOP3.LUT UR34, UR33, 0x3, URZ, 0xc0, !UPT          // g_slot
    USHF.R.U32.HI UR35, URZ, 0x2, UR33                  // g_lap = g_ep >> 2
    USHF.L.U32 UR35, UR35, 0x1f, URZ                    // shift g_lap bit to MSB
    MOV R25, UR35                                       // phase bit for TRYWAIT
    UMOV UR36, 0x8                                      // sub==0: wait prev_ep DOWN_B1 (cid=8)
    @UP1 UMOV UR36, UR24                                // sub==1 (O): wait cur_ep local QKV (cid=side)
    @UP2 UMOV UR36, 0x2                                 // sub==2 (FC): wait cur_ep O (cid=2)
    @UP3 UIADD3 UR36, UPT, UPT, UR24, 0x3, URZ          // sub==3 (DOWN): wait cur_ep local FC (3+side)
    UIMAD UR34, UR34, 0x48, UR16                        // SMEM + g_slot * 0x48
    UIADD3 UR34, UPT, UPT, UR34, 0x188, URZ             // &act_full[g_slot][0]
    ULEA UR34, UR36, UR34, 0x3                          // &act_full[g_slot][gate_cid]
    xl_w15_wait_pgate:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR34], R25      // wait prior-phase chunk done
    @!P0 BRA.U.ANY xl_w15_wait_pgate                    // spin until prior phase completes
    xl_w15_skip_pgate:

    // ---- W15 Cluster-{1,2,4} Chunk Bounds (XL-4b: Rank 2 LN, Ranks 0/1/3 Split QKV/FC/LM) ----
    // 2. Setup parallel chunk loop bounds + cl==4 QKV/FC/LM 2-way split (keep O independent!).
    UMOV UR32, URZ                                      // default k_start = 0
    UMOV UR57, 0x1                                      // default k_step = 1
    UMOV UR58, 0x2                                      // default k_end = 2 (QKV/FC/LM)
    @UP1 UMOV UR58, 0x1                                 // O has 1 chunk (cid=2)
    @UP3 UMOV UR58, 0x4                                 // DOWN has 4 chunks (cid=5..8)
    UMOV UR15, URZ                                      // default slice_start = 0
    UMOV UR60, URZ                                      // default not cl4_split
    UISETP.NE.U32.AND UP4, UPT, UR56, 0x1, UP5          // cl > 1 && !O?
    @UP4 UMOV UR32, UR26                                // k_start = cluster_rank
    @UP4 UMOV UR57, UR27                                // k_step = cluster_size
    UISETP.EQ.U32.AND UP4, UPT, UR27, 0x4, !UP3         // cl==4 && !DOWN
    UPLOP3.LUT UP4, UPT, UP4, !UP1, UPT, 0xc0, 0x0      // && !O (QKV/FC/LM only!)
    BRA.U !UP4, xl_w15_cl_bounds_ok                     // cl=1/2, O, or DOWN keeps bounds
    UISETP.EQ.U32.AND UP6, UPT, UR26, 0x2, UPT          // Rank 2 runs ln_part -> skip chunks!
    BRA.U UP6, xl_w15_after_chunks                      // Rank 2 skips chunks -> LN reduce
    UISETP.EQ.U32.AND UP6, UPT, UR26, 0x3, UPT          // Rank 3: 2nd half of cid 0/3/lm0!
    @UP6 UMOV UR32, UR24                                // k=side -> cid = k^side = 0!
    @UP6 UMOV UR15, 0x34                                // slice_start = 52 u128s
    @UP6 UMOV UR60, 0x1                                 // cl4_hi (slice 52..count)
    @!UP6 UMOV UR32, UR26                               // Rank 0/1: k = rank (cid=rank^side)
    UISETP.EQ.U32.AND UP6, UPT, UR26, UR24, !UP6        // Rank == side -> 1st half of cid 0/3/lm0!
    @UP6 UMOV UR60, 0x2                                 // cl4_lo (slice 0..52)
    UMOV UR57, 0x4                                      // single chunk/rank in cl=4 split
    xl_w15_cl_bounds_ok:
    UISETP.GE.U32.AND UP6, UPT, UR32, UR58, UPT         // no chunk assigned to this rank?
    BRA.U UP6, xl_w15_after_chunks                      // skip directly to LN reduction

    // ---- W15 Chunk Poller: 4-Vec LDG.E.128 Sentinel Check, Local STS.128 & Peer STAS.128 Mcast ----
    xl_w15_chunk_loop:
    // Map (sub, k, cl, side) -> cid (UR37); local-first on BOTH cl=1 and cl=2!
    ULOP3.LUT UR37, UR32, UR24, URZ, 0x3c, !UPT         // k ^ side (Rank 0 polls LOCAL K first!)
    @UP1 UMOV UR37, 0x2                                 // O: cid=2
    @UP2 UIADD3 UR37, UPT, UPT, UR37, 0x3, URZ          // FC: 3 + ...
    @UP3 UIADD3 UR37, UPT, UPT, UR32, 0x5, URZ          // DOWN: 5 + k
    // Load w15_chunk[side][cid] = {src_rel, dst_smem_off, count_u128, tgate_k_add}
    UIMAD UR39, UR37, 0x10, UR29                        // &w15_chunk[side][cid]
    LDCU.128 UR44, c[0x3][UR39]                         // load {src_rel, dst_off, cnt, tg}
    // Pass 7X: W15 tgate bypassed (sentinel polling + pgate already gate readiness).

    // 3. Resolve src GMEM offset (UR47), local dst SMEM (UR40), local &act_full (UR41); UR46=count_u128.
    USHF.L.U32 UR38, UR55, 0xd, URZ                     // l << 13 (0x2000 stride for QKV/FC/DOWN/LM)
    UIADD3 UR39, UPT, UPT, UR38, 0x0dc000, URZ          // QKV/LM: h_scaled[2*l] (+0x0dc000)
    @UP1 USHF.L.U32 UR38, UR55, 0xb, URZ                // l << 11 (0x800 stride for O)
    @UP1 UIADD3 UR39, UPT, UPT, UR38, 0x19e000, URZ     // O: attn_out[l]
    @UP2 UIADD3 UR39, UPT, UPT, UR38, 0x0dd000, URZ     // FC: h_scaled[2*l+1] (+0x0dd000)
    @UP3 UIADD3 UR39, UPT, UPT, UR38, 0x216000, URZ     // DOWN: mlp_act[l]
    UIADD3 UR47, UPT, UPT, UR39, UR44, URZ              // + src_rel
    UIADD3 UR47, UPT, UPT, UR47, UR54, URZ              // + act_set_off
    BRA.U UP0, xl_w15_cfg_lm                            // LM uses lm_ring[step&1]
    UIMAD UR33, UR30, UR4, UR55                         // epoch = step * n_layers + l
    ULOP3.LUT UR34, UR33, 0x3, URZ, 0xc0, !UPT          // b_layer = epoch & 3
    USHF.L.U32 UR35, UR34, 0xe, URZ                     // b_layer * 0x4000 (16 KiB/slot)
    UIADD3 UR35, UPT, UPT, UR35, 0x1000, URZ            // layer_ring[b_layer]
    UIADD3 UR40, UPT, UPT, UR45, UR35, URZ              // ring_off + dst_smem_off
    UIADD3 UR40, UPT, UPT, UR16, UR40, URZ              // local dst_base
    UIMAD UR41, UR34, 0x48, UR16                        // SMEM + b_layer * 0x48
    UIADD3 UR41, UPT, UPT, UR41, 0x188, URZ             // &act_full[b_layer][0]
    ULEA UR41, UR37, UR41, 0x3                          // local &act_full[b][cid]
    BRA.U xl_w15_cfg_done                               // chunk dest resolved

    xl_w15_cfg_lm:
    ULOP3.LUT UR34, UR30, 0x1, URZ, 0xc0, !UPT          // b_lm = step & 1
    USHF.L.U32 UR35, UR34, 0xc, URZ                     // b_lm * 0x1000 (4 KiB/slot)
    UIADD3 UR35, UPT, UPT, UR35, 0x11000, URZ           // lm_ring[b_lm]
    UIADD3 UR40, UPT, UPT, UR45, UR35, URZ              // lm_ring_off + dst_smem_off
    UIADD3 UR40, UPT, UPT, UR16, UR40, URZ              // local lm_ring dst_base
    USHF.L.U32 UR41, UR34, 0x4, URZ                     // b_lm * 16 B
    UIADD3 UR41, UPT, UPT, UR41, UR16, URZ              // SMEM + b_lm * 16
    UIADD3 UR41, UPT, UPT, UR41, 0x2a8, URZ             // &act_lm_full[b_lm][0]
    ULEA UR41, UR37, UR41, 0x3                          // local &act_lm_full[b_lm][cid]

    xl_w15_cfg_done:
    // 4. Compute slice_cnt (UR61) & slice_end (UR62); unrolled peer tx RED + poll + STS + STAS!
    // UR60: 0=full(cl1/2/O/DOWN/cid1), 1=cl4_hi(52..cnt), 2=cl4_lo(0..52).
    UISETP.EQ.U32.AND UP4, UPT, UR60, URZ, UPT          // full chunk (UR60 == 0)?
    @UP4 UMOV UR61, UR46                                // slice_cnt = count_u128
    @!UP4 UIADD3 UR61, UPT, UPT, UR46, -UR15, URZ       // cnt - slice_start
    UISETP.EQ.U32.AND UP6, UPT, UR60, 0x2, UPT          // is cl4_lo (slice 0..52)?
    @UP6 UMOV UR61, 0x34                                // 52 u128s (first half)
    UIADD3 UR62, UPT, UPT, UR15, UR61, URZ              // UR62 = slice_end = slice_start + slice_cnt
    UPLOP3.LUT UP6, UPT, UP5, UP1, UPT, 0x30, 0x0       // cl > 1 && !is_O (broadcast QKV/FC/DOWN/LM!)
    BRA.U !UP6, xl_w15_cl1_no_tx                        // cl=1 or O skips peer expect_tx
    USHF.L.U32 UR38, UR61, 0x4, URZ                     // tx_bytes = slice_cnt << 4
    ULOP3.LUT UR63, UR41, 0x00ffffff, URZ, 0xc0, !UPT   // Rank-0 base &act_full
    MOV R25, UR38                                       // stage tx_bytes for RED
    UIADD3 UR39, UPT, UPT, UR63, UR12, URZ              // peer1 &act_full
    MOV R41, UR39                                       // addr -> R41
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R41+URZ], R25     // add expect_tx to peer1 act_full
    UISETP.EQ.U32.AND UP4, UPT, UR27, 0x4, UPT          // cluster_size == 4?
    BRA.U !UP4, xl_w15_cl1_no_tx                        // cl==2 done after peer1
    UIADD3 UR39, UPT, UPT, UR63, UR13, URZ              // peer2 &act_full
    MOV R41, UR39                                       // addr -> R41
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R41+URZ], R25     // add expect_tx to peer2 act_full
    UIADD3 UR39, UPT, UPT, UR63, UR14, URZ              // peer3 &act_full
    MOV R41, UR39                                       // addr -> R41
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R41+URZ], R25     // add expect_tx to peer3 act_full
    xl_w15_cl1_no_tx:
    IADD3 R26, R17, UR15, RZ                            // lane_k = slice_start + lane
    SHF.L.U32 R22, R26, 0x4, RZ                         // lane_k * 16 B
    IADD3 R24, R22, UR47, RZ                            // R24 = src_off + lane_k * 16 (also head-word backoff!)
    IADD3 R27, R22, UR40, RZ                            // R27 = local smem_dst
    IADD3 R28, R26, 0x20, RZ                            // vec1 idx = lane_k + 32
    IADD3 R29, R26, 0x40, RZ                            // vec2 idx = lane_k + 64
    IADD3 R30, R26, 0x60, RZ                            // vec3 idx = lane_k + 96
    ISETP.LT.U32.AND P0, PT, R26, UR62, PT              // P0 = vec0 in slice bounds
    ISETP.LT.U32.AND P1, PT, R28, UR62, PT              // P1 = vec1 in slice bounds
    ISETP.LT.U32.AND P2, PT, R29, UR62, PT              // P2 = vec2 in slice bounds
    ISETP.LT.U32.AND P3, PT, R30, UR62, PT              // P3 = vec3 in slice bounds
    xl_w15_poll_4vec:
    @P0 LDG.E.128.STRONG.GPU R48, [R24.U32+UR10] {S4 W0 R- B0,1,2,3,4,5}  // poll vec0 (W0; drain B0..5)
    @P1 LDG.E.128.STRONG.GPU R52, [R24.U32+UR10+0x200] {S4 W1 R- B-}  // poll vec1 +512B (W1)
    @P2 LDG.E.128.STRONG.GPU R56, [R24.U32+UR10+0x400] {S4 W2 R- B-}  // poll vec2 +1024B (W2)
    @P3 LDG.E.128.STRONG.GPU R60, [R24.U32+UR10+0x600] {S1 W3 R- B-}  // poll vec3 +1536B (W3)
    VIMNMX3.U16x2 R32, R48, R49, R50, PT                // min U16x2 across vec0[0..2]
    VIMNMX3.U16x2 R33, R52, R53, R54, PT                // min U16x2 across vec1[0..2]
    VIMNMX3.U16x2 R34, R56, R57, R58, PT                // min U16x2 across vec2[0..2]
    VIMNMX3.U16x2 R35, R60, R61, R62, PT                // min U16x2 across vec3[0..2]
    VIMNMX3.U16x2 R32, R32, 0x10001, R51, PT            // fold vec0[3] vs 0x10001 sentinel
    VIMNMX3.U16x2 R33, R33, 0x10001, R55, PT            // fold vec1[3] vs 0x10001 sentinel
    VIMNMX3.U16x2 R34, R34, 0x10001, R59, PT            // fold vec2[3] vs 0x10001 sentinel
    VIMNMX3.U16x2 R35, R35, 0x10001, R63, PT            // fold vec3[3] vs 0x10001 sentinel
    ISETP.NE.U32.AND P0, PT, R32, 0x10001, P0           // P0 = vec0 has unwritten +0.0
    ISETP.NE.U32.AND P1, PT, R33, 0x10001, P1           // P1 = vec1 has unwritten +0.0
    ISETP.NE.U32.AND P2, PT, R34, 0x10001, P2           // P2 = vec2 has unwritten +0.0
    ISETP.NE.U32.AND P3, PT, R35, 0x10001, P3           // P3 = vec3 has unwritten +0.0
    PLOP3.LUT P6, PT, P0, P1, P2, 0xfe, 0x0             // any of vec0..2 still unwritten?
    PLOP3.LUT P6, PT, P6, P3, PT, 0xfc, 0x0             // any of vec0..3 still unwritten?
    @P6 BRA.U.ANY xl_w15_poll_4vec_backoff              // enter XL-4b quiet/active backoff
    IADD3 R28, R26, 0x20, RZ                            // restore vec1 idx = lane_k + 32
    IADD3 R29, R26, 0x40, RZ                            // restore vec2 idx = lane_k + 64
    IADD3 R30, R26, 0x60, RZ                            // restore vec3 idx = lane_k + 96
    ISETP.LT.U32.AND P0, PT, R26, UR62, PT              // restore P0 bounds mask
    ISETP.LT.U32.AND P1, PT, R28, UR62, PT              // restore P1 bounds mask
    ISETP.LT.U32.AND P2, PT, R29, UR62, PT              // restore P2 bounds mask
    ISETP.LT.U32.AND P3, PT, R30, UR62, PT              // restore P3 bounds mask
    @P0 STS.128 [R27], R48                              // write vec0 -> local ring SMEM
    @P1 STS.128 [R27+0x200], R52                        // write vec1 -> local ring SMEM
    @P2 STS.128 [R27+0x400], R56                        // write vec2 -> local ring SMEM
    @P3 STS.128 [R27+0x600], R60                        // write vec3 -> local ring SMEM
    FENCE.VIEW.ASYNC.S                                  // order STS before act_full arrive
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR41], RZ        // Wake local W12 BEFORE peer STAS.128!
    BRA.U !UP6, xl_w15_skip_stas                        // cl=1 or O skips peer STAS.128
    LOP3.LUT R42, R27, 0x00ffffff, RZ, 0xc0, !PT        // Rank-0 base smem_dst
    UIADD3 UR39, UPT, UPT, UR63, UR12, URZ              // peer1 &act_full
    MOV R41, UR39                                       // peer1 &act_full (MUST match R40 rank!)
    MOV R40, UR12                                       // peer1 cluster bit24 offset
    IADD3 R40, R42, R40, RZ                             // peer1 remote smem_dst
    @P0 STAS.128 [R40.64], R48                          // mcast vec0 -> peer1 SMEM
    @P1 STAS.128 [R40.64+0x200], R52                    // mcast vec1 -> peer1 SMEM
    @P2 STAS.128 [R40.64+0x400], R56                    // mcast vec2 -> peer1 SMEM
    @P3 STAS.128 [R40.64+0x600], R60                    // mcast vec3 -> peer1 SMEM
    UISETP.EQ.U32.AND UP4, UPT, UR27, 0x4, UPT          // cluster_size == 4?
    BRA.U !UP4, xl_w15_skip_stas                        // cl==2 done after peer1
    UIADD3 UR39, UPT, UPT, UR63, UR13, URZ              // peer2 &act_full
    MOV R41, UR39                                       // peer2 &act_full
    MOV R40, UR13                                       // peer2 cluster bit24 offset
    IADD3 R40, R42, R40, RZ                             // peer2 remote smem_dst
    @P0 STAS.128 [R40.64], R48                          // mcast vec0 -> peer2 SMEM
    @P1 STAS.128 [R40.64+0x200], R52                    // mcast vec1 -> peer2 SMEM
    @P2 STAS.128 [R40.64+0x400], R56                    // mcast vec2 -> peer2 SMEM
    @P3 STAS.128 [R40.64+0x600], R60                    // mcast vec3 -> peer2 SMEM
    UIADD3 UR39, UPT, UPT, UR63, UR14, URZ              // peer3 &act_full
    MOV R41, UR39                                       // peer3 &act_full
    MOV R40, UR14                                       // peer3 cluster bit24 offset
    IADD3 R40, R42, R40, RZ                             // peer3 remote smem_dst
    @P0 STAS.128 [R40.64], R48                          // mcast vec0 -> peer3 SMEM
    @P1 STAS.128 [R40.64+0x200], R52                    // mcast vec1 -> peer3 SMEM
    @P2 STAS.128 [R40.64+0x400], R56                    // mcast vec2 -> peer3 SMEM
    @P3 STAS.128 [R40.64+0x600], R60                    // mcast vec3 -> peer3 SMEM
    xl_w15_skip_stas:
    UIADD3 UR32, UPT, UPT, UR32, UR57, URZ              // k += k_step
    UISETP.LT.U32.AND UP6, UPT, UR32, UR58, UPT         // more chunks (k < k_end)?
    BRA.U UP6, xl_w15_chunk_loop                        // loop next chunk
    xl_w15_after_chunks:


    // ---- W15 Async Deferred-LN Reduction: 100 Disjoint ln_part Pairs -> {s, -mu*s} Mcast ----
    // 5. Deferred-LN async scalar reduction when sub==0 (QKV/LM) or sub==2 (FC)!
    //    cl==2: Rank 0 reduces ln_part; cl==4: Rank 2 reduces ln_part in parallel with Rank 0/1!
    ULOP3.LUT UP6, URZ, UR56, 0x1, URZ, 0xc0, !UPT      // sub & 1 != 0 (O or DOWN)?
    BRA.U UP6, xl_w15_after_ln_st                       // O/DOWN skip ln_part reduction
    UISETP.EQ.U32.AND UP6, UPT, UR27, 0x4, UPT          // cl==4: ONLY Rank 2 reduces ln_part (at t=0!)
    UMOV UR36, URZ                                      // expected ln_rank: 0 for cl==1/2
    @UP6 UMOV UR36, 0x2                                 // expected ln_rank: 2 for cl==4
    UISETP.NE.U32.AND UP6, UPT, UR26, UR36, UPT         // rank != expected_ln_rank -> skip!
    BRA.U UP6, xl_w15_after_ln_st                       // non-owner rank skips ln_part
    USHF.L.U32 UR48, UR55, 0x1, URZ                     // ln_idx = 2*l (or 2*nl when is_lm!)
    @UP2 UIADD3 UR48, UPT, UPT, UR48, 0x1, URZ          // FC: 2*l + 1
    // Poll 100 disjoint non-atomic ln_part[ln_idx][0..99] (50 u128s = 800 B)
    ULEA UR49, UR48, UR54, 0xa                          // ln_idx * 0x400 + act_set_off
    UIADD3 UR49, UPT, UPT, UR49, 0x1000, URZ            // ln_part[ln_idx]
    SHF.L.U32 R22, R17, 0x4, RZ                         // lane * 16 B
    IADD3 R22, R22, UR49, RZ                            // R22 = &ln_part[ln_idx][2*lane]
    ISETP.LT.U32.AND P1, PT, R17, 0x12, PT              // tail 18 u128s (pairs 64..99)
    xl_w15_poll_lnp:
    LDG.E.128.STRONG.GPU R48, [R22.U32+UR10] {S4 W0 R- B0,1,2,3,4,5}  // poll pairs 0..63 (W0; drain B0..5)
    @P1 LDG.E.128.STRONG.GPU R52, [R22.U32+UR10+0x200] {S1 W1 R- B-}  // poll pairs 64..99 (W1)
    VIMNMX3.U32 R26, R48, R49, R50, PT                  // min U32 across R48..50
    VIMNMX3.U32 R26, R26, R51, R51, PT                  // fold R51 (0 = unwritten slot)
    ISETP.EQ.U32.AND P0, PT, R26, RZ, PT                // P0 = any head slot unwritten
    @P1 VIMNMX3.U32 R27, R52, R53, R54, PT              // min U32 across R52..54
    @P1 VIMNMX3.U32 R27, R27, R55, R55, PT              // fold R55 (tail slot)
    @P1 ISETP.EQ.U32.OR P0, PT, R27, RZ, P0             // combine tail readiness
    @P0 BRA.U.ANY xl_w15_poll_lnp                       // spin until all 100 pairs arrive
    FADD.FTZ R46, R48, R50                              // sum s1 pairs (even lanes)
    FADD.FTZ R47, R49, R51                              // sum s2 pairs (odd lanes)
    @P1 FADD.FTZ R46, R46, R52                          // add tail s1[0]
    @P1 FADD.FTZ R46, R46, R54                          // add tail s1[1]
    @P1 FADD.FTZ R47, R47, R53                          // add tail s2[0]
    @P1 FADD.FTZ R47, R47, R55                          // add tail s2[1]
    SHFL.BFLY PT, R32, R46, 0x10, 0x1f                  // warp butterfly s1 += xor 16
    SHFL.BFLY PT, R33, R47, 0x10, 0x1f                  // warp butterfly s2 += xor 16
    FADD.FTZ R46, R46, R32                              // accum s1 stage 16
    FADD.FTZ R47, R47, R33                              // accum s2 stage 16
    SHFL.BFLY PT, R32, R46, 0x8, 0x1f                   // warp butterfly s1 += xor 8
    SHFL.BFLY PT, R33, R47, 0x8, 0x1f                   // warp butterfly s2 += xor 8
    FADD.FTZ R46, R46, R32                              // accum s1 stage 8
    FADD.FTZ R47, R47, R33                              // accum s2 stage 8
    SHFL.BFLY PT, R32, R46, 0x4, 0x1f                   // warp butterfly s1 += xor 4
    SHFL.BFLY PT, R33, R47, 0x4, 0x1f                   // warp butterfly s2 += xor 4
    FADD.FTZ R46, R46, R32                              // accum s1 stage 4
    FADD.FTZ R47, R47, R33                              // accum s2 stage 4
    SHFL.BFLY PT, R32, R46, 0x2, 0x1f                   // warp butterfly s1 += xor 2
    SHFL.BFLY PT, R33, R47, 0x2, 0x1f                   // warp butterfly s2 += xor 2
    FADD.FTZ R46, R46, R32                              // accum s1 stage 2
    FADD.FTZ R47, R47, R33                              // accum s2 stage 2
    SHFL.BFLY PT, R32, R46, 0x1, 0x1f                   // warp butterfly s1 += xor 1
    SHFL.BFLY PT, R33, R47, 0x1, 0x1f                   // warp butterfly s2 += xor 1
    FADD.FTZ R46, R46, R32                              // total sum(x) in R46
    FADD.FTZ R47, R47, R33                              // total sum(x^2) in R47
    LDCU.64 UR36, c[0x3][0x870]                         // {1/1600, 1e-5}
    FMUL.FTZ R44, R46, UR36                             // mu
    FMUL.FTZ R45, R47, UR36                             // mean_sq
    FFMA.FTZ R45, -R44, R44, R45                        // var = mean_sq - mu^2
    FMNMX R45, R45, RZ, !PT                             // max(var, 0.0f)
    FADD.FTZ R45, R45, UR37                             // var + 1e-5f
    MUFU.RSQ R46, R45                                   // R46 = s = inv_std
    FMUL.FTZ R47, -R44, R46                             // R47 = neg_t = -mu * inv_std
    // Store {s, neg_t} -> ln_st_smem[slot_idx] (+0xb80) & signal ln_st_ready[slot_idx] (mbar 89..98, +0x2c8)
    UIMAD UR33, UR30, UR4, UR55                         // epoch = step * n_layers + l
    ULOP3.LUT UR34, UR33, 0x3, URZ, 0xc0, !UPT          // b_layer = epoch & 3
    USHF.L.U32 UR34, UR34, 0x1, URZ                     // b_layer * 2
    @UP2 UIADD3 UR34, UPT, UPT, UR34, 0x1, URZ          // layer: b*2 + (FC ? 1 : 0)
    @UP0 ULOP3.LUT UR34, UR30, 0x1, URZ, 0xc0, !UPT     // LM slot = step & 1
    @UP0 UIADD3 UR34, UPT, UPT, UR34, 0x8, URZ          // LM: 8 + (step & 1)
    ULEA UR35, UR34, UR16, 0x3                          // SMEM + slot_idx * 8
    @P4 STS.64 [UR35+0xb80], R46                        // store local {s, neg_t}
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR35+0x2c8], RZ  // ln_st_ready[0..9] (mbar 89..98)
    BRA.U !UP5, xl_w15_after_ln_st                      // cl=1 skips peer {s, neg_t} mcast
    UIADD3 UR36, UPT, UPT, UR35, 0xb80, URZ             // local &ln_st_smem[slot_idx]
    UIADD3 UR37, UPT, UPT, UR35, 0x2c8, URZ             // local &ln_st_ready[slot_idx]
    ULOP3.LUT UR36, UR36, 0x00ffffff, URZ, 0xc0, !UPT   // Rank-0 base &ln_st_smem[slot_idx]
    ULOP3.LUT UR37, UR37, 0x00ffffff, URZ, 0xc0, !UPT   // Rank-0 base &ln_st_ready[slot_idx]
    MOV R29, 0x8                                        // expect_tx = 8 B ({s, neg_t})
    UIADD3 UR39, UPT, UPT, UR36, UR12, URZ              // peer1 &ln_st_smem[slot_idx]
    MOV R80, UR39                                       // peer1 data addr -> R80
    UIADD3 UR39, UPT, UPT, UR37, UR12, URZ              // peer1 &ln_st_ready[slot_idx]
    MOV R81, UR39                                       // peer1 mbar addr -> R81
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R81+URZ], R29     // expect_tx 8B on peer1 ln_st_rdy
    @P4 STAS.64 [R80.64], R46                           // mcast {s, neg_t} -> peer1
    UISETP.EQ.U32.AND UP4, UPT, UR27, 0x4, UPT          // cluster_size == 4?
    BRA.U !UP4, xl_w15_after_ln_st                      // cl==2 done after peer1
    UIADD3 UR39, UPT, UPT, UR36, UR13, URZ              // peer2 &ln_st_smem[slot_idx]
    MOV R80, UR39                                       // peer2 data addr -> R80
    UIADD3 UR39, UPT, UPT, UR37, UR13, URZ              // peer2 &ln_st_ready[slot_idx]
    MOV R81, UR39                                       // peer2 mbar addr -> R81
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R81+URZ], R29     // expect_tx 8B on peer2 ln_st_rdy
    @P4 STAS.64 [R80.64], R46                           // mcast {s, neg_t} -> peer2
    UIADD3 UR39, UPT, UPT, UR36, UR14, URZ              // peer3 &ln_st_smem[slot_idx]
    MOV R80, UR39                                       // peer3 data addr -> R80
    UIADD3 UR39, UPT, UPT, UR37, UR14, URZ              // peer3 &ln_st_ready[slot_idx]
    MOV R81, UR39                                       // peer3 mbar addr -> R81
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R81+URZ], R29     // expect_tx 8B on peer3 ln_st_rdy
    @P4 STAS.64 [R80.64], R46                           // mcast {s, neg_t} -> peer3

    xl_w15_after_ln_st:

    // ---- W15 Ring-Free Notify, argmax_done Wait & step_zero_arr Signal ----
    // Rank 1 notifies Rank 0's layer_free (after sub==3) or lm_free (after is_lm) if bounded < max_free!
    BRA.U UP0, xl_w15_lm_free_notify                    // LM notifies lm_free instead
    UISETP.NE.U32.AND UP6, UPT, UR26, URZ, UP3          // sub==3 && rank==1
    UPLOP3.LUT UP6, UPT, UP6, UP5, UPT, 0xc0, 0x0       // && cl==2
    UIMAD UR33, UR30, UR4, UR55                         // epoch = step * n_layers + l
    UISETP.LT.AND UP6, UPT, UR33, UR20, UP6             // && epoch < max_free_ep
    BRA.U !UP6, xl_w15_next_ph                          // skip layer_free notify
    ULOP3.LUT UR34, UR33, 0x3, URZ, 0xc0, !UPT          // b_layer = epoch & 3
    ULEA UR34, UR34, UR16, 0x3                          // SMEM + b_layer * 8
    UIADD3 UR34, UPT, UPT, UR34, 0x128, URZ             // &layer_free[b_layer] (+0x128)
    ULOP3.LUT UR34, UR34, 0x00ffffff, URZ, 0xc0, !UPT   // Rank-0 &layer_free[b]
    @P4 SYNCS.ARRIVE.TRANS64.RED.A1T0 RZ, [UR34], RZ    // Rank-1 signals Rank-0 layer_free
    xl_w15_next_ph:
    UIADD3 UR31, UPT, UPT, UR31, 0x1, URZ               // ++ph_idx
    UISETP.LT.U32.AND UP6, UPT, UR31, UR23, UPT         // ph_idx < 4*nl + 1?
    BRA.U UP6, xl_w15_phase_loop                        // loop next subphase

    xl_w15_lm_free_notify:
    UISETP.NE.U32.AND UP6, UPT, UR26, URZ, UP5          // rank != 0 && cl > 1?
    UISETP.LT.AND UP6, UPT, UR30, UR21, UP6             // cl==2 && rank==1 && step < max_free_lm
    BRA.U !UP6, xl_w15_next_step                        // skip lm_free notify
    ULOP3.LUT UR34, UR30, 0x1, URZ, 0xc0, !UPT          // b_lm = step & 1
    ULEA UR34, UR34, UR16, 0x3                          // SMEM + b_lm * 8
    UIADD3 UR34, UPT, UPT, UR34, 0x168, URZ             // &lm_free[b_lm] (+0x168)
    ULOP3.LUT UR34, UR34, 0x00ffffff, URZ, 0xc0, !UPT   // Rank-0 &lm_free[b_lm]
    @P4 SYNCS.ARRIVE.TRANS64.RED.A1T0 RZ, [UR34], RZ    // Rank-1 signals Rank-0 lm_free
    xl_w15_next_step:
    MOV R20, UR54                                       // stage act_set_off -> R20
    xl_w15_wait_amx:
    @P4 LDG.E.STRONG.GPU R24, [R20.U32+UR10+0x80]       // poll argmax_done (+0x80)
    ISETP.NE.U32.AND P0, PT, R24, RZ, P4                // argmax_done != 0 on lane 0?
    @P0 BRA.U.ANY xl_w15_amx_ok                         // step finished -> signal zero_arr
    NANOSLEEP 0x3f                                      // backoff 63 ns
    BRA.U xl_w15_wait_amx                               // re-poll argmax_done
    xl_w15_amx_ok:
    ULOP3.LUT UR48, UR30, 0xff, URZ, 0xc0, !UPT         // step & 0xff ring index
    USHF.L.U32 UR48, UR48, 0x2, URZ                     // index * 4 B
    MOV R22, UR48                                       // step_zero_arr byte off -> R22
    MOV R25, 0x1                                        // increment value = 1
    @P4 REDG.E.ADD.STRONG.GPU [R22.U32+UR10+0x200], R25  // step_zero_arr[step&255] += 1
    UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ               // ++step
    UISETP.LT.U32.AND UP4, UPT, UR30, UR0, UPT          // more decode steps?
    BRA.U UP4, xl_w15_step_loop                         // start next step
    BRA.U xl_teardown                                   // W15 enters CTA teardown

    // ---- W15 Cold Quiet Backoff (XL-4b: 1-Lane Poll on Tile 0 Cuts L2 Traffic ~100x) ----
    xl_w15_poll_4vec_backoff:
    // Quiet (all 32 vec0 lanes still 0): 1-lane poll on lane 0 vec 0 (tile 0 — earliest tile, 100x less L2 traffic).
    // Active (any vec0 arrived): progressive R48..63 capture (tight zero-sleep poll).
    VOTE.ANY R33, PT, P6                                // save bitmask of lanes with ANY failing vec before P6 write
    VOTE.ANY R32, PT, P0                                // bitmask of lanes with failing vec0 (first 512 B)
    ISETP.EQ.U32.AND P6, PT, R32, 0xffffffff, PT        // ALL 32 lanes of vec0 still 0?
    @!P6 BRA.U.ANY xl_w15_poll_4vec                     // vec0 started arriving -> immediate re-poll!
    ISETP.EQ.U32.AND P6, PT, R17, RZ, PT                // Lane 0 polls vec0[0] (tile 0 — earliest to finish!)
    xl_w15_backoff_1vec:
    @P6 LDG.E.128.STRONG.GPU R32, [R24.U32+UR10]        // quiet 1-lane poll tile 0
    @P6 VIMNMX3.U16x2 R32, R32, R33, R34, PT            // min U16x2 across R32..34
    @P6 VIMNMX3.U16x2 R32, R32, 0x10001, R35, PT        // fold R35 vs 0x10001 sentinel
    @P6 ISETP.NE.U32.AND P6, PT, R32, 0x10001, P6       // tile 0 still unwritten (+0.0)?
    @P6 BRA.U.ANY xl_w15_backoff_1vec                   // spin on tile 0 alone
    BRA.U xl_w15_poll_4vec                              // tile 0 arrived -> full 4-vec poll

    // =================================================================================================================
    // ENGINE 6: [W8..11] Deferred-LN Epilogues, 4-Lane AR, 4-Warp MHA & Amortized Zeroing
    //   Persistent URs: UR19=tq_seq, UR20=d_seq, UR21=last_ln_key, UR22=s, UR23=neg_t,
    //                   UR26:27={best_val,best_tok}, UR30=w811_bar_ph, UR31=red_slot(0..3), UR32=zeroed_step
    // =================================================================================================================
    xl_eng_w811:
    ULOP3.LUT UR18, UR17, 0x3, URZ, 0xc0, !UPT          // q = warp & 3
    LOP3.LUT R21, R17, 0x1c, RZ, 0xc0, !PT              // mask lane bits [4:2]
    SHF.R.U32.HI R21, RZ, 0x2, R21                      // j = lane >> 2
    LOP3.LUT R20, R17, 0x3, RZ, 0xc0, !PT               // r4 = lane & 3
    ISETP.LT.U32.AND P5, PT, R17, 0x4, PT               // P5 = (lane < 4)
    ISETP.EQ.U32.AND P3, PT, RZ, UR18, P4               // P3 = (q == 0 && lane == 0)
    UMOV UR20, URZ                                      // d_seq = 0
    UMOV UR21, -0x1                                     // last_ln_key = -1
    UMOV UR22, URZ                                      // cached s
    UMOV UR23, URZ                                      // cached neg_t
    UMOV UR28, URZ                                      // w011_bar_phase = 0 (12w MHA)
    UMOV UR30, URZ                                      // w811_bar_phase = 0
    UMOV UR31, URZ                                      // red_slot = 0
    UMOV UR32, URZ                                      // zeroed_step = 0
    LDCU.64 UR26, c[0x3][0x860]                         // {best_val=-1e30f, best_tok=0}
    BRA.U xl_tq_dequeue                                 // enter unified TaskDesc dequeue

    xl_w811_dispatch:
    UISETP.GE.U32.AND UP0, UPT, UR47, 0x5, UPT          // LM/STEP_END/DONE?
    UISETP.LT.U32.AND UP0, UPT, UR32, UR52, UP0         // && zeroed_step < step?
    BRA.U UP0, xl_w811_zero_prev_actset                 // zero ActSet[step-1] behind LM
    xl_w811_after_zero:
    ULOP3.LUT UR53, UR52, 0x1, URZ, 0xc0, !UPT          // step_parity = step & 1
    UIMAD UR54, UR53, 0x2e0000, URZ                     // step_parity * 0x2e0000
    UIADD3 UR54, UPT, UPT, UR54, 0x1000, URZ            // act_set_off
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x1, UPT          // KIND_ATTN -> 4w/12w HMMA Split-K MHA!
    BRA.U UP0, xl_mha_hmma                              // dispatch 4w/12w HMMA MHA
    UISETP.GE.U32.AND UP0, UPT, UR47, 0x6, UPT          // STEP_END / DONE
    BRA.U UP0, xl_w811_step_end                         // dispatch STEP_END / DONE
    // Drain TMEM first (no prior LDGs!) so LDTM.x8 & d_empty never wait on global memory.
    UISETP.EQ.U32.AND UP2, UPT, UR47, 0x2, UPT          // O
    UISETP.EQ.U32.AND UP3, UPT, UR47, 0x4, UPT          // DOWN
    UPLOP3.LUT UP0, UPT, UP2, UP3, UPT, 0xfc, 0x0       // is_ar = O || DOWN
    UISETP.EQ.U32.AND UP4, UPT, UR47, 0x3, UPT          // FC
    UISETP.EQ.U32.AND UP5, UPT, UR47, 0x5, UPT          // LM
    UIMAD UR33, UR49, 0x10, URZ                         // tile_idx * 16
    ULEA UR33, UR18, UR33, 0x2                          // out_row_base = tile*16 + q*4
    LDCU.64 UR38, c[0x0][0x5a0]                         // aux ptr
    // n_sub (UR58): QKV=3 (6>>1), FC/LM=2 (4>>1), O=2 (paired 2-tile), DOWN=1
    USHF.R.U32.HI UR58, URZ, 0x1, UR50                  // default n_sub = stages >> 1
    @UP2 UMOV UR58, 0x2                                 // O: 2 tiles (1-hop symmetric)
    @UP3 UMOV UR58, 0x1                                 // DOWN: 1 sub-tile
    // Hoist P6 = (!is_ar && lane < 4) & layer-invariant cgb base in UR38:39 (O/DOWN keep aux ptr!).
    UMOV UR34, URZ                                      // default !is_ar = 0
    @!UP0 UMOV UR34, 0x1                                // !is_ar = 1 (QKV/FC/LM)
    ISETP.NE.U32.AND P6, PT, RZ, UR34, P5               // P6 = (!is_ar && lane < 4)
    BRA.U UP0, xl_w811_drain_tmem                       // O/DOWN skip cgb lookup
    UMOV UR34, 0x474                                    // aux_offs[13] = qkv_cgb_d0
    @UP4 UMOV UR34, 0x47c                               // aux_offs[15] = fc_cgb_d0
    @UP5 UMOV UR34, 0x484                               // aux_offs[17] = lm_cgb_d0
    ULEA UR34, UR24, UR34, 0x2                          // + side * 4
    UIADD3 UR34, UPT, UPT, UR16, UR34, URZ              // SMEM + aux_offs slot
    LDS R60, [UR34]                                     // load cgb table base offset
    UISETP.EQ.U32.AND UP1, UPT, UR24, URZ, UPT          // UP1 = (side == 0)
    UMOV UR35, 0x4800                                   // D1 QKV cgb layer stride = 12*192*8
    @UP1 UMOV UR35, 0x4e00                              // D0 QKV cgb layer stride = 13*192*8
    @UP4 UMOV UR35, 0x6400                              // FC cgb layer stride = 3200*8
    @UP5 UMOV UR35, URZ                                 // LM has 1 layer (stride 0)
    UIMAD UR35, UR48, UR35, URZ                         // layer * cgb_layer_stride
    R2UR UR34, R60                                      // uniform cgb base offset
    UIADD3 UR35, UPT, UPT, UR34, UR35, URZ              // cgb_base + layer_off
    UIMAD.WIDE.U32 UR38, UR35, 0x1, UR38                // UR38:39 = cgb_layer_base

    // ---- W8..11 TMEM Drain (LDTM.x8 -> FSEL Mux -> SHFL.BFLY) & Deferred-LN Apply ----
    xl_w811_drain_tmem:
    IADD3 R24, R20, UR33, RZ                            // out_row = tile*16 + q*4 + (lane&3)
    SHF.L.U32 R60, R24, 0x3, RZ                         // out_row * 8 B
    IADD3 R60, P0, PT, R60, UR38, RZ                    // &cgb[out_row] lo
    IADD3.X R61, PT, PT, RZ, UR39, RZ, P0, !PT          // R60:61 = &cgb[out_row] (pure ALU, 0 pre-LDTM LDG!)
    @P6 LDG.E.64 R62, desc[UR42][R60.64]                // Hoist cgb LDG before d_full wait
    ULOP3.LUT UR40, UR20, 0x3, URZ, 0xc0, !UPT          // d_slot
    ULEA UR56, UR40, UR16, 0x3                          // &d_full (+0x80), &d_empty (+0xa0)
    USHF.R.U32.HI UR57, URZ, 0x2, UR20                  // d_lap
    ULEA UR40, UR40, 0x1c0, 0x4                         // d_col = 448 + d_slot * 16
    USHF.L.U32 UR57, UR57, 0x1f, URZ                    // d_full phase bit (MSB)
    MOV R23, UR57                                       // phase bit for TRYWAIT
    xl_w811_wait_df:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR56+0x80], R23  // poll d_full[d_slot]
    @!P0 BRA.U.ANY xl_w811_wait_df                      // spin until W12 commits D-slot
    LDTM.x8 R32, tmem[UR40]                             // drain 8 FP32 cols from TMEM
    UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ               // ++d_seq
    LOP3.LUT P0, RZ, R21, 0x1, RZ, 0xc0, !PT            // j bit 0 (mux col 0 vs 1)
    LOP3.LUT P1, RZ, R21, 0x2, RZ, 0xc0, !PT            // j bit 1 (mux pair 0..1 vs 2..3)
    LOP3.LUT P2, RZ, R21, 0x4, RZ, 0xc0, !PT            // j bit 2 (mux quad 0..3 vs 4..7)
    FSEL R32, R32, R33, !P0                             // select col 0 or 1
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR56+0xa0], RZ   // Release d_empty early!
    FSEL R34, R34, R35, !P0                             // select col 2 or 3
    FSEL R37, R36, R37, !P0                             // select col 4 or 5
    FSEL R39, R38, R39, !P0                             // select col 6 or 7
    FSEL R32, R37, R32, P2                              // select quad lo vs hi (even)
    FSEL R35, R39, R34, P2                              // select quad lo vs hi (odd)
    FSEL R32, R32, R35, !P1                             // diagonal d[tmem_lane, j] -> R32
    // Overlap deferred-LN cache key check inside SHFL.BFLY shadow!
    SHFL.BFLY PT, R33, R32, 0x4, 0x1f                   // sum j^1 across warp lanes
    USHF.L.U32 UR40, UR48, 0x1, URZ                     // 2 * layer
    @UP4 UIADD3 UR40, UPT, UPT, UR40, 0x1, URZ          // ln_idx = 2*l + (FC ? 1 : 0) (LM: 2*n_layers)
    FADD.FTZ R32, R32, R33                              // accum butterfly 4
    SHFL.BFLY PT, R33, R32, 0x8, 0x1f                   // sum j^2 across warp lanes
    ULEA UR56, UR52, UR40, 0x8                          // ln_key = (step << 8) | ln_idx
    UISETP.NE.U32.AND UP6, UPT, UR56, UR21, !UP0        // miss iff !is_ar && ln_key != last_ln_key
    FADD.FTZ R32, R32, R33                              // accum butterfly 8
    SHFL.BFLY PT, R33, R32, 0x10, 0x1f                  // sum j^4 across warp lanes
    FADD.FTZ R32, R32, R33                              // reduced FP32 dot product in R32 (lanes 0..3)
    BRA.U UP0, xl_epi_ar_common                         // O/DOWN -> 1-hop AR+LN epilogue
    BRA.U UP6, xl_w811_fetch_ln_st_cold                 // cold miss -> fetch {s, neg_t}
    xl_w811_apply_ln_st:
    @P5 FMUL.FTZ R32, R32, UR22                         // acc * s
    @P5 FFMA.FTZ R32, R62, UR23, R32                    // + c_gamma * (-mu*s)
    @P5 FADD.FTZ R32, R32, R63                          // + c_beta
    UISETP.EQ.U32.AND UP1, UPT, UR47, URZ, UPT          // UP1 = (kind == KIND_QKV)
    BRA.U UP1, xl_epi_qkv                               // jump to QKV epilogue
    UISETP.EQ.U32.AND UP1, UPT, UR47, 0x3, UPT          // UP1 = (kind == KIND_FC)
    BRA.U UP1, xl_epi_fc                                // jump to FC (gelu_new) epilogue

    // ---- LM Epilogue (kind == 5): running argmax + final-step logits_out ----
    UIMAD UR35, UR24, 0x6230, URZ                       // side * 25136
    IADD3 R24, R24, UR35, RZ                            // global token id
    ISETP.LT.U32.AND P0, PT, R24, 0xc451, P5            // < 50257 && lane < 4
    UIADD3 UR35, UPT, UPT, UR0, -0x1, URZ               // last_step = num_steps - 1
    UISETP.EQ.U32.AND UP1, UPT, UR52, UR35, UPT         // is_last_step?
    BRA.U !UP1, xl_epi_lm_no_wr                         // non-final step skips logits_out
    LDCU.64 UR36, c[0x0][0x5c8]                         // logits_out (preserve UR38:39 aux ptr!)
    SHF.L.U32 R26, R24, 0x2, RZ                         // global_tok * 4 B
    IADD3 R26, P1, PT, R26, UR36, RZ                    // &logits_out[tok] lo
    IADD3.X R27, PT, PT, RZ, UR37, RZ, P1, !PT          // &logits_out[tok] hi
    @P0 STG.E.STRONG.GPU [R26.64], R32                  // write final-step FP32 logit
    xl_epi_lm_no_wr:
    LDCU UR35, c[0x3][0x860]                            // -1e30f
    @!P0 MOV R32, 0xff800000                            // mask padded/inactive lanes to -inf
    SHFL.BFLY PT, R34, R32, 0x2, 0x1f                   // pair val xor 2
    SHFL.BFLY PT, R35, R24, 0x2, 0x1f                   // pair tok xor 2
    ISETP.LT.U32.AND P1, PT, R35, 0xc451, PT            // partner tok < 50,257?
    ISETP.LT.U32.AND P2, PT, R35, R24, P1               // tie-break: lower tok wins
    FSETP.EQ.FTZ.AND P2, PT, R34, R32, P2               // equal logit && lower tok
    FSETP.GT.FTZ.OR  P2, PT, R34, R32, P2               // or strictly greater logit
    @!P0 ISETP.EQ.U32.AND P2, PT, RZ, RZ, P1            // inactive lane yields to valid partner
    FSEL R32, R34, R32, P2                              // keep winning logit
    SEL  R24, R35, R24, P2                              // keep winning token_id
    PLOP3.LUT P0, PT, P0, P1, PT, 0xfc, 0x0             // valid if either lane valid
    SHFL.BFLY PT, R34, R32, 0x1, 0x1f                   // pair val xor 1
    SHFL.BFLY PT, R35, R24, 0x1, 0x1f                   // pair tok xor 1
    ISETP.LT.U32.AND P1, PT, R35, 0xc451, PT            // partner tok < 50,257?
    ISETP.LT.U32.AND P2, PT, R35, R24, P1               // tie-break: lower tok wins
    FSETP.EQ.FTZ.AND P2, PT, R34, R32, P2               // equal logit && lower tok
    FSETP.GT.FTZ.OR  P2, PT, R34, R32, P2               // or strictly greater logit
    @!P0 ISETP.EQ.U32.AND P2, PT, RZ, RZ, P1            // inactive lane yields to valid partner
    FSEL R32, R34, R32, P2                              // keep winning logit
    SEL  R24, R35, R24, P2                              // keep winning token_id
    PLOP3.LUT P0, PT, P0, P1, PT, 0xfc, 0x0             // valid if either lane valid
    MOV R36, UR26                                       // load running best_val
    MOV R37, UR27                                       // load running best_tok
    ISETP.LT.U32.AND P2, PT, R24, R37, P0               // new tok < best_tok?
    FSETP.EQ.FTZ.AND P2, PT, R32, R36, P2               // tie && lower tok
    FSETP.GT.FTZ.OR  P2, PT, R32, R36, P2               // or new val > best_val
    FSEL R36, R32, R36, P2                              // update best_val
    SEL  R37, R24, R37, P2                              // update best_tok
    @P4 R2UR UR26, R36                                  // commit running best_val
    @P4 R2UR UR27, R37                                  // commit running best_tok
    xl_w811_sub_next:
    UIADD3 UR58, UPT, UPT, UR58, -0x1, URZ              // --n_sub
    UISETP.NE.U32.AND UP6, UPT, UR58, URZ, UPT          // preserve UP0/UP2/UP3/UP4/UP5!
    @UP5 UMOV UR34, UR6                                 // XL-5: batched LM stride = die_sms
    @!UP5 UMOV UR34, 0x1                                // non-LM tile stride = 1
    @UP6 UIMAD UR33, UR34, 0x10, UR33                   // next 16-row tile (O:+16, LM:+S*16)
    @UP6 UIADD3 UR49, UPT, UPT, UR49, UR34, URZ         // advance tile_idx
    BRA.U UP6, xl_w811_drain_tmem                       // drain next sub-tile
    BRA.U xl_tq_dequeue                                 // task complete -> dequeue next

    // Cold ln_st cache miss (5% of tasks): wait ln_st_ready[slot_idx], LDS.64 -> UR22:23!
    xl_w811_fetch_ln_st_cold:
    UMOV UR21, UR56                                     // update last_ln_key
    UIMAD UR35, UR52, UR4, UR48                         // epoch = step * n_layers + layer
    ULOP3.LUT UR36, UR35, 0x3, URZ, 0xc0, !UPT          // b_layer = epoch & 3
    USHF.L.U32 UR36, UR36, 0x1, URZ                     // b_layer * 2
    @UP4 UIADD3 UR36, UPT, UPT, UR36, 0x1, URZ          // FC uses slot b*2 + 1
    USHF.R.U32.HI UR37, URZ, 0x2, UR35                  // layer_lap = epoch >> 2
    @UP5 ULOP3.LUT UR36, UR52, 0x1, URZ, 0xc0, !UPT     // LM uses step & 1
    @UP5 UIADD3 UR36, UPT, UPT, UR36, 0x8, URZ          // LM slot = 8 + (step & 1)
    @UP5 USHF.R.U32.HI UR37, URZ, 0x1, UR52             // lm_lap = step >> 1
    USHF.L.U32 UR37, UR37, 0x1f, URZ                    // shift lap bit to MSB
    MOV R25, UR37                                       // phase bit for TRYWAIT
    ULEA UR36, UR36, UR16, 0x3                          // SMEM + slot_idx * 8
    xl_w811_wait_ln_st:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR36+0x2c8], R25  // poll ln_st_ready[slot_idx]
    @!P0 BRA.U.ANY xl_w811_wait_ln_st                   // spin until W15 publishes {s,-mu*s}
    LDS.64 R34, [UR36+0xb80]                            // load {s, neg_t}
    R2UR UR22, R34                                      // cache s in UR22
    R2UR UR23, R35                                      // cache neg_t in UR23
    BRA.U xl_w811_apply_ln_st                           // apply deferred-LN affine

    // ---- QKV Epilogue (kind == 0): Q-first [Q,K,V] -> direct out_row_base*2 STG.E.64! ----
    xl_epi_qkv:
    SHFL.DOWN PT, R33, R32, 0x1, 0x1f                   // gather odd row F32
    F2FP.BF16.F32.PACK_AB R36, R33, R32                 // pack 2 rows -> BF16x2
    HSET2.BF16_V2.EQ.AND R23, R36, RZ.H0_H0, PT         // detect exact +0.0 sentinel
    LOP3.LUT R36, R36, 0x80008000, R23, 0xf8, !PT       // map +0.0 -> -0.0 (0x8000)
    SHFL.DOWN PT, R37, R36, 0x2, 0x1f                   // gather rows 2..3 into lane 0
    UIMAD UR35, UR48, 0x2000, UR54                      // layer * 0x2000 + act_set_off
    UIADD3 UR35, UPT, UPT, UR35, 0x13e000, URZ          // + qkv_out base (0x13e000)
    USHF.L.U32 UR36, UR33, 0x1, URZ                     // Q-first [Q,K,V]: exact byte offset = out_row_base * 2!
    UIADD3 UR35, UPT, UPT, UR35, UR36, URZ              // qkv_out[l] + out_row_base*2
    MOV R30, UR35                                       // offset -> R30
    IADD3 R30, P0, PT, R30, UR10, RZ                    // &qkv_out[l][row] lo
    IADD3.X R31, PT, PT, RZ, UR11, RZ, P0, !PT          // &qkv_out[l][row] hi
    @P4 STG.E.64.STRONG.GPU desc[UR42][R30.64], R36     // write 4 BF16s (L2::evict_last)
    BRA.U xl_w811_sub_next                              // next sub-tile

    // ---- Unified 4w/12w Pre-Issued UTMALDG.2D (SWIZZLE_128B) + HMMA.16816 Split-K MHA (KIND_ATTN == 1) ----
    // TaskDesc: UR48=layer, UR49=hd, UR50=n_splits, UR51=sp, UR52=step, UR54=act_set_off (W8..11 only).
    // Preserves UR0..11, UR16..27 (W0..7 saves UR26:27), UR29, UR31..32, UR42..45, R16..21, P3..P5.
    // Updates UR28 (12w w011_bar_phase) or UR30 (4w w811_bar_phase) twice & SMEM[+0x0a80+warp*4] attn_kv_ph.
    xl_mha_hmma:
    UMOV UR33, UR48                                     // UR33 = layer
    UMOV UR34, UR49                                     // UR34 = hd
    UMOV UR35, UR52                                     // UR35 = step
    UMOV UR61, UR51                                     // UR61 = sp (0..n_splits-1)
    UMOV UR39, UR54                                     // UR39 = act_set_off (W8..11 only)
    LDCU UR58, c[0x0][0x5ec]                            // pos
    UIADD3 UR58, UPT, UPT, UR58, UR35, URZ              // UR58 = cur_pos = total_past = pos + step
    UISETP.EQ.U32.AND UP0, UPT, UR58, URZ, UPT          // cur_pos == 0 -> skip past TMA/HMMA!
    BRA.U UP0, xl_mha_pos0_fast                         // cur_pos==0 -> O=V_cur fast path
    UIADD3 UR46, UPT, UPT, UR58, -0x1, URZ              // past_m1 = cur_pos - 1 (>= 0)
    USHF.R.U32.HI UR46, URZ, 0x6, UR46                  // tc_m1 = past_m1 >> 6 (0..15)
    UIADD3 UR47, UPT, UPT, UR46, 0x1, URZ               // tc = tc_m1 + 1 (1..16)
    USHF.L.U32 UR46, UR46, 0x1, URZ                     // tc_m1 * 2 B LUT byte offset
    LDCU.U16 UR46, c[0x3][UR46+0x08d0]                  // (cps << 8) | n_splits
    ULOP3.LUT UR13, UR46, 0xff, URZ, 0xc0, !UPT         // UR13 = n_splits (1..3)
    USHF.R.U32.HI UR46, URZ, 0x8, UR46                  // cps (1..6 chunks per split)
    UIADD3 UR48, UPT, UPT, UR13, -0x1, -UR61            // rev_sp = n_splits - 1 - sp
    UIMAD UR60, UR48, UR46, URZ                         // UR60 = ch_start = rev_sp * cps
    UIADD3 UR15, UPT, UPT, UR47, -UR60, URZ             // rem_ch = tc - ch_start (>= 1)
    UISETP.LT.U32.AND UP0, UPT, UR15, UR46, UPT         // rem_ch < cps?
    USEL UR15, UR15, UR46, UP0                          // UR15 = n_ch = min(rem_ch, cps) (1..6)
    UISETP.GE.U32.AND UP5, UPT, UR15, 0x2, UPT          // UP5 = 12-warp mode (n_ch >= 2)
    UISETP.LT.U32.AND UP6, UPT, UR17, 0x8, UPT          // UP6 = (warp < 8) (W0..7 helper)
    // Team id: W0..3->0, W4..7->1, W8..11->2; w_idx: W8..11->q (0..3), W0..7->4+warp (4..11).
    UMOV UR38, 0x2                                      // default team=2 (W8..11)
    UMOV UR40, UR18                                     // default w_idx=q (0..3)
    @UP6 USHF.R.U32.HI UR38, URZ, 0x2, UR17             // W0..3->team 0, W4..7->team 1
    @UP6 UIADD3 UR40, UPT, UPT, UR17, 0x4, URZ          // W0..7 w_idx = 4 + warp (4..11)
    // Phase 0: Pre-issue ALL n_ch (1..4) KV 2D TMA loads (SWIZZLE_128B, L2::evict_first!) BEFORE polling Q/K/V!
    UIMAD UR36, UR33, UR7, UR34                         // l * n_h + hd
    USHF.L.U32 UR36, UR36, 0x1, URZ                     // plane_k
    UIMAD UR36, UR36, UR3, URZ                          // plane_k * max_ctx
    ULEA UR36, UR60, UR36, 0x6                          // UR36 = y_k_base = plane_k*max_ctx + ch_start*64
    UIADD3 UR37, UPT, UPT, UR36, UR3, URZ               // UR37 = y_v_base = y_k_base + max_ctx
    LDCU.64 UR56, c[0x0][0x348]                         // &mw0
    UIMAD.WIDE.U32 UR56, UR24, 0x80, UR56               // &mw[side]
    UIADD3.64 UR56, UPT, UPT, UR56, 0x100, URZ          // UR56:57 = &mkv[side]
    UISETP.EQ.U32.AND UP0, UPT, UR18, URZ, UPT          // UP0 = (q == 0: lead warp of each team)
    BRA.U !UP0, xl_mha_skip_tma_pre                     // non-lead warps skip TMA pre-issue
    UMOV UR54, URZ                                      // TMA coord0 = 0
    MOV R22, 0x4000                                     // expect_tx = 16 KiB (8 KiB K + 8 KiB V)
    // 6-slot double-buffered 3-team: T2(W8)->0,3; T0(W0)->1,4; T1(W4)->2,5 (up to 2 pre-issues/team).
    UISETP.EQ.U32.AND UP1, UPT, UR38, 0x2, UPT          // team == 2 (W8..11)?
    UIADD3 UR41, UPT, UPT, UR38, 0x1, URZ               // T0->1, T1->2
    @UP1 UMOV UR41, URZ                                 // T2->0
    UISETP.LT.U32.AND UP1, UPT, UR41, UR15, UPT         // team_first < n_ch?
    BRA.U !UP1, xl_mha_skip_tma_pre                     // no chunk assigned to this team
    ULEA UR52, UR41, UR16, 0xe                          // UR16 + s * 0x4000
    UIADD3 UR52, UPT, UPT, UR52, 0x18000, URZ           // &attn_smem[s][0]
    ULEA UR53, UR41, UR16, 0x3                          // UR16 + s * 8
    UIADD3 UR53, UPT, UPT, UR53, 0x320, URZ             // &attn_kv[s] (mbar 100..105)
    ULEA UR55, UR41, UR36, 0x6                          // y_k = y_k_base + s * 64
    @P4 SYNCS.ARRIVE.TRANS64 RZ, [UR53], R22            // expect_tx 16 KiB (K+V) on attn_kv
    UTMALDG.2D [UR52], [UR56], desc[UR44]               // TMA K chunk (SWIZZLE_128B)
    UIADD3 UR52, UPT, UPT, UR52, 0x2000, URZ            // v_s
    ULEA UR55, UR41, UR37, 0x6                          // y_v = y_v_base + s * 64
    UTMALDG.2D [UR52], [UR56], desc[UR44]               // TMA V chunk (SWIZZLE_128B)
    // Pre-issue 2nd slot (team_first + 3) iff team_first + 3 < n_ch!
    UIADD3 UR41, UPT, UPT, UR41, 0x3, URZ               // 2nd double-buffer slot = s + 3
    UISETP.LT.U32.AND UP1, UPT, UR41, UR15, UPT         // s + 3 < n_ch?
    BRA.U !UP1, xl_mha_skip_tma_pre                     // no 2nd chunk to pre-issue
    ULEA UR52, UR41, UR16, 0xe                          // UR16 + s * 0x4000
    UIADD3 UR52, UPT, UPT, UR52, 0x18000, URZ           // &attn_smem[s][0]
    ULEA UR53, UR41, UR16, 0x3                          // UR16 + s * 8
    UIADD3 UR53, UPT, UPT, UR53, 0x320, URZ             // &attn_kv[s] (mbar 100..105)
    ULEA UR55, UR41, UR36, 0x6                          // y_k = y_k_base + s * 64
    @P4 SYNCS.ARRIVE.TRANS64 RZ, [UR53], R22            // expect_tx 16 KiB (K+V)
    UTMALDG.2D [UR52], [UR56], desc[UR44]               // TMA K chunk #2
    UIADD3 UR52, UPT, UPT, UR52, 0x2000, URZ            // &attn_smem[s][0x2000] (V)
    ULEA UR55, UR41, UR37, 0x6                          // y_v = y_v_base + s * 64
    UTMALDG.2D [UR52], [UR56], desc[UR44]               // TMA V chunk #2

    // ---- MHA Phase 1: Q_cur Poll (W8 Only) & 4w/12w Barrier Sync ----
    xl_mha_skip_tma_pre:
    // Hoist Phase 2 invariants BEFORE Phase 1 so they hide behind xl_mha_poll_qkv / w811_bar!
    SHF.R.U32.HI R88, RZ, 0x2, R17                      // R88 = g = lane >> 2 (0..7)
    LOP3.LUT R89, R17, 0x3, RZ, 0xc0, !PT               // R89 = tid4 = lane & 3 (0..3)
    SHF.L.U32 R90, R89, 0x3, RZ                         // R90 = p_src0 = tid4 << 3 (0,8,16,24)
    ULEA UR46, UR17, UR16, 0x2                          // &attn_kv_ph[warp] (+0x0a80)
    LDS R22, [UR46+0x0a80]                              // Load persistent per-warp attn_kv_ph
    LDCU UR46, c[0x3][0x87c]                            // -1e30f
    MOV R36, UR46                                       // m = -1e30f
    MOV R37, RZ                                         // l = 0.0f (adjacent to m for STS.64!)
    // 6-slot ping-pong init: UR41 = s = team_first, UR14 = c = team_first (T2->0, T0->1, T1->2).
    UISETP.EQ.U32.AND UP0, UPT, UR38, 0x2, UPT          // team == 2 (W8..11)?
    UIADD3 UR41, UPT, UPT, UR38, 0x1, URZ               // T0->slot 1, T1->slot 2
    @UP0 UMOV UR41, URZ                                 // T2->slot 0
    UMOV UR14, UR41                                     // init c = team_first
    UPLOP3.LUT UP4, UPT, UPT, UPT, UPT, 0xff, 0x0       // UP4 = 1 (O empty -> iter-0 fast path!)
    R2UR UR12, R22                                      // UR12 bits 0..5=kv_ph, bit6=team_bar_ph

    // Phase 1: zero-sleep Q/K_cur/V_cur poll (W8..10; K/V only on sp==0) + sync bar.
    BRA.U UP6, xl_mha_pa_bar                            // W0..7 skips Q poll -> barrier
    UISETP.EQ.U32.AND UP0, UPT, UR18, URZ, UPT          // ONLY W8 polls Q[hd] (0 K/V wait here!)
    BRA.U !UP0, xl_mha_pa_bar                           // W9..11 skip Q poll -> barrier
    UIMAD UR46, UR33, 0x2000, UR39                      // layer * 0x2000 + act_set_off
    UIADD3 UR46, UPT, UPT, UR46, 0x13e000, URZ          // qkv_out[l]
    ULEA UR46, UR34, UR46, 0x7                          // + hd * 128 B (Q-first segment-major!)
    SHF.L.U32 R24, R17, 0x2, RZ                         // lane * 4 B
    IADD3 R25, R24, UR46, RZ                            // qkv_out + hd*128 + lane*4
    IADD3 R26, P0, PT, R25, UR10, RZ                    // &Q[hd][2*lane] lo
    IADD3.X R27, PT, PT, RZ, UR11, RZ, P0, !PT          // &Q[hd][2*lane] hi
    xl_mha_poll_qkv:
    LDG.E.STRONG.GPU R44, desc[UR42][R26.64]            // poll 2 BF16s of Q[hd]
    VIMNMX.U16x2 R23, PT, PT, R44, 0x10001, PT          // min U16x2 vs 0x10001 sentinel
    ISETP.NE.U32.AND P0, PT, R23, 0x10001, PT           // still unwritten (+0.0)?
    @P0 BRA.U.ANY xl_mha_poll_qkv                       // spin until Q[hd] ready
    STS [R24+UR16+0x500], R44                           // q_smem (+0x500)
    xl_mha_pa_bar:
    UIADD3 UR50, UPT, UPT, UR16, 0x118, URZ             // 4w w811_bar (+0x118)
    @UP5 UIADD3 UR50, UPT, UPT, UR16, 0x318, URZ        // 12w w011_bar (+0x318)
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR50], RZ        // arrive w811_bar or w011_bar
    USEL UR46, UR28, UR30, UP5                          // select 12w or 4w bar phase
    MOV R25, UR46                                       // phase bit for TRYWAIT
    xl_mha_wait_pa:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR50], R25      // wait Q broadcast bar
    @!P0 BRA.U.ANY xl_mha_wait_pa                       // spin until all team warps arrive
    @UP5 ULOP3.LUT UR28, UR28, 0x80000000, URZ, 0x3c, !UPT  // flip 12w w011_bar phase
    @!UP5 ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT  // flip 4w w811_bar phase

    // ---- MHA Phase 2: Load Q, SWIZZLE_128B KV LDSM & HMMA.16816 Online Softmax Loop ----
    // Phase 2: Load Q (8x LDS, 1 head replicated across all 8 HMMA N-cols); invariants hoisted pre-Phase-1.
    SHF.L.U32 R24, R89, 0x2, RZ                         // R24 = tid4 * 4 B (0,4,8,12)
    LDS R64, [R24+UR16+0x500] {S4 W0 R- B0,1,2,3,4,5}   // Q[2t,   2t+1]
    LDS R65, [R24+UR16+0x510] {S4 W0 R- B-}             // Q[2t+8, 2t+9]
    LDS R66, [R24+UR16+0x520] {S4 W0 R- B-}             // Q[2t+16..17]
    LDS R67, [R24+UR16+0x530] {S4 W0 R- B-}             // Q[2t+24..25]
    LDS R68, [R24+UR16+0x540] {S4 W1 R- B-}             // Q[2t+32..33]
    LDS R69, [R24+UR16+0x550] {S4 W1 R- B-}             // Q[2t+40..41]
    LDS R70, [R24+UR16+0x560] {S4 W1 R- B-}             // Q[2t+48..49]
    LDS R71, [R24+UR16+0x570] {S1 W1 R- B-}             // Q[2t+56..57]
    UISETP.GE.U32.AND UP0, UPT, UR14, UR15, UPT         // team_first >= n_ch -> skip loop!
    BRA.U UP0, xl_mha_after_slots                       // team has 0 chunks -> spill zero

    xl_mha_slot_loop:
    // Wait attn_kv[s] (mbar 100..103) using per-warp phase bit (UR12 >> s) & 1, then flip bit s.
    ULEA UR53, UR41, UR16, 0x3                          // UR16 + s * 8
    USHF.R.U32.HI UR46, URZ, UR41, UR12                 // extract attn_kv[s] phase bit
    USHF.L.U32 UR46, UR46, 0x1f, URZ                    // shift phase bit to MSB
    MOV R23, UR46                                       // phase bit for TRYWAIT
    UBMSK UR46, UR41, 0x1                               // 1 << s
    ULOP3.LUT UR12, UR12, UR46, URZ, 0x3c, !UPT         // flip slot s phase bit
    // Compute warp_tok0 = (ch_start + c)*64 + q*16 & valid_tokens = clamp(total_tokens - warp_tok0, 0, 16)
    UIADD3 UR53, UPT, UPT, UR60, UR14, URZ              // ch_start + c
    USHF.L.U32 UR53, UR53, 0x6, URZ                     // (ch_start + s) * 64
    ULEA UR53, UR18, UR53, 0x4                          // UR53 = warp_tok0
    ULEA UR52, UR41, UR16, 0xe                          // UR16 + s * 0x4000
    ULEA UR52, UR18, UR52, 0xb                          // UR52 = UR16 + s*0x4000 + q*0x800
    MOV R26, UR58                                       // total_past = cur_pos (tokens 0..cur_pos-1)
    IADD3 R26, R26, -UR53, RZ                           // total_past - warp_tok0
    VIMNMX.RELU R26, PT, PT, R26, 0x10, PT              // R26 = valid_tokens in [0, 16]
    ISETP.EQ.U32.AND P0, PT, R26, RZ, PT                // valid_tokens == 0?
    VOTEU.ANY UP2, P0                                   // UP2 = (valid_tokens == 0)
    // Compute SWIZZLE_128B LDSM offsets for K (R28, R24, R25, R27) & V (R29) using scratch R33..R35.
    IADD3 R33, R26, -0x1, RZ                            // max_row = valid_tokens - 1
    LOP3.LUT R28, R17, 0xf, RZ, 0xc0, !PT               // K row = lane & 15
    VIMNMX.U32 R28, PT, PT, R28, R33, PT                // clamped K row
    SHF.R.U32.HI R34, RZ, 0x4, R17                      // lane >> 4
    LOP3.LUT R35, R28.reuse, 0x7, R34, 0x6a, !PT        // K swiz_col = (row & 7) ^ (lane>>4)
    SHF.L.U32 R35, R35, 0x4, RZ                         // K swiz_col * 16 B
    SHF.L.U32 R28, R28, 0x7, RZ                         // row * 128 (avoids MIXED LEA_0211!)
    IADD3 R28, R28, R35, RZ                             // R28 = K k_slice=0 off
    LOP3.LUT R35, R17, 0x7, RZ, 0xc0, !PT               // lane & 7
    SHF.L.U32 R29, R34, 0x3, RZ                         // V MT88 row = ((lane>>4)<<3) | (lane&7)
    IADD3 R29, R29, R35, RZ                             // (avoids MIXED LEA_0211!)
    VIMNMX.U32 R29, PT, PT, R29, R33, PT                // clamped V row
    SHF.R.U32.HI R35, RZ, 0x3, R17                      // lane >> 3
    LOP3.LUT R35, R35, 0x1, RZ, 0xc0, !PT               // (lane>>3) & 1
    LOP3.LUT R35, R29.reuse, 0x7, R35, 0x6a, !PT        // V swiz_col
    SHF.L.U32 R35, R35, 0x4, RZ                         // V swiz_col * 16 B
    SHF.L.U32 R29, R29, 0x7, RZ                         // row * 128 (avoids MIXED LEA_0211!)
    IADD3 R29, R29, R35, RZ                             // R29 = V v_col_tile=0 off
    LOP3.LUT R24, R28.reuse, 0x20, RZ, 0x3c, !PT        // K k_slice=1
    LOP3.LUT R25, R28.reuse, 0x40, RZ, 0x3c, !PT        // K k_slice=2
    LOP3.LUT R27, R28, 0x60, RZ, 0x3c, !PT              // K k_slice=3
    ULEA UR55, UR41, UR16, 0x3                          // SMEM + s * 8
    xl_mha_wait_kv:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR55+0x320], R23  // wait attn_kv[s] TMA done
    @!P0 BRA.U.ANY xl_mha_wait_kv                       // spin until K+V chunk lands
    BRA.U UP2, xl_mha_next_slot                         // valid_tokens == 0 -> skip slot!
    LDSM.16.M88.4 R32, [R28+UR52+0x18000] {S4 W0 R- B0,1,2,3,4,5}  // load K slice 0 (W0; drain B0..5)
    LDSM.16.M88.4 R40, [R24+UR52+0x18000] {S4 W0 R- B-}  // load K slice 1 (W0)
    LDSM.16.M88.4 R72, [R25+UR52+0x18000] {S4 W0 R- B-}  // load K slice 2 (W0)
    LDSM.16.M88.4 R76, [R27+UR52+0x18000] {S1 W0 R- B-}  // load K slice 3 (W0)
    IADD3 R30, R88.reuse, 0x8, RZ                       // row index g + 8
    ISETP.LT.U32.AND P0, PT, R88, R26.reuse, PT         // P0 = (g < valid_tokens)
    ISETP.LT.U32.AND P1, PT, R30, R26, PT               // P1 = (g+8 < valid_tokens)
    // Precompute V tile 1/2 offsets into dead R31/R30 (never clobber R32..35 from LDSM R32!).
    LOP3.LUT R31, R29.reuse, 0x20, RZ, 0x3c, !PT        // V tile 1 (R31 dead after 2126 B0..5)
    LOP3.LUT R30, R29.reuse, 0x40, RZ, 0x3c, !PT        // V tile 2 (R30 dead after ISETP P1)
    HMMA.16816.F32.BF16 R44, R32, R64, RZ               // k_slice=0 (reads R32..35)
    HMMA.16816.F32.BF16 R24, R72, R68, RZ               // k_slice=2
    LDSM.16.MT88.4 R80, [R30+UR52+0x1a000] {S4 W2 R- B-}  // load V tile 2 transposed (W2)
    LDSM.16.MT88.4 R84, [R29+UR52+0x1a000] {S1 W3 R- B-}  // load V tile 0 transposed (W3)
    HMMA.16816.F32.BF16 R44, R40, R66, R44              // k_slice=1
    HMMA.16816.F32.BF16 R24, R76, R70, R24              // k_slice=3
    LOP3.LUT R33, R29, 0x60, RZ, 0x3c, !PT              // V tile 3 (R33 dead after HMMA #1; hides in HMMA #4!)
    IMAD.MOV.U32 R28, RZ, RZ, -0xeb60d36                // -1e30f
    FADD.FTZ R44, R44, R24                              // S[g]   (all N cols identical!)
    FADD.FTZ R46, R46, R26                              // S[g+8]
    // Issue V tile 1/3 LDSMs AFTER FADD so HMMA #3/#4 finish reading R40/R76 (0 WAR hazard!).
    LDSM.16.MT88.4 R40, [R31+UR52+0x1a000] {S4 W0 R- B-}  // load V tile 1 transposed (W0)
    LDSM.16.MT88.4 R76, [R33+UR52+0x1a000] {S1 W1 R- B-}  // load V tile 3 transposed (W1)
    FMUL.FTZ R44, R44, 0.180336877703666687             // * log2(e) * 0.125
    FMUL.FTZ R46, R46, 0.180336877703666687             // S[g+8] * log2(e) * 0.125
    FSEL R44, R44, R28.reuse, P0                        // mask invalid g -> -1e30f
    FSEL R46, R46, R28, P1                              // mask invalid g+8 -> -1e30f
    // 1-scalar max butterfly (3 stages)
    FMNMX.FTZ R32, R44, R46, !PT                        // local max(S[g], S[g+8])
    SHFL.BFLY PT, R72, R32, 0x4, 0x1f                   // max butterfly xor 4
    FMNMX.FTZ R32, R32, R72, !PT                        // merge max xor 4
    SHFL.BFLY PT, R72, R32, 0x8, 0x1f                   // max butterfly xor 8
    FMNMX.FTZ R32, R32, R72, !PT                        // merge max xor 8
    SHFL.BFLY PT, R72, R32, 0x10, 0x1f                  // max butterfly xor 16
    FMNMX.FTZ R32, R32, R72, !PT                        // R32 = tile_max
    BRA.U !UP4, xl_mha_accum_softmax                    // O already init -> accum softmax
    // Iter-0 fast path (UP4 == 1): skip FMNMX3, alpha EX2, 8x FMUL2, and FFMA!
    MOV R36, R32                                        // m = tile_max
    FADD.FTZ R44, R44, -R32.reuse                       // S[g] - m
    FADD.FTZ R46, R46, -R32                             // S[g+8] - m
    MUFU.EX2 R44, R44                                   // P[g]
    MUFU.EX2 R46, R46                                   // P[g+8]
    @!P0 MOV R44, RZ                                    // zero masked P[g]
    @!P1 MOV R46, RZ                                    // zero masked P[g+8]
    FADD.FTZ R32, R44, R46                              // local sum P[g] + P[g+8]
    SHFL.BFLY PT, R72, R32, 0x4, 0x1f                   // sum butterfly xor 4
    FADD.FTZ R32, R32, R72                              // merge sum xor 4
    SHFL.BFLY PT, R72, R32, 0x8, 0x1f                   // sum butterfly xor 8
    FADD.FTZ R32, R32, R72                              // merge sum xor 8
    SHFL.BFLY PT, R72, R32, 0x10, 0x1f                  // sum butterfly xor 16
    FADD.FTZ R37, R32, R72                              // l = tile_sum
    F2FP.BF16.F32.PACK_AB R44, R46, R44                 // {P[g], P[g+8]} BF16x2
    IADD3 R34, R90, 0x4, RZ                             // p_src1 = p_src0 + 4
    SHFL.IDX PT, R32, R44, R90, 0x1f                    // {P[2*tid4],   P[2*tid4+8]}
    SHFL.IDX PT, R35, R44, R34, 0x1f                    // {P[2*tid4+1], P[2*tid4+9]}
    PRMT R74, R32.reuse, 0x5410, R35.reuse              // P_bf16x2.x (tokens 0..7)
    PRMT R75, R32, 0x7632, R35                          // P_bf16x2.y (tokens 8..15)
    HMMA.16816.F32.BF16 R52, R40, R74.reuse, RZ         // V dims 16..31 (no O zero-init!)
    HMMA.16816.F32.BF16 R60, R76, R74.reuse, RZ         // V dims 48..63
    HMMA.16816.F32.BF16 R48, R84, R74.reuse, RZ         // V dims  0..15
    HMMA.16816.F32.BF16 R56, R80, R74, RZ               // V dims 32..47
    UPLOP3.LUT UP4, UPT, UPT, UPT, UPT, 0x0, 0x0        // UP4 = 0 (O is now initialized!)
    BRA.U xl_mha_next_slot                              // advance to next KV slot
    xl_mha_accum_softmax:
    FMNMX.FTZ R32, R36, R32, !PT                        // R32 = m_new = max(m_old, tile_max)
    FADD.FTZ R30, R36, -R32.reuse                       // m_old - m_new
    FADD.FTZ R44, R44, -R32.reuse                       // S[g] - m_new
    FADD.FTZ R46, R46, -R32                             // S[g+8] - m_new
    MUFU.EX2 R30, R30                                   // alpha = exp2(m_old - m_new)
    MOV R36, R32                                        // m = m_new
    MUFU.EX2 R44, R44                                   // P[g]
    MOV R31, R30                                        // {R30, R31} = {alpha, alpha}
    MUFU.EX2 R46, R46                                   // P[g+8]
    FMUL2.FTZ R48, R48.F32x2.HI_LO, R30.reuse.F32x2.HI_LO  // O[0..7] *= alpha
    FMUL2.FTZ R50, R50.F32x2.HI_LO, R30.reuse.F32x2.HI_LO  // O[8..15] *= alpha
    FMUL2.FTZ R52, R52.F32x2.HI_LO, R30.reuse.F32x2.HI_LO  // O[16..23] *= alpha
    FMUL2.FTZ R54, R54.F32x2.HI_LO, R30.reuse.F32x2.HI_LO  // O[24..31] *= alpha
    FMUL2.FTZ R56, R56.F32x2.HI_LO, R30.reuse.F32x2.HI_LO  // O[32..39] *= alpha
    FMUL2.FTZ R58, R58.F32x2.HI_LO, R30.reuse.F32x2.HI_LO  // O[40..47] *= alpha
    FMUL2.FTZ R60, R60.F32x2.HI_LO, R30.reuse.F32x2.HI_LO  // O[48..55] *= alpha
    FMUL2.FTZ R62, R62.F32x2.HI_LO, R30.reuse.F32x2.HI_LO  // O[56..63] *= alpha
    @!P0 MOV R44, RZ                                    // zero masked P[g]
    @!P1 MOV R46, RZ                                    // zero masked P[g+8]
    FADD.FTZ R32, R44, R46                              // local sum P[g] + P[g+8]
    SHFL.BFLY PT, R72, R32, 0x4, 0x1f                   // sum butterfly xor 4
    FADD.FTZ R32, R32, R72                              // merge sum xor 4
    SHFL.BFLY PT, R72, R32, 0x8, 0x1f                   // sum butterfly xor 8
    FADD.FTZ R32, R32, R72                              // merge sum xor 8
    SHFL.BFLY PT, R72, R32, 0x10, 0x1f                  // sum butterfly xor 16
    FADD.FTZ R32, R32, R72                              // tile_sum in R32
    FFMA.FTZ R37, R37, R30, R32                         // l = l * alpha + tile_sum
    F2FP.BF16.F32.PACK_AB R44, R46, R44                 // {P[g], P[g+8]} BF16x2
    IADD3 R34, R90, 0x4, RZ                             // p_src1 = p_src0 + 4
    SHFL.IDX PT, R32, R44, R90, 0x1f                    // {P[2*tid4],   P[2*tid4+8]}
    SHFL.IDX PT, R35, R44, R34, 0x1f                    // {P[2*tid4+1], P[2*tid4+9]}
    PRMT R74, R32.reuse, 0x5410, R35.reuse              // P_bf16x2.x (tokens 0..7)
    PRMT R75, R32, 0x7632, R35                          // P_bf16x2.y (tokens 8..15)
    HMMA.16816.F32.BF16 R52, R40, R74.reuse, R52        // V dims 16..31
    HMMA.16816.F32.BF16 R60, R76, R74.reuse, R60        // V dims 48..63
    HMMA.16816.F32.BF16 R48, R84, R74.reuse, R48        // V dims  0..15
    HMMA.16816.F32.BF16 R56, R80, R74, R56              // V dims 32..47
    xl_mha_next_slot:
    UIADD3 UR52, UPT, UPT, UR14, 0x6, URZ               // next_c = c + 6
    UISETP.LT.U32.AND UP0, UPT, UR52, UR15, UPT         // next_c < n_ch -> reuse slot s!
    BRA.U !UP0, xl_mha_adv_chunk                        // no future chunk reuses slot s
    ULEA UR53, UR38, UR16, 0x3                          // SMEM + team * 8
    UIADD3 UR53, UPT, UPT, UR53, 0x350, URZ             // &team_bar[team] (mbar 106..108)
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR53], RZ        // arrive team_bar[team]
    USHF.R.U32.HI UR46, URZ, 0x6, UR12                  // team_bar phase bit (bit 6 of UR12)
    USHF.L.U32 UR46, UR46, 0x1f, URZ                    // shift team_bar phase to MSB
    MOV R23, UR46                                       // phase bit for TRYWAIT
    ULOP3.LUT UR12, UR12, 0x40, URZ, 0x3c, !UPT         // flip team_bar phase bit
    xl_mha_wait_tbar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR53], R23      // sync 4 warps before TMA reuse
    @!P0 BRA.U.ANY xl_mha_wait_tbar                     // spin until team finishes LDSM
    UISETP.EQ.U32.AND UP0, UPT, UR18, URZ, UPT          // lead warp (q == 0) issues next TMA!
    BRA.U !UP0, xl_mha_adv_chunk                        // non-lead warps skip re-issue
    UIADD3 UR55, UPT, UPT, UR14, 0x6, URZ               // next_c = c + 6
    ULEA UR46, UR55, UR36, 0x6                          // y_k = y_k_base + next_c * 64
    ULEA UR47, UR55, UR37, 0x6                          // y_v = y_v_base + next_c * 64
    ULEA UR52, UR41, UR16, 0xe                          // UR16 + s * 0x4000
    UIADD3 UR52, UPT, UPT, UR52, 0x18000, URZ           // &attn_smem[s][0]
    ULEA UR53, UR41, UR16, 0x3                          // UR16 + s * 8
    UIADD3 UR53, UPT, UPT, UR53, 0x320, URZ             // &attn_kv[s]
    UMOV UR54, URZ                                      // coord0 = 0
    UMOV UR55, UR46                                     // coord1 = y_k
    MOV R22, 0x4000                                     // expect_tx = 16 KiB (K+V)
    @P4 SYNCS.ARRIVE.TRANS64 RZ, [UR53], R22            // arm attn_kv[s] for refill
    UTMALDG.2D [UR52], [UR56], desc[UR44]               // refill K chunk next_c
    UIADD3 UR52, UPT, UPT, UR52, 0x2000, URZ            // &attn_smem[s][0x2000] (V)
    UMOV UR55, UR47                                     // coord1 = y_v
    UTMALDG.2D [UR52], [UR56], desc[UR44]               // refill V chunk next_c
    xl_mha_adv_chunk:
    UIADD3 UR14, UPT, UPT, UR14, 0x3, URZ               // c += 3
    UISETP.EQ.U32.AND UP0, UPT, UR38, 0x2, UPT          // flip_sum: T2->3, T0->5, T1->7
    ULEA UR46, UR38, 0x5, 0x1                           // 5 + 2*team (T0=5, T1=7)
    @UP0 UMOV UR46, 0x3                                 // T2 flip_sum = 3 (slots 0<->3)
    UIADD3 UR41, UPT, UPT, UR46, -UR41, URZ             // s = flip_sum - s
    UISETP.LT.U32.AND UP0, UPT, UR14, UR15, UPT         // c < n_ch?
    BRA.U UP0, xl_mha_slot_loop                         // loop next KV slot

    // ---- MHA Phase 3: Spill Partial O/{m,l} to mha_merge & 16-Lane W8 Reduction ----
    xl_mha_after_slots:
    MOV R22, UR12                                       // stage updated attn_kv_ph
    ULEA UR46, UR17, UR16, 0x2                          // &attn_kv_ph[warp] (+0x0a80)
    @P4 STS [UR46+0x0a80], R22                          // Save updated attn_kv_ph

    // Phase 3: Spill O[0..63] (tid4==0, 8 lanes x 8 floats = 0-conflict!) + {m,l} via STS.64 to mha_merge[w_idx].
    UIMAD UR54, UR40, 0x110, UR16                       // SMEM + w_idx * 0x110
    UIADD3 UR54, UPT, UPT, UR54, 0x14800, URZ           // &mha_merge[w_idx]
    ISETP.EQ.U32.AND P0, PT, R89, RZ, PT                // P0 = (tid4 == 0)
    SHF.L.U32 R24, R88, 0x2, RZ                         // g * 4 B
    BRA.U UP4, xl_mha_spill_zero                        // 0 valid slots -> spill O=0, {-1e30f, 0.0f}!
    @P0 STS [R24+UR54], R48                             // spill O[0..7]
    @P0 STS [R24+UR54+0x20], R50                        // spill O[8..15]
    @P0 STS [R24+UR54+0x40], R52                        // spill O[16..23]
    @P0 STS [R24+UR54+0x60], R54                        // spill O[24..31]
    @P0 STS [R24+UR54+0x80], R56                        // spill O[32..39]
    @P0 STS [R24+UR54+0xa0], R58                        // spill O[40..47]
    @P0 STS [R24+UR54+0xc0], R60                        // spill O[48..55]
    @P0 STS [R24+UR54+0xe0], R62                        // spill O[56..63]
    xl_mha_spill_ml:
    @P4 STS.64 [UR54+0x100], R36                        // {m, l} adjacent in R36:R37!
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR50], RZ        // arrive w811_bar or w011_bar
    USEL UR46, UR28, UR30, UP5                          // select 12w or 4w bar phase
    MOV R25, UR46                                       // phase bit for TRYWAIT
    xl_mha_wait_pc:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR50], R25      // wait all warps' spills visible
    @!P0 BRA.U.ANY xl_mha_wait_pc                       // spin until all spills done
    @UP5 ULOP3.LUT UR28, UR28, 0x80000000, URZ, 0x3c, !UPT  // flip 12w w011_bar phase
    @!UP5 ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT  // flip 4w w811_bar phase
    BRA.U UP6, xl_mha_w07_exit                          // W0..7 restore state & exit MHA
    UISETP.EQ.U32.AND UP0, UPT, UR18, URZ, UPT          // is W8 (merge owner)?
    BRA.U !UP0, xl_mha_w911_exit                        // W9..11 exit directly (KV STG moved to Phase 4!)

    // W8: 16-lane merge (4 floats/lane = 64 dims) across n_w = (n_ch==1 ? 4 : n_ch==2 ? 8 : 12) warps.
    UMOV UR46, 0x4                                      // default n_w = 4 warps
    UISETP.EQ.U32.AND UP0, UPT, UR15, 0x2, UPT          // n_ch == 2?
    UISETP.GE.U32.AND UP1, UPT, UR15, 0x3, UPT          // n_ch >= 3?
    @UP0 UMOV UR46, 0x8                                 // n_w = 8 warps
    @UP1 UMOV UR46, 0xc                                 // n_w = 12 warps
    ISETP.LT.U32.AND P0, PT, R17, 0x10, PT              // P0 = (lane < 16)
    ISETP.LT.U32.AND P1, PT, R17, UR46, PT              // P1 = (lane < n_w)
    LDCU UR47, c[0x3][0x87c]                            // -1e30f (hoisted before SHF/IMAD -> 0 NOP S15!)
    MOV R56, UR47                                       // default m_k = -1e30f
    MOV R57, RZ                                         // default l_k = 0.0f
    SHF.L.U32 R24, R17, 0x4, RZ                         // lane * 16 B (0..240 B, 0-way LDS.128!)
    IMAD R26, R17, 0x110, RZ                            // lane * 0x110 (mha_merge stride)
    @P1 LDS.64 R56, [R26+UR16+0x14900] {S4 W0 R- B0,1,2,3,4,5}  // {m_k, l_k} on W0 ONLY
    // Hoist w=0..3 LDS.128 on W1/W2 so MOV R58, R56 never waits on them!
    @P0 LDS.128 R60, [R24+UR16+0x14800] {S4 W1 R- B-}   // load warp 0 partial O (W1)
    @P0 LDS.128 R64, [R24+UR16+0x14910] {S4 W1 R- B-}   // load warp 1 partial O (W1)
    @P0 LDS.128 R68, [R24+UR16+0x14a20] {S4 W2 R- B-}   // load warp 2 partial O (W2)
    @P0 LDS.128 R72, [R24+UR16+0x14b30] {S1 W2 R- B-}   // load warp 3 partial O (W2)
    UISETP.EQ.U32.AND UP0, UPT, UR61, URZ, UPT          // sp == 0 -> pre-issue K_cur, V_cur, Q!
    BRA.U !UP0, xl_mha_w8_no_prekv                      // sp > 0 skips K_cur/V_cur pre-load
    UIMAD UR47, UR33, 0x2000, UR39                      // layer * 0x2000 + act_set_off
    UIADD3 UR47, UPT, UPT, UR47, 0x13e000, URZ          // qkv_out[l]
    UIADD3 UR48, UPT, UPT, UR7, UR34, URZ               // n_h + hd
    ULEA UR47, UR48, UR47, 0x7                          // K_cur[hd] off in ActState
    USHF.L.U32 UR48, UR7, 0x7, URZ                      // n_h * 128 B
    UIADD3 UR48, UPT, UPT, UR47, UR48, URZ              // V_cur[hd] off in ActState
    SHF.L.U32 R25, R17, 0x3, RZ                         // lane * 8 B (preserve R24 = lane*16!)
    @P0 LDS.64 R88, [R25+UR16+0x500] {S4 W0 R- B-}      // Pre-issue Q[4l..4l+3] on W0 (same 25c as R56!)
    IADD3 R44, R25, UR47, RZ                            // K_cur[hd][4l] offset
    IADD3 R44, P1, PT, R44, UR10, RZ                    // &K_cur[hd][4l] lo
    IADD3.X R45, PT, PT, RZ, UR11, RZ, P1, !PT          // &K_cur[hd][4l] (R44:45 free -> 0 read-barrier!)
    @P0 LDG.E.64.STRONG.GPU R84, desc[UR42][R44.64] {S4 W4 R- B-}  // Pre-issue K_cur on disjoint W4!
    IADD3 R46, R25, UR48, RZ                            // V_cur[hd][4l] offset
    IADD3 R46, P1, PT, R46, UR10, RZ                    // &V_cur[hd][4l] lo
    IADD3.X R47, PT, PT, RZ, UR11, RZ, P1, !PT          // &V_cur[hd][4l] (R46:47 free -> 0 read-barrier!)
    @P0 LDG.E.64.STRONG.GPU R86, desc[UR42][R46.64] {S1 W5 R- B-}  // Pre-issue V_cur on disjoint W5!
    xl_mha_w8_no_prekv:
    MOV R58, R56                                        // init m_warp = m_k
    BRA.U !UP5, xl_mha_w8_max_4w                        // n_ch==1 (n_w==4): skip 0x8 and 0x4 SHFL stages!
    SHFL.BFLY PT, R59, R58, 0x8, 0x1f                   // max across 12 warps xor 8
    FMNMX R58, R58, R59, !PT                            // merge m_warp xor 8
    SHFL.BFLY PT, R59, R58, 0x4, 0x1f                   // max across 12 warps xor 4
    FMNMX R58, R58, R59, !PT                            // merge m_warp xor 4
    xl_mha_w8_max_4w:
    SHFL.BFLY PT, R59, R58, 0x2, 0x1f                   // max xor 2
    FMNMX R58, R58, R59, !PT                            // merge m_warp xor 2
    SHFL.BFLY PT, R59, R58, 0x1, 0x1f                   // max xor 1
    FMNMX R58, R58, R59, !PT                            // R58 = m_warp
    FADD.FTZ R56, R56, -R58                             // m_k - m_warp
    MUFU.EX2 R56, R56                                   // R56 = w_k = exp2(m_k - m_warp)
    FMUL.FTZ R57, R57, R56                              // l_k * w_k
    MOV R59, R57                                        // init l_warp
    BRA.U !UP5, xl_mha_w8_sum_4w                        // 4w skips xor 8 & 4 sum
    SHFL.BFLY PT, R76, R59, 0x8, 0x1f                   // sum xor 8
    FADD.FTZ R59, R59, R76                              // merge l_warp xor 8
    SHFL.BFLY PT, R76, R59, 0x4, 0x1f                   // sum xor 4
    FADD.FTZ R59, R59, R76                              // merge l_warp xor 4
    xl_mha_w8_sum_4w:
    SHFL.BFLY PT, R76, R59, 0x2, 0x1f                   // sum xor 2
    FADD.FTZ R59, R59, R76                              // merge l_warp xor 2
    SHFL.BFLY PT, R76, R59, 0x1, 0x1f                   // sum xor 1
    FADD.FTZ R59, R59, R76                              // R59 = l_warp
    MOV R27, 0x1                                        // hoisted before MUFU.RCP!
    MOV R28, 0x2                                        // lane index 2 for SHFL.IDX
    MOV R29, 0x3                                        // lane index 3 for SHFL.IDX
    // Keep O_past unnormalized for Phase 4 (and Split-K); check UP2 = (n_splits == 1).
    UISETP.EQ.U32.AND UP2, UPT, UR13, 0x1, UPT          // UP2 = (n_splits == 1)
    // Merge w=0..3
    SHFL.IDX PT, R76, R56, RZ, 0x1f                     // broadcast w_0
    SHFL.IDX PT, R78, R56, R27, 0x1f                    // broadcast w_1
    SHFL.IDX PT, R80, R56, R28, 0x1f                    // broadcast w_2
    SHFL.IDX PT, R82, R56, R29, 0x1f                    // broadcast w_3
    MOV R77, R76                                        // splat {w_0, w_0}
    MOV R79, R78                                        // splat {w_1, w_1}
    MOV R81, R80                                        // splat {w_2, w_2}
    MOV R83, R82                                        // splat {w_3, w_3}
    FMUL2.FTZ R40, R60.F32x2.HI_LO, R76.F32x2.HI_LO     // O[0..1] = O_w0[0..1] * w_0
    FMUL2.FTZ R42, R62.F32x2.HI_LO, R76.F32x2.HI_LO     // O[2..3] = O_w0[2..3] * w_0
    @P0 FFMA2.FTZ R40, R64.F32x2.HI_LO, R78.F32x2.HI_LO, R40.F32x2.HI_LO  // += O_w1[0..1] * w_1
    @P0 FFMA2.FTZ R42, R66.F32x2.HI_LO, R78.F32x2.HI_LO, R42.F32x2.HI_LO  // += O_w1[2..3] * w_1
    @P0 FFMA2.FTZ R40, R68.F32x2.HI_LO, R80.F32x2.HI_LO, R40.F32x2.HI_LO  // += O_w2[0..1] * w_2
    @P0 FFMA2.FTZ R42, R70.F32x2.HI_LO, R80.F32x2.HI_LO, R42.F32x2.HI_LO  // += O_w2[2..3] * w_2
    @P0 FFMA2.FTZ R40, R72.F32x2.HI_LO, R82.F32x2.HI_LO, R40.F32x2.HI_LO  // += O_w3[0..1] * w_3
    @P0 FFMA2.FTZ R42, R74.F32x2.HI_LO, R82.F32x2.HI_LO, R42.F32x2.HI_LO  // += O_w3[2..3] * w_3
    UISETP.LE.U32.AND UP0, UPT, UR46, 0x4, UPT          // n_w == 4 (done merging)?
    BRA.U UP0, xl_mha_w8_merged                         // skip extra warp groups
    // Loop remaining 4-warp groups (w=4..7, and w=8..11 iff n_w==12).
    UMOV UR54, 0x14c40                                  // &mha_merge[4] SMEM off
    UMOV UR47, 0x4                                      // group start warp = 4
    xl_mha_w8_mgroup:
    UIADD3 UR55, UPT, UPT, UR16, UR54, URZ              // group SMEM base
    @P0 LDS.128 R60, [R24+UR55]                         // load group O[0]
    @P0 LDS.128 R64, [R24+UR55+0x110]                   // load group O[1]
    @P0 LDS.128 R68, [R24+UR55+0x220]                   // load group O[2]
    @P0 LDS.128 R72, [R24+UR55+0x330]                   // load group O[3]
    MOV R27, UR47                                       // idx g + 0
    IADD3 R28, R27, 0x1, RZ                             // idx g + 1
    IADD3 R29, R27, 0x2, RZ                             // idx g + 2
    IADD3 R30, R27, 0x3, RZ                             // idx g + 3
    SHFL.IDX PT, R76, R56, R27, 0x1f                    // broadcast w_{g+0}
    SHFL.IDX PT, R78, R56, R28, 0x1f                    // broadcast w_{g+1}
    SHFL.IDX PT, R80, R56, R29, 0x1f                    // broadcast w_{g+2}
    SHFL.IDX PT, R82, R56, R30, 0x1f                    // broadcast w_{g+3}
    MOV R77, R76                                        // splat w_{g+0}
    MOV R79, R78                                        // splat w_{g+1}
    MOV R81, R80                                        // splat w_{g+2}
    MOV R83, R82                                        // splat w_{g+3}
    @P0 FFMA2.FTZ R40, R60.F32x2.HI_LO, R76.F32x2.HI_LO, R40.F32x2.HI_LO  // += O_{g+0}[0..1] * w
    @P0 FFMA2.FTZ R42, R62.F32x2.HI_LO, R76.F32x2.HI_LO, R42.F32x2.HI_LO  // += O_{g+0}[2..3] * w
    @P0 FFMA2.FTZ R40, R64.F32x2.HI_LO, R78.F32x2.HI_LO, R40.F32x2.HI_LO  // += O_{g+1}[0..1] * w
    @P0 FFMA2.FTZ R42, R66.F32x2.HI_LO, R78.F32x2.HI_LO, R42.F32x2.HI_LO  // += O_{g+1}[2..3] * w
    @P0 FFMA2.FTZ R40, R68.F32x2.HI_LO, R80.F32x2.HI_LO, R40.F32x2.HI_LO  // += O_{g+2}[0..1] * w
    @P0 FFMA2.FTZ R42, R70.F32x2.HI_LO, R80.F32x2.HI_LO, R42.F32x2.HI_LO  // += O_{g+2}[2..3] * w
    @P0 FFMA2.FTZ R40, R72.F32x2.HI_LO, R82.F32x2.HI_LO, R40.F32x2.HI_LO  // += O_{g+3}[0..1] * w
    @P0 FFMA2.FTZ R42, R74.F32x2.HI_LO, R82.F32x2.HI_LO, R42.F32x2.HI_LO  // += O_{g+3}[2..3] * w
    UIADD3 UR54, UPT, UPT, UR54, 0x440, URZ             // advance 4 * 0x110 B
    UIADD3 UR47, UPT, UPT, UR47, 0x4, URZ               // next group += 4 warps
    UISETP.LT.U32.AND UP0, UPT, UR47, UR46, UPT         // more warp groups (g < n_w)?
    BRA.U UP0, xl_mha_w8_mgroup                         // merge next 4-warp group

    // ---- MHA Split-K Merge (sp>0 Publishes Partial; sp==0 Reduces heavy->light & Self-Zeros) ----
    xl_mha_w8_merged:
    SHFL.IDX PT, R58, R58, RZ, 0x1f {S- W0}             // broadcast lane 0 m_past to lanes 0..15 (W0 != W4/W5!)
    SHFL.IDX PT, R59, R59, RZ, 0x1f {S- W0}             // broadcast lane 0 l_past to lanes 0..15 (W0 != W4/W5!)
    BRA.U UP2, xl_mha_phase4_cur                        // n_splits == 1 -> fold K_cur/V_cur directly!
    // Dynamic Split-K: attn_part[epoch_parity][hd][sp] at act_own + 0x5c2000 + ep*0x4600 + hd*0x550 + sp*0x110
    UIMAD UR46, UR35, UR4, UR33                         // epoch = step * n_layers + layer
    ULOP3.LUT UR46, UR46, 0x1, URZ, 0xc0, !UPT          // epoch_parity
    UIMAD UR46, UR46, 0x4600, URZ                       // epoch_parity * 0x4600
    UIADD3 UR46, UPT, UPT, UR46, 0x5c2000, URZ          // + attn_part base (0x5c2000)
    UIMAD UR46, UR34, 0x550, UR46                       // base_hd = attn_part[ep][hd][0]
    UISETP.NE.U32.AND UP0, UPT, UR61, URZ, UPT          // sp > 0 -> publish partial & exit!
    BRA.U !UP0, xl_mha_sp0_merge                        // sp == 0 reduces all splits
    UIMAD UR46, UR61, 0x110, UR46                       // + sp * 0x110
    IADD3 R26, R24, UR46, RZ                            // O_sp[4l] offset
    IADD3 R26, P1, PT, R26, UR10, RZ                    // &attn_part[ep][hd][sp] lo
    IADD3.X R27, PT, PT, RZ, UR11, RZ, P1, !PT          // &attn_part[ep][hd][sp] hi
    MOV R28, UR46                                       // {m_s, l_s} offset
    IADD3 R28, P1, PT, R28, UR10, RZ                    // &attn_part[ep][hd][sp] lo
    IADD3.X R29, PT, PT, RZ, UR11, RZ, P1, !PT          // &attn_part[ep][hd][sp] hi
    FADD2.FTZ.RM R40, R40.F32x2.HI_LO, -0.0             // canonicalize +0.0f -> -0.0f sentinel
    FADD2.FTZ.RM R42, R42.F32x2.HI_LO, -0.0             // canonicalize O[2..3] +0->-0
    FADD2.FTZ.RM R58, R58.F32x2.HI_LO, -0.0             // canonicalize {m, l} +0->-0
    @P0 STG.E.128.STRONG.GPU desc[UR42][R26.64], R40    // publish partial O[0..3]
    @P4 STG.E.64.STRONG.GPU desc[UR42][R28.64+0x100], R58  // publish partial {m_s, l_s}
    IADD3 R30, R84, R86, RZ                             // retire static CFG WAW for pre-issued R84/R86 (sp>0!)
    BRA.U xl_mha_w8_release_exit                        // sp > 0 done -> dequeue next

    xl_mha_sp0_merge:
    UIADD3 UR47, UPT, UPT, UR13, -0x1, URZ              // s = n_splits - 1 .. 1 (heavy splits dispatched first!)
    xl_mha_sp0_loop:
    UIMAD UR54, UR47, 0x110, UR46                       // attn_part[ep][hd][s]
    IADD3 R26, R24, UR54, RZ                            // O_s[4l] offset
    IADD3 R26, P1, PT, R26, UR10, RZ                    // &O_s lo
    IADD3.X R27, PT, PT, RZ, UR11, RZ, P1, !PT          // &O_s hi
    MOV R28, UR54                                       // {m_s, l_s} offset
    IADD3 R28, P1, PT, R28, UR10, RZ                    // &{m_s, l_s} lo
    IADD3.X R29, PT, PT, RZ, UR11, RZ, P1, !PT          // &{m_s, l_s} hi
    xl_mha_sp0_poll:
    @P0 LDG.E.128.STRONG.GPU R64, [R26.64] {S- W2}      // O_s[0..3] (W2 != W4/W5!)
    @P0 LDG.E.64.STRONG.GPU R68, [R28.64+0x100] {S- W3}  // {m_s, l_s} (W3 != W4/W5!)
    @P0 VIMNMX3.U32 R30, R64, R65, R66, PT              // min U32 across O_s[0..2]
    @P0 VIMNMX3.U32 R31, R67, R68, R69, PT              // min U32 across O_s[3], m_s, l_s
    @P0 VIMNMX3.U32 R30, R30, R31, R31, PT              // min U32 across full partial
    ISETP.EQ.U32.AND P1, PT, R30, RZ, P0                // any word still unwritten (0)?
    @P1 BRA.U.ANY xl_mha_sp0_poll                       // spin until split s finishes
    // Self-zero slot for epoch+2 BEFORE writing attn_out!
    @P0 STG.E.128.STRONG.GPU desc[UR42][R26.64], RZ {S- R2}  // self-zero O_s (pin R2)
    @P4 STG.E.64.STRONG.GPU desc[UR42][R28.64+0x100], RZ {S- R3}  // self-zero {m,l} (pin R3)
    // Online softmax update: (R40..43, R58, R59) += (R64..67, R68, R69)
    FMNMX.FTZ R70, R58, R68, !PT                        // m_new
    FADD.FTZ R72, R58, -R70                             // m_cur - m_new
    FADD.FTZ R74, R68, -R70                             // m_ext - m_new
    MUFU.EX2 R72, R72 {S- W0}                           // w_cur (W0 != W4/W5!)
    MUFU.EX2 R74, R74 {S- W1}                           // w_ext (W1 != W4/W5!)
    FMUL.FTZ R59, R59, R72                              // l_cur * w_cur
    FFMA.FTZ R59, R69, R74, R59                         // l_cur = l_cur*w_cur + l_ext*w_ext
    MOV R58, R70                                        // m_cur = m_new
    MOV R73, R72                                        // splat {w_cur, w_cur}
    MOV R75, R74                                        // splat {w_ext, w_ext}
    @P0 FMUL2.FTZ R40, R40.F32x2.HI_LO, R72.F32x2.HI_LO  // O[0..1] *= w_cur
    @P0 FMUL2.FTZ R42, R42.F32x2.HI_LO, R72.F32x2.HI_LO  // O[2..3] *= w_cur
    @P0 FFMA2.FTZ R40, R64.F32x2.HI_LO, R74.F32x2.HI_LO, R40.F32x2.HI_LO  // += O_s[0..1] * w_ext
    @P0 FFMA2.FTZ R42, R66.F32x2.HI_LO, R74.F32x2.HI_LO, R42.F32x2.HI_LO  // += O_s[2..3] * w_ext
    UIADD3 UR47, UPT, UPT, UR47, -0x1, URZ              // --s (next split)
    UISETP.NE.U32.AND UP0, UPT, UR47, URZ, UPT          // more splits (s > 0)?
    BRA.U UP0, xl_mha_sp0_loop                          // merge next split s

    // ---- MHA Phase 4: Fold Current Token (Q.K_cur, V_cur), Publish attn_out & Persist KV ----
    xl_mha_phase4_cur:
    SHF.L.U32 R24, R17, 0x3, RZ                         // R24 = lane * 8 B (0..120 for P0)
    @P0 VIMNMX3.U16x2 R30, R84, 0x10001, R85, PT        // pre-issued K_cur ready?
    @P0 VIMNMX3.U16x2 R31, R86, 0x10001, R87, PT        // pre-issued V_cur ready?
    ISETP.NE.U32.AND P1, PT, R30, 0x10001, P0           // P1 = K_cur pending
    ISETP.NE.U32.AND P2, PT, R31, 0x10001, P0           // P2 = V_cur pending
    @P1 BRA.U.ANY xl_mha_p4_poll_cold                   // K_cur pending -> cold poll
    @P2 BRA.U.ANY xl_mha_p4_poll_cold                   // V_cur pending -> cold poll
    xl_mha_p4_dot:
    SHF.L.U32 R62, R88, 0x10, RZ                        // Q[4l+0]
    LOP3.LUT  R63, R88, 0xffff0000, RZ, 0xc0, !PT       // Q[4l+1]
    SHF.L.U32 R64, R89, 0x10, RZ                        // Q[4l+2]
    LOP3.LUT  R65, R89, 0xffff0000, RZ, 0xc0, !PT       // Q[4l+3]
    SHF.L.U32 R66, R84, 0x10, RZ                        // K_cur[4l+0]
    LOP3.LUT  R67, R84, 0xffff0000, RZ, 0xc0, !PT       // K_cur[4l+1]
    SHF.L.U32 R68, R85, 0x10, RZ                        // K_cur[4l+2]
    LOP3.LUT  R69, R85, 0xffff0000, RZ, 0xc0, !PT       // K_cur[4l+3]
    FMUL.FTZ  R32, R62, R66                             // dot0 = Q[0] * K_cur[0]
    FFMA.FTZ  R32, R63, R67, R32                        // += Q[1] * K_cur[1]
    FFMA.FTZ  R32, R64, R68, R32                        // += Q[2] * K_cur[2]
    FFMA.FTZ  R32, R65, R69, R32                        // += Q[3] * K_cur[3]
    SHF.L.U32 R66, R86, 0x10, RZ                        // V_cur[4l+0] (hoisted before SHFL!)
    LOP3.LUT  R67, R86, 0xffff0000, RZ, 0xc0, !PT       // V_cur[4l+1]
    SHF.L.U32 R68, R87, 0x10, RZ                        // V_cur[4l+2]
    LOP3.LUT  R69, R87, 0xffff0000, RZ, 0xc0, !PT       // V_cur[4l+3]
    SHFL.BFLY PT, R33, R32, 0x8, 0x1f                   // dot butterfly xor 8
    FADD.FTZ  R32, R32, R33                             // merge dot xor 8
    SHFL.BFLY PT, R33, R32, 0x4, 0x1f                   // dot butterfly xor 4
    FADD.FTZ  R32, R32, R33                             // merge dot xor 4
    SHFL.BFLY PT, R33, R32, 0x2, 0x1f                   // dot butterfly xor 2
    FADD.FTZ  R32, R32, R33                             // merge dot xor 2
    SHFL.BFLY PT, R33, R32, 0x1, 0x1f                   // dot butterfly xor 1
    FADD.FTZ  R32, R32, R33                             // Q . K_cur (lanes 0..15)
    FMUL.FTZ  R32, R32, 0.180336877703666687            // s_cur = (Q . K_cur) * log2(e) / 8
    FMNMX.FTZ R33, R58, R32, !PT                        // m_new = max(m_past, s_cur)
    FADD.FTZ  R34, R58, -R33.reuse                      // m_past - m_new
    FADD.FTZ  R36, R32, -R33                            // s_cur - m_new
    MUFU.EX2  R34, R34                                  // w_past
    MUFU.EX2  R36, R36                                  // w_cur
    FFMA.FTZ  R33, R59, R34, R36                        // l_new = l_past * w_past + w_cur
    MUFU.RCP  R33, R33                                  // inv_l = 1 / l_new
    FMUL.FTZ  R34, R34, R33.reuse                       // a_past = w_past * inv_l
    FMUL.FTZ  R36, R36, R33                             // a_cur  = w_cur  * inv_l
    MOV       R35, R34                                  // splat {a_past, a_past}
    MOV       R37, R36                                  // splat {a_cur, a_cur}
    @P0 FMUL2.FTZ R40, R40.F32x2.HI_LO, R34.reuse.F32x2.HI_LO  // O[0..1] *= a_past
    @P0 FMUL2.FTZ R42, R42.F32x2.HI_LO, R34.F32x2.HI_LO  // O[2..3] *= a_past
    @P0 FFMA2.FTZ R40, R66.F32x2.HI_LO, R36.reuse.F32x2.HI_LO, R40.F32x2.HI_LO  // += V_cur[0..1] * a_cur
    @P0 FFMA2.FTZ R42, R68.F32x2.HI_LO, R36.F32x2.HI_LO, R42.F32x2.HI_LO  // += V_cur[2..3] * a_cur
    F2FP.BF16.F32.PACK_AB R40, R41, R40                 // pack O[0..1] -> BF16x2
    F2FP.BF16.F32.PACK_AB R41, R43, R42                 // pack O[2..3] -> BF16x2
    HSET2.BF16_V2.EQ.AND R22, R40, RZ.H0_H0, PT         // detect +0.0 in O[0..1]
    HSET2.BF16_V2.EQ.AND R23, R41, RZ.H0_H0, PT         // detect +0.0 in O[2..3]
    LOP3.LUT R40, R40, 0x80008000, R22, 0xf8, !PT       // map +0.0 -> -0.0 (O[0..1])
    LOP3.LUT R41, R41, 0x80008000, R23, 0xf8, !PT       // map +0.0 -> -0.0 (O[2..3])
    xl_mha_store_attn_bf16:
    UIMAD UR46, UR33, 0x800, UR39                       // layer * 0x800 + act_set_off
    UIADD3 UR46, UPT, UPT, UR46, 0x19e000, URZ          // + attn_out base (0x19e000)
    ULEA UR46, UR34, UR46, 0x7                          // attn_out[l][hd]
    IADD3 R25, R24, UR46, RZ                            // R24 = lane * 8 B
    IADD3 R26, P1, PT, R25, UR10, RZ                    // &attn_out[l][hd][4l] lo
    IADD3.X R27, PT, PT, RZ, UR11, RZ, P1, !PT          // &attn_out[l][hd][4l] hi
    @P0 STG.E.64.STRONG.GPU desc[UR42][R26.64], R40     // Publish attn_out FIRST (unblocks O ASAP!)
    // Persist K_cur (R72:73) & V_cur (R74:75) to KV cache GMEM (off O's critical path!)
    UIMAD UR47, UR33, UR7, UR34                         // l * n_h + hd
    USHF.L.U32 UR47, UR47, 0x1, URZ                     // plane_k
    UIMAD UR47, UR47, UR3, UR58                         // plane_k * max_ctx + cur_pos
    UIADD3.64 UR50, UPT, UPT, UR10, 0x5d0000, URZ       // KV cache base (+0x5d0000)
    UIMAD.WIDE.U32 UR50, UR47, 0x80, UR50               // &kv_K[l][hd][cur_pos][0]
    IADD3 R26, P1, PT, R24, UR50, RZ                    // &kv_K[l][hd][cur_pos][4l] lo
    IADD3.X R27, PT, PT, RZ, UR51, RZ, P1, !PT          // &kv_K[l][hd][cur_pos][4l] hi
    @P0 STG.E.64.STRONG.GPU desc[UR44][R26.64], R84     // Write K_cur (L2::evict_first)
    UIMAD.WIDE.U32 UR50, UR3, 0x80, UR50                // &kv_V[l][hd][cur_pos][0]
    IADD3 R28, P1, PT, R24, UR50, RZ                    // &kv_V[l][hd][cur_pos][4l] lo
    IADD3.X R29, PT, PT, RZ, UR51, RZ, P1, !PT          // &kv_V[l][hd][cur_pos][4l] hi
    @P0 STG.E.64.STRONG.GPU desc[UR44][R28.64], R86     // Write V_cur (L2::evict_first)
    FENCE.VIEW.ASYNC.G                                  // Drain KV STG before releasing tq_take!
    // Credit W13 consumed_256B for this head's KV prefetch (sp == 0 guaranteed here!).
    LDCU UR46, c[0x0][0x5ec]                            // load base pos
    UIADD3 UR46, UPT, UPT, UR46, UR0, URZ               // pos + n_steps
    UIADD3 UR46, UPT, UPT, UR46, -0x1, URZ              // max_cur_pos
    UISETP.GT.U32.AND UP0, UPT, UR46, UR3, UPT          // max_cur_pos > max_ctx?
    @UP0 UMOV UR46, UR3                                 // clamp <= max_ctx
    UISETP.GE.U32.AND UP0, UPT, UR46, 0x80, UPT         // match W13 max_cur_pos >= 128!
    BRA.U !UP0, xl_mha_w8_release_exit                  // skip KV credit when short ctx
    UIADD3 UR46, UPT, UPT, UR46, 0x3f, URZ              // round up to 64-tok blocks
    USHF.R.U32.HI UR46, URZ, 0x6, UR46                  // kv_blks64
    USHF.L.U32 UR46, UR46, 0x7, URZ                     // kv_blks64 * 128
    MOV R27, UR46                                       // stage KV credit in R27
    ISETP.NE.U32.AND P0, PT, R27, RZ, P4                // P0 = (lane 0 && credit != 0)
    @P0 REDG.E.ADD.STRONG.GPU [RZ.U32+UR10+0x80], R27   // credit W13 consumed_256B (KV)
    xl_mha_w8_release_exit:
    xl_mha_w911_exit:
    ISETP.EQ.U32.AND P3, PT, RZ, UR18, P4               // restore P3 = (q == 0 && lane == 0)
    ISETP.LT.U32.AND P5, PT, R17, 0x4, PT               // restore P5 = (lane < 4)
    BRA.U xl_tq_dequeue                                 // W8..11 return to dequeue
    xl_mha_w07_exit:
    ULEA UR46, UR17, UR16, 0x3                          // &w07_save[warp] (+0x780)
    LDS.64 R24, [UR46+0x780]                            // Restore W0..7 {slot, lap}
    R2UR UR26, R24                                      // restore W0..7 a_slot
    R2UR UR27, R25                                      // restore W0..7 a_lap
    ISETP.EQ.U32.AND P5, PT, RZ, UR18, P4               // restore P5 = (q == 0 && lane == 0)
    BRA.U xl_tq_dequeue                                 // W0..7 return to dequeue
    xl_mha_spill_zero:
    @P0 STS [R24+UR54], RZ                              // zero O[0..7] (empty team)
    @P0 STS [R24+UR54+0x20], RZ                         // zero O[8..15]
    @P0 STS [R24+UR54+0x40], RZ                         // zero O[16..23]
    @P0 STS [R24+UR54+0x60], RZ                         // zero O[24..31]
    @P0 STS [R24+UR54+0x80], RZ                         // zero O[32..39]
    @P0 STS [R24+UR54+0xa0], RZ                         // zero O[40..47]
    @P0 STS [R24+UR54+0xc0], RZ                         // zero O[48..55]
    @P0 STS [R24+UR54+0xe0], RZ                         // zero O[56..63]
    BRA.U xl_mha_spill_ml                               // spill {-1e30f, 0.0f} & sync

    // ---- MHA Cold Paths: pos==0 Fast Path & K_cur/V_cur Zero-RTT Poll ----
    xl_mha_pos0_fast:
    UISETP.EQ.U32.AND UP0, UPT, UR18, URZ, UPT          // W8?
    BRA.U !UP0, xl_mha_w911_exit                        // W9..11 exit immediately (0 bars, 0 TMA!)
    ISETP.LT.U32.AND P0, PT, R17, 0x10, PT              // P0 = (lane < 16)
    SHF.L.U32 R24, R17, 0x3, RZ                         // R24 = lane * 8 B
    ISETP.EQ.U32.AND P1, PT, RZ, RZ, P0                 // poll K_cur on lanes 0..15
    ISETP.EQ.U32.AND P2, PT, RZ, RZ, P0                 // poll V_cur on lanes 0..15
    xl_mha_p4_poll_cold:
    UIMAD UR46, UR33, 0x2000, UR39                      // layer * 0x2000 + act_set_off
    UIADD3 UR46, UPT, UPT, UR46, 0x13e000, URZ          // qkv_out[l]
    UIADD3 UR47, UPT, UPT, UR7, UR34, URZ               // n_h + hd
    ULEA UR46, UR47, UR46, 0x7                          // K_cur[hd] off in ActState
    USHF.L.U32 UR47, UR7, 0x7, URZ                      // n_h * 128 B
    UIADD3 UR48, UPT, UPT, UR46, UR47, URZ              // V_cur[hd] off in ActState
    IADD3 R26, R24, UR46, RZ                            // K_cur[hd][4l] offset
    IADD3 R26, P6, PT, R26, UR10, RZ                    // P6 carry preserves P1 & P2!
    IADD3.X R27, PT, PT, RZ, UR11, RZ, P6, !PT          // &K_cur[hd][4l]
    IADD3 R28, R24, UR48, RZ                            // V_cur[hd][4l] offset
    IADD3 R28, P6, PT, R28, UR10, RZ                    // P6 carry preserves P1 & P2!
    IADD3.X R29, PT, PT, RZ, UR11, RZ, P6, !PT          // &V_cur[hd][4l]
    xl_mha_p4_poll_kv:
    @P1 LDG.E.64.STRONG.GPU R84, desc[UR42][R26.64]     // poll 4 BF16s of K_cur
    @P2 LDG.E.64.STRONG.GPU R86, desc[UR42][R28.64]     // poll 4 BF16s of V_cur
    @P1 VIMNMX3.U16x2 R30, R84, 0x10001, R85, PT        // check K_cur vs 0x10001 sentinel
    @P2 VIMNMX3.U16x2 R31, R86, 0x10001, R87, PT        // check V_cur vs 0x10001 sentinel
    @P1 ISETP.NE.U32.AND P1, PT, R30, 0x10001, P1       // K_cur still unwritten (+0.0)?
    @P2 ISETP.NE.U32.AND P2, PT, R31, 0x10001, P2       // V_cur still unwritten (+0.0)?
    @P1 BRA.U.ANY xl_mha_p4_poll_kv                     // spin until K_cur ready
    @P2 BRA.U.ANY xl_mha_p4_poll_kv                     // spin until V_cur ready
    UISETP.EQ.U32.AND UP0, UPT, UR58, URZ, UPT          // cur_pos == 0 -> O = V_cur directly!
    BRA.U !UP0, xl_mha_p4_dot                           // past > 0 -> dot Q.K_cur & fuse
    MOV R40, R86                                        // pos==0: O[0..1] = V_cur[0..1]
    MOV R41, R87                                        // pos==0: O[2..3] = V_cur[2..3]
    BRA.U xl_mha_store_attn_bf16                        // write attn_out & persist KV
    // ---- FC Epilogue (kind == 3): gelu_new directly (fc_b already folded into c_beta!) ----
    xl_epi_fc:
    LDCU.64 UR36, c[0x3][0x868]                         // {sqrt(2/pi), 0.044715}
    FMUL.FTZ R34, R32, R32                              // x^2
    FMUL.FTZ R34, R34, R32                              // x^3
    FFMA.FTZ R34, R34, UR37, R32                        // x + 0.044715 * x^3
    FMUL.FTZ R34, R34, UR36                             // * sqrt(2/pi)
    MUFU.TANH R34, R34                                  // tanh(...) via SFU
    FADD.FTZ R34, R34, 1.0                              // 1 + tanh(...)
    FMUL.FTZ R34, R34, R32                              // x * (1 + tanh(...))
    FMUL.FTZ R32, R34, 0.5                              // 0.5 * x * (1 + tanh(...))
    SHFL.DOWN PT, R33, R32, 0x1, 0x1f                   // gather odd row F32
    F2FP.BF16.F32.PACK_AB R36, R33, R32                 // pack 2 rows -> BF16x2
    HSET2.BF16_V2.EQ.AND R23, R36, RZ.H0_H0, PT         // detect exact +0.0 sentinel
    LOP3.LUT R36, R36, 0x80008000, R23, 0xf8, !PT       // map +0.0 -> -0.0 (0x8000)
    SHFL.DOWN PT, R37, R36, 0x2, 0x1f                   // gather rows 2..3 into lane 0
    UIMAD UR35, UR48, 0x2000, UR54                      // layer * 0x2000 + act_set_off
    UIADD3 UR35, UPT, UPT, UR35, 0x216000, URZ          // + mlp_act base (0x216000)
    SHF.L.U32 R28, R24, 0x1, RZ                         // out_row * 2 B
    IADD3 R28, R28, UR35, RZ                            // mlp_act offset
    IADD3 R28, P0, PT, R28, UR10, RZ                    // &mlp_act[l][row] lo
    IADD3.X R29, PT, PT, RZ, UR11, RZ, P0, !PT          // &mlp_act[l][row] hi
    @P4 STG.E.64.STRONG.GPU desc[UR42][R28.64], R36     // write 4 BF16s (L2::evict_last)
    BRA.U xl_w811_sub_next                              // next sub-tile

    // ---- Unified O & DOWN 1-Hop Symmetric 1/2-Tile AR+LN Epilogue (kind == 2 or 4, natural [0..99] order!) ----
    // Both dies execute identical tiles in lockstep, exchange o_part/down_part, write own die only!
    xl_epi_ar_common:
    UISETP.EQ.U32.AND UP1, UPT, UR50, 0x4, UP3          // UP1 = is_1tile_down (stages==4 && DOWN)
    // Canonicalize +0.0f->-0.0f, gather F32x4 into R32..R35 (lane 0), fall straight into xl_epi_ar_1hop.
    FADD.FTZ.RM R32, R32, -0.0                          // canonicalize +0.0f -> -0.0f
    SHFL.DOWN PT, R33, R32, 0x1, 0x1f                   // gather row +1 -> R33
    SHFL.DOWN PT, R34, R32, 0x2, 0x1f                   // gather row +2 -> R34
    SHFL.DOWN PT, R35, R32, 0x3, 0x1f                   // gather row +3 -> R35
    UMOV UR34, 0x1b6000                                 // o_part[l]
    @UP3 UMOV UR34, 0x276000                            // down_part[l]
    USHF.L.U32 UR37, UR33, 0x2, URZ                     // out_row_base * 4 B
    UIMAD UR35, UR48, 0x2000, UR54                      // layer * 0x2000 + act_set_off
    UIADD3 UR35, UPT, UPT, UR35, UR34, URZ              // + o_part / down_part base
    UIADD3 UR35, UPT, UPT, UR35, UR37, URZ              // part offset in ActSet
    MOV R26, UR35                                       // R26 = part_off
    // A. Send Tile 0 partial (R32..35) to peer (UR8:9, R26); stamp L24 O step1 tile0 (+0xf60).
    IADD3 R24, P0, PT, R26, UR8, RZ                     // peer partial[0] addr lo
    IADD3.X R25, PT, PT, RZ, UR9, RZ, P0, !PT           // peer partial[0] addr hi
    @P4 STG.E.128.STRONG.GPU desc[UR42][R24.64], R32    // peer partial[0]

    // ---- 1-Hop Step B: Drain Tile 1 TMEM & Send Peer Partial[1] (Skipped on 1-Tile DOWN) ----
    BRA.U UP1, xl_o1h_sec_c                             // 1-tile DOWN skips Tile 1 drain
    // B. Drain Tile 1 from TMEM into 8-aligned R64..R71 -> R64..R67, send peer partial[1] (+0x40).
    ULOP3.LUT UR40, UR20, 0x3, URZ, 0xc0, !UPT          // d_slot
    ULEA UR56, UR40, UR16, 0x3                          // &d_full (+0x80), &d_empty (+0xa0)
    USHF.R.U32.HI UR57, URZ, 0x2, UR20                  // d_lap
    ULEA UR40, UR40, 0x1c0, 0x4                         // d_col = 448 + d_slot * 16
    USHF.L.U32 UR57, UR57, 0x1f, URZ                    // shift d_lap bit to MSB
    MOV R24, UR57                                       // phase bit for TRYWAIT
    xl_o1h_wait_df1:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR56+0x80], R24  // poll d_full[1]
    @!P0 BRA.U.ANY xl_o1h_wait_df1                      // spin until W12 commits Tile 1
    LDTM.x8 R64, tmem[UR40]                             // drain Tile 1 (8 FP32 cols)
    UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ               // ++d_seq
    LOP3.LUT P0, RZ, R21, 0x1, RZ, 0xc0, !PT            // j bit 0
    LOP3.LUT P1, RZ, R21, 0x2, RZ, 0xc0, !PT            // j bit 1
    LOP3.LUT P2, RZ, R21, 0x4, RZ, 0xc0, !PT            // j bit 2
    FSEL R64, R64, R65, !P0                             // mux col 0 vs 1
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR56+0xa0], RZ   // release d_empty[1] early!
    FSEL R66, R66, R67, !P0                             // mux col 2 vs 3
    FSEL R69, R68, R69, !P0                             // mux col 4 vs 5
    FSEL R71, R70, R71, !P0                             // mux col 6 vs 7
    FSEL R64, R69, R64, P2                              // mux quad even
    FSEL R67, R71, R66, P2                              // mux quad odd
    FSEL R64, R64, R67, !P1                             // diagonal d[tmem_lane, j] -> R64
    SHFL.BFLY PT, R65, R64, 0x4, 0x1f                   // sum j^1
    FADD.FTZ R64, R64, R65                              // accum butterfly 4
    SHFL.BFLY PT, R65, R64, 0x8, 0x1f                   // sum j^2
    FADD.FTZ R64, R64, R65                              // accum butterfly 8
    SHFL.BFLY PT, R65, R64, 0x10, 0x1f                  // sum j^4
    FADD.FTZ R64, R64, R65                              // reduced Tile 1 FP32 dot product
    FADD.FTZ.RM R64, R64, -0.0                          // canonicalize +0.0f -> -0.0f
    SHFL.DOWN PT, R65, R64, 0x1, 0x1f                   // gather Tile-1 row +1 -> R65
    SHFL.DOWN PT, R66, R64, 0x2, 0x1f                   // gather Tile-1 row +2 -> R66
    SHFL.DOWN PT, R67, R64, 0x3, 0x1f                   // gather Tile-1 row +3 -> R67
    IADD3 R24, R26, 0x40, RZ                            // peer partial[1] off (+64 B)
    IADD3 R24, P0, PT, R24, UR8, RZ                     // peer partial[1] addr lo
    IADD3.X R25, PT, PT, RZ, UR9, RZ, P0, !PT           // peer partial[1] addr hi
    @P4 STG.E.128.STRONG.GPU desc[UR42][R24.64], R64    // peer partial[1]
    xl_o1h_sec_c:
    // C. Launch bias[0/1] & gamma[0/1] (W4) AFTER Tile 1 drain so d_empty & partial[1] fire ASAP!
    USHF.L.U32 UR34, UR48, 0x1, URZ                     // h_prev_idx = 2*l (O)
    @UP3 UIADD3 UR34, UPT, UPT, UR34, 0x1, URZ          // h_prev_idx = 2*l + 1 (DOWN)
    UIADD3 UR35, UPT, UPT, UR34, 0x1, URZ               // h_dst_idx = h_prev_idx + 1
    UIMAD UR36, UR34, 0x2000, UR54                      // h_prev_idx * 0x2000 + act_set_off
    UIADD3 UR36, UPT, UPT, UR36, 0x01a000, URZ          // + h_buf base (0x01a000)
    UIADD3 UR36, UPT, UPT, UR36, UR37, URZ              // h_prev_off_0
    MOV R27, UR36                                       // R27 = h_prev_off_0 (live through Sec F!)
    USHF.L.U32 UR36, UR33, 0x1, URZ                     // UR36 = out_row_base_0 * 2 (live through Sec F!)
    UMOV UR37, 0x45c                                    // aux_offs[7] = o_b
    @UP3 UMOV UR37, 0x464                               // aux_offs[9] = down_b
    UIADD3 UR37, UPT, UPT, UR16, UR37, URZ              // SMEM + aux_offs slot
    LDS R28, [UR37]                                     // load o_b / down_b offset
    LDS R29, [UR16+0x470]                               // aux_offs[12] = ln_w_all
    UIMAD UR37, UR48, 0xc80, UR36                       // layer * 3200 B + row_base*2
    IADD3 R28, R28, UR37, RZ                            // bias_off_0
    UIMAD UR37, UR35, 0xc80, UR36                       // h_dst * 3200 B + row_base*2
    IADD3 R29, R29, UR37, RZ                            // gamma_off_0
    IADD3 R50, P0, PT, R28, UR38, RZ                    // &bias[0] lo
    IADD3.X R51, PT, PT, RZ, UR39, RZ, P0, !PT          // &bias[0] hi
    IADD3 R52, P0, PT, R29, UR38, RZ                    // &gamma[0] lo
    IADD3.X R53, PT, PT, RZ, UR39, RZ, P0, !PT          // &gamma[0] hi
    BRA.U UP1, xl_o1h_load_1t                           // 1-tile DOWN loads only [0]
    @P4 LDG.E.64 R44, desc[UR42][R50.64] {S4 W4 R- B-}  // bias[0]
    @P4 LDG.E.64 R76, desc[UR42][R50.64+0x20] {S4 W4 R- B1}  // bias[1] (B1 already drained -> 0 cycles!)
    @P4 LDG.E.64 R46, desc[UR42][R52.64] {S4 W4 R- B5}  // gamma[0]
    @P4 LDG.E.64 R78, desc[UR42][R52.64+0x20] {S1 W4 R- B-}  // gamma[1]
    BRA.U xl_o1h_sec_d                                  // enter 4-load sentinel poll
    xl_o1h_load_1t:
    @P4 LDG.E.64 R44, desc[UR42][R50.64] {S4 W4 R- B-}  // bias[0] (1-tile DOWN)
    @P4 LDG.E.64 R46, desc[UR42][R52.64] {S1 W4 R- B5}  // gamma[0] (1-tile DOWN)

    // ---- 1-Hop Step D: Parallel 4-Load Sentinel Poll (Peer Partials + h_prev) ----
    xl_o1h_sec_d:
    // D. Parallel 4-load poll (W0..W3, NO B4/B5!).
    ISETP.EQ.U32.AND P0, PT, RZ, RZ, P4                 // P0 = poll Tile-0 peer partial
    ISETP.EQ.U32.AND P1, PT, RZ, RZ, P4                 // P1 = poll Tile-0 h_prev
    UMOV UR37, URZ                                      // default !is_1tile = 0
    @!UP1 UMOV UR37, 0x1                                // !is_1tile = 1 (2-tile O/DOWN)
    ISETP.NE.U32.AND P2, PT, RZ, UR37, P4               // Tile 1 peer poll iff !is_1tile
    ISETP.NE.U32.AND P6, PT, RZ, UR37, P4               // Tile 1 h_prev poll iff !is_1tile
    xl_o1h_poll4:
    @P0 LDG.E.128.STRONG.GPU R36, [R26.U32+UR10] {S4 W0 R- B0,1,2,3}  // poll peer[0] (W0; drain B0..3)
    @P1 LDG.E.128.STRONG.GPU R40, [R27.U32+UR10] {S4 W1 R- B-}  // poll h_prev[0] (W1)
    @P2 LDG.E.128.STRONG.GPU R68, [R26.U32+UR10+0x40] {S4 W2 R- B-}  // poll peer[1] +64B (W2)
    @P6 LDG.E.128.STRONG.GPU R72, [R27.U32+UR10+0x40] {S1 W3 R- B-}  // poll h_prev[1] +64B (W3)
    @P0 VIMNMX3.U32 R24, R36, R37, R38, PT              // min U32 peer[0][0..2]
    @P1 VIMNMX3.U32 R25, R40, R41, R42, PT              // min U32 h_prev[0][0..2]
    @P2 VIMNMX3.U32 R28, R68, R69, R70, PT              // min U32 peer[1][0..2]
    @P6 VIMNMX3.U32 R29, R72, R73, R74, PT              // min U32 h_prev[1][0..2]
    @P0 VIMNMX3.U32 R24, R24, R39, R24, PT              // fold peer[0][3] (0=unwritten)
    @P1 VIMNMX3.U32 R25, R25, R43, R25, PT              // fold h_prev[0][3]
    @P2 VIMNMX3.U32 R28, R28, R71, R28, PT              // fold peer[1][3]
    @P6 VIMNMX3.U32 R29, R29, R75, R29, PT              // fold h_prev[1][3]
    @P0 ISETP.EQ.U32.AND P0, PT, R24, RZ, P0            // peer[0] still unwritten?
    @P1 ISETP.EQ.U32.AND P1, PT, R25, RZ, P1            // h_prev[0] still unwritten?
    @P2 ISETP.EQ.U32.AND P2, PT, R28, RZ, P2            // peer[1] still unwritten?
    @P6 ISETP.EQ.U32.AND P6, PT, R29, RZ, P6            // h_prev[1] still unwritten?
    @P0 BRA.U.ANY xl_o1h_poll4                          // spin until peer[0] arrives
    @P1 BRA.U.ANY xl_o1h_poll4                          // spin until h_prev[0] arrives
    @P2 BRA.U.ANY xl_o1h_poll4                          // spin until peer[1] arrives
    @P6 BRA.U.ANY xl_o1h_poll4                          // spin until h_prev[1] arrives

    // ---- 1-Hop Step E: Fuse Residual+Bias+Gamma & Publish h_scaled[0/1] ----
    // E. Separate Tile 0 / Tile 1 so 1-tile DOWN skips Tile 1 & Tile 0 h_scaled[0] publishes ASAP!
    @P4 FADD.FTZ R32, R32, R36                          // T0[0] += peer[0]
    @P4 FADD.FTZ R33, R33, R37                          // T0[1] += peer[1]
    @P4 FADD.FTZ R34, R34, R38                          // T0[2] += peer[2]
    @P4 FADD.FTZ R35, R35, R39                          // T0[3] += peer[3]
    @P4 FADD.FTZ R32, R32, R40                          // T0[0] += h_prev[0]
    @P4 FADD.FTZ R33, R33, R41                          // T0[1] += h_prev[1]
    @P4 FADD.FTZ R34, R34, R42                          // T0[2] += h_prev[2]
    @P4 FADD.FTZ R35, R35, R43                          // T0[3] += h_prev[3]
    SHF.L.U32 R50, R44, 0x10, RZ                        // unpack bias[0] BF16->F32
    LOP3.LUT  R51, R44, 0xffff0000, RZ, 0xc0, !PT       // unpack bias[1] BF16->F32
    SHF.L.U32 R52, R45, 0x10, RZ                        // unpack bias[2] BF16->F32
    LOP3.LUT  R53, R45, 0xffff0000, RZ, 0xc0, !PT       // unpack bias[3] BF16->F32
    @P4 FADD.FTZ R32, R32, R50                          // T0[0] += bias[0]
    @P4 FADD.FTZ R33, R33, R51                          // T0[1] += bias[1]
    @P4 FADD.FTZ R34, R34, R52                          // T0[2] += bias[2]
    @P4 FADD.FTZ R35, R35, R53                          // T0[3] += bias[3]
    // Tile 0 h_scaled -> R48:49 (publish h_scaled[0] immediately!)
    SHF.L.U32 R54, R46, 0x10, RZ                        // unpack gamma[0] BF16->F32
    LOP3.LUT  R55, R46, 0xffff0000, RZ, 0xc0, !PT       // unpack gamma[1] BF16->F32
    SHF.L.U32 R56, R47, 0x10, RZ                        // unpack gamma[2] BF16->F32
    LOP3.LUT  R57, R47, 0xffff0000, RZ, 0xc0, !PT       // unpack gamma[3] BF16->F32
    FMUL.FTZ R54, R32, R54                              // T0[0] * gamma[0]
    FMUL.FTZ R55, R33, R55                              // T0[1] * gamma[1]
    FMUL.FTZ R56, R34, R56                              // T0[2] * gamma[2]
    FMUL.FTZ R57, R35, R57                              // T0[3] * gamma[3]
    F2FP.BF16.F32.PACK_AB R48, R55, R54                 // pack h_scaled[0][0..1]
    F2FP.BF16.F32.PACK_AB R49, R57, R56                 // pack h_scaled[0][2..3]
    HSET2.BF16_V2.EQ.AND R24, R48, RZ.H0_H0, PT         // detect +0.0 sentinel [0..1]
    HSET2.BF16_V2.EQ.AND R25, R49, RZ.H0_H0, PT         // detect +0.0 sentinel [2..3]
    LOP3.LUT R48, R48, 0x80008000, R24, 0xf8, !PT       // map +0.0 -> -0.0 [0..1]
    LOP3.LUT R49, R49, 0x80008000, R25, 0xf8, !PT       // map +0.0 -> -0.0 [2..3]
    UIMAD UR37, UR35, 0x1000, UR54                      // h_dst * 0x1000 + act_set_off
    UIADD3 UR37, UPT, UPT, UR37, 0x0dc000, URZ          // + h_scaled base (0x0dc000)
    UIADD3 UR37, UPT, UPT, UR37, UR36, URZ              // h_scaled[h_dst] + out_row_base_0*2
    MOV R24, UR37                                       // offset -> R24
    IADD3 R50, P0, PT, R24, UR10, RZ                    // &h_scaled[0] lo
    IADD3.X R51, PT, PT, RZ, UR11, RZ, P0, !PT          // &h_scaled[0] hi
    @P4 STG.E.64.STRONG.GPU desc[UR42][R50.64], R48     // own h_scaled[0] (L2::evict_last)
    BRA.U UP1, xl_o1h_1t_retire_t1                      // 1-tile DOWN retires Tile 1
    // Tile 1 fuse + h_scaled[1] -> R58:59 (skipped on 1-tile DOWN!)
    @P4 FADD.FTZ R64, R64, R68                          // T1[0] += peer[0]
    @P4 FADD.FTZ R65, R65, R69                          // T1[1] += peer[1]
    @P4 FADD.FTZ R66, R66, R70                          // T1[2] += peer[2]
    @P4 FADD.FTZ R67, R67, R71                          // T1[3] += peer[3]
    @P4 FADD.FTZ R64, R64, R72                          // T1[0] += h_prev[0]
    @P4 FADD.FTZ R65, R65, R73                          // T1[1] += h_prev[1]
    @P4 FADD.FTZ R66, R66, R74                          // T1[2] += h_prev[2]
    @P4 FADD.FTZ R67, R67, R75                          // T1[3] += h_prev[3]
    SHF.L.U32 R52, R76, 0x10, RZ                        // unpack Tile-1 bias[0]
    LOP3.LUT  R53, R76, 0xffff0000, RZ, 0xc0, !PT       // unpack Tile-1 bias[1]
    SHF.L.U32 R54, R77, 0x10, RZ                        // unpack Tile-1 bias[2]
    LOP3.LUT  R55, R77, 0xffff0000, RZ, 0xc0, !PT       // unpack Tile-1 bias[3]
    @P4 FADD.FTZ R64, R64, R52                          // T1[0] += bias[0]
    @P4 FADD.FTZ R65, R65, R53                          // T1[1] += bias[1]
    @P4 FADD.FTZ R66, R66, R54                          // T1[2] += bias[2]
    @P4 FADD.FTZ R67, R67, R55                          // T1[3] += bias[3]
    SHF.L.U32 R54, R78, 0x10, RZ                        // unpack Tile-1 gamma[0]
    LOP3.LUT  R55, R78, 0xffff0000, RZ, 0xc0, !PT       // unpack Tile-1 gamma[1]
    SHF.L.U32 R56, R79, 0x10, RZ                        // unpack Tile-1 gamma[2]
    LOP3.LUT  R57, R79, 0xffff0000, RZ, 0xc0, !PT       // unpack Tile-1 gamma[3]
    FMUL.FTZ R54, R64, R54                              // T1[0] * gamma[0]
    FMUL.FTZ R55, R65, R55                              // T1[1] * gamma[1]
    FMUL.FTZ R56, R66, R56                              // T1[2] * gamma[2]
    FMUL.FTZ R57, R67, R57                              // T1[3] * gamma[3]
    F2FP.BF16.F32.PACK_AB R58, R55, R54                 // pack h_scaled[1][0..1]
    F2FP.BF16.F32.PACK_AB R59, R57, R56                 // pack h_scaled[1][2..3]
    HSET2.BF16_V2.EQ.AND R24, R58, RZ.H0_H0, PT         // detect +0.0 sentinel [0..1]
    HSET2.BF16_V2.EQ.AND R25, R59, RZ.H0_H0, PT         // detect +0.0 sentinel [2..3]
    LOP3.LUT R58, R58, 0x80008000, R24, 0xf8, !PT       // map +0.0 -> -0.0 [0..1]
    LOP3.LUT R59, R59, 0x80008000, R25, 0xf8, !PT       // map +0.0 -> -0.0 [2..3]
    @P4 STG.E.64.STRONG.GPU desc[UR42][R50.64+0x20], R58  // own h_scaled[1] (L2::evict_last)
    xl_o1h_after_t1_hs:
    // Early ln_part: compute {s1,s2} & publish ln_part BEFORE h_buf[0/1] STGs!
    @P4 FADD.FTZ R36, R32, R33                          // T0 s1 partial 0+1
    @P4 FADD.FTZ R38, R34, R35                          // T0 s1 partial 2+3
    @P4 FADD.FTZ R36, R36, R38                          // T0 s1 = sum(x0..x3)
    @P4 FMUL.FTZ R37, R32, R32                          // T0 s2 = x0^2
    @P4 FFMA.FTZ R37, R33, R33, R37                     // += x1^2
    @P4 FFMA.FTZ R37, R34, R34, R37                     // += x2^2
    @P4 FFMA.FTZ R37, R35, R35, R37                     // += x3^2
    BRA.U UP1, xl_o1h_sec_g                             // 1-tile DOWN skips T1 {s1,s2}
    @P4 FADD.FTZ R68, R64, R65                          // T1 s1 partial 0+1
    @P4 FADD.FTZ R70, R66, R67                          // T1 s1 partial 2+3
    @P4 FADD.FTZ R68, R68, R70                          // T1 s1 = sum(x0..x3)
    @P4 FMUL.FTZ R69, R64, R64                          // T1 s2 = x0^2
    @P4 FFMA.FTZ R69, R65, R65, R69                     // += x1^2
    @P4 FFMA.FTZ R69, R66, R66, R69                     // += x2^2
    @P4 FFMA.FTZ R69, R67, R67, R69                     // += x3^2

    // ---- 1-Hop Step G: Single w811_bar Reduction -> Own ln_part & Deferred h_buf[0/1] STG ----
    xl_o1h_sec_g:
    // G. Single w811_bar reduction -> OWN DIE ONLY ln_part[2*l+1][tile_0 + q] (preserve R27/R32..35/R64..67!).
    USHF.L.U32 UR37, UR31, 0x6, URZ                     // red_slot * 0x40
    ULEA UR36, UR18, UR37, 0x3                          // + q * 8
    UIADD3 UR36, UPT, UPT, UR16, UR36, URZ              // SMEM + red_slot*0x40 + q*8
    @P4 STS.64 [UR36+0x680], R36                        // Tile 0 {s1,s2}
    @P4 STS.64 [UR36+0x6a0], R68 {S- R5}                // Tile 1 {s1,s2} (R5 drained by gamma B5)
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x118], RZ  // w811_bar (mbar[35])
    MOV R25, UR30                                       // phase bit for TRYWAIT
    xl_o1h_wait_bar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x118], R25  // sync 4 warps on w811_bar
    @!P0 BRA.U.ANY xl_o1h_wait_bar                      // spin until all 4 warps arrive
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT   // flip w811_bar phase bit
    UISETP.LT.U32.AND UP6, UPT, UR18, 0x2, !UP1         // 2-tile: q in {0, 1}
    UISETP.EQ.U32.OR  UP6, UPT, UR18, URZ, UP6          // 1-tile: q == 0 ONLY!
    BRA.U !UP6, xl_o1h_adv_red                          // idle warp skips ln_part write
    USHF.L.U32 UR37, UR31, 0x6, URZ                     // red_slot * 0x40
    USHF.L.U32 UR36, UR18, 0x5, URZ                     // q * 0x20
    UIADD3 UR37, UPT, UPT, UR37, UR36, URZ              // red_slot*0x40 + q*0x20
    UIADD3 UR37, UPT, UPT, UR16, UR37, URZ              // &ln_red_smem[red_slot][q][0]
    @P5 SHF.L.U32 R24, R17, 0x3, RZ                     // lane * 8 (lanes 0..3)
    @P5 LDS.64 R36, [R24+UR37+0x680]                    // load 4 warps' {s1, s2} pairs
    SHFL.BFLY PT, R38, R36, 0x2, 0x1f                   // sum s1 xor 2
    SHFL.BFLY PT, R39, R37, 0x2, 0x1f                   // sum s2 xor 2
    FADD.FTZ R36, R36, R38                              // accum s1 stage 2
    FADD.FTZ R37, R37, R39                              // accum s2 stage 2
    SHFL.BFLY PT, R38, R36, 0x1, 0x1f                   // sum s1 xor 1
    SHFL.BFLY PT, R39, R37, 0x1, 0x1f                   // sum s2 xor 1
    FADD.FTZ R36, R36, R38                              // tile s1 total
    FADD.FTZ R37, R37, R39                              // tile s2 total
    ULEA UR36, UR35, UR54, 0xa                          // h_dst * 0x400 + act_set_off
    UIADD3 UR36, UPT, UPT, UR36, 0x1000, URZ            // + ln_part base (0x1000)
    UIADD3 UR37, UPT, UPT, UR49, UR18, URZ              // tile_0 + q
    @P4 FADD2.FTZ.RM R36, R36.F32x2.HI_LO, -0.0         // canonicalize {s1, s2} +0->-0
    ULEA UR36, UR37, UR36, 0x3                          // + (tile_0 + q) * 8 B
    MOV R24, UR36                                       // offset -> R24
    IADD3 R50, P0, PT, R24, UR10, RZ                    // use R50:51 (keep R27 = h_prev_off_0!)
    IADD3.X R51, PT, PT, RZ, UR11, RZ, P0, !PT          // &ln_part[h_dst][tile] hi
    @P4 STG.E.64.STRONG.GPU desc[UR42][R50.64], R36     // own ln_part ONLY (L2::evict_last)
    xl_o1h_adv_red:
    UIADD3 UR31, UPT, UPT, UR31, 0x1, URZ               // ++red_slot
    ULOP3.LUT UR31, UR31, 0x3, URZ, 0xc0, !UPT          // red_slot &= 3
    // Deferred canonicalize & own h_buf[0/1] STG (after ln_part unblocks W15!)
    @P4 FADD2.FTZ.RM R32, R32.F32x2.HI_LO, -0.0         // canonicalize h_buf[0][0..1]
    @P4 FADD2.FTZ.RM R34, R34.F32x2.HI_LO, -0.0         // canonicalize h_buf[0][2..3]
    IADD3 R28, R27, 0x2000, RZ                          // h_dst = h_prev + 1 (+0x2000)
    IADD3 R28, P0, PT, R28, UR10, RZ                    // &h_buf[0] lo
    IADD3.X R29, PT, PT, RZ, UR11, RZ, P0, !PT          // &h_buf[0] hi
    @P4 STG.E.128.STRONG.GPU desc[UR42][R28.64], R32    // write own h_buf[0] (L2::evict_last)
    BRA.U UP1, xl_tq_dequeue                            // 1-tile DOWN exits to dequeue
    @P4 FADD2.FTZ.RM R64, R64.F32x2.HI_LO, -0.0         // canonicalize h_buf[1][0..1]
    @P4 FADD2.FTZ.RM R66, R66.F32x2.HI_LO, -0.0         // canonicalize h_buf[1][2..3]
    @P4 STG.E.128.STRONG.GPU desc[UR42][R28.64+0x40], R64  // write own h_buf[1] (L2::evict_last)
    BRA.U xl_tq_dequeue                                 // task done -> dequeue next
    xl_o1h_1t_retire_t1:
    IADD3 R52, R76, R78, RZ                             // retire static CFG WAW on R76/R78 (B4 already drained!)
    BRA.U xl_o1h_after_t1_hs                            // rejoin Tile-0 ln_part emit

    // =================================================================================================================
    // TEARDOWN: CTA Sync, TMEM Dealloc, Optional Cluster Barrier, Cooperative ActSet[last] Reset & Scalar Reset
    // =================================================================================================================
    xl_teardown:
    BAR.SYNC 0x0                                        // CTA sync: all engines exited
    UISETP.EQ.U32.AND UP0, UPT, UR17, 0xc, UPT          // is W12 (TMEM owner)?
    UMOV UR21, 0xffff0000                               // TMEM col-unit clear mask
    LDC.64 R20, c[0x3][0x858]                           // load SMPOOL TMEM dealloc masks
    ISETP.EQ.U32.AND P0, PT, R16, 0x180, PT             // P0 = (tid == 384, W12 lane 0)
    @UP0 UTCATOMSWS.AND URZ, UR21                       // release all 512 TMEM cols
    @P0 ATOMS.AND RZ, [UR16-0x3ac], R20                 // clear SMPOOL TMEM col mask
    @P0 ATOMS.AND RZ, [UR16-0x3a8], R21                 // clear SMPOOL TMEM owner bit
    BAR.SYNC 0x0                                        // ensure TMEM dealloc complete
    S2UR UR20, SR_CgaSize                               // query runtime cluster size
    UIMAD UR20, UR20, -0xa0, URZ                        // index c[0x0] CTA count LUT
    LDCU UR21, c[0x0][UR20+0x2cc]                       // actual cluster_size (1, 2, or 4)
    UISETP.GT.U32.AND UP0, UPT, UR21, 0x1, UPT          // UP0 = (cluster_size > 1)
    @UP0 UCGABAR_ARV                                    // cluster teardown arrive
    @UP0 UCGABAR_WAIT                                   // wait all cluster peers
    CCTL.IVALL                                          // invalidate caches post-cluster
    ISETP.EQ.U32.AND P5, PT, R16, RZ, PT                // P5 = (tid == 0)
    MOV R22, 0x1                                        // increment value = 1
    @P5 ATOMG.E.ADD.STRONG.GPU PT, RZ, [RZ.U32+UR10+0x180], R22  // teardown_arr += 1 (+0x180)
    xl_td_wait1:
    @P5 LDG.E.STRONG.GPU R26, [RZ.U32+UR10+0x180]       // poll teardown_arr
    ISETP.LT.U32.AND P0, PT, R26, UR6, P5               // all die_sms CTAs arrived?
    @P0 BRA.U.ANY xl_td_wait1                           // spin until die barrier clears
    BAR.SYNC 0x0                                        // release all 16 warps for reset
    LDS R25, [UR16+0xa74]                               // load my_rank
    ULOP3.LUT UR20, URZ, 0x1, UR0, 0x44, !UPT           // last_parity = (n_steps-1) & 1
    UIMAD UR20, UR20, 0x2e0000, URZ                     // last_parity * 0x2e0000
    UIADD3 UR20, UPT, UPT, UR20, 0x1000, URZ            // ActSet[last] base (+0x1000)
    SHF.L.U32 R25, R25, 0x9, RZ                         // avoid MIXED LEA_0211 (XID 13 fix)
    IADD3 R25, R25, R16, RZ                             // u128 idx = my_rank*512 + tid
    USHF.L.U32 UR29, UR6, 0x9, URZ                      // stride = die_sms * 512 u128s
    LDCU.64 UR42, c[0x3][0x848]                         // keep_pol = L2::evict_last (all 16 warps!)
    xl_td_zero_last:
    ISETP.LT.U32.AND P0, PT, R25, 0x2e000, PT           // idx < 2.875 MiB / 16 B?
    SHF.L.U32 R28, R25, 0x4, RZ                         // byte offset = idx * 16 B
    IADD3 R28, R28, UR20, RZ                            // + ActSet[last] base
    IADD3 R25, R25, UR29, RZ                            // idx += stride
    IADD3 R28, P1, PT, R28, UR10, RZ                    // &ActSet[last][idx] lo
    IADD3.X R29, PT, PT, RZ, UR11, RZ, P1, !PT          // &ActSet[last][idx] hi
    @P0 STG.E.128.STRONG.GPU desc[UR42][R28.64], RZ     // zero 16 B (L2::evict_last)
    @P0 BRA.U.ANY xl_td_zero_last                       // loop remaining ActSet[last]
    FENCE.VIEW.ASYNC.G {S- W0 R- B-}                    // Drain ActSet[last] zero STGs (SB0)
    DEPBAR.LE SB0, 0x0                                  // Wait SB0 before Barrier 2!
    ERRBAR                                              // Drain warp LSU store buffer
    BAR.SYNC 0x0                                        // CTA done zeroing ActSet[last]
    @P5 ATOMG.E.ADD.STRONG.GPU PT, R23, [RZ.U32+UR10+0x1c0], R22  // teardown_arr2 += 1 (+0x1c0)
    @P5 STS [UR16+0xa54], R23                           // save arrival ticket for CTA
    BAR.SYNC 0x0                                        // broadcast ticket to all warps
    LDS R24, [UR16+0xa54]                               // load arrival ticket
    IADD3 R24, R24, 0x1, RZ                             // 1-based arrival count
    ISETP.NE.U32.AND P0, PT, R24, UR6, PT               // not last CTA on this die?
    @P0 EXIT                                            // non-last CTAs exit immediately
    ISETP.LT.U32.AND P0, PT, R16, 0x88, PT              // lanes 0..135 cover 2,176 B
    SHF.L.U32 R26, R16, 0x4, RZ                         // tid * 16 B offset
    @P0 STG.E.128.STRONG.GPU [R26.U32+UR10], RZ         // reset ActState header scalars
    FENCE.VIEW.ASYNC.G {S- W0 R- B-}                    // Drain header reset STGs (SB0)
    DEPBAR.LE SB0, 0x0                                  // Wait SB0 before final exit!
    ERRBAR                                              // Drain warp LSU store buffer
    EXIT;                                               // last CTA exits megakernel

    // =================================================================================================================
    // COLD SECTIONS (relocated after EXIT so hot layer loops stay compact in I-cache!)
    // =================================================================================================================
    // ---- W0..7 Cold Direct-TMEM Lossless Escape Patcher (cnt==1 fast exit + >32 outer batch loop) ----
    xl_w07_patch_escapes_cold:
    FENCE.VIEW.ASYNC.T {S2 W5 R- B-}                    // Fence STTM #0/#1/#2 in parallel with decode below!
    UISETP.GT.U32.AND UP0, UPT, UR36, 0x1, UPT          // cnt >= 2 -> single-fence batch (skip e=0 FENCE!)
    UMOV UR37, URZ                                      // e_in_batch = 0
    BRA.U UP0, xl_w07_esc_batch_setup                   // cnt >= 2 -> dirty-mask batch loop
    @P4 R2UR UR38, R24 {S13 Y W- R- B1}                 // e==0: broadcast lane 0 esc[0] (wait ONLY B1!)
    ULOP3.LUT UP0, URZ, UR38, 0x1, URZ, 0xc0, !UPT      // UP0 = is_hi16 = k12 & 1
    USHF.R.U32.HI UR40, URZ, 0x4, UR38                  // rec >> 4
    ULOP3.LUT UR40, UR40, 0x3c, URZ, 0xc0, !UPT         // ((k12 >> 6) << 2)
    USHF.R.U32.HI UR41, URZ, 0x1, UR38                  // rec >> 1
    ULOP3.LUT UR33, UR41, 0x3, URZ, 0xc0, !UPT          // (k12 >> 1) & 3
    ULOP3.LUT UR40, UR40, UR33, URZ, 0xfc, !UPT         // tmem_col = ((k12>>4)&0x3C) | ((k12>>1)&3) in 0..55
    UIADD3 UR40, UPT, UPT, UR40, UR54, URZ              // UR40 = a_slot + tmem_col
    ULOP3.LUT UR41, UR41, 0x1c, URZ, 0xc0, !UPT         // ((k12 >> 3) & 7) << 2 = j << 2
    USHF.R.U32.HI UR33, URZ, 0xc, UR38                  // rec >> 12
    ULOP3.LUT UR33, UR33, 0x3, URZ, 0xc0, !UPT          // r4 = (rec >> 12) & 3
    ULOP3.LUT UR41, UR41, UR33, URZ, 0xfc, !UPT         // target_lane = (j << 2) | r4 in 0..31
    ISETP.EQ.U32.AND P0, PT, R17, UR41, PT              // P0 = (lane == target_lane)
    USHF.R.U32.HI UR33, URZ, 0x10, UR38                 // true_u16 = rec >> 16
    MOV R116, UR33                                      // stage true_u16 for PRMT patch
    UMOV UR33, 0x3254                                   // PRMT selector: lo16
    @UP0 UMOV UR33, 0x5410                              // PRMT selector: hi16
    LDTM R115, tmem[UR40] {S1 W2 R- B5}                 // Wait ONLY B5 (FENCE); write W2
    UISETP.EQ.U32.AND UP0, UPT, UR36, 0x1, UPT          // cnt == 1 fast exit?
    @P0 PRMT R115, R115, UR33, R116 {S5 W- R- B2}       // Wait B2 (LDTM)
    STTM tmem[UR40], R115 {S2 W- R2 B-}                 // Read-track R2 (S2 satisfies S7 before B2)
    FENCE.VIEW.ASYNC.T {S3 W5 R- B2}                    // Fence STTM on W5 & drain SB2!
    BRA.U UP0, xl_w07_signal_af                         // cnt == 1 -> return to signal_af
    UMOV UR37, 0x1                                      // e_in_batch = 1 (e==0 already patched & fenced!)

    // ---- Cold Escape Batch Loop: 32-Lane Pre-Decode + 64b Dirty-Col Mask (98% Skip Inner FENCE) ----
    xl_w07_esc_batch_setup:
    // Parallel 32-lane pre-decode of R24 (preserve R112 = hb4 across multi-iter tasks!).
    SHF.R.U32.HI R117, RZ, 0x4, R24.reuse {S2 W- R- B1}  // R24 >> 4
    SHF.R.U32.HI R113, RZ, 0x1, R24.reuse               // R24 >> 1
    SHF.R.U32.HI R114, RZ, 0x6, R24.reuse               // (r4 << 12) >> 6 = r4 << 6 (bits [7:6])
    SHF.L.U32    R115, R24.reuse, 0xb, RZ               // is_hi16 << 11 (bit [11])
    LOP3.LUT     R117, R117, 0x3c, RZ, 0xc0, !PT        // (k12 >> 4) & 0x3C
    LOP3.LUT     R116, R113.reuse, 0x3, RZ, 0xc0, !PT   // (k12 >> 1) & 3
    LOP3.LUT     R113, R113, 0x1c, RZ, 0xc0, !PT        // j << 2 = (k12 >> 1) & 0x1C
    LOP3.LUT     R114, R114, 0xc0, RZ, 0xc0, !PT        // r4 << 6
    LOP3.LUT     R115, R115, 0x800, RZ, 0xc0, !PT       // is_hi16 << 11
    LOP3.LUT     R117, R117, R116, R115, 0xfe, !PT      // (is_hi16 << 11) | tmem_col
    SHF.L.U32    R113, R113, 0x6, RZ                    // j << 8 (bits [10:8])
    LOP3.LUT     R24,  R24, 0xffff0000, RZ, 0xc0, !PT   // keep true_u16 in [31:16]
    LOP3.LUT     R113, R113, R114, R117, 0xfe, !PT      // (is_hi16<<11) | (target_lane<<6) | tmem_col
    LOP3.LUT     R24,  R24, R113, RZ, 0xfc, !PT         // R24 = packed escape record!
    UIADD3 UR53, UPT, UPT, UR36, URZ, URZ               // batch_cnt = rem_cnt
    UISETP.GT.U32.AND UP0, UPT, UR53, 0x20, UPT         // rem_cnt > 32?
    @UP0 UMOV UR53, 0x20                                // Clamp batch_cnt = min(rem_cnt, 32)
    UMOV UR48, URZ                                      // dirty_col_lo = 0 (prior FENCE cleaned all cols!)
    UMOV UR49, URZ                                      // dirty_col_hi = 0
    MOV R113, UR37                                      // Prime first escape of batch into UR38
    SHFL.IDX PT, R114, R24, R113, 0x1f {S2 W1 R- B-}    // broadcast batch esc[e_in_batch]
    R2UR UR38, R114 {S13 Y W- R- B1}                    // wait B1 & broadcast packed esc

    xl_w07_esc_inner_loop:
    // Decode packed UR38 in 6 uniform insns + overlap next SHFL/R2UR inside LDTM shadow (0 inner FENCE on 98%!).
    UIADD3 UR37, UPT, UPT, UR37, 0x1, URZ               // next_e = e + 1
    UISETP.LT.U32.AND UP5, UPT, UR37, UR53, UPT         // UP5 = has_next
    ULOP3.LUT UR40, UR38, 0x3f, URZ, 0xc0, !UPT         // col = UR38 & 0x3F (0..55)
    USHF.R.U32.HI UR41, URZ, 0x6, UR38                  // UR38 >> 6 (extract target_lane)
    ULOP3.LUT UR41, UR41, 0x1f, URZ, 0xc0, !UPT         // target_lane = (UR38 >> 6) & 0x1F
    ULOP3.LUT UP0, URZ, UR38, 0x800, URZ, 0xc0, !UPT    // UP0 = is_hi16
    USHF.R.U32.HI UR33, URZ, 0x10, UR38                 // true_u16 = UR38 >> 16
    MOV R113, UR37                                      // next_e -> R113 (safe mod-32 for SHFL)
    UISETP.GE.U32.AND UP1, UPT, UR40, 0x20, UPT         // col >= 32?
    UBMSK.W UR39, UR40, 0x1                             // bit = 1 << (col & 31) (wrap for col >= 32!)
    USEL UR50, UR49, UR48, UP1                          // dirty word for col
    ULOP3.LUT UP6, URZ, UR50, UR39, URZ, 0xc0, !UPT     // UP6 = same-col repeat in this batch?
    UIADD3 UR40, UPT, UPT, UR40, UR54, URZ              // UR40 = a_slot + col
    ISETP.EQ.U32.AND P0, PT, R17, UR41, PT              // P0 = (lane == target_lane)
    MOV R116, UR33                                      // true_u16
    UMOV UR33, 0x3254                                   // PRMT selector: patch lo16 BF16
    @UP0 UMOV UR33, 0x5410                              // PRMT selector: patch hi16 BF16
    SHFL.IDX PT, R114, R24, R113, 0x1f {S2 W1 R- B-}    // Launch next escape SHFL BEFORE LDTM!
    BRA.U !UP6, xl_w07_esc_no_fence                     // 98% distinct col -> SKIP FENCE!
    FENCE.VIEW.ASYNC.T {S2 W5 R- B-}                    // 2% same-col repeat -> fence prior STTMs & clear mask
    UMOV UR48, URZ                                      // clear dirty_col_lo
    UMOV UR49, URZ                                      // clear dirty_col_hi
    xl_w07_esc_no_fence:
    LDTM R115, tmem[UR40] {S1 W2 R- B2,5}               // Wait B2 (prev STTM R115 read) & B5 (FENCE); write W2
    @!UP1 ULOP3.LUT UR48, UR48, UR39, URZ, 0xfc, !UPT   // Mark col dirty in UR48:UR49 (hidden in LDTM!)
    @UP1  ULOP3.LUT UR49, UR49, UR39, URZ, 0xfc, !UPT   // mark col 32..55 dirty in UR49
    R2UR UR38, R114 {S2 W- R- B1}                       // Receive next escape (hidden in LDTM; drains W1!)
    @P0 PRMT R115, R115, UR33, R116 {S5 W- R- B2}       // Wait B2 (LDTM) & patch target lane
    STTM tmem[UR40], R115 {S1 W- R2 B-}                 // Async TMEM store (read-track R2; no inner FENCE!)
    BRA.U UP5, xl_w07_esc_inner_loop                    // next escape in 32-lane batch
    FENCE.VIEW.ASYNC.T {S2 W5 R- B2}                    // Single FENCE & drain SB2 for escape batch!
    UISETP.LE.U32.AND UP0, UPT, UR36, 0x20, UPT         // all escapes patched (rem <= 32)?
    BRA.U UP0, xl_w07_signal_af                         // return to xl_w07_signal_af
    UIADD3 UR36, UPT, UPT, UR36, -0x20, URZ             // rem_cnt -= 32
    UIADD3 UR35, UPT, UPT, UR35, 0x20, URZ              // warp_esc_off += 32
    IADD3 R25, R17.reuse, UR35, RZ                      // next batch idx = off + lane
    ISETP.LT.U32.AND P0, PT, R17, UR36, PT              // P0 = (lane < rem_cnt)
    IMAD.WIDE.U32 R26, R25, 0x4, R118                   // &esc_pool_own[off + lane]
    @P0 LDG.E R24, desc[UR42][R26.64] {S1 W1 R- B-}     // Next batch (W1, NEVER W4!)
    UMOV UR37, URZ                                      // reset e_in_batch = 0
    BRA.U xl_w07_esc_batch_setup                        // process next <=32 escapes


    // ---- Amortized Previous-Step ActSet Zeroing (overlapped with KIND_LM weight streaming!) ----
    xl_w811_zero_prev_actset:
    UIADD3 UR40, UPT, UPT, UR52, -0x1, URZ              // prev_step = step - 1
    ULOP3.LUT UR40, UR40, 0xff, URZ, 0xc0, !UPT         // ring slot = prev_step & 255
    USHF.L.U32 UR40, UR40, 0x2, URZ                     // slot * 4 B byte offset
    USHF.L.U32 UR55, UR6, 0x1, URZ                      // target = die_sms * 2 (W15+W8)
    MOV R24, UR40                                       // offset -> R24
    xl_w811_wait_sz_prev:
    @P4 LDG.E.STRONG.GPU R26, [R24.U32+UR10+0x200]      // poll step_zero_arr[step-1]
    ISETP.LT.U32.AND P0, PT, R26, UR55, P4              // still < 2 * die_sms?
    @P0 BRA.U.ANY xl_w811_wait_sz_prev                  // wait prior step consumers done
    UIADD3 UR40, UPT, UPT, UR52, -0x2, URZ              // old_step = step - 2
    ULOP3.LUT UR40, UR40, 0xff, URZ, 0xc0, !UPT         // ring slot = old_step & 255
    USHF.L.U32 UR40, UR40, 0x2, URZ                     // slot * 4 B byte offset
    MOV R24, UR40                                       // offset -> R24
    ULOP3.LUT UR40, UR25, UR18, URZ, 0xfc, !UPT         // my_rank | q (0 iff SM 0 W8)
    ISETP.EQ.U32.AND P0, PT, RZ, UR40, P4               // P0 = (SM 0 W8 lane 0)
    @P0 STG.E.STRONG.GPU [R24.U32+UR10+0x200], RZ       // reset step_zero_arr[step-2] = 0
    UIADD3 UR40, UPT, UPT, UR52, -0x1, URZ              // prev_step = step - 1
    ULOP3.LUT UR40, UR40, 0x1, URZ, 0xc0, !UPT          // prev_parity = prev_step & 1
    UIMAD UR55, UR40, 0x2e0000, URZ                     // prev_parity * 0x2e0000
    UIADD3 UR55, UPT, UPT, UR55, 0x1000, URZ            // ActSet[prev] base (+0x1000)
    USHF.L.U32 UR40, UR18, 0x5, URZ                     // q * 32
    IADD3 R26, R17, UR40, RZ                            // q * 32 + lane (128 threads)
    MOV R27, UR25                                       // my_rank
    SHF.L.U32 R27, R27, 0x7, RZ                         // my_rank * 128 u128s
    IADD3 R26, R26, R27, RZ                             // start u128 idx
    USHF.L.U32 UR40, UR6, 0x7, URZ                      // stride = die_sms * 128 u128s
    xl_w811_zero_loop:
    ISETP.LT.U32.AND P0, PT, R26, 0x2e000, PT           // idx < 2.875 MiB / 16 B?
    SHF.L.U32 R28, R26, 0x4, RZ                         // byte off = idx * 16 B
    IADD3 R28, R28, UR55, RZ                            // + ActSet[prev] base
    IADD3 R26, R26, UR40, RZ                            // idx += stride
    IADD3 R28, P1, PT, R28, UR10, RZ                    // &ActSet[prev][idx] lo
    IADD3.X R29, PT, PT, RZ, UR11, RZ, P1, !PT          // &ActSet[prev][idx] hi
    @P0 STG.E.128.STRONG.GPU desc[UR42][R28.64], RZ     // keep ActSet[step-1] L2-pinned across LM!
    @P0 BRA.U.ANY xl_w811_zero_loop                     // loop remaining ActSet[prev]
    FENCE.VIEW.ASYNC.G {S- W0 R- B-}                    // Drain zeroed ActSet[prev] STGs (SB0)
    DEPBAR.LE SB0, 0x0                                  // Wait SB0 before recording zeroed_step!
    ERRBAR                                              // Drain warp LSU store buffer
    UMOV UR32, UR52                                     // zeroed_step = step
    BRA.U xl_w811_after_zero                            // continue LM / STEP_END dispatch

    // ---- STEP_END / DONE: Symmetric Argmax -> Embedding (h_buf[0] own half + h_scaled[0] + ln_part[0]) ----
    xl_w811_step_end:
    MOV R32, UR26                                       // CTA best_val (FP32)
    MOV R33, UR27                                       // CTA best_tok
    LOP3.LUT R33, R33, 0xffffffff, RZ, 0x3c, !PT        // ~best_tok (lower tok wins max)
    FADD.FTZ R32, R32, RZ                               // canonicalize -0.0 -> +0.0 for tie-breaks
    SHF.R.S32.HI R34, RZ, 0x1f, R32                     // sign mask (0 if +, -1 if -)
    LOP3.LUT R34, R34, 0x80000000, RZ, 0xfc, !PT        // order-preserving key mask
    LOP3.LUT R32, R32, R34, RZ, 0x3c, !PT               // FP32 -> sortable u32 key
    ULOP3.LUT UR35, UR52, 0x1, URZ, 0xc0, !UPT          // step & 1 slot parity
    USHF.L.U32 UR36, UR35, 0x3, URZ                     // parity * 8 B (u64 slots)
    USHF.L.U32 UR37, UR35, 0x2, URZ                     // parity * 4 B (u32 counters)
    MOV R30, UR36                                       // u64 slot off -> R30
    MOV R31, UR37                                       // u32 counter off -> R31
    MOV R34, R33                                        // lo32 = ~best_tok
    MOV R35, R32                                        // hi32 = sortable best_val
    @P4 ATOMG.E.MAX.64.STRONG.GPU PT, R36, [R30.U32+UR10+0x700], R34  // die_best[p] = max(die_best, warp)
    LDCU.64 UR26, c[0x3][0x860]                         // reset running {-1e30f, 0}
    ISETP.EQ.U32.AND P0, PT, R36, R36, P4               // RAW dep: wait L2 ACK of ATOMG.MAX.64!
    @P0 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x118], RZ  // w811_bar (mbar[35])
    MOV R25, UR30                                       // phase bit for TRYWAIT
    xl_w811_se_bar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x118], R25  // sync W8..11 after ATOMG.MAX
    @!P0 BRA.U.ANY xl_w811_se_bar                       // spin until all 4 warps done
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT   // flip w811_bar phase
    MOV R25, 0x1                                        // increment value = 1
    @P3 ATOMG.E.ADD.STRONG.GPU PT, R36, [R31.U32+UR10+0x780], R25  // old = argmax_arr[p]++ (+0x780)
    @P3 IADD3 R36, R36, 0x1, RZ                         // new arrival count = old + 1
    @P3 ISETP.EQ.U32.AND P0, PT, R36, UR6, PT           // is this last CTA on die?
    @P3 SEL R36, R25, RZ, P0                            // is_last_cta = (0 or 1)
    @P3 STS [UR16+0xa54], R36                           // stash is_last_cta in SMEM
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x118], RZ  // w811_bar: broadcast is_last_cta to W8..11
    MOV R25, UR30                                       // phase bit for TRYWAIT
    xl_w811_se_bar2:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x118], R25  // wait is_last_cta broadcast
    @!P0 BRA.U.ANY xl_w811_se_bar2                      // spin until broadcast ready
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT   // flip w811_bar phase
    LDS R36, [UR16+0xa54]                               // load is_last_cta
    R2UR UR38, R36                                      // uniform is_last_cta
    UISETP.NE.U32.AND UP0, UPT, UR38, URZ, UPT          // UP0 = is_last_cta (uniform across W8..11!)
    UISETP.EQ.U32.AND UP2, UPT, UR47, 0x7, UPT          // UP2 = KIND_DONE
    BRA.U UP0, xl_w811_last_cta                         // last CTA runs cross-die exchange
    BRA.U UP2, xl_teardown                              // non-last DONE -> teardown
    BRA.U xl_w811_se_wait_amx                           // non-last waits argmax_done

    // ---- Last CTA/Die: Cross-Die ATOMG.E.MAX.64 Argmax Exchange & Global Token Write ----
    xl_w811_last_cta:
    UISETP.EQ.U32.AND UP6, UPT, UR18, URZ, UPT          // q == 0 (W8)?
    BRA.U !UP6, xl_w811_last_nonw8                      // W9..11 wait for winning tok
    MOV R25, 0x1                                        // restore R25=1 after xl_w811_se_bar2 phase check!
    LDG.E.64.STRONG.GPU R36, [R30.U32+UR10+0x700]       // read own die_best[p] (+0x700, all lanes)
    @P4 ATOMG.E.EXCH.64.STRONG.GPU PT, RZ, [R30.U32+UR8+0x680], R36 // publish own best to peer +0x680
    xl_w811_wait_peer_best:
    LDG.E.64.STRONG.GPU R38, [R30.U32+UR10+0x680]       // sentinel-poll own +0x680 (written by peer!)
    LOP3.LUT P0, RZ, R38, R39, RZ, 0xfc, !PT            // (lo | hi) != 0 (~tok always non-zero!)
    @!P0 BRA.U.ANY xl_w811_wait_peer_best               // exits once all 32 lanes read non-zero
    ISETP.GE.U32.AND P0, PT, R36, R38, PT               // lo: own ~tok >= peer ~tok?
    ISETP.GE.U32.AND.EX P0, PT, R37, R39, PT, P0        // 64b unsigned: own >= peer (lower tok wins)
    SEL R36, R36, R38, P0                               // winning ~tok in R36
    LOP3.LUT R36, R36, 0xffffffff, RZ, 0x3c, !PT        // un-invert ~tok -> global token_id
    UISETP.EQ.U32.AND UP1, UPT, UR24, URZ, UPT          // Die 0 writes out_tokens[step]?
    BRA.U !UP1, xl_w811_skip_tok_wr                     // Die 1 skips out_tokens write
    LDCU.64 UR40, c[0x0][0x5d0]                         // out_tokens ptr
    USHF.L.U32 UR46, UR52, 0x2, URZ                     // step * 4 B
    MOV R27, UR46                                       // offset -> R27
    FENCE.VIEW.ASYNC.G {S- W0 R- B-}                    // drain prior stores (SB0) before token write
    DEPBAR.LE SB0, 0x0                                  // wait SB0 completion
    ERRBAR                                              // drain warp LSU store buffer
    @P4 STG.E.STRONG.GPU [R27.U32+UR40], R36            // write out_tokens[step] = tok
    xl_w811_skip_tok_wr:
    BRA.U UP2, xl_w811_done_publish                     // KIND_DONE -> publish all_done
    @P4 STG.E.64.STRONG.GPU [R30.U32+UR10+0x700], RZ    // reset die_best[p]
    @P4 STG.E.64.STRONG.GPU [R30.U32+UR10+0x680], RZ    // reset argmax_peer[p]
    @P4 STG.E.STRONG.GPU    [R31.U32+UR10+0x780], RZ    // reset argmax_arr[p]
    @P4 STG.E.STRONG.GPU    [R31.U32+UR10+0x800], RZ    // reset both_dies[p]
    @P4 STS [UR16+0xa54], R36                           // publish winning token_id to W9..11
    BRA.U xl_w811_last_bar                              // sync tok across W8..11
    xl_w811_last_nonw8:
    BRA.U UP2, xl_teardown                              // KIND_DONE: W9..11 join teardown directly!
    xl_w811_last_bar:
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x118], RZ  // w811_bar: W8..11 sync winning token_id!
    MOV R25, UR30                                       // phase bit for TRYWAIT
    xl_w811_last_bar_wait:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x118], R25  // wait tok broadcast bar
    @!P0 BRA.U.ANY xl_w811_last_bar_wait                // spin until W8 posts tok
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT   // flip w811_bar phase
    LDS R36, [UR16+0xa54]                               // winning token_id (all 4 warps!)
    UIADD3 UR40, UPT, UPT, UR52, 0x1, URZ               // next_step = step + 1
    ULOP3.LUT UR41, UR40, 0x1, URZ, 0xc0, !UPT          // next_parity = next_step & 1
    R2UR UR38, R36                                      // uniform winning token_id
    UISETP.GE.U32.AND UP1, UPT, UR38, 0x6230, UPT       // token_id >= 25,136 (Die 1)?
    UMOV UR35, URZ                                      // preserve UR44:45 (evict_pol)!
    @UP1 UMOV UR35, 0x1                                 // owner_die = 1
    UISETP.EQ.U32.AND UP1, UPT, UR35, UR24, UPT         // does this die own token_id?
    BRA.U !UP1, xl_w811_se_wait_amx                     // non-owner waits argmax_done
    UIMAD UR35, UR24, -0x6230, UR38                     // local_row (0..25135)
    USHF.R.U32.HI UR46, URZ, 0x4, UR35                  // tile_idx = local_row >> 4
    ULOP3.LUT UR35, UR35, 0xf, URZ, 0xc0, !UPT          // row16 = local_row & 15
    USHF.R.U32.HI UR56, URZ, 0x2, UR35                  // wq = row16 >> 2 (0..3)
    ULOP3.LUT UR57, UR35, 0x3, URZ, 0xc0, !UPT          // r4 = row16 & 3 (0..3)
    // Load em_own, w_own, lm_off_256_own; compute tile body base, esc_pool_own, stage metas.
    USHF.L.U32 UR50, UR24, 0x3, URZ                     // side * 8 B c[0x0] off
    LDCU.64 UR48, c[0x0][0x5e0]                         // {lm_off_d0_256, lm_off_d1_256}
    UISETP.EQ.U32.AND UP2, UPT, UR24, URZ, UPT          // UP2 = (side == 0)
    USEL UR48, UR48, UR49, UP2                          // UR48 = lm_off_256_own
    LDCU.64 UR38, c[0x0][UR50+0x590]                    // UR38:39 = em_own
    LDCU.64 UR50, c[0x0][UR50+0x580]                    // UR50:51 = w_own
    UIMAD.WIDE.U32 UR48, UR48, 0x100, UR50              // w_own + lm_off_256_own * 256
    UIMAD.WIDE.U32 UR48, UR46, 0x9600, UR48             // UR48:49 = w_tile_base (38,400 B/tile)
    UMOV UR36, 0x4a4                                    // D1 stages/layer = 1188
    @UP2 UMOV UR36, 0x4bc                               // D0 stages/layer = 1212
    UIMAD UR37, UR4, UR36, URZ                          // lm_stage_base_own
    ULEA UR36, UR5, UR37, 0x1                           // total_stages_own
    UIMAD.WIDE.U32 UR50, UR36, 0x20, UR38               // UR50:51 = esc_pool_own
    ULEA UR37, UR46, UR37, 0x1                          // lm_stage_base_own + tile_idx * 2
    UIADD3 UR36, UPT, UPT, UR37, UR24, URZ              // st_832
    ULOP3.LUT UR35, UR24, 0x1, URZ, 0x3c, !UPT          // side ^ 1 (preserve UR41!)
    UIADD3 UR37, UPT, UPT, UR37, UR35, URZ              // st_768
    USHF.L.U32 UR36, UR36, 0x5, URZ                     // st_832 * 32 B
    ULEA UR36, UR56, UR36, 0x3                          // st_832 * 32 + wq * 8
    USHF.L.U32 UR37, UR37, 0x5, URZ                     // st_768 * 32 B
    ULEA UR37, UR56, UR37, 0x3                          // st_768 * 32 + wq * 8
    MOV R24, UR36                                       // meta_832 off -> R24
    IADD3 R24, P0, PT, R24, UR38, RZ                    // &em_own[st_832][wq] lo
    IADD3.X R25, PT, PT, RZ, UR39, RZ, P0, !PT          // &em_own[st_832][wq] hi
    LDG.E.64 R72, [R24.64]                              // {off_832, hb_cnt_832}
    MOV R24, UR37                                       // meta_768 off -> R24
    IADD3 R24, P0, PT, R24, UR38, RZ                    // &em_own[st_768][wq] lo
    IADD3.X R25, PT, PT, RZ, UR39, RZ, P0, !PT          // &em_own[st_768][wq] hi
    LDG.E.64 R74, [R24.64]                              // {off_768, hb_cnt_768}
    R2UR UR60, R72                                      // off_832
    R2UR UR61, R73                                      // hb_cnt_832
    R2UR UR62, R74                                      // off_768
    R2UR UR63, R75                                      // hb_cnt_768
    USHF.R.U32.HI UR38, URZ, 0x18, UR61                 // hb_832 = hb_cnt_832 >> 24
    UIMAD UR38, UR38, 0x01010101, URZ                   // UR38 = hb4_832
    USHF.R.U32.HI UR39, URZ, 0x18, UR63                 // hb_768 = hb_cnt_768 >> 24
    UIMAD UR39, UR39, 0x01010101, URZ                   // UR39 = hb4_768
    UMOV UR36, 0x4800                                   // D1 stage offset for 832-half
    UMOV UR37, URZ                                      // D1 stage offset for 768-half
    @UP2 UMOV UR36, URZ                                 // D0 stage offset for 832-half
    @UP2 UMOV UR37, 0x4e00                              // D0 stage offset for 768-half
    USHF.L.U32 UR58, UR56, 0x5, URZ                     // wq * 32

    // ---- 4-Warp Parallel F8C12 Body Decode of Winning wte Row (Cases A/B/C -> mha_merge SMEM) ----
    // Decode 200 x 8 BF16s of wte row (Cases A/B/C) -> mha_merge SMEM (+0x14800..+0x1547f, idle at STEP_END).
    USHF.L.U32 UR46, UR18, 0x5, URZ                     // q * 32
    IADD3 R33, R17, UR46, RZ                            // c = q * 32 + lane (4w parallel!)
    xl_emb_f8_decode_loop:
    ISETP.LT.U32.AND P1, PT, R33, 0xc8, PT              // c < 200
    ISETP.GE.U32.AND P6, PT, R33, 0x68, P1              // is_hi = (c >= 104)
    IADD3 R34, R33, -0x68, RZ                           // ck = c - 104 for hi half
    SEL R34, R34, R33, P6                               // ck = is_hi ? (c - 104) : c
    SHF.R.U32.HI R35, RZ, 0x4, R34                      // wave = ck >> 4 (0..6)
    LOP3.LUT R37, R34, 0x8, RZ, 0xc0, !PT               // isolate bit 3 (half)
    SHF.R.U32.HI R37, RZ, 0x3, R37                      // half = (ck >> 3) & 1
    LOP3.LUT R36, R34, 0x7, RZ, 0xc0, !PT               // j = ck & 7
    SHF.L.U32 R38, R36, 0x2, RZ                         // j * 4
    IADD3 R39, R38, UR58, RZ                            // 32*wq + 4*j
    IADD3 R39, R39, UR57, RZ                            // tmem_lane = 32*wq + 4*j + r4
    ISETP.LT.U32.AND P0, PT, R35, 0x4, PT               // Case A: wave < 4
    ISETP.LT.U32.AND P2, PT, R35, 0x6, !P0              // Case B: 4 <= wave < 6
    // Case A offsets
    SHF.R.U32.HI R48, RZ, 0x1, R35                      // wave >> 1
    SHF.L.U32 R48, R48, 0xc, RZ                         // (wave>>1)*0x1000
    SHF.L.U32 R49, R39, 0x5, RZ                         // tmem_lane * 32
    IADD3 R48, R48, R49, RZ                             // + tmem_lane * 32
    LOP3.LUT R50, R35, 0x1, RZ, 0xc0, !PT               // wave & 1
    SHF.L.U32 R50, R50, 0x4, RZ                         // (wave&1)*16
    IADD3 R48, R48, R50, RZ                             // + (wave&1) * 16
    SHF.L.U32 R51, R37, 0x3, RZ                         // half*8
    IADD3 R48, R48, R51, RZ                             // low_a
    IADD3 R52, R49, 0x2000, RZ                          // Case A nib base + tmem_lane*32
    SHF.L.U32 R50, R35, 0x3, RZ                         // wave * 8
    IADD3 R52, R52, R50, RZ                             // nib_a
    // Case B offsets (w_rel = wave - 4)
    IADD3 R50, R35, -0x4, RZ                            // w_rel = wave - 4
    SHF.L.U32 R53, R50, 0x4, RZ                         // w_rel * 16
    IADD3 R53, R53, R49, RZ                             // + tmem_lane * 32
    IADD3 R53, R53, R51, RZ                             // + half * 8
    IADD3 R53, R53, 0x3000, RZ                          // low_b
    SHF.L.U32 R54, R39, 0x4, RZ                         // tmem_lane * 16
    IADD3 R54, R54, 0x4000, RZ                          // Case B nib base (+0x4000)
    SHF.L.U32 R50, R50, 0x3, RZ                         // w_rel * 8
    IADD3 R54, R54, R50, RZ                             // nib_b
    // Case C offsets (wave == 6, half == 0, !is_hi)
    SHF.L.U32 R55, R39, 0x3, RZ                         // tmem_lane * 8
    IADD3 R55, R55, 0x4800, RZ                          // low_c
    SHF.L.U32 R56, R39, 0x2, RZ                         // tmem_lane * 4
    IADD3 R56, R56, 0x4c00, RZ                          // nib_c
    // 3-way select: low = P0 ? low_a : (P2 ? low_b : low_c)
    SEL R53, R53, R55, P2                               // Case B vs Case C low_off
    SEL R48, R48, R53, P0                               // final low_off
    SEL R54, R54, R56, P2                               // Case B vs Case C nib_off
    SEL R52, R52, R54, P0                               // final nib_off
    MOV R50, UR37                                       // st_off for hi (768-half)
    MOV R51, UR36                                       // st_off for lo (832-half)
    SEL R50, R50, R51, P6                               // st_off
    IADD3 R48, R48, R50, RZ                             // stage-relative low_off
    IADD3 R52, R52, R50, RZ                             // stage-relative nib_off
    IADD3 R64, P3, PT, R48, UR48, RZ                    // &wte_low lo
    IADD3.X R65, PT, PT, RZ, UR49, RZ, P3, !PT          // low_ptr
    IADD3 R66, P3, PT, R52, UR48, RZ                    // &wte_nib lo
    IADD3.X R67, PT, PT, RZ, UR49, RZ, P3, !PT          // nib_ptr
    @P1 LDG.E.64 R40, [R64.64]                          // load 8 low bytes of wte chunk
    PLOP3.LUT P3, PT, P0, P2, P1, 0xa8, 0x0             // P3 = P1 && (P0 || P2)
    PLOP3.LUT P5, PT, P0, P2, P1, 0x02, 0x0             // P5 = P1 && !P0 && !P2 (Case C)
    @P3 LDG.E.64 R42, [R66.64]                          // load 8B nibbles (Cases A/B)
    @P5 LDG.E    R42, [R66.64]                          // load 4B nibbles (Case C)
    // Unified ROTR4 unpack for Cases A/B/C!
    SHF.R.W.U32 R48, R42, 0x4, R42                      // rotr4(nv0)
    SHF.R.W.U32 R49, R43, 0x4, R43                      // rotr4(nv1)
    ISETP.NE.U32.AND P3, PT, R37, RZ, PT                // half != 0
    SEL R50, R48, R42, P3                               // nv0 = half ? rotr4(R42) : R42
    SEL R51, R49, R43, P3                               // nv1_ab = half ? rotr4(R43) : R43
    SEL R51, R48, R51, P5                               // nv1 = is_case_c ? rotr4(R42) : nv1_ab
    MOV R52, UR39                                       // hb4 for hi (768-half)
    MOV R53, UR38                                       // hb4 for lo (832-half)
    SEL R52, R52, R53, P6                               // hb4 = is_hi ? hb4_768 : hb4_832
    LOP3.LUT R50, R50, 0x87878787, RZ, 0xc0, !PT        // mask e0..3 sign + 3b exp off
    LOP3.LUT R51, R51, 0x87878787, RZ, 0xc0, !PT        // mask e4..7 sign + 3b exp off
    IADD3 R50, R50, R52, RZ                             // e0..3 high bytes += hb4
    IADD3 R51, R51, R52, RZ                             // e4..7 high bytes += hb4
    PRMT R44, R40.reuse, 0x5140, R50.reuse              // zip e0..1 -> BF16x2
    PRMT R45, R40, 0x7362, R50                          // zip e2..3 -> BF16x2
    PRMT R46, R41.reuse, 0x5140, R51.reuse              // zip e4..5 -> BF16x2
    PRMT R47, R41, 0x7362, R51                          // zip e6..7 -> BF16x2
    SHF.L.U32 R38, R33, 0x4, RZ                         // c * 16 B SMEM offset
    @P1 STS.128 [R38+UR16+0x14800], R44                 // store 8 BF16s -> mha_merge
    IADD3 R33, R33, 0x80, RZ                            // c += 128 (4 warps x 32)
    ISETP.LT.U32.AND P0, PT, R33, 0xc8, PT              // more chunks (c < 200)?
    VOTEU.ANY UP1, P0                                   // uniform loop-active check
    BRA.U UP1, xl_emb_f8_decode_loop                    // next decode chunk wave
    // w811_bar #1: wait for all 4 warps to finish F8C12 body decode into mha_merge SMEM
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x118], RZ  // arrive w811_bar (#1)
    MOV R25, UR30                                       // phase bit for TRYWAIT
    xl_emb_dec_bar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x118], R25  // wait all 4w decode done
    @!P0 BRA.U.ANY xl_emb_dec_bar                       // spin until decode visible
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT   // flip w811_bar phase
    // Only W8 (q==0) runs 2-pass escape patcher into mha_merge SMEM
    UISETP.EQ.U32.AND UP1, UPT, UR18, URZ, UPT          // is W8 (escape patch owner)?
    BRA.U !UP1, xl_emb_esc_bar                          // W9..11 wait at esc_bar

    // ---- W8 2-Pass Escape Patch into mha_merge SMEM (832-Half + 768-Half) ----
    // 2-pass 32-lane-parallel escape patch into mha_merge SMEM (pass 0: st_832 @ +0, pass 1: st_768 @ +0x680).
    UMOV UR36, UR60                                     // esc_off (pass 0: st_832)
    ULOP3.LUT UR37, UR61, 0xffffff, URZ, 0xc0, !UPT     // esc_cnt
    UIADD3 UR38, UPT, UPT, UR16, 0x14800, URZ           // dst_base = smem + 0x14800
    UMOV UR39, URZ                                      // pass = 0
    xl_emb_esc_pass:
    MOV R33, R17                                        // e = lane (stride 32)
    xl_emb_esc_loop:
    ISETP.LT.U32.AND P0, PT, R33, UR37, PT              // e < esc_cnt?
    VOTEU.ANY UP1, P0                                   // any lane has escape left?
    BRA.U !UP1, xl_emb_esc_next                         // pass finished -> next half
    IADD3 R34, R33, UR36, RZ                            // esc_idx = esc_off + e
    LEA R64, P2, R34, UR50, 0x2                         // &esc_pool_own[off + e] lo
    IADD3.X R65, PT, PT, RZ, UR51, RZ, P2, !PT          // hi
    @P0 LDG.E R35, [R64.64]                             // load escape record u32
    SHF.R.U32.HI R36, RZ, 0xc, R35                      // rec >> 12
    LOP3.LUT R36, R36, 0x3, RZ, 0xc0, !PT               // r4_e
    ISETP.EQ.U32.AND P2, PT, R36, UR57, P0              // r4_e == r4 && active
    LOP3.LUT R37, R35, 0xfff, RZ, 0xc0, !PT             // k12
    SHF.R.U32.HI R38, RZ, 0x10, R35                     // true_u16
    SHF.L.U32 R37, R37, 0x1, RZ                         // k12 * 2
    IADD3 R37, R37, UR38, RZ                            // dst_base + k12 * 2
    @P2 STS.U16 [R37], R38                              // patch exact BF16 in mha_merge
    IADD3 R33, R33, 0x20, RZ                            // e += 32
    BRA.U xl_emb_esc_loop                               // loop next 32 escapes
    xl_emb_esc_next:
    UISETP.NE.U32.AND UP1, UPT, UR39, URZ, UPT          // already completed pass 1?
    BRA.U UP1, xl_emb_esc_bar                           // both halves patched -> sync
    UMOV UR39, 0x1                                      // pass = 1 (768-half)
    UMOV UR36, UR62                                     // esc_off (pass 1: st_768)
    ULOP3.LUT UR37, UR63, 0xffffff, URZ, 0xc0, !UPT     // esc_cnt
    UIADD3 UR38, UPT, UPT, UR38, 0x680, URZ             // dst_base += 832 * 2 (0x680)
    BRA.U xl_emb_esc_pass                               // patch 768-half escapes
    // w811_bar #2: sync W8 escape patch before all 4 warps consume decoded wte!
    xl_emb_esc_bar:
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x118], RZ  // arrive w811_bar (#2)
    MOV R25, UR30                                       // phase bit for TRYWAIT
    xl_emb_esc_bar_wait:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x118], R25  // wait W8 escape patch done
    @!P0 BRA.U.ANY xl_emb_esc_bar_wait                  // spin until patch visible
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT   // flip w811_bar phase
    // Restore P3/P5 invariants for W8..11.
    ISETP.EQ.U32.AND P3, PT, RZ, UR18, P4               // restore P3 = (q==0 && lane==0)
    ISETP.LT.U32.AND P5, PT, R17, 0x4, PT               // restore P5 = (lane < 4)

    // ---- 4-Warp Embed Consume: h = wte + wpe -> Both Dies h_scaled[0], h_buf[0], ln_part[0] ----
    // Setup ActSet, aux, wpe, ln_1_w[0], then 4w parallel consume from mha_merge SMEM.
    UIMAD UR54, UR41, 0x2e0000, URZ                     // next_parity * 0x2e0000
    UIADD3 UR54, UPT, UPT, UR54, 0x1000, URZ            // next_set_off
    UIADD3 UR55, UPT, UPT, UR54, 0x01a000, URZ          // next h_buf[0]
    UIADD3 UR59, UPT, UPT, UR54, 0x0dc000, URZ          // next h_scaled[0]
    LDCU.64 UR38, c[0x0][0x5a0]                         // aux ptr (preserve UR28 w011_bar_phase!)
    LDCU UR35, c[0x0][0x5ec]                            // pos
    UIADD3 UR35, UPT, UPT, UR35, UR40, URZ              // pos + step + 1
    LDS R26, [UR16+0x468]                               // aux_offs[10] = wpe
    LDS R27, [UR16+0x470]                               // aux_offs[12] = ln_w_all (row 0 = ln_1_w[0])
    UIMAD UR35, UR35, 0xc80, URZ                        // (pos+step+1) * 3200 B
    IADD3 R26, R26, UR35, RZ                            // wpe[next_pos] byte offset
    USHF.L.U32 UR46, UR18, 0x5, URZ                     // q * 32
    IADD3 R33, R17, UR46, RZ                            // c = q * 32 + lane (4w parallel!)
    xl_emb_loop:
    ISETP.LT.U32.AND P1, PT, R33, 0xc8, PT              // c < 200 (1600 / 8 elems)
    SHF.L.U32 R38, R33, 0x4, RZ                         // c * 16 B
    @P1 LDS.128 R40, [R38+UR16+0x14800]                 // 8 decoded lossless BF16s wte
    SHF.L.U32 R38, R33, 0x4, RZ                         // c * 16 B
    IADD3 R39, R38, R26, RZ                             // wpe byte offset
    @P1 LDG.E.128 R44, [R39.U32+UR38]                   // 8 BF16s wpe
    IADD3 R39, R38, R27, RZ                             // ln_1_w[0] byte offset
    @P1 LDG.E.128 R64, [R39.U32+UR38]                   // 8 BF16s ln_1_w[0]
    LOP3.LUT R49, R40, 0xffff0000, RZ, 0xc0, !PT        // unpack wte[1] BF16->F32
    SHF.L.U32 R48, R40, 0x10, RZ                        // unpack wte[0] BF16->F32
    LOP3.LUT R36, R44, 0xffff0000, RZ, 0xc0, !PT        // unpack wpe[1] BF16->F32
    SHF.L.U32 R35, R44, 0x10, RZ                        // unpack wpe[0] BF16->F32
    @P1 FADD.FTZ R48, R48, R35                          // h[0] = wte[0] + wpe[0]
    @P1 FADD.FTZ R49, R49, R36                          // h[1] = wte[1] + wpe[1]
    LOP3.LUT R51, R41, 0xffff0000, RZ, 0xc0, !PT        // unpack wte[3] BF16->F32
    SHF.L.U32 R50, R41, 0x10, RZ                        // unpack wte[2] BF16->F32
    LOP3.LUT R36, R45, 0xffff0000, RZ, 0xc0, !PT        // unpack wpe[3] BF16->F32
    SHF.L.U32 R35, R45, 0x10, RZ                        // unpack wpe[2] BF16->F32
    @P1 FADD.FTZ R50, R50, R35                          // h[2] = wte[2] + wpe[2]
    @P1 FADD.FTZ R51, R51, R36                          // h[3] = wte[3] + wpe[3]
    LOP3.LUT R53, R42, 0xffff0000, RZ, 0xc0, !PT        // unpack wte[5] BF16->F32
    SHF.L.U32 R52, R42, 0x10, RZ                        // unpack wte[4] BF16->F32
    LOP3.LUT R36, R46, 0xffff0000, RZ, 0xc0, !PT        // unpack wpe[5] BF16->F32
    SHF.L.U32 R35, R46, 0x10, RZ                        // unpack wpe[4] BF16->F32
    @P1 FADD.FTZ R52, R52, R35                          // h[4] = wte[4] + wpe[4]
    @P1 FADD.FTZ R53, R53, R36                          // h[5] = wte[5] + wpe[5]
    LOP3.LUT R55, R43, 0xffff0000, RZ, 0xc0, !PT        // unpack wte[7] BF16->F32
    SHF.L.U32 R54, R43, 0x10, RZ                        // unpack wte[6] BF16->F32
    LOP3.LUT R36, R47, 0xffff0000, RZ, 0xc0, !PT        // unpack wpe[7] BF16->F32
    SHF.L.U32 R35, R47, 0x10, RZ                        // unpack wpe[6] BF16->F32
    @P1 FADD.FTZ R54, R54, R35                          // h[6] = wte[6] + wpe[6]
    @P1 FADD.FTZ R55, R55, R36                          // h[7] = wte[7] + wpe[7]
    // Compute canonicalized BF16 h_scaled[0] = bf16(h * ln_1_w[0]) -> R68..71, store 16B to BOTH dies!
    LOP3.LUT R36, R64, 0xffff0000, RZ, 0xc0, !PT        // unpack ln_1_w[1]
    SHF.L.U32 R35, R64, 0x10, RZ                        // unpack ln_1_w[0]
    FMUL.FTZ R35, R48, R35                              // h[0] * ln_1_w[0]
    FMUL.FTZ R36, R49, R36                              // h[1] * ln_1_w[1]
    F2FP.BF16.F32.PACK_AB R68, R36, R35                 // pack h_scaled[0..1]
    LOP3.LUT R36, R65, 0xffff0000, RZ, 0xc0, !PT        // unpack ln_1_w[3]
    SHF.L.U32 R35, R65, 0x10, RZ                        // unpack ln_1_w[2]
    FMUL.FTZ R35, R50, R35                              // h[2] * ln_1_w[2]
    FMUL.FTZ R36, R51, R36                              // h[3] * ln_1_w[3]
    F2FP.BF16.F32.PACK_AB R69, R36, R35                 // pack h_scaled[2..3]
    LOP3.LUT R36, R66, 0xffff0000, RZ, 0xc0, !PT        // unpack ln_1_w[5]
    SHF.L.U32 R35, R66, 0x10, RZ                        // unpack ln_1_w[4]
    FMUL.FTZ R35, R52, R35                              // h[4] * ln_1_w[4]
    FMUL.FTZ R36, R53, R36                              // h[5] * ln_1_w[5]
    F2FP.BF16.F32.PACK_AB R70, R36, R35                 // pack h_scaled[4..5]
    LOP3.LUT R36, R67, 0xffff0000, RZ, 0xc0, !PT        // unpack ln_1_w[7]
    SHF.L.U32 R35, R67, 0x10, RZ                        // unpack ln_1_w[6]
    FMUL.FTZ R35, R54, R35                              // h[6] * ln_1_w[6]
    FMUL.FTZ R36, R55, R36                              // h[7] * ln_1_w[7]
    F2FP.BF16.F32.PACK_AB R71, R36, R35                 // pack h_scaled[6..7]
    HSET2.BF16_V2.EQ.AND R35, R68, RZ.H0_H0, PT         // detect +0.0 sentinel [0..1]
    LOP3.LUT R68, R68, 0x80008000, R35, 0xf8, !PT       // map +0.0 -> -0.0 [0..1]
    HSET2.BF16_V2.EQ.AND R35, R69, RZ.H0_H0, PT         // detect +0.0 sentinel [2..3]
    LOP3.LUT R69, R69, 0x80008000, R35, 0xf8, !PT       // map +0.0 -> -0.0 [2..3]
    HSET2.BF16_V2.EQ.AND R35, R70, RZ.H0_H0, PT         // detect +0.0 sentinel [4..5]
    LOP3.LUT R70, R70, 0x80008000, R35, 0xf8, !PT       // map +0.0 -> -0.0 [4..5]
    HSET2.BF16_V2.EQ.AND R35, R71, RZ.H0_H0, PT         // detect +0.0 sentinel [6..7]
    LOP3.LUT R71, R71, 0x80008000, R35, 0xf8, !PT       // map +0.0 -> -0.0 [6..7]
    IADD3 R39, R38, UR59, RZ                            // h_scaled[0] + c * 16 B
    @P1 STG.E.128.STRONG.GPU [R39.U32+UR10], R68        // write h_scaled[0] (own die)
    @P1 STG.E.128.STRONG.GPU [R39.U32+UR8],  R68        // write h_scaled[0] (peer die)
    // Canonicalize +0.0f -> -0.0f for all 8 h_buf floats!
    @P1 FADD2.FTZ.RM R48, R48.F32x2.HI_LO, -0.0         // canonicalize h[0..1] +0->-0
    @P1 FADD2.FTZ.RM R50, R50.F32x2.HI_LO, -0.0         // canonicalize h[2..3] +0->-0
    @P1 FADD2.FTZ.RM R52, R52.F32x2.HI_LO, -0.0         // canonicalize h[4..5] +0->-0
    @P1 FADD2.FTZ.RM R54, R54.F32x2.HI_LO, -0.0         // canonicalize h[6..7] +0->-0
    // Write FULL 1600 F32 h_buf[0] to BOTH dies (UR10:11 own, UR8:9 peer) at +0x01a000!
    SHF.L.U32 R38, R33, 0x5, RZ                         // c * 32 B (8 FP32)
    IADD3 R38, R38, UR55, RZ                            // h_buf[0] + c * 32 B
    @P1 STG.E.128.STRONG.GPU [R38.U32+UR10], R48        // write h_buf[0..3] (own)
    @P1 STG.E.128.STRONG.GPU [R38.U32+UR10+0x10], R52   // write h_buf[4..7] (own)
    @P1 STG.E.128.STRONG.GPU [R38.U32+UR8], R48         // write h_buf[0..3] (peer)
    @P1 STG.E.128.STRONG.GPU [R38.U32+UR8+0x10], R52    // write h_buf[4..7] (peer)
    // Per-8-elem (s1, s2), pair even+odd lanes via SHFL.DOWN(1) -> write 100 ln_part[0] pairs!
    @P1 FADD.FTZ R40, R48, R49                          // s1 = h[0] + h[1]
    @P1 FADD.FTZ R41, R50, R51                          // t1 = h[2] + h[3]
    @P1 FADD.FTZ R40, R40, R41                          // s1 += h[2..3]
    @P1 FADD.FTZ R41, R52, R53                          // t2 = h[4] + h[5]
    @P1 FADD.FTZ R42, R54, R55                          // t3 = h[6] + h[7]
    @P1 FADD.FTZ R41, R41, R42                          // t2 += h[6..7]
    @P1 FADD.FTZ R40, R40, R41                          // s1 = sum(h[0..7])
    @P1 FMUL.FTZ R41, R48, R48                          // s2 = h[0]^2
    @P1 FFMA.FTZ R41, R49, R49, R41                     // += h[1]^2
    @P1 FFMA.FTZ R41, R50, R50, R41                     // += h[2]^2
    @P1 FFMA.FTZ R41, R51, R51, R41                     // += h[3]^2
    @P1 FFMA.FTZ R41, R52, R52, R41                     // += h[4]^2
    @P1 FFMA.FTZ R41, R53, R53, R41                     // += h[5]^2
    @P1 FFMA.FTZ R41, R54, R54, R41                     // += h[6]^2
    @P1 FFMA.FTZ R41, R55, R55, R41                     // += h[7]^2
    SHFL.DOWN PT, R42, R40, 0x1, 0x1f                   // pair odd lane s1
    SHFL.DOWN PT, R43, R41, 0x1, 0x1f                   // pair odd lane s2
    @P1 FADD.FTZ R40, R40, R42                          // 16-elem s1 pair sum
    @P1 FADD.FTZ R41, R41, R43                          // 16-elem s2 pair sum
    @P1 FADD2.FTZ.RM R40, R40.F32x2.HI_LO, -0.0         // canonicalize {s1, s2} +0->-0
    LOP3.LUT R35, R17, 0x1, RZ, 0xc0, !PT               // lane & 1
    ISETP.EQ.U32.AND P0, PT, R35, RZ, P1                // P0 = (even lane && active)
    SHF.R.U32.HI R38, RZ, 0x1, R33                      // pair_idx = c >> 1 (0..99)
    SHF.L.U32 R38, R38, 0x3, RZ                         // pair_idx * 8 B
    IADD3 R38, R38, UR54, RZ                            // next_set_off + pair_idx*8
    @P0 STG.E.64.STRONG.GPU [R38.U32+UR10+0x1000], R40  // write ln_part[0] (own die)
    @P0 STG.E.64.STRONG.GPU [R38.U32+UR8+0x1000],  R40  // write ln_part[0] (peer die)
    IADD3 R33, R33, 0x80, RZ                            // c += 128 (4 warps x 32)
    ISETP.LT.U32.AND P0, PT, R33, 0xc8, PT              // more chunks (c < 200)?
    VOTEU.ANY UP1, P0                                   // uniform loop-active check
    BRA.U UP1, xl_emb_loop                              // loop next embed chunk wave
    FENCE.VIEW.ASYNC.G {S- W0 R- B-}                    // Drain embed STGs (SB0) before argmax_done
    DEPBAR.LE SB0, 0x0                                  // Wait SB0 before w811_bar!
    ERRBAR                                              // Drain warp LSU store buffer
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x118], RZ  // w811_bar: all 4 warps finished embedding writes!
    MOV R25, UR30                                       // phase bit for TRYWAIT
    xl_emb_done_bar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x118], R25  // wait all 4w embed writes
    @!P0 BRA.U.ANY xl_emb_done_bar                      // spin until bar clears
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT   // flip w811_bar phase
    UIMAD UR55, UR53, 0x2e0000, URZ                     // step_parity * 0x2e0000
    UIADD3 UR55, UPT, UPT, UR55, 0x1080, URZ            // + argmax_done (+0x1080)
    MOV R34, UR55                                       // offset -> R34
    MOV R35, 0x1                                        // done flag = 1
    @P3 STG.E.STRONG.GPU [R34.U32+UR10], R35            // W8 lane 0 publishes argmax_done (own)
    @P3 STG.E.STRONG.GPU [R34.U32+UR8],  R35            // W8 lane 0 publishes argmax_done (peer)

    // ---- Wait argmax_done & Signal step_zero_arr[step&255] / DONE Publish ----
    xl_w811_se_wait_amx:
    UIMAD UR55, UR53, 0x2e0000, URZ                     // step_parity * 0x2e0000
    UIADD3 UR55, UPT, UPT, UR55, 0x1080, URZ            // + argmax_done (+0x1080)
    MOV R27, UR55                                       // offset -> R27
    xl_w811_amx_loop:
    @P4 LDG.E.STRONG.GPU R34, [R27.U32+UR10]            // poll argmax_done (+0x1080)
    ISETP.NE.U32.AND P0, PT, R34, RZ, P4                // argmax_done != 0?
    VOTEU.ANY UP1, P0                                   // uniform ready flag
    BRA.U UP1, xl_w811_amx_ok                           // ready -> signal step_zero_arr
    NANOSLEEP 0x3f                                      // backoff 63 ns
    BRA.U xl_w811_amx_loop                              // re-poll argmax_done
    xl_w811_amx_ok:
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x118], RZ  // w811_bar: all 4 warps saw argmax_done!
    MOV R25, UR30                                       // phase bit for TRYWAIT
    xl_w811_amx_bar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x118], R25 // wait W8..11 before step_zero_arr credit
    @!P0 BRA.U.ANY xl_w811_amx_bar                      // spin until all 4 warps pass argmax_done
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT   // flip w811_bar phase
    ULOP3.LUT UR39, UR52, 0xff, URZ, 0xc0, !UPT         // step & 0xff ring index
    USHF.L.U32 UR39, UR39, 0x2, URZ                     // index * 4 B byte offset
    MOV R26, UR39                                       // offset -> R26
    MOV R25, 0x1                                        // increment value = 1
    @P3 REDG.E.ADD.STRONG.GPU [R26.U32+UR10+0x200], R25  // step_zero_arr[step&255] += 1
    BRA.U xl_tq_dequeue                                 // start next decode step!

    xl_w811_done_publish:
    UIMAD UR55, UR53, 0x2e0000, URZ                     // step_parity * 0x2e0000
    UIADD3 UR55, UPT, UPT, UR55, 0x1080, URZ            // + argmax_done (+0x1080)
    MOV R34, UR55                                       // offset -> R34
    MOV R35, 0x1                                        // done flag = 1
    FENCE.VIEW.ASYNC.G {S- W0 R- B-}                    // Drain prior writes (SB0) before DONE flags
    DEPBAR.LE SB0, 0x0                                  // Wait SB0 completion
    ERRBAR                                              // Drain warp LSU store buffer
    @P4 STG.E.STRONG.GPU [R34.U32+UR10], R35            // publish final argmax_done
    @P4 STG.E.STRONG.GPU [RZ.U32+UR10+0x100], R35       // publish all_done (releases W13)
    BRA.U xl_teardown                                   // enter CTA teardown

  }
}
