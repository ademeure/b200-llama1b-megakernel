// =====================================================================================================================
// GPT-2 XL (1.5B) Dual-Die Single-GPU (1x B200 / 1x B300) Decode Megakernel — Pure SASS (Uncompressed 16.0 bpw BF16)
// =====================================================================================================================
// Implementation : Single bare `__sass__` block (0 CUDA fallback, 0 spills, 0 stack, REG=93)
// Architecture   : Arun Demeure (GPT-2 XL port of the Llama-3.2-1B dual-die persistent decode architecture)
// Copyright (c) 2026 Arun Demeure
// SPDX-License-Identifier: MIT
// =====================================================================================================================
// Full openai-community/gpt2-xl autoregressive decode on a Dual-Die Single-GPU (1x B200 sm_100a / 1x B300 sm_103a):
//   - 48 layers, H=1600, FFN=6400 (4x H), 25Q/25KV MHA (head_dim=64) split 13h/12h across Die 0 / Die 1
//   - Tied `wte` padded 50,257 -> 50,272 (D0=25,136 / D1=25,136 rows); learned `wpe` with max_ctx=1024
//   - Deferred-scalar 1-pass FP32 LayerNorm (eps=1e-5); `gelu_new` tanh approx via `MUFU.TANH`
//   - Projection biases folded into `c_beta` (QKV/FC/LM) or added once post-AllReduce (`o_b`, `down_b`)
//   - Local-First `832/768` K-split N=2 Megatron-TP: 0.00% HBM padding (exact 3,109,990,400 B BF16 weights!)
//   - Preferred cluster `cl=4` (runtime-supports `cl=1, 2, 4`), TMA L2 prefetch window `pf=1024`, 16.00 bpw BF16
//
// VERIFIED BENCHMARKS — Dual-Die Single-GPU (1x B200 sm_100a & 1x B300 sm_103a, 148 CTAs, cl=4, pf=1024):
//   NOTE: "Equiv. Raw TB/s" divides exact 3,109,990,400 B BF16 model weights by latency (includes L2 hits & KV);
//         "Actual NCU DRAM TB/s" is measured B200 HBM3e DRAM traffic from Nsight Compute.
//
//   Workload    SKU     Latency        Throughput     Equiv. Raw BW  B200 NCU / B300 (78/70) Notes
//   ----------  ------  ------------   ------------   -------------  --------------------------------------------------
//   c32_s16     78/70   482.58 us/tok  2,072.2 tok/s  6.445 eq TB/s  3,127.42 MB/st, 6.330 TB/s act | B300: 2,061.9 t/s
//   c32_s127    76/72   495.49 us/tok  2,018.2 tok/s  6.277 eq TB/s  Sustained 127-step short-ctx autoregressive decode
//   c512_s16    78/70   538.12 us/tok  1,858.3 tok/s  5.779 eq TB/s  Mid-context 512-tok MHA (ns=2/3 split-K HMMA)
//   c896_s127   78/70   583.56 us/tok  1,713.6 tok/s  5.329 eq TB/s  3,406.83 MB/st, 5.889 TB/s act | B300: 1,786.2 t/s
//
// HARDWARE FOOTPRINT & VERIFICATION:
//   Grid / Cluster  : 148 persistent CTAs on 1x B200/B300 (2 on-package dies, N=2 TP), preferred cl=4 (1/2/4 safe)
//   Warps / Regs    : 512 threads = 16 warps (6 engines); REG=93, 0 spills, 0 stack, max UR=63
//   SMEM / TMEM     : 196,608 B (0x30000 = 192 KiB, 109 hardware mbarriers); 512/512 TMEM cols (taddr == 0 invariant)
//   Correctness     : Bit-exact ref verify: diff == 0.0 (sm_100a & sm_103a, zero-MEMBAR sentinel argmax)
//
// ---------------------------------------------------------------------------------------------------------------------
// TERMINOLOGY GLOSSARY (DOMAIN TERMS USED IN ENGINE COMMENTS BELOW)
// ---------------------------------------------------------------------------------------------------------------------
//   ActSet          : Ping-pong global activation buffer (`ActSet[step & 1]`, stride 0x2e0000 B) per die holding
//                     tile_tickets, argmax_done, ln_part, h_buf, h_scaled, qkv_out, attn_out, o_part, mlp_act,
//                     and down_part.
//   TaskDesc        : 16 B work descriptor `{w0, w1, w2, w3}` published by W14 into SMEM ring `tq[0..3]`:
//                     `{kind|(layer<<16), tile|(stages<<16), flags|(step<<16), w_off_256}`.
//   consumed_256B   : Per-die monotonic counter (`+0x0080`) incremented via `REDG.E.ADD` as W0..7 finish GEMV tasks
//                     (and W8 credits KV prefetch). W13 shifts `>> 7` to get `consumed_units` (32 KiB units).
//   pf_window_units : Max number of 32 KiB weight stages W13 may prefetch ahead of `consumed_units` (default 1024).
//   F=8 Fake-M      : Folding 8 K-stripes (j=0..7) into BOTH M (16 rows x 8 = 128) and N (1 tok x 8 = 8) so batch-1
//                     decode fills 100% of Blackwell tcgen05's min-N=8 tensor core width.
//   Local-First K   : Asymmetric 832/768 K-split matching D0 (13 heads=832) and D1 (12 heads=768) with 0.00% HBM
//                     padding (exact 3,109,990,400 B). Each die reads its local half first before the peer half.
//   Deferred-LN     : 1-pass FP32 LayerNorm: O/DOWN writes partial `{s1, s2}` sums to `ln_part` early; W15 computes
//                     `{s=inv_std, neg_t=-mu*s}` once per layer/LM and broadcasts to peers; W8..11 applies `acc*s +
//                     c_gamma*neg_t + c_beta` once in the epilogue (biases `qkv_b`/`fc_b` folded into `c_beta`).
//   split-K MHA     : Long-context KV cache partitioned across `n_splits` (1..3) via `attn_split_cfg[16]`. Partial
//                     `(O, m, l)` slots sit in `attn_part[ep&1][hd][sp]` and self-zero on merge at `sp == 0`.
//   1-Hop AR (o1h)  : Symmetric 1/2-tile exchange where both dies compute identical O/DOWN tiles in lockstep,
//                     send partials straight to peer `o_part`/`down_part`, fuse residual+bias+gamma, and write own.
//
// ---------------------------------------------------------------------------------------------------------------------
// 6-ENGINE WARP-SPECIALIZED PERSISTENT PIPELINE (DATA FLOW PER LAYER)
// ---------------------------------------------------------------------------------------------------------------------
//   HBM3e (3,109,990,400 B BF16 weights split 13h/12h across Die 0 / Die 1 + KV cache up to max_ctx=1024)
//     |  2D TMA 256B-promoted prefetch (16x128 box -> 2 KiB sink pulls 32 KiB stage into L2; KV 8+8 KiB @ pos>=128)
//     v
//   [ENGINE 3: W13] ---> L2 Cache (paced by pf_window_units=1024 ahead of W0..7; ramps LM in late L47)
//                          |  Pipelined 2+2+2 LDG.E.256 (L2::evict_first) + optional K=832 half-wave LDG.E.128
//                          v
//   [ENGINE 4: W14] ---> [ENGINE 1: W0..7] ---> TMEM A-Ring (kWS=8 x 56 cols: Set0={0,2,4,6}, Set1={1,3,5,7})
//    Static Per-SM        (2 disjoint 4-warp       |  Burst 0 (4x) + Burst 1 (2x or 2.5/3x) UTCHMMA
//    (0 ATOMG, 0 tq_take)  sets; joins W8..11      v
//    layer_tasks[2][528]   for 12w HMMA Attn!)  [ENGINE 2: W12] tcgen05 Tensor Core Engine (100% UR)
//    -> tq[0..3]                                   ^                            |
//        |                  layer_ring[4] (64 KiB) | SMEM B-operand             | TMEM D-Ring
//        |                  lm_ring[2]    ( 8 KiB) |                            | (kNAcc=4 x 16 cols)
//        |                                         |                            v
//        |                                      [ENGINE 5: W15] <------- [ENGINE 6: W8..11]
//        +------------------------------------> Lock-Free Poller          Unified Epilogues:
//          (W14 & W15 share outer step loop      VIMNMX3.U16x2 4-vec      LDTM.x8 -> FSEL -> SHFL.BFLY,
//           & Wave-0 [Q, KV_w0, All-ATTN];       STAS.128/64 cl=4 mcast   Deferred-LN, QKV, FC (gelu_new),
//           L->L+1 gate on act_full[ep&3][5])    + async 1-pass LN {s,t}  1-Hop AR (o1h), 4w/12w HMMA MHA,
//                                                                         LM Argmax, 4w Embed, Amortized Zero
//                                                                                |
//                                                                                v
//                                                                        ActState (HBM/L2, both dies)
//
// ---------------------------------------------------------------------------------------------------------------------
// F=8 "FAKE-M" tcgen05 TS GEOMETRY (100% TENSOR WIDTH ON BATCH-1 GEMV, LOCAL-FIRST 832/768 K-SPLIT)
// ---------------------------------------------------------------------------------------------------------------------
//   Blackwell tcgen05.mma (`kIdesc = 0x08020490`: M=128, N=8, K=16, BF16->FP32) has hardware min N=8. Naive batch-1
//   decode wastes 7/8 of every MMA. Folding F=8 K-stripes (j=0..7) into BOTH M and N gives 16 rows x 8 stripes =
//   M=128 and 1 tok x 8 = N=8:
//     - Matrix A (TMEM, M=128, K=16) = WEIGHTS (16 rows/tile; kWS=8 x 56 cols = 448 cols):
//         * 6 full waves (K=768, 24 KiB, cols +0..+47) via 6x LDG.E.256 (L2::evict_first) -> 3x STTM.x16.
//         * Optional half-wave (K=832, +2 KiB, cols +48..+55) via 1x LDG.E.128 -> STTM.x8 (128B zero-padded tail).
//         * TMEM lane `tmem_lane = 32*q + 4*j + r4`; HBM order matches direct coalesced LDG.256 / LDG.128 loads.
//     - Matrix B (SMEM, K=16, N=8)   = ACTIVATIONS (`layer_ring[4]`, `lm_ring[2]`, SBO=8, LBO=8, hi=0x4008):
//         * W12 issues 4x UTCHMMA in Burst 0, then 2x (K=768) or 3x (K=832, zero-padded tail) in Burst 1.
//     - Matrix D (TMEM, 128x8, FP32) = ACCUMULATORS (kNAcc=4 x 16 cols at cols 448..511; only diagonal valid):
//         * W8..11 drains 8 cols via `LDTM.x8`, muxes col j via 3x `FSEL`, sums j=0..7 via `SHFL.BFLY`.
//     - Local-First K-split: 832+768 = 1600 (exact, 0.00% HBM padding). D0 owns [0..831] (13 heads), D1 owns
//       [832..1599] (12 heads). Every stage sums to K=1600 in 2 stages (QKV/O/FC/LM) or 4 stages (DOWN, 2x1600=3200).
//
// ---------------------------------------------------------------------------------------------------------------------
// 4-LEVEL SYNCHRONIZATION HIERARCHY (INTRA-CTA / INTRA-CLUSTER / INTRA-DIE / CROSS-DIE)
// ---------------------------------------------------------------------------------------------------------------------
//   1. Intra-CTA (109 SMEM mbarriers, ZERO `BAR.SYNC` inside the decode loop):
//        a_full/empty[8] (W0..7<->W12), d_full/empty[4] (W12<->W8..11), tq_full/empty[4] & tq_take (W14<->W0..12),
//        pf_full[3] (W13 TMA), w811_bar (exp=4), w011_bar (exp=12), layer_free/open[4], lm_free/open[2],
//        act_full[4][9], act_lm_full[2][2], ln_st_ready[4][2], ln_st_lm_rdy[2], attn_kv[6], team_bar[3].
//   2. Intra-Cluster (preferred `cl=4`; runtime-adaptive for `cl=1, 2, 4` via `SR_CgaSize`):
//        - Setup & Teardown: `UCGABAR_ARV` + `UCGABAR_WAIT` + `CCTL.IVALL`.
//        - Parallel activation multicast: ranks poll disjoint chunks `r, r+cl, ...`, store local `STS.128`,
//          wake local W12 immediately, then multicast to peers via `STAS.128` + `SYNCS.ARRIVE.TRANS64.RED`.
//        - Parallel Deferred-LN (`cl=4`): Rank 2 reduces `ln_part` at t=0 in parallel with Ranks 0/1 polling chunks,
//          then sends `{s, neg_t}` to peers via `STAS.64` (`expect_tx=8`).
//        - Ring recycling: W12 signals rank-0 `layer_free`/`lm_free` via `UTCBAR` (exp = `2*cl - 1`); rank 0
//          broadcasts `layer_open`/`lm_open` to peer ranks.
//   3. Intra-Die (78/70 or 76/72 CTAs/die, lock-free data-driven sentinels + GPU atomics):
//        - Producers canonicalize exact `+0.0 -> -0.0` (`0x8000` BF16 / `0x80000000` F32) so `0x0000` means unwritten.
//        - W15 & W8 poll data directly with `VIMNMX3.U16x2` / `VIMNMX3.U32` (0 separate ready-flag round-trip).
//        - Global atomics: `ATOMG.E.ADD/MAX` on `unit_tickets` (`+0x0000`), `argmax_arr` (`+0x0780`), `both_dies`
//          (`+0x0800`), `teardown_arr` (`+0x0180/0x1c0`); `REDG.E.ADD` on `consumed_256B` (`+0x0080`), `step_zero_arr`.
//   4. Cross-Die (N=2 Megatron-TP across 1x B200's two on-package dies, Die 0 <-> Die 1):
//        - Two cross-die exchanges/layer (`xl_o1h`): both dies execute O and DOWN tiles in lockstep, write partials
//          to peer `o_part`/`down_part` (`UR8:9`), poll local peer partial + `h_buf`, fuse residual+bias+gamma,
//          publish `h_scaled`, early `ln_part`, and `h_buf` (own die only).
//        - End-of-step symmetric argmax: last CTA/die exchanges 64b `(~tok, sortable_val)` via `ATOMG.E.MAX`
//          (ZERO MEMBAR) -> owning die's last CTA immediately runs 4-warp embedding lookup for `step+1` to both dies.
//
// ---------------------------------------------------------------------------------------------------------------------
// MEMORY & REGISTER CONTRACTS (BYTE-EXACT TO THE SASS BELOW)
// ---------------------------------------------------------------------------------------------------------------------
//   Global Invariant Registers (hoisted once in SETUP, live across ALL engines):
//     UR0..7  = {n_steps, u_d0, u_d1, max_ctx, n_layers, lm_tiles16, die_sms, n_h_loc(13/12)}
//     UR8:9   = act_peer (rw[side^1])                     UR10:11 = act_own (rw[side])
//     UR16    = CTA SMEM base (bit24 = cl_rank<<24)       UR17    = warp id (0..15)
//     UR24    = side (0=Die0, 1=Die1)                     UR25    = my_rank (0..die_sms-1)
//     UR26    = cluster_rank (0..cl-1)                    UR27    = actual cluster_size (1, 2, or 4)
//     UR42:43 = keep_pol (L2::evict_last, 0x14f00000)     UR44:45 = evict_pol (L2::evict_first, 0x12f00000)
//     R16     = tid (0..511), R17 = lane (0..31), P4 = (lane == 0)
//
//   Kernel ABI (`c[0x0]`, sm_100a 25-parameter launch signature):
//     0x348:&mw0 (+0x80 mw1, +0x100 mkv0, +0x180 mkv1)    0x2cc:cluster_size table (indexed by SR_CgaSize*-0xa0)
//     0x580:w0  0x588:w1  0x590:aux  0x598:aux_offs  0x5a0:rw0  0x5a8:rw1  0x5b0:sm_side  0x5b8:logits_out
//     0x5c0:out_tokens  0x5c8:n_layers  0x5cc:lm_tiles16  0x5d0:lm_off_d0_256  0x5d4:lm_off_d1_256  0x5d8:max_ctx
//     0x5dc:pos  0x5e0:token_id  0x5e4:pf_window_units  0x5e8:num_steps  0x5ec:total_units_d0  0x5f0:total_units_d1
//     0x5f4:mode
//
//   Dynamic SMEM (196,608 B = 0x30000 = 192 KiB, base UR16):
//     0x00000..0x00367 : 109 hardware mbarriers:
//                        [ 0.. 7] a_full[8] (+0x000, exp=4)       [ 8..15] a_empty[8] (+0x040, exp=1, ph63)
//                        [16..19] d_full[4] (+0x080, exp=1)       [20..23] d_empty[4] (+0x0a0, exp=4, ph63)
//                        [24..27] tq_full[4](+0x0c0, exp=1)       [28..31] tq_empty[4](+0x0e0, exp=13, ph63)
//                        [32..34] pf_full[3](+0x100, exp=1)       [35]     w811_bar   (+0x118, exp=4)
//                        [36]     tq_take   (+0x120, exp=1, ph63) [37..40] layer_free[4](+0x128, exp=2*cl-1)
//                        [41..44] layer_open[4](+0x148, exp=1)    [45..46] lm_free[2] (+0x168, exp=2*cl-1)
//                        [47..48] lm_open[2](+0x178, exp=1)       [49..84] act_full[4][9](+0x188, exp=1)
//                        [85..88] act_lm_full[2][2](+0x2a8,exp=1) [89..96] ln_st_ready[4][2](+0x2c8, exp=1)
//                        [97..98] ln_st_lm_rdy[2](+0x308, exp=1)  [99]     w011_bar   (+0x318, exp=12)
//                        [100..105] attn_kv[6](+0x320, exp=1)     [106..108] team_bar[3](+0x350, exp=4)
//     0x00400..0x0043f : tq[4] (4 x 16 B TaskDesc ring)
//     0x00440..0x0049f : aux_offs[0..18] cache (19 x u32: +0x45c o_b, +0x464 down_b, +0x468 wpe, +0x470 ln_w_all,
//                        +0x474/478 qkv_cgb, +0x47c/480 fc_cgb, +0x484/488 lm_cgb)
//     0x00500..0x0067f : q_smem (+0x500), k_cur_smem (+0x580), v_cur_smem (+0x600) (3 x 128 B)
//     0x00680..0x0077f : ln_red_smem[4][2][4] (256 B {s1, s2} W8..11 reduction scratch)
//     0x00780..0x007bf : w07_save[8] (8 x 8 B: {slot, lap} saved across 12w MHA)
//     0x00a54..0x00aff : CTA scalars (+0xa54 scratch/flag, +0xa70 {die_sms,my_rank,n_steps,n_layers}, +0xa80 kv_ph[12])
//     0x00b80..0x00bcf : ln_st_smem[10] (10 x 8 B {s=inv_std, neg_t=-mu*s}: 0..7=layer[b*2+k], 8..9=lm[step&1])
//     0x01000..0x10fff : layer_ring[4] (4 x 16 KiB = 64 KiB; 9 chunks/slot, 832-chunks zero-padded +128 B)
//     0x11000..0x12fff : lm_ring[2]    (2 x  4 KiB =  8 KiB; cid0 +0x0000 [832+128 B], cid1 +0x0700 [768 B])
//     0x13000..0x147ff : pf_sink[3]    (3 x  2 KiB =  6 KiB W13 2D TMA L2-promotion sink)
//     0x14800..0x154bf : mha_merge[12] (12 x 272 B = 3,264 B: 256 B O[0..63] + 8 B {m,l} + 8 B pad)
//     0x15800..0x177ff : kv_pf_sink    (8 KiB W13 2D TMA KV discard sink)
//     0x18000..0x2ffff : attn_smem[6]  (6 x 16 KiB = 96 KiB SWIZZLE_128B K+V TMA slots; K +0x0000, V +0x2000)
//
//   TMEM (128 lanes x 512 cols = 256 KiB, taddr == 0 invariant):
//     cols   0..447 : kWS=8 weight A-ring (8 x 56 cols) | cols 448..511 : kNAcc=4 FP32 D-ring (4 x 16 cols)
//
//   Global ActState per die (UR10:11 = act_own, UR8:9 = act_peer):
//     +0x0000 unit_tickets | +0x0080 consumed_256B | +0x0100 all_done | +0x0180/0x01c0 teardown_arr/2
//     +0x0200..0x05ff step_zero_arr[256] | +0x0680 argmax_peer[2] | +0x0700 die_best[2] | +0x0780 argmax_arr[2]
//     +0x0800 both_dies[2] | +0x1000 ActSet[step & 1] (stride 0x2e0000 = 2.875 MiB):
//       +0x000000 tile_tickets | +0x000080 argmax_done | +0x001000 ln_part[97][128] (u64, stride 0x400)
//       +0x01a000 h_buf[97][1600] (F32, stride 0x2000) | +0x0dc000 h_scaled[97][1600] (BF16, stride 0x1000)
//       +0x13e000 qkv_out[48] (BF16, stride 0x2000) | +0x19e000 attn_out[48] (BF16, stride 0x800)
//       +0x1b6000 o_part[48] (F32, stride 0x2000) | +0x216000 mlp_act[48] (BF16, stride 0x2000)
//       +0x276000 down_part[48] (F32, stride 0x2000)
//     +0x5c2000 attn_part[2][13][5] (stride 0x4600/parity, 0x550/hd, 0x110/slot, self-zeroed on merge)
//     +0x5d0000 KV cache [layer, local_head, kv(0=K,1=V), pos, 64] BF16 (stride_pos=128 B)
//
// ---------------------------------------------------------------------------------------------------------------------
// 10 KEY ARCHITECTURAL TRICKS (CROSS-REFERENCED IN THE CODE BELOW)
// ---------------------------------------------------------------------------------------------------------------------
//   1. Local-First 832/768 K-Split [ENGINE 1,2,5,6]: Exact 13h/12h split matching 25 MHA heads with 0.00% HBM padding
//      (3,109,990,400 B) and 128B zero-padded SMEM tails for K=832 half-waves.
//   2. Static Per-SM W14 Scheduler [ENGINE 4]: Zero ATOMG, zero tq_take; Wave-0 packs [Q, KV_w0, All-ATTN] with
//      Q-first QKV ordering so attention heads launch immediately, gated L->L+1 via `act_full[ep&3][5]`.
//   3. Pipelined 2+2+2 Direct TMEM Streaming [ENGINE 1]: W0..7 keeps max 2x LDG.E.256 in flight per barrier (W4/W5),
//      overlapping Batch 2 + K=832 half-wave (W3) with STTM.x16 drains directly into kWS=8 x 56 TMEM cols (0 SMEM!).
//   4. 100% Uniform-UR W12 Loop + seen_mask [ENGINE 2]: All tcgen05 counters/descriptors in UR; `UR14`/`UR15` skip
//      repeated `act_full` polls on 95%+ of stages; safe SM>=70 `layer_free` wait on `act_full[b][8]`.
//   5. 256B-Promoted Weight + KV 2D TMA Prefetcher [ENGINE 3]: W13 pulls 32 KiB weight stages via 2 KiB sinks, ramps
//      LM in late L47, skips <50%-full future KV blocks, and co-prefetches KV at max_cur_pos >= 128.
//   6. cl=4 Parallel W15 Multicast + Async Deferred-LN [ENGINE 5]: Ranks 0..3 split chunk polling and broadcast via
//      STAS.128 while Rank 2 independently reduces 100 disjoint `ln_part` pairs and sends `{s, neg_t}` via STAS.64.
//   7. Early ln_part + 1-Hop AR (xl_o1h) [ENGINE 6]: Both dies run identical O/DOWN tiles in lockstep, exchange
//      partials with peer, publish `h_scaled` & `ln_part` BEFORE `h_buf` STGs to unblock W15 & QKV/FC ASAP.
//   8. 6-Slot Double-Buffered 3-Team HMMA Attention [ENGINE 6]: W0..7 joins W8..11 for `n_ch >= 2`, sharing 6
//      SWIZZLE_128B K+V TMA slots (96 KiB SMEM), F32x2 online softmax, and self-zeroing Split-K merges.
//   9. Amortized ActSet Zeroing & Zero-MEMBAR Argmax [ENGINE 6]: W8..11 zeroes `ActSet[step-1]` overlapped with
//      KIND_LM weight streaming; last CTA/die exchanges 64b `(~tok, val)` via ATOMG.E.MAX -> immediate 4w Embed.
//  10. Single-Block Pure SASS + c[0x3] Tables [ALL]: 2,546 active / 2,561 ELF insns, REG=93, 0 spills, 0 hazards,
//      0 barrier_hazards, 0 pins overridden, 0 `0x0211`, and bit-exact diff == 0.0.
// =====================================================================================================================
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1000 && __CUDA_ARCH__ != 1030
#error "gpt2_xl_bf16_mk requires sm_100a/sm_103a (B200/B300); sm_120a lacks tcgen05/TMEM."
#endif
using bf16 = __nv_bfloat16;

// =====================================================================================================================
// Static Constant-Bank Tables (`c[0x3]`, 21,264 B, ZERO kernel ABI change!)
// =====================================================================================================================
// Precomputing SM100 mbarrier words, L2 policies, tcgen05 descriptors, W15 chunk bounds, W12 kind configs, dynamic
// attention split-K LUTs, and per-die single-layer task schedules eliminates hundreds of runtime divides/branches.
struct alignas(16) MkConstXL {
  uint64_t mbar_init[2][128]; // 0x0000..0x07ff: mbarriers [0..108] for cl=1, cl=2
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
  uint64_t mbar_init_cl4[128]; // 0x4e00..0x51ff: mbarriers [0..108] for cl=4 (exp=7)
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

// Compile-time builder for `k_xl` (`c[0x3]`). Every offset is verified by `static_assert` above.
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
    uint32_t o_st    = (side == 0u) ? 104u : 96u;
    uint32_t o_base  = qkv_m * 200u;
    uint32_t fc_base = o_base + 100u * o_st;
    uint32_t dn_base = fc_base + 200u * 200u;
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
      t.layer_tasks[side][cur++] = {0u, (4u << 16) | tile, 0u, tile * 200u};
    }
    uint32_t kv_n3 = (side == 0u) ? 34u : 32u;                           // KV: 34x3t+1x2t (D0), 32x3t (D1)
    for (uint32_t i = 0u; i < kv_n3; ++i, tile += 3u) {
      t.layer_tasks[side][cur++] = {0u, (6u << 16) | tile, 0u, tile * 200u};
    }
    for (; tile < qkv_m; tile += 2u) {                                   // D0 tail: 1x2t (tile 154)
      t.layer_tasks[side][cur++] = {0u, (4u << 16) | tile, 0u, tile * 200u};
    }
    // 2. O: 50 x 2-tile 1-hop symmetric tasks, interleaved across D0 [0..50] & D1 [52..98] (0 die skew!).
    for (uint32_t i = 0; i < 24u; ++i) {
      uint32_t j0 = i * 2u;
      uint32_t j1 = 52u + i * 2u;
      t.layer_tasks[side][cur++] = {2u, (2u << 16) | j0, 0u, o_base + j0 * o_st};
      t.layer_tasks[side][cur++] = {2u, (2u << 16) | j1, 0u, o_base + j1 * o_st};
    }
    t.layer_tasks[side][cur++] = {2u, (2u << 16) | 48u, 0u, o_base + 48u * o_st};
    t.layer_tasks[side][cur++] = {2u, (2u << 16) | 50u, 0u, o_base + 50u * o_st};
    // 3. Static balanced 70-task FC: SM 0..9 = 10x2t, SM 10..69 = 60x3t (fl=0, no tq_take).
    for (uint32_t p = 0; p < 10u; ++p) {
      uint32_t tile = p * 2u;
      t.layer_tasks[side][cur++] = {3u, (4u << 16) | tile, 0u, fc_base + tile * 200u};
    }
    for (uint32_t p = 0; p < 60u; ++p) {
      uint32_t tile = 20u + p * 3u;
      t.layer_tasks[side][cur++] = {3u, (6u << 16) | tile, 0u, fc_base + tile * 200u};
    }
    // 4. Static lockstep 70-task DN: SM 0..9=dn2[0..9], SM 10..49=dn1[0..39], SM 50..69=dn2[10..29].
    uint32_t dn2[30] = {};
    for (uint32_t i = 0; i < 14u; ++i) { dn2[2u * i] = i * 2u; dn2[2u * i + 1u] = 52u + i * 2u; }
    dn2[28] = 28u; dn2[29] = 30u;
    for (uint32_t i = 0; i < 10u; ++i) {
      uint32_t j = dn2[i];
      t.layer_tasks[side][cur++] = {4u, (8u << 16) | j, 0u, dn_base + j * 400u};
    }
    for (uint32_t i = 0; i < 20u; ++i) {
      uint32_t j0 = 32u + i;
      uint32_t j1 = 80u + i;
      t.layer_tasks[side][cur++] = {4u, (4u << 16) | j0, 0u, dn_base + j0 * 400u};
      t.layer_tasks[side][cur++] = {4u, (4u << 16) | j1, 0u, dn_base + j1 * 400u};
    }
    for (uint32_t i = 10; i < 30u; ++i) {
      uint32_t j = dn2[i];
      t.layer_tasks[side][cur++] = {4u, (8u << 16) | j, 0u, dn_base + j * 400u};
    }
  }
  return t;
}

__constant__ MkConstXL k_xl = make_mk_const_xl();

// =====================================================================================================================
// Persistent Kernel Entry (`__launch_bounds__(512, 1, 8)` -> 16 warps/CTA, 1 CTA/SM, cluster up to 8)
// =====================================================================================================================
extern "C" __global__ void __launch_bounds__(512, 1, 8)
gpt2_xl_bf16_mk(
    const __grid_constant__ CUtensorMap mw0,
    const __grid_constant__ CUtensorMap mw1,
    const __grid_constant__ CUtensorMap mkv0,
    const __grid_constant__ CUtensorMap mkv1,
    const bf16* __restrict__ w0,
    const bf16* __restrict__ w1,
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
    R2UR UR16, $sm                                      // CTA SMEM base (bit24 = cluster_rank when cl=2)
    S2UR UR26, SR_CgaCtaId                              // UR26 = cluster_rank (0 or 1)
    S2R R16, SR_TID.X                                   // tid (0..511)
    LOP3.LUT R17, R16, 0x1f, RZ, 0xc0, !PT              // lane (0..31)
    SHF.R.U32.HI R18, RZ, 0x5, R16                      // warp (0..15)
    R2UR UR17, R18                                      // uniform warp id
    ISETP.EQ.U32.AND P4, PT, R17, RZ, PT                // P4 = (lane == 0)
    S2R R22, SR_VIRTUALSMID                             // hardware SM id
    LDCU.64 UR22, c[0x0][0x5b0]                         // sm_side ptr
    LDG.E.U8.CONSTANT R22, [R22.U32+UR22]               // sm_side[smid]
    R2UR UR25, R22                                      // uniform sm_entry
    USHF.R.U32.HI UR24, URZ, 0x7, UR25                  // UR24 = side (0 or 1)
    ULOP3.LUT UR25, UR25, 0x7f, URZ, 0xc0, !UPT         // UR25 = my_rank
    S2UR UR20, SR_CgaSize                               // Encoded actual cluster size (1, 2, or 4!)
    UIMAD UR20, UR20, -0xa0, URZ                        // scale SR_CgaSize for c[0x0] LUT lookup
    LDCU UR27, c[0x0][UR20+0x2cc]                       // UR27 = actual cluster_size (1, 2, or 4!)
    USHF.L.U32 UR30, UR24, 0x3, URZ                     // side * 8
    LDCU.64 UR4, c[0x0][0x5c8]                          // {UR4=n_layers, UR5=lm_tiles16}
    LDCU.64 UR34, c[0x0][UR30+0x5a0]                    // rw_own = rw[side]
    ULOP3.LUT UR30, UR30, 0x8, URZ, 0x3c, !UPT          // (side ^ 1) * 8
    UIADD3.64 UR10, UPT, UPT, UR34, 0x0, URZ            // UR10:11 = act_own
    LDCU.64 UR0, c[0x0][0x5e8]                          // {UR0=num_steps, UR1=u_d0}
    LDCU.64 UR2, c[0x0][0x5f0]                          // {UR2=u_d1, UR3=mode}
    LDCU.64 UR32, c[0x0][UR30+0x5a0]                    // rw_peer = rw[side ^ 1]
    UIADD3.64 UR8, UPT, UPT, UR32, 0x0, URZ             // UR8:9 = act_peer
    UISETP.EQ.U32.AND UP0, UPT, UR17, 0xc, UPT          // W12?
    UISETP.NE.U32.AND UP1, UPT, UR17, URZ, UPT          // !W0?
    BRA.U UP0, xl_setup_w12_tmem                        // W12 allocates all 512 TMEM columns
    BRA.U UP1, xl_setup_init_mbar                       // W1..15 jump to mbarrier init

    // ---- W0 Setup: Count die_sms, zero-pad K=832 tails, cache aux_offs[0..18], store CTA scalars ----
    MOV R28, RZ                                         // die_sms = 0
    UIADD3 UR30, UPT, UPT, UR22, 0x100, URZ             // sm_side + 256
    xl_setup_cnt_loop:
    LDG.E.U8.CONSTANT R26, [R17.U32+UR22]               // load 32 bytes of sm_side[0..255] across lanes
    SHF.R.U32.HI R27, RZ, 0x7, R26                      // extract die side bit (bit 7)
    UIADD3.64 UR22, UPT, UPT, UR22, 0x20, URZ           // advance sm_side pointer by 32 SMs
    UISETP.NE.U32.AND UP0, UPT, UR22, UR30, UPT         // more chunks left (< sm_side + 256)?
    ISETP.NE.U32.AND P0, PT, R26, 0xff, PT              // valid SM slot (!= 0xff)?
    ISETP.EQ.U32.AND P0, PT, R27, UR24, P0              // matches our die side (UR24)?
    VOTE.ANY R26, PT, P0                                // ballot matching SMs in this 32-SM chunk
    POPC R26, R26                                       // count matching SMs via popcount
    IADD3 R28, R28, R26, RZ                             // accumulate die_sms count
    BRA.U UP0, xl_setup_cnt_loop                        // loop over 8 x 32-SM chunks (256 slots)
    // Zero-pad 128B tails of all 5 832-chunks in layer_ring[0..3] (+0x0680,+0x1380,+0x1a80,+0x2780,+0x3480)
    // and lm_ring[0..1] (+0x11680, +0x12680) so K=832 half-wave B reads strictly 0.0!
    ISETP.LT.U32.AND P0, PT, R17, 0x8, PT               // lanes 0..7 cover 8 x 16B = 128B zero-pad tail
    SHF.L.U32 R26, R17, 0x4, RZ                         // lane * 16 B
    IADD3 R26, R26, UR16, RZ                            // SMEM base + lane * 16 B
    @P0 STS.128 [R26+0x1680], RZ                        // zero layer_ring[0] cid0 tail (+0x1680)
    @P0 STS.128 [R26+0x2380], RZ                        // zero layer_ring[0] cid2 tail (+0x2380)
    @P0 STS.128 [R26+0x2a80], RZ                        // zero layer_ring[0] cid3 tail (+0x2a80)
    @P0 STS.128 [R26+0x3780], RZ                        // zero layer_ring[0] cid5 tail (+0x3780)
    @P0 STS.128 [R26+0x4480], RZ                        // zero layer_ring[0] cid7 tail (+0x4480)
    @P0 STS.128 [R26+0x5680], RZ                        // zero layer_ring[1] cid0 tail (+0x5680)
    @P0 STS.128 [R26+0x6380], RZ                        // zero layer_ring[1] cid2 tail (+0x6380)
    @P0 STS.128 [R26+0x6a80], RZ                        // zero layer_ring[1] cid3 tail (+0x6a80)
    @P0 STS.128 [R26+0x7780], RZ                        // zero layer_ring[1] cid5 tail (+0x7780)
    @P0 STS.128 [R26+0x8480], RZ                        // zero layer_ring[1] cid7 tail (+0x8480)
    @P0 STS.128 [R26+0x9680], RZ                        // zero layer_ring[2] cid0 tail (+0x9680)
    @P0 STS.128 [R26+0xa380], RZ                        // zero layer_ring[2] cid2 tail (+0xa380)
    @P0 STS.128 [R26+0xaa80], RZ                        // zero layer_ring[2] cid3 tail (+0xaa80)
    @P0 STS.128 [R26+0xb780], RZ                        // zero layer_ring[2] cid5 tail (+0xb780)
    @P0 STS.128 [R26+0xc480], RZ                        // zero layer_ring[2] cid7 tail (+0xc480)
    @P0 STS.128 [R26+0xd680], RZ                        // zero layer_ring[3] cid0 tail (+0xd680)
    @P0 STS.128 [R26+0xe380], RZ                        // zero layer_ring[3] cid2 tail (+0xe380)
    @P0 STS.128 [R26+0xea80], RZ                        // zero layer_ring[3] cid3 tail (+0xea80)
    @P0 STS.128 [R26+0xf780], RZ                        // zero layer_ring[3] cid5 tail (+0xf780)
    @P0 STS.128 [R26+0x10480], RZ                       // zero layer_ring[3] cid7 tail (+0x10480)
    @P0 STS.128 [R26+0x11680], RZ                       // zero lm_ring[0] cid0 tail (+0x11680)
    @P0 STS.128 [R26+0x12680], RZ                       // zero lm_ring[1] cid0 tail (+0x12680)
    @P0 STS.128 [R26+0x0a80], RZ                        // zero persistent attn_kv_ph[12] (+0x0a80..+0x0aff)
    // Cache aux_offs[0..18] in SMEM +0x440
    LDCU.64 UR28, c[0x0][0x598]                         // aux_offs global pointer from c[0x0][0x598]
    ISETP.LT.U32.AND P0, PT, R17, 0x13, PT              // lanes 0..18 cache 19 aux_offs entries
    @P0 SHF.L.U32 R27, R17, 0x2, RZ                     // lane * 4 B
    @P0 LDG.E.CONSTANT R26, [R27.U32+UR28]              // load aux_offs[lane] via read-only path
    @P0 STS [R27+UR16+0x440], R26                       // store aux_offs[lane] into SMEM +0x440
    UISETP.EQ.U32.AND UP0, UPT, UR0, URZ, UPT           // num_steps == 0?
    @UP0 UMOV UR0, 0x1                                  // clamp n_steps to >= 1
    MOV R29, UR25                                       // R29 = my_rank
    MOV R30, UR0                                        // R30 = n_steps
    MOV R31, UR4                                        // R31 = n_layers
    @P4 STS.128 [UR16+0xa70], R28                       // store {die_sms,my_rank,n_steps,n_layers} @ +0xa70
    BRA.U xl_setup_init_mbar                            // join barrier initialization

    // ---- W12 Setup: Allocate all 512 TMEM columns (16 x 32 cols, taddr == 0 invariant) ----
    xl_setup_w12_tmem:
    UMOV UR22, 0x10                                     // 16 x 32 = 512 TMEM cols
    xl_setup_tmem_retry:
    DEPBAR.LE SB0, 0x36                                 // wait for prior TMEM scoreboard (SB0)
    UTCATOMSWS.FIND_AND_SET.ALIGN UP1, UR20, UR22       // claim all 512 cols (taddr == 0)
    BRA.U UP1, xl_setup_tmem_ok                         // alloc succeeded -> record ownership
    NANOSLEEP 0x64                                      // backoff 100 ns before retrying TMEM alloc
    BRA.U xl_setup_tmem_retry                           // retry 512-col TMEM allocation
    xl_setup_tmem_ok:
    LDC.64 R22, c[0x3][0x850]                           // {0xffff, 0x1}
    @P4 ATOMS.OR RZ, [UR16-0x3ac], R22                  // set 16-unit TMEM col ownership bits in SM pool
    @P4 ATOMS.OR RZ, [UR16-0x3a8], R23                  // set TMEM owner bit in SM pool
    UVIRTCOUNT.DEALLOC.SMPOOL 0x80                      // release virtual SM pool count
    @P4 STS.U8 [UR16-0x3a4], R23                        // publish owner byte in SM pool state

    // ---- All Warps: Initialize 109 hardware mbarriers for actual cluster_size (1, 2, or 4) ----
    xl_setup_init_mbar:
    ISETP.LT.U32.AND P0, PT, R16, 0x6d, PT              // init 109 mbarriers (attn_kv[6] + team_bar[3])
    UISETP.EQ.U32.AND UP0, UPT, UR27, 0x2, UPT          // UP0 = (cluster_size == 2)
    UISETP.EQ.U32.AND UP1, UPT, UR27, 0x4, UPT          // UP1 = (cluster_size == 4)
    UMOV UR28, URZ                                      // cl=1 -> 0x0000
    @UP0 UMOV UR28, 0x0400                              // cl=2 -> 0x0400
    @UP1 UMOV UR28, 0x4e00                              // cl=4 -> 0x4e00
    @P0 SHF.L.U32 R27, R16, 0x3, RZ                     // tid * 8
    @P0 IADD3 R27, R27, UR28, RZ                        // c[0x3] offset
    @P0 SHF.L.U32 R26, R16, 0x3, RZ                     // SMEM offset
    @P0 LDC.64 R22, c[0x3][R27]                         // load pre-encoded SM100 mbarrier word
    @P0 STS.64 [R26+UR16], R22                          // write mbarrier[tid] to SMEM
    UISETP.GT.U32.AND UP0, UPT, UR27, 0x1, UPT          // UP0 = (cluster_size > 1)
    FENCE.VIEW.ASYNC.S                                  // order async SMEM mbarrier writes
    SYNCS.CCTL.IVALL                                    // invalidate async tensor/mbar caches
    BAR.SYNC 0x0                                        // sync all 16 warps before cluster barrier
    @UP0 UCGABAR_ARV                                    // cluster barrier arrive (cl > 1)
    @UP0 UCGABAR_WAIT                                   // cluster barrier wait (cl > 1)
    CCTL.IVALL                                          // invalidate L1 constant/instruction caches
    // ---- Hoist global invariants UR0..UR7, L2 policies, and dispatch all 6 engines via UR2UP ----
    LDS.128 R28, [UR16+0xa70]                           // {die_sms, my_rank, n_steps, n_layers}
    R2UR UR6, R28                                       // UR6 = die_sms
    R2UR UR0, R30                                       // UR0 = n_steps (>= 1)
    LDCU UR3, c[0x0][0x5d8]                             // UR3 = max_ctx
    UISETP.EQ.U32.AND UP0, UPT, UR24, URZ, UPT          // UP0 = (side == 0)
    UMOV UR7, 0xc                                       // D1 local heads (12)
    @UP0 UMOV UR7, 0xd                                  // D0 local heads (13)
    LDCU.U8 UR32, c[0x3][UR17+0x880]                    // warp_dispatch[warp]
    LDCU.64 UR42, c[0x3][0x848]                         // keep_pol  = L2::evict_last
    LDCU.64 UR44, c[0x3][0x840]                         // evict_pol = L2::evict_first
    UR2UP UPR, UR32, 0x1e                               // UP1=W8..11, UP2=W12, UP3=W13, UP4=W14..15
    UMOV UR19, URZ                                      // task_seq = 0
    BRA.U UP4, xl_eng_w14_w15                           // dispatch W14..15 to scheduler/poller
    BRA.U UP3, xl_eng_w13                               // dispatch W13 to TMA L2 prefetcher
    BRA.U UP2, xl_eng_w12                               // dispatch W12 to tcgen05 engine
    BRA.U UP1, xl_eng_w811                              // dispatch W8..11 to epilogues & MHA

    // =================================================================================================================
    // ENGINE 1: [W0..7] Unified Streaming TMEM Weight Loaders (kWS=8 x 56 cols, pipelined 2+2+2)
    // =================================================================================================================
    // Disjoint 4-warp sets stream weights directly from L2/HBM into TMEM (0 SMEM!): Set 0 (W0..3) loads even
    // stages c=0,2,4 into slots 0,2,4,6; Set 1 (W4..7) loads odd stages c=1,3,5 into slots 1,3,5,7. Each stage
    // fires 6x LDG.E.256 (L2::evict_first) + optional K=832 half-wave LDG.E.128 -> STTM.x16/x8. Also joins
    // W8..11 for 12-warp HMMA attention whenever n_ch >= 2.
    USHF.L.U32 UR34, UR24, 0x3, URZ                     // side * 8
    USHF.R.U32.HI UR26, URZ, 0x2, UR17                  // slot = my_set (0 or 1; stride +2 -> 0,2,4,6 / 1,3,5,7)
    LDCU.64 UR34, c[0x0][UR34+0x580]                    // w_own = w[side]
    ULOP3.LUT UR18, UR17, 0x3, URZ, 0xc0, !UPT          // q = warp & 3
    ISETP.EQ.U32.AND P5, PT, RZ, UR18, P4               // P5 = (q == 0 && lane == 0)
    LOP3.LUT R20, R16, 0x7f, RZ, 0xc0, !PT              // tid & 127 (128 threads/set)
    LEA R20, P0, R20, UR34, 0x5                         // Full-wave: (tid & 127) * 32
    IADD3.X R21, PT, PT, RZ, UR35, RZ, P0, !PT          // hi word of full-wave base pointer
    LOP3.LUT R18, R16, 0x7f, RZ, 0xc0, !PT              // tid & 127 (128 threads/set)
    LEA R18, P0, R18, UR34, 0x4                         // Half-wave: (tid & 127) * 16
    IADD3.X R19, PT, PT, RZ, UR35, RZ, P0, !PT          // hi word of half-wave base pointer
    UMOV UR27, URZ                                      // lap = 0
    UMOV UR28, URZ                                      // w011_bar_phase = 0 (12w MHA)

    // ---- Unified W0..12 Outer TaskDesc Dequeue Loop (SMEM ring tq[0..3], mbar tq_full/tq_empty) ----
    xl_tq_dequeue:
    ULOP3.LUT UR40, UR19, 0x3, URZ, 0xc0, !UPT          // tq_slot = task_seq & 3
    USHF.R.U32.HI UR47, URZ, 0x2, UR19                  // tq_lap
    USHF.L.U32 UR47, UR47, 0x1f, URZ                    // tq_full MSB phase bit
    ULEA UR50, UR40, UR16, 0x4                          // &tq[tq_slot] (+0x400)
    ULEA UR40, UR40, UR16, 0x3                          // &tq_full (+0xc0), &tq_empty (+0xe0)
    MOV R28, UR47                                       // move tq_full phase bit to R28
    xl_wait_tq_full:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR40+0xc0], R28 // poll tq_full[tq_slot] (+0x0c0)
    @!P0 BRA.U.ANY xl_wait_tq_full                      // spin until W14 publishes TaskDesc
    LDS.128 R24, [UR50+0x400]                           // {kind|(layer<<16), tile|(st<<16), fl|(step<<16), off256}
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR40+0xe0], RZ   // signal tq_empty[tq_slot]
    R2UR UR47, R24                                      // UR47 = w0: kind | (layer << 16)
    R2UR UR49, R25                                      // UR49 = w1: tile_idx | (stages << 16)
    R2UR UR51, R26                                      // UR51 = w2: flags | (step << 16)
    UIADD3 UR19, UPT, UPT, UR19, 0x1, URZ               // ++task_seq
    UISETP.EQ.U32.AND UP1, UPT, UR17, 0xc, UPT          // W12?
    UISETP.GE.U32.AND UP3, UPT, UR17, 0x8, UPT          // W8..11?
    USHF.R.U32.HI UR48, URZ, 0x10, UR47                 // UR48 = layer
    ULOP3.LUT UR47, UR47, 0xffff, URZ, 0xc0, !UPT       // UR47 = kind
    USHF.R.U32.HI UR50, URZ, 0x10, UR49                 // UR50 = stages_in_task (0, 2, or 4)
    ULOP3.LUT UR49, UR49, 0xffff, URZ, 0xc0, !UPT       // UR49 = tile_idx
    USHF.R.U32.HI UR52, URZ, 0x10, UR51                 // UR52 = step
    ULOP3.LUT UR51, UR51, 0xffff, URZ, 0xc0, !UPT       // UR51 = flags
    BRA.U UP1, xl_w12_dispatch                          // W12 handles tcgen05 GEMV & ring free
    BRA.U UP3, xl_w811_dispatch                         // W8..11 handles KIND_ATTN (1) + epilogues!
    R2UR UR55, R27                                      // UR55 = td.off256 (W0..7 only)
    // W0..7: skip KIND_ATTN(1) and KIND_STEP_END(6); exit on KIND_DONE(7)
    UISETP.EQ.U32.AND UP2, UPT, UR47, 0x7, UPT          // UP2 = (kind == KIND_DONE)
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x1, UPT          // UP0 = (kind == KIND_ATTN)
    UISETP.EQ.U32.OR  UP0, UPT, UR47, 0x6, UP0          // UP0 |= (kind == KIND_STEP_END)
    BRA.U UP2, xl_teardown                              // W0..7 exit cleanly on KIND_DONE
    UISETP.EQ.U32.AND UP1, UPT, UR47, 0x1, UPT          // W0..7: KIND_ATTN -> check 12w MHA!
    BRA.U UP1, xl_w07_check_attn12                      // W0..7 check 12w HMMA participation
    BRA.U UP0, xl_tq_dequeue                            // W0..7 skip STEP_END / non-12w ATTN
    // All tasks have even stages={2,4,6}; Set 0 loads c=0,2,4, Set 1 loads c=1,3,5.
    USHF.R.U32.HI UR33, URZ, 0x2, UR17                  // my_set (0 or 1)
    USHF.R.U32.HI UR31, URZ, 0x1, UR50                  // n_iters (stages >> 1: 1, 2, or 3)
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x2, UPT          // UP0 = is_o
    UISETP.EQ.U32.AND UP1, UPT, UR47, 0x4, UPT          // UP1 = is_down
    // set1_off = (!is_down && side == 1) ? 0x60 : 0x68
    UISETP.EQ.U32.AND UP2, UPT, UR24, 0x1, !UP1         // UP2 = (!is_down && side == 1)
    UMOV UR39, 0x68                                     // default set1_off = 0x68 (104 units)
    @UP2 UMOV UR39, 0x60                                // D1 non-DOWN set1_off = 0x60 (96 units)
    UISETP.NE.U32.AND UP2, UPT, UR33, URZ, UPT          // my_set == 1?
    @UP2 UIADD3 UR55, UPT, UPT, UR55, UR39, URZ         // Set 1 starts after Set 0's first stage
    // my_is_832 (UP2): down->(my_set==0), o->(side==0), others->((my_set^side)==0)
    ULOP3.LUT UR39, UR33, UR24, URZ, 0x3c, !UPT         // my_set ^ side
    @UP0 UMOV UR39, UR24                                // O: side
    @UP1 UMOV UR39, UR33                                // DOWN: my_set
    UISETP.EQ.U32.AND UP2, UPT, UR39, URZ, UPT          // UP2 = my_is_832 (104 units + half-wave)
    // take_eligible (UR37): my_set == 1 && kFlagW07Take (O_local & LM)
    ULOP3.LUT UP3, URZ, UR51, 0x2, URZ, 0xc0, !UPT      // UP3 = td.flags & kFlagW07Take
    UISETP.NE.U32.AND UP3, UPT, UR33, URZ, UP3          // UP3 &= (my_set != 0)
    UMOV UR37, URZ                                      // default take_eligible = 0
    @UP3 UMOV UR37, 0x1                                 // take_eligible = 1 on Set 1 if flagged
    // Single REDG.E.ADD per task on my_set == 1 && P5
    UISETP.NE.U32.AND UP3, UPT, UR33, URZ, UPT          // UP3 = (my_set == 1)
    UMOV UR39, URZ                                      // default redg_en = 0
    @UP3 UMOV UR39, 0x1                                 // redg_en = 1 (one atomic/task on Set 1)
    ISETP.NE.U32.AND P2, PT, RZ, UR39, P5               // P2 = fires single REDG.E.ADD per task
    UIMAD UR39, UR50, 0x64, URZ                         // stages * 100 (200, 400, or 600)
    @UP0 UMOV UR39, 0xd0                                // paired O Die 0 = 208 (2 * 104)
    UISETP.NE.U32.AND UP3, UPT, UR24, URZ, UP0          // UP3 = (is_o && side != 0)
    @UP3 UMOV UR39, 0xc0                                // paired O Die 1 = 192 (2 * 96)
    MOV R27, UR39                                       // move consumed_256B credit to R27

    MOV R22, UR55                                       // move w_off_256 to R22
    IMAD.WIDE.U32 R22, R22, 0x100, R20                  // R22:23 = w_own_full + w_off_256 * 256 (iter 0)
    // ---- W0..7 Pipelined 2+2+2 Streaming Loop (max 2x 256B in flight/barrier; overlaps B2 + half-wave) ----
    xl_w07_iter_loop:
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R36, R32, desc[UR44][R22.64] {S4 W4 R- B0,1,2,3,4,5} // B0a 256B (W4, evict_1st)
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R44, R40, desc[UR44][R22.64+0x1000] {S4 W4 R- B-} // B0b 256B (W4, +4 KiB)
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R52, R48, desc[UR44][R22.64+0x2000] {S4 W5 R- B-} // B1a 256B (W5, +8 KiB)
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R60, R56, desc[UR44][R22.64+0x3000] {S1 W5 R- B-} // B1b 256B (W5, +12 KiB)
    UISETP.EQ.U32.AND UP3, UPT, UR31, 0x1, UPT          // UP3 = last iter (n_iters == 1)?
    UIMAD UR54, UR26, 0x38, URZ                         // TMEM col = slot * 56
    ULEA UR34, UR26, UR16, 0x3                          // &a_full (+0x00), &a_empty (+0x40)
    USHF.L.U32 UR39, UR27, 0x1f, URZ                    // a_empty MSB phase bit = (lap & 1) << 31
    MOV R25, UR39                                       // move a_empty phase bit to R25
    xl_w07_wait_ae:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR34+0x40], R25 // poll a_empty[slot] (+0x040)
    @!P0 BRA.U.ANY xl_w07_wait_ae                       // spin until W12 releases TMEM slot
    STTM.x16 tmem[UR54], R32 {S- R0 B4}                 // Batch 0 -> cols +0..+15 (frees B4 for Batch 2)
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R68, R64, desc[UR44][R22.64+0x4000] {S4 W4 R- B-} // B2a 256B (W4, +16 KiB)
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R76, R72, desc[UR44][R22.64+0x5000] {S1 W4 R- B-} // B2b 256B (W4, +20 KiB)
    BRA.U !UP2, xl_w07_drain_b1                         // skip K=832 half-wave if !is_832
    MOV R28, UR55                                       // move w_off_256 to R28
    IMAD.WIDE.U32 R28, R28, 0x100, R18                  // R28:29 = w_own_half + w_off_256 * 256
    MOV R84, RZ                                         // zero half-wave pad R84
    MOV R85, RZ                                         // zero half-wave pad R85
    MOV R86, RZ                                         // zero half-wave pad R86
    MOV R87, RZ                                         // zero half-wave pad R87
    LDG.E.128 R80, desc[UR44][R28.64+0x6000] {S1 W3 R- B-} // K=832 half-wave (2 KiB, W3 || W4!)
    xl_w07_drain_b1:
    STTM.x16 tmem[UR54+0x10], R48 {S- R0 B5}            // Batch 1 -> cols +16..+31 (overlaps B2 + half!)
    STTM.x16 tmem[UR54+0x20], R64 {S- R1 B4}            // Batch 2 -> cols +32..+47 (R1 matches R76 B1!)
    BRA.U !UP2, xl_w07_commit                           // skip half-wave STTM.x8 if !is_832
    STTM.x8 tmem[UR54+0x30], R80 {S4 W- R2 B3}          // Half-wave -> cols +48..+55
    xl_w07_commit:
    FENCE.VIEW.ASYNC.T                                  // order STTM writes before a_full signal
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR34], RZ        // signal a_full[slot] (+0x00)
    UIADD3 UR26, UPT, UPT, UR26, 0x2, URZ               // advance slot by 2 (same parity set)
    UISETP.GE.U32.AND UP0, UPT, UR26, 0x8, UPT          // wrapped past kWS=8 slots?
    @UP0 UIADD3 UR26, UPT, UPT, UR26, -0x8, URZ         // slot -= 8 on ring wrap
    @UP0 UIADD3 UR27, UPT, UPT, UR27, 0x1, URZ          // lap++ on ring wrap
    UIADD3 UR31, UPT, UPT, UR31, -0x1, URZ              // decrement remaining iter count
    UIADD3 UR55, UPT, UPT, UR55, 0xc8, URZ              // next iter stride = 104 + 96 = 200 units (0xc800 B)
    IADD3 R22, P0, PT, R22, 0xc800, RZ                  // R22:23 += 0xc800 (zero B5 wait after STTM.x16!)
    IADD3.X R23, PT, PT, R23, RZ, RZ, P0, !PT           // hi word carry of pointer advance
    BRA.U !UP3, xl_w07_iter_loop                        // !UP3 == (old UR31 > 1)
    @P2 REDG.E.ADD.STRONG.GPU [RZ.U32+UR10+0x80], R27   // 1 atomic/task instead of 1/stage!
    BRA.U xl_tq_dequeue                                 // fetch next TaskDesc
    // ---- W0..7 Attention Participation Check: join 12w HMMA MHA iff n_ch >= 2 ----
    xl_w07_check_attn12:
    LDCU UR35, c[0x0][0x5dc]                            // load prompt pos from c[0x0][0x5dc]
    UIADD3 UR35, UPT, UPT, UR35, UR52, URZ              // cur_pos = pos + step
    UIADD3 UR36, UPT, UPT, UR35, -0x1, URZ              // cur_pos - 1
    UISETP.EQ.U32.AND UP0, UPT, UR35, URZ, UPT          // cur_pos == 0?
    @UP0 UMOV UR36, URZ                                 // past_m1 = max(cur_pos, 1) - 1
    USHF.R.U32.HI UR36, URZ, 0x6, UR36                  // tc_m1 = past_m1 >> 6 (0..15)
    UIADD3 UR37, UPT, UPT, UR36, 0x1, URZ               // tc = tc_m1 + 1 (1..16)
    USHF.L.U32 UR36, UR36, 0x1, URZ                     // tc_m1 * 2 (u16 LUT byte offset)
    LDCU.U16 UR36, c[0x3][UR36+0x08d0]                  // (cps << 8) | n_splits
    ULOP3.LUT UR38, UR36, 0xff, URZ, 0xc0, !UPT         // n_splits (1..5)
    USHF.R.U32.HI UR36, URZ, 0x8, UR36                  // cps (1..4)
    UIADD3 UR38, UPT, UPT, UR38, -0x1, -UR51            // rev_sp = n_splits - 1 - sp
    UIMAD UR38, UR38, UR36, URZ                         // ch_start = rev_sp * cps
    UIADD3 UR37, UPT, UPT, UR37, -UR38, URZ             // rem_ch = tc - ch_start (>= 1)
    UISETP.LT.U32.AND UP0, UPT, UR37, UR36, UPT         // rem_ch < cps?
    USEL UR37, UR37, UR36, UP0                          // n_ch = min(rem_ch, cps)
    UISETP.GE.U32.AND UP0, UPT, UR37, 0x2, UPT          // Join 12w HMMA MHA iff n_ch >= 2
    BRA.U !UP0, xl_tq_dequeue                           // n_ch < 2 -> W0..7 skips 12w MHA
    MOV R24, UR26                                       // pack W0..7 a_slot for save
    MOV R25, UR27                                       // pack W0..7 a_lap for save
    ULEA UR36, UR17, UR16, 0x3                          // &w07_save[warp] base (+0x780)
    @P4 STS.64 [UR36+0x780], R24                        // Save W0..7 {slot, lap} across 12w HMMA MHA
    BRA.U xl_mha_hmma                                   // join 12-warp HMMA attention

    // =================================================================================================================
    // ENGINE 2: [W12] tcgen05 Tensor Core Engine (kWS=8 x 56 cols, 100% Uniform UR, Local-First cids)
    // =================================================================================================================
    // Sole warp issuing Blackwell UTCHMMA (M=128, N=8, K=16, BF16->FP32). All pointers, ring indices, and SMEM/TMEM
    // descriptors stay in uniform registers (UR). `UR14`/`UR15` cache seen activation chunks (95%+ hit rate),
    // skipping cold `act_full` polls. Recycles `layer_free[4]`/`lm_free[2]` safely on Rank 0 via UTCBAR.
    //   Persistent URs: UR14=act_seen(9b), UR15=lm_seen(2b), UR20=a_slot(0..7), UR21=a_lap, UR22=d_slot(0..3),
    //                   UR23=d_lap, UR25=act_seen_ep, UR26=lm_seen_step, UR27=done_ep, UR28=done_lm,
    //                   UR29=max_free_ep, UR30=max_free_lm, UR54:55=idesc, UR57=0, UR58=rank0_smem_base
    xl_eng_w12:
    LDCU.128 UR40, c[0x3][0x830]                        // UR41=UR43=0x4008
    UMOV UR45, 0x4008                                   // hoist B[2] SMEM desc hi = 0x4008
    UMOV UR47, 0x4008                                   // hoist B[3] SMEM desc hi = 0x4008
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
    BRA.U xl_tq_dequeue                                 // W12 enters unified TaskDesc dequeue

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
    BRA.U !UP4, xl_w12_free_lm_loop                     // exit layer-ring recycle loop
    UMOV UR27, UR36                                     // commit done_epoch = next_ep
    ULOP3.LUT UR56, UR36, 0x3, URZ, 0xc0, !UPT          // layer ring slot = next_ep & 3
    LDS R32, [UR16+0xa74]                               // my_rank (>= 70 has no DN tasks!)
    R2UR UR37, R32                                      // uniform my_rank
    UISETP.GE.U32.AND UP6, UPT, UR37, 0x46, UPT         // SM >= 70 waits W15 act_full[b][8]
    BRA.U !UP6, xl_w12_free_do                          // SM < 70 skips act_full[b][8] wait
    USHF.R.U32.HI UR37, URZ, 0x2, UR36                  // lap = next_ep >> 2
    USHF.L.U32 UR37, UR37, 0x1f, URZ                    // MSB phase bit = (lap & 1) << 31
    MOV R32, UR37                                       // move phase bit to R32
    UIMAD UR37, UR56, 0x48, UR16                        // base &act_full[b] in SMEM
    xl_w12_wait_f8:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR37+0x1c8], R32 // wait W15 act_full[b][8] (+0x1c8)
    @!P0 BRA.U.ANY xl_w12_wait_f8                       // spin until DOWN_B1 arrived on SM>=70
    xl_w12_free_do:
    ULEA UR56, UR56, UR58, 0x3                          // Rank-0 &layer_free[b] base
    UIADD3 UR56, UPT, UPT, UR56, 0x128, URZ             // Rank-0 &layer_free[slot] (mbar 37..40)
    UTCBAR [UR56], URZ                                  // async signal Rank-0 layer_free[b]
    BRA.U xl_w12_free_layer_loop                        // check next pending epoch to recycle
    xl_w12_free_lm_loop:
    UIADD3 UR36, UPT, UPT, UR28, 0x1, URZ               // next_lm = done_lm_step + 1
    UISETP.LT.AND UP4, UPT, UR36, UR35, UPT             // next_lm < target_lm?
    UISETP.LT.AND UP4, UPT, UR36, UR30, UP4             // && next_lm < max_free_lm?
    @UP4 UMOV UR28, UR36                                // commit done_lm_step = next_lm
    @UP4 ULOP3.LUT UR56, UR36, 0x1, URZ, 0xc0, !UPT     // LM ring slot = next_lm & 1
    @UP4 ULEA UR56, UR56, UR58, 0x3                     // Rank-0 &lm_free[slot] base
    @UP4 UIADD3 UR56, UPT, UPT, UR56, 0x168, URZ        // Rank-0 &lm_free[slot] (mbar 45..46)
    @UP4 UTCBAR [UR56], URZ                             // async signal Rank-0 lm_free[slot]
    BRA.U UP4, xl_w12_free_lm_loop                      // loop if more LM slots can be freed
    BRA.U UP0, xl_teardown                              // W12 exits cleanly on KIND_DONE
    BRA.U UP1, xl_tq_dequeue                            // STEP_END
    UISETP.EQ.U32.AND UP4, UPT, UR32, 0x1, UPT          // KIND_ATTN (after safe layer_free!)
    BRA.U UP4, xl_tq_dequeue                            // W12 skips KIND_ATTN (after safe free)
    // Compute ring base, mbar base, parity, and seen_mask update for layer (UP3=0) vs LM (UP3=1)
    UISETP.NE.U32.AND UP4, UPT, UR34, UR25, !UP3        // new layer epoch?
    @UP4 UMOV UR25, UR34                                // update act_seen_epoch
    @UP4 UMOV UR14, URZ                                 // clear 9-bit act_seen_mask
    UISETP.NE.U32.AND UP4, UPT, UR52, UR26, UP3         // new LM step?
    @UP4 UMOV UR26, UR52                                // update lm_seen_step
    @UP4 UMOV UR15, URZ                                 // clear 2-bit lm_seen_mask
    // Table-driven W12 kind config: {UR60=cid_base, UR61=k_mask, UR62=xor_side, UR63=is_832_xor}
    ULEA UR36, UR24, UR32, 0x3                          // side * 8 + kind
    USHF.L.U32 UR36, UR36, 0x4, URZ                     // * 16 B
    LDCU.128 UR60, c[0x3][UR36+0x0b00]                  // load w12_kind_cfg[side][kind]
    // Layer ring slot & phase vs LM ring slot & phase
    ULOP3.LUT UR36, UR34, 0x3, URZ, 0xc0, !UPT          // b_layer = epoch & 3
    USHF.R.U32.HI UR37, URZ, 0x2, UR34                  // lap_layer = epoch >> 2
    USHF.L.U32 UR37, UR37, 0x1f, URZ                    // layer act_full MSB phase bit
    UIMAD UR35, UR36, 0x48, UR16                        // b_layer * 0x48 mbar stride + UR16
    UIADD3 UR35, UPT, UPT, UR35, 0x188, URZ             // UR35 = &act_full[b_layer][0] (mbar 49 + b*9)
    USHF.L.U32 UR38, UR36, 0xa, URZ                     // b_layer << 10 (16 KiB >> 4)
    UIADD3 UR38, UPT, UPT, UR38, 0x100, URZ             // layer_ring[b_layer] desc_off (0x1000+b*0x4000 >> 4)
    @UP3 ULOP3.LUT UR36, UR52, 0x1, URZ, 0xc0, !UPT     // b_lm = step & 1
    @UP3 USHF.R.U32.HI UR37, URZ, 0x1, UR52             // lap_lm = step >> 1
    @UP3 USHF.L.U32 UR37, UR37, 0x1f, URZ               // LM act_lm_full MSB phase bit
    @UP3 USHF.L.U32 UR35, UR36, 0x4, URZ                // b_lm * 16 B mbar stride
    @UP3 UIADD3 UR35, UPT, UPT, UR35, UR16, URZ         // add SMEM base UR16
    @UP3 UIADD3 UR35, UPT, UPT, UR35, 0x2a8, URZ        // UR35 = &act_lm_full[b_lm][0] (mbar 85 + b*2)
    @UP3 USHF.L.U32 UR38, UR36, 0x8, URZ                // b_lm << 8 (4 KiB >> 4)
    @UP3 UIADD3 UR38, UPT, UPT, UR38, 0x1100, URZ       // lm_ring[b_lm] desc_off (0x11000+b*0x1000 >> 4)
    UIADD3 UR38, UPT, UPT, UR38, 0x80040, URZ           // full SMEM gdesc lo base (0x80040 + off)
    MOV R33, UR37                                       // act_full phase bit
    UMOV UR31, UR50                                     // stages_in_task (2 or 4)
    UMOV UR39, URZ                                      // c = 0

    // ---- W12 Per-Stage tcgen05 Loop (Burst 0: 4 full waves; Burst 1: 2 or 3 waves incl. K=832 tail) ----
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
    @!UP3 UMOV UR14, UR40                               // store updated layer act_seen_mask
    @UP3  UMOV UR15, UR40                               // store updated LM lm_seen_mask
    ULEA UR53, UR53, UR35, 0x3                          // &act_full[b][cid]
    UIADD3 UR40, UPT, UPT, UR38, UR36, URZ              // B[0] gdesc lo
    ULEA UR52, UR22, 0x1c0, 0x4                         // D TMEM col = 448 + d_slot * 16
    UIMAD UR48, UR20, 0x38, URZ                         // A TMEM col = a_slot * 56
    ULEA UR56, UR20, UR16, 0x3                          // &a_full (+0x00), &a_empty (+0x40)
    ULEA UR33, UR22, UR16, 0x3                          // &d_full (+0x80), &d_empty (+0xa0)
    USHF.L.U32 UR36, UR23, 0x1f, URZ                    // d_empty MSB phase bit
    MOV R32, UR36                                       // d_empty phase
    USHF.L.U32 UR36, UR21, 0x1f, URZ                    // a_full MSB phase bit
    MOV R34, UR36                                       // a_full phase
    UIADD3 UR42, UPT, UPT, UR40, 0x10, URZ              // B[1] gdesc lo (+256 B)
    UIADD3 UR44, UPT, UPT, UR40, 0x20, URZ              // B[2] gdesc lo (+512 B)
    UIADD3 UR46, UPT, UPT, UR40, 0x30, URZ              // B[3] gdesc lo (+768 B)
    UIADD3 UR49, UPT, UPT, UR48, 0x8, URZ               // A[1] TMEM col (+8 cols)
    UIADD3 UR50, UPT, UPT, UR48, 0x10, URZ              // A[2] TMEM col (+16 cols)
    UIADD3 UR51, UPT, UPT, UR48, 0x18, URZ              // A[3] TMEM col (+24 cols)
    BRA.U !UP4, xl_w12_d_ok                             // m != 0 accumulates D; skip d_empty
    xl_w12_wait_de:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR33+0xa0], R32 // poll d_empty[d_slot] (+0x0a0)
    @!P0 BRA.U.ANY xl_w12_wait_de                       // spin until W8..11 drains D-slot
    xl_w12_d_ok:
    xl_w12_wait_af:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR56], R34      // poll a_full[a_slot] (+0x000)
    @!P0 BRA.U.ANY xl_w12_wait_af                       // spin until W0..7 finishes STTM
    BRA.U !UP6, xl_w12_wait_act_cold                    // 95%+ seen_mask hit falls straight into UTCHMMA!
    xl_w12_act_ready:
    // Burst 0 (4 full waves) fires IMMEDIATELY after waits with ZERO filler!
    UTCHMMA tmem[UR48], gdesc[UR40], tmem[UR52], tmem[UR54], idesc[UR55], UP5 // Burst 0 MMA #0 (accum iff UP5)
    UTCHMMA tmem[UR49], gdesc[UR42], tmem[UR52], tmem[UR54], idesc[UR55], UPT // Burst 0 MMA #1 (K+16)
    UTCHMMA tmem[UR50], gdesc[UR44], tmem[UR52], tmem[UR54], idesc[UR55], UPT // Burst 0 MMA #2 (K+32)
    UTCHMMA tmem[UR51], gdesc[UR46], tmem[UR52], tmem[UR54], idesc[UR55], UPT // Burst 0 MMA #3 (K+48)
    UIADD3 UR48, UPT, UPT, UR48, 0x20, URZ              // A[4] TMEM col (+32 cols)
    UIADD3 UR49, UPT, UPT, UR49, 0x20, URZ              // A[5] TMEM col (+40 cols)
    UIADD3 UR50, UPT, UPT, UR50, 0x20, URZ              // A[6] hoisted before Burst 1!
    UIADD3 UR40, UPT, UPT, UR40, 0x40, URZ              // B[4] gdesc lo (+1024 B)
    UIADD3 UR42, UPT, UPT, UR42, 0x40, URZ              // B[5] gdesc lo (+1280 B)
    UIADD3 UR44, UPT, UPT, UR44, 0x40, URZ              // B[6] hoisted before Burst 1!
    UIADD3 UR56, UPT, UPT, UR56, 0x40, URZ              // &a_empty[a_slot] hoisted before Burst 1!
    UTCHMMA tmem[UR48], gdesc[UR40], tmem[UR52], tmem[UR54], idesc[UR55], UPT // Burst 1 MMA #4 (K+64)
    UTCHMMA tmem[UR49], gdesc[UR42], tmem[UR52], tmem[UR54], idesc[UR55], UPT // Burst 1 MMA #5 (K+80)
    BRA.U UP2, xl_w12_mma_done                          // !is_832 -> 6 waves done!
    UTCHMMA tmem[UR50], gdesc[UR44], tmem[UR52], tmem[UR54], idesc[UR55], UPT // Burst 1 MMA #6 (K+96, zero-padded)
    xl_w12_mma_done:
    UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ               // a_slot++
    @UP1 UIADD3 UR22, UPT, UPT, UR22, 0x1, URZ          // d_slot++ on final K-stage
    UIADD3 UR39, UPT, UPT, UR39, 0x1, URZ               // c++ (next stage in task)
    UISETP.EQ.U32.AND UP4, UPT, UR20, 0x8, UPT          // a_slot wrapped past 8?
    UISETP.EQ.U32.AND UP6, UPT, UR22, 0x4, UP1          // d_slot wrapped past 4?
    UISETP.LT.U32.AND UP0, UPT, UR39, UR31, UPT         // more stages remaining in task?
    UTCBAR [UR56], URZ                                  // async release a_empty[a_slot]
    ULOP3.LUT UR20, UR20, 0x7, URZ, 0xc0, !UPT          // a_slot &= 7
    @UP1 ULOP3.LUT UR22, UR22, 0x3, URZ, 0xc0, !UPT     // d_slot &= 3
    @UP1 UIADD3 UR56, UPT, UPT, UR33, 0x80, URZ         // &d_full[d_slot] (+0x80)
    @UP4 UIADD3 UR21, UPT, UPT, UR21, 0x1, URZ          // a_lap++ on wrap
    @UP6 UIADD3 UR23, UPT, UPT, UR23, 0x1, URZ          // d_lap++ on wrap
    @UP1 UTCBAR [UR56], URZ                             // async commit d_full[d_slot] to W8..11
    BRA.U UP0, xl_w12_stage_loop                        // next GEMV stage
    BRA.U xl_tq_dequeue                                 // task done -> dequeue next TaskDesc
    xl_w12_wait_act_cold:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR53], R33      // Cold out-of-line poll act_full[cid]
    @!P0 BRA.U.ANY xl_w12_wait_act_cold                 // spin until cold act_full[cid] arrives
    BRA.U xl_w12_act_ready                              // return to Burst 0 UTCHMMA

    // =================================================================================================================
    // ENGINE 3: [W13] Unified Weight + KV 2D TMA L2 Prefetcher (pf_window_units=1024)
    // =================================================================================================================
    // Runs 3 overlapping async TMA slots (`pf_full[3]`, `pf_sink[3]` 2 KiB each -> 32 KiB L2 256B-promoted).
    // At max_cur_pos >= 128, co-prefetches 8 KiB K + 8 KiB V into `kv_pf_sink` (+0x15800), skipping <50%-full
    // future KV blocks. Ramps LM weights into L2 during late layer 47 (capped at cons_step_end).
    xl_eng_w13:
    LDCU UR18, c[0x0][0x5e4]                            // pf_window_units
    UISETP.EQ.U32.AND UP0, UPT, UR18, URZ, UPT          // pf_window_units == 0 -> park W13 at BAR.SYNC!
    BRA.U UP0, xl_teardown                              // pf_window==0 -> park W13 at teardown
    LDCU.64 UR56, c[0x0][0x348]                         // &mw0
    UISETP.NE.U32.AND UP0, UPT, UR24, URZ, UPT          // UP0 = (side != 0)
    UIMAD.WIDE.U32 UR56, UR24, 0x80, UR56               // &mw[side] = &mw0 + side * 0x80
    UIADD3.64 UR44, UPT, UPT, UR56, 0x100, URZ          // &mkv[side] = &mw[side] + 0x100
    USEL UR43, UR2, UR1, UP0                            // units_d_own (total weight units/step)
    // Enable KV L2 prefetch for max_cur_pos >= 128; O(1) per-slot step/layer cursors (R21, R28, R29, R31).
    LDCU UR50, c[0x0][0x5dc]                            // UR50 = pos (persistent in W13 for future-KV skip)
    UIADD3 UR36, UPT, UPT, UR50, UR0, URZ               // pos + n_steps
    UIADD3 UR36, UPT, UPT, UR36, -0x1, URZ              // max_cur_pos = pos + n_steps - 1
    UISETP.GT.U32.AND UP0, UPT, UR36, UR3, UPT          // > max_ctx?
    @UP0 UMOV UR36, UR3                                 // clamp max_cur_pos to max_ctx
    UISETP.GE.U32.AND UP1, UPT, UR36, 0x80, UPT         // max_cur_pos >= 128 -> enable KV L2 prefetch!
    UIADD3 UR36, UPT, UPT, UR36, 0x3f, URZ              // round max_cur_pos up to 64-tok block
    USHF.R.U32.HI UR36, URZ, 0x6, UR36                  // kv_blks64
    UIMAD UR37, UR7, UR36, URZ                          // UR37 = kv_u_layer = n_h_loc * kv_blks64
    @!UP1 UMOV UR37, URZ                                // max_cur_pos < 128: W13 flat fast path!
    USHF.R.U32.HI UR38, URZ, 0x1, UR37                  // 16 KiB KV = 0.5x 32 KiB weight unit
    UIADD3 UR18, UPT, UPT, UR18, UR38, URZ              // Compensate pf_window for kv_u_layer/2
    UISETP.EQ.U32.AND UP0, UPT, UR24, URZ, UPT          // UP0 = (side == 0)
    UMOV UR39, 0x39d                                    // D1 w_u_layer = 925
    @UP0 UMOV UR39, 0x3b6                               // D0 w_u_layer = 950
    UIADD3 UR40, UPT, UPT, UR39, UR37, URZ              // UR40 = u_layer = w_u_layer + kv_u_layer
    UIMAD UR41, UR4, UR40, URZ                          // UR41 = layer_units_tot = n_layers * u_layer
    UIMAD UR42, UR4, UR39, URZ                          // UR42 = w_layer_tot = n_layers * w_u_layer
    UIADD3 UR43, UPT, UPT, UR43, -UR42, URZ             // UR43 = w_lm_units = units_d_own - w_layer_tot
    UIADD3 UR19, UPT, UPT, UR41, UR43, URZ              // UR19 = units_per_step = layer_units_tot + w_lm_units
    UIMAD UR20, UR0, UR19, URZ                          // UR20 = total_units_all = n_steps * units_per_step
    UMOV UR12, UR19                                     // cons_step_end = units_per_step (O(1) wrap)
    UMOV UR15, 0x580                                    // lm_pf_win = max(pf_window_units, 1408) for LM
    UISETP.GT.U32.AND UP0, UPT, UR18, UR15, UPT         // pf_window > 1408?
    @UP0 UMOV UR15, UR18                                // raise lm_pf_win to pf_window
    // skip_lead = min(pf_window_units >> 1, 256)
    USHF.R.U32.HI UR21, URZ, 0x1, UR18                  // pf_window >> 1
    UISETP.LT.U32.AND UP0, UPT, UR21, 0x100, UPT        // skip_lead = min(pf_win >> 1, 256)
    USEL UR21, UR21, 0x100, UP0                         // select capped skip_lead
    // start_lead = min(192, pf_window_units >> 2)
    USHF.R.U32.HI UR46, URZ, 0x2, UR18                  // pf_window >> 2
    MOV R26, UR46                                       // move start_lead to R26
    VIMNMX.U32 R26, PT, PT, R26, 0xc0, PT               // clamp start_lead to <= 192
    UMOV UR22, URZ                                      // busy mask
    UMOV UR23, URZ                                      // parity mask
    UMOV UR59, URZ                                      // finished mask
    UMOV UR54, URZ                                      // TMA X = 0
    MOV R22, 0x800                                      // weight tx_bytes = 2048 B
    MOV R30, 0x4000                                     // KV tx_bytes = 16384 B (2 x 8 KiB)
    MOV R23, 0x8                                        // ticket batch = 8
    @P4 ATOMG.E.MAX.STRONG.GPU PT, RZ, [RZ.U32+UR10], R26 // jump unit_tickets ahead by start_lead
    @P4 ATOMG.E.ADD.STRONG.GPU PT, R25, [RZ.U32+UR10], R23 // claim initial batch of 8 unit tickets
    @P4 R2UR UR26, R25                                  // broadcast ticket base to UR26
    UIADD3 UR27, UPT, UPT, UR26, 0x8, URZ               // batch_end = base + 8
    IADD3 R20, R17, UR26, RZ                            // my_ticket[lane] = base + lane
    MOV R21, UR19                                       // my_slot_end[lane] = units_per_step
    MOV R28, RZ                                         // my_l[lane] = 0
    MOV R29, UR40                                       // my_l_end[lane] = u_layer
    MOV R31, RZ                                         // my_step[lane] = 0
    UIADD3 UR26, UPT, UPT, UR26, 0x3, URZ               // initial claim cursor = base + 3

    xl_w13_sweep:
    ULOP3.LUT UP0, URZ, UR59, 0x7, UR22, 0xbe, !UPT     // any slot active or unfinished?
    BRA.U !UP0, xl_teardown                             // all 3 slots finished -> exit W13
    UPLOP3.LUT UP1, UPT, UPT, UPT, UPT, 0x0, 0x0        // moved = false
    UMOV UR28, URZ                                      // slot index s = 0
    @P4 LDG.E.STRONG.GPU R24, [RZ.U32+UR10+0x80]        // consumed_256B
    @P4 R2UR UR29, R24                                  // broadcast consumed_256B to UR29
    USHF.R.U32.HI UR29, URZ, 0x7, UR29                  // consumed_units = consumed_256B >> 7
    UIADD3 UR30, UPT, UPT, UR29, UR18, URZ              // limit = consumed + pf_window
    xl_w13_cons_wrap:
    UISETP.GE.U32.AND UP0, UPT, UR29, UR12, UPT         // O(1) consumed step wrap (0 iters 99.9%)
    @UP0 UIADD3 UR12, UPT, UPT, UR12, UR19, URZ         // cons_step_end += units_per_step
    BRA.U UP0, xl_w13_cons_wrap                         // loop until consumed < cons_step_end
    UIADD3 UR13, UPT, UPT, UR29, -UR12, UR19            // cons_loc = consumed % units_per_step
    UIADD3 UR14, UPT, UPT, UR13, UR18, URZ              // cons_loc + pf_win
    UIADD3 UR14, UPT, UPT, UR14, 0x140, URZ             // + 320 units (ramp LM in late L47!)
    UISETP.GE.U32.AND UP0, UPT, UR14, UR41, UPT         // horizon reached LM (>= layer_units_tot)?
    UIADD3 UR14, UPT, UPT, UR29, UR15, URZ              // lm_limit = consumed + max(pf_win, 1408)
    UISETP.GT.U32.AND UP2, UPT, UR14, UR12, UPT         // cap at cons_step_end (protect next step L0)
    @UP2 UMOV UR14, UR12                                // clamp lm_limit to cons_step_end
    UISETP.GT.U32.AND UP2, UPT, UR14, UR30, UP0         // apply only if UP0 && lm_limit > normal limit
    @UP2 UMOV UR30, UR14                                // apply lm_limit when in late L47
    UIADD3 UR38, UPT, UPT, UR29, 0x40, URZ              // stale_thr = consumed + 64
    xl_w13_slot_loop:
    UBMSK UR32, UR28, 0x1                               // bit mask (1 << s)
    ULOP3.LUT UP0, URZ, UR22, UR32, URZ, 0xc0, !UPT     // UP0 = slot s currently busy
    ULEA UR53, UR28, UR16, 0x3                          // &pf_full[s] base
    UIADD3 UR53, UPT, UPT, UR53, 0x100, URZ             // &pf_full[s] (mbar 32..34)
    USHF.R.U32.HI UR33, URZ, UR28, UR23                 // extract parity bit s
    USHF.L.U32 UR33, UR33, 0x1f, URZ                    // shift parity bit to MSB
    MOV R25, UR33                                       // move expected phase to R25
    BRA.U !UP0, xl_w13_try_issue                        // slot idle -> try issuing new TMA
    SYNCS.PHASECHK.TRANS64 P0, [UR53], R25              // non-blocking check pf_full[s]
    @!P0 BRA.U.ANY xl_w13_next_slot                     // TMA still in flight -> next slot
    ULOP3.LUT UR22, UR22, UR32, URZ, 0x3c, !UPT         // clear busy bit s
    ULOP3.LUT UR23, UR23, UR32, URZ, 0x3c, !UPT         // flip parity bit s
    UPLOP3.LUT UP1, UPT, UPT, UPT, UPT, 0xff, 0x0       // moved = true
    xl_w13_try_issue:
    ISETP.EQ.U32.AND P3, PT, R17, UR28, PT              // P3 = (lane == s)
    ULOP3.LUT UP2, URZ, UR59, UR32, URZ, 0xc0, !UPT     // UP2 = slot s finished
    @P3 R2UR UR33, R20                                  // u = my_ticket[s]
    @P3 R2UR UR34, R21                                  // s_end = my_slot_end[s]
    @P3 R2UR UR49, R31                                  // s_step = my_step[s]
    UISETP.GE.U32.AND UP0, UPT, UR33, UR20, UPT         // u >= total_units_all?
    @UP0 ULOP3.LUT UR59, UR59, UR32, URZ, 0xfc, !UPT    // mark slot s finished
    UISETP.GE.U32.OR  UP0, UPT, UR33, UR30, UP0         // past prefetch window limit?
    UPLOP3.LUT UP0, UPT, UP0, UP2, UPT, 0xfc, 0x0       // skip if finished or beyond limit
    UISETP.LT.U32.AND UP2, UPT, UR33, UR38, UPT         // u < stale_thr (falling behind W0..7)?
    BRA.U UP0, xl_w13_next_slot                         // advance to next slot
    BRA.U UP2, xl_w13_stale_ff                          // fast-forward stale unit ticket
    // O(1) per-slot step wrap (0 iters 99.9%)
    xl_w13_mod:
    UISETP.GE.U32.AND UP0, UPT, UR33, UR34, UPT         // u >= s_end (step wrapped)?
    @UP0 UIADD3 UR34, UPT, UPT, UR34, UR19, URZ         // advance s_end by units_per_step
    @UP0 UIADD3 UR49, UPT, UPT, UR49, 0x1, URZ          // ++s_step on step wrap
    BRA.U UP0, xl_w13_mod                               // repeat if u still >= s_end
    UIADD3 UR35, UPT, UPT, UR33, -UR34, UR19            // u_loc = u - (s_end - units_per_step)
    // Short-ctx (kv_u_layer == 0): u_loc IS the flat weight stage directly!
    UISETP.EQ.U32.AND UP0, UPT, UR37, URZ, UPT          // kv_u_layer == 0 (short-ctx fast path)?
    BRA.U UP0, xl_w13_issue_w                           // flat weight stage -> issue TMA
    UISETP.GE.U32.AND UP0, UPT, UR35, UR41, UPT         // u_loc >= layer_units_tot (LM)?
    BRA.U !UP0, xl_w13_layer_unit                       // layer unit -> map (l, kv/weight)
    UIADD3 UR35, UPT, UPT, UR35, -UR41, URZ             // LM offset inside LM section
    UIADD3 UR35, UPT, UPT, UR35, UR42, URZ              // stage = w_layer_tot + (u_loc - layer_units_tot)
    BRA.U xl_w13_issue_w                                // issue LM weight TMA
    xl_w13_layer_unit:
    @P3 R2UR UR46, R28                                  // l = my_l[s]
    @P3 R2UR UR47, R29                                  // l_end = my_l_end[s]
    UIADD3 UR48, UPT, UPT, UR47, -UR40, URZ             // l_start = l_end - u_layer
    UISETP.LT.U32.AND UP0, UPT, UR35, UR48, UPT         // step wrapped?
    @UP0 UMOV UR46, URZ                                 // reset layer cursor l = 0 on wrap
    @UP0 UMOV UR47, UR40                                // reset layer end cursor l_end = u_layer
    xl_w13_div_l:
    UISETP.GE.U32.AND UP0, UPT, UR35, UR47, UPT         // u_loc >= l_end?
    @UP0 UIADD3 UR47, UPT, UPT, UR47, UR40, URZ         // l_end += u_layer
    @UP0 UIADD3 UR46, UPT, UPT, UR46, 0x1, URZ          // l++
    BRA.U UP0, xl_w13_div_l                             // continue finding layer l
    @P3 MOV R28, UR46                                   // save updated layer cursor my_l[s]
    @P3 MOV R29, UR47                                   // save updated end cursor my_l_end[s]
    UIADD3 UR35, UPT, UPT, UR35, -UR47, UR40            // rem = u_loc - (l_end - u_layer)
    UISETP.LT.U32.AND UP0, UPT, UR35, UR37, UPT         // rem < kv_u_layer?
    BRA.U UP0, xl_w13_issue_kv                          // rem < kv_u_layer -> prefetch KV block
    UIADD3 UR35, UPT, UPT, UR35, -UR37, URZ             // rem - kv_u_layer
    UIMAD UR35, UR46, UR39, UR35                        // stage = l * w_u_layer + (rem - kv_u_layer)
    xl_w13_issue_w:
    USHF.L.U32 UR55, UR35, 0x7, URZ                     // weight stage -> TMA Y coord (<< 7)
    ULEA UR52, UR28, UR16, 0xb                          // &pf_sink[s] base (2 KiB stride)
    UIADD3 UR52, UPT, UPT, UR52, 0x13000, URZ           // &pf_sink[s]
    @P4 SYNCS.ARRIVE.TRANS64 RZ, [UR53], R22            // expect_tx = 2048 B on pf_full[s]
    UTMALDG.2D [UR52], [UR56]                           // 2D TMA weight load (256B L2 promote)
    xl_w13_after_issue:
    ULOP3.LUT UR22, UR22, UR32, URZ, 0xfc, !UPT         // mark slot s busy
    @P3 MOV R21, UR34                                   // save slot s_end (issue only!)
    @P3 MOV R31, UR49                                   // save slot s_step (issue only!)
    UPLOP3.LUT UP1, UPT, UPT, UPT, UPT, 0xff, 0x0       // moved = true
    xl_w13_claim:
    UISETP.EQ.U32.AND UP0, UPT, UR26, UR27, UPT         // ticket batch exhausted?
    BRA.U !UP0, xl_w13_pop                              // batch has tickets -> pop next
    @P4 ATOMG.E.ADD.STRONG.GPU PT, R25, [RZ.U32+UR10], R23 // claim next batch of 8 unit tickets
    @P4 R2UR UR26, R25                                  // broadcast new batch base to UR26
    UIADD3 UR27, UPT, UPT, UR26, 0x8, URZ               // batch_end = base + 8
    xl_w13_pop:
    @P3 MOV R20, UR26                                   // assign next ticket to lane s
    UIADD3 UR26, UPT, UPT, UR26, 0x1, URZ               // advance ticket cursor
    xl_w13_next_slot:
    UIADD3 UR28, UPT, UPT, UR28, 0x1, URZ               // s++
    UISETP.LT.U32.AND UP0, UPT, UR28, 0x3, UPT          // s < 3 slots?
    BRA.U UP0, xl_w13_slot_loop                         // check next TMA slot
    BRA.U UP1, xl_w13_sweep                             // any progress -> immediate re-sweep
    LDG.E.STRONG.GPU R24, [RZ.U32+UR10+0x100]           // all_done
    ISETP.NE.U32.AND P0, PT, R24, RZ, PT                // all_done != 0?
    VOTEU.ANY UP0, P0                                   // uniform check all_done
    @UP0 UMOV UR59, 0x7                                 // mark all 3 slots done to exit
    BRA.U UP0, xl_w13_sweep                             // re-enter sweep to exit
    NANOSLEEP 0x7f                                      // idle backoff 127 ns before re-poll
    BRA.U xl_w13_sweep                                  // sweep all 3 TMA slots again
    xl_w13_issue_kv:
    UMOV UR47, URZ                                      // blk64 = 0
    xl_w13_div_hd:
    UISETP.GE.U32.AND UP0, UPT, UR35, UR7, UPT          // rem >= n_h_loc?
    @UP0 UIADD3 UR35, UPT, UPT, UR35, -UR7, URZ         // rem -= n_h_loc
    @UP0 UIADD3 UR47, UPT, UPT, UR47, 0x1, URZ          // blk64++
    BRA.U UP0, xl_w13_div_hd                            // repeat to compute (blk64, hd)
    UIMAD UR48, UR46, UR7, UR35                         // l * n_h_loc + hd
    USHF.L.U32 UR48, UR48, 0x1, URZ                     // plane_k
    USHF.L.U32 UR47, UR47, 0x6, URZ                     // tok0 = blk64 << 6
    UIADD3 UR51, UPT, UPT, UR50, UR49, URZ              // cur_pos = pos + s_step
    UIADD3 UR52, UPT, UPT, UR47, 0x20, URZ              // tok0 + 32 (skip <50% full future KV blocks!)
    UISETP.GT.U32.AND UP0, UPT, UR52, UR51, UPT         // tok0 + 32 > cur_pos?
    BRA.U UP0, xl_w13_skip_future_kv                    // skip <50%-full future KV block
    UIMAD UR55, UR48, UR3, UR47                         // y_k = plane_k * max_ctx + tok0
    UIADD3 UR52, UPT, UPT, UR16, 0x15800, URZ           // &kv_pf_sink (8 KiB at +0x15800)
    @P4 SYNCS.ARRIVE.TRANS64 RZ, [UR53], R30            // expect_tx = 16384 B (K + V)
    UTMALDG.2D [UR52], [UR44]                           // K plane (64 tok = 8 KiB)
    UIADD3 UR55, UPT, UPT, UR55, UR3, URZ               // y_v = y_k + max_ctx
    UTMALDG.2D [UR52], [UR44]                           // V plane (64 tok = 8 KiB)
    BRA.U xl_w13_after_issue                            // mark slot busy & advance
    xl_w13_skip_future_kv:
    @P3 MOV R21, UR34                                   // save slot s_end
    @P3 MOV R31, UR49                                   // save slot s_step
    UPLOP3.LUT UP1, UPT, UPT, UPT, UPT, 0xff, 0x0       // mark moved = true (leave busy bit 0!)
    BRA.U xl_w13_claim                                  // claim replacement ticket without TMA
    xl_w13_stale_ff:
    UIADD3 UR34, UPT, UPT, UR29, UR21, URZ              // jump_target = consumed + skip_lead
    MOV R25, UR34                                       // move jump_target to R25
    @P4 ATOMG.E.MAX.STRONG.GPU PT, RZ, [RZ.U32+UR10], R25 // advance global unit_tickets via MAX
    UISETP.LT.U32.AND UP0, UPT, UR26, UR34, UPT         // local cursor behind jump target?
    @UP0 UMOV UR26, UR27                                // force fresh batch claim
    UPLOP3.LUT UP1, UPT, UPT, UPT, UPT, 0xff, 0x0       // moved = true
    BRA.U xl_w13_claim                                  // claim replacement ticket

    // =================================================================================================================
    // ENGINE 4 & 5: [W14] Static Per-SM Scheduler & [W15] Cluster-{1,2,4} STAS.128 Poller + Deferred-LN
    // =================================================================================================================
    xl_eng_w14_w15:
    UISETP.EQ.U32.AND UP0, UPT, UR17, 0xf, UPT          // warp == 15 -> dispatch to W15
    BRA.U UP0, xl_eng_w15                               // branch to W15 poller engine

    // ---- ENGINE 4 [W14]: Static Per-SM Scheduler (0 ATOMG, 0 tq_take, Wave-0 [Q, KV_w0, All-ATTN]) ----
    // Dispatches fixed per-rank tasks from `layer_tasks[side][528]` with zero global atomics: Q first so all
    // heads launch immediately, then KV_w0 + ATTN(sp=ns-1..0), Wave-1 KV_w1, O(50), FC(70), DN(70), gated
    // L->L+1 on `act_full[ep&3][5]`, followed by strided LM pairs and STEP_END/DONE.
    UISETP.EQ.U32.AND UP0, UPT, UR24, URZ, UPT          // UP0 = (side == 0)
    UMOV UR29, 0x2d00                                   // D1 layer_tasks offset in c[0x3]
    @UP0 UMOV UR29, 0x0c00                              // D0 layer_tasks offset in c[0x3]
    UMOV UR36, 0x1ce80                                  // D1 layer bytes / 256
    @UP0 UMOV UR36, 0x1db00                             // D0 layer bytes / 256
    LDCU.64 UR32, c[0x0][0x5d0]                         // load {lm_off_d0_256, lm_off_d1_256}
    USEL UR32, UR32, UR33, UP0                          // UR32 = lm_off_256_own
    UIADD3 UR12, UPT, UPT, UR5, 0x1, URZ                // lm_tiles16 + 1 (round up pair)
    USHF.R.U32.HI UR12, URZ, 0x1, UR12                  // UR12 = lm_tasks = (lm_tiles16 + 1) >> 1
    USHF.L.U32 UR26, UR7, 0x1, URZ                      // UR26 = q_cnt = n_h << 1 (D0=26, D1=24)
    UMOV UR28, 0x38                                     // D1 qkv_cnt = 56
    @UP0 UMOV UR28, 0x3d                                // D0 qkv_cnt = 61
    UIADD3 UR21, UPT, UPT, UR28, UR7, URZ               // UR21 = qkv_attn0_end (D0=74, D1=68)
    UMOV UR19, URZ                                      // tq_seq
    UMOV UR30, URZ                                      // step = 0
    xl_w14_step_loop:
    LDCU UR55, c[0x0][0x5dc]                            // pos
    UIADD3 UR55, UPT, UPT, UR55, UR30, URZ              // cur_pos = pos + step
    UIADD3 UR44, UPT, UPT, UR55, -0x1, URZ              // cur_pos - 1
    UISETP.EQ.U32.AND UP0, UPT, UR55, URZ, UPT          // cur_pos == 0?
    @UP0 UMOV UR44, URZ                                 // past_m1 = max(cur_pos, 1) - 1
    USHF.R.U32.HI UR55, URZ, 0x6, UR44                  // tc_m1 = past_m1 >> 6 (0..15)
    USHF.L.U32 UR55, UR55, 0x1, URZ                     // tc_m1 * 2 (u16 LUT byte offset)
    LDCU.U16 UR55, c[0x3][UR55+0x08d0]                  // (cps << 8) | n_splits
    ULOP3.LUT UR55, UR55, 0xff, URZ, 0xc0, !UPT         // UR55 = n_splits (1..3)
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
    UMOV UR35, UR25                                     // lm_pair = my_rank
    xl_w14_state_loop:
    UISETP.EQ.U32.AND UP0, UPT, UR58, URZ, UPT          // state 0: [Q, KV_w0, ATTN(sp=ns-1..0)]
    BRA.U !UP0, xl_w14_chk_st1                          // not state 0 -> check state 1
    UISETP.LT.U32.AND UP0, UPT, UR25, UR26, UPT         // my_rank < q_cnt -> Q
    BRA.U !UP0, xl_w14_st0_kv0                          // rank >= q_cnt -> check KV_w0
    UIADD3 UR34, UPT, UPT, UR7, UR25, URZ               // rel_idx = n_h + my_rank
    UMOV UR58, 0x1                                      // next: Wave-1 KV_w1
    BRA.U xl_w14_emit_gemv                              // emit Wave-0 Q GEMV task
    xl_w14_st0_kv0:
    UISETP.LT.U32.AND UP0, UPT, UR25, UR53, UPT         // my_rank < attn_start -> KV_w0
    BRA.U !UP0, xl_w14_st0_attn                         // rank >= attn_start -> check ATTN
    UIADD3 UR34, UPT, UPT, UR7, UR25, URZ               // rel_idx = n_h + my_rank
    UMOV UR58, 0x2                                      // next: Phase 1 (O)
    BRA.U xl_w14_emit_gemv                              // emit Wave-0 KV_w0 GEMV task
    xl_w14_st0_attn:
    UMOV UR58, 0x2                                      // next: Phase 1 (O)
    UISETP.LT.U32.AND UP0, UPT, UR25, UR54, UPT         // my_rank < attn_end -> ATTN
    BRA.U !UP0, xl_w14_st2                              // rank >= attn_end -> skip to Phase 1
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
    BRA.U xl_w14_emit_attn                              // emit Wave-0 ATTN task (sp=ns-1..0)
    xl_w14_chk_st1:
    UISETP.EQ.U32.AND UP0, UPT, UR58, 0x1, UPT          // state 1: Wave-1 KV_w1 on Q SMs
    BRA.U !UP0, xl_w14_chk_st2                          // not state 1 -> check state 2
    UMOV UR58, 0x2                                      // next: Phase 1 (O)
    UISETP.LT.U32.AND UP0, UPT, UR25, UR20, UPT         // my_rank < kv_w1_cnt?
    BRA.U !UP0, xl_w14_st2                              // rank >= kv_w1_cnt -> skip to Phase 1
    UIADD3 UR34, UPT, UPT, UR53, UR25, URZ              // attn_start + my_rank
    UIADD3 UR34, UPT, UPT, UR7, UR34, URZ               // rel_idx = n_h + attn_start + my_rank
    BRA.U xl_w14_emit_gemv                              // emit Wave-1 KV_w1 GEMV task
    xl_w14_st2:
    UMOV UR58, 0x3                                      // next: Phase 2 (FC)
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x32, UPT         // O: my_rank < 50?
    BRA.U !UP0, xl_w14_st3                              // rank >= 50 -> skip O to FC
    UIADD3 UR34, UPT, UPT, UR21, UR25, URZ              // rel_idx = qkv_attn0_end + my_rank
    BRA.U xl_w14_emit_gemv                              // emit Phase-1 O GEMV task
    xl_w14_chk_st2:
    UISETP.EQ.U32.AND UP0, UPT, UR58, 0x2, UPT          // state 2: Phase 1 (O)
    BRA.U UP0, xl_w14_st2                               // jump to Phase-1 O dispatch
    UISETP.EQ.U32.AND UP0, UPT, UR58, 0x3, UPT          // state 3: Phase 2 (FC)
    BRA.U !UP0, xl_w14_chk_st4                          // not state 3 -> check state 4
    xl_w14_st3:
    UMOV UR58, 0x4                                      // next: Phase 3 (DN)
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x46, UPT         // FC: my_rank < 70?
    BRA.U !UP0, xl_w14_st5                              // rank >= 70 -> skip FC/DN to L gate
    UIADD3 UR34, UPT, UPT, UR21, 0x32, URZ              // qkv_attn0_end + 50 (FC base idx)
    UIADD3 UR34, UPT, UPT, UR34, UR25, URZ              // rel_idx = qkv_attn0_end + 50 + my_rank
    BRA.U xl_w14_emit_gemv                              // emit Phase-2 FC GEMV task
    xl_w14_chk_st4:
    UISETP.EQ.U32.AND UP0, UPT, UR58, 0x4, UPT          // state 4: Phase 3 (DN)
    BRA.U !UP0, xl_w14_chk_st5                          // not state 4 -> check state 5
    UMOV UR58, 0x5                                      // next: advance layer
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x46, UPT         // DN: my_rank < 70?
    BRA.U !UP0, xl_w14_st5                              // rank >= 70 -> skip DN to L gate
    UIADD3 UR34, UPT, UPT, UR21, 0x78, URZ              // qkv_attn0_end + 120 (DN base idx)
    UIADD3 UR34, UPT, UPT, UR34, UR25, URZ              // rel_idx = qkv_attn0_end + 120 + my_rank
    BRA.U xl_w14_emit_gemv                              // emit Phase-3 DN GEMV task
    xl_w14_chk_st5:
    UISETP.EQ.U32.AND UP0, UPT, UR58, 0x5, UPT          // state 5: advance layer
    BRA.U !UP0, xl_w14_chk_st6                          // not state 5 -> check state 6 (LM)
    xl_w14_st5:
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x46, UPT         // SM < 70: gate L->L+1 on act_full[ep&3][cid]
    BRA.U !UP0, xl_w14_st5_adv                          // SM >= 70 skips L->L+1 act_full gate
    UIMAD UR44, UR30, UR4, UR31                         // ep = step * n_layers + layer
    ULOP3.LUT UR45, UR44, 0x3, URZ, 0xc0, !UPT          // b = ep & 3
    USHF.R.U32.HI UR46, URZ, 0x2, UR44                  // lap = ep >> 2
    USHF.L.U32 UR46, UR46, 0x1f, URZ                    // shift lap parity bit to MSB
    MOV R26, UR46                                       // phase = (lap & 1) << 31
    UIMAD UR45, UR45, 0x48, UR16                        // &act_full[b] base
    xl_w14_wait_lgate:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR45+0x1b0], R26 // poll act_full[ep&3][5] (+0x1b0)
    @!P0 BRA.U.ANY xl_w14_wait_lgate                    // spin until prior layer DOWN arrived
    xl_w14_st5_adv:
    UIADD3 UR31, UPT, UPT, UR31, 0x1, URZ               // ++layer
    UISETP.LT.U32.AND UP0, UPT, UR31, UR4, UPT          // layer < n_layers?
    @UP0 UMOV UR58, URZ                                 // -> state 0 (next layer)
    BRA.U UP0, xl_w14_state_loop                        // loop to state 0 of next layer
    UMOV UR58, 0x6                                      // -> state 6 (LM)
    xl_w14_chk_st6:
    UISETP.EQ.U32.AND UP0, UPT, UR58, 0x6, UPT          // state 6: LM strided pairs
    BRA.U !UP0, xl_w14_done_step                        // not state 6 -> finalize step
    UISETP.LT.U32.AND UP0, UPT, UR35, UR12, UPT         // lm_pair < lm_tasks?
    BRA.U !UP0, xl_w14_emit_se                          // all LM pairs issued -> emit SE/DONE
    USHF.L.U32 UR44, UR35, 0x1, URZ                     // lm_tile = lm_pair * 2
    UIADD3 UR45, UPT, UPT, UR44, 0x1, URZ               // second tile index = lm_tile + 1
    UISETP.LT.U32.AND UP0, UPT, UR45, UR5, UPT          // full 2-tile pair?
    USHF.L.U32 UR40, UR4, 0x10, URZ                     // pack layer = n_layers in hi16
    ULOP3.LUT UR40, UR40, 0x5, URZ, 0xfc, !UPT          // (n_layers << 16) | KIND_LM
    UIADD3 UR41, UPT, UPT, UR44, 0x20000, URZ           // odd tail: 1 tile x 2 K-stages
    @UP0 UIADD3 UR41, UPT, UPT, UR44, 0x40000, URZ      // full pair: 2 tiles x 2 K-stages = 4 stages!
    USHF.L.U32 UR42, UR30, 0x10, URZ                    // (step << 16) | 0
    UIMAD UR43, UR44, 0xc8, UR32                        // w_off = lm_off_own + lm_tile * 200
    UIADD3 UR35, UPT, UPT, UR35, UR6, URZ               // lm_pair += die_sms
    BRA.U xl_w14_push_tq                                // push LM TaskDesc into tq ring
    xl_w14_emit_se:
    UIADD3 UR44, UPT, UPT, UR30, 0x1, URZ               // next_step = step + 1
    UISETP.EQ.U32.AND UP0, UPT, UR44, UR0, UPT          // is_last_step?
    UMOV UR40, 0x6                                      // KIND_STEP_END
    @UP0 UMOV UR40, 0x7                                 // KIND_DONE
    UMOV UR41, URZ                                      // w1 = 0 for STEP_END / DONE
    USHF.L.U32 UR42, UR30, 0x10, URZ                    // (step << 16)
    UMOV UR43, URZ                                      // w3 = 0 for STEP_END / DONE
    UMOV UR58, 0x7                                      // -> finish step after push
    BRA.U xl_w14_push_tq                                // push STEP_END / DONE into tq ring
    xl_w14_done_step:
    UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ               // ++step
    UISETP.EQ.U32.AND UP0, UPT, UR30, UR0, UPT          // all steps completed?
    BRA.U UP0, xl_teardown                              // W14 exits cleanly to teardown
    BRA.U xl_w14_step_loop                              // advance to next decode step
    xl_w14_emit_attn:
    USHF.L.U32 UR40, UR31, 0x10, URZ                    // pack layer in hi16
    ULOP3.LUT UR40, UR40, 0x1, URZ, 0xfc, !UPT          // (layer << 16) | KIND_ATTN
    USHF.L.U32 UR44, UR55, 0x10, URZ                    // pack n_splits in hi16
    ULOP3.LUT UR41, UR57, UR44, URZ, 0xfc, !UPT         // (n_splits << 16) | hd
    USHF.L.U32 UR44, UR30, 0x10, URZ                    // pack step in hi16
    ULOP3.LUT UR42, UR56, UR44, URZ, 0xfc, !UPT         // (step << 16) | sp
    UMOV UR43, URZ                                      // w3 = 0 for KIND_ATTN
    BRA.U xl_w14_push_tq                                // push KIND_ATTN TaskDesc into tq ring
    xl_w14_emit_gemv:
    UIMAD UR39, UR34, 0x10, UR29                        // c[0x3] addr of layer_tasks[rel_idx]
    LDCU.128 UR40, c[0x3][UR39]                         // load 16B GEMV TaskDesc tuple
    USHF.L.U32 UR44, UR31, 0x10, URZ                    // pack layer in hi16
    ULOP3.LUT UR40, UR40, UR44, URZ, 0xfc, !UPT         // (layer << 16) | kind
    USHF.L.U32 UR44, UR30, 0x10, URZ                    // pack step in hi16
    ULOP3.LUT UR42, UR42, UR44, URZ, 0xfc, !UPT         // (step << 16) | flags
    UIMAD UR43, UR31, UR36, UR43                        // w_off += layer * layer_bytes_256 (GEMV only)
    xl_w14_push_tq:
    ULOP3.LUT UR44, UR19, 0x3, URZ, 0xc0, !UPT          // qslot = tq_seq & 3
    USHF.R.U32.HI UR45, URZ, 0x2, UR19                  // tq_empty lap = tq_seq >> 2
    USHF.L.U32 UR45, UR45, 0x1f, URZ                    // shift lap parity to MSB
    MOV R26, UR45                                       // tq_empty phase
    ULEA UR46, UR44, UR16, 0x3                          // &tq_full (+0xc0), &tq_empty (+0xe0)
    xl_w14_wait_te:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR46+0xe0], R26 // poll tq_empty[qslot] (+0x0e0)
    @!P0 BRA.U.ANY xl_w14_wait_te                       // spin until W0..12 frees ring slot
    ULEA UR47, UR44, UR16, 0x4                          // &tq[qslot] SMEM base (+0x400)
    MOV R28, UR40                                       // pack TaskDesc w0
    MOV R29, UR41                                       // pack TaskDesc w1
    MOV R30, UR42                                       // pack TaskDesc w2
    MOV R31, UR43                                       // pack TaskDesc w3
    @P4 STS.128 [UR47+0x400], R28                       // write 16B TaskDesc into tq[qslot]
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR46+0xc0], RZ   // signal tq_full[qslot] (+0x0c0)
    UIADD3 UR19, UPT, UPT, UR19, 0x1, URZ               // ++tq_seq
    BRA.U xl_w14_state_loop                             // return to W14 scheduler FSM

    // ---- ENGINE 5 [W15]: Parallel 4-Subphase Cluster-{1,2,4} STAS.128 Poller + Async Deferred-LN ----
    // Polls global activations via 4-wide W0..W3-pinned LDG.E.128 sentinel checks (VIMNMX3.U16x2), writes local
    // STS.128 + wakes local W12 immediately, then multicasts to cluster peers via STAS.128. On sub==0/2, Rank 0
    // (cl=1/2) or Rank 2 (cl=4, fully parallel!) reduces 100 disjoint `ln_part` pairs and broadcasts {s, neg_t}.
    //   Persistent URs: UR20=max_free_ep, UR21=max_free_lm, UR23=tot_ph(4*nl+1), UR26=cl_rank, UR27=cl_size,
    //                   UR29=w15_chunk_base, UR30=step, UR31=ph_idx, UR32=k, UR53=step&1, UR54=act_set_off,
    //                   UR55=layer, UR56=sub, UR57=k_step, UR58=k_end, UP5=(cl>1)
    xl_eng_w15:
    UMOV UR30, URZ                                      // step = 0
    UIMAD UR20, UR4, UR0, -0x4                          // max_free_ep = n_layers * n_steps - 4 (signed)
    UIADD3 UR21, UPT, UPT, UR0, -0x2, URZ               // max_free_lm = n_steps - 2 (signed)
    UISETP.EQ.U32.AND UP4, UPT, UR24, URZ, UPT          // UP4 = (side == 0)
    UMOV UR29, 0x0a00                                   // D1 w15_chunk base in c[0x3]
    @UP4 UMOV UR29, 0x0900                              // D0 w15_chunk base in c[0x3]
    ULEA UR23, UR4, 0x1, 0x2                            // tot_ph = 4 * n_layers + 1
    UISETP.GT.U32.AND UP5, UPT, UR27, 0x1, UPT          // UP5 = (cluster_size > 1)

    xl_w15_step_loop:
    ULOP3.LUT UR53, UR30, 0x1, URZ, 0xc0, !UPT          // step parity = step & 1
    UIMAD UR54, UR53, 0x2e0000, URZ                     // parity * ActSet stride (0x2e0000)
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
    UISETP.NE.U32.AND UP4, UPT, UR56, URZ, UPT          // sub != 0 skips ring-reuse handshake
    BRA.U UP4, xl_w15_pgate                             // jump to prior-phase act_full gate
    BRA.U UP0, xl_w15_lm_ring_hs                        // LM phase uses lm_free/lm_open
    UIMAD UR33, UR30, UR4, UR55                         // epoch = step * n_layers + l
    UISETP.GE.U32.AND UP4, UPT, UR33, 0x4, UPT          // epoch >= 4 required before reuse
    BRA.U !UP4, xl_w15_pgate                            // early epochs need no ring wait
    ULOP3.LUT UR34, UR33, 0x3, URZ, 0xc0, !UPT          // b = epoch & 3
    USHF.R.U32.HI UR35, URZ, 0x2, UR33                  // layer ring lap = epoch >> 2
    UIADD3 UR35, UPT, UPT, UR35, -0x1, URZ              // prior_lap
    USHF.L.U32 UR35, UR35, 0x1f, URZ                    // shift prior_lap bit to MSB
    MOV R25, UR35                                       // move expected phase to R25
    ULEA UR36, UR34, UR16, 0x3                          // &layer_free/open base
    UIADD3 UR37, UPT, UPT, UR36, 0x128, URZ             // local &layer_free[b] (mbar 37..40)
    UIADD3 UR38, UPT, UPT, UR36, 0x148, URZ             // local &layer_open[b] (mbar 41..44)
    BRA.U xl_w15_ring_wait                              // wait layer_free (R0) / open (peers)
    xl_w15_lm_ring_hs:
    UISETP.GE.U32.AND UP4, UPT, UR30, 0x2, UPT          // step >= 2 required before LM reuse
    BRA.U !UP4, xl_w15_pgate                            // steps 0..1 need no LM ring wait
    ULOP3.LUT UR34, UR30, 0x1, URZ, 0xc0, !UPT          // b_lm = step & 1
    USHF.R.U32.HI UR35, URZ, 0x1, UR30                  // LM ring lap = step >> 1
    UIADD3 UR35, UPT, UPT, UR35, -0x1, URZ              // prior_lap = lap - 1
    USHF.L.U32 UR35, UR35, 0x1f, URZ                    // shift prior_lap bit to MSB
    MOV R25, UR35                                       // move expected phase to R25
    ULEA UR36, UR34, UR16, 0x3                          // &lm_free/open base
    UIADD3 UR37, UPT, UPT, UR36, 0x168, URZ             // local &lm_free[b_lm] (mbar 45..46)
    UIADD3 UR38, UPT, UPT, UR36, 0x178, URZ             // local &lm_open[b_lm] (mbar 47..48)
    xl_w15_ring_wait:
    UISETP.EQ.U32.AND UP4, UPT, UR26, URZ, UP5          // cl>1 && rank==0
    UISETP.NE.U32.AND UP6, UPT, UR26, URZ, UP5          // cl>1 && rank!=0
    @UP6 UMOV UR37, UR38                                // non-zero ranks wait on open_mbar
    xl_w15_wait_rfree:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR37], R25      // poll free_mbar (R0) or open_mbar
    @!P0 BRA.U.ANY xl_w15_wait_rfree                    // spin until slot is safe to overwrite
    BRA.U !UP4, xl_w15_pgate                            // only R0 (cl > 1) broadcasts open
    ULOP3.LUT UR38, UR38, 0x00ffffff, URZ, 0xc0, !UPT   // Rank-0 base &open_mbar
    UMOV UR13, 0x1                                      // first peer rank = 1
    xl_w15_open_bcast:
    USHF.L.U32 UR12, UR13, 0x18, URZ                    // peer_rank << 24
    UIADD3 UR12, UPT, UPT, UR38, UR12, URZ              // peer &open_mbar
    @P4 SYNCS.ARRIVE.TRANS64.RED.A1T0 RZ, [UR12], RZ    // wake peer rank open_mbar
    UIADD3 UR13, UPT, UPT, UR13, 0x1, URZ               // peer_rank++
    UISETP.LT.U32.AND UP4, UPT, UR13, UR27, UPT         // peer_rank < cluster_size?
    BRA.U UP4, xl_w15_open_bcast                        // loop remaining cluster peers

    // 1. Prior-phase local act_full gate ONCE per subphase (skip ph_idx == 0).
    xl_w15_pgate:
    UISETP.EQ.U32.AND UP4, UPT, UR31, URZ, UPT          // ph_idx == 0 has no prior phase
    BRA.U UP4, xl_w15_skip_pgate                        // skip pgate on step 0 layer 0 QKV
    UIMAD UR33, UR30, UR4, UR55                         // cur_ep = step * n_layers + l
    UISETP.EQ.U32.AND UP4, UPT, UR56, URZ, UPT          // sub==0 (incl. LM)?
    @UP4 UIADD3 UR33, UPT, UPT, UR33, -0x1, URZ         // prev_ep (exact for LM too!)
    ULOP3.LUT UR34, UR33, 0x3, URZ, 0xc0, !UPT          // g_slot
    USHF.R.U32.HI UR35, URZ, 0x2, UR33                  // lap = prev_ep >> 2
    USHF.L.U32 UR35, UR35, 0x1f, URZ                    // shift lap parity to MSB
    MOV R25, UR35                                       // move expected phase to R25
    UMOV UR36, 0x8                                      // sub==0: wait prev_ep DOWN_B1 (cid=8)
    @UP1 UMOV UR36, UR24                                // sub==1 (O): wait cur_ep local QKV (cid=side)
    @UP2 UMOV UR36, 0x2                                 // sub==2 (FC): wait cur_ep O (cid=2)
    @UP3 UIADD3 UR36, UPT, UPT, UR24, 0x3, URZ          // sub==3 (DOWN): wait cur_ep local FC (3+side)
    UIMAD UR34, UR34, 0x48, UR16                        // &act_full[g_slot] base
    UIADD3 UR34, UPT, UPT, UR34, 0x188, URZ             // offset to act_full mbar array (+0x188)
    ULEA UR34, UR36, UR34, 0x3                          // &act_full[g_slot][cid]
    xl_w15_wait_pgate:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR34], R25      // poll prior-phase local act_full
    @!P0 BRA.U.ANY xl_w15_wait_pgate                    // spin until prior phase arrived
    xl_w15_skip_pgate:

    // 2. Setup parallel chunk loop bounds: k_start (UR32), k_step (UR57), k_end (UR58).
    UMOV UR32, URZ                                      // default k_start = 0 (cl==1 or cl==2 O)
    UMOV UR57, 0x1                                      // default k_step = 1
    UMOV UR58, 0x2                                      // default k_end = 2 (QKV/FC/LM)
    @UP1 UMOV UR58, 0x1                                 // O: 1 chunk (cid=2)
    @UP3 UMOV UR58, 0x4                                 // DOWN: 4 chunks (cids 5..8)
    UISETP.NE.U32.AND UP4, UPT, UR56, 0x1, UP5          // cl>1 && !O (both cl=2 & cl=4 poll O independently!)
    @UP4 UMOV UR32, UR26                                // Rank r polls chunks r, r+cl, ...
    @UP4 UMOV UR57, UR27                                // k_step = cluster_size (strided poll)
    UISETP.GE.U32.AND UP6, UPT, UR32, UR58, UPT         // Extra ranks (e.g. R2/R3 on QKV/FC/LM, R1..3 on cl4 O)
    BRA.U UP6, xl_w15_after_chunks                      // extra cluster rank has 0 chunks

    xl_w15_chunk_loop:
    // Map (sub, k, cl, side) -> cid (UR37); local-first on BOTH cl=1 and cl=2!
    ULOP3.LUT UR37, UR32, UR24, URZ, 0x3c, !UPT         // k ^ side (Rank 0 polls LOCAL K first!)
    @UP1 UMOV UR37, 0x2                                 // O: cid=2
    @UP2 UIADD3 UR37, UPT, UPT, UR37, 0x3, URZ          // FC: 3 + ...
    @UP3 UIADD3 UR37, UPT, UPT, UR32, 0x5, URZ          // DOWN: 5 + k
    // Load w15_chunk[side][cid] = {src_rel, dst_smem_off, count_u128, tgate_k_add}
    UIMAD UR39, UR37, 0x10, UR29                        // w15_chunk[side][cid] byte offset
    LDCU.128 UR44, c[0x3][UR39]                         // load {src_rel,dst_off,cnt_u128,k_add}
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
    BRA.U UP0, xl_w15_cfg_lm                            // LM uses lm_ring[step&1] config
    UIMAD UR33, UR30, UR4, UR55                         // epoch = step * n_layers + layer
    ULOP3.LUT UR34, UR33, 0x3, URZ, 0xc0, !UPT          // b_layer = epoch & 3
    USHF.L.U32 UR35, UR34, 0xe, URZ                     // b_layer * 16 KiB slot stride
    UIADD3 UR35, UPT, UPT, UR35, 0x1000, URZ            // layer_ring[b_layer]
    UIADD3 UR40, UPT, UPT, UR45, UR35, URZ              // dst_off + slot offset
    UIADD3 UR40, UPT, UPT, UR16, UR40, URZ              // local dst_base
    UIMAD UR41, UR34, 0x48, UR16                        // &act_full[b_layer] base
    UIADD3 UR41, UPT, UPT, UR41, 0x188, URZ             // offset to act_full mbar array (+0x188)
    ULEA UR41, UR37, UR41, 0x3                          // local &act_full[b][cid]
    BRA.U xl_w15_cfg_done                               // jump to sentinel poll & multicast

    xl_w15_cfg_lm:
    ULOP3.LUT UR34, UR30, 0x1, URZ, 0xc0, !UPT          // b_lm = step & 1
    USHF.L.U32 UR35, UR34, 0xc, URZ                     // b_lm * 4 KiB slot stride
    UIADD3 UR35, UPT, UPT, UR35, 0x11000, URZ           // lm_ring[b_lm]
    UIADD3 UR40, UPT, UPT, UR45, UR35, URZ              // dst_off + lm slot offset
    UIADD3 UR40, UPT, UPT, UR16, UR40, URZ              // local lm_ring dst_base
    USHF.L.U32 UR41, UR34, 0x4, URZ                     // b_lm * 16 B mbar stride
    UIADD3 UR41, UPT, UPT, UR41, UR16, URZ              // add SMEM base UR16
    UIADD3 UR41, UPT, UPT, UR41, 0x2a8, URZ             // offset to act_lm_full (+0x2a8)
    ULEA UR41, UR37, UR41, 0x3                          // local &act_lm_full[b_lm][cid]

    xl_w15_cfg_done:
    // 4. Single-pass 4-wide W0..W3-pinned LDG.E.128 sentinel poll + STS.128 + local act_full + STAS.128!
    // cl>1 O skips peer STAS.128 (all ranks poll cid=2 independently); QKV/FC/DOWN/LM broadcast!
    UPLOP3.LUT UP6, UPT, UP5, UP1, UPT, 0x30, 0x0       // cl > 1 && !is_O
    BRA.U !UP6, xl_w15_cl1_no_tx                        // cl==1 or O skips peer tx expect
    USHF.L.U32 UR38, UR46, 0x4, URZ                     // tx_bytes = count_u128 << 4
    ULOP3.LUT UR12, UR41, 0x00ffffff, URZ, 0xc0, !UPT   // Rank-0 base &act_full
    MOV R25, UR38                                       // move tx_bytes to R25
    UMOV UR13, URZ                                      // peer_rank = 0
    xl_w15_tx_bcast:
    UISETP.EQ.U32.AND UP4, UPT, UR13, UR26, UPT         // skip self
    BRA.U UP4, xl_w15_tx_next                           // skip self rank
    USHF.L.U32 UR39, UR13, 0x18, URZ                    // peer_rank << 24 cluster SMEM bit
    UIADD3 UR39, UPT, UPT, UR12, UR39, URZ              // peer &act_full
    MOV R41, UR39                                       // move peer &act_full to R41
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R41+URZ], R25     // pre-register expected STAS bytes
    xl_w15_tx_next:
    UIADD3 UR13, UPT, UPT, UR13, 0x1, URZ               // peer_rank++
    UISETP.LT.U32.AND UP4, UPT, UR13, UR27, UPT         // peer_rank < cluster_size?
    BRA.U UP4, xl_w15_tx_bcast                          // loop all cluster peer ranks
    xl_w15_cl1_no_tx:
    MOV R26, R17                                        // lane_k = lane
    SHF.L.U32 R22, R26, 0x4, RZ                         // lane * 16 B
    IADD3 R24, R22, UR47, RZ                            // R24 = src_off + lane*16
    IADD3 R27, R22, UR40, RZ                            // R27 = local smem_dst
    IADD3 R28, R26, 0x20, RZ                            // vec1 u128 index (lane + 32)
    IADD3 R29, R26, 0x40, RZ                            // vec2 u128 index (lane + 64)
    IADD3 R30, R26, 0x60, RZ                            // vec3 u128 index (lane + 96)
    ISETP.LT.U32.AND P0, PT, R26, UR46, PT              // P0 = vec0 in bounds (< count_u128)
    ISETP.LT.U32.AND P1, PT, R28, UR46, PT              // P1 = vec1 in bounds
    ISETP.LT.U32.AND P2, PT, R29, UR46, PT              // P2 = vec2 in bounds
    ISETP.LT.U32.AND P3, PT, R30, UR46, PT              // P3 = vec3 in bounds
    xl_w15_poll_4vec:
    @P0 LDG.E.128.STRONG.GPU R48, [R24.U32+UR10] {S4 W0 R- B0,1,2,3,4,5} // poll vec0 128b (W0, +0x000)
    @P1 LDG.E.128.STRONG.GPU R52, [R24.U32+UR10+0x200] {S4 W1 R- B-} // poll vec1 128b (W1, +0x200)
    @P2 LDG.E.128.STRONG.GPU R56, [R24.U32+UR10+0x400] {S4 W2 R- B-} // poll vec2 128b (W2, +0x400)
    @P3 LDG.E.128.STRONG.GPU R60, [R24.U32+UR10+0x600] {S1 W3 R- B-} // poll vec3 128b (W3, +0x600)
    VIMNMX3.U16x2 R32, R48, R49, R50, PT                // min u16x2 of vec0 words 0..2
    VIMNMX3.U16x2 R33, R52, R53, R54, PT                // min u16x2 of vec1 words 0..2
    VIMNMX3.U16x2 R34, R56, R57, R58, PT                // min u16x2 of vec2 words 0..2
    VIMNMX3.U16x2 R35, R60, R61, R62, PT                // min u16x2 of vec3 words 0..2
    VIMNMX3.U16x2 R32, R32, 0x10001, R51, PT            // min vs 0x00010001 & word3 (0 iff +0)
    VIMNMX3.U16x2 R33, R33, 0x10001, R55, PT            // min vs 0x00010001 & word3 (0 iff +0)
    VIMNMX3.U16x2 R34, R34, 0x10001, R59, PT            // min vs 0x00010001 & word3 (0 iff +0)
    VIMNMX3.U16x2 R35, R35, 0x10001, R63, PT            // min vs 0x00010001 & word3 (0 iff +0)
    ISETP.NE.U32.AND P0, PT, R32, 0x10001, P0           // P0 = vec0 has unwritten +0.0 BF16
    ISETP.NE.U32.AND P1, PT, R33, 0x10001, P1           // P1 = vec1 has unwritten +0.0 BF16
    ISETP.NE.U32.AND P2, PT, R34, 0x10001, P2           // P2 = vec2 has unwritten +0.0 BF16
    ISETP.NE.U32.AND P3, PT, R35, 0x10001, P3           // P3 = vec3 has unwritten +0.0 BF16
    PLOP3.LUT P6, PT, P0, P1, P2, 0xfe, 0x0             // OR fail predicates P0|P1|P2
    PLOP3.LUT P6, PT, P6, P3, PT, 0xfc, 0x0             // P6 = any vec0..3 still unwritten
    @P6 BRA.U.ANY xl_w15_poll_4vec_backoff              // backoff & retry if any +0.0 seen
    IADD3 R28, R26, 0x20, RZ                            // restore vec1 idx (lane + 32)
    IADD3 R29, R26, 0x40, RZ                            // restore vec2 idx (lane + 64)
    IADD3 R30, R26, 0x60, RZ                            // restore vec3 idx (lane + 96)
    ISETP.LT.U32.AND P0, PT, R26, UR46, PT              // restore P0 = vec0 in bounds
    ISETP.LT.U32.AND P1, PT, R28, UR46, PT              // restore P1 = vec1 in bounds
    ISETP.LT.U32.AND P2, PT, R29, UR46, PT              // restore P2 = vec2 in bounds
    ISETP.LT.U32.AND P3, PT, R30, UR46, PT              // restore P3 = vec3 in bounds
    @P0 STS.128 [R27], R48                              // write vec0 to local SMEM ring
    @P1 STS.128 [R27+0x200], R52                        // write vec1 to local SMEM ring
    @P2 STS.128 [R27+0x400], R56                        // write vec2 to local SMEM ring
    @P3 STS.128 [R27+0x600], R60                        // write vec3 to local SMEM ring
    FENCE.VIEW.ASYNC.S                                  // order STS.128 before act_full arrive
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR41], RZ        // Wake local W12 BEFORE peer STAS.128!
    BRA.U !UP6, xl_w15_skip_stas                        // skip STAS.128 for cl==1 or O
    LOP3.LUT R42, R27, 0x00ffffff, RZ, 0xc0, !PT        // Rank-0 base smem_dst
    ULOP3.LUT UR12, UR41, 0x00ffffff, URZ, 0xc0, !UPT   // Rank-0 base &act_full (keep R41 valid!)
    UMOV UR13, URZ                                      // peer_rank = 0
    xl_w15_stas_bcast:
    UISETP.EQ.U32.AND UP4, UPT, UR13, UR26, UPT         // skip self
    BRA.U UP4, xl_w15_stas_next                         // skip self rank
    USHF.L.U32 UR39, UR13, 0x18, URZ                    // peer_rank << 24 cluster SMEM bit
    MOV R40, UR39                                       // move cluster bit to R40
    IADD3 R40, R42, R40, RZ                             // peer smem_dst
    UIADD3 UR39, UPT, UPT, UR12, UR39, URZ              // peer &act_full addr
    MOV R41, UR39                                       // peer &act_full
    @P0 STAS.128 [R40.64], R48                          // multicast vec0 to peer SMEM ring
    @P1 STAS.128 [R40.64+0x200], R52                    // multicast vec1 to peer SMEM ring
    @P2 STAS.128 [R40.64+0x400], R56                    // multicast vec2 to peer SMEM ring
    @P3 STAS.128 [R40.64+0x600], R60                    // multicast vec3 to peer SMEM ring
    xl_w15_stas_next:
    UIADD3 UR13, UPT, UPT, UR13, 0x1, URZ               // peer_rank++
    UISETP.LT.U32.AND UP4, UPT, UR13, UR27, UPT         // peer_rank < cluster_size?
    BRA.U UP4, xl_w15_stas_bcast                        // loop all cluster peer ranks
    xl_w15_skip_stas:
    UIADD3 UR32, UPT, UPT, UR32, UR57, URZ              // k += k_step
    UISETP.LT.U32.AND UP6, UPT, UR32, UR58, UPT         // k < k_end?
    BRA.U UP6, xl_w15_chunk_loop                        // loop next assigned chunk
    xl_w15_after_chunks:


    // ---- W15 Section 5: Deferred-LN 1-Pass FP32 Scalar Reduction {s=inv_std, neg_t=-mu*s} ----
    // Runs on sub==0 (QKV/LM) and sub==2 (FC). On cl=4, ONLY Rank 2 executes this in parallel with Ranks 0/1!
    ULOP3.LUT UP6, URZ, UR56, 0x1, URZ, 0xc0, !UPT      // sub & 1 != 0 (O or DOWN)?
    BRA.U UP6, xl_w15_after_ln_st                       // skip Deferred-LN on O and DOWN
    UISETP.EQ.U32.AND UP6, UPT, UR27, 0x4, UPT          // cl==4: ONLY Rank 2 reduces ln_part (at t=0!)
    UMOV UR36, URZ                                      // expected ln_rank: 0 for cl==1/2
    @UP6 UMOV UR36, 0x2                                 // expected ln_rank: 2 for cl==4
    UISETP.NE.U32.AND UP6, UPT, UR26, UR36, UPT         // rank != expected_ln_rank -> skip!
    BRA.U UP6, xl_w15_after_ln_st                       // non-owner rank skips ln_part reduce
    USHF.L.U32 UR48, UR55, 0x1, URZ                     // ln_idx = 2*l (or 2*nl when is_lm!)
    @UP2 UIADD3 UR48, UPT, UPT, UR48, 0x1, URZ          // FC: 2*l + 1
    // Poll 100 disjoint non-atomic ln_part[ln_idx][0..99] (50 u128s = 800 B)
    ULEA UR49, UR48, UR54, 0xa                          // ln_part[ln_idx] base offset
    UIADD3 UR49, UPT, UPT, UR49, 0x1000, URZ            // ln_part[ln_idx]
    SHF.L.U32 R22, R17, 0x4, RZ                         // lane * 16 B
    IADD3 R22, R22, UR49, RZ                            // lane byte offset into ln_part
    ISETP.LT.U32.AND P1, PT, R17, 0x12, PT              // tail 18 u128s (pairs 64..99)
    xl_w15_poll_lnp:
    LDG.E.128.STRONG.GPU R48, [R22.U32+UR10] {S4 W0 R- B0,1,2,3,4,5} // poll ln_part[0..63] (W0, 128b)
    @P1 LDG.E.128.STRONG.GPU R52, [R22.U32+UR10+0x200] {S1 W1 R- B-} // poll ln_part[64..99] (W1, lanes 0..17)
    VIMNMX3.U32 R26, R48, R49, R50, PT                  // min u32 of vec0 words 0..2
    VIMNMX3.U32 R26, R26, R51, R51, PT                  // min u32 with word 3 (0 iff unwritten)
    ISETP.EQ.U32.AND P0, PT, R26, RZ, PT                // P0 = vec0 has zero sentinel
    @P1 VIMNMX3.U32 R27, R52, R53, R54, PT              // min u32 of vec1 words 0..2
    @P1 VIMNMX3.U32 R27, R27, R55, R55, PT              // min u32 with word 3 (0 iff unwritten)
    @P1 ISETP.EQ.U32.OR P0, PT, R27, RZ, P0             // P0 |= vec1 has zero sentinel
    @P0 BRA.U.ANY xl_w15_poll_lnp                       // tight spin until all 100 pairs arrive
    FADD.FTZ R46, R48, R50                              // s1 += pair_a.s1 + pair_b.s1
    FADD.FTZ R47, R49, R51                              // s2 += pair_a.s2 + pair_b.s2
    @P1 FADD.FTZ R46, R46, R52                          // tail s1 += pair_c.s1
    @P1 FADD.FTZ R46, R46, R54                          // tail s1 += pair_d.s1
    @P1 FADD.FTZ R47, R47, R53                          // tail s2 += pair_c.s2
    @P1 FADD.FTZ R47, R47, R55                          // tail s2 += pair_d.s2
    SHFL.BFLY PT, R32, R46, 0x10, 0x1f                  // butterfly s1 xor 16
    SHFL.BFLY PT, R33, R47, 0x10, 0x1f                  // butterfly s2 xor 16
    FADD.FTZ R46, R46, R32                              // accumulate s1
    FADD.FTZ R47, R47, R33                              // accumulate s2
    SHFL.BFLY PT, R32, R46, 0x8, 0x1f                   // butterfly s1 xor 8
    SHFL.BFLY PT, R33, R47, 0x8, 0x1f                   // butterfly s2 xor 8
    FADD.FTZ R46, R46, R32                              // accumulate s1
    FADD.FTZ R47, R47, R33                              // accumulate s2
    SHFL.BFLY PT, R32, R46, 0x4, 0x1f                   // butterfly s1 xor 4
    SHFL.BFLY PT, R33, R47, 0x4, 0x1f                   // butterfly s2 xor 4
    FADD.FTZ R46, R46, R32                              // accumulate s1
    FADD.FTZ R47, R47, R33                              // accumulate s2
    SHFL.BFLY PT, R32, R46, 0x2, 0x1f                   // butterfly s1 xor 2
    SHFL.BFLY PT, R33, R47, 0x2, 0x1f                   // butterfly s2 xor 2
    FADD.FTZ R46, R46, R32                              // accumulate s1
    FADD.FTZ R47, R47, R33                              // accumulate s2
    SHFL.BFLY PT, R32, R46, 0x1, 0x1f                   // butterfly s1 xor 1
    SHFL.BFLY PT, R33, R47, 0x1, 0x1f                   // butterfly s2 xor 1
    FADD.FTZ R46, R46, R32                              // total s1 = sum(x) across 1600 elems
    FADD.FTZ R47, R47, R33                              // total s2 = sum(x^2) across 1600 elems
    LDCU.64 UR36, c[0x3][0x870]                         // {1/1600, 1e-5}
    FMUL.FTZ R44, R46, UR36                             // mu
    FMUL.FTZ R45, R47, UR36                             // mean_sq
    FFMA.FTZ R45, -R44, R44, R45                        // var = mean_sq - mu^2
    FMNMX R45, R45, RZ, !PT                             // max(var, 0.0f)
    FADD.FTZ R45, R45, UR37                             // var + 1e-5f
    MUFU.RSQ R46, R45                                   // R46 = s = inv_std
    FMUL.FTZ R47, -R44, R46                             // R47 = neg_t = -mu * inv_std
    // Store {s, neg_t} -> ln_st_smem[slot_idx] (+0xb80) & signal ln_st_ready[slot_idx] (mbar 89..98, +0x2c8)
    UIMAD UR33, UR30, UR4, UR55                         // epoch = step * n_layers + layer
    ULOP3.LUT UR34, UR33, 0x3, URZ, 0xc0, !UPT          // b_layer = epoch & 3
    USHF.L.U32 UR34, UR34, 0x1, URZ                     // b_layer * 2
    @UP2 UIADD3 UR34, UPT, UPT, UR34, 0x1, URZ          // layer: b*2 + (FC ? 1 : 0)
    @UP0 ULOP3.LUT UR34, UR30, 0x1, URZ, 0xc0, !UPT     // LM: b_lm = step & 1
    @UP0 UIADD3 UR34, UPT, UPT, UR34, 0x8, URZ          // LM: 8 + (step & 1)
    ULEA UR35, UR34, UR16, 0x3                          // &ln_st_smem/ready slot base
    @P4 STS.64 [UR35+0xb80], R46                        // store {s, neg_t} in local SMEM +0xb80
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR35+0x2c8], RZ  // ln_st_ready[0..9] (mbar 89..98)
    BRA.U !UP5, xl_w15_after_ln_st                      // cl==1 skips peer ln_st broadcast
    UIADD3 UR36, UPT, UPT, UR35, 0xb80, URZ             // local &ln_st_smem[slot_idx]
    UIADD3 UR37, UPT, UPT, UR35, 0x2c8, URZ             // local &ln_st_ready[slot_idx]
    ULOP3.LUT UR36, UR36, 0x00ffffff, URZ, 0xc0, !UPT   // Rank-0 base &ln_st_smem[slot_idx]
    ULOP3.LUT UR37, UR37, 0x00ffffff, URZ, 0xc0, !UPT   // Rank-0 base &ln_st_ready[slot_idx]
    MOV R29, 0x8                                        // expect_tx = 8 B ({s, neg_t})
    UMOV UR13, URZ                                      // peer_rank = 0
    xl_w15_ln_bcast:
    UISETP.EQ.U32.AND UP4, UPT, UR13, UR26, UPT         // skip self
    BRA.U UP4, xl_w15_ln_next                           // skip self rank
    USHF.L.U32 UR39, UR13, 0x18, URZ                    // peer_rank << 24 cluster SMEM bit
    UIADD3 UR12, UPT, UPT, UR36, UR39, URZ              // peer &ln_st_smem[slot_idx]
    MOV R80, UR12                                       // peer &ln_st_smem[slot_idx]
    UIADD3 UR12, UPT, UPT, UR37, UR39, URZ              // peer &ln_st_ready[slot_idx]
    MOV R81, UR12                                       // peer &ln_st_ready[slot_idx]
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R81+URZ], R29     // pre-register 8B tx on peer ln_st_ready
    @P4 STAS.64 [R80.64], R46                           // send {s, neg_t} directly to peer rank!
    xl_w15_ln_next:
    UIADD3 UR13, UPT, UPT, UR13, 0x1, URZ               // peer_rank++
    UISETP.LT.U32.AND UP4, UPT, UR13, UR27, UPT         // peer_rank < cluster_size?
    BRA.U UP4, xl_w15_ln_bcast                          // loop all cluster peer ranks

    xl_w15_after_ln_st:

    // Rank 1 notifies Rank 0's layer_free (after sub==3) or lm_free (after is_lm) if bounded < max_free!
    BRA.U UP0, xl_w15_lm_free_notify                    // LM phase notifies Rank-0 lm_free
    UISETP.NE.U32.AND UP6, UPT, UR26, URZ, UP3          // sub==3 && rank==1
    UPLOP3.LUT UP6, UPT, UP6, UP5, UPT, 0xc0, 0x0       // && cl > 1
    UIMAD UR33, UR30, UR4, UR55                         // epoch = step * n_layers + layer
    UISETP.LT.AND UP6, UPT, UR33, UR20, UP6             // && epoch < max_free_ep
    BRA.U !UP6, xl_w15_next_ph                          // skip if not sub==3/peer/bounded
    ULOP3.LUT UR34, UR33, 0x3, URZ, 0xc0, !UPT          // b_layer = epoch & 3
    ULEA UR34, UR34, UR16, 0x3                          // &layer_free[b_layer] base
    UIADD3 UR34, UPT, UPT, UR34, 0x128, URZ             // offset to layer_free mbar (+0x128)
    ULOP3.LUT UR34, UR34, 0x00ffffff, URZ, 0xc0, !UPT   // Rank-0 &layer_free[b]
    @P4 SYNCS.ARRIVE.TRANS64.RED.A1T0 RZ, [UR34], RZ    // notify Rank-0 layer_free[b_layer]
    xl_w15_next_ph:
    UIADD3 UR31, UPT, UPT, UR31, 0x1, URZ               // ++ph_idx
    UISETP.LT.U32.AND UP6, UPT, UR31, UR23, UPT         // ph_idx < 4*nl + 1?
    BRA.U UP6, xl_w15_phase_loop                        // loop next subphase of this step

    xl_w15_lm_free_notify:
    UISETP.NE.U32.AND UP6, UPT, UR26, URZ, UP5          // cl>1 && rank!=0
    UISETP.LT.AND UP6, UPT, UR30, UR21, UP6             // cl>1 && rank!=0 && step < max_free_lm
    BRA.U !UP6, xl_w15_next_step                        // skip if not peer or out of bounds
    ULOP3.LUT UR34, UR30, 0x1, URZ, 0xc0, !UPT          // b_lm = step & 1
    ULEA UR34, UR34, UR16, 0x3                          // &lm_free[b_lm] base
    UIADD3 UR34, UPT, UPT, UR34, 0x168, URZ             // offset to lm_free mbar (+0x168)
    ULOP3.LUT UR34, UR34, 0x00ffffff, URZ, 0xc0, !UPT   // Rank-0 &lm_free[b_lm]
    @P4 SYNCS.ARRIVE.TRANS64.RED.A1T0 RZ, [UR34], RZ    // notify Rank-0 lm_free[b_lm]
    xl_w15_next_step:
    MOV R20, UR54                                       // move act_set_off to R20
    xl_w15_wait_amx:
    @P4 LDG.E.STRONG.GPU R24, [R20.U32+UR10+0x80]       // poll argmax_done (+0x1080)
    ISETP.NE.U32.AND P0, PT, R24, RZ, P4                // argmax_done != 0?
    @P0 BRA.U.ANY xl_w15_amx_ok                         // argmax complete -> mark step_zero_arr
    NANOSLEEP 0x3f                                      // backoff 63 ns while waiting for argmax
    BRA.U xl_w15_wait_amx                               // re-poll argmax_done
    xl_w15_amx_ok:
    ULOP3.LUT UR48, UR30, 0xff, URZ, 0xc0, !UPT         // step & 0xff index into step_zero_arr
    USHF.L.U32 UR48, UR48, 0x2, URZ                     // * 4 B offset
    MOV R22, UR48                                       // move byte offset to R22
    MOV R25, 0x1                                        // increment value = 1
    @P4 REDG.E.ADD.STRONG.GPU [R22.U32+UR10+0x200], R25 // credit W15 done in step_zero_arr
    UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ               // ++step
    UISETP.LT.U32.AND UP4, UPT, UR30, UR0, UPT          // step < n_steps?
    BRA.U UP4, xl_w15_step_loop                         // loop to next decode step
    BRA.U xl_teardown                                   // W15 exits cleanly to teardown
    // ---- W15 Backoff: 1-Lane Tile-0 Sentinel Poll (100x less L2 traffic while producer is quiet) ----
    xl_w15_poll_4vec_backoff:
    VOTE.ANY R33, PT, P6                                // save bitmask of lanes with ANY failing vec before P6 write
    VOTE.ANY R32, PT, P0                                // bitmask of lanes with failing vec0 (first 512 B)
    ISETP.EQ.U32.AND P6, PT, R32, 0xffffffff, PT        // ALL 32 lanes of vec0 still 0?
    @!P6 BRA.U.ANY xl_w15_poll_4vec                     // vec0 started arriving -> immediate re-poll!
    ISETP.EQ.U32.AND P6, PT, R17, RZ, PT                // Lane 0 polls vec0[0] (tile 0 — earliest to finish!)
    xl_w15_backoff_1vec:
    @P6 LDG.E.128.STRONG.GPU R32, [R24.U32+UR10]        // 1-lane poll tile 0 vec0 (128b)
    @P6 VIMNMX3.U16x2 R32, R32, R33, R34, PT            // min u16x2 of words 0..2
    @P6 VIMNMX3.U16x2 R32, R32, 0x10001, R35, PT        // min vs 0x00010001 & word3 (0 iff +0)
    @P6 ISETP.NE.U32.AND P6, PT, R32, 0x10001, P6       // still unwritten +0.0 BF16?
    @P6 BRA.U.ANY xl_w15_backoff_1vec                   // tight 1-lane spin until tile 0 writes
    BRA.U xl_w15_poll_4vec                              // tile 0 arrived -> full 4-vec poll

    // =================================================================================================================
    // ENGINE 6: [W8..11] Unified Epilogues, 4w/12w HMMA MHA, 1-Hop AR (xl_o1h), Argmax, Embed & Zeroing
    // =================================================================================================================
    // Drains FP32 accumulators from TMEM D-ring (`cols 448..511`, `LDTM.x8`), muxes diagonal j via 3x FSEL, sums
    // j=0..7 via SHFL.BFLY, and applies deferred LayerNorm `{s, neg_t}` once per output row. Dispatches:
    //   - KIND_QKV(0)  : Q-first [Q,K,V] BF16 publish (+0.0 -> -0.0 sentinel)
    //   - KIND_ATTN(1) : 4w/12w SWIZZLE_128B HMMA.16816 Split-K MHA + K/V cache writeback
    //   - KIND_O/DN(2,4): Symmetric 1-hop AR (xl_o1h) + residual + bias + gamma + early ln_part
    //   - KIND_FC(3)   : `gelu_new` via MUFU.TANH -> mlp_act BF16 publish
    //   - KIND_LM(5)   : Running warp-local argmax + final-step logits_out + overlapped ActSet[step-1] zero
    //   - STEP_END/DONE: Symmetric cross-die argmax -> immediate 4-warp embedding lookup for step+1
    //   Persistent URs: UR19=tq_seq, UR20=d_seq, UR21=last_ln_key, UR22=s, UR23=neg_t,
    //                   UR26:27={best_val,best_tok}, UR28=w011_bar_ph, UR30=w811_bar_ph,
    //                   UR31=red_slot(0..3), UR32=zeroed_step
    xl_eng_w811:
    ULOP3.LUT UR18, UR17, 0x3, URZ, 0xc0, !UPT          // q = warp & 3
    LOP3.LUT R21, R17, 0x1c, RZ, 0xc0, !PT              // mask j bits (lane & 0x1c)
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
    BRA.U xl_tq_dequeue                                 // W8..11 enter unified TaskDesc dequeue

    xl_w811_dispatch:
    UISETP.GE.U32.AND UP0, UPT, UR47, 0x5, UPT          // kind >= KIND_LM (5)?
    UISETP.LT.U32.AND UP0, UPT, UR32, UR52, UP0         // prev step ActSet not yet zeroed?
    BRA.U UP0, xl_w811_zero_prev_actset                 // overlap ActSet[step-1] zero with LM
    xl_w811_after_zero:
    ULOP3.LUT UR53, UR52, 0x1, URZ, 0xc0, !UPT          // step_parity = step & 1
    UIMAD UR54, UR53, 0x2e0000, URZ                     // step_parity * 0x2e0000 stride
    UIADD3 UR54, UPT, UPT, UR54, 0x1000, URZ            // act_set_off
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x1, UPT          // KIND_ATTN -> 4w/12w HMMA Split-K MHA!
    BRA.U UP0, xl_mha_hmma                              // dispatch KIND_ATTN to 4w/12w HMMA MHA
    UISETP.GE.U32.AND UP0, UPT, UR47, 0x6, UPT          // STEP_END / DONE
    BRA.U UP0, xl_w811_step_end                         // dispatch STEP_END / DONE
    // Drain TMEM first (no prior LDGs!) so LDTM.x8 & d_empty never wait on global memory.
    UISETP.EQ.U32.AND UP2, UPT, UR47, 0x2, UPT          // O
    UISETP.EQ.U32.AND UP3, UPT, UR47, 0x4, UPT          // DOWN
    UPLOP3.LUT UP0, UPT, UP2, UP3, UPT, 0xfc, 0x0       // is_ar = O || DOWN
    UISETP.EQ.U32.AND UP4, UPT, UR47, 0x3, UPT          // FC
    UISETP.EQ.U32.AND UP5, UPT, UR47, 0x5, UPT          // LM
    UIMAD UR33, UR49, 0x10, URZ                         // tile_idx * 16 rows
    ULEA UR33, UR18, UR33, 0x2                          // out_row_base = tile*16 + q*4
    LDCU.64 UR38, c[0x0][0x590]                         // aux ptr
    // n_sub (UR58): QKV=3 (6>>1), FC/LM=2 (4>>1), O=2 (paired 2-tile), DOWN=1
    USHF.R.U32.HI UR58, URZ, 0x1, UR50                  // default n_sub = stages >> 1
    @UP2 UMOV UR58, 0x2                                 // O: paired 2-tile -> n_sub = 2
    @UP3 UMOV UR58, 0x1                                 // DOWN: single sub-tile -> n_sub = 1
    // Hoist P6 = (!is_ar && lane < 4) & layer-invariant cgb base in UR38:39 (O/DOWN keep aux ptr!).
    UMOV UR34, URZ                                      // flag = !is_ar (QKV/FC/LM)
    @!UP0 UMOV UR34, 0x1                                // enable cgb preload when !is_ar
    ISETP.NE.U32.AND P6, PT, RZ, UR34, P5               // P6 = (!is_ar && lane < 4)
    BRA.U UP0, xl_w811_drain_tmem                       // O/DOWN skip cgb preload -> drain TMEM
    UMOV UR34, 0x474                                    // aux_offs[13] = qkv_cgb_d0
    @UP4 UMOV UR34, 0x47c                               // aux_offs[15] = fc_cgb_d0
    @UP5 UMOV UR34, 0x484                               // aux_offs[17] = lm_cgb_d0
    ULEA UR34, UR24, UR34, 0x2                          // + side * 4
    UIADD3 UR34, UPT, UPT, UR16, UR34, URZ              // SMEM addr of aux_offs[idx]
    LDS R60, [UR34]                                     // load cgb base offset from SMEM
    UISETP.EQ.U32.AND UP1, UPT, UR24, URZ, UPT          // UP1 = (side == 0)
    UMOV UR35, 0x4800                                   // D1 QKV cgb layer stride = 12*192*8
    @UP1 UMOV UR35, 0x4e00                              // D0 QKV cgb layer stride = 13*192*8
    @UP4 UMOV UR35, 0x6400                              // FC cgb layer stride = 3200*8
    @UP5 UMOV UR35, URZ                                 // LM has 1 layer -> stride 0
    UIMAD UR35, UR48, UR35, URZ                         // layer * cgb_layer_stride
    R2UR UR34, R60                                      // move cgb base offset to UR34
    UIADD3 UR35, UPT, UPT, UR34, UR35, URZ              // cgb_base + layer_stride
    UIMAD.WIDE.U32 UR38, UR35, 0x1, UR38                // UR38:39 = cgb_layer_base

    xl_w811_drain_tmem:
    IADD3 R24, R20, UR33, RZ                            // out_row = tile*16 + q*4 + (lane&3)
    SHF.L.U32 R60, R24, 0x3, RZ                         // out_row * 8 B
    IADD3 R60, P0, PT, R60, UR38, RZ                    // lo word of &cgb[out_row]
    IADD3.X R61, PT, PT, RZ, UR39, RZ, P0, !PT          // R60:61 = &cgb[out_row] (pure ALU, 0 pre-LDTM LDG!)
    @P6 LDG.E.64 R62, desc[UR42][R60.64]                // Hoist cgb LDG before d_full wait
    ULOP3.LUT UR40, UR20, 0x3, URZ, 0xc0, !UPT          // d_slot
    ULEA UR56, UR40, UR16, 0x3                          // &d_full (+0x80), &d_empty (+0xa0)
    USHF.R.U32.HI UR57, URZ, 0x2, UR20                  // d_lap
    ULEA UR40, UR40, 0x1c0, 0x4                         // d_col = 448 + d_slot * 16
    USHF.L.U32 UR57, UR57, 0x1f, URZ                    // d_full MSB phase bit
    MOV R23, UR57                                       // move expected phase bit to R23
    xl_w811_wait_df:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR56+0x80], R23 // poll d_full[d_slot] (+0x080)
    @!P0 BRA.U.ANY xl_w811_wait_df                      // spin until W12 commits D-slot
    LDTM.x8 R32, tmem[UR40]                             // drain 8 FP32 accumulator cols from TMEM
    UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ               // ++d_seq
    LOP3.LUT P0, RZ, R21, 0x1, RZ, 0xc0, !PT            // P0 = j & 1 (diagonal col mux)
    LOP3.LUT P1, RZ, R21, 0x2, RZ, 0xc0, !PT            // P1 = j & 2 (diagonal col mux)
    LOP3.LUT P2, RZ, R21, 0x4, RZ, 0xc0, !PT            // P2 = j & 4 (diagonal col mux)
    FSEL R32, R32, R33, !P0                             // select col 0 or 1
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR56+0xa0], RZ   // Release d_empty early!
    FSEL R34, R34, R35, !P0                             // select col 2 or 3
    FSEL R37, R36, R37, !P0                             // select col 4 or 5
    FSEL R39, R38, R39, !P0                             // select col 6 or 7
    FSEL R32, R37, R32, P2                              // mux {0..1} vs {4..5}
    FSEL R35, R39, R34, P2                              // mux {2..3} vs {6..7}
    FSEL R32, R32, R35, !P1                             // final diagonal element d[lane, j]
    // Overlap deferred-LN cache key check inside SHFL.BFLY shadow!
    SHFL.BFLY PT, R33, R32, 0x4, 0x1f                   // reduce j=0..7 across warp (xor 4)
    USHF.L.U32 UR40, UR48, 0x1, URZ                     // ln_idx = 2 * layer
    @UP4 UIADD3 UR40, UPT, UPT, UR40, 0x1, URZ          // ln_idx = 2*l + (FC ? 1 : 0) (LM: 2*n_layers)
    FADD.FTZ R32, R32, R33                              // accumulate xor-4 sum
    SHFL.BFLY PT, R33, R32, 0x8, 0x1f                   // reduce j=0..7 across warp (xor 8)
    ULEA UR56, UR52, UR40, 0x8                          // ln_key = (step << 8) | ln_idx
    UISETP.NE.U32.AND UP6, UPT, UR56, UR21, !UP0        // miss iff !is_ar && ln_key != last_ln_key
    FADD.FTZ R32, R32, R33                              // accumulate xor-8 sum
    SHFL.BFLY PT, R33, R32, 0x10, 0x1f                  // reduce j=0..7 across warp (xor 16)
    FADD.FTZ R32, R32, R33                              // reduced FP32 dot product in R32 (lanes 0..3)
    BRA.U UP0, xl_epi_ar_common                         // O/DOWN branch to 1-hop AR epilogue
    BRA.U UP6, xl_w811_fetch_ln_st_cold                 // deferred-LN key miss -> cold LDS fetch
    xl_w811_apply_ln_st:
    @P5 FMUL.FTZ R32, R32, UR22                         // acc * s
    @P5 FFMA.FTZ R32, R62, UR23, R32                    // + c_gamma * (-mu*s)
    @P5 FADD.FTZ R32, R32, R63                          // + c_beta
    UISETP.EQ.U32.AND UP1, UPT, UR47, URZ, UPT          // kind == KIND_QKV?
    BRA.U UP1, xl_epi_qkv                               // branch to QKV epilogue
    UISETP.EQ.U32.AND UP1, UPT, UR47, 0x3, UPT          // kind == KIND_FC?
    BRA.U UP1, xl_epi_fc                                // branch to FC gelu_new epilogue

    // ---- Epilogue 6A: LM Head (kind == 5) — Final-Step logits_out + Running Warp-Local Argmax ----
    UIMAD UR35, UR24, 0x6230, URZ                       // side * 25136
    IADD3 R24, R24, UR35, RZ                            // global token id
    ISETP.LT.U32.AND P0, PT, R24, 0xc451, P5            // < 50257 && lane < 4
    UIADD3 UR35, UPT, UPT, UR0, -0x1, URZ               // last_step = n_steps - 1
    UISETP.EQ.U32.AND UP1, UPT, UR52, UR35, UPT         // is_last_step?
    BRA.U !UP1, xl_epi_lm_no_wr                         // non-final step skips logits_out write
    LDCU.64 UR36, c[0x0][0x5b8]                         // logits_out (preserve UR38:39 aux ptr!)
    SHF.L.U32 R26, R24, 0x2, RZ                         // global_tok * 4 B
    IADD3 R26, P1, PT, R26, UR36, RZ                    // lo word of &logits_out[tok]
    IADD3.X R27, PT, PT, RZ, UR37, RZ, P1, !PT          // hi word of &logits_out[tok]
    @P0 STG.E.STRONG.GPU [R26.64], R32                  // write final-step FP32 logit (<50257)
    xl_epi_lm_no_wr:
    LDCU UR35, c[0x3][0x860]                            // -1e30f
    @!P0 MOV R32, 0xff800000                            // mask padded/inactive lanes to -inf
    SHFL.BFLY PT, R34, R32, 0x2, 0x1f                   // swap logit with lane ^ 2
    SHFL.BFLY PT, R35, R24, 0x2, 0x1f                   // swap tok_id with lane ^ 2
    ISETP.LT.U32.AND P1, PT, R35, 0xc451, PT            // partner tok_id < 50257?
    ISETP.LT.U32.AND P2, PT, R35, R24, P1               // tie-break: prefer smaller tok_id
    FSETP.EQ.FTZ.AND P2, PT, R34, R32, P2               // val == partner && smaller tok_id
    FSETP.GT.FTZ.OR  P2, PT, R34, R32, P2               // or partner val strictly greater
    @!P0 ISETP.EQ.U32.AND P2, PT, RZ, RZ, P1            // invalid self yields to valid partner
    FSEL R32, R34, R32, P2                              // keep winning logit (xor 2)
    SEL  R24, R35, R24, P2                              // keep winning tok_id (xor 2)
    PLOP3.LUT P0, PT, P0, P1, PT, 0xfc, 0x0             // valid = self_valid || partner_valid
    SHFL.BFLY PT, R34, R32, 0x1, 0x1f                   // swap logit with lane ^ 1
    SHFL.BFLY PT, R35, R24, 0x1, 0x1f                   // swap tok_id with lane ^ 1
    ISETP.LT.U32.AND P1, PT, R35, 0xc451, PT            // partner tok_id < 50257?
    ISETP.LT.U32.AND P2, PT, R35, R24, P1               // tie-break: prefer smaller tok_id
    FSETP.EQ.FTZ.AND P2, PT, R34, R32, P2               // val == partner && smaller tok_id
    FSETP.GT.FTZ.OR  P2, PT, R34, R32, P2               // or partner val strictly greater
    @!P0 ISETP.EQ.U32.AND P2, PT, RZ, RZ, P1            // invalid self yields to valid partner
    FSEL R32, R34, R32, P2                              // keep winning logit (xor 1)
    SEL  R24, R35, R24, P2                              // keep winning tok_id (xor 1)
    PLOP3.LUT P0, PT, P0, P1, PT, 0xfc, 0x0             // valid = self_valid || partner_valid
    MOV R36, UR26                                       // load running best_val (UR26)
    MOV R37, UR27                                       // load running best_tok (UR27)
    ISETP.LT.U32.AND P2, PT, R24, R37, P0               // tie-break tile winner vs running best
    FSETP.EQ.FTZ.AND P2, PT, R32, R36, P2               // equal val && smaller tok_id
    FSETP.GT.FTZ.OR  P2, PT, R32, R36, P2               // or tile winner val strictly greater
    FSEL R36, R32, R36, P2                              // update best_val
    SEL  R37, R24, R37, P2                              // update best_tok
    @P4 R2UR UR26, R36                                  // store winning best_val to UR26
    @P4 R2UR UR27, R37                                  // store winning best_tok to UR27
    xl_w811_sub_next:
    UIADD3 UR58, UPT, UPT, UR58, -0x1, URZ              // decrement remaining sub-tiles
    UISETP.NE.U32.AND UP6, UPT, UR58, URZ, UPT          // preserve UP0/UP2/UP3/UP4/UP5!
    @UP6 UIADD3 UR33, UPT, UPT, UR33, 0x10, URZ         // next 16-row tile in pair (O/LM)
    @UP6 UIADD3 UR49, UPT, UPT, UR49, 0x1, URZ          // advance tile_idx for O_local / ln_part!
    BRA.U UP6, xl_w811_drain_tmem                       // more sub-tiles in pair -> drain next
    BRA.U xl_tq_dequeue                                 // task done -> dequeue next TaskDesc

    // ---- Cold Deferred-LN Cache Miss (~5% of tasks): Wait ln_st_ready[slot_idx], LDS.64 -> UR22:23 ----
    xl_w811_fetch_ln_st_cold:
    UMOV UR21, UR56                                     // record new cached last_ln_key
    UIMAD UR35, UR52, UR4, UR48                         // epoch = step * n_layers + ln_idx
    ULOP3.LUT UR36, UR35, 0x3, URZ, 0xc0, !UPT          // b_layer = epoch & 3
    USHF.L.U32 UR36, UR36, 0x1, URZ                     // slot_idx = b_layer * 2
    @UP4 UIADD3 UR36, UPT, UPT, UR36, 0x1, URZ          // FC uses odd slot (b_layer*2 + 1)
    USHF.R.U32.HI UR37, URZ, 0x2, UR35                  // lap = epoch >> 2
    @UP5 ULOP3.LUT UR36, UR52, 0x1, URZ, 0xc0, !UPT     // LM: slot_idx = step & 1
    @UP5 UIADD3 UR36, UPT, UPT, UR36, 0x8, URZ          // LM: slot_idx = 8 + (step & 1)
    @UP5 USHF.R.U32.HI UR37, URZ, 0x1, UR52             // LM: lap = step >> 1
    USHF.L.U32 UR37, UR37, 0x1f, URZ                    // shift lap parity to MSB
    MOV R25, UR37                                       // move expected phase bit to R25
    ULEA UR36, UR36, UR16, 0x3                          // &ln_st_smem/ready slot base
    xl_w811_wait_ln_st:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR36+0x2c8], R25 // poll ln_st_ready[slot_idx] (+0x2c8)
    @!P0 BRA.U.ANY xl_w811_wait_ln_st                   // spin until W15 publishes {s, neg_t}
    LDS.64 R34, [UR36+0xb80]                            // load {s, neg_t} from SMEM +0xb80
    R2UR UR22, R34                                      // cache s = inv_std in UR22
    R2UR UR23, R35                                      // cache neg_t = -mu*s in UR23
    BRA.U xl_w811_apply_ln_st                           // resume epilogue scaling

    // ---- Epilogue 6B: QKV (kind == 0) — Q-First [Q,K,V] BF16 Sentinel Publish ----
    xl_epi_qkv:
    SHFL.DOWN PT, R33, R32, 0x1, 0x1f                   // gather odd row F32 to even lane
    F2FP.BF16.F32.PACK_AB R36, R33, R32                 // pack pair of F32 -> BF16x2
    HSET2.BF16_V2.EQ.AND R23, R36, RZ.H0_H0, PT         // detect exact +0.0 BF16 lanes
    LOP3.LUT R36, R36, 0x80008000, R23, 0xf8, !PT       // canonicalize +0.0 -> -0.0 (0x8000)
    SHFL.DOWN PT, R37, R36, 0x2, 0x1f                   // gather upper BF16x2 from lane ^ 2
    UIMAD UR35, UR48, 0x2000, UR54                      // qkv_out[layer] offset in ActSet
    UIADD3 UR35, UPT, UPT, UR35, 0x13e000, URZ          // add qkv_out base (+0x13e000)
    USHF.L.U32 UR36, UR33, 0x1, URZ                     // Q-first [Q,K,V]: exact byte offset = out_row_base * 2!
    UIADD3 UR35, UPT, UPT, UR35, UR36, URZ              // add row byte offset
    MOV R30, UR35                                       // move ActSet offset to R30
    IADD3 R30, P0, PT, R30, UR10, RZ                    // lo word of &qkv_out[l][row]
    IADD3.X R31, PT, PT, RZ, UR11, RZ, P0, !PT          // hi word of &qkv_out[l][row]
    @P4 STG.E.64.STRONG.GPU desc[UR42][R30.64], R36     // lane 0 writes 4 BF16s (L2::evict_last)
    BRA.U xl_w811_sub_next                              // advance sub-tile / next task

    // =================================================================================================================
    // Epilogue 6C: Unified 4w/12w SWIZZLE_128B HMMA.16816 Split-K MHA (KIND_ATTN == 1)
    // =================================================================================================================
    // 6-slot double-buffered 3-team ring (`attn_smem[0..5]`, 96 KiB SWIZZLE_128B): T2(W8..11)->0,3; T0(W0..3)->1,4;
    // T1(W4..7)->2,5. Pre-issues K/V 2D TMA loads before polling Q; overlaps V LDSMs with Q.K HMMA & online
    // softmax. On sp==0, merges Split-K partials (self-zeroing for ep+2), folds (K_cur, V_cur), publishes
    // `attn_out`, and persists K_cur/V_cur to KV cache.
    //   TaskDesc: UR48=layer, UR49=hd, UR50=n_splits, UR51=sp, UR52=step, UR54=act_set_off (W8..11 only).
    //   Preserves UR0..11, UR16..27 (W0..7 saves UR26:27), UR29, UR31..32, UR42..45, R16..21, P3..P5.
    xl_mha_hmma:
    UMOV UR33, UR48                                     // UR33 = layer
    UMOV UR34, UR49                                     // UR34 = hd
    UMOV UR35, UR52                                     // UR35 = step
    UMOV UR61, UR51                                     // UR61 = sp (0..n_splits-1)
    UMOV UR39, UR54                                     // UR39 = act_set_off (W8..11 only)
    LDCU UR58, c[0x0][0x5dc]                            // pos
    UIADD3 UR58, UPT, UPT, UR58, UR35, URZ              // UR58 = cur_pos = total_past = pos + step
    UISETP.EQ.U32.AND UP0, UPT, UR58, URZ, UPT          // cur_pos == 0 -> skip past TMA/HMMA!
    BRA.U UP0, xl_mha_pos0_fast                         // cur_pos == 0 -> fast V_cur-only path
    UIADD3 UR46, UPT, UPT, UR58, -0x1, URZ              // past_m1 = cur_pos - 1 (>= 0)
    USHF.R.U32.HI UR46, URZ, 0x6, UR46                  // tc_m1 = past_m1 >> 6 (0..15)
    UIADD3 UR47, UPT, UPT, UR46, 0x1, URZ               // tc = tc_m1 + 1 (1..16)
    USHF.L.U32 UR46, UR46, 0x1, URZ                     // tc_m1 * 2 (u16 LUT byte offset)
    LDCU.U16 UR46, c[0x3][UR46+0x08d0]                  // (cps << 8) | n_splits
    ULOP3.LUT UR13, UR46, 0xff, URZ, 0xc0, !UPT         // UR13 = n_splits (1..3)
    USHF.R.U32.HI UR46, URZ, 0x8, UR46                  // cps (1..4)
    UIADD3 UR48, UPT, UPT, UR13, -0x1, -UR61            // rev_sp = n_splits - 1 - sp
    UIMAD UR60, UR48, UR46, URZ                         // UR60 = ch_start = rev_sp * cps
    UIADD3 UR15, UPT, UPT, UR47, -UR60, URZ             // rem_ch = tc - ch_start (>= 1)
    UISETP.LT.U32.AND UP0, UPT, UR15, UR46, UPT         // rem_ch < cps?
    USEL UR15, UR15, UR46, UP0                          // UR15 = n_ch = min(rem_ch, cps) (1..4)
    UISETP.GE.U32.AND UP5, UPT, UR15, 0x2, UPT          // UP5 = 12-warp mode (n_ch >= 2)
    UISETP.LT.U32.AND UP6, UPT, UR17, 0x8, UPT          // UP6 = (warp < 8) (W0..7 helper)
    // Team id: W0..3->0, W4..7->1, W8..11->2; w_idx: W8..11->q (0..3), W0..7->4+warp (4..11).
    UMOV UR38, 0x2                                      // default team = 2 (W8..11)
    UMOV UR40, UR18                                     // default w_idx = q (0..3)
    @UP6 USHF.R.U32.HI UR38, URZ, 0x2, UR17             // W0..7 team = warp >> 2 (0 or 1)
    @UP6 UIADD3 UR40, UPT, UPT, UR17, 0x4, URZ          // W0..7 w_idx = 4 + warp (4..11)
    // ---- MHA Phase 0: Pre-issue K/V 2D TMA loads (SWIZZLE_128B, L2::evict_first) BEFORE polling Q ----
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
    UISETP.EQ.U32.AND UP1, UPT, UR38, 0x2, UPT          // UP1 = (team == 2)
    UIADD3 UR41, UPT, UPT, UR38, 0x1, URZ               // T0->1, T1->2
    @UP1 UMOV UR41, URZ                                 // T2->0
    UISETP.LT.U32.AND UP1, UPT, UR41, UR15, UPT         // team_first < n_ch?
    BRA.U !UP1, xl_mha_skip_tma_pre                     // team has 0 KV chunks -> skip TMA
    ULEA UR52, UR41, UR16, 0xe                          // UR16 + s * 0x4000
    UIADD3 UR52, UPT, UPT, UR52, 0x18000, URZ           // &attn_smem[s][0]
    ULEA UR53, UR41, UR16, 0x3                          // UR16 + s * 8
    UIADD3 UR53, UPT, UPT, UR53, 0x320, URZ             // &attn_kv[s] (mbar 100..105)
    ULEA UR55, UR41, UR36, 0x6                          // y_k = y_k_base + s * 64
    @P4 SYNCS.ARRIVE.TRANS64 RZ, [UR53], R22            // expect_tx = 16 KiB on attn_kv[s]
    UTMALDG.2D [UR52], [UR56], desc[UR44]               // 2D TMA K block (8 KiB SWIZZLE_128B)
    UIADD3 UR52, UPT, UPT, UR52, 0x2000, URZ            // v_s
    ULEA UR55, UR41, UR37, 0x6                          // y_v = y_v_base + s * 64
    UTMALDG.2D [UR52], [UR56], desc[UR44]               // 2D TMA V block (8 KiB SWIZZLE_128B)
    // Pre-issue 2nd slot (team_first + 3) iff team_first + 3 < n_ch!
    UIADD3 UR41, UPT, UPT, UR41, 0x3, URZ               // 2nd slot = team_first + 3
    UISETP.LT.U32.AND UP1, UPT, UR41, UR15, UPT         // 2nd slot < n_ch?
    BRA.U !UP1, xl_mha_skip_tma_pre                     // only 1 chunk for this team -> done
    ULEA UR52, UR41, UR16, 0xe                          // UR16 + s2 * 0x4000
    UIADD3 UR52, UPT, UPT, UR52, 0x18000, URZ           // &attn_smem[s2][0]
    ULEA UR53, UR41, UR16, 0x3                          // UR16 + s2 * 8
    UIADD3 UR53, UPT, UPT, UR53, 0x320, URZ             // &attn_kv[s2] (mbar 100..105)
    ULEA UR55, UR41, UR36, 0x6                          // y_k = y_k_base + s2 * 64
    @P4 SYNCS.ARRIVE.TRANS64 RZ, [UR53], R22            // expect_tx = 16 KiB on attn_kv[s2]
    UTMALDG.2D [UR52], [UR56], desc[UR44]               // 2D TMA K2 block (8 KiB SWIZZLE_128B)
    UIADD3 UR52, UPT, UPT, UR52, 0x2000, URZ            // &attn_smem[s2][V]
    ULEA UR55, UR41, UR37, 0x6                          // y_v = y_v_base + s2 * 64
    UTMALDG.2D [UR52], [UR56], desc[UR44]               // 2D TMA V2 block (8 KiB SWIZZLE_128B)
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
    UISETP.EQ.U32.AND UP0, UPT, UR38, 0x2, UPT          // UP0 = (team == 2)
    UIADD3 UR41, UPT, UPT, UR38, 0x1, URZ               // T0->1, T1->2
    @UP0 UMOV UR41, URZ                                 // T2->0
    UMOV UR14, UR41                                     // initial chunk idx c = team_first
    UPLOP3.LUT UP4, UPT, UPT, UPT, UPT, 0xff, 0x0       // UP4 = 1 (O empty -> iter-0 fast path!)
    R2UR UR12, R22                                      // UR12 bits 0..5=kv_ph, bit6=team_bar_ph

    // ---- MHA Phase 1: W8 zero-sleep Q[hd] sentinel poll + w811_bar (4w) / w011_bar (12w) sync ----
    BRA.U UP6, xl_mha_pa_bar                            // W0..7 helpers skip Q poll
    UISETP.EQ.U32.AND UP0, UPT, UR18, URZ, UPT          // ONLY W8 polls Q[hd] (0 K/V wait here!)
    BRA.U !UP0, xl_mha_pa_bar                           // W9..11 skip Q poll
    UIMAD UR46, UR33, 0x2000, UR39                      // qkv_out[layer] base in ActSet
    UIADD3 UR46, UPT, UPT, UR46, 0x13e000, URZ          // qkv_out[l]
    ULEA UR46, UR34, UR46, 0x7                          // + hd * 128 B (Q-first segment-major!)
    SHF.L.U32 R24, R17, 0x2, RZ                         // lane * 4 B
    IADD3 R25, R24, UR46, RZ                            // add lane * 4 B
    IADD3 R26, P0, PT, R25, UR10, RZ                    // lo word of &qkv_out[l][Q][hd]
    IADD3.X R27, PT, PT, RZ, UR11, RZ, P0, !PT          // hi word of &qkv_out[l][Q][hd]
    xl_mha_poll_qkv:
    LDG.E.STRONG.GPU R44, desc[UR42][R26.64]            // poll 2 BF16s of Q[hd] (L2::evict_last)
    VIMNMX.U16x2 R23, PT, PT, R44, 0x10001, PT          // min u16x2 vs 0x00010001 (0 iff +0)
    ISETP.NE.U32.AND P0, PT, R23, 0x10001, PT           // Q BF16 still unwritten (+0.0)?
    @P0 BRA.U.ANY xl_mha_poll_qkv                       // tight spin until Q[hd] arrives
    STS [R24+UR16+0x500], R44                           // q_smem (+0x500)
    xl_mha_pa_bar:
    UIADD3 UR50, UPT, UPT, UR16, 0x118, URZ             // 4w w811_bar (+0x118)
    @UP5 UIADD3 UR50, UPT, UPT, UR16, 0x318, URZ        // 12w w011_bar (+0x318)
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR50], RZ        // arrive at 4w w811_bar / 12w w011_bar
    USEL UR46, UR28, UR30, UP5                          // select matching phase bit (UR28/UR30)
    MOV R25, UR46                                       // move phase bit to R25
    xl_mha_wait_pa:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR50], R25      // poll phase-a Q-ready barrier
    @!P0 BRA.U.ANY xl_mha_wait_pa                       // spin until all participating warps sync
    @UP5 ULOP3.LUT UR28, UR28, 0x80000000, URZ, 0x3c, !UPT // flip 12w w011_bar phase bit
    @!UP5 ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT // flip 4w w811_bar phase bit

    // ---- MHA Phase 2: Load Q (8x LDS) & 6-Slot HMMA.16816 + F32x2 Online Softmax Loop ----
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
    BRA.U UP0, xl_mha_after_slots                       // 0 chunks assigned -> spill zero O

    xl_mha_slot_loop:
    // Wait attn_kv[s] (mbar 100..105) using per-warp phase bit (UR12 >> s) & 1, then flip bit s.
    ULEA UR53, UR41, UR16, 0x3                          // UR16 + s * 8
    USHF.R.U32.HI UR46, URZ, UR41, UR12                 // extract persistent kv_ph bit s
    USHF.L.U32 UR46, UR46, 0x1f, URZ                    // shift phase bit to MSB
    MOV R23, UR46                                       // move expected phase bit to R23
    UBMSK UR46, UR41, 0x1                               // bit mask (1 << s)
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
    ULEA UR55, UR41, UR16, 0x3                          // &attn_kv[s] base (+0x320)
    xl_mha_wait_kv:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR55+0x320], R23 // poll attn_kv[s] for K+V TMA done
    @!P0 BRA.U.ANY xl_mha_wait_kv                       // spin until 16 KiB K+V slot lands
    BRA.U UP2, xl_mha_next_slot                         // valid_tokens == 0 -> skip slot!
    LDSM.16.M88.4 R32, [R28+UR52+0x18000] {S4 W0 R- B0,1,2,3,4,5} // LDSM K k_slice=0 (SWIZZLE_128B, W0)
    LDSM.16.M88.4 R40, [R24+UR52+0x18000] {S4 W0 R- B-} // LDSM K k_slice=1 (W0)
    LDSM.16.M88.4 R72, [R25+UR52+0x18000] {S4 W0 R- B-} // LDSM K k_slice=2 (W0)
    LDSM.16.M88.4 R76, [R27+UR52+0x18000] {S1 W0 R- B-} // LDSM K k_slice=3 (W0)
    IADD3 R30, R88.reuse, 0x8, RZ                       // g + 8 (upper 8 token rows)
    ISETP.LT.U32.AND P0, PT, R88, R26.reuse, PT         // P0 = (g < valid_tokens)
    ISETP.LT.U32.AND P1, PT, R30, R26, PT               // P1 = (g+8 < valid_tokens)
    // Precompute V tile 1/2 offsets into dead R31/R30 (never clobber R32..35 from LDSM R32!).
    LOP3.LUT R31, R29.reuse, 0x20, RZ, 0x3c, !PT        // V tile 1 offset (R31 dead after LDSM)
    LOP3.LUT R30, R29.reuse, 0x40, RZ, 0x3c, !PT        // V tile 2 offset (R30 dead after P1)
    HMMA.16816.F32.BF16 R44, R32, R64, RZ               // k_slice=0 (reads R32..35)
    HMMA.16816.F32.BF16 R24, R72, R68, RZ               // k_slice=2
    LDSM.16.MT88.4 R80, [R30+UR52+0x1a000] {S4 W2 R- B-} // LDSM V tile 2 (SWIZZLE_128B, W2)
    LDSM.16.MT88.4 R84, [R29+UR52+0x1a000] {S1 W3 R- B-} // LDSM V tile 0 (SWIZZLE_128B, W3)
    HMMA.16816.F32.BF16 R44, R40, R66, R44              // k_slice=1
    HMMA.16816.F32.BF16 R24, R76, R70, R24              // k_slice=3
    LOP3.LUT R33, R29, 0x60, RZ, 0x3c, !PT              // V tile 3 offset (hides in HMMA #4)
    IMAD.MOV.U32 R28, RZ, RZ, -0xeb60d36                // -1e30f
    FADD.FTZ R44, R44, R24                              // S[g]   (all N cols identical!)
    FADD.FTZ R46, R46, R26                              // S[g+8]
    // Issue V tile 1/3 LDSMs AFTER FADD so HMMA #3/#4 finish reading R40/R76 (0 WAR hazard!).
    LDSM.16.MT88.4 R40, [R31+UR52+0x1a000] {S4 W0 R- B-} // LDSM V tile 1 (after HMMA #3, W0)
    LDSM.16.MT88.4 R76, [R33+UR52+0x1a000] {S1 W1 R- B-} // LDSM V tile 3 (after HMMA #4, W1)
    FMUL.FTZ R44, R44, 0.180336877703666687             // * log2(e) * 0.125
    FMUL.FTZ R46, R46, 0.180336877703666687             // S[g+8] *= log2(e) * 0.125
    FSEL R44, R44, R28.reuse, P0                        // mask invalid S[g] -> -1e30f
    FSEL R46, R46, R28, P1                              // mask invalid S[g+8] -> -1e30f
    // 1-scalar max butterfly (3 stages)
    FMNMX.FTZ R32, R44, R46, !PT                        // local max(S[g], S[g+8])
    SHFL.BFLY PT, R72, R32, 0x4, 0x1f                   // max butterfly xor 4
    FMNMX.FTZ R32, R32, R72, !PT                        // reduce max xor 4
    SHFL.BFLY PT, R72, R32, 0x8, 0x1f                   // max butterfly xor 8
    FMNMX.FTZ R32, R32, R72, !PT                        // reduce max xor 8
    SHFL.BFLY PT, R72, R32, 0x10, 0x1f                  // max butterfly xor 16
    FMNMX.FTZ R32, R32, R72, !PT                        // R32 = tile_max
    BRA.U !UP4, xl_mha_accum_softmax                    // iter >= 1 -> rescale & accumulate
    // Iter-0 fast path (UP4 == 1): skip FMNMX3, alpha EX2, 8x FMUL2, and FFMA!
    MOV R36, R32                                        // m = tile_max
    FADD.FTZ R44, R44, -R32.reuse                       // S[g] - m_new
    FADD.FTZ R46, R46, -R32                             // S[g+8] - m_new
    MUFU.EX2 R44, R44                                   // P[g]
    MUFU.EX2 R46, R46                                   // P[g+8]
    @!P0 MOV R44, RZ                                    // zero P[g] for masked tokens
    @!P1 MOV R46, RZ                                    // zero P[g+8] for masked tokens
    FADD.FTZ R32, R44, R46                              // local sum P[g] + P[g+8]
    SHFL.BFLY PT, R72, R32, 0x4, 0x1f                   // sum butterfly xor 4
    FADD.FTZ R32, R32, R72                              // reduce sum xor 4
    SHFL.BFLY PT, R72, R32, 0x8, 0x1f                   // sum butterfly xor 8
    FADD.FTZ R32, R32, R72                              // reduce sum xor 8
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
    // ---- MHA Softmax Accumulate (iter >= 1): rescale O by alpha=exp2(m_old-m_new) & accumulate P.V ----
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
    FMUL2.FTZ R48, R48.F32x2.HI_LO, R30.reuse.F32x2.HI_LO // O[0..1] *= alpha (F32x2)
    FMUL2.FTZ R50, R50.F32x2.HI_LO, R30.reuse.F32x2.HI_LO // O[2..3] *= alpha (F32x2)
    FMUL2.FTZ R52, R52.F32x2.HI_LO, R30.reuse.F32x2.HI_LO // O[4..5] *= alpha (F32x2)
    FMUL2.FTZ R54, R54.F32x2.HI_LO, R30.reuse.F32x2.HI_LO // O[6..7] *= alpha (F32x2)
    FMUL2.FTZ R56, R56.F32x2.HI_LO, R30.reuse.F32x2.HI_LO // O[8..9] *= alpha (F32x2)
    FMUL2.FTZ R58, R58.F32x2.HI_LO, R30.reuse.F32x2.HI_LO // O[10..11] *= alpha (F32x2)
    FMUL2.FTZ R60, R60.F32x2.HI_LO, R30.reuse.F32x2.HI_LO // O[12..13] *= alpha (F32x2)
    FMUL2.FTZ R62, R62.F32x2.HI_LO, R30.reuse.F32x2.HI_LO // O[14..15] *= alpha (F32x2)
    @!P0 MOV R44, RZ                                    // zero P[g] for masked tokens
    @!P1 MOV R46, RZ                                    // zero P[g+8] for masked tokens
    FADD.FTZ R32, R44, R46                              // local sum P[g] + P[g+8]
    SHFL.BFLY PT, R72, R32, 0x4, 0x1f                   // sum butterfly xor 4
    FADD.FTZ R32, R32, R72                              // reduce sum xor 4
    SHFL.BFLY PT, R72, R32, 0x8, 0x1f                   // sum butterfly xor 8
    FADD.FTZ R32, R32, R72                              // reduce sum xor 8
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
    BRA.U !UP0, xl_mha_adv_chunk                        // no reuse needed -> advance chunk
    ULEA UR53, UR38, UR16, 0x3                          // &team_bar[team] base
    UIADD3 UR53, UPT, UPT, UR53, 0x350, URZ             // &team_bar[team] (mbar 106..108)
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR53], RZ        // team warp arrives at team_bar[team]
    USHF.R.U32.HI UR46, URZ, 0x6, UR12                  // team_bar phase bit (bit 6 of UR12)
    USHF.L.U32 UR46, UR46, 0x1f, URZ                    // shift team_bar phase bit to MSB
    MOV R23, UR46                                       // move expected phase bit to R23
    ULOP3.LUT UR12, UR12, 0x40, URZ, 0x3c, !UPT         // flip team_bar phase bit
    xl_mha_wait_tbar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR53], R23      // poll team_bar[team] before TMA reuse
    @!P0 BRA.U.ANY xl_mha_wait_tbar                     // spin until all 4 team warps finish slot
    UISETP.EQ.U32.AND UP0, UPT, UR18, URZ, UPT          // lead warp (q == 0) issues next TMA!
    BRA.U !UP0, xl_mha_adv_chunk                        // non-lead warps skip TMA refill
    UIADD3 UR55, UPT, UPT, UR14, 0x6, URZ               // next_c = c + 6
    ULEA UR46, UR55, UR36, 0x6                          // y_k = y_k_base + next_c * 64
    ULEA UR47, UR55, UR37, 0x6                          // y_v = y_v_base + next_c * 64
    ULEA UR52, UR41, UR16, 0xe                          // UR16 + s * 0x4000
    UIADD3 UR52, UPT, UPT, UR52, 0x18000, URZ           // &attn_smem[s][0]
    ULEA UR53, UR41, UR16, 0x3                          // UR16 + s * 8
    UIADD3 UR53, UPT, UPT, UR53, 0x320, URZ             // &attn_kv[s]
    UMOV UR54, URZ                                      // coord0 = 0
    UMOV UR55, UR46                                     // coord1 = y_k
    MOV R22, 0x4000                                     // expect_tx = 16 KiB (K + V)
    @P4 SYNCS.ARRIVE.TRANS64 RZ, [UR53], R22            // arm attn_kv[s] for refill TMA
    UTMALDG.2D [UR52], [UR56], desc[UR44]               // refill 2D TMA K block (8 KiB)
    UIADD3 UR52, UPT, UPT, UR52, 0x2000, URZ            // &attn_smem[s][V]
    UMOV UR55, UR47                                     // coord1 = y_v
    UTMALDG.2D [UR52], [UR56], desc[UR44]               // refill 2D TMA V block (8 KiB)
    xl_mha_adv_chunk:
    UIADD3 UR14, UPT, UPT, UR14, 0x3, URZ               // c += 3
    UISETP.EQ.U32.AND UP0, UPT, UR38, 0x2, UPT          // flip_sum: T2->3, T0->5, T1->7
    ULEA UR46, UR38, 0x5, 0x1                           // 5 + 2*team (T0=5, T1=7)
    @UP0 UMOV UR46, 0x3                                 // T2 flip_sum = 3 (slots 0, 3)
    UIADD3 UR41, UPT, UPT, UR46, -UR41, URZ             // s = flip_sum - s
    UISETP.LT.U32.AND UP0, UPT, UR14, UR15, UPT         // c < n_ch?
    BRA.U UP0, xl_mha_slot_loop                         // loop next assigned chunk (c += 3)

    xl_mha_after_slots:
    MOV R22, UR12                                       // move updated kv_ph/team_ph to R22
    ULEA UR46, UR17, UR16, 0x2                          // &attn_kv_ph[warp] (+0x0a80)
    @P4 STS [UR46+0x0a80], R22                          // Save updated attn_kv_ph

    // ---- MHA Phase 3: Spill O[0..63] + {m,l} -> mha_merge[w_idx], W8 16-lane Cross-Warp Merge ----
    UIMAD UR54, UR40, 0x110, UR16                       // mha_merge[w_idx] byte offset
    UIADD3 UR54, UPT, UPT, UR54, 0x14800, URZ           // &mha_merge[w_idx]
    ISETP.EQ.U32.AND P0, PT, R89, RZ, PT                // P0 = (tid4 == 0)
    SHF.L.U32 R24, R88, 0x2, RZ                         // g * 4 B
    BRA.U UP4, xl_mha_spill_zero                        // 0 valid slots -> spill O=0, {-1e30f, 0.0f}!
    @P0 STS [R24+UR54], R48                             // spill O[0..7] (0-conflict)
    @P0 STS [R24+UR54+0x20], R50                        // spill O[8..15]
    @P0 STS [R24+UR54+0x40], R52                        // spill O[16..23]
    @P0 STS [R24+UR54+0x60], R54                        // spill O[24..31]
    @P0 STS [R24+UR54+0x80], R56                        // spill O[32..39]
    @P0 STS [R24+UR54+0xa0], R58                        // spill O[40..47]
    @P0 STS [R24+UR54+0xc0], R60                        // spill O[48..55]
    @P0 STS [R24+UR54+0xe0], R62                        // spill O[56..63]
    xl_mha_spill_ml:
    @P4 STS.64 [UR54+0x100], R36                        // {m, l} adjacent in R36:R37!
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR50], RZ        // arrive phase-c merge barrier
    USEL UR46, UR28, UR30, UP5                          // select matching phase bit (UR28/UR30)
    MOV R25, UR46                                       // move phase bit to R25
    xl_mha_wait_pc:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR50], R25      // poll phase-c barrier (all warps spilled)
    @!P0 BRA.U.ANY xl_mha_wait_pc                       // spin until merge data ready
    @UP5 ULOP3.LUT UR28, UR28, 0x80000000, URZ, 0x3c, !UPT // flip 12w w011_bar phase bit
    @!UP5 ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT // flip 4w w811_bar phase bit
    BRA.U UP6, xl_mha_w07_exit                          // W0..7 helpers restore {slot,lap} & exit
    UISETP.EQ.U32.AND UP0, UPT, UR18, URZ, UPT          // UP0 = (q == 0, W8 merge owner)
    BRA.U !UP0, xl_mha_w911_exit                        // W9..11 exit directly (KV STG moved to Phase 4!)

    // W8: 16-lane merge (4 floats/lane = 64 dims) across n_w = (n_ch==1 ? 4 : n_ch==2 ? 8 : 12) warps.
    UMOV UR46, 0x4                                      // default n_w = 4 warps (n_ch == 1)
    UISETP.EQ.U32.AND UP0, UPT, UR15, 0x2, UPT          // n_ch == 2?
    UISETP.GE.U32.AND UP1, UPT, UR15, 0x3, UPT          // n_ch >= 3?
    @UP0 UMOV UR46, 0x8                                 // 8 warps (n_ch == 2)
    @UP1 UMOV UR46, 0xc                                 // 12 warps (n_ch >= 3)
    ISETP.LT.U32.AND P0, PT, R17, 0x10, PT              // P0 = (lane < 16)
    ISETP.LT.U32.AND P1, PT, R17, UR46, PT              // P1 = (lane < n_w)
    LDCU UR47, c[0x3][0x87c]                            // -1e30f (hoisted before SHF/IMAD -> 0 NOP S15!)
    MOV R56, UR47                                       // init m_k = -1e30f (lanes >= n_w)
    MOV R57, RZ                                         // init l_k = 0.0f
    SHF.L.U32 R24, R17, 0x4, RZ                         // lane * 16 B (0..240 B, 0-way LDS.128!)
    IMAD R26, R17, 0x110, RZ                            // mha_merge[lane] offset (stride 0x110)
    @P1 LDS.64 R56, [R26+UR16+0x14900] {S4 W0 R- B0,1,2,3,4,5} // {m_k, l_k} on W0 ONLY
    // Hoist w=0..3 LDS.128 on W1/W2 so MOV R58, R56 never waits on them!
    @P0 LDS.128 R60, [R24+UR16+0x14800] {S4 W1 R- B-}   // load w=0 O[4l..4l+3] (W1)
    @P0 LDS.128 R64, [R24+UR16+0x14910] {S4 W1 R- B-}   // load w=1 O[4l..4l+3] (W1)
    @P0 LDS.128 R68, [R24+UR16+0x14a20] {S4 W2 R- B-}   // load w=2 O[4l..4l+3] (W2)
    @P0 LDS.128 R72, [R24+UR16+0x14b30] {S1 W2 R- B-}   // load w=3 O[4l..4l+3] (W2)
    UISETP.EQ.U32.AND UP0, UPT, UR61, URZ, UPT          // sp == 0 -> pre-issue K_cur, V_cur, Q!
    BRA.U !UP0, xl_mha_w8_no_prekv                      // sp > 0 skips K_cur/V_cur pre-issue
    UIMAD UR47, UR33, 0x2000, UR39                      // qkv_out[layer] offset in ActSet
    UIADD3 UR47, UPT, UPT, UR47, 0x13e000, URZ          // qkv_out[l]
    UIADD3 UR48, UPT, UPT, UR7, UR34, URZ               // n_h + hd
    ULEA UR47, UR48, UR47, 0x7                          // K_cur[hd] off in ActState
    USHF.L.U32 UR48, UR7, 0x7, URZ                      // n_h * 128 B
    UIADD3 UR48, UPT, UPT, UR47, UR48, URZ              // V_cur[hd] off in ActState
    SHF.L.U32 R25, R17, 0x3, RZ                         // lane * 8 B (preserve R24 = lane*16!)
    @P0 LDS.64 R88, [R25+UR16+0x500] {S4 W0 R- B-}      // Pre-issue Q[4l..4l+3] on W0 (same 25c as R56!)
    IADD3 R44, R25, UR47, RZ                            // lane byte offset into K_cur
    IADD3 R44, P1, PT, R44, UR10, RZ                    // lo word of &K_cur[hd][4l]
    IADD3.X R45, PT, PT, RZ, UR11, RZ, P1, !PT          // &K_cur[hd][4l] (R44:45 free -> 0 read-barrier!)
    @P0 LDG.E.64.STRONG.GPU R84, desc[UR42][R44.64] {S4 W4 R- B-} // Pre-issue K_cur on disjoint W4!
    IADD3 R46, R25, UR48, RZ                            // lane byte offset into V_cur
    IADD3 R46, P1, PT, R46, UR10, RZ                    // lo word of &V_cur[hd][4l]
    IADD3.X R47, PT, PT, RZ, UR11, RZ, P1, !PT          // &V_cur[hd][4l] (R46:47 free -> 0 read-barrier!)
    @P0 LDG.E.64.STRONG.GPU R86, desc[UR42][R46.64] {S1 W5 R- B-} // Pre-issue V_cur on disjoint W5!
    xl_mha_w8_no_prekv:
    MOV R58, R56                                        // seed m_warp = m_k
    BRA.U !UP5, xl_mha_w8_max_4w                        // n_ch==1 (n_w==4): skip 0x8 and 0x4 SHFL stages!
    SHFL.BFLY PT, R59, R58, 0x8, 0x1f                   // max butterfly xor 8
    FMNMX R58, R58, R59, !PT                            // reduce max xor 8
    SHFL.BFLY PT, R59, R58, 0x4, 0x1f                   // max butterfly xor 4
    FMNMX R58, R58, R59, !PT                            // reduce max xor 4
    xl_mha_w8_max_4w:
    SHFL.BFLY PT, R59, R58, 0x2, 0x1f                   // max butterfly xor 2
    FMNMX R58, R58, R59, !PT                            // reduce max xor 2
    SHFL.BFLY PT, R59, R58, 0x1, 0x1f                   // max butterfly xor 1
    FMNMX R58, R58, R59, !PT                            // R58 = m_warp
    FADD.FTZ R56, R56, -R58                             // m_k - m_warp
    MUFU.EX2 R56, R56                                   // R56 = w_k = exp2(m_k - m_warp)
    FMUL.FTZ R57, R57, R56                              // l_k *= w_k
    MOV R59, R57                                        // seed l_warp = l_k * w_k
    BRA.U !UP5, xl_mha_w8_sum_4w                        // n_w == 4 skips xor 8 / xor 4
    SHFL.BFLY PT, R76, R59, 0x8, 0x1f                   // sum butterfly xor 8
    FADD.FTZ R59, R59, R76                              // reduce sum xor 8
    SHFL.BFLY PT, R76, R59, 0x4, 0x1f                   // sum butterfly xor 4
    FADD.FTZ R59, R59, R76                              // reduce sum xor 4
    xl_mha_w8_sum_4w:
    SHFL.BFLY PT, R76, R59, 0x2, 0x1f                   // sum butterfly xor 2
    FADD.FTZ R59, R59, R76                              // reduce sum xor 2
    SHFL.BFLY PT, R76, R59, 0x1, 0x1f                   // sum butterfly xor 1
    FADD.FTZ R59, R59, R76                              // R59 = l_warp
    MOV R27, 0x1                                        // hoisted before MUFU.RCP!
    MOV R28, 0x2                                        // lane idx 2 for SHFL.IDX
    MOV R29, 0x3                                        // lane idx 3 for SHFL.IDX
    // Keep O_past unnormalized for Phase 4 (and Split-K); check UP2 = (n_splits == 1).
    UISETP.EQ.U32.AND UP2, UPT, UR13, 0x1, UPT          // UP2 = (n_splits == 1)
    // Merge w=0..3
    SHFL.IDX PT, R76, R56, RZ, 0x1f                     // broadcast w_0 to lanes
    SHFL.IDX PT, R78, R56, R27, 0x1f                    // broadcast w_1 to lanes
    SHFL.IDX PT, R80, R56, R28, 0x1f                    // broadcast w_2 to lanes
    SHFL.IDX PT, R82, R56, R29, 0x1f                    // broadcast w_3 to lanes
    MOV R77, R76                                        // splat w_0 for F32x2
    MOV R79, R78                                        // splat w_1 for F32x2
    MOV R81, R80                                        // splat w_2 for F32x2
    MOV R83, R82                                        // splat w_3 for F32x2
    FMUL2.FTZ R40, R60.F32x2.HI_LO, R76.F32x2.HI_LO     // O[0..1] = w0 * O0[0..1]
    FMUL2.FTZ R42, R62.F32x2.HI_LO, R76.F32x2.HI_LO     // O[2..3] = w0 * O0[2..3]
    @P0 FFMA2.FTZ R40, R64.F32x2.HI_LO, R78.F32x2.HI_LO, R40.F32x2.HI_LO // O[0..1] += w1 * O1[0..1]
    @P0 FFMA2.FTZ R42, R66.F32x2.HI_LO, R78.F32x2.HI_LO, R42.F32x2.HI_LO // O[2..3] += w1 * O1[2..3]
    @P0 FFMA2.FTZ R40, R68.F32x2.HI_LO, R80.F32x2.HI_LO, R40.F32x2.HI_LO // O[0..1] += w2 * O2[0..1]
    @P0 FFMA2.FTZ R42, R70.F32x2.HI_LO, R80.F32x2.HI_LO, R42.F32x2.HI_LO // O[2..3] += w2 * O2[2..3]
    @P0 FFMA2.FTZ R40, R72.F32x2.HI_LO, R82.F32x2.HI_LO, R40.F32x2.HI_LO // O[0..1] += w3 * O3[0..1]
    @P0 FFMA2.FTZ R42, R74.F32x2.HI_LO, R82.F32x2.HI_LO, R42.F32x2.HI_LO // O[2..3] += w3 * O3[2..3]
    UISETP.LE.U32.AND UP0, UPT, UR46, 0x4, UPT          // n_w <= 4 -> merge done
    BRA.U UP0, xl_mha_w8_merged                         // skip extra warp groups
    // Loop remaining 4-warp groups (w=4..7, and w=8..11 iff n_w==12).
    UMOV UR54, 0x14c40                                  // mha_merge[4] SMEM offset
    UMOV UR47, 0x4                                      // next warp group base w = 4
    xl_mha_w8_mgroup:
    UIADD3 UR55, UPT, UPT, UR16, UR54, URZ              // SMEM base of current 4-warp group
    @P0 LDS.128 R60, [R24+UR55]                         // load w+0 O[4l..4l+3]
    @P0 LDS.128 R64, [R24+UR55+0x110]                   // load w+1 O[4l..4l+3]
    @P0 LDS.128 R68, [R24+UR55+0x220]                   // load w+2 O[4l..4l+3]
    @P0 LDS.128 R72, [R24+UR55+0x330]                   // load w+3 O[4l..4l+3]
    MOV R27, UR47                                       // src lane w+0
    IADD3 R28, R27, 0x1, RZ                             // src lane w+1
    IADD3 R29, R27, 0x2, RZ                             // src lane w+2
    IADD3 R30, R27, 0x3, RZ                             // src lane w+3
    SHFL.IDX PT, R76, R56, R27, 0x1f                    // broadcast w[g+0]
    SHFL.IDX PT, R78, R56, R28, 0x1f                    // broadcast w[g+1]
    SHFL.IDX PT, R80, R56, R29, 0x1f                    // broadcast w[g+2]
    SHFL.IDX PT, R82, R56, R30, 0x1f                    // broadcast w[g+3]
    MOV R77, R76                                        // splat w[g+0] for F32x2
    MOV R79, R78                                        // splat w[g+1] for F32x2
    MOV R81, R80                                        // splat w[g+2] for F32x2
    MOV R83, R82                                        // splat w[g+3] for F32x2
    @P0 FFMA2.FTZ R40, R60.F32x2.HI_LO, R76.F32x2.HI_LO, R40.F32x2.HI_LO // O[0..1] += w[g+0] * Og0[0..1]
    @P0 FFMA2.FTZ R42, R62.F32x2.HI_LO, R76.F32x2.HI_LO, R42.F32x2.HI_LO // O[2..3] += w[g+0] * Og0[2..3]
    @P0 FFMA2.FTZ R40, R64.F32x2.HI_LO, R78.F32x2.HI_LO, R40.F32x2.HI_LO // O[0..1] += w[g+1] * Og1[0..1]
    @P0 FFMA2.FTZ R42, R66.F32x2.HI_LO, R78.F32x2.HI_LO, R42.F32x2.HI_LO // O[2..3] += w[g+1] * Og1[2..3]
    @P0 FFMA2.FTZ R40, R68.F32x2.HI_LO, R80.F32x2.HI_LO, R40.F32x2.HI_LO // O[0..1] += w[g+2] * Og2[0..1]
    @P0 FFMA2.FTZ R42, R70.F32x2.HI_LO, R80.F32x2.HI_LO, R42.F32x2.HI_LO // O[2..3] += w[g+2] * Og2[2..3]
    @P0 FFMA2.FTZ R40, R72.F32x2.HI_LO, R82.F32x2.HI_LO, R40.F32x2.HI_LO // O[0..1] += w[g+3] * Og3[0..1]
    @P0 FFMA2.FTZ R42, R74.F32x2.HI_LO, R82.F32x2.HI_LO, R42.F32x2.HI_LO // O[2..3] += w[g+3] * Og3[2..3]
    UIADD3 UR54, UPT, UPT, UR54, 0x440, URZ             // advance by 4 * 0x110 (0x440 B)
    UIADD3 UR47, UPT, UPT, UR47, 0x4, URZ               // w += 4
    UISETP.LT.U32.AND UP0, UPT, UR47, UR46, UPT         // more warp groups (< n_w)?
    BRA.U UP0, xl_mha_w8_mgroup                         // loop remaining warp group

    xl_mha_w8_merged:
    SHFL.IDX PT, R58, R58, RZ, 0x1f {S- W0}             // broadcast lane 0 m_past to lanes 0..15 (W0 != W4/W5!)
    SHFL.IDX PT, R59, R59, RZ, 0x1f {S- W0}             // broadcast lane 0 l_past to lanes 0..15 (W0 != W4/W5!)
    BRA.U UP2, xl_mha_phase4_cur                        // n_splits == 1 -> fold K_cur/V_cur directly!
    // Dynamic Split-K: attn_part[epoch_parity][hd][sp] at act_own + 0x5c2000 + ep*0x4600 + hd*0x550 + sp*0x110
    UIMAD UR46, UR35, UR4, UR33                         // epoch = step * n_layers + layer
    ULOP3.LUT UR46, UR46, 0x1, URZ, 0xc0, !UPT          // epoch_parity
    UIMAD UR46, UR46, 0x4600, URZ                       // parity * 0x4600 attn_part stride
    UIADD3 UR46, UPT, UPT, UR46, 0x5c2000, URZ          // add attn_part base (+0x5c2000)
    UIMAD UR46, UR34, 0x550, UR46                       // base_hd = attn_part[ep][hd][0]
    UISETP.NE.U32.AND UP0, UPT, UR61, URZ, UPT          // sp > 0 -> publish partial & exit!
    BRA.U !UP0, xl_mha_sp0_merge                        // sp == 0 merges all remote partials
    UIMAD UR46, UR61, 0x110, UR46                       // attn_part[ep][hd][sp] offset
    IADD3 R26, R24, UR46, RZ                            // lane offset inside O_s
    IADD3 R26, P1, PT, R26, UR10, RZ                    // lo word of &attn_part[sp].O
    IADD3.X R27, PT, PT, RZ, UR11, RZ, P1, !PT          // hi word of &attn_part[sp].O
    MOV R28, UR46                                       // move attn_part slot offset to R28
    IADD3 R28, P1, PT, R28, UR10, RZ                    // lo word of &attn_part[sp].{m,l}
    IADD3.X R29, PT, PT, RZ, UR11, RZ, P1, !PT          // hi word of &attn_part[sp].{m,l}
    FADD2.FTZ.RM R40, R40.F32x2.HI_LO, -0.0             // canonicalize +0.0f -> -0.0f sentinel
    FADD2.FTZ.RM R42, R42.F32x2.HI_LO, -0.0             // canonicalize O[2..3] +0.0f -> -0.0f
    FADD2.FTZ.RM R58, R58.F32x2.HI_LO, -0.0             // canonicalize {m,l} +0.0f -> -0.0f
    @P0 STG.E.128.STRONG.GPU desc[UR42][R26.64], R40    // publish partial O[0..3] (L2::evict_last)
    @P4 STG.E.64.STRONG.GPU desc[UR42][R28.64+0x100], R58 // publish partial {m,l} (L2::evict_last)
    IADD3 R30, R84, R86, RZ                             // retire static CFG WAW for pre-issued R84/R86 (sp>0!)
    BRA.U xl_mha_w8_release_exit                        // sp > 0 done -> restore preds & exit

    // ---- MHA Split-K Merge (sp == 0): Poll remote partials, self-zero for ep+2, online softmax merge ----
    xl_mha_sp0_merge:
    UIADD3 UR47, UPT, UPT, UR13, -0x1, URZ              // s = n_splits - 1 .. 1 (heavy splits dispatched first!)
    xl_mha_sp0_loop:
    UIMAD UR54, UR47, 0x110, UR46                       // attn_part[ep][hd][s] offset
    IADD3 R26, R24, UR54, RZ                            // lane offset inside O_s
    IADD3 R26, P1, PT, R26, UR10, RZ                    // lo word of &attn_part[s].O
    IADD3.X R27, PT, PT, RZ, UR11, RZ, P1, !PT          // hi word of &attn_part[s].O
    MOV R28, UR54                                       // move slot offset to R28
    IADD3 R28, P1, PT, R28, UR10, RZ                    // lo word of &attn_part[s].{m,l}
    IADD3.X R29, PT, PT, RZ, UR11, RZ, P1, !PT          // hi word of &attn_part[s].{m,l}
    xl_mha_sp0_poll:
    @P0 LDG.E.128.STRONG.GPU R64, [R26.64] {S- W2}      // O_s[0..3] (W2 != W4/W5!)
    @P0 LDG.E.64.STRONG.GPU R68, [R28.64+0x100] {S- W3} // {m_s, l_s} (W3 != W4/W5!)
    @P0 VIMNMX3.U32 R30, R64, R65, R66, PT              // min u32 of O_s words 0..2
    @P0 VIMNMX3.U32 R31, R67, R68, R69, PT              // min u32 of O_s[3], m_s, l_s
    @P0 VIMNMX3.U32 R30, R30, R31, R31, PT              // combine min (0 iff unwritten sentinel)
    ISETP.EQ.U32.AND P1, PT, R30, RZ, P0                // P1 = any partial word still 0
    @P1 BRA.U.ANY xl_mha_sp0_poll                       // tight spin until split s arrives
    // Self-zero slot for epoch+2 BEFORE writing attn_out!
    @P0 STG.E.128.STRONG.GPU desc[UR42][R26.64], RZ {S- R2} // self-zero O_s for epoch+2
    @P4 STG.E.64.STRONG.GPU desc[UR42][R28.64+0x100], RZ {S- R3} // self-zero {m_s, l_s} for epoch+2
    // Online softmax update: (R40..43, R58, R59) += (R64..67, R68, R69)
    FMNMX.FTZ R70, R58, R68, !PT                        // m_new
    FADD.FTZ R72, R58, -R70                             // m_cur - m_new
    FADD.FTZ R74, R68, -R70                             // m_ext - m_new
    MUFU.EX2 R72, R72 {S- W0}                           // w_cur (W0 != W4/W5!)
    MUFU.EX2 R74, R74 {S- W1}                           // w_ext (W1 != W4/W5!)
    FMUL.FTZ R59, R59, R72                              // l_cur *= w_cur
    FFMA.FTZ R59, R69, R74, R59                         // l_cur = l_cur*w_cur + l_ext*w_ext
    MOV R58, R70                                        // m_cur = m_new
    MOV R73, R72                                        // splat w_cur for F32x2
    MOV R75, R74                                        // splat w_ext for F32x2
    @P0 FMUL2.FTZ R40, R40.F32x2.HI_LO, R72.F32x2.HI_LO // O[0..1] *= w_cur
    @P0 FMUL2.FTZ R42, R42.F32x2.HI_LO, R72.F32x2.HI_LO // O[2..3] *= w_cur
    @P0 FFMA2.FTZ R40, R64.F32x2.HI_LO, R74.F32x2.HI_LO, R40.F32x2.HI_LO // O[0..1] += w_ext * O_s[0..1]
    @P0 FFMA2.FTZ R42, R66.F32x2.HI_LO, R74.F32x2.HI_LO, R42.F32x2.HI_LO // O[2..3] += w_ext * O_s[2..3]
    UIADD3 UR47, UPT, UPT, UR47, -0x1, URZ              // s-- (next remote split)
    UISETP.NE.U32.AND UP0, UPT, UR47, URZ, UPT          // more splits remaining (s > 0)?
    BRA.U UP0, xl_mha_sp0_loop                          // loop remaining Split-K partials

    // ---- MHA Phase 4: Fold (K_cur, V_cur), Publish attn_out FIRST, Persist KV Cache & Credit W13 ----
    xl_mha_phase4_cur:
    SHF.L.U32 R24, R17, 0x3, RZ                         // R24 = lane * 8 B (0..120 for P0)
    @P0 VIMNMX3.U16x2 R30, R84, 0x10001, R85, PT        // pre-issued K_cur ready?
    @P0 VIMNMX3.U16x2 R31, R86, 0x10001, R87, PT        // pre-issued V_cur ready?
    ISETP.NE.U32.AND P1, PT, R30, 0x10001, P0           // P1 = K_cur pending
    ISETP.NE.U32.AND P2, PT, R31, 0x10001, P0           // P2 = V_cur pending
    @P1 BRA.U.ANY xl_mha_p4_poll_cold                   // K_cur not ready -> cold poll loop
    @P2 BRA.U.ANY xl_mha_p4_poll_cold                   // V_cur not ready -> cold poll loop
    xl_mha_p4_dot:
    SHF.L.U32 R62, R88, 0x10, RZ                        // Q[4l+0]
    LOP3.LUT  R63, R88, 0xffff0000, RZ, 0xc0, !PT       // Q[4l+1]
    SHF.L.U32 R64, R89, 0x10, RZ                        // Q[4l+2]
    LOP3.LUT  R65, R89, 0xffff0000, RZ, 0xc0, !PT       // Q[4l+3]
    SHF.L.U32 R66, R84, 0x10, RZ                        // K_cur[4l+0]
    LOP3.LUT  R67, R84, 0xffff0000, RZ, 0xc0, !PT       // K_cur[4l+1]
    SHF.L.U32 R68, R85, 0x10, RZ                        // K_cur[4l+2]
    LOP3.LUT  R69, R85, 0xffff0000, RZ, 0xc0, !PT       // K_cur[4l+3]
    FMUL.FTZ  R32, R62, R66                             // Q.K_cur partial elem 0
    FFMA.FTZ  R32, R63, R67, R32                        // Q.K_cur += elem 1
    FFMA.FTZ  R32, R64, R68, R32                        // Q.K_cur += elem 2
    FFMA.FTZ  R32, R65, R69, R32                        // Q.K_cur += elem 3
    SHF.L.U32 R66, R86, 0x10, RZ                        // V_cur[4l+0] (hoisted before SHFL!)
    LOP3.LUT  R67, R86, 0xffff0000, RZ, 0xc0, !PT       // V_cur[4l+1]
    SHF.L.U32 R68, R87, 0x10, RZ                        // V_cur[4l+2]
    LOP3.LUT  R69, R87, 0xffff0000, RZ, 0xc0, !PT       // V_cur[4l+3]
    SHFL.BFLY PT, R33, R32, 0x8, 0x1f                   // dot butterfly xor 8
    FADD.FTZ  R32, R32, R33                             // reduce dot xor 8
    SHFL.BFLY PT, R33, R32, 0x4, 0x1f                   // dot butterfly xor 4
    FADD.FTZ  R32, R32, R33                             // reduce dot xor 4
    SHFL.BFLY PT, R33, R32, 0x2, 0x1f                   // dot butterfly xor 2
    FADD.FTZ  R32, R32, R33                             // reduce dot xor 2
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
    MOV       R35, R34                                  // splat a_past for F32x2
    MOV       R37, R36                                  // splat a_cur for F32x2
    @P0 FMUL2.FTZ R40, R40.F32x2.HI_LO, R34.reuse.F32x2.HI_LO // O[0..1] *= a_past
    @P0 FMUL2.FTZ R42, R42.F32x2.HI_LO, R34.F32x2.HI_LO // O[2..3] *= a_past
    @P0 FFMA2.FTZ R40, R66.F32x2.HI_LO, R36.reuse.F32x2.HI_LO, R40.F32x2.HI_LO // O[0..1] += a_cur * V_cur[0..1]
    @P0 FFMA2.FTZ R42, R68.F32x2.HI_LO, R36.F32x2.HI_LO, R42.F32x2.HI_LO // O[2..3] += a_cur * V_cur[2..3]
    F2FP.BF16.F32.PACK_AB R40, R41, R40                 // pack O[0..1] FP32 -> BF16x2
    F2FP.BF16.F32.PACK_AB R41, R43, R42                 // pack O[2..3] FP32 -> BF16x2
    HSET2.BF16_V2.EQ.AND R22, R40, RZ.H0_H0, PT         // detect +0.0 BF16 in O[0..1]
    HSET2.BF16_V2.EQ.AND R23, R41, RZ.H0_H0, PT         // detect +0.0 BF16 in O[2..3]
    LOP3.LUT R40, R40, 0x80008000, R22, 0xf8, !PT       // canonicalize O[0..1] +0.0 -> -0.0
    LOP3.LUT R41, R41, 0x80008000, R23, 0xf8, !PT       // canonicalize O[2..3] +0.0 -> -0.0
    xl_mha_store_attn_bf16:
    UIMAD UR46, UR33, 0x800, UR39                       // attn_out[layer] base in ActSet
    UIADD3 UR46, UPT, UPT, UR46, 0x19e000, URZ          // add attn_out offset (+0x19e000)
    ULEA UR46, UR34, UR46, 0x7                          // attn_out[l][hd]
    IADD3 R25, R24, UR46, RZ                            // R24 = lane * 8 B
    IADD3 R26, P1, PT, R25, UR10, RZ                    // lo word of &attn_out[l][hd][4l]
    IADD3.X R27, PT, PT, RZ, UR11, RZ, P1, !PT          // hi word of &attn_out[l][hd][4l]
    @P0 STG.E.64.STRONG.GPU desc[UR42][R26.64], R40     // Publish attn_out FIRST (unblocks O ASAP!)
    // Persist K_cur (R72:73) & V_cur (R74:75) to KV cache GMEM (off O's critical path!)
    UIMAD UR47, UR33, UR7, UR34                         // l * n_h + hd
    USHF.L.U32 UR47, UR47, 0x1, URZ                     // plane_k
    UIMAD UR47, UR47, UR3, UR58                         // plane_k * max_ctx + cur_pos
    UIADD3.64 UR50, UPT, UPT, UR10, 0x5d0000, URZ       // KV cache base = act_own + 0x5d0000
    UIMAD.WIDE.U32 UR50, UR47, 0x80, UR50               // &kv_K[l][hd][cur_pos][0]
    IADD3 R26, P1, PT, R24, UR50, RZ                    // lo word of &kv_K[l][hd][cur_pos]
    IADD3.X R27, PT, PT, RZ, UR51, RZ, P1, !PT          // hi word of &kv_K[l][hd][cur_pos]
    @P0 STG.E.64.STRONG.GPU desc[UR44][R26.64], R84     // Write K_cur (L2::evict_first)
    UIMAD.WIDE.U32 UR50, UR3, 0x80, UR50                // &kv_V[l][hd][cur_pos][0]
    IADD3 R28, P1, PT, R24, UR50, RZ                    // lo word of &kv_V[l][hd][cur_pos]
    IADD3.X R29, PT, PT, RZ, UR51, RZ, P1, !PT          // hi word of &kv_V[l][hd][cur_pos]
    @P0 STG.E.64.STRONG.GPU desc[UR44][R28.64], R86     // Write V_cur (L2::evict_first)
    FENCE.VIEW.ASYNC.G                                  // Drain KV STG before releasing tq_take!
    // Credit W13 consumed_256B for this head's KV prefetch (sp == 0 guaranteed here!).
    LDCU UR46, c[0x0][0x5dc]                            // load prompt pos from c[0x0][0x5dc]
    UIADD3 UR46, UPT, UPT, UR46, UR0, URZ               // pos + n_steps
    UIADD3 UR46, UPT, UPT, UR46, -0x1, URZ              // max_cur_pos
    UISETP.GT.U32.AND UP0, UPT, UR46, UR3, UPT          // max_cur_pos > max_ctx?
    @UP0 UMOV UR46, UR3                                 // clamp max_cur_pos to max_ctx
    UISETP.GE.U32.AND UP0, UPT, UR46, 0x80, UPT         // match W13 max_cur_pos >= 128!
    BRA.U !UP0, xl_mha_w8_release_exit                  // skip KV credit when max_cur_pos < 128
    UIADD3 UR46, UPT, UPT, UR46, 0x3f, URZ              // round up to 64-tok block
    USHF.R.U32.HI UR46, URZ, 0x6, UR46                  // kv_blks64
    USHF.L.U32 UR46, UR46, 0x7, URZ                     // kv_blks64 * 128
    MOV R27, UR46                                       // move KV consumed credit to R27
    ISETP.NE.U32.AND P0, PT, R27, RZ, P4                // lane 0 && credit != 0
    @P0 REDG.E.ADD.STRONG.GPU [RZ.U32+UR10+0x80], R27   // credit W13 consumed_256B for KV
    xl_mha_w8_release_exit:
    xl_mha_w911_exit:
    ISETP.EQ.U32.AND P3, PT, RZ, UR18, P4               // restore P3 = (q == 0 && lane == 0)
    ISETP.LT.U32.AND P5, PT, R17, 0x4, PT               // restore P5 = (lane < 4)
    BRA.U xl_tq_dequeue                                 // W8..11 return to TaskDesc dequeue
    xl_mha_w07_exit:
    ULEA UR46, UR17, UR16, 0x3                          // &w07_save[warp] base (+0x780)
    LDS.64 R24, [UR46+0x780]                            // Restore W0..7 {slot, lap}
    R2UR UR26, R24                                      // restore W0..7 a_slot
    R2UR UR27, R25                                      // restore W0..7 a_lap
    ISETP.EQ.U32.AND P5, PT, RZ, UR18, P4               // restore P5 = (q == 0 && lane == 0)
    BRA.U xl_tq_dequeue                                 // W0..7 return to TaskDesc dequeue
    xl_mha_spill_zero:
    @P0 STS [R24+UR54], RZ                              // spill zero O[0..7]
    @P0 STS [R24+UR54+0x20], RZ                         // spill zero O[8..15]
    @P0 STS [R24+UR54+0x40], RZ                         // spill zero O[16..23]
    @P0 STS [R24+UR54+0x60], RZ                         // spill zero O[24..31]
    @P0 STS [R24+UR54+0x80], RZ                         // spill zero O[32..39]
    @P0 STS [R24+UR54+0xa0], RZ                         // spill zero O[40..47]
    @P0 STS [R24+UR54+0xc0], RZ                         // spill zero O[48..55]
    @P0 STS [R24+UR54+0xe0], RZ                         // spill zero O[56..63]
    BRA.U xl_mha_spill_ml                               // spill {-1e30f, 0.0f} & sync
    xl_mha_pos0_fast:
    UISETP.EQ.U32.AND UP0, UPT, UR18, URZ, UPT          // W8?
    BRA.U !UP0, xl_mha_w911_exit                        // W9..11 exit immediately (0 bars, 0 TMA!)
    ISETP.LT.U32.AND P0, PT, R17, 0x10, PT              // P0 = (lane < 16)
    SHF.L.U32 R24, R17, 0x3, RZ                         // R24 = lane * 8 B
    ISETP.EQ.U32.AND P1, PT, RZ, RZ, P0                 // P1 = (lane < 16) poll K_cur
    ISETP.EQ.U32.AND P2, PT, RZ, RZ, P0                 // P2 = (lane < 16) poll V_cur
    xl_mha_p4_poll_cold:
    UIMAD UR46, UR33, 0x2000, UR39                      // qkv_out[layer] base in ActSet
    UIADD3 UR46, UPT, UPT, UR46, 0x13e000, URZ          // qkv_out[l]
    UIADD3 UR47, UPT, UPT, UR7, UR34, URZ               // n_h + hd
    ULEA UR46, UR47, UR46, 0x7                          // K_cur[hd] off in ActState
    USHF.L.U32 UR47, UR7, 0x7, URZ                      // n_h * 128 B
    UIADD3 UR48, UPT, UPT, UR46, UR47, URZ              // V_cur[hd] off in ActState
    IADD3 R26, R24, UR46, RZ                            // lane byte offset into K_cur
    IADD3 R26, P6, PT, R26, UR10, RZ                    // P6 carry preserves P1 & P2!
    IADD3.X R27, PT, PT, RZ, UR11, RZ, P6, !PT          // &K_cur[hd][4l]
    IADD3 R28, R24, UR48, RZ                            // lane byte offset into V_cur
    IADD3 R28, P6, PT, R28, UR10, RZ                    // P6 carry preserves P1 & P2!
    IADD3.X R29, PT, PT, RZ, UR11, RZ, P6, !PT          // &V_cur[hd][4l]
    xl_mha_p4_poll_kv:
    @P1 LDG.E.64.STRONG.GPU R84, desc[UR42][R26.64]     // cold poll K_cur[hd][4l] (L2::evict_last)
    @P2 LDG.E.64.STRONG.GPU R86, desc[UR42][R28.64]     // cold poll V_cur[hd][4l] (L2::evict_last)
    @P1 VIMNMX3.U16x2 R30, R84, 0x10001, R85, PT        // min u16x2 K_cur vs 0x00010001
    @P2 VIMNMX3.U16x2 R31, R86, 0x10001, R87, PT        // min u16x2 V_cur vs 0x00010001
    @P1 ISETP.NE.U32.AND P1, PT, R30, 0x10001, P1       // P1 = K_cur still unwritten (+0.0)
    @P2 ISETP.NE.U32.AND P2, PT, R31, 0x10001, P2       // P2 = V_cur still unwritten (+0.0)
    @P1 BRA.U.ANY xl_mha_p4_poll_kv                     // spin until K_cur arrives
    @P2 BRA.U.ANY xl_mha_p4_poll_kv                     // spin until V_cur arrives
    UISETP.EQ.U32.AND UP0, UPT, UR58, URZ, UPT          // cur_pos == 0 -> O = V_cur directly!
    BRA.U !UP0, xl_mha_p4_dot                           // cur_pos > 0 -> fold K_cur/V_cur
    MOV R40, R86                                        // pos==0: attn_out = V_cur (lo)
    MOV R41, R87                                        // pos==0: attn_out = V_cur (hi)
    BRA.U xl_mha_store_attn_bf16                        // publish attn_out & persist KV
    // ---- Epilogue 6D: FC (kind == 3) — `gelu_new` via MUFU.TANH (fc_b folded into c_beta) ----
    xl_epi_fc:
    LDCU.64 UR36, c[0x3][0x868]                         // {sqrt(2/pi), 0.044715}
    FMUL.FTZ R34, R32, R32                              // x^2
    FMUL.FTZ R34, R34, R32                              // x^3
    FFMA.FTZ R34, R34, UR37, R32                        // x + 0.044715 * x^3
    FMUL.FTZ R34, R34, UR36                             // sqrt(2/pi) * (x + 0.044715 * x^3)
    MUFU.TANH R34, R34                                  // tanh(...)
    FADD.FTZ R34, R34, 1.0                              // 1.0 + tanh(...)
    FMUL.FTZ R34, R34, R32                              // x * (1.0 + tanh(...))
    FMUL.FTZ R32, R34, 0.5                              // 0.5 * x * (1.0 + tanh(...)) = gelu_new
    SHFL.DOWN PT, R33, R32, 0x1, 0x1f                   // gather odd row F32 to even lane
    F2FP.BF16.F32.PACK_AB R36, R33, R32                 // pack pair of F32 -> BF16x2
    HSET2.BF16_V2.EQ.AND R23, R36, RZ.H0_H0, PT         // detect exact +0.0 BF16 lanes
    LOP3.LUT R36, R36, 0x80008000, R23, 0xf8, !PT       // canonicalize +0.0 -> -0.0 (0x8000)
    SHFL.DOWN PT, R37, R36, 0x2, 0x1f                   // gather upper BF16x2 from lane ^ 2
    UIMAD UR35, UR48, 0x2000, UR54                      // mlp_act[layer] base in ActSet
    UIADD3 UR35, UPT, UPT, UR35, 0x216000, URZ          // add mlp_act offset (+0x216000)
    SHF.L.U32 R28, R24, 0x1, RZ                         // out_row * 2 B
    IADD3 R28, R28, UR35, RZ                            // add row byte offset
    IADD3 R28, P0, PT, R28, UR10, RZ                    // lo word of &mlp_act[l][row]
    IADD3.X R29, PT, PT, RZ, UR11, RZ, P0, !PT          // hi word of &mlp_act[l][row]
    @P4 STG.E.64.STRONG.GPU desc[UR42][R28.64], R36     // lane 0 writes 4 BF16s (L2::evict_last)
    BRA.U xl_w811_sub_next                              // advance sub-tile / next task

    // =================================================================================================================
    // Epilogue 6E: Unified O & DOWN 1-Hop Symmetric AR + Residual + LN (`xl_o1h`, kind == 2 or 4)
    // =================================================================================================================
    // Both dies run identical tiles in lockstep, exchange FP32 partials directly into peer `o_part`/`down_part`,
    // wait on peer partial + local `h_buf`, fuse residual + bias + gamma, publish `h_scaled` & EARLY `ln_part`
    // (before `h_buf` STGs!) to unblock W15 and QKV/FC ASAP.
    xl_epi_ar_common:
    UISETP.EQ.U32.AND UP1, UPT, UR50, 0x4, UP3          // UP1 = is_1tile_down (stages==4 && DOWN)
    // Canonicalize +0.0f->-0.0f, gather F32x4 into R32..R35 (lane 0), fall straight into xl_epi_ar_1hop.
    FADD.FTZ.RM R32, R32, -0.0                          // canonicalize Tile 0 +0.0f -> -0.0f
    SHFL.DOWN PT, R33, R32, 0x1, 0x1f                   // gather lane 1 -> R33
    SHFL.DOWN PT, R34, R32, 0x2, 0x1f                   // gather lane 2 -> R34
    SHFL.DOWN PT, R35, R32, 0x3, 0x1f                   // gather lane 3 -> R35
    UMOV UR34, 0x1b6000                                 // o_part[l]
    @UP3 UMOV UR34, 0x276000                            // down_part[l]
    USHF.L.U32 UR37, UR33, 0x2, URZ                     // out_row_base * 4 B
    UIMAD UR35, UR48, 0x2000, UR54                      // layer * 0x2000 + act_set_off
    UIADD3 UR35, UPT, UPT, UR35, UR34, URZ              // add o_part / down_part base
    UIADD3 UR35, UPT, UPT, UR35, UR37, URZ              // part offset in ActSet
    MOV R26, UR35                                       // R26 = part_off
    // A. Send Tile 0 partial (R32..35) to peer (UR8:9, R26); stamp L24 O step1 tile0 (+0xf60).
    IADD3 R24, P0, PT, R26, UR8, RZ                     // lo word of peer &part[0]
    IADD3.X R25, PT, PT, RZ, UR9, RZ, P0, !PT           // hi word of peer &part[0]
    @P4 STG.E.128.STRONG.GPU desc[UR42][R24.64], R32    // peer partial[0]
    BRA.U UP1, xl_o1h_sec_c                             // 1-tile DOWN skips Tile 1 drain
    // B. Drain Tile 1 from TMEM into 8-aligned R64..R71 -> R64..R67, send peer partial[1] (+0x40).
    ULOP3.LUT UR40, UR20, 0x3, URZ, 0xc0, !UPT          // d_slot
    ULEA UR56, UR40, UR16, 0x3                          // &d_full (+0x80), &d_empty (+0xa0)
    USHF.R.U32.HI UR57, URZ, 0x2, UR20                  // d_lap
    ULEA UR40, UR40, 0x1c0, 0x4                         // d_col = 448 + d_slot * 16
    USHF.L.U32 UR57, UR57, 0x1f, URZ                    // d_full[1] MSB phase bit
    MOV R24, UR57                                       // move d_full phase bit to R24
    xl_o1h_wait_df1:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR56+0x80], R24 // poll d_full[1] (+0x080)
    @!P0 BRA.U.ANY xl_o1h_wait_df1                      // spin until W12 commits Tile 1
    LDTM.x8 R64, tmem[UR40]                             // drain Tile 1 FP32 cols -> R64..R71
    UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ               // ++d_seq
    LOP3.LUT P0, RZ, R21, 0x1, RZ, 0xc0, !PT            // P0 = j & 1 (diagonal col mux)
    LOP3.LUT P1, RZ, R21, 0x2, RZ, 0xc0, !PT            // P1 = j & 2 (diagonal col mux)
    LOP3.LUT P2, RZ, R21, 0x4, RZ, 0xc0, !PT            // P2 = j & 4 (diagonal col mux)
    FSEL R64, R64, R65, !P0                             // select col 0 or 1
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR56+0xa0], RZ   // release d_empty[1] early!
    FSEL R66, R66, R67, !P0                             // select col 2 or 3
    FSEL R69, R68, R69, !P0                             // select col 4 or 5
    FSEL R71, R70, R71, !P0                             // select col 6 or 7
    FSEL R64, R69, R64, P2                              // mux {0..1} vs {4..5}
    FSEL R67, R71, R66, P2                              // mux {2..3} vs {6..7}
    FSEL R64, R64, R67, !P1                             // final Tile 1 diagonal d[lane, j]
    SHFL.BFLY PT, R65, R64, 0x4, 0x1f                   // reduce j=0..7 (xor 4)
    FADD.FTZ R64, R64, R65                              // accumulate xor-4 sum
    SHFL.BFLY PT, R65, R64, 0x8, 0x1f                   // reduce j=0..7 (xor 8)
    FADD.FTZ R64, R64, R65                              // accumulate xor-8 sum
    SHFL.BFLY PT, R65, R64, 0x10, 0x1f                  // reduce j=0..7 (xor 16)
    FADD.FTZ R64, R64, R65                              // reduced Tile 1 FP32 dot product
    FADD.FTZ.RM R64, R64, -0.0                          // canonicalize +0.0f -> -0.0f
    SHFL.DOWN PT, R65, R64, 0x1, 0x1f                   // gather Tile 1 lane 1 -> R65
    SHFL.DOWN PT, R66, R64, 0x2, 0x1f                   // gather Tile 1 lane 2 -> R66
    SHFL.DOWN PT, R67, R64, 0x3, 0x1f                   // gather Tile 1 lane 3 -> R67
    IADD3 R24, R26, 0x40, RZ                            // peer part[1] offset (+0x40 B)
    IADD3 R24, P0, PT, R24, UR8, RZ                     // lo word of peer &part[1]
    IADD3.X R25, PT, PT, RZ, UR9, RZ, P0, !PT           // hi word of peer &part[1]
    @P4 STG.E.128.STRONG.GPU desc[UR42][R24.64], R64    // peer partial[1]
    xl_o1h_sec_c:
    // C. Launch bias[0/1] & gamma[0/1] (W4) AFTER Tile 1 drain so d_empty & partial[1] fire ASAP!
    USHF.L.U32 UR34, UR48, 0x1, URZ                     // h_prev_idx = 2*l (O)
    @UP3 UIADD3 UR34, UPT, UPT, UR34, 0x1, URZ          // h_prev_idx = 2*l + 1 (DOWN)
    UIADD3 UR35, UPT, UPT, UR34, 0x1, URZ               // h_dst_idx = h_prev_idx + 1
    UIMAD UR36, UR34, 0x2000, UR54                      // h_prev base in ActSet
    UIADD3 UR36, UPT, UPT, UR36, 0x01a000, URZ          // add h_buf offset (+0x01a000)
    UIADD3 UR36, UPT, UPT, UR36, UR37, URZ              // h_prev_off_0
    MOV R27, UR36                                       // R27 = h_prev_off_0 (live through Sec F!)
    USHF.L.U32 UR36, UR33, 0x1, URZ                     // UR36 = out_row_base_0 * 2 (live through Sec F!)
    UMOV UR37, 0x45c                                    // aux_offs[7] = o_b
    @UP3 UMOV UR37, 0x464                               // aux_offs[9] = down_b
    UIADD3 UR37, UPT, UPT, UR16, UR37, URZ              // SMEM addr of bias aux_offs
    LDS R28, [UR37]                                     // load bias base offset from SMEM
    LDS R29, [UR16+0x470]                               // aux_offs[12] = ln_w_all
    UIMAD UR37, UR48, 0xc80, UR36                       // layer * 3200 B + row*2
    IADD3 R28, R28, UR37, RZ                            // bias_off_0
    UIMAD UR37, UR35, 0xc80, UR36                       // h_dst * 3200 B + row*2
    IADD3 R29, R29, UR37, RZ                            // gamma_off_0
    IADD3 R50, P0, PT, R28, UR38, RZ                    // lo word of &bias[0]
    IADD3.X R51, PT, PT, RZ, UR39, RZ, P0, !PT          // hi word of &bias[0]
    IADD3 R52, P0, PT, R29, UR38, RZ                    // lo word of &gamma[0]
    IADD3.X R53, PT, PT, RZ, UR39, RZ, P0, !PT          // hi word of &gamma[0]
    BRA.U UP1, xl_o1h_load_1t                           // 1-tile DOWN loads bias/gamma[0] only
    @P4 LDG.E.64 R44, desc[UR42][R50.64] {S4 W4 R- B-}  // bias[0]
    @P4 LDG.E.64 R76, desc[UR42][R50.64+0x20] {S4 W4 R- B1} // bias[1] (B1 already drained -> 0 cycles!)
    @P4 LDG.E.64 R46, desc[UR42][R52.64] {S4 W4 R- B5}  // gamma[0]
    @P4 LDG.E.64 R78, desc[UR42][R52.64+0x20] {S1 W4 R- B-} // gamma[1]
    BRA.U xl_o1h_sec_d                                  // proceed to 4-load sentinel poll
    xl_o1h_load_1t:
    @P4 LDG.E.64 R44, desc[UR42][R50.64] {S4 W4 R- B-}  // bias[0] (1-tile DOWN)
    @P4 LDG.E.64 R46, desc[UR42][R52.64] {S1 W4 R- B5}  // gamma[0] (1-tile DOWN)
    xl_o1h_sec_d:
    // D. Parallel 4-load poll (W0..W3, NO B4/B5!).
    ISETP.EQ.U32.AND P0, PT, RZ, RZ, P4                 // P0 = lane 0 polls peer partial[0]
    ISETP.EQ.U32.AND P1, PT, RZ, RZ, P4                 // P1 = lane 0 polls local h_prev[0]
    UMOV UR37, URZ                                      // default is_2tile = 0
    @!UP1 UMOV UR37, 0x1                                // is_2tile = 1 when !is_1tile
    ISETP.NE.U32.AND P2, PT, RZ, UR37, P4               // Tile 1 peer poll iff !is_1tile
    ISETP.NE.U32.AND P6, PT, RZ, UR37, P4               // Tile 1 h_prev poll iff !is_1tile
    xl_o1h_poll4:
    @P0 LDG.E.128.STRONG.GPU R36, [R26.U32+UR10] {S4 W0 R- B0,1,2,3} // poll peer part[0] (W0, 128b)
    @P1 LDG.E.128.STRONG.GPU R40, [R27.U32+UR10] {S4 W1 R- B-} // poll own h_prev[0] (W1, 128b)
    @P2 LDG.E.128.STRONG.GPU R68, [R26.U32+UR10+0x40] {S4 W2 R- B-} // poll peer part[1] (W2, 128b)
    @P6 LDG.E.128.STRONG.GPU R72, [R27.U32+UR10+0x40] {S1 W3 R- B-} // poll own h_prev[1] (W3, 128b)
    @P0 VIMNMX3.U32 R24, R36, R37, R38, PT              // min u32 peer part[0] words 0..2
    @P1 VIMNMX3.U32 R25, R40, R41, R42, PT              // min u32 h_prev[0] words 0..2
    @P2 VIMNMX3.U32 R28, R68, R69, R70, PT              // min u32 peer part[1] words 0..2
    @P6 VIMNMX3.U32 R29, R72, R73, R74, PT              // min u32 h_prev[1] words 0..2
    @P0 VIMNMX3.U32 R24, R24, R39, R24, PT              // min u32 with word 3 (0 iff unwritten)
    @P1 VIMNMX3.U32 R25, R25, R43, R25, PT              // min u32 with word 3 (0 iff unwritten)
    @P2 VIMNMX3.U32 R28, R28, R71, R28, PT              // min u32 with word 3 (0 iff unwritten)
    @P6 VIMNMX3.U32 R29, R29, R75, R29, PT              // min u32 with word 3 (0 iff unwritten)
    @P0 ISETP.EQ.U32.AND P0, PT, R24, RZ, P0            // P0 = peer part[0] still 0
    @P1 ISETP.EQ.U32.AND P1, PT, R25, RZ, P1            // P1 = h_prev[0] still 0
    @P2 ISETP.EQ.U32.AND P2, PT, R28, RZ, P2            // P2 = peer part[1] still 0
    @P6 ISETP.EQ.U32.AND P6, PT, R29, RZ, P6            // P6 = h_prev[1] still 0
    @P0 BRA.U.ANY xl_o1h_poll4                          // retry if peer part[0] unwritten
    @P1 BRA.U.ANY xl_o1h_poll4                          // retry if h_prev[0] unwritten
    @P2 BRA.U.ANY xl_o1h_poll4                          // retry if peer part[1] unwritten
    @P6 BRA.U.ANY xl_o1h_poll4                          // retry if h_prev[1] unwritten
    // E. Separate Tile 0 / Tile 1 so 1-tile DOWN skips Tile 1 & Tile 0 h_scaled[0] publishes ASAP!
    @P4 FADD.FTZ R32, R32, R36                          // Tile 0: own[0] + peer[0]
    @P4 FADD.FTZ R33, R33, R37                          // Tile 0: own[1] + peer[1]
    @P4 FADD.FTZ R34, R34, R38                          // Tile 0: own[2] + peer[2]
    @P4 FADD.FTZ R35, R35, R39                          // Tile 0: own[3] + peer[3]
    @P4 FADD.FTZ R32, R32, R40                          // Tile 0: + h_prev[0]
    @P4 FADD.FTZ R33, R33, R41                          // Tile 0: + h_prev[1]
    @P4 FADD.FTZ R34, R34, R42                          // Tile 0: + h_prev[2]
    @P4 FADD.FTZ R35, R35, R43                          // Tile 0: + h_prev[3]
    SHF.L.U32 R50, R44, 0x10, RZ                        // unpack bias[0] BF16 -> FP32
    LOP3.LUT  R51, R44, 0xffff0000, RZ, 0xc0, !PT       // unpack bias[1] BF16 -> FP32
    SHF.L.U32 R52, R45, 0x10, RZ                        // unpack bias[2] BF16 -> FP32
    LOP3.LUT  R53, R45, 0xffff0000, RZ, 0xc0, !PT       // unpack bias[3] BF16 -> FP32
    @P4 FADD.FTZ R32, R32, R50                          // Tile 0: + bias[0] (once post-AR)
    @P4 FADD.FTZ R33, R33, R51                          // Tile 0: + bias[1] (once post-AR)
    @P4 FADD.FTZ R34, R34, R52                          // Tile 0: + bias[2] (once post-AR)
    @P4 FADD.FTZ R35, R35, R53                          // Tile 0: + bias[3] (once post-AR)
    // Tile 0 h_scaled -> R48:49 (publish h_scaled[0] immediately!)
    SHF.L.U32 R54, R46, 0x10, RZ                        // unpack gamma[0] BF16 -> FP32
    LOP3.LUT  R55, R46, 0xffff0000, RZ, 0xc0, !PT       // unpack gamma[1] BF16 -> FP32
    SHF.L.U32 R56, R47, 0x10, RZ                        // unpack gamma[2] BF16 -> FP32
    LOP3.LUT  R57, R47, 0xffff0000, RZ, 0xc0, !PT       // unpack gamma[3] BF16 -> FP32
    FMUL.FTZ R54, R32, R54                              // Tile 0: h[0] * gamma[0]
    FMUL.FTZ R55, R33, R55                              // Tile 0: h[1] * gamma[1]
    FMUL.FTZ R56, R34, R56                              // Tile 0: h[2] * gamma[2]
    FMUL.FTZ R57, R35, R57                              // Tile 0: h[3] * gamma[3]
    F2FP.BF16.F32.PACK_AB R48, R55, R54                 // pack h_scaled[0..1] BF16x2
    F2FP.BF16.F32.PACK_AB R49, R57, R56                 // pack h_scaled[2..3] BF16x2
    HSET2.BF16_V2.EQ.AND R24, R48, RZ.H0_H0, PT         // detect +0.0 BF16 in R48
    HSET2.BF16_V2.EQ.AND R25, R49, RZ.H0_H0, PT         // detect +0.0 BF16 in R49
    LOP3.LUT R48, R48, 0x80008000, R24, 0xf8, !PT       // canonicalize R48 +0.0 -> -0.0
    LOP3.LUT R49, R49, 0x80008000, R25, 0xf8, !PT       // canonicalize R49 +0.0 -> -0.0
    UIMAD UR37, UR35, 0x1000, UR54                      // h_scaled[h_dst] base in ActSet
    UIADD3 UR37, UPT, UPT, UR37, 0x0dc000, URZ          // add h_scaled offset (+0x0dc000)
    UIADD3 UR37, UPT, UPT, UR37, UR36, URZ              // h_scaled[h_dst] + out_row_base_0*2
    MOV R24, UR37                                       // move h_scaled[0] offset to R24
    IADD3 R50, P0, PT, R24, UR10, RZ                    // lo word of &h_scaled[0]
    IADD3.X R51, PT, PT, RZ, UR11, RZ, P0, !PT          // hi word of &h_scaled[0]
    @P4 STG.E.64.STRONG.GPU desc[UR42][R50.64], R48     // own h_scaled[0] (L2::evict_last)
    BRA.U UP1, xl_o1h_1t_retire_t1                      // 1-tile DOWN retires unused R76/R78
    // Tile 1 fuse + h_scaled[1] -> R58:59 (skipped on 1-tile DOWN!)
    @P4 FADD.FTZ R64, R64, R68                          // Tile 1: own[0] + peer[0]
    @P4 FADD.FTZ R65, R65, R69                          // Tile 1: own[1] + peer[1]
    @P4 FADD.FTZ R66, R66, R70                          // Tile 1: own[2] + peer[2]
    @P4 FADD.FTZ R67, R67, R71                          // Tile 1: own[3] + peer[3]
    @P4 FADD.FTZ R64, R64, R72                          // Tile 1: + h_prev[0]
    @P4 FADD.FTZ R65, R65, R73                          // Tile 1: + h_prev[1]
    @P4 FADD.FTZ R66, R66, R74                          // Tile 1: + h_prev[2]
    @P4 FADD.FTZ R67, R67, R75                          // Tile 1: + h_prev[3]
    SHF.L.U32 R52, R76, 0x10, RZ                        // unpack Tile 1 bias[0] BF16 -> FP32
    LOP3.LUT  R53, R76, 0xffff0000, RZ, 0xc0, !PT       // unpack Tile 1 bias[1] BF16 -> FP32
    SHF.L.U32 R54, R77, 0x10, RZ                        // unpack Tile 1 bias[2] BF16 -> FP32
    LOP3.LUT  R55, R77, 0xffff0000, RZ, 0xc0, !PT       // unpack Tile 1 bias[3] BF16 -> FP32
    @P4 FADD.FTZ R64, R64, R52                          // Tile 1: + bias[0] (once post-AR)
    @P4 FADD.FTZ R65, R65, R53                          // Tile 1: + bias[1] (once post-AR)
    @P4 FADD.FTZ R66, R66, R54                          // Tile 1: + bias[2] (once post-AR)
    @P4 FADD.FTZ R67, R67, R55                          // Tile 1: + bias[3] (once post-AR)
    SHF.L.U32 R54, R78, 0x10, RZ                        // unpack Tile 1 gamma[0] BF16 -> FP32
    LOP3.LUT  R55, R78, 0xffff0000, RZ, 0xc0, !PT       // unpack Tile 1 gamma[1] BF16 -> FP32
    SHF.L.U32 R56, R79, 0x10, RZ                        // unpack Tile 1 gamma[2] BF16 -> FP32
    LOP3.LUT  R57, R79, 0xffff0000, RZ, 0xc0, !PT       // unpack Tile 1 gamma[3] BF16 -> FP32
    FMUL.FTZ R54, R64, R54                              // Tile 1: h[0] * gamma[0]
    FMUL.FTZ R55, R65, R55                              // Tile 1: h[1] * gamma[1]
    FMUL.FTZ R56, R66, R56                              // Tile 1: h[2] * gamma[2]
    FMUL.FTZ R57, R67, R57                              // Tile 1: h[3] * gamma[3]
    F2FP.BF16.F32.PACK_AB R58, R55, R54                 // pack Tile 1 h_scaled[0..1] BF16x2
    F2FP.BF16.F32.PACK_AB R59, R57, R56                 // pack Tile 1 h_scaled[2..3] BF16x2
    HSET2.BF16_V2.EQ.AND R24, R58, RZ.H0_H0, PT         // detect +0.0 BF16 in R58
    HSET2.BF16_V2.EQ.AND R25, R59, RZ.H0_H0, PT         // detect +0.0 BF16 in R59
    LOP3.LUT R58, R58, 0x80008000, R24, 0xf8, !PT       // canonicalize R58 +0.0 -> -0.0
    LOP3.LUT R59, R59, 0x80008000, R25, 0xf8, !PT       // canonicalize R59 +0.0 -> -0.0
    @P4 STG.E.64.STRONG.GPU desc[UR42][R50.64+0x20], R58 // own h_scaled[1] (L2::evict_last)
    xl_o1h_after_t1_hs:
    // Early ln_part: compute {s1,s2} & publish ln_part BEFORE h_buf[0/1] STGs!
    @P4 FADD.FTZ R36, R32, R33                          // Tile 0 s1 = h[0] + h[1]
    @P4 FADD.FTZ R38, R34, R35                          // Tile 0 s1_hi = h[2] + h[3]
    @P4 FADD.FTZ R36, R36, R38                          // Tile 0 partial sum s1
    @P4 FMUL.FTZ R37, R32, R32                          // Tile 0 s2 = h[0]^2
    @P4 FFMA.FTZ R37, R33, R33, R37                     // Tile 0 s2 += h[1]^2
    @P4 FFMA.FTZ R37, R34, R34, R37                     // Tile 0 s2 += h[2]^2
    @P4 FFMA.FTZ R37, R35, R35, R37                     // Tile 0 s2 += h[3]^2
    BRA.U UP1, xl_o1h_sec_g                             // 1-tile DOWN skips Tile 1 {s1, s2}
    @P4 FADD.FTZ R68, R64, R65                          // Tile 1 s1 = h[0] + h[1]
    @P4 FADD.FTZ R70, R66, R67                          // Tile 1 s1_hi = h[2] + h[3]
    @P4 FADD.FTZ R68, R68, R70                          // Tile 1 partial sum s1
    @P4 FMUL.FTZ R69, R64, R64                          // Tile 1 s2 = h[0]^2
    @P4 FFMA.FTZ R69, R65, R65, R69                     // Tile 1 s2 += h[1]^2
    @P4 FFMA.FTZ R69, R66, R66, R69                     // Tile 1 s2 += h[2]^2
    @P4 FFMA.FTZ R69, R67, R67, R69                     // Tile 1 s2 += h[3]^2
    xl_o1h_sec_g:
    // G. Single w811_bar reduction -> OWN DIE ONLY ln_part[2*l+1][tile_0 + q] (preserve R27/R32..35/R64..67!).
    USHF.L.U32 UR37, UR31, 0x6, URZ                     // red_slot * 0x40
    ULEA UR36, UR18, UR37, 0x3                          // + q * 8
    UIADD3 UR36, UPT, UPT, UR16, UR36, URZ              // add SMEM base UR16
    @P4 STS.64 [UR36+0x680], R36                        // Tile 0 {s1,s2}
    @P4 STS.64 [UR36+0x6a0], R68                        // Tile 1 {s1,s2}
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x118], RZ  // w811_bar (mbar[35])
    MOV R25, UR30                                       // move w811_bar phase bit to R25
    xl_o1h_wait_bar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x118], R25 // poll w811_bar (all 4 warps wrote s1,s2)
    @!P0 BRA.U.ANY xl_o1h_wait_bar                      // spin until all 4 warps arrive
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT   // flip w811_bar phase bit
    UISETP.LT.U32.AND UP6, UPT, UR18, 0x2, !UP1         // 2-tile: q in {0, 1}
    UISETP.EQ.U32.OR  UP6, UPT, UR18, URZ, UP6          // 1-tile: q == 0 ONLY!
    BRA.U !UP6, xl_o1h_adv_red                          // non-owner warps skip ln_part store
    USHF.L.U32 UR37, UR31, 0x6, URZ                     // red_slot * 0x40
    USHF.L.U32 UR36, UR18, 0x5, URZ                     // q * 0x20
    UIADD3 UR37, UPT, UPT, UR37, UR36, URZ              // ln_red_smem slot + q offset
    UIADD3 UR37, UPT, UPT, UR16, UR37, URZ              // &ln_red_smem[red_slot][q][0]
    @P5 SHF.L.U32 R24, R17, 0x3, RZ                     // lane * 8 (lanes 0..3)
    @P5 LDS.64 R36, [R24+UR37+0x680]                    // load 4 warps' {s1, s2} pairs
    SHFL.BFLY PT, R38, R36, 0x2, 0x1f                   // reduce s1 xor 2
    SHFL.BFLY PT, R39, R37, 0x2, 0x1f                   // reduce s2 xor 2
    FADD.FTZ R36, R36, R38                              // accumulate s1
    FADD.FTZ R37, R37, R39                              // accumulate s2
    SHFL.BFLY PT, R38, R36, 0x1, 0x1f                   // reduce s1 xor 1
    SHFL.BFLY PT, R39, R37, 0x1, 0x1f                   // reduce s2 xor 1
    FADD.FTZ R36, R36, R38                              // tile s1 in R36
    FADD.FTZ R37, R37, R39                              // tile s2 in R37
    ULEA UR36, UR35, UR54, 0xa                          // ln_part[h_dst] base in ActSet
    UIADD3 UR36, UPT, UPT, UR36, 0x1000, URZ            // add ln_part offset (+0x1000)
    UIADD3 UR37, UPT, UPT, UR49, UR18, URZ              // tile_0 + q
    @P4 FADD2.FTZ.RM R36, R36.F32x2.HI_LO, -0.0         // canonicalize {s1,s2} +0.0f -> -0.0f
    ULEA UR36, UR37, UR36, 0x3                          // ln_part[h_dst][tile_0 + q] offset
    MOV R24, UR36                                       // move ln_part offset to R24
    IADD3 R50, P0, PT, R24, UR10, RZ                    // use R50:51 (keep R27 = h_prev_off_0!)
    IADD3.X R51, PT, PT, RZ, UR11, RZ, P0, !PT          // hi word of &ln_part[h_dst][tile]
    @P4 STG.E.64.STRONG.GPU desc[UR42][R50.64], R36     // own ln_part ONLY (L2::evict_last)
    xl_o1h_adv_red:
    UIADD3 UR31, UPT, UPT, UR31, 0x1, URZ               // red_slot++
    ULOP3.LUT UR31, UR31, 0x3, URZ, 0xc0, !UPT          // red_slot &= 3
    // Deferred canonicalize & own h_buf[0/1] STG (after ln_part unblocks W15!)
    @P4 FADD2.FTZ.RM R32, R32.F32x2.HI_LO, -0.0         // canonicalize h_buf[0..1] +0.0f -> -0.0f
    @P4 FADD2.FTZ.RM R34, R34.F32x2.HI_LO, -0.0         // canonicalize h_buf[2..3] +0.0f -> -0.0f
    IADD3 R28, R27, 0x2000, RZ                          // h_dst offset = h_prev + 0x2000
    IADD3 R28, P0, PT, R28, UR10, RZ                    // lo word of &h_buf[h_dst][row]
    IADD3.X R29, PT, PT, RZ, UR11, RZ, P0, !PT          // hi word of &h_buf[h_dst][row]
    @P4 STG.E.128.STRONG.GPU desc[UR42][R28.64], R32    // store own h_buf[0] (L2::evict_last)
    BRA.U UP1, xl_tq_dequeue                            // 1-tile DOWN done -> dequeue next
    @P4 FADD2.FTZ.RM R64, R64.F32x2.HI_LO, -0.0         // canonicalize Tile 1 h_buf[0..1]
    @P4 FADD2.FTZ.RM R66, R66.F32x2.HI_LO, -0.0         // canonicalize Tile 1 h_buf[2..3]
    @P4 STG.E.128.STRONG.GPU desc[UR42][R28.64+0x40], R64 // store own h_buf[1] (L2::evict_last)
    BRA.U xl_tq_dequeue                                 // dequeue next TaskDesc
    xl_o1h_1t_retire_t1:
    IADD3 R52, R76, R78, RZ                             // retire static CFG WAW on R76/R78 (B4 already drained!)
    BRA.U xl_o1h_after_t1_hs                            // rejoin after Tile 1 h_scaled

    // ---- Epilogue 6F: Amortized Previous-Step ActSet Zeroing (overlapped with KIND_LM streaming) ----
    xl_w811_zero_prev_actset:
    UIADD3 UR40, UPT, UPT, UR52, -0x1, URZ              // prev_step = step - 1
    ULOP3.LUT UR40, UR40, 0xff, URZ, 0xc0, !UPT         // prev_step & 0xff index
    USHF.L.U32 UR40, UR40, 0x2, URZ                     // * 4 B offset into step_zero_arr
    USHF.L.U32 UR55, UR6, 0x1, URZ                      // target count = 2 * die_sms (W8 + W15)
    MOV R24, UR40                                       // move byte offset to R24
    xl_w811_wait_sz_prev:
    @P4 LDG.E.STRONG.GPU R26, [R24.U32+UR10+0x200]      // poll step_zero_arr[prev_step]
    ISETP.LT.U32.AND P0, PT, R26, UR55, P4              // all CTAs finished prev_step?
    @P0 BRA.U.ANY xl_w811_wait_sz_prev                  // spin until safe to zero ActSet[prev]
    UIADD3 UR40, UPT, UPT, UR52, -0x2, URZ              // prev2 = step - 2
    ULOP3.LUT UR40, UR40, 0xff, URZ, 0xc0, !UPT         // prev2 & 0xff index
    USHF.L.U32 UR40, UR40, 0x2, URZ                     // * 4 B offset into step_zero_arr
    MOV R24, UR40                                       // move byte offset to R24
    ULOP3.LUT UR40, UR25, UR18, URZ, 0xfc, !UPT         // my_rank | q (0 iff CTA 0, W8)
    ISETP.EQ.U32.AND P0, PT, RZ, UR40, P4               // P0 = (CTA 0 && W8 && lane 0)
    @P0 STG.E.STRONG.GPU [R24.U32+UR10+0x200], RZ       // clear stale step_zero_arr[step-2]
    UIADD3 UR40, UPT, UPT, UR52, -0x1, URZ              // prev_step = step - 1
    ULOP3.LUT UR40, UR40, 0x1, URZ, 0xc0, !UPT          // parity of ActSet[step-1]
    UIMAD UR55, UR40, 0x2e0000, URZ                     // parity * 0x2e0000 stride
    UIADD3 UR55, UPT, UPT, UR55, 0x1000, URZ            // add ActSet base (+0x1000)
    USHF.L.U32 UR40, UR18, 0x5, URZ                     // q * 32 u128 warp stride
    IADD3 R26, R17, UR40, RZ                            // idx = q*32 + lane
    MOV R27, UR25                                       // move my_rank to R27
    SHF.L.U32 R27, R27, 0x7, RZ                         // my_rank * 128 u128 CTA stride
    IADD3 R26, R26, R27, RZ                             // start u128 idx for this thread
    USHF.L.U32 UR40, UR6, 0x7, URZ                      // grid stride = die_sms * 128 u128s
    xl_w811_zero_loop:
    ISETP.LT.U32.AND P0, PT, R26, 0x2e000, PT           // idx < 0x2e000 (2.875 MiB / 16 B)?
    SHF.L.U32 R28, R26, 0x4, RZ                         // idx * 16 B byte offset
    IADD3 R28, R28, UR55, RZ                            // offset inside ActSet[step-1]
    IADD3 R26, R26, UR40, RZ                            // advance idx by grid stride
    IADD3 R28, P1, PT, R28, UR10, RZ                    // lo word of target addr
    IADD3.X R29, PT, PT, RZ, UR11, RZ, P1, !PT          // hi word of target addr
    @P0 STG.E.128.STRONG.GPU desc[UR42][R28.64], RZ     // keep ActSet[step-1] L2-pinned across LM!
    @P0 BRA.U.ANY xl_w811_zero_loop                     // loop until ActSet[step-1] zeroed
    FENCE.VIEW.ASYNC.G {S- W0 R- B-}                    // drain zero STGs (SB0) before LM finishes
    DEPBAR.LE SB0, 0x0                                  // wait SB0 before recording zeroed_step!
    ERRBAR                                              // drain warp LSU store buffer
    UMOV UR32, UR52                                     // record zeroed_step = step
    BRA.U xl_w811_after_zero                            // resume KIND_LM dispatch

    // =================================================================================================================
    // Epilogue 6G: STEP_END / DONE — Zero-MEMBAR Symmetric Argmax & 4-Warp Embedding Lookup (step+1)
    // =================================================================================================================
    // Converts {val, tok} into sortable 64b `(val_key, ~tok)`, runs intra-die ATOMG.E.MAX (`die_best`), elects
    // last CTA/die, exchanges across Die 0 <-> Die 1 (`argmax_peer`), writes `out_tokens[step]` (Die 0), and
    // on the owning die immediately performs 4-warp local-first `wte + wpe` lookup to BOTH dies for step+1.
    xl_w811_step_end:
    MOV R32, UR26                                       // move running best_val to R32
    MOV R33, UR27                                       // move running best_tok to R33
    LOP3.LUT R33, R33, 0xffffffff, RZ, 0x3c, !PT        // bitwise invert tok (~tok for tie-break)
    FADD.FTZ R32, R32, RZ                               // canonicalize -0.0 -> +0.0 for tie-breaks
    SHF.R.S32.HI R34, RZ, 0x1f, R32                     // sign-extend sign bit of best_val
    LOP3.LUT R34, R34, 0x80000000, RZ, 0xfc, !PT        // order-preserving key mask (0x80000000+)
    LOP3.LUT R32, R32, R34, RZ, 0x3c, !PT               // sortable u32 key for IEEE-754 float
    ULOP3.LUT UR35, UR52, 0x1, URZ, 0xc0, !UPT          // step parity = step & 1
    USHF.L.U32 UR36, UR35, 0x3, URZ                     // parity * 8 B (u64 argmax slots)
    USHF.L.U32 UR37, UR35, 0x2, URZ                     // parity * 4 B (u32 counter slots)
    MOV R30, UR36                                       // move u64 slot offset to R30
    MOV R31, UR37                                       // move u32 slot offset to R31
    MOV R34, R33                                        // lo word of 64b argmax = ~tok
    MOV R35, R32                                        // hi word of 64b argmax = sortable val
    @P4 ATOMG.E.MAX.64.STRONG.GPU PT, R36, [R30.U32+UR10+0x700], R34 // intra-die MAX into die_best[par]
    LDCU.64 UR26, c[0x3][0x860]                         // reset running best to {-1e30f, 0}
    ISETP.EQ.U32.AND P0, PT, R36, R36, P4               // RAW dep: wait L2 ACK of ATOMG.MAX.64!
    @P0 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x118], RZ  // w811_bar (mbar[35])
    MOV R25, UR30                                       // move w811_bar phase bit to R25
    xl_w811_se_bar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x118], R25 // poll w811_bar (all 4 warps updated MAX)
    @!P0 BRA.U.ANY xl_w811_se_bar                       // spin until all 4 warps arrive
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT   // flip w811_bar phase bit
    MOV R25, 0x1                                        // increment = 1
    @P3 ATOMG.E.ADD.STRONG.GPU PT, R36, [R31.U32+UR10+0x780], R25 // bump intra-die argmax_arr[par]
    @P3 IADD3 R36, R36, 0x1, RZ                         // arrived count = prev + 1
    @P3 ISETP.EQ.U32.AND P0, PT, R36, UR6, PT           // is this CTA the last CTA on die?
    @P3 SEL R36, R25, RZ, P0                            // R36 = is_last_cta (0 or 1)
    @P3 STS [UR16+0xa54], R36                           // publish is_last_cta to SMEM +0xa54
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x118], RZ  // w811_bar: broadcast is_last_cta to W8..11
    MOV R25, UR30                                       // move w811_bar phase bit to R25
    xl_w811_se_bar2:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x118], R25 // poll w811_bar (is_last_cta broadcast)
    @!P0 BRA.U.ANY xl_w811_se_bar2                      // spin until all 4 warps read flag
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT   // flip w811_bar phase bit
    LDS R36, [UR16+0xa54]                               // load uniform is_last_cta flag
    R2UR UR38, R36                                      // broadcast is_last_cta to UR38
    UISETP.NE.U32.AND UP0, UPT, UR38, URZ, UPT          // UP0 = is_last_cta (uniform across W8..11!)
    UISETP.EQ.U32.AND UP2, UPT, UR47, 0x7, UPT          // UP2 = KIND_DONE
    BRA.U UP0, xl_w811_last_cta                         // last CTA runs cross-die exchange
    BRA.U UP2, xl_teardown                              // non-last CTA exits on KIND_DONE
    BRA.U xl_w811_se_wait_amx                           // non-last CTA waits argmax_done

    xl_w811_last_cta:
    UISETP.EQ.U32.AND UP6, UPT, UR18, URZ, UPT          // q == 0 (W8)?
    BRA.U !UP6, xl_w811_last_nonw8                      // W9..11 wait for winning token_id
    MOV R25, 0x1                                        // restore R25=1 after xl_w811_se_bar2 phase check!
    LDG.E.64.STRONG.GPU R36, [R30.U32+UR10+0x700]       // load own die_best[par] (all lanes)
    @P4 ATOMG.E.EXCH.64.STRONG.GPU PT, RZ, [R30.U32+UR8+0x680], R36 // publish own best to peer +0x680
    xl_w811_wait_peer_best:
    LDG.E.64.STRONG.GPU R38, [R30.U32+UR10+0x680]       // sentinel-poll own +0x680 (written by peer!)
    LOP3.LUT P0, RZ, R38, R39, RZ, 0xfc, !PT            // (lo | hi) != 0 (~tok always non-zero!)
    @!P0 BRA.U.ANY xl_w811_wait_peer_best               // exits once all 32 lanes read non-zero
    ISETP.GE.U32.AND P0, PT, R36, R38, PT               // lo: own ~tok >= peer ~tok?
    ISETP.GE.U32.AND.EX P0, PT, R37, R39, PT, P0        // 64b unsigned: own >= peer (lower tok wins)
    SEL R36, R36, R38, P0                               // winning ~tok in R36
    LOP3.LUT R36, R36, 0xffffffff, RZ, 0x3c, !PT        // un-invert winning token_id
    UISETP.EQ.U32.AND UP1, UPT, UR24, URZ, UPT          // UP1 = (side == 0, writes out_tokens)
    BRA.U !UP1, xl_w811_skip_tok_wr                     // Die 1 skips out_tokens write
    LDCU.64 UR40, c[0x0][0x5c0]                         // load out_tokens global ptr
    USHF.L.U32 UR46, UR52, 0x2, URZ                     // step * 4 B offset
    MOV R27, UR46                                       // move byte offset to R27
    FENCE.VIEW.ASYNC.G {S- W0 R- B-}                    // drain prior stores (SB0) before token write
    DEPBAR.LE SB0, 0x0                                  // wait SB0 completion
    ERRBAR                                              // drain warp LSU store buffer
    @P4 STG.E.STRONG.GPU [R27.U32+UR40], R36            // Die 0 writes out_tokens[step]
    xl_w811_skip_tok_wr:
    BRA.U UP2, xl_w811_done_publish                     // KIND_DONE publishes completion & exits
    @P4 STG.E.64.STRONG.GPU [R30.U32+UR10+0x700], RZ    // clear die_best[par] for next parity
    @P4 STG.E.64.STRONG.GPU [R30.U32+UR10+0x680], RZ    // clear argmax_peer[par] for next parity
    @P4 STG.E.STRONG.GPU    [R31.U32+UR10+0x780], RZ    // clear argmax_arr[par] for next parity
    @P4 STG.E.STRONG.GPU    [R31.U32+UR10+0x800], RZ    // clear both_dies[par] for next parity
    @P4 STS [UR16+0xa54], R36                           // publish winning token_id to W9..11
    BRA.U xl_w811_last_bar                              // sync winning token_id to W9..11
    xl_w811_last_nonw8:
    BRA.U UP2, xl_teardown                              // KIND_DONE: W9..11 join teardown directly!
    xl_w811_last_bar:
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x118], RZ  // w811_bar: W8..11 sync winning token_id!
    MOV R25, UR30                                       // move w811_bar phase bit to R25
    xl_w811_last_bar_wait:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x118], R25 // poll w811_bar (token_id broadcast)
    @!P0 BRA.U.ANY xl_w811_last_bar_wait                // spin until W9..11 see winning token
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT   // flip w811_bar phase bit
    LDS R36, [UR16+0xa54]                               // winning token_id (all 4 warps!)
    UIADD3 UR40, UPT, UPT, UR52, 0x1, URZ               // next_step = step + 1
    ULOP3.LUT UR41, UR40, 0x1, URZ, 0xc0, !UPT          // next_step parity = (step + 1) & 1
    R2UR UR38, R36                                      // broadcast winning token_id to UR38
    UISETP.GE.U32.AND UP1, UPT, UR38, 0x6230, UPT       // token_id >= 25136 (lives on Die 1)?
    UMOV UR35, URZ                                      // default owner_die = 0
    @UP1 UMOV UR35, 0x1                                 // owner_die = 1 if token >= 25136
    UISETP.EQ.U32.AND UP1, UPT, UR35, UR24, UPT         // does this die own winning token_id?
    BRA.U !UP1, xl_w811_se_wait_amx                     // non-owning die waits for argmax_done
    UIMAD UR47, UR24, -0x6230, UR38                     // local_tok = tok - side*25136 (preserve UR44:45!)
    USHF.R.U32.HI UR46, URZ, 0x4, UR47                  // tok_tile = local_tok >> 4 (16 rows)
    ULOP3.LUT UR47, UR47, 0xf, URZ, 0xc0, !UPT          // tok_row = local_tok & 15
    USHF.L.U32 UR50, UR24, 0x3, URZ                     // side * 8 B offset
    LDCU.64 UR48, c[0x0][0x5d0]                         // load {lm_off_d0_256, lm_off_d1_256}
    UISETP.EQ.U32.AND UP2, UPT, UR24, URZ, UPT          // UP2 = (side == 0)
    USEL UR48, UR48, UR49, UP2                          // select own lm_off_256
    LDCU.64 UR50, c[0x0][UR50+0x580]                    // load w_own base pointer
    UIMAD.WIDE.U32 UR50, UR48, 0x100, UR50              // w_own + lm_off_256 * 256
    UIMAD.WIDE.U32 UR50, UR46, 0xc800, UR50             // + tok_tile * 200 * 256 B (wte row tile)
    UIMAD UR54, UR41, 0x2e0000, URZ                     // next_parity * 0x2e0000 stride
    UIADD3 UR54, UPT, UPT, UR54, 0x1000, URZ            // next_set_off
    UIADD3 UR55, UPT, UPT, UR54, 0x01a000, URZ          // next h_buf[0]
    UIADD3 UR59, UPT, UPT, UR54, 0x0dc000, URZ          // next h_scaled[0]
    LDCU.64 UR38, c[0x0][0x590]                         // aux ptr (preserve UR28 w011_bar_phase!)
    LDCU UR35, c[0x0][0x5dc]                            // load prompt pos from c[0x0][0x5dc]
    UIADD3 UR35, UPT, UPT, UR35, UR40, URZ              // pos + step + 1
    LDS R26, [UR16+0x468]                               // aux_offs[10] = wpe
    LDS R27, [UR16+0x470]                               // aux_offs[12] = ln_w_all (row 0 = ln_1_w[0])
    UIMAD UR35, UR35, 0xc80, URZ                        // next_pos * 3200 B wpe row offset
    IADD3 R26, R26, UR35, RZ                            // byte offset into aux for wpe[next_pos]
    USHF.R.U32.HI UR56, URZ, 0x2, UR47                  // q_tmem = tok_row >> 2
    ULOP3.LUT UR57, UR47, 0x3, URZ, 0xc0, !UPT          // r4 = tok_row & 3
    USHF.L.U32 UR58, UR56, 0x5, URZ                     // 32 * q_tmem
    UISETP.EQ.U32.AND UP1, UPT, UR24, URZ, UPT          // side == 0?
    UMOV UR40, URZ                                      // stage1 add when c >= 104: D0=0x6800, D1=0
    UMOV UR41, 0x6000                                   // stage1 add when c <  104: D0=0,      D1=0x6000
    @UP1 UMOV UR40, 0x6800                              // D0: stage1 add +0x6800 when c >= 104
    @UP1 UMOV UR41, URZ                                 // D0: stage1 add 0 when c < 104
    USHF.L.U32 UR46, UR18, 0x5, URZ                     // q * 32
    IADD3 R33, R17, UR46, RZ                            // c = q * 32 + lane (0..127 across W8..11!)
    // ---- 4-Warp Parallel 2-Iter Embedding Lookup (Local-First 832/768 `wte` + `wpe` + `ln_1_w[0]`) ----
    xl_emb_loop:
    ISETP.LT.U32.AND P1, PT, R33, 0xc8, PT              // c < 200 (1600 / 8 BF16s per iter)
    ISETP.LT.U32.AND P2, PT, R33, 0x68, P1              // c < 104 (Die 0 half [0..831])
    ISETP.GE.U32.AND P6, PT, R33, 0x68, P1              // c >= 104 (Die 1 half [832..1599])
    IADD3 R34, R33, -0x68, RZ                           // c - 104 (index inside 768 half)
    SEL R34, R34, R33, P6                               // ck = (c >= 104) ? (c - 104) : c
    SHF.R.U32.HI R35, RZ, 0x4, R34                      // wave = ck >> 4 (0..6)
    LOP3.LUT R37, R34, 0x8, RZ, 0xc0, !PT               // bit 3 of ck
    SHF.R.U32.HI R37, RZ, 0x3, R37                      // half = (ck >> 3) & 1
    LOP3.LUT R36, R34, 0x7, RZ, 0xc0, !PT               // j = ck & 7
    ISETP.LT.U32.AND P0, PT, R35, 0x6, PT               // wave < 6?
    SHF.L.U32 R38, R36, 0x2, RZ                         // j * 4
    IADD3 R39, R38, UR58, RZ                            // 32*q + 4*j
    IADD3 R39, R39, UR57, RZ                            // tmem_lane = 32*q + 4*j + r4
    SHF.L.U32 R36, R39, 0x4, RZ                         // tmem_lane * 16 B
    IADD3 R36, R36, 0x6000, RZ                          // half-wave offset
    SHF.L.U32 R39, R39, 0x5, RZ                         // tmem_lane * 32 B
    SHF.L.U32 R38, R35, 0xc, RZ                         // wave * 4096 B
    IADD3 R39, R39, R38, RZ                             // add wave offset
    SHF.L.U32 R38, R37, 0x4, RZ                         // half * 16 B
    IADD3 R39, R39, R38, RZ                             // full-wave offset
    SEL R39, R39, R36, P0                               // select full-wave vs half-wave offset
    MOV R36, UR40                                       // stage1 add when c >= 104
    MOV R37, UR41                                       // stage1 add when c < 104
    SEL R36, R36, R37, P6                               // D0: c>=104 +0x6800; D1: c<104 +0x6000
    IADD3 R39, R39, R36, RZ                             // final byte offset inside wte tile
    @P1 LDG.E.128 R40, [R39.U32+UR50]                   // 8 BF16s wte
    SHF.L.U32 R38, R33, 0x4, RZ                         // c * 16 B vector offset
    IADD3 R39, R38, R26, RZ                             // aux offset of wpe[next_pos][8c]
    @P1 LDG.E.128 R44, [R39.U32+UR38]                   // 8 BF16s wpe
    IADD3 R39, R38, R27, RZ                             // aux offset of ln_1_w[0][8c]
    @P1 LDG.E.128 R64, [R39.U32+UR38]                   // 8 BF16s ln_1_w[0]
    LOP3.LUT R49, R40, 0xffff0000, RZ, 0xc0, !PT        // unpack wte[1] BF16 -> FP32
    SHF.L.U32 R48, R40, 0x10, RZ                        // unpack wte[0] BF16 -> FP32
    LOP3.LUT R36, R44, 0xffff0000, RZ, 0xc0, !PT        // unpack wpe[1] BF16 -> FP32
    SHF.L.U32 R35, R44, 0x10, RZ                        // unpack wpe[0] BF16 -> FP32
    @P1 FADD.FTZ R48, R48, R35                          // h[0] = wte[0] + wpe[0]
    @P1 FADD.FTZ R49, R49, R36                          // h[1] = wte[1] + wpe[1]
    LOP3.LUT R51, R41, 0xffff0000, RZ, 0xc0, !PT        // unpack wte[3] BF16 -> FP32
    SHF.L.U32 R50, R41, 0x10, RZ                        // unpack wte[2] BF16 -> FP32
    LOP3.LUT R36, R45, 0xffff0000, RZ, 0xc0, !PT        // unpack wpe[3] BF16 -> FP32
    SHF.L.U32 R35, R45, 0x10, RZ                        // unpack wpe[2] BF16 -> FP32
    @P1 FADD.FTZ R50, R50, R35                          // h[2] = wte[2] + wpe[2]
    @P1 FADD.FTZ R51, R51, R36                          // h[3] = wte[3] + wpe[3]
    LOP3.LUT R53, R42, 0xffff0000, RZ, 0xc0, !PT        // unpack wte[5] BF16 -> FP32
    SHF.L.U32 R52, R42, 0x10, RZ                        // unpack wte[4] BF16 -> FP32
    LOP3.LUT R36, R46, 0xffff0000, RZ, 0xc0, !PT        // unpack wpe[5] BF16 -> FP32
    SHF.L.U32 R35, R46, 0x10, RZ                        // unpack wpe[4] BF16 -> FP32
    @P1 FADD.FTZ R52, R52, R35                          // h[4] = wte[4] + wpe[4]
    @P1 FADD.FTZ R53, R53, R36                          // h[5] = wte[5] + wpe[5]
    LOP3.LUT R55, R43, 0xffff0000, RZ, 0xc0, !PT        // unpack wte[7] BF16 -> FP32
    SHF.L.U32 R54, R43, 0x10, RZ                        // unpack wte[6] BF16 -> FP32
    LOP3.LUT R36, R47, 0xffff0000, RZ, 0xc0, !PT        // unpack wpe[7] BF16 -> FP32
    SHF.L.U32 R35, R47, 0x10, RZ                        // unpack wpe[6] BF16 -> FP32
    @P1 FADD.FTZ R54, R54, R35                          // h[6] = wte[6] + wpe[6]
    @P1 FADD.FTZ R55, R55, R36                          // h[7] = wte[7] + wpe[7]
    // Compute canonicalized BF16 h_scaled[0] = bf16(h * ln_1_w[0]) -> R68..71, store 16B to BOTH dies!
    LOP3.LUT R36, R64, 0xffff0000, RZ, 0xc0, !PT        // unpack ln_1_w[1] BF16 -> FP32
    SHF.L.U32 R35, R64, 0x10, RZ                        // unpack ln_1_w[0] BF16 -> FP32
    FMUL.FTZ R35, R48, R35                              // h[0] * ln_1_w[0]
    FMUL.FTZ R36, R49, R36                              // h[1] * ln_1_w[1]
    F2FP.BF16.F32.PACK_AB R68, R36, R35                 // pack h_scaled[0..1] BF16x2
    LOP3.LUT R36, R65, 0xffff0000, RZ, 0xc0, !PT        // unpack ln_1_w[3] BF16 -> FP32
    SHF.L.U32 R35, R65, 0x10, RZ                        // unpack ln_1_w[2] BF16 -> FP32
    FMUL.FTZ R35, R50, R35                              // h[2] * ln_1_w[2]
    FMUL.FTZ R36, R51, R36                              // h[3] * ln_1_w[3]
    F2FP.BF16.F32.PACK_AB R69, R36, R35                 // pack h_scaled[2..3] BF16x2
    LOP3.LUT R36, R66, 0xffff0000, RZ, 0xc0, !PT        // unpack ln_1_w[5] BF16 -> FP32
    SHF.L.U32 R35, R66, 0x10, RZ                        // unpack ln_1_w[4] BF16 -> FP32
    FMUL.FTZ R35, R52, R35                              // h[4] * ln_1_w[4]
    FMUL.FTZ R36, R53, R36                              // h[5] * ln_1_w[5]
    F2FP.BF16.F32.PACK_AB R70, R36, R35                 // pack h_scaled[4..5] BF16x2
    LOP3.LUT R36, R67, 0xffff0000, RZ, 0xc0, !PT        // unpack ln_1_w[7] BF16 -> FP32
    SHF.L.U32 R35, R67, 0x10, RZ                        // unpack ln_1_w[6] BF16 -> FP32
    FMUL.FTZ R35, R54, R35                              // h[6] * ln_1_w[6]
    FMUL.FTZ R36, R55, R36                              // h[7] * ln_1_w[7]
    F2FP.BF16.F32.PACK_AB R71, R36, R35                 // pack h_scaled[6..7] BF16x2
    HSET2.BF16_V2.EQ.AND R35, R68, RZ.H0_H0, PT         // detect +0.0 BF16 in R68
    LOP3.LUT R68, R68, 0x80008000, R35, 0xf8, !PT       // canonicalize R68 +0.0 -> -0.0
    HSET2.BF16_V2.EQ.AND R35, R69, RZ.H0_H0, PT         // detect +0.0 BF16 in R69
    LOP3.LUT R69, R69, 0x80008000, R35, 0xf8, !PT       // canonicalize R69 +0.0 -> -0.0
    HSET2.BF16_V2.EQ.AND R35, R70, RZ.H0_H0, PT         // detect +0.0 BF16 in R70
    LOP3.LUT R70, R70, 0x80008000, R35, 0xf8, !PT       // canonicalize R70 +0.0 -> -0.0
    HSET2.BF16_V2.EQ.AND R35, R71, RZ.H0_H0, PT         // detect +0.0 BF16 in R71
    LOP3.LUT R71, R71, 0x80008000, R35, 0xf8, !PT       // canonicalize R71 +0.0 -> -0.0
    IADD3 R39, R38, UR59, RZ                            // next h_scaled[0] byte offset
    @P1 STG.E.128.STRONG.GPU [R39.U32+UR10], R68        // write 8 BF16 h_scaled[0] to own die
    @P1 STG.E.128.STRONG.GPU [R39.U32+UR8],  R68        // write 8 BF16 h_scaled[0] to peer die
    // Canonicalize +0.0f -> -0.0f for all 8 h_buf floats!
    @P1 FADD2.FTZ.RM R48, R48.F32x2.HI_LO, -0.0         // canonicalize h[0..1] +0.0f -> -0.0f
    @P1 FADD2.FTZ.RM R50, R50.F32x2.HI_LO, -0.0         // canonicalize h[2..3] +0.0f -> -0.0f
    @P1 FADD2.FTZ.RM R52, R52.F32x2.HI_LO, -0.0         // canonicalize h[4..5] +0.0f -> -0.0f
    @P1 FADD2.FTZ.RM R54, R54.F32x2.HI_LO, -0.0         // canonicalize h[6..7] +0.0f -> -0.0f
    // Write FULL 1600 F32 h_buf[0] to BOTH dies (UR10:11 own, UR8:9 peer) at +0x01a000!
    SHF.L.U32 R38, R33, 0x5, RZ                         // c * 32 B byte offset (8 FP32)
    IADD3 R38, R38, UR55, RZ                            // next h_buf[0] byte offset
    @P1 STG.E.128.STRONG.GPU [R38.U32+UR10], R48        // write h[0..3] to own die h_buf[0]
    @P1 STG.E.128.STRONG.GPU [R38.U32+UR10+0x10], R52   // write h[4..7] to own die h_buf[0]
    @P1 STG.E.128.STRONG.GPU [R38.U32+UR8], R48         // write h[0..3] to peer die h_buf[0]
    @P1 STG.E.128.STRONG.GPU [R38.U32+UR8+0x10], R52    // write h[4..7] to peer die h_buf[0]
    // Per-8-elem (s1, s2), pair even+odd lanes via SHFL.DOWN(1) -> write 100 ln_part[0] pairs!
    @P1 FADD.FTZ R40, R48, R49                          // s1 = h[0] + h[1]
    @P1 FADD.FTZ R41, R50, R51                          // s1_mid = h[2] + h[3]
    @P1 FADD.FTZ R40, R40, R41                          // s1 = sum(h[0..3])
    @P1 FADD.FTZ R41, R52, R53                          // s1_hi = h[4] + h[5]
    @P1 FADD.FTZ R42, R54, R55                          // s1_top = h[6] + h[7]
    @P1 FADD.FTZ R41, R41, R42                          // s1_hi = sum(h[4..7])
    @P1 FADD.FTZ R40, R40, R41                          // s1 = sum(h[0..7])
    @P1 FMUL.FTZ R41, R48, R48                          // s2 = h[0]^2
    @P1 FFMA.FTZ R41, R49, R49, R41                     // s2 += h[1]^2
    @P1 FFMA.FTZ R41, R50, R50, R41                     // s2 += h[2]^2
    @P1 FFMA.FTZ R41, R51, R51, R41                     // s2 += h[3]^2
    @P1 FFMA.FTZ R41, R52, R52, R41                     // s2 += h[4]^2
    @P1 FFMA.FTZ R41, R53, R53, R41                     // s2 += h[5]^2
    @P1 FFMA.FTZ R41, R54, R54, R41                     // s2 += h[6]^2
    @P1 FFMA.FTZ R41, R55, R55, R41                     // s2 += h[7]^2
    SHFL.DOWN PT, R42, R40, 0x1, 0x1f                   // pair odd lane s1 into even lane
    SHFL.DOWN PT, R43, R41, 0x1, 0x1f                   // pair odd lane s2 into even lane
    @P1 FADD.FTZ R40, R40, R42                          // 16-elem s1 pair sum
    @P1 FADD.FTZ R41, R41, R43                          // 16-elem s2 pair sum
    @P1 FADD2.FTZ.RM R40, R40.F32x2.HI_LO, -0.0         // canonicalize {s1,s2} +0.0f -> -0.0f
    LOP3.LUT R35, R17, 0x1, RZ, 0xc0, !PT               // lane & 1
    ISETP.EQ.U32.AND P0, PT, R35, RZ, P1                // P0 = (even lane && c < 200)
    SHF.R.U32.HI R38, RZ, 0x1, R33                      // pair_idx = c >> 1 (0..99)
    SHF.L.U32 R38, R38, 0x3, RZ                         // pair_idx * 8 B
    IADD3 R38, R38, UR54, RZ                            // offset inside next ActSet
    @P0 STG.E.64.STRONG.GPU [R38.U32+UR10+0x1000], R40  // write ln_part[0] pair to own die
    @P0 STG.E.64.STRONG.GPU [R38.U32+UR8+0x1000],  R40  // write ln_part[0] pair to peer die
    IADD3 R33, R33, 0x80, RZ                            // c += 128 (4 warps x 32 lanes)
    ISETP.LT.U32.AND P0, PT, R33, 0xc8, PT              // more embedding vectors (< 200)?
    VOTEU.ANY UP1, P0                                   // uniform check loop continuation
    BRA.U UP1, xl_emb_loop                              // run 2nd embedding iteration
    FENCE.VIEW.ASYNC.G {S- W0 R- B-}                    // drain embedding STGs (SB0) before argmax_done
    DEPBAR.LE SB0, 0x0                                  // wait SB0 before w811_bar!
    ERRBAR                                              // drain warp LSU store buffer
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x118], RZ  // w811_bar: all 4 warps finished embedding writes!
    MOV R25, UR30                                       // move w811_bar phase bit to R25
    xl_emb_done_bar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x118], R25 // poll w811_bar (embedding complete)
    @!P0 BRA.U.ANY xl_emb_done_bar                      // spin until all 4 warps finish writes
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT   // flip w811_bar phase bit
    UIMAD UR55, UR53, 0x2e0000, URZ                     // step parity * 0x2e0000 stride
    UIADD3 UR55, UPT, UPT, UR55, 0x1080, URZ            // add argmax_done offset (+0x1080)
    MOV R34, UR55                                       // move argmax_done offset to R34
    MOV R35, 0x1                                        // flag value = 1
    @P3 STG.E.STRONG.GPU [R34.U32+UR10], R35            // W8 lane 0 publishes argmax_done (own)
    @P3 STG.E.STRONG.GPU [R34.U32+UR8],  R35            // W8 lane 0 publishes argmax_done (peer)

    xl_w811_se_wait_amx:
    UIMAD UR55, UR53, 0x2e0000, URZ                     // step parity * 0x2e0000 stride
    UIADD3 UR55, UPT, UPT, UR55, 0x1080, URZ            // add argmax_done offset (+0x1080)
    MOV R27, UR55                                       // move argmax_done offset to R27
    xl_w811_amx_loop:
    @P4 LDG.E.STRONG.GPU R34, [R27.U32+UR10]            // poll argmax_done (own die)
    ISETP.NE.U32.AND P0, PT, R34, RZ, P4                // argmax_done != 0?
    VOTEU.ANY UP1, P0                                   // uniform check argmax_done
    BRA.U UP1, xl_w811_amx_ok                           // embedding ready -> credit step_zero
    NANOSLEEP 0x3f                                      // backoff 63 ns while waiting
    BRA.U xl_w811_amx_loop                              // re-poll argmax_done
    xl_w811_amx_ok:
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x118], RZ  // w811_bar: all 4 warps saw argmax_done!
    MOV R25, UR30                                       // move w811_bar phase bit to R25
    xl_w811_amx_bar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x118], R25 // wait W8..11 before step_zero_arr credit
    @!P0 BRA.U.ANY xl_w811_amx_bar                      // spin until all 4 warps pass argmax_done
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT   // flip w811_bar phase bit
    ULOP3.LUT UR39, UR52, 0xff, URZ, 0xc0, !UPT         // step & 0xff index into step_zero_arr
    USHF.L.U32 UR39, UR39, 0x2, URZ                     // * 4 B offset
    MOV R26, UR39                                       // move byte offset to R26
    MOV R25, 0x1                                        // increment value = 1
    @P3 REDG.E.ADD.STRONG.GPU [R26.U32+UR10+0x200], R25 // credit W8 done in step_zero_arr
    BRA.U xl_tq_dequeue                                 // next step -> dequeue TaskDesc

    xl_w811_done_publish:
    UIMAD UR55, UR53, 0x2e0000, URZ                     // step parity * 0x2e0000 stride
    UIADD3 UR55, UPT, UPT, UR55, 0x1080, URZ            // add argmax_done offset (+0x1080)
    MOV R34, UR55                                       // move argmax_done offset to R34
    MOV R35, 0x1                                        // flag value = 1
    FENCE.VIEW.ASYNC.G {S- W0 R- B-}                    // drain prior STGs (SB0) before DONE flags
    DEPBAR.LE SB0, 0x0                                  // wait SB0 completion
    ERRBAR                                              // drain warp LSU store buffer
    @P4 STG.E.STRONG.GPU [R34.U32+UR10], R35            // publish final argmax_done
    @P4 STG.E.STRONG.GPU [RZ.U32+UR10+0x100], R35       // publish all_done (+0x0100) for W13
    BRA.U xl_teardown                                   // enter teardown

    // =================================================================================================================
    // TEARDOWN: CTA Sync, TMEM Dealloc, Optional Cluster Barrier, Cooperative ActSet[last] & Scalar Reset
    // =================================================================================================================
    // Parks all 16 warps safely, returns 512 TMEM cols to SM pool, optionally runs cluster barrier + CCTL.IVALL,
    // cooperatively zeroes final ActSet on all die CTAs, and last CTA clears ActState header scalars.
    xl_teardown:
    BAR.SYNC 0x0                                        // sync all 16 warps before TMEM free
    UISETP.EQ.U32.AND UP0, UPT, UR17, 0xc, UPT          // UP0 = (warp == 12, TMEM owner)
    UMOV UR21, 0xffff0000                               // TMEM col dealloc mask (16x32=512)
    LDC.64 R20, c[0x3][0x858]                           // load dealloc masks {0xffff0000, ~1}
    ISETP.EQ.U32.AND P0, PT, R16, 0x180, PT             // P0 = (tid == 384, W12 lane 0)
    @UP0 UTCATOMSWS.AND URZ, UR21                       // release 512 TMEM cols
    @P0 ATOMS.AND RZ, [UR16-0x3ac], R20                 // clear 16-unit col bits in SM pool
    @P0 ATOMS.AND RZ, [UR16-0x3a8], R21                 // clear owner bit in SM pool
    BAR.SYNC 0x0                                        // ensure TMEM dealloc visible CTA-wide
    S2UR UR20, SR_CgaSize                               // read encoded actual cluster size
    UIMAD UR20, UR20, -0xa0, URZ                        // scale SR_CgaSize for c[0x0] LUT
    LDCU UR21, c[0x0][UR20+0x2cc]                       // actual cluster_size (1, 2, or 4)
    UISETP.GT.U32.AND UP0, UPT, UR21, 0x1, UPT          // UP0 = (cluster_size > 1)
    @UP0 UCGABAR_ARV                                    // cluster barrier arrive (cl > 1)
    @UP0 UCGABAR_WAIT                                   // cluster barrier wait (cl > 1)
    CCTL.IVALL                                          // invalidate L1 caches before exit
    ISETP.EQ.U32.AND P5, PT, R16, RZ, PT                // P5 = (tid == 0)
    MOV R22, 0x1                                        // increment = 1
    @P5 ATOMG.E.ADD.STRONG.GPU PT, RZ, [RZ.U32+UR10+0x180], R22 // signal CTA reached teardown_arr
    xl_td_wait1:
    @P5 LDG.E.STRONG.GPU R26, [RZ.U32+UR10+0x180]       // poll teardown_arr (+0x0180)
    ISETP.LT.U32.AND P0, PT, R26, UR6, P5               // all die CTAs arrived (< die_sms)?
    @P0 BRA.U.ANY xl_td_wait1                           // spin until whole die reaches teardown
    BAR.SYNC 0x0                                        // broadcast teardown barrier to warps
    LDS R25, [UR16+0xa74]                               // load my_rank from SMEM +0xa74
    ULOP3.LUT UR20, URZ, 0x1, UR0, 0x44, !UPT           // parity of final ActSet ((n_steps-1)&1)
    UIMAD UR20, UR20, 0x2e0000, URZ                     // parity * 0x2e0000 stride
    UIADD3 UR20, UPT, UPT, UR20, 0x1000, URZ            // add ActSet base (+0x1000)
    SHF.L.U32 R25, R25, 0x9, RZ                         // avoid MIXED LEA_0211 (XID 13 fix!)
    IADD3 R25, R25, R16, RZ                             // start u128 idx = my_rank*512 + tid
    USHF.L.U32 UR29, UR6, 0x9, URZ                      // grid stride = die_sms * 512 u128s
    LDCU.64 UR42, c[0x3][0x848]                         // keep_pol = L2::evict_last (all 16 warps!)
    xl_td_zero_last:
    ISETP.LT.U32.AND P0, PT, R25, 0x2e000, PT           // idx < 0x2e000 (2.875 MiB / 16 B)?
    SHF.L.U32 R28, R25, 0x4, RZ                         // idx * 16 B byte offset
    IADD3 R28, R28, UR20, RZ                            // offset inside final ActSet
    IADD3 R25, R25, UR29, RZ                            // advance idx by grid stride
    IADD3 R28, P1, PT, R28, UR10, RZ                    // lo word of target addr
    IADD3.X R29, PT, PT, RZ, UR11, RZ, P1, !PT          // hi word of target addr
    @P0 STG.E.128.STRONG.GPU desc[UR42][R28.64], RZ     // cooperatively zero final ActSet
    @P0 BRA.U.ANY xl_td_zero_last                       // loop until final ActSet zeroed
    FENCE.VIEW.ASYNC.G {S- W0 R- B-}                    // drain zero STGs (SB0) before teardown_arr2
    DEPBAR.LE SB0, 0x0                                  // wait SB0 completion
    ERRBAR                                              // drain warp LSU store buffer
    BAR.SYNC 0x0                                        // sync all 16 warps after zeroing
    @P5 ATOMG.E.ADD.STRONG.GPU PT, R23, [RZ.U32+UR10+0x1c0], R22 // increment teardown_arr2 (+0x01c0)
    @P5 STS [UR16+0xa54], R23                           // publish ticket to SMEM +0xa54
    BAR.SYNC 0x0                                        // broadcast ticket to all 16 warps
    LDS R24, [UR16+0xa54]                               // load teardown_arr2 ticket
    IADD3 R24, R24, 0x1, RZ                             // arrived = ticket + 1
    ISETP.NE.U32.AND P0, PT, R24, UR6, PT               // is this the last CTA on die?
    @P0 EXIT                                            // non-last CTAs exit cleanly
    ISETP.LT.U32.AND P0, PT, R16, 0x88, PT              // last CTA threads 0..135 clear 2176 B
    SHF.L.U32 R26, R16, 0x4, RZ                         // tid * 16 B
    @P0 STG.E.128.STRONG.GPU [R26.U32+UR10], RZ         // zero ActState header scalars (+0x000)
    FENCE.VIEW.ASYNC.G {S- W0 R- B-}                    // drain final scalar STGs (SB0)
    DEPBAR.LE SB0, 0x0                                  // wait SB0 completion
    ERRBAR                                              // drain warp LSU store buffer
    EXIT;                                               // last CTA exits kernel cleanly
  }
}
