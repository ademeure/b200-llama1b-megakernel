// =====================================================================================================================
// GPT-2 XL (1.5B) Dual-Die Single-GPU (1x B200) Decode Megakernel — Single-Block Pure SASS (100% Lossless F8C12)
// =====================================================================================================================
// Full openai-community/gpt2-xl autoregressive decode (48L, H=1600, FFN=6400, 25Q/25KV MHA, hd=64, 50,257 vocab padded
// to 50,272, tied wte, learned wpe max_ctx=1024, deferred-scalar 1-pass FP32 LayerNorm eps=1e-5, gelu_new via
// MUFU.TANH, proj biases with o_b/down_b added ONCE post-AllReduce) on a SINGLE NVIDIA B200 GPU (dual-die package,
// N=2 Megatron-TP: Die 0 = 13 heads [QKV M=2496, O K=832], Die 1 = 12 heads [QKV M=2304, O K=768], 0.00% HBM padding).
//
// 100%-Lossless F8C12 Compression (~12.0248 bpw, ZERO skipped escapes, bit-exact BF16 weight recovery):
//   - Body stream: 3/4 of BF16 (K=832: 19,968 B = 78 x 256B units; K=768: 18,432 B = 72 x 256B units;
//     1 K=1600 tile = 38,400 B = 150 x 256B units). ROTR4+ZCA nibble-packed high bytes (8-bin exponent window).
//   - Escape metadata (em0/em1): StageWarpMeta[n_stages][4] {esc_off, (hb<<24)|esc_cnt} + flat CSR esc_u32[] pool.
//   - Direct-TMEM escape patcher in W0..7 (dirty-mask zero-inner-FENCE batch patcher; 0 skipped escapes!).
//   - Pre-loop lane-sharded multi-iter em0 load (1 LDG.E.64.CONSTANT/task; 0 LDG.E.64 inside loop) + early Next B0.
//   - 4-warp parallel tied wte embedding decode in W8..11 (Cases A/B/C) + W8 escape patch into mha_merge SMEM.
//
// V4 Architecture (Single `__sass__` block, 0 spills, 0 pin overrides, REG:122, 3,268/3,283 insns):
//   - XL-1 (ns==1: 1t Q + 2t KV), XL-4b (cl=4 2-way QKV/FC/LM + [R24] backoff), XL-5 (1-task batched LM + .LTC256B),
//     XL-6 (cold reloc after EXIT), XL-7 (adaptive pfw: 1024 for pos+steps<=256, 1 LM-only W13 for >256), {S- R5} pin.
//   - VERIFIED 1x B200 (Dual-Die Single-GPU, 78/70 SKU, cl=4, 5w+10t, diff=0.0 vs bf16):
//     c32_s16=464.01us (2,155.1 tok/s, 6.702 eq) | c32_s127=466.61us (2,143.1 tok/s, 6.665 eq)
//     c512_s16=525.20us (1,904.1 tok/s, 5.922 eq) | c896_s127=541.68us (1,846.1 tok/s, 5.741 eq, -46.1us vs bf16!)
//     NCU c32_s16: R=2351.17 W=3.14 TOT=2354.31 MB/st, 4.999 TB/s act, 6.604 eq, L2=50.79%
//     NCU c896_s127: R=2612.23 W=1.26 TOT=2613.49 MB/st, 4.801 TB/s act, 5.713 eq, L2=25.60% (LM-only W13!)
//     chat --verify (33 tok): 461.39us (2,167.4 tok/s, 6.741 eq), 33/33 exact vs HF BF16, eq_bf16=True
//
// KERNEL ABI (c[0x0], 27 params, verified via cuobjdump on sm_100a):
//   0x348:&mw0 (+0x80 mw1, +0x100 mkv0, +0x180 mkv1)
//   0x580:w0  0x588:w1  0x590:em0  0x598:em1  0x5a0:aux  0x5a8:aux_offs  0x5b0:rw0  0x5b8:rw1
//   0x5c0:sm_side  0x5c8:logits_out  0x5d0:out_tokens  0x5d8:n_layers  0x5dc:lm_tiles16
//   0x5e0:lm_off_d0_256  0x5e4:lm_off_d1_256  0x5e8:max_ctx  0x5ec:pos  0x5f0:token_id
//   0x5f4:pf_window_units  0x5f8:num_steps  0x5fc:total_units_d0  0x600:total_units_d1  0x604:mode (bit1=cluster2)
//
// DYNAMIC SMEM (163,840 B = 0x28000 = 160 KiB, base UR16; bit24 = cluster_rank << 24 when cl > 1):
//   0x0000..0x03ff : 128 hardware mbarriers ([0..103] initialized from MkConstXL.mbar_init/cl4)
//                      [ 0.. 7] a_full[8]       (exp=4)            [ 8..15] a_empty[8]      (exp=1, ph63)
//                      [16..19] d_full[4]       (exp=1)            [20..23] d_empty[4]      (exp=4, ph63)
//                      [24..27] tq_full[4]      (exp=1)            [28..31] tq_empty[4]     (exp=13, ph63)
//                      [32..34] pf_full[3]      (exp=1)            [35]     w811_bar        (exp=4)
//                      [36]     tq_take         (exp=1, ph63)      [37..40] layer_free[4]   (exp=cl*2-1)
//                      [41..44] layer_open[4]   (exp=1)            [45..46] lm_free[2]      (exp=cl*2-1)
//                      [47..48] lm_open[2]      (exp=1)            [49..84] act_full[4][9]  (exp=1)
//                      [85..88] act_lm_full[2][2](exp=1,str 0x10)  [89..96] ln_st_ready[4][2](exp=1, stride 0x10)
//                      [97..98] ln_st_lm_rdy[2] (exp=1)            [99]     w011_bar        (exp=12, +0x318)
//                      [100..103] attn_kv[4]    (exp=1, +0x320)
//   0x0400..0x043f : tq[4] (4 x 16B TaskDesc ring)
//   0x0440..0x049f : aux_offs cache (19 x u32)
//   0x04a0..0x04bf : tq_stage[4] (4 x 8B stride: u32 base_stage for W0..7 F8C12 stage index)
//   0x0500..0x067f : q_smem (+0x500), k_cur_smem (+0x580), v_cur_smem (+0x600) (3 x 128 B)
//   0x0680..0x077f : ln_red_smem[4][2][4] (4 x 2 x 4 x 8 B = 256 B {s1, s2} reduction scratch)
//   0x0780..0x07bf : w07_save[8] (8 x 8 B: {slot, lap} saved across 12w MHA)
//   0x0a00..0x0aff : CTA scalars (+0xa54 td prev, +0xa70 {die_sms, my_rank, n_steps, n_layers}, +0xa80 attn_kv_ph[12])
//   0x0b80..0x0bcf : ln_st_smem[10] (10 x 8 B {s=inv_std, neg_t=-mu*inv_std}: 0..7=layer[b*2+k], 8..9=lm[step&1])
//   0x1000..0x10fff: layer_ring[4] (4 x 16 KiB = 64 KiB; 9 chunks/slot at +0x0000..+0x3500, 832 padded +128B)
//   0x11000..0x12fff: lm_ring[2]   (2 x  4 KiB =  8 KiB; cid0 +0x0000 [832+128B], cid1 +0x0700 [768])
//   0x13000..0x147ff: pf_sink[3]   (3 x  2 KiB =  6 KiB W13 2D TMA L2-promotion sink)
//   0x14800..0x154bf: mha_merge[12](12 x 272 B = 3,264 B; also F8C12 decoded wte row during STEP_END)
//   0x15800..0x177ff: kv_pf_sink   (8 KiB W13 2D TMA KV discard sink)
//   0x18000..0x27fff: attn_smem[4] (4 x 16 KiB = 64 KiB SWIZZLE_128B K+V TMA slots; K +0x0000, V +0x2000)
//
// GLOBAL ActState (rw[side], base UR10:11 = rw_own, UR8:9 = rw_peer):
//   +0x0000: unit_tickets (u32)      +0x0080: consumed_256B (u32)   +0x0100: all_done (u32)
//   +0x0180: teardown_arr (u32)      +0x01c0: teardown_arr2 (u32)   +0x0200..0x05ff: step_zero_arr[256] (u32)
//   +0x0680: argmax_peer[2] (u64)    +0x0700: die_best[2] (u64)     +0x0780: argmax_arr[2] (u32)
//   +0x0800: both_dies[2] (u32)      +0x0900..0x0fff: temp Step-1 profiler (+0xf40..f58 L01 MHA, +0xf80..f94 end)
//   +0x1000: ActSet[step & 1] (stride 0x2e0000 = 2.875 MiB):
//     +0x000000: tile_tickets (u32)          +0x000080: argmax_done (u32)
//     +0x001000: ln_part[97][128] (u64, stride 0x400, 100 {s1,s2} pairs/ln_idx)
//     +0x01a000: h_buf[97][1600]  (F32, stride 0x2000, FULL 1600 F32 on BOTH dies, +0.0f->-0.0f)
//     +0x0dc000: h_scaled[97][1600](BF16, stride 0x1000, +0.0->-0.0)
//     +0x13e000: qkv_out[48]      (BF16, stride 0x2000, segment-major [Q,K,V], +0.0->-0.0)
//     +0x19e000: attn_out[48]     (BF16, stride 0x800, [hd,64], +0.0->-0.0)
//     +0x1b6000: o_part[48]       (F32, stride 0x2000, peer O partials for 1-hop AR)
//     +0x216000: mlp_act[48]      (BF16, stride 0x2000, 3200 BF16, +0.0->-0.0)
//     +0x276000: down_part[48]    (F32, stride 0x2000, peer DOWN partials for 2-hop AR)
//   +0x5c2000: attn_part[2][13][5] (Split-K partials: 272 B/slot, 0x550/head, 0x4600/parity, self-zeroed)
//   +0x5d0000: KV cache [layer, local_head, kv(0=K,1=V), pos, 64] BF16 (stride_pos=128 B)
// =====================================================================================================================
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1000 && __CUDA_ARCH__ != 1030
#error "gpt2_xl_f8c12_mk requires sm_100a/sm_103a (B200/B300); sm_120a lacks tcgen05/TMEM."
#endif
using bf16 = __nv_bfloat16;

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
    R2UR UR16, $sm                                      // CTA SMEM base (bit24 = cluster_rank when cl=2)
    S2UR UR26, SR_CgaCtaId                              // UR26 = cluster_rank (0 or 1)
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
    UIMAD UR20, UR20, -0xa0, URZ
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
    BRA.U UP0, xl_setup_w12_tmem
    BRA.U UP1, xl_setup_init_mbar

    // W0 counts die_sms, zero-pads layer_ring/lm_ring 128B tails, caches aux_offs[0..18], writes CTA scalars.
    MOV R28, RZ                                         // die_sms = 0
    UIADD3 UR30, UPT, UPT, UR22, 0x100, URZ             // sm_side + 256
    xl_setup_cnt_loop:
    LDG.E.U8.CONSTANT R26, [R17.U32+UR22]
    SHF.R.U32.HI R27, RZ, 0x7, R26
    UIADD3.64 UR22, UPT, UPT, UR22, 0x20, URZ
    UISETP.NE.U32.AND UP0, UPT, UR22, UR30, UPT
    ISETP.NE.U32.AND P0, PT, R26, 0xff, PT
    ISETP.EQ.U32.AND P0, PT, R27, UR24, P0
    VOTE.ANY R26, PT, P0
    POPC R26, R26
    IADD3 R28, R28, R26, RZ
    BRA.U UP0, xl_setup_cnt_loop
    // Zero-pad 128B tails of all 5 832-chunks in layer_ring[0..3] (+0x0680,+0x1380,+0x1a80,+0x2780,+0x3480)
    // and lm_ring[0..1] (+0x11680, +0x12680) so K=832 half-wave B reads strictly 0.0!
    ISETP.LT.U32.AND P0, PT, R17, 0x8, PT
    SHF.L.U32 R26, R17, 0x4, RZ
    IADD3 R26, R26, UR16, RZ
    @P0 STS.128 [R26+0x1680], RZ
    @P0 STS.128 [R26+0x2380], RZ
    @P0 STS.128 [R26+0x2a80], RZ
    @P0 STS.128 [R26+0x3780], RZ
    @P0 STS.128 [R26+0x4480], RZ
    @P0 STS.128 [R26+0x5680], RZ
    @P0 STS.128 [R26+0x6380], RZ
    @P0 STS.128 [R26+0x6a80], RZ
    @P0 STS.128 [R26+0x7780], RZ
    @P0 STS.128 [R26+0x8480], RZ
    @P0 STS.128 [R26+0x9680], RZ
    @P0 STS.128 [R26+0xa380], RZ
    @P0 STS.128 [R26+0xaa80], RZ
    @P0 STS.128 [R26+0xb780], RZ
    @P0 STS.128 [R26+0xc480], RZ
    @P0 STS.128 [R26+0xd680], RZ
    @P0 STS.128 [R26+0xe380], RZ
    @P0 STS.128 [R26+0xea80], RZ
    @P0 STS.128 [R26+0xf780], RZ
    @P0 STS.128 [R26+0x10480], RZ
    @P0 STS.128 [R26+0x11680], RZ
    @P0 STS.128 [R26+0x12680], RZ
    @P0 STS.128 [R26+0x0a80], RZ                        // zero persistent attn_kv_ph[12] (+0x0a80..+0x0aff)
    // Cache aux_offs[0..18] in SMEM +0x440
    LDCU.64 UR28, c[0x0][0x5a8]
    ISETP.LT.U32.AND P0, PT, R17, 0x13, PT
    @P0 SHF.L.U32 R27, R17, 0x2, RZ
    @P0 LDG.E.CONSTANT R26, [R27.U32+UR28]
    @P0 STS [R27+UR16+0x440], R26
    UISETP.EQ.U32.AND UP0, UPT, UR0, URZ, UPT
    @UP0 UMOV UR0, 0x1
    MOV R29, UR25
    MOV R30, UR0
    MOV R31, UR4
    @P4 STS.128 [UR16+0xa70], R28
    BRA.U xl_setup_init_mbar

    xl_setup_w12_tmem:
    UMOV UR22, 0x10                                     // 16 x 32 = 512 TMEM cols
    xl_setup_tmem_retry:
    DEPBAR.LE SB0, 0x36
    UTCATOMSWS.FIND_AND_SET.ALIGN UP1, UR20, UR22       // claim all 512 cols (taddr == 0)
    BRA.U UP1, xl_setup_tmem_ok
    NANOSLEEP 0x64
    BRA.U xl_setup_tmem_retry
    xl_setup_tmem_ok:
    LDC.64 R22, c[0x3][0x850]                           // {0xffff, 0x1}
    @P4 ATOMS.OR RZ, [UR16-0x3ac], R22
    @P4 ATOMS.OR RZ, [UR16-0x3a8], R23
    UVIRTCOUNT.DEALLOC.SMPOOL 0x80
    @P4 STS.U8 [UR16-0x3a4], R23

    xl_setup_init_mbar:
    ISETP.LT.U32.AND P0, PT, R16, 0x6d, PT              // init 109 mbarriers (attn_kv[6] + team_bar[3])
    UISETP.EQ.U32.AND UP0, UPT, UR27, 0x2, UPT
    UISETP.EQ.U32.AND UP1, UPT, UR27, 0x4, UPT
    UMOV UR28, URZ                                      // cl=1 -> 0x0000
    @UP0 UMOV UR28, 0x0400                              // cl=2 -> 0x0400
    @UP1 UMOV UR28, 0x4e00                              // cl=4 -> 0x4e00
    @P0 SHF.L.U32 R27, R16, 0x3, RZ                     // tid * 8
    @P0 IADD3 R27, R27, UR28, RZ                        // c[0x3] offset
    @P0 SHF.L.U32 R26, R16, 0x3, RZ                     // SMEM offset
    @P0 LDC.64 R22, c[0x3][R27]
    @P0 STS.64 [R26+UR16], R22
    UISETP.GT.U32.AND UP0, UPT, UR27, 0x1, UPT
    FENCE.VIEW.ASYNC.S
    SYNCS.CCTL.IVALL
    BAR.SYNC 0x0
    @UP0 UCGABAR_ARV
    @UP0 UCGABAR_WAIT
    CCTL.IVALL
    // Hoist permanent global invariants UR0..UR7, L2 policies, and dispatch all 6 engines.
    LDS.128 R28, [UR16+0xa70]                           // {die_sms, my_rank, n_steps, n_layers}
    R2UR UR6, R28                                       // UR6 = die_sms
    R2UR UR0, R30                                       // UR0 = n_steps (>= 1)
    LDCU UR3, c[0x0][0x5e8]                             // UR3 = max_ctx
    UISETP.EQ.U32.AND UP0, UPT, UR24, URZ, UPT
    UMOV UR7, 0xc                                       // D1 local heads (12)
    @UP0 UMOV UR7, 0xd                                  // D0 local heads (13)
    LDCU.U8 UR32, c[0x3][UR17+0x880]                    // warp_dispatch[warp]
    LDCU.64 UR42, c[0x3][0x848]                         // keep_pol  = L2::evict_last
    LDCU.64 UR44, c[0x3][0x840]                         // evict_pol = L2::evict_first
    UR2UP UPR, UR32, 0x1e                               // UP1=W8..11, UP2=W12, UP3=W13, UP4=W14..15
    UMOV UR19, URZ                                      // task_seq = 0
    BRA.U UP4, xl_eng_w14_w15
    BRA.U UP3, xl_eng_w13
    BRA.U UP2, xl_eng_w12
    BRA.U UP1, xl_eng_w811

    // =================================================================================================================
    // ENGINE 1: [W0..7] Unified Streaming TMEM Weight Loaders (kWS=8 x 56 cols, even stages={2,4})
    //   Set 0 (W0..3) always loads c=0(,2); Set 1 (W4..7) always loads c=1(,3).
    // =================================================================================================================
    xl_eng_w07:
    USHF.L.U32 UR34, UR24, 0x3, URZ                     // side * 8
    USHF.R.U32.HI UR26, URZ, 0x2, UR17                  // slot = my_set (0 or 1; stride +2 -> 0,2,4,6 / 1,3,5,7)
    LDCU.64 UR38, c[0x0][UR34+0x590]                    // em_own = em[side] (escape metadata + pool)
    LDCU.64 UR34, c[0x0][UR34+0x580]                    // w_own = w[side] (F8C12 body stream)
    ULOP3.LUT UR18, UR17, 0x3, URZ, 0xc0, !UPT          // q = warp & 3
    ISETP.EQ.U32.AND P5, PT, RZ, UR18, P4               // P5 = (q == 0 && lane == 0)
    // Precompute lane128 = tid & 127 base pointers (all live across xl_mha_4w!):
    //   R20:21 = w_own + lane128*32 (B0 low/nib, B1 low), R4:5 = +lane128*16 (B1 nib),
    //   R6:7   = w_own + lane128*8  (B2 low),             R8:9 = +lane128*4  (B2 nib).
    LOP3.LUT R20, R16, 0x7f, RZ, 0xc0, !PT
    LEA R4, P0, R20, UR34, 0x4                          // B1 nib base (+lane128 * 16)
    IADD3.X R5, PT, PT, RZ, UR35, RZ, P0, !PT
    LEA R6, P0, R20, UR34, 0x3                          // B2 low base (+lane128 * 8)
    IADD3.X R7, PT, PT, RZ, UR35, RZ, P0, !PT
    LEA R8, P0, R20, UR34, 0x2                          // B2 nib base (+lane128 * 4)
    IADD3.X R9, PT, PT, RZ, UR35, RZ, P0, !PT
    LEA R20, P0, R20, UR34, 0x5                         // B0 low/nib + B1 low base (+lane128 * 32)
    IADD3.X R21, PT, PT, RZ, UR35, RZ, P0, !PT
    // Precompute escape meta base R18:19 = em_own + q * 8 and esc_pool_own R118:119.
    USHF.L.U32 UR36, UR18, 0x3, URZ                     // q * 8 B
    MOV R18, UR36
    IADD3 R18, P0, PT, R18, UR38, RZ
    IADD3.X R19, PT, PT, RZ, UR39, RZ, P0, !PT
    UISETP.EQ.U32.AND UP0, UPT, UR24, URZ, UPT
    UMOV UR36, 0x4a4                                    // D1 stages/layer = 1188
    @UP0 UMOV UR36, 0x4bc                               // D0 stages/layer = 1212
    UIMAD UR36, UR4, UR36, URZ                          // n_layers * stages_per_layer
    ULEA UR36, UR5, UR36, 0x1                           // total_stages_own = layer_stages + lm_tiles16 * 2
    UIMAD.WIDE.U32 UR36, UR36, 0x20, UR38               // esc_pool_own = em_own + total_stages * 32 B
    MOV R118, UR36
    MOV R119, UR37
    UMOV UR27, URZ                                      // lap = 0
    UMOV UR28, URZ                                      // w011_bar_phase = 0 (12w MHA)

    // ---- Unified W0..12 Outer TaskDesc Dequeue Loop ----
    xl_tq_dequeue:
    ULOP3.LUT UR40, UR19, 0x3, URZ, 0xc0, !UPT          // tq_slot = task_seq & 3
    USHF.R.U32.HI UR47, URZ, 0x2, UR19                  // tq_lap
    USHF.L.U32 UR47, UR47, 0x1f, URZ
    ULEA UR50, UR40, UR16, 0x4                          // &tq[tq_slot] (+0x400)
    ULEA UR40, UR40, UR16, 0x3                          // &tq_full (+0xc0), &tq_empty (+0xe0), &tq_stage (+0x4a0)
    MOV R28, UR47
    xl_wait_tq_full:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR40+0xc0], R28
    @!P0 BRA.U.ANY xl_wait_tq_full
    LDS.128 R24, [UR50+0x400]                           // {kind|(layer<<16), tile|(st<<16), fl|(step<<16), off256}
    LDS R29, [UR40+0x4a0]                               // base_stage for W0..7 F8C12 (read BEFORE tq_empty!)
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR40+0xe0], RZ   // signal tq_empty[tq_slot]
    R2UR UR47, R24
    R2UR UR49, R25
    R2UR UR51, R26
    UIADD3 UR19, UPT, UPT, UR19, 0x1, URZ               // ++task_seq
    UISETP.EQ.U32.AND UP1, UPT, UR17, 0xc, UPT          // W12?
    UISETP.GE.U32.AND UP3, UPT, UR17, 0x8, UPT          // W8..11?
    USHF.R.U32.HI UR48, URZ, 0x10, UR47                 // UR48 = layer
    ULOP3.LUT UR47, UR47, 0xffff, URZ, 0xc0, !UPT       // UR47 = kind
    USHF.R.U32.HI UR50, URZ, 0x10, UR49                 // UR50 = stages_in_task (0, 2, 4, or 6)
    ULOP3.LUT UR49, UR49, 0xffff, URZ, 0xc0, !UPT       // UR49 = tile_idx
    USHF.R.U32.HI UR52, URZ, 0x10, UR51                 // UR52 = step
    ULOP3.LUT UR51, UR51, 0xffff, URZ, 0xc0, !UPT       // UR51 = flags
    BRA.U UP1, xl_w12_dispatch
    BRA.U UP3, xl_w811_dispatch                         // W8..11 handles KIND_ATTN (1) + epilogues!
    R2UR UR55, R27                                      // UR55 = td.off256 (W0..7 only)
    R2UR UR58, R29                                      // UR58 = td.base_stage (W0..7 only)
    // W0..7: skip KIND_ATTN(1) and KIND_STEP_END(6); exit on KIND_DONE(7)
    UISETP.EQ.U32.AND UP2, UPT, UR47, 0x7, UPT
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x1, UPT
    UISETP.EQ.U32.OR  UP0, UPT, UR47, 0x6, UP0
    BRA.U UP2, xl_teardown
    UISETP.EQ.U32.AND UP1, UPT, UR47, 0x1, UPT          // W0..7: KIND_ATTN -> check 12w MHA!
    BRA.U UP1, xl_w07_check_attn12
    BRA.U UP0, xl_tq_dequeue
    // All tasks have even stages={2,4,6}; Set 0 loads c=0,2,4, Set 1 loads c=1,3,5.
    USHF.R.U32.HI UR33, URZ, 0x2, UR17                  // my_set (0 or 1)
    USHF.R.U32.HI UR31, URZ, 0x1, UR50                  // n_iters (stages >> 1: 1, 2, or 3)
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x2, UPT          // UP0 = is_o
    UISETP.EQ.U32.AND UP1, UPT, UR47, 0x4, UPT          // UP1 = is_down
    // set1_off (F8C12 3/4 of BF16): (!is_down && side == 1) ? 0x48 (72) : 0x4e (78)
    UISETP.EQ.U32.AND UP2, UPT, UR24, 0x1, !UP1
    UMOV UR39, 0x4e
    @UP2 UMOV UR39, 0x48
    UISETP.NE.U32.AND UP2, UPT, UR33, URZ, UPT          // my_set == 1?
    @UP2 UIADD3 UR55, UPT, UPT, UR55, UR39, URZ         // Set 1 starts after Set 0's first stage
    @UP2 UIADD3 UR58, UPT, UPT, UR58, 0x1, URZ          // Set 1 stage_idx0 = base_stage + 1
    // my_is_832 (UP2): down->(my_set==0), o->(side==0), others->((my_set^side)==0)
    ULOP3.LUT UR39, UR33, UR24, URZ, 0x3c, !UPT         // my_set ^ side
    @UP0 UMOV UR39, UR24                                // O: side
    @UP1 UMOV UR39, UR33                                // DOWN: my_set
    UISETP.EQ.U32.AND UP2, UPT, UR39, URZ, UPT          // UP2 = my_is_832 (78 units + half-wave)
    // take_eligible (P3): my_set == 1 && kFlagW07Take && q == 0 && lane == 0
    ULOP3.LUT UP3, URZ, UR51, 0x2, URZ, 0xc0, !UPT
    UISETP.NE.U32.AND UP3, UPT, UR33, URZ, UP3
    UMOV UR37, URZ
    @UP3 UMOV UR37, 0x1
    // XL-5: UR62=is_lm, UR60=w_byte_stride (150*256B * (is_lm?die_sms:1)), UR61=em_stride.
    UISETP.EQ.U32.AND UP3, UPT, UR47, 0x5, UPT
    UMOV UR62, URZ
    @UP3 UMOV UR62, 0x1
    UMOV UR60, 0x9600
    @UP3 UIMAD UR60, UR6, 0x9600, URZ
    UMOV UR61, 0x40
    @UP3 USHF.L.U32 UR61, UR6, 0x6, URZ
    // Single REDG.E.ADD per layer task, or every 2 LM tiles on my_set == 1 && P5.
    UISETP.NE.U32.AND UP3, UPT, UR33, URZ, UPT
    UMOV UR39, URZ
    @UP3 UMOV UR39, 0x1
    ISETP.NE.U32.AND P2, PT, RZ, UR39, P5
    UIMAD UR39, UR50, 0x4b, URZ                         // stages * 75 (150, 300, or 450)
    @UP0 UMOV UR39, 0x9c                                // paired O Die 0 = 156 (2 * 78)
    UISETP.NE.U32.AND UP3, UPT, UR24, URZ, UP0
    @UP3 UMOV UR39, 0x90                                // paired O Die 1 = 144 (2 * 72)
    MOV R10, UR39
    MOV R26, UR55
    MOV R28, UR58
    UMOV UR58, URZ
    IMAD.WIDE.U32 R22, R26.reuse, 0x100, R20
    IMAD.WIDE.U32 R28, R28, 0x20, R18
    IMAD.WIDE.U32 R28, R17, UR61, R28                   // lane i -> em_own[stage + 2*i*(is_lm?S:1)]
    ISETP.LT.U32.AND P0, PT, R17, UR31, PT              // Active lanes = 0..n_iters-1 (1..3 lanes only!)
    // Iter-0 Batch 0 + ALL iters' StageWarpMeta issued ONCE before loop (0 LDG.E.64 inside loop!).
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R36, R32, desc[UR44][R22.64] {S4 W4 R- B0,1,2,3,4,5}  // B0 low s4=0 (w0..1)
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R44, R40, desc[UR44][R22.64+0x1000] {S4 W4 R- B-}     // B0 low s4=1 (w2..3)
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R68, R64, desc[UR44][R22.64+0x2000] {S4 W4 R- B-}     // B0 nib (w0..3)
    @P0 LDG.E.64.CONSTANT R30, desc[UR42][R28.64] {S1 W3 R- B-}  // ALL 1..3 iters' {esc_off, hb|cnt} (W3)
    IMAD.WIDE.U32 R62, R26.reuse, 0x100, R4             // R62:63 = w_own_lane16 + w_off_256 * 256 (B1 nib)
    IMAD.WIDE.U32 R58, R26.reuse, 0x100, R6             // R58:59 = w_own_lane8  + w_off_256 * 256 (B2 low)
    IMAD.WIDE.U32 R60, R26, 0x100, R8                   // R60:61 = w_own_lane4  + w_off_256 * 256 (B2 nib)

    xl_w07_iter_loop:
    MOV R25, UR58                                       // iter_idx (0, 1, 2) for lane-sharded StageWarpMeta SHFL
    UIADD3 UR58, UPT, UPT, UR58, 0x1, URZ               // ++iter_idx
    UIADD3 UR31, UPT, UPT, UR31, -0x1, URZ              // --n_iters
    UIMAD UR54, UR26, 0x38, URZ                         // TMEM col = slot * 56
    ULEA UR34, UR26, UR16, 0x3                          // &a_full (+0x00), &a_empty (+0x40)
    UISETP.EQ.U32.AND UP4, UPT, UR31, URZ, UPT          // UP4 = is_last_iter
    ISETP.NE.U32.AND P6, PT, RZ, UR31, PT               // P6 = !last_iter (gates next Batch 0)
    // Issue Batch 1 branchless (kills BRA.U !UP2; {R2} protects R22/R62/R58/R60 before post-STTM.x16 advance).
    UMOV UR39, URZ
    @UP2 UMOV UR39, 0x1
    ISETP.NE.U32.AND P0, PT, RZ, UR39, PT
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R52, R48, desc[UR44][R22.64+0x3000] {S4 W5 R2 B-}     // B1 low (w4..5)
    LDG.E.NA.LTC256B.128.CONSTANT R72, desc[UR44][R62.64+0x4000] {S1 W5 R2 B-}               // B1 nib (w4..5)
    @P0 LDG.E.64.CONSTANT R56, desc[UR44][R58.64+0x4800] {S4 W5 R2 B-}                       // B2 low (w6 h0)
    @P0 LDG.E.CONSTANT    R76, desc[UR44][R60.64+0x4c00] {S1 W5 R2 B-}                       // B2 nib (w6 h0)
    // Broadcast current iter's StageWarpMeta from lane-sharded R30:R31 (iter 0 waits B3 once; iters 1..3: 0 cy!).
    SHFL.IDX PT, R28, R30, R25, 0x1f {S2 W1 R- B1,3}        // R28 = warp_esc_off (B1 drains prior cold LDG)
    SHFL.IDX PT, R29, R31, R25, 0x1f {S2 W1 R- B-}          // R29 = (hb << 24) | esc_cnt
    PRMT R112, R29, 0x3333, RZ {S2 Y W- R- B1}              // Even high_byte_base4 (wait SHFL W1)
    LOP3.LUT R26, R29, 0xffffff, RZ, 0xc0, !PT {S2 Y}       // esc_cnt
    PRMT R13,  R29, 0x3333, RZ {S2 Y}                       // Odd  high_byte_base4
    @P4 R2UR UR35, R28 {S2 Y}                               // UR35 = warp_esc_off
    R2UR UR36, R26 {S2 Y}                                   // UR36 = esc_cnt
    // Unpack Block 0 waves 0..1 (low=R32..39, nib=R64..67 -> R80..R95).
    LOP3.LUT R113, R64, 0x87878787, RZ, 0xc0, !PT {S1 Y W- R- B4}  // w0 h0 e0..3 LO (wait B4!)
    LOP3.LUT R115, R65, 0x87878787, RZ, 0xc0, !PT {S1 Y}    // w0 h0 e4..7 LO
    LOP3.LUT R117, R66, 0x87878787, RZ, 0xc0, !PT {S1 Y}    // w1 h0 e0..3 LO
    LOP3.LUT R15,  R67, 0x87878787, RZ, 0xc0, !PT {S1 Y}    // w1 h0 e4..7 LO
    SHF.R.W.U32 R64, R64, 0x4, R64 {S1 Y}                   // rotr4(nv[w0,0])
    IMAD.IADD R113, R112, 0x1, R113 {S1 Y}
    SHF.R.W.U32 R65, R65, 0x4, R65 {S1 Y}                   // rotr4(nv[w0,1])
    IMAD.IADD R115, R112, 0x1, R115 {S1 Y}
    SHF.R.W.U32 R67, R67, 0x4, R67 {S1 Y}                   // rotr4(nv[w1,1])
    IMAD.IADD R117, R112, 0x1, R117 {S1 Y}
    LOP3.LUT R116, R65, 0x87878787, RZ, 0xc0, !PT {S1 Y}    // w0 h1 e4..7 HI
    IMAD.IADD R15,  R112, 0x1, R15 {S1 Y}
    SHF.R.W.U32 R66, R66, 0x4, R66 {S2 Y}                   // rotr4(nv[w1,0])
    LOP3.LUT R114, R64, 0x87878787, RZ, 0xc0, !PT {S2 Y}    // w0 h1 e0..3 HI
    LOP3.LUT R14,  R66, 0x87878787, RZ, 0xc0, !PT {S1 Y}    // w1 h1 e0..3 HI
    LOP3.LUT R12,  R67, 0x87878787, RZ, 0xc0, !PT {S1 Y}    // w1 h1 e4..7 HI
    // Wait B0 from prev STTM.x16 (R80..R95) once on PRMT R80; interleave HI IMAD.IADD + a_empty phase hoist!
    PRMT R80,  R32, 0x5140, R113 {S1 Y W- R- B0}            // w0 h0 e0..1
    IMAD.IADD R114, R13, 0x1, R114 {S1 Y}
    PRMT R81,  R32, 0x7362, R113 {S1 Y}                     // w0 h0 e2..3
    PRMT R82,  R33, 0x5140, R115 {S1 Y}                     // w0 h0 e4..5
    IMAD.IADD R116, R13, 0x1, R116 {S1 Y}
    PRMT R83,  R33, 0x7362, R115 {S1 Y}                     // w0 h0 e6..7
    PRMT R88,  R36, 0x5140, R117 {S1 Y}                     // w1 h0 e0..1
    IMAD.IADD R14,  R13, 0x1, R14 {S1 Y}
    PRMT R89,  R36, 0x7362, R117 {S1 Y}                     // w1 h0 e2..3
    PRMT R90,  R37, 0x5140, R15 {S1 Y}                      // w1 h0 e4..5
    IMAD.IADD R12,  R13, 0x1, R12 {S1 Y}
    PRMT R91,  R37, 0x7362, R15 {S1 Y}                      // w1 h0 e6..7
    UISETP.NE.U32.AND UP3, UPT, UR36, URZ, UPT {S2 Y}       // UP3 = (esc_cnt != 0)
    USHF.L.U32 UR39, UR27, 0x1f, URZ {S1 Y}                 // expect_phase = lap << 31 (hoisted early!)
    PRMT R84,  R34, 0x5140, R114 {S2 Y}                     // w0 h1 e0..1
    ISETP.LT.U32.AND P0, PT, R17, UR36, PT {S2 Y}           // P0 = (lane < esc_cnt)
    PRMT R85,  R34, 0x7362, R114 {S1 Y}                     // w0 h1 e2..3
    MOV R11, UR39 {S2 Y}                                    // Hoist a_empty phase -> 0 stall before TRYWAIT!
    IADD3 R25, R28, R17, RZ {S2 Y}                          // esc_idx = warp_esc_off + lane
    PRMT R86,  R35, 0x5140, R116 {S3 Y}                     // w0 h1 e4..5
    IMAD.WIDE.U32 R26, R25, 0x4, R118 {S1 Y}                // esc_ptr = esc_pool_own + esc_idx * 4
    PRMT R87,  R35, 0x7362, R116 {S1 Y}                     // w0 h1 e6..7
    PRMT R92,  R38, 0x5140, R14 {S1 Y}                      // w1 h1 e0..1
    PRMT R93,  R38, 0x7362, R14 {S1 Y}                      // w1 h1 e2..3
    PRMT R94,  R39, 0x5140, R12 {S1 Y}                      // w1 h1 e4..5
    @P0 LDG.E R24, desc[UR42][R26.64] {S1 W1 R- B-}         // Cold escape prefetch -> R24 (W1; +100 cy early!)
    PRMT R95,  R39, 0x7362, R12 {S7 Y}                      // w1 h1 e6..7 (R32..39 now dead!)
    // Early STTM.x16 waves 0..1 (~80 cy earlier!) -> R0/B0 tracks R80..R95.
    xl_w07_wait_ae:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P1, [UR34+0x40], R11 {S2 W3 R0 B-}
    @!P1 BRA.U.ANY xl_w07_wait_ae
    STTM.x16 tmem[UR54], R80 {S1 W- R0 B-}                  // Store waves 0..1 (cols +0..+15) -> TMEM
    // Drain B2 (frees R2 from B1 + prev STTM.x16 R96), advance R22:23, fire Next B0 low s4=0!
    @P6 IADD3 R22, P0, PT, R22, UR60, RZ {S4 Y W- R- B2}    // B0/B1 low ptr += stride (wait B2!)
    @P6 IADD3.X R23, PT, PT, R23, RZ, RZ, P0, !PT {S2 Y}
    // Unpack Block 0 waves 2..3 (low=R40..47, nib=R68..71 -> R96..R111; NO B0 wait!).
    LOP3.LUT R113, R68, 0x87878787, RZ, 0xc0, !PT {S2 Y}    // w2 h0 e0..3 LO (hides IADD3.X -> LDG!)
    LOP3.LUT R115, R69, 0x87878787, RZ, 0xc0, !PT {S1 Y}    // w2 h0 e4..7 LO
    @P6 LDG.E.NA.ENL2.LTC256B.256.CONSTANT R36, R32, desc[UR44][R22.64] {S4 W4 R- B-}  // Next B0 low s4=0
    LOP3.LUT R117, R70, 0x87878787, RZ, 0xc0, !PT {S1 Y}    // w3 h0 e0..3 LO
    LOP3.LUT R15,  R71, 0x87878787, RZ, 0xc0, !PT {S1 Y}    // w3 h0 e4..7 LO
    SHF.R.W.U32 R68, R68, 0x4, R68 {S1 Y}
    IMAD.IADD R113, R112, 0x1, R113 {S1 Y}
    SHF.R.W.U32 R69, R69, 0x4, R69 {S1 Y}
    IMAD.IADD R115, R112, 0x1, R115 {S1 Y}
    SHF.R.W.U32 R71, R71, 0x4, R71 {S1 Y}
    IMAD.IADD R117, R112, 0x1, R117 {S1 Y}
    LOP3.LUT R116, R69, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    IMAD.IADD R15,  R112, 0x1, R15 {S1 Y}
    SHF.R.W.U32 R70, R70, 0x4, R70 {S2 Y}
    LOP3.LUT R114, R68, 0x87878787, RZ, 0xc0, !PT {S2 Y}
    LOP3.LUT R14,  R70, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    LOP3.LUT R12,  R71, 0x87878787, RZ, 0xc0, !PT {S2 Y}    // R68..71 now dead!
    @P6 LDG.E.NA.ENL2.LTC256B.256.CONSTANT R68, R64, desc[UR44][R22.64+0x2000] {S4 W4 R- B-}  // Next B0 nib
    PRMT R96,  R40, 0x5140, R113 {S1 Y}                     // w2 h0 e0..1
    IMAD.IADD R114, R13, 0x1, R114 {S1 Y}
    PRMT R97,  R40, 0x7362, R113 {S1 Y}                     // w2 h0 e2..3
    UIADD3 UR26, UPT, UPT, UR26, 0x2, URZ {S1 Y}            // slot += 2 (hoisted early!)
    @P6 IADD3 R62, P0, PT, R62, UR60, RZ {S2 Y}             // B1 nib ptr += stride (B2 drained!)
    PRMT R98,  R41, 0x5140, R115 {S2 Y}                     // w2 h0 e4..5
    @P6 IADD3.X R63, PT, PT, R63, RZ, RZ, P0, !PT {S1 Y}
    IMAD.IADD R116, R13, 0x1, R116 {S1 Y}
    PRMT R99,  R41, 0x7362, R115 {S2 Y}                     // w2 h0 e6..7
    @P6 IADD3 R58, P0, PT, R58, UR60, RZ {S2 Y}             // B2 low ptr += stride
    PRMT R104, R44, 0x5140, R117 {S2 Y}                     // w3 h0 e0..1
    @P6 IADD3.X R59, PT, PT, R59, RZ, RZ, P0, !PT {S1 Y}
    IMAD.IADD R14,  R13, 0x1, R14 {S1 Y}
    PRMT R105, R44, 0x7362, R117 {S1 Y}                     // w3 h0 e2..3
    UISETP.GE.U32.AND UP0, UPT, UR26, 0x8, UPT {S1 Y}       // slot >= 8? (hoisted early!)
    @P6 IADD3 R60, P0, PT, R60, UR60, RZ {S2 Y}             // B2 nib ptr += stride
    PRMT R106, R45, 0x5140, R15 {S2 Y}                      // w3 h0 e4..5
    @P6 IADD3.X R61, PT, PT, R61, RZ, RZ, P0, !PT {S1 Y}
    IMAD.IADD R12,  R13, 0x1, R12 {S1 Y}
    PRMT R107, R45, 0x7362, R15 {S2 Y}                      // w3 h0 e6..7
    PRMT R100, R42, 0x5140, R114 {S1 Y}                     // w2 h1 e0..1
    PRMT R101, R42, 0x7362, R114 {S1 Y}                     // w2 h1 e2..3
    @UP0 UIADD3 UR26, UPT, UPT, UR26, -0x8, URZ {S1 Y}
    PRMT R102, R43, 0x5140, R116 {S1 Y}                     // w2 h1 e4..5
    @UP0 UIADD3 UR27, UPT, UPT, UR27, 0x1, URZ {S1 Y}
    PRMT R103, R43, 0x7362, R116 {S1 Y}                     // w2 h1 e6..7
    PRMT R108, R46, 0x5140, R14 {S1 Y}                      // w3 h1 e0..1
    PRMT R109, R46, 0x7362, R14 {S1 Y}                      // w3 h1 e2..3
    PRMT R110, R47, 0x5140, R12 {S1 Y}                      // w3 h1 e4..5
    PRMT R111, R47, 0x7362, R12 {S2 Y}                      // w3 h1 e6..7 (R40..47 now dead!)
    @P6 LDG.E.NA.ENL2.LTC256B.256.CONSTANT R44, R40, desc[UR44][R22.64+0x1000] {S4 W4 R- B-}  // Next B0 low s4=1
    STTM.x16 tmem[UR54+0x10], R96 {S1 W- R2 B-}             // Store waves 2..3 (cols +16..+31; R2/B2 tracks R96..111!)
    // Unpack Block 1 waves 4..5 (wait B5 for B1 LDGs, wait B0 before overwriting R80..R95 — 0 cy!).
    LOP3.LUT R113, R72, 0x87878787, RZ, 0xc0, !PT {S1 Y W- R- B5}  // w4 h0 e0..3 LO (wait B5!)
    LOP3.LUT R115, R73, 0x87878787, RZ, 0xc0, !PT {S1 Y}    // w4 h0 e4..7 LO
    LOP3.LUT R117, R74, 0x87878787, RZ, 0xc0, !PT {S1 Y}    // w5 h0 e0..3 LO
    LOP3.LUT R15,  R75, 0x87878787, RZ, 0xc0, !PT {S1 Y}    // w5 h0 e4..7 LO
    SHF.R.W.U32 R72, R72, 0x4, R72 {S1 Y}
    IMAD.IADD R113, R112, 0x1, R113 {S1 Y}
    SHF.R.W.U32 R73, R73, 0x4, R73 {S1 Y}
    IMAD.IADD R115, R112, 0x1, R115 {S1 Y}
    SHF.R.W.U32 R75, R75, 0x4, R75 {S1 Y}
    IMAD.IADD R117, R112, 0x1, R117 {S1 Y}
    LOP3.LUT R116, R73, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    IMAD.IADD R15,  R112, 0x1, R15 {S1 Y}
    SHF.R.W.U32 R74, R74, 0x4, R74 {S2 Y}
    LOP3.LUT R114, R72, 0x87878787, RZ, 0xc0, !PT {S2 Y}
    LOP3.LUT R14,  R74, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    LOP3.LUT R12,  R75, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    PRMT R80,  R48, 0x5140, R113 {S1 Y W- R- B0}            // w4 h0 e0..1 (wait B0 from STTM.x16 R80 -> 0 cy!)
    IMAD.IADD R114, R13, 0x1, R114 {S1 Y}
    PRMT R81,  R48, 0x7362, R113 {S1 Y}                     // w4 h0 e2..3
    PRMT R82,  R49, 0x5140, R115 {S1 Y}                     // w4 h0 e4..5
    IMAD.IADD R116, R13, 0x1, R116 {S1 Y}
    PRMT R83,  R49, 0x7362, R115 {S1 Y}                     // w4 h0 e6..7
    PRMT R88,  R52, 0x5140, R117 {S1 Y}                     // w5 h0 e0..1
    IMAD.IADD R14,  R13, 0x1, R14 {S1 Y}
    PRMT R89,  R52, 0x7362, R117 {S1 Y}                     // w5 h0 e2..3
    PRMT R90,  R53, 0x5140, R15 {S1 Y}                      // w5 h0 e4..5
    IMAD.IADD R12,  R13, 0x1, R12 {S1 Y}
    PRMT R91,  R53, 0x7362, R15 {S1 Y}                      // w5 h0 e6..7
    PRMT R84,  R50, 0x5140, R114 {S1 Y}                     // w4 h1 e0..1
    PRMT R85,  R50, 0x7362, R114 {S1 Y}                     // w4 h1 e2..3
    PRMT R86,  R51, 0x5140, R116 {S1 Y}                     // w4 h1 e4..5
    PRMT R87,  R51, 0x7362, R116 {S1 Y}                     // w4 h1 e6..7
    PRMT R92,  R54, 0x5140, R14 {S1 Y}                      // w5 h1 e0..1
    PRMT R93,  R54, 0x7362, R14 {S1 Y}                      // w5 h1 e2..3
    PRMT R94,  R55, 0x5140, R12 {S1 Y}                      // w5 h1 e4..5
    PRMT R95,  R55, 0x7362, R12 {S5 Y}                      // w5 h1 e6..7
    STTM.x16 tmem[UR54+0x20], R80 {S1 W- R0 B-}             // Store Block 1 (cols +32..+47) -> TMEM
    BRA.U !UP2, xl_w07_after_sttm
    // Unpack Block 2 half-wave (wait B2 for STTM.x16 R96 -> 0 cy!).
    LOP3.LUT R113, R76, 0x87878787, RZ, 0xc0, !PT {S2 Y}    // w6 h0 e0..3 LO (B5 already drained!)
    IMAD.MOV.U32 R100, RZ, RZ, RZ {S2 Y W- R- B2}           // wait B2 from STTM.x16 R96 (0 cy!)
    SHF.R.W.U32 R76, R76, 0x4, R76 {S1 Y}                   // rotr4(nv_h)
    IMAD.MOV.U32 R101, RZ, RZ, RZ {S2 Y}
    IMAD.IADD R113, R112, 0x1, R113 {S2 Y}
    IMAD.MOV.U32 R102, RZ, RZ, RZ {S1 Y}
    LOP3.LUT R114, R76, 0x87878787, RZ, 0xc0, !PT {S1 Y}    // w6 h0 e4..7 HI
    IMAD.MOV.U32 R103, RZ, RZ, RZ {S4 Y}
    IMAD.IADD R114, R13, 0x1, R114 {S1 Y}
    PRMT R96,  R56, 0x5140, R113 {S2 Y}
    PRMT R97,  R56, 0x7362, R113 {S2 Y}
    PRMT R98,  R57, 0x5140, R114 {S1 Y}
    PRMT R99,  R57, 0x7362, R114 {S5 Y}
    STTM.x8 tmem[UR54+0x30], R96 {S1 W- R0 B-}              // Store Block 2 (cols +48..+55) -> TMEM
    xl_w07_after_sttm:
    BRA.U UP3, xl_w07_patch_escapes_cold                    // Non-zero escapes -> lossless direct-TMEM patch!
    FENCE.VIEW.ASYNC.T {S2 W5 R- B-}                        // Fence STTMs on W5
    xl_w07_signal_af:
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR34], RZ {S1 W- R0 B5}  // Wait ONLY B5 (FENCE)
    UISETP.NE.U32.AND UP0, UPT, UR62, URZ, UPT          // is_lm?
    BRA.U !UP0, xl_w07_no_lm_redg
    ULOP3.LUT UP1, URZ, UR58, 0x1, URZ, 0xc0, !UPT      // odd incremented iter?
    UMOV UR39, 0x12c                                    // 2 LM tiles = 300 x 256B
    @UP1 UMOV UR39, 0x96                                // odd tail tile = 150 x 256B
    UPLOP3.LUT UP0, UPT, !UP1, UP4, UPT, 0xfc, 0x0      // even iter || is_last_iter
    BRA.U !UP0, xl_w07_iter_loop
    MOV R10, UR39
    @P2 REDG.E.ADD.STRONG.GPU [RZ.U32+UR10+0x80], R10
    BRA.U !UP4, xl_w07_iter_loop
    BRA.U xl_tq_dequeue {S5 W- R- B0,2,4}
    xl_w07_no_lm_redg:
    BRA.U !UP4, xl_w07_iter_loop                            // Next stage
    @P2 REDG.E.ADD.STRONG.GPU [RZ.U32+UR10+0x80], R10
    BRA.U xl_tq_dequeue {S5 W- R- B0,2,4}

    xl_w07_check_attn12:
    LDCU UR35, c[0x0][0x5ec]
    UIADD3 UR35, UPT, UPT, UR35, UR52, URZ              // cur_pos = pos + step
    UIADD3 UR36, UPT, UPT, UR35, -0x1, URZ              // cur_pos - 1
    UISETP.EQ.U32.AND UP0, UPT, UR35, URZ, UPT          // cur_pos == 0?
    @UP0 UMOV UR36, URZ                                 // past_m1 = max(cur_pos, 1) - 1
    USHF.R.U32.HI UR36, URZ, 0x6, UR36                  // tc_m1 = past_m1 >> 6 (0..15)
    UIADD3 UR37, UPT, UPT, UR36, 0x1, URZ               // tc = tc_m1 + 1 (1..16)
    USHF.L.U32 UR36, UR36, 0x1, URZ
    LDCU.U16 UR36, c[0x3][UR36+0x08d0]                  // (cps << 8) | n_splits
    ULOP3.LUT UR38, UR36, 0xff, URZ, 0xc0, !UPT         // n_splits (1..5)
    USHF.R.U32.HI UR36, URZ, 0x8, UR36                  // cps (1..4)
    UIADD3 UR38, UPT, UPT, UR38, -0x1, -UR51            // rev_sp = n_splits - 1 - sp
    UIMAD UR38, UR38, UR36, URZ                         // ch_start = rev_sp * cps
    UIADD3 UR37, UPT, UPT, UR37, -UR38, URZ             // rem_ch = tc - ch_start (>= 1)
    UISETP.LT.U32.AND UP0, UPT, UR37, UR36, UPT
    USEL UR37, UR37, UR36, UP0                          // n_ch = min(rem_ch, cps)
    UISETP.GE.U32.AND UP0, UPT, UR37, 0x2, UPT          // Join 12w HMMA MHA iff n_ch >= 2
    BRA.U !UP0, xl_tq_dequeue
    MOV R24, UR26
    MOV R25, UR27
    ULEA UR36, UR17, UR16, 0x3
    @P4 STS.64 [UR36+0x780], R24                        // Save W0..7 {slot, lap} across 12w HMMA MHA
    BRA.U xl_mha_hmma


    // =================================================================================================================
    // ENGINE 2: [W12] tcgen05 Tensor Core Engine (kWS=8 x 56 cols, 6 / 6.5 waves, local-first cids)
    //   Persistent URs: UR14=act_seen_mask (9b), UR15=lm_seen_mask (2b), UR20=a_slot (0..7), UR21=a_lap,
    //                   UR22=d_slot (0..3), UR23=d_lap, UR25=act_seen_epoch, UR26=lm_seen_step,
    //                   UR27=done_epoch, UR28=done_lm_step, UR29=max_free_ep, UR30=max_free_lm,
    //                   UR54:55=idesc, UR57=0, UR58=rank0_smem_base
    // =================================================================================================================
    xl_eng_w12:
    LDCU.128 UR40, c[0x3][0x830]                        // UR41=UR43=0x4008
    UMOV UR45, 0x4008
    UMOV UR47, 0x4008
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
    BRA.U xl_tq_dequeue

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
    BRA.U !UP4, xl_w12_free_lm_loop
    UMOV UR27, UR36
    ULOP3.LUT UR56, UR36, 0x3, URZ, 0xc0, !UPT
    LDS R32, [UR16+0xa74]                               // my_rank (>= 70 has no DN tasks!)
    R2UR UR37, R32
    UISETP.GE.U32.AND UP6, UPT, UR37, 0x46, UPT         // SM >= 70 waits W15 act_full[b][8]
    BRA.U !UP6, xl_w12_free_do
    USHF.R.U32.HI UR37, URZ, 0x2, UR36                  // lap = next_ep >> 2
    USHF.L.U32 UR37, UR37, 0x1f, URZ
    MOV R32, UR37
    UIMAD UR37, UR56, 0x48, UR16
    xl_w12_wait_f8:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR37+0x1c8], R32
    @!P0 BRA.U.ANY xl_w12_wait_f8
    xl_w12_free_do:
    ULEA UR56, UR56, UR58, 0x3
    UIADD3 UR56, UPT, UPT, UR56, 0x128, URZ             // Rank-0 &layer_free[slot] (mbar 37..40)
    UTCBAR [UR56], URZ
    BRA.U xl_w12_free_layer_loop
    xl_w12_free_lm_loop:
    UIADD3 UR36, UPT, UPT, UR28, 0x1, URZ               // next_lm = done_lm_step + 1
    UISETP.LT.AND UP4, UPT, UR36, UR35, UPT             // next_lm < target_lm?
    UISETP.LT.AND UP4, UPT, UR36, UR30, UP4             // && next_lm < max_free_lm?
    @UP4 UMOV UR28, UR36
    @UP4 ULOP3.LUT UR56, UR36, 0x1, URZ, 0xc0, !UPT
    @UP4 ULEA UR56, UR56, UR58, 0x3
    @UP4 UIADD3 UR56, UPT, UPT, UR56, 0x168, URZ        // Rank-0 &lm_free[slot] (mbar 45..46)
    @UP4 UTCBAR [UR56], URZ
    BRA.U UP4, xl_w12_free_lm_loop
    BRA.U UP0, xl_teardown
    BRA.U UP1, xl_tq_dequeue                            // STEP_END
    UISETP.EQ.U32.AND UP4, UPT, UR32, 0x1, UPT          // KIND_ATTN (after safe layer_free!)
    BRA.U UP4, xl_tq_dequeue
    // Compute ring base, mbar base, parity, and seen_mask update for layer (UP3=0) vs LM (UP3=1)
    UISETP.NE.U32.AND UP4, UPT, UR34, UR25, !UP3        // new layer epoch?
    @UP4 UMOV UR25, UR34
    @UP4 UMOV UR14, URZ
    UISETP.NE.U32.AND UP4, UPT, UR52, UR26, UP3         // new LM step?
    @UP4 UMOV UR26, UR52
    @UP4 UMOV UR15, URZ
    // Table-driven W12 kind config: {UR60=cid_base, UR61=k_mask, UR62=xor_side, UR63=is_832_xor}
    ULEA UR36, UR24, UR32, 0x3                          // side * 8 + kind
    USHF.L.U32 UR36, UR36, 0x4, URZ                     // * 16 B
    LDCU.128 UR60, c[0x3][UR36+0x0b00]                  // load w12_kind_cfg[side][kind]
    // Layer ring slot & phase vs LM ring slot & phase
    ULOP3.LUT UR36, UR34, 0x3, URZ, 0xc0, !UPT          // b_layer = epoch & 3
    USHF.R.U32.HI UR37, URZ, 0x2, UR34                  // lap_layer = epoch >> 2
    USHF.L.U32 UR37, UR37, 0x1f, URZ
    UIMAD UR35, UR36, 0x48, UR16
    UIADD3 UR35, UPT, UPT, UR35, 0x188, URZ             // UR35 = &act_full[b_layer][0] (mbar 49 + b*9)
    USHF.L.U32 UR38, UR36, 0xa, URZ
    UIADD3 UR38, UPT, UPT, UR38, 0x100, URZ             // layer_ring[b_layer] desc_off (0x1000+b*0x4000 >> 4)
    @UP3 ULOP3.LUT UR36, UR52, 0x1, URZ, 0xc0, !UPT     // b_lm = step & 1
    @UP3 USHF.R.U32.HI UR37, URZ, 0x1, UR52             // lap_lm = step >> 1
    @UP3 USHF.L.U32 UR37, UR37, 0x1f, URZ
    @UP3 USHF.L.U32 UR35, UR36, 0x4, URZ
    @UP3 UIADD3 UR35, UPT, UPT, UR35, UR16, URZ
    @UP3 UIADD3 UR35, UPT, UPT, UR35, 0x2a8, URZ        // UR35 = &act_lm_full[b_lm][0] (mbar 85 + b*2)
    @UP3 USHF.L.U32 UR38, UR36, 0x8, URZ
    @UP3 UIADD3 UR38, UPT, UPT, UR38, 0x1100, URZ       // lm_ring[b_lm] desc_off (0x11000+b*0x1000 >> 4)
    UIADD3 UR38, UPT, UPT, UR38, 0x80040, URZ           // full SMEM gdesc lo base (0x80040 + off)
    MOV R33, UR37                                       // act_full phase bit
    UMOV UR31, UR50                                     // stages_in_task (2 or 4)
    UMOV UR39, URZ                                      // c = 0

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
    @!UP3 UMOV UR14, UR40
    @UP3  UMOV UR15, UR40
    ULEA UR53, UR53, UR35, 0x3                          // &act_full[b][cid]
    UIADD3 UR40, UPT, UPT, UR38, UR36, URZ              // B[0] gdesc lo
    ULEA UR52, UR22, 0x1c0, 0x4                         // D TMEM col = 448 + d_slot * 16
    UIMAD UR48, UR20, 0x38, URZ                         // A TMEM col = a_slot * 56
    ULEA UR56, UR20, UR16, 0x3                          // &a_full (+0x00), &a_empty (+0x40)
    ULEA UR33, UR22, UR16, 0x3                          // &d_full (+0x80), &d_empty (+0xa0)
    USHF.L.U32 UR36, UR23, 0x1f, URZ
    MOV R32, UR36                                       // d_empty phase
    USHF.L.U32 UR36, UR21, 0x1f, URZ
    MOV R34, UR36                                       // a_full phase
    UIADD3 UR42, UPT, UPT, UR40, 0x10, URZ
    UIADD3 UR44, UPT, UPT, UR40, 0x20, URZ
    UIADD3 UR46, UPT, UPT, UR40, 0x30, URZ
    UIADD3 UR49, UPT, UPT, UR48, 0x8, URZ
    UIADD3 UR50, UPT, UPT, UR48, 0x10, URZ
    UIADD3 UR51, UPT, UPT, UR48, 0x18, URZ
    BRA.U !UP4, xl_w12_d_ok
    xl_w12_wait_de:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR33+0xa0], R32
    @!P0 BRA.U.ANY xl_w12_wait_de
    xl_w12_d_ok:
    xl_w12_wait_af:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR56], R34
    @!P0 BRA.U.ANY xl_w12_wait_af
    BRA.U !UP6, xl_w12_wait_act_cold                    // 95%+ seen_mask hit falls straight into UTCHMMA!
    xl_w12_act_ready:
    // Burst 0 (4 full waves) fires IMMEDIATELY after waits with ZERO filler!
    UTCHMMA tmem[UR48], gdesc[UR40], tmem[UR52], tmem[UR54], idesc[UR55], UP5
    UTCHMMA tmem[UR49], gdesc[UR42], tmem[UR52], tmem[UR54], idesc[UR55], UPT
    UTCHMMA tmem[UR50], gdesc[UR44], tmem[UR52], tmem[UR54], idesc[UR55], UPT
    UTCHMMA tmem[UR51], gdesc[UR46], tmem[UR52], tmem[UR54], idesc[UR55], UPT
    UIADD3 UR48, UPT, UPT, UR48, 0x20, URZ
    UIADD3 UR49, UPT, UPT, UR49, 0x20, URZ
    UIADD3 UR50, UPT, UPT, UR50, 0x20, URZ              // A[6] hoisted before Burst 1!
    UIADD3 UR40, UPT, UPT, UR40, 0x40, URZ
    UIADD3 UR42, UPT, UPT, UR42, 0x40, URZ
    UIADD3 UR44, UPT, UPT, UR44, 0x40, URZ              // B[6] hoisted before Burst 1!
    UIADD3 UR56, UPT, UPT, UR56, 0x40, URZ              // &a_empty[a_slot] hoisted before Burst 1!
    UTCHMMA tmem[UR48], gdesc[UR40], tmem[UR52], tmem[UR54], idesc[UR55], UPT
    UTCHMMA tmem[UR49], gdesc[UR42], tmem[UR52], tmem[UR54], idesc[UR55], UPT
    BRA.U UP2, xl_w12_mma_done                          // !is_832 -> 6 waves done!
    UTCHMMA tmem[UR50], gdesc[UR44], tmem[UR52], tmem[UR54], idesc[UR55], UPT
    xl_w12_mma_done:
    UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ
    @UP1 UIADD3 UR22, UPT, UPT, UR22, 0x1, URZ
    UIADD3 UR39, UPT, UPT, UR39, 0x1, URZ
    UISETP.EQ.U32.AND UP4, UPT, UR20, 0x8, UPT
    UISETP.EQ.U32.AND UP6, UPT, UR22, 0x4, UP1
    UISETP.LT.U32.AND UP0, UPT, UR39, UR31, UPT
    UTCBAR [UR56], URZ
    ULOP3.LUT UR20, UR20, 0x7, URZ, 0xc0, !UPT          // a_slot &= 7
    @UP1 ULOP3.LUT UR22, UR22, 0x3, URZ, 0xc0, !UPT     // d_slot &= 3
    @UP1 UIADD3 UR56, UPT, UPT, UR33, 0x80, URZ         // &d_full[d_slot] (+0x80)
    @UP4 UIADD3 UR21, UPT, UPT, UR21, 0x1, URZ
    @UP6 UIADD3 UR23, UPT, UPT, UR23, 0x1, URZ
    @UP1 UTCBAR [UR56], URZ
    BRA.U UP0, xl_w12_stage_loop
    BRA.U xl_tq_dequeue
    xl_w12_wait_act_cold:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR53], R33      // Cold out-of-line poll act_full[cid]
    @!P0 BRA.U.ANY xl_w12_wait_act_cold
    BRA.U xl_w12_act_ready

    // =================================================================================================================
    // ENGINE 3: [W13] Unified Weight + KV 2D TMA L2 Prefetcher
    //   Weights: 2 KiB sink -> 32 KiB L2 256B-promotion. KV (pos>=128): 8 KiB K + 8 KiB V -> +0x15800 sink.
    // =================================================================================================================
    xl_eng_w13:
    LDCU UR18, c[0x0][0x5f4]                            // pf_window_units
    UISETP.EQ.U32.AND UP0, UPT, UR18, URZ, UPT          // pf_window_units == 0 -> park W13 at BAR.SYNC!
    BRA.U UP0, xl_teardown
    LDCU.64 UR56, c[0x0][0x348]                         // &mw0
    UISETP.NE.U32.AND UP0, UPT, UR24, URZ, UPT
    UIMAD.WIDE.U32 UR56, UR24, 0x80, UR56               // &mw[side] = &mw0 + side * 0x80
    UIADD3.64 UR44, UPT, UPT, UR56, 0x100, URZ          // &mkv[side] = &mw[side] + 0x100
    USEL UR43, UR2, UR1, UP0                            // units_d_own (total weight units/step)
    // Enable KV L2 prefetch for max_cur_pos >= 128; O(1) per-slot step/layer cursors (R21, R28, R29, R31).
    LDCU UR50, c[0x0][0x5ec]                            // UR50 = pos (persistent in W13 for future-KV skip)
    UIADD3 UR36, UPT, UPT, UR50, UR0, URZ               // pos + n_steps
    UIADD3 UR36, UPT, UPT, UR36, -0x1, URZ              // max_cur_pos = pos + n_steps - 1
    UISETP.GT.U32.AND UP0, UPT, UR36, UR3, UPT          // > max_ctx?
    @UP0 UMOV UR36, UR3
    UISETP.GE.U32.AND UP1, UPT, UR36, 0x80, UPT         // max_cur_pos >= 128 -> enable KV L2 prefetch!
    UIADD3 UR36, UPT, UPT, UR36, 0x3f, URZ
    USHF.R.U32.HI UR36, URZ, 0x6, UR36                  // kv_blks64
    UIMAD UR37, UR7, UR36, URZ                          // UR37 = kv_u_layer = n_h_loc * kv_blks64
    @!UP1 UMOV UR37, URZ                                // max_cur_pos < 128: W13 flat fast path!
    USHF.R.U32.HI UR38, URZ, 0x1, UR37                  // 16 KiB KV = 0.5x 32 KiB weight unit
    UISETP.EQ.U32.AND UP0, UPT, UR18, 0x1, UPT          // XL-7: pfw==1 -> LM-only mode!
    @!UP0 UIADD3 UR18, UPT, UPT, UR18, UR38, URZ        // Compensate pf_window for kv_u_layer/2
    UISETP.EQ.U32.AND UP0, UPT, UR24, URZ, UPT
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
    UISETP.GT.U32.AND UP0, UPT, UR18, UR15, UPT
    @UP0 UMOV UR15, UR18
    // skip_lead = min(pf_window_units >> 1, 256)
    USHF.R.U32.HI UR21, URZ, 0x1, UR18
    UISETP.LT.U32.AND UP0, UPT, UR21, 0x100, UPT
    USEL UR21, UR21, 0x100, UP0
    UISETP.EQ.U32.AND UP0, UPT, UR18, 0x1, UPT
    @UP0 UMOV UR21, 0x140                               // XL-7: jump +320 straight to LM start!
    // start_lead = min(192, pf_window_units >> 2)
    USHF.R.U32.HI UR46, URZ, 0x2, UR18
    MOV R26, UR46
    VIMNMX.U32 R26, PT, PT, R26, 0xc0, PT
    UMOV UR22, URZ                                      // busy mask
    UMOV UR23, URZ                                      // parity mask
    UMOV UR59, URZ                                      // finished mask
    UMOV UR54, URZ                                      // TMA X = 0
    MOV R22, 0x800                                      // weight tx_bytes = 2048 B
    MOV R30, 0x4000                                     // KV tx_bytes = 16384 B (2 x 8 KiB)
    MOV R23, 0x8                                        // ticket batch = 8
    @P4 ATOMG.E.MAX.STRONG.GPU PT, RZ, [RZ.U32+UR10], R26
    @P4 ATOMG.E.ADD.STRONG.GPU PT, R25, [RZ.U32+UR10], R23
    @P4 R2UR UR26, R25
    UIADD3 UR27, UPT, UPT, UR26, 0x8, URZ
    IADD3 R20, R17, UR26, RZ                            // my_ticket[lane] = base + lane
    MOV R21, UR19                                       // my_slot_end[lane] = units_per_step
    MOV R28, RZ                                         // my_l[lane] = 0
    MOV R29, UR40                                       // my_l_end[lane] = u_layer
    MOV R31, RZ                                         // my_step[lane] = 0
    UIADD3 UR26, UPT, UPT, UR26, 0x3, URZ

    xl_w13_sweep:
    ULOP3.LUT UP0, URZ, UR59, 0x7, UR22, 0xbe, !UPT
    BRA.U !UP0, xl_teardown
    UPLOP3.LUT UP1, UPT, UPT, UPT, UPT, 0x0, 0x0
    UMOV UR28, URZ
    @P4 LDG.E.STRONG.GPU R24, [RZ.U32+UR10+0x80]        // consumed_256B
    @P4 R2UR UR29, R24
    USHF.R.U32.HI UR29, URZ, 0x7, UR29                  // consumed_units = consumed_256B >> 7
    UIADD3 UR30, UPT, UPT, UR29, UR18, URZ              // limit = consumed + pf_window
    UISETP.EQ.U32.AND UP2, UPT, UR18, 0x1, UPT          // XL-7: LM-only stays dormant on 48L!
    @UP2 UMOV UR30, URZ                                 // limit = 0 on 48L; LM horizon wakes UR30!
    xl_w13_cons_wrap:
    UISETP.GE.U32.AND UP0, UPT, UR29, UR12, UPT         // O(1) consumed step wrap (0 iters 99.9%)
    @UP0 UIADD3 UR12, UPT, UPT, UR12, UR19, URZ
    BRA.U UP0, xl_w13_cons_wrap
    UIADD3 UR13, UPT, UPT, UR29, -UR12, UR19            // cons_loc = consumed % units_per_step
    UIADD3 UR14, UPT, UPT, UR13, UR18, URZ              // cons_loc + pf_win
    UIADD3 UR14, UPT, UPT, UR14, 0x140, URZ             // + 320 units (ramp LM in late L47!)
    UISETP.GE.U32.AND UP0, UPT, UR14, UR41, UPT         // horizon reached LM (>= layer_units_tot)?
    UIADD3 UR14, UPT, UPT, UR29, UR15, URZ              // lm_limit = consumed + max(pf_win, 1408)
    UISETP.GT.U32.AND UP2, UPT, UR14, UR12, UPT         // cap at cons_step_end (protect next step L0)
    @UP2 UMOV UR14, UR12
    UISETP.GT.U32.AND UP2, UPT, UR14, UR30, UP0         // apply only if UP0 && lm_limit > normal limit
    @UP2 UMOV UR30, UR14
    UIADD3 UR38, UPT, UPT, UR29, 0x40, URZ              // stale_thr = consumed + 64
    xl_w13_slot_loop:
    UBMSK UR32, UR28, 0x1
    ULOP3.LUT UP0, URZ, UR22, UR32, URZ, 0xc0, !UPT
    ULEA UR53, UR28, UR16, 0x3
    UIADD3 UR53, UPT, UPT, UR53, 0x100, URZ             // &pf_full[s] (mbar 32..34)
    USHF.R.U32.HI UR33, URZ, UR28, UR23
    USHF.L.U32 UR33, UR33, 0x1f, URZ
    MOV R25, UR33
    BRA.U !UP0, xl_w13_try_issue
    SYNCS.PHASECHK.TRANS64 P0, [UR53], R25
    @!P0 BRA.U.ANY xl_w13_next_slot
    ULOP3.LUT UR22, UR22, UR32, URZ, 0x3c, !UPT
    ULOP3.LUT UR23, UR23, UR32, URZ, 0x3c, !UPT
    UPLOP3.LUT UP1, UPT, UPT, UPT, UPT, 0xff, 0x0
    xl_w13_try_issue:
    ISETP.EQ.U32.AND P3, PT, R17, UR28, PT
    ULOP3.LUT UP2, URZ, UR59, UR32, URZ, 0xc0, !UPT
    @P3 R2UR UR33, R20                                  // u = my_ticket[s]
    @P3 R2UR UR34, R21                                  // s_end = my_slot_end[s]
    @P3 R2UR UR49, R31                                  // s_step = my_step[s]
    UISETP.GE.U32.AND UP0, UPT, UR33, UR20, UPT
    @UP0 ULOP3.LUT UR59, UR59, UR32, URZ, 0xfc, !UPT
    UISETP.GE.U32.OR  UP0, UPT, UR33, UR30, UP0
    UPLOP3.LUT UP0, UPT, UP0, UP2, UPT, 0xfc, 0x0
    UISETP.LT.U32.AND UP2, UPT, UR33, UR38, UPT
    BRA.U UP0, xl_w13_next_slot
    BRA.U UP2, xl_w13_stale_ff
    // O(1) per-slot step wrap (0 iters 99.9%)
    xl_w13_mod:
    UISETP.GE.U32.AND UP0, UPT, UR33, UR34, UPT
    @UP0 UIADD3 UR34, UPT, UPT, UR34, UR19, URZ
    @UP0 UIADD3 UR49, UPT, UPT, UR49, 0x1, URZ          // ++s_step on step wrap
    BRA.U UP0, xl_w13_mod
    UIADD3 UR35, UPT, UPT, UR33, -UR34, UR19            // u_loc = u - (s_end - units_per_step)
    // Short-ctx (kv_u_layer == 0): u_loc IS the flat weight stage directly!
    UISETP.EQ.U32.AND UP0, UPT, UR37, URZ, UPT
    BRA.U UP0, xl_w13_issue_w
    UISETP.GE.U32.AND UP0, UPT, UR35, UR41, UPT         // u_loc >= layer_units_tot (LM)?
    BRA.U !UP0, xl_w13_layer_unit
    UIADD3 UR35, UPT, UPT, UR35, -UR41, URZ
    UIADD3 UR35, UPT, UPT, UR35, UR42, URZ              // stage = w_layer_tot + (u_loc - layer_units_tot)
    BRA.U xl_w13_issue_w
    xl_w13_layer_unit:
    @P3 R2UR UR46, R28                                  // l = my_l[s]
    @P3 R2UR UR47, R29                                  // l_end = my_l_end[s]
    UISETP.EQ.U32.AND UP2, UPT, UR24, URZ, UPT          // UP2 = (side == 0)
    @UP2 ULOP3.LUT UR48, UR46, 0x1, URZ, 0xc0, !UPT     // D0: extra = l & 1
    @!UP2 ULOP3.LUT UR48, UR46, 0x3, URZ, 0xc0, !UPT
    UISETP.NE.U32.AND UP0, UPT, UR48, URZ, !UP2
    @!UP2 UMOV UR48, URZ
    @UP0 UMOV UR48, 0x1                               // D1: extra = ((l & 3) != 0)
    UIADD3 UR48, UPT, UPT, UR48, UR40, URZ              // u_cur = l0_u + extra
    UIADD3 UR48, UPT, UPT, UR47, -UR48, URZ             // l_start = l_end - u_cur
    UISETP.LT.U32.AND UP0, UPT, UR35, UR48, UPT         // step wrapped?
    @UP0 UMOV UR46, URZ
    @UP0 UMOV UR47, UR40
    xl_w13_div_l:
    UISETP.GE.U32.AND UP0, UPT, UR35, UR47, UPT
    BRA.U !UP0, xl_w13_div_l_done
    UIADD3 UR46, UPT, UPT, UR46, 0x1, URZ
    @UP2 ULOP3.LUT UR48, UR46, 0x1, URZ, 0xc0, !UPT
    @!UP2 ULOP3.LUT UR48, UR46, 0x3, URZ, 0xc0, !UPT
    UISETP.NE.U32.AND UP0, UPT, UR48, URZ, !UP2
    @!UP2 UMOV UR48, URZ
    @UP0 UMOV UR48, 0x1
    UIADD3 UR48, UPT, UPT, UR48, UR40, URZ
    UIADD3 UR47, UPT, UPT, UR47, UR48, URZ
    BRA.U xl_w13_div_l
    xl_w13_div_l_done:
    @P3 MOV R28, UR46
    @P3 MOV R29, UR47
    @UP2 ULOP3.LUT UR48, UR46, 0x1, URZ, 0xc0, !UPT
    @!UP2 ULOP3.LUT UR48, UR46, 0x3, URZ, 0xc0, !UPT
    UISETP.NE.U32.AND UP0, UPT, UR48, URZ, !UP2
    @!UP2 UMOV UR48, URZ
    @UP0 UMOV UR48, 0x1
    UIADD3 UR48, UPT, UPT, UR48, UR40, URZ              // u_cur
    UIADD3 UR35, UPT, UPT, UR35, -UR47, UR48            // rem = u_loc - (l_end - u_cur)
    UISETP.LT.U32.AND UP0, UPT, UR35, UR37, UPT         // rem < kv_u_layer?
    BRA.U UP0, xl_w13_issue_kv
    UIADD3 UR35, UPT, UPT, UR35, -UR37, URZ             // rem - kv_u_layer
    @UP2 UIMAD UR48, UR46, 0x591, URZ                   // D0: l * 1425
    @UP2 USHF.R.U32.HI UR48, URZ, 0x1, UR48             // >> 1
    @!UP2 UIMAD UR48, UR46, 0xad7, URZ                  // D1: l * 2775
    @!UP2 USHF.R.U32.HI UR48, URZ, 0x2, UR48            // >> 2
    UIADD3 UR35, UPT, UPT, UR48, UR35, URZ              // exact weight stage!
    xl_w13_issue_w:
    USHF.L.U32 UR55, UR35, 0x7, URZ
    ULEA UR52, UR28, UR16, 0xb
    UIADD3 UR52, UPT, UPT, UR52, 0x13000, URZ           // &pf_sink[s]
    @P4 SYNCS.ARRIVE.TRANS64 RZ, [UR53], R22
    UTMALDG.2D [UR52], [UR56]
    xl_w13_after_issue:
    ULOP3.LUT UR22, UR22, UR32, URZ, 0xfc, !UPT
    @P3 MOV R21, UR34                                   // save slot s_end (issue only!)
    @P3 MOV R31, UR49                                   // save slot s_step (issue only!)
    UPLOP3.LUT UP1, UPT, UPT, UPT, UPT, 0xff, 0x0
    xl_w13_claim:
    UISETP.EQ.U32.AND UP0, UPT, UR26, UR27, UPT
    BRA.U !UP0, xl_w13_pop
    @P4 ATOMG.E.ADD.STRONG.GPU PT, R25, [RZ.U32+UR10], R23
    @P4 R2UR UR26, R25
    UIADD3 UR27, UPT, UPT, UR26, 0x8, URZ
    xl_w13_pop:
    @P3 MOV R20, UR26
    UIADD3 UR26, UPT, UPT, UR26, 0x1, URZ
    xl_w13_next_slot:
    UIADD3 UR28, UPT, UPT, UR28, 0x1, URZ
    UISETP.LT.U32.AND UP0, UPT, UR28, 0x3, UPT
    BRA.U UP0, xl_w13_slot_loop
    BRA.U UP1, xl_w13_sweep
    LDG.E.STRONG.GPU R24, [RZ.U32+UR10+0x100]           // all_done
    ISETP.NE.U32.AND P0, PT, R24, RZ, PT
    VOTEU.ANY UP0, P0
    @UP0 UMOV UR59, 0x7
    BRA.U UP0, xl_w13_sweep
    NANOSLEEP 0x7f
    BRA.U xl_w13_sweep
    xl_w13_issue_kv:
    UMOV UR47, URZ                                      // blk64 = 0
    xl_w13_div_hd:
    UISETP.GE.U32.AND UP0, UPT, UR35, UR7, UPT
    @UP0 UIADD3 UR35, UPT, UPT, UR35, -UR7, URZ
    @UP0 UIADD3 UR47, UPT, UPT, UR47, 0x1, URZ
    BRA.U UP0, xl_w13_div_hd
    UIMAD UR48, UR46, UR7, UR35                         // l * n_h_loc + hd
    USHF.L.U32 UR48, UR48, 0x1, URZ                     // plane_k
    USHF.L.U32 UR47, UR47, 0x6, URZ                     // tok0 = blk64 << 6
    UIADD3 UR51, UPT, UPT, UR50, UR49, URZ              // cur_pos = pos + s_step
    UIADD3 UR52, UPT, UPT, UR47, 0x20, URZ              // tok0 + 32 (skip <50% full future KV blocks!)
    UISETP.GT.U32.AND UP0, UPT, UR52, UR51, UPT         // tok0 + 32 > cur_pos?
    BRA.U UP0, xl_w13_skip_future_kv
    UIMAD UR55, UR48, UR3, UR47                         // y_k = plane_k * max_ctx + tok0
    UIADD3 UR52, UPT, UPT, UR16, 0x15800, URZ           // &kv_pf_sink (8 KiB at +0x15800)
    @P4 SYNCS.ARRIVE.TRANS64 RZ, [UR53], R30            // expect_tx = 16384 B (K + V)
    UTMALDG.2D [UR52], [UR44]                           // K plane (64 tok = 8 KiB)
    UIADD3 UR55, UPT, UPT, UR55, UR3, URZ               // y_v = y_k + max_ctx
    UTMALDG.2D [UR52], [UR44]                           // V plane (64 tok = 8 KiB)
    BRA.U xl_w13_after_issue
    xl_w13_skip_future_kv:
    @P3 MOV R21, UR34                                   // save slot s_end
    @P3 MOV R31, UR49                                   // save slot s_step
    UPLOP3.LUT UP1, UPT, UPT, UPT, UPT, 0xff, 0x0       // mark moved = true (leave busy bit 0!)
    BRA.U xl_w13_claim
    xl_w13_stale_ff:
    UIADD3 UR34, UPT, UPT, UR29, UR21, URZ              // jump_target = consumed + skip_lead
    MOV R25, UR34
    @P4 ATOMG.E.MAX.STRONG.GPU PT, RZ, [RZ.U32+UR10], R25
    UISETP.LT.U32.AND UP0, UPT, UR26, UR34, UPT
    @UP0 UMOV UR26, UR27
    UPLOP3.LUT UP1, UPT, UPT, UPT, UPT, 0xff, 0x0
    BRA.U xl_w13_claim

    // =================================================================================================================
    // ENGINE 4 & 5: [W14] 1-Task-Ahead Scheduler & [W15] Deferred-LN Cluster-2 STAS.128 Poller
    // =================================================================================================================
    xl_eng_w14_w15:
    UISETP.EQ.U32.AND UP0, UPT, UR17, 0xf, UPT
    BRA.U UP0, xl_eng_w15

    // ---- W14: Static Per-SM Scheduler (0 ATOMG, 0 tq_take, Wave-0 [Q, KV_w0, All-ATTN]!) ----
    UISETP.EQ.U32.AND UP0, UPT, UR24, URZ, UPT
    UMOV UR29, 0x2d00                                   // D1 layer_tasks offset in c[0x3]
    @UP0 UMOV UR29, 0x0c00                              // D0 layer_tasks offset in c[0x3]
    UMOV UR36, 0x15ae0                                  // D1 layer bytes / 256 (88,800)
    @UP0 UMOV UR36, 0x16440                             // D0 layer bytes / 256 (91,200)
    UMOV UR27, 0x4a4                                    // D1 stages/layer = 1188
    @UP0 UMOV UR27, 0x4bc                               // D0 stages/layer = 1212
    LDCU.64 UR32, c[0x0][0x5e0]
    USEL UR32, UR32, UR33, UP0                          // UR32 = lm_off_256_own
    // XL-5: count batched LM tiles owned by this SM (<= 23 <= 32).
    UMOV UR12, URZ
    UMOV UR34, UR25
    xl_w14_lm_cnt:
    UISETP.LT.U32.AND UP1, UPT, UR34, UR5, UPT
    @UP1 UIADD3 UR12, UPT, UPT, UR12, 0x1, URZ
    @UP1 UIADD3 UR34, UPT, UPT, UR34, UR6, URZ
    BRA.U UP1, xl_w14_lm_cnt
    UMOV UR28, 0x38                                     // D1 qkv_cnt = 56 (ns>=2)
    @UP0 UMOV UR28, 0x3d                                // D0 qkv_cnt = 61 (ns>=2)
    UIADD3 UR21, UPT, UPT, UR28, UR7, URZ               // UR21 = qkv_attn0_end (D0=74, D1=68)
    UMOV UR19, URZ                                      // tq_seq
    UMOV UR30, URZ                                      // step = 0
    xl_w14_step_loop:
    LDCU UR55, c[0x0][0x5ec]                            // pos
    UIADD3 UR55, UPT, UPT, UR55, UR30, URZ              // cur_pos = pos + step
    UIADD3 UR44, UPT, UPT, UR55, -0x1, URZ              // cur_pos - 1
    UISETP.EQ.U32.AND UP0, UPT, UR55, URZ, UPT          // cur_pos == 0?
    @UP0 UMOV UR44, URZ                                 // past_m1 = max(cur_pos, 1) - 1
    USHF.R.U32.HI UR55, URZ, 0x6, UR44                  // tc_m1 = past_m1 >> 6 (0..15)
    USHF.L.U32 UR55, UR55, 0x1, URZ
    LDCU.U16 UR55, c[0x3][UR55+0x08d0]                  // (cps << 8) | n_splits
    ULOP3.LUT UR55, UR55, 0xff, URZ, 0xc0, !UPT         // UR55 = n_splits (1..3)
    // XL-1: ns==1 uses 1t Q + 2t KV @ [0x110]; ns>=2 keeps 2t Q + 3t KV @ [n_h].
    UISETP.EQ.U32.AND UP0, UPT, UR55, 0x1, UPT
    UISETP.EQ.U32.AND UP1, UPT, UR24, URZ, UPT
    USHF.L.U32 UR26, UR7, 0x1, URZ                      // ns>=2 q_cnt = 2*n_h
    UMOV UR28, 0x38
    @UP1 UMOV UR28, 0x3d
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
    xl_w14_state_loop:
    UISETP.EQ.U32.AND UP0, UPT, UR58, URZ, UPT          // state 0: [Q, KV_w0, ATTN(sp=ns-1..0)]
    BRA.U !UP0, xl_w14_chk_st1
    UISETP.LT.U32.AND UP0, UPT, UR25, UR26, UPT         // my_rank < q_cnt -> Q
    BRA.U !UP0, xl_w14_st0_kv0
    UIADD3 UR34, UPT, UPT, UR13, UR25, URZ              // rel_idx = qkv_base + my_rank
    UMOV UR58, 0x1                                      // next: Wave-1 KV_w1
    BRA.U xl_w14_emit_gemv
    xl_w14_st0_kv0:
    UISETP.LT.U32.AND UP0, UPT, UR25, UR53, UPT         // my_rank < attn_start -> KV_w0
    BRA.U !UP0, xl_w14_st0_attn
    UIADD3 UR34, UPT, UPT, UR13, UR25, URZ              // rel_idx = qkv_base + my_rank
    UMOV UR58, 0x2                                      // next: Phase 1 (O)
    BRA.U xl_w14_emit_gemv
    xl_w14_st0_attn:
    UMOV UR58, 0x2                                      // next: Phase 1 (O)
    UISETP.LT.U32.AND UP0, UPT, UR25, UR54, UPT         // my_rank < attn_end -> ATTN
    BRA.U !UP0, xl_w14_st2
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
    BRA.U xl_w14_emit_attn
    xl_w14_chk_st1:
    UISETP.EQ.U32.AND UP0, UPT, UR58, 0x1, UPT          // state 1: Wave-1 KV_w1 on Q SMs
    BRA.U !UP0, xl_w14_chk_st2
    UMOV UR58, 0x2                                      // next: Phase 1 (O)
    UISETP.LT.U32.AND UP0, UPT, UR25, UR20, UPT         // my_rank < kv_w1_cnt?
    BRA.U !UP0, xl_w14_st2
    UIADD3 UR34, UPT, UPT, UR53, UR25, URZ              // attn_start + my_rank
    UIADD3 UR34, UPT, UPT, UR13, UR34, URZ              // rel_idx = qkv_base + attn_start + my_rank
    BRA.U xl_w14_emit_gemv
    xl_w14_st2:
    UMOV UR58, 0x3                                      // next: Phase 2 (FC)
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x32, UPT         // O: my_rank < 50?
    BRA.U !UP0, xl_w14_st3
    UIADD3 UR34, UPT, UPT, UR21, UR25, URZ              // rel_idx = qkv_attn0_end + my_rank
    BRA.U xl_w14_emit_gemv
    xl_w14_chk_st2:
    UISETP.EQ.U32.AND UP0, UPT, UR58, 0x2, UPT          // state 2: Phase 1 (O)
    BRA.U UP0, xl_w14_st2
    UISETP.EQ.U32.AND UP0, UPT, UR58, 0x3, UPT          // state 3: Phase 2 (FC)
    BRA.U !UP0, xl_w14_chk_st4
    xl_w14_st3:
    UMOV UR58, 0x4                                      // next: Phase 3 (DN)
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x46, UPT         // FC: my_rank < 70?
    BRA.U !UP0, xl_w14_st5
    UIADD3 UR34, UPT, UPT, UR21, 0x32, URZ
    UIADD3 UR34, UPT, UPT, UR34, UR25, URZ              // rel_idx = qkv_attn0_end + 50 + my_rank
    BRA.U xl_w14_emit_gemv
    xl_w14_chk_st4:
    UISETP.EQ.U32.AND UP0, UPT, UR58, 0x4, UPT          // state 4: Phase 3 (DN)
    BRA.U !UP0, xl_w14_chk_st5
    UMOV UR58, 0x5                                      // next: advance layer
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x46, UPT         // DN: my_rank < 70?
    BRA.U !UP0, xl_w14_st5
    UIADD3 UR34, UPT, UPT, UR21, 0x78, URZ
    UIADD3 UR34, UPT, UPT, UR34, UR25, URZ              // rel_idx = qkv_attn0_end + 120 + my_rank
    BRA.U xl_w14_emit_gemv
    xl_w14_chk_st5:
    UISETP.EQ.U32.AND UP0, UPT, UR58, 0x5, UPT          // state 5: advance layer
    BRA.U !UP0, xl_w14_chk_st6
    xl_w14_st5:
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x46, UPT         // SM < 70: gate L->L+1 on act_full[ep&3][cid]
    BRA.U !UP0, xl_w14_st5_adv
    UIMAD UR44, UR30, UR4, UR31                         // ep = step * n_layers + layer
    ULOP3.LUT UR45, UR44, 0x3, URZ, 0xc0, !UPT          // b = ep & 3
    USHF.R.U32.HI UR46, URZ, 0x2, UR44                  // lap = ep >> 2
    USHF.L.U32 UR46, UR46, 0x1f, URZ
    MOV R26, UR46                                       // phase = (lap & 1) << 31
    UIMAD UR45, UR45, 0x48, UR16                        // &act_full[b] base
    xl_w14_wait_lgate:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR45+0x1b0], R26
    @!P0 BRA.U.ANY xl_w14_wait_lgate
    xl_w14_st5_adv:
    UIADD3 UR31, UPT, UPT, UR31, 0x1, URZ               // ++layer
    UISETP.LT.U32.AND UP0, UPT, UR31, UR4, UPT          // layer < n_layers?
    @UP0 UMOV UR58, URZ                                 // -> state 0 (next layer)
    BRA.U UP0, xl_w14_state_loop
    UMOV UR58, 0x6                                      // -> state 6 (LM)
    xl_w14_chk_st6:
    UISETP.EQ.U32.AND UP0, UPT, UR58, 0x6, UPT          // state 6: 1-task batched LM!
    BRA.U !UP0, xl_w14_done_step
    UISETP.EQ.U32.AND UP0, UPT, UR35, URZ, UPT
    UISETP.NE.U32.AND UP0, UPT, UR12, URZ, UP0
    BRA.U !UP0, xl_w14_emit_se
    USHF.L.U32 UR40, UR4, 0x10, URZ
    ULOP3.LUT UR40, UR40, 0x5, URZ, 0xfc, !UPT          // (n_layers << 16) | KIND_LM
    USHF.L.U32 UR44, UR12, 0x11, URZ                    // (my_lm_cnt * 2) << 16
    ULOP3.LUT UR41, UR25, UR44, URZ, 0xfc, !UPT         // (stages << 16) | my_rank
    USHF.L.U32 UR42, UR30, 0x10, URZ                    // (step << 16) | 0
    UIMAD UR43, UR25, 0x96, UR32                        // lm_off + my_rank * 150
    UIMAD UR39, UR4, UR27, URZ
    ULEA UR39, UR25, UR39, 0x1                          // base_stage = lm_base + my_rank * 2
    UMOV UR35, 0x1
    BRA.U xl_w14_push_tq
    xl_w14_emit_se:
    UIADD3 UR44, UPT, UPT, UR30, 0x1, URZ
    UISETP.EQ.U32.AND UP0, UPT, UR44, UR0, UPT          // is_last_step?
    UMOV UR40, 0x6                                      // KIND_STEP_END
    @UP0 UMOV UR40, 0x7                                 // KIND_DONE
    UMOV UR41, URZ
    USHF.L.U32 UR42, UR30, 0x10, URZ                    // (step << 16)
    UMOV UR43, URZ
    UMOV UR58, 0x7                                      // -> finish step after push
    BRA.U xl_w14_push_tq
    xl_w14_done_step:
    UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ               // ++step
    UISETP.EQ.U32.AND UP0, UPT, UR30, UR0, UPT
    BRA.U UP0, xl_teardown
    BRA.U xl_w14_step_loop
    xl_w14_emit_attn:
    USHF.L.U32 UR40, UR31, 0x10, URZ
    ULOP3.LUT UR40, UR40, 0x1, URZ, 0xfc, !UPT          // (layer << 16) | KIND_ATTN
    USHF.L.U32 UR44, UR55, 0x10, URZ
    ULOP3.LUT UR41, UR57, UR44, URZ, 0xfc, !UPT         // (n_splits << 16) | hd
    USHF.L.U32 UR44, UR30, 0x10, URZ
    ULOP3.LUT UR42, UR56, UR44, URZ, 0xfc, !UPT         // (step << 16) | sp
    UMOV UR43, URZ
    BRA.U xl_w14_push_tq
    xl_w14_emit_gemv:
    UIMAD UR39, UR34, 0x10, UR29
    LDCU.128 UR40, c[0x3][UR39]
    USHF.L.U32 UR44, UR31, 0x10, URZ
    ULOP3.LUT UR40, UR40, UR44, URZ, 0xfc, !UPT         // (layer << 16) | kind
    USHF.R.U32.HI UR39, URZ, 0x10, UR42                 // rel_stage from layer_tasks.z >> 16
    UIMAD UR39, UR31, UR27, UR39                        // base_stage = l * stages_per_layer + rel_stage
    ULOP3.LUT UR42, UR42, 0xffff, URZ, 0xc0, !UPT       // strip rel_stage -> keep flags only
    USHF.L.U32 UR44, UR30, 0x10, URZ
    ULOP3.LUT UR42, UR42, UR44, URZ, 0xfc, !UPT         // (step << 16) | flags
    UIMAD UR43, UR31, UR36, UR43                        // w_off += layer * layer_bytes_256 (GEMV only)
    xl_w14_push_tq:
    ULOP3.LUT UR44, UR19, 0x3, URZ, 0xc0, !UPT          // qslot = tq_seq & 3
    USHF.R.U32.HI UR45, URZ, 0x2, UR19
    USHF.L.U32 UR45, UR45, 0x1f, URZ
    MOV R26, UR45                                       // tq_empty phase
    ULEA UR46, UR44, UR16, 0x3                          // &tq_full (+0xc0), &tq_empty (+0xe0)
    xl_w14_wait_te:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR46+0xe0], R26
    @!P0 BRA.U.ANY xl_w14_wait_te
    ULEA UR47, UR44, UR16, 0x4
    MOV R28, UR40
    MOV R29, UR41
    MOV R30, UR42
    MOV R31, UR43
    MOV R26, UR39                                       // base_stage -> tq_stage[qslot]
    @P4 STS.128 [UR47+0x400], R28
    @P4 STS [UR46+0x4a0], R26
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR46+0xc0], RZ
    UIADD3 UR19, UPT, UPT, UR19, 0x1, URZ
    BRA.U xl_w14_state_loop

    // ---- W15: Parallel 4-Subphase Cluster-{1,2,4} STAS.128 Poller + Async Deferred-LN {s, -mu*s} ----
    // Persistent URs: UR20=max_free_ep, UR21=max_free_lm, UR22=qkv_attn, UR23=tot_ph (4*nl+1),
    //                 UR26=cluster_rank, UR27=cluster_size, UR28=tasks_per_layer, UR29=w15_chunk_base,
    //                 UR30=step, UR31=ph_idx, UR32=k, UR53=step&1, UR54=act_set_off,
    //                 UR55=layer, UR56=sub, UR57=k_step, UR58=k_end, UP5=(cl>1)
    xl_eng_w15:
    UMOV UR30, URZ                                      // step = 0
    UIMAD UR20, UR4, UR0, -0x4                          // max_free_ep = n_layers * n_steps - 4 (signed)
    UIADD3 UR21, UPT, UPT, UR0, -0x2, URZ               // max_free_lm = n_steps - 2 (signed)
    UISETP.EQ.U32.AND UP4, UPT, UR24, URZ, UPT
    UMOV UR29, 0x0a00                                   // D1 w15_chunk base in c[0x3]
    @UP4 UMOV UR29, 0x0900                              // D0 w15_chunk base in c[0x3]
    ULEA UR23, UR4, 0x1, 0x2                            // tot_ph = 4 * n_layers + 1
    UISETP.GT.U32.AND UP5, UPT, UR27, 0x1, UPT          // UP5 = (cluster_size > 1)
    UIADD3 UR12, UPT, UPT, UR27, -0x1, URZ              // cl - 1 (1 or 3)
    UIADD3 UR13, UPT, UPT, UR26, 0x1, URZ
    ULOP3.LUT UR12, UR13, UR12, URZ, 0xc0, !UPT
    USHF.L.U32 UR12, UR12, 0x18, URZ                    // UR12 = peer1 << 24 (cl=2,4)
    UIADD3 UR13, UPT, UPT, UR26, 0x2, URZ
    ULOP3.LUT UR13, UR13, 0x3, URZ, 0xc0, !UPT
    USHF.L.U32 UR13, UR13, 0x18, URZ                    // UR13 = peer2 << 24 (cl=4)
    UIADD3 UR14, UPT, UPT, UR26, 0x3, URZ
    ULOP3.LUT UR14, UR14, 0x3, URZ, 0xc0, !UPT
    USHF.L.U32 UR14, UR14, 0x18, URZ                    // UR14 = peer3 << 24 (cl=4)

    xl_w15_step_loop:
    UISETP.EQ.U32.AND UP4, UPT, UR25, URZ, UPT
    BRA.U !UP4, xl_w15_sts_skip
    UISETP.EQ.U32.AND UP6, UPT, UR30, URZ, UPT          // step == 0, my_rank == 0: stamp actual cluster_size
    BRA.U !UP6, xl_w15_no_acl
    MOV R24, UR27
    @P4 STG.E [RZ.U32+UR10+0xf38], R24                  // actual_cl (+0xf38)
    @P4 STG.E [RZ.U32+UR10+0xf74], RZ                   // zero max_o_all_done
    @P4 STG.E [RZ.U32+UR10+0xf84], RZ                   // zero max_o_loc_done
    xl_w15_no_acl:
    UISETP.LT.U32.AND UP6, UPT, UR30, 0x10, UPT
    BRA.U !UP6, xl_w15_sts_no16
    CS2R.32 R24, SR_GLOBALTIMERLO
    USHF.L.U32 UR36, UR30, 0x2, URZ
    MOV R22, UR36
    @P4 STG.E [R22.U32+UR10+0xfa0], R24                 // step_ts[step]
    xl_w15_sts_no16:
    UMOV UR36, URZ                                      // [CLK] checkpoint offset (0 = skip)
    UISETP.EQ.U32.AND UP6, UPT, UR30, 0x1, UPT
    @UP6 UMOV UR36, 0xf08
    UISETP.EQ.U32.AND UP6, UPT, UR30, 0xf, UPT
    @UP6 UMOV UR36, 0xf10
    UISETP.EQ.U32.AND UP6, UPT, UR30, 0x20, UPT
    @UP6 UMOV UR36, 0xf18
    UISETP.EQ.U32.AND UP6, UPT, UR30, 0x40, UPT
    @UP6 UMOV UR36, 0xf20
    UISETP.EQ.U32.AND UP6, UPT, UR30, 0x7e, UPT
    @UP6 UMOV UR36, 0xf28
    UISETP.NE.U32.AND UP6, UPT, UR36, URZ, UPT
    BRA.U !UP6, xl_w15_sts_skip
    CS2R.32 R24, SR_GLOBALTIMERLO
    CS2R.32 R25, SR_CLOCKLO
    MOV R22, UR36
    @P4 STG.E.64 [R22.U32+UR10], R24                    // {timer, clock} checkpoint
    xl_w15_sts_skip:
    ULOP3.LUT UR53, UR30, 0x1, URZ, 0xc0, !UPT
    UIMAD UR54, UR53, 0x2e0000, URZ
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
    UISETP.NE.U32.AND UP4, UPT, UR56, URZ, UPT
    BRA.U UP4, xl_w15_pgate
    BRA.U UP0, xl_w15_lm_ring_hs
    UIMAD UR33, UR30, UR4, UR55                         // epoch = step * n_layers + l
    UISETP.GE.U32.AND UP4, UPT, UR33, 0x4, UPT
    BRA.U !UP4, xl_w15_pgate
    ULOP3.LUT UR34, UR33, 0x3, URZ, 0xc0, !UPT          // b = epoch & 3
    USHF.R.U32.HI UR35, URZ, 0x2, UR33
    UIADD3 UR35, UPT, UPT, UR35, -0x1, URZ              // prior_lap
    USHF.L.U32 UR35, UR35, 0x1f, URZ
    MOV R25, UR35
    ULEA UR36, UR34, UR16, 0x3
    UIADD3 UR37, UPT, UPT, UR36, 0x128, URZ             // local &layer_free[b] (mbar 37..40)
    UIADD3 UR38, UPT, UPT, UR36, 0x148, URZ             // local &layer_open[b] (mbar 41..44)
    BRA.U xl_w15_ring_wait
    xl_w15_lm_ring_hs:
    UISETP.GE.U32.AND UP4, UPT, UR30, 0x2, UPT
    BRA.U !UP4, xl_w15_pgate
    ULOP3.LUT UR34, UR30, 0x1, URZ, 0xc0, !UPT          // b_lm = step & 1
    USHF.R.U32.HI UR35, URZ, 0x1, UR30
    UIADD3 UR35, UPT, UPT, UR35, -0x1, URZ
    USHF.L.U32 UR35, UR35, 0x1f, URZ
    MOV R25, UR35
    ULEA UR36, UR34, UR16, 0x3
    UIADD3 UR37, UPT, UPT, UR36, 0x168, URZ             // local &lm_free[b_lm] (mbar 45..46)
    UIADD3 UR38, UPT, UPT, UR36, 0x178, URZ             // local &lm_open[b_lm] (mbar 47..48)
    xl_w15_ring_wait:
    UISETP.EQ.U32.AND UP4, UPT, UR26, URZ, UP5          // cl==2 && rank==0
    UISETP.NE.U32.AND UP6, UPT, UR26, URZ, UP5          // cl==2 && rank==1
    @UP6 UMOV UR37, UR38
    xl_w15_wait_rfree:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR37], R25
    @!P0 BRA.U.ANY xl_w15_wait_rfree
    BRA.U !UP4, xl_w15_pgate
    ULOP3.LUT UR38, UR38, 0x00ffffff, URZ, 0xc0, !UPT   // Rank-0 base &open_mbar
    UIADD3 UR39, UPT, UPT, UR38, UR12, URZ
    @P4 SYNCS.ARRIVE.TRANS64.RED.A1T0 RZ, [UR39], RZ
    UISETP.EQ.U32.AND UP4, UPT, UR27, 0x4, UPT
    BRA.U !UP4, xl_w15_pgate
    UIADD3 UR39, UPT, UPT, UR38, UR13, URZ
    @P4 SYNCS.ARRIVE.TRANS64.RED.A1T0 RZ, [UR39], RZ
    UIADD3 UR39, UPT, UPT, UR38, UR14, URZ
    @P4 SYNCS.ARRIVE.TRANS64.RED.A1T0 RZ, [UR39], RZ

    // 1. Prior-phase local act_full gate ONCE per subphase (skip ph_idx == 0).
    xl_w15_pgate:
    UISETP.EQ.U32.AND UP4, UPT, UR31, URZ, UPT
    BRA.U UP4, xl_w15_skip_pgate
    UIMAD UR33, UR30, UR4, UR55                         // cur_ep = step * n_layers + l
    UISETP.EQ.U32.AND UP4, UPT, UR56, URZ, UPT          // sub==0 (incl. LM)?
    @UP4 UIADD3 UR33, UPT, UPT, UR33, -0x1, URZ         // prev_ep (exact for LM too!)
    ULOP3.LUT UR34, UR33, 0x3, URZ, 0xc0, !UPT          // g_slot
    USHF.R.U32.HI UR35, URZ, 0x2, UR33
    USHF.L.U32 UR35, UR35, 0x1f, URZ
    MOV R25, UR35
    UMOV UR36, 0x8                                      // sub==0: wait prev_ep DOWN_B1 (cid=8)
    @UP1 UMOV UR36, UR24                                // sub==1 (O): wait cur_ep local QKV (cid=side)
    @UP2 UMOV UR36, 0x2                                 // sub==2 (FC): wait cur_ep O (cid=2)
    @UP3 UIADD3 UR36, UPT, UPT, UR24, 0x3, URZ          // sub==3 (DOWN): wait cur_ep local FC (3+side)
    UIMAD UR34, UR34, 0x48, UR16
    UIADD3 UR34, UPT, UPT, UR34, 0x188, URZ
    ULEA UR34, UR36, UR34, 0x3
    xl_w15_wait_pgate:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR34], R25
    @!P0 BRA.U.ANY xl_w15_wait_pgate
    xl_w15_skip_pgate:

    // 2. Setup parallel chunk loop bounds + cl==4 QKV/FC/LM 2-way split (keep O independent!).
    UMOV UR32, URZ
    UMOV UR57, 0x1
    UMOV UR58, 0x2
    @UP1 UMOV UR58, 0x1
    @UP3 UMOV UR58, 0x4
    UMOV UR15, URZ                                      // default slice_start = 0
    UMOV UR60, URZ                                      // default not cl4_split
    UISETP.NE.U32.AND UP4, UPT, UR56, 0x1, UP5
    @UP4 UMOV UR32, UR26
    @UP4 UMOV UR57, UR27
    UISETP.EQ.U32.AND UP4, UPT, UR27, 0x4, !UP3         // cl==4 && !DOWN
    UPLOP3.LUT UP4, UPT, UP4, !UP1, UPT, 0xc0, 0x0      // && !O (QKV/FC/LM only!)
    BRA.U !UP4, xl_w15_cl_bounds_ok
    UISETP.EQ.U32.AND UP6, UPT, UR26, 0x2, UPT          // Rank 2 runs ln_part -> skip chunks!
    BRA.U UP6, xl_w15_after_chunks
    UISETP.EQ.U32.AND UP6, UPT, UR26, 0x3, UPT          // Rank 3: 2nd half of cid 0/3/lm0!
    @UP6 UMOV UR32, UR24                                // k=side -> cid = k^side = 0!
    @UP6 UMOV UR15, 0x34                                // slice_start = 52 u128s
    @UP6 UMOV UR60, 0x1                                 // cl4_hi (slice 52..count)
    @!UP6 UMOV UR32, UR26                               // Rank 0/1: k = rank (cid=rank^side)
    UISETP.EQ.U32.AND UP6, UPT, UR26, UR24, !UP6        // Rank == side -> 1st half of cid 0/3/lm0!
    @UP6 UMOV UR60, 0x2                                 // cl4_lo (slice 0..52)
    UMOV UR57, 0x4
    xl_w15_cl_bounds_ok:
    UISETP.GE.U32.AND UP6, UPT, UR32, UR58, UPT
    BRA.U UP6, xl_w15_after_chunks

    xl_w15_chunk_loop:
    // Map (sub, k, cl, side) -> cid (UR37); local-first on BOTH cl=1 and cl=2!
    ULOP3.LUT UR37, UR32, UR24, URZ, 0x3c, !UPT         // k ^ side (Rank 0 polls LOCAL K first!)
    @UP1 UMOV UR37, 0x2                                 // O: cid=2
    @UP2 UIADD3 UR37, UPT, UPT, UR37, 0x3, URZ          // FC: 3 + ...
    @UP3 UIADD3 UR37, UPT, UPT, UR32, 0x5, URZ          // DOWN: 5 + k
    // Load w15_chunk[side][cid] = {src_rel, dst_smem_off, count_u128, tgate_k_add}
    UIMAD UR39, UR37, 0x10, UR29
    LDCU.128 UR44, c[0x3][UR39]
    // Pass 7X: W15 tgate bypassed (sentinel polling + pgate already gate readiness).
    UISETP.EQ.U32.AND UP6, UPT, UR25, URZ, UP2          // [DIAG] FC L24 step==1 rank0 tgate exit
    UISETP.EQ.U32.AND UP6, UPT, UR30, 0x1, UP6
    UISETP.EQ.U32.AND UP6, UPT, UR55, 0x18, UP6
    BRA.U !UP6, xl_diag_fc_tg_skip
    CS2R.32 R24, SR_GLOBALTIMERLO
    @P4 STG.E [RZ.U32+UR10+0xf70], R24                  // t_fc_tgate_exit
    xl_diag_fc_tg_skip:

    // 3. Resolve src GMEM offset (UR47), local dst SMEM (UR40), local &act_full (UR41); UR46=count_u128.
    USHF.L.U32 UR38, UR55, 0xd, URZ                     // l << 13 (0x2000 stride for QKV/FC/DOWN/LM)
    UIADD3 UR39, UPT, UPT, UR38, 0x0dc000, URZ          // QKV/LM: h_scaled[2*l] (+0x0dc000)
    @UP1 USHF.L.U32 UR38, UR55, 0xb, URZ                // l << 11 (0x800 stride for O)
    @UP1 UIADD3 UR39, UPT, UPT, UR38, 0x19e000, URZ     // O: attn_out[l]
    @UP2 UIADD3 UR39, UPT, UPT, UR38, 0x0dd000, URZ     // FC: h_scaled[2*l+1] (+0x0dd000)
    @UP3 UIADD3 UR39, UPT, UPT, UR38, 0x216000, URZ     // DOWN: mlp_act[l]
    UIADD3 UR47, UPT, UPT, UR39, UR44, URZ              // + src_rel
    UIADD3 UR47, UPT, UPT, UR47, UR54, URZ              // + act_set_off
    BRA.U UP0, xl_w15_cfg_lm
    UIMAD UR33, UR30, UR4, UR55
    ULOP3.LUT UR34, UR33, 0x3, URZ, 0xc0, !UPT          // b_layer = epoch & 3
    USHF.L.U32 UR35, UR34, 0xe, URZ
    UIADD3 UR35, UPT, UPT, UR35, 0x1000, URZ            // layer_ring[b_layer]
    UIADD3 UR40, UPT, UPT, UR45, UR35, URZ
    UIADD3 UR40, UPT, UPT, UR16, UR40, URZ              // local dst_base
    UIMAD UR41, UR34, 0x48, UR16
    UIADD3 UR41, UPT, UPT, UR41, 0x188, URZ
    ULEA UR41, UR37, UR41, 0x3                          // local &act_full[b][cid]
    BRA.U xl_w15_cfg_done

    xl_w15_cfg_lm:
    ULOP3.LUT UR34, UR30, 0x1, URZ, 0xc0, !UPT          // b_lm = step & 1
    USHF.L.U32 UR35, UR34, 0xc, URZ
    UIADD3 UR35, UPT, UPT, UR35, 0x11000, URZ           // lm_ring[b_lm]
    UIADD3 UR40, UPT, UPT, UR45, UR35, URZ
    UIADD3 UR40, UPT, UPT, UR16, UR40, URZ              // local lm_ring dst_base
    USHF.L.U32 UR41, UR34, 0x4, URZ
    UIADD3 UR41, UPT, UPT, UR41, UR16, URZ
    UIADD3 UR41, UPT, UPT, UR41, 0x2a8, URZ
    ULEA UR41, UR37, UR41, 0x3                          // local &act_lm_full[b_lm][cid]

    xl_w15_cfg_done:
    // 4. Compute slice_cnt (UR61) & slice_end (UR62); unrolled peer tx RED + poll + STS + STAS!
    // UR60: 0=full(cl1/2/O/DOWN/cid1), 1=cl4_hi(52..cnt), 2=cl4_lo(0..52).
    UISETP.EQ.U32.AND UP4, UPT, UR60, URZ, UPT
    @UP4 UMOV UR61, UR46
    @!UP4 UIADD3 UR61, UPT, UPT, UR46, -UR15, URZ           // cnt - slice_start
    UISETP.EQ.U32.AND UP6, UPT, UR60, 0x2, UPT
    @UP6 UMOV UR61, 0x34                                    // 52 u128s (first half)
    UIADD3 UR62, UPT, UPT, UR15, UR61, URZ                  // UR62 = slice_end = slice_start + slice_cnt
    UPLOP3.LUT UP6, UPT, UP5, UP1, UPT, 0x30, 0x0           // cl > 1 && !is_O (broadcast QKV/FC/DOWN/LM!)
    BRA.U !UP6, xl_w15_cl1_no_tx
    USHF.L.U32 UR38, UR61, 0x4, URZ                         // tx_bytes = slice_cnt << 4
    ULOP3.LUT UR63, UR41, 0x00ffffff, URZ, 0xc0, !UPT       // Rank-0 base &act_full
    MOV R25, UR38
    UIADD3 UR39, UPT, UPT, UR63, UR12, URZ
    MOV R41, UR39
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R41+URZ], R25
    UISETP.EQ.U32.AND UP4, UPT, UR27, 0x4, UPT
    BRA.U !UP4, xl_w15_cl1_no_tx
    UIADD3 UR39, UPT, UPT, UR63, UR13, URZ
    MOV R41, UR39
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R41+URZ], R25
    UIADD3 UR39, UPT, UPT, UR63, UR14, URZ
    MOV R41, UR39
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R41+URZ], R25
    xl_w15_cl1_no_tx:
    IADD3 R26, R17, UR15, RZ                                // lane_k = slice_start + lane
    SHF.L.U32 R22, R26, 0x4, RZ
    IADD3 R24, R22, UR47, RZ                                // R24 = src_off + lane_k * 16 (also head-word backoff!)
    IADD3 R27, R22, UR40, RZ                                // R27 = local smem_dst
    IADD3 R28, R26, 0x20, RZ
    IADD3 R29, R26, 0x40, RZ
    IADD3 R30, R26, 0x60, RZ
    ISETP.LT.U32.AND P0, PT, R26, UR62, PT
    ISETP.LT.U32.AND P1, PT, R28, UR62, PT
    ISETP.LT.U32.AND P2, PT, R29, UR62, PT
    ISETP.LT.U32.AND P3, PT, R30, UR62, PT
    xl_w15_poll_4vec:
    @P0 LDG.E.128.STRONG.GPU R48, [R24.U32+UR10] {S4 W0 R- B0,1,2,3,4,5}
    @P1 LDG.E.128.STRONG.GPU R52, [R24.U32+UR10+0x200] {S4 W1 R- B-}
    @P2 LDG.E.128.STRONG.GPU R56, [R24.U32+UR10+0x400] {S4 W2 R- B-}
    @P3 LDG.E.128.STRONG.GPU R60, [R24.U32+UR10+0x600] {S1 W3 R- B-}
    VIMNMX3.U16x2 R32, R48, R49, R50, PT
    VIMNMX3.U16x2 R33, R52, R53, R54, PT
    VIMNMX3.U16x2 R34, R56, R57, R58, PT
    VIMNMX3.U16x2 R35, R60, R61, R62, PT
    VIMNMX3.U16x2 R32, R32, 0x10001, R51, PT
    VIMNMX3.U16x2 R33, R33, 0x10001, R55, PT
    VIMNMX3.U16x2 R34, R34, 0x10001, R59, PT
    VIMNMX3.U16x2 R35, R35, 0x10001, R63, PT
    ISETP.NE.U32.AND P0, PT, R32, 0x10001, P0
    ISETP.NE.U32.AND P1, PT, R33, 0x10001, P1
    ISETP.NE.U32.AND P2, PT, R34, 0x10001, P2
    ISETP.NE.U32.AND P3, PT, R35, 0x10001, P3
    PLOP3.LUT P6, PT, P0, P1, P2, 0xfe, 0x0
    PLOP3.LUT P6, PT, P6, P3, PT, 0xfc, 0x0
    @P6 BRA.U.ANY xl_w15_poll_4vec_backoff
    IADD3 R28, R26, 0x20, RZ
    IADD3 R29, R26, 0x40, RZ
    IADD3 R30, R26, 0x60, RZ
    ISETP.LT.U32.AND P0, PT, R26, UR62, PT
    ISETP.LT.U32.AND P1, PT, R28, UR62, PT
    ISETP.LT.U32.AND P2, PT, R29, UR62, PT
    ISETP.LT.U32.AND P3, PT, R30, UR62, PT
    @P0 STS.128 [R27], R48
    @P1 STS.128 [R27+0x200], R52
    @P2 STS.128 [R27+0x400], R56
    @P3 STS.128 [R27+0x600], R60
    FENCE.VIEW.ASYNC.S
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR41], RZ            // Wake local W12 BEFORE peer STAS.128!
    BRA.U !UP6, xl_w15_skip_stas
    LOP3.LUT R42, R27, 0x00ffffff, RZ, 0xc0, !PT            // Rank-0 base smem_dst
    UIADD3 UR39, UPT, UPT, UR63, UR12, URZ
    MOV R41, UR39                                           // peer1 &act_full (MUST match R40 rank!)
    MOV R40, UR12
    IADD3 R40, R42, R40, RZ
    @P0 STAS.128 [R40.64], R48
    @P1 STAS.128 [R40.64+0x200], R52
    @P2 STAS.128 [R40.64+0x400], R56
    @P3 STAS.128 [R40.64+0x600], R60
    UISETP.EQ.U32.AND UP4, UPT, UR27, 0x4, UPT
    BRA.U !UP4, xl_w15_skip_stas
    UIADD3 UR39, UPT, UPT, UR63, UR13, URZ
    MOV R41, UR39                                           // peer2 &act_full
    MOV R40, UR13
    IADD3 R40, R42, R40, RZ
    @P0 STAS.128 [R40.64], R48
    @P1 STAS.128 [R40.64+0x200], R52
    @P2 STAS.128 [R40.64+0x400], R56
    @P3 STAS.128 [R40.64+0x600], R60
    UIADD3 UR39, UPT, UPT, UR63, UR14, URZ
    MOV R41, UR39                                           // peer3 &act_full
    MOV R40, UR14
    IADD3 R40, R42, R40, RZ
    @P0 STAS.128 [R40.64], R48
    @P1 STAS.128 [R40.64+0x200], R52
    @P2 STAS.128 [R40.64+0x400], R56
    @P3 STAS.128 [R40.64+0x600], R60
    xl_w15_skip_stas:
    UIADD3 UR32, UPT, UPT, UR32, UR57, URZ
    UISETP.LT.U32.AND UP6, UPT, UR32, UR58, UPT
    BRA.U UP6, xl_w15_chunk_loop
    xl_w15_after_chunks:

    // [PROF] rank==0 && step==1: stamp t_flag[ph_idx] at rw_own + 0x900 + ph_idx * 8
    UISETP.EQ.U32.AND UP6, UPT, UR25, URZ, UPT
    UISETP.EQ.U32.AND UP6, UPT, UR30, 0x1, UP6
    BRA.U !UP6, xl_w15_prof_a_skip
    CS2R.32 R24, SR_GLOBALTIMERLO
    USHF.L.U32 UR36, UR31, 0x3, URZ
    MOV R22, UR36
    @P4 STG.E [R22.U32+UR10+0x900], R24
    UISETP.EQ.U32.AND UP6, UPT, UR31, 0x60, UPT         // ph_idx == 96 (L24 QKV)
    BRA.U !UP6, xl_w15_prof_a_skip
    @P4 LDG.E.STRONG.GPU R24, [RZ.U32+UR10]             // unit_tickets
    @P4 LDG.E.STRONG.GPU R25, [RZ.U32+UR10+0x80]        // consumed_256B
    SHF.R.U32.HI R25, RZ, 0x7, R25                      // consumed_units
    @P4 STG.E.64 [RZ.U32+UR10+0xf78], R24               // {unit_tickets, consumed_units} @ L24 QKV
    xl_w15_prof_a_skip:
    // [DIAG] rank==0 && step==2: stamp s2 phase timers (+0xfe8..+0xff8) for sawtooth isolation.
    UISETP.EQ.U32.AND UP6, UPT, UR25, URZ, UPT
    UISETP.EQ.U32.AND UP6, UPT, UR30, 0x2, UP6
    BRA.U !UP6, xl_w15_s2_skip
    UMOV UR36, URZ
    UISETP.EQ.U32.AND UP6, UPT, UR31, URZ, UPT
    @UP6 UMOV UR36, 0xfe8                               // s2_l0
    UISETP.EQ.U32.AND UP6, UPT, UR31, 0x60, UPT
    @UP6 UMOV UR36, 0xfec                               // s2_l24
    UISETP.EQ.U32.AND UP6, UPT, UR31, 0xbc, UPT
    @UP6 UMOV UR36, 0xff0                               // s2_l47
    UISETP.EQ.U32.AND UP6, UPT, UR31, 0xc0, UPT
    @UP6 UMOV UR36, 0xff4                               // s2_lm
    UISETP.NE.U32.AND UP6, UPT, UR36, URZ, UPT
    BRA.U !UP6, xl_w15_s2_skip
    CS2R.32 R24, SR_GLOBALTIMERLO
    MOV R22, UR36
    @P4 STG.E [R22.U32+UR10], R24
    UISETP.EQ.U32.AND UP6, UPT, UR31, 0x60, UPT         // L24 QKV: record s2 W13 lead
    BRA.U !UP6, xl_w15_s2_skip
    @P4 LDG.E.STRONG.GPU R24, [RZ.U32+UR10]
    @P4 LDG.E.STRONG.GPU R25, [RZ.U32+UR10+0x80]
    SHF.R.U32.HI R25, RZ, 0x7, R25
    IADD3 R24, R24, -R25, RZ
    @P4 STG.E [RZ.U32+UR10+0xff8], R24                  // s2_l24_lead
    xl_w15_s2_skip:

    // 5. Deferred-LN async scalar reduction when sub==0 (QKV/LM) or sub==2 (FC)!
    //    cl==2: Rank 0 reduces ln_part; cl==4: Rank 2 reduces ln_part in parallel with Rank 0/1!
    ULOP3.LUT UP6, URZ, UR56, 0x1, URZ, 0xc0, !UPT      // sub & 1 != 0 (O or DOWN)?
    BRA.U UP6, xl_w15_after_ln_st
    UISETP.EQ.U32.AND UP6, UPT, UR27, 0x4, UPT          // cl==4: ONLY Rank 2 reduces ln_part (at t=0!)
    UMOV UR36, URZ                                      // expected ln_rank: 0 for cl==1/2
    @UP6 UMOV UR36, 0x2                                 // expected ln_rank: 2 for cl==4
    UISETP.NE.U32.AND UP6, UPT, UR26, UR36, UPT         // rank != expected_ln_rank -> skip!
    BRA.U UP6, xl_w15_after_ln_st
    USHF.L.U32 UR48, UR55, 0x1, URZ                     // ln_idx = 2*l (or 2*nl when is_lm!)
    @UP2 UIADD3 UR48, UPT, UPT, UR48, 0x1, URZ          // FC: 2*l + 1
    // Poll 100 disjoint non-atomic ln_part[ln_idx][0..99] (50 u128s = 800 B)
    ULEA UR49, UR48, UR54, 0xa
    UIADD3 UR49, UPT, UPT, UR49, 0x1000, URZ            // ln_part[ln_idx]
    SHF.L.U32 R22, R17, 0x4, RZ
    IADD3 R22, R22, UR49, RZ
    ISETP.LT.U32.AND P1, PT, R17, 0x12, PT              // tail 18 u128s (pairs 64..99)
    xl_w15_poll_lnp:
    LDG.E.128.STRONG.GPU R48, [R22.U32+UR10] {S4 W0 R- B0,1,2,3,4,5}
    @P1 LDG.E.128.STRONG.GPU R52, [R22.U32+UR10+0x200] {S1 W1 R- B-}
    VIMNMX3.U32 R26, R48, R49, R50, PT
    VIMNMX3.U32 R26, R26, R51, R51, PT
    ISETP.EQ.U32.AND P0, PT, R26, RZ, PT
    @P1 VIMNMX3.U32 R27, R52, R53, R54, PT
    @P1 VIMNMX3.U32 R27, R27, R55, R55, PT
    @P1 ISETP.EQ.U32.OR P0, PT, R27, RZ, P0
    @P0 BRA.U.ANY xl_w15_poll_lnp
    FADD.FTZ R46, R48, R50
    FADD.FTZ R47, R49, R51
    @P1 FADD.FTZ R46, R46, R52
    @P1 FADD.FTZ R46, R46, R54
    @P1 FADD.FTZ R47, R47, R53
    @P1 FADD.FTZ R47, R47, R55
    SHFL.BFLY PT, R32, R46, 0x10, 0x1f
    SHFL.BFLY PT, R33, R47, 0x10, 0x1f
    FADD.FTZ R46, R46, R32
    FADD.FTZ R47, R47, R33
    SHFL.BFLY PT, R32, R46, 0x8, 0x1f
    SHFL.BFLY PT, R33, R47, 0x8, 0x1f
    FADD.FTZ R46, R46, R32
    FADD.FTZ R47, R47, R33
    SHFL.BFLY PT, R32, R46, 0x4, 0x1f
    SHFL.BFLY PT, R33, R47, 0x4, 0x1f
    FADD.FTZ R46, R46, R32
    FADD.FTZ R47, R47, R33
    SHFL.BFLY PT, R32, R46, 0x2, 0x1f
    SHFL.BFLY PT, R33, R47, 0x2, 0x1f
    FADD.FTZ R46, R46, R32
    FADD.FTZ R47, R47, R33
    SHFL.BFLY PT, R32, R46, 0x1, 0x1f
    SHFL.BFLY PT, R33, R47, 0x1, 0x1f
    FADD.FTZ R46, R46, R32
    FADD.FTZ R47, R47, R33
    LDCU.64 UR36, c[0x3][0x870]                         // {1/1600, 1e-5}
    FMUL.FTZ R44, R46, UR36                             // mu
    FMUL.FTZ R45, R47, UR36                             // mean_sq
    FFMA.FTZ R45, -R44, R44, R45                        // var = mean_sq - mu^2
    FMNMX R45, R45, RZ, !PT                             // max(var, 0.0f)
    FADD.FTZ R45, R45, UR37                             // var + 1e-5f
    MUFU.RSQ R46, R45                                   // R46 = s = inv_std
    FMUL.FTZ R47, -R44, R46                             // R47 = neg_t = -mu * inv_std
    // Store {s, neg_t} -> ln_st_smem[slot_idx] (+0xb80) & signal ln_st_ready[slot_idx] (mbar 89..98, +0x2c8)
    UIMAD UR33, UR30, UR4, UR55
    ULOP3.LUT UR34, UR33, 0x3, URZ, 0xc0, !UPT
    USHF.L.U32 UR34, UR34, 0x1, URZ
    @UP2 UIADD3 UR34, UPT, UPT, UR34, 0x1, URZ          // layer: b*2 + (FC ? 1 : 0)
    @UP0 ULOP3.LUT UR34, UR30, 0x1, URZ, 0xc0, !UPT
    @UP0 UIADD3 UR34, UPT, UPT, UR34, 0x8, URZ          // LM: 8 + (step & 1)
    ULEA UR35, UR34, UR16, 0x3
    @P4 STS.64 [UR35+0xb80], R46
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR35+0x2c8], RZ  // ln_st_ready[0..9] (mbar 89..98)
    BRA.U !UP5, xl_w15_after_ln_st
    UIADD3 UR36, UPT, UPT, UR35, 0xb80, URZ             // local &ln_st_smem[slot_idx]
    UIADD3 UR37, UPT, UPT, UR35, 0x2c8, URZ             // local &ln_st_ready[slot_idx]
    ULOP3.LUT UR36, UR36, 0x00ffffff, URZ, 0xc0, !UPT   // Rank-0 base &ln_st_smem[slot_idx]
    ULOP3.LUT UR37, UR37, 0x00ffffff, URZ, 0xc0, !UPT   // Rank-0 base &ln_st_ready[slot_idx]
    MOV R29, 0x8                                        // expect_tx = 8 B ({s, neg_t})
    UIADD3 UR39, UPT, UPT, UR36, UR12, URZ
    MOV R80, UR39
    UIADD3 UR39, UPT, UPT, UR37, UR12, URZ
    MOV R81, UR39
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R81+URZ], R29
    @P4 STAS.64 [R80.64], R46
    UISETP.EQ.U32.AND UP4, UPT, UR27, 0x4, UPT
    BRA.U !UP4, xl_w15_after_ln_st
    UIADD3 UR39, UPT, UPT, UR36, UR13, URZ
    MOV R80, UR39
    UIADD3 UR39, UPT, UPT, UR37, UR13, URZ
    MOV R81, UR39
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R81+URZ], R29
    @P4 STAS.64 [R80.64], R46
    UIADD3 UR39, UPT, UPT, UR36, UR14, URZ
    MOV R80, UR39
    UIADD3 UR39, UPT, UPT, UR37, UR14, URZ
    MOV R81, UR39
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R81+URZ], R29
    @P4 STAS.64 [R80.64], R46

    xl_w15_after_ln_st:
    // [PROF] rank==0 && step==1: stamp t_copy[ph_idx] at rw_own + 0x904 + ph_idx * 8
    UISETP.EQ.U32.AND UP6, UPT, UR25, URZ, UPT
    UISETP.EQ.U32.AND UP6, UPT, UR30, 0x1, UP6
    BRA.U !UP6, xl_w15_prof_b_skip
    CS2R.32 R24, SR_GLOBALTIMERLO
    USHF.L.U32 UR36, UR31, 0x3, URZ
    MOV R22, UR36
    @P4 STG.E [R22.U32+UR10+0x904], R24
    xl_w15_prof_b_skip:

    // Rank 1 notifies Rank 0's layer_free (after sub==3) or lm_free (after is_lm) if bounded < max_free!
    BRA.U UP0, xl_w15_lm_free_notify
    UISETP.NE.U32.AND UP6, UPT, UR26, URZ, UP3          // sub==3 && rank==1
    UPLOP3.LUT UP6, UPT, UP6, UP5, UPT, 0xc0, 0x0       // && cl==2
    UIMAD UR33, UR30, UR4, UR55
    UISETP.LT.AND UP6, UPT, UR33, UR20, UP6             // && epoch < max_free_ep
    BRA.U !UP6, xl_w15_next_ph
    ULOP3.LUT UR34, UR33, 0x3, URZ, 0xc0, !UPT
    ULEA UR34, UR34, UR16, 0x3
    UIADD3 UR34, UPT, UPT, UR34, 0x128, URZ
    ULOP3.LUT UR34, UR34, 0x00ffffff, URZ, 0xc0, !UPT   // Rank-0 &layer_free[b]
    @P4 SYNCS.ARRIVE.TRANS64.RED.A1T0 RZ, [UR34], RZ
    xl_w15_next_ph:
    UIADD3 UR31, UPT, UPT, UR31, 0x1, URZ               // ++ph_idx
    UISETP.LT.U32.AND UP6, UPT, UR31, UR23, UPT         // ph_idx < 4*nl + 1?
    BRA.U UP6, xl_w15_phase_loop

    xl_w15_lm_free_notify:
    UISETP.NE.U32.AND UP6, UPT, UR26, URZ, UP5
    UISETP.LT.AND UP6, UPT, UR30, UR21, UP6             // cl==2 && rank==1 && step < max_free_lm
    BRA.U !UP6, xl_w15_next_step
    ULOP3.LUT UR34, UR30, 0x1, URZ, 0xc0, !UPT
    ULEA UR34, UR34, UR16, 0x3
    UIADD3 UR34, UPT, UPT, UR34, 0x168, URZ
    ULOP3.LUT UR34, UR34, 0x00ffffff, URZ, 0xc0, !UPT   // Rank-0 &lm_free[b_lm]
    @P4 SYNCS.ARRIVE.TRANS64.RED.A1T0 RZ, [UR34], RZ
    xl_w15_next_step:
    MOV R20, UR54
    xl_w15_wait_amx:
    @P4 LDG.E.STRONG.GPU R24, [R20.U32+UR10+0x80]
    ISETP.NE.U32.AND P0, PT, R24, RZ, P4
    @P0 BRA.U.ANY xl_w15_amx_ok
    NANOSLEEP 0x3f
    BRA.U xl_w15_wait_amx
    xl_w15_amx_ok:
    ULOP3.LUT UR48, UR30, 0xff, URZ, 0xc0, !UPT
    USHF.L.U32 UR48, UR48, 0x2, URZ
    MOV R22, UR48
    MOV R25, 0x1
    @P4 REDG.E.ADD.STRONG.GPU [R22.U32+UR10+0x200], R25
    UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ
    UISETP.LT.U32.AND UP4, UPT, UR30, UR0, UPT
    BRA.U UP4, xl_w15_step_loop
    UISETP.EQ.U32.AND UP4, UPT, UR25, URZ, UPT
    BRA.U !UP4, xl_teardown
    CS2R.32 R24, SR_GLOBALTIMERLO
    CS2R.32 R25, SR_CLOCKLO
    @P4 STG.E.64 [RZ.U32+UR10+0xf30], R24               // end {timer, clock} checkpoint
    UISETP.LT.U32.AND UP4, UPT, UR0, 0x10, UPT
    USEL UR36, UR0, 0x10, UP4
    USHF.L.U32 UR36, UR36, 0x2, URZ
    MOV R22, UR36
    @P4 STG.E [R22.U32+UR10+0xfa0], R24                 // step_ts[min(n_steps, 16)]
    BRA.U xl_teardown
    xl_w15_poll_4vec_backoff:
    // Quiet (all 32 vec0 lanes still 0): 1-lane poll on lane 0 vec 0 (tile 0 — earliest tile, 100x less L2 traffic).
    // Active (any vec0 arrived): progressive R48..63 capture (tight zero-sleep poll).
    VOTE.ANY R33, PT, P6                                // save bitmask of lanes with ANY failing vec before P6 write
    VOTE.ANY R32, PT, P0                                // bitmask of lanes with failing vec0 (first 512 B)
    ISETP.EQ.U32.AND P6, PT, R32, 0xffffffff, PT        // ALL 32 lanes of vec0 still 0?
    @!P6 BRA.U.ANY xl_w15_poll_4vec                     // vec0 started arriving -> immediate re-poll!
    ISETP.EQ.U32.AND P6, PT, R17, RZ, PT                // Lane 0 polls vec0[0] (tile 0 — earliest to finish!)
    xl_w15_backoff_1vec:
    @P6 LDG.E.128.STRONG.GPU R32, [R24.U32+UR10]
    @P6 VIMNMX3.U16x2 R32, R32, R33, R34, PT
    @P6 VIMNMX3.U16x2 R32, R32, 0x10001, R35, PT
    @P6 ISETP.NE.U32.AND P6, PT, R32, 0x10001, P6
    @P6 BRA.U.ANY xl_w15_backoff_1vec
    BRA.U xl_w15_poll_4vec

    // =================================================================================================================
    // ENGINE 6: [W8..11] Deferred-LN Epilogues, 4-Lane AR, 4-Warp MHA & Amortized Zeroing
    //   Persistent URs: UR19=tq_seq, UR20=d_seq, UR21=last_ln_key, UR22=s, UR23=neg_t,
    //                   UR26:27={best_val,best_tok}, UR30=w811_bar_ph, UR31=red_slot(0..3), UR32=zeroed_step
    // =================================================================================================================
    xl_eng_w811:
    ULOP3.LUT UR18, UR17, 0x3, URZ, 0xc0, !UPT          // q = warp & 3
    LOP3.LUT R21, R17, 0x1c, RZ, 0xc0, !PT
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
    BRA.U xl_tq_dequeue

    xl_w811_dispatch:
    UISETP.GE.U32.AND UP0, UPT, UR47, 0x5, UPT
    UISETP.LT.U32.AND UP0, UPT, UR32, UR52, UP0
    BRA.U UP0, xl_w811_zero_prev_actset
    xl_w811_after_zero:
    ULOP3.LUT UR53, UR52, 0x1, URZ, 0xc0, !UPT          // step_parity = step & 1
    UIMAD UR54, UR53, 0x2e0000, URZ
    UIADD3 UR54, UPT, UPT, UR54, 0x1000, URZ            // act_set_off
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x1, UPT          // KIND_ATTN -> 4w/12w HMMA Split-K MHA!
    BRA.U UP0, xl_mha_hmma
    UISETP.GE.U32.AND UP0, UPT, UR47, 0x6, UPT          // STEP_END / DONE
    BRA.U UP0, xl_w811_step_end
    // Drain TMEM first (no prior LDGs!) so LDTM.x8 & d_empty never wait on global memory.
    UISETP.EQ.U32.AND UP2, UPT, UR47, 0x2, UPT          // O
    UISETP.EQ.U32.AND UP3, UPT, UR47, 0x4, UPT          // DOWN
    UPLOP3.LUT UP0, UPT, UP2, UP3, UPT, 0xfc, 0x0       // is_ar = O || DOWN
    UISETP.EQ.U32.AND UP4, UPT, UR47, 0x3, UPT          // FC
    UISETP.EQ.U32.AND UP5, UPT, UR47, 0x5, UPT          // LM
    UIMAD UR33, UR49, 0x10, URZ
    ULEA UR33, UR18, UR33, 0x2                          // out_row_base = tile*16 + q*4
    LDCU.64 UR38, c[0x0][0x5a0]                         // aux ptr
    // n_sub (UR58): QKV=3 (6>>1), FC/LM=2 (4>>1), O=2 (paired 2-tile), DOWN=1
    USHF.R.U32.HI UR58, URZ, 0x1, UR50
    @UP2 UMOV UR58, 0x2
    @UP3 UMOV UR58, 0x1
    // Hoist P6 = (!is_ar && lane < 4) & layer-invariant cgb base in UR38:39 (O/DOWN keep aux ptr!).
    UMOV UR34, URZ
    @!UP0 UMOV UR34, 0x1
    ISETP.NE.U32.AND P6, PT, RZ, UR34, P5
    BRA.U UP0, xl_w811_drain_tmem
    UMOV UR34, 0x474                                    // aux_offs[13] = qkv_cgb_d0
    @UP4 UMOV UR34, 0x47c                               // aux_offs[15] = fc_cgb_d0
    @UP5 UMOV UR34, 0x484                               // aux_offs[17] = lm_cgb_d0
    ULEA UR34, UR24, UR34, 0x2                          // + side * 4
    UIADD3 UR34, UPT, UPT, UR16, UR34, URZ
    LDS R60, [UR34]
    UISETP.EQ.U32.AND UP1, UPT, UR24, URZ, UPT          // UP1 = (side == 0)
    UMOV UR35, 0x4800                                   // D1 QKV cgb layer stride = 12*192*8
    @UP1 UMOV UR35, 0x4e00                              // D0 QKV cgb layer stride = 13*192*8
    @UP4 UMOV UR35, 0x6400                              // FC cgb layer stride = 3200*8
    @UP5 UMOV UR35, URZ
    UIMAD UR35, UR48, UR35, URZ
    R2UR UR34, R60
    UIADD3 UR35, UPT, UPT, UR34, UR35, URZ
    UIMAD.WIDE.U32 UR38, UR35, 0x1, UR38                // UR38:39 = cgb_layer_base

    xl_w811_drain_tmem:
    IADD3 R24, R20, UR33, RZ                            // out_row = tile*16 + q*4 + (lane&3)
    SHF.L.U32 R60, R24, 0x3, RZ                         // out_row * 8 B
    IADD3 R60, P0, PT, R60, UR38, RZ
    IADD3.X R61, PT, PT, RZ, UR39, RZ, P0, !PT          // R60:61 = &cgb[out_row] (pure ALU, 0 pre-LDTM LDG!)
    @P6 LDG.E.64 R62, desc[UR42][R60.64]                // Hoist cgb LDG before d_full wait
    ULOP3.LUT UR40, UR20, 0x3, URZ, 0xc0, !UPT          // d_slot
    ULEA UR56, UR40, UR16, 0x3                          // &d_full (+0x80), &d_empty (+0xa0)
    USHF.R.U32.HI UR57, URZ, 0x2, UR20                  // d_lap
    ULEA UR40, UR40, 0x1c0, 0x4                         // d_col = 448 + d_slot * 16
    USHF.L.U32 UR57, UR57, 0x1f, URZ
    MOV R23, UR57
    xl_w811_wait_df:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR56+0x80], R23
    @!P0 BRA.U.ANY xl_w811_wait_df
    LDTM.x8 R32, tmem[UR40]
    UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ
    LOP3.LUT P0, RZ, R21, 0x1, RZ, 0xc0, !PT
    LOP3.LUT P1, RZ, R21, 0x2, RZ, 0xc0, !PT
    LOP3.LUT P2, RZ, R21, 0x4, RZ, 0xc0, !PT
    FSEL R32, R32, R33, !P0
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR56+0xa0], RZ   // Release d_empty early!
    FSEL R34, R34, R35, !P0
    FSEL R37, R36, R37, !P0
    FSEL R39, R38, R39, !P0
    FSEL R32, R37, R32, P2
    FSEL R35, R39, R34, P2
    FSEL R32, R32, R35, !P1
    // Overlap deferred-LN cache key check inside SHFL.BFLY shadow!
    SHFL.BFLY PT, R33, R32, 0x4, 0x1f
    USHF.L.U32 UR40, UR48, 0x1, URZ
    @UP4 UIADD3 UR40, UPT, UPT, UR40, 0x1, URZ          // ln_idx = 2*l + (FC ? 1 : 0) (LM: 2*n_layers)
    FADD.FTZ R32, R32, R33
    SHFL.BFLY PT, R33, R32, 0x8, 0x1f
    ULEA UR56, UR52, UR40, 0x8                          // ln_key = (step << 8) | ln_idx
    UISETP.NE.U32.AND UP6, UPT, UR56, UR21, !UP0        // miss iff !is_ar && ln_key != last_ln_key
    FADD.FTZ R32, R32, R33
    SHFL.BFLY PT, R33, R32, 0x10, 0x1f
    FADD.FTZ R32, R32, R33                              // reduced FP32 dot product in R32 (lanes 0..3)
    BRA.U UP0, xl_epi_ar_common
    BRA.U UP6, xl_w811_fetch_ln_st_cold
    xl_w811_apply_ln_st:
    @P5 FMUL.FTZ R32, R32, UR22                         // acc * s
    @P5 FFMA.FTZ R32, R62, UR23, R32                    // + c_gamma * (-mu*s)
    @P5 FADD.FTZ R32, R32, R63                          // + c_beta
    UISETP.EQ.U32.AND UP1, UPT, UR47, URZ, UPT
    BRA.U UP1, xl_epi_qkv
    UISETP.EQ.U32.AND UP1, UPT, UR47, 0x3, UPT
    BRA.U UP1, xl_epi_fc

    // ---- LM Epilogue (kind == 5): running argmax + final-step logits_out ----
    UIMAD UR35, UR24, 0x6230, URZ                       // side * 25136
    IADD3 R24, R24, UR35, RZ                            // global token id
    ISETP.LT.U32.AND P0, PT, R24, 0xc451, P5            // < 50257 && lane < 4
    UIADD3 UR35, UPT, UPT, UR0, -0x1, URZ
    UISETP.EQ.U32.AND UP1, UPT, UR52, UR35, UPT         // is_last_step?
    BRA.U !UP1, xl_epi_lm_no_wr
    LDCU.64 UR36, c[0x0][0x5c8]                         // logits_out (preserve UR38:39 aux ptr!)
    SHF.L.U32 R26, R24, 0x2, RZ
    IADD3 R26, P1, PT, R26, UR36, RZ
    IADD3.X R27, PT, PT, RZ, UR37, RZ, P1, !PT
    @P0 STG.E.STRONG.GPU [R26.64], R32
    xl_epi_lm_no_wr:
    LDCU UR35, c[0x3][0x860]                            // -1e30f
    @!P0 MOV R32, UR35                                  // mask padded/inactive lanes to -1e30f
    SHFL.BFLY PT, R34, R32, 0x2, 0x1f
    SHFL.BFLY PT, R35, R24, 0x2, 0x1f
    ISETP.LT.U32.AND P1, PT, R35, 0xc451, PT
    ISETP.LT.U32.AND P2, PT, R35, R24, P1
    FSETP.EQ.FTZ.AND P2, PT, R34, R32, P2
    FSETP.GT.FTZ.OR  P2, PT, R34, R32, P2
    @!P0 ISETP.NE.U32.AND P2, PT, RZ, RZ, P1
    FSEL R32, R34, R32, P2
    SEL  R24, R35, R24, P2
    PLOP3.LUT P0, PT, P0, P1, PT, 0xfc, 0x0
    SHFL.BFLY PT, R34, R32, 0x1, 0x1f
    SHFL.BFLY PT, R35, R24, 0x1, 0x1f
    ISETP.LT.U32.AND P1, PT, R35, 0xc451, PT
    ISETP.LT.U32.AND P2, PT, R35, R24, P1
    FSETP.EQ.FTZ.AND P2, PT, R34, R32, P2
    FSETP.GT.FTZ.OR  P2, PT, R34, R32, P2
    @!P0 ISETP.NE.U32.AND P2, PT, RZ, RZ, P1
    FSEL R32, R34, R32, P2
    SEL  R24, R35, R24, P2
    PLOP3.LUT P0, PT, P0, P1, PT, 0xfc, 0x0
    MOV R36, UR26
    MOV R37, UR27
    ISETP.LT.U32.AND P2, PT, R24, R37, P0
    FSETP.EQ.FTZ.AND P2, PT, R32, R36, P2
    FSETP.GT.FTZ.OR  P2, PT, R32, R36, P2
    FSEL R36, R32, R36, P2
    SEL  R37, R24, R37, P2
    @P4 R2UR UR26, R36
    @P4 R2UR UR27, R37
    xl_w811_sub_next:
    UIADD3 UR58, UPT, UPT, UR58, -0x1, URZ
    UISETP.NE.U32.AND UP6, UPT, UR58, URZ, UPT          // preserve UP0/UP2/UP3/UP4/UP5!
    @UP5 UMOV UR34, UR6                                 // XL-5: batched LM stride = die_sms
    @!UP5 UMOV UR34, 0x1
    @UP6 UIMAD UR33, UR34, 0x10, UR33                   // next 16-row tile (O:+16, LM:+S*16)
    @UP6 UIADD3 UR49, UPT, UPT, UR49, UR34, URZ         // advance tile_idx
    BRA.U UP6, xl_w811_drain_tmem
    BRA.U xl_tq_dequeue

    // Cold ln_st cache miss (5% of tasks): wait ln_st_ready[slot_idx], LDS.64 -> UR22:23!
    xl_w811_fetch_ln_st_cold:
    UMOV UR21, UR56
    UIMAD UR35, UR52, UR4, UR48
    ULOP3.LUT UR36, UR35, 0x3, URZ, 0xc0, !UPT
    USHF.L.U32 UR36, UR36, 0x1, URZ
    @UP4 UIADD3 UR36, UPT, UPT, UR36, 0x1, URZ
    USHF.R.U32.HI UR37, URZ, 0x2, UR35
    @UP5 ULOP3.LUT UR36, UR52, 0x1, URZ, 0xc0, !UPT
    @UP5 UIADD3 UR36, UPT, UPT, UR36, 0x8, URZ
    @UP5 USHF.R.U32.HI UR37, URZ, 0x1, UR52
    USHF.L.U32 UR37, UR37, 0x1f, URZ
    MOV R25, UR37
    ULEA UR36, UR36, UR16, 0x3
    xl_w811_wait_ln_st:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR36+0x2c8], R25
    @!P0 BRA.U.ANY xl_w811_wait_ln_st
    LDS.64 R34, [UR36+0xb80]
    R2UR UR22, R34
    R2UR UR23, R35
    BRA.U xl_w811_apply_ln_st

    // ---- QKV Epilogue (kind == 0): Q-first [Q,K,V] -> direct out_row_base*2 STG.E.64! ----
    xl_epi_qkv:
    SHFL.DOWN PT, R33, R32, 0x1, 0x1f
    F2FP.BF16.F32.PACK_AB R36, R33, R32
    HSET2.BF16_V2.EQ.AND R23, R36, RZ.H0_H0, PT
    LOP3.LUT R36, R36, 0x80008000, R23, 0xf8, !PT
    SHFL.DOWN PT, R37, R36, 0x2, 0x1f
    UIMAD UR35, UR48, 0x2000, UR54
    UIADD3 UR35, UPT, UPT, UR35, 0x13e000, URZ
    USHF.L.U32 UR36, UR33, 0x1, URZ                     // Q-first [Q,K,V]: exact byte offset = out_row_base * 2!
    UIADD3 UR35, UPT, UPT, UR35, UR36, URZ
    MOV R30, UR35
    IADD3 R30, P0, PT, R30, UR10, RZ
    IADD3.X R31, PT, PT, RZ, UR11, RZ, P0, !PT
    @P4 STG.E.64.STRONG.GPU desc[UR42][R30.64], R36
    BRA.U xl_w811_sub_next

    // ---- Unified 4w/12w Pre-Issued UTMALDG.2D (SWIZZLE_128B) + HMMA.16816 Split-K MHA (KIND_ATTN == 1) ----
    // TaskDesc: UR48=layer, UR49=hd, UR50=n_splits, UR51=sp, UR52=step, UR54=act_set_off (W8..11 only).
    // Preserves UR0..11, UR16..27 (W0..7 saves UR26:27), UR29, UR31..32, UR42..45, R16..21, P3..P5.
    // Updates UR28 (12w w011_bar_phase) or UR30 (4w w811_bar_phase) twice & SMEM[+0x0a80+warp*4] attn_kv_ph.
    xl_mha_hmma:
    UMOV UR33, UR48                                     // UR33 = layer
    UMOV UR34, UR49                                     // UR34 = hd
    UMOV UR35, UR52                                     // UR35 = step
    UMOV UR61, UR51                                     // UR23 = sp (0..n_splits-1)
    UMOV UR39, UR54                                     // UR39 = act_set_off (W8..11 only)
    LDCU UR58, c[0x0][0x5ec]                            // pos
    UIADD3 UR58, UPT, UPT, UR58, UR35, URZ              // UR58 = cur_pos = total_past = pos + step
    UISETP.EQ.U32.AND UP0, UPT, UR58, URZ, UPT          // cur_pos == 0 -> skip past TMA/HMMA!
    BRA.U UP0, xl_mha_pos0_fast
    UIADD3 UR46, UPT, UPT, UR58, -0x1, URZ              // past_m1 = cur_pos - 1 (>= 0)
    USHF.R.U32.HI UR46, URZ, 0x6, UR46                  // tc_m1 = past_m1 >> 6 (0..15)
    UIADD3 UR47, UPT, UPT, UR46, 0x1, URZ               // tc = tc_m1 + 1 (1..16)
    USHF.L.U32 UR46, UR46, 0x1, URZ
    LDCU.U16 UR46, c[0x3][UR46+0x08d0]                  // (cps << 8) | n_splits
    ULOP3.LUT UR13, UR46, 0xff, URZ, 0xc0, !UPT         // UR26 = n_splits (1..5)
    USHF.R.U32.HI UR46, URZ, 0x8, UR46                  // cps (1..4)
    UIADD3 UR48, UPT, UPT, UR13, -0x1, -UR61            // rev_sp = n_splits - 1 - sp
    UIMAD UR60, UR48, UR46, URZ                         // UR22 = ch_start = rev_sp * cps
    UIADD3 UR15, UPT, UPT, UR47, -UR60, URZ             // rem_ch = tc - ch_start (>= 1)
    UISETP.LT.U32.AND UP0, UPT, UR15, UR46, UPT
    USEL UR15, UR15, UR46, UP0                          // UR15 = n_ch = min(rem_ch, cps) (1..4)
    UISETP.GE.U32.AND UP5, UPT, UR15, 0x2, UPT          // UP5 = 12-warp mode (n_ch >= 2)
    UISETP.LT.U32.AND UP6, UPT, UR17, 0x8, UPT          // UP6 = (warp < 8) (W0..7 helper)
    // Team id: W0..3->0, W4..7->1, W8..11->2; w_idx: W8..11->q (0..3), W0..7->4+warp (4..11).
    UMOV UR38, 0x2
    UMOV UR40, UR18
    @UP6 USHF.R.U32.HI UR38, URZ, 0x2, UR17
    @UP6 UIADD3 UR40, UPT, UPT, UR17, 0x4, URZ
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
    BRA.U !UP0, xl_mha_skip_tma_pre
    UMOV UR54, URZ                                      // TMA coord0 = 0
    MOV R22, 0x4000                                     // expect_tx = 16 KiB (8 KiB K + 8 KiB V)
    // 6-slot double-buffered 3-team: T2(W8)->0,3; T0(W0)->1,4; T1(W4)->2,5 (up to 2 pre-issues/team).
    UISETP.EQ.U32.AND UP1, UPT, UR38, 0x2, UPT
    UIADD3 UR41, UPT, UPT, UR38, 0x1, URZ               // T0->1, T1->2
    @UP1 UMOV UR41, URZ                                 // T2->0
    UISETP.LT.U32.AND UP1, UPT, UR41, UR15, UPT         // team_first < n_ch?
    BRA.U !UP1, xl_mha_skip_tma_pre
    ULEA UR52, UR41, UR16, 0xe                          // UR16 + s * 0x4000
    UIADD3 UR52, UPT, UPT, UR52, 0x18000, URZ           // &attn_smem[s][0]
    ULEA UR53, UR41, UR16, 0x3                          // UR16 + s * 8
    UIADD3 UR53, UPT, UPT, UR53, 0x320, URZ             // &attn_kv[s] (mbar 100..105)
    ULEA UR55, UR41, UR36, 0x6                          // y_k = y_k_base + s * 64
    @P4 SYNCS.ARRIVE.TRANS64 RZ, [UR53], R22
    UTMALDG.2D [UR52], [UR56], desc[UR44]
    UIADD3 UR52, UPT, UPT, UR52, 0x2000, URZ            // v_s
    ULEA UR55, UR41, UR37, 0x6                          // y_v = y_v_base + s * 64
    UTMALDG.2D [UR52], [UR56], desc[UR44]
    // Pre-issue 2nd slot (team_first + 3) iff team_first + 3 < n_ch!
    UIADD3 UR41, UPT, UPT, UR41, 0x3, URZ
    UISETP.LT.U32.AND UP1, UPT, UR41, UR15, UPT
    BRA.U !UP1, xl_mha_skip_tma_pre
    ULEA UR52, UR41, UR16, 0xe
    UIADD3 UR52, UPT, UPT, UR52, 0x18000, URZ
    ULEA UR53, UR41, UR16, 0x3
    UIADD3 UR53, UPT, UPT, UR53, 0x320, URZ
    ULEA UR55, UR41, UR36, 0x6
    @P4 SYNCS.ARRIVE.TRANS64 RZ, [UR53], R22
    UTMALDG.2D [UR52], [UR56], desc[UR44]
    UIADD3 UR52, UPT, UPT, UR52, 0x2000, URZ
    ULEA UR55, UR41, UR37, 0x6
    UTMALDG.2D [UR52], [UR56], desc[UR44]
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
    UISETP.EQ.U32.AND UP0, UPT, UR38, 0x2, UPT
    UIADD3 UR41, UPT, UPT, UR38, 0x1, URZ
    @UP0 UMOV UR41, URZ
    UMOV UR14, UR41
    UPLOP3.LUT UP4, UPT, UPT, UPT, UPT, 0xff, 0x0       // UP4 = 1 (O empty -> iter-0 fast path!)
    R2UR UR12, R22                                      // UR12 bits 0..5=kv_ph, bit6=team_bar_ph

    // Phase 1: [PROF] start stamp + zero-sleep Q/K_cur/V_cur poll (W8..10; K/V only on sp==0) + sync bar.
    BRA.U UP6, xl_mha_pa_bar
    UISETP.EQ.U32.AND UP0, UPT, UR35, 0x1, UPT
    UISETP.EQ.U32.AND UP0, UPT, UR33, 0x1, UP0
    UISETP.EQ.U32.AND UP0, UPT, UR61, URZ, UP0          // sp == 0 only!
    BRA.U !UP0, xl_mha_prof_s_skip
    CS2R.32 R24, SR_GLOBALTIMERLO
    MOV R25, UR34
    ISETP.EQ.U32.AND P0, PT, R25, RZ, P3                // W8 lane 0, hd == 0
    @P0 STG.E [RZ.U32+UR10+0xf40], R24
    UIADD3 UR46, UPT, UPT, UR7, -0x1, URZ
    ISETP.EQ.U32.AND P0, PT, R25, UR46, P3              // W8 lane 0, hd == n_h - 1
    @P0 STG.E [RZ.U32+UR10+0xf50], R24
    xl_mha_prof_s_skip:
    UISETP.EQ.U32.AND UP0, UPT, UR18, URZ, UPT          // ONLY W8 polls Q[hd] (0 K/V wait here!)
    BRA.U !UP0, xl_mha_pa_bar
    UIMAD UR46, UR33, 0x2000, UR39
    UIADD3 UR46, UPT, UPT, UR46, 0x13e000, URZ          // qkv_out[l]
    ULEA UR46, UR34, UR46, 0x7                          // + hd * 128 B (Q-first segment-major!)
    SHF.L.U32 R24, R17, 0x2, RZ                         // lane * 4 B
    IADD3 R25, R24, UR46, RZ
    IADD3 R26, P0, PT, R25, UR10, RZ
    IADD3.X R27, PT, PT, RZ, UR11, RZ, P0, !PT
    xl_mha_poll_qkv:
    LDG.E.STRONG.GPU R44, desc[UR42][R26.64]
    VIMNMX.U16x2 R23, PT, PT, R44, 0x10001, PT
    ISETP.NE.U32.AND P0, PT, R23, 0x10001, PT
    @P0 BRA.U.ANY xl_mha_poll_qkv
    STS [R24+UR16+0x500], R44                           // q_smem (+0x500)
    xl_mha_pa_bar:
    UIADD3 UR50, UPT, UPT, UR16, 0x118, URZ             // 4w w811_bar (+0x118)
    @UP5 UIADD3 UR50, UPT, UPT, UR16, 0x318, URZ        // 12w w011_bar (+0x318)
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR50], RZ
    USEL UR46, UR28, UR30, UP5
    MOV R25, UR46
    xl_mha_wait_pa:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR50], R25
    @!P0 BRA.U.ANY xl_mha_wait_pa
    @UP5 ULOP3.LUT UR28, UR28, 0x80000000, URZ, 0x3c, !UPT
    @!UP5 ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT
    // [PROF] step==1 && layer==1 && sp==0: post-poll stamp (+0xf44 head 0, +0xf54 head n_h-1)
    UISETP.EQ.U32.AND UP0, UPT, UR35, 0x1, !UP6
    UISETP.EQ.U32.AND UP0, UPT, UR33, 0x1, UP0
    UISETP.EQ.U32.AND UP0, UPT, UR61, URZ, UP0
    BRA.U !UP0, xl_mha_prof_p_skip
    CS2R.32 R24, SR_GLOBALTIMERLO
    MOV R25, UR34
    ISETP.EQ.U32.AND P0, PT, R25, RZ, P3
    @P0 STG.E [RZ.U32+UR10+0xf44], R24
    UIADD3 UR46, UPT, UPT, UR7, -0x1, URZ
    ISETP.EQ.U32.AND P0, PT, R25, UR46, P3
    @P0 STG.E [RZ.U32+UR10+0xf54], R24
    xl_mha_prof_p_skip:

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
    BRA.U UP0, xl_mha_after_slots

    xl_mha_slot_loop:
    // Wait attn_kv[s] (mbar 100..103) using per-warp phase bit (UR12 >> s) & 1, then flip bit s.
    ULEA UR53, UR41, UR16, 0x3                          // UR16 + s * 8
    USHF.R.U32.HI UR46, URZ, UR41, UR12
    USHF.L.U32 UR46, UR46, 0x1f, URZ
    MOV R23, UR46
    UBMSK UR46, UR41, 0x1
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
    ISETP.EQ.U32.AND P0, PT, R26, RZ, PT
    VOTEU.ANY UP2, P0                                   // UP2 = (valid_tokens == 0)
    // Compute SWIZZLE_128B LDSM offsets for K (R28, R24, R25, R27) & V (R29) using scratch R33..R35.
    IADD3 R33, R26, -0x1, RZ                            // max_row = valid_tokens - 1
    LOP3.LUT R28, R17, 0xf, RZ, 0xc0, !PT               // K row = lane & 15
    VIMNMX.U32 R28, PT, PT, R28, R33, PT                // clamped K row
    SHF.R.U32.HI R34, RZ, 0x4, R17                      // lane >> 4
    LOP3.LUT R35, R28.reuse, 0x7, R34, 0x6a, !PT        // K swiz_col = (row & 7) ^ (lane>>4)
    SHF.L.U32 R35, R35, 0x4, RZ
    SHF.L.U32 R28, R28, 0x7, RZ                         // row * 128 (avoids MIXED LEA_0211!)
    IADD3 R28, R28, R35, RZ                             // R28 = K k_slice=0 off
    LOP3.LUT R35, R17, 0x7, RZ, 0xc0, !PT               // lane & 7
    SHF.L.U32 R29, R34, 0x3, RZ                         // V MT88 row = ((lane>>4)<<3) | (lane&7)
    IADD3 R29, R29, R35, RZ                             // (avoids MIXED LEA_0211!)
    VIMNMX.U32 R29, PT, PT, R29, R33, PT                // clamped V row
    SHF.R.U32.HI R35, RZ, 0x3, R17                      // lane >> 3
    LOP3.LUT R35, R35, 0x1, RZ, 0xc0, !PT               // (lane>>3) & 1
    LOP3.LUT R35, R29.reuse, 0x7, R35, 0x6a, !PT        // V swiz_col
    SHF.L.U32 R35, R35, 0x4, RZ
    SHF.L.U32 R29, R29, 0x7, RZ                         // row * 128 (avoids MIXED LEA_0211!)
    IADD3 R29, R29, R35, RZ                             // R29 = V v_col_tile=0 off
    LOP3.LUT R24, R28.reuse, 0x20, RZ, 0x3c, !PT        // K k_slice=1
    LOP3.LUT R25, R28.reuse, 0x40, RZ, 0x3c, !PT        // K k_slice=2
    LOP3.LUT R27, R28, 0x60, RZ, 0x3c, !PT              // K k_slice=3
    ULEA UR55, UR41, UR16, 0x3
    xl_mha_wait_kv:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR55+0x320], R23
    @!P0 BRA.U.ANY xl_mha_wait_kv
    BRA.U UP2, xl_mha_next_slot                         // valid_tokens == 0 -> skip slot!
    LDSM.16.M88.4 R32, [R28+UR52+0x18000] {S4 W0 R- B0,1,2,3,4,5}
    LDSM.16.M88.4 R40, [R24+UR52+0x18000] {S4 W0 R- B-}
    LDSM.16.M88.4 R72, [R25+UR52+0x18000] {S4 W0 R- B-}
    LDSM.16.M88.4 R76, [R27+UR52+0x18000] {S1 W0 R- B-}
    IADD3 R30, R88.reuse, 0x8, RZ
    ISETP.LT.U32.AND P0, PT, R88, R26.reuse, PT         // P0 = (g < valid_tokens)
    ISETP.LT.U32.AND P1, PT, R30, R26, PT               // P1 = (g+8 < valid_tokens)
    // Precompute V tile 1/2 offsets into dead R31/R30 (never clobber R32..35 from LDSM R32!).
    LOP3.LUT R31, R29.reuse, 0x20, RZ, 0x3c, !PT        // V tile 1 (R31 dead after 2126 B0..5)
    LOP3.LUT R30, R29.reuse, 0x40, RZ, 0x3c, !PT        // V tile 2 (R30 dead after ISETP P1)
    HMMA.16816.F32.BF16 R44, R32, R64, RZ               // k_slice=0 (reads R32..35)
    HMMA.16816.F32.BF16 R24, R72, R68, RZ               // k_slice=2
    LDSM.16.MT88.4 R80, [R30+UR52+0x1a000] {S4 W2 R- B-}
    LDSM.16.MT88.4 R84, [R29+UR52+0x1a000] {S1 W3 R- B-}
    HMMA.16816.F32.BF16 R44, R40, R66, R44              // k_slice=1
    HMMA.16816.F32.BF16 R24, R76, R70, R24              // k_slice=3
    LOP3.LUT R33, R29, 0x60, RZ, 0x3c, !PT              // V tile 3 (R33 dead after HMMA #1; hides in HMMA #4!)
    IMAD.MOV.U32 R28, RZ, RZ, -0xeb60d36                // -1e30f
    FADD.FTZ R44, R44, R24                              // S[g]   (all N cols identical!)
    FADD.FTZ R46, R46, R26                              // S[g+8]
    // Issue V tile 1/3 LDSMs AFTER FADD so HMMA #3/#4 finish reading R40/R76 (0 WAR hazard!).
    LDSM.16.MT88.4 R40, [R31+UR52+0x1a000] {S4 W0 R- B-}
    LDSM.16.MT88.4 R76, [R33+UR52+0x1a000] {S1 W1 R- B-}
    FMUL.FTZ R44, R44, 0.180336877703666687             // * log2(e) * 0.125
    FMUL.FTZ R46, R46, 0.180336877703666687
    FSEL R44, R44, R28.reuse, P0
    FSEL R46, R46, R28, P1
    // 1-scalar max butterfly (3 stages)
    FMNMX.FTZ R32, R44, R46, !PT
    SHFL.BFLY PT, R72, R32, 0x4, 0x1f
    FMNMX.FTZ R32, R32, R72, !PT
    SHFL.BFLY PT, R72, R32, 0x8, 0x1f
    FMNMX.FTZ R32, R32, R72, !PT
    SHFL.BFLY PT, R72, R32, 0x10, 0x1f
    FMNMX.FTZ R32, R32, R72, !PT                        // R32 = tile_max
    BRA.U !UP4, xl_mha_accum_softmax
    // Iter-0 fast path (UP4 == 1): skip FMNMX3, alpha EX2, 8x FMUL2, and FFMA!
    MOV R36, R32                                        // m = tile_max
    FADD.FTZ R44, R44, -R32.reuse
    FADD.FTZ R46, R46, -R32
    MUFU.EX2 R44, R44                                   // P[g]
    MUFU.EX2 R46, R46                                   // P[g+8]
    @!P0 MOV R44, RZ
    @!P1 MOV R46, RZ
    FADD.FTZ R32, R44, R46
    SHFL.BFLY PT, R72, R32, 0x4, 0x1f
    FADD.FTZ R32, R32, R72
    SHFL.BFLY PT, R72, R32, 0x8, 0x1f
    FADD.FTZ R32, R32, R72
    SHFL.BFLY PT, R72, R32, 0x10, 0x1f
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
    BRA.U xl_mha_next_slot
    xl_mha_accum_softmax:
    FMNMX.FTZ R32, R36, R32, !PT                        // R32 = m_new = max(m_old, tile_max)
    FADD.FTZ R30, R36, -R32.reuse
    FADD.FTZ R44, R44, -R32.reuse
    FADD.FTZ R46, R46, -R32
    MUFU.EX2 R30, R30                                   // alpha = exp2(m_old - m_new)
    MOV R36, R32                                        // m = m_new
    MUFU.EX2 R44, R44                                   // P[g]
    MOV R31, R30                                        // {R30, R31} = {alpha, alpha}
    MUFU.EX2 R46, R46                                   // P[g+8]
    FMUL2.FTZ R48, R48.F32x2.HI_LO, R30.reuse.F32x2.HI_LO
    FMUL2.FTZ R50, R50.F32x2.HI_LO, R30.reuse.F32x2.HI_LO
    FMUL2.FTZ R52, R52.F32x2.HI_LO, R30.reuse.F32x2.HI_LO
    FMUL2.FTZ R54, R54.F32x2.HI_LO, R30.reuse.F32x2.HI_LO
    FMUL2.FTZ R56, R56.F32x2.HI_LO, R30.reuse.F32x2.HI_LO
    FMUL2.FTZ R58, R58.F32x2.HI_LO, R30.reuse.F32x2.HI_LO
    FMUL2.FTZ R60, R60.F32x2.HI_LO, R30.reuse.F32x2.HI_LO
    FMUL2.FTZ R62, R62.F32x2.HI_LO, R30.reuse.F32x2.HI_LO
    @!P0 MOV R44, RZ
    @!P1 MOV R46, RZ
    FADD.FTZ R32, R44, R46
    SHFL.BFLY PT, R72, R32, 0x4, 0x1f
    FADD.FTZ R32, R32, R72
    SHFL.BFLY PT, R72, R32, 0x8, 0x1f
    FADD.FTZ R32, R32, R72
    SHFL.BFLY PT, R72, R32, 0x10, 0x1f
    FADD.FTZ R32, R32, R72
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
    BRA.U !UP0, xl_mha_adv_chunk
    ULEA UR53, UR38, UR16, 0x3
    UIADD3 UR53, UPT, UPT, UR53, 0x350, URZ             // &team_bar[team] (mbar 106..108)
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR53], RZ
    USHF.R.U32.HI UR46, URZ, 0x6, UR12                  // team_bar phase bit (bit 6 of UR12)
    USHF.L.U32 UR46, UR46, 0x1f, URZ
    MOV R23, UR46
    ULOP3.LUT UR12, UR12, 0x40, URZ, 0x3c, !UPT         // flip team_bar phase bit
    xl_mha_wait_tbar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR53], R23
    @!P0 BRA.U.ANY xl_mha_wait_tbar
    UISETP.EQ.U32.AND UP0, UPT, UR18, URZ, UPT          // lead warp (q == 0) issues next TMA!
    BRA.U !UP0, xl_mha_adv_chunk
    UIADD3 UR55, UPT, UPT, UR14, 0x6, URZ               // next_c = c + 6
    ULEA UR46, UR55, UR36, 0x6                          // y_k = y_k_base + next_c * 64
    ULEA UR47, UR55, UR37, 0x6                          // y_v = y_v_base + next_c * 64
    ULEA UR52, UR41, UR16, 0xe
    UIADD3 UR52, UPT, UPT, UR52, 0x18000, URZ           // &attn_smem[s][0]
    ULEA UR53, UR41, UR16, 0x3
    UIADD3 UR53, UPT, UPT, UR53, 0x320, URZ             // &attn_kv[s]
    UMOV UR54, URZ                                      // coord0 = 0
    UMOV UR55, UR46                                     // coord1 = y_k
    MOV R22, 0x4000
    @P4 SYNCS.ARRIVE.TRANS64 RZ, [UR53], R22
    UTMALDG.2D [UR52], [UR56], desc[UR44]
    UIADD3 UR52, UPT, UPT, UR52, 0x2000, URZ
    UMOV UR55, UR47                                     // coord1 = y_v
    UTMALDG.2D [UR52], [UR56], desc[UR44]
    xl_mha_adv_chunk:
    UIADD3 UR14, UPT, UPT, UR14, 0x3, URZ               // c += 3
    UISETP.EQ.U32.AND UP0, UPT, UR38, 0x2, UPT          // flip_sum: T2->3, T0->5, T1->7
    ULEA UR46, UR38, 0x5, 0x1                           // 5 + 2*team (T0=5, T1=7)
    @UP0 UMOV UR46, 0x3
    UIADD3 UR41, UPT, UPT, UR46, -UR41, URZ             // s = flip_sum - s
    UISETP.LT.U32.AND UP0, UPT, UR14, UR15, UPT         // c < n_ch?
    BRA.U UP0, xl_mha_slot_loop

    xl_mha_after_slots:
    MOV R22, UR12
    ULEA UR46, UR17, UR16, 0x2
    @P4 STS [UR46+0x0a80], R22                          // Save updated attn_kv_ph
    // [PROF] step==1 && layer==1 && sp==0: loop end (+0xf4c hd==0, +0xf5c hd==n_h-1)
    UISETP.EQ.U32.AND UP0, UPT, UR35, 0x1, !UP6
    UISETP.EQ.U32.AND UP0, UPT, UR33, 0x1, UP0
    UISETP.EQ.U32.AND UP0, UPT, UR61, URZ, UP0
    BRA.U !UP0, xl_mha_prof_m_skip
    CS2R.32 R26, SR_GLOBALTIMERLO
    MOV R27, UR34
    ISETP.EQ.U32.AND P0, PT, R27, RZ, P3
    @P0 STG.E [RZ.U32+UR10+0xf4c], R26
    UIADD3 UR46, UPT, UPT, UR7, -0x1, URZ
    ISETP.EQ.U32.AND P0, PT, R27, UR46, P3
    @P0 STG.E [RZ.U32+UR10+0xf5c], R26
    xl_mha_prof_m_skip:

    // Phase 3: Spill O[0..63] (tid4==0, 8 lanes x 8 floats = 0-conflict!) + {m,l} via STS.64 to mha_merge[w_idx].
    UIMAD UR54, UR40, 0x110, UR16
    UIADD3 UR54, UPT, UPT, UR54, 0x14800, URZ           // &mha_merge[w_idx]
    ISETP.EQ.U32.AND P0, PT, R89, RZ, PT                // P0 = (tid4 == 0)
    SHF.L.U32 R24, R88, 0x2, RZ                         // g * 4 B
    BRA.U UP4, xl_mha_spill_zero                        // 0 valid slots -> spill O=0, {-1e30f, 0.0f}!
    @P0 STS [R24+UR54], R48
    @P0 STS [R24+UR54+0x20], R50
    @P0 STS [R24+UR54+0x40], R52
    @P0 STS [R24+UR54+0x60], R54
    @P0 STS [R24+UR54+0x80], R56
    @P0 STS [R24+UR54+0xa0], R58
    @P0 STS [R24+UR54+0xc0], R60
    @P0 STS [R24+UR54+0xe0], R62
    xl_mha_spill_ml:
    @P4 STS.64 [UR54+0x100], R36                        // {m, l} adjacent in R36:R37!
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR50], RZ
    USEL UR46, UR28, UR30, UP5
    MOV R25, UR46
    xl_mha_wait_pc:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR50], R25
    @!P0 BRA.U.ANY xl_mha_wait_pc
    @UP5 ULOP3.LUT UR28, UR28, 0x80000000, URZ, 0x3c, !UPT
    @!UP5 ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT
    BRA.U UP6, xl_mha_w07_exit
    UISETP.EQ.U32.AND UP0, UPT, UR18, URZ, UPT
    BRA.U !UP0, xl_mha_w911_exit                        // W9..11 exit directly (KV STG moved to Phase 4!)

    // W8: 16-lane merge (4 floats/lane = 64 dims) across n_w = (n_ch==1 ? 4 : n_ch==2 ? 8 : 12) warps.
    UMOV UR46, 0x4
    UISETP.EQ.U32.AND UP0, UPT, UR15, 0x2, UPT
    UISETP.GE.U32.AND UP1, UPT, UR15, 0x3, UPT
    @UP0 UMOV UR46, 0x8
    @UP1 UMOV UR46, 0xc
    ISETP.LT.U32.AND P0, PT, R17, 0x10, PT              // P0 = (lane < 16)
    ISETP.LT.U32.AND P1, PT, R17, UR46, PT              // P1 = (lane < n_w)
    LDCU UR47, c[0x3][0x87c]                            // -1e30f (hoisted before SHF/IMAD -> 0 NOP S15!)
    MOV R56, UR47
    MOV R57, RZ
    SHF.L.U32 R24, R17, 0x4, RZ                         // lane * 16 B (0..240 B, 0-way LDS.128!)
    IMAD R26, R17, 0x110, RZ
    @P1 LDS.64 R56, [R26+UR16+0x14900] {S4 W0 R- B0,1,2,3,4,5} // {m_k, l_k} on W0 ONLY
    // Hoist w=0..3 LDS.128 on W1/W2 so MOV R58, R56 never waits on them!
    @P0 LDS.128 R60, [R24+UR16+0x14800] {S4 W1 R- B-}
    @P0 LDS.128 R64, [R24+UR16+0x14910] {S4 W1 R- B-}
    @P0 LDS.128 R68, [R24+UR16+0x14a20] {S4 W2 R- B-}
    @P0 LDS.128 R72, [R24+UR16+0x14b30] {S1 W2 R- B-}
    UISETP.EQ.U32.AND UP0, UPT, UR61, URZ, UPT          // sp == 0 -> pre-issue K_cur, V_cur, Q!
    BRA.U !UP0, xl_mha_w8_no_prekv
    UIMAD UR47, UR33, 0x2000, UR39
    UIADD3 UR47, UPT, UPT, UR47, 0x13e000, URZ          // qkv_out[l]
    UIADD3 UR48, UPT, UPT, UR7, UR34, URZ               // n_h + hd
    ULEA UR47, UR48, UR47, 0x7                          // K_cur[hd] off in ActState
    USHF.L.U32 UR48, UR7, 0x7, URZ                      // n_h * 128 B
    UIADD3 UR48, UPT, UPT, UR47, UR48, URZ              // V_cur[hd] off in ActState
    SHF.L.U32 R25, R17, 0x3, RZ                         // lane * 8 B (preserve R24 = lane*16!)
    @P0 LDS.64 R88, [R25+UR16+0x500] {S4 W0 R- B-}      // Pre-issue Q[4l..4l+3] on W0 (same 25c as R56!)
    IADD3 R44, R25, UR47, RZ
    IADD3 R44, P1, PT, R44, UR10, RZ
    IADD3.X R45, PT, PT, RZ, UR11, RZ, P1, !PT          // &K_cur[hd][4l] (R44:45 free -> 0 read-barrier!)
    @P0 LDG.E.64.STRONG.GPU R84, desc[UR42][R44.64] {S4 W4 R- B-} // Pre-issue K_cur on disjoint W4!
    IADD3 R46, R25, UR48, RZ
    IADD3 R46, P1, PT, R46, UR10, RZ
    IADD3.X R47, PT, PT, RZ, UR11, RZ, P1, !PT          // &V_cur[hd][4l] (R46:47 free -> 0 read-barrier!)
    @P0 LDG.E.64.STRONG.GPU R86, desc[UR42][R46.64] {S1 W5 R- B-} // Pre-issue V_cur on disjoint W5!
    xl_mha_w8_no_prekv:
    MOV R58, R56
    BRA.U !UP5, xl_mha_w8_max_4w                        // n_ch==1 (n_w==4): skip 0x8 and 0x4 SHFL stages!
    SHFL.BFLY PT, R59, R58, 0x8, 0x1f
    FMNMX R58, R58, R59, !PT
    SHFL.BFLY PT, R59, R58, 0x4, 0x1f
    FMNMX R58, R58, R59, !PT
    xl_mha_w8_max_4w:
    SHFL.BFLY PT, R59, R58, 0x2, 0x1f
    FMNMX R58, R58, R59, !PT
    SHFL.BFLY PT, R59, R58, 0x1, 0x1f
    FMNMX R58, R58, R59, !PT                            // R58 = m_warp
    FADD.FTZ R56, R56, -R58
    MUFU.EX2 R56, R56                                   // R56 = w_k = exp2(m_k - m_warp)
    FMUL.FTZ R57, R57, R56
    MOV R59, R57
    BRA.U !UP5, xl_mha_w8_sum_4w
    SHFL.BFLY PT, R76, R59, 0x8, 0x1f
    FADD.FTZ R59, R59, R76
    SHFL.BFLY PT, R76, R59, 0x4, 0x1f
    FADD.FTZ R59, R59, R76
    xl_mha_w8_sum_4w:
    SHFL.BFLY PT, R76, R59, 0x2, 0x1f
    FADD.FTZ R59, R59, R76
    SHFL.BFLY PT, R76, R59, 0x1, 0x1f
    FADD.FTZ R59, R59, R76                            // R59 = l_warp
    MOV R27, 0x1                                        // hoisted before MUFU.RCP!
    MOV R28, 0x2
    MOV R29, 0x3
    // Keep O_past unnormalized for Phase 4 (and Split-K); check UP2 = (n_splits == 1).
    UISETP.EQ.U32.AND UP2, UPT, UR13, 0x1, UPT          // UP2 = (n_splits == 1)
    // Merge w=0..3
    SHFL.IDX PT, R76, R56, RZ, 0x1f
    SHFL.IDX PT, R78, R56, R27, 0x1f
    SHFL.IDX PT, R80, R56, R28, 0x1f
    SHFL.IDX PT, R82, R56, R29, 0x1f
    MOV R77, R76
    MOV R79, R78
    MOV R81, R80
    MOV R83, R82
    FMUL2.FTZ R40, R60.F32x2.HI_LO, R76.F32x2.HI_LO
    FMUL2.FTZ R42, R62.F32x2.HI_LO, R76.F32x2.HI_LO
    @P0 FFMA2.FTZ R40, R64.F32x2.HI_LO, R78.F32x2.HI_LO, R40.F32x2.HI_LO
    @P0 FFMA2.FTZ R42, R66.F32x2.HI_LO, R78.F32x2.HI_LO, R42.F32x2.HI_LO
    @P0 FFMA2.FTZ R40, R68.F32x2.HI_LO, R80.F32x2.HI_LO, R40.F32x2.HI_LO
    @P0 FFMA2.FTZ R42, R70.F32x2.HI_LO, R80.F32x2.HI_LO, R42.F32x2.HI_LO
    @P0 FFMA2.FTZ R40, R72.F32x2.HI_LO, R82.F32x2.HI_LO, R40.F32x2.HI_LO
    @P0 FFMA2.FTZ R42, R74.F32x2.HI_LO, R82.F32x2.HI_LO, R42.F32x2.HI_LO
    UISETP.LE.U32.AND UP0, UPT, UR46, 0x4, UPT
    BRA.U UP0, xl_mha_w8_merged
    // Loop remaining 4-warp groups (w=4..7, and w=8..11 iff n_w==12).
    UMOV UR54, 0x14c40
    UMOV UR47, 0x4
    xl_mha_w8_mgroup:
    UIADD3 UR55, UPT, UPT, UR16, UR54, URZ
    @P0 LDS.128 R60, [R24+UR55]
    @P0 LDS.128 R64, [R24+UR55+0x110]
    @P0 LDS.128 R68, [R24+UR55+0x220]
    @P0 LDS.128 R72, [R24+UR55+0x330]
    MOV R27, UR47
    IADD3 R28, R27, 0x1, RZ
    IADD3 R29, R27, 0x2, RZ
    IADD3 R30, R27, 0x3, RZ
    SHFL.IDX PT, R76, R56, R27, 0x1f
    SHFL.IDX PT, R78, R56, R28, 0x1f
    SHFL.IDX PT, R80, R56, R29, 0x1f
    SHFL.IDX PT, R82, R56, R30, 0x1f
    MOV R77, R76
    MOV R79, R78
    MOV R81, R80
    MOV R83, R82
    @P0 FFMA2.FTZ R40, R60.F32x2.HI_LO, R76.F32x2.HI_LO, R40.F32x2.HI_LO
    @P0 FFMA2.FTZ R42, R62.F32x2.HI_LO, R76.F32x2.HI_LO, R42.F32x2.HI_LO
    @P0 FFMA2.FTZ R40, R64.F32x2.HI_LO, R78.F32x2.HI_LO, R40.F32x2.HI_LO
    @P0 FFMA2.FTZ R42, R66.F32x2.HI_LO, R78.F32x2.HI_LO, R42.F32x2.HI_LO
    @P0 FFMA2.FTZ R40, R68.F32x2.HI_LO, R80.F32x2.HI_LO, R40.F32x2.HI_LO
    @P0 FFMA2.FTZ R42, R70.F32x2.HI_LO, R80.F32x2.HI_LO, R42.F32x2.HI_LO
    @P0 FFMA2.FTZ R40, R72.F32x2.HI_LO, R82.F32x2.HI_LO, R40.F32x2.HI_LO
    @P0 FFMA2.FTZ R42, R74.F32x2.HI_LO, R82.F32x2.HI_LO, R42.F32x2.HI_LO
    UIADD3 UR54, UPT, UPT, UR54, 0x440, URZ
    UIADD3 UR47, UPT, UPT, UR47, 0x4, URZ
    UISETP.LT.U32.AND UP0, UPT, UR47, UR46, UPT
    BRA.U UP0, xl_mha_w8_mgroup

    xl_mha_w8_merged:
    SHFL.IDX PT, R58, R58, RZ, 0x1f {S- W0}             // broadcast lane 0 m_past to lanes 0..15 (W0 != W4/W5!)
    SHFL.IDX PT, R59, R59, RZ, 0x1f {S- W0}             // broadcast lane 0 l_past to lanes 0..15 (W0 != W4/W5!)
    BRA.U UP2, xl_mha_phase4_cur                        // n_splits == 1 -> fold K_cur/V_cur directly!
    // Dynamic Split-K: attn_part[epoch_parity][hd][sp] at act_own + 0x5c2000 + ep*0x4600 + hd*0x550 + sp*0x110
    UIMAD UR46, UR35, UR4, UR33                         // epoch = step * n_layers + layer
    ULOP3.LUT UR46, UR46, 0x1, URZ, 0xc0, !UPT          // epoch_parity
    UIMAD UR46, UR46, 0x4600, URZ
    UIADD3 UR46, UPT, UPT, UR46, 0x5c2000, URZ
    UIMAD UR46, UR34, 0x550, UR46                       // base_hd = attn_part[ep][hd][0]
    UISETP.NE.U32.AND UP0, UPT, UR61, URZ, UPT          // sp > 0 -> publish partial & exit!
    BRA.U !UP0, xl_mha_sp0_merge
    UIMAD UR46, UR61, 0x110, UR46
    IADD3 R26, R24, UR46, RZ
    IADD3 R26, P1, PT, R26, UR10, RZ
    IADD3.X R27, PT, PT, RZ, UR11, RZ, P1, !PT
    MOV R28, UR46
    IADD3 R28, P1, PT, R28, UR10, RZ
    IADD3.X R29, PT, PT, RZ, UR11, RZ, P1, !PT
    FADD2.FTZ.RM R40, R40.F32x2.HI_LO, -0.0             // canonicalize +0.0f -> -0.0f sentinel
    FADD2.FTZ.RM R42, R42.F32x2.HI_LO, -0.0
    FADD2.FTZ.RM R58, R58.F32x2.HI_LO, -0.0
    @P0 STG.E.128.STRONG.GPU desc[UR42][R26.64], R40
    @P4 STG.E.64.STRONG.GPU desc[UR42][R28.64+0x100], R58
    IADD3 R30, R84, R86, RZ                             // retire static CFG WAW for pre-issued R84/R86 (sp>0!)
    BRA.U xl_mha_w8_release_exit

    xl_mha_sp0_merge:
    UIADD3 UR47, UPT, UPT, UR13, -0x1, URZ              // s = n_splits - 1 .. 1 (heavy splits dispatched first!)
    xl_mha_sp0_loop:
    UIMAD UR54, UR47, 0x110, UR46
    IADD3 R26, R24, UR54, RZ
    IADD3 R26, P1, PT, R26, UR10, RZ
    IADD3.X R27, PT, PT, RZ, UR11, RZ, P1, !PT
    MOV R28, UR54
    IADD3 R28, P1, PT, R28, UR10, RZ
    IADD3.X R29, PT, PT, RZ, UR11, RZ, P1, !PT
    xl_mha_sp0_poll:
    @P0 LDG.E.128.STRONG.GPU R64, [R26.64] {S- W2}      // O_s[0..3] (W2 != W4/W5!)
    @P0 LDG.E.64.STRONG.GPU R68, [R28.64+0x100] {S- W3} // {m_s, l_s} (W3 != W4/W5!)
    @P0 VIMNMX3.U32 R30, R64, R65, R66, PT
    @P0 VIMNMX3.U32 R31, R67, R68, R69, PT
    @P0 VIMNMX3.U32 R30, R30, R31, R31, PT
    ISETP.EQ.U32.AND P1, PT, R30, RZ, P0
    @P1 BRA.U.ANY xl_mha_sp0_poll
    // Self-zero slot for epoch+2 BEFORE writing attn_out!
    @P0 STG.E.128.STRONG.GPU desc[UR42][R26.64], RZ {S- R2}
    @P4 STG.E.64.STRONG.GPU desc[UR42][R28.64+0x100], RZ {S- R3}
    // Online softmax update: (R40..43, R58, R59) += (R64..67, R68, R69)
    FMNMX.FTZ R70, R58, R68, !PT                        // m_new
    FADD.FTZ R72, R58, -R70
    FADD.FTZ R74, R68, -R70
    MUFU.EX2 R72, R72 {S- W0}                           // w_cur (W0 != W4/W5!)
    MUFU.EX2 R74, R74 {S- W1}                           // w_ext (W1 != W4/W5!)
    FMUL.FTZ R59, R59, R72
    FFMA.FTZ R59, R69, R74, R59                         // l_cur = l_cur*w_cur + l_ext*w_ext
    MOV R58, R70
    MOV R73, R72
    MOV R75, R74
    @P0 FMUL2.FTZ R40, R40.F32x2.HI_LO, R72.F32x2.HI_LO
    @P0 FMUL2.FTZ R42, R42.F32x2.HI_LO, R72.F32x2.HI_LO
    @P0 FFMA2.FTZ R40, R64.F32x2.HI_LO, R74.F32x2.HI_LO, R40.F32x2.HI_LO
    @P0 FFMA2.FTZ R42, R66.F32x2.HI_LO, R74.F32x2.HI_LO, R42.F32x2.HI_LO
    UIADD3 UR47, UPT, UPT, UR47, -0x1, URZ
    UISETP.NE.U32.AND UP0, UPT, UR47, URZ, UPT
    BRA.U UP0, xl_mha_sp0_loop

    xl_mha_phase4_cur:
    SHF.L.U32 R24, R17, 0x3, RZ                         // R24 = lane * 8 B (0..120 for P0)
    @P0 VIMNMX3.U16x2 R30, R84, 0x10001, R85, PT        // pre-issued K_cur ready?
    @P0 VIMNMX3.U16x2 R31, R86, 0x10001, R87, PT        // pre-issued V_cur ready?
    ISETP.NE.U32.AND P1, PT, R30, 0x10001, P0           // P1 = K_cur pending
    ISETP.NE.U32.AND P2, PT, R31, 0x10001, P0           // P2 = V_cur pending
    @P1 BRA.U.ANY xl_mha_p4_poll_cold
    @P2 BRA.U.ANY xl_mha_p4_poll_cold
    xl_mha_p4_dot:
    SHF.L.U32 R62, R88, 0x10, RZ                        // Q[4l+0]
    LOP3.LUT  R63, R88, 0xffff0000, RZ, 0xc0, !PT       // Q[4l+1]
    SHF.L.U32 R64, R89, 0x10, RZ                        // Q[4l+2]
    LOP3.LUT  R65, R89, 0xffff0000, RZ, 0xc0, !PT       // Q[4l+3]
    SHF.L.U32 R66, R84, 0x10, RZ                        // K_cur[4l+0]
    LOP3.LUT  R67, R84, 0xffff0000, RZ, 0xc0, !PT       // K_cur[4l+1]
    SHF.L.U32 R68, R85, 0x10, RZ                        // K_cur[4l+2]
    LOP3.LUT  R69, R85, 0xffff0000, RZ, 0xc0, !PT       // K_cur[4l+3]
    FMUL.FTZ  R32, R62, R66
    FFMA.FTZ  R32, R63, R67, R32
    FFMA.FTZ  R32, R64, R68, R32
    FFMA.FTZ  R32, R65, R69, R32
    SHF.L.U32 R66, R86, 0x10, RZ                        // V_cur[4l+0] (hoisted before SHFL!)
    LOP3.LUT  R67, R86, 0xffff0000, RZ, 0xc0, !PT       // V_cur[4l+1]
    SHF.L.U32 R68, R87, 0x10, RZ                        // V_cur[4l+2]
    LOP3.LUT  R69, R87, 0xffff0000, RZ, 0xc0, !PT       // V_cur[4l+3]
    SHFL.BFLY PT, R33, R32, 0x8, 0x1f
    FADD.FTZ  R32, R32, R33
    SHFL.BFLY PT, R33, R32, 0x4, 0x1f
    FADD.FTZ  R32, R32, R33
    SHFL.BFLY PT, R33, R32, 0x2, 0x1f
    FADD.FTZ  R32, R32, R33
    SHFL.BFLY PT, R33, R32, 0x1, 0x1f
    FADD.FTZ  R32, R32, R33                             // Q . K_cur (lanes 0..15)
    FMUL.FTZ  R32, R32, 0.180336877703666687            // s_cur = (Q . K_cur) * log2(e) / 8
    FMNMX.FTZ R33, R58, R32, !PT                        // m_new = max(m_past, s_cur)
    FADD.FTZ  R34, R58, -R33.reuse
    FADD.FTZ  R36, R32, -R33
    MUFU.EX2  R34, R34                                  // w_past
    MUFU.EX2  R36, R36                                  // w_cur
    FFMA.FTZ  R33, R59, R34, R36                        // l_new = l_past * w_past + w_cur
    MUFU.RCP  R33, R33                                  // inv_l = 1 / l_new
    FMUL.FTZ  R34, R34, R33.reuse                       // a_past = w_past * inv_l
    FMUL.FTZ  R36, R36, R33                             // a_cur  = w_cur  * inv_l
    MOV       R35, R34
    MOV       R37, R36
    @P0 FMUL2.FTZ R40, R40.F32x2.HI_LO, R34.reuse.F32x2.HI_LO
    @P0 FMUL2.FTZ R42, R42.F32x2.HI_LO, R34.F32x2.HI_LO
    @P0 FFMA2.FTZ R40, R66.F32x2.HI_LO, R36.reuse.F32x2.HI_LO, R40.F32x2.HI_LO
    @P0 FFMA2.FTZ R42, R68.F32x2.HI_LO, R36.F32x2.HI_LO, R42.F32x2.HI_LO
    F2FP.BF16.F32.PACK_AB R40, R41, R40
    F2FP.BF16.F32.PACK_AB R41, R43, R42
    HSET2.BF16_V2.EQ.AND R22, R40, RZ.H0_H0, PT
    HSET2.BF16_V2.EQ.AND R23, R41, RZ.H0_H0, PT
    LOP3.LUT R40, R40, 0x80008000, R22, 0xf8, !PT
    LOP3.LUT R41, R41, 0x80008000, R23, 0xf8, !PT
    xl_mha_store_attn_bf16:
    UIMAD UR46, UR33, 0x800, UR39
    UIADD3 UR46, UPT, UPT, UR46, 0x19e000, URZ
    ULEA UR46, UR34, UR46, 0x7                          // attn_out[l][hd]
    IADD3 R25, R24, UR46, RZ                            // R24 = lane * 8 B
    IADD3 R26, P1, PT, R25, UR10, RZ
    IADD3.X R27, PT, PT, RZ, UR11, RZ, P1, !PT
    @P0 STG.E.64.STRONG.GPU desc[UR42][R26.64], R40     // Publish attn_out FIRST (unblocks O ASAP!)
    // Persist K_cur (R72:73) & V_cur (R74:75) to KV cache GMEM (off O's critical path!)
    UIMAD UR47, UR33, UR7, UR34                         // l * n_h + hd
    USHF.L.U32 UR47, UR47, 0x1, URZ                     // plane_k
    UIMAD UR47, UR47, UR3, UR58                         // plane_k * max_ctx + cur_pos
    UIADD3.64 UR50, UPT, UPT, UR10, 0x5d0000, URZ
    UIMAD.WIDE.U32 UR50, UR47, 0x80, UR50               // &kv_K[l][hd][cur_pos][0]
    IADD3 R26, P1, PT, R24, UR50, RZ
    IADD3.X R27, PT, PT, RZ, UR51, RZ, P1, !PT
    @P0 STG.E.64.STRONG.GPU desc[UR44][R26.64], R84     // Write K_cur (L2::evict_first)
    UIMAD.WIDE.U32 UR50, UR3, 0x80, UR50                // &kv_V[l][hd][cur_pos][0]
    IADD3 R28, P1, PT, R24, UR50, RZ
    IADD3.X R29, PT, PT, RZ, UR51, RZ, P1, !PT
    @P0 STG.E.64.STRONG.GPU desc[UR44][R28.64], R86     // Write V_cur (L2::evict_first)
    // [PROF] step==1 && layer==1 && sp==0: MHA end (+0xf48 hd==0, +0xf58 hd==n_h-1)
    UISETP.EQ.U32.AND UP0, UPT, UR35, 0x1, UPT
    UISETP.EQ.U32.AND UP0, UPT, UR33, 0x1, UP0
    BRA.U !UP0, xl_mha_prof_e_skip
    CS2R.32 R26, SR_GLOBALTIMERLO
    MOV R27, UR34
    ISETP.EQ.U32.AND P0, PT, R27, RZ, P4
    @P0 STG.E [RZ.U32+UR10+0xf48], R26
    UIADD3 UR46, UPT, UPT, UR7, -0x1, URZ
    ISETP.EQ.U32.AND P0, PT, R27, UR46, P4
    @P0 STG.E [RZ.U32+UR10+0xf58], R26
    xl_mha_prof_e_skip:
    FENCE.VIEW.ASYNC.G                                  // Drain KV STG before releasing tq_take!
    // Credit W13 consumed_256B for this head's KV prefetch (sp == 0 guaranteed here!).
    LDCU UR46, c[0x0][0x5ec]
    UIADD3 UR46, UPT, UPT, UR46, UR0, URZ
    UIADD3 UR46, UPT, UPT, UR46, -0x1, URZ              // max_cur_pos
    UISETP.GT.U32.AND UP0, UPT, UR46, UR3, UPT
    @UP0 UMOV UR46, UR3
    UISETP.GE.U32.AND UP0, UPT, UR46, 0x80, UPT         // match W13 max_cur_pos >= 128!
    BRA.U !UP0, xl_mha_w8_release_exit
    UIADD3 UR46, UPT, UPT, UR46, 0x3f, URZ
    USHF.R.U32.HI UR46, URZ, 0x6, UR46                  // kv_blks64
    USHF.L.U32 UR46, UR46, 0x7, URZ                     // kv_blks64 * 128
    MOV R27, UR46
    ISETP.NE.U32.AND P0, PT, R27, RZ, P4
    @P0 REDG.E.ADD.STRONG.GPU [RZ.U32+UR10+0x80], R27
    xl_mha_w8_release_exit:
    xl_mha_w911_exit:
    ISETP.EQ.U32.AND P3, PT, RZ, UR18, P4               // restore P3 = (q == 0 && lane == 0)
    ISETP.LT.U32.AND P5, PT, R17, 0x4, PT               // restore P5 = (lane < 4)
    BRA.U xl_tq_dequeue
    xl_mha_w07_exit:
    ULEA UR46, UR17, UR16, 0x3
    LDS.64 R24, [UR46+0x780]                            // Restore W0..7 {slot, lap}
    R2UR UR26, R24
    R2UR UR27, R25
    ISETP.EQ.U32.AND P5, PT, RZ, UR18, P4               // restore P5 = (q == 0 && lane == 0)
    BRA.U xl_tq_dequeue
    xl_mha_spill_zero:
    @P0 STS [R24+UR54], RZ
    @P0 STS [R24+UR54+0x20], RZ
    @P0 STS [R24+UR54+0x40], RZ
    @P0 STS [R24+UR54+0x60], RZ
    @P0 STS [R24+UR54+0x80], RZ
    @P0 STS [R24+UR54+0xa0], RZ
    @P0 STS [R24+UR54+0xc0], RZ
    @P0 STS [R24+UR54+0xe0], RZ
    BRA.U xl_mha_spill_ml
    xl_mha_pos0_fast:
    UISETP.EQ.U32.AND UP0, UPT, UR18, URZ, UPT          // W8?
    BRA.U !UP0, xl_mha_w911_exit                        // W9..11 exit immediately (0 bars, 0 TMA!)
    ISETP.LT.U32.AND P0, PT, R17, 0x10, PT              // P0 = (lane < 16)
    SHF.L.U32 R24, R17, 0x3, RZ                         // R24 = lane * 8 B
    ISETP.EQ.U32.AND P1, PT, RZ, RZ, P0
    ISETP.EQ.U32.AND P2, PT, RZ, RZ, P0
    xl_mha_p4_poll_cold:
    UIMAD UR46, UR33, 0x2000, UR39
    UIADD3 UR46, UPT, UPT, UR46, 0x13e000, URZ          // qkv_out[l]
    UIADD3 UR47, UPT, UPT, UR7, UR34, URZ               // n_h + hd
    ULEA UR46, UR47, UR46, 0x7                          // K_cur[hd] off in ActState
    USHF.L.U32 UR47, UR7, 0x7, URZ                      // n_h * 128 B
    UIADD3 UR48, UPT, UPT, UR46, UR47, URZ              // V_cur[hd] off in ActState
    IADD3 R26, R24, UR46, RZ
    IADD3 R26, P6, PT, R26, UR10, RZ                    // P6 carry preserves P1 & P2!
    IADD3.X R27, PT, PT, RZ, UR11, RZ, P6, !PT          // &K_cur[hd][4l]
    IADD3 R28, R24, UR48, RZ
    IADD3 R28, P6, PT, R28, UR10, RZ                    // P6 carry preserves P1 & P2!
    IADD3.X R29, PT, PT, RZ, UR11, RZ, P6, !PT          // &V_cur[hd][4l]
    xl_mha_p4_poll_kv:
    @P1 LDG.E.64.STRONG.GPU R84, desc[UR42][R26.64]
    @P2 LDG.E.64.STRONG.GPU R86, desc[UR42][R28.64]
    @P1 VIMNMX3.U16x2 R30, R84, 0x10001, R85, PT
    @P2 VIMNMX3.U16x2 R31, R86, 0x10001, R87, PT
    @P1 ISETP.NE.U32.AND P1, PT, R30, 0x10001, P1
    @P2 ISETP.NE.U32.AND P2, PT, R31, 0x10001, P2
    @P1 BRA.U.ANY xl_mha_p4_poll_kv
    @P2 BRA.U.ANY xl_mha_p4_poll_kv
    UISETP.EQ.U32.AND UP0, UPT, UR58, URZ, UPT          // cur_pos == 0 -> O = V_cur directly!
    BRA.U !UP0, xl_mha_p4_dot
    MOV R40, R86
    MOV R41, R87
    BRA.U xl_mha_store_attn_bf16
    // ---- FC Epilogue (kind == 3): gelu_new directly (fc_b already folded into c_beta!) ----
    xl_epi_fc:
    LDCU.64 UR36, c[0x3][0x868]                         // {sqrt(2/pi), 0.044715}
    FMUL.FTZ R34, R32, R32
    FMUL.FTZ R34, R34, R32
    FFMA.FTZ R34, R34, UR37, R32
    FMUL.FTZ R34, R34, UR36
    MUFU.TANH R34, R34
    FADD.FTZ R34, R34, 1.0
    FMUL.FTZ R34, R34, R32
    FMUL.FTZ R32, R34, 0.5
    SHFL.DOWN PT, R33, R32, 0x1, 0x1f
    F2FP.BF16.F32.PACK_AB R36, R33, R32
    HSET2.BF16_V2.EQ.AND R23, R36, RZ.H0_H0, PT
    LOP3.LUT R36, R36, 0x80008000, R23, 0xf8, !PT
    SHFL.DOWN PT, R37, R36, 0x2, 0x1f
    UIMAD UR35, UR48, 0x2000, UR54
    UIADD3 UR35, UPT, UPT, UR35, 0x216000, URZ
    SHF.L.U32 R28, R24, 0x1, RZ
    IADD3 R28, R28, UR35, RZ
    IADD3 R28, P0, PT, R28, UR10, RZ
    IADD3.X R29, PT, PT, RZ, UR11, RZ, P0, !PT
    @P4 STG.E.64.STRONG.GPU desc[UR42][R28.64], R36
    BRA.U xl_w811_sub_next

    // ---- Unified O & DOWN 1-Hop Symmetric 1/2-Tile AR+LN Epilogue (kind == 2 or 4, natural [0..99] order!) ----
    // Both dies execute identical tiles in lockstep, exchange o_part/down_part, write own die only!
    xl_epi_ar_common:
    UISETP.EQ.U32.AND UP1, UPT, UR50, 0x4, UP3          // UP1 = is_1tile_down (stages==4 && DOWN)
    // Canonicalize +0.0f->-0.0f, gather F32x4 into R32..R35 (lane 0), fall straight into xl_epi_ar_1hop.
    ISETP.EQ.U32.AND P0, PT, R32, RZ, PT
    SEL R32, R32, 0x80000000, !P0
    SHFL.DOWN PT, R33, R32, 0x1, 0x1f
    SHFL.DOWN PT, R34, R32, 0x2, 0x1f
    SHFL.DOWN PT, R35, R32, 0x3, 0x1f
    UMOV UR34, 0x1b6000                                 // o_part[l]
    @UP3 UMOV UR34, 0x276000                            // down_part[l]
    USHF.L.U32 UR37, UR33, 0x2, URZ                     // out_row_base * 4 B
    UIMAD UR35, UR48, 0x2000, UR54
    UIADD3 UR35, UPT, UPT, UR35, UR34, URZ
    UIADD3 UR35, UPT, UPT, UR35, UR37, URZ              // part offset in ActSet
    MOV R26, UR35                                       // R26 = part_off
    // A. Send Tile 0 partial (R32..35) to peer (UR8:9, R26); stamp L24 O step1 tile0 (+0xf60).
    IADD3 R24, P0, PT, R26, UR8, RZ
    IADD3.X R25, PT, PT, RZ, UR9, RZ, P0, !PT
    @P4 STG.E.128.STRONG.GPU desc[UR42][R24.64], R32    // peer partial[0]
    UISETP.EQ.U32.AND UP6, UPT, UR52, 0x1, UP2
    UISETP.EQ.U32.AND UP6, UPT, UR48, 0x18, UP6
    UISETP.EQ.U32.AND UP6, UPT, UR49, URZ, UP6
    BRA.U !UP6, xl_o1h_d0_skip
    CS2R.32 R24, SR_GLOBALTIMERLO
    @P3 STG.E [RZ.U32+UR10+0xf60], R24                  // t_o_rem_sent (tile0 sent)
    xl_o1h_d0_skip:
    BRA.U UP1, xl_o1h_sec_c
    // B. Drain Tile 1 from TMEM into 8-aligned R64..R71 -> R64..R67, send peer partial[1] (+0x40).
    ULOP3.LUT UR40, UR20, 0x3, URZ, 0xc0, !UPT          // d_slot
    ULEA UR56, UR40, UR16, 0x3                          // &d_full (+0x80), &d_empty (+0xa0)
    USHF.R.U32.HI UR57, URZ, 0x2, UR20                  // d_lap
    ULEA UR40, UR40, 0x1c0, 0x4                         // d_col = 448 + d_slot * 16
    USHF.L.U32 UR57, UR57, 0x1f, URZ
    MOV R24, UR57
    xl_o1h_wait_df1:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR56+0x80], R24
    @!P0 BRA.U.ANY xl_o1h_wait_df1
    LDTM.x8 R64, tmem[UR40]
    UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ
    LOP3.LUT P0, RZ, R21, 0x1, RZ, 0xc0, !PT
    LOP3.LUT P1, RZ, R21, 0x2, RZ, 0xc0, !PT
    LOP3.LUT P2, RZ, R21, 0x4, RZ, 0xc0, !PT
    FSEL R64, R64, R65, !P0
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR56+0xa0], RZ   // release d_empty[1] early!
    FSEL R66, R66, R67, !P0
    FSEL R69, R68, R69, !P0
    FSEL R71, R70, R71, !P0
    FSEL R64, R69, R64, P2
    FSEL R67, R71, R66, P2
    FSEL R64, R64, R67, !P1
    SHFL.BFLY PT, R65, R64, 0x4, 0x1f
    FADD.FTZ R64, R64, R65
    SHFL.BFLY PT, R65, R64, 0x8, 0x1f
    FADD.FTZ R64, R64, R65
    SHFL.BFLY PT, R65, R64, 0x10, 0x1f
    FADD.FTZ R64, R64, R65                              // reduced Tile 1 FP32 dot product
    ISETP.EQ.U32.AND P0, PT, R64, RZ, PT
    SEL R64, R64, 0x80000000, !P0                       // canonicalize +0.0f -> -0.0f
    SHFL.DOWN PT, R65, R64, 0x1, 0x1f
    SHFL.DOWN PT, R66, R64, 0x2, 0x1f
    SHFL.DOWN PT, R67, R64, 0x3, 0x1f
    IADD3 R24, R26, 0x40, RZ
    IADD3 R24, P0, PT, R24, UR8, RZ
    IADD3.X R25, PT, PT, RZ, UR9, RZ, P0, !PT
    @P4 STG.E.128.STRONG.GPU desc[UR42][R24.64], R64    // peer partial[1]
    xl_o1h_sec_c:
    // C. Launch bias[0/1] & gamma[0/1] (W4) AFTER Tile 1 drain so d_empty & partial[1] fire ASAP!
    USHF.L.U32 UR34, UR48, 0x1, URZ                     // h_prev_idx = 2*l (O)
    @UP3 UIADD3 UR34, UPT, UPT, UR34, 0x1, URZ          // h_prev_idx = 2*l + 1 (DOWN)
    UIADD3 UR35, UPT, UPT, UR34, 0x1, URZ               // h_dst_idx = h_prev_idx + 1
    UIMAD UR36, UR34, 0x2000, UR54
    UIADD3 UR36, UPT, UPT, UR36, 0x01a000, URZ
    UIADD3 UR36, UPT, UPT, UR36, UR37, URZ              // h_prev_off_0
    MOV R27, UR36                                       // R27 = h_prev_off_0 (live through Sec F!)
    USHF.L.U32 UR36, UR33, 0x1, URZ                     // UR36 = out_row_base_0 * 2 (live through Sec F!)
    UMOV UR37, 0x45c                                    // aux_offs[7] = o_b
    @UP3 UMOV UR37, 0x464                               // aux_offs[9] = down_b
    UIADD3 UR37, UPT, UPT, UR16, UR37, URZ
    LDS R28, [UR37]
    LDS R29, [UR16+0x470]                               // aux_offs[12] = ln_w_all
    UIMAD UR37, UR48, 0xc80, UR36
    IADD3 R28, R28, UR37, RZ                            // bias_off_0
    UIMAD UR37, UR35, 0xc80, UR36
    IADD3 R29, R29, UR37, RZ                            // gamma_off_0
    IADD3 R50, P0, PT, R28, UR38, RZ
    IADD3.X R51, PT, PT, RZ, UR39, RZ, P0, !PT
    IADD3 R52, P0, PT, R29, UR38, RZ
    IADD3.X R53, PT, PT, RZ, UR39, RZ, P0, !PT
    BRA.U UP1, xl_o1h_load_1t
    @P4 LDG.E.64 R44, desc[UR42][R50.64] {S4 W4 R- B-}      // bias[0]
    @P4 LDG.E.64 R76, desc[UR42][R50.64+0x20] {S4 W4 R- B1} // bias[1] (B1 already drained -> 0 cycles!)
    @P4 LDG.E.64 R46, desc[UR42][R52.64] {S4 W4 R- B5}      // gamma[0]
    @P4 LDG.E.64 R78, desc[UR42][R52.64+0x20] {S1 W4 R- B-} // gamma[1]
    BRA.U xl_o1h_sec_d
    xl_o1h_load_1t:
    @P4 LDG.E.64 R44, desc[UR42][R50.64] {S4 W4 R- B-}      // bias[0] (1-tile DOWN)
    @P4 LDG.E.64 R46, desc[UR42][R52.64] {S1 W4 R- B5}      // gamma[0] (1-tile DOWN)
    xl_o1h_sec_d:
    // D. Stamp +0xf64 (L24 O only), parallel 4-load poll (W0..W3, NO B4/B5!), stamp +0xf68.
    UISETP.EQ.U32.AND UP6, UPT, UR52, 0x1, UP2
    UISETP.EQ.U32.AND UP6, UPT, UR48, 0x18, UP6
    UISETP.EQ.U32.AND UP6, UPT, UR49, URZ, UP6
    BRA.U !UP6, xl_o1h_d1_skip
    CS2R.32 R24, SR_GLOBALTIMERLO
    @P3 STG.E [RZ.U32+UR10+0xf64], R24                  // t_o_loc_enter_poll
    xl_o1h_d1_skip:
    ISETP.EQ.U32.AND P0, PT, RZ, RZ, P4
    ISETP.EQ.U32.AND P1, PT, RZ, RZ, P4
    UMOV UR37, URZ
    @!UP1 UMOV UR37, 0x1
    ISETP.NE.U32.AND P2, PT, RZ, UR37, P4               // Tile 1 peer poll iff !is_1tile
    ISETP.NE.U32.AND P6, PT, RZ, UR37, P4               // Tile 1 h_prev poll iff !is_1tile
    xl_o1h_poll4:
    @P0 LDG.E.128.STRONG.GPU R36, [R26.U32+UR10] {S4 W0 R- B0,1,2,3}
    @P1 LDG.E.128.STRONG.GPU R40, [R27.U32+UR10] {S4 W1 R- B-}
    @P2 LDG.E.128.STRONG.GPU R68, [R26.U32+UR10+0x40] {S4 W2 R- B-}
    @P6 LDG.E.128.STRONG.GPU R72, [R27.U32+UR10+0x40] {S1 W3 R- B-}
    @P0 VIMNMX3.U32 R24, R36, R37, R38, PT
    @P1 VIMNMX3.U32 R25, R40, R41, R42, PT
    @P2 VIMNMX3.U32 R28, R68, R69, R70, PT
    @P6 VIMNMX3.U32 R29, R72, R73, R74, PT
    @P0 VIMNMX3.U32 R24, R24, R39, R24, PT
    @P1 VIMNMX3.U32 R25, R25, R43, R25, PT
    @P2 VIMNMX3.U32 R28, R28, R71, R28, PT
    @P6 VIMNMX3.U32 R29, R29, R75, R29, PT
    @P0 ISETP.EQ.U32.AND P0, PT, R24, RZ, P0
    @P1 ISETP.EQ.U32.AND P1, PT, R25, RZ, P1
    @P2 ISETP.EQ.U32.AND P2, PT, R28, RZ, P2
    @P6 ISETP.EQ.U32.AND P6, PT, R29, RZ, P6
    @P0 BRA.U.ANY xl_o1h_poll4
    @P1 BRA.U.ANY xl_o1h_poll4
    @P2 BRA.U.ANY xl_o1h_poll4
    @P6 BRA.U.ANY xl_o1h_poll4
    UISETP.EQ.U32.AND UP6, UPT, UR52, 0x1, UP2
    UISETP.EQ.U32.AND UP6, UPT, UR48, 0x18, UP6
    UISETP.EQ.U32.AND UP6, UPT, UR49, URZ, UP6
    BRA.U !UP6, xl_o1h_d2_skip
    CS2R.32 R24, SR_GLOBALTIMERLO
    @P3 STG.E [RZ.U32+UR10+0xf68], R24                  // t_o_loc_exit_poll
    xl_o1h_d2_skip:
    // E. Separate Tile 0 / Tile 1 so 1-tile DOWN skips Tile 1 & Tile 0 h_scaled[0] publishes ASAP!
    @P4 FADD.FTZ R32, R32, R36
    @P4 FADD.FTZ R33, R33, R37
    @P4 FADD.FTZ R34, R34, R38
    @P4 FADD.FTZ R35, R35, R39
    @P4 FADD.FTZ R32, R32, R40
    @P4 FADD.FTZ R33, R33, R41
    @P4 FADD.FTZ R34, R34, R42
    @P4 FADD.FTZ R35, R35, R43
    SHF.L.U32 R50, R44, 0x10, RZ
    LOP3.LUT  R51, R44, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R52, R45, 0x10, RZ
    LOP3.LUT  R53, R45, 0xffff0000, RZ, 0xc0, !PT
    @P4 FADD.FTZ R32, R32, R50
    @P4 FADD.FTZ R33, R33, R51
    @P4 FADD.FTZ R34, R34, R52
    @P4 FADD.FTZ R35, R35, R53
    // Tile 0 h_scaled -> R48:49 (publish h_scaled[0] immediately!)
    SHF.L.U32 R54, R46, 0x10, RZ
    LOP3.LUT  R55, R46, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R56, R47, 0x10, RZ
    LOP3.LUT  R57, R47, 0xffff0000, RZ, 0xc0, !PT
    FMUL.FTZ R54, R32, R54
    FMUL.FTZ R55, R33, R55
    FMUL.FTZ R56, R34, R56
    FMUL.FTZ R57, R35, R57
    F2FP.BF16.F32.PACK_AB R48, R55, R54
    F2FP.BF16.F32.PACK_AB R49, R57, R56
    HSET2.BF16_V2.EQ.AND R24, R48, RZ.H0_H0, PT
    HSET2.BF16_V2.EQ.AND R25, R49, RZ.H0_H0, PT
    LOP3.LUT R48, R48, 0x80008000, R24, 0xf8, !PT
    LOP3.LUT R49, R49, 0x80008000, R25, 0xf8, !PT
    UIMAD UR37, UR35, 0x1000, UR54
    UIADD3 UR37, UPT, UPT, UR37, 0x0dc000, URZ
    UIADD3 UR37, UPT, UPT, UR37, UR36, URZ              // h_scaled[h_dst] + out_row_base_0*2
    MOV R24, UR37
    IADD3 R50, P0, PT, R24, UR10, RZ
    IADD3.X R51, PT, PT, RZ, UR11, RZ, P0, !PT
    @P4 STG.E.64.STRONG.GPU desc[UR42][R50.64], R48     // own h_scaled[0] (L2::evict_last)
    BRA.U UP1, xl_o1h_1t_retire_t1
    // Tile 1 fuse + h_scaled[1] -> R58:59 (skipped on 1-tile DOWN!)
    @P4 FADD.FTZ R64, R64, R68
    @P4 FADD.FTZ R65, R65, R69
    @P4 FADD.FTZ R66, R66, R70
    @P4 FADD.FTZ R67, R67, R71
    @P4 FADD.FTZ R64, R64, R72
    @P4 FADD.FTZ R65, R65, R73
    @P4 FADD.FTZ R66, R66, R74
    @P4 FADD.FTZ R67, R67, R75
    SHF.L.U32 R52, R76, 0x10, RZ
    LOP3.LUT  R53, R76, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R54, R77, 0x10, RZ
    LOP3.LUT  R55, R77, 0xffff0000, RZ, 0xc0, !PT
    @P4 FADD.FTZ R64, R64, R52
    @P4 FADD.FTZ R65, R65, R53
    @P4 FADD.FTZ R66, R66, R54
    @P4 FADD.FTZ R67, R67, R55
    SHF.L.U32 R54, R78, 0x10, RZ
    LOP3.LUT  R55, R78, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R56, R79, 0x10, RZ
    LOP3.LUT  R57, R79, 0xffff0000, RZ, 0xc0, !PT
    FMUL.FTZ R54, R64, R54
    FMUL.FTZ R55, R65, R55
    FMUL.FTZ R56, R66, R56
    FMUL.FTZ R57, R67, R57
    F2FP.BF16.F32.PACK_AB R58, R55, R54
    F2FP.BF16.F32.PACK_AB R59, R57, R56
    HSET2.BF16_V2.EQ.AND R24, R58, RZ.H0_H0, PT
    HSET2.BF16_V2.EQ.AND R25, R59, RZ.H0_H0, PT
    LOP3.LUT R58, R58, 0x80008000, R24, 0xf8, !PT
    LOP3.LUT R59, R59, 0x80008000, R25, 0xf8, !PT
    @P4 STG.E.64.STRONG.GPU desc[UR42][R50.64+0x20], R58 // own h_scaled[1] (L2::evict_last)
    xl_o1h_after_t1_hs:
    UISETP.EQ.U32.AND UP6, UPT, UR52, 0x1, UP2
    UISETP.EQ.U32.AND UP6, UPT, UR48, 0x18, UP6
    UISETP.EQ.U32.AND UP6, UPT, UR49, URZ, UP6
    BRA.U !UP6, xl_o1h_d3_skip
    CS2R.32 R24, SR_GLOBALTIMERLO
    @P3 STG.E [RZ.U32+UR10+0xf6c], R24                  // t_o_loc_tile1_done
    xl_o1h_d3_skip:
    UISETP.EQ.U32.AND UP6, UPT, UR52, 0x1, UP2
    UISETP.EQ.U32.AND UP6, UPT, UR48, 0x18, UP6
    BRA.U !UP6, xl_o1h_d4_skip
    CS2R.32 R24, SR_GLOBALTIMERLO
    @P3 ATOMG.E.MAX.STRONG.GPU PT, RZ, [RZ.U32+UR10+0xf74], R24 // max_o_all_done
    UISETP.LT.U32.AND UP6, UPT, UR49, 0x34, UPT         // tile_idx < 52 (Die 0 local FC)
    UMOV UR37, URZ
    @UP6 UMOV UR37, 0x1
    ULOP3.LUT UR37, UR37, UR24, URZ, 0x3c, !UPT         // is_loc_fc = (tile_idx < 52) ^ side
    ISETP.NE.U32.AND P0, PT, RZ, UR37, P3
    @P0 ATOMG.E.MAX.STRONG.GPU PT, RZ, [RZ.U32+UR10+0xf84], R24 // max_o_loc_done
    xl_o1h_d4_skip:
    // Early ln_part: compute {s1,s2} & publish ln_part BEFORE h_buf[0/1] STGs!
    @P4 FADD.FTZ R36, R32, R33
    @P4 FADD.FTZ R38, R34, R35
    @P4 FADD.FTZ R36, R36, R38
    @P4 FMUL.FTZ R37, R32, R32
    @P4 FFMA.FTZ R37, R33, R33, R37
    @P4 FFMA.FTZ R37, R34, R34, R37
    @P4 FFMA.FTZ R37, R35, R35, R37
    BRA.U UP1, xl_o1h_sec_g
    @P4 FADD.FTZ R68, R64, R65
    @P4 FADD.FTZ R70, R66, R67
    @P4 FADD.FTZ R68, R68, R70
    @P4 FMUL.FTZ R69, R64, R64
    @P4 FFMA.FTZ R69, R65, R65, R69
    @P4 FFMA.FTZ R69, R66, R66, R69
    @P4 FFMA.FTZ R69, R67, R67, R69
    xl_o1h_sec_g:
    // G. Single w811_bar reduction -> OWN DIE ONLY ln_part[2*l+1][tile_0 + q] (preserve R27/R32..35/R64..67!).
    USHF.L.U32 UR37, UR31, 0x6, URZ                     // red_slot * 0x40
    ULEA UR36, UR18, UR37, 0x3                          // + q * 8
    UIADD3 UR36, UPT, UPT, UR16, UR36, URZ
    @P4 STS.64 [UR36+0x680], R36                        // Tile 0 {s1,s2}
    @P4 STS.64 [UR36+0x6a0], R68 {S- R5}                // Tile 1 {s1,s2} (R5 drained by gamma B5)
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x118], RZ  // w811_bar (mbar[35])
    MOV R25, UR30
    xl_o1h_wait_bar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x118], R25
    @!P0 BRA.U.ANY xl_o1h_wait_bar
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT
    UISETP.LT.U32.AND UP6, UPT, UR18, 0x2, !UP1         // 2-tile: q in {0, 1}
    UISETP.EQ.U32.OR  UP6, UPT, UR18, URZ, UP6          // 1-tile: q == 0 ONLY!
    BRA.U !UP6, xl_o1h_adv_red
    USHF.L.U32 UR37, UR31, 0x6, URZ                     // red_slot * 0x40
    USHF.L.U32 UR36, UR18, 0x5, URZ                     // q * 0x20
    UIADD3 UR37, UPT, UPT, UR37, UR36, URZ
    UIADD3 UR37, UPT, UPT, UR16, UR37, URZ              // &ln_red_smem[red_slot][q][0]
    @P5 SHF.L.U32 R24, R17, 0x3, RZ                     // lane * 8 (lanes 0..3)
    @P5 LDS.64 R36, [R24+UR37+0x680]
    SHFL.BFLY PT, R38, R36, 0x2, 0x1f
    SHFL.BFLY PT, R39, R37, 0x2, 0x1f
    FADD.FTZ R36, R36, R38
    FADD.FTZ R37, R37, R39
    SHFL.BFLY PT, R38, R36, 0x1, 0x1f
    SHFL.BFLY PT, R39, R37, 0x1, 0x1f
    FADD.FTZ R36, R36, R38
    FADD.FTZ R37, R37, R39
    ISETP.EQ.U32.AND P0, PT, R36, RZ, P4
    ISETP.EQ.U32.AND P1, PT, R37, RZ, P4
    ULEA UR36, UR35, UR54, 0xa
    UIADD3 UR36, UPT, UPT, UR36, 0x1000, URZ
    UIADD3 UR37, UPT, UPT, UR49, UR18, URZ              // tile_0 + q
    SEL R36, R36, 0x80000000, !P0
    SEL R37, R37, 0x80000000, !P1
    ULEA UR36, UR37, UR36, 0x3
    MOV R24, UR36
    IADD3 R50, P0, PT, R24, UR10, RZ                    // use R50:51 (keep R27 = h_prev_off_0!)
    IADD3.X R51, PT, PT, RZ, UR11, RZ, P0, !PT
    @P4 STG.E.64.STRONG.GPU desc[UR42][R50.64], R36     // own ln_part ONLY (L2::evict_last)
    xl_o1h_adv_red:
    UIADD3 UR31, UPT, UPT, UR31, 0x1, URZ
    ULOP3.LUT UR31, UR31, 0x3, URZ, 0xc0, !UPT
    // Deferred canonicalize & own h_buf[0/1] STG (after ln_part unblocks W15!)
    ISETP.EQ.U32.AND P0, PT, R32, RZ, P4
    ISETP.EQ.U32.AND P1, PT, R33, RZ, P4
    ISETP.EQ.U32.AND P2, PT, R34, RZ, P4
    ISETP.EQ.U32.AND P6, PT, R35, RZ, P4
    SEL R32, R32, 0x80000000, !P0
    SEL R33, R33, 0x80000000, !P1
    SEL R34, R34, 0x80000000, !P2
    SEL R35, R35, 0x80000000, !P6
    IADD3 R28, R27, 0x2000, RZ
    IADD3 R28, P0, PT, R28, UR10, RZ
    IADD3.X R29, PT, PT, RZ, UR11, RZ, P0, !PT
    @P4 STG.E.128.STRONG.GPU desc[UR42][R28.64], R32
    BRA.U UP1, xl_tq_dequeue
    ISETP.EQ.U32.AND P0, PT, R64, RZ, P4
    ISETP.EQ.U32.AND P1, PT, R65, RZ, P4
    ISETP.EQ.U32.AND P2, PT, R66, RZ, P4
    ISETP.EQ.U32.AND P6, PT, R67, RZ, P4
    SEL R64, R64, 0x80000000, !P0
    SEL R65, R65, 0x80000000, !P1
    SEL R66, R66, 0x80000000, !P2
    SEL R67, R67, 0x80000000, !P6
    @P4 STG.E.128.STRONG.GPU desc[UR42][R28.64+0x40], R64
    BRA.U xl_tq_dequeue
    xl_o1h_1t_retire_t1:
    IADD3 R52, R76, R78, RZ                             // retire static CFG WAW on R76/R78 (B4 already drained!)
    BRA.U xl_o1h_after_t1_hs

    // =================================================================================================================
    // TEARDOWN: CTA Sync, TMEM Dealloc, Optional Cluster Barrier, Cooperative ActSet[last] Reset & Scalar Reset
    // =================================================================================================================
    xl_teardown:
    BAR.SYNC 0x0
    UISETP.EQ.U32.AND UP0, UPT, UR17, 0xc, UPT
    UMOV UR21, 0xffff0000
    LDC.64 R20, c[0x3][0x858]
    ISETP.EQ.U32.AND P0, PT, R16, 0x180, PT
    @UP0 UTCATOMSWS.AND URZ, UR21
    @P0 ATOMS.AND RZ, [UR16-0x3ac], R20
    @P0 ATOMS.AND RZ, [UR16-0x3a8], R21
    BAR.SYNC 0x0
    S2UR UR20, SR_CgaSize
    UIMAD UR20, UR20, -0xa0, URZ
    LDCU UR21, c[0x0][UR20+0x2cc]                       // actual cluster_size (1, 2, or 4)
    UISETP.GT.U32.AND UP0, UPT, UR21, 0x1, UPT
    @UP0 UCGABAR_ARV
    @UP0 UCGABAR_WAIT
    CCTL.IVALL
    ISETP.EQ.U32.AND P5, PT, R16, RZ, PT
    MOV R22, 0x1
    @P5 ATOMG.E.ADD.STRONG.GPU PT, RZ, [RZ.U32+UR10+0x180], R22
    xl_td_wait1:
    @P5 LDG.E.STRONG.GPU R26, [RZ.U32+UR10+0x180]
    ISETP.LT.U32.AND P0, PT, R26, UR6, P5
    @P0 BRA.U.ANY xl_td_wait1
    BAR.SYNC 0x0
    LDS R25, [UR16+0xa74]
    ULOP3.LUT UR20, URZ, 0x1, UR0, 0x44, !UPT
    UIMAD UR20, UR20, 0x2e0000, URZ
    UIADD3 UR20, UPT, UPT, UR20, 0x1000, URZ
    SHF.L.U32 R25, R25, 0x9, RZ                         // avoid MIXED LEA_0211 (XID 13 fix!)
    IADD3 R25, R25, R16, RZ
    USHF.L.U32 UR29, UR6, 0x9, URZ
    LDCU.64 UR42, c[0x3][0x848]                         // keep_pol = L2::evict_last (all 16 warps!)
    xl_td_zero_last:
    ISETP.LT.U32.AND P0, PT, R25, 0x2e000, PT
    SHF.L.U32 R28, R25, 0x4, RZ
    IADD3 R28, R28, UR20, RZ
    IADD3 R25, R25, UR29, RZ
    IADD3 R28, P1, PT, R28, UR10, RZ
    IADD3.X R29, PT, PT, RZ, UR11, RZ, P1, !PT
    @P0 STG.E.128.STRONG.GPU desc[UR42][R28.64], RZ
    @P0 BRA.U.ANY xl_td_zero_last
    FENCE.VIEW.ASYNC.G
    BAR.SYNC 0x0
    @P5 ATOMG.E.ADD.STRONG.GPU PT, R23, [RZ.U32+UR10+0x1c0], R22
    @P5 STS [UR16+0xa54], R23
    BAR.SYNC 0x0
    LDS R24, [UR16+0xa54]
    IADD3 R24, R24, 0x1, RZ
    ISETP.NE.U32.AND P0, PT, R24, UR6, PT
    @P0 EXIT
    @P5 LDG.E R24, [RZ.U32+UR10]
    @P5 STG.E [RZ.U32+UR10+0xf90], R24
    @P5 LDG.E R24, [RZ.U32+UR10+0x80]
    @P5 STG.E [RZ.U32+UR10+0xf94], R24
    ISETP.LT.U32.AND P0, PT, R16, 0x88, PT
    SHF.L.U32 R26, R16, 0x4, RZ
    @P0 STG.E.128.STRONG.GPU [R26.U32+UR10], RZ
    FENCE.VIEW.ASYNC.G
    EXIT;

    // =================================================================================================================
    // COLD SECTIONS (relocated after EXIT so hot layer loops stay compact in I-cache!)
    // =================================================================================================================
    // ---- W0..7 Cold Direct-TMEM Lossless Escape Patcher (cnt==1 fast exit + >32 outer batch loop) ----
    xl_w07_patch_escapes_cold:
    FENCE.VIEW.ASYNC.T {S2 W5 R- B-}                    // Fence STTM #0/#1/#2 in parallel with decode below!
    UISETP.GT.U32.AND UP0, UPT, UR36, 0x1, UPT          // cnt >= 2 -> single-fence batch (skip e=0 FENCE!)
    UMOV UR37, URZ
    BRA.U UP0, xl_w07_esc_batch_setup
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
    MOV R116, UR33
    UMOV UR33, 0x3254                                   // PRMT selector: lo16
    @UP0 UMOV UR33, 0x5410                              // PRMT selector: hi16
    LDTM R115, tmem[UR40] {S1 W2 R- B5}                 // Wait ONLY B5 (FENCE); write W2
    UISETP.EQ.U32.AND UP0, UPT, UR36, 0x1, UPT          // cnt == 1 fast exit?
    @P0 PRMT R115, R115, UR33, R116 {S5 W- R- B2}       // Wait B2 (LDTM)
    STTM tmem[UR40], R115 {S2 W- R2 B-}                 // Read-track R2 (S2 satisfies S7 before B2)
    FENCE.VIEW.ASYNC.T {S3 W5 R- B2}                    // Fence STTM on W5 & drain SB2!
    BRA.U UP0, xl_w07_signal_af
    UMOV UR37, 0x1                                      // e_in_batch = 1 (e==0 already patched & fenced!)
    xl_w07_esc_batch_setup:
    // Parallel 32-lane pre-decode of R24 (preserve R112 = hb4 across multi-iter tasks!).
    SHF.R.U32.HI R117, RZ, 0x4, R24.reuse {S2 W- R- B1} // R24 >> 4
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
    UISETP.GT.U32.AND UP0, UPT, UR53, 0x20, UPT
    @UP0 UMOV UR53, 0x20                                // Clamp batch_cnt = min(rem_cnt, 32)
    UMOV UR48, URZ                                      // dirty_col_lo = 0 (prior FENCE cleaned all cols!)
    UMOV UR49, URZ                                      // dirty_col_hi = 0
    MOV R113, UR37                                      // Prime first escape of batch into UR38
    SHFL.IDX PT, R114, R24, R113, 0x1f {S2 W1 R- B-}
    R2UR UR38, R114 {S13 Y W- R- B1}

    xl_w07_esc_inner_loop:
    // Decode packed UR38 in 6 uniform insns + overlap next SHFL/R2UR inside LDTM shadow (0 inner FENCE on 98%!).
    UIADD3 UR37, UPT, UPT, UR37, 0x1, URZ               // next_e = e + 1
    UISETP.LT.U32.AND UP5, UPT, UR37, UR53, UPT         // UP5 = has_next
    ULOP3.LUT UR40, UR38, 0x3f, URZ, 0xc0, !UPT         // col = UR38 & 0x3F (0..55)
    USHF.R.U32.HI UR41, URZ, 0x6, UR38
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
    UMOV UR33, 0x3254
    @UP0 UMOV UR33, 0x5410
    SHFL.IDX PT, R114, R24, R113, 0x1f {S2 W1 R- B-}    // Launch next escape SHFL BEFORE LDTM!
    BRA.U !UP6, xl_w07_esc_no_fence                     // 98% distinct col -> SKIP FENCE!
    FENCE.VIEW.ASYNC.T {S2 W5 R- B-}                    // 2% same-col repeat -> fence prior STTMs & clear mask
    UMOV UR48, URZ
    UMOV UR49, URZ
    xl_w07_esc_no_fence:
    LDTM R115, tmem[UR40] {S1 W2 R- B2,5}               // Wait B2 (prev STTM R115 read) & B5 (FENCE); write W2
    @!UP1 ULOP3.LUT UR48, UR48, UR39, URZ, 0xfc, !UPT   // Mark col dirty in UR48:UR49 (hidden in LDTM!)
    @UP1  ULOP3.LUT UR49, UR49, UR39, URZ, 0xfc, !UPT
    R2UR UR38, R114 {S2 W- R- B1}                       // Receive next escape (hidden in LDTM; drains W1!)
    @P0 PRMT R115, R115, UR33, R116 {S5 W- R- B2}       // Wait B2 (LDTM) & patch target lane
    STTM tmem[UR40], R115 {S1 W- R2 B-}                 // Async TMEM store (read-track R2; no inner FENCE!)
    BRA.U UP5, xl_w07_esc_inner_loop
    FENCE.VIEW.ASYNC.T {S2 W5 R- B2}                    // Single FENCE & drain SB2 for escape batch!
    UISETP.LE.U32.AND UP0, UPT, UR36, 0x20, UPT
    BRA.U UP0, xl_w07_signal_af
    UIADD3 UR36, UPT, UPT, UR36, -0x20, URZ             // rem_cnt -= 32
    UIADD3 UR35, UPT, UPT, UR35, 0x20, URZ              // warp_esc_off += 32
    IADD3 R25, R17.reuse, UR35, RZ
    ISETP.LT.U32.AND P0, PT, R17, UR36, PT
    IMAD.WIDE.U32 R26, R25, 0x4, R118
    @P0 LDG.E R24, desc[UR42][R26.64] {S1 W1 R- B-}     // Next batch (W1, NEVER W4!)
    UMOV UR37, URZ
    BRA.U xl_w07_esc_batch_setup


    // ---- Amortized Previous-Step ActSet Zeroing (overlapped with KIND_LM weight streaming!) ----
    xl_w811_zero_prev_actset:
    UIADD3 UR40, UPT, UPT, UR52, -0x1, URZ
    ULOP3.LUT UR40, UR40, 0xff, URZ, 0xc0, !UPT
    USHF.L.U32 UR40, UR40, 0x2, URZ
    USHF.L.U32 UR55, UR6, 0x1, URZ
    MOV R24, UR40
    xl_w811_wait_sz_prev:
    @P4 LDG.E.STRONG.GPU R26, [R24.U32+UR10+0x200]
    ISETP.LT.U32.AND P0, PT, R26, UR55, P4
    @P0 BRA.U.ANY xl_w811_wait_sz_prev
    UIADD3 UR40, UPT, UPT, UR52, -0x2, URZ
    ULOP3.LUT UR40, UR40, 0xff, URZ, 0xc0, !UPT
    USHF.L.U32 UR40, UR40, 0x2, URZ
    MOV R24, UR40
    ULOP3.LUT UR40, UR25, UR18, URZ, 0xfc, !UPT
    ISETP.EQ.U32.AND P0, PT, RZ, UR40, P4
    @P0 STG.E.STRONG.GPU [R24.U32+UR10+0x200], RZ
    UIADD3 UR40, UPT, UPT, UR52, -0x1, URZ
    ULOP3.LUT UR40, UR40, 0x1, URZ, 0xc0, !UPT
    UIMAD UR55, UR40, 0x2e0000, URZ
    UIADD3 UR55, UPT, UPT, UR55, 0x1000, URZ
    USHF.L.U32 UR40, UR18, 0x5, URZ
    IADD3 R26, R17, UR40, RZ
    MOV R27, UR25
    SHF.L.U32 R27, R27, 0x7, RZ
    IADD3 R26, R26, R27, RZ
    USHF.L.U32 UR40, UR6, 0x7, URZ
    xl_w811_zero_loop:
    ISETP.LT.U32.AND P0, PT, R26, 0x2e000, PT
    SHF.L.U32 R28, R26, 0x4, RZ
    IADD3 R28, R28, UR55, RZ
    IADD3 R26, R26, UR40, RZ
    IADD3 R28, P1, PT, R28, UR10, RZ
    IADD3.X R29, PT, PT, RZ, UR11, RZ, P1, !PT
    @P0 STG.E.128.STRONG.GPU desc[UR42][R28.64], RZ     // keep ActSet[step-1] L2-pinned across LM!
    @P0 BRA.U.ANY xl_w811_zero_loop
    FENCE.VIEW.ASYNC.G
    UMOV UR32, UR52
    BRA.U xl_w811_after_zero

    // ---- STEP_END / DONE: Symmetric Argmax -> Embedding (h_buf[0] own half + h_scaled[0] + ln_part[0]) ----
    xl_w811_step_end:
    MOV R32, UR26
    MOV R33, UR27
    LOP3.LUT R33, R33, 0xffffffff, RZ, 0x3c, !PT
    SHF.R.S32.HI R34, RZ, 0x1f, R32
    LOP3.LUT R34, R34, 0x80000000, RZ, 0xfc, !PT
    LOP3.LUT R32, R32, R34, RZ, 0x3c, !PT
    ULOP3.LUT UR35, UR52, 0x1, URZ, 0xc0, !UPT
    USHF.L.U32 UR36, UR35, 0x3, URZ
    USHF.L.U32 UR37, UR35, 0x2, URZ
    MOV R30, UR36
    MOV R31, UR37
    MOV R34, R33
    MOV R35, R32
    @P4 ATOMG.E.MAX.64.STRONG.GPU PT, R36, [R30.U32+UR10+0x700], R34
    LDCU.64 UR26, c[0x3][0x860]
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x118], RZ  // w811_bar (mbar[35])
    MOV R25, UR30
    xl_w811_se_bar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x118], R25
    @!P0 BRA.U.ANY xl_w811_se_bar
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT
    MOV R25, 0x1
    @P3 ATOMG.E.ADD.STRONG.GPU PT, R36, [R31.U32+UR10+0x780], R25
    @P3 IADD3 R36, R36, 0x1, RZ
    @P3 ISETP.EQ.U32.AND P0, PT, R36, UR6, PT
    @P3 SEL R36, R25, RZ, P0
    @P3 STS [UR16+0xa54], R36
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x118], RZ  // w811_bar: broadcast is_last_cta to W8..11
    MOV R25, UR30
    xl_w811_se_bar2:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x118], R25
    @!P0 BRA.U.ANY xl_w811_se_bar2
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT
    LDS R36, [UR16+0xa54]
    R2UR UR38, R36
    UISETP.NE.U32.AND UP0, UPT, UR38, URZ, UPT          // UP0 = is_last_cta (uniform across W8..11!)
    UISETP.EQ.U32.AND UP2, UPT, UR47, 0x7, UPT          // UP2 = KIND_DONE
    BRA.U UP0, xl_w811_last_cta
    BRA.U UP2, xl_teardown
    BRA.U xl_w811_se_wait_amx

    xl_w811_last_cta:
    UISETP.EQ.U32.AND UP6, UPT, UR18, URZ, UPT          // q == 0 (W8)?
    BRA.U !UP6, xl_w811_last_nonw8
    MOV R25, 0x1                                        // restore R25=1 after xl_w811_se_bar2 phase check!
    @P4 LDG.E.64.STRONG.GPU R36, [R30.U32+UR10+0x700]
    @P4 ATOMG.E.MAX.64.STRONG.GPU PT, RZ, [R30.U32+UR10+0x680], R36
    @P4 ATOMG.E.MAX.64.STRONG.GPU PT, RZ, [R30.U32+UR8+0x680],  R36
    @P4 ATOMG.E.ADD.STRONG.GPU PT, RZ, [R31.U32+UR10+0x800], R25
    @P4 ATOMG.E.ADD.STRONG.GPU PT, RZ, [R31.U32+UR8+0x800],  R25
    xl_w811_wait_both:
    LDG.E.STRONG.GPU R34, [R31.U32+UR10+0x800]
    ISETP.GE.U32.AND P0, PT, R34, 0x2, PT
    VOTEU.ANY UP1, P0
    BRA.U !UP1, xl_w811_wait_both
    UISETP.EQ.U32.AND UP1, UPT, UR52, 0x1, UPT
    BRA.U !UP1, xl_w811_prof_s2
    CS2R.32 R34, SR_GLOBALTIMERLO
    @P4 STG.E [RZ.U32+UR10+0xf80], R34
    BRA.U xl_w811_prof_skip
    xl_w811_prof_s2:
    UISETP.EQ.U32.AND UP1, UPT, UR52, 0x2, UPT
    BRA.U !UP1, xl_w811_prof_skip
    CS2R.32 R34, SR_GLOBALTIMERLO
    @P4 STG.E [RZ.U32+UR10+0xffc], R34                  // s2_end
    xl_w811_prof_skip:
    LDG.E.64.STRONG.GPU R36, [R30.U32+UR10+0x680]
    LOP3.LUT R36, R36, 0xffffffff, RZ, 0x3c, !PT
    UISETP.EQ.U32.AND UP1, UPT, UR24, URZ, UPT
    BRA.U !UP1, xl_w811_skip_tok_wr
    LDCU.64 UR40, c[0x0][0x5d0]
    USHF.L.U32 UR46, UR52, 0x2, URZ
    MOV R27, UR46
    FENCE.VIEW.ASYNC.G
    @P4 STG.E.STRONG.GPU [R27.U32+UR40], R36
    xl_w811_skip_tok_wr:
    BRA.U UP2, xl_w811_done_publish
    @P4 STG.E.64.STRONG.GPU [R30.U32+UR10+0x700], RZ
    @P4 STG.E.64.STRONG.GPU [R30.U32+UR10+0x680], RZ
    @P4 STG.E.STRONG.GPU    [R31.U32+UR10+0x780], RZ
    @P4 STG.E.STRONG.GPU    [R31.U32+UR10+0x800], RZ
    @P4 STS [UR16+0xa54], R36                           // publish winning token_id to W9..11
    BRA.U xl_w811_last_bar
    xl_w811_last_nonw8:
    BRA.U UP2, xl_teardown                              // KIND_DONE: W9..11 join teardown directly!
    xl_w811_last_bar:
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x118], RZ  // w811_bar: W8..11 sync winning token_id!
    MOV R25, UR30
    xl_w811_last_bar_wait:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x118], R25
    @!P0 BRA.U.ANY xl_w811_last_bar_wait
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT
    LDS R36, [UR16+0xa54]                               // winning token_id (all 4 warps!)
    UIADD3 UR40, UPT, UPT, UR52, 0x1, URZ
    ULOP3.LUT UR41, UR40, 0x1, URZ, 0xc0, !UPT
    R2UR UR38, R36
    UISETP.GE.U32.AND UP1, UPT, UR38, 0x6230, UPT
    UMOV UR35, URZ                                      // preserve UR44:45 (evict_pol)!
    @UP1 UMOV UR35, 0x1
    UISETP.EQ.U32.AND UP1, UPT, UR35, UR24, UPT
    BRA.U !UP1, xl_w811_se_wait_amx
    UIMAD UR35, UR24, -0x6230, UR38                     // local_row (0..25135)
    USHF.R.U32.HI UR46, URZ, 0x4, UR35                  // tile_idx = local_row >> 4
    ULOP3.LUT UR35, UR35, 0xf, URZ, 0xc0, !UPT          // row16 = local_row & 15
    USHF.R.U32.HI UR56, URZ, 0x2, UR35                  // wq = row16 >> 2 (0..3)
    ULOP3.LUT UR57, UR35, 0x3, URZ, 0xc0, !UPT          // r4 = row16 & 3 (0..3)
    // Load em_own, w_own, lm_off_256_own; compute tile body base, esc_pool_own, stage metas.
    USHF.L.U32 UR50, UR24, 0x3, URZ
    LDCU.64 UR48, c[0x0][0x5e0]                         // {lm_off_d0_256, lm_off_d1_256}
    UISETP.EQ.U32.AND UP2, UPT, UR24, URZ, UPT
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
    USHF.L.U32 UR36, UR36, 0x5, URZ
    ULEA UR36, UR56, UR36, 0x3                          // st_832 * 32 + wq * 8
    USHF.L.U32 UR37, UR37, 0x5, URZ
    ULEA UR37, UR56, UR37, 0x3                          // st_768 * 32 + wq * 8
    MOV R24, UR36
    IADD3 R24, P0, PT, R24, UR38, RZ
    IADD3.X R25, PT, PT, RZ, UR39, RZ, P0, !PT
    LDG.E.64 R72, [R24.64]                              // {off_832, hb_cnt_832}
    MOV R24, UR37
    IADD3 R24, P0, PT, R24, UR38, RZ
    IADD3.X R25, PT, PT, RZ, UR39, RZ, P0, !PT
    LDG.E.64 R74, [R24.64]                              // {off_768, hb_cnt_768}
    R2UR UR60, R72                                      // off_832
    R2UR UR61, R73                                      // hb_cnt_832
    R2UR UR62, R74                                      // off_768
    R2UR UR63, R75                                      // hb_cnt_768
    USHF.R.U32.HI UR38, URZ, 0x18, UR61
    UIMAD UR38, UR38, 0x01010101, URZ                   // UR38 = hb4_832
    USHF.R.U32.HI UR39, URZ, 0x18, UR63
    UIMAD UR39, UR39, 0x01010101, URZ                   // UR39 = hb4_768
    UMOV UR36, 0x4800                                   // D1 stage offset for 832-half
    UMOV UR37, URZ                                      // D1 stage offset for 768-half
    @UP2 UMOV UR36, URZ                                 // D0 stage offset for 832-half
    @UP2 UMOV UR37, 0x4e00                              // D0 stage offset for 768-half
    USHF.L.U32 UR58, UR56, 0x5, URZ                     // wq * 32
    // Decode 200 x 8 BF16s of wte row (Cases A/B/C) -> mha_merge SMEM (+0x14800..+0x1547f, idle at STEP_END).
    USHF.L.U32 UR46, UR18, 0x5, URZ                     // q * 32
    IADD3 R33, R17, UR46, RZ                            // c = q * 32 + lane (4w parallel!)
    xl_emb_f8_decode_loop:
    ISETP.LT.U32.AND P1, PT, R33, 0xc8, PT              // c < 200
    ISETP.GE.U32.AND P6, PT, R33, 0x68, P1              // is_hi = (c >= 104)
    IADD3 R34, R33, -0x68, RZ
    SEL R34, R34, R33, P6                               // ck = is_hi ? (c - 104) : c
    SHF.R.U32.HI R35, RZ, 0x4, R34                      // wave = ck >> 4 (0..6)
    LOP3.LUT R37, R34, 0x8, RZ, 0xc0, !PT
    SHF.R.U32.HI R37, RZ, 0x3, R37                      // half = (ck >> 3) & 1
    LOP3.LUT R36, R34, 0x7, RZ, 0xc0, !PT               // j = ck & 7
    SHF.L.U32 R38, R36, 0x2, RZ
    IADD3 R39, R38, UR58, RZ
    IADD3 R39, R39, UR57, RZ                            // tmem_lane = 32*wq + 4*j + r4
    ISETP.LT.U32.AND P0, PT, R35, 0x4, PT               // Case A: wave < 4
    ISETP.LT.U32.AND P2, PT, R35, 0x6, !P0              // Case B: 4 <= wave < 6
    // Case A offsets
    SHF.R.U32.HI R48, RZ, 0x1, R35                      // wave >> 1
    SHF.L.U32 R48, R48, 0xc, RZ                         // (wave>>1)*0x1000
    SHF.L.U32 R49, R39, 0x5, RZ                         // tmem_lane * 32
    IADD3 R48, R48, R49, RZ
    LOP3.LUT R50, R35, 0x1, RZ, 0xc0, !PT
    SHF.L.U32 R50, R50, 0x4, RZ                         // (wave&1)*16
    IADD3 R48, R48, R50, RZ
    SHF.L.U32 R51, R37, 0x3, RZ                         // half*8
    IADD3 R48, R48, R51, RZ                             // low_a
    IADD3 R52, R49, 0x2000, RZ
    SHF.L.U32 R50, R35, 0x3, RZ
    IADD3 R52, R52, R50, RZ                             // nib_a
    // Case B offsets (w_rel = wave - 4)
    IADD3 R50, R35, -0x4, RZ
    SHF.L.U32 R53, R50, 0x4, RZ                         // w_rel * 16
    IADD3 R53, R53, R49, RZ
    IADD3 R53, R53, R51, RZ
    IADD3 R53, R53, 0x3000, RZ                          // low_b
    SHF.L.U32 R54, R39, 0x4, RZ                         // tmem_lane * 16
    IADD3 R54, R54, 0x4000, RZ
    SHF.L.U32 R50, R50, 0x3, RZ                         // w_rel * 8
    IADD3 R54, R54, R50, RZ                             // nib_b
    // Case C offsets (wave == 6, half == 0, !is_hi)
    SHF.L.U32 R55, R39, 0x3, RZ                         // tmem_lane * 8
    IADD3 R55, R55, 0x4800, RZ                          // low_c
    SHF.L.U32 R56, R39, 0x2, RZ                         // tmem_lane * 4
    IADD3 R56, R56, 0x4c00, RZ                          // nib_c
    // 3-way select: low = P0 ? low_a : (P2 ? low_b : low_c)
    SEL R53, R53, R55, P2
    SEL R48, R48, R53, P0                               // final low_off
    SEL R54, R54, R56, P2
    SEL R52, R52, R54, P0                               // final nib_off
    MOV R50, UR37
    MOV R51, UR36
    SEL R50, R50, R51, P6                               // st_off
    IADD3 R48, R48, R50, RZ
    IADD3 R52, R52, R50, RZ
    IADD3 R64, P3, PT, R48, UR48, RZ
    IADD3.X R65, PT, PT, RZ, UR49, RZ, P3, !PT          // low_ptr
    IADD3 R66, P3, PT, R52, UR48, RZ
    IADD3.X R67, PT, PT, RZ, UR49, RZ, P3, !PT          // nib_ptr
    @P1 LDG.E.64 R40, [R64.64]
    PLOP3.LUT P3, PT, P0, P2, P1, 0xa8, 0x0             // P3 = P1 && (P0 || P2)
    PLOP3.LUT P5, PT, P0, P2, P1, 0x02, 0x0             // P5 = P1 && !P0 && !P2 (Case C)
    @P3 LDG.E.64 R42, [R66.64]
    @P5 LDG.E    R42, [R66.64]
    // Unified ROTR4 unpack for Cases A/B/C!
    SHF.R.W.U32 R48, R42, 0x4, R42                      // rotr4(nv0)
    SHF.R.W.U32 R49, R43, 0x4, R43                      // rotr4(nv1)
    ISETP.NE.U32.AND P3, PT, R37, RZ, PT                // half != 0
    SEL R50, R48, R42, P3                               // nv0 = half ? rotr4(R42) : R42
    SEL R51, R49, R43, P3                               // nv1_ab = half ? rotr4(R43) : R43
    SEL R51, R48, R51, P5                               // nv1 = is_case_c ? rotr4(R42) : nv1_ab
    MOV R52, UR39
    MOV R53, UR38
    SEL R52, R52, R53, P6                               // hb4 = is_hi ? hb4_768 : hb4_832
    LOP3.LUT R50, R50, 0x87878787, RZ, 0xc0, !PT
    LOP3.LUT R51, R51, 0x87878787, RZ, 0xc0, !PT
    IADD3 R50, R50, R52, RZ
    IADD3 R51, R51, R52, RZ
    PRMT R44, R40.reuse, 0x5140, R50.reuse
    PRMT R45, R40, 0x7362, R50
    PRMT R46, R41.reuse, 0x5140, R51.reuse
    PRMT R47, R41, 0x7362, R51
    SHF.L.U32 R38, R33, 0x4, RZ
    @P1 STS.128 [R38+UR16+0x14800], R44
    IADD3 R33, R33, 0x80, RZ
    ISETP.LT.U32.AND P0, PT, R33, 0xc8, PT
    VOTEU.ANY UP1, P0
    BRA.U UP1, xl_emb_f8_decode_loop
    // w811_bar #1: wait for all 4 warps to finish F8C12 body decode into mha_merge SMEM
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x118], RZ
    MOV R25, UR30
    xl_emb_dec_bar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x118], R25
    @!P0 BRA.U.ANY xl_emb_dec_bar
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT
    // Only W8 (q==0) runs 2-pass escape patcher into mha_merge SMEM
    UISETP.EQ.U32.AND UP1, UPT, UR18, URZ, UPT
    BRA.U !UP1, xl_emb_esc_bar
    // 2-pass 32-lane-parallel escape patch into mha_merge SMEM (pass 0: st_832 @ +0, pass 1: st_768 @ +0x680).
    UMOV UR36, UR60                                     // esc_off (pass 0: st_832)
    ULOP3.LUT UR37, UR61, 0xffffff, URZ, 0xc0, !UPT     // esc_cnt
    UIADD3 UR38, UPT, UPT, UR16, 0x14800, URZ           // dst_base = smem + 0x14800
    UMOV UR39, URZ                                      // pass = 0
    xl_emb_esc_pass:
    MOV R33, R17
    xl_emb_esc_loop:
    ISETP.LT.U32.AND P0, PT, R33, UR37, PT
    VOTEU.ANY UP1, P0
    BRA.U !UP1, xl_emb_esc_next
    IADD3 R34, R33, UR36, RZ
    LEA R64, P2, R34, UR50, 0x2                         // &esc_pool_own[off + e] lo
    IADD3.X R65, PT, PT, RZ, UR51, RZ, P2, !PT          // hi
    @P0 LDG.E R35, [R64.64]
    SHF.R.U32.HI R36, RZ, 0xc, R35
    LOP3.LUT R36, R36, 0x3, RZ, 0xc0, !PT               // r4_e
    ISETP.EQ.U32.AND P2, PT, R36, UR57, P0              // r4_e == r4 && active
    LOP3.LUT R37, R35, 0xfff, RZ, 0xc0, !PT             // k12
    SHF.R.U32.HI R38, RZ, 0x10, R35                     // true_u16
    SHF.L.U32 R37, R37, 0x1, RZ                         // k12 * 2
    IADD3 R37, R37, UR38, RZ                            // dst_base + k12 * 2
    @P2 STS.U16 [R37], R38
    IADD3 R33, R33, 0x20, RZ
    BRA.U xl_emb_esc_loop
    xl_emb_esc_next:
    UISETP.NE.U32.AND UP1, UPT, UR39, URZ, UPT
    BRA.U UP1, xl_emb_esc_bar
    UMOV UR39, 0x1
    UMOV UR36, UR62                                     // esc_off (pass 1: st_768)
    ULOP3.LUT UR37, UR63, 0xffffff, URZ, 0xc0, !UPT     // esc_cnt
    UIADD3 UR38, UPT, UPT, UR38, 0x680, URZ             // dst_base += 832 * 2 (0x680)
    BRA.U xl_emb_esc_pass
    // w811_bar #2: sync W8 escape patch before all 4 warps consume decoded wte!
    xl_emb_esc_bar:
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x118], RZ
    MOV R25, UR30
    xl_emb_esc_bar_wait:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x118], R25
    @!P0 BRA.U.ANY xl_emb_esc_bar_wait
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT
    // Restore P3/P5 invariants for W8..11.
    ISETP.EQ.U32.AND P3, PT, RZ, UR18, P4
    ISETP.LT.U32.AND P5, PT, R17, 0x4, PT
    // Setup ActSet, aux, wpe, ln_1_w[0], then 4w parallel consume from mha_merge SMEM.
    UIMAD UR54, UR41, 0x2e0000, URZ
    UIADD3 UR54, UPT, UPT, UR54, 0x1000, URZ            // next_set_off
    UIADD3 UR55, UPT, UPT, UR54, 0x01a000, URZ          // next h_buf[0]
    UIADD3 UR59, UPT, UPT, UR54, 0x0dc000, URZ          // next h_scaled[0]
    LDCU.64 UR38, c[0x0][0x5a0]                         // aux ptr (preserve UR28 w011_bar_phase!)
    LDCU UR35, c[0x0][0x5ec]                            // pos
    UIADD3 UR35, UPT, UPT, UR35, UR40, URZ              // pos + step + 1
    LDS R26, [UR16+0x468]                               // aux_offs[10] = wpe
    LDS R27, [UR16+0x470]                               // aux_offs[12] = ln_w_all (row 0 = ln_1_w[0])
    UIMAD UR35, UR35, 0xc80, URZ
    IADD3 R26, R26, UR35, RZ
    USHF.L.U32 UR46, UR18, 0x5, URZ                     // q * 32
    IADD3 R33, R17, UR46, RZ                            // c = q * 32 + lane (4w parallel!)
    xl_emb_loop:
    ISETP.LT.U32.AND P1, PT, R33, 0xc8, PT
    SHF.L.U32 R38, R33, 0x4, RZ
    @P1 LDS.128 R40, [R38+UR16+0x14800]                 // 8 decoded lossless BF16s wte
    SHF.L.U32 R38, R33, 0x4, RZ
    IADD3 R39, R38, R26, RZ
    @P1 LDG.E.128 R44, [R39.U32+UR38]                   // 8 BF16s wpe
    IADD3 R39, R38, R27, RZ
    @P1 LDG.E.128 R64, [R39.U32+UR38]                   // 8 BF16s ln_1_w[0]
    LOP3.LUT R49, R40, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R48, R40, 0x10, RZ
    LOP3.LUT R36, R44, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R35, R44, 0x10, RZ
    @P1 FADD.FTZ R48, R48, R35
    @P1 FADD.FTZ R49, R49, R36
    LOP3.LUT R51, R41, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R50, R41, 0x10, RZ
    LOP3.LUT R36, R45, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R35, R45, 0x10, RZ
    @P1 FADD.FTZ R50, R50, R35
    @P1 FADD.FTZ R51, R51, R36
    LOP3.LUT R53, R42, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R52, R42, 0x10, RZ
    LOP3.LUT R36, R46, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R35, R46, 0x10, RZ
    @P1 FADD.FTZ R52, R52, R35
    @P1 FADD.FTZ R53, R53, R36
    LOP3.LUT R55, R43, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R54, R43, 0x10, RZ
    LOP3.LUT R36, R47, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R35, R47, 0x10, RZ
    @P1 FADD.FTZ R54, R54, R35
    @P1 FADD.FTZ R55, R55, R36
    // Compute canonicalized BF16 h_scaled[0] = bf16(h * ln_1_w[0]) -> R68..71, store 16B to BOTH dies!
    LOP3.LUT R36, R64, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R35, R64, 0x10, RZ
    FMUL.FTZ R35, R48, R35
    FMUL.FTZ R36, R49, R36
    F2FP.BF16.F32.PACK_AB R68, R36, R35
    LOP3.LUT R36, R65, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R35, R65, 0x10, RZ
    FMUL.FTZ R35, R50, R35
    FMUL.FTZ R36, R51, R36
    F2FP.BF16.F32.PACK_AB R69, R36, R35
    LOP3.LUT R36, R66, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R35, R66, 0x10, RZ
    FMUL.FTZ R35, R52, R35
    FMUL.FTZ R36, R53, R36
    F2FP.BF16.F32.PACK_AB R70, R36, R35
    LOP3.LUT R36, R67, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R35, R67, 0x10, RZ
    FMUL.FTZ R35, R54, R35
    FMUL.FTZ R36, R55, R36
    F2FP.BF16.F32.PACK_AB R71, R36, R35
    HSET2.BF16_V2.EQ.AND R35, R68, RZ.H0_H0, PT
    LOP3.LUT R68, R68, 0x80008000, R35, 0xf8, !PT
    HSET2.BF16_V2.EQ.AND R35, R69, RZ.H0_H0, PT
    LOP3.LUT R69, R69, 0x80008000, R35, 0xf8, !PT
    HSET2.BF16_V2.EQ.AND R35, R70, RZ.H0_H0, PT
    LOP3.LUT R70, R70, 0x80008000, R35, 0xf8, !PT
    HSET2.BF16_V2.EQ.AND R35, R71, RZ.H0_H0, PT
    LOP3.LUT R71, R71, 0x80008000, R35, 0xf8, !PT
    IADD3 R39, R38, UR59, RZ
    @P1 STG.E.128.STRONG.GPU [R39.U32+UR10], R68
    @P1 STG.E.128.STRONG.GPU [R39.U32+UR8],  R68
    // Canonicalize +0.0f -> -0.0f for all 8 h_buf floats!
    ISETP.EQ.U32.AND P0, PT, R48, RZ, P1
    @P0 MOV R48, 0x80000000
    ISETP.EQ.U32.AND P0, PT, R49, RZ, P1
    @P0 MOV R49, 0x80000000
    ISETP.EQ.U32.AND P0, PT, R50, RZ, P1
    @P0 MOV R50, 0x80000000
    ISETP.EQ.U32.AND P0, PT, R51, RZ, P1
    @P0 MOV R51, 0x80000000
    ISETP.EQ.U32.AND P0, PT, R52, RZ, P1
    @P0 MOV R52, 0x80000000
    ISETP.EQ.U32.AND P0, PT, R53, RZ, P1
    @P0 MOV R53, 0x80000000
    ISETP.EQ.U32.AND P0, PT, R54, RZ, P1
    @P0 MOV R54, 0x80000000
    ISETP.EQ.U32.AND P0, PT, R55, RZ, P1
    @P0 MOV R55, 0x80000000
    // Write FULL 1600 F32 h_buf[0] to BOTH dies (UR10:11 own, UR8:9 peer) at +0x01a000!
    SHF.L.U32 R38, R33, 0x5, RZ
    IADD3 R38, R38, UR55, RZ
    @P1 STG.E.128.STRONG.GPU [R38.U32+UR10], R48
    @P1 STG.E.128.STRONG.GPU [R38.U32+UR10+0x10], R52
    @P1 STG.E.128.STRONG.GPU [R38.U32+UR8], R48
    @P1 STG.E.128.STRONG.GPU [R38.U32+UR8+0x10], R52
    // Per-8-elem (s1, s2), pair even+odd lanes via SHFL.DOWN(1) -> write 100 ln_part[0] pairs!
    @P1 FADD.FTZ R40, R48, R49
    @P1 FADD.FTZ R41, R50, R51
    @P1 FADD.FTZ R40, R40, R41
    @P1 FADD.FTZ R41, R52, R53
    @P1 FADD.FTZ R42, R54, R55
    @P1 FADD.FTZ R41, R41, R42
    @P1 FADD.FTZ R40, R40, R41
    @P1 FMUL.FTZ R41, R48, R48
    @P1 FFMA.FTZ R41, R49, R49, R41
    @P1 FFMA.FTZ R41, R50, R50, R41
    @P1 FFMA.FTZ R41, R51, R51, R41
    @P1 FFMA.FTZ R41, R52, R52, R41
    @P1 FFMA.FTZ R41, R53, R53, R41
    @P1 FFMA.FTZ R41, R54, R54, R41
    @P1 FFMA.FTZ R41, R55, R55, R41
    SHFL.DOWN PT, R42, R40, 0x1, 0x1f
    SHFL.DOWN PT, R43, R41, 0x1, 0x1f
    @P1 FADD.FTZ R40, R40, R42
    @P1 FADD.FTZ R41, R41, R43
    ISETP.EQ.U32.AND P0, PT, R40, RZ, P1
    @P0 MOV R40, 0x80000000
    ISETP.EQ.U32.AND P0, PT, R41, RZ, P1
    @P0 MOV R41, 0x80000000
    LOP3.LUT R35, R17, 0x1, RZ, 0xc0, !PT
    ISETP.EQ.U32.AND P0, PT, R35, RZ, P1
    SHF.R.U32.HI R38, RZ, 0x1, R33
    SHF.L.U32 R38, R38, 0x3, RZ
    IADD3 R38, R38, UR54, RZ
    @P0 STG.E.64.STRONG.GPU [R38.U32+UR10+0x1000], R40
    @P0 STG.E.64.STRONG.GPU [R38.U32+UR8+0x1000],  R40
    IADD3 R33, R33, 0x80, RZ
    ISETP.LT.U32.AND P0, PT, R33, 0xc8, PT
    VOTEU.ANY UP1, P0
    BRA.U UP1, xl_emb_loop
    FENCE.VIEW.ASYNC.G
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x118], RZ  // w811_bar: all 4 warps finished embedding writes!
    MOV R25, UR30
    xl_emb_done_bar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x118], R25
    @!P0 BRA.U.ANY xl_emb_done_bar
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT
    UIMAD UR55, UR53, 0x2e0000, URZ
    UIADD3 UR55, UPT, UPT, UR55, 0x1080, URZ
    MOV R34, UR55
    MOV R35, 0x1
    @P3 STG.E.STRONG.GPU [R34.U32+UR10], R35            // W8 lane 0 publishes argmax_done (own)
    @P3 STG.E.STRONG.GPU [R34.U32+UR8],  R35            // W8 lane 0 publishes argmax_done (peer)

    xl_w811_se_wait_amx:
    UIMAD UR55, UR53, 0x2e0000, URZ
    UIADD3 UR55, UPT, UPT, UR55, 0x1080, URZ
    MOV R27, UR55
    xl_w811_amx_loop:
    @P4 LDG.E.STRONG.GPU R34, [R27.U32+UR10]
    ISETP.NE.U32.AND P0, PT, R34, RZ, P4
    VOTEU.ANY UP1, P0
    BRA.U UP1, xl_w811_amx_ok
    NANOSLEEP 0x3f
    BRA.U xl_w811_amx_loop
    xl_w811_amx_ok:
    ULOP3.LUT UR39, UR52, 0xff, URZ, 0xc0, !UPT
    USHF.L.U32 UR39, UR39, 0x2, URZ
    MOV R26, UR39
    MOV R25, 0x1
    @P3 REDG.E.ADD.STRONG.GPU [R26.U32+UR10+0x200], R25
    BRA.U xl_tq_dequeue

    xl_w811_done_publish:
    UIMAD UR55, UR53, 0x2e0000, URZ
    UIADD3 UR55, UPT, UPT, UR55, 0x1080, URZ
    MOV R34, UR55
    MOV R35, 0x1
    FENCE.VIEW.ASYNC.G
    @P4 STG.E.STRONG.GPU [R34.U32+UR10], R35
    @P4 STG.E.STRONG.GPU [RZ.U32+UR10+0x100], R35
    BRA.U xl_teardown

  }
}
