// =====================================================================================================================
// GPT-2 124M Dual-Die Single-GPU (1x B200) Decode Megakernel — 100% Lossless F8C12 (4-Tier Zero-DRAM Entire Model!)
// =====================================================================================================================
// Full openai-community/gpt2 autoregressive decode (12L, H=768, FFN=3072, 12Q/12KV MHA, hd=64, 50,257 vocab padded
// to 50,272, tied wte, learned wpe max_ctx=1024, deferred-scalar 1-pass FP32 LayerNorm eps=1e-5, gelu_new via
// MUFU.TANH, proj biases) on a SINGLE NVIDIA B200 GPU (dual-die package, 2-Die Pipeline Parallelism):
//   - Die 0 owns L0..L5 (3,456 stages = 60.75 MiB) + LM half 0 (1,571 stages = 27.62 MiB) = 88.37 MiB (5,027 stages).
//   - Die 1 owns L6..L11 (3,456 stages = 60.75 MiB) + LM half 1 (1,571 stages = 27.62 MiB) = 88.37 MiB (5,027 stages).
//   - 100% bit-exact lossless F8C12 (~12.006 bpw, ZERO skipped escapes): 18,432 B = 0x4800 B/stage (3 x 2-wave blocks,
//     each block = 4 KiB low [128 lanes x 32 B LDG.E.256] + 2 KiB nib [128 lanes x 16 B LDG.E.128]).
//   - cluster_size=1, ZERO TMA descriptors, ZERO W13 engine, ZERO cross-die AllReduces! Only two tiny handoffs/step:
//     Die 0 L5 DOWN -> Die 1 L6 (~5 KiB), Die 1 L11 DOWN -> both dies LM (~1.9 KiB), plus STEP_END embed (~5 KiB).
//
// 4-Tier On-Chip Residency for ALL 5,027 Stages (12 Layers + 100% of 50,257-Vocab LM Head, Mirror-Pinned on Die 1):
//   - P = 24 pinned stages/SM (owner_set = pin_idx & 1; step 0 fills via EFL2, step >= 1 reads strictly on-chip!):
//     * pin_idx  0..10 (Tier 1, TMEM, 396 cols = 11 x 36 cols): tmem[112 + pin_idx*36], STTM/LDTM.x32 + .x4!
//     * pin_idx 11..21 (Tier 2, SMEM, 198 KiB  = 11 x 18 KiB): smem[0x6800 + (pin_idx-11)*0x4800], 9x STS/LDS.128!
//     * pin_idx 22..23 (Tier 3, RF,   36 regs/warp in W0..7) : R2..R11 + R96..R121 (untouched by 12w MHA)!
//     * pin_idx  >= 24 (Tier 4, Persisting L2, 55.5..58.8 MiB/die < 63.25 MiB physical L2!): ELL2 + Mirror-Pin APW!
//   - mode bits: bit0=no_tmem_pin, bit1=no_smem_pin, bit2=no_rf_pin (mode=7 -> pure L2-only ablation).
//   - Cold direct-TMEM dirty-mask escape patcher (UBMSK.W, zero skipped escapes) + F8C12 STEP_END embed decode.
//   - 111/111 SMSP yield (Y) unpack; REG:126 STACK:0 LOCAL:0; 0 overridden pin warnings; lea_0211=0.
//
// VERIFIED 1x B200 (Dual-Die Single-GPU, 78/70 SKU, cl=1, 5w+10t, 12.0267 bpw = 185.73 MB, 2,492/2,508 insns):
//   c32_s16=140.51us (7,116.8 tok/s, 1.758 TB/s eq) | c32_s127=146.86us (6,809.2 tok/s, 1.682 TB/s eq)
//   c512_s16=159.58us (6,266.6 tok/s, 1.548 TB/s eq) | c896_s127=169.17us (5,911.1 tok/s, 1.461 TB/s eq)
//   NCU SS (s48-s16)/32: 23.17 MB/st (-73.1% vs bf16 86.11 MB/st!), 0.166 TB/s actual (2.28%), L2=84.49%, no_inst=0.58%
//   Pass 9 opts: Split-K MHA (up to 5 splits) + 2-tile pipelined LM; chat --verify: 146.02us (6,848.3 tok/s)
//
// KERNEL ABI (c[0x0], 20 params, verified via cuobjdump on sm_100a):
//   0x380:w0  0x388:w1  0x390:lm0  0x398:lm1  0x3a0:em0  0x3a8:em1  0x3b0:aux  0x3b8:aux_offs
//   0x3c0:rw0  0x3c8:rw1  0x3d0:sm_side  0x3d8:logits_out  0x3e0:out_tokens
//   0x3e8:half_l  0x3ec:lm_tiles16  0x3f0:max_ctx  0x3f4:pos  0x3f8:token_id  0x3fc:num_steps  0x400:mode
//
// DYNAMIC SMEM (229,376 B = 0x38000 = 224 KiB <= 232,448 B opt-in max, base UR16):
//   0x0000..0x016f : hardware mbarriers [0..45] (same offsets as gpt2_124m_bf16.cu; 1-slot D at [4]/[6]!)
//   0x0170..0x01af : tq[4] (4 x 16B TaskDesc ring; w3 = stage_idx in 0..5026)
//   0x01b0..0x01fb : aux_offs cache (19 x u32)
//   0x0200..0x022f : ln_st_smem[6] (6 x 8B: 0..3=layer[b*2+k], 4..5=lm[step&1] at +0x220)
//   0x0230..0x024f : ln_red_smem[4] (4 x 8B)
//   0x0250..0x025f : CTA scalars {die_sms, my_rank, n_steps, half_l}  (+0x0260: teardown tmp)
//   0x0270..0x02ef : w07_save[8] (8 x 16B: save {my_a_lap, ord} across 12w MHA)
//   0x0300..0x047f : q_smem (+0x300), k_cur_smem (+0x380), v_cur_smem (+0x400)
//   0x0480..0x113f : mha_merge[12] (3,264 B) ALIASED w/ lm_act[2] (+0x480,+0xa80) & STEP_END wte (+0x480..+0xa7f)
//   0x1140..0x13ff : pin_meta[0..21][4] (704 B = 22 x 32B cached StageWarpMeta for TMEM+SMEM pins; RF uses UR21:22!)
//   0x1400..0x67ff : layer_act[2] (2 x 0x2a00: ln1/attn/ln2/mlp[0..3], each 0x600 = 1,536 B)
//   0x6800..0x37fff: smem_pin[0..10] (11 x 0x4800 = 198 KiB static packed F8C12 weight cache)
//
// GLOBAL ActState (rw[side], identical layout to gpt2_124m_bf16.cu, KV at +0x61000).
// =====================================================================================================================
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1000 && __CUDA_ARCH__ != 1030
#error "gpt2_124m_f8c12_mk requires sm_100a/sm_103a (B200/B300); sm_120a lacks tcgen05/TMEM."
#endif
using bf16 = __nv_bfloat16;

struct alignas(16) MkConst124M {
  uint64_t mbar_init[64];           // 0x0000..0x01ff: pre-encoded SM100 mbarriers [0..45] (cluster_size=1)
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

constexpr MkConst124M make_mk_const_124m_f8() {
  MkConst124M t{};
  for (uint32_t i = 0; i < 46u; ++i) {
    uint32_t exp = 1u;
    if (i < 2u || (i >= 6u && i < 8u) || i == 16u) exp = 4u;    // a_full[2], d_empty[2], w811_bar
    if (i == 45u) exp = 8u;                                     // w07_bar (+0x168, step-0 pin sync)
    if (i == 17u) exp = 12u;                                    // w011_bar (+0x088, 12w MHA)
    if (i >= 12u && i < 16u) exp = 13u;                         // tq_empty[4]
    uint32_t enc = 0x100000u - exp;
    uint64_t w = (uint64_t(enc << 11) << 32) | uint64_t(enc << 1);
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
  t.ln_consts          = {0x3aaaaaabU, 0x3727c5acu};            // {1/768, 1e-5f}
  t.attn_consts        = {0x3e38aa3bu, 0xf149f2cau};            // {log2(e)*0.125f, -1e30f}
  for (uint32_t w = 0; w < 16u; ++w) {
    t.warp_dispatch[w] = (w < 8u) ? 0u : (w < 12u) ? 2u : (w == 12u) ? 4u :
                         (w == 13u) ? 8u : (w == 14u) ? 16u : 32u;
  }
  for (uint32_t i = 0; i < 7u; ++i) t.cid_desc_off[i] = (i * 0x600u) >> 4;
  return t;
}

__constant__ MkConst124M k_124m_f8 = make_mk_const_124m_f8();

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
    // SETUP: SM/Die Identity, TMEM 512-col Alloc, Mbarrier Init, aux_offs Cache & my_total_all (Layers + LM)
    // =================================================================================================================
    R2UR UR16, $sm                                      // CTA SMEM base
    S2R R16, SR_TID.X                                   // tid (0..511)
    LOP3.LUT R17, R16, 0x1f, RZ, 0xc0, !PT              // lane (0..31)
    SHF.R.U32.HI R18, RZ, 0x5, R16                      // warp (0..15)
    R2UR UR17, R18                                      // uniform warp id
    ISETP.EQ.U32.AND P4, PT, R17, RZ, PT                // P4 = (lane == 0)
    S2R R22, SR_VIRTUALSMID                             // hardware SM id
    LDCU.64 UR22, c[0x0][0x3d0]                         // sm_side ptr
    LDG.E.U8.CONSTANT R22, [R22.U32+UR22]               // sm_side[smid]
    R2UR UR25, R22                                      // uniform sm_entry
    USHF.R.U32.HI UR24, URZ, 0x7, UR25                  // UR24 = side (0 or 1)
    ULOP3.LUT UR25, UR25, 0x7f, URZ, 0xc0, !UPT         // UR25 = my_rank
    USHF.L.U32 UR30, UR24, 0x3, URZ                     // side * 8
    LDCU.64 UR4, c[0x0][0x3e8]                          // {UR4=half_l, UR5=lm_tiles16}
    LDCU UR3, c[0x0][0x3f0]                             // UR3 = max_ctx
    LDCU UR0, c[0x0][0x3fc]                             // UR0 = num_steps
    LDCU UR2, c[0x0][0x400]                             // UR2 = mode (bit0=no_tmem, bit1=no_smem, bit2=no_rf)
    LDCU.64 UR34, c[0x0][UR30+0x3c0]                    // rw_own = rw[side]
    ULOP3.LUT UR30, UR30, 0x8, URZ, 0x3c, !UPT          // (side ^ 1) * 8
    UIADD3.64 UR10, UPT, UPT, UR34, 0x0, URZ            // UR10:11 = act_own
    LDCU.64 UR32, c[0x0][UR30+0x3c0]                    // rw_peer = rw[side ^ 1]
    UIADD3.64 UR8, UPT, UPT, UR32, 0x0, URZ             // UR8:9 = act_peer
    UISETP.EQ.U32.AND UP0, UPT, UR17, 0xc, UPT          // W12?
    UISETP.NE.U32.AND UP1, UPT, UR17, URZ, UPT          // !W0?
    BRA.U UP0, f8_setup_w12_tmem
    BRA.U UP1, f8_setup_init_mbar

    // W0 counts die_sms, caches aux_offs[0..18] at SMEM +0x1b0, writes CTA scalars at +0x250.
    MOV R28, RZ
    UIADD3 UR30, UPT, UPT, UR22, 0x100, URZ
    f8_setup_cnt_loop:
    LDG.E.U8.CONSTANT R26, [R17.U32+UR22]
    SHF.R.U32.HI R27, RZ, 0x7, R26
    UIADD3.64 UR22, UPT, UPT, UR22, 0x20, URZ
    UISETP.NE.U32.AND UP0, UPT, UR22, UR30, UPT
    ISETP.NE.U32.AND P0, PT, R26, 0xff, PT
    ISETP.EQ.U32.AND P0, PT, R27, UR24, P0
    VOTE.ANY R26, PT, P0
    POPC R26, R26
    IADD3 R28, R28, R26, RZ
    BRA.U UP0, f8_setup_cnt_loop
    LDCU.64 UR28, c[0x0][0x3b8]                         // aux_offs ptr
    ISETP.LT.U32.AND P0, PT, R17, 0x13, PT
    @P0 SHF.L.U32 R27, R17, 0x2, RZ
    @P0 LDG.E.CONSTANT R26, [R27.U32+UR28]
    @P0 STS [R27+UR16+0x1b0], R26
    UISETP.EQ.U32.AND UP0, UPT, UR0, URZ, UPT
    @UP0 UMOV UR0, 0x1
    MOV R29, UR25
    MOV R30, UR0
    MOV R31, UR4
    @P4 STS.128 [UR16+0x250], R28                       // {die_sms, my_rank, n_steps, half_l}
    BRA.U f8_setup_init_mbar

    f8_setup_w12_tmem:
    UMOV UR22, 0x10                                     // 16 x 32 = 512 TMEM cols
    f8_setup_tmem_retry:
    DEPBAR.LE SB0, 0x36
    UTCATOMSWS.FIND_AND_SET.ALIGN UP1, UR20, UR22       // claim all 512 cols (taddr == 0)
    BRA.U UP1, f8_setup_tmem_ok
    NANOSLEEP 0x64
    BRA.U f8_setup_tmem_retry
    f8_setup_tmem_ok:
    LDC.64 R22, c[0x3][0x230]                           // {0xffff, 0x1}
    @P4 ATOMS.OR RZ, [UR16-0x3ac], R22
    @P4 ATOMS.OR RZ, [UR16-0x3a8], R23
    UVIRTCOUNT.DEALLOC.SMPOOL 0x80
    @P4 STS.U8 [UR16-0x3a4], R23

    f8_setup_init_mbar:
    ISETP.LT.U32.AND P0, PT, R16, 0x2e, PT              // init mbarriers [0..45]
    SHF.L.U32 R22, R16, 0x3, RZ
    @P0 LDC.64 R24, c[0x3][R22]
    @P0 STS.64 [R22+UR16], R24
    FENCE.VIEW.ASYNC.S
    BAR.SYNC 0x0
    LDCU.64 UR42, c[0x3][0x228]                         // UR42:43 = l2_evict_last  {0, 0x14f00000}
    LDCU.64 UR44, c[0x3][0x220]                         // UR44:45 = l2_evict_first {0, 0x12f00000}
    LDS.128 R28, [UR16+0x250]                           // {die_sms, my_rank, n_steps, half_l}
    R2UR UR6, R28                                       // UR6 = die_sms
    R2UR UR0, R30                                       // UR0 = n_steps (>= 1)
    // Compute UR7 = my_total_all - 1 (layers + LM) for Die 1 Mirror Pin (packs ALL 5,027 stages into <=128 MiB).
    UMOV UR30, URZ
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x90, UPT         // QKV: r < 144
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ
    UIADD3 UR31, UPT, UPT, UR25, UR6, URZ               // r + S
    UISETP.LT.U32.AND UP0, UPT, UR31, 0x90, UPT         // QKV: r + S < 144
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ
    UISETP.LT.U32.AND UP0, UPT, UR25, 0xc0, UPT         // FC:  r < 192
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ
    UISETP.LT.U32.AND UP0, UPT, UR31, 0xc0, UPT         // FC:  r + S < 192
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ
    UIADD3 UR31, UPT, UPT, UR31, UR6, URZ               // r + 2S
    UISETP.LT.U32.AND UP0, UPT, UR31, 0x90, UPT         // QKV: r + 2S < 144
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ
    UISETP.LT.U32.AND UP0, UPT, UR31, 0xc0, UPT         // FC:  r + 2S < 192
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x30, UPT         // O (+1) + DOWN (+4) iff r < 48
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x5, URZ
    UIMAD UR30, UR30, UR4, URZ                          // layer stages owned by this SM
    UMOV UR31, UR25
    f8_setup_lm_cnt:
    UISETP.LT.U32.AND UP0, UPT, UR31, UR5, UPT          // t < lm_tiles16?
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ
    @UP0 UIADD3 UR31, UPT, UPT, UR31, UR6, URZ
    BRA.U UP0, f8_setup_lm_cnt
    UIADD3 UR7, UPT, UPT, UR30, -0x1, URZ               // UR7 = my_total_all - 1 (persistent!)
    LDCU.U8 UR1, c[0x3][UR17+0x260]                     // warp_dispatch[warp]
    ULOP3.LUT UP0, URZ, UR1, 0x2, URZ, 0xc0, !UPT       // W8..11
    ULOP3.LUT UP1, URZ, UR1, 0x4, URZ, 0xc0, !UPT       // W12
    ULOP3.LUT UP2, URZ, UR1, 0x8, URZ, 0xc0, !UPT       // W13 (exit)
    ULOP3.LUT UP3, URZ, UR1, 0x10, URZ, 0xc0, !UPT      // W14
    ULOP3.LUT UP4, URZ, UR1, 0x20, URZ, 0xc0, !UPT      // W15
    UMOV UR19, URZ                                      // tq_seq = 0
    BRA.U UP0, f8_eng_w811
    BRA.U UP1, f8_eng_w12
    BRA.U UP2, f8_w13_exit
    BRA.U UP3, f8_eng_w14
    BRA.U UP4, f8_eng_w15
    BRA.U f8_eng_w07

    f8_w13_exit:
    BRA.U f8_teardown

    // =================================================================================================================
    // ENGINE 1: [W0..7] 4-Tier Zero-DRAM F8C12 Feeder (11 TMEM + 11 SMEM + 2 RF + Persisting L2 = 24 Pinned/SM!)
    //   Permanent regs: R2..R11 + R96..R121 = RF_PIN (36 regs, untouched by MHA!), R12:13 = w_own+lane128*32,
    //                   R14:15 = w_own+lane128*16, R18:19 = em_own+q*8, R20 = lane128*16, R122:123 = esc_pool_own.
    //   Persistent URs: UR18=q, UR20=my_set (0=W0..3, 1=W4..7), UR21:22=rf_pin_meta,
    //                   UR26=my_a_lap, UR27=ord, UR28=w011_bar_ph.
    // =================================================================================================================
    f8_eng_w07:
    ULOP3.LUT UR18, UR17, 0x3, URZ, 0xc0, !UPT          // q = warp & 3
    USHF.R.U32.HI UR20, URZ, 0x2, UR17                  // my_set = (warp >> 2) & 1
    ISETP.EQ.U32.AND P5, PT, RZ, UR18, P4               // P5 = (q == 0 && lane == 0)
    USHF.L.U32 UR30, UR24, 0x3, URZ                     // side * 8 (hoisted ahead of LDCU!)
    USHF.L.U32 UR34, UR18, 0x5, URZ                     // q * 32
    IADD3 R20, R17, UR34, RZ                            // lane128 = q * 32 + lane (0..127)
    SHF.L.U32 R21, R20, 0x4, RZ                         // lane128 * 16 B (0..2032)
    SHF.L.U32 R20, R20, 0x5, RZ                         // lane128 * 32 B (0..4064)
    LDCU.64 UR32, c[0x0][UR30+0x380]                    // w_own = w[side] (ALL 5,027 stages contiguous!)
    LDCU.64 UR34, c[0x0][UR30+0x3a0]                    // em_own = em[side] (meta + esc_pool)
    IADD3 R12, P0, PT, R20, UR32, RZ
    IADD3.X R13, PT, PT, RZ, UR33, RZ, P0, !PT          // R12:13 = w_own + lane128 * 32
    IADD3 R14, P0, PT, R21, UR32, RZ
    IADD3.X R15, PT, PT, RZ, UR33, RZ, P0, !PT          // R14:15 = w_own + lane128 * 16
    MOV R20, R21                                        // R20 = lane128 * 16 (smem_pin lane offset)
    USHF.L.U32 UR36, UR18, 0x3, URZ                     // q * 8
    MOV R18, UR36
    IADD3 R18, P0, PT, R18, UR34, RZ
    IADD3.X R19, PT, PT, RZ, UR35, RZ, P0, !PT          // R18:19 = em_own + q * 8
    UIMAD UR36, UR4, 0x240, UR5                         // total_stages_own = half_l * 576 + lm_tiles16
    UIMAD.WIDE.U32 UR36, UR36, 0x20, UR34               // esc_pool_own = em_own + total_stages * 32
    MOV R122, UR36
    MOV R123, UR37
    UMOV UR26, URZ                                      // my_a_lap = 0 (monotonic per warp-set!)
    UMOV UR27, URZ                                      // ord = 0 (resets at STEP_END for ALL stages!)
    UMOV UR28, URZ                                      // w011_bar_phase = 0 (12w MHA)

    // Shared tq[4] dequeue for W0..7 (0), W8..11 (2), W12 (4)
    f8_tq_dequeue:
    ULOP3.LUT UR38, UR19, 0x3, URZ, 0xc0, !UPT          // tq_slot = tq_seq & 3
    USHF.R.U32.HI UR39, URZ, 0x2, UR19                  // tq_lap = tq_seq >> 2
    ULEA UR38, UR38, UR16, 0x3                          // &tq_full[slot] (+0x40)
    USHF.L.U32 UR39, UR39, 0x1f, URZ
    MOV R28, UR39
    f8_wait_tq_full:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR38+0x40], R28
    @!P0 BRA.U.ANY f8_wait_tq_full
    ULOP3.LUT UR50, UR19, 0x3, URZ, 0xc0, !UPT
    ULEA UR50, UR50, UR16, 0x4                          // &tq[slot] (+0x170)
    LDS.128 R28, [UR50+0x170]                           // {w0=kind|(step<<8)|(l<<24), w1=tile|(st<<16), w2=fl, w3=stg}
    R2UR UR47, R28
    R2UR UR49, R29
    R2UR UR51, R30
    R2UR UR55, R31                                      // UR55 = base stage_idx (0..5026)
    UIADD3 UR19, UPT, UPT, UR19, 0x1, URZ
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR38+0x60], RZ   // tq_empty[slot] (+0x60)
    USHF.R.U32.HI UR52, URZ, 0x8, UR47
    ULOP3.LUT UR52, UR52, 0xffff, URZ, 0xc0, !UPT       // UR52 = step
    USHF.R.U32.HI UR48, URZ, 0x18, UR47                 // UR48 = local_layer
    ULOP3.LUT UR47, UR47, 0xff, URZ, 0xc0, !UPT         // UR47 = kind
    USHF.R.U32.HI UR50, URZ, 0x10, UR49                 // UR50 = stages (1 or 4)
    ULOP3.LUT UR49, UR49, 0xffff, URZ, 0xc0, !UPT       // UR49 = tile_idx
    LDCU.U8 UR46, c[0x3][UR17+0x260]
    UISETP.EQ.U32.AND UP1, UPT, UR46, 0x4, UPT
    UISETP.EQ.U32.AND UP2, UPT, UR46, 0x2, UPT
    BRA.U UP1, f8_w12_dispatch
    BRA.U UP2, f8_w811_dispatch

    // ---- W0..7 task dispatch ----
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x7, UPT          // KIND_DONE
    BRA.U UP0, f8_teardown
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x6, UPT          // KIND_STEP_END
    BRA.U UP0, f8_w07_step_end
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x1, UPT          // KIND_ATTN
    BRA.U UP0, f8_w07_check_attn12
    UISETP.NE.U32.AND UP4, UPT, UR52, URZ, UPT          // UP4 = (step > 0) (preserved across patch_escapes!)
    UMOV UR31, UR50                                     // stages remaining (1, 4, or n_lm_tiles)
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x5, UPT
    UMOV UR60, 0x1                                      // layer stage stride = 1
    @UP0 UMOV UR60, UR6                                 // LM stage stride = die_sms
    UIMAD UR54, UR20, 0x30, URZ                         // UR54 = dynamic a_col = my_set * 48 (persistent!)
    ULEA UR34, UR20, UR16, 0x3                          // UR34 = &a_full[my_set] (persistent!)

    f8_w07_stage_loop:
    // Die 1 Mirror Pin: pin_idx = side==1 ? (UR7 - ord) : ord; owner_set = pin_idx & 1!
    UISETP.NE.U32.AND UP0, UPT, UR24, URZ, UPT
    UIADD3 UR29, UPT, UPT, UR7, -UR27, URZ
    @!UP0 UMOV UR29, UR27                               // UR29 = pin_idx (0..tot-1)
    ULOP3.LUT UR36, UR29, 0x1, URZ, 0xc0, !UPT          // owner_set = pin_idx & 1
    UISETP.EQ.U32.AND UP0, UPT, UR36, UR20, UPT         // my_set == owner_set?
    BRA.U !UP0, f8_w07_next_stage
    // Re-read mode bits (patch_escapes uses UP5/UP6): UP5=no_tmem, UP6=no_smem, UP2=no_rf
    ULOP3.LUT UP5, URZ, UR2, 0x1, URZ, 0xc0, !UPT
    ULOP3.LUT UP6, URZ, UR2, 0x2, URZ, 0xc0, !UPT
    ULOP3.LUT UP2, URZ, UR2, 0x4, URZ, 0xc0, !UPT
    // Check Tier 1 (TMEM: 0..10), Tier 2 (SMEM: 11..21), Tier 3 (RF: 22..23), Tier 4 (L2: >= 24)
    // BEFORE issuing any global meta load so step >= 1 pinned hits perform ZERO L2/DRAM reads!
    UISETP.LT.U32.AND UP0, UPT, UR29, 0xb, UPT
    UPLOP3.LUT UP0, UPT, UP0, !UP5, UPT, 0xc0, 0x0      // UP0 = use_tmem_pin
    UPLOP3.LUT UP1, UPT, UP0, UP4, UPT, 0xc0, 0x0       // UP1 = tmem_pin_hit
    BRA.U UP1, f8_w07_load_tmem_pin
    UISETP.GE.U32.AND UP1, UPT, UR29, 0xb, UPT
    UISETP.LT.U32.AND UP1, UPT, UR29, 0x16, UP1
    UPLOP3.LUT UP1, UPT, UP1, !UP6, UPT, 0xc0, 0x0      // UP1 = use_smem_pin
    UPLOP3.LUT UP3, UPT, UP1, UP4, UPT, 0xc0, 0x0       // UP3 = smem_pin_hit
    BRA.U UP3, f8_w07_load_smem_pin
    UISETP.GE.U32.AND UP3, UPT, UR29, 0x16, UPT
    UISETP.LT.U32.AND UP3, UPT, UR29, 0x18, UP3
    UPLOP3.LUT UP3, UPT, UP3, !UP2, UPT, 0xc0, 0x0      // UP3 = use_rf_pin
    UPLOP3.LUT UP2, UPT, UP3, UP4, UPT, 0xc0, 0x0       // UP2 = rf_pin_hit
    BRA.U UP2, f8_w07_load_rf_pin
    // Global F8C12 load: Block 0 -> W2, Blocks 1+2 -> W4, StageWarpMeta -> W3 (36 regs R32..R67).
    MOV R22, UR55
    MOV R24, UR55
    MOV R30, UR55
    IMAD.WIDE.U32 R22, R22, 0x4800, R12                 // R22:23 = w_own + lane128*32 + stage_idx*0x4800
    IMAD.WIDE.U32 R24, R24, 0x4800, R14                 // R24:25 = w_own + lane128*16 + stage_idx*0x4800
    IMAD.WIDE.U32 R30, R30, 0x20, R18                   // R30:31 = &em_own[stage_idx][q]
    // EFL2 for step-0 fill of pinned stages (pin_idx < 24); ELL2 for unpinned (pin_idx >= 24) or ablation!
    UPLOP3.LUT UP2, UPT, UP0, UP1, UP3, 0xfe, 0x0       // UP2 = any_pin_fill (step 0)
    BRA.U !UP2, f8_w07_ldg_evict_last
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R36, R32, desc[UR44][R22.64] {S4 W2 R- B0,1,2,3,4,5}
    LDG.E.128.CONSTANT R56, desc[UR44][R24.64+0x1000] {S4 W2 R- B-}
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R44, R40, desc[UR44][R22.64+0x1800] {S4 W4 R- B-}
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R52, R48, desc[UR44][R22.64+0x3000] {S4 W4 R- B-}
    LDG.E.128.CONSTANT R60, desc[UR44][R24.64+0x2800] {S4 W4 R- B-}
    LDG.E.128.CONSTANT R64, desc[UR44][R24.64+0x4000] {S4 W4 R- B-}
    LDG.E.64.CONSTANT R26, desc[UR44][R30.64] {S1 W3 R- B-}  // meta (EFL2 so pinned meta won't pollute L2!)
    BRA.U f8_w07_ldg_done
    f8_w07_ldg_evict_last:
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R36, R32, desc[UR42][R22.64] {S4 W2 R- B0,1,2,3,4,5}
    LDG.E.128.CONSTANT R56, desc[UR42][R24.64+0x1000] {S4 W2 R- B-}
    LDG.E.64.CONSTANT R26, desc[UR42][R30.64] {S4 W3 R- B-}  // meta early right after Block 0!
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R44, R40, desc[UR42][R22.64+0x1800] {S4 W4 R- B-}
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R52, R48, desc[UR42][R22.64+0x3000] {S4 W4 R- B-}
    LDG.E.128.CONSTANT R60, desc[UR42][R24.64+0x2800] {S4 W4 R- B-}
    LDG.E.128.CONSTANT R64, desc[UR42][R24.64+0x4000] {S1 W4 R- B-}
    BRA.U f8_w07_unpack_prep
    f8_w07_ldg_done:
    // Step 0 fill: Tier 1 (TMEM + pin_meta), Tier 2 (SMEM + pin_meta), Tier 3 (RF + UR21:22)
    BRA.U !UP0, f8_w07_chk_smem_fill
    UIMAD UR37, UR29, 0x20, UR16
    UIMAD UR38, UR29, 0x24, URZ
    ULEA UR37, UR18, UR37, 0x3                          // UR37 = &pin_meta[pin_idx][q] (+0x1140)
    UIADD3 UR38, UPT, UPT, UR38, 0x70, URZ              // 112 + pin_idx * 36
    @P4 STS.64 [UR37+0x1140], R26 {S2 W- R5 B3}
    STTM.x32 tmem[UR38], R32 {S2 W- R5 B2,4}
    STTM.x4  tmem[UR38+0x20], R64 {S1 W- R5 B-}
    BRA.U f8_w07_unpack_prep
    f8_w07_chk_smem_fill:
    BRA.U !UP1, f8_w07_chk_rf_fill
    UIMAD UR37, UR29, 0x20, UR16
    ULEA UR37, UR18, UR37, 0x3                          // UR37 = &pin_meta[pin_idx][q] (+0x1140)
    UIADD3 UR38, UPT, UPT, UR29, -0xb, URZ
    UIMAD UR38, UR38, 0x4800, UR16
    UIADD3 UR38, UPT, UPT, UR38, 0x6800, URZ            // &smem_pin[pin_idx - 11]
    @P4 STS.64 [UR37+0x1140], R26 {S2 W- R5 B3}
    STS.128 [R20+UR38], R32 {S4 W- R5 B2,4}
    STS.128 [R20+UR38+0x0800], R36 {S4 W- R5 B-}
    STS.128 [R20+UR38+0x1000], R40 {S4 W- R5 B-}
    STS.128 [R20+UR38+0x1800], R44 {S4 W- R5 B-}
    STS.128 [R20+UR38+0x2000], R48 {S4 W- R5 B-}
    STS.128 [R20+UR38+0x2800], R52 {S4 W- R5 B-}
    STS.128 [R20+UR38+0x3000], R56 {S4 W- R5 B-}
    STS.128 [R20+UR38+0x3800], R60 {S4 W- R5 B-}
    STS.128 [R20+UR38+0x4000], R64 {S1 W- R5 B-}
    BRA.U f8_w07_unpack_prep
    f8_w07_chk_rf_fill:
    BRA.U !UP3, f8_w07_unpack_prep
    // Cache RF-tier StageWarpMeta in UR21:22 (unused across W0..7 + MHA!), then copy R32..R67 -> RF_PIN.
    @P4 R2UR UR21, R26 {S2 W- R- B3}
    @P4 R2UR UR22, R27
    MOV R120, R32 {S1 W- R- B2,4}
    MOV R121, R33
    MOV R2, R34
    MOV R3, R35
    MOV R4, R36
    MOV R5, R37
    MOV R6, R38
    MOV R7, R39
    MOV R8, R40
    MOV R9, R41
    MOV R10, R42
    MOV R11, R43
    MOV R96, R44
    MOV R97, R45
    MOV R98, R46
    MOV R99, R47
    MOV R100, R48
    MOV R101, R49
    MOV R102, R50
    MOV R103, R51
    MOV R104, R52
    MOV R105, R53
    MOV R106, R54
    MOV R107, R55
    MOV R108, R56
    MOV R109, R57
    MOV R110, R58
    MOV R111, R59
    MOV R112, R60
    MOV R113, R61
    MOV R114, R62
    MOV R115, R63
    MOV R116, R64
    MOV R117, R65
    MOV R118, R66
    MOV R119, R67
    BRA.U f8_w07_unpack_prep

    f8_w07_load_tmem_pin:
    // Step >= 1 Tier 1 hit: cached pin_meta (W3) + packed F8C12 from TMEM[112 + pin_idx*36] -> ZERO L2/DRAM!
    UIMAD UR37, UR29, 0x20, UR16
    UIMAD UR38, UR29, 0x24, URZ
    ULEA UR37, UR18, UR37, 0x3
    UIADD3 UR38, UPT, UPT, UR38, 0x70, URZ
    LDS.64 R26, [UR37+0x1140] {S2 W3 R- B0,1,2,4,5}
    LDTM.x32 R32, tmem[UR38] {S2 W2 R- B-}
    LDTM.x4  R64, tmem[UR38+0x20] {S1 W4 R- B-}
    BRA.U f8_w07_unpack_prep

    f8_w07_load_smem_pin:
    // Step >= 1 Tier 2 hit: cached pin_meta (W3) + Block 0 (W2) + Blocks 1+2 (W4) LDS.128 -> ZERO L2/DRAM!
    UIMAD UR37, UR29, 0x20, UR16
    ULEA UR37, UR18, UR37, 0x3
    UIADD3 UR38, UPT, UPT, UR29, -0xb, URZ
    UIMAD UR38, UR38, 0x4800, UR16
    UIADD3 UR38, UPT, UPT, UR38, 0x6800, URZ            // &smem_pin[pin_idx - 11]
    LDS.64 R26, [UR37+0x1140] {S2 W3 R- B0,1,2,4,5}
    LDS.128 R32, [R20+UR38] {S2 W2 R- B-}
    LDS.128 R36, [R20+UR38+0x0800] {S2 W2 R- B-}
    LDS.128 R56, [R20+UR38+0x3000] {S2 W2 R- B-}
    LDS.128 R40, [R20+UR38+0x1000] {S2 W4 R- B-}
    LDS.128 R44, [R20+UR38+0x1800] {S2 W4 R- B-}
    LDS.128 R60, [R20+UR38+0x3800] {S2 W4 R- B-}
    LDS.128 R48, [R20+UR38+0x2000] {S2 W4 R- B-}
    LDS.128 R52, [R20+UR38+0x2800] {S2 W4 R- B-}
    LDS.128 R64, [R20+UR38+0x4000] {S1 W4 R- B-}
    BRA.U f8_w07_unpack_prep

    f8_w07_load_rf_pin:
    // Step >= 1 Tier 3 hit: 0-cycle meta from UR21:22 + 36x MOV from RF_PIN -> ZERO TMEM/SMEM/L2/DRAM!
    MOV R26, UR21 {S1 W- R- B0,1,2,4,5}
    MOV R27, UR22
    MOV R32, R120
    MOV R33, R121
    MOV R34, R2
    MOV R35, R3
    MOV R36, R4
    MOV R37, R5
    MOV R38, R6
    MOV R39, R7
    MOV R40, R8
    MOV R41, R9
    MOV R42, R10
    MOV R43, R11
    MOV R44, R96
    MOV R45, R97
    MOV R46, R98
    MOV R47, R99
    MOV R48, R100
    MOV R49, R101
    MOV R50, R102
    MOV R51, R103
    MOV R52, R104
    MOV R53, R105
    MOV R54, R106
    MOV R55, R107
    MOV R56, R108
    MOV R57, R109
    MOV R58, R110
    MOV R59, R111
    MOV R60, R112
    MOV R61, R113
    MOV R62, R114
    MOV R63, R115
    MOV R64, R116
    MOV R65, R117
    MOV R66, R118
    MOV R67, R119

    f8_w07_unpack_prep:
    // Drain B3 (meta from SMEM/L2/UR), unpack {esc_off, hb4, esc_cnt}, prefetch cold escapes on W1!
    @P4 R2UR UR35, R26 {S2 W- R- B1,3}                  // UR35 = warp_esc_off (drain B1)
    LOP3.LUT R79, R27.reuse, 0xffffff, RZ, 0xc0, !PT    // esc_cnt
    PRMT R70, R27.reuse, 0x3333, RZ                     // R70 = even hb4
    PRMT R69, R27, 0x3333, RZ                           // R69 = odd  hb4
    R2UR UR36, R79                                      // UR36 = esc_cnt
    IADD3 R30, R17.reuse, UR35, RZ
    UISETP.NE.U32.AND UP3, UPT, UR36, URZ, UPT          // UP3 = (esc_cnt != 0)
    ISETP.LT.U32.AND P0, PT, R17, UR36, PT              // P0 = (lane < esc_cnt)
    IMAD.WIDE.U32 R30, R30, 0x4, R122                   // &esc_pool_own[esc_off + lane]
    @P0 LDG.E R28, desc[UR42][R30.64] {S1 W1 R- B-}     // Prefetch escape batch (W1) during unpack!
    // Unpack Block 0 (low=R32..39, nib=R56..59 -> R80..95; dual-pipe interleaved!).
    LOP3.LUT R71, R56, 0x87878787, RZ, 0xc0, !PT {S1 Y W- R- B2}  // wait Block 0 (W2)
    LOP3.LUT R72, R57, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    LOP3.LUT R73, R58, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    LOP3.LUT R74, R59, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    SHF.R.W.U32 R56, R56, 0x4, R56 {S1 Y W- R- B5}          // drain step-0 STS/STTM R5 (0 cy on step >= 1)
    IMAD.IADD R71, R70, 0x1, R71 {S1 Y}
    SHF.R.W.U32 R57, R57, 0x4, R57 {S1 Y}
    IMAD.IADD R72, R70, 0x1, R72 {S1 Y}
    SHF.R.W.U32 R58, R58, 0x4, R58 {S1 Y}
    IMAD.IADD R73, R70, 0x1, R73 {S1 Y}
    LOP3.LUT R75, R56, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    IMAD.IADD R74, R70, 0x1, R74 {S1 Y}
    SHF.R.W.U32 R59, R59, 0x4, R59 {S2 Y}
    LOP3.LUT R76, R57, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    LOP3.LUT R77, R58, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    LOP3.LUT R78, R59, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    // Interleave HI IMAD.IADD & a_empty phase prep inside LO PRMTs (wait B0 from prev STTM on PRMT R80!).
    PRMT R80, R32, 0x5140, R71 {S1 Y W- R- B0}
    IMAD.IADD R75, R69, 0x1, R75 {S1 Y}
    PRMT R81, R32, 0x7362, R71 {S1 Y}
    PRMT R82, R33, 0x5140, R72 {S1 Y}
    IMAD.IADD R76, R69, 0x1, R76 {S1 Y}
    PRMT R83, R33, 0x7362, R72 {S1 Y}
    USHF.L.U32 UR39, UR26, 0x1f, URZ {S1 Y}
    PRMT R88, R36, 0x5140, R73 {S1 Y}
    IMAD.IADD R77, R69, 0x1, R77 {S1 Y}
    PRMT R89, R36, 0x7362, R73 {S1 Y}
    UIADD3 UR26, UPT, UPT, UR26, 0x1, URZ {S1 Y}            // ++my_a_lap
    PRMT R90, R37, 0x5140, R74 {S1 Y}
    IMAD.IADD R78, R69, 0x1, R78 {S1 Y}
    PRMT R91, R37, 0x7362, R74 {S1 Y}
    MOV R79, UR39 {S1 Y}                                    // hoist a_empty phase -> 0 stall before TRYWAIT!
    PRMT R84, R34, 0x5140, R75 {S1 Y}
    PRMT R85, R34, 0x7362, R75 {S1 Y}
    PRMT R86, R35, 0x5140, R76 {S1 Y}
    PRMT R87, R35, 0x7362, R76 {S1 Y}
    PRMT R92, R38, 0x5140, R77 {S1 Y}
    PRMT R93, R38, 0x7362, R77 {S1 Y}
    PRMT R94, R39, 0x5140, R78 {S1 Y}
    PRMT R95, R39, 0x7362, R78 {S7 Y}
    // Wait a_empty[my_set] right before STTM.x16 Block 0!
    f8_w07_wait_ae:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P1, [UR34+0x10], R79 // a_empty[my_set] (+0x10)
    @!P1 BRA.U.ANY f8_w07_wait_ae
    STTM.x16 tmem[UR54], R80 {S1 W- R0 B-}
    // Unpack Block 1 (low=R40..47, nib=R60..63 -> R80..95; wait B4 for W4, wait B0 on PRMT R80!).
    LOP3.LUT R71, R60, 0x87878787, RZ, 0xc0, !PT {S1 Y W- R- B4}
    LOP3.LUT R72, R61, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    LOP3.LUT R73, R62, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    LOP3.LUT R74, R63, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    SHF.R.W.U32 R60, R60, 0x4, R60 {S1 Y}
    IMAD.IADD R71, R70, 0x1, R71 {S1 Y}
    SHF.R.W.U32 R61, R61, 0x4, R61 {S1 Y}
    IMAD.IADD R72, R70, 0x1, R72 {S1 Y}
    SHF.R.W.U32 R62, R62, 0x4, R62 {S1 Y}
    IMAD.IADD R73, R70, 0x1, R73 {S1 Y}
    LOP3.LUT R75, R60, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    IMAD.IADD R74, R70, 0x1, R74 {S1 Y}
    SHF.R.W.U32 R63, R63, 0x4, R63 {S2 Y}
    LOP3.LUT R76, R61, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    LOP3.LUT R77, R62, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    LOP3.LUT R78, R63, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    PRMT R80, R40, 0x5140, R71 {S1 Y W- R- B0}
    IMAD.IADD R75, R69, 0x1, R75 {S1 Y}
    PRMT R81, R40, 0x7362, R71 {S1 Y}
    PRMT R82, R41, 0x5140, R72 {S1 Y}
    IMAD.IADD R76, R69, 0x1, R76 {S1 Y}
    PRMT R83, R41, 0x7362, R72 {S1 Y}
    PRMT R88, R44, 0x5140, R73 {S1 Y}
    IMAD.IADD R77, R69, 0x1, R77 {S1 Y}
    PRMT R89, R44, 0x7362, R73 {S1 Y}
    PRMT R90, R45, 0x5140, R74 {S1 Y}
    IMAD.IADD R78, R69, 0x1, R78 {S1 Y}
    PRMT R91, R45, 0x7362, R74 {S1 Y}
    PRMT R84, R42, 0x5140, R75 {S1 Y}
    PRMT R85, R42, 0x7362, R75 {S1 Y}
    PRMT R86, R43, 0x5140, R76 {S1 Y}
    PRMT R87, R43, 0x7362, R76 {S1 Y}
    PRMT R92, R46, 0x5140, R77 {S1 Y}
    PRMT R93, R46, 0x7362, R77 {S1 Y}
    PRMT R94, R47, 0x5140, R78 {S1 Y}
    PRMT R95, R47, 0x7362, R78 {S5 Y}
    STTM.x16 tmem[UR54+0x10], R80 {S1 W- R0 B-}
    // Unpack Block 2 (low=R48..55, nib=R64..67 -> R80..95; B4 already drained, wait B0 on PRMT R80!).
    LOP3.LUT R71, R64, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    LOP3.LUT R72, R65, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    LOP3.LUT R73, R66, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    LOP3.LUT R74, R67, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    SHF.R.W.U32 R64, R64, 0x4, R64 {S1 Y}
    IMAD.IADD R71, R70, 0x1, R71 {S1 Y}
    SHF.R.W.U32 R65, R65, 0x4, R65 {S1 Y}
    IMAD.IADD R72, R70, 0x1, R72 {S1 Y}
    SHF.R.W.U32 R66, R66, 0x4, R66 {S1 Y}
    IMAD.IADD R73, R70, 0x1, R73 {S1 Y}
    LOP3.LUT R75, R64, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    IMAD.IADD R74, R70, 0x1, R74 {S1 Y}
    SHF.R.W.U32 R67, R67, 0x4, R67 {S2 Y}
    LOP3.LUT R76, R65, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    LOP3.LUT R77, R66, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    LOP3.LUT R78, R67, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    PRMT R80, R48, 0x5140, R71 {S1 Y W- R- B0}
    IMAD.IADD R75, R69, 0x1, R75 {S1 Y}
    PRMT R81, R48, 0x7362, R71 {S1 Y}
    PRMT R82, R49, 0x5140, R72 {S1 Y}
    IMAD.IADD R76, R69, 0x1, R76 {S1 Y}
    PRMT R83, R49, 0x7362, R72 {S1 Y}
    PRMT R88, R52, 0x5140, R73 {S1 Y}
    IMAD.IADD R77, R69, 0x1, R77 {S1 Y}
    PRMT R89, R52, 0x7362, R73 {S1 Y}
    PRMT R90, R53, 0x5140, R74 {S1 Y}
    IMAD.IADD R78, R69, 0x1, R78 {S1 Y}
    PRMT R91, R53, 0x7362, R74 {S1 Y}
    PRMT R84, R50, 0x5140, R75 {S1 Y}
    PRMT R85, R50, 0x7362, R75 {S1 Y}
    PRMT R86, R51, 0x5140, R76 {S1 Y}
    PRMT R87, R51, 0x7362, R76 {S1 Y}
    PRMT R92, R54, 0x5140, R77 {S1 Y}
    PRMT R93, R54, 0x7362, R77 {S1 Y}
    PRMT R94, R55, 0x5140, R78 {S1 Y}
    PRMT R95, R55, 0x7362, R78 {S5 Y}
    STTM.x16 tmem[UR54+0x20], R80 {S1 W- R0 B-}
    BRA.U UP3, f8_w07_patch_escapes_cold
    FENCE.VIEW.ASYNC.T {S2 W5 R- B-}
    f8_w07_signal_af:
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR34], RZ {S1 W- R0 B5}
    f8_w07_next_stage:
    UIADD3 UR27, UPT, UPT, UR27, 0x1, URZ               // ++ord (BOTH layers & LM!)
    UIADD3 UR55, UPT, UPT, UR55, UR60, URZ              // stage_idx += (LM ? die_sms : 1)
    UIADD3 UR31, UPT, UPT, UR31, -0x1, URZ
    UISETP.NE.U32.AND UP0, UPT, UR31, URZ, UPT
    BRA.U UP0, f8_w07_stage_loop
    BRA.U f8_tq_dequeue

    // ---- W0..7 Cold Direct-TMEM Lossless Escape Patcher (ZERO skipped escapes; preserves RF_PIN & UP4!) ----
    f8_w07_patch_escapes_cold:
    FENCE.VIEW.ASYNC.T {S2 W5 R- B-}
    @P4 R2UR UR38, R28 {S13 Y W- R- B1}                 // e==0: broadcast lane 0 esc[0] (wait W1!)
    ULOP3.LUT UP0, URZ, UR38, 0x1, URZ, 0xc0, !UPT      // is_hi16 = k12 & 1
    USHF.R.U32.HI UR40, URZ, 0x4, UR38
    ULOP3.LUT UR40, UR40, 0x3c, URZ, 0xc0, !UPT
    USHF.R.U32.HI UR41, URZ, 0x1, UR38
    ULOP3.LUT UR33, UR41, 0x3, URZ, 0xc0, !UPT
    ULOP3.LUT UR40, UR40, UR33, URZ, 0xfc, !UPT         // tmem_col in 0..47
    UIADD3 UR40, UPT, UPT, UR40, UR54, URZ              // a_col + tmem_col
    ULOP3.LUT UR41, UR41, 0x1c, URZ, 0xc0, !UPT
    USHF.R.U32.HI UR33, URZ, 0xc, UR38
    ULOP3.LUT UR33, UR33, 0x3, URZ, 0xc0, !UPT
    ULOP3.LUT UR41, UR41, UR33, URZ, 0xfc, !UPT         // target_lane in 0..31
    ISETP.EQ.U32.AND P0, PT, R17, UR41, PT
    USHF.R.U32.HI UR33, URZ, 0x10, UR38
    MOV R76, UR33
    UMOV UR33, 0x3254
    @UP0 UMOV UR33, 0x5410
    LDTM R75, tmem[UR40] {S1 W2 R- B5}
    UISETP.EQ.U32.AND UP0, UPT, UR36, 0x1, UPT
    @P0 PRMT R75, R75, UR33, R76 {S5 W- R- B2}
    STTM tmem[UR40], R75 {S2 W- R2 B-}
    FENCE.VIEW.ASYNC.T {S3 W5 R- B2}
    BRA.U UP0, f8_w07_signal_af
    UMOV UR37, 0x1
    f8_w07_esc_batch_setup:
    SHF.R.U32.HI R77, RZ, 0x4, R28.reuse {S2 W- R- B1}
    SHF.R.U32.HI R73, RZ, 0x1, R28.reuse
    SHF.R.U32.HI R74, RZ, 0x6, R28.reuse
    SHF.L.U32    R75, R28.reuse, 0xb, RZ
    LOP3.LUT     R77, R77, 0x3c, RZ, 0xc0, !PT
    LOP3.LUT     R76, R73.reuse, 0x3, RZ, 0xc0, !PT
    LOP3.LUT     R73, R73, 0x1c, RZ, 0xc0, !PT
    LOP3.LUT     R74, R74, 0xc0, RZ, 0xc0, !PT
    LOP3.LUT     R75, R75, 0x800, RZ, 0xc0, !PT
    LOP3.LUT     R77, R77, R76, R75, 0xfe, !PT
    SHF.L.U32    R73, R73, 0x6, RZ
    LOP3.LUT     R28, R28, 0xffff0000, RZ, 0xc0, !PT
    LOP3.LUT     R73, R73, R74, R77, 0xfe, !PT
    LOP3.LUT     R28, R28, R73, RZ, 0xfc, !PT
    UIADD3 UR53, UPT, UPT, UR36, URZ, URZ
    UISETP.GT.U32.AND UP0, UPT, UR53, 0x20, UPT
    @UP0 UMOV UR53, 0x20
    UMOV UR48, URZ                                      // dirty_col_lo
    UMOV UR49, URZ                                      // dirty_col_hi
    MOV R73, UR37
    SHFL.IDX PT, R74, R28, R73, 0x1f {S2 W1 R- B-}
    R2UR UR38, R74 {S13 Y W- R- B1}

    f8_w07_esc_inner_loop:
    UIADD3 UR37, UPT, UPT, UR37, 0x1, URZ
    UISETP.LT.U32.AND UP5, UPT, UR37, UR53, UPT
    ULOP3.LUT UR40, UR38, 0x3f, URZ, 0xc0, !UPT
    USHF.R.U32.HI UR41, URZ, 0x6, UR38
    ULOP3.LUT UR41, UR41, 0x1f, URZ, 0xc0, !UPT
    ULOP3.LUT UP0, URZ, UR38, 0x800, URZ, 0xc0, !UPT
    USHF.R.U32.HI UR33, URZ, 0x10, UR38
    MOV R73, UR37
    UISETP.GE.U32.AND UP1, UPT, UR40, 0x20, UPT
    UBMSK.W UR39, UR40, 0x1
    USEL UR50, UR49, UR48, UP1
    ULOP3.LUT UP6, URZ, UR50, UR39, URZ, 0xc0, !UPT
    UIADD3 UR40, UPT, UPT, UR40, UR54, URZ
    ISETP.EQ.U32.AND P0, PT, R17, UR41, PT
    MOV R76, UR33
    UMOV UR33, 0x3254
    @UP0 UMOV UR33, 0x5410
    SHFL.IDX PT, R74, R28, R73, 0x1f {S2 W1 R- B-}
    BRA.U !UP6, f8_w07_esc_no_fence
    FENCE.VIEW.ASYNC.T {S2 W5 R- B-}
    UMOV UR48, URZ
    UMOV UR49, URZ
    f8_w07_esc_no_fence:
    LDTM R75, tmem[UR40] {S1 W2 R- B2,5}
    @!UP1 ULOP3.LUT UR48, UR48, UR39, URZ, 0xfc, !UPT
    @UP1  ULOP3.LUT UR49, UR49, UR39, URZ, 0xfc, !UPT
    R2UR UR38, R74 {S2 W- R- B1}
    @P0 PRMT R75, R75, UR33, R76 {S5 W- R- B2}
    STTM tmem[UR40], R75 {S1 W- R2 B-}
    BRA.U UP5, f8_w07_esc_inner_loop
    FENCE.VIEW.ASYNC.T {S2 W5 R- B2}
    UISETP.LE.U32.AND UP0, UPT, UR36, 0x20, UPT
    BRA.U UP0, f8_w07_signal_af
    UIADD3 UR36, UPT, UPT, UR36, -0x20, URZ
    UIADD3 UR35, UPT, UPT, UR35, 0x20, URZ
    IADD3 R30, R17.reuse, UR35, RZ
    ISETP.LT.U32.AND P0, PT, R17, UR36, PT
    IMAD.WIDE.U32 R30, R30, 0x4, R122
    @P0 LDG.E R28, desc[UR42][R30.64] {S1 W1 R- B-}
    UMOV UR37, URZ
    BRA.U f8_w07_esc_batch_setup

    f8_w07_step_end:
    // Step 0 barrier ensures smem_pin[0..10] written by W0..3 & W4..7 are visible to both warp-sets!
    UISETP.EQ.U32.AND UP0, UPT, UR52, URZ, UPT
    BRA.U !UP0, f8_w07_step_end_done
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x168], RZ  // w07_bar (mbar 45, exp=8)
    f8_w07_se_bar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x168], RZ
    @!P0 BRA.U.ANY f8_w07_se_bar
    f8_w07_step_end_done:
    UMOV UR27, URZ                                      // Reset ord = 0 for next step!
    BRA.U f8_tq_dequeue

    f8_w07_check_attn12:
    LDCU UR35, c[0x0][0x3f4]                            // pos
    UIADD3 UR35, UPT, UPT, UR35, UR52, URZ              // cur_pos = pos + step
    UISETP.GE.U32.AND UP0, UPT, UR35, 0x80, UPT         // cur_pos >= 128 -> 12w MHA!
    BRA.U !UP0, f8_tq_dequeue
    MOV R24, UR26
    MOV R25, UR27
    ULEA UR36, UR17, UR16, 0x4                          // &w07_save[warp] (+0x270, 16B stride)
    @P4 STS.64 [UR36+0x270], R24                        // Save {my_a_lap, ord}
    BRA.U f8_mha_4w

    // =================================================================================================================
    // ENGINE 2: [W12] tcgen05 Tensor Core Engine (6 full waves, 2-slot A via owner_set=pin_idx&1, 1-slot D at tmem[96])
    //   Persistent URs: UR14=act_seen_mask (7b), UR15=lm_seen_step, UR20=a_lap0, UR23=a_lap1, UR21=ord, UR22=d_idx,
    //                   UR25=act_seen_epoch, UR27=done_epoch, UR28=done_lm_step, UR29=max_free_ep, UR30=max_free_lm,
    //                   UR54:55=idesc, UR57=0
    // =================================================================================================================
    f8_eng_w12:
    LDCU.128 UR40, c[0x3][0x210]
    UMOV UR45, 0x4008
    UMOV UR47, 0x4008
    LDCU.64 UR54, c[0x3][0x200]                         // {0, 0x08020490}
    USHF.R.U32.HI UR12, URZ, 0x4, UR16
    UIADD3 UR12, UPT, UPT, UR12, 0x80000, URZ           // SMEM gdesc lo base
    UMOV UR57, URZ
    UMOV UR14, URZ
    UMOV UR15, -0x1
    UMOV UR20, URZ                                      // a_lap0 = 0
    UMOV UR23, URZ                                      // a_lap1 = 0
    UMOV UR21, URZ                                      // ord = 0
    UMOV UR22, URZ                                      // d_idx = 0 (1-slot D!)
    UMOV UR25, -0x1
    UMOV UR27, -0x1
    UMOV UR28, -0x1
    UIMAD UR29, UR4, UR0, -0x2
    UIADD3 UR30, UPT, UPT, UR0, -0x2, URZ
    BRA.U f8_tq_dequeue

    f8_w12_dispatch:
    UMOV UR32, UR47
    UMOV UR47, 0x4008
    LDCU.64 UR54, c[0x3][0x200]                         // Restore idesc
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x1, UPT
    BRA.U UP0, f8_tq_dequeue
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x7, UPT
    UISETP.EQ.U32.AND UP1, UPT, UR32, 0x6, UPT
    UPLOP3.LUT UP2, UPT, UP0, UP1, UPT, 0xfc, 0x0
    UISETP.EQ.U32.AND UP3, UPT, UR32, 0x5, UPT
    UIMAD UR34, UR52, UR4, UR48
    UMOV UR35, UR52
    @UP2 UIADD3 UR35, UPT, UPT, UR52, 0x1, URZ
    UIMAD UR38, UR35, UR4, URZ
    @UP2 UMOV UR34, UR38
    f8_w12_free_layer_loop:
    UIADD3 UR36, UPT, UPT, UR27, 0x1, URZ
    UISETP.LT.AND UP4, UPT, UR36, UR34, UPT
    UISETP.LT.AND UP4, UPT, UR36, UR29, UP4
    @UP4 UMOV UR27, UR36
    @UP4 ULOP3.LUT UR56, UR36, 0x1, URZ, 0xc0, !UPT
    @UP4 ULEA UR56, UR56, UR16, 0x3
    @UP4 UIADD3 UR56, UPT, UPT, UR56, 0x098, URZ
    @UP4 UTCBAR [UR56], URZ
    BRA.U UP4, f8_w12_free_layer_loop
    f8_w12_free_lm_loop:
    UIADD3 UR36, UPT, UPT, UR28, 0x1, URZ
    UISETP.LT.AND UP4, UPT, UR36, UR35, UPT
    UISETP.LT.AND UP4, UPT, UR36, UR30, UP4
    @UP4 UMOV UR28, UR36
    @UP4 ULOP3.LUT UR56, UR36, 0x1, URZ, 0xc0, !UPT
    @UP4 ULEA UR56, UR56, UR16, 0x3
    @UP4 UIADD3 UR56, UPT, UPT, UR56, 0x0a8, URZ
    @UP4 UTCBAR [UR56], URZ
    BRA.U UP4, f8_w12_free_lm_loop
    BRA.U UP0, f8_teardown
    @UP1 UMOV UR21, URZ                                 // STEP_END: reset ord = 0!
    BRA.U UP1, f8_tq_dequeue
    UISETP.NE.U32.AND UP4, UPT, UR34, UR25, !UP3
    @UP4 UMOV UR25, UR34
    @UP4 UMOV UR14, URZ
    UMOV UR13, URZ
    UISETP.EQ.U32.AND UP4, UPT, UR52, UR15, UP3
    @UP4 UMOV UR13, 0x1
    UISETP.NE.U32.AND UP4, UPT, UR52, UR15, UP3
    @UP4 UMOV UR15, UR52
    UMOV UR60, URZ
    UMOV UR61, URZ
    UISETP.EQ.U32.AND UP4, UPT, UR32, 0x2, UPT
    @UP4 UMOV UR60, 0x1
    UISETP.EQ.U32.AND UP4, UPT, UR32, 0x3, UPT
    @UP4 UMOV UR60, 0x2
    UISETP.EQ.U32.AND UP4, UPT, UR32, 0x4, UPT
    @UP4 UMOV UR60, 0x3
    @UP4 UMOV UR61, 0x3
    ULOP3.LUT UR36, UR34, 0x1, URZ, 0xc0, !UPT
    USHF.R.U32.HI UR37, URZ, 0x1, UR34
    UIMAD UR35, UR36, 0x38, UR16
    UIADD3 UR35, UPT, UPT, UR35, 0x0c8, URZ             // &act_full[b_layer][0]
    UIMAD UR38, UR36, 0x2a0, URZ
    UIADD3 UR38, UPT, UPT, UR38, 0x140, URZ             // layer_act[b] desc_off (0x1400 >> 4)
    @UP3 ULOP3.LUT UR36, UR52, 0x1, URZ, 0xc0, !UPT
    @UP3 USHF.R.U32.HI UR37, URZ, 0x1, UR52
    @UP3 ULEA UR35, UR36, UR16, 0x3
    @UP3 UIADD3 UR35, UPT, UPT, UR35, 0x0b8, URZ        // &lm_act_full[b_lm]
    UIMAD UR39, UR36, 0x60, URZ
    UIADD3 UR39, UPT, UPT, UR39, 0x048, URZ
    @UP3 UMOV UR38, UR39                                // lm_act[b_lm] desc_off (0x0480 >> 4)
    USHF.L.U32 UR37, UR37, 0x1f, URZ
    UIADD3 UR38, UPT, UPT, UR38, UR12, URZ
    MOV R33, UR37
    UMOV UR31, UR50
    UMOV UR39, URZ

    f8_w12_stage_loop:
    UIADD3 UR53, UPT, UPT, UR60, UR39, URZ
    USHF.L.U32 UR36, UR53, 0x2, URZ
    LDCU UR36, c[0x3][UR36+0x270]
    @UP3 UMOV UR36, URZ
    UIADD3 UR40, UPT, UPT, UR38, UR36, URZ
    UIADD3 UR42, UPT, UPT, UR40, 0x10, URZ
    UIADD3 UR44, UPT, UPT, UR40, 0x20, URZ
    UIADD3 UR46, UPT, UPT, UR40, 0x30, URZ
    // 1-slot D at tmem[96] (+0x20 d_full, +0x30 d_empty)
    UMOV UR52, 0x60
    UIADD3 UR33, UPT, UPT, UR16, 0x0, URZ
    USHF.L.U32 UR37, UR22, 0x1f, URZ
    MOV R32, UR37                                       // d_empty[0] phase
    // Dynamic a_slot = pin_idx & 1 (matches W0..7 owner_set!)
    UISETP.NE.U32.AND UP4, UPT, UR24, URZ, UPT
    UIADD3 UR26, UPT, UPT, UR7, -UR21, URZ
    @!UP4 UMOV UR26, UR21                               // pin_idx
    ULOP3.LUT UR36, UR26, 0x1, URZ, 0xc0, !UPT          // a_slot = pin_idx & 1
    UISETP.EQ.U32.AND UP5, UPT, UR36, URZ, UPT          // a_slot == 0?
    USEL UR37, UR20, UR23, UP5                          // a_lap = a_slot==0 ? UR20 : UR23
    UIMAD UR48, UR36, 0x30, URZ                         // a_col = a_slot * 48
    ULEA UR56, UR36, UR16, 0x3                          // &a_full[a_slot] (+0x00)
    USHF.L.U32 UR37, UR37, 0x1f, URZ
    MOV R34, UR37                                       // a_full[a_slot] phase
    UISETP.EQ.U32.AND UP4, UPT, UR39, URZ, UPT
    UPLOP3.LUT UP4, UPT, UP4, UP3, UPT, 0xfc, 0x0
    BRA.U !UP4, f8_w12_d_ok
    f8_w12_wait_de:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR33+0x30], R32
    @!P0 BRA.U.ANY f8_w12_wait_de
    f8_w12_d_ok:
    f8_w12_wait_af:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR56], R34
    @!P0 BRA.U.ANY f8_w12_wait_af
    UISETP.NE.U32.AND UP4, UPT, UR13, URZ, UP3
    BRA.U UP4, f8_w12_act_ready
    BRA.U UP3, f8_w12_wait_act_cold
    UBMSK UR37, UR53, 0x1
    ULOP3.LUT UP4, URZ, UR14, UR37, URZ, 0xc0, !UPT
    ULOP3.LUT UR14, UR14, UR37, URZ, 0xfc, !UPT
    BRA.U !UP4, f8_w12_wait_act_cold
    f8_w12_act_ready:
    UISETP.NE.U32.AND UP4, UPT, UR39, URZ, !UP3
    UIADD3 UR49, UPT, UPT, UR48, 0x8, URZ
    UIADD3 UR50, UPT, UPT, UR48, 0x10, URZ
    UIADD3 UR51, UPT, UPT, UR48, 0x18, URZ
    UTCHMMA tmem[UR48], gdesc[UR40], tmem[UR52], tmem[UR54], idesc[UR55], UP4
    UTCHMMA tmem[UR49], gdesc[UR42], tmem[UR52], tmem[UR54], idesc[UR55], UPT
    UTCHMMA tmem[UR50], gdesc[UR44], tmem[UR52], tmem[UR54], idesc[UR55], UPT
    UTCHMMA tmem[UR51], gdesc[UR46], tmem[UR52], tmem[UR54], idesc[UR55], UPT
    UIADD3 UR48, UPT, UPT, UR48, 0x20, URZ
    UIADD3 UR49, UPT, UPT, UR49, 0x20, URZ
    UIADD3 UR40, UPT, UPT, UR40, 0x40, URZ
    UIADD3 UR42, UPT, UPT, UR42, 0x40, URZ
    UTCHMMA tmem[UR48], gdesc[UR40], tmem[UR52], tmem[UR54], idesc[UR55], UPT
    UTCHMMA tmem[UR49], gdesc[UR42], tmem[UR52], tmem[UR54], idesc[UR55], UPT
    UIADD3 UR56, UPT, UPT, UR56, 0x10, URZ              // &a_empty[a_slot]
    UTCBAR [UR56], URZ
    @UP5  UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ         // ++a_lap0
    @!UP5 UIADD3 UR23, UPT, UPT, UR23, 0x1, URZ         // ++a_lap1
    UIADD3 UR21, UPT, UPT, UR21, 0x1, URZ               // ++ord (BOTH layers & LM!)
    UISETP.EQ.U32.AND UP4, UPT, UR39, UR61, UPT
    UPLOP3.LUT UP4, UPT, UP4, UP3, UPT, 0xfc, 0x0
    UIADD3 UR33, UPT, UPT, UR33, 0x20, URZ              // &d_full[0]
    @UP4 UTCBAR [UR33], URZ
    @UP4 UIADD3 UR22, UPT, UPT, UR22, 0x1, URZ          // ++d_idx
    UIADD3 UR39, UPT, UPT, UR39, 0x1, URZ
    UISETP.LT.U32.AND UP4, UPT, UR39, UR31, UPT
    BRA.U UP4, f8_w12_stage_loop
    BRA.U f8_tq_dequeue
    f8_w12_wait_act_cold:
    @!UP3 ULEA UR53, UR53, UR35, 0x3
    @UP3  UMOV UR53, UR35
    f8_w12_wait_act_poll:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR53], R33
    @!P0 BRA.U.ANY f8_w12_wait_act_poll
    @UP3 UMOV UR13, 0x1
    BRA.U f8_w12_act_ready

    // =================================================================================================================
    // ENGINE 3: [W14] Static my_rank 2-Die PP Task Feeder (td.w3 = stage_idx in 0..5026, ZERO tq_take, ZERO ATOMG!)
    // =================================================================================================================
    f8_eng_w14:
    UMOV UR21, URZ                                      // my_lm_cnt
    UMOV UR31, UR25
    f8_w14_lm_cnt:
    UISETP.LT.U32.AND UP0, UPT, UR31, UR5, UPT
    @UP0 UIADD3 UR21, UPT, UPT, UR21, 0x1, URZ
    @UP0 UIADD3 UR31, UPT, UPT, UR31, UR6, URZ
    BRA.U UP0, f8_w14_lm_cnt
    UMOV UR20, URZ
    UMOV UR23, URZ
    UMOV UR32, URZ
    UMOV UR31, UR25
    f8_w14_task_loop:
    UIMAD UR30, UR23, 0x240, URZ                        // local_layer * 576 stages
    UISETP.EQ.U32.AND UP0, UPT, UR32, URZ, UPT
    BRA.U !UP0, f8_w14_chk_attn
    UISETP.LT.U32.AND UP0, UPT, UR31, 0x90, UPT
    BRA.U !UP0, f8_w14_to_attn
    UMOV UR47, URZ
    UIADD3 UR49, UPT, UPT, UR31, 0x10000, URZ
    UMOV UR51, URZ
    UIADD3 UR55, UPT, UPT, UR30, UR31, URZ
    UIADD3 UR31, UPT, UPT, UR31, UR6, URZ
    BRA.U f8_w14_do_push
    f8_w14_to_attn:
    UMOV UR32, 0x1
    f8_w14_chk_attn:
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x1, UPT
    BRA.U !UP0, f8_w14_chk_o
    UMOV UR32, 0x2
    LDCU UR33, c[0x0][0x3f4]                            // pos
    UIADD3 UR33, UPT, UPT, UR33, UR20, URZ              // cur_pos = pos + step
    UMOV UR34, 0x1                                      // n_splits = 1 (cur_pos <= 192)
    UISETP.GT.U32.AND UP0, UPT, UR33, 0xc0, UPT
    @UP0 UMOV UR34, 0x2
    UISETP.GT.U32.AND UP0, UPT, UR33, 0x180, UPT
    @UP0 UMOV UR34, 0x3
    UISETP.GT.U32.AND UP0, UPT, UR33, 0x240, UPT
    @UP0 UMOV UR34, 0x4
    UISETP.GT.U32.AND UP0, UPT, UR33, 0x300, UPT
    @UP0 UMOV UR34, 0x5                                 // max 12*5=60 <= 70 SMs
    UIMAD UR35, UR34, 0xc, URZ
    UISETP.LT.U32.AND UP0, UPT, UR25, UR35, UPT
    BRA.U !UP0, f8_w14_chk_o
    UMOV UR36, URZ                                      // sp = qkv_t0 / 12
    UMOV UR37, UR25                                     // hd = qkv_t0 % 12
    UISETP.GE.U32.AND UP0, UPT, UR37, 0xc, UPT
    @UP0 UIADD3 UR37, UPT, UPT, UR37, -0xc, URZ
    @UP0 UIADD3 UR36, UPT, UPT, UR36, 0x1, URZ
    UISETP.GE.U32.AND UP0, UPT, UR37, 0xc, UPT
    @UP0 UIADD3 UR37, UPT, UPT, UR37, -0xc, URZ
    @UP0 UIADD3 UR36, UPT, UPT, UR36, 0x1, URZ
    UISETP.GE.U32.AND UP0, UPT, UR37, 0xc, UPT
    @UP0 UIADD3 UR37, UPT, UPT, UR37, -0xc, URZ
    @UP0 UIADD3 UR36, UPT, UPT, UR36, 0x1, URZ
    UISETP.GE.U32.AND UP0, UPT, UR37, 0xc, UPT
    @UP0 UIADD3 UR37, UPT, UPT, UR37, -0xc, URZ
    @UP0 UIADD3 UR36, UPT, UPT, UR36, 0x1, URZ
    UMOV UR47, 0x1
    USHF.L.U32 UR49, UR36, 0x10, URZ
    ULOP3.LUT UR49, UR49, UR37, URZ, 0xfc, !UPT         // (sp << 16) | hd
    UMOV UR51, UR34                                     // n_splits
    UMOV UR55, URZ
    BRA.U f8_w14_do_push
    f8_w14_chk_o:
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x2, UPT
    BRA.U !UP0, f8_w14_chk_fc
    UMOV UR32, 0x3
    UMOV UR31, UR25
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x30, UPT
    BRA.U !UP0, f8_w14_chk_fc
    UMOV UR47, 0x2
    UIADD3 UR49, UPT, UPT, UR25, 0x10000, URZ
    UMOV UR51, URZ
    UIADD3 UR55, UPT, UPT, UR30, UR25, URZ
    UIADD3 UR55, UPT, UPT, UR55, 0x90, URZ
    BRA.U f8_w14_do_push
    f8_w14_chk_fc:
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x3, UPT
    BRA.U !UP0, f8_w14_chk_down
    UISETP.LT.U32.AND UP0, UPT, UR31, 0xc0, UPT
    BRA.U !UP0, f8_w14_to_down
    UMOV UR47, 0x3
    UIADD3 UR49, UPT, UPT, UR31, 0x10000, URZ
    UMOV UR51, URZ
    UIADD3 UR55, UPT, UPT, UR30, UR31, URZ
    UIADD3 UR55, UPT, UPT, UR55, 0xc0, URZ
    UIADD3 UR31, UPT, UPT, UR31, UR6, URZ
    BRA.U f8_w14_do_push
    f8_w14_to_down:
    UMOV UR32, 0x4
    f8_w14_chk_down:
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x4, UPT
    BRA.U !UP0, f8_w14_chk_lm
    UMOV UR34, UR23
    UIMAD UR33, UR23, 0x240, URZ
    UIADD3 UR23, UPT, UPT, UR23, 0x1, URZ
    UISETP.LT.U32.AND UP1, UPT, UR23, UR4, UPT
    @UP1  UMOV UR32, URZ
    @!UP1 UMOV UR32, 0x5
    UMOV UR31, UR25
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x30, UPT
    BRA.U !UP0, f8_w14_task_loop
    UMOV UR47, 0x4
    UIADD3 UR49, UPT, UPT, UR25, 0x40000, URZ
    UMOV UR51, URZ
    ULEA UR55, UR25, UR33, 0x2
    UIADD3 UR55, UPT, UPT, UR55, 0x180, URZ
    USHF.L.U32 UR36, UR20, 0x8, URZ
    ULOP3.LUT UR36, UR47, UR36, URZ, 0xfc, !UPT
    USHF.L.U32 UR37, UR34, 0x18, URZ
    ULOP3.LUT UR36, UR36, UR37, URZ, 0xfc, !UPT
    BRA.U f8_w14_push_w0_ready
    f8_w14_chk_lm:
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x5, UPT
    BRA.U !UP0, f8_w14_emit_se
    UMOV UR32, 0x6                                      // ONE batched KIND_LM task/SM/step!
    UISETP.EQ.U32.AND UP0, UPT, UR21, URZ, UPT
    BRA.U UP0, f8_w14_emit_se
    UMOV UR47, 0x5
    USHF.L.U32 UR49, UR21, 0x10, URZ
    ULOP3.LUT UR49, UR49, UR25, URZ, 0xfc, !UPT         // (n_tiles << 16) | my_rank
    UMOV UR51, URZ
    UIMAD UR55, UR4, 0x240, UR25                        // lm_stage_base + my_rank
    BRA.U f8_w14_do_push
    f8_w14_emit_se:
    UIADD3 UR35, UPT, UPT, UR0, -0x1, URZ
    UISETP.EQ.U32.AND UP5, UPT, UR20, UR35, UPT
    UMOV UR47, 0x6
    @UP5 UMOV UR47, 0x7
    UMOV UR49, URZ
    UMOV UR51, URZ
    UMOV UR55, URZ
    USHF.L.U32 UR36, UR20, 0x8, URZ
    ULOP3.LUT UR36, UR47, UR36, URZ, 0xfc, !UPT
    @!UP5 UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ
    UMOV UR23, URZ
    UMOV UR32, URZ
    UMOV UR31, UR25
    BRA.U f8_w14_push_w0_ready

    f8_w14_do_push:
    USHF.L.U32 UR36, UR20, 0x8, URZ
    ULOP3.LUT UR36, UR47, UR36, URZ, 0xfc, !UPT
    USHF.L.U32 UR37, UR23, 0x18, URZ
    ULOP3.LUT UR36, UR36, UR37, URZ, 0xfc, !UPT
    f8_w14_push_w0_ready:
    ULOP3.LUT UR40, UR19, 0x3, URZ, 0xc0, !UPT
    USHF.R.U32.HI UR41, URZ, 0x2, UR19
    USHF.L.U32 UR41, UR41, 0x1f, URZ
    ULEA UR40, UR40, UR16, 0x3
    MOV R25, UR41
    f8_w14_wait_te:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR40+0x60], R25
    @!P0 BRA.U.ANY f8_w14_wait_te
    MOV R28, UR36
    MOV R29, UR49
    MOV R30, UR51
    MOV R31, UR55
    ULOP3.LUT UR36, UR19, 0x3, URZ, 0xc0, !UPT
    ULEA UR36, UR36, UR16, 0x4
    @P4 STS.128 [UR36+0x170], R28
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR40+0x40], RZ
    UIADD3 UR19, UPT, UPT, UR19, 0x1, URZ
    UISETP.NE.U32.AND UP0, UPT, UR47, 0x7, UPT
    BRA.U UP0, f8_w14_task_loop
    BRA.U f8_teardown

    // =================================================================================================================
    // ENGINE 4: [W15] Uniform 1,536B (3x LDG.128) Activation Loader & In-Warp 48-Pair LayerNorm Computer
    // =================================================================================================================
    f8_eng_w15:
    UMOV UR20, URZ
    ISETP.LT.U32.AND P5, PT, R17, 0x10, PT
    SHF.L.U32 R20, R17, 0x4, RZ
    f8_w15_step_loop:
    UISETP.EQ.U32.AND UP0, UPT, UR25, URZ, UPT
    UISETP.LE.U32.AND UP0, UPT, UR20, 0x10, UP0
    BRA.U !UP0, f8_w15_sts_skip
    CS2R.32 R24, SR_GLOBALTIMERLO
    USHF.L.U32 UR30, UR20, 0x2, URZ
    MOV R22, UR30
    @P4 STG.E [R22.U32+UR10+0xfa0], R24
    f8_w15_sts_skip:
    ULOP3.LUT UR21, UR20, 0x1, URZ, 0xc0, !UPT
    UIMAD UR54, UR21, 0x30000, URZ
    UIADD3 UR54, UPT, UPT, UR54, 0x1000, URZ
    UMOV UR22, URZ
    f8_w15_layer_loop:
    UIMAD UR23, UR20, UR4, UR22
    ULOP3.LUT UR26, UR23, 0x1, URZ, 0xc0, !UPT
    USHF.R.U32.HI UR27, URZ, 0x1, UR23
    USHF.L.U32 UR27, UR27, 0x1f, URZ
    ULEA UR30, UR26, UR16, 0x3
    MOV R25, UR27
    f8_w15_wait_lfree:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR30+0x098], R25
    @!P0 BRA.U.ANY f8_w15_wait_lfree
    UIMAD UR28, UR26, 0x2a00, UR16
    UIADD3 UR28, UPT, UPT, UR28, 0x1400, URZ            // &layer_act[b][0]
    UIMAD UR29, UR26, 0x38, UR16
    UIADD3 UR29, UPT, UPT, UR29, 0x0c8, URZ
    UMOV UR31, URZ
    f8_w15_chunk_loop:
    UISETP.EQ.U32.AND UP0, UPT, UR31, URZ, UPT
    UISETP.EQ.U32.AND UP1, UPT, UR31, 0x1, UPT
    UISETP.EQ.U32.AND UP2, UPT, UR31, 0x2, UPT
    UIADD3 UR33, UPT, UPT, UR31, -0x3, URZ
    UIMAD UR32, UR22, 0x1800, UR54
    UIMAD UR32, UR33, 0x600, UR32
    UIADD3 UR32, UPT, UPT, UR32, 0x21000, URZ
    UIMAD UR34, UR22, 0x1000, UR54
    @UP0 UIADD3 UR32, UPT, UPT, UR34, 0x0f000, URZ
    UIMAD UR34, UR22, 0x800, UR54
    @UP1 UIADD3 UR32, UPT, UPT, UR34, 0x1e000, URZ
    UIMAD UR34, UR22, 0x1000, UR54
    @UP2 UIADD3 UR32, UPT, UPT, UR34, 0x0f800, URZ
    UIMAD UR33, UR31, 0x600, UR28
    IADD3 R24, R20, UR32, RZ
    f8_w15_poll3:
    LDG.E.128.STRONG.GPU R32, [R24.U32+UR10] {S4 W0 R- B0,1,2,3,4,5}
    LDG.E.128.STRONG.GPU R36, [R24.U32+UR10+0x200] {S4 W1 R- B-}
    LDG.E.128.STRONG.GPU R40, [R24.U32+UR10+0x400] {S1 W2 R- B-}
    VIMNMX.U16x2 R22, PT, PT, R32, R33, PT
    VIMNMX.U16x2 R23, PT, PT, R34, R35, PT
    VIMNMX.U16x2 R22, PT, PT, R22, R23, PT
    VIMNMX.U16x2 R23, PT, PT, R36, R37, PT
    VIMNMX.U16x2 R22, PT, PT, R22, R23, PT
    VIMNMX.U16x2 R23, PT, PT, R38, R39, PT
    VIMNMX.U16x2 R22, PT, PT, R22, R23, PT
    VIMNMX.U16x2 R23, PT, PT, R40, R41, PT
    VIMNMX.U16x2 R22, PT, PT, R22, R23, PT
    VIMNMX.U16x2 R23, PT, PT, R42, R43, PT
    VIMNMX.U16x2 R22, PT, PT, R22, R23, PT
    VIMNMX.U16x2 R22, PT, PT, R22, 0x10001, PT
    ISETP.NE.U32.AND P0, PT, R22, 0x10001, PT
    VOTEU.ANY UP5, P0
    BRA.U UP5, f8_w15_poll3
    STS.128 [R20+UR33], R32
    STS.128 [R20+UR33+0x200], R36
    STS.128 [R20+UR33+0x400], R40
    FENCE.VIEW.ASYNC.S
    ULEA UR34, UR31, UR29, 0x3
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR34], RZ
    UISETP.EQ.U32.AND UP5, UPT, UR25, URZ, UPT
    UISETP.EQ.U32.AND UP5, UPT, UR20, 0x1, UP5
    UISETP.LE.U32.AND UP5, UPT, UR31, 0x3, UP5
    BRA.U !UP5, f8_w15_prof_skip
    CS2R.32 R26, SR_GLOBALTIMERLO
    UIMAD UR35, UR22, 0x4, UR31
    USHF.L.U32 UR35, UR35, 0x3, URZ
    MOV R27, UR35
    @P4 STG.E [R27.U32+UR10+0x900], R26
    f8_w15_prof_skip:
    UPLOP3.LUT UP5, UPT, UP0, UP2, UPT, 0xfc, 0x0
    BRA.U !UP5, f8_w15_next_chunk
    USHF.L.U32 UR36, UR22, 0x1, URZ
    @UP2 UIADD3 UR36, UPT, UPT, UR36, 0x1, URZ
    USHF.L.U32 UR37, UR26, 0x1, URZ
    @UP2 UIADD3 UR37, UPT, UPT, UR37, 0x1, URZ
    ULEA UR37, UR37, UR16, 0x3
    UIADD3 UR38, UPT, UPT, UR37, 0x138, URZ
    UIADD3 UR37, UPT, UPT, UR37, 0x200, URZ             // &ln_st_smem[b*2+k] (+0x200)
    UIMAD UR39, UR36, 0x200, UR54
    UIADD3 UR39, UPT, UPT, UR39, 0x100, URZ
    SHF.L.U32 R26, R17, 0x3, RZ
    IADD3 R26, R26, UR39, RZ
    f8_w15_poll_lnp_lyr:
    LDG.E.64.STRONG.GPU R32, [R26.U32+UR10] {S4 W0 R- B0,1,2,3,4,5}
    @P5 LDG.E.64.STRONG.GPU R34, [R26.U32+UR10+0x100] {S2 W1 R- B-}
    @!P5 MOV R34, 0x1
    @!P5 MOV R35, 0x1
    ISETP.EQ.U32.AND P0, PT, R32, RZ, PT
    ISETP.EQ.U32.AND P1, PT, R33, RZ, PT
    PLOP3.LUT P0, PT, P0, P1, PT, 0xfc, 0x0
    ISETP.EQ.U32.AND P1, PT, R34, RZ, P5
    ISETP.EQ.U32.AND P2, PT, R35, RZ, P5
    PLOP3.LUT P1, PT, P1, P2, PT, 0xfc, 0x0
    PLOP3.LUT P0, PT, P0, P1, PT, 0xfc, 0x0
    VOTEU.ANY UP5, P0
    BRA.U UP5, f8_w15_poll_lnp_lyr
    @!P5 MOV R34, RZ
    @!P5 MOV R35, RZ
    FADD.FTZ R32, R32, R34
    FADD.FTZ R33, R33, R35
    SHFL.BFLY PT, R34, R32, 0x10, 0x1f
    SHFL.BFLY PT, R35, R33, 0x10, 0x1f
    FADD.FTZ R32, R32, R34
    FADD.FTZ R33, R33, R35
    SHFL.BFLY PT, R34, R32, 0x8, 0x1f
    SHFL.BFLY PT, R35, R33, 0x8, 0x1f
    FADD.FTZ R32, R32, R34
    FADD.FTZ R33, R33, R35
    SHFL.BFLY PT, R34, R32, 0x4, 0x1f
    SHFL.BFLY PT, R35, R33, 0x4, 0x1f
    FADD.FTZ R32, R32, R34
    FADD.FTZ R33, R33, R35
    SHFL.BFLY PT, R34, R32, 0x2, 0x1f
    SHFL.BFLY PT, R35, R33, 0x2, 0x1f
    FADD.FTZ R32, R32, R34
    FADD.FTZ R33, R33, R35
    SHFL.BFLY PT, R34, R32, 0x1, 0x1f
    SHFL.BFLY PT, R35, R33, 0x1, 0x1f
    FADD.FTZ R32, R32, R34
    FADD.FTZ R33, R33, R35
    LDCU.64 UR40, c[0x3][0x250]
    FMUL.FTZ R32, R32, UR40
    FMUL.FTZ R33, R33, UR40
    FMUL.FTZ R34, R32, R32
    FADD.FTZ R33, R33, -R34
    FMNMX R33, R33, RZ, !PT
    FADD.FTZ R33, R33, UR41
    MUFU.RSQ R34, R33
    FMUL.FTZ R35, -R32, R34
    @P4 STS.64 [UR37], R34
    FENCE.VIEW.ASYNC.S
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR38], RZ
    f8_w15_next_chunk:
    UIADD3 UR31, UPT, UPT, UR31, 0x1, URZ
    UISETP.LT.U32.AND UP5, UPT, UR31, 0x7, UPT
    BRA.U UP5, f8_w15_chunk_loop
    UIADD3 UR22, UPT, UPT, UR22, 0x1, URZ
    UISETP.LT.U32.AND UP5, UPT, UR22, UR4, UPT
    BRA.U UP5, f8_w15_layer_loop

    // ---- LM activation chunk (aliased into mha_merge +0x0480/+0x0a80!) + Final LN stats ----
    USHF.R.U32.HI UR27, URZ, 0x1, UR20
    USHF.L.U32 UR27, UR27, 0x1f, URZ
    ULEA UR30, UR21, UR16, 0x3
    MOV R25, UR27
    f8_w15_wait_lmfree:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR30+0x0a8], R25
    @!P0 BRA.U.ANY f8_w15_wait_lmfree
    UIMAD UR32, UR4, 0x1000, UR54
    UIADD3 UR32, UPT, UPT, UR32, 0x0f000, URZ
    UIMAD UR33, UR21, 0x600, UR16
    UIADD3 UR33, UPT, UPT, UR33, 0x0480, URZ            // &lm_act[step&1] (+0x0480/+0x0a80)
    IADD3 R24, R20, UR32, RZ
    f8_w15_poll_lm:
    LDG.E.128.STRONG.GPU R32, [R24.U32+UR10] {S4 W0 R- B0,1,2,3,4,5}
    LDG.E.128.STRONG.GPU R36, [R24.U32+UR10+0x200] {S4 W1 R- B-}
    LDG.E.128.STRONG.GPU R40, [R24.U32+UR10+0x400] {S1 W2 R- B-}
    VIMNMX.U16x2 R22, PT, PT, R32, R33, PT
    VIMNMX.U16x2 R23, PT, PT, R34, R35, PT
    VIMNMX.U16x2 R22, PT, PT, R22, R23, PT
    VIMNMX.U16x2 R23, PT, PT, R36, R37, PT
    VIMNMX.U16x2 R22, PT, PT, R22, R23, PT
    VIMNMX.U16x2 R23, PT, PT, R38, R39, PT
    VIMNMX.U16x2 R22, PT, PT, R22, R23, PT
    VIMNMX.U16x2 R23, PT, PT, R40, R41, PT
    VIMNMX.U16x2 R22, PT, PT, R22, R23, PT
    VIMNMX.U16x2 R23, PT, PT, R42, R43, PT
    VIMNMX.U16x2 R22, PT, PT, R22, R23, PT
    VIMNMX.U16x2 R22, PT, PT, R22, 0x10001, PT
    ISETP.NE.U32.AND P0, PT, R22, 0x10001, PT
    VOTEU.ANY UP5, P0
    BRA.U UP5, f8_w15_poll_lm
    STS.128 [R20+UR33], R32
    STS.128 [R20+UR33+0x200], R36
    STS.128 [R20+UR33+0x400], R40
    FENCE.VIEW.ASYNC.S
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR30+0x0b8], RZ
    UISETP.EQ.U32.AND UP5, UPT, UR25, URZ, UPT
    UISETP.EQ.U32.AND UP5, UPT, UR20, 0x1, UP5
    BRA.U !UP5, f8_w15_prof_lm_skip
    CS2R.32 R26, SR_GLOBALTIMERLO
    USHF.L.U32 UR35, UR4, 0x5, URZ
    MOV R27, UR35
    @P4 STG.E [R27.U32+UR10+0x900], R26
    f8_w15_prof_lm_skip:
    USHF.L.U32 UR36, UR4, 0x1, URZ
    UIADD3 UR38, UPT, UPT, UR30, 0x158, URZ
    UIADD3 UR37, UPT, UPT, UR30, 0x220, URZ             // &ln_st_smem[4 + step&1] (+0x220)
    UIMAD UR39, UR36, 0x200, UR54
    UIADD3 UR39, UPT, UPT, UR39, 0x100, URZ
    SHF.L.U32 R26, R17, 0x3, RZ
    IADD3 R26, R26, UR39, RZ
    f8_w15_poll_lnp:
    LDG.E.64.STRONG.GPU R32, [R26.U32+UR10] {S4 W0 R- B0,1,2,3,4,5}
    @P5 LDG.E.64.STRONG.GPU R34, [R26.U32+UR10+0x100] {S2 W1 R- B-}
    @!P5 MOV R34, 0x1
    @!P5 MOV R35, 0x1
    ISETP.EQ.U32.AND P0, PT, R32, RZ, PT
    ISETP.EQ.U32.AND P1, PT, R33, RZ, PT
    PLOP3.LUT P0, PT, P0, P1, PT, 0xfc, 0x0
    ISETP.EQ.U32.AND P1, PT, R34, RZ, P5
    ISETP.EQ.U32.AND P2, PT, R35, RZ, P5
    PLOP3.LUT P1, PT, P1, P2, PT, 0xfc, 0x0
    PLOP3.LUT P0, PT, P0, P1, PT, 0xfc, 0x0
    VOTEU.ANY UP5, P0
    BRA.U UP5, f8_w15_poll_lnp
    @!P5 MOV R34, RZ
    @!P5 MOV R35, RZ
    FADD.FTZ R32, R32, R34
    FADD.FTZ R33, R33, R35
    SHFL.BFLY PT, R34, R32, 0x10, 0x1f
    SHFL.BFLY PT, R35, R33, 0x10, 0x1f
    FADD.FTZ R32, R32, R34
    FADD.FTZ R33, R33, R35
    SHFL.BFLY PT, R34, R32, 0x8, 0x1f
    SHFL.BFLY PT, R35, R33, 0x8, 0x1f
    FADD.FTZ R32, R32, R34
    FADD.FTZ R33, R33, R35
    SHFL.BFLY PT, R34, R32, 0x4, 0x1f
    SHFL.BFLY PT, R35, R33, 0x4, 0x1f
    FADD.FTZ R32, R32, R34
    FADD.FTZ R33, R33, R35
    SHFL.BFLY PT, R34, R32, 0x2, 0x1f
    SHFL.BFLY PT, R35, R33, 0x2, 0x1f
    FADD.FTZ R32, R32, R34
    FADD.FTZ R33, R33, R35
    SHFL.BFLY PT, R34, R32, 0x1, 0x1f
    SHFL.BFLY PT, R35, R33, 0x1, 0x1f
    FADD.FTZ R32, R32, R34
    FADD.FTZ R33, R33, R35
    LDCU.64 UR40, c[0x3][0x250]
    FMUL.FTZ R32, R32, UR40
    FMUL.FTZ R33, R33, UR40
    FMUL.FTZ R34, R32, R32
    FADD.FTZ R33, R33, -R34
    FMNMX R33, R33, RZ, !PT
    FADD.FTZ R33, R33, UR41
    MUFU.RSQ R34, R33
    FMUL.FTZ R35, -R32, R34
    @P4 STS.64 [UR37], R34
    FENCE.VIEW.ASYNC.S
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR38], RZ
    UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ
    UISETP.LT.U32.AND UP5, UPT, UR20, UR0, UPT
    BRA.U !UP5, f8_teardown
    MOV R27, UR54
    f8_w15_wait_amx:
    @P4 LDG.E.STRONG.GPU R26, [R27.U32+UR10]
    ISETP.NE.U32.AND P0, PT, R26, RZ, P4
    VOTEU.ANY UP5, P0
    BRA.U UP5, f8_w15_amx_ok
    NANOSLEEP 0x3f
    BRA.U f8_w15_wait_amx
    f8_w15_amx_ok:
    UIADD3 UR39, UPT, UPT, UR20, -0x1, URZ
    ULOP3.LUT UR39, UR39, 0xff, URZ, 0xc0, !UPT
    USHF.L.U32 UR39, UR39, 0x2, URZ
    MOV R27, UR39
    MOV R25, 0x1
    @P4 REDG.E.ADD.STRONG.GPU [R27.U32+UR10+0x200], R25
    BRA.U f8_w15_step_loop

    // =================================================================================================================
    // ENGINE 5: [W8..11] Deferred-LN QKV/FC, O/DOWN (PP Handoffs!), 4-tok Pipelined MHA, LM & F8C12 STEP_END Embed
    // =================================================================================================================
    f8_eng_w811:
    ULOP3.LUT UR18, UR17, 0x3, URZ, 0xc0, !UPT
    LOP3.LUT R21, R17, 0x1c, RZ, 0xc0, !PT
    SHF.R.U32.HI R21, RZ, 0x2, R21
    LOP3.LUT R20, R17, 0x3, RZ, 0xc0, !PT
    ISETP.LT.U32.AND P5, PT, R17, 0x4, PT
    ISETP.EQ.U32.AND P3, PT, RZ, UR18, P4
    UMOV UR20, URZ                                      // d_idx = 0 (1-slot D at tmem[96]!)
    UMOV UR21, -0x1
    UMOV UR22, URZ
    UMOV UR23, URZ
    UMOV UR28, URZ
    UMOV UR30, URZ
    UMOV UR32, URZ
    LDCU.64 UR26, c[0x3][0x240]
    BRA.U f8_tq_dequeue

    f8_w811_dispatch:
    UISETP.GE.U32.AND UP0, UPT, UR47, 0x5, UPT
    UISETP.LT.U32.AND UP0, UPT, UR32, UR52, UP0
    BRA.U UP0, f8_w811_zero_prev_actset
    f8_w811_after_zero:
    ULOP3.LUT UR53, UR52, 0x1, URZ, 0xc0, !UPT
    UIMAD UR54, UR53, 0x30000, URZ
    UIADD3 UR54, UPT, UPT, UR54, 0x1000, URZ
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x1, UPT
    BRA.U UP0, f8_mha_4w
    UISETP.GE.U32.AND UP0, UPT, UR47, 0x6, UPT
    BRA.U UP0, f8_w811_step_end
    UISETP.EQ.U32.AND UP2, UPT, UR47, 0x2, UPT
    UISETP.EQ.U32.AND UP3, UPT, UR47, 0x4, UPT
    UPLOP3.LUT UP0, UPT, UP2, UP3, UPT, 0xfc, 0x0
    UISETP.EQ.U32.AND UP4, UPT, UR47, 0x3, UPT
    UISETP.EQ.U32.AND UP5, UPT, UR47, 0x5, UPT          // LM
    @UP5 UMOV UR31, UR50                                // LM tiles remaining in batch
    UIMAD UR33, UR49, 0x10, URZ
    ULEA UR33, UR18, UR33, 0x2
    LDCU.64 UR38, c[0x0][0x3b0]                         // aux ptr
    UMOV UR34, URZ
    @!UP0 UMOV UR34, 0x1
    ISETP.NE.U32.AND P6, PT, RZ, UR34, P5
    BRA.U UP0, f8_w811_drain_tmem
    UMOV UR34, 0x1e4                                    // aux_offs[13] = qkv_cgb_d0
    @UP4 UMOV UR34, 0x1ec                               // aux_offs[15] = fc_cgb_d0
    @UP5 UMOV UR34, 0x1f4                               // aux_offs[17] = lm_cgb_d0
    ULEA UR34, UR24, UR34, 0x2
    UIADD3 UR34, UPT, UPT, UR16, UR34, URZ
    LDS R68, [UR34]
    UMOV UR35, 0x4800
    @UP4 UMOV UR35, 0x6000
    @UP5 UMOV UR35, URZ
    UIMAD UR35, UR48, UR35, URZ
    R2UR UR34, R68
    UIADD3 UR35, UPT, UPT, UR34, UR35, URZ
    UIMAD.WIDE.U32 UR38, UR35, 0x1, UR38

    f8_w811_drain_tmem:
    IADD3 R24, R20, UR33, RZ
    SHF.L.U32 R66, R24, 0x3, RZ
    IADD3 R68, P0, PT, R66, UR38, RZ
    IADD3.X R69, PT, PT, RZ, UR39, RZ, P0, !PT
    // 1-slot D at tmem[96] (+0x20 d_full, +0x30 d_empty)
    UMOV UR40, 0x60
    USHF.L.U32 UR57, UR20, 0x1f, URZ
    MOV R23, UR57
    f8_w811_wait_df:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x20], R23
    @!P0 BRA.U.ANY f8_w811_wait_df
    LDTM.x8 R32, tmem[UR40]
    UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ
    LOP3.LUT P0, RZ, R21, 0x1, RZ, 0xc0, !PT
    LOP3.LUT P1, RZ, R21, 0x2, RZ, 0xc0, !PT
    LOP3.LUT P2, RZ, R21, 0x4, RZ, 0xc0, !PT
    FSEL R32, R32, R33, !P0
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x30], RZ
    @P6 LDG.E.64 R70, desc[UR42][R68.64]
    FSEL R34, R34, R35, !P0
    FSEL R37, R36, R37, !P0
    FSEL R39, R38, R39, !P0
    FSEL R32, R37, R32, P2
    FSEL R35, R39, R34, P2
    FSEL R32, R32, R35, !P1
    SHFL.BFLY PT, R33, R32, 0x4, 0x1f
    USHF.L.U32 UR40, UR48, 0x1, URZ
    @UP4 UIADD3 UR40, UPT, UPT, UR40, 0x1, URZ
    @UP5 USHF.L.U32 UR40, UR4, 0x1, URZ
    FADD.FTZ R32, R32, R33
    SHFL.BFLY PT, R33, R32, 0x8, 0x1f
    ULEA UR56, UR52, UR40, 0x8
    UISETP.NE.U32.AND UP6, UPT, UR56, UR21, !UP0
    FADD.FTZ R32, R32, R33
    SHFL.BFLY PT, R33, R32, 0x10, 0x1f
    FADD.FTZ R32, R32, R33
    BRA.U UP0, f8_epi_res_common
    BRA.U UP6, f8_w811_fetch_ln_st_cold
    f8_w811_apply_ln_st:
    @P5 FMUL.FTZ R32, R32, UR22
    @P5 FFMA.FTZ R32, R70, UR23, R32
    @P5 FADD.FTZ R32, R32, R71
    UISETP.EQ.U32.AND UP1, UPT, UR47, URZ, UPT
    BRA.U UP1, f8_epi_qkv
    UISETP.EQ.U32.AND UP1, UPT, UR47, 0x3, UPT
    BRA.U UP1, f8_epi_fc

    // ---- LM Epilogue (kind == 5) ----
    UIMAD UR35, UR24, 0x6230, URZ
    IADD3 R24, R24, UR35, RZ
    ISETP.LT.U32.AND P0, PT, R24, 0xc451, P5
    UIADD3 UR35, UPT, UPT, UR0, -0x1, URZ
    UISETP.EQ.U32.AND UP1, UPT, UR52, UR35, UPT
    BRA.U !UP1, f8_epi_lm_no_wr
    LDCU.64 UR36, c[0x0][0x3d8]                         // logits_out
    SHF.L.U32 R26, R24, 0x2, RZ
    IADD3 R26, P1, PT, R26, UR36, RZ
    IADD3.X R27, PT, PT, RZ, UR37, RZ, P1, !PT
    @P0 STG.E.STRONG.GPU [R26.64], R32
    f8_epi_lm_no_wr:
    LDCU UR35, c[0x3][0x240]
    @!P0 MOV R32, UR35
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
    UIADD3 UR31, UPT, UPT, UR31, -0x1, URZ
    UISETP.NE.U32.AND UP1, UPT, UR31, URZ, UPT
    @UP1 UIMAD UR33, UR6, 0x10, UR33                    // next tile out_row_base += die_sms*16
    BRA.U UP1, f8_w811_drain_tmem
    BRA.U f8_tq_dequeue

    f8_w811_fetch_ln_st_cold:
    UMOV UR21, UR56
    UIMAD UR35, UR52, UR4, UR48
    ULOP3.LUT UR36, UR35, 0x1, URZ, 0xc0, !UPT
    USHF.L.U32 UR36, UR36, 0x1, URZ
    @UP4 UIADD3 UR36, UPT, UPT, UR36, 0x1, URZ
    USHF.R.U32.HI UR37, URZ, 0x1, UR35
    @UP5 ULOP3.LUT UR36, UR52, 0x1, URZ, 0xc0, !UPT
    @UP5 UIADD3 UR36, UPT, UPT, UR36, 0x4, URZ
    @UP5 USHF.R.U32.HI UR37, URZ, 0x1, UR52
    USHF.L.U32 UR37, UR37, 0x1f, URZ
    MOV R25, UR37
    ULEA UR36, UR36, UR16, 0x3
    f8_w811_wait_ln_st:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR36+0x138], R25
    @!P0 BRA.U.ANY f8_w811_wait_ln_st
    LDS.64 R34, [UR36+0x200]                            // &ln_st_smem[slot] (+0x200)
    R2UR UR22, R34
    R2UR UR23, R35
    BRA.U f8_w811_apply_ln_st

    f8_epi_qkv:
    SHFL.DOWN PT, R33, R32, 0x1, 0x1f
    F2FP.BF16.F32.PACK_AB R36, R33, R32
    HSET2.BF16_V2.EQ.AND R23, R36, RZ.H0_H0, PT
    LOP3.LUT R36, R36, 0x80008000, R23, 0xf8, !PT
    SHFL.DOWN PT, R37, R36, 0x2, 0x1f
    UIMAD UR35, UR48, 0x1400, UR54
    UIADD3 UR35, UPT, UPT, UR35, 0x16000, URZ
    USHF.L.U32 UR36, UR33, 0x1, URZ
    UIADD3 UR35, UPT, UPT, UR35, UR36, URZ
    MOV R30, UR35
    @P4 STG.E.64.STRONG.GPU [R30.U32+UR10], R36
    BRA.U f8_tq_dequeue

    f8_epi_fc:
    LDCU.64 UR36, c[0x3][0x248]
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
    UIMAD UR35, UR48, 0x1800, UR54
    UIADD3 UR35, UPT, UPT, UR35, 0x21000, URZ
    USHF.L.U32 UR36, UR33, 0x1, URZ
    UIADD3 UR35, UPT, UPT, UR35, UR36, URZ
    MOV R28, UR35
    @P4 STG.E.64.STRONG.GPU [R28.U32+UR10], R36
    BRA.U f8_tq_dequeue

    f8_epi_res_common:
    SHFL.DOWN PT, R33, R32, 0x1, 0x1f
    SHFL.DOWN PT, R34, R32, 0x2, 0x1f
    SHFL.DOWN PT, R35, R32, 0x3, 0x1f
    UIMAD UR31, UR24, UR4, UR48
    UMOV UR36, 0x1d4                                    // aux_offs[9] = down_b
    @UP2 UMOV UR36, 0x1cc                               // aux_offs[7] = o_b
    UIADD3 UR36, UPT, UPT, UR16, UR36, URZ
    LDS R28, [UR36]
    LDS R29, [UR16+0x1e0]                               // aux_offs[12] = ln_w_all
    USHF.L.U32 UR34, UR48, 0x1, URZ
    @UP3 UIADD3 UR34, UPT, UPT, UR34, 0x1, URZ
    UIADD3 UR35, UPT, UPT, UR34, 0x1, URZ
    USHF.L.U32 UR36, UR33, 0x1, URZ
    USHF.L.U32 UR37, UR33, 0x2, URZ
    UIMAD UR40, UR31, 0x600, UR36
    IADD3 R28, R28, UR40, RZ
    USHF.L.U32 UR40, UR31, 0x1, URZ
    @UP2 UIADD3 UR40, UPT, UPT, UR40, 0x1, URZ
    @UP3 UIADD3 UR40, UPT, UPT, UR40, 0x2, URZ
    UIMAD UR40, UR40, 0x600, UR36
    IADD3 R29, R29, UR40, RZ
    @P4 LDG.E.64 R44, [R28.U32+UR38]
    @P4 LDG.E.64 R46, [R29.U32+UR38]
    UIMAD UR40, UR34, 0x1000, UR54
    UIADD3 UR40, UPT, UPT, UR40, 0x02000, URZ
    UIADD3 UR40, UPT, UPT, UR40, UR37, URZ
    MOV R27, UR40
    f8_epi_poll_hprev:
    @P4 LDG.E.128.STRONG.GPU R40, [R27.U32+UR10]
    VIMNMX3.U32 R25, R40, R41, R42, PT
    VIMNMX3.U32 R25, R25, R43, R25, PT
    ISETP.EQ.U32.AND P0, PT, R25, RZ, P4
    @P0 BRA.U.ANY f8_epi_poll_hprev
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
    @P4 FADD.FTZ R36, R32, R33
    @P4 FADD.FTZ R38, R34, R35
    @P4 FADD.FTZ R36, R36, R38
    @P4 FMUL.FTZ R37, R32, R32
    @P4 FFMA.FTZ R37, R33, R33, R37
    @P4 FFMA.FTZ R37, R34, R34, R37
    @P4 FFMA.FTZ R37, R35, R35, R37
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
    ISETP.EQ.U32.AND P0, PT, R32, RZ, P4
    SEL R32, R32, 0x80000000, !P0
    ISETP.EQ.U32.AND P0, PT, R33, RZ, P4
    SEL R33, R33, 0x80000000, !P0
    ISETP.EQ.U32.AND P0, PT, R34, RZ, P4
    SEL R34, R34, 0x80000000, !P0
    ISETP.EQ.U32.AND P0, PT, R35, RZ, P4
    SEL R35, R35, 0x80000000, !P0
    HSET2.BF16_V2.EQ.AND R24, R48, RZ.H0_H0, PT
    HSET2.BF16_V2.EQ.AND R25, R49, RZ.H0_H0, PT
    LOP3.LUT R48, R48, 0x80008000, R24, 0xf8, !PT
    LOP3.LUT R49, R49, 0x80008000, R25, 0xf8, !PT
    UIADD3 UR40, UPT, UPT, UR4, -0x1, URZ
    UISETP.EQ.U32.AND UP1, UPT, UR48, UR40, UP3
    UISETP.EQ.U32.AND UP6, UPT, UR24, URZ, UP1
    UISETP.NE.U32.AND UP1, UPT, UR24, URZ, UP1
    @UP6 UMOV UR35, URZ
    USEL UR56, UR8, UR10, UP6
    USEL UR57, UR9, UR11, UP6
    BRA.U UP1, f8_epi_res_skip_hbuf
    UIMAD UR40, UR35, 0x1000, UR54
    UIADD3 UR40, UPT, UPT, UR40, 0x02000, URZ
    UIADD3 UR40, UPT, UPT, UR40, UR37, URZ
    MOV R26, UR40
    @P4 STG.E.128.STRONG.GPU [R26.U32+UR56], R32
    f8_epi_res_skip_hbuf:
    UIMAD UR40, UR35, 0x800, UR54
    UIADD3 UR40, UPT, UPT, UR40, 0x0f000, URZ
    UIADD3 UR40, UPT, UPT, UR40, UR36, URZ
    MOV R26, UR40
    @P4 STG.E.64.STRONG.GPU [R26.U32+UR56], R48
    BRA.U !UP1, f8_epi_res_skip_peer_hs
    @P4 STG.E.64.STRONG.GPU [R26.U32+UR8],  R48
    f8_epi_res_skip_peer_hs:
    ULEA UR36, UR18, UR16, 0x3
    @P4 STS.64 [UR36+0x230], R36                        // ln_red_smem[q] (+0x230)
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x080], RZ
    MOV R25, UR30
    f8_epi_res_bar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x080], R25
    @!P0 BRA.U.ANY f8_epi_res_bar
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT
    UISETP.EQ.U32.AND UP2, UPT, UR18, URZ, UPT
    BRA.U !UP2, f8_tq_dequeue
    @P5 SHF.L.U32 R24, R17, 0x3, RZ
    @P5 LDS.64 R36, [R24+UR16+0x230]
    SHFL.BFLY PT, R38, R36, 0x2, 0x1f
    SHFL.BFLY PT, R39, R37, 0x2, 0x1f
    FADD.FTZ R36, R36, R38
    FADD.FTZ R37, R37, R39
    SHFL.BFLY PT, R38, R36, 0x1, 0x1f
    SHFL.BFLY PT, R39, R37, 0x1, 0x1f
    FADD.FTZ R36, R36, R38
    FADD.FTZ R37, R37, R39
    ISETP.EQ.U32.AND P0, PT, R36, RZ, P4
    SEL R36, R36, 0x80000000, !P0
    ISETP.EQ.U32.AND P0, PT, R37, RZ, P4
    SEL R37, R37, 0x80000000, !P0
    UIMAD UR36, UR35, 0x200, UR54
    UIADD3 UR36, UPT, UPT, UR36, 0x100, URZ
    ULEA UR36, UR49, UR36, 0x3
    MOV R24, UR36
    @P4 STG.E.64.STRONG.GPU [R24.U32+UR56], R36
    BRA.U !UP1, f8_tq_dequeue
    @P4 STG.E.64.STRONG.GPU [R24.U32+UR8],  R36
    BRA.U f8_tq_dequeue

    // ---- 4-Warp / 12-Warp Pipelined MHA (touches ONLY R22..R95; preserves RF_PIN R2..R11, R96..R123!) ----
    f8_mha_4w:
    UMOV UR58, UR50                                     // sp (0..n_splits-1)
    UMOV UR59, UR51                                     // n_splits (1..5)
    LDCU UR35, c[0x0][0x3f4]
    UIADD3 UR35, UPT, UPT, UR35, UR52, URZ
    UISETP.GE.U32.AND UP5, UPT, UR35, 0x80, UPT
    UISETP.LT.U32.AND UP6, UPT, UR17, 0x8, UPT
    BRA.U UP6, f8_mha_pa_bar
    UISETP.EQ.U32.AND UP1, UPT, UR58, URZ, UPT          // sp == 0 polls Q/K/V; sp > 0 polls Q only
    UISETP.LT.U32.AND UP0, UPT, UR18, 0x3, UP1
    UISETP.EQ.U32.AND UP2, UPT, UR18, URZ, !UP1
    UPLOP3.LUT UP0, UPT, UP0, UP2, UPT, 0xfc, 0x0
    BRA.U !UP0, f8_mha_pa_bar
    UIMAD UR37, UR48, 0x1400, UR54
    UIADD3 UR37, UPT, UPT, UR37, 0x16000, URZ
    UIMAD UR37, UR18, 0x600, UR37
    ULEA UR37, UR49, UR37, 0x7
    SHF.L.U32 R24, R17, 0x2, RZ
    IADD3 R25, R24, UR37, RZ
    f8_mha_poll_qkv:
    LDG.E.STRONG.GPU R44, [R25.U32+UR10]
    VIMNMX.U16x2 R23, PT, PT, R44, 0x10001, PT
    ISETP.NE.U32.AND P0, PT, R23, 0x10001, PT
    @P0 BRA.U.ANY f8_mha_poll_qkv
    UISETP.EQ.U32.AND UP0, UPT, UR18, URZ, UPT
    BRA.U !UP0, f8_mha_store_kv
    STS [R24+UR16+0x300], R44                           // q_smem (+0x300)
    BRA.U f8_mha_pa_bar
    f8_mha_store_kv:
    UIADD3 UR37, UPT, UPT, UR18, -0x1, URZ
    USHF.L.U32 UR38, UR37, 0x7, URZ
    UIADD3 UR38, UPT, UPT, UR16, UR38, URZ
    STS [R24+UR38+0x380], R44                           // k_cur (+0x380), v_cur (+0x400)
    UIMAD UR38, UR48, 0xc, UR49
    ULEA UR38, UR38, UR37, 0x1
    UIMAD UR38, UR38, UR3, UR35
    UIADD3.64 UR40, UPT, UPT, UR10, 0x61000, URZ
    UIMAD.WIDE.U32 UR40, UR38, 0x80, UR40
    IADD3 R26, P0, PT, R24, UR40, RZ
    IADD3.X R27, PT, PT, RZ, UR41, RZ, P0, !PT
    STG.E.STRONG.GPU desc[UR42][R26.64], R44
    f8_mha_pa_bar:
    UIADD3 UR50, UPT, UPT, UR16, 0x080, URZ
    @UP5 UIADD3 UR50, UPT, UPT, UR16, 0x088, URZ
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR50], RZ
    USEL UR37, UR28, UR30, UP5
    MOV R25, UR37
    f8_mha_wait_pa:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR50], R25
    @!P0 BRA.U.ANY f8_mha_wait_pa
    @UP5 ULOP3.LUT UR28, UR28, 0x80000000, URZ, 0x3c, !UPT
    @!UP5 ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT
    SHF.R.U32.HI R22, RZ, 0x3, R17
    LOP3.LUT R23, R17, 0x7, RZ, 0xc0, !PT
    SHF.L.U32 R24, R23, 0x4, RZ
    LDS.128 R56, [R24+UR16+0x300]
    LOP3.LUT R33, R56, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R32, R56, 0x10, RZ
    LOP3.LUT R35, R57, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R34, R57, 0x10, RZ
    LOP3.LUT R37, R58, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R36, R58, 0x10, RZ
    LOP3.LUT R39, R59, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R38, R59, 0x10, RZ
    LDCU.64 UR40, c[0x3][0x258]
    FMUL2.FTZ R32, R32.F32x2.HI_LO, 0.180336877703666687
    FMUL2.FTZ R34, R34.F32x2.HI_LO, 0.180336877703666687
    FMUL2.FTZ R36, R36.F32x2.HI_LO, 0.180336877703666687
    FMUL2.FTZ R38, R38.F32x2.HI_LO, 0.180336877703666687
    MOV R40, RZ
    MOV R41, RZ
    MOV R42, RZ
    MOV R43, RZ
    MOV R44, RZ
    MOV R45, RZ
    MOV R46, RZ
    MOV R47, RZ
    MOV R48, UR41
    MOV R49, RZ
    UMOV UR33, URZ
    UMOV UR39, UR18
    @UP6 USHF.R.U32.HI UR33, URZ, 0x2, UR17
    @UP6 UIADD3 UR33, UPT, UPT, UR33, 0x1, URZ
    @UP6 UIADD3 UR39, UPT, UPT, UR17, 0x4, URZ
    UMOV UR34, 0x40
    UMOV UR36, 0x2000
    @UP5 UIMAD UR34, UR59, 0xc0, URZ
    @UP5 UIMAD UR36, UR59, 0x6000, URZ
    UIMAD UR37, UR58, 0xc0, URZ
    ULEA UR37, UR33, UR37, 0x6
    ULEA UR37, UR18, UR37, 0x2
    IADD3 R26, R22, UR37, RZ
    UIMAD UR37, UR48, 0xc, UR49
    USHF.L.U32 UR37, UR37, 0x1, URZ
    UIMAD UR37, UR37, UR3, URZ
    USHF.L.U32 UR37, UR37, 0x7, URZ
    UIADD3.64 UR56, UPT, UPT, UR10, 0x61000, URZ
    UISETP.LT.U32.AND UP0, UPT, UR35, 0x80, UPT
    USEL UR46, UR42, UR44, UP0
    USEL UR47, UR43, UR45, UP0
    USHF.L.U32 UR38, UR3, 0x7, URZ
    SHF.L.U32 R25, R26, 0x7, RZ
    IADD3 R25, R25, R24, RZ
    IADD3 R25, R25, UR37, RZ
    IADD3 R50, P0, PT, R25, UR56, RZ
    IADD3.X R51, PT, PT, RZ, UR57, RZ, P0, !PT
    IADD3 R52, P0, PT, R50, UR38, RZ
    IADD3.X R53, PT, PT, R51, RZ, RZ, P0, !PT
    ISETP.LT.U32.AND P0, PT, R26, UR35, PT
    IADD3 R25, R26, 0x10, RZ
    ISETP.LT.U32.AND P1, PT, R25, UR35, PT
    IADD3 R25, R26, 0x20, RZ
    ISETP.LT.U32.AND P2, PT, R25, UR35, PT
    IADD3 R25, R26, 0x30, RZ
    ISETP.LT.U32.AND P6, PT, R25, UR35, PT
    UISETP.EQ.U32.AND UP4, UPT, UR18, 0x3, !UP6
    UISETP.EQ.U32.AND UP4, UPT, UR58, URZ, UP4          // only sp == 0 merges K_cur/V_cur!
    VOTEU.ANY UP0, P0
    BRA.U !UP0, f8_mha_cur_tok_zero
    f8_mha_loop64:
    @P0 LDG.E.128 R56, desc[UR46][R50.64] {S4 W0 R- B0,1,2,3,4,5}
    @P1 LDG.E.128 R60, desc[UR46][R50.64+0x800] {S4 W1 R- B-}
    @P2 LDG.E.128 R64, desc[UR46][R50.64+0x1000] {S4 W2 R- B-}
    @P6 LDG.E.128 R68, desc[UR46][R50.64+0x1800] {S4 W3 R- B-}
    @P0 LDG.E.128 R80, desc[UR46][R52.64] {S4 W4 R- B-}
    @P1 LDG.E.128 R84, desc[UR46][R52.64+0x800] {S4 W4 R- B-}
    @P2 LDG.E.128 R88, desc[UR46][R52.64+0x1000] {S4 W5 R- B-}
    @P6 LDG.E.128 R92, desc[UR46][R52.64+0x1800] {S1 W5 R- B-}
    VOTEU.ANY UP1, P2
    VOTEU.ANY UP2, P6
    BRA.U !UP4, f8_mha_skip_cur_ovl
    UPLOP3.LUT UP4, UPT, UPT, UPT, UPT, 0x0, 0x0
    LDS.128 R76, [R24+UR16+0x380]
    LOP3.LUT R73, R76, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R72, R76, 0x10, RZ
    LOP3.LUT R29, R77, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R28, R77, 0x10, RZ
    LOP3.LUT R31, R78, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R30, R78, 0x10, RZ
    FMUL2.FTZ R74, R32.F32x2.HI_LO, R72.F32x2.HI_LO
    LOP3.LUT R73, R79, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R72, R79, 0x10, RZ
    FFMA2.FTZ R74, R34.F32x2.HI_LO, R28.F32x2.HI_LO, R74.F32x2.HI_LO
    FFMA2.FTZ R74, R36.F32x2.HI_LO, R30.F32x2.HI_LO, R74.F32x2.HI_LO
    FFMA2.FTZ R74, R38.F32x2.HI_LO, R72.F32x2.HI_LO, R74.F32x2.HI_LO
    FADD.FTZ R74, R74, R75
    ISETP.EQ.U32.AND P3, PT, R22, RZ, PT
    SHFL.BFLY PT, R72, R74, 0x4, 0x1f
    FADD.FTZ R74, R74, R72
    SHFL.BFLY PT, R72, R74, 0x2, 0x1f
    FADD.FTZ R74, R74, R72
    SHFL.BFLY PT, R72, R74, 0x1, 0x1f
    FADD.FTZ R74, R74, R72
    @P3 MOV R48, R74
    @P3 MOV R49, 0x3f800000
    LDS.128 R76, [R24+UR16+0x400]
    LOP3.LUT R73, R76, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R72, R76, 0x10, RZ
    @P3 MOV R40, R72
    @P3 MOV R41, R73
    LOP3.LUT R73, R77, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R72, R77, 0x10, RZ
    @P3 MOV R42, R72
    @P3 MOV R43, R73
    LOP3.LUT R73, R78, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R72, R78, 0x10, RZ
    @P3 MOV R44, R72
    @P3 MOV R45, R73
    LOP3.LUT R73, R79, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R72, R79, 0x10, RZ
    @P3 MOV R46, R72
    @P3 MOV R47, R73
    ISETP.NE.U32.AND P3, PT, RZ, RZ, PT
    f8_mha_skip_cur_ovl:
    LOP3.LUT R73, R56, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R72, R56, 0x10, RZ
    LOP3.LUT R29, R57, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R28, R57, 0x10, RZ
    LOP3.LUT R31, R58, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R30, R58, 0x10, RZ
    FMUL2.FTZ R74, R32.F32x2.HI_LO, R72.F32x2.HI_LO
    LOP3.LUT R73, R59, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R72, R59, 0x10, RZ
    FFMA2.FTZ R74, R34.F32x2.HI_LO, R28.F32x2.HI_LO, R74.F32x2.HI_LO
    FFMA2.FTZ R74, R36.F32x2.HI_LO, R30.F32x2.HI_LO, R74.F32x2.HI_LO
    FFMA2.FTZ R74, R38.F32x2.HI_LO, R72.F32x2.HI_LO, R74.F32x2.HI_LO
    FADD.FTZ R74, R74, R75
    LOP3.LUT R73, R60, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R72, R60, 0x10, RZ
    LOP3.LUT R29, R61, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R28, R61, 0x10, RZ
    LOP3.LUT R31, R62, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R30, R62, 0x10, RZ
    FMUL2.FTZ R76, R32.F32x2.HI_LO, R72.F32x2.HI_LO
    LOP3.LUT R73, R63, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R72, R63, 0x10, RZ
    FFMA2.FTZ R76, R34.F32x2.HI_LO, R28.F32x2.HI_LO, R76.F32x2.HI_LO
    FFMA2.FTZ R76, R36.F32x2.HI_LO, R30.F32x2.HI_LO, R76.F32x2.HI_LO
    FFMA2.FTZ R76, R38.F32x2.HI_LO, R72.F32x2.HI_LO, R76.F32x2.HI_LO
    FADD.FTZ R75, R76, R77
    BRA.U UP1, f8_mha_do_dot2
    MOV R76, UR41
    MOV R77, UR41
    BRA.U f8_mha_after_dots
    f8_mha_do_dot2:
    LOP3.LUT R73, R64, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R72, R64, 0x10, RZ
    LOP3.LUT R29, R65, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R28, R65, 0x10, RZ
    LOP3.LUT R31, R66, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R30, R66, 0x10, RZ
    FMUL2.FTZ R76, R32.F32x2.HI_LO, R72.F32x2.HI_LO
    LOP3.LUT R73, R67, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R72, R67, 0x10, RZ
    FFMA2.FTZ R76, R34.F32x2.HI_LO, R28.F32x2.HI_LO, R76.F32x2.HI_LO
    FFMA2.FTZ R76, R36.F32x2.HI_LO, R30.F32x2.HI_LO, R76.F32x2.HI_LO
    FFMA2.FTZ R76, R38.F32x2.HI_LO, R72.F32x2.HI_LO, R76.F32x2.HI_LO
    FADD.FTZ R76, R76, R77
    BRA.U UP2, f8_mha_do_dot3
    MOV R77, UR41
    BRA.U f8_mha_after_dots
    f8_mha_do_dot3:
    LOP3.LUT R73, R68, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R72, R68, 0x10, RZ
    LOP3.LUT R29, R69, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R28, R69, 0x10, RZ
    LOP3.LUT R31, R70, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R30, R70, 0x10, RZ
    FMUL2.FTZ R78, R32.F32x2.HI_LO, R72.F32x2.HI_LO
    LOP3.LUT R73, R71, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R72, R71, 0x10, RZ
    FFMA2.FTZ R78, R34.F32x2.HI_LO, R28.F32x2.HI_LO, R78.F32x2.HI_LO
    FFMA2.FTZ R78, R36.F32x2.HI_LO, R30.F32x2.HI_LO, R78.F32x2.HI_LO
    FFMA2.FTZ R78, R38.F32x2.HI_LO, R72.F32x2.HI_LO, R78.F32x2.HI_LO
    FADD.FTZ R77, R78, R79
    f8_mha_after_dots:
    SHFL.BFLY PT, R56, R74, 0x4, 0x1f
    SHFL.BFLY PT, R57, R75, 0x4, 0x1f
    FADD2.FTZ R74, R74.F32x2.HI_LO, R56.F32x2.HI_LO
    SHFL.BFLY PT, R56, R74, 0x2, 0x1f
    SHFL.BFLY PT, R57, R75, 0x2, 0x1f
    FADD2.FTZ R74, R74.F32x2.HI_LO, R56.F32x2.HI_LO
    SHFL.BFLY PT, R56, R74, 0x1, 0x1f
    SHFL.BFLY PT, R57, R75, 0x1, 0x1f
    FADD2.FTZ R74, R74.F32x2.HI_LO, R56.F32x2.HI_LO
    BRA.U !UP1, f8_mha_sm2
    SHFL.BFLY PT, R58, R76, 0x4, 0x1f
    SHFL.BFLY PT, R59, R77, 0x4, 0x1f
    FADD2.FTZ R76, R76.F32x2.HI_LO, R58.F32x2.HI_LO
    SHFL.BFLY PT, R58, R76, 0x2, 0x1f
    SHFL.BFLY PT, R59, R77, 0x2, 0x1f
    FADD2.FTZ R76, R76.F32x2.HI_LO, R58.F32x2.HI_LO
    SHFL.BFLY PT, R58, R76, 0x1, 0x1f
    SHFL.BFLY PT, R59, R77, 0x1, 0x1f
    FADD2.FTZ R76, R76.F32x2.HI_LO, R58.F32x2.HI_LO
    @!P0 MOV R74, UR41
    @!P1 MOV R75, UR41
    @!P2 MOV R76, UR41
    @!P6 MOV R77, UR41
    FMNMX3.FTZ R56, R48, R74, R75, !PT
    FMNMX3.FTZ R56, R56, R76, R77, !PT
    FADD.FTZ R57, R48, -R56
    FADD.FTZ R58, R74, -R56
    FADD.FTZ R59, R75, -R56
    FADD.FTZ R60, R76, -R56
    FADD.FTZ R61, R77, -R56
    MUFU.EX2 R57, R57
    MUFU.EX2 R58, R58
    MUFU.EX2 R59, R59
    MUFU.EX2 R60, R60
    MUFU.EX2 R61, R61
    @!P0 MOV R58, RZ
    @!P1 MOV R59, RZ
    @!P2 MOV R60, RZ
    @!P6 MOV R61, RZ
    MOV R48, R56
    FADD.FTZ R56, R58, R59
    FADD.FTZ R62, R60, R61
    FADD.FTZ R56, R56, R62
    FFMA.FTZ R49, R49, R57, R56
    BRA.U f8_mha_accum_v01
    f8_mha_sm2:
    @!P0 MOV R74, UR41
    @!P1 MOV R75, UR41
    FMNMX3.FTZ R56, R48, R74, R75, !PT
    FADD.FTZ R57, R48, -R56
    FADD.FTZ R58, R74, -R56
    FADD.FTZ R59, R75, -R56
    MUFU.EX2 R57, R57
    MUFU.EX2 R58, R58
    MUFU.EX2 R59, R59
    @!P0 MOV R58, RZ
    @!P1 MOV R59, RZ
    MOV R48, R56
    FADD.FTZ R56, R58, R59
    FFMA.FTZ R49, R49, R57, R56
    f8_mha_accum_v01:
    MOV R62, R57
    MOV R63, R57
    FMUL2.FTZ R40, R40.F32x2.HI_LO, R62.F32x2.HI_LO
    FMUL2.FTZ R42, R42.F32x2.HI_LO, R62.F32x2.HI_LO
    FMUL2.FTZ R44, R44.F32x2.HI_LO, R62.F32x2.HI_LO
    FMUL2.FTZ R46, R46.F32x2.HI_LO, R62.F32x2.HI_LO
    MOV R62, R58
    MOV R63, R58
    LOP3.LUT R65, R80, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R64, R80, 0x10, RZ
    LOP3.LUT R67, R81, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R66, R81, 0x10, RZ
    LOP3.LUT R69, R82, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R68, R82, 0x10, RZ
    LOP3.LUT R71, R83, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R70, R83, 0x10, RZ
    @P0 FFMA2.FTZ R40, R64.F32x2.HI_LO, R62.F32x2.HI_LO, R40.F32x2.HI_LO
    @P0 FFMA2.FTZ R42, R66.F32x2.HI_LO, R62.F32x2.HI_LO, R42.F32x2.HI_LO
    @P0 FFMA2.FTZ R44, R68.F32x2.HI_LO, R62.F32x2.HI_LO, R44.F32x2.HI_LO
    @P0 FFMA2.FTZ R46, R70.F32x2.HI_LO, R62.F32x2.HI_LO, R46.F32x2.HI_LO
    MOV R62, R59
    MOV R63, R59
    LOP3.LUT R65, R84, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R64, R84, 0x10, RZ
    LOP3.LUT R67, R85, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R66, R85, 0x10, RZ
    LOP3.LUT R69, R86, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R68, R86, 0x10, RZ
    LOP3.LUT R71, R87, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R70, R87, 0x10, RZ
    @P1 FFMA2.FTZ R40, R64.F32x2.HI_LO, R62.F32x2.HI_LO, R40.F32x2.HI_LO
    @P1 FFMA2.FTZ R42, R66.F32x2.HI_LO, R62.F32x2.HI_LO, R42.F32x2.HI_LO
    @P1 FFMA2.FTZ R44, R68.F32x2.HI_LO, R62.F32x2.HI_LO, R44.F32x2.HI_LO
    @P1 FFMA2.FTZ R46, R70.F32x2.HI_LO, R62.F32x2.HI_LO, R46.F32x2.HI_LO
    BRA.U !UP1, f8_mha_after_v23
    MOV R62, R60
    MOV R63, R60
    LOP3.LUT R65, R88, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R64, R88, 0x10, RZ
    LOP3.LUT R67, R89, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R66, R89, 0x10, RZ
    LOP3.LUT R69, R90, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R68, R90, 0x10, RZ
    LOP3.LUT R71, R91, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R70, R91, 0x10, RZ
    @P2 FFMA2.FTZ R40, R64.F32x2.HI_LO, R62.F32x2.HI_LO, R40.F32x2.HI_LO
    @P2 FFMA2.FTZ R42, R66.F32x2.HI_LO, R62.F32x2.HI_LO, R42.F32x2.HI_LO
    @P2 FFMA2.FTZ R44, R68.F32x2.HI_LO, R62.F32x2.HI_LO, R44.F32x2.HI_LO
    @P2 FFMA2.FTZ R46, R70.F32x2.HI_LO, R62.F32x2.HI_LO, R46.F32x2.HI_LO
    BRA.U !UP2, f8_mha_after_v23
    MOV R62, R61
    MOV R63, R61
    LOP3.LUT R65, R92, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R64, R92, 0x10, RZ
    LOP3.LUT R67, R93, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R66, R93, 0x10, RZ
    LOP3.LUT R69, R94, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R68, R94, 0x10, RZ
    LOP3.LUT R71, R95, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R70, R95, 0x10, RZ
    @P6 FFMA2.FTZ R40, R64.F32x2.HI_LO, R62.F32x2.HI_LO, R40.F32x2.HI_LO
    @P6 FFMA2.FTZ R42, R66.F32x2.HI_LO, R62.F32x2.HI_LO, R42.F32x2.HI_LO
    @P6 FFMA2.FTZ R44, R68.F32x2.HI_LO, R62.F32x2.HI_LO, R44.F32x2.HI_LO
    @P6 FFMA2.FTZ R46, R70.F32x2.HI_LO, R62.F32x2.HI_LO, R46.F32x2.HI_LO
    f8_mha_after_v23:
    IADD3 R50, P0, PT, R50, UR36, RZ
    IADD3.X R51, PT, PT, R51, RZ, RZ, P0, !PT
    IADD3 R52, P0, PT, R52, UR36, RZ
    IADD3.X R53, PT, PT, R53, RZ, RZ, P0, !PT
    IADD3 R26, R26, UR34, RZ
    ISETP.LT.U32.AND P0, PT, R26, UR35, PT
    IADD3 R25, R26, 0x10, RZ
    ISETP.LT.U32.AND P1, PT, R25, UR35, PT
    IADD3 R25, R26, 0x20, RZ
    ISETP.LT.U32.AND P2, PT, R25, UR35, PT
    IADD3 R25, R26, 0x30, RZ
    ISETP.LT.U32.AND P6, PT, R25, UR35, PT
    VOTEU.ANY UP0, P0
    BRA.U UP0, f8_mha_loop64
    BRA.U f8_mha_intra_merge
    f8_mha_cur_tok_zero:
    BRA.U !UP4, f8_mha_intra_merge
    LDS.128 R56, [R24+UR16+0x380] {S4 W0 R- B0,1,2,3,4,5}
    LDS.128 R64, [R24+UR16+0x400] {S1 W1 R- B-}
    LOP3.LUT R73, R56, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R72, R56, 0x10, RZ
    FMUL2.FTZ R74, R32.F32x2.HI_LO, R72.F32x2.HI_LO
    LOP3.LUT R73, R57, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R72, R57, 0x10, RZ
    FFMA2.FTZ R74, R34.F32x2.HI_LO, R72.F32x2.HI_LO, R74.F32x2.HI_LO
    LOP3.LUT R73, R58, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R72, R58, 0x10, RZ
    FFMA2.FTZ R74, R36.F32x2.HI_LO, R72.F32x2.HI_LO, R74.F32x2.HI_LO
    LOP3.LUT R73, R59, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R72, R59, 0x10, RZ
    FFMA2.FTZ R74, R38.F32x2.HI_LO, R72.F32x2.HI_LO, R74.F32x2.HI_LO
    FADD.FTZ R74, R74, R75
    ISETP.EQ.U32.AND P3, PT, R22, RZ, PT
    SHFL.BFLY PT, R56, R74, 0x4, 0x1f
    FADD.FTZ R74, R74, R56
    SHFL.BFLY PT, R56, R74, 0x2, 0x1f
    FADD.FTZ R74, R74, R56
    SHFL.BFLY PT, R56, R74, 0x1, 0x1f
    FADD.FTZ R74, R74, R56
    @P3 MOV R48, R74
    @P3 MOV R49, 0x3f800000
    LOP3.LUT R73, R64, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R72, R64, 0x10, RZ
    LOP3.LUT R75, R65, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R74, R65, 0x10, RZ
    LOP3.LUT R77, R66, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R76, R66, 0x10, RZ
    LOP3.LUT R79, R67, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R78, R67, 0x10, RZ
    @P3 MOV R40, R72
    @P3 MOV R41, R73
    @P3 MOV R42, R74
    @P3 MOV R43, R75
    @P3 MOV R44, R76
    @P3 MOV R45, R77
    @P3 MOV R46, R78
    @P3 MOV R47, R79
    ISETP.NE.U32.AND P3, PT, RZ, RZ, PT
    f8_mha_intra_merge:
    SHFL.BFLY PT, R56, R48, 0x10, 0x1f
    FMNMX R58, R48, R56, !PT
    SHFL.BFLY PT, R56, R58, 0x8, 0x1f
    FMNMX R58, R58, R56, !PT
    FADD.FTZ R59, R48, -R58
    MUFU.EX2 R59, R59
    MOV R48, R58
    FMUL.FTZ R49, R49, R59
    MOV R62, R59
    MOV R63, R59
    FMUL2.FTZ R40, R40.F32x2.HI_LO, R62.F32x2.HI_LO
    FMUL2.FTZ R42, R42.F32x2.HI_LO, R62.F32x2.HI_LO
    FMUL2.FTZ R44, R44.F32x2.HI_LO, R62.F32x2.HI_LO
    FMUL2.FTZ R46, R46.F32x2.HI_LO, R62.F32x2.HI_LO
    SHFL.BFLY PT, R57, R49, 0x10, 0x1f
    SHFL.BFLY PT, R66, R40, 0x10, 0x1f
    SHFL.BFLY PT, R67, R41, 0x10, 0x1f
    SHFL.BFLY PT, R68, R42, 0x10, 0x1f
    SHFL.BFLY PT, R69, R43, 0x10, 0x1f
    SHFL.BFLY PT, R70, R44, 0x10, 0x1f
    SHFL.BFLY PT, R71, R45, 0x10, 0x1f
    SHFL.BFLY PT, R72, R46, 0x10, 0x1f
    SHFL.BFLY PT, R73, R47, 0x10, 0x1f
    FADD.FTZ R49, R49, R57
    FADD2.FTZ R40, R40.F32x2.HI_LO, R66.F32x2.HI_LO
    FADD2.FTZ R42, R42.F32x2.HI_LO, R68.F32x2.HI_LO
    FADD2.FTZ R44, R44.F32x2.HI_LO, R70.F32x2.HI_LO
    FADD2.FTZ R46, R46.F32x2.HI_LO, R72.F32x2.HI_LO
    SHFL.BFLY PT, R57, R49, 0x8, 0x1f
    SHFL.BFLY PT, R66, R40, 0x8, 0x1f
    SHFL.BFLY PT, R67, R41, 0x8, 0x1f
    SHFL.BFLY PT, R68, R42, 0x8, 0x1f
    SHFL.BFLY PT, R69, R43, 0x8, 0x1f
    SHFL.BFLY PT, R70, R44, 0x8, 0x1f
    SHFL.BFLY PT, R71, R45, 0x8, 0x1f
    SHFL.BFLY PT, R72, R46, 0x8, 0x1f
    SHFL.BFLY PT, R73, R47, 0x8, 0x1f
    FADD.FTZ R49, R49, R57
    FADD2.FTZ R40, R40.F32x2.HI_LO, R66.F32x2.HI_LO
    FADD2.FTZ R42, R42.F32x2.HI_LO, R68.F32x2.HI_LO
    FADD2.FTZ R44, R44.F32x2.HI_LO, R70.F32x2.HI_LO
    FADD2.FTZ R46, R46.F32x2.HI_LO, R72.F32x2.HI_LO
    IMAD R26, R17, 0x110, RZ
    ISETP.LT.U32.AND P0, PT, R17, 0x8, PT
    UIMAD UR39, UR39, 0x110, UR16
    UIADD3 UR39, UPT, UPT, UR39, 0x0480, URZ            // mha_merge[w_idx] (+0x0480)
    @P0 STS.128 [R24+UR39], R40
    @P0 STS.128 [R24+UR39+0x80], R44
    @P4 STS.64 [UR39+0x100], R48
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR50], RZ
    USEL UR37, UR28, UR30, UP5
    MOV R25, UR37
    f8_mha_wait_pc:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR50], R25
    @!P0 BRA.U.ANY f8_mha_wait_pc
    @UP5 ULOP3.LUT UR28, UR28, 0x80000000, URZ, 0x3c, !UPT
    @!UP5 ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT
    BRA.U UP6, f8_mha_w07_exit
    UISETP.EQ.U32.AND UP0, UPT, UR18, URZ, UPT
    BRA.U !UP0, f8_tq_dequeue
    ISETP.LT.U32.AND P0, PT, R17, 0x8, PT
    UMOV UR33, 0x4
    @UP5 UMOV UR33, 0xc
    ISETP.LT.U32.AND P1, PT, R17, UR33, PT
    @P1 LDS.64 R56, [R26+UR16+0x0580]
    @!P1 MOV R56, UR41
    @!P1 MOV R57, RZ
    MOV R58, R56
    SHFL.BFLY PT, R59, R58, 0x8, 0x1f
    FMNMX R58, R58, R59, !PT
    SHFL.BFLY PT, R59, R58, 0x4, 0x1f
    FMNMX R58, R58, R59, !PT
    SHFL.BFLY PT, R59, R58, 0x2, 0x1f
    FMNMX R58, R58, R59, !PT
    SHFL.BFLY PT, R59, R58, 0x1, 0x1f
    FMNMX R58, R58, R59, !PT
    FADD.FTZ R56, R56, -R58
    MUFU.EX2 R56, R56
    FMUL.FTZ R57, R57, R56
    MOV R59, R57
    SHFL.BFLY PT, R60, R59, 0x8, 0x1f
    FADD.FTZ R59, R59, R60
    SHFL.BFLY PT, R60, R59, 0x4, 0x1f
    FADD.FTZ R59, R59, R60
    SHFL.BFLY PT, R60, R59, 0x2, 0x1f
    FADD.FTZ R59, R59, R60
    SHFL.BFLY PT, R60, R59, 0x1, 0x1f
    FADD.FTZ R59, R59, R60
    UISETP.EQ.U32.AND UP2, UPT, UR59, 0x1, UPT          // UP2 = (n_splits == 1)
    BRA.U !UP2, f8_mha_no_rcp
    MUFU.RCP R59, R59
    FMUL.FTZ R56, R56, R59
    BRA.U f8_mha_after_rcp
    f8_mha_no_rcp:
    MOV R28, R58                                        // save m_cta (unnormalized path)
    MOV R29, R59                                        // save l_cta
    f8_mha_after_rcp:
    SHFL.IDX PT, R58, R56, RZ, 0x1f
    MOV R59, R58
    FMUL2.FTZ R40, R40.F32x2.HI_LO, R58.F32x2.HI_LO
    FMUL2.FTZ R42, R42.F32x2.HI_LO, R58.F32x2.HI_LO
    FMUL2.FTZ R44, R44.F32x2.HI_LO, R58.F32x2.HI_LO
    FMUL2.FTZ R46, R46.F32x2.HI_LO, R58.F32x2.HI_LO
    UMOV UR34, 0x1
    UMOV UR39, 0x0590
    f8_mha_merge_loop:
    UISETP.LT.U32.AND UP0, UPT, UR34, UR33, UPT
    BRA.U !UP0, f8_mha_splitk_check
    UIADD3 UR36, UPT, UPT, UR16, UR39, URZ
    @P0 LDS.128 R60, [R24+UR36]
    @P0 LDS.128 R64, [R24+UR36+0x80]
    MOV R27, UR34
    SHFL.IDX PT, R58, R56, R27, 0x1f
    MOV R59, R58
    @P0 FFMA2.FTZ R40, R60.F32x2.HI_LO, R58.F32x2.HI_LO, R40.F32x2.HI_LO
    @P0 FFMA2.FTZ R42, R62.F32x2.HI_LO, R58.F32x2.HI_LO, R42.F32x2.HI_LO
    @P0 FFMA2.FTZ R44, R64.F32x2.HI_LO, R58.F32x2.HI_LO, R44.F32x2.HI_LO
    @P0 FFMA2.FTZ R46, R66.F32x2.HI_LO, R58.F32x2.HI_LO, R46.F32x2.HI_LO
    UIADD3 UR34, UPT, UPT, UR34, 0x1, URZ
    UIADD3 UR39, UPT, UPT, UR39, 0x110, URZ
    BRA.U f8_mha_merge_loop
    f8_mha_splitk_check:
    BRA.U UP2, f8_mha_store_attn                     // n_splits == 1 -> bit-exact path!
    // attn_part[hd][sp-1] at act_own + UR54 + 0x2a000 + hd*0x440 + (sp-1)*0x110
    UIADD3 UR46, UPT, UPT, UR54, 0x2a000, URZ
    UIMAD UR46, UR49, 0x440, UR46
    UISETP.NE.U32.AND UP0, UPT, UR58, URZ, UPT          // sp > 0 -> publish & exit
    BRA.U !UP0, f8_mha_sp0_merge
    UIADD3 UR47, UPT, UPT, UR58, -0x1, URZ
    UIMAD UR46, UR47, 0x110, UR46
    IADD3 R30, R24, UR46, RZ
    IADD3 R30, P1, PT, R30, UR10, RZ
    IADD3.X R31, PT, PT, RZ, UR11, RZ, P1, !PT
    MOV R32, UR46
    IADD3 R32, P1, PT, R32, UR10, RZ
    IADD3.X R33, PT, PT, RZ, UR11, RZ, P1, !PT
    FADD2.FTZ.RM R40, R40.F32x2.HI_LO, -0.0             // canonicalize +0.0f -> -0.0f
    FADD2.FTZ.RM R42, R42.F32x2.HI_LO, -0.0
    FADD2.FTZ.RM R44, R44.F32x2.HI_LO, -0.0
    FADD2.FTZ.RM R46, R46.F32x2.HI_LO, -0.0
    FADD2.FTZ.RM R28, R28.F32x2.HI_LO, -0.0
    @P0 STG.E.128.STRONG.GPU desc[UR42][R30.64], R40
    @P0 STG.E.128.STRONG.GPU desc[UR42][R30.64+0x80], R44
    @P4 STG.E.64.STRONG.GPU desc[UR42][R32.64+0x100], R28
    BRA.U f8_tq_dequeue
    f8_mha_sp0_merge:
    UIADD3 UR60, UPT, UPT, UR59, -0x1, URZ              // s = n_splits - 1 .. 1
    f8_mha_sp0_loop:
    UIADD3 UR47, UPT, UPT, UR60, -0x1, URZ
    UIMAD UR47, UR47, 0x110, UR46
    IADD3 R30, R24, UR47, RZ
    IADD3 R30, P1, PT, R30, UR10, RZ
    IADD3.X R31, PT, PT, RZ, UR11, RZ, P1, !PT
    MOV R32, UR47
    IADD3 R32, P1, PT, R32, UR10, RZ
    IADD3.X R33, PT, PT, RZ, UR11, RZ, P1, !PT
    f8_mha_sp0_poll:
    @P0 LDG.E.128.STRONG.GPU R60, [R30.64]
    @P0 LDG.E.128.STRONG.GPU R64, [R30.64+0x80]
    @P0 LDG.E.64.STRONG.GPU R56, [R32.64+0x100]
    @P0 VIMNMX3.U32 R34, R60, R61, R62, PT
    @P0 VIMNMX3.U32 R35, R63, R64, R65, PT
    @P0 VIMNMX3.U32 R36, R66, R67, R56, PT
    @P0 VIMNMX3.U32 R34, R34, R35, R36, PT
    @P0 VIMNMX3.U32 R34, R34, R57, R34, PT
    ISETP.EQ.U32.AND P1, PT, R34, RZ, P0
    @P1 BRA.U.ANY f8_mha_sp0_poll
    // Self-zero slot for next same-parity step BEFORE writing attn_out!
    @P0 STG.E.128.STRONG.GPU desc[UR42][R30.64], RZ
    @P0 STG.E.128.STRONG.GPU desc[UR42][R30.64+0x80], RZ
    @P4 STG.E.64.STRONG.GPU desc[UR42][R32.64+0x100], RZ
    FMNMX.FTZ R70, R28, R56, !PT                        // m_new
    FADD.FTZ R72, R28, -R70
    FADD.FTZ R74, R56, -R70
    MUFU.EX2 R72, R72                                   // w_cur
    MUFU.EX2 R74, R74                                   // w_ext
    FMUL.FTZ R29, R29, R72
    FFMA.FTZ R29, R57, R74, R29                         // l_new
    MOV R28, R70
    MOV R73, R72
    MOV R75, R74
    @P0 FMUL2.FTZ R40, R40.F32x2.HI_LO, R72.F32x2.HI_LO
    @P0 FMUL2.FTZ R42, R42.F32x2.HI_LO, R72.F32x2.HI_LO
    @P0 FMUL2.FTZ R44, R44.F32x2.HI_LO, R72.F32x2.HI_LO
    @P0 FMUL2.FTZ R46, R46.F32x2.HI_LO, R72.F32x2.HI_LO
    @P0 FFMA2.FTZ R40, R60.F32x2.HI_LO, R74.F32x2.HI_LO, R40.F32x2.HI_LO
    @P0 FFMA2.FTZ R42, R62.F32x2.HI_LO, R74.F32x2.HI_LO, R42.F32x2.HI_LO
    @P0 FFMA2.FTZ R44, R64.F32x2.HI_LO, R74.F32x2.HI_LO, R44.F32x2.HI_LO
    @P0 FFMA2.FTZ R46, R66.F32x2.HI_LO, R74.F32x2.HI_LO, R46.F32x2.HI_LO
    UIADD3 UR60, UPT, UPT, UR60, -0x1, URZ
    UISETP.NE.U32.AND UP0, UPT, UR60, URZ, UPT
    BRA.U UP0, f8_mha_sp0_loop
    MUFU.RCP R58, R29
    MOV R59, R58
    @P0 FMUL2.FTZ R40, R40.F32x2.HI_LO, R58.F32x2.HI_LO
    @P0 FMUL2.FTZ R42, R42.F32x2.HI_LO, R58.F32x2.HI_LO
    @P0 FMUL2.FTZ R44, R44.F32x2.HI_LO, R58.F32x2.HI_LO
    @P0 FMUL2.FTZ R46, R46.F32x2.HI_LO, R58.F32x2.HI_LO
    f8_mha_store_attn:
    F2FP.BF16.F32.PACK_AB R40, R41, R40
    F2FP.BF16.F32.PACK_AB R41, R43, R42
    F2FP.BF16.F32.PACK_AB R42, R45, R44
    F2FP.BF16.F32.PACK_AB R43, R47, R46
    HSET2.BF16_V2.EQ.AND R22, R40, RZ.H0_H0, PT
    HSET2.BF16_V2.EQ.AND R23, R41, RZ.H0_H0, PT
    HSET2.BF16_V2.EQ.AND R25, R42, RZ.H0_H0, PT
    HSET2.BF16_V2.EQ.AND R26, R43, RZ.H0_H0, PT
    UIMAD UR37, UR48, 0x800, UR54
    UIADD3 UR37, UPT, UPT, UR37, 0x1e000, URZ
    ULEA UR37, UR49, UR37, 0x7
    LOP3.LUT R40, R40, 0x80008000, R22, 0xf8, !PT
    LOP3.LUT R41, R41, 0x80008000, R23, 0xf8, !PT
    LOP3.LUT R42, R42, 0x80008000, R25, 0xf8, !PT
    LOP3.LUT R43, R43, 0x80008000, R26, 0xf8, !PT
    IADD3 R25, R24, UR37, RZ
    @P0 STG.E.128.STRONG.GPU [R25.U32+UR10], R40
    BRA.U f8_tq_dequeue
    f8_mha_w07_exit:
    ULEA UR36, UR17, UR16, 0x4
    LDS.64 R24, [UR36+0x270]
    R2UR UR26, R24
    R2UR UR27, R25
    BRA.U f8_tq_dequeue

    // ---- Amortized Previous-Step ActSet Zeroing ----
    f8_w811_zero_prev_actset:
    UIADD3 UR40, UPT, UPT, UR52, -0x1, URZ
    ULOP3.LUT UR40, UR40, 0xff, URZ, 0xc0, !UPT
    USHF.L.U32 UR40, UR40, 0x2, URZ
    USHF.L.U32 UR55, UR6, 0x1, URZ
    MOV R24, UR40
    f8_w811_wait_sz_prev:
    @P4 LDG.E.STRONG.GPU R26, [R24.U32+UR10+0x200]
    ISETP.LT.U32.AND P0, PT, R26, UR55, P4
    @P0 BRA.U.ANY f8_w811_wait_sz_prev
    UIADD3 UR40, UPT, UPT, UR52, -0x2, URZ
    ULOP3.LUT UR40, UR40, 0xff, URZ, 0xc0, !UPT
    USHF.L.U32 UR40, UR40, 0x2, URZ
    MOV R24, UR40
    ULOP3.LUT UR40, UR25, UR18, URZ, 0xfc, !UPT
    ISETP.EQ.U32.AND P0, PT, RZ, UR40, P4
    @P0 STG.E.STRONG.GPU [R24.U32+UR10+0x200], RZ
    UIADD3 UR40, UPT, UPT, UR52, -0x1, URZ
    ULOP3.LUT UR40, UR40, 0x1, URZ, 0xc0, !UPT
    UIMAD UR55, UR40, 0x30000, URZ
    UIADD3 UR55, UPT, UPT, UR55, 0x1000, URZ
    USHF.L.U32 UR40, UR18, 0x5, URZ
    IADD3 R26, R17, UR40, RZ
    MOV R27, UR25
    SHF.L.U32 R27, R27, 0x7, RZ
    IADD3 R26, R26, R27, RZ
    USHF.L.U32 UR40, UR6, 0x7, URZ
    f8_w811_zero_loop:
    ISETP.LT.U32.AND P0, PT, R26, 0x3000, PT
    SHF.L.U32 R28, R26, 0x4, RZ
    IADD3 R28, R28, UR55, RZ
    IADD3 R26, R26, UR40, RZ
    @P0 STG.E.128.STRONG.GPU [R28.U32+UR10], RZ
    @P0 BRA.U.ANY f8_w811_zero_loop
    FENCE.VIEW.ASYNC.G
    UMOV UR32, UR52
    BRA.U f8_w811_after_zero

    // ---- STEP_END / DONE: Cross-Die Argmax -> 100%-Lossless F8C12 Embedding Decode -> Die 0 ActSet[next&1]! ----
    f8_w811_step_end:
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
    LDCU.64 UR26, c[0x3][0x240]
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x080], RZ
    MOV R25, UR30
    f8_w811_se_bar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x080], R25
    @!P0 BRA.U.ANY f8_w811_se_bar
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT
    MOV R25, 0x1
    @P3 ATOMG.E.ADD.STRONG.GPU PT, R36, [R31.U32+UR10+0x780], R25
    @P3 IADD3 R36, R36, 0x1, RZ
    @P3 ISETP.EQ.U32.AND P0, PT, R36, UR6, PT
    @!P3 ISETP.NE.U32.AND P0, PT, RZ, RZ, PT
    VOTEU.ANY UP0, P0
    UISETP.EQ.U32.AND UP2, UPT, UR47, 0x7, UPT
    BRA.U UP0, f8_w811_last_cta
    BRA.U UP2, f8_teardown
    BRA.U f8_w811_se_wait_amx

    f8_w811_last_cta:
    @P4 LDG.E.64.STRONG.GPU R36, [R30.U32+UR10+0x700]
    @P4 ATOMG.E.MAX.64.STRONG.GPU PT, RZ, [R30.U32+UR10+0x680], R36
    @P4 ATOMG.E.MAX.64.STRONG.GPU PT, RZ, [R30.U32+UR8+0x680],  R36
    @P4 ATOMG.E.ADD.STRONG.GPU PT, RZ, [R31.U32+UR10+0x800], R25
    @P4 ATOMG.E.ADD.STRONG.GPU PT, RZ, [R31.U32+UR8+0x800],  R25
    f8_w811_wait_both:
    LDG.E.STRONG.GPU R34, [R31.U32+UR10+0x800]
    ISETP.GE.U32.AND P0, PT, R34, 0x2, PT
    VOTEU.ANY UP1, P0
    BRA.U !UP1, f8_w811_wait_both
    UISETP.EQ.U32.AND UP1, UPT, UR52, 0x1, UPT
    BRA.U !UP1, f8_w811_prof_skip
    CS2R.32 R34, SR_GLOBALTIMERLO
    @P4 STG.E [RZ.U32+UR10+0xf80], R34
    f8_w811_prof_skip:
    LDG.E.64.STRONG.GPU R36, [R30.U32+UR10+0x680]
    LOP3.LUT R36, R36, 0xffffffff, RZ, 0x3c, !PT
    UISETP.EQ.U32.AND UP1, UPT, UR24, URZ, UPT
    BRA.U !UP1, f8_w811_skip_tok_wr
    LDCU.64 UR40, c[0x0][0x3e0]                         // out_tokens
    USHF.L.U32 UR46, UR52, 0x2, URZ
    MOV R27, UR46
    FENCE.VIEW.ASYNC.G
    @P4 STG.E.STRONG.GPU [R27.U32+UR40], R36
    f8_w811_skip_tok_wr:
    BRA.U UP2, f8_w811_done_publish
    @P4 STG.E.64.STRONG.GPU [R30.U32+UR10+0x700], RZ
    @P4 STG.E.64.STRONG.GPU [R30.U32+UR10+0x680], RZ
    @P4 STG.E.STRONG.GPU    [R31.U32+UR10+0x780], RZ
    @P4 STG.E.STRONG.GPU    [R31.U32+UR10+0x800], RZ
    R2UR UR38, R36                                      // next_tok
    UISETP.GE.U32.AND UP1, UPT, UR38, 0x6230, UPT
    UMOV UR58, URZ
    @UP1 UMOV UR58, 0x1
    UISETP.EQ.U32.AND UP1, UPT, UR58, UR24, UPT         // winner die?
    BRA.U !UP1, f8_w811_se_wait_amx
    USHF.L.U32 UR50, UR24, 0x3, URZ                     // side * 8 (hoisted ahead of LDCU!)
    UIMAD UR45, UR24, -0x6230, UR38                     // local_tok
    USHF.R.U32.HI UR46, URZ, 0x4, UR45                  // tile = local_tok >> 4
    ULOP3.LUT UR45, UR45, 0xf, URZ, 0xc0, !UPT          // row = local_tok & 15
    USHF.R.U32.HI UR56, URZ, 0x2, UR45                  // wq = row >> 2
    ULOP3.LUT UR57, UR45, 0x3, URZ, 0xc0, !UPT          // r4 = row & 3
    LDCU.64 UR38, c[0x0][UR50+0x3a0]                    // em_own
    LDCU.64 UR48, c[0x0][UR50+0x390]                    // lm_own
    UIMAD.WIDE.U32 UR48, UR46, 0x4800, UR48             // &lm_own[tile] (18 KiB stride!)
    UIMAD UR37, UR4, 0x240, URZ                         // lm_stage_base = half_l * 576
    UIADD3 UR36, UPT, UPT, UR37, UR5, URZ               // total_stages_own
    UIMAD.WIDE.U32 UR50, UR36, 0x20, UR38               // UR50:51 = esc_pool_own
    UIADD3 UR36, UPT, UPT, UR37, UR46, URZ              // lm_stage_idx = lm_stage_base + tile
    USHF.L.U32 UR36, UR36, 0x5, URZ
    ULEA UR36, UR56, UR36, 0x3                          // lm_stage_idx * 32 + wq * 8
    MOV R24, UR36
    IADD3 R24, P0, PT, R24, UR38, RZ
    IADD3.X R25, PT, PT, RZ, UR39, RZ, P0, !PT
    LDG.E.64 R72, [R24.64]                              // {esc_off, (hb << 24) | esc_cnt}
    R2UR UR60, R72                                      // esc_off
    R2UR UR61, R73                                      // (hb << 24) | esc_cnt
    USHF.R.U32.HI UR38, URZ, 0x18, UR61
    UIMAD UR38, UR38, 0x01010101, URZ                   // UR38 = hb4
    USHF.L.U32 UR58, UR56, 0x5, URZ                     // wq * 32
    // Decode 96 groups of 8 BF16 (1-case K=768, group_waves=2!) -> smem + 0x0480 (1,536 B, idle at STEP_END).
    MOV R33, R17
    f8_emb_decode_loop:
    ISETP.LT.U32.AND P1, PT, R33, 0x60, PT              // c < 96
    SHF.R.U32.HI R35, RZ, 0x4, R33                      // wave = c >> 4 (0..5)
    LOP3.LUT R37, R33, 0x8, RZ, 0xc0, !PT
    SHF.R.U32.HI R37, RZ, 0x3, R37                      // half = (c >> 3) & 1
    LOP3.LUT R36, R33, 0x7, RZ, 0xc0, !PT               // j = c & 7
    SHF.L.U32 R38, R36, 0x2, RZ
    IADD3 R39, R38, UR58, RZ
    IADD3 R39, R39, UR57, RZ                            // tmem_lane = 32*wq + 4*j + r4
    SHF.R.U32.HI R40, RZ, 0x1, R35                      // blk = wave >> 1 (0..2)
    IMAD R40, R40, 0x1800, RZ                           // blk * 0x1800
    SHF.L.U32 R41, R39, 0x5, RZ                         // tmem_lane * 32
    LOP3.LUT R42, R35, 0x1, RZ, 0xc0, !PT               // wrel = wave & 1
    SHF.L.U32 R43, R42, 0x4, RZ                         // wrel * 16
    SHF.L.U32 R44, R37, 0x3, RZ                         // half * 8
    IADD3 R41, R41, R40, RZ
    IADD3 R41, R41, R43, RZ
    IADD3 R41, R41, R44, RZ                             // low_off
    SHF.L.U32 R45, R39, 0x4, RZ                         // tmem_lane * 16
    SHF.L.U32 R46, R42, 0x3, RZ                         // wrel * 8
    IADD3 R45, R45, R40, RZ
    IADD3 R45, R45, R46, RZ
    IADD3 R45, R45, 0x1000, RZ                          // nib_off
    IADD3 R64, P3, PT, R41, UR48, RZ
    IADD3.X R65, PT, PT, RZ, UR49, RZ, P3, !PT
    IADD3 R66, P3, PT, R45, UR48, RZ
    IADD3.X R67, PT, PT, RZ, UR49, RZ, P3, !PT
    @P1 LDG.E.64 R40, [R64.64]
    @P1 LDG.E.64 R42, [R66.64]
    SHF.R.W.U32 R48, R42, 0x4, R42
    SHF.R.W.U32 R49, R43, 0x4, R43
    ISETP.NE.U32.AND P3, PT, R37, RZ, PT
    SEL R50, R48, R42, P3
    SEL R51, R49, R43, P3
    MOV R52, UR38
    LOP3.LUT R50, R50, 0x87878787, RZ, 0xc0, !PT
    LOP3.LUT R51, R51, 0x87878787, RZ, 0xc0, !PT
    IADD3 R50, R50, R52, RZ
    IADD3 R51, R51, R52, RZ
    PRMT R44, R40.reuse, 0x5140, R50.reuse
    PRMT R45, R40, 0x7362, R50
    PRMT R46, R41.reuse, 0x5140, R51.reuse
    PRMT R47, R41, 0x7362, R51
    SHF.L.U32 R38, R33, 0x4, RZ
    @P1 STS.128 [R38+UR16+0x0480], R44
    IADD3 R33, R33, 0x20, RZ
    ISETP.LT.U32.AND P0, PT, R33, 0x60, PT
    VOTEU.ANY UP1, P0
    BRA.U UP1, f8_emb_decode_loop
    // 1-pass 32-lane escape patch into smem + 0x0480 (ZERO skipped escapes!).
    ULOP3.LUT UR37, UR61, 0xffffff, URZ, 0xc0, !UPT     // esc_cnt
    UIADD3 UR38, UPT, UPT, UR16, 0x0480, URZ
    MOV R33, R17
    f8_emb_esc_loop:
    ISETP.LT.U32.AND P0, PT, R33, UR37, PT
    VOTEU.ANY UP1, P0
    BRA.U !UP1, f8_emb_esc_done
    IADD3 R34, R33, UR60, RZ
    LEA R64, P2, R34, UR50, 0x2
    IADD3.X R65, PT, PT, RZ, UR51, RZ, P2, !PT
    @P0 LDG.E R35, [R64.64]
    SHF.R.U32.HI R36, RZ, 0xc, R35
    LOP3.LUT R36, R36, 0x3, RZ, 0xc0, !PT
    ISETP.EQ.U32.AND P2, PT, R36, UR57, P0
    LOP3.LUT R37, R35, 0xfff, RZ, 0xc0, !PT
    SHF.R.U32.HI R38, RZ, 0x10, R35
    SHF.L.U32 R37, R37, 0x1, RZ
    IADD3 R37, R37, UR38, RZ
    @P2 STS.U16 [R37], R38
    IADD3 R33, R33, 0x20, RZ
    BRA.U f8_emb_esc_loop
    f8_emb_esc_done:
    // Restore P3/P5 invariants for W8..11.
    ISETP.EQ.U32.AND P3, PT, RZ, UR18, P4
    ISETP.LT.U32.AND P5, PT, R17, 0x4, PT
    // Recompute next_step, next_parity, Die 0 ActSet dst, aux, wpe, ln_1_w[0].
    UIADD3 UR40, UPT, UPT, UR52, 0x1, URZ
    ULOP3.LUT UR41, UR40, 0x1, URZ, 0xc0, !UPT
    UISETP.EQ.U32.AND UP1, UPT, UR24, URZ, UPT
    USEL UR36, UR10, UR8, UP1
    USEL UR37, UR11, UR9, UP1
    UIMAD UR54, UR41, 0x30000, URZ
    UIADD3 UR54, UPT, UPT, UR54, 0x1000, URZ
    UIADD3 UR55, UPT, UPT, UR54, 0x02000, URZ
    UIADD3 UR59, UPT, UPT, UR54, 0x0f000, URZ
    LDCU.64 UR38, c[0x0][0x3b0]                         // aux ptr
    LDCU UR58, c[0x0][0x3f4]                            // pos
    UIADD3 UR58, UPT, UPT, UR58, UR40, URZ
    LDS R26, [UR16+0x1d8]                               // aux_offs[10] = wpe
    LDS R27, [UR16+0x1e0]                               // aux_offs[12] = ln_w_all
    UIMAD UR58, UR58, 0x600, URZ
    IADD3 R26, R26, UR58, RZ
    MOV R33, R17
    f8_emb_loop:
    ISETP.LT.U32.AND P1, PT, R33, 0x60, PT
    SHF.L.U32 R38, R33, 0x4, RZ
    @P1 LDS.128 R40, [R38+UR16+0x0480]                  // 8 decoded lossless BF16s wte
    IADD3 R39, R38, R26, RZ
    @P1 LDG.E.128 R44, [R39.U32+UR38]                   // 8 BF16s wpe
    IADD3 R39, R38, R27, RZ
    @P1 LDG.E.128 R64, [R39.U32+UR38]                   // 8 BF16s ln_1_w[0]
    LOP3.LUT R49, R40, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R48, R40, 0x10, RZ
    LOP3.LUT R35, R44, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R34, R44, 0x10, RZ
    @P1 FADD.FTZ R48, R48, R34
    @P1 FADD.FTZ R49, R49, R35
    LOP3.LUT R51, R41, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R50, R41, 0x10, RZ
    LOP3.LUT R35, R45, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R34, R45, 0x10, RZ
    @P1 FADD.FTZ R50, R50, R34
    @P1 FADD.FTZ R51, R51, R35
    LOP3.LUT R53, R42, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R52, R42, 0x10, RZ
    LOP3.LUT R35, R46, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R34, R46, 0x10, RZ
    @P1 FADD.FTZ R52, R52, R34
    @P1 FADD.FTZ R53, R53, R35
    LOP3.LUT R55, R43, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R54, R43, 0x10, RZ
    LOP3.LUT R35, R47, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R34, R47, 0x10, RZ
    @P1 FADD.FTZ R54, R54, R34
    @P1 FADD.FTZ R55, R55, R35
    LOP3.LUT R35, R64, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R34, R64, 0x10, RZ
    FMUL.FTZ R34, R48, R34
    FMUL.FTZ R35, R49, R35
    F2FP.BF16.F32.PACK_AB R68, R35, R34
    LOP3.LUT R35, R65, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R34, R65, 0x10, RZ
    FMUL.FTZ R34, R50, R34
    FMUL.FTZ R35, R51, R35
    F2FP.BF16.F32.PACK_AB R69, R35, R34
    LOP3.LUT R35, R66, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R34, R66, 0x10, RZ
    FMUL.FTZ R34, R52, R34
    FMUL.FTZ R35, R53, R35
    F2FP.BF16.F32.PACK_AB R70, R35, R34
    LOP3.LUT R35, R67, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R34, R67, 0x10, RZ
    FMUL.FTZ R34, R54, R34
    FMUL.FTZ R35, R55, R35
    F2FP.BF16.F32.PACK_AB R71, R35, R34
    HSET2.BF16_V2.EQ.AND R35, R68, RZ.H0_H0, PT
    LOP3.LUT R68, R68, 0x80008000, R35, 0xf8, !PT
    HSET2.BF16_V2.EQ.AND R35, R69, RZ.H0_H0, PT
    LOP3.LUT R69, R69, 0x80008000, R35, 0xf8, !PT
    HSET2.BF16_V2.EQ.AND R35, R70, RZ.H0_H0, PT
    LOP3.LUT R70, R70, 0x80008000, R35, 0xf8, !PT
    HSET2.BF16_V2.EQ.AND R35, R71, RZ.H0_H0, PT
    LOP3.LUT R71, R71, 0x80008000, R35, 0xf8, !PT
    IADD3 R39, R38, UR59, RZ
    @P1 STG.E.128.STRONG.GPU [R39.U32+UR36], R68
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
    SHF.L.U32 R38, R33, 0x5, RZ
    IADD3 R38, R38, UR55, RZ
    @P1 STG.E.128.STRONG.GPU [R38.U32+UR36], R48
    @P1 STG.E.128.STRONG.GPU [R38.U32+UR36+0x10], R52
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
    @P0 STG.E.64.STRONG.GPU [R38.U32+UR36+0x100], R40
    IADD3 R33, R33, 0x20, RZ
    ISETP.LT.U32.AND P0, PT, R33, 0x60, PT
    VOTEU.ANY UP1, P0
    BRA.U UP1, f8_emb_loop
    UIMAD UR55, UR53, 0x30000, URZ
    UIADD3 UR55, UPT, UPT, UR55, 0x1000, URZ
    MOV R34, UR55
    MOV R35, 0x1
    FENCE.VIEW.ASYNC.G
    @P4 STG.E.STRONG.GPU [R34.U32+UR10], R35
    @P4 STG.E.STRONG.GPU [R34.U32+UR8],  R35

    f8_w811_se_wait_amx:
    UIMAD UR55, UR53, 0x30000, URZ
    UIADD3 UR55, UPT, UPT, UR55, 0x1000, URZ
    MOV R27, UR55
    f8_w811_amx_loop:
    @P4 LDG.E.STRONG.GPU R34, [R27.U32+UR10]
    ISETP.NE.U32.AND P0, PT, R34, RZ, P4
    VOTEU.ANY UP1, P0
    BRA.U UP1, f8_w811_amx_ok
    NANOSLEEP 0x3f
    BRA.U f8_w811_amx_loop
    f8_w811_amx_ok:
    ULOP3.LUT UR39, UR52, 0xff, URZ, 0xc0, !UPT
    USHF.L.U32 UR39, UR39, 0x2, URZ
    MOV R26, UR39
    MOV R25, 0x1
    @P3 REDG.E.ADD.STRONG.GPU [R26.U32+UR10+0x200], R25
    BRA.U f8_tq_dequeue

    f8_w811_done_publish:
    UIMAD UR55, UR53, 0x30000, URZ
    UIADD3 UR55, UPT, UPT, UR55, 0x1000, URZ
    MOV R34, UR55
    MOV R35, 0x1
    FENCE.VIEW.ASYNC.G
    @P4 STG.E.STRONG.GPU [R34.U32+UR10], R35
    @P4 STG.E.STRONG.GPU [RZ.U32+UR10+0x100], R35
    BRA.U f8_teardown

    // =================================================================================================================
    // TEARDOWN: CTA Sync, TMEM Dealloc, Cooperative ActSet[last] Reset & Persistent Header Reset
    // =================================================================================================================
    f8_teardown:
    BAR.SYNC 0x0
    UISETP.EQ.U32.AND UP0, UPT, UR17, 0xc, UPT
    UMOV UR21, 0xffff0000
    LDC.64 R20, c[0x3][0x238]
    ISETP.EQ.U32.AND P0, PT, R16, 0x180, PT
    @UP0 UTCATOMSWS.AND URZ, UR21
    @P0 ATOMS.AND RZ, [UR16-0x3ac], R20
    @P0 ATOMS.AND RZ, [UR16-0x3a8], R21
    BAR.SYNC 0x0
    CCTL.IVALL
    ISETP.EQ.U32.AND P5, PT, R16, RZ, PT
    MOV R22, 0x1
    @P5 ATOMG.E.ADD.STRONG.GPU PT, RZ, [RZ.U32+UR10+0x180], R22
    f8_td_wait1:
    @P5 LDG.E.STRONG.GPU R26, [RZ.U32+UR10+0x180]
    ISETP.LT.U32.AND P0, PT, R26, UR6, P5
    @P0 BRA.U.ANY f8_td_wait1
    BAR.SYNC 0x0
    LDS R25, [UR16+0x254]                               // my_rank
    ULOP3.LUT UR20, URZ, 0x1, UR0, 0x44, !UPT
    UIMAD UR20, UR20, 0x30000, URZ
    UIADD3 UR20, UPT, UPT, UR20, 0x1000, URZ
    SHF.L.U32 R25, R25, 0x9, RZ
    IADD3 R25, R25, R16, RZ
    USHF.L.U32 UR29, UR6, 0x9, URZ
    f8_td_zero_last:
    ISETP.LT.U32.AND P0, PT, R25, 0x3000, PT
    SHF.L.U32 R28, R25, 0x4, RZ
    IADD3 R28, R28, UR20, RZ
    IADD3 R25, R25, UR29, RZ
    @P0 STG.E.128.STRONG.GPU [R28.U32+UR10], RZ
    @P0 BRA.U.ANY f8_td_zero_last
    FENCE.VIEW.ASYNC.G
    BAR.SYNC 0x0
    @P5 ATOMG.E.ADD.STRONG.GPU PT, R23, [RZ.U32+UR10+0x1c0], R22
    @P5 STS [UR16+0x260], R23
    BAR.SYNC 0x0
    LDS R24, [UR16+0x260]
    IADD3 R24, R24, 0x1, RZ
    ISETP.NE.U32.AND P0, PT, R24, UR6, PT
    @P0 EXIT
    ISETP.LT.U32.AND P0, PT, R16, 0x88, PT
    SHF.L.U32 R26, R16, 0x4, RZ
    @P0 STG.E.128.STRONG.GPU [R26.U32+UR10], RZ
    FENCE.VIEW.ASYNC.G
    EXIT;
  }
}
