// =====================================================================================================================
// GPT-2 124M Dual-Die Single-GPU (1x B200) — Selective LM-Only F8C12 + 3-Tier Zero-DRAM BF16 Layers (Pure SASS)
// =====================================================================================================================
// Full openai-community/gpt2 autoregressive decode (12L, H=768, FFN=3072, 12Q/12KV MHA, hd=64, 50,257 vocab padded
// to 50,272, tied wte, learned wpe max_ctx=1024, deferred-scalar 1-pass FP32 LayerNorm eps=1e-5, gelu_new via
// MUFU.TANH, proj biases) on a SINGLE NVIDIA B200 GPU (dual-die package, 2-Die Pipeline Parallelism):
//   - Die 0 owns L0..L5 (6 layers = 3,456 stages = 81.00 MiB) + LM half 0 (1,571 tiles = 36.82 MiB).
//   - Die 1 owns L6..L11 (6 layers = 3,456 stages = 81.00 MiB) + LM half 1 (1,571 tiles = 36.82 MiB).
//   - Uniform K=768 (6 full 16x128 waves = 48 TMEM cols = 24 KiB = 0x6000 B/stage, 0% padding, 0 half-waves).
//   - cluster_size=2 cooperative W15 (CTA 0: chunks 0..4+LM; CTA 1: ln1/ln2 + chunks 5..6 + final LN via STAS),
//     ZERO TMA descriptors, ZERO W13 engine, ZERO cross-die AllReduces! Only two tiny handoffs/step:
//     Die 0 L5 DOWN -> Die 1 L6 (~5 KiB), Die 1 L11 DOWN -> both dies LM (~1.9 KiB), plus STEP_END embed (~5 KiB).
//   - Pass 9 opts (REG=126, 0 spills, 2,570/2,586 insns): Split-K MHA (up to 5 splits) + 2-tile pipelined LM +
//     attn48 QKV rotation, clean R2:3 escape addr (no-B1 WAR fix), SMEM internal h_buf, hoisted cgb LDG.E.64.
//
// 3-Tier Zero-DRAM Weight Residency for ALL 12 Layers (static my_rank ownership, >=18 layer stages/SM on 70..78 SMs):
//   - ord 0..7   (TMEM-pinned, 192 KiB/SM): static tmem[128 + ord*48]; step>=1 skips W0..7 completely!
//   - ord 8..15  (SMEM-pinned, 192 KiB/SM): static smem[0x8000 + (ord-8)*0x6000], conflict-free 12x LDS.128!
//   - ord >= 16  (Persisting L2, <=54.75 MiB/die): desc[UR42] L2::evict_last + Mirror-Pin APW (<=124 MiB <=128 MiB)!
//   - Die 1 Mirror Pin: pin_idx = side==1 ? (my_total-1-ord) : ord packs both dies' L2 stages contiguously!
//   - LM head    (100%-lossless F8C12, ~12.0 bpw, EFL2): streams wte without evicting Zero-DRAM BF16 layers!
//   - 4-tok pipelined MHA (FMUL2/FFMA2/FMNMX3 + k_cur/v_cur overlap + kv_ev_thr=128).
//   - mode bits  : bit0=disable TMEM pin, bit1=disable SMEM pin (mode=3 -> pure L2-only ablation).
//   - Cold direct-TMEM dirty-mask escape patcher (UBMSK.W, zero skipped escapes) + F8C12 STEP_END embed decode.
//
// VERIFIED 1x B200 (Dual-Die Single-GPU, 78/70 SKU, cl=2, attn48, 5w+10t, 247,087,104 B raw BF16, diff=0.0 vs bf16):
//   c32_s16=111.31us (8,983.9 tok/s, 2.220 eq) | c32_s48=112.20us (8,912.7 tok/s, 2.202 eq)
//   c32_s127=116.78us (8,563.0 tok/s, 2.116 eq) | c512_s16=137.67us (7,264.0 eq=1.795) | c896_s127=142.91us (6,997.3)
//   NCU c32_s48 (1-launch): R=70.27 W=0.79 TOT=71.06 MB/st (-21.5% vs bf16), 0.627 TB/s act, 2.180 eq, L2=67.71%
//   chat --verify (33 tok): 112.13us (8,918.2 tok/s, 2.204 eq), eq_bf16=True (8/33 vs HF BF16)
//
// KERNEL ABI (c[0x0], 20 params, verified via cuobjdump on sm_100a):
//   0x380:w0  0x388:w1  0x390:lm0  0x398:lm1  0x3a0:aux  0x3a8:aux_offs  0x3b0:rw0  0x3b8:rw1
//   0x3c0:sm_side  0x3c8:logits_out  0x3d0:out_tokens  0x3d8:half_l  0x3dc:lm_tiles16  0x3e0:max_ctx
//   0x3e4:pos  0x3e8:token_id  0x3ec:num_steps  0x3f0:mode  0x3f8:em0  0x400:em1
//
// DYNAMIC SMEM (229,376 B = 0x38000 = 224 KiB <= 232,448 B opt-in max, base UR16):
//   0x0000..0x03ff : hardware mbarriers [0..50] (MkConst124M.mbar_init[64])
//                      [ 0.. 1] a_full[2]       (exp=4)        [ 2.. 3] a_empty[2]      (exp=1, ph1)
//                      [ 4.. 5] d_full[2]       (exp=1)        [ 6.. 7] d_empty[2]      (exp=4, ph1)
//                      [ 8..11] tq_full[4]      (exp=1)        [12..15] tq_empty[4]     (exp=13, ph1)
//                      [16]     w811_bar        (exp=4)        [17]     w011_bar        (exp=12, +0x088)
//                      [18]     (unused)               [19..20] layer_free[2]   (exp=1, ph1)
//                      [21..22] lm_free[2]      (exp=1, ph1)   [23..24] lm_act_full[2]  (exp=1)
//                      [25..38] act_full[2][7]  (exp=1)        [39..42] ln_st_ready[2][2](exp=1)
//                      [43..44] ln_st_lm_rdy[2] (exp=1)        [45]     w07_bar         (exp=8, +0x168)
//                      [46..47] cl_lfree[2]     (exp=2, +0x170)[48..49] cl_lmfree[2]    (exp=2, +0x180)
//                      [50]     cl_init_bar     (exp=1, +0x190)
//   0x0400..0x043f : tq[4] (4 x 16B TaskDesc ring)
//   0x0440..0x048b : aux_offs cache (19 x u32)
//   0x0500..0x067f : q_smem (+0x500), k_cur_smem (+0x580), v_cur_smem (+0x600)
//   0x0680..0x06bf : h_local[4] (internal SMEM residuals between O/DOWN within a die)
//   0x0700..0x077f : w07_save[8] (8 x 16B: save {dyn_idx, ord} across 12w MHA)
//   0x0780..0x078f : CTA scalars {die_sms, my_rank, n_steps, half_l}  (+0x07c0: teardown tmp)
//   0x0790..0x07cf : ln_st_smem[6] (6 x 8B: 0..3=layer[b*2+k], 4..5=lm[step&1])
//   0x0800..0x14bf : mha_merge[12] (12 x 272 B = 3,264 B)
//   0x1600..0x21ff : lm_act[2] (2 x 0x600 = 3,072 B)
//   0x2200..0x75ff : layer_act[2] (2 x 0x2a00: ln1/attn/ln2/mlp[0..3], each 0x600 = 1,536 B)
//   0x8000..0x37fff: smem_pin[0..7] (8 x 0x6000 = 192 KiB static weight cache)
//
// GLOBAL ActState (rw[side], base UR10:11 = rw_own, UR8:9 = rw_peer):
//   +0x0100: all_done  +0x0180: td_arr  +0x01c0: td_arr2  +0x0200..0x05ff: step_zero_arr[256]
//   +0x0680: argmax_peer[2] (u64)  +0x0700: die_best[2] (u64)  +0x0780: argmax_arr[2]  +0x0800: both_dies[2]
//   +0x0900..0x0fff: Step-1 profiler (+0xf80 t_end, +0xfa0..fe8 step_ts)
//   +0x1000: ActSet[step & 1] (stride 0x30000 = 192 KiB):
//     +0x00000: argmax_done (u32)
//     +0x00100: ln_part[13][64]  (u64, stride 0x200, 48 pairs/ln_idx)
//     +0x02000: h_buf[13][768]   (F32, stride 0x1000, +0.0f->-0.0f)
//     +0x0f000: h_scaled[13][768](BF16, stride 0x800, +0.0->-0.0)
//     +0x16000: qkv_out[6][2304] (BF16, stride 0x1400, [3(Q,K,V), 12, 64])
//     +0x1e000: attn_out[6][768] (BF16, stride 0x800, [12, 64])
//     +0x21000: mlp_act[6][3072] (BF16, stride 0x1800, 4 x 0x600)
//   +0x61000: KV cache [half_l, 12, 2(K,V), max_ctx, 64] BF16 (stride_pos=128 B)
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
    BRA.U UP0, pp_setup_w12_tmem
    BRA.U UP1, pp_setup_init_mbar

    // W0 counts die_sms, caches aux_offs[0..18] in SMEM +0x440, writes CTA scalars at +0x780.
    MOV R28, RZ                                         // die_sms = 0
    UIADD3 UR30, UPT, UPT, UR22, 0x100, URZ
    pp_setup_cnt_loop:
    LDG.E.U8.CONSTANT R26, [R17.U32+UR22]
    SHF.R.U32.HI R27, RZ, 0x7, R26
    UIADD3.64 UR22, UPT, UPT, UR22, 0x20, URZ
    UISETP.NE.U32.AND UP0, UPT, UR22, UR30, UPT
    ISETP.NE.U32.AND P0, PT, R26, 0xff, PT
    ISETP.EQ.U32.AND P0, PT, R27, UR24, P0
    VOTE.ANY R26, PT, P0
    POPC R26, R26
    IADD3 R28, R28, R26, RZ
    BRA.U UP0, pp_setup_cnt_loop
    LDCU.64 UR28, c[0x0][0x3a8]                         // aux_offs ptr
    ISETP.LT.U32.AND P0, PT, R17, 0x13, PT
    @P0 SHF.L.U32 R27, R17, 0x2, RZ
    @P0 LDG.E.CONSTANT R26, [R27.U32+UR28]
    @P0 STS [R27+UR16+0x440], R26
    UISETP.EQ.U32.AND UP0, UPT, UR0, URZ, UPT
    @UP0 UMOV UR0, 0x1
    UISETP.NE.U32.AND UP0, UPT, UR12, URZ, UPT          // ctarank != 0 skips cid claim
    BRA.U UP0, pp_setup_init_mbar
    MOV R25, 0x1
    @P4 ATOMG.E.ADD.STRONG.GPU PT, R29, [RZ.U32+UR10+0x080], R25
    SHFL.IDX PT, R29, R29, RZ, 0x1f
    SHF.L.U32 R29, R29, 0x1, RZ                         // my_rank = cid << 1
    MOV R30, UR0
    MOV R31, UR4
    @P4 STS.128 [UR16+0x780], R28                       // {die_sms, my_rank0, n_steps, half_l}
    BRA.U pp_setup_init_mbar

    pp_setup_w12_tmem:
    UMOV UR22, 0x10                                     // 16 x 32 = 512 TMEM cols
    pp_setup_tmem_retry:
    DEPBAR.LE SB0, 0x36
    UTCATOMSWS.FIND_AND_SET.ALIGN UP1, UR20, UR22       // claim all 512 cols (taddr == 0)
    BRA.U UP1, pp_setup_tmem_ok
    NANOSLEEP 0x64
    BRA.U pp_setup_tmem_retry
    pp_setup_tmem_ok:
    LDC.64 R22, c[0x3][0x230]                           // {0xffff, 0x1}
    @P4 ATOMS.OR RZ, [UR16-0x3ac], R22
    @P4 ATOMS.OR RZ, [UR16-0x3a8], R23
    UVIRTCOUNT.DEALLOC.SMPOOL 0x80
    @P4 STS.U8 [UR16-0x3a4], R23

    pp_setup_init_mbar:
    ISETP.LT.U32.AND P0, PT, R16, 0x33, PT              // init mbarriers [0..50]
    SHF.L.U32 R22, R16, 0x3, RZ
    @P0 LDC.64 R24, c[0x3][R22]
    @P0 STS.64 [R22+UR16], R24
    FENCE.VIEW.ASYNC.S
    SYNCS.CCTL.IVALL
    BAR.SYNC 0x0
    UCGABAR_ARV
    UCGABAR_WAIT
    CCTL.IVALL
    // CTA 0 sends {die_sms, (cid<<1)|1, n_steps, half_l} to CTA 1 +0x780 / mbar[50] (+0x190)
    UISETP.NE.U32.AND UP0, UPT, UR12, URZ, UPT
    BRA.U UP0, pp_setup_c1_wait_cid
    UISETP.NE.U32.AND UP0, UPT, UR17, URZ, UPT
    BRA.U UP0, pp_setup_cid_ready
    LDS.128 R28, [UR16+0x780]
    LOP3.LUT R29, R29, 0x1, RZ, 0xfc, !PT               // my_rank1 = (cid << 1) | 1
    ULOP3.LUT UR31, UR16, 0x00ffffff, URZ, 0xc0, !UPT
    UIADD3 UR31, UPT, UPT, UR31, 0x01000000, URZ        // peer rank-1 SMEM base
    UIADD3 UR32, UPT, UPT, UR31, 0x780, URZ
    MOV R26, UR32
    UIADD3 UR32, UPT, UPT, UR31, 0x190, URZ
    MOV R27, UR32
    MOV R25, 0x10
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R27+URZ], R25
    @P4 STAS.128 [R26.64], R28
    BRA.U pp_setup_cid_ready
    pp_setup_c1_wait_cid:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x190], RZ
    @!P0 BRA.U.ANY pp_setup_c1_wait_cid
    pp_setup_cid_ready:
    // Load persistent scalars & cache policies into URs shared across all engines.
    LDCU.64 UR42, c[0x3][0x228]                         // UR42:43 = l2_evict_last  {0, 0x14f00000}
    LDCU.64 UR44, c[0x3][0x220]                         // UR44:45 = l2_evict_first {0, 0x12f00000}
    LDS.128 R28, [UR16+0x780]                           // {die_sms, my_rank, n_steps, half_l}
    R2UR UR6, R28                                       // UR6 = die_sms
    R2UR UR25, R29                                      // UR25 = cluster-paired my_rank
    R2UR UR0, R30                                       // UR0 = n_steps (>= 1)
    // Compute UR7 = my_total_layer_stages - 1 for Die 1 Mirror Pin (attn48 schedule).
    UMOV UR30, URZ
    UISETP.GE.U32.AND UP1, UPT, UR25, 0x30, UPT         // r >= 48?
    UIADD3 UR31, UPT, UPT, UR25, -0x30, URZ             // r - 48
    UIADD3 UR32, UPT, UPT, UR6, -0x30, URZ              // S - 48
    @!UP1 UIADD3 UR31, UPT, UPT, UR25, UR32, URZ        // t0 = (r>=48) ? (r-48) : (r + S - 48)
    UISETP.LT.U32.AND UP0, UPT, UR31, 0x90, UPT         // QKV wave 0: t0 < 144
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ
    UISETP.GE.U32.AND UP1, UPT, UR31, 0xc, UPT          // UP1 = !is_attn (t0 >= 12)
    UIADD3 UR32, UPT, UPT, UR6, -0xc, URZ               // qkv_stride = S - 12
    UIADD3 UR31, UPT, UPT, UR31, UR32, URZ              // t0 + (S - 12)
    UISETP.LT.U32.AND UP0, UPT, UR31, 0x90, UP1         // QKV wave 1 (non-ATTN only!)
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ
    UIADD3 UR31, UPT, UPT, UR31, UR32, URZ              // t0 + 2*(S - 12)
    UISETP.LT.U32.AND UP0, UPT, UR31, 0x90, UP1         // QKV wave 2 (non-ATTN only!)
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ
    UISETP.LT.U32.AND UP0, UPT, UR25, 0xc0, UPT         // FC wave 0: r < 192
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ
    UIADD3 UR31, UPT, UPT, UR25, UR6, URZ               // r + S
    UISETP.LT.U32.AND UP0, UPT, UR31, 0xc0, UPT         // FC wave 1: r + S < 192
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ
    UIADD3 UR31, UPT, UPT, UR31, UR6, URZ               // r + 2*S
    UISETP.LT.U32.AND UP0, UPT, UR31, 0xc0, UPT         // FC wave 2: r + 2*S < 192
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x30, UPT         // O (+1) + DOWN (+4) iff r < 48
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x5, URZ
    UIMAD UR7, UR30, UR4, -0x1                          // UR7 = my_total_layer_stages - 1
    LDCU.U8 UR1, c[0x3][UR17+0x260]                     // warp_dispatch[warp]
    ULOP3.LUT UP0, URZ, UR1, 0x2, URZ, 0xc0, !UPT       // W8..11
    ULOP3.LUT UP1, URZ, UR1, 0x4, URZ, 0xc0, !UPT       // W12
    ULOP3.LUT UP2, URZ, UR1, 0x8, URZ, 0xc0, !UPT       // W13 (unused -> exit!)
    ULOP3.LUT UP3, URZ, UR1, 0x10, URZ, 0xc0, !UPT      // W14
    ULOP3.LUT UP4, URZ, UR1, 0x20, URZ, 0xc0, !UPT      // W15
    UMOV UR19, URZ                                      // tq_seq = 0 (W0..7, W8..11, W12, W14)
    BRA.U UP0, pp_eng_w811
    BRA.U UP1, pp_eng_w12
    BRA.U UP2, pp_w13_exit
    BRA.U UP3, pp_eng_w14
    BRA.U UP4, pp_eng_w15
    BRA.U pp_eng_w07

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
    IADD3 R12, P0, PT, R20, UR32, RZ
    IADD3.X R13, PT, PT, RZ, UR33, RZ, P0, !PT          // R12:13 = w_layers_own + lane128 * 32
    IADD3 R14, P0, PT, R20, UR34, RZ
    IADD3.X R15, PT, PT, RZ, UR35, RZ, P0, !PT          // R14:15 = lm_own + lane128 * 32 (low)
    IADD3 R10, P0, PT, R21, UR34, RZ
    IADD3.X R11, PT, PT, RZ, UR35, RZ, P0, !PT          // R10:11 = lm_own + lane128 * 16 (nib)
    MOV R20, R21                                        // R20 = smem_pin_lane_off (persistent!)
    USHF.L.U32 UR34, UR18, 0x3, URZ                     // q * 8
    MOV R18, UR34
    IADD3 R18, P0, PT, R18, UR36, RZ
    IADD3.X R19, PT, PT, RZ, UR37, RZ, P0, !PT          // R18:19 = em_own + q * 8 (LM meta)
    UIMAD.WIDE.U32 UR34, UR5, 0x20, UR36                // esc_pool_own = em_own + lm_tiles16 * 32
    MOV R122, UR34
    MOV R123, UR35
    UMOV UR26, URZ                                      // dyn_idx = 0 (monotonic across ALL steps!)
    UMOV UR27, URZ                                      // ord = 0 (resets to 0 on STEP_END!)
    UMOV UR28, URZ                                      // w011_bar_phase = 0 (12w MHA)
    // Fall straight into shared tq dequeue!

    // Shared tq[4] dequeue for W0..7 (0), W8..11 (2), W12 (4)
    pp_tq_dequeue:
    ULOP3.LUT UR38, UR19, 0x3, URZ, 0xc0, !UPT          // tq_slot = tq_seq & 3
    USHF.R.U32.HI UR39, URZ, 0x2, UR19                  // tq_lap = tq_seq >> 2
    ULEA UR38, UR38, UR16, 0x3                          // UR38 = &tq_full[slot] (+0x40)
    USHF.L.U32 UR39, UR39, 0x1f, URZ                    // expect_phase = lap << 31
    MOV R28, UR39
    pp_wait_tq_full:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR38+0x40], R28
    @!P0 BRA.U.ANY pp_wait_tq_full
    ULOP3.LUT UR50, UR19, 0x3, URZ, 0xc0, !UPT
    ULEA UR50, UR50, UR16, 0x4                          // &tq[slot] (+0x400, 16B stride)
    LDS.128 R28, [UR50+0x400]                           // {w0=kind|(step<<8)|(l<<24), w1=tile|(st<<16), w2=fl, w3=off}
    R2UR UR47, R28
    R2UR UR49, R29
    R2UR UR51, R30
    R2UR UR55, R31
    UIADD3 UR19, UPT, UPT, UR19, 0x1, URZ               // ++tq_seq
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR38+0x60], RZ   // tq_empty[slot] (+0x60)
    // Unpack td fields: UR47=kind, UR52=step, UR48=local_layer, UR49=tile_idx, UR50=stages, UR51=flags, UR55=w_off
    USHF.R.U32.HI UR52, URZ, 0x8, UR47
    ULOP3.LUT UR52, UR52, 0xffff, URZ, 0xc0, !UPT       // UR52 = step
    USHF.R.U32.HI UR48, URZ, 0x18, UR47                 // UR48 = local_layer (0..half_l-1)
    ULOP3.LUT UR47, UR47, 0xff, URZ, 0xc0, !UPT         // UR47 = kind
    USHF.R.U32.HI UR50, URZ, 0x10, UR49                 // UR50 = stages (1 or 4)
    ULOP3.LUT UR49, UR49, 0xffff, URZ, 0xc0, !UPT       // UR49 = tile_idx
    LDCU.U8 UR46, c[0x3][UR17+0x260]
    UISETP.EQ.U32.AND UP1, UPT, UR46, 0x4, UPT          // W12?
    UISETP.EQ.U32.AND UP2, UPT, UR46, 0x2, UPT          // W8..11?
    BRA.U UP1, pp_w12_dispatch
    BRA.U UP2, pp_w811_dispatch

    // ---- W0..7 task dispatch ----
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x7, UPT          // KIND_DONE
    BRA.U UP0, pp_teardown
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x6, UPT          // KIND_STEP_END
    BRA.U UP0, pp_w07_step_end
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x1, UPT          // KIND_ATTN
    BRA.U UP0, pp_w07_check_attn12
    UISETP.NE.U32.AND UP3, UPT, UR47, 0x5, UPT          // UP3 = is_layer (kind != KIND_LM)
    BRA.U !UP3, hyb_w07_lm_batch
    UISETP.NE.U32.AND UP4, UPT, UR52, URZ, UPT          // UP4 = (step > 0)
    ULOP3.LUT UP5, URZ, UR2, 0x1, URZ, 0xc0, !UPT       // UP5 = disable_tmem_pin
    ULOP3.LUT UP6, URZ, UR2, 0x2, URZ, 0xc0, !UPT       // UP6 = disable_smem_pin
    MOV R22, R12
    MOV R23, R13
    pp_w07_ptr_ok:
    MOV R24, UR55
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
    BRA.U UP1, pp_w07_next_stage
    // Dynamic stage: claim cur_dyn, advance dyn_idx for ALL W0..7 warps!
    UMOV UR35, UR26                                     // cur_dyn
    UIADD3 UR26, UPT, UPT, UR26, 0x1, URZ               // ++dyn_idx (matches W12!)
    ULOP3.LUT UR36, UR35, 0x1, URZ, 0xc0, !UPT          // owner_set = cur_dyn & 1
    UISETP.EQ.U32.AND UP1, UPT, UR36, UR20, UPT         // my_set == owner_set?
    BRA.U !UP1, pp_w07_next_stage
    // Compute a_slot = my_set (0..1), a_lap = cur_dyn >> 1, tmem_col = pin ? (128+pin_idx*48) : (my_set*48)
    USHF.R.U32.HI UR37, URZ, 0x1, UR35                  // a_lap = cur_dyn >> 1
    UIMAD UR54, UR20, 0x30, URZ                         // dynamic tmem_col = my_set * 48
    UIMAD UR38, UR29, 0x30, URZ
    UIADD3 UR38, UPT, UPT, UR38, 0x80, URZ
    @UP0 UMOV UR54, UR38                                // static TMEM pin: 128 + pin_idx * 48
    ULEA UR34, UR20, UR16, 0x3                          // &a_full (+0x00), &a_empty (+0x10)
    // SMEM-pin check: is_layer && pin_idx in 8..15 && !disable_smem_pin
    UISETP.GE.U32.AND UP1, UPT, UR29, 0x8, UP3
    UISETP.LT.U32.AND UP1, UPT, UR29, 0x10, UP1
    UPLOP3.LUT UP1, UPT, UP1, !UP6, UPT, 0xc0, 0x0      // UP1 = use_smem_pin
    UPLOP3.LUT UP2, UPT, UP1, UP4, UPT, 0xc0, 0x0       // UP2 = smem_pin_hit (step > 0 -> 12x LDS.128!)
    BRA.U UP2, pp_w07_load_smem_pin
    // Global BF16 load (6x LDG.E.256 = 24 KiB): L2 evict_last for pin_idx>=16, evict_first for pins/LM!
    UISETP.GE.U32.AND UP2, UPT, UR29, 0x10, UP3         // UP2 = is_layer && pin_idx >= 16 (persisting L2!)
    // On ablation mode (bit0 or bit1 set), treat all layers as persisting L2!
    UPLOP3.LUT UP0, UPT, UP5, UP6, UPT, 0xfc, 0x0
    UPLOP3.LUT UP2, UPT, UP2, UP0, UP3, 0xf8, 0x0       // is_layer && (pin_idx>=16 || any_disable_pin)
    BRA.U UP2, pp_w07_ldg_evict_last
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R36, R32, desc[UR44][R22.64] {S4 W4 R- B0,1,2,3,4,5}
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R44, R40, desc[UR44][R22.64+0x1000] {S4 W4 R- B-}
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R52, R48, desc[UR44][R22.64+0x2000] {S4 W4 R- B-}
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R60, R56, desc[UR44][R22.64+0x3000] {S4 W4 R- B-}
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R68, R64, desc[UR44][R22.64+0x4000] {S4 W4 R- B-}
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R76, R72, desc[UR44][R22.64+0x5000] {S1 W4 R- B-}
    BRA.U pp_w07_ldg_done
    pp_w07_ldg_evict_last:
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R36, R32, desc[UR42][R22.64] {S4 W4 R- B0,1,2,3,4,5}
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R44, R40, desc[UR42][R22.64+0x1000] {S4 W4 R- B-}
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R52, R48, desc[UR42][R22.64+0x2000] {S4 W4 R- B-}
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R60, R56, desc[UR42][R22.64+0x3000] {S4 W4 R- B-}
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R68, R64, desc[UR42][R22.64+0x4000] {S4 W4 R- B-}
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R76, R72, desc[UR42][R22.64+0x5000] {S1 W4 R- B-}
    pp_w07_ldg_done:
    // Step 0 SMEM-pin fill: store conflict-free [6 waves, 2 halves, 128 lanes, 16B] to smem_pin[pin_idx - 8]!
    BRA.U !UP1, pp_w07_wait_ae_prep
    UIADD3 UR38, UPT, UPT, UR29, -0x8, URZ
    UIMAD UR38, UR38, 0x6000, UR16
    UIADD3 UR38, UPT, UPT, UR38, 0x8000, URZ            // &smem_pin[pin_idx - 8]
    STS.128 [R20+UR38], R32 {S4 W- R5 B4}
    STS.128 [R20+UR38+0x0800], R36 {S4 W- R5 B-}
    STS.128 [R20+UR38+0x1000], R40 {S4 W- R5 B-}
    STS.128 [R20+UR38+0x1800], R44 {S4 W- R5 B-}
    STS.128 [R20+UR38+0x2000], R48 {S4 W- R5 B-}
    STS.128 [R20+UR38+0x2800], R52 {S4 W- R5 B-}
    STS.128 [R20+UR38+0x3000], R56 {S4 W- R5 B-}
    STS.128 [R20+UR38+0x3800], R60 {S4 W- R5 B-}
    STS.128 [R20+UR38+0x4000], R64 {S4 W- R5 B-}
    STS.128 [R20+UR38+0x4800], R68 {S4 W- R5 B-}
    STS.128 [R20+UR38+0x5000], R72 {S4 W- R5 B-}
    STS.128 [R20+UR38+0x5800], R76 {S1 W- R5 B-}
    BRA.U pp_w07_wait_ae_prep

    pp_w07_load_smem_pin:
    // Step >= 1 SMEM-pin hit: 12x conflict-free LDS.128 -> ZERO L2/DRAM traffic!
    UIADD3 UR38, UPT, UPT, UR29, -0x8, URZ
    UIMAD UR38, UR38, 0x6000, UR16
    UIADD3 UR38, UPT, UPT, UR38, 0x8000, URZ            // &smem_pin[pin_idx - 8]
    LDS.128 R32, [R20+UR38] {S2 W2 R- B0,1,2,3,4,5}
    LDS.128 R36, [R20+UR38+0x0800] {S2 W2 R- B-}
    LDS.128 R40, [R20+UR38+0x1000] {S2 W2 R- B-}
    LDS.128 R44, [R20+UR38+0x1800] {S2 W2 R- B-}
    LDS.128 R48, [R20+UR38+0x2000] {S2 W2 R- B-}
    LDS.128 R52, [R20+UR38+0x2800] {S2 W2 R- B-}
    LDS.128 R56, [R20+UR38+0x3000] {S2 W2 R- B-}
    LDS.128 R60, [R20+UR38+0x3800] {S2 W2 R- B-}
    LDS.128 R64, [R20+UR38+0x4000] {S2 W2 R- B-}
    LDS.128 R68, [R20+UR38+0x4800] {S2 W2 R- B-}
    LDS.128 R72, [R20+UR38+0x5000] {S2 W2 R- B-}
    LDS.128 R76, [R20+UR38+0x5800] {S1 W2 R- B-}

    pp_w07_wait_ae_prep:
    USHF.L.U32 UR37, UR37, 0x1f, URZ                    // expect_phase = a_lap << 31
    MOV R24, UR37
    pp_w07_wait_ae:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR34+0x10], R24 // a_empty[my_set] (+0x10)
    @!P0 BRA.U.ANY pp_w07_wait_ae
    STTM.x32 tmem[UR54], R32                            // Store waves 0..3 -> TMEM
    STTM.x16 tmem[UR54+0x20], R64                       // Store waves 4..5 -> TMEM
    FENCE.VIEW.ASYNC.T
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR34], RZ        // Signal a_full[my_set] (+0x00)
    pp_w07_next_stage:
    @UP3 UIADD3 UR27, UPT, UPT, UR27, 0x1, URZ          // ++ord (layers ONLY; NOT LM!)
    UIADD3 UR31, UPT, UPT, UR31, -0x1, URZ
    IADD3 R22, P0, PT, R22, 0x6000, RZ                  // next stage (+24 KiB for DOWN 4-stage tasks)
    IADD3.X R23, PT, PT, R23, RZ, RZ, P0, !PT
    UISETP.NE.U32.AND UP0, UPT, UR31, URZ, UPT
    BRA.U UP0, pp_w07_stage_loop
    BRA.U pp_tq_dequeue

    // ---- Simple 1-Task Batched F8C12 LM Streamer (ELL2 em0, ping-pong, R2:3 esc, tight {S1 Y}, NO prefetch) ----
    pp_w07_step_end:
    // Ensure step-0 smem_pin[0..7] writes by W0..3 and W4..7 are visible to both warp-sets for steps >= 1!
    UISETP.EQ.U32.AND UP0, UPT, UR52, URZ, UPT
    BRA.U !UP0, pp_w07_step_end_done
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x168], RZ  // w07_bar (mbar 45, exp=8)
    pp_w07_se_bar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x168], RZ
    @!P0 BRA.U.ANY pp_w07_se_bar
    pp_w07_step_end_done:
    UMOV UR27, URZ                                      // Reset ord = 0 for next step (dyn_idx stays monotonic!)
    BRA.U pp_tq_dequeue

    pp_w07_check_attn12:
    LDCU UR35, c[0x0][0x3e4]                            // pos
    UIADD3 UR35, UPT, UPT, UR35, UR52, URZ              // cur_pos = pos + step
    UISETP.GE.U32.AND UP0, UPT, UR35, 0x80, UPT         // cur_pos >= 128 -> 12w MHA!
    BRA.U !UP0, pp_tq_dequeue
    MOV R24, UR26
    MOV R25, UR27
    ULEA UR36, UR17, UR16, 0x4                          // &w07_save[warp] (+0x700, 16B stride)
    @P4 STS.64 [UR36+0x700], R24                        // Save {dyn_idx, ord}
    BRA.U pp_mha_4w

    // =================================================================================================================
    // ENGINE 2: [W12] tcgen05 Tensor Core Engine (6 full waves, TMEM-pin fast path + 2-slot D ring)
    //   Persistent URs: UR14=act_seen_mask (7b), UR15=lm_seen_step, UR20=dyn_idx, UR21=ord, UR22=d_idx,
    //                   UR25=act_seen_epoch, UR27=done_epoch, UR28=done_lm_step, UR29=max_free_ep, UR30=max_free_lm,
    //                   UR54:55=idesc, UR57=0
    // =================================================================================================================
    pp_eng_w12:
    LDCU.128 UR40, c[0x3][0x210]                        // UR41=UR43=0x4008
    UMOV UR45, 0x4008
    UMOV UR47, 0x4008
    LDCU.64 UR54, c[0x3][0x200]                         // {0, 0x08020490}
    ULOP3.LUT UR12, UR16, 0x00ffffff, URZ, 0xc0, !UPT   // strip cluster rank bit 24
    USHF.R.U32.HI UR12, URZ, 0x4, UR12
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
    BRA.U pp_tq_dequeue

    pp_w12_dispatch:
    UMOV UR32, UR47                                     // Save td.kind before restoring B[3] desc hi
    UMOV UR47, 0x4008
    LDCU.64 UR54, c[0x3][0x200]                         // Restore idesc {0, 0x08020490} (clobbered by tq_dequeue)
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x1, UPT          // KIND_ATTN -> skip
    BRA.U UP0, pp_tq_dequeue
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x7, UPT          // UP0 = KIND_DONE
    UISETP.EQ.U32.AND UP1, UPT, UR32, 0x6, UPT          // UP1 = KIND_STEP_END
    UPLOP3.LUT UP2, UPT, UP0, UP1, UPT, 0xfc, 0x0       // UP2 = DONE || STEP_END
    UISETP.EQ.U32.AND UP3, UPT, UR32, 0x5, UPT          // UP3 = KIND_LM
    UIMAD UR34, UR52, UR4, UR48                         // cur_epoch = step * half_l + local_layer
    UMOV UR35, UR52                                     // target_lm = step
    @UP2 UIADD3 UR35, UPT, UPT, UR52, 0x1, URZ          // STEP_END/DONE: target_lm = step + 1
    UIMAD UR38, UR35, UR4, URZ
    @UP2 UMOV UR34, UR38                                // STEP_END/DONE: target_ep = target_lm * half_l
    // Free finished ring slots (mbar 19..20 layer_free[2] at +0x098; mbar 21..22 lm_free[2] at +0x0a8)
    pp_w12_free_layer_loop:
    UIADD3 UR36, UPT, UPT, UR27, 0x1, URZ
    UISETP.LT.AND UP4, UPT, UR36, UR34, UPT
    UISETP.LT.AND UP4, UPT, UR36, UR29, UP4
    @UP4 UMOV UR27, UR36
    @UP4 ULOP3.LUT UR56, UR36, 0x1, URZ, 0xc0, !UPT
    @UP4 ULEA UR56, UR56, UR16, 0x3
    @UP4 UIADD3 UR56, UPT, UPT, UR56, 0x098, URZ
    @UP4 UTCBAR [UR56], URZ
    BRA.U UP4, pp_w12_free_layer_loop
    pp_w12_free_lm_loop:
    UIADD3 UR36, UPT, UPT, UR28, 0x1, URZ
    UISETP.LT.AND UP4, UPT, UR36, UR35, UPT
    UISETP.LT.AND UP4, UPT, UR36, UR30, UP4
    @UP4 UMOV UR28, UR36
    @UP4 ULOP3.LUT UR56, UR36, 0x1, URZ, 0xc0, !UPT
    @UP4 ULEA UR56, UR56, UR16, 0x3
    @UP4 UIADD3 UR56, UPT, UPT, UR56, 0x0a8, URZ
    @UP4 UTCBAR [UR56], URZ
    BRA.U UP4, pp_w12_free_lm_loop
    BRA.U UP0, pp_teardown
    @UP1 UMOV UR21, URZ                                 // STEP_END: reset ord = 0 for next step!
    BRA.U UP1, pp_tq_dequeue                            // STEP_END: done
    // Update act_seen_mask (layer 7b UR14) and lm_seen_step (UR15) BEFORE UR52 is reused as D TMEM col!
    UISETP.NE.U32.AND UP4, UPT, UR34, UR25, !UP3
    @UP4 UMOV UR25, UR34
    @UP4 UMOV UR14, URZ
    UMOV UR13, URZ                                      // UR13 = lm_seen_hit (1 if LM & already waited)
    UISETP.EQ.U32.AND UP4, UPT, UR52, UR15, UP3
    @UP4 UMOV UR13, 0x1
    UISETP.NE.U32.AND UP4, UPT, UR52, UR15, UP3
    @UP4 UMOV UR15, UR52
    // cid_base & k_mask: QKV=0/0, O=1/0, FC=2/0, DOWN=3/3, LM=0/0
    UMOV UR60, URZ                                      // cid_base = 0 (QKV/LM)
    UMOV UR61, URZ                                      // k_mask = 0 (1 stage)
    UISETP.EQ.U32.AND UP4, UPT, UR32, 0x2, UPT
    @UP4 UMOV UR60, 0x1                                 // O: cid=1
    UISETP.EQ.U32.AND UP4, UPT, UR32, 0x3, UPT
    @UP4 UMOV UR60, 0x2                                 // FC: cid=2
    UISETP.EQ.U32.AND UP4, UPT, UR32, 0x4, UPT
    @UP4 UMOV UR60, 0x3                                 // DOWN: cid=3..6
    @UP4 UMOV UR61, 0x3                                 // DOWN: k_mask = 3 (4 stages)
    // Layer ring slot & base vs LM ring slot & base
    ULOP3.LUT UR36, UR34, 0x1, URZ, 0xc0, !UPT          // b_layer = epoch & 1
    USHF.R.U32.HI UR37, URZ, 0x1, UR34                  // lap_layer = epoch >> 1
    UIMAD UR35, UR36, 0x38, UR16
    UIADD3 UR35, UPT, UPT, UR35, 0x0c8, URZ             // &act_full[b_layer][0] (mbar 25 + b*7)
    UIMAD UR38, UR36, 0x2a0, URZ
    UIADD3 UR38, UPT, UPT, UR38, 0x220, URZ             // layer_act[b_layer] desc_off (0x2200+b*0x2a00 >> 4)
    @UP3 ULOP3.LUT UR36, UR52, 0x1, URZ, 0xc0, !UPT     // b_lm = step & 1
    @UP3 USHF.R.U32.HI UR37, URZ, 0x1, UR52             // lap_lm = step >> 1
    @UP3 ULEA UR35, UR36, UR16, 0x3
    @UP3 UIADD3 UR35, UPT, UPT, UR35, 0x0b8, URZ        // &lm_act_full[b_lm] (mbar 23 + b)
    UIMAD UR39, UR36, 0x60, URZ
    UIADD3 UR39, UPT, UPT, UR39, 0x160, URZ
    @UP3 UMOV UR38, UR39                                // lm_act[b_lm] desc_off (0x1600+b*0x600 >> 4)
    USHF.L.U32 UR37, UR37, 0x1f, URZ
    UIADD3 UR38, UPT, UPT, UR38, UR12, URZ              // full SMEM gdesc lo base
    MOV R33, UR37                                       // act_full phase bit
    UMOV UR31, UR50                                     // stages_in_task (1 or 4)
    UMOV UR39, URZ                                      // c = 0
    UISETP.NE.U32.AND UP6, UPT, UR52, URZ, UPT          // UP6_save = (step > 0)

    pp_w12_stage_loop:
    UIADD3 UR53, UPT, UPT, UR60, UR39, URZ              // cid = cid_base + c
    USHF.L.U32 UR36, UR53, 0x2, URZ
    LDCU UR36, c[0x3][UR36+0x270]                       // cid_desc_off[cid] (0 for LM!)
    @UP3 UMOV UR36, URZ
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
    UIADD3 UR42, UPT, UPT, UR40, 0x10, URZ
    UIADD3 UR44, UPT, UPT, UR40, 0x20, URZ
    UIADD3 UR46, UPT, UPT, UR40, 0x30, URZ
    ULOP3.LUT UR36, UR22, 0x1, URZ, 0xc0, !UPT          // d_slot = d_idx & 1
    USHF.R.U32.HI UR37, URZ, 0x1, UR22                  // d_lap = d_idx >> 1
    ULEA UR52, UR36, 0x60, 0x4                          // D TMEM col = 96 + d_slot * 16
    ULEA UR33, UR36, UR16, 0x3                          // &d_full (+0x20), &d_empty (+0x30)
    USHF.L.U32 UR37, UR37, 0x1f, URZ
    MOV R32, UR37                                       // d_empty phase
    // Dynamic a_slot/a_lap vs static TMEM pin
    ULOP3.LUT UR36, UR20, 0x1, URZ, 0xc0, !UPT          // a_slot = dyn_idx & 1
    USHF.R.U32.HI UR37, URZ, 0x1, UR20                  // a_lap = dyn_idx >> 1
    UIMAD UR48, UR36, 0x30, URZ                         // dynamic A col = a_slot * 48
    UIMAD UR49, UR26, 0x30, URZ
    UIADD3 UR49, UPT, UPT, UR49, 0x80, URZ
    @UP4 UMOV UR48, UR49                                // static TMEM pin: 128 + pin_idx * 48
    ULEA UR56, UR36, UR16, 0x3                          // &a_full (+0x00), &a_empty (+0x10)
    USHF.L.U32 UR37, UR37, 0x1f, URZ
    MOV R34, UR37                                       // a_full phase
    // Wait d_empty iff c == 0 || KIND_LM
    UISETP.EQ.U32.AND UP4, UPT, UR39, URZ, UPT
    UPLOP3.LUT UP4, UPT, UP4, UP3, UPT, 0xfc, 0x0
    BRA.U !UP4, pp_w12_d_ok
    pp_w12_wait_de:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR33+0x30], R32 // d_empty[d_slot] (+0x30)
    @!P0 BRA.U.ANY pp_w12_wait_de
    pp_w12_d_ok:
    // Wait a_full iff NOT tmem_pin_hit
    BRA.U UP5, pp_w12_a_ok
    pp_w12_wait_af:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR56], R34      // a_full[a_slot] (+0x00)
    @!P0 BRA.U.ANY pp_w12_wait_af
    pp_w12_a_ok:
    // Check seen mask (layer 7b UR14 vs LM flag UR13)
    UISETP.NE.U32.AND UP4, UPT, UR13, URZ, UP3
    BRA.U UP4, pp_w12_act_ready
    BRA.U UP3, pp_w12_wait_act_cold
    UBMSK UR37, UR53, 0x1
    ULOP3.LUT UP4, URZ, UR14, UR37, URZ, 0xc0, !UPT
    ULOP3.LUT UR14, UR14, UR37, URZ, 0xfc, !UPT
    BRA.U !UP4, pp_w12_wait_act_cold
    pp_w12_act_ready:
    // 6 full-wave UTCHMMA (wave 0 clears D iff c==0 || KIND_LM; waves 1..5 accumulate!)
    UISETP.NE.U32.AND UP4, UPT, UR39, URZ, !UP3         // accum = (c != 0) && !KIND_LM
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
    // Release a_empty iff NOT tmem_pin_hit & advance dyn_idx
    UIADD3 UR56, UPT, UPT, UR56, 0x10, URZ              // &a_empty[a_slot] (+0x10)
    @!UP5 UTCBAR [UR56], URZ
    @!UP5 UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ         // ++dyn_idx
    @!UP3 UIADD3 UR21, UPT, UPT, UR21, 0x1, URZ         // ++ord (layers ONLY)
    // Commit d_full iff c == k_mask || KIND_LM
    UISETP.EQ.U32.AND UP4, UPT, UR39, UR61, UPT
    UPLOP3.LUT UP4, UPT, UP4, UP3, UPT, 0xfc, 0x0
    UIADD3 UR33, UPT, UPT, UR33, 0x20, URZ              // &d_full[d_slot] (+0x20)
    @UP4 UTCBAR [UR33], URZ
    @UP4 UIADD3 UR22, UPT, UPT, UR22, 0x1, URZ          // ++d_idx
    UIADD3 UR39, UPT, UPT, UR39, 0x1, URZ
    UISETP.LT.U32.AND UP4, UPT, UR39, UR31, UPT
    BRA.U UP4, pp_w12_stage_loop
    BRA.U pp_tq_dequeue
    pp_w12_wait_act_cold:
    @!UP3 ULEA UR53, UR53, UR35, 0x3                    // &act_full[b_layer][cid]
    @UP3  UMOV UR53, UR35                               // &lm_act_full[b_lm]
    pp_w12_wait_act_poll:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR53], R33
    @!P0 BRA.U.ANY pp_w12_wait_act_poll
    @UP3 UMOV UR13, 0x1                                 // LM act ready for remaining tiles!
    BRA.U pp_w12_act_ready

    // =================================================================================================================
    // ENGINE 3: [W14] Static my_rank 2-Die PP Task Feeder (single-loop state machine, ZERO ATOMG tickets!)
    //   State UR32: 0=QKV(144), 1=ATTN(<12), 2=O(<48), 3=FC(192), 4=DOWN(<48, 4st), 5=LM(lm_tiles16), 6=SE/DONE
    // =================================================================================================================
    pp_eng_w14:
    UMOV UR21, URZ                                      // my_lm_cnt
    UMOV UR31, UR25
    pp_w14_lm_cnt:
    UISETP.LT.U32.AND UP0, UPT, UR31, UR5, UPT
    @UP0 UIADD3 UR21, UPT, UPT, UR21, 0x1, URZ
    @UP0 UIADD3 UR31, UPT, UPT, UR31, UR6, URZ
    BRA.U UP0, pp_w14_lm_cnt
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
    UISETP.EQ.U32.AND UP0, UPT, UR32, URZ, UPT
    BRA.U !UP0, pp_w14_chk_attn
    UISETP.LT.U32.AND UP0, UPT, UR31, 0x90, UPT         // QKV: t < 144?
    BRA.U !UP0, pp_w14_to_attn
    UMOV UR47, URZ
    UIADD3 UR49, UPT, UPT, UR31, 0x10000, URZ
    UMOV UR51, URZ
    UIMAD UR55, UR31, 0x60, UR30
    UISETP.LT.U32.AND UP0, UPT, UR22, 0xc, UPT          // my_qkv_t0 < 12 (SM 48..59)?
    UIADD3 UR34, UPT, UPT, UR6, -0xc, URZ               // stride = die_sms - 12
    @!UP0 UIADD3 UR31, UPT, UPT, UR31, UR34, URZ        // SM 12..S-1: t += die_sms - 12
    @UP0  UMOV UR31, 0x90                               // SM 0..11: 1 Q tile -> ATTN immediately!
    BRA.U pp_w14_do_push
    pp_w14_to_attn:
    UMOV UR32, 0x1
    pp_w14_chk_attn:
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x1, UPT
    BRA.U !UP0, pp_w14_chk_o
    UMOV UR32, 0x2
    LDCU UR33, c[0x0][0x3e4]                            // pos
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
    UISETP.LT.U32.AND UP0, UPT, UR22, UR35, UPT
    BRA.U !UP0, pp_w14_chk_o
    UMOV UR36, URZ                                      // sp = qkv_t0 / 12
    UMOV UR37, UR22                                     // hd = qkv_t0 % 12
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
    BRA.U pp_w14_do_push
    pp_w14_chk_o:
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x2, UPT
    BRA.U !UP0, pp_w14_chk_fc
    UMOV UR32, 0x3
    UMOV UR31, UR25
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x30, UPT         // O: my_rank < 48?
    BRA.U !UP0, pp_w14_chk_fc
    UMOV UR47, 0x2
    UIADD3 UR49, UPT, UPT, UR25, 0x10000, URZ
    UMOV UR51, URZ
    UIMAD UR55, UR25, 0x60, UR30
    UIADD3 UR55, UPT, UPT, UR55, 0x3600, URZ
    BRA.U pp_w14_do_push
    pp_w14_chk_fc:
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x3, UPT
    BRA.U !UP0, pp_w14_chk_down
    UISETP.LT.U32.AND UP0, UPT, UR31, 0xc0, UPT         // FC: t < 192?
    BRA.U !UP0, pp_w14_to_down
    UMOV UR47, 0x3
    UIADD3 UR49, UPT, UPT, UR31, 0x10000, URZ
    UMOV UR51, URZ
    UIMAD UR55, UR31, 0x60, UR30
    UIADD3 UR55, UPT, UPT, UR55, 0x4800, URZ
    UIADD3 UR31, UPT, UPT, UR31, UR6, URZ
    BRA.U pp_w14_do_push
    pp_w14_to_down:
    UMOV UR32, 0x4
    pp_w14_chk_down:
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x4, UPT
    BRA.U !UP0, pp_w14_chk_lm
    // Advance layer & state now (either emit DOWN or skip straight to next layer/LM).
    UMOV UR34, UR23                                     // save layer for DOWN emit
    UIMAD UR33, UR23, 0xd800, URZ
    UIADD3 UR23, UPT, UPT, UR23, 0x1, URZ
    UISETP.LT.U32.AND UP1, UPT, UR23, UR4, UPT
    @UP1  UMOV UR32, URZ                                // next layer -> QKV
    @!UP1 UMOV UR32, 0x5                                // all layers done -> LM
    @UP1  UMOV UR31, UR22                               // next layer QKV starts at my_qkv_t0
    @!UP1 UMOV UR31, UR25                               // LM starts at my_rank
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x30, UPT         // DOWN: my_rank < 48?
    BRA.U !UP0, pp_w14_task_loop
    // Emit DOWN for saved layer UR34 (pack w0 with UR34, keep UR23 advanced!).
    UMOV UR47, 0x4
    UIADD3 UR49, UPT, UPT, UR25, 0x40000, URZ
    UMOV UR51, URZ
    UIMAD UR55, UR25, 0x180, UR33
    UIADD3 UR55, UPT, UPT, UR55, 0x9000, URZ
    USHF.L.U32 UR36, UR20, 0x8, URZ
    ULOP3.LUT UR36, UR47, UR36, URZ, 0xfc, !UPT
    USHF.L.U32 UR37, UR34, 0x18, URZ
    ULOP3.LUT UR36, UR36, UR37, URZ, 0xfc, !UPT
    BRA.U pp_w14_push_w0_ready
    pp_w14_chk_lm:
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x5, UPT
    BRA.U !UP0, pp_w14_emit_se
    UMOV UR32, 0x6                                      // ONE batched KIND_LM task/SM/step!
    UISETP.EQ.U32.AND UP0, UPT, UR21, URZ, UPT
    BRA.U UP0, pp_w14_emit_se
    UMOV UR47, 0x5
    USHF.L.U32 UR49, UR21, 0x10, URZ
    ULOP3.LUT UR49, UR49, UR25, URZ, 0xfc, !UPT         // (n_tiles << 16) | my_rank
    UMOV UR51, URZ
    UMOV UR55, URZ
    BRA.U pp_w14_do_push
    pp_w14_emit_se:
    UIADD3 UR35, UPT, UPT, UR0, -0x1, URZ
    UISETP.EQ.U32.AND UP5, UPT, UR20, UR35, UPT         // is_last_step?
    UMOV UR47, 0x6                                      // KIND_STEP_END
    @UP5 UMOV UR47, 0x7                                 // KIND_DONE
    UMOV UR49, URZ
    UMOV UR51, URZ
    UMOV UR55, URZ
    // Pack w0 using current UR20 before advancing to next step!
    USHF.L.U32 UR36, UR20, 0x8, URZ
    ULOP3.LUT UR36, UR47, UR36, URZ, 0xfc, !UPT
    @!UP5 UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ
    UMOV UR23, URZ
    UMOV UR32, URZ
    UMOV UR31, UR22
    BRA.U pp_w14_push_w0_ready

    pp_w14_do_push:
    USHF.L.U32 UR36, UR20, 0x8, URZ
    ULOP3.LUT UR36, UR47, UR36, URZ, 0xfc, !UPT
    USHF.L.U32 UR37, UR23, 0x18, URZ
    ULOP3.LUT UR36, UR36, UR37, URZ, 0xfc, !UPT
    pp_w14_push_w0_ready:
    // Wait tq_empty[slot] (mbar 12..15 at +0x60)
    ULOP3.LUT UR40, UR19, 0x3, URZ, 0xc0, !UPT
    USHF.R.U32.HI UR41, URZ, 0x2, UR19
    USHF.L.U32 UR41, UR41, 0x1f, URZ
    ULEA UR40, UR40, UR16, 0x3
    MOV R25, UR41
    pp_w14_wait_te:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR40+0x60], R25
    @!P0 BRA.U.ANY pp_w14_wait_te
    MOV R28, UR36
    MOV R29, UR49
    MOV R30, UR51
    MOV R31, UR55
    ULOP3.LUT UR36, UR19, 0x3, URZ, 0xc0, !UPT
    ULEA UR36, UR36, UR16, 0x4
    @P4 STS.128 [UR36+0x400], R28
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR40+0x40], RZ   // Signal tq_full[slot] (+0x40)
    UIADD3 UR19, UPT, UPT, UR19, 0x1, URZ
    UISETP.NE.U32.AND UP0, UPT, UR47, 0x7, UPT          // Loop until KIND_DONE pushed!
    BRA.U UP0, pp_w14_task_loop
    BRA.U pp_teardown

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
    // Profiler: record step_ts[step] (rank==0, step <= 16)
    UISETP.EQ.U32.AND UP0, UPT, UR25, URZ, UPT
    UISETP.LE.U32.AND UP0, UPT, UR20, 0x10, UP0
    BRA.U !UP0, pp_w15_sts_skip
    CS2R.32 R24, SR_GLOBALTIMERLO
    USHF.L.U32 UR30, UR20, 0x2, URZ
    MOV R22, UR30
    @P4 STG.E [R22.U32+UR10+0xfa0], R24
    pp_w15_sts_skip:
    ULOP3.LUT UR21, UR20, 0x1, URZ, 0xc0, !UPT          // step_parity = step & 1
    UIMAD UR54, UR21, 0x30000, URZ
    UIADD3 UR54, UPT, UPT, UR54, 0x1000, URZ            // act_set_off
    UMOV UR22, URZ                                      // local_layer = 0
    // Per-layer loop (half_l layers)
    pp_w15_layer_loop:
    UIMAD UR23, UR20, UR4, UR22                         // epoch = step * half_l + local_layer
    ULOP3.LUT UR26, UR23, 0x1, URZ, 0xc0, !UPT          // b = epoch & 1
    USHF.R.U32.HI UR27, URZ, 0x1, UR23                  // lap = epoch >> 1
    USHF.L.U32 UR27, UR27, 0x1f, URZ
    // Wait local layer_free[b] (+0x098), then cluster cl_lfree[b] (+0x170, exp=2, ph=0)
    ULEA UR30, UR26, UR16, 0x3
    MOV R25, UR27
    pp_w15_wait_lfree:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR30+0x098], R25
    @!P0 BRA.U.ANY pp_w15_wait_lfree
    UIADD3 UR34, UPT, UPT, UR30, 0x170, URZ
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR34], RZ
    ULOP3.LUT UR34, UR34, 0x00ffffff, URZ, 0xc0, !UPT
    UIADD3 UR34, UPT, UPT, UR34, UR13, URZ
    @P4 SYNCS.ARRIVE.TRANS64.RED.A1T0 RZ, [UR34], RZ
    pp_w15_wait_cl_lfree:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR30+0x170], R25
    @!P0 BRA.U.ANY pp_w15_wait_cl_lfree
    UIMAD UR28, UR26, 0x2a00, UR16
    UIADD3 UR28, UPT, UPT, UR28, 0x2200, URZ            // &layer_act[b][0]
    UIMAD UR29, UR26, 0x38, UR16
    UIADD3 UR29, UPT, UPT, UR29, 0x0c8, URZ             // &act_full[b][0] (mbar 25 + b*7)
    // Split work: CTA 0 fetches chunks 0..4 (UP6) or 0,2 (!UP6);
    // CTA 1 computes ln1/ln2 stats first, then fetches chunks 5..6 (UP6 only).
    UISETP.NE.U32.AND UP0, UPT, UR12, URZ, UPT
    BRA.U UP0, pp_w15_c1_ln_start
    UMOV UR31, URZ                                      // cid = 0
    UMOV UR14, 0x5                                      // end = 5 (UP6)
    UMOV UR15, 0x1                                      // step = 1
    @!UP6 UMOV UR14, 0x3                                // !UP6: cid = 0,2
    @!UP6 UMOV UR15, 0x2
    BRA.U pp_w15_chunk_loop

    // ---- CTA 1: ln1_st (k=0) and ln2_st (k=1) -> local + STAS.64 to CTA 0 ----
    pp_w15_c1_ln_start:
    UMOV UR31, URZ                                      // k = 0 (ln1), then 1 (ln2)
    pp_w15_c1_ln_loop:
    USHF.L.U32 UR36, UR22, 0x1, URZ
    UIADD3 UR36, UPT, UPT, UR36, UR31, URZ              // ln_idx = 2*l + k
    USHF.L.U32 UR37, UR26, 0x1, URZ
    UIADD3 UR37, UPT, UPT, UR37, UR31, URZ              // ln_slot = b*2 + k
    ULEA UR37, UR37, UR16, 0x3
    UIADD3 UR38, UPT, UPT, UR37, 0x138, URZ             // &ln_st_ready[b][k]
    UIADD3 UR37, UPT, UPT, UR37, 0x790, URZ             // &ln_st_smem[b*2+k]
    UIMAD UR39, UR36, 0x200, UR54
    UIADD3 UR39, UPT, UPT, UR39, 0x100, URZ
    SHF.L.U32 R26, R17, 0x3, RZ
    IADD3 R26, R26, UR39, RZ
    pp_w15_poll_lnp_lyr:
    LDG.E.64.STRONG.GPU R32, [R26.U32+UR10] {S4 W0 R- B0,1,2,3,4,5}
    @P5 LDG.E.64.STRONG.GPU R34, [R26.U32+UR10+0x100] {S1 W1 R- B-}
    VIMNMX3.U32 R22, R32, R33, R33, PT
    ISETP.EQ.U32.AND P0, PT, R22, RZ, PT
    @P5 VIMNMX3.U32 R23, R34, R35, R35, PT
    @P5 ISETP.EQ.U32.OR P0, PT, R23, RZ, P0
    @P0 BRA.U.ANY pp_w15_poll_lnp_lyr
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
    LDCU.64 UR40, c[0x3][0x250]                         // {1/768, 1e-5f}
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
    ULOP3.LUT UR35, UR37, 0x00ffffff, URZ, 0xc0, !UPT
    UIADD3 UR35, UPT, UPT, UR35, UR13, URZ
    MOV R44, UR35                                       // peer &ln_st_smem[b*2+k]
    ULOP3.LUT UR35, UR38, 0x00ffffff, URZ, 0xc0, !UPT
    UIADD3 UR35, UPT, UPT, UR35, UR13, URZ
    MOV R45, UR35                                       // peer &ln_st_ready[b][k]
    MOV R25, 0x8
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R45+URZ], R25
    @P4 STAS.64 [R44.64], R34
    UIADD3 UR31, UPT, UPT, UR31, 0x1, URZ
    UISETP.LT.U32.AND UP5, UPT, UR31, 0x2, UPT
    BRA.U UP5, pp_w15_c1_ln_loop
    BRA.U !UP6, pp_w15_next_layer
    UMOV UR31, 0x5                                      // CTA 1 (UP6): mlp[2..3] (cid = 5,6)
    UMOV UR14, 0x7
    UMOV UR15, 0x1

    // ---- Shared chunk loader: poll 3x LDG.128 -> local STS.128 + peer STAS.128 ----
    pp_w15_chunk_loop:
    UISETP.EQ.U32.AND UP0, UPT, UR31, URZ, UPT          // ln1
    UISETP.EQ.U32.AND UP1, UPT, UR31, 0x1, UPT          // attn
    UISETP.EQ.U32.AND UP2, UPT, UR31, 0x2, UPT          // ln2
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
    UIMAD UR33, UR31, 0x600, UR28                       // local dst = &layer_act[b][cid]
    ULEA UR34, UR31, UR29, 0x3                          // local &act_full[b][cid]
    // Register peer expect_tx = 0x600 before polling so it overlaps LDG RTT
    ULOP3.LUT UR35, UR34, 0x00ffffff, URZ, 0xc0, !UPT
    UIADD3 UR35, UPT, UPT, UR35, UR13, URZ
    MOV R45, UR35                                       // peer &act_full[b][cid]
    ULOP3.LUT UR35, UR33, 0x00ffffff, URZ, 0xc0, !UPT
    UIADD3 UR35, UPT, UPT, UR35, UR13, URZ
    MOV R44, UR35                                       // peer &layer_act[b][cid] (lane 0 base)
    IADD3 R44, R44, R20, RZ                             // peer dst + lane*16
    MOV R25, 0x600
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R45+URZ], R25
    IADD3 R24, R20, UR32, RZ
    pp_w15_poll3:
    LDG.E.128.STRONG.GPU R32, [R24.U32+UR10] {S4 W0 R- B0,1,2,3,4,5}
    LDG.E.128.STRONG.GPU R36, [R24.U32+UR10+0x200] {S4 W1 R- B-}
    LDG.E.128.STRONG.GPU R40, [R24.U32+UR10+0x400] {S1 W2 R- B-}
    VIMNMX3.U16x2 R22, R32, R33, R34, PT
    VIMNMX3.U16x2 R23, R36, R37, R38, PT
    VIMNMX3.U16x2 R26, R40, R41, R42, PT
    VIMNMX3.U16x2 R22, R22, 0x10001, R35, PT
    VIMNMX3.U16x2 R23, R23, 0x10001, R39, PT
    VIMNMX3.U16x2 R26, R26, 0x10001, R43, PT
    ISETP.NE.U32.AND P0, PT, R22, 0x10001, PT
    ISETP.NE.U32.AND P1, PT, R23, 0x10001, PT
    ISETP.NE.U32.AND P2, PT, R26, 0x10001, PT
    PLOP3.LUT P3, PT, P0, P1, P2, 0xfe, 0x0
    @P3 BRA.U.ANY pp_w15_poll3
    STS.128 [R20+UR33], R32
    STS.128 [R20+UR33+0x200], R36
    STS.128 [R20+UR33+0x400], R40
    FENCE.VIEW.ASYNC.S
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR34], RZ        // Wake local W12 BEFORE peer STAS.128
    STAS.128 [R44.64], R32
    STAS.128 [R44.64+0x200], R36
    STAS.128 [R44.64+0x400], R40
    // Profiler timestamp for QKV/O/FC/DOWN start (rank==0, step==1)
    UISETP.EQ.U32.AND UP5, UPT, UR25, URZ, UPT
    UISETP.EQ.U32.AND UP5, UPT, UR20, 0x1, UP5
    UISETP.LE.U32.AND UP5, UPT, UR31, 0x3, UP5
    BRA.U !UP5, pp_w15_prof_skip
    CS2R.32 R26, SR_GLOBALTIMERLO
    UIMAD UR35, UR22, 0x4, UR31
    USHF.L.U32 UR35, UR35, 0x3, URZ
    MOV R27, UR35
    @P4 STG.E [R27.U32+UR10+0x900], R26
    pp_w15_prof_skip:
    UIADD3 UR31, UPT, UPT, UR31, UR15, URZ
    UISETP.LT.U32.AND UP5, UPT, UR31, UR14, UPT
    BRA.U UP5, pp_w15_chunk_loop
    pp_w15_next_layer:
    UIADD3 UR22, UPT, UPT, UR22, 0x1, URZ
    UISETP.LT.U32.AND UP5, UPT, UR22, UR4, UPT
    BRA.U UP5, pp_w15_layer_loop

    // ---- LM activation chunk (CTA 0) + Final LN stats (CTA 1) in parallel ----
    USHF.R.U32.HI UR27, URZ, 0x1, UR20                  // lap_lm = step >> 1
    USHF.L.U32 UR27, UR27, 0x1f, URZ
    ULEA UR30, UR21, UR16, 0x3
    MOV R25, UR27
    pp_w15_wait_lmfree:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR30+0x0a8], R25 // lm_free[step&1] (+0x0a8)
    @!P0 BRA.U.ANY pp_w15_wait_lmfree
    UIADD3 UR34, UPT, UPT, UR30, 0x180, URZ
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR34], RZ
    ULOP3.LUT UR34, UR34, 0x00ffffff, URZ, 0xc0, !UPT
    UIADD3 UR34, UPT, UPT, UR34, UR13, URZ
    @P4 SYNCS.ARRIVE.TRANS64.RED.A1T0 RZ, [UR34], RZ
    pp_w15_wait_cl_lmfree:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR30+0x180], R25
    @!P0 BRA.U.ANY pp_w15_wait_cl_lmfree
    UISETP.NE.U32.AND UP0, UPT, UR12, URZ, UPT
    BRA.U UP0, pp_w15_c1_final_ln
    UIMAD UR32, UR4, 0x1000, UR54
    UIADD3 UR32, UPT, UPT, UR32, 0x0f000, URZ           // h_scaled[2*half_l]
    UIMAD UR33, UR21, 0x600, UR16
    UIADD3 UR33, UPT, UPT, UR33, 0x1600, URZ            // &lm_act[step&1]
    UIADD3 UR34, UPT, UPT, UR30, 0x0b8, URZ             // local &lm_act_full[step&1]
    ULOP3.LUT UR35, UR34, 0x00ffffff, URZ, 0xc0, !UPT
    UIADD3 UR35, UPT, UPT, UR35, UR13, URZ
    MOV R45, UR35
    ULOP3.LUT UR35, UR33, 0x00ffffff, URZ, 0xc0, !UPT
    UIADD3 UR35, UPT, UPT, UR35, UR13, URZ
    MOV R44, UR35
    IADD3 R44, R44, R20, RZ
    MOV R25, 0x600
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R45+URZ], R25
    IADD3 R24, R20, UR32, RZ
    pp_w15_poll_lm:
    LDG.E.128.STRONG.GPU R32, [R24.U32+UR10] {S4 W0 R- B0,1,2,3,4,5}
    LDG.E.128.STRONG.GPU R36, [R24.U32+UR10+0x200] {S4 W1 R- B-}
    LDG.E.128.STRONG.GPU R40, [R24.U32+UR10+0x400] {S1 W2 R- B-}
    VIMNMX3.U16x2 R22, R32, R33, R34, PT
    VIMNMX3.U16x2 R23, R36, R37, R38, PT
    VIMNMX3.U16x2 R26, R40, R41, R42, PT
    VIMNMX3.U16x2 R22, R22, 0x10001, R35, PT
    VIMNMX3.U16x2 R23, R23, 0x10001, R39, PT
    VIMNMX3.U16x2 R26, R26, 0x10001, R43, PT
    ISETP.NE.U32.AND P0, PT, R22, 0x10001, PT
    ISETP.NE.U32.AND P1, PT, R23, 0x10001, PT
    ISETP.NE.U32.AND P2, PT, R26, 0x10001, PT
    PLOP3.LUT P3, PT, P0, P1, P2, 0xfe, 0x0
    @P3 BRA.U.ANY pp_w15_poll_lm
    STS.128 [R20+UR33], R32
    STS.128 [R20+UR33+0x200], R36
    STS.128 [R20+UR33+0x400], R40
    FENCE.VIEW.ASYNC.S
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR34], RZ
    STAS.128 [R44.64], R32
    STAS.128 [R44.64+0x200], R36
    STAS.128 [R44.64+0x400], R40
    // Profiler timestamp for LM start
    UISETP.EQ.U32.AND UP5, UPT, UR25, URZ, UPT
    UISETP.EQ.U32.AND UP5, UPT, UR20, 0x1, UP5
    BRA.U !UP5, pp_w15_lm_done
    CS2R.32 R26, SR_GLOBALTIMERLO
    USHF.L.U32 UR35, UR4, 0x5, URZ                      // half_l * 4 * 8
    MOV R27, UR35
    @P4 STG.E [R27.U32+UR10+0x900], R26
    BRA.U pp_w15_lm_done

    pp_w15_c1_final_ln:
    USHF.L.U32 UR36, UR4, 0x1, URZ                      // ln_idx = 2 * half_l
    UIADD3 UR38, UPT, UPT, UR30, 0x158, URZ             // &ln_st_lm_rdy[step&1] (mbar 43..44)
    UIADD3 UR37, UPT, UPT, UR30, 0x7b0, URZ             // &ln_st_smem[4 + step&1] (+0x7b0)
    UIMAD UR39, UR36, 0x200, UR54
    UIADD3 UR39, UPT, UPT, UR39, 0x100, URZ
    SHF.L.U32 R26, R17, 0x3, RZ
    IADD3 R26, R26, UR39, RZ
    pp_w15_poll_lnp:
    LDG.E.64.STRONG.GPU R32, [R26.U32+UR10] {S4 W0 R- B0,1,2,3,4,5}
    @P5 LDG.E.64.STRONG.GPU R34, [R26.U32+UR10+0x100] {S1 W1 R- B-}
    VIMNMX3.U32 R22, R32, R33, R33, PT
    ISETP.EQ.U32.AND P0, PT, R22, RZ, PT
    @P5 VIMNMX3.U32 R23, R34, R35, R35, PT
    @P5 ISETP.EQ.U32.OR P0, PT, R23, RZ, P0
    @P0 BRA.U.ANY pp_w15_poll_lnp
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
    LDCU.64 UR40, c[0x3][0x250]                         // {1/768, 1e-5f}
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
    ULOP3.LUT UR35, UR37, 0x00ffffff, URZ, 0xc0, !UPT
    UIADD3 UR35, UPT, UPT, UR35, UR13, URZ
    MOV R44, UR35
    ULOP3.LUT UR35, UR38, 0x00ffffff, URZ, 0xc0, !UPT
    UIADD3 UR35, UPT, UPT, UR35, UR13, URZ
    MOV R45, UR35
    MOV R25, 0x8
    @P4 SYNCS.ARRIVE.TRANS64.RED RZ, [R45+URZ], R25
    @P4 STAS.64 [R44.64], R34

    pp_w15_lm_done:
    // Wait argmax_done[step & 1] before entering step + 1
    UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ
    UISETP.LT.U32.AND UP5, UPT, UR20, UR0, UPT
    BRA.U !UP5, pp_teardown
    MOV R27, UR54
    pp_w15_wait_amx:
    @P4 LDG.E.STRONG.GPU R26, [R27.U32+UR10]
    ISETP.NE.U32.AND P0, PT, R26, RZ, P4
    VOTEU.ANY UP5, P0
    BRA.U UP5, pp_w15_amx_ok
    NANOSLEEP 0x3f
    BRA.U pp_w15_wait_amx
    pp_w15_amx_ok:
    UIADD3 UR39, UPT, UPT, UR20, -0x1, URZ              // prev_step = step - 1
    ULOP3.LUT UR39, UR39, 0xff, URZ, 0xc0, !UPT
    USHF.L.U32 UR39, UR39, 0x2, URZ
    MOV R27, UR39
    MOV R25, 0x1
    @P4 REDG.E.ADD.STRONG.GPU [R27.U32+UR10+0x200], R25 // signal W15 done w/ prev ActSet
    BRA.U pp_w15_step_loop

    // =================================================================================================================
    // ENGINE 5: [W8..11] Deferred-LN QKV/FC, Residual+Bias+LN O/DOWN (PP Handoffs!), 4w/12w MHA, LM & STEP_END Embed
    //   Persistent URs: UR18=q (0..3), UR19=tq_seq, UR20=d_idx, UR21=last_ln_key, UR22=s, UR23=neg_t,
    //                   UR26:27={best_val,best_tok}, UR28=w011_bar_ph, UR30=w811_bar_ph, UR32=zeroed_step
    // =================================================================================================================
    pp_eng_w811:
    ULOP3.LUT UR18, UR17, 0x3, URZ, 0xc0, !UPT          // q = warp & 3
    LOP3.LUT R21, R17, 0x1c, RZ, 0xc0, !PT
    SHF.R.U32.HI R21, RZ, 0x2, R21                      // j = lane >> 2
    LOP3.LUT R20, R17, 0x3, RZ, 0xc0, !PT               // r4 = lane & 3
    ISETP.LT.U32.AND P5, PT, R17, 0x4, PT               // P5 = (lane < 4)
    ISETP.EQ.U32.AND P3, PT, RZ, UR18, P4               // P3 = (q == 0 && lane == 0)
    UMOV UR20, URZ                                      // d_idx = 0
    UMOV UR21, -0x1                                     // last_ln_key = -1
    UMOV UR22, URZ
    UMOV UR23, URZ
    UMOV UR28, URZ                                      // w011_bar_phase = 0
    UMOV UR30, URZ                                      // w811_bar_phase = 0
    UMOV UR32, URZ                                      // zeroed_step = 0
    LDCU.64 UR26, c[0x3][0x240]                         // {best_val=-1e30f, best_tok=0}
    BRA.U pp_tq_dequeue

    pp_w811_dispatch:
    UISETP.GE.U32.AND UP0, UPT, UR47, 0x5, UPT
    UISETP.LT.U32.AND UP0, UPT, UR32, UR52, UP0
    BRA.U UP0, pp_w811_zero_prev_actset
    pp_w811_after_zero:
    ULOP3.LUT UR53, UR52, 0x1, URZ, 0xc0, !UPT          // step_parity = step & 1
    UIMAD UR54, UR53, 0x30000, URZ
    UIADD3 UR54, UPT, UPT, UR54, 0x1000, URZ            // act_set_off
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x1, UPT          // KIND_ATTN -> 4w/12w MHA
    BRA.U UP0, pp_mha_4w
    UISETP.GE.U32.AND UP0, UPT, UR47, 0x6, UPT          // STEP_END / DONE
    BRA.U UP0, pp_w811_step_end
    UISETP.EQ.U32.AND UP2, UPT, UR47, 0x2, UPT          // O
    UISETP.EQ.U32.AND UP3, UPT, UR47, 0x4, UPT          // DOWN
    UPLOP3.LUT UP0, UPT, UP2, UP3, UPT, 0xfc, 0x0       // is_res = O || DOWN
    UISETP.EQ.U32.AND UP4, UPT, UR47, 0x3, UPT          // FC
    UISETP.EQ.U32.AND UP5, UPT, UR47, 0x5, UPT          // LM
    @UP5 UMOV UR31, UR50                                // LM tiles remaining in batch
    UIMAD UR33, UR49, 0x10, URZ
    ULEA UR33, UR18, UR33, 0x2                          // out_row_base = tile*16 + q*4
    LDCU.64 UR38, c[0x0][0x3a0]                         // aux ptr
    UMOV UR34, URZ
    @!UP0 UMOV UR34, 0x1
    ISETP.NE.U32.AND P6, PT, RZ, UR34, P5               // P6 = (!is_res && lane < 4)
    BRA.U UP0, pp_w811_res_prefetch
    UMOV UR34, 0x474                                    // aux_offs[13] = qkv_cgb_d0
    @UP4 UMOV UR34, 0x47c                               // aux_offs[15] = fc_cgb_d0
    @UP5 UMOV UR34, 0x484                               // aux_offs[17] = lm_cgb_d0
    ULEA UR34, UR24, UR34, 0x2                          // + side * 4
    UIADD3 UR34, UPT, UPT, UR16, UR34, URZ
    LDS R68, [UR34]
    UMOV UR35, 0x4800                                   // QKV cgb layer stride = 2304 * 8
    @UP4 UMOV UR35, 0x6000                              // FC  cgb layer stride = 3072 * 8
    @UP5 UMOV UR35, URZ
    UIMAD UR35, UR48, UR35, URZ
    R2UR UR34, R68
    UIADD3 UR35, UPT, UPT, UR34, UR35, URZ
    UIMAD.WIDE.U32 UR38, UR35, 0x1, UR38                // UR38:39 = cgb_layer_base

    pp_w811_drain_tmem:
    IADD3 R24, R20, UR33, RZ                            // out_row = tile*16 + q*4 + (lane&3)
    SHF.L.U32 R66, R24, 0x3, RZ                         // out_row * 8 B
    IADD3 R68, P0, PT, R66, UR38, RZ
    IADD3.X R69, PT, PT, RZ, UR39, RZ, P0, !PT
    @P6 LDG.E.64 R70, desc[UR42][R68.64]                // {c_gamma, c_beta}
    ULOP3.LUT UR40, UR20, 0x1, URZ, 0xc0, !UPT          // d_slot = d_idx & 1
    ULEA UR56, UR40, UR16, 0x3                          // &d_full (+0x20), &d_empty (+0x30)
    USHF.R.U32.HI UR57, URZ, 0x1, UR20                  // d_lap = d_idx >> 1
    ULEA UR40, UR40, 0x60, 0x4                          // d_col = 96 + d_slot * 16
    USHF.L.U32 UR57, UR57, 0x1f, URZ
    MOV R23, UR57
    pp_w811_wait_df:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR56+0x20], R23
    @!P0 BRA.U.ANY pp_w811_wait_df
    LDTM.x8 R32, tmem[UR40]
    UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ
    LOP3.LUT P0, RZ, R21, 0x1, RZ, 0xc0, !PT
    LOP3.LUT P1, RZ, R21, 0x2, RZ, 0xc0, !PT
    LOP3.LUT P2, RZ, R21, 0x4, RZ, 0xc0, !PT
    FSEL R32, R32, R33, !P0
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR56+0x30], RZ   // Release d_empty[d_slot] early!
    FSEL R34, R34, R35, !P0
    FSEL R37, R36, R37, !P0
    FSEL R39, R38, R39, !P0
    FSEL R32, R37, R32, P2
    FSEL R35, R39, R34, P2
    FSEL R32, R32, R35, !P1
    SHFL.BFLY PT, R33, R32, 0x4, 0x1f
    USHF.L.U32 UR40, UR48, 0x1, URZ
    @UP4 UIADD3 UR40, UPT, UPT, UR40, 0x1, URZ
    @UP5 USHF.L.U32 UR40, UR4, 0x1, URZ                 // LM ln_idx = 2 * half_l
    FADD.FTZ R32, R32, R33
    SHFL.BFLY PT, R33, R32, 0x8, 0x1f
    ULEA UR56, UR52, UR40, 0x8                          // ln_key = (step << 8) | ln_idx
    UISETP.NE.U32.AND UP6, UPT, UR56, UR21, !UP0
    FADD.FTZ R32, R32, R33
    SHFL.BFLY PT, R33, R32, 0x10, 0x1f
    FADD.FTZ R32, R32, R33                              // reduced dot product in R32 (lanes 0..3)
    BRA.U UP0, pp_epi_res_common
    BRA.U UP6, pp_w811_fetch_ln_st_cold
    pp_w811_apply_ln_st:
    @P5 FMUL.FTZ R32, R32, UR22
    @P5 FFMA.FTZ R32, R70, UR23, R32
    @P5 FADD.FTZ R32, R32, R71
    UISETP.EQ.U32.AND UP1, UPT, UR47, URZ, UPT
    BRA.U UP1, pp_epi_qkv
    UISETP.EQ.U32.AND UP1, UPT, UR47, 0x3, UPT
    BRA.U UP1, pp_epi_fc

    // ---- LM Epilogue (kind == 5): running argmax + final-step logits_out ----
    UIMAD UR35, UR24, 0x6230, URZ                       // side * 25136
    IADD3 R24, R24, UR35, RZ
    ISETP.LT.U32.AND P0, PT, R24, 0xc451, P5            // < 50257 && lane < 4
    UIADD3 UR35, UPT, UPT, UR0, -0x1, URZ
    UISETP.EQ.U32.AND UP1, UPT, UR52, UR35, UPT
    BRA.U !UP1, pp_epi_lm_no_wr
    LDCU.64 UR36, c[0x0][0x3c8]                         // logits_out
    SHF.L.U32 R26, R24, 0x2, RZ
    IADD3 R26, P1, PT, R26, UR36, RZ
    IADD3.X R27, PT, PT, RZ, UR37, RZ, P1, !PT
    @P0 STG.E.STRONG.GPU [R26.64], R32
    pp_epi_lm_no_wr:
    LDCU UR35, c[0x3][0x240]                            // -1e30f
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
    BRA.U UP1, pp_w811_drain_tmem
    BRA.U pp_tq_dequeue

    pp_w811_fetch_ln_st_cold:
    UMOV UR21, UR56
    UIMAD UR35, UR52, UR4, UR48                         // epoch
    ULOP3.LUT UR36, UR35, 0x1, URZ, 0xc0, !UPT          // b = epoch & 1
    USHF.L.U32 UR36, UR36, 0x1, URZ
    @UP4 UIADD3 UR36, UPT, UPT, UR36, 0x1, URZ
    USHF.R.U32.HI UR37, URZ, 0x1, UR35                  // lap = epoch >> 1
    @UP5 ULOP3.LUT UR36, UR52, 0x1, URZ, 0xc0, !UPT
    @UP5 UIADD3 UR36, UPT, UPT, UR36, 0x4, URZ          // LM slot 4..5
    @UP5 USHF.R.U32.HI UR37, URZ, 0x1, UR52
    USHF.L.U32 UR37, UR37, 0x1f, URZ
    MOV R25, UR37
    ULEA UR36, UR36, UR16, 0x3
    pp_w811_wait_ln_st:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR36+0x138], R25
    @!P0 BRA.U.ANY pp_w811_wait_ln_st
    LDS.64 R34, [UR36+0x790]
    R2UR UR22, R34
    R2UR UR23, R35
    BRA.U pp_w811_apply_ln_st

    // ---- QKV Epilogue (kind == 0): write 4 BF16 to qkv_out[l] (+0x16000) ----
    pp_epi_qkv:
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
    BRA.U pp_tq_dequeue

    // ---- FC Epilogue (kind == 3): gelu_new -> write 4 BF16 to mlp_act[l] (+0x21000) ----
    pp_epi_fc:
    LDCU.64 UR36, c[0x3][0x248]                         // {sqrt(2/pi), 0.044715}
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
    BRA.U pp_tq_dequeue

    // ---- O / DOWN Epilogue (NO AllReduce! Single-die residual + bias + inline LN + PP handoff!) ----
    pp_epi_res_common:
    // Gather F32x4 into R32..R35 (lane 0)
    SHFL.DOWN PT, R33, R32, 0x1, 0x1f
    SHFL.DOWN PT, R34, R32, 0x2, 0x1f
    SHFL.DOWN PT, R35, R32, 0x3, 0x1f
    BRA.U !UP1, pp_epi_hprev_ready                      // internal residual already in R40..R43
    BRA.U pp_epi_chk_hprev
    pp_epi_poll_hprev:
    @P4 LDG.E.128.STRONG.GPU R40, [R27.U32+UR10]
    pp_epi_chk_hprev:
    VIMNMX3.U32 R25, R40, R41, R42, PT
    VIMNMX3.U32 R25, R25, R43, R25, PT
    ISETP.EQ.U32.AND P0, PT, R25, RZ, P4
    @P0 BRA.U.ANY pp_epi_poll_hprev
    pp_epi_hprev_ready:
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
    // {s1=R36, s2=R37} for these 4 elems + BF16 h_scaled = bf16(h_new * gamma) -> R48:49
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
    // Canonicalize +0.0f->-0.0f & +0.0->-0.0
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
    USEL UR56, UR8, UR10, UP6
    USEL UR57, UR9, UR11, UP6
    BRA.U UP1, pp_epi_res_skip_hbuf                     // Die 1 L11 DOWN skips h_buf
    BRA.U UP6, pp_epi_res_wr_peer_hbuf                  // Die 0 L5 DOWN -> global peer h_buf[0]
    ULEA UR40, UR18, UR16, 0x4                          // internal residual -> local SMEM +0x680
    @P4 STS.128 [UR40+0x680], R32
    BRA.U pp_epi_res_skip_hbuf
    pp_epi_res_wr_peer_hbuf:
    UIMAD UR40, UR35, 0x1000, UR54
    UIADD3 UR40, UPT, UPT, UR40, 0x02000, URZ
    UIADD3 UR40, UPT, UPT, UR40, UR37, URZ
    MOV R26, UR40
    @P4 STG.E.128.STRONG.GPU [R26.U32+UR56], R32
    pp_epi_res_skip_hbuf:
    // Write h_scaled (+ peer Die 0 on Die 1 L11 DOWN)
    UIMAD UR40, UR35, 0x800, UR54
    UIADD3 UR40, UPT, UPT, UR40, 0x0f000, URZ
    UIADD3 UR40, UPT, UPT, UR40, UR36, URZ
    MOV R26, UR40
    @P4 STG.E.64.STRONG.GPU [R26.U32+UR56], R48
    BRA.U !UP1, pp_epi_res_skip_peer_hs
    @P4 STG.E.64.STRONG.GPU [R26.U32+UR8],  R48
    pp_epi_res_skip_peer_hs:
    // Reduce 4 warps' {s1, s2} via w811_bar (smem +0x7d0..+0x7ef) -> write 1 u64 ln_part[h_dst][tile]!
    ULEA UR36, UR18, UR16, 0x3
    @P4 STS.64 [UR36+0x7d0], R36                        // ln_red_smem[q] (+0x7d0..+0x7ef)
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x080], RZ  // w811_bar (mbar 16)
    MOV R25, UR30
    pp_epi_res_bar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x080], R25
    @!P0 BRA.U.ANY pp_epi_res_bar
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT
    UISETP.EQ.U32.AND UP2, UPT, UR18, URZ, UPT
    BRA.U !UP2, pp_tq_dequeue
    @P5 SHF.L.U32 R24, R17, 0x3, RZ
    @P5 LDS.64 R36, [R24+UR16+0x7d0]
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
    ULEA UR36, UR49, UR36, 0x3                          // ln_part[h_dst][tile]
    MOV R24, UR36
    @P4 STG.E.64.STRONG.GPU [R24.U32+UR56], R36
    BRA.U !UP1, pp_tq_dequeue
    @P4 STG.E.64.STRONG.GPU [R24.U32+UR8],  R36
    BRA.U pp_tq_dequeue

    pp_w811_res_prefetch:
    UIMAD UR31, UR24, UR4, UR48                         // gl = side * half_l + local_layer
    UMOV UR36, 0x464                                    // aux_offs[9] = down_b
    @UP2 UMOV UR36, 0x45c                               // aux_offs[7] = o_b
    UIADD3 UR36, UPT, UPT, UR16, UR36, URZ
    LDS R28, [UR36]
    LDS R29, [UR16+0x470]                               // aux_offs[12] = ln_w_all
    USHF.L.U32 UR34, UR48, 0x1, URZ                     // h_prev_idx = 2*l (O) or 2*l+1 (DOWN)
    @UP3 UIADD3 UR34, UPT, UPT, UR34, 0x1, URZ
    UIADD3 UR35, UPT, UPT, UR34, 0x1, URZ               // h_dst_idx = h_prev_idx + 1
    USHF.L.U32 UR36, UR33, 0x1, URZ                     // out_row_base * 2 B
    USHF.L.U32 UR37, UR33, 0x2, URZ                     // out_row_base * 4 B
    UIMAD UR40, UR31, 0x600, UR36
    IADD3 R28, R28, UR40, RZ                            // bias_off
    USHF.L.U32 UR40, UR31, 0x1, URZ                     // 2 * gl
    @UP2 UIADD3 UR40, UPT, UPT, UR40, 0x1, URZ          // O: 2*gl+1 (ln_2_w[gl])
    @UP3 UIADD3 UR40, UPT, UPT, UR40, 0x2, URZ          // DOWN: 2*gl+2
    UIMAD UR40, UR40, 0x600, UR36
    IADD3 R29, R29, UR40, RZ                            // gamma_off
    @P4 LDG.E.64 R44, [R28.U32+UR38]                    // prefetch bias BF16x4 behind UTCHMMA
    @P4 LDG.E.64 R46, [R29.U32+UR38]                    // prefetch gamma BF16x4 behind UTCHMMA
    UISETP.EQ.U32.AND UP1, UPT, UR48, URZ, UP2          // UP1 = (local_layer == 0 && O)
    BRA.U UP1, pp_w811_pref_ext_hprev
    ULEA UR40, UR18, UR16, 0x4                          // &h_local[q] at SMEM +0x680
    @P4 LDS.128 R40, [UR40+0x680]                       // internal residual from local SMEM
    BRA.U pp_w811_drain_tmem
    pp_w811_pref_ext_hprev:
    UIMAD UR40, UR34, 0x1000, UR54
    UIADD3 UR40, UPT, UPT, UR40, 0x02000, URZ
    UIADD3 UR40, UPT, UPT, UR40, UR37, URZ              // h_prev[0] global offset
    MOV R27, UR40
    @P4 LDG.E.128.STRONG.GPU R40, [R27.U32+UR10]        // speculative h_prev[0] prefetch
    BRA.U pp_w811_drain_tmem

    // ---- Unified 4-Warp / 12-Warp LDG.E.128 MHA (KIND_ATTN == 1, 12 heads, [3,12,64] qkv_out!) ----
    pp_mha_4w:
    UMOV UR58, UR50                                     // sp (0..n_splits-1)
    UMOV UR59, UR51                                     // n_splits (1..5)
    LDCU UR35, c[0x0][0x3e4]                            // pos
    UIADD3 UR35, UPT, UPT, UR35, UR52, URZ              // cur_pos = pos + step
    UISETP.GE.U32.AND UP5, UPT, UR35, 0x80, UPT         // 12w mode when cur_pos >= 128
    UISETP.LT.U32.AND UP6, UPT, UR17, 0x8, UPT          // W0..7 helper
    BRA.U UP6, pp_mha_pa_bar
    UISETP.EQ.U32.AND UP0, UPT, UR18, URZ, UPT          // W8 ONLY polls Q[hd] (K/V deferred to B2!)
    BRA.U !UP0, pp_mha_pa_bar
    UIMAD UR37, UR48, 0x1400, UR54
    UIADD3 UR37, UPT, UPT, UR37, 0x16000, URZ
    ULEA UR37, UR49, UR37, 0x7                          // qkv_out[l] + hd * 128 B
    SHF.L.U32 R24, R17, 0x2, RZ
    IADD3 R25, R24, UR37, RZ
    pp_mha_poll_q:
    LDG.E.STRONG.GPU R44, [R25.U32+UR10]
    VIMNMX.U16x2 R23, PT, PT, R44, 0x10001, PT
    ISETP.NE.U32.AND P0, PT, R23, 0x10001, PT
    @P0 BRA.U.ANY pp_mha_poll_q
    STS [R24+UR16+0x500], R44                           // q_smem (+0x500)
    pp_mha_pa_bar:
    UIADD3 UR50, UPT, UPT, UR16, 0x080, URZ             // 4w w811_bar (+0x080)
    @UP5 UIADD3 UR50, UPT, UPT, UR16, 0x088, URZ        // 12w w011_bar (+0x088)
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR50], RZ
    USEL UR37, UR28, UR30, UP5
    MOV R25, UR37
    pp_mha_wait_pa:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR50], R25
    @!P0 BRA.U.ANY pp_mha_wait_pa
    @UP5 ULOP3.LUT UR28, UR28, 0x80000000, URZ, 0x3c, !UPT
    @!UP5 ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT
    // Phase B: 8 lanes/token LDG.E.128 online softmax (reuse proven GPT-2 XL math!)
    SHF.R.U32.HI R22, RZ, 0x3, R17                      // sub = lane >> 3 (0..3)
    LOP3.LUT R23, R17, 0x7, RZ, 0xc0, !PT               // col = lane & 7 (0..7)
    SHF.L.U32 R24, R23, 0x4, RZ                         // col_byte = col * 16
    LDS.128 R56, [R24+UR16+0x500]
    LOP3.LUT R33, R56, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R32, R56, 0x10, RZ
    LOP3.LUT R35, R57, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R34, R57, 0x10, RZ
    LOP3.LUT R37, R58, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R36, R58, 0x10, RZ
    LOP3.LUT R39, R59, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R38, R59, 0x10, RZ
    LDCU.64 UR40, c[0x3][0x258]                         // {log2(e)*0.125, -1e30f}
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
    UMOV UR34, 0x40                                     // 4w stride = 64 tok (0x2000 B)
    UMOV UR36, 0x2000
    @UP5 UIMAD UR34, UR59, 0xc0, URZ                    // 12w stride = n_splits * 192 tok
    @UP5 UIMAD UR36, UR59, 0x6000, URZ                  // 12w byte stride = n_splits * 0x6000
    // t0 = sp*192 + team*64 + q*4 + sub (16-strided: {t0, t0+16, t0+32, t0+48})
    UIMAD UR37, UR58, 0xc0, URZ
    ULEA UR37, UR33, UR37, 0x6
    ULEA UR37, UR18, UR37, 0x2
    IADD3 R26, R22, UR37, RZ
    UIMAD UR37, UR48, 0xc, UR49                         // 12 heads/layer
    USHF.L.U32 UR37, UR37, 0x1, URZ
    UIMAD UR37, UR37, UR3, URZ
    USHF.L.U32 UR37, UR37, 0x7, URZ                     // head K base offset
    UIADD3.64 UR56, UPT, UPT, UR10, 0x61000, URZ        // S124M_KV_OFFSET
    UISETP.LT.U32.AND UP0, UPT, UR35, 0x80, UPT
    USEL UR46, UR42, UR44, UP0                          // evict_last if cur_pos < 128, else evict_first
    USEL UR47, UR43, UR45, UP0
    USHF.L.U32 UR38, UR3, 0x7, URZ                      // V plane offset = max_ctx * 128
    SHF.L.U32 R25, R26, 0x7, RZ                         // t0 * 128 B
    IADD3 R25, R25, R24, RZ                             // + col_byte
    IADD3 R25, R25, UR37, RZ
    IADD3 R50, P0, PT, R25, UR56, RZ                    // K_ptr = act_own + KV + head_off + t0*128 + col*16
    IADD3.X R51, PT, PT, RZ, UR57, RZ, P0, !PT
    IADD3 R52, P0, PT, R50, UR38, RZ                    // V_ptr = K_ptr + max_ctx*128
    IADD3.X R53, PT, PT, R51, RZ, RZ, P0, !PT
    // Clean 64-tok/iter MHA loop with 16-strided striping & fast skip of inactive t2/t3!
    ISETP.LT.U32.AND P0, PT, R26, UR35, PT              // t0 < cur_pos?
    IADD3 R25, R26, 0x10, RZ
    ISETP.LT.U32.AND P1, PT, R25, UR35, PT              // t1 = t0 + 16 < cur_pos?
    IADD3 R25, R26, 0x20, RZ
    ISETP.LT.U32.AND P2, PT, R25, UR35, PT              // t2 = t0 + 32 < cur_pos?
    IADD3 R25, R26, 0x30, RZ
    ISETP.LT.U32.AND P6, PT, R25, UR35, PT              // t3 = t0 + 48 < cur_pos?
    // UP4 = !UP6 && (q == 3) (W11 overlaps cur_pos inside iter 0 LDG.E.128 RTT!)
    UISETP.EQ.U32.AND UP4, UPT, UR18, 0x3, !UP6
    UISETP.EQ.U32.AND UP4, UPT, UR58, URZ, UP4          // only sp == 0 merges K_cur/V_cur!
    VOTEU.ANY UP0, P0
    BRA.U !UP0, pp_mha_after_prefix
    pp_mha_loop64:
    @P0 LDG.E.128 R56, desc[UR46][R50.64] {S4 W0 R- B0,1,2,3,4,5}        // K[t0]
    @P1 LDG.E.128 R60, desc[UR46][R50.64+0x800] {S4 W1 R- B-}            // K[t1]
    @P2 LDG.E.128 R64, desc[UR46][R50.64+0x1000] {S4 W2 R- B-}           // K[t2]
    @P6 LDG.E.128 R68, desc[UR46][R50.64+0x1800] {S4 W3 R- B-}           // K[t3]
    @P0 LDG.E.128 R80, desc[UR46][R52.64] {S4 W4 R- B-}                  // V[t0]
    @P1 LDG.E.128 R84, desc[UR46][R52.64+0x800] {S4 W4 R- B-}            // V[t1]
    @P2 LDG.E.128 R88, desc[UR46][R52.64+0x1000] {S4 W5 R- B-}           // V[t2] (hoisted!)
    @P6 LDG.E.128 R92, desc[UR46][R52.64+0x1800] {S1 W5 R- B-}           // V[t3] (hoisted!)
    VOTEU.ANY UP1, P2
    VOTEU.ANY UP2, P6
    // Partial dot0 = sum(q[0..7] * K[t0][0..7]) -> R74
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
    // Partial dot1 = sum(q[0..7] * K[t1][0..7]) -> R75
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
    // Fast skip dot2/dot3 & V[t2]/V[t3] if all lanes have t2 >= cur_pos
    BRA.U UP1, pp_mha_do_dot2
    MOV R76, UR41
    MOV R77, UR41
    BRA.U pp_mha_after_dots
    pp_mha_do_dot2:
    // Partial dot2 = sum(q[0..7] * K[t2][0..7]) -> R76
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
    BRA.U UP2, pp_mha_do_dot3
    MOV R77, UR41
    BRA.U pp_mha_after_dots
    pp_mha_do_dot3:
    // Partial dot3 = sum(q[0..7] * K[t3][0..7]) -> R77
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
    pp_mha_after_dots:
    SHFL.BFLY PT, R56, R74, 0x4, 0x1f
    SHFL.BFLY PT, R57, R75, 0x4, 0x1f
    FADD2.FTZ R74, R74.F32x2.HI_LO, R56.F32x2.HI_LO
    SHFL.BFLY PT, R56, R74, 0x2, 0x1f
    SHFL.BFLY PT, R57, R75, 0x2, 0x1f
    FADD2.FTZ R74, R74.F32x2.HI_LO, R56.F32x2.HI_LO
    SHFL.BFLY PT, R56, R74, 0x1, 0x1f
    SHFL.BFLY PT, R57, R75, 0x1, 0x1f
    FADD2.FTZ R74, R74.F32x2.HI_LO, R56.F32x2.HI_LO
    // Fast 2-token softmax skip when t2,t3 inactive (100% of c32!)
    BRA.U !UP1, pp_mha_sm2
    SHFL.BFLY PT, R58, R76, 0x4, 0x1f
    SHFL.BFLY PT, R59, R77, 0x4, 0x1f
    FADD2.FTZ R76, R76.F32x2.HI_LO, R58.F32x2.HI_LO
    SHFL.BFLY PT, R58, R76, 0x2, 0x1f
    SHFL.BFLY PT, R59, R77, 0x2, 0x1f
    FADD2.FTZ R76, R76.F32x2.HI_LO, R58.F32x2.HI_LO
    SHFL.BFLY PT, R58, R76, 0x1, 0x1f
    SHFL.BFLY PT, R59, R77, 0x1, 0x1f
    FADD2.FTZ R76, R76.F32x2.HI_LO, R58.F32x2.HI_LO
    // Online softmax across 4 tokens (empty-lane guards against NaN/overflow)
    @!P0 MOV R74, UR41
    @!P1 MOV R75, UR41
    @!P2 MOV R76, UR41
    @!P6 MOV R77, UR41
    FMNMX3.FTZ R56, R48, R74, R75, !PT
    FMNMX3.FTZ R56, R56, R76, R77, !PT                  // m_new
    FADD.FTZ R57, R48, -R56
    FADD.FTZ R58, R74, -R56
    FADD.FTZ R59, R75, -R56
    FADD.FTZ R60, R76, -R56
    FADD.FTZ R61, R77, -R56
    MUFU.EX2 R57, R57                                   // scale
    MUFU.EX2 R58, R58                                   // w0
    MUFU.EX2 R59, R59                                   // w1
    MUFU.EX2 R60, R60                                   // w2
    MUFU.EX2 R61, R61                                   // w3
    @!P0 MOV R58, RZ
    @!P1 MOV R59, RZ
    @!P2 MOV R60, RZ
    @!P6 MOV R61, RZ
    MOV R48, R56                                        // m = m_new
    FADD.FTZ R56, R58, R59
    FADD.FTZ R62, R60, R61
    FADD.FTZ R56, R56, R62
    FFMA.FTZ R49, R49, R57, R56                         // l = l*scale + w0 + w1 + w2 + w3
    BRA.U pp_mha_accum_v01
    pp_mha_sm2:
    @!P0 MOV R74, UR41
    @!P1 MOV R75, UR41
    FMNMX3.FTZ R56, R48, R74, R75, !PT                  // m_new (2 tokens)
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
    pp_mha_accum_v01:
    MOV R62, R57
    MOV R63, R57
    FMUL2.FTZ R40, R40.F32x2.HI_LO, R62.F32x2.HI_LO
    FMUL2.FTZ R42, R42.F32x2.HI_LO, R62.F32x2.HI_LO
    FMUL2.FTZ R44, R44.F32x2.HI_LO, R62.F32x2.HI_LO
    FMUL2.FTZ R46, R46.F32x2.HI_LO, R62.F32x2.HI_LO
    // Accumulate V[t0] (R80..83, @P0)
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
    // Accumulate V[t1] (R84..87, @P1)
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
    BRA.U !UP1, pp_mha_after_v23
    // Accumulate V[t2] (R88..91, @P2)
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
    BRA.U !UP2, pp_mha_after_v23
    // Accumulate V[t3] (R92..95, @P6)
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
    pp_mha_after_v23:
    // Advance pointers (+step_bytes: 0x2000 for 4w, 0x6000 for 12w) & recompute token predicates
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
    BRA.U UP0, pp_mha_loop64
    // Phase B2: ZERO-barrier W11 deferred K_cur/V_cur poll -> SMEM+KV -> online-softmax merge into sub==0!
    pp_mha_after_prefix:
    BRA.U !UP4, pp_mha_intra_merge
    UIMAD UR37, UR48, 0x1400, UR54
    UIADD3 UR37, UPT, UPT, UR37, 0x16600, URZ           // qkv_out[l] + 0x600 (K segment)
    ULEA UR37, UR49, UR37, 0x7                          // + hd * 128 B
    SHF.L.U32 R25, R17, 0x2, RZ                         // lane * 4 B (preserves R24 = col * 16!)
    IADD3 R26, R25, UR37, RZ
    pp_mha_poll_kv_b2:
    LDG.E.STRONG.GPU R56, [R26.U32+UR10]
    LDG.E.STRONG.GPU R60, [R26.U32+UR10+0x600]
    VIMNMX3.U16x2 R27, R56, 0x10001, R60, PT            // 0x10001 in 2nd source slot!
    ISETP.NE.U32.AND P0, PT, R27, 0x10001, PT
    @P0 BRA.U.ANY pp_mha_poll_kv_b2
    STS [R25+UR16+0x580], R56                           // k_cur (+0x580)
    STS [R25+UR16+0x600], R60                           // v_cur (+0x600)
    UIMAD UR38, UR48, 0xc, UR49                         // l*12 + hd
    USHF.L.U32 UR38, UR38, 0x1, URZ                     // (l*12 + hd) * 2
    UIMAD UR38, UR38, UR3, UR35                         // *max_ctx + cur_pos (K_cur slot)
    UIMAD.WIDE.U32 UR40, UR38, 0x80, UR56               // UR40:41 = act_own + 0x61000 + off (keeps UR39!)
    IADD3 R26, P0, PT, R25, UR40, RZ
    IADD3.X R27, PT, PT, RZ, UR41, RZ, P0, !PT
    USHF.L.U32 UR38, UR3, 0x7, URZ                      // V plane stride = max_ctx * 128
    IADD3 R28, P0, PT, R26, UR38, RZ
    IADD3.X R29, PT, PT, R27, RZ, RZ, P0, !PT
    LDCU.64 UR40, c[0x3][0x258]                         // restore {log2(e)*0.125, -1e30f}!
    STG.E.STRONG.GPU desc[UR42][R26.64], R56            // Store K_cur -> KV cache
    STG.E.STRONG.GPU desc[UR42][R28.64], R60            // Store V_cur -> KV cache
    WARPSYNC.ALL
    LDS.128 R56, [R24+UR16+0x580]
    LDS.128 R64, [R24+UR16+0x600]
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
    ISETP.EQ.U32.AND P3, PT, R22, RZ, PT                // P3 = (sub == 0)
    SHFL.BFLY PT, R56, R74, 0x4, 0x1f
    FADD.FTZ R74, R74, R56
    SHFL.BFLY PT, R56, R74, 0x2, 0x1f
    FADD.FTZ R74, R74, R56
    SHFL.BFLY PT, R56, R74, 0x1, 0x1f
    FADD.FTZ R74, R74, R56                              // R74 = s_cur = dot(q_scaled, K_cur)
    // Online-softmax merge (s_cur, 1.0, V_cur) into sub==0's (R48=m, R49=l, R40..47=acc)
    FMNMX R58, R48, R74, !PT                            // m_new = max(m, s_cur)
    FADD.FTZ R59, R48, -R58
    MUFU.EX2 R59, R59                                   // alpha = exp2(m - m_new)
    FADD.FTZ R60, R74, -R58
    MUFU.EX2 R60, R60                                   // p_cur = exp2(s_cur - m_new)
    @P3 MOV R48, R58
    @P3 FFMA.FTZ R49, R49, R59, R60                     // l_new = l * alpha + p_cur
    MOV R62, R59
    MOV R63, R59
    MOV R56, R60
    MOV R57, R60
    @P3 FMUL2.FTZ R40, R40.F32x2.HI_LO, R62.F32x2.HI_LO
    @P3 FMUL2.FTZ R42, R42.F32x2.HI_LO, R62.F32x2.HI_LO
    @P3 FMUL2.FTZ R44, R44.F32x2.HI_LO, R62.F32x2.HI_LO
    @P3 FMUL2.FTZ R46, R46.F32x2.HI_LO, R62.F32x2.HI_LO
    LOP3.LUT R73, R64, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R72, R64, 0x10, RZ
    LOP3.LUT R75, R65, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R74, R65, 0x10, RZ
    LOP3.LUT R77, R66, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R76, R66, 0x10, RZ
    LOP3.LUT R79, R67, 0xffff0000, RZ, 0xc0, !PT
    SHF.L.U32 R78, R67, 0x10, RZ
    @P3 FFMA2.FTZ R40, R72.F32x2.HI_LO, R56.F32x2.HI_LO, R40.F32x2.HI_LO
    @P3 FFMA2.FTZ R42, R74.F32x2.HI_LO, R56.F32x2.HI_LO, R42.F32x2.HI_LO
    @P3 FFMA2.FTZ R44, R76.F32x2.HI_LO, R56.F32x2.HI_LO, R44.F32x2.HI_LO
    @P3 FFMA2.FTZ R46, R78.F32x2.HI_LO, R56.F32x2.HI_LO, R46.F32x2.HI_LO
    ISETP.NE.U32.AND P3, PT, RZ, RZ, PT                 // restore P3 = false for W11!
    // Phase C1: fast 1-pass intra-warp softmax merge across 4 subs (1x MUFU.EX2, 4x FMUL2, ZERO SMEM!)
    pp_mha_intra_merge:
    SHFL.BFLY PT, R56, R48, 0x10, 0x1f
    FMNMX R58, R48, R56, !PT
    SHFL.BFLY PT, R56, R58, 0x8, 0x1f
    FMNMX R58, R58, R56, !PT                            // R58 = m_warp
    FADD.FTZ R59, R48, -R58
    MUFU.EX2 R59, R59                                   // R59 = scale = exp2(m_sub - m_warp)
    MOV R48, R58                                        // m = m_warp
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
    // Spill to mha_merge[w_idx] (+0x0800 + w_idx*0x110)
    IMAD R26, R17, 0x110, RZ
    ISETP.LT.U32.AND P0, PT, R17, 0x8, PT
    UIMAD UR39, UR39, 0x110, UR16
    UIADD3 UR39, UPT, UPT, UR39, 0x0800, URZ
    @P0 STS.128 [R24+UR39], R40
    @P0 STS.128 [R24+UR39+0x80], R44
    @P4 STS.64 [UR39+0x100], R48
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR50], RZ
    USEL UR37, UR28, UR30, UP5
    MOV R25, UR37
    pp_mha_wait_pc:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR50], R25
    @!P0 BRA.U.ANY pp_mha_wait_pc
    @UP5 ULOP3.LUT UR28, UR28, 0x80000000, URZ, 0x3c, !UPT
    @!UP5 ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT
    BRA.U UP6, pp_mha_w07_exit
    UISETP.EQ.U32.AND UP0, UPT, UR18, URZ, UPT
    BRA.U !UP0, pp_tq_dequeue
    // W8 merges 4 (4w) or 12 (12w) partials
    ISETP.LT.U32.AND P0, PT, R17, 0x8, PT               // Restore P0 = (lane < 8) after TRYWAIT!
    UMOV UR33, 0x4
    @UP5 UMOV UR33, 0xc
    ISETP.LT.U32.AND P1, PT, R17, UR33, PT
    @P1 LDS.64 R56, [R26+UR16+0x0900]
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
    BRA.U !UP2, pp_mha_no_rcp
    MUFU.RCP R59, R59
    FMUL.FTZ R56, R56, R59
    BRA.U pp_mha_after_rcp
    pp_mha_no_rcp:
    MOV R28, R58                                        // save m_cta (unnormalized path)
    MOV R29, R59                                        // save l_cta
    pp_mha_after_rcp:
    SHFL.IDX PT, R58, R56, RZ, 0x1f
    MOV R59, R58
    FMUL2.FTZ R40, R40.F32x2.HI_LO, R58.F32x2.HI_LO
    FMUL2.FTZ R42, R42.F32x2.HI_LO, R58.F32x2.HI_LO
    FMUL2.FTZ R44, R44.F32x2.HI_LO, R58.F32x2.HI_LO
    FMUL2.FTZ R46, R46.F32x2.HI_LO, R58.F32x2.HI_LO
    UMOV UR34, 0x1
    UMOV UR39, 0x0910
    pp_mha_merge_loop:
    UISETP.LT.U32.AND UP0, UPT, UR34, UR33, UPT
    BRA.U !UP0, pp_mha_splitk_check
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
    BRA.U pp_mha_merge_loop
    pp_mha_splitk_check:
    BRA.U UP2, pp_mha_store_attn                     // n_splits == 1 -> bit-exact path!
    // attn_part[hd][sp-1] at act_own + UR54 + 0x2a000 + hd*0x440 + (sp-1)*0x110
    UIADD3 UR46, UPT, UPT, UR54, 0x2a000, URZ
    UIMAD UR46, UR49, 0x440, UR46
    UISETP.NE.U32.AND UP0, UPT, UR58, URZ, UPT          // sp > 0 -> publish & exit
    BRA.U !UP0, pp_mha_sp0_merge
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
    BRA.U pp_tq_dequeue
    pp_mha_sp0_merge:
    UIADD3 UR60, UPT, UPT, UR59, -0x1, URZ              // s = n_splits - 1 .. 1
    pp_mha_sp0_loop:
    UIADD3 UR47, UPT, UPT, UR60, -0x1, URZ
    UIMAD UR47, UR47, 0x110, UR46
    IADD3 R30, R24, UR47, RZ
    IADD3 R30, P1, PT, R30, UR10, RZ
    IADD3.X R31, PT, PT, RZ, UR11, RZ, P1, !PT
    MOV R32, UR47
    IADD3 R32, P1, PT, R32, UR10, RZ
    IADD3.X R33, PT, PT, RZ, UR11, RZ, P1, !PT
    pp_mha_sp0_poll:
    @P0 LDG.E.128.STRONG.GPU R60, [R30.64]
    @P0 LDG.E.128.STRONG.GPU R64, [R30.64+0x80]
    @P0 LDG.E.64.STRONG.GPU R56, [R32.64+0x100]
    @P0 VIMNMX3.U32 R34, R60, R61, R62, PT
    @P0 VIMNMX3.U32 R35, R63, R64, R65, PT
    @P0 VIMNMX3.U32 R36, R66, R67, R56, PT
    @P0 VIMNMX3.U32 R34, R34, R35, R36, PT
    @P0 VIMNMX3.U32 R34, R34, R57, R34, PT
    ISETP.EQ.U32.AND P1, PT, R34, RZ, P0
    @P1 BRA.U.ANY pp_mha_sp0_poll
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
    BRA.U UP0, pp_mha_sp0_loop
    MUFU.RCP R58, R29
    MOV R59, R58
    @P0 FMUL2.FTZ R40, R40.F32x2.HI_LO, R58.F32x2.HI_LO
    @P0 FMUL2.FTZ R42, R42.F32x2.HI_LO, R58.F32x2.HI_LO
    @P0 FMUL2.FTZ R44, R44.F32x2.HI_LO, R58.F32x2.HI_LO
    @P0 FMUL2.FTZ R46, R46.F32x2.HI_LO, R58.F32x2.HI_LO
    pp_mha_store_attn:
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
    BRA.U pp_tq_dequeue
    pp_mha_w07_exit:
    ULEA UR36, UR17, UR16, 0x4
    LDS.64 R24, [UR36+0x700]                            // Restore W0..7 {dyn_idx, ord}
    R2UR UR26, R24
    R2UR UR27, R25
    BRA.U pp_tq_dequeue

    // ---- Amortized Previous-Step ActSet Zeroing (overlapped with KIND_LM!) ----
    pp_w811_zero_prev_actset:
    UIADD3 UR40, UPT, UPT, UR52, -0x1, URZ
    ULOP3.LUT UR40, UR40, 0xff, URZ, 0xc0, !UPT
    USHF.L.U32 UR40, UR40, 0x2, URZ
    USHF.L.U32 UR55, UR6, 0x1, URZ
    MOV R24, UR40
    pp_w811_wait_sz_prev:
    @P4 LDG.E.STRONG.GPU R26, [R24.U32+UR10+0x200]
    ISETP.LT.U32.AND P0, PT, R26, UR55, P4
    @P0 BRA.U.ANY pp_w811_wait_sz_prev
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
    pp_w811_zero_loop:
    ISETP.LT.U32.AND P0, PT, R26, 0x3000, PT            // 0x30000 / 16 = 0x3000 u128s
    SHF.L.U32 R28, R26, 0x4, RZ
    IADD3 R28, R28, UR55, RZ
    IADD3 R26, R26, UR40, RZ
    @P0 STG.E.128.STRONG.GPU [R28.U32+UR10], RZ
    @P0 BRA.U.ANY pp_w811_zero_loop
    FENCE.VIEW.ASYNC.G
    UMOV UR32, UR52
    BRA.U pp_w811_after_zero

    // ---- STEP_END / DONE: Cross-Die Argmax -> BF16 124M Embedding (writes Die 0 ActSet[next&1]!) ----
    pp_w811_step_end:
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
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x080], RZ  // w811_bar (mbar 16)
    MOV R25, UR30
    pp_w811_se_bar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x080], R25
    @!P0 BRA.U.ANY pp_w811_se_bar
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT
    MOV R25, 0x1
    @P3 ATOMG.E.ADD.STRONG.GPU PT, R36, [R31.U32+UR10+0x780], R25
    @P3 IADD3 R36, R36, 0x1, RZ
    @P3 ISETP.EQ.U32.AND P0, PT, R36, UR6, PT
    @!P3 ISETP.NE.U32.AND P0, PT, RZ, RZ, PT
    VOTEU.ANY UP0, P0
    UISETP.EQ.U32.AND UP2, UPT, UR47, 0x7, UPT
    BRA.U UP0, pp_w811_last_cta
    BRA.U UP2, pp_teardown
    BRA.U pp_w811_se_wait_amx

    pp_w811_last_cta:
    @P4 LDG.E.64.STRONG.GPU R36, [R30.U32+UR10+0x700]
    @P4 ATOMG.E.MAX.64.STRONG.GPU PT, RZ, [R30.U32+UR10+0x680], R36
    @P4 ATOMG.E.MAX.64.STRONG.GPU PT, RZ, [R30.U32+UR8+0x680],  R36
    @P4 ATOMG.E.ADD.STRONG.GPU PT, RZ, [R31.U32+UR10+0x800], R25
    @P4 ATOMG.E.ADD.STRONG.GPU PT, RZ, [R31.U32+UR8+0x800],  R25
    pp_w811_wait_both:
    LDG.E.STRONG.GPU R34, [R31.U32+UR10+0x800]
    ISETP.GE.U32.AND P0, PT, R34, 0x2, PT
    VOTEU.ANY UP1, P0
    BRA.U !UP1, pp_w811_wait_both
    UISETP.EQ.U32.AND UP1, UPT, UR52, 0x1, UPT
    BRA.U !UP1, pp_w811_prof_skip
    CS2R.32 R34, SR_GLOBALTIMERLO
    @P4 STG.E [RZ.U32+UR10+0xf80], R34
    pp_w811_prof_skip:
    LDG.E.64.STRONG.GPU R36, [R30.U32+UR10+0x680]
    LOP3.LUT R36, R36, 0xffffffff, RZ, 0x3c, !PT
    UISETP.EQ.U32.AND UP1, UPT, UR24, URZ, UPT
    BRA.U !UP1, pp_w811_skip_tok_wr
    LDCU.64 UR40, c[0x0][0x3d0]                         // out_tokens
    USHF.L.U32 UR46, UR52, 0x2, URZ
    MOV R27, UR46
    FENCE.VIEW.ASYNC.G
    @P4 STG.E.STRONG.GPU [R27.U32+UR40], R36
    pp_w811_skip_tok_wr:
    BRA.U UP2, pp_w811_done_publish
    @P4 STG.E.64.STRONG.GPU [R30.U32+UR10+0x700], RZ
    @P4 STG.E.64.STRONG.GPU [R30.U32+UR10+0x680], RZ
    @P4 STG.E.STRONG.GPU    [R31.U32+UR10+0x780], RZ
    @P4 STG.E.STRONG.GPU    [R31.U32+UR10+0x800], RZ
    UIADD3 UR40, UPT, UPT, UR52, 0x1, URZ               // next_step = step + 1
    ULOP3.LUT UR41, UR40, 0x1, URZ, 0xc0, !UPT          // next_parity = next_step & 1
    R2UR UR38, R36                                      // next_tok
    UISETP.GE.U32.AND UP1, UPT, UR38, 0x6230, UPT
    UMOV UR58, URZ
    @UP1 UMOV UR58, 0x1
    UISETP.EQ.U32.AND UP1, UPT, UR58, UR24, UPT         // winner die?
    BRA.U !UP1, pp_w811_se_wait_amx
    BRA.U hyb_emb_f8_decode
    hyb_emb_ret:
    ISETP.EQ.U32.AND P3, PT, RZ, UR18, P4
    ISETP.LT.U32.AND P5, PT, R17, 0x4, PT
    UIADD3 UR40, UPT, UPT, UR52, 0x1, URZ
    ULOP3.LUT UR41, UR40, 0x1, URZ, 0xc0, !UPT
    UISETP.EQ.U32.AND UP1, UPT, UR24, URZ, UPT
    USEL UR36, UR10, UR8, UP1
    USEL UR37, UR11, UR9, UP1
    UIMAD UR54, UR41, 0x30000, URZ
    UIADD3 UR54, UPT, UPT, UR54, 0x1000, URZ
    UIADD3 UR55, UPT, UPT, UR54, 0x02000, URZ
    UIADD3 UR59, UPT, UPT, UR54, 0x0f000, URZ
    LDCU.64 UR38, c[0x0][0x3a0]                         // aux ptr
    LDCU UR58, c[0x0][0x3e4]                            // pos
    UIADD3 UR58, UPT, UPT, UR58, UR40, URZ
    LDS R26, [UR16+0x468]                               // aux_offs[10] = wpe
    LDS R27, [UR16+0x470]                               // aux_offs[12] = ln_w_all
    UIMAD UR58, UR58, 0x600, URZ
    IADD3 R26, R26, UR58, RZ
    // Hoist all 3 wpe (R84..R95) and ln_1_w[0] (R96..R107) LDG.E.128 loads (<=R107 << R126!)
    SHF.L.U32 R28, R17, 0x4, RZ
    IADD3 R29, R28, R27, RZ
    IADD3 R28, R28, R26, RZ
    LDG.E.128 R84, [R28.U32+UR38]                       // wpe iter 0
    LDG.E.128 R88, [R28.U32+UR38+0x200]                 // wpe iter 1
    LDG.E.128 R92, [R28.U32+UR38+0x400]                 // wpe iter 2
    LDG.E.128 R96, [R29.U32+UR38]                       // ln_1_w[0] iter 0
    LDG.E.128 R100, [R29.U32+UR38+0x200]                // ln_1_w[0] iter 1
    LDG.E.128 R104, [R29.U32+UR38+0x400]                // ln_1_w[0] iter 2
    MOV R33, R17
    pp_emb_loop:
    ISETP.LT.U32.AND P1, PT, R33, 0x60, PT
    SHF.L.U32 R38, R33, 0x4, RZ
    @P1 LDS.128 R40, [R38+UR16+0x0800]                  // 8 decoded lossless BF16s wte
    MOV R44, R84
    MOV R45, R85
    MOV R46, R86
    MOV R47, R87
    MOV R64, R96
    MOV R65, R97
    MOV R66, R98
    MOV R67, R99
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
    // h_scaled[0] = bf16(h * ln_1_w[0]) -> Die 0!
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
    // Canonicalize +0.0f -> -0.0f for all 8 h_buf floats -> Die 0!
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
    // Per-16-elem {s1, s2} pair (48 pairs) -> Die 0 ln_part[0] (+0x100)!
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
    MOV R84, R88
    MOV R85, R89
    MOV R86, R90
    MOV R87, R91
    MOV R88, R92
    MOV R89, R93
    MOV R90, R94
    MOV R91, R95
    MOV R96, R100
    MOV R97, R101
    MOV R98, R102
    MOV R99, R103
    MOV R100, R104
    MOV R101, R105
    MOV R102, R106
    MOV R103, R107
    IADD3 R33, R33, 0x20, RZ
    ISETP.LT.U32.AND P0, PT, R33, 0x60, PT
    @P0 BRA.U.ANY pp_emb_loop
    UIMAD UR55, UR53, 0x30000, URZ
    UIADD3 UR55, UPT, UPT, UR55, 0x1000, URZ
    MOV R34, UR55
    MOV R35, 0x1
    FENCE.VIEW.ASYNC.G
    @P4 STG.E.STRONG.GPU [R34.U32+UR10], R35
    @P4 STG.E.STRONG.GPU [R34.U32+UR8],  R35

    pp_w811_se_wait_amx:
    UIMAD UR55, UR53, 0x30000, URZ
    UIADD3 UR55, UPT, UPT, UR55, 0x1000, URZ
    MOV R27, UR55
    pp_w811_amx_loop:
    @P4 LDG.E.STRONG.GPU R34, [R27.U32+UR10]
    ISETP.EQ.U32.AND P0, PT, R34, RZ, P4
    @P0 BRA.U.ANY pp_w811_amx_loop
    pp_w811_amx_ok:
    ULOP3.LUT UR39, UR52, 0xff, URZ, 0xc0, !UPT
    USHF.L.U32 UR39, UR39, 0x2, URZ
    MOV R26, UR39
    MOV R25, 0x1
    @P3 REDG.E.ADD.STRONG.GPU [R26.U32+UR10+0x200], R25
    BRA.U pp_tq_dequeue

    pp_w811_done_publish:
    UIMAD UR55, UR53, 0x30000, URZ
    UIADD3 UR55, UPT, UPT, UR55, 0x1000, URZ
    MOV R34, UR55
    MOV R35, 0x1
    FENCE.VIEW.ASYNC.G
    @P4 STG.E.STRONG.GPU [R34.U32+UR10], R35
    @P4 STG.E.STRONG.GPU [RZ.U32+UR10+0x100], R35
    BRA.U pp_teardown

    // =================================================================================================================
    // TEARDOWN: CTA Sync, TMEM Dealloc, Cooperative ActSet[last] Reset & Persistent Header Reset
    // =================================================================================================================
    pp_teardown:
    BAR.SYNC 0x0
    UCGABAR_ARV
    UCGABAR_WAIT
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
    pp_td_wait1:
    @P5 LDG.E.STRONG.GPU R26, [RZ.U32+UR10+0x180]
    ISETP.LT.U32.AND P0, PT, R26, UR6, P5
    @P0 BRA.U.ANY pp_td_wait1
    BAR.SYNC 0x0
    LDS R25, [UR16+0x784]                               // my_rank
    ULOP3.LUT UR20, URZ, 0x1, UR0, 0x44, !UPT           // (n_steps - 1) & 1
    UIMAD UR20, UR20, 0x30000, URZ
    UIADD3 UR20, UPT, UPT, UR20, 0x1000, URZ
    SHF.L.U32 R25, R25, 0x9, RZ
    IADD3 R25, R25, R16, RZ
    USHF.L.U32 UR29, UR6, 0x9, URZ
    pp_td_zero_last:
    ISETP.LT.U32.AND P0, PT, R25, 0x3000, PT            // 0x30000 / 16 = 0x3000 u128s
    SHF.L.U32 R28, R25, 0x4, RZ
    IADD3 R28, R28, UR20, RZ
    IADD3 R25, R25, UR29, RZ
    @P0 STG.E.128.STRONG.GPU [R28.U32+UR10], RZ
    @P0 BRA.U.ANY pp_td_zero_last
    FENCE.VIEW.ASYNC.G
    BAR.SYNC 0x0
    @P5 ATOMG.E.ADD.STRONG.GPU PT, R23, [RZ.U32+UR10+0x1c0], R22
    @P5 STS [UR16+0x7c0], R23
    BAR.SYNC 0x0
    LDS R24, [UR16+0x7c0]
    IADD3 R24, R24, 0x1, RZ
    ISETP.NE.U32.AND P0, PT, R24, UR6, PT
    @P0 EXIT
    ISETP.LT.U32.AND P0, PT, R16, 0x88, PT
    SHF.L.U32 R26, R16, 0x4, RZ
    @P0 STG.E.128.STRONG.GPU [R26.U32+UR10], RZ
    FENCE.VIEW.ASYNC.G
    EXIT;

    // =================================================================================================================
    // COLD SECTIONS (relocated after EXIT so BF16 layer hot loops stay compact in I-cache!)
    // =================================================================================================================
    // =================================================================================================================
    // COLD: Batched F8C12 LM Streamer (Cross-Iter SW-Pipelined, .NA.LTC256B, relocated after EXIT!)
    // =================================================================================================================
    hyb_w07_lm_batch:
    ULOP3.LUT UR36, UR26, 0x1, URZ, 0xc0, !UPT          // start_par = dyn_idx & 1
    ULOP3.LUT UR36, UR36, UR20, URZ, 0x3c, !UPT         // offset = start_par ^ my_set
    UIADD3 UR59, UPT, UPT, UR26, UR36, URZ
    USHF.R.U32.HI UR59, URZ, 0x1, UR59                  // my_a_lap = (dyn_idx + offset) >> 1
    ULOP3.LUT UR38, UR36, 0x1, URZ, 0x3c, !UPT          // 1 - offset
    UIADD3 UR58, UPT, UPT, UR50, UR38, URZ
    USHF.R.U32.HI UR58, URZ, 0x1, UR58                  // my_cnt = (n_tiles + 1 - offset) >> 1
    UIADD3 UR26, UPT, UPT, UR26, UR50, URZ              // dyn_idx += n_tiles (ALL W0..7 warps!)
    UISETP.EQ.U32.AND UP0, UPT, UR58, URZ, UPT
    BRA.U UP0, pp_tq_dequeue
    UIMAD UR38, UR36, UR6, UR49                         // my_tile0 = my_rank + offset * die_sms
    MOV R22, UR38
    MOV R24, UR38
    MOV R124, UR38
    IMAD.WIDE.U32 R22, R22, 0x4800, R14                 // R22:23 = low ptr
    IMAD.WIDE.U32 R24, R24, 0x4800, R10                 // R24:25 = nib ptr
    IMAD.WIDE.U32 R124, R124, 0x20, R18                 // R124:125 = em0 ptr (safe across escapes!)
    UIMAD UR60, UR6, 0x9000, URZ                        // stride_w  = 2 * die_sms * 0x4800
    UIMAD UR61, UR6, 0x40, URZ                          // stride_em = 2 * die_sms * 0x20
    UIMAD UR54, UR20, 0x30, URZ                         // dynamic tmem_col = my_set * 48
    ULEA UR34, UR20, UR16, 0x3                          // &a_full[my_set]
    // Prologue: issue iter-0 loads into R32..67, R26:27
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R36, R32, desc[UR44][R22.64] {S4 W2 R- B0,1,2,3,4,5}
    LDG.E.NA.LTC256B.128.CONSTANT R56, desc[UR44][R24.64+0x1000] {S4 W2}
    LDG.E.64.CONSTANT R26, desc[UR42][R124.64] {S4 W3}
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R44, R40, desc[UR44][R22.64+0x1800] {S4 W4}
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R52, R48, desc[UR44][R22.64+0x3000] {S4 W4}
    LDG.E.NA.LTC256B.128.CONSTANT R60, desc[UR44][R24.64+0x2800] {S4 W4}
    LDG.E.NA.LTC256B.128.CONSTANT R64, desc[UR44][R24.64+0x4000] {S1 W4}

    hyb_lm_pipe_loop:
    // Drain cur meta (W3) and issue cur escape prefetch (W1) BEFORE next LDG overwrites R26:27!
    @P4 R2UR UR35, R26 {S2 W- R- B1,3}
    LOP3.LUT R79, R27.reuse, 0xffffff, RZ, 0xc0, !PT
    PRMT R70, R27.reuse, 0x3333, RZ
    PRMT R69, R27, 0x3333, RZ
    R2UR UR36, R79
    IADD3 R2, R17, UR35, RZ
    UISETP.NE.U32.AND UP3, UPT, UR36, URZ, UPT
    ISETP.LT.U32.AND P0, PT, R17, UR36, PT
    IMAD.WIDE.U32 R2, R2, 0x4, R122
    @P0 LDG.E R28, desc[UR42][R2.64] {S1 W1 R- B-}
    // Block 0 (low=R32..39, nib=R56..59 -> R80..95)
    LOP3.LUT R71, R56, 0x87878787, RZ, 0xc0, !PT {S1 Y W- R- B2}
    LOP3.LUT R72, R57, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    LOP3.LUT R73, R58, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    LOP3.LUT R74, R59, 0x87878787, RZ, 0xc0, !PT {S1 Y}
    SHF.R.W.U32 R56, R56, 0x4, R56 {S1 Y}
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
    PRMT R80, R32, 0x5140, R71 {S1 Y W- R- B0}
    IMAD.IADD R75, R69, 0x1, R75 {S1 Y}
    PRMT R81, R32, 0x7362, R71 {S1 Y}
    PRMT R82, R33, 0x5140, R72 {S1 Y}
    IMAD.IADD R76, R69, 0x1, R76 {S1 Y}
    PRMT R83, R33, 0x7362, R72 {S1 Y}
    USHF.L.U32 UR39, UR59, 0x1f, URZ {S1 Y}
    PRMT R88, R36, 0x5140, R73 {S1 Y}
    IMAD.IADD R77, R69, 0x1, R77 {S1 Y}
    PRMT R89, R36, 0x7362, R73 {S3 Y}
    MOV R79, UR39 {S1 Y}
    PRMT R90, R37, 0x5140, R74 {S1 Y}
    IMAD.IADD R78, R69, 0x1, R78 {S1 Y}
    PRMT R91, R37, 0x7362, R74 {S1 Y}
    PRMT R84, R34, 0x5140, R75 {S1 Y}
    PRMT R85, R34, 0x7362, R75 {S1 Y}
    PRMT R86, R35, 0x5140, R76 {S1 Y}
    PRMT R87, R35, 0x7362, R76 {S1 Y}
    PRMT R92, R38, 0x5140, R77 {S1 Y}
    PRMT R93, R38, 0x7362, R77 {S1 Y}
    PRMT R94, R39, 0x5140, R78 {S1 Y}
    PRMT R95, R39, 0x7362, R78 {S7 Y}
    hyb_lm_wait_ae:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P1, [UR34+0x10], R79
    @!P1 BRA.U.ANY hyb_lm_wait_ae
    STTM.x16 tmem[UR54], R80 {S1 W- R0 B-}
    // Block 0 (R32..39, R56..59) and meta (R26:27) are dead! Prefetch next Block 0 (W2) + meta (W3) NOW!
    UISETP.GT.U32.AND UP0, UPT, UR58, 0x1, UPT
    BRA.U !UP0, hyb_lm_no_pf0
    IADD3 R22, P1, PT, R22, UR60, RZ
    IADD3.X R23, PT, PT, R23, RZ, RZ, P1, !PT
    IADD3 R24, P1, PT, R24, UR60, RZ
    IADD3.X R25, PT, PT, R25, RZ, RZ, P1, !PT
    IADD3 R124, P1, PT, R124, UR61, RZ
    IADD3.X R125, PT, PT, R125, RZ, RZ, P1, !PT
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R36, R32, desc[UR44][R22.64] {S4 W2 R- B-}
    LDG.E.NA.LTC256B.128.CONSTANT R56, desc[UR44][R24.64+0x1000] {S4 W2}
    LDG.E.64.CONSTANT R26, desc[UR42][R124.64] {S4 W3}
    hyb_lm_no_pf0:
    // Block 1 (low=R40..47, nib=R60..63 -> R96..111 ping-pong! ZERO B0 wait!)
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
    PRMT R96, R40, 0x5140, R71 {S1 Y}
    IMAD.IADD R75, R69, 0x1, R75 {S1 Y}
    PRMT R97, R40, 0x7362, R71 {S1 Y}
    PRMT R98, R41, 0x5140, R72 {S1 Y}
    IMAD.IADD R76, R69, 0x1, R76 {S1 Y}
    PRMT R99, R41, 0x7362, R72 {S1 Y}
    PRMT R104, R44, 0x5140, R73 {S1 Y}
    IMAD.IADD R77, R69, 0x1, R77 {S1 Y}
    PRMT R105, R44, 0x7362, R73 {S1 Y}
    PRMT R106, R45, 0x5140, R74 {S1 Y}
    IMAD.IADD R78, R69, 0x1, R78 {S1 Y}
    PRMT R107, R45, 0x7362, R74 {S1 Y}
    PRMT R100, R42, 0x5140, R75 {S1 Y}
    PRMT R101, R42, 0x7362, R75 {S1 Y}
    PRMT R102, R43, 0x5140, R76 {S1 Y}
    PRMT R103, R43, 0x7362, R76 {S1 Y}
    PRMT R108, R46, 0x5140, R77 {S1 Y}
    PRMT R109, R46, 0x7362, R77 {S1 Y}
    PRMT R110, R47, 0x5140, R78 {S1 Y}
    PRMT R111, R47, 0x7362, R78 {S5 Y}
    STTM.x16 tmem[UR54+0x10], R96 {S1 W- R5 B-}
    // Block 2 (low=R48..55, nib=R64..67 -> R80..95)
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
    PRMT R95, R55, 0x7362, R78 {S5 Y W- R- B5}
    STTM.x16 tmem[UR54+0x20], R80 {S1 W- R0 B-}
    // Cur Blocks 1+2 (R40..55, R60..67) are dead! Prefetch next Blocks 1+2 (W4, ptrs already bumped!)
    UISETP.GT.U32.AND UP0, UPT, UR58, 0x1, UPT
    BRA.U !UP0, hyb_lm_no_pf12
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R44, R40, desc[UR44][R22.64+0x1800] {S4 W4 R- B-}
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R52, R48, desc[UR44][R22.64+0x3000] {S4 W4}
    LDG.E.NA.LTC256B.128.CONSTANT R60, desc[UR44][R24.64+0x2800] {S4 W4}
    LDG.E.NA.LTC256B.128.CONSTANT R64, desc[UR44][R24.64+0x4000] {S1 W4}
    hyb_lm_no_pf12:
    BRA.U UP3, hyb_lm_patch_escapes_cold
    FENCE.VIEW.ASYNC.T {S2 W5 R- B-}
    hyb_lm_signal_af:
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR34], RZ {S1 W- R0 B5}
    UIADD3 UR59, UPT, UPT, UR59, 0x1, URZ
    UIADD3 UR58, UPT, UPT, UR58, -0x1, URZ
    UISETP.NE.U32.AND UP0, UPT, UR58, URZ, UPT
    BRA.U UP0, hyb_lm_pipe_loop
    BRA.U pp_tq_dequeue {S5 W- R- B0,1,2,3,4,5}

    hyb_lm_patch_escapes_cold:
    FENCE.VIEW.ASYNC.T {S2 W5 R- B0}
    UISETP.GT.U32.AND UP0, UPT, UR36, 0x1, UPT
    UMOV UR37, URZ
    BRA.U UP0, hyb_lm_esc_batch_setup
    @P4 R2UR UR38, R28 {S13 Y W- R- B1}
    ULOP3.LUT UP0, URZ, UR38, 0x1, URZ, 0xc0, !UPT
    USHF.R.U32.HI UR40, URZ, 0x4, UR38
    ULOP3.LUT UR40, UR40, 0x3c, URZ, 0xc0, !UPT
    USHF.R.U32.HI UR41, URZ, 0x1, UR38
    ULOP3.LUT UR33, UR41, 0x3, URZ, 0xc0, !UPT
    ULOP3.LUT UR40, UR40, UR33, URZ, 0xfc, !UPT
    UIADD3 UR40, UPT, UPT, UR40, UR54, URZ
    ULOP3.LUT UR41, UR41, 0x1c, URZ, 0xc0, !UPT
    USHF.R.U32.HI UR33, URZ, 0xc, UR38
    ULOP3.LUT UR33, UR33, 0x3, URZ, 0xc0, !UPT
    ULOP3.LUT UR41, UR41, UR33, URZ, 0xfc, !UPT
    ISETP.EQ.U32.AND P0, PT, R17, UR41, PT
    USHF.R.U32.HI UR33, URZ, 0x10, UR38
    MOV R76, UR33
    UMOV UR33, 0x3254
    @UP0 UMOV UR33, 0x5410
    LDTM R75, tmem[UR40] {S2 W0 R- B5}
    @P0 PRMT R75, R75, UR33, R76 {S5 W- R- B0}
    STTM tmem[UR40], R75 {S2 W- R0 B-}
    FENCE.VIEW.ASYNC.T {S3 W5 R- B0}
    BRA.U hyb_lm_signal_af
    hyb_lm_esc_batch_setup:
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
    UMOV UR48, URZ
    UMOV UR49, URZ
    MOV R73, UR37
    SHFL.IDX PT, R74, R28, R73, 0x1f {S2 W1 R- B-}
    R2UR UR38, R74 {S13 Y W- R- B1}
    hyb_lm_esc_inner_loop:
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
    BRA.U !UP6, hyb_lm_esc_no_fence
    FENCE.VIEW.ASYNC.T {S2 W5 R- B-}
    UMOV UR48, URZ
    UMOV UR49, URZ
    hyb_lm_esc_no_fence:
    LDTM R75, tmem[UR40] {S1 W0 R- B0,5}
    @!UP1 ULOP3.LUT UR48, UR48, UR39, URZ, 0xfc, !UPT
    @UP1  ULOP3.LUT UR49, UR49, UR39, URZ, 0xfc, !UPT
    R2UR UR38, R74 {S2 W- R- B1}
    @P0 PRMT R75, R75, UR33, R76 {S5 W- R- B0}
    STTM tmem[UR40], R75 {S1 W- R0 B-}
    BRA.U UP5, hyb_lm_esc_inner_loop
    FENCE.VIEW.ASYNC.T {S2 W5 R- B0}
    UISETP.LE.U32.AND UP0, UPT, UR36, 0x20, UPT
    BRA.U UP0, hyb_lm_signal_af
    UIADD3 UR36, UPT, UPT, UR36, -0x20, URZ
    UIADD3 UR35, UPT, UPT, UR35, 0x20, URZ
    IADD3 R70, R17, UR35, RZ
    ISETP.LT.U32.AND P0, PT, R17, UR36, PT
    IMAD.WIDE.U32 R70, R70, 0x4, R122
    @P0 LDG.E R28, desc[UR42][R70.64] {S1 W1 R- B-}
    UMOV UR37, URZ
    BRA.U hyb_lm_esc_batch_setup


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
    USHF.L.U32 UR36, UR46, 0x5, URZ
    ULEA UR36, UR56, UR36, 0x3                          // tile * 32 + wq * 8
    MOV R24, UR36
    IADD3 R24, P0, PT, R24, UR38, RZ
    IADD3.X R25, PT, PT, RZ, UR39, RZ, P0, !PT
    LDG.E.64 R72, [R24.64]                              // {esc_off, (hb << 24) | esc_cnt}
    // Overlap all 6 lm_own LDG.E.64s (R74..R85) with em_own RTT (0x1800 stride/block!)
    USHF.L.U32 UR58, UR56, 0x5, URZ                     // wq * 32
    SHF.R.U32.HI R35, RZ, 0x4, R17                      // wave0 = lane >> 4
    LOP3.LUT R37, R17, 0x8, RZ, 0xc0, !PT
    SHF.R.U32.HI R37, RZ, 0x3, R37                      // invariant half = (lane >> 3) & 1
    LOP3.LUT R36, R17, 0x7, RZ, 0xc0, !PT               // j = lane & 7
    SHF.L.U32 R38, R36, 0x2, RZ
    IADD3 R39, R38, UR58, RZ
    IADD3 R39, R39, UR57, RZ
    SHF.L.U32 R41, R39, 0x5, RZ
    LOP3.LUT R42, R35, 0x1, RZ, 0xc0, !PT
    SHF.L.U32 R43, R42, 0x4, RZ
    SHF.L.U32 R44, R37, 0x3, RZ
    IADD3 R41, R41, R43, RZ
    IADD3 R41, R41, R44, RZ
    SHF.L.U32 R45, R39, 0x4, RZ
    SHF.L.U32 R46, R42, 0x3, RZ
    IADD3 R45, R45, R46, RZ
    IADD3 R45, R45, 0x1000, RZ
    IADD3 R64, P3, PT, R41, UR48, RZ
    IADD3.X R65, PT, PT, RZ, UR49, RZ, P3, !PT
    IADD3 R66, P3, PT, R45, UR48, RZ
    IADD3.X R67, PT, PT, RZ, UR49, RZ, P3, !PT
    LDG.E.64 R74, [R64.64]                              // low iter 0
    LDG.E.64 R76, [R64.64+0x1800]                       // low iter 1
    LDG.E.64 R78, [R64.64+0x3000]                       // low iter 2
    LDG.E.64 R80, [R66.64]                              // nib iter 0
    LDG.E.64 R82, [R66.64+0x1800]                       // nib iter 1
    LDG.E.64 R84, [R66.64+0x3000]                       // nib iter 2
    R2UR UR60, R72                                      // esc_off
    R2UR UR61, R73                                      // (hb << 24) | esc_cnt
    USHF.R.U32.HI UR38, URZ, 0x18, UR61
    UIMAD UR38, UR38, 0x01010101, URZ                   // UR38 = hb4
    // Decode 96 groups of 8 BF16 (K=768, group_waves=2) -> smem + 0x0800 (mha_merge, idle at STEP_END).
    MOV R33, R17
    hyb_emb_decode_loop:
    ISETP.LT.U32.AND P1, PT, R33, 0x60, PT
    MOV R40, R74
    MOV R41, R75
    MOV R42, R80
    MOV R43, R81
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
    @P1 STS.128 [R38+UR16+0x0800], R44
    MOV R74, R76
    MOV R75, R77
    MOV R76, R78
    MOV R77, R79
    MOV R80, R82
    MOV R81, R83
    MOV R82, R84
    MOV R83, R85
    IADD3 R33, R33, 0x20, RZ
    ISETP.LT.U32.AND P0, PT, R33, 0x60, PT
    @P0 BRA.U.ANY hyb_emb_decode_loop
    ULOP3.LUT UR37, UR61, 0xffffff, URZ, 0xc0, !UPT
    UIADD3 UR38, UPT, UPT, UR16, 0x0800, URZ
    MOV R33, R17
    hyb_emb_esc_loop:
    ISETP.LT.U32.AND P0, PT, R33, UR37, PT
    VOTEU.ANY UP1, P0
    BRA.U !UP1, hyb_emb_esc_done
    IADD3 R34, R33, UR60, RZ
    MOV R64, UR50
    MOV R65, UR51
    IMAD.WIDE.U32 R64, R34, 0x4, R64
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
    BRA.U hyb_emb_esc_loop
    hyb_emb_esc_done:
    BRA.U hyb_emb_ret
  }
}
