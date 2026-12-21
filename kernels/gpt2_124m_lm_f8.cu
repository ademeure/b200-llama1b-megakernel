// =====================================================================================================================
// GPT-2 124M Dual-Die Single-GPU (1x B200 / 1x B300) — TP_v2 N=2 TP BF16 Layers + F8C12 LM (14.76 bpw)
// =====================================================================================================================
// Implementation : Single bare `__sass__` block (0 CUDA fallback, 0 spills, 0 stack, REG=126)
// Architecture   : Arun Demeure (N=2 Megatron-TP TP_v2, cl=1, BF16 layers + F8C12 LM, Policy L)
// Copyright (c) 2026 Arun Demeure
// SPDX-License-Identifier: MIT
// =====================================================================================================================
// Full openai-community/gpt2 decode on Dual-Die Single-GPU (1x B200 sm_100a / 1x B300 sm_103a), N=2 Megatron-TP:
//   Geometry     : 12L, H=768, FFN=3072, 12Q/12KV MHA (hd=64), 6Q/6KV heads/die, tied wte 50,257->50,272,
//                  learned wpe (max_ctx=1024), defer-scalar 1-pass FP32 LayerNorm (eps=1e-5), gelu_new (MUFU.TANH).
//   TP Layout    : 264 full K=768 BF16/L (24 KiB) + 48 BF16 O/L (12 KiB) + 1,571 F8C12 LM/die (lm0/lm1).
//   Policy L     : Policy L (lm_f8, default mode=0x2010 cap=32 ENL2): BF16 layers + F8C12 LM (8T+11S+2RF).
//   Optimizations: Split-Wave QKV (r<24: Q, 24..47: V, 48..S-7: K preloaded, S-6..S-1: sp=0 ATTN) + Split-Wave FC;
//                  always-12w stride-48 MHA (1/2-tok fast paths, unrolled Phase C merge, direct K/V_cur commit);
//                  sticky partial-accept polling (POPC<=4 direct tail, FLO.U32 quiet backoff); 1-RTT dual-die embed.
//
// VERIFIED BENCHMARKS — Dual-Die Single-GPU (1x B200 76/72 & 1x B300 78/70, cl=1, diff=0.0 across all 3 engines):
//   Model bytes  : 247,087,104 B raw BF16; Equiv. Raw TB/s != Actual NCU DRAM TB/s!
//
//   Workload     B200 Latency  B200 tok/s   Equiv. Raw  Notes / B200 NCU / B300 (78/70)
//   -----------  ------------  -----------  ----------  ---------------------------------------------------------------
//   c32_s16      93.74 us      10,668 t/s   2.636 eq    0-unpack BF16 layers + F8C12 LM head
//   c32_s48      93.31 us      10,717 t/s   2.648 eq    NCU: 118.69 MB/st, 1.269 TB/s act | B300: 10,593 t/s (94.40 us)
//   c32_s127     94.13 us      10,624 t/s   2.625 eq    127-step decode (crosses cur_pos=128)
//   c512_s16     107.57 us     9,297 t/s    2.297 eq    Mid-ctx 12w split-K MHA
//   c896_s127    115.04 us     8,693 t/s    2.148 eq    Near-max-ctx (896..1023) | B300: 8,611 t/s (116.14 us)
//
// HARDWARE FOOTPRINT & VERIFICATION:
//   Grid / Cluster  : 148 persistent CTAs on 1x B200/B300 (2 on-package dies), cl=1, 512 threads (16 warps)
//   Registers / Mem : REG=126/thread, 0 spills, 0 stack; SMEM=229,376 B (0x38000, 45 mbarriers); 512/512 TMEM cols
//   Correctness     : diff == 0.0 across bf16 == lm_f8 == f8c12 on sm_100a and sm_103a (zero-MEMBAR argmax)
//
// ---------------------------------------------------------------------------------------------------------------------
// TERMINOLOGY GLOSSARY & MODE BITS
// ---------------------------------------------------------------------------------------------------------------------
//   ActSet          : Ping-pong global buffer (ActSet[step & 1], stride 0x50000 B at +0x1000); KV starts at +0xA1000.
//   TaskDesc        : 16B descriptor in SMEM ring tq[0..3] (+0x480) pushed by W14 to W0..7, W8..11, and W12.
//   Split-Wave      : QKV/FC partition across 70..78 SMs/die so r>=S-6 start sp=0 ATTN with zero QKV wave wait.
//   Policy L        : Reverse pin index (my_total_all - 1 - ord) keeping LM head on-chip (TMEM/SMEM/RF).
//   step_done       : Monotonic counter at +0x080 published before dual-die embed so next step starts cleanly.
//   mode bits       : [0]=no_tmem, [1]=no_smem, [2]=no_rf, [4]=ENL2 (vs ELL2), [14:8]=l2_cap (0->127), [15]=prof.
//
// ---------------------------------------------------------------------------------------------------------------------
// 6-ENGINE WARP-SPECIALIZED PERSISTENT PIPELINE (cl=1, 16 WARPS)
// ---------------------------------------------------------------------------------------------------------------------
//   W0..7  : Weight feeder (TMEM/SMEM/RF pins + L2 ELL2/EFL2 -> TMEM A-ring) & joins W8..11 for 12w MHA.
//   W8..11 : Deferred-LN epilogues, res+bias+LN, 12w split-K MHA, LM argmax/logits, STEP_END & 1-RTT dual-die embed.
//   W12    : tcgen05 Tensor Core engine (F=8 Fake-M, kIdesc=0x08020490, split layer & LM fast loops).
//   W13    : Role-filtered activation/peer-partial loader (sticky partial-accept polling, quiet backoff).
//   W14    : Static my_rank TP state machine pushing TaskDescs into tq[0..3] (zero ATOMG tickets).
//   W15    : Role-filtered activation loader, 1-pass FP32 LayerNorm (MUFU.RSQ), peer sentinel polling.
//   Waterfall (prof=1, step==1): t_flag[0..47] +0x900..+0xa78, t_lm_start +0xa80, t_lm_done +0xa88,
//     t_amx_done +0xa90, t_emb_done +0xa98, t_mlp1[0..11] +0xb00, t_q_ready[0..11] +0xc00, t_end +0xf80.
// =====================================================================================================================
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1000 && __CUDA_ARCH__ != 1030
#error "gpt2_124m_lm_f8_mk requires sm_100a/sm_103a (B200/B300); sm_120a lacks tcgen05/TMEM."
#endif
using bf16 = __nv_bfloat16;

struct alignas(16) MkConstTP2 {
  uint64_t mbar_init[64];           // 0x0000..0x01ff: pre-encoded SM100 mbarriers [0..44] (cluster_size=1)
  uint2    tcgen05_idesc;           // 0x0200..0x0207: {0, 0x08020490}
  uint2    pad_0208;                // 0x0208..0x020f
  uint4    b_smem_desc_hi;          // 0x0210..0x021f: {0, 0x4008, 0, 0x4008}
  uint2    l2_evict_first;          // 0x0220..0x0227: {0, 0x12f00000}
  uint2    l2_evict_last;           // 0x0228..0x022f: {0, 0x14f00000}
  uint2    tmem_alloc_masks;        // 0x0230..0x0237: {0xffff, 0x1}
  uint2    tmem_dealloc_masks;      // 0x0238..0x023f: {0xffff0000, 0xfffffffe}
  uint2    argmax_init;             // 0x0240..0x0247: {-inf, 0xffffffff}
  uint2    gelu_consts;             // 0x0248..0x024f: {sqrt(2/pi), 0.044715f}
  uint2    ln_consts;               // 0x0250..0x0257: {1/768, 1e-5f}
  uint2    attn_consts;             // 0x0258..0x025f: {log2(e)*0.125f, -1e30f}
  uint8_t  warp_dispatch[16];       // 0x0260..0x026f: W0..7=0, W8..11=2, W12=4, W13=8, W14=16, W15=32
  uint32_t cid_desc_off[8];         // 0x0270..0x028f: cid * 0x600 >> 4
};

static_assert(offsetof(MkConstTP2, mbar_init)          == 0x0000, "mbar_init");
static_assert(offsetof(MkConstTP2, tcgen05_idesc)      == 0x0200, "tcgen05_idesc");
static_assert(offsetof(MkConstTP2, b_smem_desc_hi)     == 0x0210, "b_smem_desc_hi");
static_assert(offsetof(MkConstTP2, l2_evict_first)     == 0x0220, "l2_evict_first");
static_assert(offsetof(MkConstTP2, l2_evict_last)      == 0x0228, "l2_evict_last");
static_assert(offsetof(MkConstTP2, tmem_alloc_masks)   == 0x0230, "tmem_alloc_masks");
static_assert(offsetof(MkConstTP2, tmem_dealloc_masks) == 0x0238, "tmem_dealloc_masks");
static_assert(offsetof(MkConstTP2, argmax_init)        == 0x0240, "argmax_init");
static_assert(offsetof(MkConstTP2, gelu_consts)        == 0x0248, "gelu_consts");
static_assert(offsetof(MkConstTP2, ln_consts)          == 0x0250, "ln_consts");
static_assert(offsetof(MkConstTP2, attn_consts)        == 0x0258, "attn_consts");
static_assert(offsetof(MkConstTP2, warp_dispatch)      == 0x0260, "warp_dispatch");
static_assert(offsetof(MkConstTP2, cid_desc_off)       == 0x0270, "cid_desc_off");

constexpr MkConstTP2 make_mk_const_tp2() {
  MkConstTP2 t{};
  for (uint32_t i = 0; i < 45u; ++i) {
    uint32_t exp = 1u;
    if (i < 2u || (i >= 6u && i < 8u) || i == 16u) exp = 4u;    // a_full[2], d_empty[2], w811_bar
    if (i == 17u) exp = 12u;                                    // w011_bar (+0x088, 12w MHA)
    if (i == 18u) exp = 8u;                                     // w07_bar (+0x090, step-0 smem_pin sync)
    if (i >= 12u && i < 16u) exp = 13u;                         // tq_empty[4] (W0..7 + W8..11 + W12)
    uint32_t enc = 0x100000u - exp;
    uint64_t w = (uint64_t(enc << 11) << 32) | uint64_t(enc << 1);
    if ((i >= 2u && i < 4u) || (i >= 6u && i < 8u) || (i >= 12u && i < 16u) ||
        (i >= 19u && i < 23u) || (i >= 41u && i < 45u)) {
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
  t.argmax_init        = {0xff800000u, 0xffffffffu};          // {-inf, 0xffffffff}
  t.gelu_consts        = {0x3f4c422au, 0x3d372713u};          // {sqrt(2/pi), 0.044715f}
  t.ln_consts          = {0x3aaaaaabU, 0x3727c5acu};          // {1/768, 1e-5f}
  t.attn_consts        = {0x3e38aa3bu, 0xf149f2cau};          // {log2(e)*0.125f, -1e30f}
  for (uint32_t w = 0; w < 16u; ++w) {
    t.warp_dispatch[w] = (w < 8u) ? 0u : (w < 12u) ? 2u : (w == 12u) ? 4u :
                         (w == 13u) ? 8u : (w == 14u) ? 16u : 32u;
  }
  for (uint32_t i = 0; i < 6u; ++i) t.cid_desc_off[i] = (i * 0x600u) >> 4;
  return t;
}

__constant__ MkConstTP2 k_tp2 = make_mk_const_tp2();

extern "C" __global__ void __launch_bounds__(512, 1)
gpt2_124m_lm_f8_mk(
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
    uint32_t n_layers,
    uint32_t lm_tiles16,
    uint32_t max_ctx,
    uint32_t pos,
    uint32_t token_id,
    uint32_t num_steps,
    uint32_t mode,
    uint32_t o_byte_off) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint32_t sm_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("" : "+r"(sm_base) :: "memory");
  __sass__(in(sm = sm_base), force) {
    // =================================================================================================================
    // SETUP: SM/Die Identity (cl=1), TMEM 512-col Alloc, Mbar Init, Exact Split-Wave UR7, 6-Engine Dispatch
    //   UR0=n_steps, UR2=mode, UR3=max_ctx, UR4=n_layers, UR5=lm_tiles16, UR6=die_sms, UR7=my_total_all-1,
    //   UR8:9=act_peer, UR10:11=act_own, UR16=SMEM, UR17=warp, UR24=side, UR25=my_rank, UR42:43=ELL2, UR44:45=EFL2.
    // =================================================================================================================
    R2UR UR16, $sm                                      // CTA SMEM base (1024B-aligned)
    S2R R16, SR_TID.X                                   // tid = threadIdx.x (0..511)
    LOP3.LUT R17, R16, 0x1f, RZ, 0xc0, !PT              // lane = tid & 31
    SHF.R.U32.HI R18, RZ, 0x5, R16                      // warp = tid >> 5
    R2UR UR17, R18                                      // uniform warp id (0..15)
    ISETP.EQ.U32.AND P4, PT, R17, RZ, PT                // P4 = (lane == 0), persistent
    S2R R22, SR_VIRTUALSMID                             // hardware virtual SM id
    LDCU.64 UR22, c[0x0][0x3d0]                         // sm_side table ptr
    LDG.E.U8.CONSTANT R22, [R22.U32+UR22]               // sm_side[smid] = (side<<7)|rank
    R2UR UR25, R22                                      // uniform sm_entry
    USHF.R.U32.HI UR24, URZ, 0x7, UR25                  // UR24 = side (die 0 or 1)
    ULOP3.LUT UR25, UR25, 0x7f, URZ, 0xc0, !UPT         // UR25 = my_rank (0..die_sms-1)
    USHF.L.U32 UR30, UR24, 0x3, URZ                     // side * 8 B
    LDCU.64 UR4, c[0x0][0x3e8]                          // {UR4=n_layers, UR5=lm_tiles16}
    LDCU UR3, c[0x0][0x3f0]                             // UR3 = max_ctx
    LDCU UR0, c[0x0][0x3fc]                             // UR0 = num_steps
    LDCU UR2, c[0x0][0x400]                             // UR2 = mode (pins|ENL2|l2_cap|prof)
    UISETP.EQ.U32.AND UP0, UPT, UR0, URZ, UPT           // num_steps == 0?
    @UP0 UMOV UR0, 0x1                                  // clamp num_steps >= 1
    LDCU.64 UR34, c[0x0][UR30+0x3c0]                    // rw_own = rw[side]
    ULOP3.LUT UR30, UR30, 0x8, URZ, 0x3c, !UPT          // (side ^ 1) * 8 B
    UIADD3.64 UR10, UPT, UPT, UR34, 0x0, URZ            // UR10:11 = act_own
    LDCU.64 UR32, c[0x0][UR30+0x3c0]                    // rw_peer = rw[side ^ 1]
    UIADD3.64 UR8, UPT, UPT, UR32, 0x0, URZ             // UR8:9 = act_peer
    UISETP.EQ.U32.AND UP0, UPT, UR17, 0xc, UPT          // W12?
    UISETP.NE.U32.AND UP1, UPT, UR17, URZ, UPT          // !W0?
    BRA.U UP0, tp2_setup_w12_tmem                       // W12 allocates 512 TMEM cols
    BRA.U UP1, tp2_setup_init_mbar                      // W1..11,13..15 skip W0 setup

    MOV R28, RZ                                         // die_sms = 0
    UIADD3 UR30, UPT, UPT, UR22, 0x100, URZ             // sm_side end (+256 B)
    tp2_setup_cnt_loop:
    LDG.E.U8.CONSTANT R26, [R17.U32+UR22]               // load sm_side[k*32 + lane]
    SHF.R.U32.HI R27, RZ, 0x7, R26                      // entry side bit
    UIADD3.64 UR22, UPT, UPT, UR22, 0x20, URZ           // advance ptr +32 B
    UISETP.NE.U32.AND UP0, UPT, UR22, UR30, UPT         // more chunks?
    ISETP.NE.U32.AND P0, PT, R26, 0xff, PT              // valid entry?
    ISETP.EQ.U32.AND P0, PT, R27, UR24, P0              // matches my die?
    VOTE.ANY R26, PT, P0                                // ballot matching SMs
    POPC R26, R26                                       // popcount chunk
    IADD3 R28, R28, R26, RZ                             // die_sms += popc
    BRA.U UP0, tp2_setup_cnt_loop                       // next 32 SMs
    LDCU.64 UR28, c[0x0][0x3b8]                         // aux_offs ptr (19 x u32)
    ISETP.LT.U32.AND P0, PT, R17, 0x13, PT              // lane < 19
    @P0 SHF.L.U32 R27, R17, 0x2, RZ                     // byte off = lane * 4
    @P0 LDG.E.CONSTANT R26, [R27.U32+UR28]              // load aux_offs[lane]
    @P0 STS [R27+UR16+0x440], R26                       // cache at SMEM +0x440
    MOV R29, UR25                                       // R29 = my_rank
    MOV R30, UR0                                        // R30 = n_steps
    MOV R31, UR4                                        // R31 = n_layers
    @P4 STS.128 [UR16+0x780], R28                       // save {die_sms,rank,steps,n_layers}
    BRA.U tp2_setup_init_mbar                           // join mbar init

    tp2_setup_w12_tmem:
    UMOV UR22, 0x10                                     // 16 x 32 = 512 TMEM cols
    tp2_setup_tmem_retry:
    DEPBAR.LE SB0, 0x36                                 // alloc barrier check
    UTCATOMSWS.FIND_AND_SET.ALIGN UP1, UR20, UR22       // claim 512 cols (taddr == 0)
    BRA.U UP1, tp2_setup_tmem_ok                        // alloc succeeded
    NANOSLEEP 0x64                                      // yield 100 ns before retry
    BRA.U tp2_setup_tmem_retry                          // retry alloc
    tp2_setup_tmem_ok:
    LDC.64 R22, c[0x3][0x230]                           // {0xffff col_mask, 0x1 owner}
    @P4 ATOMS.OR RZ, [UR16-0x3ac], R22                  // record TMEM col mask
    @P4 ATOMS.OR RZ, [UR16-0x3a8], R23                  // record TMEM owner bit
    UVIRTCOUNT.DEALLOC.SMPOOL 0x80                      // release alloc permit
    @P4 STS.U8 [UR16-0x3a4], R23                        // mark permit released

    tp2_setup_init_mbar:
    ISETP.LT.U32.AND P0, PT, R16, 0x2d, PT              // init mbarriers [0..44]
    SHF.L.U32 R22, R16, 0x3, RZ                         // mbar byte off = tid * 8
    @P0 LDC.64 R24, c[0x3][R22]                         // load pre-encoded mbar word
    @P0 STS.64 [R22+UR16], R24                          // write mbar[tid]
    FENCE.VIEW.ASYNC.S                                  // fence mbar init
    SYNCS.CCTL.IVALL                                    // invalidate async L1 cache
    BAR.SYNC 0x0                                        // CTA sync (ZERO cluster barrier!)
    LDCU.64 UR42, c[0x3][0x228]                         // UR42:43 = L2::evict_last
    LDCU.64 UR44, c[0x3][0x220]                         // UR44:45 = L2::evict_first
    LDS.128 R28, [UR16+0x780]                           // load {die_sms,rank,steps,n_layers}
    R2UR UR6, R28                                       // UR6 = die_sms
    // Exact UR7 = my_total_all - 1 matching Split-Wave QKV + Split-Wave FC + 2-stage DOWN + LM!
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x30, UPT         // r < 48?
    BRA.U !UP0, tp2_setup_hi_cnt                        // r >= 48: K + mlp1
    UMOV UR30, 0x4                                      // r < 48: 1 Q/V + 1 mlp0 + 2 DOWN = 4
    BRA.U tp2_setup_pl_done                             // multiply by n_layers
    tp2_setup_hi_cnt:
    UMOV UR30, URZ                                      // per_layer = 0
    UIADD3 UR33, UPT, UPT, UR6, -0x6, URZ               // S - 6
    UISETP.LT.U32.AND UP0, UPT, UR25, UR33, UPT         // r < S - 6 (K owner)?
    BRA.U !UP0, tp2_setup_fc_cnt                        // r >= S-6: 0 QKV tiles!
    UIADD3 UR31, UPT, UPT, UR25, -0x18, URZ             // t = 24 + (r - 48) = r - 24
    UIADD3 UR32, UPT, UPT, UR6, -0x36, URZ              // k_stride = S - 54
    tp2_setup_k_cnt:
    UISETP.LT.U32.AND UP0, UPT, UR31, 0x30, UPT         // t < 48?
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ          // ++per_layer (K)
    @UP0 UIADD3 UR31, UPT, UPT, UR31, UR32, URZ         // t += S - 54
    BRA.U UP0, tp2_setup_k_cnt                          // next K wave
    tp2_setup_fc_cnt:
    UMOV UR31, UR25                                     // t = r (48..S-1)
    UIADD3 UR32, UPT, UPT, UR6, -0x30, URZ              // fc_stride = S - 48
    tp2_setup_fchi_cnt:
    UISETP.LT.U32.AND UP0, UPT, UR31, 0x60, UPT         // t < 96?
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ          // ++per_layer (mlp1)
    @UP0 UIADD3 UR31, UPT, UPT, UR31, UR32, URZ         // t += S - 48
    BRA.U UP0, tp2_setup_fchi_cnt                       // next mlp1 wave
    tp2_setup_pl_done:
    UIMAD UR30, UR30, UR4, URZ                          // full layer stages = per_layer * 12
    UMOV UR31, UR25                                     // t = my_rank
    tp2_setup_lm_cnt:
    UISETP.LT.U32.AND UP0, UPT, UR31, UR5, UPT          // t < lm_tiles16?
    @UP0 UIADD3 UR30, UPT, UPT, UR30, 0x1, URZ          // ++total for LM tile
    @UP0 UIADD3 UR31, UPT, UPT, UR31, UR6, URZ          // t += die_sms
    BRA.U UP0, tp2_setup_lm_cnt                         // next owned LM tile
    UIADD3 UR7, UPT, UPT, UR30, -0x1, URZ               // UR7 = my_total_all - 1 (Policy L)
    LDCU.U8 UR1, c[0x3][UR17+0x260]                     // warp_dispatch[warp]
    ULOP3.LUT UP0, URZ, UR1, 0x2, URZ, 0xc0, !UPT       // W8..11
    ULOP3.LUT UP1, URZ, UR1, 0x4, URZ, 0xc0, !UPT       // W12
    ULOP3.LUT UP2, URZ, UR1, 0x8, URZ, 0xc0, !UPT       // W13
    ULOP3.LUT UP3, URZ, UR1, 0x10, URZ, 0xc0, !UPT      // W14
    ULOP3.LUT UP4, URZ, UR1, 0x20, URZ, 0xc0, !UPT      // W15
    UMOV UR19, URZ                                      // tq_seq = 0
    BRA.U UP0, tp2_eng_w811                             // dispatch W8..11
    BRA.U UP1, tp2_eng_w12                              // dispatch W12
    BRA.U UP2, tp2_eng_w13                              // dispatch W13
    BRA.U UP3, tp2_eng_w14                              // dispatch W14
    BRA.U UP4, tp2_eng_w15                              // dispatch W15
    BRA.U tp2_eng_w07                                   // dispatch W0..7

    // =================================================================================================================
    // ENGINE 1: [W0..7] Split Layer/LM Weight Feeder + Raw-BF16 Half-K O + Always-12w MHA Helper
    // =================================================================================================================
    tp2_eng_w07:
    ULOP3.LUT UR18, UR17, 0x3, URZ, 0xc0, !UPT          // q = warp & 3
    USHF.R.U32.HI UR20, URZ, 0x2, UR17                  // my_set = warp >> 2 (0/1)
    ISETP.EQ.U32.AND P5, PT, RZ, UR18, P4               // P5 = (q==0 && lane==0)
    USHF.L.U32 UR30, UR24, 0x3, URZ                     // side * 8 B
    USHF.L.U32 UR34, UR18, 0x5, URZ                     // q * 32
    IADD3 R20, R17, UR34, RZ                            // lane128 = q*32 + lane (0..127)
    SHF.L.U32 R21, R20, 0x4, RZ                         // R21 = lane128 * 16 B (nib/smem)
    SHF.L.U32 R20, R20, 0x5, RZ                         // R20 = lane128 * 32 B (low)
    LDCU.64 UR32, c[0x0][UR30+0x380]                    // w_own = w[side] (BF16 layers+O)
    LDCU.64 UR34, c[0x0][UR30+0x3a0]                    // em_own = em[side] (LM only!)
    IADD3 R12, P0, PT, R20, UR32, RZ                    // w_own + l128*32 lo
    IADD3.X R13, PT, PT, RZ, UR33, RZ, P0, !PT          // R12:13 = w_own + l128*32
    IADD3 R14, P0, PT, R21, UR32, RZ                    // unused on BF16 layers
    IADD3.X R15, PT, PT, RZ, UR33, RZ, P0, !PT          // hi
    MOV R20, R21                                        // R20 = lane128 * 16 B (SMEM off)
    USHF.L.U32 UR36, UR18, 0x3, URZ                     // q * 8 B
    MOV R18, UR36                                       // R18 = q * 8
    IADD3 R18, P0, PT, R18, UR34, RZ                    // meta lo
    IADD3.X R19, PT, PT, RZ, UR35, RZ, P0, !PT          // R18:19 = em_own + q*8
    UIMAD.WIDE.U32 UR36, UR5, 0x20, UR34                // esc_pool_own = em_own + lm_tiles16*32
    MOV R122, UR36                                      // esc_pool lo
    MOV R123, UR37                                      // esc_pool hi
    USHF.R.U32.HI UR23, URZ, 0x8, UR2                   // mode >> 8
    ULOP3.LUT UR23, UR23, 0x7f, URZ, 0xc0, !UPT         // UR23 = l2_cap = mode[14:8]
    UISETP.EQ.U32.AND UP0, UPT, UR23, URZ, UPT          // l2_cap == 0?
    @UP0 UMOV UR23, 0x7f                                // default: all >= pins use ELL2/ENL2
    ULOP3.LUT UR12, UR2, 0x10, URZ, 0xc0, !UPT          // UR12 = use_normal_l2 (mode&0x10)
    ULOP3.LUT UR13, UR2, 0x1, URZ, 0xc0, !UPT           // UR13 = no_tmem (mode&0x1)
    ULOP3.LUT UR14, UR2, 0x2, URZ, 0xc0, !UPT           // UR14 = no_smem (mode&0x2)
    ULOP3.LUT UR15, UR2, 0x4, URZ, 0xc0, !UPT           // UR15 = no_rf (mode&0x4)
    UMOV UR26, URZ                                      // my_a_lap = 0 (per warp-set!)
    UMOV UR27, URZ                                      // ord = 0 (per-step)
    UMOV UR28, URZ                                      // w011_bar_phase = 0

    // -----------------------------------------------------------------------------------------------------------------
    // SHARED TASK DEQUEUE: tq[0..3] SMEM Ring (+0x400) — W0..7 (0), W8..11 (2), W12 (4)
    // -----------------------------------------------------------------------------------------------------------------
    tp2_tq_dequeue:
    ULOP3.LUT UR38, UR19, 0x3, URZ, 0xc0, !UPT {S2 W- R- B0,1,2,3,4,5} // tq_slot (drain ghost Bs)
    USHF.R.U32.HI UR39, URZ, 0x2, UR19                  // tq_lap = tq_seq >> 2
    ULEA UR38, UR38, UR16, 0x3                          // UR38 = UR16 + slot*8
    USHF.L.U32 UR39, UR39, 0x1f, URZ                    // expect_phase = lap << 31
    MOV R28, UR39                                       // R28 = tq_full phase
    tp2_wait_tq_full:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR38+0x40], R28 // wait tq_full[slot] (+0x40)
    @!P0 BRA.U.ANY tp2_wait_tq_full                     // spin until W14 pushes
    ULOP3.LUT UR50, UR19, 0x3, URZ, 0xc0, !UPT          // tq_slot
    ULEA UR50, UR50, UR16, 0x4                          // UR50 = UR16 + slot*16
    LDS.128 R28, [UR50+0x400]                           // load TaskDesc {w0,w1,w2,w3}
    R2UR UR47, R28                                      // UR47 = w0 (kind|step|layer)
    R2UR UR49, R29                                      // UR49 = w1 (tile|stages)
    R2UR UR51, R30                                      // UR51 = w2 (n_splits)
    R2UR UR55, R31                                      // UR55 = w3 (stage_idx)
    UIADD3 UR19, UPT, UPT, UR19, 0x1, URZ               // ++tq_seq
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR38+0x60], RZ   // arrive tq_empty[slot] (+0x60)
    USHF.R.U32.HI UR52, URZ, 0x8, UR47                  // w0 >> 8
    ULOP3.LUT UR52, UR52, 0xffff, URZ, 0xc0, !UPT       // UR52 = step
    USHF.R.U32.HI UR48, URZ, 0x18, UR47                 // UR48 = layer (0..11)
    ULOP3.LUT UR47, UR47, 0xff, URZ, 0xc0, !UPT         // UR47 = kind
    USHF.R.U32.HI UR50, URZ, 0x10, UR49                 // UR50 = stages (or sp)
    ULOP3.LUT UR49, UR49, 0xffff, URZ, 0xc0, !UPT       // UR49 = tile_idx (or hd)
    LDCU.U8 UR46, c[0x3][UR17+0x260] {S2 W3 R- B2}    // reload warp_dispatch (drain R2)
    UISETP.EQ.U32.AND UP1, UPT, UR46, 0x4, UPT {S2 W- R- B3} // W12? (drain B3)
    UISETP.EQ.U32.AND UP2, UPT, UR46, 0x2, UPT          // W8..11?
    BRA.U UP1, tp2_w12_dispatch                         // W12 dispatch
    BRA.U UP2, tp2_w811_dispatch                        // W8..11 dispatch

    // ---- W0..7 dispatch ----
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x7, UPT          // KIND_DONE
    BRA.U UP0, tp2_teardown                             // exit to teardown
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x6, UPT          // KIND_STEP_END
    BRA.U UP0, tp2_w07_step_end                         // step-0 smem sync & reset ord
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x1, UPT          // KIND_ATTN (ALWAYS 12w!)
    BRA.U UP0, tp2_w07_join_attn12                      // join 12w MHA
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x2, UPT          // KIND_O (raw-BF16 K=384)
    BRA.U UP0, tp2_w07_kind_o                           // load 3-wave half-K O
    UISETP.NE.U32.AND UP4, UPT, UR52, URZ, UPT          // UP4 = (step > 0)
    UMOV UR31, UR50                                     // stages remaining
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x5, UPT          // KIND_LM?
    // ---- Split W0..7 lm_f8 loops: BF16 layers (0 unpack!) vs F8C12 LM stride-2 (p_tier=21) ----
    ULEA UR34, UR20, UR16, 0x3                          // UR34 = &a_full[my_set]
    UISETP.NE.U32.AND UP3, UPT, UR12, URZ, UPT          // UP3 = use_norm
    BRA.U UP0, tp2_w07_lm_f8_entry                      // KIND_LM -> F8C12 p_tier=21
    tp2_w07_bf_layer_loop:
    UIADD3 UR29, UPT, UPT, UR7, -UR27, URZ              // pin_idx = tot-1-ord (>=20)
    ULOP3.LUT UR36, UR29, 0x1, URZ, 0xc0, !UPT          // owner_set = pin_idx & 1
    UISETP.EQ.U32.AND UP1, UPT, UR36, UR20, UPT         // my_set == owner_set?
    BRA.U !UP1, tp2_w07_bf_next                         // peer warp-set owns stage
    UMOV UR59, UR26                                     // my_a_lap
    UIADD3 UR26, UPT, UPT, UR26, 0x1, URZ               // ++my_a_lap
    UIMAD UR54, UR20, 0x30, URZ                         // dyn A col
    MOV R22, UR55                                       // layer stage_idx
    IMAD.WIDE.U32 R22, R22, 0x6000, R12                 // w_own + l128*32 + stg*24 KiB
    UISETP.GE.U32.AND UP2, UPT, UR29, UR23, UPT         // >= l2_cap -> EFL2
    BRA.U UP2, tp2_w07_bf_ldg_efl2                      // EFL2
    BRA.U UP3, tp2_w07_bf_ldg_norm                      // ENL2
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R36, R32, desc[UR42][R22.64] {S4 W4 R- B0,1,2,3,4,5} // w0 ELL2
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R44, R40, desc[UR42][R22.64+0x1000] {S4 W4 R- B-} // w1 ELL2
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R52, R48, desc[UR42][R22.64+0x2000] {S4 W4 R- B-} // w2 ELL2
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R60, R56, desc[UR42][R22.64+0x3000] {S4 W4 R- B-} // w3 ELL2
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R68, R64, desc[UR42][R22.64+0x4000] {S4 W4 R- B-} // w4 ELL2
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R76, R72, desc[UR42][R22.64+0x5000] {S1 W4 R- B-} // w5 ELL2
    BRA.U tp2_w07_bf_ae_prep                            // wait a_empty
    tp2_w07_bf_ldg_norm:
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R36, R32, desc[URZ][R22.64] {S4 W4 R- B0,1,2,3,4,5} // w0 ENL2
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R44, R40, desc[URZ][R22.64+0x1000] {S4 W4 R- B-} // w1 ENL2
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R52, R48, desc[URZ][R22.64+0x2000] {S4 W4 R- B-} // w2 ENL2
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R60, R56, desc[URZ][R22.64+0x3000] {S4 W4 R- B-} // w3 ENL2
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R68, R64, desc[URZ][R22.64+0x4000] {S4 W4 R- B-} // w4 ENL2
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R76, R72, desc[URZ][R22.64+0x5000] {S1 W4 R- B-} // w5 ENL2
    BRA.U tp2_w07_bf_ae_prep                            // wait a_empty
    tp2_w07_bf_ldg_efl2:
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R36, R32, desc[UR44][R22.64] {S4 W4 R- B0,1,2,3,4,5} // w0 EFL2
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R44, R40, desc[UR44][R22.64+0x1000] {S4 W4 R- B-} // w1 EFL2
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R52, R48, desc[UR44][R22.64+0x2000] {S4 W4 R- B-} // w2 EFL2
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R60, R56, desc[UR44][R22.64+0x3000] {S4 W4 R- B-} // w3 EFL2
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R68, R64, desc[UR44][R22.64+0x4000] {S4 W4 R- B-} // w4 EFL2
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R76, R72, desc[UR44][R22.64+0x5000] {S1 W4 R- B-} // w5 EFL2
    tp2_w07_bf_ae_prep:
    USHF.L.U32 UR37, UR59, 0x1f, URZ                    // a_empty phase
    MOV R24, UR37                                       // phase
    tp2_w07_bf_wait_ae:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR34+0x10], R24 // wait a_empty[my_set]
    @!P0 BRA.U.ANY tp2_w07_bf_wait_ae                   // spin
    STTM.x32 tmem[UR54], R32                            // waves 0..3
    STTM.x16 tmem[UR54+0x20], R64                       // waves 4..5
    FENCE.VIEW.ASYNC.T                                  // fence TMEM
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR34], RZ        // signal a_full[my_set]
    tp2_w07_bf_next:
    UIADD3 UR27, UPT, UPT, UR27, 0x1, URZ               // ++ord
    UIADD3 UR55, UPT, UPT, UR55, 0x1, URZ               // ++stage_idx
    UIADD3 UR31, UPT, UPT, UR31, -0x1, URZ              // --rem
    UISETP.NE.U32.AND UP0, UPT, UR31, URZ, UPT          // more?
    BRA.U UP0, tp2_w07_bf_layer_loop                    // next layer stage
    BRA.U tp2_tq_dequeue                                // next TaskDesc

    tp2_w07_lm_f8_entry:
    UMOV UR30, UR24                                     // side
    USHF.L.U32 UR30, UR30, 0x3, URZ                     // side * 8 B
    UMOV UR38, UR30                                     // save side * 8 B
    LDCU.64 UR32, c[0x0][UR38+0x390]                    // lm_own = lm[side]
    SHF.L.U32 R24, R20, 0x1, RZ                         // lane128 * 32 B
    IADD3 R14, P0, PT, R24, UR32, RZ                    // lm_low lo
    IADD3.X R15, PT, PT, RZ, UR33, RZ, P0, !PT          // R14:15 = lm_own + l128*32
    UMOV UR60, 0x2                                      // LM ord/rem stride = 2
    USHF.L.U32 UR61, UR6, 0x1, URZ                      // LM stage stride = 2 * S
    UIADD3 UR29, UPT, UPT, UR7, -UR27, URZ              // initial pin_idx
    ULOP3.LUT UR36, UR29, 0x1, URZ, 0xc0, !UPT          // owner_set = pin_idx & 1
    UISETP.EQ.U32.AND UP0, UPT, UR36, UR20, UPT         // aligned with my_set?
    @!UP0 UIADD3 UR27, UPT, UPT, UR27, 0x1, URZ         // skip 1 peer tile
    @!UP0 UIADD3 UR55, UPT, UPT, UR55, UR6, URZ         // stage_idx += S
    @!UP0 UIADD3 UR31, UPT, UPT, UR31, -0x1, URZ        // --rem
    UISETP.GT.AND UP0, UPT, UR31, URZ, UPT              // rem > 0?
    BRA.U !UP0, tp2_tq_dequeue                          // done
    BRA.U tp2_w07_lm_loop                               // enter LM loop (skip hit_skip!)
    tp2_w07_lm_f8_hit_skip:
    UIADD3 UR27, UPT, UPT, UR27, 0x2, URZ               // ord += 2
    UIADD3 UR55, UPT, UPT, UR55, UR61, URZ              // stage_idx += 2*S
    UIADD3 UR31, UPT, UPT, UR31, -0x2, URZ              // rem -= 2
    UISETP.GT.AND UP0, UPT, UR31, URZ, UPT              // rem > 0?
    BRA.U UP0, tp2_w07_lm_loop                          // next owned LM tile
    BRA.U tp2_tq_dequeue                                // done LM task
    tp2_w07_next_stage:
    tp2_w07_lm_loop:
    UIADD3 UR29, UPT, UPT, UR7, -UR27, URZ              // pin_idx = tot-1-ord
    UISETP.NE.U32.AND UP5, UPT, UR13, URZ, UPT          // no_tmem
    UISETP.NE.U32.AND UP6, UPT, UR14, URZ, UPT          // no_smem
    UISETP.NE.U32.AND UP2, UPT, UR15, URZ, UPT          // no_rf
    UISETP.LT.U32.AND UP0, UPT, UR29, 0x8, !UP5         // use_tmem_pin
    UPLOP3.LUT UP1, UPT, UP0, UP4, UPT, 0xc0, 0x0       // tmem_pin_hit
    BRA.U UP1, tp2_w07_lm_f8_hit_skip                   // step>=1 TMEM hit -> skip!
    UMOV UR59, UR26                                     // my_a_lap
    UIADD3 UR26, UPT, UPT, UR26, 0x1, URZ               // ++my_a_lap
    UIMAD UR54, UR20, 0x30, URZ                         // dyn A col
    UIMAD UR38, UR29, 0x30, URZ                         // pin_idx * 48
    UIADD3 UR38, UPT, UPT, UR38, 0x80, URZ              // static A col
    @UP0 UMOV UR54, UR38                                // UR54 = dest TMEM col
    UISETP.GE.U32.AND UP1, UPT, UR29, 0x8, UPT          // >= 8?
    UISETP.LT.U32.AND UP1, UPT, UR29, 0x13, UP1         // < 19 (SMEM)?
    UPLOP3.LUT UP1, UPT, UP1, !UP6, UPT, 0xc0, 0x0      // use_smem_pin (LM only!)
    UPLOP3.LUT UP3, UPT, UP1, UP4, UPT, 0xc0, 0x0       // smem_pin_hit
    BRA.U UP3, tp2_w07_load_smem_pin                    // step>=1 SMEM hit
    UISETP.GE.U32.AND UP3, UPT, UR29, 0x13, UPT         // >= 19?
    UISETP.LT.U32.AND UP3, UPT, UR29, 0x15, UP3         // < 21 (RF)?
    UPLOP3.LUT UP3, UPT, UP3, !UP2, UPT, 0xc0, 0x0      // use_rf_pin (LM only!)
    UPLOP3.LUT UP2, UPT, UP3, UP4, UPT, 0xc0, 0x0       // rf_pin_hit
    BRA.U UP2, tp2_w07_load_rf_pin                      // step>=1 RF hit
    MOV R22, UR55                                       // lm stage_idx (low)
    MOV R30, UR55                                       // lm stage_idx (meta)
    USHF.L.U32 UR38, UR24, 0x3, URZ                     // side * 8 B (hidden behind MOV!)
    LDCU.64 UR32, c[0x0][UR38+0x390]                    // lm_own = lm[side]
    IADD3 R24, P0, PT, R20, UR32, RZ                    // lm_own + l128*16 lo
    IADD3.X R25, PT, PT, RZ, UR33, RZ, P0, !PT          // R24:25 = lm_nib_base
    IMAD.WIDE.U32 R22, R22, 0x4800, R14                 // lm_low + stg*0x4800
    IMAD.WIDE.U32 R24, R30, 0x4800, R24                 // lm_nib + stg*0x4800
    IMAD.WIDE.U32 R30, R30, 0x20, R18                   // meta + stg*0x20
    UPLOP3.LUT UP2, UPT, UP0, UP1, UP3, 0xfe, 0x0       // any_pin_fill
    UISETP.GE.U32.AND UP5, UPT, UR29, UR23, UPT         // >= l2_cap?
    UPLOP3.LUT UP2, UPT, UP2, UP5, UPT, 0xfc, 0x0       // pin_fill || >= l2_cap
    BRA.U !UP2, tp2_w07_ldg_chk_norm                    // unpinned LM -> ELL2 or ENL2
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R36, R32, desc[UR44][R22.64] {S4 W2 R- B0,1,2,3,4,5} // b0 low
    LDG.E.NA.LTC256B.128.CONSTANT R56, desc[UR44][R24.64+0x1000] {S4 W2 R- B-} // b0 nib
    LDG.E.64.CONSTANT R26, desc[UR42][R30.64] {S4 W3 R- B-} // meta
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R44, R40, desc[UR44][R22.64+0x1800] {S4 W4 R- B-} // b1 low
    LDG.E.NA.EFL2.LTC256B.256.CONSTANT R52, R48, desc[UR44][R22.64+0x3000] {S4 W4 R- B-} // b2 low
    LDG.E.NA.LTC256B.128.CONSTANT R60, desc[UR44][R24.64+0x2800] {S4 W4 R- B-} // b1 nib
    LDG.E.NA.LTC256B.128.CONSTANT R64, desc[UR44][R24.64+0x4000] {S1 W4 R- B-} // b2 nib
    BRA.U tp2_w07_ldg_done                              // pin fill
    tp2_w07_ldg_chk_norm:
    UISETP.NE.U32.AND UP5, UPT, UR12, URZ, UPT          // use_norm?
    BRA.U UP5, tp2_w07_ldg_norm                         // ENL2
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R36, R32, desc[UR42][R22.64] {S4 W2 R- B0,1,2,3,4,5} // b0 low
    LDG.E.NA.LTC256B.128.CONSTANT R56, desc[UR42][R24.64+0x1000] {S4 W2 R- B-} // b0 nib
    LDG.E.64.CONSTANT R26, desc[UR42][R30.64] {S4 W3 R- B-} // meta
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R44, R40, desc[UR42][R22.64+0x1800] {S4 W4 R- B-} // b1 low
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R52, R48, desc[UR42][R22.64+0x3000] {S4 W4 R- B-} // b2 low
    LDG.E.NA.LTC256B.128.CONSTANT R60, desc[UR42][R24.64+0x2800] {S4 W4 R- B-} // b1 nib
    LDG.E.NA.LTC256B.128.CONSTANT R64, desc[UR42][R24.64+0x4000] {S1 W4 R- B-} // b2 nib
    BRA.U pp_w07_unpack_prep                            // unpack
    tp2_w07_ldg_norm:
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R36, R32, desc[URZ][R22.64] {S4 W2 R- B0,1,2,3,4,5} // b0 low ENL2
    LDG.E.NA.LTC256B.128.CONSTANT R56, desc[URZ][R24.64+0x1000] {S4 W2 R- B-} // b0 nib ENL2
    LDG.E.64.CONSTANT R26, desc[URZ][R30.64] {S4 W3 R- B-} // meta ENL2
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R44, R40, desc[URZ][R22.64+0x1800] {S4 W4 R- B-} // b1 low ENL2
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R52, R48, desc[URZ][R22.64+0x3000] {S4 W4 R- B-} // b2 low ENL2
    LDG.E.NA.LTC256B.128.CONSTANT R60, desc[URZ][R24.64+0x2800] {S4 W4 R- B-} // b1 nib ENL2
    LDG.E.NA.LTC256B.128.CONSTANT R64, desc[URZ][R24.64+0x4000] {S1 W4 R- B-} // b2 nib ENL2
    BRA.U pp_w07_unpack_prep                            // unpack
    tp2_w07_ldg_done:
    BRA.U !UP1, tp2_w07_chk_rf_fill                     // not SMEM pin
    UIADD3 UR38, UPT, UPT, UR29, -0x8, URZ              // smem slot (0..10)
    UIMAD UR37, UR38, 0x20, UR16                        // pin_meta base
    ULEA UR37, UR18, UR37, 0x3                          // &pin_meta[slot][q]
    UIMAD UR38, UR38, 0x4800, UR16                      // SMEM + slot*18 KiB
    UIADD3 UR38, UPT, UPT, UR38, 0x6000, URZ            // &smem_pin[slot] (+0x6000)
    @P4 STS.64 [UR37+0x01a0], R26 {S2 W- R5 B3}       // save meta
    STS.128 [R20+UR38], R32 {S4 W- R5 B2,4}           // save b0 low lo
    STS.128 [R20+UR38+0x0800], R36 {S4 W- R5 B-}      // save b0 low hi
    STS.128 [R20+UR38+0x1000], R40 {S4 W- R5 B-}      // save b1 low lo
    STS.128 [R20+UR38+0x1800], R44 {S4 W- R5 B-}      // save b1 low hi
    STS.128 [R20+UR38+0x2000], R48 {S4 W- R5 B-}      // save b2 low lo
    STS.128 [R20+UR38+0x2800], R52 {S4 W- R5 B-}      // save b2 low hi
    STS.128 [R20+UR38+0x3000], R56 {S4 W- R5 B-}      // save b0 nib
    STS.128 [R20+UR38+0x3800], R60 {S4 W- R5 B-}      // save b1 nib
    STS.128 [R20+UR38+0x4000], R64 {S1 W- R5 B-}      // save b2 nib
    BRA.U pp_w07_unpack_prep                            // unpack
    tp2_w07_chk_rf_fill:
    BRA.U !UP3, pp_w07_unpack_prep                      // not RF fill
    @P4 R2UR UR21, R26 {S2 W- R- B3}                  // RF_PIN meta lo
    @P4 R2UR UR22, R27                                  // RF_PIN meta hi
    MOV R120, R32 {S1 W- R- B2,4}                     // RF_PIN[0]
    MOV R121, R33                                       // RF_PIN[1]
    MOV R2, R34                                         // RF_PIN[2]
    MOV R3, R35                                         // RF_PIN[3]
    MOV R4, R36                                         // RF_PIN[4]
    MOV R5, R37                                         // RF_PIN[5]
    MOV R6, R38                                         // RF_PIN[6]
    MOV R7, R39                                         // RF_PIN[7]
    MOV R8, R40                                         // RF_PIN[8]
    MOV R9, R41                                         // RF_PIN[9]
    MOV R10, R42                                        // RF_PIN[10]
    MOV R11, R43                                        // RF_PIN[11]
    MOV R96, R44                                        // RF_PIN[12]
    MOV R97, R45                                        // RF_PIN[13]
    MOV R98, R46                                        // RF_PIN[14]
    MOV R99, R47                                        // RF_PIN[15]
    MOV R100, R48                                       // RF_PIN[16]
    MOV R101, R49                                       // RF_PIN[17]
    MOV R102, R50                                       // RF_PIN[18]
    MOV R103, R51                                       // RF_PIN[19]
    MOV R104, R52                                       // RF_PIN[20]
    MOV R105, R53                                       // RF_PIN[21]
    MOV R106, R54                                       // RF_PIN[22]
    MOV R107, R55                                       // RF_PIN[23]
    MOV R108, R56                                       // RF_PIN[24]
    MOV R109, R57                                       // RF_PIN[25]
    MOV R110, R58                                       // RF_PIN[26]
    MOV R111, R59                                       // RF_PIN[27]
    MOV R112, R60                                       // RF_PIN[28]
    MOV R113, R61                                       // RF_PIN[29]
    MOV R114, R62                                       // RF_PIN[30]
    MOV R115, R63                                       // RF_PIN[31]
    MOV R116, R64                                       // RF_PIN[32]
    MOV R117, R65                                       // RF_PIN[33]
    MOV R118, R66                                       // RF_PIN[34]
    MOV R119, R67                                       // RF_PIN[35]
    BRA.U pp_w07_unpack_prep                            // unpack
    tp2_w07_load_smem_pin:
    UIADD3 UR38, UPT, UPT, UR29, -0x8, URZ              // smem slot (0..10)
    UIMAD UR37, UR38, 0x20, UR16                        // pin_meta base
    ULEA UR37, UR18, UR37, 0x3                          // &pin_meta[slot][q]
    UIMAD UR38, UR38, 0x4800, UR16                      // SMEM + slot*18 KiB
    UIADD3 UR38, UPT, UPT, UR38, 0x6000, URZ            // &smem_pin[slot]
    LDS.64 R26, [UR37+0x01a0] {S2 W3 R- B0,1,2,3,4,5} // cached meta
    LDS.128 R32, [R20+UR38] {S2 W2 R- B-}             // b0 low lo
    LDS.128 R36, [R20+UR38+0x0800] {S2 W2 R- B-}      // b0 low hi
    LDS.128 R56, [R20+UR38+0x3000] {S2 W2 R- B-}      // b0 nib
    LDS.128 R40, [R20+UR38+0x1000] {S2 W4 R- B-}      // b1 low lo
    LDS.128 R44, [R20+UR38+0x1800] {S2 W4 R- B-}      // b1 low hi
    LDS.128 R60, [R20+UR38+0x3800] {S2 W4 R- B-}      // b1 nib
    LDS.128 R48, [R20+UR38+0x2000] {S2 W4 R- B-}      // b2 low lo
    LDS.128 R52, [R20+UR38+0x2800] {S2 W4 R- B-}      // b2 low hi
    LDS.128 R64, [R20+UR38+0x4000] {S1 W4 R- B-}      // b2 nib
    BRA.U pp_w07_unpack_prep                            // unpack
    tp2_w07_load_rf_pin:
    MOV R26, UR21 {S1 W- R- B0,1,2,3,4,5}             // RF_PIN meta lo
    MOV R27, UR22                                       // RF_PIN meta hi
    MOV R32, R120                                       // RF_PIN[0]
    MOV R33, R121                                       // RF_PIN[1]
    MOV R34, R2                                         // RF_PIN[2]
    MOV R35, R3                                         // RF_PIN[3]
    MOV R36, R4                                         // RF_PIN[4]
    MOV R37, R5                                         // RF_PIN[5]
    MOV R38, R6                                         // RF_PIN[6]
    MOV R39, R7                                         // RF_PIN[7]
    MOV R40, R8                                         // RF_PIN[8]
    MOV R41, R9                                         // RF_PIN[9]
    MOV R42, R10                                        // RF_PIN[10]
    MOV R43, R11                                        // RF_PIN[11]
    MOV R44, R96                                        // RF_PIN[12]
    MOV R45, R97                                        // RF_PIN[13]
    MOV R46, R98                                        // RF_PIN[14]
    MOV R47, R99                                        // RF_PIN[15]
    MOV R48, R100                                       // RF_PIN[16]
    MOV R49, R101                                       // RF_PIN[17]
    MOV R50, R102                                       // RF_PIN[18]
    MOV R51, R103                                       // RF_PIN[19]
    MOV R52, R104                                       // RF_PIN[20]
    MOV R53, R105                                       // RF_PIN[21]
    MOV R54, R106                                       // RF_PIN[22]
    MOV R55, R107                                       // RF_PIN[23]
    MOV R56, R108                                       // RF_PIN[24]
    MOV R57, R109                                       // RF_PIN[25]
    MOV R58, R110                                       // RF_PIN[26]
    MOV R59, R111                                       // RF_PIN[27]
    MOV R60, R112                                       // RF_PIN[28]
    MOV R61, R113                                       // RF_PIN[29]
    MOV R62, R114                                       // RF_PIN[30]
    MOV R63, R115                                       // RF_PIN[31]
    MOV R64, R116                                       // RF_PIN[32]
    MOV R65, R117                                       // RF_PIN[33]
    MOV R66, R118                                       // RF_PIN[34]
    MOV R67, R119                                       // RF_PIN[35]
    pp_w07_unpack_prep:
    @P4 R2UR UR35, R26 {S2 W- R- B1,3}                  // UR35 = warp_esc_off (drain B1)
    LOP3.LUT R79, R27.reuse, 0xffffff, RZ, 0xc0, !PT    // R79 = esc_cnt (low 24b)
    PRMT R70, R27.reuse, 0x3333, RZ                     // R70 = even wave hb4
    PRMT R69, R27, 0x3333, RZ                           // R69 = odd wave hb4
    R2UR UR36, R79                                      // UR36 = esc_cnt
    UISETP.NE.U32.AND UP3, UPT, UR36, URZ, UPT          // UP3 = (esc_cnt != 0)
    ISETP.LT.U32.AND P0, PT, R17, UR36, PT              // P0 = (lane < esc_cnt)
    // Unpack Block 0 (low=R32..39, nib=R56..59 -> R80..95)
    LOP3.LUT R71, R56, 0x87878787, RZ, 0xc0, !PT {S1 Y W- R- B2} // b0 even nib mask 0x87 -> R71 (wait B2)
    IADD3 R30, R17, UR35, RZ {S1 Y}                     // esc_off + lane (hidden!)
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
    IMAD.WIDE.U32 R30, R30, 0x4, R122 {S1 Y}            // &esc_pool[off+lane] (hidden!)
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
    @P0 LDG.E R28, desc[UR42][R30.64] {S1 Y W1 R- B-}   // prefetch esc batch (W1, hidden!)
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
    tp2_w07_wait_ae:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P1, [UR34+0x10], R79 // wait a_empty[my_set] (+0x10)
    @!P1 BRA.U.ANY tp2_w07_wait_ae                       // spin until W12 frees A slot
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
    tp2_w07_lm_next:
    UIADD3 UR27, UPT, UPT, UR27, UR60, URZ              // ord += (LM?2:1)
    UIADD3 UR55, UPT, UPT, UR55, UR61, URZ              // stage_idx += (LM?2*S:1)
    UIADD3 UR31, UPT, UPT, UR31, -UR60, URZ             // rem -= (LM?2:1)
    UISETP.GT.AND UP0, UPT, UR31, URZ, UPT              // rem > 0?
    BRA.U UP0, tp2_w07_next_stage                       // next owned stage
    BRA.U tp2_tq_dequeue                                // fetch next TaskDesc

    // ---- KIND_O: raw-BF16 half-K (K=384, 3 waves = 12 KiB/stage, owner_set=layer&1, bypasses ord!) ----
    tp2_w07_kind_o:
    ULOP3.LUT UR36, UR48, 0x1, URZ, 0xc0, !UPT          // owner_set = layer & 1
    UISETP.EQ.U32.AND UP1, UPT, UR36, UR20, UPT         // my_set == owner_set?
    BRA.U !UP1, tp2_tq_dequeue                          // peer warp-set owns O
    UMOV UR59, UR26                                     // my_a_lap
    UIADD3 UR26, UPT, UPT, UR26, 0x1, URZ               // ++my_a_lap
    UIMAD UR54, UR20, 0x30, URZ                         // dyn A col
    ULEA UR34, UR20, UR16, 0x3                          // &a_full[my_set]
    LDCU UR35, c[0x0][0x404]                            // o_byte_off
    MOV R22, UR55                                       // o_stage_idx = l*48 + r
    IADD3 R24, P0, PT, R12, UR35, RZ                    // o_base lo
    IADD3.X R25, PT, PT, R13, RZ, RZ, P0, !PT           // o_base hi
    IMAD.WIDE.U32 R22, R22, 0x3000, R24                 // o_base + stg*12 KiB
    UISETP.NE.U32.AND UP3, UPT, UR12, URZ, UPT          // use_norm?
    BRA.U UP3, tp2_w07_o_ldg_norm                       // ENL2
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R36, R32, desc[UR42][R22.64] {S4 W4 R- B0,1,2,3,4,5} // O w0 ELL2
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R44, R40, desc[UR42][R22.64+0x1000] {S4 W4 R- B-} // O w1 ELL2
    LDG.E.NA.ELL2.LTC256B.256.CONSTANT R52, R48, desc[UR42][R22.64+0x2000] {S1 W4 R- B-} // O w2 ELL2
    BRA.U tp2_w07_o_ae_prep                             // wait a_empty
    tp2_w07_o_ldg_norm:
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R36, R32, desc[URZ][R22.64] {S4 W4 R- B0,1,2,3,4,5} // O w0 ENL2
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R44, R40, desc[URZ][R22.64+0x1000] {S4 W4 R- B-} // O w1 ENL2
    LDG.E.NA.ENL2.LTC256B.256.CONSTANT R52, R48, desc[URZ][R22.64+0x2000] {S1 W4 R- B-} // O w2 ENL2
    tp2_w07_o_ae_prep:
    USHF.L.U32 UR37, UR59, 0x1f, URZ                    // a_empty phase
    MOV R24, UR37                                       // phase
    tp2_w07_o_wait_ae:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR34+0x10], R24 // wait a_empty[my_set]
    @!P0 BRA.U.ANY tp2_w07_o_wait_ae                    // spin
    STTM.x16 tmem[UR54], R32                            // O waves 0..1
    STTM.x8  tmem[UR54+0x10], R48                       // O wave 2
    FENCE.VIEW.ASYNC.T                                  // fence TMEM
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR34], RZ        // signal a_full[my_set]
    BRA.U tp2_tq_dequeue                                // next TaskDesc

    tp2_w07_step_end:
    UISETP.EQ.U32.AND UP0, UPT, UR52, URZ, UPT          // step == 0?
    BRA.U !UP0, tp2_w07_step_end_done                   // step>0 skips w07_bar
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x090], RZ  // arrive w07_bar (+0x090, exp=8)
    tp2_w07_se_bar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x090], RZ // wait all 8 warps' smem_pin
    @!P0 BRA.U.ANY tp2_w07_se_bar                       // spin
    tp2_w07_step_end_done:
    UMOV UR27, URZ                                      // reset ord = 0
    BRA.U tp2_tq_dequeue                                // next TaskDesc

    tp2_w07_join_attn12:
    MOV R24, UR26                                       // save dyn_idx
    MOV R25, UR27                                       // save ord
    ULEA UR36, UR17, UR16, 0x3                          // &w07_save[warp] (+0x700)
    @P4 STS.64 [UR36+0x700], R24                        // save {dyn_idx, ord}
    ULOP3.LUT UR53, UR52, 0x1, URZ, 0xc0, !UPT          // step_parity
    UIMAD UR54, UR53, 0x50000, URZ                      // parity * 0x50000
    UIADD3 UR54, UPT, UPT, UR54, 0x1000, URZ            // UR54 = act_set_off
    BRA.U tp2_mha_12w                                   // join always-12w MHA

    // =================================================================================================================
    // ENGINE 2: [W12] tcgen05 — Stripped Layer Loop + Split-Phase LM Fast Loop (Dynamic vs 8-TMEM Zero-a_slot!)
    // =================================================================================================================
    tp2_eng_w12:
    LDCU.128 UR40, c[0x3][0x210]                        // {0,0x4008,0,0x4008}
    UMOV UR45, 0x4008                                   // B[2] hi
    UMOV UR47, 0x4008                                   // B[3] hi
    LDCU.64 UR54, c[0x3][0x200]                         // idesc {0, 0x08020490}
    USHF.R.U32.HI UR12, URZ, 0x4, UR16                  // sm_base >> 4 (cl=1)
    UIADD3 UR12, UPT, UPT, UR12, 0x80000, URZ           // UR12 = SMEM gdesc lo base
    UMOV UR57, URZ                                      // UR57 = 0 (UTCBAR hi)
    UMOV UR14, URZ                                      // act_seen_mask (5b)
    UMOV UR15, -0x1                                     // lm_seen_step (-1)
    UMOV UR20, URZ                                      // a_lap0 = 0
    UMOV UR23, URZ                                      // a_lap1 = 0
    UMOV UR21, URZ                                      // ord = 0
    UMOV UR22, URZ                                      // d_idx = 0
    UMOV UR25, -0x1                                     // act_seen_epoch (-1)
    UMOV UR27, -0x1                                     // done_epoch (-1)
    UMOV UR28, -0x1                                     // done_lm_step (-1)
    UIMAD UR29, UR4, UR0, -0x2                          // max_free_ep = n_layers*n_steps - 2
    UIADD3 UR30, UPT, UPT, UR0, -0x2, URZ               // max_free_lm = n_steps - 2
    BRA.U tp2_tq_dequeue                                // enter task loop

    tp2_w12_dispatch:
    UMOV UR32, UR47                                     // save td.kind
    UMOV UR47, 0x4008                                   // restore B[3] hi
    LDCU.64 UR54, c[0x3][0x200]                         // restore idesc
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x1, UPT          // KIND_ATTN?
    BRA.U UP0, tp2_tq_dequeue                           // skip ATTN
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x7, UPT          // KIND_DONE
    UISETP.EQ.U32.AND UP1, UPT, UR32, 0x6, UPT          // KIND_STEP_END
    UPLOP3.LUT UP2, UPT, UP0, UP1, UPT, 0xfc, 0x0       // DONE || SE
    UISETP.EQ.U32.AND UP3, UPT, UR32, 0x5, UPT          // KIND_LM
    UIMAD UR34, UR52, UR4, UR48                         // cur_epoch = step*12 + l
    UMOV UR35, UR52                                     // target_lm = step
    @UP2 UIADD3 UR35, UPT, UPT, UR52, 0x1, URZ          // SE/DONE: step + 1
    UIMAD UR38, UR35, UR4, URZ                          // target_lm * 12
    @UP2 UMOV UR34, UR38                                // SE/DONE: target_ep
    tp2_w12_free_layer_loop:
    UIADD3 UR36, UPT, UPT, UR27, 0x1, URZ               // next_ep = done_epoch + 1
    UISETP.LT.AND UP4, UPT, UR36, UR34, UPT             // next_ep < target_ep?
    UISETP.LT.AND UP4, UPT, UR36, UR29, UP4             // && < max_free_ep
    @UP4 UMOV UR27, UR36                                // advance done_epoch
    @UP4 ULOP3.LUT UR56, UR36, 0x1, URZ, 0xc0, !UPT     // slot = next_ep & 1
    @UP4 ULEA UR56, UR56, UR16, 0x3                     // UR16 + slot*8
    @UP4 UIADD3 UR58, UPT, UPT, UR56, 0x098, URZ        // &layer_free[slot] (W15)
    @UP4 UTCBAR [UR58], URZ                             // free W15 layer slot
    @UP4 UIADD3 UR58, UPT, UPT, UR56, 0x148, URZ        // &layer_free_w13[slot] (W13)
    @UP4 UTCBAR [UR58], URZ                             // free W13 layer slot
    BRA.U UP4, tp2_w12_free_layer_loop                  // drain finished epochs
    tp2_w12_free_lm_loop:
    UIADD3 UR36, UPT, UPT, UR28, 0x1, URZ               // next_lm = done_lm_step + 1
    UISETP.LT.AND UP4, UPT, UR36, UR35, UPT             // next_lm < target_lm?
    UISETP.LT.AND UP4, UPT, UR36, UR30, UP4             // && < max_free_lm
    @UP4 UMOV UR28, UR36                                // advance done_lm_step
    @UP4 ULOP3.LUT UR56, UR36, 0x1, URZ, 0xc0, !UPT     // slot = next_lm & 1
    @UP4 ULEA UR56, UR56, UR16, 0x3                     // UR16 + slot*8
    @UP4 UIADD3 UR58, UPT, UPT, UR56, 0x0a8, URZ        // &lm_free[slot] (W15)
    @UP4 UTCBAR [UR58], URZ                             // free W15 LM slot
    @UP4 UIADD3 UR58, UPT, UPT, UR56, 0x158, URZ        // &lm_free_w13[slot] (W13)
    @UP4 UTCBAR [UR58], URZ                             // free W13 LM slot
    BRA.U UP4, tp2_w12_free_lm_loop                     // drain finished LM slots
    BRA.U UP0, tp2_teardown                             // DONE -> teardown
    @UP1 UMOV UR21, URZ                                 // SE: reset ord = 0
    BRA.U UP1, tp2_tq_dequeue                           // SE: next TaskDesc
    BRA.U UP3, tp2_w12_lm_fast                          // LM -> split-phase fast loop!

    // ---- Stripped Layer Loop (ZERO LM/TMEM_PIN checks, interleaved UR math!) ----
    UISETP.NE.U32.AND UP4, UPT, UR34, UR25, UPT         // layer epoch changed?
    @UP4 UMOV UR25, UR34                                // update act_seen_epoch
    @UP4 UMOV UR14, URZ                                 // clear act_seen_mask
    UISETP.EQ.U32.AND UP2, UPT, UR32, 0x2, UPT          // UP2 = KIND_O (3 waves, no ord!)
    UMOV UR60, URZ                                      // cid_base = 0 (QKV)
    UMOV UR61, URZ                                      // k_mask = 0
    @UP2 UMOV UR60, 0x1                                 // O: cid = 1 (attn_out)
    UISETP.EQ.U32.AND UP4, UPT, UR32, 0x3, UPT          // KIND_FC?
    @UP4 UMOV UR60, 0x2                                 // FC: cid = 2 (ln2)
    UISETP.EQ.U32.AND UP4, UPT, UR32, 0x4, UPT          // KIND_DOWN?
    @UP4 UMOV UR60, 0x3                                 // DOWN: cid = 3, 4 (mlp0/1)
    @UP4 UMOV UR61, 0x1                                 // DOWN: k_mask = 1 (2 stages)
    ULOP3.LUT UR36, UR34, 0x1, URZ, 0xc0, !UPT          // b_layer = epoch & 1
    USHF.R.U32.HI UR37, URZ, 0x1, UR34                  // lap_layer = epoch >> 1
    UIMAD UR35, UR36, 0x28, UR16                        // act_full base + b*5*8
    UIMAD UR38, UR36, 0x1e0, URZ                        // b * 0x1e0
    UIADD3 UR35, UPT, UPT, UR35, 0x0c8, URZ             // &act_full[b][0] (+0x0c8)
    UIADD3 UR38, UPT, UPT, UR38, 0x220, URZ             // layer_act[b] (0x2200)
    USHF.L.U32 UR37, UR37, 0x1f, URZ                    // act_full phase = lap << 31
    UIADD3 UR38, UPT, UPT, UR38, UR12, URZ              // full SMEM gdesc base
    MOV R33, UR37                                       // R33 = act_full phase
    UMOV UR31, UR50                                     // stages_in_task
    UMOV UR39, URZ                                      // c = 0
    tp2_w12_stage_loop:
    UIADD3 UR53, UPT, UPT, UR60, UR39, URZ              // cid = cid_base + c
    UIADD3 UR26, UPT, UPT, UR7, -UR21, URZ              // pin_idx = tot-1-ord
    ULOP3.LUT UR52, UR22, 0x1, URZ, 0xc0, !UPT          // d_slot = d_idx & 1 (temp UR52)
    USHF.R.U32.HI UR37, URZ, 0x1, UR22                  // d_lap = d_idx >> 1
    USHF.L.U32 UR36, UR53, 0x2, URZ                     // cid * 4 B
    ULOP3.LUT UR26, UR26, 0x1, URZ, 0xc0, !UPT          // a_slot = pin_idx & 1
    LDCU UR36, c[0x3][UR36+0x270]                       // cid_desc_off[cid]
    @UP2 ULOP3.LUT UR26, UR48, 0x1, URZ, 0xc0, !UPT     // O: a_slot = layer & 1
    ULEA UR33, UR52, UR16, 0x3                          // UR16 + d_slot*8
    USHF.L.U32 UR37, UR37, 0x1f, URZ                    // d_empty phase
    UISETP.EQ.U32.AND UP0, UPT, UR26, URZ, UPT          // UP0 = (a_slot == 0)
    ULEA UR52, UR52, 0x60, 0x4                          // D col = 96 + d_slot*16
    MOV R32, UR37                                       // R32 = d_empty phase
    USEL UR37, UR20, UR23, UP0                          // a_lap = slot0 ? UR20 : UR23
    UIADD3 UR40, UPT, UPT, UR38, UR36, URZ              // B[0] gdesc lo
    ULEA UR56, UR26, UR16, 0x3                          // &a_full[a_slot]
    UIMAD UR48, UR26, 0x30, URZ                         // dyn A col = a_slot * 48
    USHF.L.U32 UR37, UR37, 0x1f, URZ                    // a_full phase
    UIADD3 UR42, UPT, UPT, UR40, 0x10, URZ              // B[1] gdesc lo
    UIADD3 UR44, UPT, UPT, UR40, 0x20, URZ              // B[2] gdesc lo
    UIADD3 UR46, UPT, UPT, UR40, 0x30, URZ              // B[3] gdesc lo
    UIADD3 UR58, UPT, UPT, UR40, 0x40, URZ              // B[4] gdesc lo
    UMOV UR59, 0x4008                                   // B[4] gdesc hi
    MOV R34, UR37                                       // R34 = a_full phase
    UIADD3 UR49, UPT, UPT, UR48, 0x8, URZ               // A wave 1
    UIADD3 UR50, UPT, UPT, UR48, 0x10, URZ              // A wave 2
    UIADD3 UR51, UPT, UPT, UR48, 0x18, URZ              // A wave 3
    UIADD3 UR36, UPT, UPT, UR48, 0x20, URZ              // A wave 4
    UISETP.EQ.U32.AND UP4, UPT, UR39, URZ, UPT          // c == 0?
    BRA.U !UP4, tp2_w12_d_ok                            // skip d_empty wait on c=1
    tp2_w12_wait_de:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR33+0x30], R32 // wait d_empty[d_slot]
    @!P0 BRA.U.ANY tp2_w12_wait_de                      // spin until W8..11 drains D
    tp2_w12_d_ok:
    tp2_w12_wait_af:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR56], R34      // wait a_full[a_slot]
    @!P0 BRA.U.ANY tp2_w12_wait_af                      // spin until W0..7 writes A
    UBMSK UR37, UR53, 0x1                               // bit = 1 << cid
    ULOP3.LUT UP4, URZ, UR14, UR37, URZ, 0xc0, !UPT     // seen?
    ULOP3.LUT UR14, UR14, UR37, URZ, 0xfc, !UPT         // mark cid seen
    BRA.U !UP4, tp2_w12_wait_act_cold                   // wait act_full[b][cid]
    tp2_w12_act_ready:
    UIADD3 UR37, UPT, UPT, UR49, 0x20, URZ              // A wave 5
    UISETP.NE.U32.AND UP4, UPT, UR39, URZ, UPT          // accum = (c != 0)
    UIADD3 UR56, UPT, UPT, UR56, 0x10, URZ              // &a_empty[a_slot]
    UTCHMMA tmem[UR48], gdesc[UR40], tmem[UR52], tmem[UR54], idesc[UR55], UP4 // wave 0
    UTCHMMA tmem[UR49], gdesc[UR42], tmem[UR52], tmem[UR54], idesc[UR55], UPT // wave 1
    UTCHMMA tmem[UR50], gdesc[UR44], tmem[UR52], tmem[UR54], idesc[UR55], UPT // wave 2
    UIADD3 UR40, UPT, UPT, UR42, 0x40, URZ              // B[5] gdesc lo (dead on O)
    BRA.U UP2, tp2_w12_after_mma                        // KIND_O stops at 3 waves!
    UTCHMMA tmem[UR51], gdesc[UR46], tmem[UR52], tmem[UR54], idesc[UR55], UPT // wave 3
    UTCHMMA tmem[UR36], gdesc[UR58], tmem[UR52], tmem[UR54], idesc[UR55], UPT // wave 4
    UTCHMMA tmem[UR37], gdesc[UR40], tmem[UR52], tmem[UR54], idesc[UR55], UPT // wave 5
    tp2_w12_after_mma:
    UTCBAR [UR56], URZ                                  // release a_empty
    @UP0 UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ          // ++a_lap0
    @!UP0 UIADD3 UR23, UPT, UPT, UR23, 0x1, URZ         // ++a_lap1
    @!UP2 UIADD3 UR21, UPT, UPT, UR21, 0x1, URZ         // ++ord (skip KIND_O!)
    UISETP.EQ.U32.AND UP4, UPT, UR39, UR61, UPT         // c == k_mask?
    UIADD3 UR33, UPT, UPT, UR33, 0x20, URZ              // &d_full[d_slot]
    @UP4 UTCBAR [UR33], URZ                             // commit d_full
    @UP4 UIADD3 UR22, UPT, UPT, UR22, 0x1, URZ          // ++d_idx
    UIADD3 UR39, UPT, UPT, UR39, 0x1, URZ               // ++c
    UISETP.LT.U32.AND UP4, UPT, UR39, UR31, UPT         // c < stages_in_task?
    BRA.U UP4, tp2_w12_stage_loop                       // next stage
    BRA.U tp2_tq_dequeue                                // next TaskDesc
    tp2_w12_wait_act_cold:
    ULEA UR53, UR53, UR35, 0x3                          // &act_full[b][cid]
    tp2_w12_wait_act_poll:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR53], R33      // wait act ready
    @!P0 BRA.U.ANY tp2_w12_wait_act_poll                // spin
    BRA.U tp2_w12_act_ready                             // issue UTCHMMA burst

    // ---- W12 Split-Phase LM Fast Loop (dynamic -> 8-TMEM zero-a_slot loop!) ----
    tp2_w12_lm_fast:
    ULOP3.LUT UR36, UR52, 0x1, URZ, 0xc0, !UPT          // b_lm = step & 1
    USHF.R.U32.HI UR37, URZ, 0x1, UR52                  // lap_lm = step >> 1
    USHF.L.U32 UR37, UR37, 0x1f, URZ                    // lm_act_full phase
    MOV R33, UR37                                       // R33 = phase
    ULEA UR35, UR36, UR16, 0x3                          // UR16 + b*8
    UIADD3 UR35, UPT, UPT, UR35, 0x0b8, URZ             // &lm_act_full[b]
    UIMAD UR40, UR36, 0x60, URZ                         // b * 0x60
    UIADD3 UR40, UPT, UPT, UR40, 0x160, URZ             // lm_act[b] (0x1600)
    UIADD3 UR40, UPT, UPT, UR40, UR12, URZ              // B[0] gdesc lo
    UIADD3 UR42, UPT, UPT, UR40, 0x10, URZ              // B[1] gdesc lo
    UIADD3 UR44, UPT, UPT, UR40, 0x20, URZ              // B[2] gdesc lo
    UIADD3 UR46, UPT, UPT, UR40, 0x30, URZ              // B[3] gdesc lo
    UIADD3 UR58, UPT, UPT, UR40, 0x40, URZ              // B[4] gdesc lo
    UIADD3 UR60, UPT, UPT, UR40, 0x50, URZ              // B[5] gdesc lo
    UMOV UR59, 0x4008                                   // B[4] gdesc hi
    UMOV UR61, 0x4008                                   // B[5] gdesc hi
    UMOV UR31, UR50                                     // lm_tiles_rem
    UISETP.NE.U32.AND UP3, UPT, UR52, URZ, UPT          // UP3 = (step > 0)
    ULOP3.LUT UP2, URZ, UR2, 0x1, URZ, 0xc0, !UPT       // UP2 = no_tmem_pin
    UISETP.NE.U32.AND UP6, UPT, URZ, URZ, UPT           // UP6 = FALSE (accum=0)
    UISETP.NE.U32.AND UP4, UPT, UR52, UR15, UPT         // new LM step?
    @UP4 UMOV UR15, UR52                                // update lm_seen_step
    UIADD3 UR26, UPT, UPT, UR7, -UR21, URZ              // initial pin_idx (hidden!)
    ULOP3.LUT UR13, UR26, 0x1, URZ, 0xc0, !UPT          // initial a_slot = pin_idx & 1 (reuse UR13!)
    BRA.U !UP4, tp2_w12_lm_chk_phase                    // already waited lm_act
    tp2_w12_lm_wait_act:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR35], R33      // wait lm_act_full[b] ONCE
    @!P0 BRA.U.ANY tp2_w12_lm_wait_act                  // spin
    tp2_w12_lm_chk_phase:
    UISETP.LT.U32.AND UP4, UPT, UR26, 0x8, !UP2         // pin_idx < 8 && !no_tmem?
    UPLOP3.LUT UP5, UPT, UP4, UP3, UPT, 0xc0, 0x0       // step>0 && TMEM-pinned?
    BRA.U UP5, tp2_w12_lm_tmem_entry                    // jump directly to 8-TMEM zero-a_slot loop!
    tp2_w12_lm_dyn_loop:
    UISETP.EQ.U32.AND UP0, UPT, UR13, URZ, UPT          // UP0 = (a_slot == 0)
    ULOP3.LUT UR36, UR22, 0x1, URZ, 0xc0, !UPT          // d_slot = d_idx & 1
    USHF.R.U32.HI UR37, URZ, 0x1, UR22                  // d_lap = d_idx >> 1
    USEL UR53, UR20, UR23, UP0                          // a_lap = slot0 ? UR20 : UR23
    ULEA UR56, UR13, UR16, 0x3                          // &a_full[a_slot]
    UIMAD UR48, UR13, 0x30, URZ                         // dyn A col = a_slot * 48
    UIMAD UR49, UR26, 0x30, URZ                         // pin_idx * 48 (for step-0 pin fill!)
    UIADD3 UR49, UPT, UPT, UR49, 0x80, URZ              // static A col
    @UP4 UMOV UR48, UR49                                // step-0 pin fill uses static col
    ULEA UR52, UR36, 0x60, 0x4                          // D col = 96 + d_slot*16
    ULEA UR33, UR36, UR16, 0x3                          // UR16 + d_slot*8
    USHF.L.U32 UR37, UR37, 0x1f, URZ                    // d_empty phase
    MOV R32, UR37                                       // R32 = d_empty phase
    USHF.L.U32 UR53, UR53, 0x1f, URZ                    // a_full phase
    MOV R34, UR53                                       // R34 = a_full phase
    UIADD3 UR49, UPT, UPT, UR48, 0x8, URZ               // A[1] col
    UIADD3 UR50, UPT, UPT, UR48, 0x10, URZ              // A[2] col
    UIADD3 UR51, UPT, UPT, UR48, 0x18, URZ              // A[3] col
    UIADD3 UR38, UPT, UPT, UR48, 0x20, URZ              // A[4] col
    UIADD3 UR39, UPT, UPT, UR49, 0x20, URZ              // A[5] col
    UIADD3 UR31, UPT, UPT, UR31, -0x1, URZ              // --rem
    tp2_w12_lm_wait_de:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR33+0x30], R32 // wait d_empty[d_slot]
    @!P0 BRA.U.ANY tp2_w12_lm_wait_de                   // spin
    tp2_w12_lm_wait_af:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR56], R34      // wait a_full[a_slot]
    @!P0 BRA.U.ANY tp2_w12_lm_wait_af                   // spin
    UIADD3 UR56, UPT, UPT, UR56, 0x10, URZ              // &a_empty[a_slot]
    UIADD3 UR33, UPT, UPT, UR33, 0x20, URZ              // &d_full[d_slot]
    UTCHMMA tmem[UR48], gdesc[UR40], tmem[UR52], tmem[UR54], idesc[UR55], UP6 // wave 0
    UTCHMMA tmem[UR49], gdesc[UR42], tmem[UR52], tmem[UR54], idesc[UR55], UPT // wave 1
    UTCHMMA tmem[UR50], gdesc[UR44], tmem[UR52], tmem[UR54], idesc[UR55], UPT // wave 2
    UTCHMMA tmem[UR51], gdesc[UR46], tmem[UR52], tmem[UR54], idesc[UR55], UPT // wave 3
    UTCHMMA tmem[UR38], gdesc[UR58], tmem[UR52], tmem[UR54], idesc[UR55], UPT // wave 4
    UTCHMMA tmem[UR39], gdesc[UR60], tmem[UR52], tmem[UR54], idesc[UR55], UPT // wave 5
    UTCBAR [UR56], URZ                                  // release a_empty
    UTCBAR [UR33], URZ                                  // commit d_full
    @UP0 UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ          // ++a_lap0
    @!UP0 UIADD3 UR23, UPT, UPT, UR23, 0x1, URZ         // ++a_lap1
    ULOP3.LUT UR13, UR13, 0x1, URZ, 0x3c, !UPT          // flip a_slot ^= 1
    UIADD3 UR26, UPT, UPT, UR26, -0x1, URZ              // --pin_idx
    UIADD3 UR21, UPT, UPT, UR21, 0x1, URZ               // ++ord
    UIADD3 UR22, UPT, UPT, UR22, 0x1, URZ               // ++d_idx
    UISETP.EQ.U32.AND UP4, UPT, UR31, URZ, UPT          // rem == 0?
    BRA.U UP4, tp2_tq_dequeue                           // done LM
    UISETP.LT.U32.AND UP4, UPT, UR26, 0x8, !UP2         // entered TMEM pins?
    UPLOP3.LUT UP5, UPT, UP4, UP3, UPT, 0xc0, 0x0       // step>0 && pin_idx<8?
    BRA.U !UP5, tp2_w12_lm_dyn_loop                     // continue dynamic loop

    // Zero-a_slot 8-TMEM fast loop: NO a_slot, NO a_lap, NO a_full wait, NO a_empty UTCBAR!
    tp2_w12_lm_tmem_entry:
    UIMAD UR48, UR26, 0x30, URZ                         // pin_idx * 48
    UIADD3 UR48, UPT, UPT, UR48, 0x80, URZ              // static A[0] col
    tp2_w12_lm_tmem_loop:
    ULOP3.LUT UR36, UR22, 0x1, URZ, 0xc0, !UPT          // d_slot = d_idx & 1
    USHF.R.U32.HI UR37, URZ, 0x1, UR22                  // d_lap = d_idx >> 1
    UIADD3 UR49, UPT, UPT, UR48, 0x8, URZ               // A[1] col
    UIADD3 UR50, UPT, UPT, UR48, 0x10, URZ              // A[2] col
    ULEA UR52, UR36, 0x60, 0x4                          // D col = 96 + d_slot*16
    ULEA UR33, UR36, UR16, 0x3                          // UR16 + d_slot*8
    USHF.L.U32 UR37, UR37, 0x1f, URZ                    // d_empty phase
    MOV R32, UR37                                       // R32 = d_empty phase
    UIADD3 UR51, UPT, UPT, UR48, 0x18, URZ              // A[3] col
    UIADD3 UR38, UPT, UPT, UR48, 0x20, URZ              // A[4] col
    UIADD3 UR39, UPT, UPT, UR49, 0x20, URZ              // A[5] col
    UIADD3 UR31, UPT, UPT, UR31, -0x1, URZ              // --rem
    tp2_w12_lm_tm_de:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR33+0x30], R32 // wait d_empty[d_slot]
    @!P0 BRA.U.ANY tp2_w12_lm_tm_de                     // spin
    UIADD3 UR33, UPT, UPT, UR33, 0x20, URZ              // &d_full[d_slot]
    UTCHMMA tmem[UR48], gdesc[UR40], tmem[UR52], tmem[UR54], idesc[UR55], UP6 // wave 0
    UTCHMMA tmem[UR49], gdesc[UR42], tmem[UR52], tmem[UR54], idesc[UR55], UPT // wave 1
    UTCHMMA tmem[UR50], gdesc[UR44], tmem[UR52], tmem[UR54], idesc[UR55], UPT // wave 2
    UTCHMMA tmem[UR51], gdesc[UR46], tmem[UR52], tmem[UR54], idesc[UR55], UPT // wave 3
    UTCHMMA tmem[UR38], gdesc[UR58], tmem[UR52], tmem[UR54], idesc[UR55], UPT // wave 4
    UTCHMMA tmem[UR39], gdesc[UR60], tmem[UR52], tmem[UR54], idesc[UR55], UPT // wave 5
    UTCBAR [UR33], URZ                                  // commit d_full
    UIADD3 UR48, UPT, UPT, UR48, -0x30, URZ             // next static A col (-48)
    UIADD3 UR21, UPT, UPT, UR21, 0x1, URZ               // ++ord
    UIADD3 UR22, UPT, UPT, UR22, 0x1, URZ               // ++d_idx
    UISETP.NE.U32.AND UP4, UPT, UR31, URZ, UPT          // rem > 0?
    BRA.U UP4, tp2_w12_lm_tmem_loop                     // next TMEM-pinned LM tile
    BRA.U tp2_tq_dequeue                                // next TaskDesc

    // =================================================================================================================
    // ENGINE 3: [W14] Static Split-Wave QKV/FC Task Feeder (r<24: Q, 24..47: V, 48..S-7: K, S-6..S-1: sp=0 ATTN)
    //   UR32: 0=QKV, 1=ATTN, 2=O(r<48), 3=FC(r<48: mlp0, r>=48: mlp1), 4=DOWN(r<48, 2st), 5=LM, 6=SE/DONE.
    //   Persistent: UR26=qkv_init, UR27=qkv_stride, UR28=qkv_end, UR29=fc_init, UR38=fc_stride, UR39=fc_end.
    // =================================================================================================================
    tp2_eng_w14:
    UMOV UR21, URZ                                      // my_lm_cnt = 0
    UMOV UR31, UR25                                     // t = my_rank
    tp2_w14_lm_cnt:
    UISETP.LT.U32.AND UP0, UPT, UR31, UR5, UPT          // t < lm_tiles16?
    @UP0 UIADD3 UR21, UPT, UPT, UR21, 0x1, URZ          // ++my_lm_cnt
    @UP0 UIADD3 UR31, UPT, UPT, UR31, UR6, URZ          // t += die_sms
    BRA.U UP0, tp2_w14_lm_cnt                           // next LM tile
    UMOV UR20, URZ                                      // cur_step = 0
    UMOV UR23, URZ                                      // layer = 0
    UMOV UR32, URZ                                      // state = 0 (QKV)
    // Split-Wave QKV params: r<24 -> Q[r]; 24..47 -> V[r-24]; 48..S-7 -> K[24+(r-48)] str S-54; S-6..S-1 -> 0!
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x18, UPT         // r < 24?
    UISETP.LT.U32.AND UP1, UPT, UR25, 0x30, UPT         // r < 48?
    UIADD3 UR33, UPT, UPT, UR6, -0x6, URZ               // S - 6
    UISETP.LT.U32.AND UP2, UPT, UR25, UR33, UPT         // r < S - 6?
    @UP0  UMOV UR26, UR25                               // Q: init = r
    @UP0  UIADD3 UR28, UPT, UPT, UR25, 0x1, URZ         // Q: end = r + 1 (1 tile!)
    @UP0  UMOV UR27, 0x48                               // Q: stride = 72
    UPLOP3.LUT UP3, UPT, !UP0, UP1, UPT, 0xc0, 0x0      // 24 <= r < 48?
    @UP3  UIADD3 UR26, UPT, UPT, UR25, 0x18, URZ        // V: init = r + 24 (48..71)
    @UP3  UIADD3 UR28, UPT, UPT, UR26, 0x1, URZ         // V: end = init + 1 (1 tile!)
    @UP3  UMOV UR27, 0x48                               // V: stride = 72
    UPLOP3.LUT UP3, UPT, !UP1, UP2, UPT, 0xc0, 0x0      // 48 <= r < S - 6?
    @UP3  UIADD3 UR26, UPT, UPT, UR25, -0x18, URZ       // K: init = 24 + (r - 48)
    @UP3  UIADD3 UR27, UPT, UPT, UR6, -0x36, URZ        // K: stride = S - 54
    @UP3  UMOV UR28, 0x30                               // K: end = 48
    @!UP2 UMOV UR26, 0x30                               // S-6..S-1: 0 QKV tiles (init=end=48)
    @!UP2 UMOV UR27, 0x48                               // stride
    @!UP2 UMOV UR28, 0x30                               // end = 48
    // ATTN priority t0: S-6..S-1 -> 0..5 (sp=0!); 48..S-7 -> 6+(S-7-r); r<48 -> (S-48)+r
    @!UP2 UIADD3 UR22, UPT, UPT, UR25, -UR33, URZ       // sp=0: attn_t0 = r - (S - 6)
    @UP3  UIADD3 UR34, UPT, UPT, UR6, -0x1, URZ         // S - 1
    @UP3  UIADD3 UR22, UPT, UPT, UR34, -UR25, URZ       // K SMs: 6 + (S-7-r) = (S-1)-r!
    @UP1  UIADD3 UR34, UPT, UPT, UR6, -0x30, URZ        // S - 48
    @UP1  UIADD3 UR22, UPT, UPT, UR34, UR25, URZ        // r<48: attn_t0 = (S - 48) + r
    // Split-Wave FC params: r<48 -> 1 tile mlp0[r]; r>=48 -> mlp1[r] str S-48 < 96
    @UP1  UMOV UR29, UR25                               // mlp0: init = r
    @UP1  UMOV UR38, 0x60                               // mlp0: stride = 96
    @UP1  UIADD3 UR39, UPT, UPT, UR25, 0x1, URZ         // mlp0: end = r + 1 (1 tile!)
    @!UP1 UMOV UR29, UR25                               // mlp1: init = r (48..S-1)
    @!UP1 UIADD3 UR38, UPT, UPT, UR6, -0x30, URZ        // mlp1: stride = S - 48
    @!UP1 UMOV UR39, 0x60                               // mlp1: end = 96
    UMOV UR31, UR26                                     // t = qkv_init
    tp2_w14_task_loop:
    UIMAD UR30, UR23, 0x108, URZ                        // UR30 = layer * 264 (full stages)
    UISETP.EQ.U32.AND UP0, UPT, UR32, URZ, UPT          // state == 0 (QKV)?
    BRA.U !UP0, tp2_w14_chk_attn                        // check ATTN
    UISETP.LT.U32.AND UP0, UPT, UR31, UR28, UPT         // t < qkv_end?
    BRA.U !UP0, tp2_w14_to_attn                         // done QKV -> ATTN
    UMOV UR47, URZ                                      // kind = 0 (QKV)
    UIADD3 UR49, UPT, UPT, UR31, 0x10000, URZ           // w1 = (1<<16) | t
    UMOV UR51, URZ                                      // w2 = 0
    UIADD3 UR55, UPT, UPT, UR30, UR31, URZ              // w3 = l*264 + t
    UIADD3 UR31, UPT, UPT, UR31, UR27, URZ              // t += qkv_stride
    BRA.U tp2_w14_do_push                               // push QKV
    tp2_w14_to_attn:
    UMOV UR32, 0x1                                      // state = 1 (ATTN)
    tp2_w14_chk_attn:
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x1, UPT          // state == 1 (ATTN)?
    BRA.U !UP0, tp2_w14_chk_o                           // check O
    UMOV UR32, 0x2                                      // next state = 2 (O)
    LDCU UR33, c[0x0][0x3f4]                          // base pos
    UIADD3 UR33, UPT, UPT, UR33, UR20, URZ              // cur_pos = pos + step
    UMOV UR34, 0x1                                      // n_splits = 1 (<=192)
    UISETP.GT.U32.AND UP0, UPT, UR33, 0xc0, UPT         // >192?
    @UP0 UMOV UR34, 0x2                                 // n_splits = 2
    UISETP.GT.U32.AND UP0, UPT, UR33, 0x180, UPT        // >384?
    @UP0 UMOV UR34, 0x3                                 // n_splits = 3
    UISETP.GT.U32.AND UP0, UPT, UR33, 0x240, UPT        // >576?
    @UP0 UMOV UR34, 0x4                                 // n_splits = 4
    UISETP.GT.U32.AND UP0, UPT, UR33, 0x300, UPT        // >768?
    @UP0 UMOV UR34, 0x5                                 // n_splits = 5
    UISETP.GT.U32.AND UP0, UPT, UR33, 0x3c0, UPT        // >960?
    @UP0 UMOV UR34, 0x6                                 // n_splits = 6
    UIMAD UR35, UR34, 0x6, URZ                          // total_attn = 6 * n_splits
    UISETP.LT.U32.AND UP0, UPT, UR22, UR35, UPT         // attn_t0 < 6 * n_splits?
    BRA.U !UP0, tp2_w14_chk_o                           // skip ATTN
    UMOV UR36, URZ                                      // sp = attn_t0 / 6
    UMOV UR37, UR22                                     // hd = attn_t0 % 6
    UISETP.GE.U32.AND UP0, UPT, UR37, 0x6, UPT          // divmod step 1
    @UP0 UIADD3 UR37, UPT, UPT, UR37, -0x6, URZ         // hd -= 6
    @UP0 UIADD3 UR36, UPT, UPT, UR36, 0x1, URZ          // ++sp
    UISETP.GE.U32.AND UP0, UPT, UR37, 0x6, UPT          // divmod step 2
    @UP0 UIADD3 UR37, UPT, UPT, UR37, -0x6, URZ         // hd -= 6
    @UP0 UIADD3 UR36, UPT, UPT, UR36, 0x1, URZ          // ++sp
    UISETP.GE.U32.AND UP0, UPT, UR37, 0x6, UPT          // divmod step 3
    @UP0 UIADD3 UR37, UPT, UPT, UR37, -0x6, URZ         // hd -= 6
    @UP0 UIADD3 UR36, UPT, UPT, UR36, 0x1, URZ          // ++sp
    UISETP.GE.U32.AND UP0, UPT, UR37, 0x6, UPT          // divmod step 4
    @UP0 UIADD3 UR37, UPT, UPT, UR37, -0x6, URZ         // hd -= 6
    @UP0 UIADD3 UR36, UPT, UPT, UR36, 0x1, URZ          // ++sp
    UISETP.GE.U32.AND UP0, UPT, UR37, 0x6, UPT          // divmod step 5
    @UP0 UIADD3 UR37, UPT, UPT, UR37, -0x6, URZ         // hd -= 6
    @UP0 UIADD3 UR36, UPT, UPT, UR36, 0x1, URZ          // ++sp
    UMOV UR47, 0x1                                      // kind = 1 (ATTN)
    USHF.L.U32 UR49, UR36, 0x10, URZ                    // sp << 16
    ULOP3.LUT UR49, UR49, UR37, URZ, 0xfc, !UPT         // w1 = (sp<<16) | hd
    UMOV UR51, UR34                                     // w2 = n_splits
    UMOV UR55, URZ                                      // w3 = 0
    BRA.U tp2_w14_do_push                               // push ATTN
    tp2_w14_chk_o:
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x2, UPT          // state == 2 (O)?
    BRA.U !UP0, tp2_w14_chk_fc                          // check FC
    UMOV UR32, 0x3                                      // next state = 3 (FC)
    UMOV UR31, UR29                                     // FC starts at fc_init!
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x30, UPT         // r < 48 owns O?
    BRA.U !UP0, tp2_w14_chk_fc                          // skip O (preload mlp1!)
    UMOV UR47, 0x2                                      // kind = 2 (O)
    UIADD3 UR49, UPT, UPT, UR25, 0x10000, URZ           // w1 = (1<<16) | r
    UMOV UR51, URZ                                      // w2 = 0
    UIMAD UR55, UR23, 0x30, UR25                        // w3 = l*48 + r (O stage idx)
    BRA.U tp2_w14_do_push                               // push O
    tp2_w14_chk_fc:
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x3, UPT          // state == 3 (FC)?
    BRA.U !UP0, tp2_w14_chk_down                        // check DOWN
    UISETP.LT.U32.AND UP0, UPT, UR31, UR39, UPT         // t < fc_end?
    BRA.U !UP0, tp2_w14_to_down                         // done FC -> DOWN
    UMOV UR47, 0x3                                      // kind = 3 (FC)
    UIADD3 UR49, UPT, UPT, UR31, 0x10000, URZ           // w1 = (1<<16) | t
    UMOV UR51, URZ                                      // w2 = 0
    UIADD3 UR55, UPT, UPT, UR30, UR31, URZ              // l*264 + t
    UIADD3 UR55, UPT, UPT, UR55, 0x48, URZ              // w3 = l*264 + 72 + t
    UIADD3 UR31, UPT, UPT, UR31, UR38, URZ              // t += fc_stride
    BRA.U tp2_w14_do_push                               // push FC
    tp2_w14_to_down:
    UMOV UR32, 0x4                                      // state = 4 (DOWN)
    tp2_w14_chk_down:
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x4, UPT          // state == 4 (DOWN)?
    BRA.U !UP0, tp2_w14_chk_lm                          // check LM
    UMOV UR34, UR23                                     // save layer for DOWN
    UIMAD UR33, UR23, 0x108, URZ                        // saved_l * 264
    UIADD3 UR23, UPT, UPT, UR23, 0x1, URZ               // ++layer
    UISETP.LT.U32.AND UP1, UPT, UR23, UR4, UPT          // layer < 12?
    @UP1  UMOV UR32, URZ                                // next layer -> QKV
    @!UP1 UMOV UR32, 0x5                                // last layer -> LM
    @UP1  UMOV UR31, UR26                               // next QKV t = qkv_init
    @!UP1 UMOV UR31, UR25                               // LM t = my_rank
    UISETP.LT.U32.AND UP0, UPT, UR25, 0x30, UPT         // r < 48 owns DOWN?
    BRA.U !UP0, tp2_w14_task_loop                       // skip DOWN (preload next K!)
    UMOV UR47, 0x4                                      // kind = 4 (DOWN)
    UIADD3 UR49, UPT, UPT, UR25, 0x20000, URZ           // w1 = (2<<16) | r (2 K-halves!)
    UMOV UR51, URZ                                      // w2 = 0
    ULEA UR55, UR25, UR33, 0x1                          // saved_l*264 + r*2
    UIADD3 UR55, UPT, UPT, UR55, 0xa8, URZ              // w3 = saved_l*264 + 168 + r*2
    USHF.L.U32 UR36, UR20, 0x8, URZ                     // step << 8
    ULOP3.LUT UR36, UR47, UR36, URZ, 0xfc, !UPT         // kind | (step<<8)
    USHF.L.U32 UR37, UR34, 0x18, URZ                    // saved_l << 24
    ULOP3.LUT UR36, UR36, UR37, URZ, 0xfc, !UPT         // pack w0
    BRA.U tp2_w14_push_w0_ready                         // push DOWN
    tp2_w14_chk_lm:
    UISETP.EQ.U32.AND UP0, UPT, UR32, 0x5, UPT          // state == 5 (LM)?
    BRA.U !UP0, tp2_w14_emit_se                         // else SE / DONE
    UMOV UR32, 0x6                                      // next state = 6 (SE)
    UISETP.EQ.U32.AND UP0, UPT, UR21, URZ, UPT          // my_lm_cnt == 0?
    BRA.U UP0, tp2_w14_emit_se                          // skip LM
    UMOV UR47, 0x5                                      // kind = 5 (LM)
    USHF.L.U32 UR49, UR21, 0x10, URZ                    // my_lm_cnt << 16
    ULOP3.LUT UR49, UR49, UR25, URZ, 0xfc, !UPT         // w1 = (cnt<<16) | r
    UMOV UR51, URZ                                      // w2 = 0
    UMOV UR55, UR25                                     // w3 = r (LM starts at 0 in lm0/lm1!)
    BRA.U tp2_w14_do_push                               // push batched LM
    tp2_w14_emit_se:
    UIADD3 UR35, UPT, UPT, UR0, -0x1, URZ               // n_steps - 1
    UISETP.EQ.U32.AND UP5, UPT, UR20, UR35, UPT         // last step?
    UMOV UR47, 0x6                                      // KIND_STEP_END
    @UP5 UMOV UR47, 0x7                                 // KIND_DONE
    UMOV UR49, URZ                                      // w1 = 0
    UMOV UR51, URZ                                      // w2 = 0
    UMOV UR55, URZ                                      // w3 = 0
    USHF.L.U32 UR36, UR20, 0x8, URZ                     // step << 8
    ULOP3.LUT UR36, UR47, UR36, URZ, 0xfc, !UPT         // pack w0
    @!UP5 UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ         // ++cur_step
    UMOV UR23, URZ                                      // reset layer = 0
    UMOV UR32, URZ                                      // reset state = 0
    UMOV UR31, UR26                                     // reset qkv_t = qkv_init
    BRA.U tp2_w14_push_w0_ready                         // push SE/DONE
    tp2_w14_do_push:
    USHF.L.U32 UR36, UR20, 0x8, URZ                     // step << 8
    ULOP3.LUT UR36, UR47, UR36, URZ, 0xfc, !UPT         // kind | (step<<8)
    USHF.L.U32 UR37, UR23, 0x18, URZ                    // layer << 24
    ULOP3.LUT UR36, UR36, UR37, URZ, 0xfc, !UPT         // pack w0
    tp2_w14_push_w0_ready:
    ULOP3.LUT UR40, UR19, 0x3, URZ, 0xc0, !UPT          // tq_slot
    USHF.R.U32.HI UR41, URZ, 0x2, UR19                  // tq_lap
    USHF.L.U32 UR41, UR41, 0x1f, URZ                    // expect_phase
    ULEA UR40, UR40, UR16, 0x3                          // UR16 + slot*8
    MOV R25, UR41                                       // R25 = phase
    tp2_w14_wait_te:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR40+0x60], R25 // wait tq_empty[slot]
    @!P0 BRA.U.ANY tp2_w14_wait_te                      // spin until 13 consumers free
    MOV R28, UR36                                       // w0
    MOV R29, UR49                                       // w1
    MOV R30, UR51                                       // w2
    MOV R31, UR55                                       // w3
    ULOP3.LUT UR36, UR19, 0x3, URZ, 0xc0, !UPT          // tq_slot
    ULEA UR36, UR36, UR16, 0x4                          // UR16 + slot*16
    @P4 STS.128 [UR36+0x400], R28                       // publish TaskDesc
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR40+0x40], RZ   // signal tq_full[slot]
    UIADD3 UR19, UPT, UPT, UR19, 0x1, URZ               // ++tq_seq
    UISETP.NE.U32.AND UP0, UPT, UR47, 0x7, UPT          // != DONE?
    BRA.U UP0, tp2_w14_task_loop                        // next task
    BRA.U tp2_teardown                                  // exit

    // =================================================================================================================
    // ENGINE 4: [W15] Role-Filtered Activation Loader + Sticky Partial-Accept Polling + Prev-ActSet Zeroing
    //   r<48: cid 0,1,2,3 | 48..S-7: cid 0,2 | S-6..S-1 (sp=0 ATTN): cid 2 ONLY!
    // =================================================================================================================
    tp2_eng_w15:
    UMOV UR20, URZ                                      // step = 0
    SHF.L.U32 R20, R17, 0x4, RZ                         // R20 = lane * 16 B
    UISETP.LT.U32.AND UP6, UPT, UR25, 0x30, UPT         // UP6 = (r < 48)
    UIADD3 UR13, UPT, UPT, UR6, -0x6, URZ               // S - 6
    UISETP.GE.U32.AND UP4, UPT, UR25, UR13, UPT         // UP4 = (r >= S-6, sp=0 ATTN!)
    ISETP.LT.U32.AND P6, PT, R17, 0x10, PT              // P6 = (lane < 16) (attn 768 B)
    tp2_w15_step_loop:
    ULOP3.LUT UR21, UR20, 0x1, URZ, 0xc0, !UPT          // parity = step & 1
    UIMAD UR54, UR21, 0x50000, URZ                      // parity * 0x50000
    UIADD3 UR54, UPT, UPT, UR54, 0x1000, URZ            // UR54 = act_set_off (+0x1000)
    UMOV UR22, URZ                                      // layer = 0
    tp2_w15_layer_loop:
    UIMAD UR23, UR20, UR4, UR22                         // epoch = step*12 + l
    ULOP3.LUT UR26, UR23, 0x1, URZ, 0xc0, !UPT          // b = epoch & 1
    USHF.R.U32.HI UR27, URZ, 0x1, UR23                  // lap = epoch >> 1
    USHF.L.U32 UR27, UR27, 0x1f, URZ                    // phase = lap << 31
    ULEA UR30, UR26, UR16, 0x3                          // UR16 + b*8
    MOV R25, UR27                                       // R25 = phase
    tp2_w15_wait_lfree:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR30+0x098], R25 // wait layer_free[b]
    @!P0 BRA.U.ANY tp2_w15_wait_lfree                   // spin until W12 frees
    UIMAD UR28, UR26, 0x1e00, UR16                      // layer_act base + b*5*0x600
    UIADD3 UR28, UPT, UPT, UR28, 0x2200, URZ            // UR28 = &layer_act[b][0]
    UIMAD UR29, UR26, 0x28, UR16                        // act_full base + b*5*8
    UIADD3 UR29, UPT, UPT, UR29, 0x0c8, URZ             // UR29 = &act_full[b][0]
    UMOV UR31, URZ                                      // cid = 0 (ln1)
    UMOV UR15, 0x1                                      // step = 1 (0,1,2,3 for r<48)
    @!UP6 UMOV UR15, 0x2                                // !UP6: step = 2 (0,2)
    @UP4 UMOV UR31, 0x2                                 // sp=0 ATTN: cid = 2 ONLY!
    tp2_w15_chunk_loop:
    UISETP.EQ.U32.AND UP0, UPT, UR31, URZ, UPT          // cid == 0 (ln1)?
    UISETP.EQ.U32.AND UP1, UPT, UR31, 0x1, UPT          // cid == 1 (attn, 768B)?
    UISETP.EQ.U32.AND UP2, UPT, UR31, 0x2, UPT          // cid == 2 (ln2)?
    UIMAD UR32, UR22, 0xc00, UR54                       // default cid==3: mlp_act[l]
    UIADD3 UR32, UPT, UPT, UR32, 0x26000, URZ           // src = mlp_act[l][0..767]
    UIMAD UR34, UR22, 0x1000, UR54                      // act_set + l*0x1000
    @UP0 UIADD3 UR32, UPT, UPT, UR34, 0x05000, URZ      // ln1: h_scaled[2*l]
    UIMAD UR34, UR22, 0x400, UR54                       // act_set + l*0x400
    @UP1 UIADD3 UR32, UPT, UPT, UR34, 0x23000, URZ      // attn: attn_out[l]
    UIMAD UR34, UR22, 0x1000, UR54                      // act_set + l*0x1000
    @UP2 UIADD3 UR32, UPT, UPT, UR34, 0x05800, URZ      // ln2: h_scaled[2*l+1]
    UIMAD UR33, UR31, 0x600, UR28                       // &layer_act[b][cid]
    ULEA UR34, UR31, UR29, 0x3                          // &act_full[b][cid]
    IADD3 R24, R20, UR32, RZ {S2 W- R- B0,1,2,3,4,5}    // src_off + lane*16 (drain ghost Bs!)
    BRA.U UP1, tp2_w15_attn_init                        // 768 B attn chunk
    ISETP.EQ.U32.AND P0, PT, RZ, RZ, PT                 // sticky P0 = 1 (seg0)
    ISETP.EQ.U32.AND P1, PT, RZ, RZ, PT                 // sticky P1 = 1 (seg1)
    ISETP.EQ.U32.AND P2, PT, RZ, RZ, PT                 // sticky P2 = 1 (seg2)
    tp2_w15_poll3:
    @P0 LDG.E.128.STRONG.GPU R32, [R24.U32+UR10] {S4 W0 R- B-} // seg0 (sticky!)
    @P1 LDG.E.128.STRONG.GPU R36, [R24.U32+UR10+0x200] {S4 W1 R- B-} // seg1 (sticky!)
    @P2 LDG.E.128.STRONG.GPU R40, [R24.U32+UR10+0x400] {S2 W2 R- B-} // seg2 (sticky!)
    VIMNMX3.U16x2 R22, R32, R33, R34, PT {S2 W- R- B0}  // seg0 min3 (drain B0)
    VIMNMX3.U16x2 R23, R36, R37, R38, PT {S1 W- R- B1}  // seg1 min3 (drain B1)
    VIMNMX3.U16x2 R26, R40, R41, R42, PT {S1 W- R- B2}  // seg2 min3 (drain B2)
    VIMNMX3.U16x2 R22, R22, 0x10001, R35, PT            // seg0 +w3
    VIMNMX3.U16x2 R23, R23, 0x10001, R39, PT            // seg1 +w3
    VIMNMX3.U16x2 R26, R26, 0x10001, R43, PT            // seg2 +w3
    ISETP.NE.U32.AND P0, PT, R22, 0x10001, P0           // sticky seg0 missing
    ISETP.NE.U32.AND P1, PT, R23, 0x10001, P1           // sticky seg1 missing
    ISETP.NE.U32.AND P2, PT, R26, 0x10001, P2           // sticky seg2 missing
    PLOP3.LUT P3, PT, P0, P1, P2, 0xfe, 0x0             // any missing?
    @P3 BRA.U.ANY tp2_w15_poll3_bk                      // POPC<=4 tail or FLO backoff
    STS.128 [R20+UR33], R32                             // local STS seg0
    STS.128 [R20+UR33+0x200], R36                       // local STS seg1
    STS.128 [R20+UR33+0x400], R40                       // local STS seg2
    BRA.U tp2_w15_chunk_wake                            // fence + arrive act_full
    tp2_w15_attn_init:
    ISETP.EQ.U32.AND P0, PT, RZ, RZ, P6                 // sticky P0 = (lane<16)
    ISETP.EQ.U32.AND P1, PT, RZ, RZ, P6                 // sticky P1 = (lane<16)
    ISETP.EQ.U32.AND P2, PT, RZ, RZ, P6                 // sticky P2 = (lane<16)
    tp2_w15_poll_attn:
    @P0 LDG.E.128.STRONG.GPU R32, [R24.U32+UR10] {S4 W0 R- B-} // attn[0..255B]
    @P1 LDG.E.128.STRONG.GPU R36, [R24.U32+UR10+0x100] {S4 W1 R- B-} // attn[256..511B]
    @P2 LDG.E.128.STRONG.GPU R40, [R24.U32+UR10+0x200] {S2 W2 R- B-} // attn[512..767B]
    VIMNMX3.U16x2 R22, R32, R33, R34, PT {S2 W- R- B0}  // seg0 min3 (drain B0)
    VIMNMX3.U16x2 R23, R36, R37, R38, PT {S1 W- R- B1}  // seg1 min3 (drain B1)
    VIMNMX3.U16x2 R26, R40, R41, R42, PT {S1 W- R- B2}  // seg2 min3 (drain B2)
    VIMNMX3.U16x2 R22, R22, 0x10001, R35, PT            // seg0 +w3
    VIMNMX3.U16x2 R23, R23, 0x10001, R39, PT            // seg1 +w3
    VIMNMX3.U16x2 R26, R26, 0x10001, R43, PT            // seg2 +w3
    ISETP.NE.U32.AND P0, PT, R22, 0x10001, P0           // sticky seg0 missing
    ISETP.NE.U32.AND P1, PT, R23, 0x10001, P1           // sticky seg1 missing
    ISETP.NE.U32.AND P2, PT, R26, 0x10001, P2           // sticky seg2 missing
    PLOP3.LUT P3, PT, P0, P1, P2, 0xfe, 0x0             // any missing?
    @P3 BRA.U.ANY tp2_w15_poll_attn_bk                  // POPC<=4 tail or FLO backoff
    @P6 STS.128 [R20+UR33], R32                         // local STS attn seg0
    @P6 STS.128 [R20+UR33+0x100], R36                   // local STS attn seg1
    @P6 STS.128 [R20+UR33+0x200], R40                   // local STS attn seg2
    tp2_w15_chunk_wake:
    FENCE.VIEW.ASYNC.S                                  // fence STS before arrive
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR34], RZ        // wake W12 act_full[b][cid]
    ULOP3.LUT UP5, URZ, UR2, 0x8000, URZ, 0xc0, !UPT    // prof?
    UISETP.EQ.U32.AND UP5, UPT, UR25, URZ, UP5          // && rank == 0
    UISETP.EQ.U32.AND UP5, UPT, UR20, 0x1, UP5          // && step == 1
    BRA.U !UP5, tp2_w15_prof_skip                       // skip timestamp
    CS2R.32 R26, SR_GLOBALTIMERLO                       // ns timer
    UIMAD UR35, UR22, 0x4, UR31                         // l*4 + cid
    USHF.L.U32 UR35, UR35, 0x3, URZ                     // * 8 B
    MOV R27, UR35                                       // off
    @P4 STG.E [R27.U32+UR10+0x900], R26                 // write t_flag
    tp2_w15_prof_skip:
    UIADD3 UR31, UPT, UPT, UR31, UR15, URZ              // cid += step
    UISETP.LT.U32.AND UP5, UPT, UR31, 0x4, UPT          // cid < 4?
    BRA.U UP5, tp2_w15_chunk_loop                       // next chunk
    UIADD3 UR22, UPT, UPT, UR22, 0x1, URZ               // ++layer
    UISETP.LT.U32.AND UP5, UPT, UR22, UR4, UPT          // layer < 12?
    BRA.U UP5, tp2_w15_layer_loop                       // next layer

    // ---- W15 LM Chunk + Overlapped Prev-ActSet Zeroing Behind LM ----
    USHF.R.U32.HI UR27, URZ, 0x1, UR20                  // lap_lm = step >> 1
    USHF.L.U32 UR27, UR27, 0x1f, URZ                    // phase = lap_lm << 31
    ULEA UR30, UR21, UR16, 0x3                          // UR16 + par*8
    MOV R25, UR27                                       // R25 = lm_free phase
    tp2_w15_wait_lmfree:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR30+0x0a8], R25 // wait lm_free[par]
    @!P0 BRA.U.ANY tp2_w15_wait_lmfree                  // spin
    UIMAD UR32, UR4, 0x1000, UR54                       // act_set + 12*0x1000
    UIADD3 UR32, UPT, UPT, UR32, 0x05000, URZ           // h_scaled[24]
    UIMAD UR33, UR21, 0x600, UR16                       // lm_act base + par*0x600
    UIADD3 UR33, UPT, UPT, UR33, 0x1600, URZ            // &lm_act[par] (0x1600)
    UIADD3 UR34, UPT, UPT, UR30, 0x0b8, URZ             // &lm_act_full[par]
    IADD3 R24, R20, UR32, RZ {S2 W- R- B0,1,2,3,4,5}    // src_off + lane*16 (drain ghost Bs!)
    ISETP.EQ.U32.AND P0, PT, RZ, RZ, PT                 // sticky P0 = 1
    ISETP.EQ.U32.AND P1, PT, RZ, RZ, PT                 // sticky P1 = 1
    ISETP.EQ.U32.AND P2, PT, RZ, RZ, PT                 // sticky P2 = 1
    tp2_w15_poll_lm:
    @P0 LDG.E.128.STRONG.GPU R32, [R24.U32+UR10] {S4 W0 R- B-} // seg0 (sticky!)
    @P1 LDG.E.128.STRONG.GPU R36, [R24.U32+UR10+0x200] {S4 W1 R- B-} // seg1 (sticky!)
    @P2 LDG.E.128.STRONG.GPU R40, [R24.U32+UR10+0x400] {S2 W2 R- B-} // seg2 (sticky!)
    VIMNMX3.U16x2 R22, R32, R33, R34, PT {S2 W- R- B0}  // seg0 min3 (drain B0)
    VIMNMX3.U16x2 R23, R36, R37, R38, PT {S1 W- R- B1}  // seg1 min3 (drain B1)
    VIMNMX3.U16x2 R26, R40, R41, R42, PT {S1 W- R- B2}  // seg2 min3 (drain B2)
    VIMNMX3.U16x2 R22, R22, 0x10001, R35, PT            // seg0 +w3
    VIMNMX3.U16x2 R23, R23, 0x10001, R39, PT            // seg1 +w3
    VIMNMX3.U16x2 R26, R26, 0x10001, R43, PT            // seg2 +w3
    ISETP.NE.U32.AND P0, PT, R22, 0x10001, P0           // sticky seg0 missing
    ISETP.NE.U32.AND P1, PT, R23, 0x10001, P1           // sticky seg1 missing
    ISETP.NE.U32.AND P2, PT, R26, 0x10001, P2           // sticky seg2 missing
    PLOP3.LUT P3, PT, P0, P1, P2, 0xfe, 0x0             // any missing?
    @P3 BRA.U.ANY tp2_w15_poll_lm_bk                    // POPC<=4 tail or FLO backoff
    STS.128 [R20+UR33], R32                             // local STS LM seg0
    STS.128 [R20+UR33+0x200], R36                       // local STS LM seg1
    STS.128 [R20+UR33+0x400], R40                       // local STS LM seg2
    FENCE.VIEW.ASYNC.S                                  // fence STS
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR34], RZ        // wake W12 lm_act_full[par]
    ULOP3.LUT UP5, URZ, UR2, 0x8000, URZ, 0xc0, !UPT    // prof?
    UISETP.EQ.U32.AND UP5, UPT, UR25, URZ, UP5          // && rank == 0
    UISETP.EQ.U32.AND UP5, UPT, UR20, 0x1, UP5          // && step == 1
    BRA.U !UP5, tp2_w15_lm_prof_skip                    // skip
    CS2R.32 R26, SR_GLOBALTIMERLO                       // timer
    UIMAD UR35, UR4, 0x20, URZ                          // 12*4*8 = 0xc0
    MOV R27, UR35                                       // off
    @P4 STG.E [R27.U32+UR10+0x900], R26                 // write t_lm_start (+0x9c0)
    tp2_w15_lm_prof_skip:
    UISETP.EQ.U32.AND UP5, UPT, UR20, URZ, UPT          // step == 0? (already zeroed)
    BRA.U UP5, tp2_w15_after_zero                       // skip step 0
    UIADD3 UR35, UPT, UPT, UR20, -0x1, URZ              // prev_step = step - 1
    ULOP3.LUT UR35, UR35, 0x1, URZ, 0xc0, !UPT          // prev_par
    UIMAD UR35, UR35, 0x50000, URZ                      // prev_par * 0x50000
    UIADD3 UR35, UPT, UPT, UR35, 0x1000, URZ            // UR35 = ActSet[prev]
    MOV R27, UR25                                       // my_rank
    SHF.L.U32 R27, R27, 0x5, RZ                         // my_rank * 32 u128s
    IADD3 R26, R17, R27, RZ                             // idx = rank*32 + lane
    USHF.L.U32 UR36, UR6, 0x5, URZ                      // stride = die_sms * 32 u128s
    tp2_w15_zero_loop:
    ISETP.LT.U32.AND P0, PT, R26, 0x3800, PT            // idx < 0x3800 (224 KiB/16B)
    SHF.L.U32 R28, R26, 0x4, RZ                         // idx * 16 B
    IADD3 R28, R28, UR35, RZ                            // ActSet[prev] + off
    IADD3 R26, R26, UR36, RZ                            // idx += stride
    @P0 STG.E.128.STRONG.GPU [R28.U32+UR10], RZ         // zero 16 B
    @P0 BRA.U.ANY tp2_w15_zero_loop                     // next stripe
    FENCE.VIEW.ASYNC.G {S- W0 R- B-}                    // drain all 32 lanes' zero STGs (SB0)
    DEPBAR.LE SB0, 0x0                                  // wait SB0 completion on every lane
    ERRBAR                                              // drain warp LSU store buffer
    MOV R25, 0xffffffff                                 // full-warp sync mask
    WARPSYNC R25                                        // reconverge all 32 lanes before lane-0 REDG!
    ULOP3.LUT UR35, UR20, 0xff, URZ, 0xc0, !UPT         // step & 0xff
    USHF.L.U32 UR35, UR35, 0x2, URZ                     // * 4 B
    MOV R26, UR35                                       // off
    MOV R25, 0x1                                        // inc = 1
    @P4 REDG.E.ADD.STRONG.GPU [R26.U32+UR10+0x200], R25 // signal zero_done_arr[step&0xff]
    tp2_w15_after_zero:
    UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ               // ++step
    UISETP.LT.U32.AND UP5, UPT, UR20, UR0, UPT          // step < n_steps?
    BRA.U !UP5, tp2_teardown                            // last step -> teardown
    tp2_w15_wait_step_done:
    @P4 LDG.E.STRONG.GPU R26, [RZ.U32+UR10+0x080]       // poll monotonic step_done (+0x080)
    ISETP.LT.U32.AND P0, PT, R26, UR20, P4              // step_done < next_step?
    VOTEU.ANY UP5, P0                                   // broadcast wait
    BRA.U UP5, tp2_w15_wait_step_done                   // spin until previous step finishes
    BRA.U tp2_w15_step_loop                             // next step

    // =================================================================================================================
    // ENGINE 5: [W13] Role-Filtered LN Stats (ln1/ln2/ln_f) + cid 4 (mlp1) Loader + Sticky Partial-Accept Polling
    //   r<48: ln1, ln2, mlp1 | 48..S-7: ln1, ln2 | S-6..S-1 (sp=0 ATTN): ln2 ONLY!
    // =================================================================================================================
    tp2_eng_w13:
    UMOV UR20, URZ                                      // step = 0
    ISETP.LT.U32.AND P5, PT, R17, 0x10, PT              // P5 = (lane < 16) (48-pair LN)
    SHF.L.U32 R20, R17, 0x4, RZ                         // R20 = lane * 16 B (mlp1)
    UISETP.LT.U32.AND UP6, UPT, UR25, 0x30, UPT         // UP6 = (r < 48)
    UIADD3 UR13, UPT, UPT, UR6, -0x6, URZ               // S - 6
    UISETP.GE.U32.AND UP4, UPT, UR25, UR13, UPT         // UP4 = (r >= S-6, sp=0 ATTN!)
    tp2_w13_step_loop:
    ULOP3.LUT UR21, UR20, 0x1, URZ, 0xc0, !UPT          // parity = step & 1
    UIMAD UR54, UR21, 0x50000, URZ                      // parity * 0x50000
    UIADD3 UR54, UPT, UPT, UR54, 0x1000, URZ            // UR54 = act_set_off
    UMOV UR22, URZ                                      // layer = 0
    tp2_w13_layer_loop:
    UIMAD UR23, UR20, UR4, UR22                         // epoch = step*12 + l
    ULOP3.LUT UR26, UR23, 0x1, URZ, 0xc0, !UPT          // b = epoch & 1
    USHF.R.U32.HI UR27, URZ, 0x1, UR23                  // lap = epoch >> 1
    USHF.L.U32 UR27, UR27, 0x1f, URZ                    // phase = lap << 31
    ULEA UR30, UR26, UR16, 0x3                          // UR16 + b*8
    MOV R25, UR27                                       // R25 = phase
    tp2_w13_wait_lfree:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR30+0x148], R25 // wait layer_free_w13[b]
    @!P0 BRA.U.ANY tp2_w13_wait_lfree                   // spin
    UMOV UR31, URZ                                      // k = 0 (ln1), 1 (ln2)
    @UP4 UMOV UR31, 0x1                                 // sp=0 ATTN: ln2 ONLY!
    tp2_w13_ln_loop:
    USHF.L.U32 UR36, UR22, 0x1, URZ                     // 2 * l
    UIADD3 UR36, UPT, UPT, UR36, UR31, URZ              // ln_idx = 2*l + k
    USHF.L.U32 UR37, UR26, 0x1, URZ                     // b * 2
    UIADD3 UR37, UPT, UPT, UR37, UR31, URZ              // ln_slot = b*2 + k
    ULEA UR37, UR37, UR16, 0x3                          // UR16 + ln_slot*8
    UIADD3 UR38, UPT, UPT, UR37, 0x118, URZ             // &ln_st_ready[b][k]
    UIADD3 UR37, UPT, UPT, UR37, 0x790, URZ             // &ln_st_smem[ln_slot]
    UIMAD UR39, UR36, 0x200, UR54                       // act_set + ln_idx*0x200
    UIADD3 UR39, UPT, UPT, UR39, 0x100, URZ             // &ln_part[ln_idx]
    SHF.L.U32 R26, R17, 0x3, RZ                         // lane * 8 B
    IADD3 R26, R26, UR39, RZ {S2 W- R- B0,1,2,3,4,5}    // ln_part + lane*8 (drain ghost Bs!)
    ISETP.EQ.U32.AND P0, PT, RZ, RZ, PT                 // sticky P0 = 1 (pairs 0..31)
    ISETP.EQ.U32.AND P1, PT, RZ, RZ, P5                 // sticky P1 = (lane<16) (pairs 32..47)
    tp2_w13_poll_lnp:
    @P0 LDG.E.64.STRONG.GPU R32, [R26.U32+UR10] {S4 W0 R- B-} // ln_part[0..31]
    @P1 LDG.E.64.STRONG.GPU R34, [R26.U32+UR10+0x100] {S2 W1 R- B-} // ln_part[32..47]
    VIMNMX3.U32 R22, R32, R33, R33, PT {S3 W- R- B0}    // sentinel pair 0 (drain B0)
    VIMNMX3.U32 R23, R34, R35, R35, PT {S1 W- R- B1}    // sentinel pair 1 (drain B1)
    ISETP.EQ.U32.AND P0, PT, R22, RZ, P0                // sticky pair 0 missing
    ISETP.EQ.U32.AND P1, PT, R23, RZ, P1                // sticky pair 1 missing
    PLOP3.LUT P3, PT, P0, P1, PT, 0xfc, 0x0             // any missing?
    @P3 BRA.U.ANY tp2_w13_poll_lnp_bk                   // POPC<=4 tail or FLO backoff
    @!P5 MOV R34, RZ                                    // zero inactive s1
    @!P5 MOV R35, RZ                                    // zero inactive s2
    FADD.FTZ R32, R32, R34                              // s1 sum
    FADD.FTZ R33, R33, R35                              // s2 sum
    SHFL.BFLY PT, R34, R32, 0x10, 0x1f                  // bfly xor 16 (s1)
    SHFL.BFLY PT, R35, R33, 0x10, 0x1f                  // bfly xor 16 (s2)
    FADD.FTZ R32, R32, R34                              // s1 += d16
    FADD.FTZ R33, R33, R35                              // s2 += d16
    SHFL.BFLY PT, R34, R32, 0x8, 0x1f                   // bfly xor 8
    SHFL.BFLY PT, R35, R33, 0x8, 0x1f                   // bfly xor 8
    FADD.FTZ R32, R32, R34                              // s1 += d8
    FADD.FTZ R33, R33, R35                              // s2 += d8
    SHFL.BFLY PT, R34, R32, 0x4, 0x1f                   // bfly xor 4
    SHFL.BFLY PT, R35, R33, 0x4, 0x1f                   // bfly xor 4
    FADD.FTZ R32, R32, R34                              // s1 += d4
    FADD.FTZ R33, R33, R35                              // s2 += d4
    SHFL.BFLY PT, R34, R32, 0x2, 0x1f                   // bfly xor 2
    SHFL.BFLY PT, R35, R33, 0x2, 0x1f                   // bfly xor 2
    FADD.FTZ R32, R32, R34                              // s1 += d2
    FADD.FTZ R33, R33, R35                              // s2 += d2
    SHFL.BFLY PT, R34, R32, 0x1, 0x1f                   // bfly xor 1
    SHFL.BFLY PT, R35, R33, 0x1, 0x1f                   // bfly xor 1
    FADD.FTZ R32, R32, R34                              // full sum1
    FADD.FTZ R33, R33, R35                              // full sum2
    LDCU.64 UR40, c[0x3][0x250]                         // {1/768, 1e-5f}
    FMUL.FTZ R32, R32, UR40                             // mean
    FMUL.FTZ R33, R33, UR40                             // e_x2
    FMUL.FTZ R34, R32, R32                              // mean^2
    FADD.FTZ R33, R33, -R34                             // var
    FMNMX R33, R33, RZ, !PT                             // clamp >= 0
    FADD.FTZ R33, R33, UR41                             // var + eps
    MUFU.RSQ R34, R33                                   // s = rsqrt(var+eps)
    FMUL.FTZ R35, -R32, R34                             // neg_t = -mean*s
    @P4 STS.64 [UR37], R34                              // store {s, neg_t}
    FENCE.VIEW.ASYNC.S                                  // fence STS
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR38], RZ        // wake W8..11 ln_st_ready
    UIADD3 UR31, UPT, UPT, UR31, 0x1, URZ               // ++k
    UISETP.LT.U32.AND UP5, UPT, UR31, 0x2, UPT          // k < 2?
    BRA.U UP5, tp2_w13_ln_loop                          // compute ln2
    // Load cid 4 (mlp1, 1.5 KiB) in parallel with W15 loading cid 3 (r < 48 only!)
    BRA.U !UP6, tp2_w13_next_layer                      // !UP6 skips mlp1
    UIMAD UR32, UR22, 0xc00, UR54                       // act_set + l*0xc00
    UIADD3 UR32, UPT, UPT, UR32, 0x26600, URZ           // mlp_act[l] + 0x600
    UIMAD UR33, UR26, 0x1e00, UR16                      // layer_act base + b*0x1e00
    UIADD3 UR33, UPT, UPT, UR33, 0x3a00, URZ            // &layer_act[b][4]
    UIMAD UR34, UR26, 0x28, UR16                        // act_full base + b*0x28
    UIADD3 UR34, UPT, UPT, UR34, 0x0e8, URZ             // &act_full[b][4]
    IADD3 R24, R20, UR32, RZ {S2 W- R- B0,1,2,3,4,5}    // src_off + lane*16 (drain ghost Bs!)
    ISETP.EQ.U32.AND P0, PT, RZ, RZ, PT                 // sticky P0 = 1
    ISETP.EQ.U32.AND P1, PT, RZ, RZ, PT                 // sticky P1 = 1
    ISETP.EQ.U32.AND P2, PT, RZ, RZ, PT                 // sticky P2 = 1
    tp2_w13_poll_mlp1:
    @P0 LDG.E.128.STRONG.GPU R32, [R24.U32+UR10] {S4 W0 R- B-} // seg0 (sticky!)
    @P1 LDG.E.128.STRONG.GPU R36, [R24.U32+UR10+0x200] {S4 W1 R- B-} // seg1 (sticky!)
    @P2 LDG.E.128.STRONG.GPU R40, [R24.U32+UR10+0x400] {S2 W2 R- B-} // seg2 (sticky!)
    VIMNMX3.U16x2 R22, R32, R33, R34, PT {S2 W- R- B0}  // seg0 min3 (drain B0)
    VIMNMX3.U16x2 R23, R36, R37, R38, PT {S1 W- R- B1}  // seg1 min3 (drain B1)
    VIMNMX3.U16x2 R26, R40, R41, R42, PT {S1 W- R- B2}  // seg2 min3 (drain B2)
    VIMNMX3.U16x2 R22, R22, 0x10001, R35, PT            // seg0 +w3
    VIMNMX3.U16x2 R23, R23, 0x10001, R39, PT            // seg1 +w3
    VIMNMX3.U16x2 R26, R26, 0x10001, R43, PT            // seg2 +w3
    ISETP.NE.U32.AND P0, PT, R22, 0x10001, P0           // sticky seg0 missing
    ISETP.NE.U32.AND P1, PT, R23, 0x10001, P1           // sticky seg1 missing
    ISETP.NE.U32.AND P2, PT, R26, 0x10001, P2           // sticky seg2 missing
    PLOP3.LUT P3, PT, P0, P1, P2, 0xfe, 0x0             // any missing?
    @P3 BRA.U.ANY tp2_w13_poll_mlp1_bk                  // POPC<=4 tail or FLO backoff
    STS.128 [R20+UR33], R32                             // local STS mlp1 seg0
    STS.128 [R20+UR33+0x200], R36                       // local STS mlp1 seg1
    STS.128 [R20+UR33+0x400], R40                       // local STS mlp1 seg2
    FENCE.VIEW.ASYNC.S                                  // fence STS
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR34], RZ        // wake W12 act_full[b][4]
    // Waterfall t_mlp1[l] (mode & 0x8000, rank==0, step==1 -> +0xb00 + l*8)
    ULOP3.LUT UP5, URZ, UR2, 0x8000, URZ, 0xc0, !UPT    // prof?
    UISETP.EQ.U32.AND UP5, UPT, UR25, URZ, UP5          // && rank == 0
    UISETP.EQ.U32.AND UP5, UPT, UR20, 0x1, UP5          // && step == 1
    BRA.U !UP5, tp2_w13_next_layer                      // skip timestamp
    CS2R.32 R26, SR_GLOBALTIMERLO                       // ns timer
    USHF.L.U32 UR35, UR22, 0x3, URZ                     // l * 8 B
    MOV R27, UR35                                       // off
    @P4 STG.E [R27.U32+UR10+0xb00], R26                 // write t_mlp1[l]
    tp2_w13_next_layer:
    UIADD3 UR22, UPT, UPT, UR22, 0x1, URZ               // ++layer
    UISETP.LT.U32.AND UP5, UPT, UR22, UR4, UPT          // layer < 12?
    BRA.U UP5, tp2_w13_layer_loop                       // next layer
    // Final LN stats (ln_idx = 24 -> ln_st_smem[4+par] at +0x7b0, ln_st_lm_rdy[par] at +0x138)
    USHF.R.U32.HI UR27, URZ, 0x1, UR20                  // lap_lm = step >> 1
    USHF.L.U32 UR27, UR27, 0x1f, URZ                    // phase
    ULEA UR30, UR21, UR16, 0x3                          // UR16 + par*8
    MOV R25, UR27                                       // R25 = phase
    tp2_w13_wait_lmfree:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR30+0x158], R25 // wait lm_free_w13[par]
    @!P0 BRA.U.ANY tp2_w13_wait_lmfree                  // spin
    USHF.L.U32 UR36, UR4, 0x1, URZ                      // ln_idx = 24
    UIADD3 UR38, UPT, UPT, UR30, 0x138, URZ             // &ln_st_lm_rdy[par]
    UIADD3 UR37, UPT, UPT, UR30, 0x7b0, URZ             // &ln_st_smem[4+par]
    UIMAD UR39, UR36, 0x200, UR54                       // act_set + 24*0x200
    UIADD3 UR39, UPT, UPT, UR39, 0x100, URZ             // &ln_part[24]
    SHF.L.U32 R26, R17, 0x3, RZ                         // lane * 8 B
    IADD3 R26, R26, UR39, RZ {S2 W- R- B0,1,2,3,4,5}    // ln_part + lane*8 (drain ghost Bs!)
    ISETP.EQ.U32.AND P0, PT, RZ, RZ, PT                 // sticky P0 = 1
    ISETP.EQ.U32.AND P1, PT, RZ, RZ, P5                 // sticky P1 = (lane<16)
    tp2_w13_poll_lnf:
    @P0 LDG.E.64.STRONG.GPU R32, [R26.U32+UR10] {S4 W0 R- B-} // ln_part[0..31]
    @P1 LDG.E.64.STRONG.GPU R34, [R26.U32+UR10+0x100] {S2 W1 R- B-} // ln_part[32..47]
    VIMNMX3.U32 R22, R32, R33, R33, PT {S3 W- R- B0}    // sentinel pair 0 (drain B0)
    VIMNMX3.U32 R23, R34, R35, R35, PT {S1 W- R- B1}    // sentinel pair 1 (drain B1)
    ISETP.EQ.U32.AND P0, PT, R22, RZ, P0                // sticky pair 0 missing
    ISETP.EQ.U32.AND P1, PT, R23, RZ, P1                // sticky pair 1 missing
    PLOP3.LUT P3, PT, P0, P1, PT, 0xfc, 0x0             // any missing?
    @P3 BRA.U.ANY tp2_w13_poll_lnf_bk                   // POPC<=4 tail or FLO backoff
    @!P5 MOV R34, RZ                                    // zero inactive s1
    @!P5 MOV R35, RZ                                    // zero inactive s2
    FADD.FTZ R32, R32, R34                              // s1
    FADD.FTZ R33, R33, R35                              // s2
    SHFL.BFLY PT, R34, R32, 0x10, 0x1f                  // bfly xor 16
    SHFL.BFLY PT, R35, R33, 0x10, 0x1f                  // bfly xor 16
    FADD.FTZ R32, R32, R34                              // s1 += d16
    FADD.FTZ R33, R33, R35                              // s2 += d16
    SHFL.BFLY PT, R34, R32, 0x8, 0x1f                   // bfly xor 8
    SHFL.BFLY PT, R35, R33, 0x8, 0x1f                   // bfly xor 8
    FADD.FTZ R32, R32, R34                              // s1 += d8
    FADD.FTZ R33, R33, R35                              // s2 += d8
    SHFL.BFLY PT, R34, R32, 0x4, 0x1f                   // bfly xor 4
    SHFL.BFLY PT, R35, R33, 0x4, 0x1f                   // bfly xor 4
    FADD.FTZ R32, R32, R34                              // s1 += d4
    FADD.FTZ R33, R33, R35                              // s2 += d4
    SHFL.BFLY PT, R34, R32, 0x2, 0x1f                   // bfly xor 2
    SHFL.BFLY PT, R35, R33, 0x2, 0x1f                   // bfly xor 2
    FADD.FTZ R32, R32, R34                              // s1 += d2
    FADD.FTZ R33, R33, R35                              // s2 += d2
    SHFL.BFLY PT, R34, R32, 0x1, 0x1f                   // bfly xor 1
    SHFL.BFLY PT, R35, R33, 0x1, 0x1f                   // bfly xor 1
    FADD.FTZ R32, R32, R34                              // full sum1
    FADD.FTZ R33, R33, R35                              // full sum2
    LDCU.64 UR40, c[0x3][0x250]                         // {1/768, 1e-5f}
    FMUL.FTZ R32, R32, UR40                             // mean
    FMUL.FTZ R33, R33, UR40                             // e_x2
    FMUL.FTZ R34, R32, R32                              // mean^2
    FADD.FTZ R33, R33, -R34                             // var
    FMNMX R33, R33, RZ, !PT                             // clamp >= 0
    FADD.FTZ R33, R33, UR41                             // var + eps
    MUFU.RSQ R34, R33                                   // s
    FMUL.FTZ R35, -R32, R34                             // neg_t
    @P4 STS.64 [UR37], R34                              // store {s, neg_t}
    FENCE.VIEW.ASYNC.S                                  // fence STS
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR38], RZ        // wake W8..11 ln_st_lm_rdy
    UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ               // ++step
    UISETP.LT.U32.AND UP5, UPT, UR20, UR0, UPT          // step < n_steps?
    BRA.U !UP5, tp2_teardown                            // last step -> teardown
    tp2_w13_wait_step_done:
    @P4 LDG.E.STRONG.GPU R26, [RZ.U32+UR10+0x080]       // poll monotonic step_done (+0x080)
    ISETP.LT.U32.AND P0, PT, R26, UR20, P4              // step_done < next_step?
    VOTEU.ANY UP5, P0                                   // broadcast wait
    BRA.U UP5, tp2_w13_wait_step_done                   // spin until ActSet[next] ready
    BRA.U tp2_w13_step_loop                             // next step

    // =================================================================================================================
    // ENGINE 6: [W8..11] Unified Epilogues, 1-Way Cross-Die AR, Always-12w MHA, Fast LM & Monotonic step_done
    // =================================================================================================================
    tp2_eng_w811:
    ULOP3.LUT UR18, UR17, 0x3, URZ, 0xc0, !UPT          // q = warp & 3
    LOP3.LUT R21, R17, 0x1c, RZ, 0xc0, !PT              // bits [4:2]
    SHF.R.U32.HI R21, RZ, 0x2, R21                      // j = lane >> 2 (0..7)
    LOP3.LUT R20, R17, 0x3, RZ, 0xc0, !PT               // r4 = lane & 3 (0..3)
    ISETP.LT.U32.AND P5, PT, R17, 0x4, PT               // P5 = (lane < 4)
    ISETP.EQ.U32.AND P3, PT, RZ, UR18, P4               // P3 = (q==0 && lane==0)
    UMOV UR20, URZ                                      // d_idx = 0
    UMOV UR21, -0x1                                     // last_ln_key = -1
    UMOV UR22, URZ                                      // cached LN s
    UMOV UR23, URZ                                      // cached LN neg_t
    UMOV UR28, URZ                                      // w011_bar_phase = 0
    UMOV UR30, URZ                                      // w811_bar_phase = 0
    LDCU.64 UR26, c[0x3][0x240]                         // {-inf, tok=0xffffffff}
    BRA.U tp2_tq_dequeue                                // enter task loop

    tp2_w811_dispatch:
    ULOP3.LUT UR53, UR52, 0x1, URZ, 0xc0, !UPT          // step_parity
    UIMAD UR54, UR53, 0x50000, URZ                      // parity * 0x50000
    UIADD3 UR54, UPT, UPT, UR54, 0x1000, URZ            // UR54 = act_set_off
    UISETP.EQ.U32.AND UP0, UPT, UR47, 0x1, UPT          // KIND_ATTN?
    BRA.U UP0, tp2_mha_12w                              // ALWAYS-12w stride-48 MHA
    UISETP.GE.U32.AND UP0, UPT, UR47, 0x6, UPT          // SE / DONE?
    BRA.U UP0, tp2_w811_step_end                        // step end / argmax / embed
    UISETP.EQ.U32.AND UP2, UPT, UR47, 0x2, UPT          // KIND_O
    UISETP.EQ.U32.AND UP3, UPT, UR47, 0x4, UPT          // KIND_DOWN
    UPLOP3.LUT UP0, UPT, UP2, UP3, UPT, 0xfc, 0x0       // is_res (O || DOWN)
    UISETP.EQ.U32.AND UP4, UPT, UR47, 0x3, UPT          // KIND_FC
    UISETP.EQ.U32.AND UP5, UPT, UR47, 0x5, UPT          // KIND_LM
    @UP5 UMOV UR31, UR50                                // LM tiles remaining
    UIMAD UR33, UR49, 0x10, URZ                         // tile * 16
    ULEA UR33, UR18, UR33, 0x2                          // out_row_base = t*16 + q*4
    LDCU.64 UR38, c[0x0][0x3b0]                       // aux base ptr
    UMOV UR34, URZ                                      // tmp = 0 (is_res)
    @!UP0 UMOV UR34, 0x1                                // tmp = 1 (!is_res)
    ISETP.NE.U32.AND P6, PT, RZ, UR34, P5               // P6 = (!is_res && lane<4)
    BRA.U UP0, tp2_w811_res_prefetch                    // O/DOWN prefetch + part_off R26!
    UMOV UR34, 0x474                                    // aux_offs[13] = qkv_cgb_d0
    @UP4 UMOV UR34, 0x47c                               // aux_offs[15] = fc_cgb_d0
    @UP5 UMOV UR34, 0x484                               // aux_offs[17] = lm_cgb_d0
    ULEA UR34, UR24, UR34, 0x2                          // + side*4 B
    UIADD3 UR34, UPT, UPT, UR16, UR34, URZ              // SMEM addr
    LDS R68, [UR34]                                     // cgb_base off
    UMOV UR35, 0x2400                                   // QKV cgb stride = 1152*8 B
    @UP4 UMOV UR35, 0x3000                              // FC cgb stride = 1536*8 B
    @UP5 UMOV UR35, URZ                                 // LM cgb stride = 0
    UIMAD UR35, UR48, UR35, URZ                         // layer * stride
    R2UR UR34, R68                                      // cgb_base -> UR34
    UIADD3 UR35, UPT, UPT, UR34, UR35, URZ              // cgb_base + layer*stride
    UIMAD.WIDE.U32 UR38, UR35, 0x1, UR38                // UR38:39 = cgb layer ptr
    BRA.U UP5, tp2_w811_lm_fast                         // LM -> 1-op argmax fast loop!

    tp2_w811_drain_tmem:
    IADD3 R24, R20, UR33, RZ                            // out_row = base + r4
    SHF.L.U32 R66, R24, 0x3, RZ                         // out_row * 8 B
    IADD3 R68, P0, PT, R66, UR38, RZ                    // cgb ptr lo
    IADD3.X R69, PT, PT, RZ, UR39, RZ, P0, !PT          // cgb ptr hi
    @P6 LDG.E.64 R70, desc[UR42][R68.64] {S1 W5 R2 B-} // cgb on W5
    ULOP3.LUT UR40, UR20, 0x1, URZ, 0xc0, !UPT          // d_slot
    ULEA UR56, UR40, UR16, 0x3                          // UR16 + d_slot*8
    USHF.R.U32.HI UR57, URZ, 0x1, UR20                  // d_lap
    ULEA UR40, UR40, 0x60, 0x4                          // d_col = 96 + d_slot*16
    USHF.L.U32 UR57, UR57, 0x1f, URZ                    // d_full phase
    MOV R23, UR57                                       // R23 = phase
    tp2_w811_wait_df:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR56+0x20], R23 {S2 W0 R1 B-} // wait d_full
    @!P0 BRA.U.ANY tp2_w811_wait_df {S5 W- R- B0}     // spin
    LDTM.x8 R32, tmem[UR40] {S1 W0 R- B-}             // drain 8 FP32 cols
    UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ               // ++d_idx
    LOP3.LUT P0, RZ, R21, 0x1, RZ, 0xc0, !PT            // j & 1
    LOP3.LUT P1, RZ, R21, 0x2, RZ, 0xc0, !PT            // j & 2
    LOP3.LUT P2, RZ, R21, 0x4, RZ, 0xc0, !PT            // j & 4
    FSEL R32, R32, R33, !P0 {S1 W- R- B0}             // mux (0,1)
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR56+0x30], RZ {S1 W- R1 B-} // free d_empty early
    FSEL R34, R34, R35, !P0                             // mux (2,3)
    FSEL R37, R36, R37, !P0                             // mux (4,5)
    FSEL R39, R38, R39, !P0                             // mux (6,7)
    FSEL R32, R37, R32, P2                              // mux lo
    FSEL R35, R39, R34, P2                              // mux hi
    FSEL R32, R32, R35, !P1                             // diagonal d[lane,j]
    SHFL.BFLY PT, R33, R32, 0x4, 0x1f                   // xor 4
    USHF.L.U32 UR40, UR48, 0x1, URZ                     // ln_idx = 2*l
    @UP4 UIADD3 UR40, UPT, UPT, UR40, 0x1, URZ          // FC: 2*l + 1
    FADD.FTZ R32, R32, R33                              // sum d=4
    SHFL.BFLY PT, R33, R32, 0x8, 0x1f                   // xor 8
    ULEA UR56, UR52, UR40, 0x8                          // ln_key = (step<<8)|ln_idx
    UISETP.NE.U32.AND UP6, UPT, UR56, UR21, !UP0        // cache miss?
    FADD.FTZ R32, R32, R33                              // sum d=8
    SHFL.BFLY PT, R33, R32, 0x10, 0x1f                  // xor 16
    FADD.FTZ R32, R32, R33                              // full dot (lanes 0..3)
    BRA.U UP0, tp2_epi_res_common                       // O/DOWN -> 1-way AR + LN
    BRA.U UP6, tp2_w811_fetch_ln_st_cold                // fetch LN {s, neg_t}
    tp2_w811_apply_ln_st:
    @P5 FMUL.FTZ R32, R32, UR22                         // dot * s
    @P5 FFMA.FTZ R32, R70, UR23, R32 {S4 W- R- B5}    // + c_gamma * neg_t (wait B5!)
    @P5 FADD.FTZ R32, R32, R71                          // + c_beta
    UISETP.EQ.U32.AND UP1, UPT, UR47, URZ, UPT          // KIND_QKV?
    BRA.U UP1, tp2_epi_qkv                              // QKV epilogue
    BRA.U tp2_epi_fc                                    // FC epilogue

    // ---- W8..11 Stall-Surgic LM Fast Loop (1-op argmax, hoisted addr, cold logit write!) ----
    tp2_w811_lm_fast:
    IADD3 R24, R20, UR33, RZ                            // out_row = base + r4
    SHF.L.U32 R66, R24, 0x3, RZ                         // out_row * 8 B
    IADD3 R68, P0, PT, R66, UR38, RZ                    // tile-0 cgb ptr lo
    IADD3.X R69, PT, PT, RZ, UR39, RZ, P0, !PT          // tile-0 cgb ptr hi
    @P5 LDG.E.64 R70, desc[UR42][R68.64] {S1 W5 R2 B-} // prefetch tile-0 cgb (W5)
    USHF.L.U32 UR36, UR6, 0x7, URZ                      // cgb stride = die_sms * 128 B
    USHF.L.U32 UR37, UR6, 0x4, URZ                      // row stride = die_sms * 16
    UIMAD UR35, UR24, 0x6230, URZ                       // side * 25,136
    UIADD3 UR40, UPT, UPT, UR0, -0x1, URZ               // n_steps - 1
    UISETP.EQ.U32.AND UP2, UPT, UR52, UR40, UPT         // UP2 = is_last_step
    LDCU.64 UR46, c[0x0][0x3d8]                    // logits_out ptr
    USHF.L.U32 UR40, UR4, 0x1, URZ                      // ln_idx = 24
    ULEA UR21, UR52, UR40, 0x8                          // cache ln_key
    ULOP3.LUT UR40, UR52, 0x1, URZ, 0xc0, !UPT          // par = step & 1
    UIADD3 UR41, UPT, UPT, UR40, 0x4, URZ               // slot = 4 + par
    ULEA UR41, UR41, UR16, 0x3                          // UR16 + slot*8
    USHF.R.U32.HI UR40, URZ, 0x1, UR52                  // lap = step >> 1
    USHF.L.U32 UR40, UR40, 0x1f, URZ                    // ln_st phase
    MOV R25, UR40                                       // R25 = phase
    tp2_w811_lm_wait_ln:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR41+0x118], R25 {S2 W0 R1 B-} // wait ln_st_lm_rdy
    @!P0 BRA.U.ANY tp2_w811_lm_wait_ln {S5 W- R- B0}  // spin
    LDS.64 R34, [UR41+0x790] {S2 W0 R- B-}            // load {s, neg_t}
    R2UR UR22, R34 {S1 W- R- B0}                      // cache s
    R2UR UR23, R35                                      // cache neg_t
    MOV R64, UR26                                       // running best_val (-inf)
    MOV R65, UR27                                       // running best_tok (0xffffffff)
    tp2_w811_lm_loop:
    ULOP3.LUT UR40, UR20, 0x1, URZ, 0xc0, !UPT          // d_slot
    USHF.R.U32.HI UR57, URZ, 0x1, UR20                  // d_lap
    ULEA UR56, UR40, UR16, 0x3                          // UR16 + d_slot*8
    ULEA UR40, UR40, 0x60, 0x4                          // d_col = 96 + d_slot*16
    USHF.L.U32 UR57, UR57, 0x1f, URZ                    // d_full phase
    MOV R23, UR57                                       // R23 = phase
    tp2_w811_lm_wait_df:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR56+0x20], R23 {S2 W0 R1 B-} // wait d_full
    @!P0 BRA.U.ANY tp2_w811_lm_wait_df {S5 W- R- B0}  // spin
    LDTM.x8 R32, tmem[UR40] {S1 W0 R- B-}             // drain 8 FP32 cols
    UIADD3 UR20, UPT, UPT, UR20, 0x1, URZ               // ++d_idx
    IADD3 R25, R24, UR35, RZ                            // global vocab id (hidden!)
    UIADD3 UR31, UPT, UPT, UR31, -0x1, URZ              // --LM tiles (hidden!)
    LOP3.LUT P0, RZ, R21, 0x1, RZ, 0xc0, !PT            // j & 1
    LOP3.LUT P1, RZ, R21, 0x2, RZ, 0xc0, !PT            // j & 2
    LOP3.LUT P2, RZ, R21, 0x4, RZ, 0xc0, !PT            // j & 4
    ISETP.LT.U32.AND P6, PT, R25, 0xc451, P5            // valid tok < 50257 && lane<4
    FSEL R32, R32, R33, !P0 {S1 W- R- B0}             // mux (0,1)
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR56+0x30], RZ {S1 W- R1 B-} // free d_empty early
    FSEL R34, R34, R35, !P0                             // mux (2,3)
    FSEL R37, R36, R37, !P0                             // mux (4,5)
    FSEL R39, R38, R39, !P0                             // mux (6,7)
    FSEL R32, R37, R32, P2                              // mux lo
    FSEL R35, R39, R34, P2                              // mux hi
    FSEL R32, R32, R35, !P1                             // diagonal d[lane,j]
    UISETP.NE.U32.AND UP1, UPT, UR31, URZ, UPT          // more tiles? (hidden!)
    SHFL.BFLY PT, R33, R32, 0x4, 0x1f                   // xor 4
    ISETP.NE.U32.AND P1, PT, RZ, UR31, P5               // more && lane<4 (hidden!)
    FADD.FTZ R32, R32, R33                              // sum d=4
    SHFL.BFLY PT, R33, R32, 0x8, 0x1f                   // xor 8
    IADD3 R68, P0, PT, R68, UR36, RZ                    // next cgb lo (hidden!)
    IADD3.X R69, PT, PT, R69, RZ, RZ, P0, !PT           // next cgb hi (hidden!)
    FADD.FTZ R32, R32, R33                              // sum d=8
    SHFL.BFLY PT, R33, R32, 0x10, 0x1f                  // xor 16
    FADD.FTZ R32, R32, R33                              // full dot (lanes 0..3)
    @P5 FMUL.FTZ R32, R32, UR22                         // dot * s
    @P5 FFMA.FTZ R32, R70, UR23, R32 {S4 W- R- B5}    // + c_gamma * neg_t (wait B5!)
    @P5 FADD.FTZ R32, R32, R71                          // + c_beta
    @P1 LDG.E.64 R70, desc[UR42][R68.64] {S1 W5 R2 B-} // prefetch next cgb (W5)
    // 1-op argmax (tok strictly increases by S*16 every iter -> GT tie-break is bit-exact!)
    FSETP.GT.FTZ.AND P2, PT, R32, R64, P6               // valid && val > best?
    FSEL R64, R32, R64, P2                              // new best_val
    SEL  R65, R25, R65, P2                              // new best_tok
    BRA.U UP2, tp2_epi_lm_wr_cold                       // not-taken 98% -> 0 stall!
    tp2_epi_lm_after_wr:
    IADD3 R24, R24, UR37, RZ                            // out_row += S*16
    BRA.U UP1, tp2_w811_lm_loop                         // next LM tile
    SHFL.BFLY PT, R34, R64, 0x2, 0x1f                   // bfly xor 2 (val)
    SHFL.BFLY PT, R35, R65, 0x2, 0x1f                   // bfly xor 2 (tok)
    ISETP.LT.U32.AND P2, PT, R35, R65, PT               // tie
    FSETP.EQ.FTZ.AND P2, PT, R34, R64, P2               // eq
    FSETP.GT.FTZ.OR  P2, PT, R34, R64, P2               // gt
    FSEL R64, R34, R64, P2                              // best_val
    SEL  R65, R35, R65, P2                              // best_tok
    SHFL.BFLY PT, R34, R64, 0x1, 0x1f                   // bfly xor 1 (val)
    SHFL.BFLY PT, R35, R65, 0x1, 0x1f                   // bfly xor 1 (tok)
    ISETP.LT.U32.AND P2, PT, R35, R65, PT               // tie
    FSETP.EQ.FTZ.AND P2, PT, R34, R64, P2               // eq
    FSETP.GT.FTZ.OR  P2, PT, R34, R64, P2               // gt
    FSEL R64, R34, R64, P2                              // best_val
    SEL  R65, R35, R65, P2                              // best_tok
    @P4 R2UR UR26, R64                                  // persist best_val
    @P4 R2UR UR27, R65                                  // persist best_tok
    BRA.U tp2_tq_dequeue                                // next TaskDesc

    tp2_w811_fetch_ln_st_cold:
    UMOV UR21, UR56                                     // cache ln_key
    UIMAD UR35, UR52, UR4, UR48                         // epoch = step*12 + l
    ULOP3.LUT UR36, UR35, 0x1, URZ, 0xc0, !UPT          // b = epoch & 1
    USHF.L.U32 UR36, UR36, 0x1, URZ                     // ln_slot = b*2
    @UP4 UIADD3 UR36, UPT, UPT, UR36, 0x1, URZ          // FC: b*2 + 1
    USHF.R.U32.HI UR37, URZ, 0x1, UR35                  // lap = epoch >> 1
    USHF.L.U32 UR37, UR37, 0x1f, URZ                    // phase
    MOV R25, UR37                                       // R25 = phase
    ULEA UR36, UR36, UR16, 0x3                          // UR16 + slot*8
    tp2_w811_wait_ln_st:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR36+0x118], R25 {S2 W0 R1 B-} // wait W13 ln_st_ready
    @!P0 BRA.U.ANY tp2_w811_wait_ln_st {S5 W- R- B0}  // spin
    LDS.64 R34, [UR36+0x790] {S2 W0 R- B-}            // load {s, neg_t}
    R2UR UR22, R34 {S1 W- R- B0}                      // cache s
    R2UR UR23, R35                                      // cache neg_t
    BRA.U tp2_w811_apply_ln_st                          // apply deferred LN

    // ---- QKV Epilogue (per-die segment-major [Q,K,V], stride 0x0a00) ----
    tp2_epi_qkv:
    SHFL.DOWN PT, R33, R32, 0x1, 0x1f                   // row1
    F2FP.BF16.F32.PACK_AB R36, R33, R32                 // pack [0:1]
    HSET2.BF16_V2.EQ.AND R23, R36, RZ.H0_H0, PT         // +0.0 check
    LOP3.LUT R36, R36, 0x80008000, R23, 0xf8, !PT       // canon -> -0.0
    SHFL.DOWN PT, R37, R36, 0x2, 0x1f                   // [2:3]
    UIMAD UR35, UR48, 0x0a00, UR54                      // act_set + l*0x0a00
    UIADD3 UR35, UPT, UPT, UR35, 0x12000, URZ           // qkv_out[l]
    USHF.L.U32 UR36, UR33, 0x1, URZ                     // row_base * 2 B
    UIADD3 UR35, UPT, UPT, UR35, UR36, URZ              // dst off
    MOV R30, UR35                                       // R30 = off
    @P4 STG.E.64.STRONG.GPU [R30.U32+UR10], R36         // store 4 BF16
    BRA.U tp2_tq_dequeue                                // next TaskDesc

    // ---- FC Epilogue (gelu_new -> mlp_act[l] +0x26000, stride 0x0c00) ----
    tp2_epi_fc:
    LDCU.64 UR36, c[0x3][0x248]                         // {sqrt(2/pi), 0.044715f}
    FMUL.FTZ R34, R32, R32                              // x^2
    FMUL.FTZ R34, R34, R32                              // x^3
    FFMA.FTZ R34, R34, UR37, R32                        // x + c*x^3
    FMUL.FTZ R34, R34, UR36                             // inner
    MUFU.TANH R34, R34                                  // tanh
    FADD.FTZ R34, R34, 1.0                              // 1 + tanh
    FMUL.FTZ R34, R34, R32                              // x*(1+tanh)
    FMUL.FTZ R32, R34, 0.5                              // gelu_new
    SHFL.DOWN PT, R33, R32, 0x1, 0x1f                   // row1
    F2FP.BF16.F32.PACK_AB R36, R33, R32                 // pack [0:1]
    HSET2.BF16_V2.EQ.AND R23, R36, RZ.H0_H0, PT         // +0.0 check
    LOP3.LUT R36, R36, 0x80008000, R23, 0xf8, !PT       // canon -> -0.0
    SHFL.DOWN PT, R37, R36, 0x2, 0x1f                   // [2:3]
    UIMAD UR35, UR48, 0x0c00, UR54                      // act_set + l*0x0c00
    UIADD3 UR35, UPT, UPT, UR35, 0x26000, URZ           // mlp_act[l]
    USHF.L.U32 UR36, UR33, 0x1, URZ                     // row_base * 2 B
    UIADD3 UR35, UPT, UPT, UR35, UR36, URZ              // dst off
    MOV R28, UR35                                       // R28 = off
    @P4 STG.E.64.STRONG.GPU [R28.U32+UR10], R36         // store 4 BF16
    BRA.U tp2_tq_dequeue                                // next TaskDesc

    // ---- O / DOWN Epilogue: 1-Way Cross-Die AR (pre-SHFL canon, hoisted R26 & AR-hidden SMEM addrs!) ----
    tp2_epi_res_common:
    FADD.FTZ.RM R32, R32, -0.0                          // canon +0.0f -> -0.0f BEFORE SHFL!
    SHFL.DOWN PT, R33, R32, 0x1, 0x1f                   // row1
    SHFL.DOWN PT, R34, R32, 0x2, 0x1f                   // row2
    SHFL.DOWN PT, R35, R32, 0x3, 0x1f                   // row3
    @P4 STG.E.128.STRONG.GPU [R26.U32+UR8], R32 {S1 W- R2 B-} // send partial -> peer FIRST!
    @P4 LDG.E.128.STRONG.GPU R56, [R26.U32+UR10] {S1 W0 R- B-} // fire peer poll (R56..59!)
    // OVERLAPPED w/ 390ns AR RTT: hoist h_scaled/h_local/ln_part addrs + unpack bias/gamma + wait h_prev!
    UIMAD UR40, UR35, 0x800, UR54                       // act_set + h_dst*0x800
    UIADD3 UR40, UPT, UPT, UR40, 0x05000, URZ           // h_scaled[h_dst]
    UIADD3 UR40, UPT, UPT, UR40, UR36, URZ              // + row*2 B
    MOV R28, UR40                                       // R28 = h_scaled off (hidden!)
    UIMAD UR36, UR35, 0x200, UR54                       // act_set + h_dst*0x200
    UIADD3 UR36, UPT, UPT, UR36, 0x100, URZ             // ln_part[h_dst]
    ULEA UR36, UR49, UR36, 0x3                          // + tile * 8 B
    MOV R24, UR36                                       // R24 = ln_part global off (hidden!)
    ULEA UR40, UR18, UR16, 0x4                          // UR40 = &h_local[q] (hidden!)
    ULEA UR36, UR18, UR16, 0x3                          // UR36 = &w811_red[q] (hidden!)
    @P5 SHF.L.U32 R30, R17, 0x3, RZ                     // R30 = lane * 8 B (hidden!)
    BRA.U !UP1, tp2_epi_hprev_ready                     // h_local in R40..43 (B3)
    BRA.U tp2_epi_chk_hprev                             // check prefetched h_buf[0]
    tp2_epi_poll_hprev:
    @P4 LDG.E.128.STRONG.GPU R40, [R27.U32+UR10] {S2 W3 R- B-} // retry h_buf[0]
    tp2_epi_chk_hprev:
    VIMNMX3.U32 R25, R40, R41, R42, PT {S4 W- R- B3}  // min3 (wait B3)
    VIMNMX3.U32 R25, R25, R43, R25, PT                  // fold w3
    ISETP.EQ.U32.AND P0, PT, R25, RZ, P4                // unwritten?
    @P0 BRA.U.ANY tp2_epi_poll_hprev                    // spin
    tp2_epi_hprev_ready:
    SHF.L.U32 R60, R44, 0x10, RZ {S2 W- R- B4}        // bias[0] (wait B4)
    LOP3.LUT  R61, R44, 0xffff0000, RZ, 0xc0, !PT       // bias[1]
    SHF.L.U32 R62, R45, 0x10, RZ                        // bias[2]
    LOP3.LUT  R63, R45, 0xffff0000, RZ, 0xc0, !PT       // bias[3]
    SHF.L.U32 R64, R46, 0x10, RZ {S2 W- R- B5}        // gamma[0] (wait B5)
    LOP3.LUT  R65, R46, 0xffff0000, RZ, 0xc0, !PT       // gamma[1]
    SHF.L.U32 R66, R47, 0x10, RZ                        // gamma[2]
    LOP3.LUT  R67, R47, 0xffff0000, RZ, 0xc0, !PT       // gamma[3]
    @P4 FADD2.FTZ R32, R32.F32x2.HI_LO, R40.F32x2.HI_LO {S2 W- R- B3} // own + h_prev[0:1]
    @P4 FADD2.FTZ R34, R34.F32x2.HI_LO, R42.F32x2.HI_LO // own + h_prev[2:3]
    @P4 FADD2.FTZ R32, R32.F32x2.HI_LO, R60.F32x2.HI_LO // + bias[0:1]
    @P4 FADD2.FTZ R34, R34.F32x2.HI_LO, R62.F32x2.HI_LO // + bias[2:3]
    BRA.U tp2_epi_chk_peer                              // check first peer poll
    tp2_epi_poll_peer_part:
    @P4 LDG.E.128.STRONG.GPU R56, [R26.U32+UR10] {S2 W0 R- B-} // retry peer poll
    tp2_epi_chk_peer:
    @P4 VIMNMX3.U32 R25, R56, R57, R58, PT {S4 W- R- B0} // min3 (wait B0)
    @P4 VIMNMX3.U32 R25, R25, R59, R25, PT              // fold w3
    ISETP.EQ.U32.AND P0, PT, R25, RZ, P4                // any +0.0f?
    @P0 BRA.U.ANY tp2_epi_poll_peer_part                // spin
    @P4 FADD2.FTZ R32, R32.F32x2.HI_LO, R56.F32x2.HI_LO // h_new[0:1]
    @P4 FADD2.FTZ R34, R34.F32x2.HI_LO, R58.F32x2.HI_LO // h_new[2:3]
    @P4 FMUL2.FTZ R54, R32.F32x2.HI_LO, R64.F32x2.HI_LO // hs[0:1]
    @P4 FMUL2.FTZ R56, R34.F32x2.HI_LO, R66.F32x2.HI_LO // hs[2:3]
    F2FP.BF16.F32.PACK_AB R48, R55, R54                 // pack [0:1]
    F2FP.BF16.F32.PACK_AB R49, R57, R56                 // pack [2:3]
    HSET2.BF16_V2.EQ.AND R25, R48, RZ.H0_H0, PT         // +0.0 check [0:1]
    HSET2.BF16_V2.EQ.AND R26, R49, RZ.H0_H0, PT         // +0.0 check [2:3]
    LOP3.LUT R48, R48, 0x80008000, R25, 0xf8, !PT       // canon [0:1]
    LOP3.LUT R49, R49, 0x80008000, R26, 0xf8, !PT       // canon [2:3]
    @P4 STG.E.64.STRONG.GPU [R28.U32+UR10], R48         // write h_scaled FIRST!
    @P4 STS.128 [UR40+0x680], R32                       // save h_local[q] (addr hoisted!)
    @P4 FADD.FTZ R36, R32, R33                          // s1 lo
    @P4 FADD.FTZ R38, R34, R35                          // s1 hi
    @P4 FADD.FTZ R36, R36, R38                          // s1
    @P4 FMUL.FTZ R37, R32, R32                          // s2
    @P4 FFMA.FTZ R37, R33, R33, R37                     // + h1^2
    @P4 FFMA.FTZ R37, R34, R34, R37                     // + h2^2
    @P4 FFMA.FTZ R37, R35, R35, R37                     // + h3^2
    @P4 STS.64 [UR36+0x7d0], R36                        // save {s1, s2} (addr hoisted!)
    MOV R25, UR30                                       // phase (hidden!)
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x080], RZ  // arrive w811_bar
    tp2_epi_res_bar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x080], R25 // wait 4 warps
    @!P0 BRA.U.ANY tp2_epi_res_bar                      // spin
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT   // flip w811_bar_phase
    UISETP.EQ.U32.AND UP2, UPT, UR18, URZ, UPT          // q == 0?
    BRA.U !UP2, tp2_tq_dequeue                          // W9..11 done!
    @P5 LDS.64 R36, [R30+UR16+0x7d0]                    // load {s1, s2} (R30 hoisted!)
    SHFL.BFLY PT, R38, R36, 0x2, 0x1f                   // s1 xor 2
    SHFL.BFLY PT, R39, R37, 0x2, 0x1f                   // s2 xor 2
    FADD.FTZ R36, R36, R38                              // s1 += d2
    FADD.FTZ R37, R37, R39                              // s2 += d2
    SHFL.BFLY PT, R38, R36, 0x1, 0x1f                   // s1 xor 1
    SHFL.BFLY PT, R39, R37, 0x1, 0x1f                   // s2 xor 1
    FADD.FTZ R36, R36, R38                              // s1 += d1
    FADD.FTZ R37, R37, R39                              // s2 += d1
    @P4 FADD2.FTZ.RM R36, R36.F32x2.HI_LO, -0.0         // canon +0.0f -> -0.0f
    @P4 STG.E.64.STRONG.GPU [R24.U32+UR10], R36         // write ln_part (R24 hoisted!)
    BRA.U tp2_tq_dequeue                                // next TaskDesc

    tp2_w811_res_prefetch:
    UMOV UR36, 0x464                                    // aux_offs[9] = down_b
    @UP2 UMOV UR36, 0x45c                               // O: aux_offs[7] = o_b
    UIADD3 UR36, UPT, UPT, UR16, UR36, URZ              // SMEM addr
    LDS R28, [UR36]                                     // bias base
    LDS R29, [UR16+0x470]                               // ln_w_all base
    USHF.L.U32 UR34, UR48, 0x1, URZ                     // h_prev_idx = 2*l (O)
    @UP3 UIADD3 UR34, UPT, UPT, UR34, 0x1, URZ          // DOWN: 2*l + 1
    UIADD3 UR35, UPT, UPT, UR34, 0x1, URZ               // h_dst_idx = h_prev + 1
    USHF.L.U32 UR36, UR33, 0x1, URZ                     // row * 2 B
    USHF.L.U32 UR37, UR33, 0x2, URZ                     // row * 4 B
    UIMAD UR40, UR48, 0x600, UR36                       // l*0x600 + row*2
    IADD3 R28, R28, UR40, RZ                            // bias off
    USHF.L.U32 UR40, UR48, 0x1, URZ                     // 2*l
    @UP2 UIADD3 UR40, UPT, UPT, UR40, 0x1, URZ          // O: 2*l + 1 (ln_2_w)
    @UP3 UIADD3 UR40, UPT, UPT, UR40, 0x2, URZ          // DOWN: 2*l + 2
    UIMAD UR40, UR40, 0x600, UR36                       // gamma off
    IADD3 R29, R29, UR40, RZ                            // gamma off
    // Hoist R26 = part_off BEFORE LDTM!
    UIMAD UR40, UR48, 0x0c00, UR54                      // act_set + l*0x0c00
    @UP2 UIADD3 UR40, UPT, UPT, UR40, 0x1a000, URZ      // o_part[l]
    @UP3 UIADD3 UR40, UPT, UPT, UR40, 0x2f000, URZ      // down_part[l]
    UIADD3 UR40, UPT, UPT, UR40, UR37, URZ              // + row*4 B
    MOV R26, UR40                                       // R26 = part_off (hoisted!)
    @P4 LDG.E.64 R44, [R28.U32+UR38] {S1 W4 R- B-}    // prefetch bias (W4)
    @P4 LDG.E.64 R46, [R29.U32+UR38] {S1 W5 R- B-}    // prefetch gamma (W5)
    UISETP.EQ.U32.AND UP1, UPT, UR48, URZ, UP2          // L0 O?
    BRA.U UP1, tp2_w811_pref_ext_hprev                  // read global h_buf[0]
    ULEA UR40, UR18, UR16, 0x4                          // UR16 + q*16
    @P4 LDS.128 R40, [UR40+0x680] {S1 W3 R- B-}       // internal h_local[q] (W3)
    BRA.U tp2_w811_drain_tmem                           // drain TMEM
    tp2_w811_pref_ext_hprev:
    UIADD3 UR40, UPT, UPT, UR54, 0x04000, URZ           // h_buf[0]
    UIADD3 UR40, UPT, UPT, UR40, UR37, URZ              // + row*4 B
    MOV R27, UR40                                       // off
    @P4 LDG.E.128.STRONG.GPU R40, [R27.U32+UR10] {S1 W3 R- B-} // prefetch h_buf[0] (W3)
    BRA.U tp2_w811_drain_tmem                           // drain TMEM

    // -----------------------------------------------------------------------------------------------------------------
    // ALWAYS-12w STRIDE-48 SPLIT-K MHA (1-tok & 2-tok fast paths, unrolled Phase C merge, direct K/V_cur!)
    // -----------------------------------------------------------------------------------------------------------------
    tp2_mha_12w:
    UMOV UR58, UR50                                     // sp (0..n_splits-1)
    UMOV UR59, UR51                                     // n_splits (1..6)
    LDCU UR35, c[0x0][0x3f4]                          // base pos
    UIADD3 UR35, UPT, UPT, UR35, UR52, URZ              // cur_pos = pos + step
    UISETP.LT.U32.AND UP6, UPT, UR17, 0x8, UPT          // W0..7 helper?
    UISETP.EQ.U32.AND UP4, UPT, UR18, 0x3, !UP6         // W11?
    UISETP.EQ.U32.AND UP4, UPT, UR58, URZ, UP4          // && sp == 0 (direct K/V_cur!)
    SHF.R.U32.HI R22, RZ, 0x3, R17                      // sub = lane >> 3 (0..3)
    LOP3.LUT R23, R17, 0x7, RZ, 0xc0, !PT               // col = lane & 7
    SHF.L.U32 R24, R23, 0x4, RZ                         // col_byte = col * 16 B
    UMOV UR39, UR18                                     // w_idx = q (0..3)
    @UP6 UIADD3 UR39, UPT, UPT, UR17, 0x4, URZ          // W0..7: w_idx = warp + 4 (4..11)
    UIMAD UR34, UR59, 0xc0, URZ                         // tok_stride = n_splits * 192
    UIMAD UR36, UR59, 0x6000, URZ                       // byte_stride = n_splits * 0x6000
    UIMAD UR37, UR58, 0xc0, URZ                         // sp * 192
    ULEA UR37, UR39, UR37, 0x2                          // + w_idx * 4 (0..47 across 12 warps!)
    IADD3 R26, R22, UR37, RZ                            // t0 (stride 48!)
    UIMAD UR37, UR48, 0x6, UR49                         // head_idx = l*6 + hd
    USHF.L.U32 UR37, UR37, 0x1, URZ                     // * 2 (K, V)
    UIMAD UR37, UR37, UR3, URZ                          // * max_ctx
    USHF.L.U32 UR37, UR37, 0x7, URZ                     // * 128 B
    UIADD3.64 UR56, UPT, UPT, UR10, 0xa1000, URZ        // act_own + KV_OFFSET
    UISETP.LT.U32.AND UP0, UPT, UR35, 0x80, UPT         // cur_pos < 128?
    USEL UR46, UR42, UR44, UP0                          // L2 policy lo
    USEL UR47, UR43, UR45, UP0                          // L2 policy hi
    USHF.L.U32 UR38, UR3, 0x7, URZ                      // V plane stride
    SHF.L.U32 R25, R26, 0x7, RZ                         // t0 * 128 B
    IADD3 R25, R25, R24, RZ                             // + col*16 B
    IADD3 R25, R25, UR37, RZ                            // + head base
    IADD3 R50, P0, PT, R25, UR56, RZ                    // K_ptr lo
    IADD3.X R51, PT, PT, RZ, UR57, RZ, P0, !PT          // K_ptr hi
    IADD3 R52, P0, PT, R50, UR38, RZ                    // V_ptr lo
    IADD3.X R53, PT, PT, R51, RZ, RZ, P0, !PT           // V_ptr hi
    ISETP.LT.U32.AND P0, PT, R26, UR35, PT              // t0 < cur_pos
    IADD3 R25, R26, 0x30, RZ                            // t1 = t0 + 48
    ISETP.LT.U32.AND P1, PT, R25, UR35, PT              // t1 < cur_pos
    IADD3 R25, R26, 0x60, RZ                            // t2 = t0 + 96
    ISETP.LT.U32.AND P2, PT, R25, UR35, PT              // t2 < cur_pos
    IADD3 R25, R26, 0x90, RZ                            // t3 = t0 + 144
    ISETP.LT.U32.AND P6, PT, R25, UR35, PT              // t3 < cur_pos
    VOTEU.ANY UP0, P0                                   // any lane active?
    BRA.U !UP0, tp2_mha_pre_q                           // empty prefix
    @P0 LDG.E.128 R56, desc[UR46][R50.64] {S2 W1 R- B-} // K[t0] (W1)
    @P1 LDG.E.128 R60, desc[UR46][R50.64+0x1800] {S2 W1 R- B-} // K[t1] (+48*128B)
    @P2 LDG.E.128 R64, desc[UR46][R50.64+0x3000] {S2 W2 R- B-} // K[t2] (+96*128B)
    @P6 LDG.E.128 R68, desc[UR46][R50.64+0x4800] {S2 W2 R- B-} // K[t3] (+144*128B)
    @P0 LDG.E.128 R80, desc[UR46][R52.64] {S2 W4 R- B-} // V[t0] (W4)
    @P1 LDG.E.128 R84, desc[UR46][R52.64+0x1800] {S2 W4 R- B-} // V[t1]
    @P2 LDG.E.128 R88, desc[UR46][R52.64+0x3000] {S2 W5 R- B-} // V[t2]
    @P6 LDG.E.128 R92, desc[UR46][R52.64+0x4800] {S1 W5 R- B-} // V[t3]
    tp2_mha_pre_q:
    UIMAD UR37, UR48, 0x0a00, UR54                      // act_set + l*0x0a00
    UIADD3 UR37, UPT, UPT, UR37, 0x12000, URZ           // qkv_out[l] Q
    ULEA UR37, UR49, UR37, 0x7                          // + hd * 128 B
    IADD3 R25, R24, UR37, RZ                            // Q[hd] + col_byte
    ISETP.EQ.U32.AND P3, PT, RZ, RZ, PT                 // sticky P3 = 1 (all lanes)
    tp2_mha_poll_q:
    @P3 LDG.E.128.STRONG.GPU R72, [R25.U32+UR10] {S2 W0 R- B-} // sticky Q poll (W0)
    VIMNMX3.U16x2 R40, R72, R73, R74, PT {S4 W- R- B0} // min3 (drain B0)
    VIMNMX3.U16x2 R40, R40, 0x10001, R75, PT            // fold w3
    ISETP.NE.U32.AND P3, PT, R40, 0x10001, P3           // sticky Q missing
    @P3 BRA.U.ANY tp2_mha_poll_q_bk                     // POPC<=8 tail or FLO backoff
    // Waterfall t_q_ready[l] on sp=0, hd=0, W8 (r == S-6, step == 1 -> +0xc00 + l*8)
    ULOP3.LUT UP5, URZ, UR2, 0x8000, URZ, 0xc0, !UPT    // prof?
    UISETP.EQ.U32.AND UP5, UPT, UR52, 0x1, UP5          // && step == 1
    UISETP.EQ.U32.AND UP5, UPT, UR58, URZ, UP5          // && sp == 0
    UISETP.EQ.U32.AND UP5, UPT, UR49, URZ, UP5          // && hd == 0
    UISETP.EQ.U32.AND UP5, UPT, UR39, URZ, UP5          // && w_idx == 0 (W8)
    BRA.U !UP5, tp2_mha_skip_tq                         // skip timestamp
    CS2R.32 R28, SR_GLOBALTIMERLO                       // ns timer
    USHF.L.U32 UR50, UR48, 0x3, URZ                     // l * 8 B (UR50 safe, reloaded below)
    MOV R29, UR50                                       // off
    @P4 STG.E [R29.U32+UR10+0xc00], R28                 // write t_q_ready[l]
    tp2_mha_skip_tq:
    // Overlapped direct K_cur/V_cur prefetch on W11 (UP4, W3, R96..103; W0..7 never run!)
    ISETP.EQ.U32.AND P3, PT, R22, RZ, PT                // P3 = (sub == 0)
    BRA.U !UP4, tp2_mha_unpack_q                        // skip non-W11/sp>0
    UIADD3 UR37, UPT, UPT, UR37, 0x300, URZ             // qkv_out[l] K
    IADD3 R27, R24, UR37, RZ                            // K_cur + col_byte
    @P3 LDG.E.128.STRONG.GPU R96, [R27.U32+UR10] {S2 W3 R- B-} // K_cur (W3)
    @P3 LDG.E.128.STRONG.GPU R100, [R27.U32+UR10+0x300] {S1 W3 R- B-} // V_cur (W3)
    tp2_mha_unpack_q:
    LOP3.LUT R33, R72, 0xffff0000, RZ, 0xc0, !PT        // q[1]
    SHF.L.U32 R32, R72, 0x10, RZ                        // q[0]
    LOP3.LUT R35, R73, 0xffff0000, RZ, 0xc0, !PT        // q[3]
    SHF.L.U32 R34, R73, 0x10, RZ                        // q[2]
    LOP3.LUT R37, R74, 0xffff0000, RZ, 0xc0, !PT        // q[5]
    SHF.L.U32 R36, R74, 0x10, RZ                        // q[4]
    LOP3.LUT R39, R75, 0xffff0000, RZ, 0xc0, !PT        // q[7]
    SHF.L.U32 R38, R75, 0x10, RZ                        // q[6]
    LDCU.64 UR40, c[0x3][0x258]                         // {log2(e)/8, -1e30f}
    FMUL2.FTZ R32, R32.F32x2.HI_LO, 0.180336877703666687 // q[0:1] * scale
    FMUL2.FTZ R34, R34.F32x2.HI_LO, 0.180336877703666687 // q[2:3] * scale
    FMUL2.FTZ R36, R36.F32x2.HI_LO, 0.180336877703666687 // q[4:5] * scale
    FMUL2.FTZ R38, R38.F32x2.HI_LO, 0.180336877703666687 // q[6:7] * scale
    MOV R40, RZ                                         // O[0]=0
    MOV R41, RZ                                         // O[1]=0
    MOV R42, RZ                                         // O[2]=0
    MOV R43, RZ                                         // O[3]=0
    MOV R44, RZ                                         // O[4]=0
    MOV R45, RZ                                         // O[5]=0
    MOV R46, RZ                                         // O[6]=0
    MOV R47, RZ                                         // O[7]=0
    MOV R48, UR41                                       // m = -1e30f
    MOV R49, RZ                                         // l = 0.0f
    UIADD3 UR50, UPT, UPT, UR16, 0x088, URZ             // w011_bar (+0x088, always 12w!)
    BRA.U UP0, tp2_mha_loop_body                        // iter-0 KV in flight!
    BRA.U tp2_mha_after_prefix                          // skip prefix loop
    tp2_mha_loop:
    @P0 LDG.E.128 R56, desc[UR46][R50.64] {S2 W1 R- B-} // K[t0]
    @P1 LDG.E.128 R60, desc[UR46][R50.64+0x1800] {S2 W1 R- B-} // K[t1]
    @P2 LDG.E.128 R64, desc[UR46][R50.64+0x3000] {S2 W2 R- B-} // K[t2]
    @P6 LDG.E.128 R68, desc[UR46][R50.64+0x4800] {S2 W2 R- B-} // K[t3]
    @P0 LDG.E.128 R80, desc[UR46][R52.64] {S2 W4 R- B-} // V[t0]
    @P1 LDG.E.128 R84, desc[UR46][R52.64+0x1800] {S2 W4 R- B-} // V[t1]
    @P2 LDG.E.128 R88, desc[UR46][R52.64+0x3000] {S2 W5 R- B-} // V[t2]
    @P6 LDG.E.128 R92, desc[UR46][R52.64+0x4800] {S1 W5 R- B-} // V[t3]
    tp2_mha_loop_body:
    VOTEU.ANY UP5, P1                                   // t1 active? (c32_s16 skips K1/V1!)
    VOTEU.ANY UP1, P2                                   // t2 active? (c32_s48 skips K2/V2!)
    VOTEU.ANY UP2, P6                                   // t3 active?
    LOP3.LUT R73, R56, 0xffff0000, RZ, 0xc0, !PT {S2 W- R- B1} // K0[1] (wait B1)
    SHF.L.U32 R72, R56, 0x10, RZ                        // K0[0]
    LOP3.LUT R29, R57, 0xffff0000, RZ, 0xc0, !PT        // K0[3]
    SHF.L.U32 R28, R57, 0x10, RZ                        // K0[2]
    LOP3.LUT R31, R58, 0xffff0000, RZ, 0xc0, !PT        // K0[5]
    SHF.L.U32 R30, R58, 0x10, RZ                        // K0[4]
    FMUL2.FTZ R74, R32.F32x2.HI_LO, R72.F32x2.HI_LO     // dot0
    LOP3.LUT R73, R59, 0xffff0000, RZ, 0xc0, !PT        // K0[7]
    SHF.L.U32 R72, R59, 0x10, RZ                        // K0[6]
    FFMA2.FTZ R74, R34.F32x2.HI_LO, R28.F32x2.HI_LO, R74.F32x2.HI_LO // +[2:3]
    FFMA2.FTZ R74, R36.F32x2.HI_LO, R30.F32x2.HI_LO, R74.F32x2.HI_LO // +[4:5]
    FFMA2.FTZ R74, R38.F32x2.HI_LO, R72.F32x2.HI_LO, R74.F32x2.HI_LO // +[6:7]
    BRA.U !UP5, tp2_mha_sm1                             // 1-tok fast path (cur_pos<=48!)
    LOP3.LUT R29, R61, 0xffff0000, RZ, 0xc0, !PT        // K1[3] (hides dot0 FFMA2->FADD!)
    SHF.L.U32 R28, R61, 0x10, RZ                        // K1[2]
    FADD.FTZ R74, R74, R75                              // dot0
    LOP3.LUT R73, R60, 0xffff0000, RZ, 0xc0, !PT        // K1[1]
    SHF.L.U32 R72, R60, 0x10, RZ                        // K1[0]
    LOP3.LUT R31, R62, 0xffff0000, RZ, 0xc0, !PT        // K1[5]
    SHF.L.U32 R30, R62, 0x10, RZ                        // K1[4]
    FMUL2.FTZ R76, R32.F32x2.HI_LO, R72.F32x2.HI_LO     // dot1
    LOP3.LUT R73, R63, 0xffff0000, RZ, 0xc0, !PT        // K1[7]
    SHF.L.U32 R72, R63, 0x10, RZ                        // K1[6]
    FFMA2.FTZ R76, R34.F32x2.HI_LO, R28.F32x2.HI_LO, R76.F32x2.HI_LO // +[2:3]
    FFMA2.FTZ R76, R36.F32x2.HI_LO, R30.F32x2.HI_LO, R76.F32x2.HI_LO // +[4:5]
    FFMA2.FTZ R76, R38.F32x2.HI_LO, R72.F32x2.HI_LO, R76.F32x2.HI_LO // +[6:7]
    BRA.U UP1, tp2_mha_do_dot2                          // t2 active
    FADD.FTZ R75, R76, R77                              // dot1 (after BRA.U for 16-cy floor)
    MOV R76, UR41                                       // dot2 = -1e30f
    MOV R77, UR41                                       // dot3 = -1e30f
    BRA.U tp2_mha_after_dots                            // skip t2/t3
    tp2_mha_do_dot2:
    LOP3.LUT R73, R64, 0xffff0000, RZ, 0xc0, !PT {S2 W- R- B2} // K2[1] (wait B2)
    FADD.FTZ R75, R76, R77                              // dot1 (hides FFMA2->FADD behind B2!)
    SHF.L.U32 R72, R64, 0x10, RZ                        // K2[0]
    LOP3.LUT R29, R65, 0xffff0000, RZ, 0xc0, !PT        // K2[3]
    SHF.L.U32 R28, R65, 0x10, RZ                        // K2[2]
    LOP3.LUT R31, R66, 0xffff0000, RZ, 0xc0, !PT        // K2[5]
    SHF.L.U32 R30, R66, 0x10, RZ                        // K2[4]
    FMUL2.FTZ R76, R32.F32x2.HI_LO, R72.F32x2.HI_LO     // dot2
    LOP3.LUT R73, R67, 0xffff0000, RZ, 0xc0, !PT        // K2[7]
    SHF.L.U32 R72, R67, 0x10, RZ                        // K2[6]
    FFMA2.FTZ R76, R34.F32x2.HI_LO, R28.F32x2.HI_LO, R76.F32x2.HI_LO // +[2:3]
    FFMA2.FTZ R76, R36.F32x2.HI_LO, R30.F32x2.HI_LO, R76.F32x2.HI_LO // +[4:5]
    FFMA2.FTZ R76, R38.F32x2.HI_LO, R72.F32x2.HI_LO, R76.F32x2.HI_LO // +[6:7]
    BRA.U UP2, tp2_mha_do_dot3                          // t3 active
    FADD.FTZ R76, R76, R77                              // dot2 (after BRA.U for 16-cy floor)
    MOV R77, UR41                                       // dot3 = -1e30f
    BRA.U tp2_mha_after_dots                            // skip t3
    tp2_mha_do_dot3:
    LOP3.LUT R73, R68, 0xffff0000, RZ, 0xc0, !PT        // K3[1]
    SHF.L.U32 R72, R68, 0x10, RZ                        // K3[0]
    LOP3.LUT R29, R69, 0xffff0000, RZ, 0xc0, !PT        // K3[3]
    SHF.L.U32 R28, R69, 0x10, RZ                        // K3[2]
    LOP3.LUT R31, R70, 0xffff0000, RZ, 0xc0, !PT        // K3[5]
    SHF.L.U32 R30, R70, 0x10, RZ                        // K3[4]
    FMUL2.FTZ R78, R32.F32x2.HI_LO, R72.F32x2.HI_LO     // dot3
    LOP3.LUT R73, R71, 0xffff0000, RZ, 0xc0, !PT        // K3[7]
    SHF.L.U32 R72, R71, 0x10, RZ                        // K3[6]
    FFMA2.FTZ R78, R34.F32x2.HI_LO, R28.F32x2.HI_LO, R78.F32x2.HI_LO // +[2:3]
    FFMA2.FTZ R78, R36.F32x2.HI_LO, R30.F32x2.HI_LO, R78.F32x2.HI_LO // +[4:5]
    FFMA2.FTZ R78, R38.F32x2.HI_LO, R72.F32x2.HI_LO, R78.F32x2.HI_LO // +[6:7]
    FADD.FTZ R76, R76, R77                              // dot2 (hides dot3 FFMA2->FADD!)
    FADD.FTZ R77, R78, R79                              // dot3
    tp2_mha_after_dots:
    SHFL.BFLY PT, R56, R74, 0x4, 0x1f                   // dot0 xor 4
    SHFL.BFLY PT, R57, R75, 0x4, 0x1f                   // dot1 xor 4
    FADD2.FTZ R74, R74.F32x2.HI_LO, R56.F32x2.HI_LO     // sum d=4
    SHFL.BFLY PT, R56, R74, 0x2, 0x1f                   // dot0 xor 2
    SHFL.BFLY PT, R57, R75, 0x2, 0x1f                   // dot1 xor 2
    FADD2.FTZ R74, R74.F32x2.HI_LO, R56.F32x2.HI_LO     // sum d=2
    SHFL.BFLY PT, R56, R74, 0x1, 0x1f                   // dot0 xor 1
    SHFL.BFLY PT, R57, R75, 0x1, 0x1f                   // dot1 xor 1
    FADD2.FTZ R74, R74.F32x2.HI_LO, R56.F32x2.HI_LO     // sum d=1
    BRA.U !UP1, tp2_mha_sm2                             // 2-tok fast path (cur_pos<=96!)
    SHFL.BFLY PT, R58, R76, 0x4, 0x1f                   // dot2 xor 4
    SHFL.BFLY PT, R59, R77, 0x4, 0x1f                   // dot3 xor 4
    FADD2.FTZ R76, R76.F32x2.HI_LO, R58.F32x2.HI_LO     // sum d=4
    SHFL.BFLY PT, R58, R76, 0x2, 0x1f                   // dot2 xor 2
    SHFL.BFLY PT, R59, R77, 0x2, 0x1f                   // dot3 xor 2
    FADD2.FTZ R76, R76.F32x2.HI_LO, R58.F32x2.HI_LO     // sum d=2
    SHFL.BFLY PT, R58, R76, 0x1, 0x1f                   // dot2 xor 1
    SHFL.BFLY PT, R59, R77, 0x1, 0x1f                   // dot3 xor 1
    FADD2.FTZ R76, R76.F32x2.HI_LO, R58.F32x2.HI_LO     // sum d=1
    @!P0 MOV R74, UR41                                  // guard t0
    @!P1 MOV R75, UR41                                  // guard t1
    @!P2 MOV R76, UR41                                  // guard t2
    @!P6 MOV R77, UR41                                  // guard t3
    FMNMX3.FTZ R56, R48, R74, R75, !PT                  // max(m,d0,d1)
    FMNMX3.FTZ R56, R56, R76, R77, !PT                  // m_new
    FADD.FTZ R57, R48, -R56                             // m - m_new
    FADD.FTZ R58, R74, -R56                             // d0 - m_new
    FADD.FTZ R59, R75, -R56                             // d1 - m_new
    FADD.FTZ R60, R76, -R56                             // d2 - m_new
    FADD.FTZ R61, R77, -R56                             // d3 - m_new
    MUFU.EX2 R57, R57                                   // scale
    MUFU.EX2 R58, R58                                   // w0
    MUFU.EX2 R59, R59                                   // w1
    MUFU.EX2 R60, R60                                   // w2
    MUFU.EX2 R61, R61                                   // w3
    @!P0 MOV R58, RZ                                    // zero w0
    @!P1 MOV R59, RZ                                    // zero w1
    @!P2 MOV R60, RZ                                    // zero w2
    @!P6 MOV R61, RZ                                    // zero w3
    MOV R48, R56                                        // m = m_new
    FADD.FTZ R56, R58, R59                              // w0 + w1
    FADD.FTZ R62, R60, R61                              // w2 + w3
    FADD.FTZ R56, R56, R62                              // sum w
    FFMA.FTZ R49, R49, R57, R56                         // l = l*scale + sum w
    BRA.U tp2_mha_accum_v01                             // accum V
    tp2_mha_sm1:
    FADD.FTZ R74, R74, R75                              // dot0 (after BRA.U for 16-cy floor)
    SHFL.BFLY PT, R56, R74, 0x4, 0x1f                   // dot0 xor 4
    FADD.FTZ R74, R74, R56                              // d=4
    SHFL.BFLY PT, R56, R74, 0x2, 0x1f                   // dot0 xor 2
    FADD.FTZ R74, R74, R56                              // d=2
    SHFL.BFLY PT, R56, R74, 0x1, 0x1f                   // dot0 xor 1
    FADD.FTZ R74, R74, R56                              // full dot0
    @!P0 MOV R74, UR41                                  // guard t0
    FMNMX R56, R48, R74, !PT                            // m_new
    FADD.FTZ R57, R48, -R56                             // m - m_new
    FADD.FTZ R58, R74, -R56                             // d0 - m_new
    MUFU.EX2 R57, R57                                   // scale
    MUFU.EX2 R58, R58                                   // w0
    @!P0 MOV R58, RZ                                    // zero w0
    MOV R48, R56                                        // m = m_new
    FFMA.FTZ R49, R49, R57, R58                         // l = l*scale + w0
    MOV R62, R57                                        // scale lo
    MOV R63, R57                                        // scale hi
    FMUL2.FTZ R40, R40.F32x2.HI_LO, R62.F32x2.HI_LO     // O[0:1] *= scale
    FMUL2.FTZ R42, R42.F32x2.HI_LO, R62.F32x2.HI_LO     // O[2:3] *= scale
    FMUL2.FTZ R44, R44.F32x2.HI_LO, R62.F32x2.HI_LO     // O[4:5] *= scale
    FMUL2.FTZ R46, R46.F32x2.HI_LO, R62.F32x2.HI_LO     // O[6:7] *= scale
    MOV R62, R58                                        // w0 lo
    MOV R63, R58                                        // w0 hi
    LOP3.LUT R65, R80, 0xffff0000, RZ, 0xc0, !PT {S2 W- R- B4} // V0[1] (wait B4)
    SHF.L.U32 R64, R80, 0x10, RZ                        // V0[0]
    LOP3.LUT R67, R81, 0xffff0000, RZ, 0xc0, !PT        // V0[3]
    SHF.L.U32 R66, R81, 0x10, RZ                        // V0[2]
    LOP3.LUT R69, R82, 0xffff0000, RZ, 0xc0, !PT        // V0[5]
    SHF.L.U32 R68, R82, 0x10, RZ                        // V0[4]
    LOP3.LUT R71, R83, 0xffff0000, RZ, 0xc0, !PT        // V0[7]
    SHF.L.U32 R70, R83, 0x10, RZ                        // V0[6]
    @P0 FFMA2.FTZ R40, R64.F32x2.HI_LO, R62.F32x2.HI_LO, R40.F32x2.HI_LO // +w0*V0[0:1]
    @P0 FFMA2.FTZ R42, R66.F32x2.HI_LO, R62.F32x2.HI_LO, R42.F32x2.HI_LO // +w0*V0[2:3]
    @P0 FFMA2.FTZ R44, R68.F32x2.HI_LO, R62.F32x2.HI_LO, R44.F32x2.HI_LO // +w0*V0[4:5]
    @P0 FFMA2.FTZ R46, R70.F32x2.HI_LO, R62.F32x2.HI_LO, R46.F32x2.HI_LO // +w0*V0[6:7]
    BRA.U tp2_mha_after_v23                             // skip V1..V3
    tp2_mha_sm2:
    @!P0 MOV R74, UR41                                  // guard t0
    @!P1 MOV R75, UR41                                  // guard t1
    FMNMX3.FTZ R56, R48, R74, R75, !PT                  // m_new
    FADD.FTZ R57, R48, -R56                             // m - m_new
    FADD.FTZ R58, R74, -R56                             // d0 - m_new
    FADD.FTZ R59, R75, -R56                             // d1 - m_new
    MUFU.EX2 R57, R57                                   // scale
    MUFU.EX2 R58, R58                                   // w0
    MUFU.EX2 R59, R59                                   // w1
    @!P0 MOV R58, RZ                                    // zero w0
    @!P1 MOV R59, RZ                                    // zero w1
    MOV R48, R56                                        // m = m_new
    FADD.FTZ R56, R58, R59                              // w0 + w1
    FFMA.FTZ R49, R49, R57, R56                         // l = l*scale + w0+w1
    tp2_mha_accum_v01:
    MOV R62, R57                                        // scale lo
    MOV R63, R57                                        // scale hi
    FMUL2.FTZ R40, R40.F32x2.HI_LO, R62.F32x2.HI_LO     // O[0:1] *= scale
    FMUL2.FTZ R42, R42.F32x2.HI_LO, R62.F32x2.HI_LO     // O[2:3] *= scale
    FMUL2.FTZ R44, R44.F32x2.HI_LO, R62.F32x2.HI_LO     // O[4:5] *= scale
    FMUL2.FTZ R46, R46.F32x2.HI_LO, R62.F32x2.HI_LO     // O[6:7] *= scale
    MOV R62, R58                                        // w0 lo
    MOV R63, R58                                        // w0 hi
    LOP3.LUT R65, R80, 0xffff0000, RZ, 0xc0, !PT {S2 W- R- B4} // V0[1] (wait B4)
    SHF.L.U32 R64, R80, 0x10, RZ                        // V0[0]
    LOP3.LUT R67, R81, 0xffff0000, RZ, 0xc0, !PT        // V0[3]
    SHF.L.U32 R66, R81, 0x10, RZ                        // V0[2]
    LOP3.LUT R69, R82, 0xffff0000, RZ, 0xc0, !PT        // V0[5]
    SHF.L.U32 R68, R82, 0x10, RZ                        // V0[4]
    LOP3.LUT R71, R83, 0xffff0000, RZ, 0xc0, !PT        // V0[7]
    SHF.L.U32 R70, R83, 0x10, RZ                        // V0[6]
    @P0 FFMA2.FTZ R40, R64.F32x2.HI_LO, R62.F32x2.HI_LO, R40.F32x2.HI_LO // +w0*V0[0:1]
    @P0 FFMA2.FTZ R42, R66.F32x2.HI_LO, R62.F32x2.HI_LO, R42.F32x2.HI_LO // +w0*V0[2:3]
    @P0 FFMA2.FTZ R44, R68.F32x2.HI_LO, R62.F32x2.HI_LO, R44.F32x2.HI_LO // +w0*V0[4:5]
    @P0 FFMA2.FTZ R46, R70.F32x2.HI_LO, R62.F32x2.HI_LO, R46.F32x2.HI_LO // +w0*V0[6:7]
    MOV R62, R59                                        // w1 lo
    MOV R63, R59                                        // w1 hi
    LOP3.LUT R65, R84, 0xffff0000, RZ, 0xc0, !PT        // V1[1]
    SHF.L.U32 R64, R84, 0x10, RZ                        // V1[0]
    LOP3.LUT R67, R85, 0xffff0000, RZ, 0xc0, !PT        // V1[3]
    SHF.L.U32 R66, R85, 0x10, RZ                        // V1[2]
    LOP3.LUT R69, R86, 0xffff0000, RZ, 0xc0, !PT        // V1[5]
    SHF.L.U32 R68, R86, 0x10, RZ                        // V1[4]
    LOP3.LUT R71, R87, 0xffff0000, RZ, 0xc0, !PT        // V1[7]
    SHF.L.U32 R70, R87, 0x10, RZ                        // V1[6]
    @P1 FFMA2.FTZ R40, R64.F32x2.HI_LO, R62.F32x2.HI_LO, R40.F32x2.HI_LO // +w1*V1[0:1]
    @P1 FFMA2.FTZ R42, R66.F32x2.HI_LO, R62.F32x2.HI_LO, R42.F32x2.HI_LO // +w1*V1[2:3]
    @P1 FFMA2.FTZ R44, R68.F32x2.HI_LO, R62.F32x2.HI_LO, R44.F32x2.HI_LO // +w1*V1[4:5]
    @P1 FFMA2.FTZ R46, R70.F32x2.HI_LO, R62.F32x2.HI_LO, R46.F32x2.HI_LO // +w1*V1[6:7]
    BRA.U !UP1, tp2_mha_after_v23                       // skip V2/V3
    MOV R62, R60                                        // w2 lo
    MOV R63, R60                                        // w2 hi
    LOP3.LUT R65, R88, 0xffff0000, RZ, 0xc0, !PT {S2 W- R- B5} // V2[1] (wait B5)
    SHF.L.U32 R64, R88, 0x10, RZ                        // V2[0]
    LOP3.LUT R67, R89, 0xffff0000, RZ, 0xc0, !PT        // V2[3]
    SHF.L.U32 R66, R89, 0x10, RZ                        // V2[2]
    LOP3.LUT R69, R90, 0xffff0000, RZ, 0xc0, !PT        // V2[5]
    SHF.L.U32 R68, R90, 0x10, RZ                        // V2[4]
    LOP3.LUT R71, R91, 0xffff0000, RZ, 0xc0, !PT        // V2[7]
    SHF.L.U32 R70, R91, 0x10, RZ                        // V2[6]
    @P2 FFMA2.FTZ R40, R64.F32x2.HI_LO, R62.F32x2.HI_LO, R40.F32x2.HI_LO // +w2*V2[0:1]
    @P2 FFMA2.FTZ R42, R66.F32x2.HI_LO, R62.F32x2.HI_LO, R42.F32x2.HI_LO // +w2*V2[2:3]
    @P2 FFMA2.FTZ R44, R68.F32x2.HI_LO, R62.F32x2.HI_LO, R44.F32x2.HI_LO // +w2*V2[4:5]
    @P2 FFMA2.FTZ R46, R70.F32x2.HI_LO, R62.F32x2.HI_LO, R46.F32x2.HI_LO // +w2*V2[6:7]
    BRA.U !UP2, tp2_mha_after_v23                       // skip V3
    MOV R62, R61                                        // w3 lo
    MOV R63, R61                                        // w3 hi
    LOP3.LUT R65, R92, 0xffff0000, RZ, 0xc0, !PT        // V3[1]
    SHF.L.U32 R64, R92, 0x10, RZ                        // V3[0]
    LOP3.LUT R67, R93, 0xffff0000, RZ, 0xc0, !PT        // V3[3]
    SHF.L.U32 R66, R93, 0x10, RZ                        // V3[2]
    LOP3.LUT R69, R94, 0xffff0000, RZ, 0xc0, !PT        // V3[5]
    SHF.L.U32 R68, R94, 0x10, RZ                        // V3[4]
    LOP3.LUT R71, R95, 0xffff0000, RZ, 0xc0, !PT        // V3[7]
    SHF.L.U32 R70, R95, 0x10, RZ                        // V3[6]
    @P6 FFMA2.FTZ R40, R64.F32x2.HI_LO, R62.F32x2.HI_LO, R40.F32x2.HI_LO // +w3*V3[0:1]
    @P6 FFMA2.FTZ R42, R66.F32x2.HI_LO, R62.F32x2.HI_LO, R42.F32x2.HI_LO // +w3*V3[2:3]
    @P6 FFMA2.FTZ R44, R68.F32x2.HI_LO, R62.F32x2.HI_LO, R44.F32x2.HI_LO // +w3*V3[4:5]
    @P6 FFMA2.FTZ R46, R70.F32x2.HI_LO, R62.F32x2.HI_LO, R46.F32x2.HI_LO // +w3*V3[6:7]
    tp2_mha_after_v23:
    IADD3 R50, P0, PT, R50, UR36, RZ {S4 W- R- B5}    // K_ptr lo += stride (drain B5)
    IADD3.X R51, PT, PT, R51, RZ, RZ, P0, !PT           // hi
    IADD3 R52, P0, PT, R52, UR36, RZ                    // V_ptr lo += stride
    IADD3.X R53, PT, PT, R53, RZ, RZ, P0, !PT           // hi
    IADD3 R26, R26, UR34, RZ                            // t0 += tok_stride
    ISETP.LT.U32.AND P0, PT, R26, UR35, PT              // t0 < cur_pos
    IADD3 R25, R26, 0x30, RZ                            // t1 = t0 + 48
    ISETP.LT.U32.AND P1, PT, R25, UR35, PT              // t1 < cur_pos
    IADD3 R25, R26, 0x60, RZ                            // t2 = t0 + 96
    ISETP.LT.U32.AND P2, PT, R25, UR35, PT              // t2 < cur_pos
    IADD3 R25, R26, 0x90, RZ                            // t3 = t0 + 144
    ISETP.LT.U32.AND P6, PT, R25, UR35, PT              // t3 < cur_pos
    VOTEU.ANY UP0, P0                                   // any lane active?
    BRA.U UP0, tp2_mha_loop                             // next 192*ns-tok iter
    tp2_mha_after_prefix:
    BRA.U !UP4, tp2_mha_intra_merge                     // non-W11/sp>0 skip B2
    BRA.U tp2_mha_chk_kv_b2                             // check prefetched K/V_cur
    tp2_mha_poll_kv_b2:
    @P3 LDG.E.128.STRONG.GPU R96, [R27.U32+UR10] {S2 W3 R- B-} // retry K_cur
    @P3 LDG.E.128.STRONG.GPU R100, [R27.U32+UR10+0x300] {S2 W3 R- B-} // retry V_cur
    tp2_mha_chk_kv_b2:
    @P3 VIMNMX3.U16x2 R72, R96, R97, R98, PT {S2 W- R- B3} // K_cur min3 (wait B3)
    @P3 VIMNMX3.U16x2 R73, R100, R101, R102, PT         // V_cur min3
    @P3 VIMNMX3.U16x2 R72, R72, R99, R103, PT           // fold K3, V3
    @P3 VIMNMX3.U16x2 R72, R72, 0x10001, R73, PT        // combine sentinel
    ISETP.NE.U32.AND P0, PT, R72, 0x10001, P3           // unwritten?
    @P0 BRA.U.ANY tp2_mha_poll_kv_b2                    // spin until ready
    UIMAD UR38, UR48, 0x6, UR49                         // head_idx = l*6 + hd
    USHF.L.U32 UR38, UR38, 0x1, URZ                     // * 2 (K, V)
    UIMAD UR38, UR38, UR3, UR35                         // * max_ctx + cur_pos
    UIMAD.WIDE.U32 UR40, UR38, 0x80, UR56               // act_own + KV + off
    IADD3 R26, P0, PT, R24, UR40, RZ                    // K_dst lo
    IADD3.X R27, PT, PT, RZ, UR41, RZ, P0, !PT          // K_dst hi
    USHF.L.U32 UR38, UR3, 0x7, URZ                      // V plane stride
    IADD3 R28, P0, PT, R26, UR38, RZ                    // V_dst lo
    IADD3.X R29, PT, PT, R27, RZ, RZ, P0, !PT           // V_dst hi
    @P3 STG.E.128.STRONG.GPU desc[UR42][R26.64], R96 {S1 W- R3 B-} // commit K_cur direct!
    @P3 STG.E.128.STRONG.GPU desc[UR42][R28.64], R100 {S1 W- R3 B-} // commit V_cur direct!
    LOP3.LUT R73, R96, 0xffff0000, RZ, 0xc0, !PT        // Kc[1]
    SHF.L.U32 R72, R96, 0x10, RZ                        // Kc[0]
    FMUL2.FTZ R74, R32.F32x2.HI_LO, R72.F32x2.HI_LO     // s_cur
    LOP3.LUT R73, R97, 0xffff0000, RZ, 0xc0, !PT        // Kc[3]
    SHF.L.U32 R72, R97, 0x10, RZ                        // Kc[2]
    FFMA2.FTZ R74, R34.F32x2.HI_LO, R72.F32x2.HI_LO, R74.F32x2.HI_LO // +[2:3]
    LOP3.LUT R73, R98, 0xffff0000, RZ, 0xc0, !PT        // Kc[5]
    SHF.L.U32 R72, R98, 0x10, RZ                        // Kc[4]
    FFMA2.FTZ R74, R36.F32x2.HI_LO, R72.F32x2.HI_LO, R74.F32x2.HI_LO // +[4:5]
    LOP3.LUT R73, R99, 0xffff0000, RZ, 0xc0, !PT        // Kc[7]
    SHF.L.U32 R72, R99, 0x10, RZ                        // Kc[6]
    FFMA2.FTZ R74, R38.F32x2.HI_LO, R72.F32x2.HI_LO, R74.F32x2.HI_LO // +[6:7]
    LOP3.LUT R77, R102, 0xffff0000, RZ, 0xc0, !PT       // Vc[5] (hides s_cur FFMA2->FADD!)
    SHF.L.U32 R76, R102, 0x10, RZ                       // Vc[4]
    LOP3.LUT R79, R103, 0xffff0000, RZ, 0xc0, !PT       // Vc[7]
    SHF.L.U32 R78, R103, 0x10, RZ                       // Vc[6]
    FADD.FTZ R74, R74, R75                              // s_cur
    SHFL.BFLY PT, R56, R74, 0x4, 0x1f                   // xor 4
    FADD.FTZ R74, R74, R56                              // d=4
    SHFL.BFLY PT, R56, R74, 0x2, 0x1f                   // xor 2
    FADD.FTZ R74, R74, R56                              // d=2
    SHFL.BFLY PT, R56, R74, 0x1, 0x1f                   // xor 1
    FADD.FTZ R74, R74, R56                              // full s_cur
    FMNMX R58, R48, R74, !PT                            // m_new
    FADD.FTZ R59, R48, -R58                             // m - m_new
    MUFU.EX2 R59, R59                                   // alpha
    FADD.FTZ R60, R74, -R58                             // s_cur - m_new
    MUFU.EX2 R60, R60                                   // p_cur
    @P3 MOV R48, R58                                    // m = m_new
    @P3 FFMA.FTZ R49, R49, R59, R60                     // l = l*alpha + p_cur
    MOV R62, R59                                        // alpha lo
    MOV R63, R59                                        // alpha hi
    MOV R56, R60                                        // p_cur lo
    MOV R57, R60                                        // p_cur hi
    @P3 FMUL2.FTZ R40, R40.F32x2.HI_LO, R62.F32x2.HI_LO // O[0:1] *= alpha
    @P3 FMUL2.FTZ R42, R42.F32x2.HI_LO, R62.F32x2.HI_LO // O[2:3] *= alpha
    @P3 FMUL2.FTZ R44, R44.F32x2.HI_LO, R62.F32x2.HI_LO // O[4:5] *= alpha
    @P3 FMUL2.FTZ R46, R46.F32x2.HI_LO, R62.F32x2.HI_LO // O[6:7] *= alpha
    LOP3.LUT R73, R100, 0xffff0000, RZ, 0xc0, !PT       // Vc[1]
    SHF.L.U32 R72, R100, 0x10, RZ                       // Vc[0]
    LOP3.LUT R75, R101, 0xffff0000, RZ, 0xc0, !PT       // Vc[3]
    SHF.L.U32 R74, R101, 0x10, RZ                       // Vc[2]
    @P3 FFMA2.FTZ R40, R72.F32x2.HI_LO, R56.F32x2.HI_LO, R40.F32x2.HI_LO // +p_cur*Vc[0:1]
    @P3 FFMA2.FTZ R42, R74.F32x2.HI_LO, R56.F32x2.HI_LO, R42.F32x2.HI_LO // +p_cur*Vc[2:3]
    @P3 FFMA2.FTZ R44, R76.F32x2.HI_LO, R56.F32x2.HI_LO, R44.F32x2.HI_LO // +p_cur*Vc[4:5]
    @P3 FFMA2.FTZ R46, R78.F32x2.HI_LO, R56.F32x2.HI_LO, R46.F32x2.HI_LO // +p_cur*Vc[6:7]
    ISETP.NE.U32.AND P3, PT, RZ, RZ, PT                 // restore P3=0
    tp2_mha_intra_merge:
    SHFL.BFLY PT, R56, R48, 0x10, 0x1f                  // m xor 16
    FMNMX R58, R48, R56, !PT                            // max d16
    SHFL.BFLY PT, R56, R58, 0x8, 0x1f                   // m xor 8
    FMNMX R58, R58, R56, !PT                            // m_warp
    FADD.FTZ R59, R48, -R58                             // m_sub - m_warp
    MUFU.EX2 R59, R59                                   // scale
    MOV R48, R58                                        // m = m_warp
    FMUL.FTZ R49, R49, R59                              // l *= scale
    MOV R62, R59                                        // scale lo
    MOV R63, R59                                        // scale hi
    FMUL2.FTZ R40, R40.F32x2.HI_LO, R62.F32x2.HI_LO     // O[0:1] *= scale
    FMUL2.FTZ R42, R42.F32x2.HI_LO, R62.F32x2.HI_LO     // O[2:3] *= scale
    FMUL2.FTZ R44, R44.F32x2.HI_LO, R62.F32x2.HI_LO     // O[4:5] *= scale
    FMUL2.FTZ R46, R46.F32x2.HI_LO, R62.F32x2.HI_LO     // O[6:7] *= scale
    SHFL.BFLY PT, R57, R49, 0x10, 0x1f                  // l xor 16
    SHFL.BFLY PT, R66, R40, 0x10, 0x1f                  // O0 xor 16
    SHFL.BFLY PT, R67, R41, 0x10, 0x1f                  // O1 xor 16
    SHFL.BFLY PT, R68, R42, 0x10, 0x1f                  // O2 xor 16
    SHFL.BFLY PT, R69, R43, 0x10, 0x1f                  // O3 xor 16
    SHFL.BFLY PT, R70, R44, 0x10, 0x1f                  // O4 xor 16
    SHFL.BFLY PT, R71, R45, 0x10, 0x1f                  // O5 xor 16
    SHFL.BFLY PT, R72, R46, 0x10, 0x1f                  // O6 xor 16
    SHFL.BFLY PT, R73, R47, 0x10, 0x1f                  // O7 xor 16
    FADD.FTZ R49, R49, R57                              // l += d16
    FADD2.FTZ R40, R40.F32x2.HI_LO, R66.F32x2.HI_LO     // O[0:1] += d16
    FADD2.FTZ R42, R42.F32x2.HI_LO, R68.F32x2.HI_LO     // O[2:3] += d16
    FADD2.FTZ R44, R44.F32x2.HI_LO, R70.F32x2.HI_LO     // O[4:5] += d16
    FADD2.FTZ R46, R46.F32x2.HI_LO, R72.F32x2.HI_LO     // O[6:7] += d16
    SHFL.BFLY PT, R57, R49, 0x8, 0x1f                   // l xor 8
    SHFL.BFLY PT, R66, R40, 0x8, 0x1f                   // O0 xor 8
    SHFL.BFLY PT, R67, R41, 0x8, 0x1f                   // O1 xor 8
    SHFL.BFLY PT, R68, R42, 0x8, 0x1f                   // O2 xor 8
    SHFL.BFLY PT, R69, R43, 0x8, 0x1f                   // O3 xor 8
    SHFL.BFLY PT, R70, R44, 0x8, 0x1f                   // O4 xor 8
    SHFL.BFLY PT, R71, R45, 0x8, 0x1f                   // O5 xor 8
    SHFL.BFLY PT, R72, R46, 0x8, 0x1f                   // O6 xor 8
    SHFL.BFLY PT, R73, R47, 0x8, 0x1f                   // O7 xor 8
    FADD.FTZ R49, R49, R57                              // l += d8
    FADD2.FTZ R40, R40.F32x2.HI_LO, R66.F32x2.HI_LO     // O[0:1] += d8
    FADD2.FTZ R42, R42.F32x2.HI_LO, R68.F32x2.HI_LO     // O[2:3] += d8
    FADD2.FTZ R44, R44.F32x2.HI_LO, R70.F32x2.HI_LO     // O[4:5] += d8
    FADD2.FTZ R46, R46.F32x2.HI_LO, R72.F32x2.HI_LO     // O[6:7] += d8
    IMAD R26, R17, 0x110, RZ                            // lane * 0x110
    ISETP.LT.U32.AND P0, PT, R17, 0x8, PT               // lane < 8
    UIMAD UR39, UR39, 0x110, UR16                       // UR16 + w_idx*0x110
    UIADD3 UR39, UPT, UPT, UR39, 0x0800, URZ            // &mha_merge[w_idx]
    @P0 STS.128 [R24+UR39], R40                         // O[0..3]
    @P0 STS.128 [R24+UR39+0x80], R44                    // O[4..7]
    @P4 STS.64 [UR39+0x100], R48                        // {m, l}
    MOV R25, UR28                                       // w011_bar phase
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR50], RZ        // arrive w011_bar (12w!)
    tp2_mha_wait_pc:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR50], R25      // wait 12 warps
    @!P0 BRA.U.ANY tp2_mha_wait_pc                      // spin
    ULOP3.LUT UR28, UR28, 0x80000000, URZ, 0x3c, !UPT   // flip w011_bar_phase
    BRA.U UP6, tp2_mha_w07_exit                         // W0..7 restore
    ISETP.LT.U32.AND P5, PT, R17, 0x4, PT               // restore W8..11 P5 (lane < 4)
    ISETP.EQ.U32.AND P3, PT, RZ, UR18, P4               // restore W8..11 P3 (q==0 && lane==0)
    UISETP.EQ.U32.AND UP0, UPT, UR18, URZ, UPT          // W8?
    BRA.U !UP0, tp2_tq_dequeue                          // W9..11 done!
    ISETP.LT.U32.AND P0, PT, R17, 0x8, PT               // lane < 8
    ISETP.LT.U32.AND P1, PT, R17, 0xc, PT               // lane < 12
    @P1 LDS.64 R56, [R26+UR16+0x0900]                   // {m, l} of warp[lane]
    @!P1 MOV R56, UR41                                  // -1e30f
    @!P1 MOV R57, RZ                                    // 0.0f
    MOV R58, R56                                        // m_cta
    SHFL.BFLY PT, R59, R58, 0x8, 0x1f                   // xor 8
    FMNMX R58, R58, R59, !PT                            // max
    SHFL.BFLY PT, R59, R58, 0x4, 0x1f                   // xor 4
    FMNMX R58, R58, R59, !PT                            // max
    SHFL.BFLY PT, R59, R58, 0x2, 0x1f                   // xor 2
    FMNMX R58, R58, R59, !PT                            // max
    SHFL.BFLY PT, R59, R58, 0x1, 0x1f                   // xor 1
    FMNMX R58, R58, R59, !PT                            // m_cta
    FADD.FTZ R56, R56, -R58                             // m_w - m_cta
    MUFU.EX2 R56, R56                                   // alpha_w
    FMUL.FTZ R57, R57, R56                              // l_w * alpha_w
    MOV R59, R57                                        // l_cta
    SHFL.BFLY PT, R60, R59, 0x8, 0x1f                   // xor 8
    FADD.FTZ R59, R59, R60                              // sum
    SHFL.BFLY PT, R60, R59, 0x4, 0x1f                   // xor 4
    FADD.FTZ R59, R59, R60                              // sum
    SHFL.BFLY PT, R60, R59, 0x2, 0x1f                   // xor 2
    FADD.FTZ R59, R59, R60                              // sum
    SHFL.BFLY PT, R60, R59, 0x1, 0x1f                   // xor 1
    FADD.FTZ R59, R59, R60                              // l_cta
    UISETP.EQ.U32.AND UP2, UPT, UR59, 0x1, UPT          // n_splits == 1?
    BRA.U !UP2, tp2_mha_no_rcp                          // split-K skips rcp
    MUFU.RCP R59, R59                                   // 1 / l_cta
    FMUL.FTZ R56, R56, R59                              // fold 1/l into alpha
    BRA.U tp2_mha_after_rcp                             // merge
    tp2_mha_no_rcp:
    MOV R28, R58                                        // save m_cta
    MOV R29, R59                                        // save l_cta
    tp2_mha_after_rcp:
    // Unrolled 12-warp Phase C merge (burst 1: w=1..3, burst 2: w=4..7, burst 3: w=8..11!)
    SHFL.IDX PT, R58, R56, RZ, 0x1f                     // alpha[0]
    MOV R59, R58                                        // hi
    FMUL2.FTZ R40, R40.F32x2.HI_LO, R58.F32x2.HI_LO     // O[0:1] *= a0
    FMUL2.FTZ R42, R42.F32x2.HI_LO, R58.F32x2.HI_LO     // O[2:3] *= a0
    FMUL2.FTZ R44, R44.F32x2.HI_LO, R58.F32x2.HI_LO     // O[4:5] *= a0
    FMUL2.FTZ R46, R46.F32x2.HI_LO, R58.F32x2.HI_LO     // O[6:7] *= a0
    @P0 LDS.128 R60, [R24+UR16+0x0910]                  // w1 O[0..3]
    @P0 LDS.128 R64, [R24+UR16+0x0990]                  // w1 O[4..7]
    @P0 LDS.128 R68, [R24+UR16+0x0a20]                  // w2 O[0..3]
    @P0 LDS.128 R72, [R24+UR16+0x0aa0]                  // w2 O[4..7]
    @P0 LDS.128 R76, [R24+UR16+0x0b30]                  // w3 O[0..3]
    @P0 LDS.128 R80, [R24+UR16+0x0bb0]                  // w3 O[4..7]
    MOV R27, 0x1                                        // lane 1
    SHFL.IDX PT, R58, R56, R27, 0x1f                    // alpha[1]
    MOV R59, R58                                        // hi
    MOV R27, 0x2                                        // lane 2
    SHFL.IDX PT, R84, R56, R27, 0x1f                    // alpha[2]
    MOV R85, R84                                        // hi
    MOV R27, 0x3                                        // lane 3
    SHFL.IDX PT, R86, R56, R27, 0x1f                    // alpha[3]
    MOV R87, R86                                        // hi
    @P0 FFMA2.FTZ R40, R60.F32x2.HI_LO, R58.F32x2.HI_LO, R40.F32x2.HI_LO // +w1[0:1]
    @P0 FFMA2.FTZ R42, R62.F32x2.HI_LO, R58.F32x2.HI_LO, R42.F32x2.HI_LO // +w1[2:3]
    @P0 FFMA2.FTZ R44, R64.F32x2.HI_LO, R58.F32x2.HI_LO, R44.F32x2.HI_LO // +w1[4:5]
    @P0 FFMA2.FTZ R46, R66.F32x2.HI_LO, R58.F32x2.HI_LO, R46.F32x2.HI_LO // +w1[6:7]
    @P0 FFMA2.FTZ R40, R68.F32x2.HI_LO, R84.F32x2.HI_LO, R40.F32x2.HI_LO // +w2[0:1]
    @P0 FFMA2.FTZ R42, R70.F32x2.HI_LO, R84.F32x2.HI_LO, R42.F32x2.HI_LO // +w2[2:3]
    @P0 FFMA2.FTZ R44, R72.F32x2.HI_LO, R84.F32x2.HI_LO, R44.F32x2.HI_LO // +w2[4:5]
    @P0 FFMA2.FTZ R46, R74.F32x2.HI_LO, R84.F32x2.HI_LO, R46.F32x2.HI_LO // +w2[6:7]
    @P0 FFMA2.FTZ R40, R76.F32x2.HI_LO, R86.F32x2.HI_LO, R40.F32x2.HI_LO // +w3[0:1]
    @P0 FFMA2.FTZ R42, R78.F32x2.HI_LO, R86.F32x2.HI_LO, R42.F32x2.HI_LO // +w3[2:3]
    @P0 FFMA2.FTZ R44, R80.F32x2.HI_LO, R86.F32x2.HI_LO, R44.F32x2.HI_LO // +w3[4:5]
    @P0 FFMA2.FTZ R46, R82.F32x2.HI_LO, R86.F32x2.HI_LO, R46.F32x2.HI_LO // +w3[6:7]
    // Burst 2: w=4..7 (0x0c40, 0x0d50, 0x0e60, 0x0f70)
    @P0 LDS.128 R60, [R24+UR16+0x0c40]                  // w4 O[0..3]
    @P0 LDS.128 R64, [R24+UR16+0x0cc0]                  // w4 O[4..7]
    @P0 LDS.128 R68, [R24+UR16+0x0d50]                  // w5 O[0..3]
    @P0 LDS.128 R72, [R24+UR16+0x0dd0]                  // w5 O[4..7]
    @P0 LDS.128 R76, [R24+UR16+0x0e60]                  // w6 O[0..3]
    @P0 LDS.128 R80, [R24+UR16+0x0ee0]                  // w6 O[4..7]
    @P0 LDS.128 R88, [R24+UR16+0x0f70]                  // w7 O[0..3]
    @P0 LDS.128 R92, [R24+UR16+0x0ff0]                  // w7 O[4..7]
    MOV R27, 0x4                                        // lane 4
    SHFL.IDX PT, R58, R56, R27, 0x1f                    // alpha[4]
    MOV R59, R58                                        // hi
    MOV R27, 0x5                                        // lane 5
    SHFL.IDX PT, R84, R56, R27, 0x1f                    // alpha[5]
    MOV R85, R84                                        // hi
    MOV R27, 0x6                                        // lane 6
    SHFL.IDX PT, R86, R56, R27, 0x1f                    // alpha[6]
    MOV R87, R86                                        // hi
    MOV R27, 0x7                                        // lane 7
    SHFL.IDX PT, R96, R56, R27, 0x1f                    // alpha[7]
    MOV R97, R96                                        // hi
    @P0 FFMA2.FTZ R40, R60.F32x2.HI_LO, R58.F32x2.HI_LO, R40.F32x2.HI_LO // +w4[0:1]
    @P0 FFMA2.FTZ R42, R62.F32x2.HI_LO, R58.F32x2.HI_LO, R42.F32x2.HI_LO // +w4[2:3]
    @P0 FFMA2.FTZ R44, R64.F32x2.HI_LO, R58.F32x2.HI_LO, R44.F32x2.HI_LO // +w4[4:5]
    @P0 FFMA2.FTZ R46, R66.F32x2.HI_LO, R58.F32x2.HI_LO, R46.F32x2.HI_LO // +w4[6:7]
    @P0 FFMA2.FTZ R40, R68.F32x2.HI_LO, R84.F32x2.HI_LO, R40.F32x2.HI_LO // +w5[0:1]
    @P0 FFMA2.FTZ R42, R70.F32x2.HI_LO, R84.F32x2.HI_LO, R42.F32x2.HI_LO // +w5[2:3]
    @P0 FFMA2.FTZ R44, R72.F32x2.HI_LO, R84.F32x2.HI_LO, R44.F32x2.HI_LO // +w5[4:5]
    @P0 FFMA2.FTZ R46, R74.F32x2.HI_LO, R84.F32x2.HI_LO, R46.F32x2.HI_LO // +w5[6:7]
    @P0 FFMA2.FTZ R40, R76.F32x2.HI_LO, R86.F32x2.HI_LO, R40.F32x2.HI_LO // +w6[0:1]
    @P0 FFMA2.FTZ R42, R78.F32x2.HI_LO, R86.F32x2.HI_LO, R42.F32x2.HI_LO // +w6[2:3]
    @P0 FFMA2.FTZ R44, R80.F32x2.HI_LO, R86.F32x2.HI_LO, R44.F32x2.HI_LO // +w6[4:5]
    @P0 FFMA2.FTZ R46, R82.F32x2.HI_LO, R86.F32x2.HI_LO, R46.F32x2.HI_LO // +w6[6:7]
    @P0 FFMA2.FTZ R40, R88.F32x2.HI_LO, R96.F32x2.HI_LO, R40.F32x2.HI_LO // +w7[0:1]
    @P0 FFMA2.FTZ R42, R90.F32x2.HI_LO, R96.F32x2.HI_LO, R42.F32x2.HI_LO // +w7[2:3]
    @P0 FFMA2.FTZ R44, R92.F32x2.HI_LO, R96.F32x2.HI_LO, R44.F32x2.HI_LO // +w7[4:5]
    @P0 FFMA2.FTZ R46, R94.F32x2.HI_LO, R96.F32x2.HI_LO, R46.F32x2.HI_LO // +w7[6:7]
    // Burst 3: w=8..11 (0x1080, 0x1190, 0x12a0, 0x13b0)
    @P0 LDS.128 R60, [R24+UR16+0x1080]                  // w8 O[0..3]
    @P0 LDS.128 R64, [R24+UR16+0x1100]                  // w8 O[4..7]
    @P0 LDS.128 R68, [R24+UR16+0x1190]                  // w9 O[0..3]
    @P0 LDS.128 R72, [R24+UR16+0x1210]                  // w9 O[4..7]
    @P0 LDS.128 R76, [R24+UR16+0x12a0]                  // w10 O[0..3]
    @P0 LDS.128 R80, [R24+UR16+0x1320]                  // w10 O[4..7]
    @P0 LDS.128 R88, [R24+UR16+0x13b0]                  // w11 O[0..3]
    @P0 LDS.128 R92, [R24+UR16+0x1430]                  // w11 O[4..7]
    MOV R27, 0x8                                        // lane 8
    SHFL.IDX PT, R58, R56, R27, 0x1f                    // alpha[8]
    MOV R59, R58                                        // hi
    MOV R27, 0x9                                        // lane 9
    SHFL.IDX PT, R84, R56, R27, 0x1f                    // alpha[9]
    MOV R85, R84                                        // hi
    MOV R27, 0xa                                        // lane 10
    SHFL.IDX PT, R86, R56, R27, 0x1f                    // alpha[10]
    MOV R87, R86                                        // hi
    MOV R27, 0xb                                        // lane 11
    SHFL.IDX PT, R96, R56, R27, 0x1f                    // alpha[11]
    MOV R97, R96                                        // hi
    @P0 FFMA2.FTZ R40, R60.F32x2.HI_LO, R58.F32x2.HI_LO, R40.F32x2.HI_LO // +w8[0:1]
    @P0 FFMA2.FTZ R42, R62.F32x2.HI_LO, R58.F32x2.HI_LO, R42.F32x2.HI_LO // +w8[2:3]
    @P0 FFMA2.FTZ R44, R64.F32x2.HI_LO, R58.F32x2.HI_LO, R44.F32x2.HI_LO // +w8[4:5]
    @P0 FFMA2.FTZ R46, R66.F32x2.HI_LO, R58.F32x2.HI_LO, R46.F32x2.HI_LO // +w8[6:7]
    @P0 FFMA2.FTZ R40, R68.F32x2.HI_LO, R84.F32x2.HI_LO, R40.F32x2.HI_LO // +w9[0:1]
    @P0 FFMA2.FTZ R42, R70.F32x2.HI_LO, R84.F32x2.HI_LO, R42.F32x2.HI_LO // +w9[2:3]
    @P0 FFMA2.FTZ R44, R72.F32x2.HI_LO, R84.F32x2.HI_LO, R44.F32x2.HI_LO // +w9[4:5]
    @P0 FFMA2.FTZ R46, R74.F32x2.HI_LO, R84.F32x2.HI_LO, R46.F32x2.HI_LO // +w9[6:7]
    @P0 FFMA2.FTZ R40, R76.F32x2.HI_LO, R86.F32x2.HI_LO, R40.F32x2.HI_LO // +w10[0:1]
    @P0 FFMA2.FTZ R42, R78.F32x2.HI_LO, R86.F32x2.HI_LO, R42.F32x2.HI_LO // +w10[2:3]
    @P0 FFMA2.FTZ R44, R80.F32x2.HI_LO, R86.F32x2.HI_LO, R44.F32x2.HI_LO // +w10[4:5]
    @P0 FFMA2.FTZ R46, R82.F32x2.HI_LO, R86.F32x2.HI_LO, R46.F32x2.HI_LO // +w10[6:7]
    @P0 FFMA2.FTZ R40, R88.F32x2.HI_LO, R96.F32x2.HI_LO, R40.F32x2.HI_LO // +w11[0:1]
    @P0 FFMA2.FTZ R42, R90.F32x2.HI_LO, R96.F32x2.HI_LO, R42.F32x2.HI_LO // +w11[2:3]
    @P0 FFMA2.FTZ R44, R92.F32x2.HI_LO, R96.F32x2.HI_LO, R44.F32x2.HI_LO // +w11[4:5]
    @P0 FFMA2.FTZ R46, R94.F32x2.HI_LO, R96.F32x2.HI_LO, R46.F32x2.HI_LO // +w11[6:7]
    BRA.U UP2, tp2_mha_store_attn                       // n_splits == 1
    UIMAD UR46, UR48, 0x2000, UR54                      // act_set + l*0x2000
    UIADD3 UR46, UPT, UPT, UR46, 0x38000, URZ           // + attn_part base
    UIMAD UR46, UR49, 0x550, UR46                       // + hd * 0x550
    UISETP.NE.U32.AND UP0, UPT, UR58, URZ, UPT          // sp > 0?
    BRA.U !UP0, tp2_mha_sp0_merge                       // sp == 0 merges
    UIADD3 UR47, UPT, UPT, UR58, -0x1, URZ              // sp - 1 (0..4)
    UIMAD UR46, UR47, 0x110, UR46                       // + (sp-1) * 0x110
    IADD3 R30, R24, UR46, RZ                            // off + col_byte
    IADD3 R30, P1, PT, R30, UR10, RZ                    // lo
    IADD3.X R31, PT, PT, RZ, UR11, RZ, P1, !PT          // hi
    MOV R32, UR46                                       // off
    IADD3 R32, P1, PT, R32, UR10, RZ                    // lo
    IADD3.X R33, PT, PT, RZ, UR11, RZ, P1, !PT          // hi
    FADD2.FTZ.RM R40, R40.F32x2.HI_LO, -0.0             // canon O[0:1]
    FADD2.FTZ.RM R42, R42.F32x2.HI_LO, -0.0             // canon O[2:3]
    FADD2.FTZ.RM R44, R44.F32x2.HI_LO, -0.0             // canon O[4:5]
    FADD2.FTZ.RM R46, R46.F32x2.HI_LO, -0.0             // canon O[6:7]
    FADD2.FTZ.RM R28, R28.F32x2.HI_LO, -0.0             // canon {m, l}
    @P0 STG.E.128.STRONG.GPU desc[UR42][R30.64], R40    // partial O[0..3]
    @P0 STG.E.128.STRONG.GPU desc[UR42][R30.64+0x80], R44 // partial O[4..7]
    @P4 STG.E.64.STRONG.GPU desc[UR42][R32.64+0x100], R28 // partial {m, l}
    BRA.U tp2_tq_dequeue                                // sp > 0 done
    tp2_mha_sp0_merge:
    UIADD3 UR60, UPT, UPT, UR59, -0x1, URZ              // s = ns-1 .. 1
    tp2_mha_sp0_loop:
    UIADD3 UR47, UPT, UPT, UR60, -0x1, URZ              // slot = s - 1
    UIMAD UR47, UR47, 0x110, UR46                       // attn_part[l][hd][s-1]
    IADD3 R30, R24, UR47, RZ                            // off + col_byte
    IADD3 R30, P1, PT, R30, UR10, RZ                    // lo
    IADD3.X R31, PT, PT, RZ, UR11, RZ, P1, !PT          // hi
    MOV R32, UR47                                       // off
    IADD3 R32, P1, PT, R32, UR10, RZ                    // lo
    IADD3.X R33, PT, PT, RZ, UR11, RZ, P1, !PT          // hi
    tp2_mha_sp0_poll:
    @P0 LDG.E.128.STRONG.GPU R60, [R30.64]              // remote O[0..3]
    @P0 LDG.E.128.STRONG.GPU R64, [R30.64+0x80]         // remote O[4..7]
    @P0 LDG.E.64.STRONG.GPU R56, [R32.64+0x100]         // remote {m, l}
    @P0 VIMNMX3.U32 R34, R60, R61, R62, PT              // sentinel
    @P0 VIMNMX3.U32 R35, R63, R64, R65, PT              // sentinel
    @P0 VIMNMX3.U32 R36, R66, R67, R56, PT              // sentinel
    @P0 VIMNMX3.U32 R34, R34, R35, R36, PT              // combine
    @P0 VIMNMX3.U32 R34, R34, R57, R34, PT              // fold l
    ISETP.EQ.U32.AND P1, PT, R34, RZ, P0                // any zero?
    @P1 BRA.U.ANY tp2_mha_sp0_poll                      // spin
    @P0 STG.E.128.STRONG.GPU desc[UR42][R30.64], RZ     // self-zero O[0..3]
    @P0 STG.E.128.STRONG.GPU desc[UR42][R30.64+0x80], RZ // self-zero O[4..7]
    @P4 STG.E.64.STRONG.GPU desc[UR42][R32.64+0x100], RZ // self-zero {m, l}
    FMNMX.FTZ R70, R28, R56, !PT                        // m_new
    FADD.FTZ R72, R28, -R70                             // m_cur - m_new
    FADD.FTZ R74, R56, -R70                             // m_ext - m_new
    MUFU.EX2 R72, R72                                   // w_cur
    MUFU.EX2 R74, R74                                   // w_ext
    FMUL.FTZ R29, R29, R72                              // l_cur *= w_cur
    FFMA.FTZ R29, R57, R74, R29                         // l_new
    MOV R28, R70                                        // m_cur = m_new
    MOV R73, R72                                        // w_cur hi
    MOV R75, R74                                        // w_ext hi
    @P0 FMUL2.FTZ R40, R40.F32x2.HI_LO, R72.F32x2.HI_LO // O[0:1] *= w_cur
    @P0 FMUL2.FTZ R42, R42.F32x2.HI_LO, R72.F32x2.HI_LO // O[2:3] *= w_cur
    @P0 FMUL2.FTZ R44, R44.F32x2.HI_LO, R72.F32x2.HI_LO // O[4:5] *= w_cur
    @P0 FMUL2.FTZ R46, R46.F32x2.HI_LO, R72.F32x2.HI_LO // O[6:7] *= w_cur
    @P0 FFMA2.FTZ R40, R60.F32x2.HI_LO, R74.F32x2.HI_LO, R40.F32x2.HI_LO // +ext[0:1]
    @P0 FFMA2.FTZ R42, R62.F32x2.HI_LO, R74.F32x2.HI_LO, R42.F32x2.HI_LO // +ext[2:3]
    @P0 FFMA2.FTZ R44, R64.F32x2.HI_LO, R74.F32x2.HI_LO, R44.F32x2.HI_LO // +ext[4:5]
    @P0 FFMA2.FTZ R46, R66.F32x2.HI_LO, R74.F32x2.HI_LO, R46.F32x2.HI_LO // +ext[6:7]
    UIADD3 UR60, UPT, UPT, UR60, -0x1, URZ              // --s
    UISETP.NE.U32.AND UP0, UPT, UR60, URZ, UPT          // s != 0?
    BRA.U UP0, tp2_mha_sp0_loop                         // next split
    MUFU.RCP R58, R29                                   // 1 / l_tot
    MOV R59, R58                                        // hi
    @P0 FMUL2.FTZ R40, R40.F32x2.HI_LO, R58.F32x2.HI_LO // O[0:1] /= l
    @P0 FMUL2.FTZ R42, R42.F32x2.HI_LO, R58.F32x2.HI_LO // O[2:3] /= l
    @P0 FMUL2.FTZ R44, R44.F32x2.HI_LO, R58.F32x2.HI_LO // O[4:5] /= l
    @P0 FMUL2.FTZ R46, R46.F32x2.HI_LO, R58.F32x2.HI_LO // O[6:7] /= l
    tp2_mha_store_attn:
    F2FP.BF16.F32.PACK_AB R40, R41, R40                 // pack [0:1]
    F2FP.BF16.F32.PACK_AB R41, R43, R42                 // pack [2:3]
    F2FP.BF16.F32.PACK_AB R42, R45, R44                 // pack [4:5]
    F2FP.BF16.F32.PACK_AB R43, R47, R46                 // pack [6:7]
    HSET2.BF16_V2.EQ.AND R22, R40, RZ.H0_H0, PT         // +0.0 check
    HSET2.BF16_V2.EQ.AND R23, R41, RZ.H0_H0, PT         // +0.0 check
    HSET2.BF16_V2.EQ.AND R25, R42, RZ.H0_H0, PT         // +0.0 check
    HSET2.BF16_V2.EQ.AND R26, R43, RZ.H0_H0, PT         // +0.0 check
    UIMAD UR37, UR48, 0x400, UR54                       // act_set + l*0x400
    UIADD3 UR37, UPT, UPT, UR37, 0x23000, URZ           // attn_out[l]
    ULEA UR37, UR49, UR37, 0x7                          // + hd * 128 B
    LOP3.LUT R40, R40, 0x80008000, R22, 0xf8, !PT       // canon
    LOP3.LUT R41, R41, 0x80008000, R23, 0xf8, !PT       // canon
    LOP3.LUT R42, R42, 0x80008000, R25, 0xf8, !PT       // canon
    LOP3.LUT R43, R43, 0x80008000, R26, 0xf8, !PT       // canon
    IADD3 R25, R24, UR37, RZ                            // off
    @P0 STG.E.128.STRONG.GPU [R25.U32+UR10], R40        // store 8 BF16 -> attn_out
    BRA.U tp2_tq_dequeue                                // done
    tp2_mha_w07_exit:
    ISETP.EQ.U32.AND P5, PT, RZ, UR18, P4               // restore W0..7 P5 (q==0 && lane==0)
    ULEA UR36, UR17, UR16, 0x3                          // &w07_save[warp] (+0x700)
    LDS.64 R24, [UR36+0x700]                            // restore {dyn_idx, ord}
    R2UR UR26, R24                                      // dyn_idx
    R2UR UR27, R25                                      // ord
    BRA.U tp2_tq_dequeue                                // back to tq

    // ---- STEP_END / DONE: 1-Atomic/CTA Argmax + Monotonic step_done (+0x080) -> Dual-Die Embed ----
    tp2_w811_step_end:
    MOV R32, UR26                                       // warp best_val
    MOV R33, UR27                                       // warp best_tok
    ULEA UR36, UR18, UR16, 0x3                          // UR16 + q*8
    @P4 STS.64 [UR36+0x7d0], R32                        // stage {val, tok}
    LDCU.64 UR26, c[0x3][0x240]                         // reset running best {-inf, 0xffffffff}
    MOV R25, UR30                                       // phase (hidden!)
    @P4 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR16+0x080], RZ  // arrive w811_bar
    tp2_w811_se_bar:
    SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR16+0x080], R25 // wait 4 warps
    @!P0 BRA.U.ANY tp2_w811_se_bar                      // spin
    ULOP3.LUT UR30, UR30, 0x80000000, URZ, 0x3c, !UPT   // flip w811_bar_phase
    UISETP.EQ.U32.AND UP2, UPT, UR47, 0x7, UPT          // KIND_DONE?
    UISETP.EQ.U32.AND UP1, UPT, UR18, URZ, UPT          // W8 reduces
    BRA.U !UP1, tp2_w811_se_not_last                    // W9..11 wait / exit
    @P5 SHF.L.U32 R24, R17, 0x3, RZ                     // lane * 8 B
    @P5 LDS.64 R32, [R24+UR16+0x7d0]                    // load 4 warps
    SHFL.BFLY PT, R34, R32, 0x2, 0x1f                   // xor 2 (val)
    SHFL.BFLY PT, R35, R33, 0x2, 0x1f                   // xor 2 (tok)
    ISETP.LT.U32.AND P2, PT, R35, R33, PT               // tie
    FSETP.EQ.FTZ.AND P2, PT, R34, R32, P2               // eq
    FSETP.GT.FTZ.OR  P2, PT, R34, R32, P2               // gt
    FSEL R32, R34, R32, P2                              // val
    SEL  R33, R35, R33, P2                              // tok
    SHFL.BFLY PT, R34, R32, 0x1, 0x1f                   // xor 1 (val)
    SHFL.BFLY PT, R35, R33, 0x1, 0x1f                   // xor 1 (tok)
    ISETP.LT.U32.AND P2, PT, R35, R33, PT               // tie
    FSETP.EQ.FTZ.AND P2, PT, R34, R32, P2               // eq
    FSETP.GT.FTZ.OR  P2, PT, R34, R32, P2               // gt
    FSEL R32, R34, R32, P2                              // val
    SEL  R33, R35, R33, P2                              // tok
    LOP3.LUT R33, R33, 0xffffffff, RZ, 0x3c, !PT        // ~tok
    FADD.FTZ R32, R32, RZ                               // canonicalize -0.0 -> +0.0 for tie-breaks
    SHF.R.S32.HI R34, RZ, 0x1f, R32                     // sign mask
    LOP3.LUT R34, R34, 0x80000000, RZ, 0xfc, !PT        // sortable flip
    LOP3.LUT R32, R32, R34, RZ, 0x3c, !PT               // sortable key(val)
    ULOP3.LUT UR35, UR52, 0x1, URZ, 0xc0, !UPT          // parity
    USHF.L.U32 UR36, UR35, 0x3, URZ                     // par * 8
    USHF.L.U32 UR37, UR35, 0x2, URZ                     // par * 4
    MOV R30, UR36                                       // amx off
    MOV R31, UR37                                       // arr off
    MOV R34, R33                                        // ~tok lo
    MOV R35, R32                                        // key hi
    MOV R25, 0x1                                        // inc = 1
    @P4 ATOMG.E.MAX.64.STRONG.GPU PT, R36, [R30.U32+UR10+0x700], R34 // 1 ATOMG/CTA
    LOP3.LUT R25, R36, 0x1, R36, 0xde, !PT              // R25 == 1 (RAW dep orders MAX before ADD!)
    @P4 ATOMG.E.ADD.STRONG.GPU PT, R36, [R31.U32+UR10+0x780], R25 // die_amx_arr
    @P4 IADD3 R36, R36, 0x1, RZ                         // arrived + 1
    @P4 ISETP.EQ.U32.AND P0, PT, R36, UR6, P4           // last CTA on die?
    @!P4 ISETP.NE.U32.AND P0, PT, RZ, RZ, PT            // clear lanes != 0
    VOTEU.ANY UP0, P0                                   // broadcast last_cta
    BRA.U UP0, tp2_w811_last_cta                        // cross-die exchange
    tp2_w811_se_not_last:
    BRA.U UP2, tp2_teardown                             // DONE -> teardown
    BRA.U tp2_w811_se_wait_step_done                    // wait step_done >= step+1
    tp2_w811_last_cta:
    UISETP.EQ.U32.AND UP1, UPT, UR52, URZ, UPT          // step == 0?
    UPLOP3.LUT UP1, UPT, UP1, UP2, UPT, 0xfc, 0x0       // step == 0 || DONE skips zero wait
    BRA.U UP1, tp2_w811_zero_ok                         // skip wait
    ULOP3.LUT UR38, UR52, 0xff, URZ, 0xc0, !UPT         // step & 0xff
    USHF.L.U32 UR38, UR38, 0x2, URZ                     // * 4 B
    MOV R27, UR38                                       // off
    tp2_w811_wait_zero:
    @P4 LDG.E.STRONG.GPU R36, [R27.U32+UR10+0x200]      // poll zero_done_arr
    ISETP.LT.U32.AND P0, PT, R36, UR6, P4               // < die_sms?
    @P0 BRA.U.ANY tp2_w811_wait_zero                    // spin
    tp2_w811_zero_ok:
    ULOP3.LUT UP5, URZ, UR2, 0x8000, URZ, 0xc0, !UPT    // prof?
    UISETP.EQ.U32.AND UP5, UPT, UR52, 0x1, UP5          // && step == 1
    BRA.U !UP5, tp2_w811_skip_tlm                       // skip
    CS2R.32 R34, SR_GLOBALTIMERLO                       // timer
    @P4 STG.E [RZ.U32+UR10+0xa88], R34                  // write t_lm_done
    tp2_w811_skip_tlm:
    LDG.E.64.STRONG.GPU R36, [R30.U32+UR10+0x700]       // own die best (all lanes)
    @P4 ATOMG.E.EXCH.64.STRONG.GPU PT, RZ, [R30.U32+UR8+0x680], R36 // publish own best to peer +0x680
    tp2_w811_wait_peer_best:
    LDG.E.64.STRONG.GPU R38, [R30.U32+UR10+0x680]       // sentinel-poll own +0x680 (written by peer!)
    LOP3.LUT P0, RZ, R38, R39, RZ, 0xfc, !PT            // (lo | hi) != 0 (~tok always non-zero!)
    @!P0 BRA.U.ANY tp2_w811_wait_peer_best              // exits once all 32 lanes read non-zero
    BRA.U !UP5, tp2_w811_skip_tamx                      // skip
    CS2R.32 R34, SR_GLOBALTIMERLO                       // timer
    @P4 STG.E [RZ.U32+UR10+0xa90], R34                  // write t_amx_done
    tp2_w811_skip_tamx:
    ISETP.GE.U32.AND P0, PT, R36, R38, PT               // lo: own ~tok >= peer ~tok?
    ISETP.GE.U32.AND.EX P0, PT, R37, R39, PT, P0        // 64b unsigned: own >= peer (lower tok wins)
    SEL R36, R36, R38, P0                               // winning ~tok
    LOP3.LUT R36, R36, 0xffffffff, RZ, 0x3c, !PT        // next_tok = ~~tok
    UISETP.EQ.U32.AND UP1, UPT, UR24, URZ, UPT          // Die 0 writes out_tokens
    BRA.U !UP1, tp2_w811_skip_tok_wr                    // Die 1 skips
    LDCU.64 UR40, c[0x0][0x3e0]                  // out_tokens ptr
    USHF.L.U32 UR46, UR52, 0x2, URZ                     // step * 4 B
    MOV R27, UR46                                       // off
    FENCE.VIEW.ASYNC.G {S- W0 R- B-}                    // drain prior writes (SB0)
    DEPBAR.LE SB0, 0x0                                  // wait SB0 completion
    ERRBAR                                              // drain warp LSU store buffer
    @P4 STG.E.STRONG.GPU [R27.U32+UR40], R36            // write out_tokens[step]
    tp2_w811_skip_tok_wr:
    BRA.U UP2, tp2_w811_done_publish                    // DONE -> publish & exit
    @P4 STG.E.64.STRONG.GPU [R30.U32+UR10+0x700], RZ    // clear own die_amx
    @P4 STG.E.64.STRONG.GPU [R30.U32+UR10+0x680], RZ    // clear own global_amx
    ULOP3.LUT UR38, UR52, 0xff, URZ, 0xc0, !UPT         // step & 0xff (hoisted for 17-cyc MOV->STG!)
    USHF.L.U32 UR38, UR38, 0x2, URZ                     // * 4 B
    MOV R27, UR38                                       // off (hoisted!)
    @P4 STG.E.STRONG.GPU    [R31.U32+UR10+0x780], RZ    // clear own die_amx_arr
    @P4 STG.E.STRONG.GPU    [R31.U32+UR10+0x800], RZ    // clear own both_amx_arr
    UISETP.EQ.U32.AND UP1, UPT, UR52, URZ, UPT          // step == 0?
    BRA.U UP1, tp2_w811_skip_zclr                       // skip zero_done clear
    @P4 STG.E.STRONG.GPU [R27.U32+UR10+0x200], RZ       // clear own zero_done_arr
    tp2_w811_skip_zclr:
    // Publish monotonic step_done = step + 1 (+0x080) BEFORE embed!
    UIADD3 UR40, UPT, UPT, UR52, 0x1, URZ               // next_step = step + 1
    MOV R35, UR40                                       // R35 = next_step
    FENCE.VIEW.ASYNC.G {S- W0 R- B-}                    // drain clears (SB0) before step_done!
    DEPBAR.LE SB0, 0x0                                  // wait SB0 completion
    ERRBAR                                              // drain warp LSU store buffer
    @P4 STG.E.STRONG.GPU [RZ.U32+UR10+0x080], R35       // monotonic step_done = step + 1!
    // Owner die of next_tok runs true 1-RTT dual-die embed!
    ULOP3.LUT UR41, UR40, 0x1, URZ, 0xc0, !UPT          // next_par
    R2UR UR38, R36                                      // next_tok
    UISETP.GE.U32.AND UP1, UPT, UR38, 0x6230, UPT       // >= 25,136 -> Die 1
    UMOV UR58, URZ                                      // owner = 0
    @UP1 UMOV UR58, 0x1                                 // owner = 1
    UISETP.EQ.U32.AND UP1, UPT, UR58, UR24, UPT         // am I owner die?
    BRA.U !UP1, tp2_w811_amx_ok                         // non-owner returns
    BRA.U tp2_emb_f8_dual                                     // owner writes BOTH dies!
    tp2_emb_ret:
    FENCE.VIEW.ASYNC.G {S- W0 R- B-}                    // drain embed writes (SB0)
    DEPBAR.LE SB0, 0x0                                  // wait SB0 completion
    ERRBAR                                              // drain warp LSU store buffer
    ULOP3.LUT UP5, URZ, UR2, 0x8000, URZ, 0xc0, !UPT    // prof?
    UISETP.EQ.U32.AND UP5, UPT, UR52, 0x1, UP5          // && step == 1
    BRA.U !UP5, tp2_w811_amx_ok                         // skip
    CS2R.32 R34, SR_GLOBALTIMERLO                       // timer
    @P4 STG.E [RZ.U32+UR10+0xa98], R34                  // write t_emb_done
    tp2_w811_amx_ok:
    ULOP3.LUT UP5, URZ, UR2, 0x8000, URZ, 0xc0, !UPT    // prof?
    UISETP.EQ.U32.AND UP5, UPT, UR24, URZ, UP5          // side == 0?
    UISETP.EQ.U32.AND UP5, UPT, UR52, 0x1, UP5          // step == 1?
    BRA.U !UP5, tp2_tq_dequeue                          // back to tq
    CS2R.32 R34, SR_GLOBALTIMERLO                       // timer
    @P4 STG.E [RZ.U32+UR10+0x0f80], R34                 // write t_end
    BRA.U tp2_tq_dequeue                                // next TaskDesc
    tp2_w811_se_wait_step_done:
    UIADD3 UR55, UPT, UPT, UR52, 0x1, URZ               // target = step + 1
    tp2_w811_sd_loop:
    @P4 LDG.E.STRONG.GPU R34, [RZ.U32+UR10+0x080]       // poll monotonic step_done
    ISETP.LT.U32.AND P0, PT, R34, UR55, P4              // < step + 1?
    @P0 BRA.U.ANY tp2_w811_sd_loop                      // spin
    BRA.U tp2_tq_dequeue                                // next TaskDesc
    tp2_w811_done_publish:
    UIADD3 UR40, UPT, UPT, UR52, 0x1, URZ               // n_steps
    MOV R35, UR40                                       // n_steps
    MOV R34, 0x1                                        // 1
    FENCE.VIEW.ASYNC.G {S- W0 R- B-}                    // drain prior writes (SB0) before DONE
    DEPBAR.LE SB0, 0x0                                  // wait SB0 completion
    ERRBAR                                              // drain warp LSU store buffer
    @P4 STG.E.STRONG.GPU [RZ.U32+UR10+0x080], R35       // step_done = n_steps
    @P4 STG.E.STRONG.GPU [RZ.U32+UR10+0x100], R34       // all_done = 1
    BRA.U tp2_teardown                                  // exit

    // =================================================================================================================
    // TEARDOWN: CTA Sync, TMEM Dealloc, Cooperative ActSet[last] & Header Reset (0x000..0x87f incl. +0x080 step_done!)
    // =================================================================================================================
    tp2_teardown:
    BAR.SYNC 0x0                                        // sync all 16 warps
    UISETP.EQ.U32.AND UP0, UPT, UR17, 0xc, UPT          // W12?
    UMOV UR21, 0xffff0000                               // ~0xffff
    LDC.64 R20, c[0x3][0x238]                           // dealloc masks
    ISETP.EQ.U32.AND P0, PT, R16, 0x180, PT             // tid == 384 (W12 lane 0)
    @UP0 UTCATOMSWS.AND URZ, UR21                       // free 512 TMEM cols
    @P0 ATOMS.AND RZ, [UR16-0x3ac], R20                 // clear col mask
    @P0 ATOMS.AND RZ, [UR16-0x3a8], R21                 // clear owner bit
    BAR.SYNC 0x0                                        // sync after dealloc
    CCTL.IVALL                                          // invalidate L1
    ISETP.EQ.U32.AND P5, PT, R16, RZ, PT                // tid == 0
    MOV R22, 0x1                                        // inc = 1
    @P5 ATOMG.E.ADD.STRONG.GPU PT, RZ, [RZ.U32+UR10+0x180], R22 // td_arr1
    tp2_td_wait1:
    @P5 LDG.E.STRONG.GPU R26, [RZ.U32+UR10+0x180]       // poll td_arr1
    ISETP.LT.U32.AND P0, PT, R26, UR6, P5               // < die_sms?
    @P0 BRA.U.ANY tp2_td_wait1                          // wait die CTAs
    BAR.SYNC 0x0                                        // sync
    LDS R25, [UR16+0x784]                               // my_rank
    ULOP3.LUT UR20, URZ, 0x1, UR0, 0x44, !UPT           // (n_steps - 1) & 1
    UIMAD UR20, UR20, 0x50000, URZ                      // * 0x50000
    UIADD3 UR20, UPT, UPT, UR20, 0x1000, URZ            // ActSet[last]
    SHF.L.U32 R25, R25, 0x9, RZ                         // rank * 512 u128s
    IADD3 R25, R25, R16, RZ                             // idx = rank*512 + tid
    USHF.L.U32 UR29, UR6, 0x9, URZ                      // stride = die_sms * 512
    tp2_td_zero_last:
    ISETP.LT.U32.AND P0, PT, R25, 0x5000, PT            // idx < 0x5000 (320 KiB/16B)
    SHF.L.U32 R28, R25, 0x4, RZ                         // idx * 16 B
    IADD3 R28, R28, UR20, RZ                            // ActSet[last] + off
    IADD3 R25, R25, UR29, RZ                            // idx += stride
    @P0 STG.E.128.STRONG.GPU [R28.U32+UR10], RZ         // zero 16 B
    @P0 BRA.U.ANY tp2_td_zero_last                      // next stripe
    FENCE.VIEW.ASYNC.G {S- W0 R- B-}                    // drain ActSet[last] zero STGs (SB0)
    DEPBAR.LE SB0, 0x0                                  // wait SB0 completion
    ERRBAR                                              // drain warp LSU store buffer
    BAR.SYNC 0x0                                        // sync
    @P5 ATOMG.E.ADD.STRONG.GPU PT, R23, [RZ.U32+UR10+0x1c0], R22 // td_arr2
    @P5 STS [UR16+0x7c0], R23                           // save order
    BAR.SYNC 0x0                                        // bcast order
    LDS R24, [UR16+0x7c0]                               // load order
    IADD3 R24, R24, 0x1, RZ                             // +1
    ISETP.NE.U32.AND P0, PT, R24, UR6, PT               // not last?
    @P0 EXIT                                            // exit
    ISETP.LT.U32.AND P0, PT, R16, 0x88, PT              // tid < 136 (0x880 B)
    SHF.L.U32 R26, R16, 0x4, RZ                         // tid * 16 B
    @P0 STG.E.128.STRONG.GPU [R26.U32+UR10], RZ         // clear header (incl. +0x080 step_done!)
    FENCE.VIEW.ASYNC.G {S- W0 R- B-}                    // drain header zero STGs (SB0)
    DEPBAR.LE SB0, 0x0                                  // wait SB0 completion
    ERRBAR                                              // drain warp LSU store buffer
    EXIT;                                               // exit

    // =================================================================================================================
    // COLD HELPERS (After EXIT: Escape Patcher, 1-RTT Dual-Die Embed, Sticky Backoffs, Last-Step Logit Write)
    // =================================================================================================================
    tp2_w15_poll3_bk:
    VOTE.ANY R25, PT, P3                                // ballot missing lanes
    POPC R27, R25                                       // missing lane count
    ISETP.LE.U32.AND P3, PT, R27, 0x4, PT               // <= 4 lanes?
    @P3 BRA.U.ANY tp2_w15_poll3                           // direct sticky tail re-poll!
    VOTEU.ANY UP5, P2                                   // seg2 missing?
    BRA.U UP5, tp2_w15_poll3_bk_s2                                // branch seg2
    VOTEU.ANY UP5, P1                                   // seg1 missing?
    BRA.U UP5, tp2_w15_poll3_bk_s1                                // branch seg1
    VOTE.ANY R25, PT, P0                                // ballot seg0
    MOV R27, R24                                        // seg0 addr
    BRA.U tp2_w15_poll3_bk_go                                     // pick lane
    tp2_w15_poll3_bk_s2:
    VOTE.ANY R25, PT, P2                                // ballot seg2
    IADD3 R27, R24, 0x400, RZ                          // seg2 addr
    BRA.U tp2_w15_poll3_bk_go                                     // pick lane
    tp2_w15_poll3_bk_s1:
    VOTE.ANY R25, PT, P1                                // ballot seg1
    IADD3 R27, R24, 0x200, RZ                          // seg1 addr
    tp2_w15_poll3_bk_go:
    FLO.U32 R28, R25                                    // highest missing lane
    ISETP.EQ.U32.AND P3, PT, R17, R28, PT               // select 1 missing lane
    tp2_w15_poll3_bk_spin:
    @P3 LDG.E.128.STRONG.GPU R44, [R27.U32+UR10] {S2 W0 R- B-} // quiet 1-lane into scratch!
    @P3 VIMNMX3.U16x2 R22, R44, R45, R46, PT {S4 W- R- B0} // min3 (wait B0)
    @P3 VIMNMX3.U16x2 R22, R22, 0x10001, R47, PT        // +w3
    @P3 ISETP.NE.U32.AND P3, PT, R22, 0x10001, P3       // still +0.0?
    @P3 BRA.U.ANY tp2_w15_poll3_bk_spin                           // spin 1 lane (R32..43 intact!)
    BRA.U tp2_w15_poll3                                   // sticky re-poll remaining!

    tp2_w15_poll_attn_bk:
    VOTE.ANY R25, PT, P3                                // ballot missing lanes
    POPC R27, R25                                       // missing lane count
    ISETP.LE.U32.AND P3, PT, R27, 0x4, PT               // <= 4 lanes?
    @P3 BRA.U.ANY tp2_w15_poll_attn                           // direct sticky tail re-poll!
    VOTEU.ANY UP5, P2                                   // seg2 missing?
    BRA.U UP5, tp2_w15_poll_attn_bk_s2                                // branch seg2
    VOTEU.ANY UP5, P1                                   // seg1 missing?
    BRA.U UP5, tp2_w15_poll_attn_bk_s1                                // branch seg1
    VOTE.ANY R25, PT, P0                                // ballot seg0
    MOV R27, R24                                        // seg0 addr
    BRA.U tp2_w15_poll_attn_bk_go                                     // pick lane
    tp2_w15_poll_attn_bk_s2:
    VOTE.ANY R25, PT, P2                                // ballot seg2
    IADD3 R27, R24, 0x200, RZ                          // seg2 addr
    BRA.U tp2_w15_poll_attn_bk_go                                     // pick lane
    tp2_w15_poll_attn_bk_s1:
    VOTE.ANY R25, PT, P1                                // ballot seg1
    IADD3 R27, R24, 0x100, RZ                          // seg1 addr
    tp2_w15_poll_attn_bk_go:
    FLO.U32 R28, R25                                    // highest missing lane
    ISETP.EQ.U32.AND P3, PT, R17, R28, PT               // select 1 missing lane
    tp2_w15_poll_attn_bk_spin:
    @P3 LDG.E.128.STRONG.GPU R44, [R27.U32+UR10] {S2 W0 R- B-} // quiet 1-lane into scratch!
    @P3 VIMNMX3.U16x2 R22, R44, R45, R46, PT {S4 W- R- B0} // min3 (wait B0)
    @P3 VIMNMX3.U16x2 R22, R22, 0x10001, R47, PT        // +w3
    @P3 ISETP.NE.U32.AND P3, PT, R22, 0x10001, P3       // still +0.0?
    @P3 BRA.U.ANY tp2_w15_poll_attn_bk_spin                           // spin 1 lane (R32..43 intact!)
    BRA.U tp2_w15_poll_attn                                   // sticky re-poll remaining!

    tp2_w15_poll_lm_bk:
    VOTE.ANY R25, PT, P3                                // ballot missing lanes
    POPC R27, R25                                       // missing lane count
    ISETP.LE.U32.AND P3, PT, R27, 0x4, PT               // <= 4 lanes?
    @P3 BRA.U.ANY tp2_w15_poll_lm                           // direct sticky tail re-poll!
    VOTEU.ANY UP5, P2                                   // seg2 missing?
    BRA.U UP5, tp2_w15_poll_lm_bk_s2                                // branch seg2
    VOTEU.ANY UP5, P1                                   // seg1 missing?
    BRA.U UP5, tp2_w15_poll_lm_bk_s1                                // branch seg1
    VOTE.ANY R25, PT, P0                                // ballot seg0
    MOV R27, R24                                        // seg0 addr
    BRA.U tp2_w15_poll_lm_bk_go                                     // pick lane
    tp2_w15_poll_lm_bk_s2:
    VOTE.ANY R25, PT, P2                                // ballot seg2
    IADD3 R27, R24, 0x400, RZ                          // seg2 addr
    BRA.U tp2_w15_poll_lm_bk_go                                     // pick lane
    tp2_w15_poll_lm_bk_s1:
    VOTE.ANY R25, PT, P1                                // ballot seg1
    IADD3 R27, R24, 0x200, RZ                          // seg1 addr
    tp2_w15_poll_lm_bk_go:
    FLO.U32 R28, R25                                    // highest missing lane
    ISETP.EQ.U32.AND P3, PT, R17, R28, PT               // select 1 missing lane
    tp2_w15_poll_lm_bk_spin:
    @P3 LDG.E.128.STRONG.GPU R44, [R27.U32+UR10] {S2 W0 R- B-} // quiet 1-lane into scratch!
    @P3 VIMNMX3.U16x2 R22, R44, R45, R46, PT {S4 W- R- B0} // min3 (wait B0)
    @P3 VIMNMX3.U16x2 R22, R22, 0x10001, R47, PT        // +w3
    @P3 ISETP.NE.U32.AND P3, PT, R22, 0x10001, P3       // still +0.0?
    @P3 BRA.U.ANY tp2_w15_poll_lm_bk_spin                           // spin 1 lane (R32..43 intact!)
    BRA.U tp2_w15_poll_lm                                   // sticky re-poll remaining!

    tp2_w13_poll_mlp1_bk:
    VOTE.ANY R25, PT, P3                                // ballot missing lanes
    POPC R27, R25                                       // missing lane count
    ISETP.LE.U32.AND P3, PT, R27, 0x4, PT               // <= 4 lanes?
    @P3 BRA.U.ANY tp2_w13_poll_mlp1                           // direct sticky tail re-poll!
    VOTEU.ANY UP5, P2                                   // seg2 missing?
    BRA.U UP5, tp2_w13_poll_mlp1_bk_s2                                // branch seg2
    VOTEU.ANY UP5, P1                                   // seg1 missing?
    BRA.U UP5, tp2_w13_poll_mlp1_bk_s1                                // branch seg1
    VOTE.ANY R25, PT, P0                                // ballot seg0
    MOV R27, R24                                        // seg0 addr
    BRA.U tp2_w13_poll_mlp1_bk_go                                     // pick lane
    tp2_w13_poll_mlp1_bk_s2:
    VOTE.ANY R25, PT, P2                                // ballot seg2
    IADD3 R27, R24, 0x400, RZ                          // seg2 addr
    BRA.U tp2_w13_poll_mlp1_bk_go                                     // pick lane
    tp2_w13_poll_mlp1_bk_s1:
    VOTE.ANY R25, PT, P1                                // ballot seg1
    IADD3 R27, R24, 0x200, RZ                          // seg1 addr
    tp2_w13_poll_mlp1_bk_go:
    FLO.U32 R28, R25                                    // highest missing lane
    ISETP.EQ.U32.AND P3, PT, R17, R28, PT               // select 1 missing lane
    tp2_w13_poll_mlp1_bk_spin:
    @P3 LDG.E.128.STRONG.GPU R44, [R27.U32+UR10] {S2 W0 R- B-} // quiet 1-lane into scratch!
    @P3 VIMNMX3.U16x2 R22, R44, R45, R46, PT {S4 W- R- B0} // min3 (wait B0)
    @P3 VIMNMX3.U16x2 R22, R22, 0x10001, R47, PT        // +w3
    @P3 ISETP.NE.U32.AND P3, PT, R22, 0x10001, P3       // still +0.0?
    @P3 BRA.U.ANY tp2_w13_poll_mlp1_bk_spin                           // spin 1 lane (R32..43 intact!)
    BRA.U tp2_w13_poll_mlp1                                   // sticky re-poll remaining!

    tp2_w13_poll_lnp_bk:
    VOTE.ANY R25, PT, P3                                // ballot missing lanes
    POPC R27, R25                                       // missing lane count
    ISETP.LE.U32.AND P3, PT, R27, 0x4, PT               // <= 4 lanes?
    @P3 BRA.U.ANY tp2_w13_poll_lnp                           // direct sticky tail re-poll!
    VOTEU.ANY UP5, P1                                   // pair1 missing?
    BRA.U UP5, tp2_w13_poll_lnp_bk_p1                                // branch pair1
    VOTE.ANY R25, PT, P0                                // ballot pair0
    MOV R27, R26                                        // pair0 addr
    BRA.U tp2_w13_poll_lnp_bk_go                                     // pick lane
    tp2_w13_poll_lnp_bk_p1:
    VOTE.ANY R25, PT, P1                                // ballot pair1
    IADD3 R27, R26, 0x100, RZ                           // pair1 addr
    tp2_w13_poll_lnp_bk_go:
    FLO.U32 R28, R25                                    // highest missing lane
    ISETP.EQ.U32.AND P3, PT, R17, R28, PT               // select 1 missing lane
    tp2_w13_poll_lnp_bk_spin:
    @P3 LDG.E.64.STRONG.GPU R44, [R27.U32+UR10] {S2 W0 R- B-} // quiet 1-lane into scratch!
    @P3 VIMNMX3.U32 R22, R44, R45, R45, PT {S7 W- R- B0} // sentinel (wait B0)
    @P3 ISETP.EQ.U32.AND P3, PT, R22, RZ, P3            // still 0?
    @P3 BRA.U.ANY tp2_w13_poll_lnp_bk_spin                           // spin 1 lane (R32..35 intact!)
    BRA.U tp2_w13_poll_lnp                                   // sticky re-poll remaining!

    tp2_w13_poll_lnf_bk:
    VOTE.ANY R25, PT, P3                                // ballot missing lanes
    POPC R27, R25                                       // missing lane count
    ISETP.LE.U32.AND P3, PT, R27, 0x4, PT               // <= 4 lanes?
    @P3 BRA.U.ANY tp2_w13_poll_lnf                           // direct sticky tail re-poll!
    VOTEU.ANY UP5, P1                                   // pair1 missing?
    BRA.U UP5, tp2_w13_poll_lnf_bk_p1                                // branch pair1
    VOTE.ANY R25, PT, P0                                // ballot pair0
    MOV R27, R26                                        // pair0 addr
    BRA.U tp2_w13_poll_lnf_bk_go                                     // pick lane
    tp2_w13_poll_lnf_bk_p1:
    VOTE.ANY R25, PT, P1                                // ballot pair1
    IADD3 R27, R26, 0x100, RZ                           // pair1 addr
    tp2_w13_poll_lnf_bk_go:
    FLO.U32 R28, R25                                    // highest missing lane
    ISETP.EQ.U32.AND P3, PT, R17, R28, PT               // select 1 missing lane
    tp2_w13_poll_lnf_bk_spin:
    @P3 LDG.E.64.STRONG.GPU R44, [R27.U32+UR10] {S2 W0 R- B-} // quiet 1-lane into scratch!
    @P3 VIMNMX3.U32 R22, R44, R45, R45, PT {S7 W- R- B0} // sentinel (wait B0)
    @P3 ISETP.EQ.U32.AND P3, PT, R22, RZ, P3            // still 0?
    @P3 BRA.U.ANY tp2_w13_poll_lnf_bk_spin                           // spin 1 lane (R32..35 intact!)
    BRA.U tp2_w13_poll_lnf                                   // sticky re-poll remaining!


    tp2_mha_poll_q_bk:
    VOTE.ANY R40, PT, P3                                // ballot missing Q lanes
    POPC R41, R40                                       // missing count
    ISETP.LE.U32.AND P5, PT, R41, 0x8, PT               // <= 8 lanes? (P5 free in MHA!)
    @P5 BRA.U.ANY tp2_mha_poll_q                        // direct sticky tail re-poll!
    FLO.U32 R42, R40                                    // highest missing Q lane
    ISETP.EQ.U32.AND P5, PT, R17, R42, PT               // select 1 missing lane
    tp2_mha_poll_q_spin:
    @P5 LDG.E.128.STRONG.GPU R76, [R25.U32+UR10] {S2 W0 R- B-} // quiet 1-lane into scratch R76..79!
    @P5 VIMNMX3.U16x2 R40, R76, R77, R78, PT {S4 W- R- B0} // min3 (wait B0)
    @P5 VIMNMX3.U16x2 R40, R40, 0x10001, R79, PT        // +w3
    @P5 ISETP.NE.U32.AND P5, PT, R40, 0x10001, P5       // still +0.0?
    @P5 BRA.U.ANY tp2_mha_poll_q_spin                   // spin 1 lane (R72..75 intact!)
    BRA.U tp2_mha_poll_q                                // sticky re-poll remaining!

    tp2_epi_lm_wr_cold:
    SHF.L.U32 R26, R25, 0x2, RZ                         // tok * 4 B (cold last step only!)
    IADD3 R26, P2, PT, R26, UR46, RZ                    // lo
    IADD3.X R27, PT, PT, RZ, UR47, RZ, P2, !PT          // hi
    @P6 STG.E.STRONG.GPU [R26.64], R32                  // write FP32 logit
    BRA.U tp2_epi_lm_after_wr                           // rejoin LM loop

    // ---- Cold W0..7 Direct-TMEM Lossless Escape Patcher (0 skipped escapes) ----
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

    // ---- Cold True 1-RTT Hoisted F8C12 Dual-Die Embed (FADD2/FMUL2, peer-first, deferred h_buf[0]!) ----
    tp2_emb_f8_dual:
    LDCU.64 UR36, c[0x0][0x3b0]                       // UR36:37 = aux base ptr
    LDCU UR58, c[0x0][0x3f4]                          // base pos
    UIADD3 UR58, UPT, UPT, UR58, UR40, URZ              // next_pos = pos + next_step
    LDS R28, [UR16+0x468]                               // aux_offs[10] = wpe
    LDS R29, [UR16+0x470]                               // aux_offs[12] = ln_w_all
    UIMAD UR58, UR58, 0x600, URZ                        // next_pos * 0x600
    IADD3 R28, R28, UR58, RZ                            // wpe[next_pos] base off
    SHF.L.U32 R24, R17, 0x4, RZ                         // R24 = lane * 16 B
    IADD3 R28, R28, R24, RZ                             // wpe + lane*16
    IADD3 R29, R29, R24, RZ                             // ln_1_w[0] + lane*16
    LDG.E.128 R72, [R28.U32+UR36] {S1 W0 R- B-}       // hoist wpe seg0 (W0)
    LDG.E.128 R76, [R28.U32+UR36+0x200] {S1 W1 R- B-} // hoist wpe seg1 (W1)
    LDG.E.128 R80, [R28.U32+UR36+0x400] {S1 W2 R- B-} // hoist wpe seg2 (W2)
    LDG.E.128 R84, [R29.U32+UR36] {S1 W0 R- B-}       // hoist ln_1_w seg0 (W0)
    LDG.E.128 R88, [R29.U32+UR36+0x200] {S1 W1 R- B-} // hoist ln_1_w seg1 (W1)
    LDG.E.128 R92, [R29.U32+UR36+0x400] {S1 W2 R- B-} // hoist ln_1_w seg2 (W2)
    USHF.L.U32 UR50, UR24, 0x3, URZ                     // side * 8 B
    UIMAD UR47, UR24, -0x6230, UR38                     // local_tok = tok - side*25136 (preserve UR44:45!)
    USHF.R.U32.HI UR46, URZ, 0x4, UR47                  // tile = local_tok >> 4
    ULOP3.LUT UR47, UR47, 0xf, URZ, 0xc0, !UPT          // row = local_tok & 15
    USHF.R.U32.HI UR56, URZ, 0x2, UR47                  // wq = row >> 2
    ULOP3.LUT UR57, UR47, 0x3, URZ, 0xc0, !UPT          // r4 = row & 3
    LDCU.64 UR38, c[0x0][UR50+0x3a0]                   // em_own
    LDCU.64 UR48, c[0x0][UR50+0x390]                    // lm/w_own
    UIMAD.WIDE.U32 UR48, UR46, 0x4800, UR48             // &lm_own[tile]
    UIMAD.WIDE.U32 UR50, UR5, 0x20, UR38                // esc_pool_own (LM only!)
    UMOV UR36, UR46                                     // lm_stage_idx = tile
    USHF.L.U32 UR36, UR36, 0x5, URZ                     // * 32 B
    ULEA UR36, UR56, UR36, 0x3                          // + wq * 8 B
    MOV R24, UR36                                       // meta off
    IADD3 R24, P0, PT, R24, UR38, RZ                    // meta lo
    IADD3.X R25, PT, PT, RZ, UR39, RZ, P0, !PT          // meta ptr
    LDG.E.64 R24, [R24.64] {S2 W3 R- B-}              // load meta (W3) — true 1-RTT!
    USHF.L.U32 UR58, UR56, 0x5, URZ                     // wq * 32
    LOP3.LUT R35, R17, 0x10, RZ, 0xc0, !PT              // bit 4
    SHF.R.U32.HI R35, RZ, 0x4, R35                      // wrel = (lane>>4)&1
    LOP3.LUT R37, R17, 0x8, RZ, 0xc0, !PT               // bit 3
    SHF.R.U32.HI R37, RZ, 0x3, R37                      // half = (lane>>3)&1
    LOP3.LUT R36, R17, 0x7, RZ, 0xc0, !PT               // j = lane & 7
    SHF.L.U32 R38, R36, 0x2, RZ                         // j * 4
    IADD3 R39, R38, UR58, RZ                            // 32*wq + 4*j
    IADD3 R39, R39, UR57, RZ                            // tmem_lane
    SHF.L.U32 R41, R39, 0x5, RZ                         // tmem_lane * 32
    SHF.L.U32 R43, R35, 0x4, RZ                         // wrel * 16
    SHF.L.U32 R44, R37, 0x3, RZ                         // half * 8
    IADD3 R41, R41, R43, RZ                             // low_off
    IADD3 R41, R41, R44, RZ                             // low_off(k=0)
    SHF.L.U32 R45, R39, 0x4, RZ                         // tmem_lane * 16
    SHF.L.U32 R46, R35, 0x3, RZ                         // wrel * 8
    IADD3 R45, R45, R46, RZ                             // nib_off
    IADD3 R45, R45, 0x1000, RZ                          // nib_off(k=0)
    IADD3 R64, P0, PT, R41, UR48, RZ                    // k=0 low lo
    IADD3.X R65, PT, PT, RZ, UR49, RZ, P0, !PT          // k=0 low ptr
    IADD3 R66, P0, PT, R45, UR48, RZ                    // k=0 nib lo
    IADD3.X R67, PT, PT, RZ, UR49, RZ, P0, !PT          // k=0 nib ptr
    LDG.E.64 R40, [R64.64] {S1 W4 R- B-}              // wte b0 low (W4)
    LDG.E.64 R42, [R66.64] {S1 W4 R- B-}              // wte b0 nib (W4)
    LDG.E.64 R54, [R64.64+0x1800] {S1 W5 R- B-}       // wte b1 low (W5)
    LDG.E.64 R56, [R66.64+0x1800] {S1 W5 R- B-}       // wte b1 nib (W5)
    LDG.E.64 R58, [R64.64+0x3000] {S1 W4 R- B-}       // wte b2 low (W4)
    LDG.E.64 R60, [R66.64+0x3000] {S1 W4 R- B-}       // wte b2 nib (W4)
    R2UR UR60, R24 {S2 W- R- B3}                      // UR60 = esc_off (wait B3)
    R2UR UR61, R25                                      // UR61 = (hb<<24) | esc_cnt
    USHF.R.U32.HI UR38, URZ, 0x18, UR61                 // hb byte
    UIMAD UR38, UR38, 0x01010101, URZ                   // hb4 replicated
    ULOP3.LUT UR37, UR61, 0xffffff, URZ, 0xc0, !UPT     // esc_cnt
    ISETP.LT.U32.AND P0, PT, R17, UR37, PT              // lane < esc_cnt?
    IADD3 R34, R17, UR60, RZ                            // esc_off + lane
    MOV R30, UR50                                       // esc_pool lo
    MOV R31, UR51                                       // esc_pool hi
    IMAD.WIDE.U32 R30, R34, 0x4, R30                    // &esc_pool[esc_off+lane]
    @P0 LDG.E R29, [R30.64] {S2 W3 R- B-}             // prefetch batch-0 escapes (W3)!
    ISETP.NE.U32.AND P3, PT, R37, RZ, PT                // P3 = (half != 0)
    MOV R52, UR38                                       // R52 = hb4
    SHF.L.U32 R38, R17, 0x4, RZ                         // lane * 16 B
    SHF.R.W.U32 R48, R42, 0x4, R42 {S1 W- R- B4}      // b0 odd nib lo (wait B4)
    SHF.R.W.U32 R49, R43, 0x4, R43                      // b0 odd nib hi
    SEL R50, R48, R42, P3                               // b0 pick nib lo
    SEL R51, R49, R43, P3                               // b0 pick nib hi
    LOP3.LUT R50, R50, 0x87878787, RZ, 0xc0, !PT        // b0 mask nib lo
    LOP3.LUT R51, R51, 0x87878787, RZ, 0xc0, !PT        // b0 mask nib hi
    IADD3 R50, R50, R52, RZ                             // b0 += hb4
    IADD3 R51, R51, R52, RZ                             // b0 += hb4
    PRMT R44, R40.reuse, 0x5140, R50.reuse              // b0 [0:1]
    PRMT R45, R40, 0x7362, R50                          // b0 [2:3]
    PRMT R46, R41.reuse, 0x5140, R51.reuse              // b0 [4:5]
    PRMT R47, R41, 0x7362, R51                          // b0 [6:7]
    STS.128 [R38+UR16+0x0800], R44                      // wte b0 -> SMEM +0x0800
    SHF.R.W.U32 R48, R56, 0x4, R56 {S1 W- R- B5}      // b1 odd nib lo (wait B5)
    SHF.R.W.U32 R49, R57, 0x4, R57                      // b1 odd nib hi
    SEL R50, R48, R56, P3                               // b1 pick nib lo
    SEL R51, R49, R57, P3                               // b1 pick nib hi
    LOP3.LUT R50, R50, 0x87878787, RZ, 0xc0, !PT        // b1 mask nib lo
    LOP3.LUT R51, R51, 0x87878787, RZ, 0xc0, !PT        // b1 mask nib hi
    IADD3 R50, R50, R52, RZ                             // b1 += hb4
    IADD3 R51, R51, R52, RZ                             // b1 += hb4
    PRMT R44, R54.reuse, 0x5140, R50.reuse              // b1 [0:1]
    PRMT R45, R54, 0x7362, R50                          // b1 [2:3]
    PRMT R46, R55.reuse, 0x5140, R51.reuse              // b1 [4:5]
    PRMT R47, R55, 0x7362, R51                          // b1 [6:7]
    STS.128 [R38+UR16+0x0a00], R44                      // wte b1 -> SMEM +0x0a00
    SHF.R.W.U32 R48, R60, 0x4, R60                      // b2 odd nib lo
    SHF.R.W.U32 R49, R61, 0x4, R61                      // b2 odd nib hi
    SEL R50, R48, R60, P3                               // b2 pick nib lo
    SEL R51, R49, R61, P3                               // b2 pick nib hi
    LOP3.LUT R50, R50, 0x87878787, RZ, 0xc0, !PT        // b2 mask nib lo
    LOP3.LUT R51, R51, 0x87878787, RZ, 0xc0, !PT        // b2 mask nib hi
    IADD3 R50, R50, R52, RZ                             // b2 += hb4
    IADD3 R51, R51, R52, RZ                             // b2 += hb4
    PRMT R44, R58.reuse, 0x5140, R50.reuse              // b2 [0:1]
    PRMT R45, R58, 0x7362, R50                          // b2 [2:3]
    PRMT R46, R59.reuse, 0x5140, R51.reuse              // b2 [4:5]
    PRMT R47, R59, 0x7362, R51                          // b2 [6:7]
    STS.128 [R38+UR16+0x0c00], R44                      // wte b2 -> SMEM +0x0c00
    // 1-pass 32-lane escape patch into SMEM +0x0800 (ZERO skipped escapes!)
    UIADD3 UR38, UPT, UPT, UR16, 0x0800, URZ            // wte SMEM base (+0x0800)
    UISETP.NE.U32.AND UP1, UPT, UR37, URZ, UPT          // any escapes?
    BRA.U !UP1, tp2_emb_esc_done                        // 0 escapes -> skip loop + B3!
    MOV R33, R17                                        // esc idx = lane (batch 0 in R29!)
    BRA.U tp2_emb_esc_apply                             // consume prefetched batch 0
    tp2_emb_esc_loop:
    ISETP.LT.U32.AND P0, PT, R33, UR37, PT              // idx < esc_cnt?
    VOTEU.ANY UP1, P0                                   // any lane left?
    BRA.U !UP1, tp2_emb_esc_done                        // done
    IADD3 R34, R33, UR60, RZ                            // esc_off + idx
    MOV R30, UR50                                       // esc_pool lo
    MOV R31, UR51                                       // esc_pool hi
    IMAD.WIDE.U32 R30, R34, 0x4, R30                    // &esc_pool[idx]
    @P0 LDG.E R29, [R30.64] {S2 W3 R- B-}             // load next batch (W3)
    tp2_emb_esc_apply:
    SHF.R.U32.HI R36, RZ, 0xc, R29 {S4 W- R- B3}      // entry >> 12 (wait B3)
    LOP3.LUT R36, R36, 0x3, RZ, 0xc0, !PT               // row4
    ISETP.EQ.U32.AND P2, PT, R36, UR57, P0              // row4 == my r4?
    LOP3.LUT R37, R29, 0xfff, RZ, 0xc0, !PT             // elem idx
    SHF.R.U32.HI R38, RZ, 0x10, R29                     // exact BF16
    SHF.L.U32 R37, R37, 0x1, RZ                         // byte off
    IADD3 R37, R37, UR38, RZ                            // SMEM dst
    @P2 STS.U16 [R37], R38                              // patch exact BF16
    IADD3 R33, R33, 0x20, RZ                            // idx += 32
    BRA.U tp2_emb_esc_loop                              // next 32 escapes
    tp2_emb_esc_done:
    ISETP.EQ.U32.AND P3, PT, RZ, UR18, P4               // restore P3 = (q==0 && lane0)
    ISETP.LT.U32.AND P5, PT, R17, 0x4, PT               // restore P5 = (lane < 4)
    UIADD3 UR40, UPT, UPT, UR52, 0x1, URZ               // next_step
    ULOP3.LUT UR41, UR40, 0x1, URZ, 0xc0, !UPT          // next_par
    UIMAD UR54, UR41, 0x50000, URZ                      // next_par * 0x50000
    UIADD3 UR54, UPT, UPT, UR54, 0x1000, URZ            // ActSet[next]
    UIADD3 UR55, UPT, UPT, UR54, 0x04000, URZ           // h_buf[0]
    UIADD3 UR59, UPT, UPT, UR54, 0x05000, URZ           // h_scaled[0]
    SHF.L.U32 R28, R17, 0x4, RZ                         // lane * 16 B
    IADD3 R39, R28, UR59, RZ                            // h_scaled dst off
    SHF.L.U32 R30, R17, 0x5, RZ                         // R30 = lane * 32 B (SMEM h spill!)
    IADD3 R37, R30, UR55, RZ                            // h_buf dst off
    SHF.R.U32.HI R38, RZ, 0x1, R17                      // lane >> 1
    SHF.L.U32 R38, R38, 0x3, RZ                         // pair * 8 B
    IADD3 R38, R38, UR54, RZ                            // ln_part dst off (+0x100)
    LOP3.LUT R35, R17, 0x1, RZ, 0xc0, !PT               // lane & 1
    ISETP.EQ.U32.AND P6, PT, R35, RZ, PT                // P6 = even lane
    // ---- embed seg 0 (FADD2/FMUL2, 4-reg HSET2, peer-first h_scaled/ln_part!) ----
    LDS.128 R40, [R28+UR16+0x0800]                      // wte seg0
    LOP3.LUT R49, R40, 0xffff0000, RZ, 0xc0, !PT           // wte[1]
    SHF.L.U32 R48, R40, 0x10, RZ                        // wte[0]
    LOP3.LUT R35, R72, 0xffff0000, RZ, 0xc0, !PT {S4 W- R- B0} // wpe[1] (wait B0)
    SHF.L.U32 R34, R72, 0x10, RZ                   // wpe[0]
    LOP3.LUT R51, R41, 0xffff0000, RZ, 0xc0, !PT           // wte[3]
    SHF.L.U32 R50, R41, 0x10, RZ                        // wte[2]
    LOP3.LUT R45, R73, 0xffff0000, RZ, 0xc0, !PT // wpe[3] (pair R44:45)
    SHF.L.U32 R44, R73, 0x10, RZ                 // wpe[2]
    FADD2.FTZ R48, R48.F32x2.HI_LO, R34.F32x2.HI_LO       // h[0:1] = wte + wpe
    FADD2.FTZ R50, R50.F32x2.HI_LO, R44.F32x2.HI_LO       // h[2:3] = wte + wpe
    LOP3.LUT R53, R42, 0xffff0000, RZ, 0xc0, !PT           // wte[5]
    SHF.L.U32 R52, R42, 0x10, RZ                        // wte[4]
    LOP3.LUT R35, R74, 0xffff0000, RZ, 0xc0, !PT // wpe[5]
    SHF.L.U32 R34, R74, 0x10, RZ                 // wpe[4]
    LOP3.LUT R55, R43, 0xffff0000, RZ, 0xc0, !PT           // wte[7]
    SHF.L.U32 R54, R43, 0x10, RZ                        // wte[6]
    LOP3.LUT R45, R75, 0xffff0000, RZ, 0xc0, !PT // wpe[7] (pair R44:45)
    SHF.L.U32 R44, R75, 0x10, RZ                 // wpe[6]
    FADD2.FTZ R52, R52.F32x2.HI_LO, R34.F32x2.HI_LO       // h[4:5] = wte + wpe
    FADD2.FTZ R54, R54.F32x2.HI_LO, R44.F32x2.HI_LO       // h[6:7] = wte + wpe
    LOP3.LUT R35, R84, 0xffff0000, RZ, 0xc0, !PT   // lnw[1]
    SHF.L.U32 R34, R84, 0x10, RZ                   // lnw[0]
    LOP3.LUT R45, R85, 0xffff0000, RZ, 0xc0, !PT // lnw[3] (pair R44:45)
    SHF.L.U32 R44, R85, 0x10, RZ                 // lnw[2]
    FMUL2.FTZ R34, R48.F32x2.HI_LO, R34.F32x2.HI_LO       // hs[0:1]
    FMUL2.FTZ R44, R50.F32x2.HI_LO, R44.F32x2.HI_LO       // hs[2:3]
    LOP3.LUT R47, R86, 0xffff0000, RZ, 0xc0, !PT // lnw[5] (pair R46:47)
    SHF.L.U32 R46, R86, 0x10, RZ                 // lnw[4]
    F2FP.BF16.F32.PACK_AB R68, R35, R34                   // pack [0:1]
    F2FP.BF16.F32.PACK_AB R69, R45, R44                   // pack [2:3]
    LOP3.LUT R35, R87, 0xffff0000, RZ, 0xc0, !PT // lnw[7]
    SHF.L.U32 R34, R87, 0x10, RZ                 // lnw[6]
    FMUL2.FTZ R46, R52.F32x2.HI_LO, R46.F32x2.HI_LO       // hs[4:5] (pair R46:47)
    FMUL2.FTZ R34, R54.F32x2.HI_LO, R34.F32x2.HI_LO       // hs[6:7]
    F2FP.BF16.F32.PACK_AB R70, R47, R46                   // pack [4:5]
    F2FP.BF16.F32.PACK_AB R71, R35, R34                   // pack [6:7]
    HSET2.BF16_V2.EQ.AND R34, R68, RZ.H0_H0, PT           // +0.0 [0:1] (4-reg!)
    HSET2.BF16_V2.EQ.AND R35, R69, RZ.H0_H0, PT           // +0.0 [2:3]
    HSET2.BF16_V2.EQ.AND R36, R70, RZ.H0_H0, PT           // +0.0 [4:5]
    HSET2.BF16_V2.EQ.AND R44, R71, RZ.H0_H0, PT           // +0.0 [6:7]
    LOP3.LUT R68, R68, 0x80008000, R34, 0xf8, !PT         // canon [0:1]
    LOP3.LUT R69, R69, 0x80008000, R35, 0xf8, !PT         // canon [2:3]
    LOP3.LUT R70, R70, 0x80008000, R36, 0xf8, !PT         // canon [4:5]
    LOP3.LUT R71, R71, 0x80008000, R44, 0xf8, !PT         // canon [6:7]
    STG.E.128.STRONG.GPU [R39.U32+UR8],  R68      // h_scaled[0] peer FIRST!
    STG.E.128.STRONG.GPU [R39.U32+UR10], R68      // h_scaled[0] own
    FADD.FTZ R40, R48, R49                                // s1 01
    FADD.FTZ R41, R50, R51                                // s1 23
    FADD.FTZ R42, R52, R53                                // s1 45
    FADD.FTZ R43, R54, R55                                // s1 67
    FADD.FTZ R40, R40, R41                                // s1 0..3
    FADD.FTZ R42, R42, R43                                // s1 4..7
    FMUL.FTZ R41, R48, R48                                // s2
    FADD.FTZ R40, R40, R42                                // s1(8)
    FFMA.FTZ R41, R49, R49, R41                           // s2
    FFMA.FTZ R41, R50, R50, R41                           // s2
    FFMA.FTZ R41, R51, R51, R41                           // s2
    FFMA.FTZ R41, R52, R52, R41                           // s2
    FFMA.FTZ R41, R53, R53, R41                           // s2
    FFMA.FTZ R41, R54, R54, R41                           // s2
    FFMA.FTZ R41, R55, R55, R41                           // s2(8)
    SHFL.DOWN PT, R42, R40, 0x1, 0x1f                     // pair s1
    SHFL.DOWN PT, R43, R41, 0x1, 0x1f                     // pair s2
    FADD.FTZ R40, R40, R42                                // s1(16)
    FADD.FTZ R41, R41, R43                                // s2(16)
    FADD2.FTZ.RM R40, R40.F32x2.HI_LO, -0.0               // canon {s1,s2}
    @P6 STG.E.64.STRONG.GPU [R38.U32+UR8+0x100],  R40  // ln_part[0] peer FIRST!
    @P6 STG.E.64.STRONG.GPU [R38.U32+UR10+0x100], R40  // ln_part[0] own
    FADD2.FTZ.RM R96, R48.F32x2.HI_LO, -0.0       // defer canon h_buf[0] k=0 [0:1]
    FADD2.FTZ.RM R98, R50.F32x2.HI_LO, -0.0     // defer canon h_buf[0] k=0 [2:3]
    FADD2.FTZ.RM R100, R52.F32x2.HI_LO, -0.0     // defer canon h_buf[0] k=0 [4:5]
    FADD2.FTZ.RM R102, R54.F32x2.HI_LO, -0.0     // defer canon h_buf[0] k=0 [6:7]
    // ---- embed seg 1 (FADD2/FMUL2, 4-reg HSET2, peer-first h_scaled/ln_part!) ----
    LDS.128 R40, [R28+UR16+0x0a00]                      // wte seg1
    LOP3.LUT R49, R40, 0xffff0000, RZ, 0xc0, !PT           // wte[1]
    SHF.L.U32 R48, R40, 0x10, RZ                        // wte[0]
    LOP3.LUT R35, R76, 0xffff0000, RZ, 0xc0, !PT {S4 W- R- B1} // wpe[1] (wait B1)
    SHF.L.U32 R34, R76, 0x10, RZ                   // wpe[0]
    LOP3.LUT R51, R41, 0xffff0000, RZ, 0xc0, !PT           // wte[3]
    SHF.L.U32 R50, R41, 0x10, RZ                        // wte[2]
    LOP3.LUT R45, R77, 0xffff0000, RZ, 0xc0, !PT // wpe[3] (pair R44:45)
    SHF.L.U32 R44, R77, 0x10, RZ                 // wpe[2]
    FADD2.FTZ R48, R48.F32x2.HI_LO, R34.F32x2.HI_LO       // h[0:1] = wte + wpe
    FADD2.FTZ R50, R50.F32x2.HI_LO, R44.F32x2.HI_LO       // h[2:3] = wte + wpe
    LOP3.LUT R53, R42, 0xffff0000, RZ, 0xc0, !PT           // wte[5]
    SHF.L.U32 R52, R42, 0x10, RZ                        // wte[4]
    LOP3.LUT R35, R78, 0xffff0000, RZ, 0xc0, !PT // wpe[5]
    SHF.L.U32 R34, R78, 0x10, RZ                 // wpe[4]
    LOP3.LUT R55, R43, 0xffff0000, RZ, 0xc0, !PT           // wte[7]
    SHF.L.U32 R54, R43, 0x10, RZ                        // wte[6]
    LOP3.LUT R45, R79, 0xffff0000, RZ, 0xc0, !PT // wpe[7] (pair R44:45)
    SHF.L.U32 R44, R79, 0x10, RZ                 // wpe[6]
    FADD2.FTZ R52, R52.F32x2.HI_LO, R34.F32x2.HI_LO       // h[4:5] = wte + wpe
    FADD2.FTZ R54, R54.F32x2.HI_LO, R44.F32x2.HI_LO       // h[6:7] = wte + wpe
    LOP3.LUT R35, R88, 0xffff0000, RZ, 0xc0, !PT   // lnw[1]
    SHF.L.U32 R34, R88, 0x10, RZ                   // lnw[0]
    LOP3.LUT R45, R89, 0xffff0000, RZ, 0xc0, !PT // lnw[3] (pair R44:45)
    SHF.L.U32 R44, R89, 0x10, RZ                 // lnw[2]
    FMUL2.FTZ R34, R48.F32x2.HI_LO, R34.F32x2.HI_LO       // hs[0:1]
    FMUL2.FTZ R44, R50.F32x2.HI_LO, R44.F32x2.HI_LO       // hs[2:3]
    LOP3.LUT R47, R90, 0xffff0000, RZ, 0xc0, !PT // lnw[5] (pair R46:47)
    SHF.L.U32 R46, R90, 0x10, RZ                 // lnw[4]
    F2FP.BF16.F32.PACK_AB R68, R35, R34                   // pack [0:1]
    F2FP.BF16.F32.PACK_AB R69, R45, R44                   // pack [2:3]
    LOP3.LUT R35, R91, 0xffff0000, RZ, 0xc0, !PT // lnw[7]
    SHF.L.U32 R34, R91, 0x10, RZ                 // lnw[6]
    FMUL2.FTZ R46, R52.F32x2.HI_LO, R46.F32x2.HI_LO       // hs[4:5] (pair R46:47)
    FMUL2.FTZ R34, R54.F32x2.HI_LO, R34.F32x2.HI_LO       // hs[6:7]
    F2FP.BF16.F32.PACK_AB R70, R47, R46                   // pack [4:5]
    F2FP.BF16.F32.PACK_AB R71, R35, R34                   // pack [6:7]
    HSET2.BF16_V2.EQ.AND R34, R68, RZ.H0_H0, PT           // +0.0 [0:1] (4-reg!)
    HSET2.BF16_V2.EQ.AND R35, R69, RZ.H0_H0, PT           // +0.0 [2:3]
    HSET2.BF16_V2.EQ.AND R36, R70, RZ.H0_H0, PT           // +0.0 [4:5]
    HSET2.BF16_V2.EQ.AND R44, R71, RZ.H0_H0, PT           // +0.0 [6:7]
    LOP3.LUT R68, R68, 0x80008000, R34, 0xf8, !PT         // canon [0:1]
    LOP3.LUT R69, R69, 0x80008000, R35, 0xf8, !PT         // canon [2:3]
    LOP3.LUT R70, R70, 0x80008000, R36, 0xf8, !PT         // canon [4:5]
    LOP3.LUT R71, R71, 0x80008000, R44, 0xf8, !PT         // canon [6:7]
    STG.E.128.STRONG.GPU [R39.U32+UR8+0x200],  R68      // h_scaled[0] peer FIRST!
    STG.E.128.STRONG.GPU [R39.U32+UR10+0x200], R68      // h_scaled[0] own
    FADD.FTZ R40, R48, R49                                // s1 01
    FADD.FTZ R41, R50, R51                                // s1 23
    FADD.FTZ R42, R52, R53                                // s1 45
    FADD.FTZ R43, R54, R55                                // s1 67
    FADD.FTZ R40, R40, R41                                // s1 0..3
    FADD.FTZ R42, R42, R43                                // s1 4..7
    FMUL.FTZ R41, R48, R48                                // s2
    FADD.FTZ R40, R40, R42                                // s1(8)
    FFMA.FTZ R41, R49, R49, R41                           // s2
    FFMA.FTZ R41, R50, R50, R41                           // s2
    FFMA.FTZ R41, R51, R51, R41                           // s2
    FFMA.FTZ R41, R52, R52, R41                           // s2
    FFMA.FTZ R41, R53, R53, R41                           // s2
    FFMA.FTZ R41, R54, R54, R41                           // s2
    FFMA.FTZ R41, R55, R55, R41                           // s2(8)
    SHFL.DOWN PT, R42, R40, 0x1, 0x1f                     // pair s1
    SHFL.DOWN PT, R43, R41, 0x1, 0x1f                     // pair s2
    FADD.FTZ R40, R40, R42                                // s1(16)
    FADD.FTZ R41, R41, R43                                // s2(16)
    FADD2.FTZ.RM R40, R40.F32x2.HI_LO, -0.0               // canon {s1,s2}
    @P6 STG.E.64.STRONG.GPU [R38.U32+UR8+0x180],  R40  // ln_part[0] peer FIRST!
    @P6 STG.E.64.STRONG.GPU [R38.U32+UR10+0x180], R40  // ln_part[0] own
    FADD2.FTZ.RM R104, R48.F32x2.HI_LO, -0.0       // defer canon h_buf[0] k=1 [0:1]
    FADD2.FTZ.RM R106, R50.F32x2.HI_LO, -0.0     // defer canon h_buf[0] k=1 [2:3]
    FADD2.FTZ.RM R108, R52.F32x2.HI_LO, -0.0     // defer canon h_buf[0] k=1 [4:5]
    FADD2.FTZ.RM R110, R54.F32x2.HI_LO, -0.0     // defer canon h_buf[0] k=1 [6:7]
    // ---- embed seg 2 (FADD2/FMUL2, 4-reg HSET2, peer-first h_scaled/ln_part!) ----
    LDS.128 R40, [R28+UR16+0x0c00]                      // wte seg2
    LOP3.LUT R49, R40, 0xffff0000, RZ, 0xc0, !PT           // wte[1]
    SHF.L.U32 R48, R40, 0x10, RZ                        // wte[0]
    LOP3.LUT R35, R80, 0xffff0000, RZ, 0xc0, !PT {S4 W- R- B2} // wpe[1] (wait B2)
    SHF.L.U32 R34, R80, 0x10, RZ                   // wpe[0]
    LOP3.LUT R51, R41, 0xffff0000, RZ, 0xc0, !PT           // wte[3]
    SHF.L.U32 R50, R41, 0x10, RZ                        // wte[2]
    LOP3.LUT R45, R81, 0xffff0000, RZ, 0xc0, !PT // wpe[3] (pair R44:45)
    SHF.L.U32 R44, R81, 0x10, RZ                 // wpe[2]
    FADD2.FTZ R48, R48.F32x2.HI_LO, R34.F32x2.HI_LO       // h[0:1] = wte + wpe
    FADD2.FTZ R50, R50.F32x2.HI_LO, R44.F32x2.HI_LO       // h[2:3] = wte + wpe
    LOP3.LUT R53, R42, 0xffff0000, RZ, 0xc0, !PT           // wte[5]
    SHF.L.U32 R52, R42, 0x10, RZ                        // wte[4]
    LOP3.LUT R35, R82, 0xffff0000, RZ, 0xc0, !PT // wpe[5]
    SHF.L.U32 R34, R82, 0x10, RZ                 // wpe[4]
    LOP3.LUT R55, R43, 0xffff0000, RZ, 0xc0, !PT           // wte[7]
    SHF.L.U32 R54, R43, 0x10, RZ                        // wte[6]
    LOP3.LUT R45, R83, 0xffff0000, RZ, 0xc0, !PT // wpe[7] (pair R44:45)
    SHF.L.U32 R44, R83, 0x10, RZ                 // wpe[6]
    FADD2.FTZ R52, R52.F32x2.HI_LO, R34.F32x2.HI_LO       // h[4:5] = wte + wpe
    FADD2.FTZ R54, R54.F32x2.HI_LO, R44.F32x2.HI_LO       // h[6:7] = wte + wpe
    LOP3.LUT R35, R92, 0xffff0000, RZ, 0xc0, !PT   // lnw[1]
    SHF.L.U32 R34, R92, 0x10, RZ                   // lnw[0]
    LOP3.LUT R45, R93, 0xffff0000, RZ, 0xc0, !PT // lnw[3] (pair R44:45)
    SHF.L.U32 R44, R93, 0x10, RZ                 // lnw[2]
    FMUL2.FTZ R34, R48.F32x2.HI_LO, R34.F32x2.HI_LO       // hs[0:1]
    FMUL2.FTZ R44, R50.F32x2.HI_LO, R44.F32x2.HI_LO       // hs[2:3]
    LOP3.LUT R47, R94, 0xffff0000, RZ, 0xc0, !PT // lnw[5] (pair R46:47)
    SHF.L.U32 R46, R94, 0x10, RZ                 // lnw[4]
    F2FP.BF16.F32.PACK_AB R68, R35, R34                   // pack [0:1]
    F2FP.BF16.F32.PACK_AB R69, R45, R44                   // pack [2:3]
    LOP3.LUT R35, R95, 0xffff0000, RZ, 0xc0, !PT // lnw[7]
    SHF.L.U32 R34, R95, 0x10, RZ                 // lnw[6]
    FMUL2.FTZ R46, R52.F32x2.HI_LO, R46.F32x2.HI_LO       // hs[4:5] (pair R46:47)
    FMUL2.FTZ R34, R54.F32x2.HI_LO, R34.F32x2.HI_LO       // hs[6:7]
    F2FP.BF16.F32.PACK_AB R70, R47, R46                   // pack [4:5]
    F2FP.BF16.F32.PACK_AB R71, R35, R34                   // pack [6:7]
    HSET2.BF16_V2.EQ.AND R34, R68, RZ.H0_H0, PT           // +0.0 [0:1] (4-reg!)
    HSET2.BF16_V2.EQ.AND R35, R69, RZ.H0_H0, PT           // +0.0 [2:3]
    HSET2.BF16_V2.EQ.AND R36, R70, RZ.H0_H0, PT           // +0.0 [4:5]
    HSET2.BF16_V2.EQ.AND R44, R71, RZ.H0_H0, PT           // +0.0 [6:7]
    LOP3.LUT R68, R68, 0x80008000, R34, 0xf8, !PT         // canon [0:1]
    LOP3.LUT R69, R69, 0x80008000, R35, 0xf8, !PT         // canon [2:3]
    LOP3.LUT R70, R70, 0x80008000, R36, 0xf8, !PT         // canon [4:5]
    LOP3.LUT R71, R71, 0x80008000, R44, 0xf8, !PT         // canon [6:7]
    STG.E.128.STRONG.GPU [R39.U32+UR8+0x400],  R68      // h_scaled[0] peer FIRST!
    STG.E.128.STRONG.GPU [R39.U32+UR10+0x400], R68      // h_scaled[0] own
    FADD.FTZ R40, R48, R49                                // s1 01
    FADD.FTZ R41, R50, R51                                // s1 23
    FADD.FTZ R42, R52, R53                                // s1 45
    FADD.FTZ R43, R54, R55                                // s1 67
    FADD.FTZ R40, R40, R41                                // s1 0..3
    FADD.FTZ R42, R42, R43                                // s1 4..7
    FMUL.FTZ R41, R48, R48                                // s2
    FADD.FTZ R40, R40, R42                                // s1(8)
    FFMA.FTZ R41, R49, R49, R41                           // s2
    FFMA.FTZ R41, R50, R50, R41                           // s2
    FFMA.FTZ R41, R51, R51, R41                           // s2
    FFMA.FTZ R41, R52, R52, R41                           // s2
    FFMA.FTZ R41, R53, R53, R41                           // s2
    FFMA.FTZ R41, R54, R54, R41                           // s2
    FFMA.FTZ R41, R55, R55, R41                           // s2(8)
    SHFL.DOWN PT, R42, R40, 0x1, 0x1f                     // pair s1
    SHFL.DOWN PT, R43, R41, 0x1, 0x1f                     // pair s2
    FADD.FTZ R40, R40, R42                                // s1(16)
    FADD.FTZ R41, R41, R43                                // s2(16)
    FADD2.FTZ.RM R40, R40.F32x2.HI_LO, -0.0               // canon {s1,s2}
    @P6 STG.E.64.STRONG.GPU [R38.U32+UR8+0x200],  R40  // ln_part[0] peer FIRST!
    @P6 STG.E.64.STRONG.GPU [R38.U32+UR10+0x200], R40  // ln_part[0] own
    FADD2.FTZ.RM R48, R48.F32x2.HI_LO, -0.0             // canon h[0:1]
    FADD2.FTZ.RM R50, R50.F32x2.HI_LO, -0.0             // canon h[2:3]
    FADD2.FTZ.RM R52, R52.F32x2.HI_LO, -0.0             // canon h[4:5]
    FADD2.FTZ.RM R54, R54.F32x2.HI_LO, -0.0             // canon h[6:7]
    STG.E.128.STRONG.GPU [R37.U32+UR8+0x800],  R48    // h_buf[0] k=2 lo peer
    STG.E.128.STRONG.GPU [R37.U32+UR10+0x800], R48    // h_buf[0] k=2 lo own
    STG.E.128.STRONG.GPU [R37.U32+UR8+0x810],  R52 // h_buf[0] k=2 hi peer
    STG.E.128.STRONG.GPU [R37.U32+UR10+0x810], R52 // h_buf[0] k=2 hi own
    STG.E.128.STRONG.GPU [R37.U32+UR8],  R96            // h_buf[0] k=0 lo peer
    STG.E.128.STRONG.GPU [R37.U32+UR10], R96            // h_buf[0] k=0 lo own
    STG.E.128.STRONG.GPU [R37.U32+UR8+0x10],  R100      // h_buf[0] k=0 hi peer
    STG.E.128.STRONG.GPU [R37.U32+UR10+0x10], R100      // h_buf[0] k=0 hi own
    STG.E.128.STRONG.GPU [R37.U32+UR8+0x400],  R104     // h_buf[0] k=1 lo peer
    STG.E.128.STRONG.GPU [R37.U32+UR10+0x400], R104     // h_buf[0] k=1 lo own
    STG.E.128.STRONG.GPU [R37.U32+UR8+0x410],  R108     // h_buf[0] k=1 hi peer
    STG.E.128.STRONG.GPU [R37.U32+UR10+0x410], R108     // h_buf[0] k=1 hi own
    BRA.U tp2_emb_ret                                   // return to STEP_END
  }
}
