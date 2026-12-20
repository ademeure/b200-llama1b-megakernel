"""CPU unit tests for GPT-2 (124M PP & XL TP) BF16 + F8C12 packers and reference math."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gpt2_cuda_graph import gpt2_reference_step_f32
from gpt2_runtime import compute_exact_mirror_apw
from gpt2_packer import (
    S124M_BF16_BYTES,
    S124M_F8C12_BYTES,
    SXL_1600_BF16_BYTES,
    SXL_1600_F8C12_BYTES,
    SXL_O0_BF16_BYTES,
    SXL_O0_F8C12_BYTES,
    SXL_O1_BF16_BYTES,
    SXL_O1_F8C12_BYTES,
    SPECS,
    make_synthetic_gpt2_weights,
    PACK_VERSION,
    pack_f8_bf16_ksplits,
    pack_f8_bf16_staged,
    pack_f8_c12_ksplits,
    pack_f8_c12_staged,
    pack_gpt2_model,
    unpack_f8_bf16_ksplits,
    unpack_f8_bf16_staged,
    unpack_f8_c12_ksplits,
    unpack_f8_c12_staged,
)


def _assert_bit_exact(a: torch.Tensor, b: torch.Tensor, msg: str) -> None:
    diff = int((a.contiguous().view(torch.uint16) != b.contiguous().view(torch.uint16)).sum())
    assert diff == 0, f"{msg}: {diff} bit mismatches"


def test_staged_roundtrip_all_shapes() -> None:
    torch.manual_seed(0)
    cases = [
        (32, 768, 768, 2, S124M_BF16_BYTES, S124M_F8C12_BYTES),
        (32, 1600, 1600, 4, SXL_1600_BF16_BYTES, SXL_1600_F8C12_BYTES),
        (32, 832, 832, 4, SXL_O0_BF16_BYTES, SXL_O0_F8C12_BYTES),
        (32, 768, 768, 4, SXL_O1_BF16_BYTES, SXL_O1_F8C12_BYTES),
        (16, 3200, 1600, 4, SXL_1600_BF16_BYTES, SXL_1600_F8C12_BYTES),
    ]
    for m, k, ks, gw, exp_bf16, exp_f8 in cases:
        w = (torch.randn(m, k, dtype=torch.float32) * 0.03).to(torch.bfloat16)
        pb = pack_f8_bf16_staged(w, ks, group_waves=gw)
        assert pb.shape[1] == exp_bf16, f"BF16 byte mismatch {(m, k, ks)}: {pb.shape[1]} != {exp_bf16}"
        _assert_bit_exact(w, unpack_f8_bf16_staged(pb, m, k, ks, group_waves=gw), f"BF16 {(m, k, ks)}")

        pf, meta, esc = pack_f8_c12_staged(w, ks, group_waves=gw)
        assert pf.shape[1] == exp_f8, f"F8C12 byte mismatch {(m, k, ks)}: {pf.shape[1]} != {exp_f8}"
        _assert_bit_exact(w, unpack_f8_c12_staged(pf, meta, esc, m, k, ks, group_waves=gw), f"F8C12 {(m, k, ks)}")
    print("PASS: staged BF16 & F8C12 round-trip for all GPT-2 shapes")


def test_adversarial_escapes_and_special_values() -> None:
    torch.manual_seed(123)
    for k, gw in ((768, 2), (1600, 4), (832, 4)):
        w = (torch.randn(32, k, dtype=torch.float32) * 0.02).to(torch.bfloat16)
        # Force >64 escapes per warp across every quadrant, plus +0/-0/subnormals/large/negative values.
        w_u16 = w.view(torch.uint16).clone()
        w_u16[0, ::8] = 0x7000  # huge positive
        w_u16[5, 1::7] = 0xF000  # huge negative
        w_u16[11, ::5] = 0x0001  # tiny subnormal
        w_u16[15, ::6] = 0x8000  # -0.0
        w_u16[3, 0] = 0x0000     # +0.0
        w_u16[3, k - 1] = 0x5555 # max k index boundary!
        w_u16[19, k - 1] = 0xCABC
        w = w_u16.view(torch.bfloat16)
        pf, meta, esc = pack_f8_c12_staged(w, k, group_waves=gw)
        max_q_cnt = int((meta[:, :, 1] & 0xFFFFFF).max())
        assert max_q_cnt > 64, f"expected adversarial >64 esc/quadrant, got {max_q_cnt}"
        _assert_bit_exact(w, unpack_f8_c12_staged(pf, meta, esc, 32, k, k, group_waves=gw), f"adv K={k}")
    print("PASS: adversarial escapes (>64/quadrant, max k=1599, +/-0, subnormals)")


def test_full_synthetic_124m_pack_and_ref() -> None:
    spec = SPECS["gpt2"]
    weights = make_synthetic_gpt2_weights(spec, seed=7)
    p_bf16 = pack_gpt2_model(weights, "bf16", verify=True)
    p_f8 = pack_gpt2_model(weights, "f8c12", verify=True)
    for side in (0, 1):
        n_st = p_f8["meta"]["stages_per_die"][side]
        max_q = int((p_f8[f"em{side}"][:n_st * 8].reshape(-1, 2)[:, 1] & 0xFFFFFF).max())
        assert max_q < 32, f"124M padding escape spike on die {side}: max_q={max_q}"
    assert p_bf16["meta"]["stages_per_die"] == [5027, 5027]
    assert p_f8["meta"]["stages_per_die"] == [5027, 5027]
    assert p_bf16["meta"]["layer_bytes_per_die"] == [84934656, 84934656]
    assert p_f8["meta"]["layer_bytes_per_die"] == [63700992, 63700992]
    print(
        f"PASS: full synthetic GPT-2 124M packed & verified "
        f"(bf16={p_bf16['meta']['bits_per_weight']} bpw, f8c12={p_f8['meta']['bits_per_weight']} bpw, "
        f"esc={p_f8['meta']['escapes_per_die']})"
    )

    k_c = torch.zeros(spec.n_layers, spec.n_head, 16, spec.head_dim)
    v_c = torch.zeros_like(k_c)
    logits, tok = gpt2_reference_step_f32(weights, 42, 0, k_c, v_c)
    assert logits.shape == (spec.vocab_raw,) and torch.isfinite(logits).all() and 0 <= tok < spec.vocab_raw
    print(f"PASS: FP32 GPT-2 reference step finite (top1={tok})")


def test_xl_mini_pack() -> None:
    # 2-layer synthetic GPT-2 XL verifies exact N=2 TP local-first 832/768 K-split (0% padding).
    base = SPECS["gpt2-xl"]
    mini = type(base)(**{**base.__dict__, "n_layers": 2})
    weights = make_synthetic_gpt2_weights(mini, seed=11)
    p_bf16 = pack_gpt2_model(weights, "bf16", verify=True)
    p_f8 = pack_gpt2_model(weights, "f8c12", verify=True)
    for side in (0, 1):
        n_st = p_f8["meta"]["stages_per_die"][side]
        max_q = int((p_f8[f"em{side}"][:n_st * 8].reshape(-1, 2)[:, 1] & 0xFFFFFF).max())
        assert max_q < 32, f"XL padding escape spike on die {side}: max_q={max_q}"
    assert p_bf16["meta"]["pack_version"] == PACK_VERSION == "v6"
    # Per layer: D0 = (2*156 QKV + 100 O + 2*200 FC + 4*100 DOWN) = 1212 stages;
    #            D1 = (2*144 QKV + 100 O + 2*200 FC + 4*100 DOWN) = 1188 stages;
    # + 2*1571 = 3142 LM stages each.
    assert p_bf16["meta"]["stages_per_die"] == [2 * 1212 + 3142, 2 * 1188 + 3142]
    assert p_f8["meta"]["stages_per_die"] == [2 * 1212 + 3142, 2 * 1188 + 3142]
    assert p_bf16["meta"]["layer_bytes_per_die"] == [2 * 31129600, 2 * 30310400]
    assert p_bf16["meta"]["lm_bytes_per_die"] == [80435200, 80435200]
    print(
        f"PASS: 2-layer GPT-2 XL TP v2 packed & verified "
        f"(bf16 stages={p_bf16['meta']['stages_per_die']}, f8c12={p_f8['meta']['bits_per_weight']} bpw)"
    )


def test_xl_emb_loop_offsets() -> None:
    """Verify `xl_emb_loop` byte-offset formula matches local-first [832,768]/[768,832] `wte`."""
    torch.manual_seed(99)
    w = (torch.randn(32, 1600, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    w_u16 = w.view(torch.uint16).numpy()
    for side, ks, st0_bytes in (
        (0, [(0, 832), (832, 768)], 0x6800),
        (1, [(832, 768), (0, 832)], 0x6000),
    ):
        packed, n_st = pack_f8_bf16_ksplits(w, ks, group_waves=4)
        assert n_st == 4
        _assert_bit_exact(w, unpack_f8_bf16_ksplits(packed, 32, 1600, ks, group_waves=4), f"ksplit d{side}")
        for tile in range(2):
            tile_buf = packed[tile * 0xc800:(tile + 1) * 0xc800].view(np.uint16)
            for row in range(16):
                q = row >> 2
                r4 = row & 3
                for c in range(200):
                    is_hi = c >= 104
                    ck = (c - 104) if is_hi else c
                    wave = ck >> 4
                    half = (ck >> 3) & 1
                    j = ck & 7
                    tmem_lane = 32 * q + 4 * j + r4
                    if wave < 6:
                        off = (wave << 12) + (tmem_lane << 5) + (half << 4)
                    else:
                        assert half == 0 and not is_hi
                        off = 0x6000 + (tmem_lane << 4)
                    if side == 0:
                        st_off = st0_bytes if is_hi else 0
                    else:
                        st_off = 0 if is_hi else st0_bytes
                    byte_off = st_off + off
                    for e in range(8):
                        got = int(tile_buf[(byte_off + e * 2) >> 1])
                        exp = int(w_u16[tile * 16 + row, c * 8 + e])
                        assert got == exp, f"side={side} tile={tile} row={row} c={c} e={e}: {got:#x} != {exp:#x}"
    print("PASS: xl_emb_loop local-first [832,768]/[768,832] byte offsets bit-exact on both dies")


def test_deferred_ln_aux_math() -> None:
    """Verify precomputed `{c_gamma, c_beta}` tables match exact FP32 LayerNorm+Linear on both dies."""
    base = SPECS["gpt2-xl"]
    mini = type(base)(**{**base.__dict__, "n_layers": 2})
    weights = make_synthetic_gpt2_weights(mini, seed=17)
    packed = pack_gpt2_model(weights, "bf16", verify=True)
    aux = packed["aux"]
    offs = packed["meta"]["aux_offsets"]
    h_in = torch.randn(mini.hidden, dtype=torch.float32)
    mu = h_in.mean()
    var = torch.clamp((h_in * h_in).mean() - mu * mu, min=0.0)
    s = torch.rsqrt(var + mini.ln_eps)
    t = mu * s

    def _read_f32(key: str, shape: tuple[int, ...]) -> torch.Tensor:
        n = int(np.prod(shape))
        arr = np.frombuffer(aux, dtype=np.float32, count=n, offset=offs[key]).reshape(shape)
        return torch.from_numpy(arr.copy())

    lyr = weights["layers"][0]
    h = mini.hidden
    d0h = mini.d0_heads * mini.head_dim
    d1h = mini.d1_heads * mini.head_dim
    mh = mini.mlp_dim // 2
    vh = mini.vocab_pad // 2

    # QKV (Q-first segment-major)
    for side in (0, 1):
        q_start = 0 if side == 0 else d0h
        q_len = d0h if side == 0 else d1h
        n_h = mini.d0_heads if side == 0 else mini.d1_heads
        wf = torch.cat([
            lyr["qkv_w"][q_start:q_start + q_len].float(),
            lyr["qkv_w"][h + q_start:h + q_start + q_len].float(),
            lyr["qkv_w"][2 * h + q_start:2 * h + q_start + q_len].float(),
        ], dim=0)
        bf = torch.cat([
            lyr["qkv_b"][q_start:q_start + q_len].float(),
            lyr["qkv_b"][h + q_start:h + q_start + q_len].float(),
            lyr["qkv_b"][2 * h + q_start:2 * h + q_start + q_len].float(),
        ], dim=0)
        x = (h_in - mu) * s * lyr["ln_1_w"].float() + lyr["ln_1_b"].float()
        ref = wf @ x + bf
        cgb = _read_f32(f"qkv_cgb_d{side}", (2, n_h * 192, 2))[0]
        got = s * (wf @ (lyr["ln_1_w"].float() * h_in)) - t * cgb[:, 0] + cgb[:, 1]
        err = float((ref - got).abs().max().item())
        assert err < 1e-5, f"QKV d{side} deferred-LN err={err}"

    # FC
    for side in (0, 1):
        wf = lyr["fc_w"][side * mh:(side + 1) * mh].float()
        bf = lyr["fc_b"][side * mh:(side + 1) * mh].float()
        x = (h_in - mu) * s * lyr["ln_2_w"].float() + lyr["ln_2_b"].float()
        ref = wf @ x + bf
        cgb = _read_f32(f"fc_cgb_d{side}", (2, mh, 2))[0]
        got = s * (wf @ (lyr["ln_2_w"].float() * h_in)) - t * cgb[:, 0] + cgb[:, 1]
        err = float((ref - got).abs().max().item())
        assert err < 1e-5, f"FC d{side} deferred-LN err={err}"

    # LM
    for side in (0, 1):
        wf = weights["wte"][side * vh:(side + 1) * vh].float()
        x = (h_in - mu) * s * weights["ln_f_w"].float() + weights["ln_f_b"].float()
        ref = wf @ x
        cgb = _read_f32(f"lm_cgb_d{side}", (vh, 2))
        got = s * (wf @ (weights["ln_f_w"].float() * h_in)) - t * cgb[:, 0] + cgb[:, 1]
        err = float((ref - got).abs().max().item())
        assert err < 1e-5, f"LM d{side} deferred-LN err={err}"

    # Also verify ln_w_all layout
    ln_all_u16 = np.frombuffer(aux, dtype=np.uint16, count=5 * h, offset=offs["ln_w_all"]).reshape(5, h)
    for got_row, exp_t in (
        (ln_all_u16[0], weights["layers"][0]["ln_1_w"]),
        (ln_all_u16[1], weights["layers"][0]["ln_2_w"]),
        (ln_all_u16[2], weights["layers"][1]["ln_1_w"]),
        (ln_all_u16[3], weights["layers"][1]["ln_2_w"]),
        (ln_all_u16[4], weights["ln_f_w"]),
    ):
        assert np.array_equal(got_row, exp_t.view(torch.uint16).numpy())
    print("PASS: deferred-LN {c_gamma, c_beta} & ln_w_all math exact (<1e-5) on both dies")


def test_xl_f8c12_emb_decode_offsets() -> None:
    """Verify F8C12 `xl_emb_loop` SASS offset + ROTR4 + escape formula is bit-exact on both dies."""
    torch.manual_seed(101)
    w = (torch.randn(32, 1600, dtype=torch.float32) * 0.03).to(torch.bfloat16)
    wu = w.view(torch.uint16).clone()
    # Inject adversarial escapes (>64/quadrant) including boundaries k=0, 767, 831, 832, 1599.
    wu[0, ::8] = 0x7000
    wu[5, 1::7] = 0xF000
    wu[11, ::5] = 0x0001
    wu[15, ::6] = 0x8000
    wu[19, ::9] = 0x6789
    wu[3, 0] = 0x0000
    wu[3, 767] = 0x4321
    wu[3, 831] = 0x5555
    wu[3, 832] = 0xABCD
    wu[3, 1599] = 0xCABC
    wu[19, 831] = 0x2222
    wu[19, 1599] = 0xDEAD
    w = wu.view(torch.bfloat16)
    w_u16 = w.view(torch.uint16).numpy()

    def _rotr4(x: int) -> int:
        return ((x >> 4) | ((x << 28) & 0xFFFFFFFF)) & 0xFFFFFFFF

    def _unpack_lo_hi(nv: int, hb4: int, lo_bytes: bytes, hi_half: bool) -> list[int]:
        nv_u = _rotr4(nv) if hi_half else nv
        hi4 = ((nv_u & 0x87878787) + hb4) & 0xFFFFFFFF
        out = []
        for e in range(4):
            hb = (hi4 >> (8 * e)) & 0xFF
            out.append(lo_bytes[e] | (hb << 8))
        return out

    for side, ks, off_hi, off_lo in (
        (0, [(0, 832), (832, 768)], 0x4E00, 0x0000),
        (1, [(832, 768), (0, 832)], 0x0000, 0x4800),
    ):
        flat, meta, esc, n_st = pack_f8_c12_ksplits(w, ks, group_waves=4)
        assert n_st == 4
        assert int((meta[:, :, 1] & 0xFFFFFF).max()) > 64
        _assert_bit_exact(w, unpack_f8_c12_ksplits(flat, meta, esc, 32, 1600, ks, group_waves=4), f"f8 ksplit d{side}")
        tile_stride = 0x4E00 + 0x4800  # 0x9600
        for tile in range(2):
            tile_buf = flat[tile * tile_stride:(tile + 1) * tile_stride]
            st_832 = tile * 2 + side
            st_768 = tile * 2 + (side ^ 1)
            hb_832 = int(meta[st_832, 0, 1] >> 24)
            hb_768 = int(meta[st_768, 0, 1] >> 24)
            hb4_832 = hb_832 * 0x01010101
            hb4_768 = hb_768 * 0x01010101
            for row in range(16):
                q = row >> 2
                r4 = row & 3
                decoded = np.zeros(1600, dtype=np.uint16)
                for c in range(200):
                    is_hi = c >= 104
                    ck = (c - 104) if is_hi else c
                    wave = ck >> 4
                    half = (ck >> 3) & 1
                    j = ck & 7
                    tmem_lane = 32 * q + 4 * j + r4
                    st_off = off_hi if is_hi else off_lo
                    hb4 = hb4_768 if is_hi else hb4_832
                    if wave < 4:
                        low_off = st_off + (wave >> 1) * 0x1000 + tmem_lane * 32 + (wave & 1) * 16 + half * 8
                        nib_off = st_off + 0x2000 + tmem_lane * 32 + wave * 8
                        lo_b = bytes(tile_buf[low_off:low_off + 8])
                        nv0 = int(tile_buf[nib_off:nib_off + 4].view(np.uint32)[0])
                        nv1 = int(tile_buf[nib_off + 4:nib_off + 8].view(np.uint32)[0])
                        vals = _unpack_lo_hi(nv0, hb4, lo_b[:4], half == 1) + _unpack_lo_hi(
                            nv1, hb4, lo_b[4:], half == 1
                        )
                    elif wave < 6:
                        w_rel = wave - 4
                        low_off = st_off + 0x3000 + tmem_lane * 32 + w_rel * 16 + half * 8
                        nib_off = st_off + 0x4000 + tmem_lane * 16 + w_rel * 8
                        lo_b = bytes(tile_buf[low_off:low_off + 8])
                        nv0 = int(tile_buf[nib_off:nib_off + 4].view(np.uint32)[0])
                        nv1 = int(tile_buf[nib_off + 4:nib_off + 8].view(np.uint32)[0])
                        vals = _unpack_lo_hi(nv0, hb4, lo_b[:4], half == 1) + _unpack_lo_hi(
                            nv1, hb4, lo_b[4:], half == 1
                        )
                    else:
                        assert wave == 6 and not is_hi and half == 0
                        low_off = st_off + 0x4800 + tmem_lane * 8
                        nib_off = st_off + 0x4C00 + tmem_lane * 4
                        lo_b = bytes(tile_buf[low_off:low_off + 8])
                        nv_h = int(tile_buf[nib_off:nib_off + 4].view(np.uint32)[0])
                        vals = _unpack_lo_hi(nv_h, hb4, lo_b[:4], False) + _unpack_lo_hi(
                            nv_h, hb4, lo_b[4:], True
                        )
                    decoded[c * 8:c * 8 + 8] = vals
                # Apply escape patches for both stages (st_832 -> [0..831], st_768 -> [832..1599])
                for st_idx, base_k in ((st_832, 0), (st_768, 832)):
                    e_off = int(meta[st_idx, q, 0])
                    e_cnt = int(meta[st_idx, q, 1] & 0xFFFFFF)
                    for e in range(e_cnt):
                        rec = int(esc[e_off + e])
                        if ((rec >> 12) & 3) == r4:
                            k12 = rec & 0xFFF
                            decoded[base_k + k12] = (rec >> 16) & 0xFFFF
                diff = int((decoded != w_u16[tile * 16 + row]).sum())
                assert diff == 0, f"F8C12 emb mismatch side={side} tile={tile} row={row}: {diff}"
    print("PASS: xl_emb_loop F8C12 offset + ROTR4 + escape formula bit-exact on both dies")


def test_124m_bf16_wte_and_pin_budget() -> None:
    """Verify 124M BF16 wte byte layout (group_waves=2, K=768) and zero-DRAM 3-tier pin budget."""
    spec = SPECS["gpt2"]
    torch.manual_seed(202)
    w = (torch.randn(32, spec.hidden, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    w_u16 = w.view(torch.uint16).numpy()
    packed = pack_f8_bf16_staged(w, spec.hidden, group_waves=2)
    assert packed.shape == (2, 24576)
    for tile in range(2):
        buf = packed[tile]
        for row in range(16):
            q = row >> 2
            r4 = row & 3
            decoded = np.zeros(spec.hidden, dtype=np.uint16)
            for c in range(96):  # 768 / 8 = 96 groups of 8 BF16 (16 B)
                wave = c >> 4
                half = (c >> 3) & 1
                j = c & 7
                tmem_lane = 32 * q + 4 * j + r4
                off = wave * 0x1000 + tmem_lane * 32 + half * 16
                decoded[c * 8:c * 8 + 8] = buf[off:off + 16].view(np.uint16)
            diff = int((decoded != w_u16[tile * 16 + row]).sum())
            assert diff == 0, f"124M BF16 wte mismatch tile={tile} row={row}: {diff}"

    # Verify static my_rank stage ownership, closed-form my_total & mirror-pin APW span across die_sms=70..78.
    half_l = spec.n_layers // 2  # 6 layers/die
    stage_b = 24576
    aligned_die = 82 * 1024 * 1024
    for die_sms in (70, 72, 74, 76, 78):
        owned = [0] * die_sms
        d0_l2_offs = []
        d1_l2_offs = []
        for r in range(die_sms):
            offs = []
            for l in range(half_l):
                lb = l * 576 * stage_b
                for t in range(r, 144, die_sms):  # QKV (2304 / 16)
                    offs.append(lb + t * stage_b)
                if r < 48:                         # O (768 / 16)
                    offs.append(lb + (144 + r) * stage_b)
                for t in range(r, 192, die_sms):  # FC (3072 / 16)
                    offs.append(lb + (192 + t) * stage_b)
                if r < 48:                         # DOWN (768 / 16) x 4 K-stages
                    for k in range(4):
                        offs.append(lb + (384 + 4 * r + k) * stage_b)
            tot = len(offs)
            owned[r] = tot
            qkv_n = (r < 144) + (r + die_sms < 144) + (r + 2 * die_sms < 144)
            fc_n = (r < 192) + (r + die_sms < 192) + (r + 2 * die_sms < 192)
            cf = half_l * (qkv_n + fc_n + (5 if r < 48 else 0))
            assert cf == tot, f"die_sms={die_sms} r={r}: closed form {cf} != {tot}"
            for o, off in enumerate(offs):
                if o >= 16:
                    d0_l2_offs.append(off)
                if (tot - 1 - o) >= 16:
                    d1_l2_offs.append(off + stage_b)
        assert sum(owned) == 3456
        min_own = min(owned)
        pinned = sum(min(x, 16) for x in owned)
        l2_stages = sum(max(0, x - 16) for x in owned)
        l2_mib = (l2_stages * stage_b) / (1024 * 1024)
        assert min_own >= 18, f"die_sms={die_sms}: min_own={min_own} < 18"
        assert pinned == 16 * die_sms
        assert l2_mib <= 54.75, f"die_sms={die_sms}: l2_mib={l2_mib:.2f} > 54.75"
        d0_min = min(d0_l2_offs)
        d1_max = max(d1_l2_offs)
        span = (aligned_die + d1_max) - d0_min
        assert d0_min >= 19 * 1024 * 1024, f"die_sms={die_sms}: d0_min={d0_min} < 19 MiB"
        assert d1_max <= 61 * 1024 * 1024, f"die_sms={die_sms}: d1_max={d1_max} > 61 MiB"
        assert span <= 128 * 1024 * 1024, f"die_sms={die_sms}: span={span} > 128 MiB"
    print("PASS: 124M BF16 wte layout, closed-form my_total & mirror-pin APW span verified for die_sms=70..78")


def test_124m_f8c12_emb_and_4tier_budget() -> None:
    """Verify 124M F8C12 STEP_END decode (with adversarial escapes) and 4-tier zero-DRAM budget."""
    spec = SPECS["gpt2"]
    torch.manual_seed(303)
    w = (torch.randn(32, spec.hidden, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    wu = w.view(torch.uint16).clone()
    # Inject >64 escapes per row including boundaries k=0, 127, 128, 767 & special values.
    wu[0, ::6] = 0x7000
    wu[3, 0] = 0x0000
    wu[3, 127] = 0x8000
    wu[3, 128] = 0xF000
    wu[3, 767] = 0x4321
    wu[7, 1::5] = 0x0001
    wu[15, ::4] = 0xDEAD
    wu[19, ::7] = 0x6789
    w = wu.view(torch.bfloat16)
    w_u16 = w.view(torch.uint16).numpy()

    bodies, meta_u32, esc_u32 = pack_f8_c12_staged(w, spec.hidden, group_waves=2)
    assert bodies.shape == (2, 18432)

    def _rotr4(x: int) -> int:
        return ((x >> 4) | ((x << 28) & 0xFFFFFFFF)) & 0xFFFFFFFF

    for tile in range(2):
        buf = bodies[tile]
        for row in range(16):
            wq = row >> 2
            r4 = row & 3
            esc_off = int(meta_u32[tile, wq, 0])
            hb_cnt = int(meta_u32[tile, wq, 1])
            hb4 = ((hb_cnt >> 24) & 0xFF) * 0x01010101
            esc_cnt = hb_cnt & 0xFFFFFF
            decoded = np.zeros(spec.hidden, dtype=np.uint16)
            for c in range(96):  # 768 / 8 = 96 groups of 8 BF16
                wave = c >> 4
                half = (c >> 3) & 1
                j = c & 7
                tmem_lane = 32 * wq + 4 * j + r4
                blk = wave >> 1
                wrel = wave & 1
                low_off = blk * 0x1800 + tmem_lane * 32 + wrel * 16 + half * 8
                nib_off = blk * 0x1800 + 0x1000 + tmem_lane * 16 + wrel * 8
                lo_bytes = bytes(buf[low_off:low_off + 8])
                nv0 = int(buf[nib_off:nib_off + 4].view(np.uint32)[0])
                nv1 = int(buf[nib_off + 4:nib_off + 8].view(np.uint32)[0])
                if half:
                    nv0, nv1 = _rotr4(nv0), _rotr4(nv1)
                hi0 = ((nv0 & 0x87878787) + hb4) & 0xFFFFFFFF
                hi1 = ((nv1 & 0x87878787) + hb4) & 0xFFFFFFFF
                for e in range(4):
                    decoded[c * 8 + e] = lo_bytes[e] | (((hi0 >> (8 * e)) & 0xFF) << 8)
                    decoded[c * 8 + 4 + e] = lo_bytes[4 + e] | (((hi1 >> (8 * e)) & 0xFF) << 8)
            for e in range(esc_cnt):
                rec = int(esc_u32[esc_off + e])
                if ((rec >> 12) & 3) == r4:
                    decoded[rec & 0xFFF] = (rec >> 16) & 0xFFFF
            diff = int((decoded != w_u16[tile * 16 + row]).sum())
            assert diff == 0, f"124M F8C12 emb mismatch tile={tile} row={row}: {diff}"

    # Verify 4-tier zero-DRAM budget (P = 24 = 11 TMEM + 11 SMEM + 2 RF) across die_sms=70..78.
    stage_b = 18432
    lm_tiles = spec.vocab_pad // 2 // 16  # 1571
    aligned_die = 90 * 1024 * 1024
    for half_l in (2, 6):
        for die_sms in (70, 72, 74, 76, 78):
            min_own = 999999
            tot_l2 = 0
            d0_l2_offs = []
            d1_l2_offs = []
            for r in range(die_sms):
                offs = []
                for l in range(half_l):
                    lb = l * 576 * stage_b
                    for t in range(r, 144, die_sms):
                        offs.append(lb + t * stage_b)
                    if r < 48:
                        offs.append(lb + (144 + r) * stage_b)
                    for t in range(r, 192, die_sms):
                        offs.append(lb + (192 + t) * stage_b)
                    if r < 48:
                        for k in range(4):
                            offs.append(lb + (384 + 4 * r + k) * stage_b)
                lm_base = half_l * 576 * stage_b
                for t in range(r, lm_tiles, die_sms):
                    offs.append(lm_base + t * stage_b)
                tot = len(offs)
                qkv_n = (r < 144) + (r + die_sms < 144) + (r + 2 * die_sms < 144)
                fc_n = (r < 192) + (r + die_sms < 192) + (r + 2 * die_sms < 192)
                lm_n = (lm_tiles - 1 - r) // die_sms + 1
                cf = half_l * (qkv_n + fc_n + (5 if r < 48 else 0)) + lm_n
                assert cf == tot, f"hl={half_l} S={die_sms} r={r}: cf={cf} != {tot}"
                min_own = min(min_own, tot)
                tot_l2 += max(0, tot - 24)
                for o, off in enumerate(offs):
                    if o >= 24:
                        d0_l2_offs.append(off)
                    if (tot - 1 - o) >= 24:
                        d1_l2_offs.append(off + stage_b)
            assert min_own >= 24, f"hl={half_l} S={die_sms}: min_own={min_own} < 24"
            if half_l == 6:
                l2_mib = (tot_l2 * stage_b) / (1024 * 1024)
                d0_min = min(d0_l2_offs)
                d1_max = max(d1_l2_offs)
                span = (aligned_die + d1_max) - d0_min
                assert l2_mib <= 58.84, f"S={die_sms}: l2_mib={l2_mib:.2f} > 58.84"
                assert span <= 128 * 1024 * 1024 + 4096, f"S={die_sms}: span={span} > 128 MiB + 4 KiB"
                assert d0_min >= (22 * 1024 + 720) * 1024, f"S={die_sms}: d0_min={d0_min}"
                assert d1_max <= (60 * 1024 + 736) * 1024, f"S={die_sms}: d1_max={d1_max}"
    print("PASS: 124M F8C12 emb decode (adv escapes) & 4-tier zero-DRAM budget verified")


def test_124m_lm_f8_pack_and_roundtrip() -> None:
    spec = SPECS["gpt2"]
    weights = make_synthetic_gpt2_weights(spec, seed=23)
    p_lm = pack_gpt2_model(weights, "lm_f8", verify=True)
    assert p_lm["meta"]["engine"] == "lm_f8"
    assert p_lm["meta"]["layer_bytes_per_die"] == [84934656, 84934656]
    assert "em0" in p_lm and "em1" in p_lm
    assert p_lm["meta"]["em_bytes_per_die"] == [int(p_lm["em0"].nbytes), int(p_lm["em1"].nbytes)]
    assert p_lm["meta"]["raw_weight_bytes"] == (
        int(p_lm["w0"].size + p_lm["w1"].size + p_lm["em0"].nbytes + p_lm["em1"].nbytes)
    )
    assert p_lm["meta"]["bits_per_weight"] < 16.0
    print(
        f"PASS: 124M lm_f8 pack & bit-exact roundtrip "
        f"(bpw={p_lm['meta']['bits_per_weight']}, esc={p_lm['meta']['escapes_per_die']})"
    )


def test_compute_exact_mirror_apw() -> None:
    # Verified 78/70 SKU values from Phase 5 B200 introspection
    d0_bf, d1_bf = compute_exact_mirror_apw(6, 1571, 78, 70, 16, 24576, include_lm=False)
    assert d0_bf == 23592960 and d1_bf == 63160320, f"bf16 APW mismatch: {d0_bf}, {d1_bf}"
    d0_f8, d1_f8 = compute_exact_mirror_apw(6, 1571, 78, 70, 24, 18432, include_lm=True)
    assert d0_f8 == 26210304 and d1_f8 == 63664128, f"f8c12 APW mismatch: {d0_f8}, {d1_f8}"
    for sched in ("attn48", "ovl_fc48"):
        for s0, s1 in ((78, 70), (76, 72), (74, 74)):
            d0_s, d1_e = compute_exact_mirror_apw(6, 1571, s0, s1, 16, 24576, include_lm=False, schedule=sched)
            # DualDieContigBuffer aligns each die to 2 MiB (84,934,656 -> 85,983,232 B)
            aligned_die = ((6 * 576 * 24576 + (2 << 20) - 1) // (2 << 20)) * (2 << 20)
            span = (aligned_die + d1_e) - d0_s
            assert span <= 128 * 1024 * 1024, f"{sched} ({s0},{s1}): span={span} > 128 MiB"
    print(
        f"PASS: compute_exact_mirror_apw matches B200 78/70 SKU "
        f"(bf16={d0_bf/1048576:.3f}/{d1_bf/1048576:.3f} MiB, "
        f"f8c12={d0_f8/1048576:.3f}/{d1_f8/1048576:.3f} MiB; attn48/ovl_fc48 <= 128 MiB)"
    )


if __name__ == "__main__":
    test_staged_roundtrip_all_shapes()
    test_adversarial_escapes_and_special_values()
    test_xl_emb_loop_offsets()
    test_xl_f8c12_emb_decode_offsets()
    test_124m_bf16_wte_and_pin_budget()
    test_124m_f8c12_emb_and_4tier_budget()
    test_124m_lm_f8_pack_and_roundtrip()
    test_compute_exact_mirror_apw()
    test_full_synthetic_124m_pack_and_ref()
    test_xl_mini_pack()
    test_deferred_ln_aux_math()
    print("ALL GPT-2 CPU TESTS PASSED")
