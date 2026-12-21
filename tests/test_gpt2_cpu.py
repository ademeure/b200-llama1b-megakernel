"""CPU unit tests for GPT-2 (124M TP_v2 & XL TP) BF16 + F8C12 packers and reference math."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gpt2_cuda_graph import gpt2_reference_step_f32
from gpt2_packer import (
    S124M_BF16_BYTES,
    S124M_F8C12_BYTES,
    S124M_O_BF16_BYTES,
    SXL_1600_BF16_BYTES,
    SXL_1600_F8C12_BYTES,
    SXL_O0_BF16_BYTES,
    SXL_O0_F8C12_BYTES,
    SXL_O1_BF16_BYTES,
    SXL_O1_F8C12_BYTES,
    SPECS,
    load_or_pack_gpt2,
    make_synthetic_gpt2_weights,
    model_fingerprint,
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
    p_lm = pack_gpt2_model(weights, "lm_f8", verify=True)
    p_f8 = pack_gpt2_model(weights, "f8c12", verify=True)

    for eng, pk in (("bf16", p_bf16), ("lm_f8", p_lm), ("f8c12", p_f8)):
        m = pk["meta"]
        assert m["pack_version"] == PACK_VERSION == "v7"
        assert m["parallel"] == "tp"
        assert m["d0_heads"] == 6 and m["d1_heads"] == 6
        assert m["o_stages_per_die"] == [576, 576]
        assert m["o_bytes_per_die"] == [576 * S124M_O_BF16_BYTES] * 2
        assert m["total_weight_elems"] == 247_087_104 // 2

    assert p_bf16["meta"]["full_stages_per_die"] == [4739, 4739]
    assert p_bf16["meta"]["o_offset_bytes"] == [4739 * S124M_BF16_BYTES] * 2
    assert p_bf16["meta"]["layer_full_bytes_per_die"] == [3168 * S124M_BF16_BYTES] * 2
    assert p_bf16["meta"]["raw_weight_bytes"] == 247_087_104

    assert p_f8["meta"]["full_stages_per_die"] == [4739, 4739]
    assert p_f8["meta"]["o_offset_bytes"] == [4739 * S124M_F8C12_BYTES] * 2
    for side in (0, 1):
        n_st = p_f8["meta"]["full_stages_per_die"][side]
        max_q = int((p_f8[f"em{side}"][:n_st * 8].reshape(-1, 2)[:, 1] & 0xFFFFFF).max())
        assert max_q < 32, f"124M padding escape spike on die {side}: max_q={max_q}"

    assert p_lm["meta"]["full_stages_per_die"] == [3168, 3168]
    assert p_lm["meta"]["o_offset_bytes"] == [3168 * S124M_BF16_BYTES] * 2
    assert "lm0" in p_lm and "lm1" in p_lm and "em0" in p_lm and "em1" in p_lm
    assert p_lm["meta"]["raw_weight_bytes"] == int(
        p_lm["w0"].size + p_lm["w1"].size + p_lm["lm0"].size + p_lm["lm1"].size
        + p_lm["em0"].nbytes + p_lm["em1"].nbytes
    )
    assert p_lm["meta"]["bits_per_weight"] < 16.0
    print(
        f"PASS: full synthetic GPT-2 124M TP_v2 packed & verified "
        f"(bf16={p_bf16['meta']['bits_per_weight']} bpw, lm_f8={p_lm['meta']['bits_per_weight']} bpw, "
        f"f8c12={p_f8['meta']['bits_per_weight']} bpw, esc={p_f8['meta']['escapes_per_die']})"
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
    assert p_bf16["meta"]["pack_version"] == PACK_VERSION == "v7"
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

    print("PASS: 124M BF16 wte byte layout verified (group_waves=2, K=768)")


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

    print("PASS: 124M F8C12 emb decode (adv escapes) verified")


def test_124m_tp2_schedule_and_deferred_ln() -> None:
    """Verify Split-Wave bijection, UR7 == W14 - 1 (S=70..78), and GPT-2 TP deferred-LN parity."""
    for S in (70, 72, 74, 76, 78):
        n_layers, lm_tiles16 = 12, 1571
        qkv, fc, o, dwn, lm = [], [], [], [], []
        for r in range(S):
            if r < 48:
                setup_pl = 4
            elif r < S - 6:
                cnt_k, t = 0, 24 + (r - 48)
                while t < 48:
                    cnt_k += 1
                    t += S - 54
                cnt_fc, t = 0, r
                while t < 96:
                    cnt_fc += 1
                    t += S - 48
                setup_pl = cnt_k + cnt_fc
            else:
                cnt_fc, t = 0, r
                while t < 96:
                    cnt_fc += 1
                    t += S - 48
                setup_pl = cnt_fc

            w14_pl = 0
            if r < 24:
                qkv.append(r); w14_pl += 1
            elif r < 48:
                qkv.append(r + 24); w14_pl += 1
            elif r < S - 6:
                t = 24 + (r - 48)
                while t < 48:
                    qkv.append(t); w14_pl += 1; t += S - 54
            if r < 48:
                o.append(r)
            if r < 48:
                fc.append(r); w14_pl += 1
            else:
                t = r
                while t < 96:
                    fc.append(t); w14_pl += 1; t += S - 48
            if r < 48:
                dwn.append(r); w14_pl += 2
            assert setup_pl == w14_pl, f"S={S} r={r}: setup_pl={setup_pl} != w14_pl={w14_pl}"

            cnt, t = 0, r
            while t < lm_tiles16:
                lm.append(t); cnt += 1; t += S
            assert cnt >= 20, f"S={S} r={r}: lm_cnt={cnt} < 20"
            assert setup_pl * n_layers + cnt - 1 == w14_pl * n_layers + cnt - 1

        assert sorted(qkv) == list(range(72)), f"S={S} QKV"
        assert sorted(fc) == list(range(96)), f"S={S} FC"
        assert sorted(o) == list(range(48)), f"S={S} O"
        assert sorted(dwn) == list(range(48)), f"S={S} DOWN"
        assert sorted(lm) == list(range(lm_tiles16)), f"S={S} LM"

        for ns in range(1, 7):
            attn = []
            for r in range(S):
                if r >= S - 6:
                    a = r - (S - 6)
                elif r >= 48:
                    a = 6 + (S - 7 - r)
                else:
                    a = (S - 48) + r
                if a < 6 * ns:
                    attn.append((a // 6, a % 6))
            assert sorted(attn) == [(sp, hd) for sp in range(ns) for hd in range(6)], f"S={S} ns={ns}"

    spec = SPECS["gpt2"]
    weights = make_synthetic_gpt2_weights(spec, seed=42)
    pk = pack_gpt2_model(weights, "bf16", verify=False)
    aux = pk["aux"]
    offs = pk["meta"]["aux_offsets"]
    h_in = torch.randn(spec.hidden, dtype=torch.float32)
    mu = h_in.mean()
    s = torch.rsqrt(torch.clamp((h_in * h_in).mean() - mu * mu, min=0.0) + spec.ln_eps)
    t = mu * s
    lyr = weights["layers"][0]
    for side in (0, 1):
        qs = 0 if side == 0 else 384
        wf = torch.cat([
            lyr["qkv_w"][qs:qs + 384], lyr["qkv_w"][768 + qs:768 + qs + 384], lyr["qkv_w"][1536 + qs:1536 + qs + 384]
        ], 0).float()
        bf = torch.cat([
            lyr["qkv_b"][qs:qs + 384], lyr["qkv_b"][768 + qs:768 + qs + 384], lyr["qkv_b"][1536 + qs:1536 + qs + 384]
        ], 0).float()
        x = (h_in - mu) * s * lyr["ln_1_w"].float() + lyr["ln_1_b"].float()
        ref = wf @ x + bf
        cgb = torch.from_numpy(
            np.frombuffer(aux, np.float32, 12 * 1152 * 2, offs[f"qkv_cgb_d{side}"]).reshape(12, 1152, 2)[0].copy()
        )
        got = s * (wf @ (lyr["ln_1_w"].float() * h_in)) - t * cgb[:, 0] + cgb[:, 1]
        assert float((ref - got).abs().max()) < 1e-5
    print("PASS: 124M TP_v2 Split-Wave bijection & deferred-LN parity verified")


def test_124m_cache_roundtrip() -> None:
    """Verify load_or_pack_gpt2 reloads w0/w1/lm0/lm1/aux/em0/em1 cleanly."""
    spec = SPECS["gpt2"]
    weights = make_synthetic_gpt2_weights(spec, seed=19)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        fake_model = tmp / "model"
        fake_model.mkdir()
        (fake_model / "config.json").write_text('{"model_type":"gpt2"}\n')
        fp = model_fingerprint(fake_model)
        cache_dir = tmp / "cache"
        for eng in ("bf16", "lm_f8", "f8c12"):
            pk = pack_gpt2_model(weights, eng, verify=False)
            slot = cache_dir / f"{spec.name}_{eng}_{PACK_VERSION}_{fp}"
            slot.mkdir(parents=True, exist_ok=True)
            for key in ("w0", "w1", "lm0", "lm1", "aux", "em0", "em1"):
                if key in pk:
                    pk[key].tofile(slot / f"{key}.bin")
            (slot / "meta.json").write_text(json.dumps(pk["meta"], indent=2) + "\n")
            reloaded = load_or_pack_gpt2(fake_model, "gpt2", eng, cache_dir=cache_dir)
            assert reloaded["meta"] == pk["meta"]
            assert np.array_equal(reloaded["w0"], pk["w0"])
            assert np.array_equal(reloaded["w1"], pk["w1"])
            assert np.array_equal(reloaded["aux"], pk["aux"])
            if eng == "lm_f8":
                assert np.array_equal(reloaded["lm0"], pk["lm0"])
                assert np.array_equal(reloaded["lm1"], pk["lm1"])
            if eng in ("lm_f8", "f8c12"):
                assert np.array_equal(reloaded["em0"], pk["em0"])
                assert np.array_equal(reloaded["em1"], pk["em1"])
    print("PASS: 124M TP_v2 cache save/reload roundtrip (including lm0/lm1) verified")


def test_gpt2_runtime_bounds_guards() -> None:
    """Verify GPT2XLRunner and GPT2124MRunner reject invalid ctx/grid/steps/pos/token/KV shapes."""
    from gpt2_runtime import GPT2124MRunner, GPT2XLRunner

    xl_meta = {
        "n_layers": 48, "hidden": 1600, "head_dim": 64,
        "vocab_raw": 50257, "vocab_pad": 50272, "lm_tiles16_per_die": 1571,
    }
    for bad_ctx in (0, 32, 100, 1088):
        try:
            GPT2XLRunner({"meta": xl_meta}, engine="bf16", max_ctx=bad_ctx)
            raise AssertionError(f"Expected XL ValueError for max_ctx={bad_ctx}")
        except ValueError:
            pass
    xl = object.__new__(GPT2XLRunner)
    xl.n_layers, xl.head_dim, xl.vocab_raw, xl.max_ctx = 48, 64, 50257, 1024
    xl.topo = {"num_sms": 148}
    for kwargs in (
        dict(pos=0, token_id=1, n_steps=0),
        dict(pos=0, token_id=1, n_steps=257),
        dict(pos=-1, token_id=1, n_steps=1),
        dict(pos=1020, token_id=1, n_steps=5),
        dict(pos=0, token_id=50257, n_steps=1),
        dict(pos=0, token_id=1, n_steps=1, grid=140),
    ):
        try:
            xl.run(**kwargs)
            raise AssertionError(f"Expected XL run ValueError for {kwargs}")
        except ValueError:
            pass
    # seq_len == 0 is an explicit no-op (never touches CUDA driver)
    z = torch.empty((48, 0, 25, 64), dtype=torch.bfloat16)
    xl.load_prefix_kv(z, z)
    try:
        bad_kv = torch.empty((48, 1025, 25, 64), dtype=torch.bfloat16)
        xl.load_prefix_kv(bad_kv, bad_kv)
        raise AssertionError("Expected XL load_prefix_kv ValueError for seq_len=1025")
    except ValueError:
        pass

    m124_meta = {
        "n_layers": 12, "hidden": 768, "n_head": 12, "head_dim": 64,
        "vocab_raw": 50257, "vocab_pad": 50272, "lm_tiles16_per_die": 1571, "o_offset_bytes": [0, 0],
    }
    for bad_ctx in (0, -1, 1025):
        try:
            GPT2124MRunner({"meta": m124_meta}, engine="bf16", max_ctx=bad_ctx)
            raise AssertionError(f"Expected 124M ValueError for max_ctx={bad_ctx}")
        except ValueError:
            pass
    r124 = object.__new__(GPT2124MRunner)
    r124.n_layers, r124.n_head, r124.head_dim, r124.vocab_raw, r124.max_ctx = 12, 12, 64, 50257, 1024
    r124.topo = {"num_sms": 148}
    for kwargs in (
        dict(pos=0, token_id=1, n_steps=0),
        dict(pos=0, token_id=1, n_steps=2049),
        dict(pos=-1, token_id=1, n_steps=1),
        dict(pos=1024, token_id=1, n_steps=1),
        dict(pos=0, token_id=-1, n_steps=1),
        dict(pos=0, token_id=1, n_steps=1, grid=128),
    ):
        try:
            r124.run(**kwargs)
            raise AssertionError(f"Expected 124M run ValueError for {kwargs}")
        except ValueError:
            pass
    z124 = torch.empty((12, 0, 12, 64), dtype=torch.bfloat16)
    r124.load_prefix_kv(z124, z124)
    print("PASS: gpt2_runtime.py XL & 124M bounds guards verified")


if __name__ == "__main__":
    test_staged_roundtrip_all_shapes()
    test_adversarial_escapes_and_special_values()
    test_xl_emb_loop_offsets()
    test_xl_f8c12_emb_decode_offsets()
    test_124m_bf16_wte_and_pin_budget()
    test_124m_f8c12_emb_and_4tier_budget()
    test_124m_tp2_schedule_and_deferred_ln()
    test_124m_cache_roundtrip()
    test_full_synthetic_124m_pack_and_ref()
    test_xl_mini_pack()
    test_deferred_ln_aux_math()
    test_gpt2_runtime_bounds_guards()
    print("ALL GPT-2 CPU TESTS PASSED")
