"""GPT-2 (124M & XL 1.5B) BF16 and 100%-lossless F8C12 weight & metadata packers.

Models supported:
  - `gpt2`    (124M, L=12, H=768,  n_head=12, hd=64, mlp=3072, vocab=50257->50272, max_ctx=1024)
              N=2 Megatron-TP (TP_v2, 6Q/6KV heads/die, 0.00% padding waste):
                - 264 full K=768 stages/L (group_waves=2: QKV[72] + FC[96] + DOWN[96]) + 1,571 LM stages/die:
                  BF16 = 24,576 B/stage (24 KiB); F8C12 = 18,432 B/stage (18 KiB, ~12.02 bpw)
                - 48 raw-BF16 half-K O stages/L (K=384, 3 full F=8 waves = 12,288 B/stage) appended at o_offset_bytes.
  - `gpt2-xl` (1.5B, L=48, H=1600, n_head=25, hd=64, mlp=6400, vocab=50257->50272, max_ctx=1024)
              N=2 Megatron-TP (Die 0: 13 heads [QKV M=2496, O K=832], Die 1: 12 heads [QKV M=2304, O K=768]).
              Zero-padding F=8 wave geometry:
                - K=1600 stage (QKV, FC, DOWN[2 K-stages], LM): 12 full waves + 0.5 half-wave
                  BF16 = 51,200 B (50 KiB, 104 TMEM cols); F8C12 = 38,400 B (37.5 KiB)
                - O Die 0 (K=832): 6 full waves + 0.5 half-wave
                  BF16 = 26,624 B (26 KiB, 56 TMEM cols);  F8C12 = 19,968 B (19.5 KiB)
                - O Die 1 (K=768): 6 full waves
                  BF16 = 24,576 B (24 KiB, 48 TMEM cols);  F8C12 = 18,432 B (18 KiB)

F8C12 lossless encoding (identical bit math to Llama-3.2-1B F8C12):
  - Per-stage optimal 8-exponent window [hb, hb+7] over ((u16 >> 8) & 0x7f).
  - Exact ROTR4 + Zero-Carry-Add nibble packing of (sign, delta).
  - Flat-CSR escape records: (u16 << 16) | (r4 << 12) | k  (12-bit k supports K <= 4096).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open


@dataclass(frozen=True)
class GPT2Spec:
    name: str
    hf_id: str
    n_layers: int
    hidden: int
    n_head: int
    head_dim: int
    mlp_dim: int
    vocab_raw: int
    vocab_pad: int
    max_ctx: int
    ln_eps: float
    parallel: str  # "pp" or "tp"
    d0_heads: int
    d1_heads: int


SPECS: dict[str, GPT2Spec] = {
    "gpt2": GPT2Spec(
        name="gpt2",
        hf_id="openai-community/gpt2",
        n_layers=12,
        hidden=768,
        n_head=12,
        head_dim=64,
        mlp_dim=3072,
        vocab_raw=50257,
        vocab_pad=50272,
        max_ctx=1024,
        ln_eps=1e-5,
        parallel="tp",
        d0_heads=6,
        d1_heads=6,
    ),
    "gpt2-xl": GPT2Spec(
        name="gpt2-xl",
        hf_id="openai-community/gpt2-xl",
        n_layers=48,
        hidden=1600,
        n_head=25,
        head_dim=64,
        mlp_dim=6400,
        vocab_raw=50257,
        vocab_pad=50272,
        max_ctx=1024,
        ln_eps=1e-5,
        parallel="tp",
        d0_heads=13,
        d1_heads=12,
    ),
}

M_TILE = 16
WAVE_K = 128
HALF_WAVE_K = 64

# Byte sizes per elementary F=8 block (M=16)
BF16_WAVE_BYTES = M_TILE * WAVE_K * 2            # 4,096 B  (8 TMEM cols)
BF16_HALF_WAVE_BYTES = M_TILE * HALF_WAVE_K * 2  # 2,048 B  (4 active TMEM cols, 64 lanes x 32 B)
F8C12_WAVE_LOW_BYTES = M_TILE * WAVE_K           # 2,048 B
F8C12_WAVE_NIB_BYTES = M_TILE * WAVE_K // 2      # 1,024 B
F8C12_HALF_LOW_BYTES = M_TILE * HALF_WAVE_K      # 1,024 B
F8C12_HALF_NIB_BYTES = M_TILE * HALF_WAVE_K // 2 #   512 B

PACK_VERSION = "v7"

# Uniform stage sizes
S124M_BF16_BYTES = 6 * BF16_WAVE_BYTES                          # 24,576 B (24 KiB)
S124M_F8C12_BYTES = 6 * (F8C12_WAVE_LOW_BYTES + F8C12_WAVE_NIB_BYTES)  # 18,432 B (18 KiB)
S124M_O_BF16_BYTES = M_TILE * 384 * 2                           # 12,288 B (0x3000, 3 full F=8 waves)

SXL_1600_BF16_BYTES = 12 * BF16_WAVE_BYTES + BF16_HALF_WAVE_BYTES      # 51,200 B (50 KiB)
SXL_1600_F8C12_BYTES = (
    12 * (F8C12_WAVE_LOW_BYTES + F8C12_WAVE_NIB_BYTES)
    + F8C12_HALF_LOW_BYTES + F8C12_HALF_NIB_BYTES
)  # 38,400 B (37.5 KiB)

SXL_O0_BF16_BYTES = 6 * BF16_WAVE_BYTES + BF16_HALF_WAVE_BYTES         # 26,624 B (26 KiB)
SXL_O0_F8C12_BYTES = (
    6 * (F8C12_WAVE_LOW_BYTES + F8C12_WAVE_NIB_BYTES)
    + F8C12_HALF_LOW_BYTES + F8C12_HALF_NIB_BYTES
)  # 19,968 B (19.5 KiB)

SXL_O1_BF16_BYTES = 6 * BF16_WAVE_BYTES                                # 24,576 B (24 KiB)
SXL_O1_F8C12_BYTES = 6 * (F8C12_WAVE_LOW_BYTES + F8C12_WAVE_NIB_BYTES) # 18,432 B (18 KiB)


def get_spec(model_or_name: str) -> GPT2Spec:
    key = str(model_or_name).lower()
    if key in SPECS:
        return SPECS[key]
    if "gpt2-xl" in key or "gpt2_xl" in key:
        return SPECS["gpt2-xl"]
    if key.endswith("/gpt2") or key == "gpt2_124m" or "124m" in key:
        return SPECS["gpt2"]
    raise ValueError(f"Unknown GPT-2 model spec: {model_or_name!r}")


def resolve_model_dir(model: str | Path) -> Path:
    p = Path(model)
    if p.is_dir():
        return p.resolve()
    from huggingface_hub import snapshot_download
    local = snapshot_download(
        repo_id=str(model),
        allow_patterns=["*.safetensors", "*.safetensors.index.json", "config.json",
                        "tokenizer*", "vocab.json", "merges.txt"],
    )
    return Path(local).resolve()


def model_fingerprint(model_dir: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(list(model_dir.glob("*.safetensors")) + [model_dir / "config.json"]):
        if not path.exists():
            continue
        st = path.stat()
        h.update(f"{path.name}:{st.st_size}:".encode())
        with path.open("rb") as f:
            h.update(f.read(1 << 20))
            if st.st_size > (2 << 20):
                f.seek(st.st_size - (1 << 20))
                h.update(f.read(1 << 20))
    return h.hexdigest()[:16]


def load_hf_gpt2_weights(model_dir: Path, spec: GPT2Spec) -> dict[str, Any]:
    """Load GPT-2 weights from HF safetensors, transposing Conv1D [in,out] -> [out,in] BF16."""
    model_dir = Path(model_dir)
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        handles = {
            fname: safe_open(str(model_dir / fname), framework="pt", device="cpu")
            for fname in sorted(set(weight_map.values()))
        }
        get = lambda name: handles[weight_map[name]].get_tensor(name).to(torch.bfloat16).contiguous()
        has = lambda name: name in weight_map
    else:
        st_path = model_dir / "model.safetensors"
        if not st_path.exists():
            raise FileNotFoundError(f"No model.safetensors found in {model_dir}")
        handle = safe_open(str(st_path), framework="pt", device="cpu")
        keys = set(handle.keys())
        get = lambda name: handle.get_tensor(name).to(torch.bfloat16).contiguous()
        has = lambda name: name in keys

    pfx0 = "transformer." if has("transformer.wte.weight") else ""
    wte_raw = get(f"{pfx0}wte.weight")
    wpe = get(f"{pfx0}wpe.weight")
    assert tuple(wte_raw.shape) == (spec.vocab_raw, spec.hidden), wte_raw.shape
    assert tuple(wpe.shape) == (spec.max_ctx, spec.hidden), wpe.shape

    wte_pad = torch.zeros((spec.vocab_pad, spec.hidden), dtype=torch.bfloat16)
    wte_pad[:spec.vocab_raw] = wte_raw
    if spec.vocab_pad > spec.vocab_raw:
        # Repeat last valid vocab row into masked pad rows so F8C12 never picks hb=0 and spikes escapes.
        wte_pad[spec.vocab_raw:] = wte_pad[spec.vocab_raw - 1 : spec.vocab_raw]

    layers = []
    for i in range(spec.n_layers):
        p = f"{pfx0}h.{i}"
        # HF GPT-2 Conv1D stores weights as [in_features, out_features] -> transpose to [out, in].
        c_attn_w = get(f"{p}.attn.c_attn.weight").t().contiguous()
        c_proj_w = get(f"{p}.attn.c_proj.weight").t().contiguous()
        c_fc_w = get(f"{p}.mlp.c_fc.weight").t().contiguous()
        c_mlpp_w = get(f"{p}.mlp.c_proj.weight").t().contiguous()
        assert tuple(c_attn_w.shape) == (3 * spec.hidden, spec.hidden)
        assert tuple(c_proj_w.shape) == (spec.hidden, spec.hidden)
        assert tuple(c_fc_w.shape) == (spec.mlp_dim, spec.hidden)
        assert tuple(c_mlpp_w.shape) == (spec.hidden, spec.mlp_dim)
        layers.append({
            "ln_1_w": get(f"{p}.ln_1.weight"),
            "ln_1_b": get(f"{p}.ln_1.bias"),
            "qkv_w": c_attn_w,
            "qkv_b": get(f"{p}.attn.c_attn.bias"),
            "o_w": c_proj_w,
            "o_b": get(f"{p}.attn.c_proj.bias"),
            "ln_2_w": get(f"{p}.ln_2.weight"),
            "ln_2_b": get(f"{p}.ln_2.bias"),
            "fc_w": c_fc_w,
            "fc_b": get(f"{p}.mlp.c_fc.bias"),
            "down_w": c_mlpp_w,
            "down_b": get(f"{p}.mlp.c_proj.bias"),
        })

    return {
        "spec": spec,
        "wte": wte_pad,
        "wpe": wpe,
        "ln_f_w": get(f"{pfx0}ln_f.weight"),
        "ln_f_b": get(f"{pfx0}ln_f.bias"),
        "layers": layers,
    }


def make_synthetic_gpt2_weights(spec: GPT2Spec, seed: int = 42, scale: float = 0.02) -> dict[str, Any]:
    """Generate realistic BF16 GPT-2 weights for CPU/fast-bringup testing."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    rn = lambda *s, std=scale: (torch.randn(s, generator=g, dtype=torch.float32) * std).to(torch.bfloat16)
    wte_pad = torch.zeros((spec.vocab_pad, spec.hidden), dtype=torch.bfloat16)
    wte_pad[:spec.vocab_raw] = rn(spec.vocab_raw, spec.hidden)
    if spec.vocab_pad > spec.vocab_raw:
        wte_pad[spec.vocab_raw:] = wte_pad[spec.vocab_raw - 1 : spec.vocab_raw]
    layers = []
    for _ in range(spec.n_layers):
        layers.append({
            "ln_1_w": torch.ones(spec.hidden, dtype=torch.bfloat16) + rn(spec.hidden, std=0.05),
            "ln_1_b": rn(spec.hidden, std=0.01),
            "qkv_w": rn(3 * spec.hidden, spec.hidden),
            "qkv_b": rn(3 * spec.hidden, std=0.01),
            "o_w": rn(spec.hidden, spec.hidden, std=scale / np.sqrt(2 * spec.n_layers)),
            "o_b": rn(spec.hidden, std=0.01),
            "ln_2_w": torch.ones(spec.hidden, dtype=torch.bfloat16) + rn(spec.hidden, std=0.05),
            "ln_2_b": rn(spec.hidden, std=0.01),
            "fc_w": rn(spec.mlp_dim, spec.hidden),
            "fc_b": rn(spec.mlp_dim, std=0.01),
            "down_w": rn(spec.hidden, spec.mlp_dim, std=scale / np.sqrt(2 * spec.n_layers)),
            "down_b": rn(spec.hidden, std=0.01),
        })
    return {
        "spec": spec,
        "wte": wte_pad,
        "wpe": rn(spec.max_ctx, spec.hidden, std=0.01),
        "ln_f_w": torch.ones(spec.hidden, dtype=torch.bfloat16) + rn(spec.hidden, std=0.05),
        "ln_f_b": rn(spec.hidden, std=0.01),
        "layers": layers,
    }


# ---------------------------------------------------------------------------
# Generalized F=8 Block Packers & Exact Inverses (groups of 4w, 2w, +0.5w tail)
# ---------------------------------------------------------------------------

def _block_plan(k_stage: int, group_waves: int) -> list[tuple[int, int, int]]:
    """Return list of `(k_off, k_len, is_half)` covering `[0, k_stage)` with zero padding."""
    assert k_stage % HALF_WAVE_K == 0
    full_waves = k_stage // WAVE_K
    has_half = (k_stage % WAVE_K) == HALF_WAVE_K
    plan: list[tuple[int, int, int]] = []
    w = 0
    while w < full_waves:
        g = min(group_waves, full_waves - w)
        plan.append((w * WAVE_K, g * WAVE_K, 0))
        w += g
    if has_half:
        plan.append((full_waves * WAVE_K, HALF_WAVE_K, 1))
    return plan


def stage_byte_size(k_stage: int, engine: str) -> int:
    assert k_stage % HALF_WAVE_K == 0
    if engine == "bf16":
        return M_TILE * k_stage * 2
    if engine == "f8c12":
        return (M_TILE * k_stage * 3) // 2
    raise ValueError(f"Unknown engine {engine!r}")


def _lane_order_full_waves(arr_3d: np.ndarray, n_waves: int) -> np.ndarray:
    """`[N, 16, n_waves*128]` -> `[N, 128(tmem_lane), n_waves, 2(half), 8(e)]`."""
    n = arr_3d.shape[0]
    return (
        arr_3d.reshape(n, 4, 4, n_waves, 2, 8, 8)
        .transpose(0, 1, 5, 2, 3, 4, 6)
        .reshape(n, 128, n_waves, 2, 8)
    )


def _inv_lane_order_full_waves(ord_5d: np.ndarray, n_waves: int) -> np.ndarray:
    """Inverse of `_lane_order_full_waves`."""
    n = ord_5d.shape[0]
    return (
        ord_5d.reshape(n, 4, 8, 4, n_waves, 2, 8)
        .transpose(0, 1, 3, 4, 5, 2, 6)
        .reshape(n, M_TILE, n_waves * WAVE_K)
    )


def _lane_order_half_wave(arr_3d: np.ndarray) -> np.ndarray:
    """`[N, 16, 64]` -> `[N, 128(tmem_lane: q,j,r4), 8(e)]` (half=0 only; half=1 is 0.0)."""
    n = arr_3d.shape[0]
    return (
        arr_3d.reshape(n, 4, 4, 8, 8)
        .transpose(0, 1, 3, 2, 4)
        .reshape(n, 128, 8)
    )


def _inv_lane_order_half_wave(ord_3d: np.ndarray) -> np.ndarray:
    """Inverse of `_lane_order_half_wave`."""
    n = ord_3d.shape[0]
    return (
        ord_3d.reshape(n, 4, 8, 4, 8)
        .transpose(0, 1, 3, 2, 4)
        .reshape(n, M_TILE, HALF_WAVE_K)
    )


def _best_stage_hb_k8(pair_3d: np.ndarray) -> np.ndarray:
    n_stages = pair_3d.shape[0]
    flat = pair_3d.reshape(n_stages, -1)
    row_off = (np.arange(n_stages, dtype=np.int64) * 128)[:, None]
    hist = np.bincount((flat.astype(np.int64) + row_off).ravel(), minlength=n_stages * 128).reshape(n_stages, 128)
    cs = np.zeros((n_stages, 129), dtype=np.int64)
    cs[:, 1:] = np.cumsum(hist, axis=1)
    return np.argmax(cs[:, 8:129] - cs[:, 0:121], axis=1).astype(np.int32)


def pack_f8_bf16_staged(w: torch.Tensor, k_stage: int, group_waves: int = 4) -> np.ndarray:
    """Pack `[M, K]` BF16 (`M % 16 == 0`, `K % k_stage == 0`) -> `[n_stages, stage_bytes]` u8.

    Full-wave groups of `group_waves` (4 for XL -> STTM.x32, 2 for 124M -> STTM.x16) store
    `[pair, 128(lane), 32 B]` for 100% coalesced `LDG.E.256`. Any trailing 64-K half-wave
    stores `[64(active_lane), 32 B]` = 2,048 B (100% coalesced `LDG.E.256` on half-warp `j<4`).
    """
    assert w.dtype == torch.bfloat16 and w.ndim == 2
    m, k_total = w.shape
    assert m % M_TILE == 0 and k_total % k_stage == 0
    m_tiles, k_stages = m // M_TILE, k_total // k_stage
    n_stages = m_tiles * k_stages
    plan = _block_plan(k_stage, group_waves)
    u16_3d = (
        w.contiguous().view(torch.uint16).numpy()
        .reshape(m_tiles, M_TILE, k_stages, k_stage)
        .transpose(0, 2, 1, 3)
        .reshape(n_stages, M_TILE, k_stage)
    )
    parts: list[np.ndarray] = []
    for k_off, k_len, is_half in plan:
        blk = u16_3d[:, :, k_off:k_off + k_len]
        if is_half:
            ord_h = _lane_order_half_wave(blk)  # [N, 128, 8] u16 = [N, 2048 B]
            parts.append(np.ascontiguousarray(ord_h).view(np.uint8).reshape(n_stages, -1))
        else:
            nw = k_len // WAVE_K
            ord_f = _lane_order_full_waves(blk, nw)  # [N, 128, nw, 2, 8] u16
            # Store wave-first so each wave is 128 lanes x 32 B (4 KiB = 1x LDG.E.256/lane)
            parts.append(
                np.ascontiguousarray(ord_f.transpose(0, 2, 1, 3, 4)).view(np.uint8).reshape(n_stages, -1)
            )
    return np.ascontiguousarray(np.concatenate(parts, axis=1))


def unpack_f8_bf16_staged(packed: np.ndarray, m: int, k_total: int,
                          k_stage: int, group_waves: int = 4) -> torch.Tensor:
    """Bit-exact CPU inverse of `pack_f8_bf16_staged`."""
    m_tiles, k_stages = m // M_TILE, k_total // k_stage
    n_stages = m_tiles * k_stages
    plan = _block_plan(k_stage, group_waves)
    u16_3d = np.empty((n_stages, M_TILE, k_stage), dtype=np.uint16)
    pos = 0
    for k_off, k_len, is_half in plan:
        nbytes = M_TILE * k_len * 2
        raw = np.ascontiguousarray(packed[:, pos:pos + nbytes])
        pos += nbytes
        if is_half:
            ord_h = raw.view(np.uint16).reshape(n_stages, 128, 8)
            u16_3d[:, :, k_off:k_off + k_len] = _inv_lane_order_half_wave(ord_h)
        else:
            nw = k_len // WAVE_K
            ord_f = raw.view(np.uint16).reshape(n_stages, nw, 128, 2, 8).transpose(0, 2, 1, 3, 4)
            u16_3d[:, :, k_off:k_off + k_len] = _inv_lane_order_full_waves(ord_f, nw)
    assert pos == packed.shape[1]
    out = u16_3d.reshape(m_tiles, k_stages, M_TILE, k_stage).transpose(0, 2, 1, 3).reshape(m, k_total)
    return torch.from_numpy(np.ascontiguousarray(out)).view(torch.bfloat16)


def _rotr4_pack_pairs(d_pair: np.ndarray, s_pair: np.ndarray) -> np.ndarray:
    """Pack `[..., 2(half), 8(e)]` 3-bit delta + 1-bit sign into `[..., 2(u32)]` uint32."""
    shape = d_pair.shape[:-2]
    d_r = d_pair.reshape(*shape, 2, 2, 4)
    s_r = s_pair.reshape(*shape, 2, 2, 4)
    d_lo, d_hi = d_r[..., 0, :, :], d_r[..., 1, :, :]
    s_lo, s_hi = s_r[..., 0, :, :], s_r[..., 1, :, :]
    nv = np.zeros((*shape, 2), dtype=np.uint32)
    for b in range(4):
        bm1 = (b - 1) & 3
        byte_b = (
            (s_lo[..., b].astype(np.uint32) << 7)
            | (d_hi[..., b].astype(np.uint32) << 4)
            | (s_hi[..., bm1].astype(np.uint32) << 3)
            | d_lo[..., b].astype(np.uint32)
        )
        nv |= byte_b << (8 * b)
    return nv


def _rotr4_unpack_pairs(nv: np.ndarray, hb4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of `_rotr4_pack_pairs` + add `hb4`; returns `(hi_lo, hi_hi)` uint8 `[..., 2, 4]`."""
    shape = nv.shape[:-1]
    hi_lo = (nv & np.uint32(0x87878787)) + hb4
    rot = (nv >> np.uint32(4)) | (nv << np.uint32(28))
    hi_hi = (rot & np.uint32(0x87878787)) + hb4
    return (
        hi_lo.view(np.uint8).reshape(*shape, 2, 4),
        hi_hi.view(np.uint8).reshape(*shape, 2, 4),
    )


def _rotr4_pack_half(d_h: np.ndarray, s_h: np.ndarray) -> np.ndarray:
    """Pack `[..., 8(e)]` 3-bit delta + 1-bit sign into `[...]` uint32 (4 B/lane for half-wave)."""
    shape = d_h.shape[:-1]
    d_lo, d_hi = d_h[..., :4], d_h[..., 4:]
    s_lo, s_hi = s_h[..., :4], s_h[..., 4:]
    nv = np.zeros(shape, dtype=np.uint32)
    for b in range(4):
        bm1 = (b - 1) & 3
        byte_b = (
            (s_lo[..., b].astype(np.uint32) << 7)
            | (d_hi[..., b].astype(np.uint32) << 4)
            | (s_hi[..., bm1].astype(np.uint32) << 3)
            | d_lo[..., b].astype(np.uint32)
        )
        nv |= byte_b << (8 * b)
    return nv


def _rotr4_unpack_half(nv: np.ndarray, hb4: np.ndarray) -> np.ndarray:
    """Inverse of `_rotr4_pack_half` + add `hb4`; returns `hi` uint8 `[..., 8]`."""
    shape = nv.shape
    hi_lo = ((nv & np.uint32(0x87878787)) + hb4).view(np.uint8).reshape(*shape, 4)
    rot = (nv >> np.uint32(4)) | (nv << np.uint32(28))
    hi_hi = ((rot & np.uint32(0x87878787)) + hb4).view(np.uint8).reshape(*shape, 4)
    return np.concatenate([hi_lo, hi_hi], axis=-1)


def pack_f8_c12_staged(
    w: torch.Tensor, k_stage: int, group_waves: int = 4, chunk: int = 1024
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack `[M, K]` BF16 -> `(bodies[N, stage_bytes] u8, meta[N, 4, 2] u32, esc[] u32)`.

    Within each full-wave block of `nw` waves (`nw=4` for XL -> 12 KiB, `nw=2` for 124M -> 6 KiB):
      - Low bytes : `[N, nw//2 (or 1), 128(lane), 32 B]` (for even `nw`, wave pairs -> `LDG.E.256`)
      - Nib bytes : `[N, 128(lane), nw*8 B]` (for `nw=4`: 32 B `LDG.E.256`; for `nw=2`: 16 B `LDG.E.128`)
    Any trailing 64-K half-wave (1,536 B):
      - Low bytes : `[N, 64(active_lane), 16 B]` = 1,024 B (`LDG.E.128`)
      - Nib bytes : `[N, 64(active_lane),  8 B]` =   512 B (`LDG.E.64`)
    """
    assert w.dtype == torch.bfloat16 and w.ndim == 2
    m, k_total = w.shape
    assert m % M_TILE == 0 and k_total % k_stage == 0
    m_tiles, k_stages = m // M_TILE, k_total // k_stage
    n_stages = m_tiles * k_stages
    s_bytes = stage_byte_size(k_stage, "f8c12")
    plan = _block_plan(k_stage, group_waves)

    u16_all = (
        w.contiguous().view(torch.uint16).numpy()
        .reshape(m_tiles, M_TILE, k_stages, k_stage)
        .transpose(0, 2, 1, 3)
        .reshape(n_stages, M_TILE, k_stage)
    )
    bodies = np.empty((n_stages, s_bytes), dtype=np.uint8)
    meta_u32 = np.zeros((n_stages, 4, 2), dtype=np.uint32)
    esc_chunks: list[np.ndarray] = []
    esc_base = 0

    for s0 in range(0, n_stages, chunk):
        s1 = min(n_stages, s0 + chunk)
        nc = s1 - s0
        u16_np = np.ascontiguousarray(u16_all[s0:s1])
        pair_3d = ((u16_np >> 8) & 0x7F).astype(np.int32)
        hb_st = _best_stage_hb_k8(pair_3d)
        hb_bc = hb_st[:, None, None]
        in_win = (pair_3d >= hb_bc) & (pair_3d <= (hb_bc + 7))
        d_3d = np.where(in_win, pair_3d - hb_bc, 0).astype(np.uint8)
        low_3d = (u16_np & 0xFF).astype(np.uint8)
        sign_3d = ((u16_np >> 15) & 1).astype(np.uint8)

        pos = 0
        for k_off, k_len, is_half in plan:
            low_b = low_3d[:, :, k_off:k_off + k_len]
            d_b = d_3d[:, :, k_off:k_off + k_len]
            s_b = sign_3d[:, :, k_off:k_off + k_len]
            if is_half:
                low_ord = _lane_order_half_wave(low_b)  # [nc, 128, 8] u8 = 1,024 B
                d_ord = _lane_order_half_wave(d_b)
                s_ord = _lane_order_half_wave(s_b)
                nv = _rotr4_pack_half(d_ord, s_ord).view(np.uint8).reshape(nc, F8C12_HALF_NIB_BYTES)
                bodies[s0:s1, pos:pos + F8C12_HALF_LOW_BYTES] = low_ord.reshape(nc, F8C12_HALF_LOW_BYTES)
                pos += F8C12_HALF_LOW_BYTES
                bodies[s0:s1, pos:pos + F8C12_HALF_NIB_BYTES] = nv
                pos += F8C12_HALF_NIB_BYTES
            else:
                nw = k_len // WAVE_K
                assert nw % 2 == 0, f"Expected even group wave count, got {nw}"
                low_ord = _lane_order_full_waves(low_b, nw).reshape(nc, 128, nw // 2, 32)
                low_out = np.ascontiguousarray(low_ord.transpose(0, 2, 1, 3)).reshape(nc, nw * F8C12_WAVE_LOW_BYTES)
                d_ord = _lane_order_full_waves(d_b, nw)
                s_ord = _lane_order_full_waves(s_b, nw)
                nv = _rotr4_pack_pairs(d_ord, s_ord)  # [nc, 128, nw, 2] u32
                nib_out = np.ascontiguousarray(nv).view(np.uint8).reshape(nc, nw * F8C12_WAVE_NIB_BYTES)
                bodies[s0:s1, pos:pos + low_out.shape[1]] = low_out
                pos += low_out.shape[1]
                bodies[s0:s1, pos:pos + nib_out.shape[1]] = nib_out
                pos += nib_out.shape[1]
        assert pos == s_bytes

        meta_u32[s0:s1, :, 1] = hb_st[:, None].astype(np.uint32) << np.uint32(24)
        esc_s, esc_r, esc_k = np.nonzero(~in_win)
        if esc_s.size > 0:
            esc_q = (esc_r >> 2).astype(np.int64)
            esc_r4 = (esc_r & 3).astype(np.uint32)
            esc_u16 = u16_np[esc_s, esc_r, esc_k].astype(np.uint32)
            # 12-bit k supports K <= 4096 (GPT-2 XL K=1600 uses 11 bits: 0..1599).
            esc_rec = (esc_u16 << np.uint32(16)) | (esc_r4 << np.uint32(12)) | esc_k.astype(np.uint32)
            grp = esc_s.astype(np.int64) * 4 + esc_q
            order = np.argsort(grp, kind="stable")
            grp_s = grp[order]
            esc_chunks.append(np.ascontiguousarray(esc_rec[order], dtype=np.uint32))
            cnts = np.bincount(grp_s, minlength=nc * 4).astype(np.uint32)
            offs = np.zeros(nc * 4, dtype=np.uint32)
            if nc * 4 > 1:
                offs[1:] = np.cumsum(cnts[:-1], dtype=np.uint32)
            meta_u32[s0:s1, :, 0] = (offs + np.uint32(esc_base)).reshape(nc, 4)
            meta_u32[s0:s1, :, 1] |= cnts.reshape(nc, 4)
            esc_base += int(esc_s.size)

    esc_u32 = np.concatenate(esc_chunks, axis=0) if esc_chunks else np.zeros(0, dtype=np.uint32)
    return bodies, meta_u32, esc_u32


def unpack_f8_c12_staged(
    bodies: np.ndarray, meta_u32: np.ndarray, esc_u32: np.ndarray,
    m: int, k_total: int, k_stage: int, group_waves: int = 4, chunk: int = 1024,
) -> torch.Tensor:
    """Bit-exact CPU inverse of `pack_f8_c12_staged`."""
    m_tiles, k_stages = m // M_TILE, k_total // k_stage
    n_stages = m_tiles * k_stages
    plan = _block_plan(k_stage, group_waves)
    u16_3d = np.empty((n_stages, M_TILE, k_stage), dtype=np.uint16)

    for s0 in range(0, n_stages, chunk):
        s1 = min(n_stages, s0 + chunk)
        nc = s1 - s0
        hb_st = (meta_u32[s0:s1, 0, 1] >> np.uint32(24)).astype(np.uint32)
        pos = 0
        for k_off, k_len, is_half in plan:
            if is_half:
                low_b = bodies[s0:s1, pos:pos + F8C12_HALF_LOW_BYTES].reshape(nc, 128, 8).astype(np.uint16)
                pos += F8C12_HALF_LOW_BYTES
                nv = np.ascontiguousarray(
                    bodies[s0:s1, pos:pos + F8C12_HALF_NIB_BYTES]
                ).view(np.uint32).reshape(nc, 128)
                pos += F8C12_HALF_NIB_BYTES
                hb4 = (hb_st * np.uint32(0x01010101))[:, None]
                hi = _rotr4_unpack_half(nv, hb4)  # [nc, 128, 8] u8
                out_h = low_b | (hi.astype(np.uint16) << np.uint16(8))
                u16_3d[s0:s1, :, k_off:k_off + k_len] = _inv_lane_order_half_wave(out_h)
            else:
                nw = k_len // WAVE_K
                n_low = nw * F8C12_WAVE_LOW_BYTES
                n_nib = nw * F8C12_WAVE_NIB_BYTES
                low_b = np.ascontiguousarray(
                    bodies[s0:s1, pos:pos + n_low].reshape(nc, nw // 2, 128, 32).transpose(0, 2, 1, 3)
                ).reshape(nc, 128, nw, 2, 8).astype(np.uint16)
                pos += n_low
                nv = np.ascontiguousarray(
                    bodies[s0:s1, pos:pos + n_nib]
                ).view(np.uint32).reshape(nc, 128, nw, 2)
                pos += n_nib
                hb4 = (hb_st * np.uint32(0x01010101))[:, None, None, None]
                hi_lo, hi_hi = _rotr4_unpack_pairs(nv, hb4)  # [nc, 128, nw, 2, 4]
                out_f = np.empty((nc, 128, nw, 2, 8), dtype=np.uint16)
                out_f[:, :, :, 0, :] = low_b[:, :, :, 0, :] | (
                    hi_lo.astype(np.uint16).reshape(nc, 128, nw, 8) << np.uint16(8)
                )
                out_f[:, :, :, 1, :] = low_b[:, :, :, 1, :] | (
                    hi_hi.astype(np.uint16).reshape(nc, 128, nw, 8) << np.uint16(8)
                )
                u16_3d[s0:s1, :, k_off:k_off + k_len] = _inv_lane_order_full_waves(out_f, nw)
        assert pos == bodies.shape[1]

    cnts = (meta_u32[:, :, 1] & np.uint32(0xFFFFFF)).ravel()
    nz_idx = np.nonzero(cnts)[0]
    if nz_idx.size > 0:
        offs = meta_u32[:, :, 0].ravel()[nz_idx]
        nz_cnts = cnts[nz_idx]
        s_rep = np.repeat(nz_idx >> 2, nz_cnts)
        q_rep = np.repeat(nz_idx & 3, nz_cnts)
        tot_e = int(nz_cnts.sum())
        if tot_e == esc_u32.size and int(offs[0]) == 0:
            recs = esc_u32
        else:
            recs = np.concatenate([esc_u32[int(o):int(o) + int(c)] for o, c in zip(offs, nz_cnts)])
        u16_3d[
            s_rep,
            q_rep * 4 + ((recs >> np.uint32(12)) & np.uint32(3)).astype(np.int64),
            (recs & np.uint32(0xFFF)).astype(np.int64),
        ] = (recs >> np.uint32(16)).astype(np.uint16)

    out_u16 = u16_3d.reshape(m_tiles, k_stages, M_TILE, k_stage).transpose(0, 2, 1, 3).reshape(m, k_total)
    return torch.from_numpy(np.ascontiguousarray(out_u16)).view(torch.bfloat16)


def pack_f8_bf16_ksplits(
    w: torch.Tensor, k_splits: list[tuple[int, int]], group_waves: int = 4
) -> tuple[np.ndarray, int]:
    """Pack `[M, K]` BF16 with explicit ordered `(k_off, k_len)` splits (0% padding!).

    Returns `(flat_bytes u8, total_stages)` ordered tile-major then split-major so
    `[Local_K, Remote_K]` (or 4-stage `DOWN`) streams strictly sequentially in W13/W0..7.
    """
    assert w.dtype == torch.bfloat16 and w.ndim == 2
    m, k_total = w.shape
    assert m % M_TILE == 0
    assert sum(kl for _, kl in k_splits) == k_total
    m_tiles = m // M_TILE
    packed_splits: list[np.ndarray] = []
    for k_off, k_len in k_splits:
        sub = w[:, k_off:k_off + k_len].contiguous()
        packed_splits.append(pack_f8_bf16_staged(sub, k_len, group_waves=group_waves))
    if len(packed_splits) == 1:
        return packed_splits[0].reshape(-1), m_tiles
    chunks = [packed_splits[s][t] for t in range(m_tiles) for s in range(len(packed_splits))]
    return np.ascontiguousarray(np.concatenate(chunks, axis=0)), m_tiles * len(packed_splits)


def unpack_f8_bf16_ksplits(
    flat: np.ndarray, m: int, k_total: int, k_splits: list[tuple[int, int]], group_waves: int = 4
) -> torch.Tensor:
    """Bit-exact CPU inverse of `pack_f8_bf16_ksplits`."""
    m_tiles = m // M_TILE
    split_bytes = [stage_byte_size(kl, "bf16") for _, kl in k_splits]
    tile_bytes = sum(split_bytes)
    assert flat.size == m_tiles * tile_bytes, f"{flat.size} != {m_tiles * tile_bytes}"
    out = torch.empty((m, k_total), dtype=torch.bfloat16)
    pos = 0
    for s_idx, (k_off, k_len) in enumerate(k_splits):
        sb = split_bytes[s_idx]
        arr = np.empty((m_tiles, sb), dtype=np.uint8)
        for t in range(m_tiles):
            base = t * tile_bytes + pos
            arr[t] = flat[base:base + sb]
        out[:, k_off:k_off + k_len] = unpack_f8_bf16_staged(arr, m, k_len, k_len, group_waves=group_waves)
        pos += sb
    return out


def pack_f8_c12_ksplits(
    w: torch.Tensor, k_splits: list[tuple[int, int]], group_waves: int = 4
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Pack `[M, K]` BF16 with explicit ordered `(k_off, k_len)` splits into F8C12."""
    assert w.dtype == torch.bfloat16 and w.ndim == 2
    m, k_total = w.shape
    assert m % M_TILE == 0
    assert sum(kl for _, kl in k_splits) == k_total
    m_tiles = m // M_TILE
    bs, ms, es = [], [], []
    esc_base = 0
    for k_off, k_len in k_splits:
        sub = w[:, k_off:k_off + k_len].contiguous()
        b, meta, e = pack_f8_c12_staged(sub, k_len, group_waves=group_waves)
        if e.size > 0:
            meta[:, :, 0] += np.uint32(esc_base)
            esc_base += int(e.size)
            es.append(e)
        bs.append(b)
        ms.append(meta)
    n_sp = len(k_splits)
    if n_sp == 1:
        esc_all = es[0] if es else np.zeros(0, dtype=np.uint32)
        return bs[0].reshape(-1), ms[0], esc_all, m_tiles
    b_chunks = [bs[s][t] for t in range(m_tiles) for s in range(n_sp)]
    m_chunks = [ms[s][t] for t in range(m_tiles) for s in range(n_sp)]
    esc_all = np.concatenate(es, axis=0) if es else np.zeros(0, dtype=np.uint32)
    return (
        np.ascontiguousarray(np.concatenate(b_chunks, axis=0)),
        np.ascontiguousarray(np.stack(m_chunks, axis=0)),
        esc_all,
        m_tiles * n_sp,
    )


def unpack_f8_c12_ksplits(
    flat: np.ndarray, meta_all: np.ndarray, esc_all: np.ndarray,
    m: int, k_total: int, k_splits: list[tuple[int, int]], group_waves: int = 4
) -> torch.Tensor:
    """Bit-exact CPU inverse of `pack_f8_c12_ksplits`."""
    m_tiles = m // M_TILE
    n_sp = len(k_splits)
    split_bytes = [stage_byte_size(kl, "f8c12") for _, kl in k_splits]
    tile_bytes = sum(split_bytes)
    assert flat.size == m_tiles * tile_bytes
    assert meta_all.shape == (m_tiles * n_sp, 4, 2)
    out = torch.empty((m, k_total), dtype=torch.bfloat16)
    pos = 0
    for s_idx, (k_off, k_len) in enumerate(k_splits):
        sb = split_bytes[s_idx]
        arr = np.empty((m_tiles, sb), dtype=np.uint8)
        m_arr = meta_all[s_idx::n_sp]
        for t in range(m_tiles):
            base = t * tile_bytes + pos
            arr[t] = flat[base:base + sb]
        out[:, k_off:k_off + k_len] = unpack_f8_c12_staged(arr, m_arr, esc_all, m, k_len, k_len, group_waves=group_waves)
        pos += sb
    return out


# ---------------------------------------------------------------------------
# Per-Model Die Matrix Layout & Aux Buffer Builders (norms, biases, wpe)
# ---------------------------------------------------------------------------

def _iter_die_matrices_gpt2(weights: dict[str, Any], side: int):
    """Yield `(matrix_bf16, k_splits, group_waves, tag)` in exact kernel stage order."""
    spec: GPT2Spec = weights["spec"]
    h = spec.hidden
    if spec.name == "gpt2":
        # GPT-2 124M TP_v2: N=2 Megatron-TP (6Q/6KV heads/die, 0.00% HBM padding).
        # Full K=768 stages: QKV[0..71] + FC[0..95] + DOWN[0..95] (2 K-halves) per layer, then LM[0..1570].
        # Raw-BF16 half-K O stages (K=384, 12 x 48 = 576) are appended separately at o_offset_bytes.
        q_len = 6 * spec.head_dim  # 384
        q_start = 0 if side == 0 else q_len
        k_start = h + q_start
        v_start = 2 * h + q_start
        mh = spec.mlp_dim // 2     # 1536
        vh = spec.vocab_pad // 2   # 25136
        ks = [(0, h)]
        ks_down = [(0, h), (h, h)]
        for lyr in weights["layers"]:
            qkv = torch.cat([
                lyr["qkv_w"][q_start:q_start + q_len],
                lyr["qkv_w"][k_start:k_start + q_len],
                lyr["qkv_w"][v_start:v_start + q_len],
            ], dim=0).contiguous()
            yield qkv, ks, 2, "qkv"
            yield lyr["fc_w"][side * mh:(side + 1) * mh].contiguous(), ks, 2, "fc"
            yield lyr["down_w"][:, side * mh:(side + 1) * mh].contiguous(), ks_down, 2, "down"
        yield weights["wte"][side * vh:(side + 1) * vh].contiguous(), ks, 2, "lm"
    else:
        # GPT-2 XL: N=2 Megatron-TP with Local-First 832/768 K-split (0.00% padding!).
        #   - Die 0 owns hidden rows [0..831] (52 tiles), Die 1 owns [832..1599] (48 tiles).
        #   - QKV/FC/LM: pack [Local_K, Remote_K] = [(0,832),(832,768)] on D0, [(832,768),(0,832)] on D1.
        #   - O        : natural [0..99] order on both dies for 1-hop symmetric AR+LN.
        #   - DOWN     : natural [0..99] order on both dies for 1-hop symmetric AR+LN; 4 sub-stages [832,768,832,768].
        d0h = spec.d0_heads * spec.head_dim  # 832
        d1h = spec.d1_heads * spec.head_dim  # 768
        q_start = 0 if side == 0 else d0h
        q_len = d0h if side == 0 else d1h
        n_h = spec.d0_heads if side == 0 else spec.d1_heads
        ks_1600 = [(0, d0h), (d0h, d1h)] if side == 0 else [(d0h, d1h), (0, d0h)]
        ks_o = [(0, q_len)]
        ks_down = [(0, d0h), (d0h, d1h), (h, d0h), (h + d0h, d1h)]
        k_start = h + q_start
        v_start = 2 * h + q_start
        mh = spec.mlp_dim // 2

        for lyr in weights["layers"]:
            qkv = torch.cat([
                lyr["qkv_w"][q_start:q_start + q_len],
                lyr["qkv_w"][k_start:k_start + q_len],
                lyr["qkv_w"][v_start:v_start + q_len],
            ], dim=0).contiguous()
            yield qkv, ks_1600, 4, "qkv"
            yield lyr["o_w"][:, q_start:q_start + q_len].contiguous(), ks_o, 4, "o"
            yield lyr["fc_w"][side * mh:(side + 1) * mh].contiguous(), ks_1600, 4, "fc"
            yield lyr["down_w"][:, side * mh:(side + 1) * mh].contiguous(), ks_down, 4, "down"
        vh = spec.vocab_pad // 2
        yield weights["wte"][side * vh:(side + 1) * vh].contiguous(), ks_1600, 4, "lm"


def build_aux_buffer(weights: dict[str, Any]) -> tuple[np.ndarray, dict[str, int]]:
    """Pack BF16 norms/biases/wpe plus FP32 deferred-LayerNorm `{c_gamma, c_beta}` tables.

    Returns `(aux_bytes u8, byte_offsets dict)` so kernels index via simple base + offset.
    Every section is 256-byte aligned for coalesced LDC/LDG reads.
    """
    spec: GPT2Spec = weights["spec"]
    chunks: list[np.ndarray] = []
    offs: dict[str, int] = {}
    cursor = 0

    def _push_bytes(key: str, b: np.ndarray) -> None:
        nonlocal cursor
        b = np.ascontiguousarray(b).reshape(-1)
        pad = (-b.size) & 255
        offs[key] = cursor
        chunks.append(b)
        if pad:
            chunks.append(np.zeros(pad, dtype=np.uint8))
        cursor += int(b.size) + pad

    def _push(key: str, t: torch.Tensor) -> None:
        _push_bytes(key, t.to(torch.bfloat16).contiguous().view(torch.uint8).numpy())

    def _push_f32(key: str, t: torch.Tensor) -> None:
        _push_bytes(key, t.to(torch.float32).contiguous().view(torch.uint8).numpy())

    def _cgb_pair(w_mat: torch.Tensor, g_vec: torch.Tensor, b_vec: torch.Tensor,
                  bias: torch.Tensor | None = None) -> torch.Tensor:
        wf = w_mat.to(torch.float64)
        c_g = wf @ g_vec.to(torch.float64)
        c_b = wf @ b_vec.to(torch.float64)
        if bias is not None:
            c_b = c_b + bias.to(torch.float64)
        return torch.stack([c_g.to(torch.float32), c_b.to(torch.float32)], dim=-1).contiguous()

    ln_1_w = torch.stack([l["ln_1_w"] for l in weights["layers"]], dim=0)
    ln_1_b = torch.stack([l["ln_1_b"] for l in weights["layers"]], dim=0)
    ln_2_w = torch.stack([l["ln_2_w"] for l in weights["layers"]], dim=0)
    ln_2_b = torch.stack([l["ln_2_b"] for l in weights["layers"]], dim=0)
    qkv_b = torch.stack([l["qkv_b"] for l in weights["layers"]], dim=0)
    o_b = torch.stack([l["o_b"] for l in weights["layers"]], dim=0)
    fc_b = torch.stack([l["fc_b"] for l in weights["layers"]], dim=0)
    down_b = torch.stack([l["down_b"] for l in weights["layers"]], dim=0)

    _push("ln_1_w", ln_1_w)
    _push("ln_1_b", ln_1_b)
    _push("ln_2_w", ln_2_w)
    _push("ln_2_b", ln_2_b)
    _push("ln_f_w", weights["ln_f_w"])
    _push("ln_f_b", weights["ln_f_b"])
    _push("qkv_b", qkv_b)
    _push("o_b", o_b)
    _push("fc_b", fc_b)
    _push("down_b", down_b)
    _push("wpe", weights["wpe"])

    # Interleaved gamma table [2*n_layers + 1, hidden]: ln_1_w[0], ln_2_w[0], ..., ln_f_w
    ln_w_list: list[torch.Tensor] = []
    for lyr in weights["layers"]:
        ln_w_list.append(lyr["ln_1_w"])
        ln_w_list.append(lyr["ln_2_w"])
    ln_w_list.append(weights["ln_f_w"])
    _push("ln_w_all", torch.stack(ln_w_list, dim=0))

    # Precomputed FP32 interleaved {c_gamma = W@gamma, c_beta = W@beta + bias} in exact die-local row order.
    h = spec.hidden
    vh = spec.vocab_pad // 2
    assert spec.parallel == "tp", f"Expected parallel='tp', got {spec.parallel!r}"
    d0h = spec.d0_heads * spec.head_dim
    d1h = spec.d1_heads * spec.head_dim
    mh = spec.mlp_dim // 2
    for side in (0, 1):
        q_start = 0 if side == 0 else d0h
        q_len = d0h if side == 0 else d1h
        k_start = h + q_start
        v_start = 2 * h + q_start
        qkv_list, fc_list = [], []
        for lyr in weights["layers"]:
            qkv_w_s = torch.cat([
                lyr["qkv_w"][q_start:q_start + q_len],
                lyr["qkv_w"][k_start:k_start + q_len],
                lyr["qkv_w"][v_start:v_start + q_len],
            ], dim=0)
            qkv_b_s = torch.cat([
                lyr["qkv_b"][q_start:q_start + q_len],
                lyr["qkv_b"][k_start:k_start + q_len],
                lyr["qkv_b"][v_start:v_start + q_len],
            ], dim=0)
            qkv_list.append(_cgb_pair(qkv_w_s, lyr["ln_1_w"], lyr["ln_1_b"], qkv_b_s))
            fc_w_s = lyr["fc_w"][side * mh:(side + 1) * mh]
            fc_b_s = lyr["fc_b"][side * mh:(side + 1) * mh]
            fc_list.append(_cgb_pair(fc_w_s, lyr["ln_2_w"], lyr["ln_2_b"], fc_b_s))
        _push_f32(f"qkv_cgb_d{side}", torch.stack(qkv_list, dim=0))
        _push_f32(f"fc_cgb_d{side}", torch.stack(fc_list, dim=0))
    for side in (0, 1):
        wte_s = weights["wte"][side * vh:(side + 1) * vh]
        _push_f32(f"lm_cgb_d{side}", _cgb_pair(wte_s, weights["ln_f_w"], weights["ln_f_b"]))

    offs["total_bytes"] = cursor
    return np.concatenate(chunks, axis=0), offs


def pack_gpt2_model(weights: dict[str, Any], engine: str, verify: bool = False) -> dict[str, Any]:
    """Pack GPT-2 (124M TP_v2 or XL TP) into die-0 / die-1 buffers for `engine` in {'bf16', 'f8c12', 'lm_f8'}."""
    if engine not in ("bf16", "f8c12", "lm_f8"):
        raise ValueError(f"Unknown engine {engine!r}")
    spec: GPT2Spec = weights["spec"]
    if engine == "lm_f8" and spec.name != "gpt2":
        raise ValueError(f"engine='lm_f8' is only supported for 'gpt2' (124M), got {spec.name!r}")
    is_124m = spec.name == "gpt2"
    has_em = engine in ("f8c12", "lm_f8")
    out: dict[str, Any] = {}
    stage_counts = [0, 0]
    full_stage_counts = [0, 0]
    o_stage_counts = [0, 0]
    o_offset_bytes = [0, 0]
    o_bytes = [0, 0]
    layer_full_bytes = [0, 0]
    total_escs = [0, 0]
    total_elems = 0
    layer_bytes = [0, 0]
    lm_bytes = [0, 0]

    for side in (0, 1):
        bodies_list: list[np.ndarray] = []
        lm_only_bodies: list[np.ndarray] = []
        meta_list: list[np.ndarray] = []
        esc_list: list[np.ndarray] = []
        esc_cursor = 0
        for mat, k_splits, gw, tag in _iter_die_matrices_gpt2(weights, side):
            total_elems += int(mat.numel())
            use_f8 = (engine == "f8c12") or (engine == "lm_f8" and tag == "lm")
            if not use_f8:
                flat_b, n_st = pack_f8_bf16_ksplits(mat, k_splits, group_waves=gw)
                if verify:
                    rec = unpack_f8_bf16_ksplits(flat_b, mat.shape[0], mat.shape[1], k_splits, group_waves=gw)
                    diff = int((mat.view(torch.uint16) != rec.view(torch.uint16)).sum())
                    assert diff == 0, f"BF16 mismatch side={side} tag={tag}: {diff}"
                nbytes = int(flat_b.size)
            else:
                flat_b, m, e, n_st = pack_f8_c12_ksplits(mat, k_splits, group_waves=gw)
                if verify:
                    rec = unpack_f8_c12_ksplits(flat_b, m, e, mat.shape[0], mat.shape[1], k_splits, group_waves=gw)
                    diff = int((mat.view(torch.uint16) != rec.view(torch.uint16)).sum())
                    assert diff == 0, f"F8C12 mismatch side={side} tag={tag}: {diff}"
                if e.size > 0:
                    m[:, :, 0] += np.uint32(esc_cursor)
                    esc_cursor += int(e.size)
                    esc_list.append(e)
                meta_list.append(m.reshape(-1))
                nbytes = int(flat_b.size)

            if is_124m and tag == "lm" and engine == "lm_f8":
                lm_only_bodies.append(flat_b)
                lm_bytes[side] += nbytes
            else:
                bodies_list.append(flat_b)
                stage_counts[side] += n_st
                full_stage_counts[side] += n_st
                if tag == "lm":
                    lm_bytes[side] += nbytes
                else:
                    layer_bytes[side] += nbytes
                    layer_full_bytes[side] += nbytes

        if is_124m:
            w_full = np.concatenate(bodies_list, axis=0)
            o_bodies: list[np.ndarray] = []
            q_len = 6 * spec.head_dim
            q_start = 0 if side == 0 else q_len
            for lyr in weights["layers"]:
                o_mat = lyr["o_w"][:, q_start:q_start + q_len].contiguous()
                total_elems += int(o_mat.numel())
                ob = pack_f8_bf16_staged(o_mat, q_len, group_waves=2)
                assert ob.shape == (48, S124M_O_BF16_BYTES), ob.shape
                if verify:
                    rec = unpack_f8_bf16_staged(ob, spec.hidden, q_len, q_len, group_waves=2)
                    diff = int((o_mat.view(torch.uint16) != rec.view(torch.uint16)).sum())
                    assert diff == 0, f"O BF16 mismatch side={side}: {diff}"
                o_bodies.append(ob.reshape(-1))
                o_stage_counts[side] += 48
                stage_counts[side] += 48
                o_bytes[side] += int(ob.size)
                layer_bytes[side] += int(ob.size)
            o_flat = np.concatenate(o_bodies, axis=0)
            o_offset_bytes[side] = int(w_full.size)
            out[f"w{side}"] = np.concatenate([w_full, o_flat], axis=0)
            if engine == "lm_f8":
                out[f"lm{side}"] = np.concatenate(lm_only_bodies, axis=0)
        else:
            out[f"w{side}"] = np.concatenate(bodies_list, axis=0)

        if has_em:
            all_meta = np.concatenate(meta_list, axis=0)
            all_esc = np.concatenate(esc_list, axis=0) if esc_list else np.zeros(0, dtype=np.uint32)
            out[f"em{side}"] = np.concatenate([all_meta, all_esc, np.zeros(32, dtype=np.uint32)], axis=0)
            total_escs[side] = esc_cursor

    aux_bytes, aux_offs = build_aux_buffer(weights)
    out["aux"] = aux_bytes

    raw_weight_bytes = int(out["w0"].size + out["w1"].size)
    if is_124m and engine == "lm_f8":
        raw_weight_bytes += int(out["lm0"].size + out["lm1"].size)
    if has_em:
        raw_weight_bytes += int(out["em0"].nbytes + out["em1"].nbytes)

    meta_dict: dict[str, Any] = {
        "pack_version": PACK_VERSION,
        "model": spec.name,
        "parallel": spec.parallel,
        "engine": engine,
        "n_layers": spec.n_layers,
        "hidden": spec.hidden,
        "n_head": spec.n_head,
        "head_dim": spec.head_dim,
        "mlp_dim": spec.mlp_dim,
        "vocab_raw": spec.vocab_raw,
        "vocab_pad": spec.vocab_pad,
        "lm_tiles16_per_die": (spec.vocab_pad // 2) // M_TILE,
        "max_ctx": spec.max_ctx,
        "stages_per_die": stage_counts,
        "body_bytes_per_die": [int(out["w0"].size), int(out["w1"].size)],
        "layer_bytes_per_die": layer_bytes,
        "lm_bytes_per_die": lm_bytes,
        "em_bytes_per_die": [int(out["em0"].nbytes), int(out["em1"].nbytes)] if has_em else [0, 0],
        "escapes_per_die": total_escs,
        "total_weight_elems": total_elems,
        "raw_weight_bytes": raw_weight_bytes,
        "bits_per_weight": round(8.0 * raw_weight_bytes / total_elems, 4),
        "aux_offsets": aux_offs,
    }
    if is_124m:
        meta_dict.update({
            "d0_heads": spec.d0_heads,
            "d1_heads": spec.d1_heads,
            "full_stages_per_die": full_stage_counts,
            "o_stages_per_die": o_stage_counts,
            "o_offset_bytes": o_offset_bytes,
            "layer_full_bytes_per_die": layer_full_bytes,
            "o_bytes_per_die": o_bytes,
        })
    out["meta"] = meta_dict
    return out


def load_or_pack_gpt2(
    model_dir: Path, model_name: str, engine: str, cache_dir: Path | None = None, verify: bool = False
) -> dict[str, Any]:
    spec = get_spec(model_name)
    fp = model_fingerprint(model_dir)
    slot = (cache_dir / f"{spec.name}_{engine}_{PACK_VERSION}_{fp}") if cache_dir is not None else None
    if slot is not None and (slot / "meta.json").exists():
        meta = json.loads((slot / "meta.json").read_text())
        data: dict[str, Any] = {
            "meta": meta,
            "w0": np.fromfile(slot / "w0.bin", dtype=np.uint8),
            "w1": np.fromfile(slot / "w1.bin", dtype=np.uint8),
            "aux": np.fromfile(slot / "aux.bin", dtype=np.uint8),
        }
        if (slot / "lm0.bin").exists():
            data["lm0"] = np.fromfile(slot / "lm0.bin", dtype=np.uint8)
            data["lm1"] = np.fromfile(slot / "lm1.bin", dtype=np.uint8)
        if engine in ("f8c12", "lm_f8"):
            data["em0"] = np.fromfile(slot / "em0.bin", dtype=np.uint32)
            data["em1"] = np.fromfile(slot / "em1.bin", dtype=np.uint32)
        return data

    weights = load_hf_gpt2_weights(model_dir, spec)
    data = pack_gpt2_model(weights, engine, verify=verify)
    if slot is not None:
        slot.mkdir(parents=True, exist_ok=True)
        for key in ("w0", "w1", "lm0", "lm1", "aux", "em0", "em1"):
            if key in data:
                data[key].tofile(slot / f"{key}.bin")
        (slot / "meta.json").write_text(json.dumps(data["meta"], indent=2) + "\n")
    return data
