"""Llama-3.2-1B weight & KV-cache packer for the B200 dual-die SASS megakernels.

Supports both kernels:
  - `bf16`  : Uncompressed 16.0 bpw F=8 Fake-M 32 KiB/stage layout (2.4715 GB total)
  - `f8c12` : 100% lossless 12.02 bpw ROTR4 + per-stage half-base + flat-CSR escapes (24 KiB/stage)

Also provides:
  - Llama-3.2 RoPE cos/sin table (`[max_ctx, 64]` BF16, half-split HF layout)
  - HF prefill helper (produces native non-interleaved BF16 prefix K/V `[16, L, 8, 64]`)
  - Disk cache for packed die buffers so repeat runs skip re-packing (~1-2 s load)
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open

DEFAULT_MODEL = "unsloth/Llama-3.2-1B-Instruct"

HIDDEN = 2048
N_LAYERS = 16
Q_HEADS = 32
KV_HEADS = 8
HEAD_DIM = 64
MLP_DIM = 8192
VOCAB = 128256
RMS_EPS = 1e-5
ROPE_THETA = 500000.0

M_TILE = 16
K_STAGE = 1024
STAGES_PER_LAYER = 192 + 128 + 1024 + 512  # QKV(192) + O(128) + GU(1024) + DOWN(512) = 1856
LM_TILES16_PER_DIE = (VOCAB // 2) // M_TILE  # 4008
TOTAL_STAGES_PER_DIE = N_LAYERS * STAGES_PER_LAYER + LM_TILES16_PER_DIE * 2  # 37,712

BF16_STAGE_BYTES = 32768   # 16 x 1024 x 2 B
F8C12_LOW_BYTES = 16384
F8C12_NIB_BYTES = 8192
F8C12_STAGE_BYTES = F8C12_LOW_BYTES + F8C12_NIB_BYTES  # 24,576 B
ACT_BYTES = 1638400


def resolve_model_dir(model: str | Path = DEFAULT_MODEL) -> Path:
    """Return local path for a HF model directory or download from HuggingFace Hub."""
    p = Path(model)
    if p.is_dir():
        return p.resolve()
    from huggingface_hub import snapshot_download
    local = snapshot_download(
        repo_id=str(model),
        allow_patterns=["*.safetensors", "*.safetensors.index.json", "config.json", "tokenizer*"],
    )
    return Path(local).resolve()


def model_fingerprint(model_dir: Path) -> str:
    """Fast content hash over safetensors + config.json for cache keying."""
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


def load_hf_weights(model_dir: Path) -> dict[str, Any]:
    """Load Llama-3.2-1B BF16 weights from safetensors (single or sharded)."""
    model_dir = Path(model_dir)
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        handles = {fname: safe_open(str(model_dir / fname), framework="pt", device="cpu")
                   for fname in sorted(set(weight_map.values()))}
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

    layers = []
    for i in range(N_LAYERS):
        pfx = f"model.layers.{i}"
        layers.append({
            "wq": get(f"{pfx}.self_attn.q_proj.weight"),
            "wk": get(f"{pfx}.self_attn.k_proj.weight"),
            "wv": get(f"{pfx}.self_attn.v_proj.weight"),
            "wo": get(f"{pfx}.self_attn.o_proj.weight"),
            "wgate": get(f"{pfx}.mlp.gate_proj.weight"),
            "wup": get(f"{pfx}.mlp.up_proj.weight"),
            "wdown": get(f"{pfx}.mlp.down_proj.weight"),
            "norm_in": get(f"{pfx}.input_layernorm.weight"),
            "norm_post": get(f"{pfx}.post_attention_layernorm.weight"),
        })
    embed = get("model.embed_tokens.weight")
    lm_head = get("lm_head.weight") if has("lm_head.weight") else embed
    return {
        "layers": layers,
        "norm_final": get("model.norm.weight"),
        "lm_head": lm_head,
    }


def build_llama3_rope_table(max_ctx: int, theta: float = ROPE_THETA) -> torch.Tensor:
    """Build `[max_ctx, 64]` BF16 `[cos[0..31], sin[0..31]]` table matching HF Llama-3.2 scaling."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM))
    factor, low_f, high_f, old_ctx = 32.0, 1.0, 4.0, 8192.0
    low_wl, high_wl = old_ctx / low_f, old_ctx / high_f
    scaled = []
    for f in inv_freq.tolist():
        wl = 2.0 * math.pi / f
        if wl < high_wl:
            scaled.append(f)
        elif wl > low_wl:
            scaled.append(f / factor)
        else:
            smooth = (old_ctx / wl - low_f) / (high_f - low_f)
            scaled.append((1.0 - smooth) * f / factor + smooth * f)
    inv_f = torch.tensor(scaled, dtype=torch.float32)
    pos = torch.arange(max_ctx, dtype=torch.float32)[:, None]
    freqs = pos * inv_f[None, :]
    return torch.cat([freqs.cos(), freqs.sin()], dim=1).to(torch.bfloat16).contiguous()


def build_norm_vector(weights: dict[str, Any]) -> np.ndarray:
    """Concatenate `(2 * N_LAYERS + 1) x 2048` BF16 RMSNorm weights as raw bytes."""
    norm_cat = torch.cat(
        [t for lyr in weights["layers"] for t in (lyr["norm_in"], lyr["norm_post"])]
        + [weights["norm_final"]],
        dim=0,
    ).contiguous()
    return np.ascontiguousarray(norm_cat.view(torch.uint8).numpy())


def _iter_die_matrices(weights: dict[str, Any], side: int):
    """Yield `(M_half, K_total)` BF16 weight slabs for die `side` in exact kernel stage order."""
    for lyr in weights["layers"]:
        q_half = lyr["wq"][side * 1024:(side + 1) * 1024]
        k_half = lyr["wk"][side * 256:(side + 1) * 256]
        v_half = lyr["wv"][side * 256:(side + 1) * 256]
        yield torch.cat([q_half, k_half, v_half], dim=0).contiguous()

        yield lyr["wo"][:, side * 1024:(side + 1) * 1024].contiguous()

        g_half = lyr["wgate"][side * 4096:(side + 1) * 4096]
        u_half = lyr["wup"][side * 4096:(side + 1) * 4096]
        gu_pairs = torch.stack(
            [g_half.reshape(256, M_TILE, HIDDEN), u_half.reshape(256, M_TILE, HIDDEN)],
            dim=1,
        ).reshape(8192, HIDDEN).contiguous()
        yield gu_pairs

        yield lyr["wdown"][:, side * 4096:(side + 1) * 4096].contiguous()

    lm_w = weights["lm_head"]
    vocab_half = lm_w.shape[0] // 2
    assert vocab_half % M_TILE == 0
    yield lm_w[side * vocab_half:(side + 1) * vocab_half].contiguous()


# ---------------------------------------------------------------------------
# Uncompressed 16.0 bpw BF16 packer (F=8 Fake-M, 32 KiB/stage)
# ---------------------------------------------------------------------------

def pack_f8_bf16_half(w_half: torch.Tensor) -> np.ndarray:
    """Pack `[M_half, K_total]` BF16 -> `[n_stages, 32768]` uint8 for 100% coalesced LDG.256."""
    assert w_half.dtype == torch.bfloat16 and w_half.ndim == 2
    m_half, k_total = w_half.shape
    assert m_half % M_TILE == 0 and k_total % K_STAGE == 0
    m_tiles16, k_stages = m_half // M_TILE, k_total // K_STAGE
    n_stages = m_tiles16 * k_stages
    bits = (
        w_half.contiguous().view(torch.int16)
        .reshape(m_tiles16, M_TILE, k_stages, K_STAGE)
        .permute(0, 2, 1, 3)
        .reshape(n_stages, 4, 4, 8, 2, 8, 8)
        .permute(0, 3, 1, 5, 2, 4, 6)
        .contiguous()
    )
    return np.ascontiguousarray(bits.view(torch.uint8).numpy().reshape(n_stages, BF16_STAGE_BYTES))


def unpack_f8_bf16_half(packed: np.ndarray, m_half: int, k_total: int) -> torch.Tensor:
    """Exact CPU inverse of `pack_f8_bf16_half`."""
    m_tiles16, k_stages = m_half // M_TILE, k_total // K_STAGE
    n_stages = m_tiles16 * k_stages
    u16 = torch.from_numpy(np.ascontiguousarray(packed)).view(torch.int16).reshape(n_stages, 8, 4, 8, 4, 2, 8)
    bits_3d = u16.permute(0, 2, 4, 1, 5, 3, 6).reshape(n_stages, M_TILE, K_STAGE)
    out = bits_3d.reshape(m_tiles16, k_stages, M_TILE, K_STAGE).permute(0, 2, 1, 3).contiguous()
    return out.reshape(m_half, k_total).view(torch.bfloat16)


def pack_model_bf16(weights: dict[str, Any]) -> dict[str, Any]:
    """Pack full Llama-3.2-1B into die-0 / die-1 uncompressed BF16 weight buffers."""
    out = {}
    for side in (0, 1):
        slabs = [pack_f8_bf16_half(mat).reshape(-1) for mat in _iter_die_matrices(weights, side)]
        out[f"w{side}"] = np.concatenate(slabs, axis=0)
    out["norm_w"] = build_norm_vector(weights)
    vocab = int(weights["lm_head"].shape[0])
    out["meta"] = {
        "engine": "bf16",
        "n_layers": len(weights["layers"]),
        "vocab": vocab,
        "lm_tiles16": (vocab // 2) // M_TILE,
        "total_stages_per_die": int(out["w0"].size // BF16_STAGE_BYTES),
        "body_bytes_per_die": int(out["w0"].size),
    }
    return out


# ---------------------------------------------------------------------------
# 100% Lossless 12.02 bpw F8C12 packer (ROTR4 + per-stage hb + flat-CSR escapes)
# ---------------------------------------------------------------------------

def _best_stage_hb_k8(pair_3d: np.ndarray) -> np.ndarray:
    n_stages = pair_3d.shape[0]
    flat = pair_3d.reshape(n_stages, -1)
    row_off = (np.arange(n_stages, dtype=np.int64) * 128)[:, None]
    hist = np.bincount((flat.astype(np.int64) + row_off).ravel(), minlength=n_stages * 128).reshape(n_stages, 128)
    cs = np.zeros((n_stages, 129), dtype=np.int64)
    cs[:, 1:] = np.cumsum(hist, axis=1)
    return np.argmax(cs[:, 8:129] - cs[:, 0:121], axis=1).astype(np.int32)


def _f8_lane_order(arr_3d: np.ndarray) -> np.ndarray:
    n_stages = arr_3d.shape[0]
    return (
        arr_3d.reshape(n_stages, 4, 4, 8, 2, 8, 8)
        .transpose(0, 1, 5, 2, 3, 4, 6)
        .reshape(n_stages, 128, 128)
    )


def pack_f8_c12_half(w_half: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack `[M_half, K_total]` BF16 -> `(bodies[N, 24576] u8, meta[N, 4, 2] u32, esc[] u32)`."""
    assert w_half.dtype == torch.bfloat16 and w_half.ndim == 2
    m_half, k_total = w_half.shape
    assert m_half % M_TILE == 0 and k_total % K_STAGE == 0
    m_tiles16, k_stages = m_half // M_TILE, k_total // K_STAGE
    n_stages = m_tiles16 * k_stages

    u16_all = (
        w_half.contiguous().view(torch.uint16).numpy()
        .reshape(m_tiles16, M_TILE, k_stages, K_STAGE)
        .transpose(0, 2, 1, 3)
        .reshape(n_stages, M_TILE, K_STAGE)
    )
    bodies = np.empty((n_stages, F8C12_STAGE_BYTES), dtype=np.uint8)
    meta_u32 = np.zeros((n_stages, 4, 2), dtype=np.uint32)
    esc_chunks: list[np.ndarray] = []
    esc_base = 0
    chunk = 1024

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

        low_ord = _f8_lane_order(low_3d).reshape(nc, 128, 4, 32)
        bodies[s0:s1, 0:F8C12_LOW_BYTES] = np.ascontiguousarray(
            low_ord.transpose(0, 2, 1, 3)
        ).reshape(nc, F8C12_LOW_BYTES)

        d_ord = _f8_lane_order(d_3d).reshape(nc, 128, 2, 8, 2, 4)
        s_ord = _f8_lane_order(sign_3d).reshape(nc, 128, 2, 8, 2, 4)
        d_lo, d_hi = d_ord[..., 0, :], d_ord[..., 1, :]
        s_lo, s_hi = s_ord[..., 0, :], s_ord[..., 1, :]

        nv = np.zeros((nc, 128, 2, 8), dtype=np.uint32)
        for b in range(4):
            bm1 = (b - 1) & 3
            byte_b = (
                (s_lo[..., b].astype(np.uint32) << 7)
                | (d_hi[..., b].astype(np.uint32) << 4)
                | (s_hi[..., bm1].astype(np.uint32) << 3)
                | d_lo[..., b].astype(np.uint32)
            )
            nv |= byte_b << (8 * b)
        bodies[s0:s1, F8C12_LOW_BYTES:F8C12_STAGE_BYTES] = np.ascontiguousarray(
            nv.transpose(0, 2, 1, 3)
        ).view(np.uint8).reshape(nc, F8C12_NIB_BYTES)

        meta_u32[s0:s1, :, 1] = hb_st[:, None].astype(np.uint32) << np.uint32(24)
        esc_s, esc_r, esc_k = np.nonzero(~in_win)
        if esc_s.size > 0:
            esc_q = (esc_r >> 2).astype(np.int64)
            esc_r4 = (esc_r & 3).astype(np.uint32)
            esc_u16 = u16_np[esc_s, esc_r, esc_k].astype(np.uint32)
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


def unpack_f8_c12_half(bodies: np.ndarray, meta_u32: np.ndarray, esc_u32: np.ndarray,
                       m_half: int, k_total: int) -> torch.Tensor:
    """Bit-exact CPU inverse of `pack_f8_c12_half`."""
    m_tiles16, k_stages = m_half // M_TILE, k_total // K_STAGE
    n_stages = m_tiles16 * k_stages
    u16_3d = np.empty((n_stages, M_TILE, K_STAGE), dtype=np.uint16)
    chunk = 1024
    for s0 in range(0, n_stages, chunk):
        s1 = min(n_stages, s0 + chunk)
        nc = s1 - s0
        hb_st = (meta_u32[s0:s1, 0, 1] >> np.uint32(24)).astype(np.uint32)
        hb4 = (hb_st * np.uint32(0x01010101))[:, None, None]

        low_u32 = np.ascontiguousarray(
            bodies[s0:s1, 0:F8C12_LOW_BYTES].reshape(nc, 4, 128, 32).transpose(0, 2, 1, 3)
        ).view(np.uint32).reshape(nc, 128, 16, 2)
        nv = np.ascontiguousarray(
            bodies[s0:s1, F8C12_LOW_BYTES:F8C12_STAGE_BYTES].reshape(nc, 2, 128, 32).transpose(0, 2, 1, 3)
        ).view(np.uint32).reshape(nc, 128, 16)

        hi_lo = (nv & np.uint32(0x87878787)) + hb4
        rot = (nv >> np.uint32(4)) | (nv << np.uint32(28))
        hi_hi = (rot & np.uint32(0x87878787)) + hb4

        lo_b = low_u32.view(np.uint8).reshape(nc, 128, 16, 2, 4).astype(np.uint16)
        hi_b0 = hi_lo.view(np.uint8).reshape(nc, 128, 16, 4).astype(np.uint16)
        hi_b1 = hi_hi.view(np.uint8).reshape(nc, 128, 16, 4).astype(np.uint16)
        out_chunk = np.empty((nc, 128, 16, 2, 4), dtype=np.uint16)
        out_chunk[..., 0, :] = lo_b[..., 0, :] | (hi_b0 << np.uint16(8))
        out_chunk[..., 1, :] = lo_b[..., 1, :] | (hi_b1 << np.uint16(8))
        u16_3d[s0:s1] = (
            out_chunk.reshape(nc, 4, 8, 4, 8, 2, 8)
            .transpose(0, 1, 3, 4, 5, 2, 6)
            .reshape(nc, M_TILE, K_STAGE)
        )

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
        u16_3d[s_rep, q_rep * 4 + ((recs >> np.uint32(12)) & np.uint32(3)).astype(np.int64),
               (recs & np.uint32(0x3FF)).astype(np.int64)] = (recs >> np.uint32(16)).astype(np.uint16)

    out_u16 = u16_3d.reshape(m_tiles16, k_stages, M_TILE, K_STAGE).transpose(0, 2, 1, 3).reshape(m_half, k_total)
    return torch.from_numpy(np.ascontiguousarray(out_u16)).view(torch.bfloat16)


def pack_model_f8c12(weights: dict[str, Any], verify: bool = False) -> dict[str, Any]:
    """Pack full Llama-3.2-1B into die-0 / die-1 100%-lossless 12.02 bpw F8C12 buffers."""
    out: dict[str, Any] = {}
    total_escs = [0, 0]
    for side in (0, 1):
        bodies_list, meta_list, esc_list = [], [], []
        esc_cursor = 0
        for mat in _iter_die_matrices(weights, side):
            b, m, e = pack_f8_c12_half(mat)
            if verify:
                rec = unpack_f8_c12_half(b, m, e, mat.shape[0], mat.shape[1])
                diff = int((mat.view(torch.uint16) != rec.view(torch.uint16)).sum())
                assert diff == 0, f"F8C12 round-trip mismatch on side {side} {tuple(mat.shape)}: {diff}"
            if e.size > 0:
                m[:, :, 0] += np.uint32(esc_cursor)
                esc_cursor += int(e.size)
                esc_list.append(e)
            bodies_list.append(b.reshape(-1))
            meta_list.append(m.reshape(-1))
        all_bodies = np.concatenate(bodies_list, axis=0)
        all_meta = np.concatenate(meta_list, axis=0)
        all_esc = np.concatenate(esc_list, axis=0) if esc_list else np.zeros(0, dtype=np.uint32)
        em_u32 = np.concatenate([all_meta, all_esc, np.zeros(32, dtype=np.uint32)], axis=0)
        out[f"w{side}"] = all_bodies
        out[f"em{side}"] = em_u32
        total_escs[side] = esc_cursor

    out["norm_w"] = build_norm_vector(weights)
    vocab = int(weights["lm_head"].shape[0])
    total_stages = int(out["w0"].size // F8C12_STAGE_BYTES)
    total_weights = total_stages * 2 * M_TILE * K_STAGE
    raw_bytes = int(out["w0"].size + out["w1"].size + out["em0"].nbytes + out["em1"].nbytes)
    out["meta"] = {
        "engine": "f8c12",
        "n_layers": len(weights["layers"]),
        "vocab": vocab,
        "lm_tiles16": (vocab // 2) // M_TILE,
        "total_stages_per_die": total_stages,
        "body_bytes_per_die": int(out["w0"].size),
        "em0_bytes": int(out["em0"].nbytes),
        "em1_bytes": int(out["em1"].nbytes),
        "escapes_per_die": total_escs,
        "bits_per_weight": round(8.0 * raw_bytes / total_weights, 4),
    }
    return out


# ---------------------------------------------------------------------------
# Disk Cache & Prefix KV Helpers
# ---------------------------------------------------------------------------

def load_or_pack_weights(model_dir: Path, engine: str, cache_dir: Path | None = None) -> dict[str, Any]:
    """Pack (or load cached) weights for `engine` in {'bf16', 'f8c12'}."""
    if engine not in ("bf16", "f8c12"):
        raise ValueError(f"Unknown engine {engine!r}; expected 'bf16' or 'f8c12'")
    fp = model_fingerprint(model_dir)
    slot = (cache_dir / f"{engine}_{fp}") if cache_dir is not None else None
    if slot is not None and (slot / "meta.json").exists():
        meta = json.loads((slot / "meta.json").read_text())
        data: dict[str, Any] = {
            "meta": meta,
            "w0": np.fromfile(slot / "w0.bin", dtype=np.uint8),
            "w1": np.fromfile(slot / "w1.bin", dtype=np.uint8),
            "norm_w": np.fromfile(slot / "norm_w.bin", dtype=np.uint8),
        }
        if engine == "f8c12":
            data["em0"] = np.fromfile(slot / "em0.bin", dtype=np.uint32)
            data["em1"] = np.fromfile(slot / "em1.bin", dtype=np.uint32)
        return data

    weights = load_hf_weights(model_dir)
    data = pack_model_bf16(weights) if engine == "bf16" else pack_model_f8c12(weights)
    if slot is not None:
        slot.mkdir(parents=True, exist_ok=True)
        for key in ("w0", "w1", "norm_w", "em0", "em1"):
            if key in data:
                data[key].tofile(slot / f"{key}.bin")
        (slot / "meta.json").write_text(json.dumps(data["meta"], indent=2) + "\n")
    return data


def split_prefix_kv_for_dies(prefill_k: torch.Tensor, prefill_v: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Convert HF prefill K/V `[16, L, 8, 64]` BF16 -> die0/die1 `[128, L * 128]` uint8 2D blocks."""
    assert prefill_k.shape == prefill_v.shape and prefill_k.ndim == 4
    n_layers, seq_len, kv_heads, head_dim = prefill_k.shape
    assert n_layers == N_LAYERS and kv_heads == KV_HEADS and head_dim == HEAD_DIM
    kv = torch.stack([prefill_k.to(torch.bfloat16), prefill_v.to(torch.bfloat16)], dim=1)  # [16, 2, L, 8, 64]
    kv = kv.permute(0, 1, 3, 2, 4).contiguous()  # [16, 2, 8, L, 64]
    d0 = kv[:, :, 0:4, :, :].contiguous().view(torch.uint8).cpu().numpy().reshape(n_layers * 8, seq_len * 128)
    d1 = kv[:, :, 4:8, :, :].contiguous().view(torch.uint8).cpu().numpy().reshape(n_layers * 8, seq_len * 128)
    return np.ascontiguousarray(d0), np.ascontiguousarray(d1)


def extract_hf_cache_kv(past_key_values) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract `[16, L, 8, 64]` BF16 K and V tensors across transformers 4.48+ DynamicCache APIs."""
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        ks = [t[0].transpose(0, 1).detach().contiguous() for t in past_key_values.key_cache]
        vs = [t[0].transpose(0, 1).detach().contiguous() for t in past_key_values.value_cache]
    elif hasattr(past_key_values, "layers"):
        ks = [lyr.keys[0].transpose(0, 1).detach().contiguous() for lyr in past_key_values.layers]
        vs = [lyr.values[0].transpose(0, 1).detach().contiguous() for lyr in past_key_values.layers]
    else:
        ks = [pair[0][0].transpose(0, 1).detach().contiguous() for pair in past_key_values]
        vs = [pair[1][0].transpose(0, 1).detach().contiguous() for pair in past_key_values]
    return torch.stack(ks, dim=0), torch.stack(vs, dim=0)
