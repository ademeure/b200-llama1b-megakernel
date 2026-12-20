"""CUDA Driver API runtime for the 5 GPT-2 pure-SASS B200 decode megakernels.

Reuses `DieBuffer`, `encode_tma_2d`, and `detect_b200_topology` from `runtime.py`, and adds
optional CUDA 13.4+ persisting-L2 window setup for GPT-2 124M zero-DRAM residency.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from runtime import (
    BLOCK_THREADS,
    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
    CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
    CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
    CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
    CU_MEM_ALLOC_GRANULARITY_MINIMUM,
    CU_MEM_ALLOCATION_TYPE_PINNED,
    CU_MEM_LOCATION_TYPE_DEVICE,
    CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN,
    CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL,
    CU_TENSOR_MAP_DATA_TYPE_UINT8,
    CU_TENSOR_MAP_SWIZZLE_128B,
    CU_TENSOR_MAP_SWIZZLE_NONE,
    CUlaunchAttribute,
    CUlaunchConfig,
    CUmemAccessDesc,
    CUmemAllocationProp,
    DieBuffer,
    _get_driver,
    detect_b200_topology,
    encode_tma_2d,
)

KERNELS_DIR = Path(__file__).resolve().parent / "kernels"

# Optional CUDA L2 persistence constants (used by GPT-2 124M zero-DRAM kernels)
CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE = 108
CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE = 109
CU_LIMIT_PERSISTING_L2_CACHE_SIZE = 0x06
CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW = 1
CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION = 11
CU_ACCESS_PROPERTY_NORMAL = 0
CU_ACCESS_PROPERTY_STREAMING = 1
CU_ACCESS_PROPERTY_PERSISTING = 2

S124M_SMEM_BYTES_BY_ENGINE = {
    "bf16": 0x38000,   # 229,376 B (224 KiB <= 232,448 B opt-in; 8 x 24 KiB BF16 smem_pin)
    "lm_f8": 0x38000,  # 229,376 B (224 KiB <= 232,448 B opt-in; 8 x 24 KiB BF16 smem_pin)
    "f8c12": 0x38B00,  # 232,192 B (<= 232,448 B opt-in; 11 x 18 KiB F8C12 smem_pin + cl=2)
}
S124M_SMEM_BYTES = 0x38000
S124M_ACT_HEADER_BYTES = 0x1000
S124M_ACT_SET_STRIDE = 0x30000
S124M_KV_OFFSET = 0x61000


class _CUaccessPolicyWindow(ctypes.Structure):
    _fields_ = [
        ("base_ptr", ctypes.c_void_p),
        ("num_bytes", ctypes.c_size_t),
        ("hitRatio", ctypes.c_float),
        ("hitProp", ctypes.c_int),
        ("missProp", ctypes.c_int),
    ]


class _CUlaunchClusterDim(ctypes.Structure):
    _fields_ = [("x", ctypes.c_uint32), ("y", ctypes.c_uint32), ("z", ctypes.c_uint32)]


class _CUlaunchAttributeValueFull(ctypes.Union):
    _fields_ = [
        ("pad", ctypes.c_ubyte * 64),
        ("accessPolicyWindow", _CUaccessPolicyWindow),
        ("clusterDim", _CUlaunchClusterDim),
    ]


class _CUlaunchAttributeFull(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_int),
        ("pad", ctypes.c_int),
        ("value", _CUlaunchAttributeValueFull),
    ]


class _CUlaunchConfigFull(ctypes.Structure):
    _fields_ = [
        ("gridDimX", ctypes.c_uint32),
        ("gridDimY", ctypes.c_uint32),
        ("gridDimZ", ctypes.c_uint32),
        ("blockDimX", ctypes.c_uint32),
        ("blockDimY", ctypes.c_uint32),
        ("blockDimZ", ctypes.c_uint32),
        ("sharedMemBytes", ctypes.c_uint32),
        ("hStream", ctypes.c_void_p),
        ("attrs", ctypes.POINTER(_CUlaunchAttributeFull)),
        ("numAttrs", ctypes.c_uint32),
    ]


class DualDieContigBuffer:
    """Single contiguous VA spanning two die-pinned physical allocations (enables 1 APW for both dies)."""

    def __init__(self, per_die_bytes: int, dom0: int | None, dom1: int | None, device: int = 0) -> None:
        cu = _get_driver()
        self._cu = cu
        self.req_bytes = int(per_die_bytes)
        self._handles: list[int] = []
        self._va = 0
        self.total_mapped_bytes = 0
        self.aligned_bytes = 0
        self.ptr0 = 0
        self.ptr1 = 0
        self._is_vmm = False

        if dom0 is not None and dom1 is not None:
            props = []
            gran = 0
            for dom in (dom0, dom1):
                prop = CUmemAllocationProp()
                prop.type = CU_MEM_ALLOCATION_TYPE_PINNED
                prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
                prop.location.u.localized.deviceId = int(device)
                prop.location.u.localized.localityDomainId = int(dom)
                g_c = ctypes.c_size_t(0)
                cu.check(
                    cu.cuMemGetAllocationGranularity(
                        ctypes.byref(g_c), ctypes.byref(prop), CU_MEM_ALLOC_GRANULARITY_MINIMUM
                    ),
                    "cuMemGetAllocationGranularity",
                )
                gran = max(gran, int(g_c.value))
                props.append(prop)
            aligned = ((max(1, per_die_bytes) + gran - 1) // gran) * gran
            total = 2 * aligned
            va = ctypes.c_uint64(0)
            cu.check(cu.cuMemAddressReserve(ctypes.byref(va), total, gran, 0, 0), "cuMemAddressReserve(dual)")
            created: list[int] = []
            mapped = 0
            try:
                for idx, prop in enumerate(props):
                    h = ctypes.c_uint64(0)
                    cu.check(cu.cuMemCreate(ctypes.byref(h), aligned, ctypes.byref(prop), 0), f"cuMemCreate(d{idx})")
                    created.append(int(h.value))
                    cu.check(
                        cu.cuMemMap(va.value + idx * aligned, aligned, 0, h.value, 0),
                        f"cuMemMap(d{idx})",
                    )
                    mapped += 1
                desc = CUmemAccessDesc()
                desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE
                desc.location.u.id = int(device)
                desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE
                cu.check(cu.cuMemSetAccess(va.value, total, ctypes.byref(desc), 1), "cuMemSetAccess(dual)")
            except BaseException:
                for i in range(mapped):
                    cu.cuMemUnmap(va.value + i * aligned, aligned)
                for h_val in created:
                    cu.cuMemRelease(h_val)
                cu.cuMemAddressFree(va.value, total)
                raise
            self._handles = created
            self._va = int(va.value)
            self.aligned_bytes = aligned
            self.total_mapped_bytes = total
            self.ptr0 = int(va.value)
            self.ptr1 = int(va.value + aligned)
            self._is_vmm = True
            for side, ptr, dom in ((0, self.ptr0, dom0), (1, self.ptr1, dom1)):
                obs = ctypes.c_int(-2)
                err = cu.cuPointerGetAttribute(ctypes.byref(obs), CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL, ptr)
                if err == 0 and int(obs.value) != int(dom):
                    self.free()
                    raise RuntimeError(f"DualDieContigBuffer side={side}: expected dom {dom}, got {obs.value}")
        else:
            aligned = ((max(1, per_die_bytes) + 255) // 256) * 256
            total = 2 * aligned
            va = ctypes.c_uint64(0)
            cu.check(cu.cuMemAlloc(ctypes.byref(va), total), "cuMemAlloc(dual)")
            self._va = int(va.value)
            self.aligned_bytes = aligned
            self.total_mapped_bytes = total
            self.ptr0 = int(va.value)
            self.ptr1 = int(va.value + aligned)

    def copy_die(self, side: int, arr: np.ndarray) -> None:
        arr = np.ascontiguousarray(arr)
        assert arr.nbytes <= self.aligned_bytes
        dst = self.ptr0 if side == 0 else self.ptr1
        self._cu.check(self._cu.cuMemcpyHtoD(dst, arr.ctypes.data, arr.nbytes), f"cuMemcpyHtoD(dual d{side})")

    def free(self) -> None:
        if not self._va:
            return
        if self._is_vmm:
            for idx in range(len(self._handles)):
                self._cu.cuMemUnmap(self._va + idx * self.aligned_bytes, self.aligned_bytes)
            for h_val in self._handles:
                self._cu.cuMemRelease(h_val)
            self._cu.cuMemAddressFree(self._va, self.total_mapped_bytes)
            self._handles = []
        else:
            self._cu.cuMemFree(self._va)
        self._va = 0
        self.ptr0 = 0
        self.ptr1 = 0

AUX_OFF_KEYS = (
    "ln_1_w", "ln_1_b", "ln_2_w", "ln_2_b", "ln_f_w", "ln_f_b",
    "qkv_b", "o_b", "fc_b", "down_b", "wpe", "total_bytes",
    "ln_w_all",
    "qkv_cgb_d0", "qkv_cgb_d1",
    "fc_cgb_d0", "fc_cgb_d1",
    "lm_cgb_d0", "lm_cgb_d1",
)

XL_SMEM_BYTES_BY_ENGINE = {"bf16": 0x30000, "f8c12": 0x30000}  # 192 KiB both (6-slot double-buffered HMMA)
XL_SMEM_BYTES = 0x30000
XL_ACT_HEADER_BYTES = 0x1000
XL_ACT_SET_STRIDE = 0x2e0000
XL_KV_OFFSET = 0x5d0000
XL_DEFAULT_PF_WIN = {"bf16": 1024, "f8c12": 1024}


def _dma_dump_range(cu: Any, dev_ptr: int, nbytes: int) -> np.ndarray:
    """Copy `[dev_ptr, dev_ptr+nbytes)` via a fresh non-blocking stream without stalling on default stream."""
    lib = cu.lib
    if not hasattr(lib, "_gpt2_dma_bound"):
        lib.cuStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32]
        lib.cuStreamCreate.restype = ctypes.c_int
        lib.cuStreamSynchronize.argtypes = [ctypes.c_void_p]
        lib.cuStreamSynchronize.restype = ctypes.c_int
        lib.cuStreamDestroy_v2.argtypes = [ctypes.c_void_p]
        lib.cuStreamDestroy_v2.restype = ctypes.c_int
        lib.cuMemcpyDtoHAsync_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p]
        lib.cuMemcpyDtoHAsync_v2.restype = ctypes.c_int
        lib._gpt2_dma_bound = True
    out = np.zeros((nbytes + 3) // 4, dtype=np.uint32)
    stream = ctypes.c_void_p()
    cu.check(lib.cuStreamCreate(ctypes.byref(stream), 1), "cuStreamCreate(CU_STREAM_NON_BLOCKING)")
    try:
        cu.check(
            lib.cuMemcpyDtoHAsync_v2(out.ctypes.data, ctypes.c_uint64(dev_ptr), nbytes, stream),
            "cuMemcpyDtoHAsync_v2(diag)",
        )
        cu.check(lib.cuStreamSynchronize(stream), "cuStreamSynchronize(diag)")
    finally:
        lib.cuStreamDestroy_v2(stream)
    return out


class GPT2XLRunner:
    """Persistent dual-die B200 runner for `gpt2_xl_bf16.cubin` / `gpt2_xl_f8c12.cubin`."""

    def __init__(
        self,
        packed: dict[str, Any],
        engine: str = "bf16",
        cubin_path: Path | None = None,
        max_ctx: int = 1024,
        pf_window_units: int | None = None,
        allow_unplaced: bool = False,
        cluster_size: int = 4,
    ) -> None:
        if engine not in ("bf16", "f8c12"):
            raise ValueError(f"Unknown engine {engine!r}")
        self.engine = engine
        self.meta = dict(packed["meta"])
        self.n_layers = int(self.meta["n_layers"])
        self.hidden = int(self.meta["hidden"])
        self.head_dim = int(self.meta["head_dim"])
        self.vocab_raw = int(self.meta["vocab_raw"])
        self.vocab_pad = int(self.meta["vocab_pad"])
        self.lm_tiles16 = int(self.meta["lm_tiles16_per_die"])
        self.max_ctx = int(max_ctx)
        self.pf_window_units: int | None = None if pf_window_units is None else int(pf_window_units)
        self.cluster_size = int(cluster_size)

        cu = _get_driver()
        self._cu = cu
        self.sm_side_bytes, self.placed, self.topo = detect_b200_topology(allow_unplaced=allow_unplaced)
        topo_cl = int(self.topo.get("cluster_size", 1))
        if topo_cl < 2:
            self.cluster_size = 1
        elif self.cluster_size not in (1, 2, 4):
            self.cluster_size = max(1, min(self.cluster_size, topo_cl))
        dom0 = 0 if self.placed else None
        dom1 = 1 if self.placed else None
        if self.placed and int(self.topo.get("side0_sms", 0)) < int(self.topo.get("side1_sms", 0)):
            dom0, dom1 = 1, 0
            self.sm_side_bytes = bytes((b ^ 0x80) if b != 0xFF else 0xFF for b in self.sm_side_bytes)
            self.topo = dict(self.topo)
            self.topo["side0_sms"], self.topo["side1_sms"] = self.topo["side1_sms"], self.topo["side0_sms"]
            self.topo["swapped_dies"] = True

        # Round weight buffer sizes up to full 32 KiB TMA units (zero out-of-bounds TMA reads)
        w0_raw = np.ascontiguousarray(packed["w0"])
        w1_raw = np.ascontiguousarray(packed["w1"])
        self.units_d0 = (int(w0_raw.size) + 32767) // 32768
        self.units_d1 = (int(w1_raw.size) + 32767) // 32768
        self.w0_buf = DieBuffer(self.units_d0 * 32768, dom0)
        self.w1_buf = DieBuffer(self.units_d1 * 32768, dom1)
        self.w0_buf.copy_from_numpy(w0_raw)
        self.w1_buf.copy_from_numpy(w1_raw)

        self.lm_off_d0_256 = int(self.meta["layer_bytes_per_die"][0]) // 256
        self.lm_off_d1_256 = int(self.meta["layer_bytes_per_die"][1]) // 256
        assert int(self.meta["layer_bytes_per_die"][0]) % 256 == 0
        assert int(self.meta["layer_bytes_per_die"][1]) % 256 == 0

        self.em0_buf: DieBuffer | None = None
        self.em1_buf: DieBuffer | None = None
        if engine in ("f8c12", "lm_f8"):
            em0 = np.ascontiguousarray(packed["em0"])
            em1 = np.ascontiguousarray(packed["em1"])
            self.em0_buf = DieBuffer(em0.nbytes, dom0)
            self.em1_buf = DieBuffer(em1.nbytes, dom1)
            self.em0_buf.copy_from_numpy(em0)
            self.em1_buf.copy_from_numpy(em1)

        aux_np = np.ascontiguousarray(packed["aux"])
        self.aux_buf = DieBuffer(aux_np.nbytes, None)
        self.aux_buf.copy_from_numpy(aux_np)
        aux_offs_arr = np.array([int(self.meta["aux_offsets"][k]) for k in AUX_OFF_KEYS], dtype=np.uint32)
        self.aux_offs_buf = DieBuffer(aux_offs_arr.nbytes, None)
        self.aux_offs_buf.copy_from_numpy(aux_offs_arr)

        # Workspace + KV cache per die (Die 0: 13 heads, Die 1: 12 heads)
        kv_d0_bytes = self.n_layers * 13 * 2 * self.max_ctx * self.head_dim * 2
        kv_d1_bytes = self.n_layers * 12 * 2 * self.max_ctx * self.head_dim * 2
        self.rw0_buf = DieBuffer(XL_KV_OFFSET + kv_d0_bytes, dom0)
        self.rw1_buf = DieBuffer(XL_KV_OFFSET + kv_d1_bytes, dom1)

        self.sm_side_buf = DieBuffer(256, None)
        self.sm_side_buf.copy_from_numpy(np.frombuffer(self.sm_side_bytes, dtype=np.uint8))

        self.logits_t = torch.empty((self.vocab_raw,), dtype=torch.float32, device="cuda")
        self.out_toks_t = torch.empty((2048,), dtype=torch.int32, device="cuda")

        # 256B-promoted 2D TMA descriptors: dim0=256, stride0=256, box0=16, box1=128 -> 2 KiB sink pulls 32 KiB/unit
        self.mw0 = encode_tma_2d(
            self.w0_buf.ptr, CU_TENSOR_MAP_DATA_TYPE_UINT8, 256, self.units_d0 * 128, 256, 16, 128,
            CU_TENSOR_MAP_SWIZZLE_NONE,
        )
        self.mw1 = encode_tma_2d(
            self.w1_buf.ptr, CU_TENSOR_MAP_DATA_TYPE_UINT8, 256, self.units_d1 * 128, 256, 16, 128,
            CU_TENSOR_MAP_SWIZZLE_NONE,
        )
        # 2D TMA descriptors for Die 0 (13h) / Die 1 (12h) KV caches: 128 B/row, box = 128 x 64 (8 KiB = 64 tok)
        assert self.max_ctx >= 64 and self.max_ctx % 64 == 0
        self.mkv0 = encode_tma_2d(
            self.rw0_buf.ptr + XL_KV_OFFSET, CU_TENSOR_MAP_DATA_TYPE_UINT8,
            128, self.n_layers * 13 * 2 * self.max_ctx, 128, 128, 64,
            CU_TENSOR_MAP_SWIZZLE_128B,
        )
        self.mkv1 = encode_tma_2d(
            self.rw1_buf.ptr + XL_KV_OFFSET, CU_TENSOR_MAP_DATA_TYPE_UINT8,
            128, self.n_layers * 12 * 2 * self.max_ctx, 128, 128, 64,
            CU_TENSOR_MAP_SWIZZLE_128B,
        )

        # Load cubin
        self.smem_bytes = XL_SMEM_BYTES_BY_ENGINE[engine]
        cpath = Path(cubin_path) if cubin_path is not None else (KERNELS_DIR / f"gpt2_xl_{engine}.cubin")
        cubin_bytes = cpath.read_bytes()
        self.cubin_sha256 = hashlib.sha256(cubin_bytes).hexdigest()
        self._mod = ctypes.c_void_p()
        self._fn = ctypes.c_void_p()
        cu.check(cu.cuModuleLoadData(ctypes.byref(self._mod), cubin_bytes), f"cuModuleLoadData({cpath.name})")
        kname = f"gpt2_xl_{engine}_mk".encode()
        cu.check(cu.cuModuleGetFunction(ctypes.byref(self._fn), self._mod, kname), f"cuModuleGetFunction({kname})")
        cu.check(
            cu.cuFuncSetAttribute(self._fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, self.smem_bytes),
            "cuFuncSetAttribute(smem)",
        )
        cu.check(
            cu.cuFuncSetAttribute(self._fn, CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1),
            "cuFuncSetAttribute(cluster)",
        )

        self.reset_workspace()

    def reset_workspace(self) -> None:
        """Zero persistent header + both 2.5 MiB non-overlapping ActSets + Split-K attn_part."""
        for buf in (self.rw0_buf, self.rw1_buf):
            buf.zero_range_async(0, XL_ACT_HEADER_BYTES)
            buf.zero_range_async(XL_ACT_HEADER_BYTES, XL_ACT_SET_STRIDE)
            buf.zero_range_async(XL_ACT_HEADER_BYTES + XL_ACT_SET_STRIDE, XL_ACT_SET_STRIDE)
            buf.zero_range_async(0x5c2000, 0xa000)  # attn_part + down_split[2][32] (+0x5cb000..+0x5cbfff)
        torch.cuda.synchronize()

    def seed_step0(self, weights: dict[str, Any], token_id: int, pos: int) -> None:
        """Pre-fill ActSet[0] ln_part[0] (+0x001000), full h_buf[0] (+0x01a000), h_scaled[0] (+0x0dc000) on BOTH dies."""
        h = (weights["wte"][token_id].float() + weights["wpe"][pos].float()).contiguous()
        h_np = np.ascontiguousarray(h.numpy(), dtype=np.float32)
        h_u32 = h_np.view(np.uint32).copy()
        h_u32[h_u32 == 0] = 0x80000000
        # Canonicalized BF16 h_scaled[0] = bf16(ln_1_w[0] * h) (3,200 B, replicated on both dies)
        h_sc = (h * weights["layers"][0]["ln_1_w"].float()).to(torch.bfloat16).contiguous()
        h_sc_u16 = np.ascontiguousarray(h_sc.view(torch.uint16).numpy(), dtype=np.uint16).copy()
        h_sc_u16[h_sc_u16 == 0] = 0x8000
        # 100 disjoint 16-element {sum1, sum2} pairs for ln_part[0]
        h_16 = h_np.reshape(100, 16)
        lnp = np.empty((100, 2), dtype=np.float32)
        lnp[:, 0] = h_16.sum(axis=1)
        lnp[:, 1] = (h_16 * h_16).sum(axis=1)
        lnp_u32 = np.ascontiguousarray(lnp).view(np.uint32).copy()
        lnp_u32[lnp_u32 == 0] = 0x80000000
        for side, buf in ((0, self.rw0_buf), (1, self.rw1_buf)):
            base = buf.ptr + XL_ACT_HEADER_BYTES
            self._cu.check(self._cu.cuMemcpyHtoD(base + 0x001000, lnp_u32.ctypes.data, lnp_u32.nbytes), "seed ln_part[0]")
            self._cu.check(self._cu.cuMemcpyHtoD(base + 0x01a000, h_u32.ctypes.data, h_u32.nbytes), "seed h_buf[0]")
            self._cu.check(self._cu.cuMemcpyHtoD(base + 0x0dc000, h_sc_u16.ctypes.data, h_sc_u16.nbytes), "seed h_scaled[0]")
        torch.cuda.synchronize()

    def load_prefix_kv(self, k_prefix: torch.Tensor, v_prefix: torch.Tensor) -> None:
        """Load `[n_layers, seq_len, n_head, 64]` BF16 prefix K/V into Die 0 (13h) & Die 1 (12h)."""
        nl, seq_len, nh, hd = k_prefix.shape
        assert nl == self.n_layers and nh == 25 and hd == self.head_dim and seq_len <= self.max_ctx
        # Layout in rw[side]+0x100000: [layer, local_head, 2(K,V), max_ctx, 64] BF16
        for side, h0, h1, buf in ((0, 0, 13, self.rw0_buf), (1, 13, 25, self.rw1_buf)):
            nh_loc = h1 - h0
            k_s = k_prefix[:, :, h0:h1, :].permute(0, 2, 1, 3).to(torch.bfloat16).contiguous()
            v_s = v_prefix[:, :, h0:h1, :].permute(0, 2, 1, 3).to(torch.bfloat16).contiguous()
            kv = torch.stack([k_s, v_s], dim=2).reshape(nl * nh_loc * 2, seq_len * hd)
            kv_np = np.ascontiguousarray(kv.view(torch.uint8).cpu().numpy())
            dst_pitch = self.max_ctx * hd * 2
            # Copy using offset pointer via CUDA_MEMCPY2D
            from runtime import CUDA_MEMCPY2D, CU_MEMORYTYPE_DEVICE, CU_MEMORYTYPE_HOST
            cp = CUDA_MEMCPY2D()
            cp.srcMemoryType = CU_MEMORYTYPE_HOST
            cp.srcHost = ctypes.c_void_p(kv_np.ctypes.data)
            cp.srcPitch = seq_len * hd * 2
            cp.dstMemoryType = CU_MEMORYTYPE_DEVICE
            cp.dstDevice = buf.ptr + XL_KV_OFFSET
            cp.dstPitch = dst_pitch
            cp.WidthInBytes = seq_len * hd * 2
            cp.Height = nl * nh_loc * 2
            self._cu.check(self._cu.cuMemcpy2DAsync(ctypes.byref(cp), None), "load_prefix_kv")
        torch.cuda.synchronize()

    def dump_hang_diagnostics(self) -> None:
        """DMA-read persistent and ActSet[0..1] state from both dies to pinpoint a hang."""
        nl = self.n_layers
        for side, buf in ((0, self.rw0_buf), (1, self.rw1_buf)):
            hdr = _dma_dump_range(self._cu, buf.ptr, 0x880)
            print(
                f"[DIAG die={side}] unit_tickets={int(hdr[0x000>>2])} consumed={int(hdr[0x080>>2])} "
                f"all_done={int(hdr[0x100>>2])} td_arr={int(hdr[0x180>>2])} td_arr2={int(hdr[0x1c0>>2])} "
                f"argmax_arr={hdr[(0x780>>2):(0x788>>2)].tolist()} "
                f"both_dies={hdr[(0x800>>2):(0x808>>2)].tolist()} "
                f"step_zero={hdr[(0x200>>2):(0x220>>2)].tolist()}",
                flush=True,
            )
            for s in (0, 1):
                base = buf.ptr + XL_ACT_HEADER_BYTES + s * XL_ACT_SET_STRIDE
                ah = _dma_dump_range(self._cu, base, 0x100)
                lnp = _dma_dump_range(self._cu, base + 0x001000, (2 * nl + 1) * 0x400)
                qkv = _dma_dump_range(self._cu, base + 0x13e000, nl * 0x2000)
                att = _dma_dump_range(self._cu, base + 0x19e000, nl * 0x800)
                op = _dma_dump_range(self._cu, base + 0x1b6000, nl * 0x2000)
                mlp = _dma_dump_range(self._cu, base + 0x216000, nl * 0x2000)
                dp = _dma_dump_range(self._cu, base + 0x276000, nl * 0x2000)
                lnp_nz = [int(np.count_nonzero(lnp[i * 256 : i * 256 + 200])) for i in range(2 * nl + 1)]
                qkv_nz = [int(np.count_nonzero(qkv[l * 2048 : l * 2048 + 1248])) for l in range(nl)]
                att_nz = [int(np.count_nonzero(att[l * 512 : l * 512 + 416])) for l in range(nl)]
                op_nz = [int(np.count_nonzero(op[l * 2048 : l * 2048 + 1600])) for l in range(nl)]
                mlp_nz = [int(np.count_nonzero(mlp[l * 2048 : l * 2048 + 1600])) for l in range(nl)]
                dp_nz = [int(np.count_nonzero(dp[l * 2048 : l * 2048 + 1600])) for l in range(nl)]
                print(
                    f"[DIAG die={side} ActSet[{s}]] tile_tickets={int(ah[0])} argmax_done={int(ah[0x80>>2])} "
                    f"lnp_nz={lnp_nz} qkv_nz={qkv_nz} att_nz={att_nz} mlp_nz={mlp_nz} "
                    f"op_nz={op_nz} dp_nz={dp_nz}",
                    flush=True,
                )
            pf = _dma_dump_range(self._cu, buf.ptr + 0x900, 0x60)
            print(f"[DIAG die={side} prof_raw[:16]] {pf[:16].tolist()}", flush=True)

    def run(
        self,
        pos: int,
        token_id: int,
        n_steps: int,
        grid: int | None = None,
        mode: int = 0,
        timeout_s: float = 10.0,
    ) -> tuple[list[int], torch.Tensor, float]:
        """Launch persistent decode kernel for `n_steps` dependent steps; return `(tokens, logits, total_us)`."""
        num_sms = int(self.topo["num_sms"])
        g = int(grid or num_sms)

        p_w0 = ctypes.c_uint64(self.w0_buf.ptr)
        p_w1 = ctypes.c_uint64(self.w1_buf.ptr)
        p_aux = ctypes.c_uint64(self.aux_buf.ptr)
        p_aux_offs = ctypes.c_uint64(self.aux_offs_buf.ptr)
        p_rw0 = ctypes.c_uint64(self.rw0_buf.ptr)
        p_rw1 = ctypes.c_uint64(self.rw1_buf.ptr)
        p_sm = ctypes.c_uint64(self.sm_side_buf.ptr)
        p_logits = ctypes.c_uint64(self.logits_t.data_ptr())
        p_toks = ctypes.c_uint64(self.out_toks_t.data_ptr())
        p_nl = ctypes.c_uint32(self.n_layers)
        p_lmt = ctypes.c_uint32(self.lm_tiles16)
        p_lmd0 = ctypes.c_uint32(self.lm_off_d0_256)
        p_lmd1 = ctypes.c_uint32(self.lm_off_d1_256)
        p_mctx = ctypes.c_uint32(self.max_ctx)
        p_pos = ctypes.c_uint32(int(pos))
        p_tok = ctypes.c_uint32(int(token_id))
        if self.pf_window_units is not None:
            pfw_eff = self.pf_window_units
        elif self.engine == "f8c12":
            pfw_eff = 1024 if (int(pos) + int(n_steps)) <= 256 else 1
        else:
            pfw_eff = XL_DEFAULT_PF_WIN[self.engine]
        p_pfw = ctypes.c_uint32(pfw_eff)
        p_ns = ctypes.c_uint32(int(n_steps))
        p_u0 = ctypes.c_uint32(self.units_d0)
        p_u1 = ctypes.c_uint32(self.units_d1)
        mode_eff = (int(mode) & ~2) | (2 if self.cluster_size > 1 else 0)
        p_mode = ctypes.c_uint32(mode_eff)

        if self.engine == "bf16":
            params = (ctypes.c_void_p * 25)(
                self.mw0.addr, self.mw1.addr, self.mkv0.addr, self.mkv1.addr,
                ctypes.addressof(p_w0), ctypes.addressof(p_w1),
                ctypes.addressof(p_aux), ctypes.addressof(p_aux_offs),
                ctypes.addressof(p_rw0), ctypes.addressof(p_rw1),
                ctypes.addressof(p_sm), ctypes.addressof(p_logits), ctypes.addressof(p_toks),
                ctypes.addressof(p_nl), ctypes.addressof(p_lmt),
                ctypes.addressof(p_lmd0), ctypes.addressof(p_lmd1),
                ctypes.addressof(p_mctx), ctypes.addressof(p_pos), ctypes.addressof(p_tok),
                ctypes.addressof(p_pfw), ctypes.addressof(p_ns),
                ctypes.addressof(p_u0), ctypes.addressof(p_u1), ctypes.addressof(p_mode),
            )
        else:
            assert self.em0_buf is not None and self.em1_buf is not None
            p_em0 = ctypes.c_uint64(self.em0_buf.ptr)
            p_em1 = ctypes.c_uint64(self.em1_buf.ptr)
            params = (ctypes.c_void_p * 27)(
                self.mw0.addr, self.mw1.addr, self.mkv0.addr, self.mkv1.addr,
                ctypes.addressof(p_w0), ctypes.addressof(p_w1),
                ctypes.addressof(p_em0), ctypes.addressof(p_em1),
                ctypes.addressof(p_aux), ctypes.addressof(p_aux_offs),
                ctypes.addressof(p_rw0), ctypes.addressof(p_rw1),
                ctypes.addressof(p_sm), ctypes.addressof(p_logits), ctypes.addressof(p_toks),
                ctypes.addressof(p_nl), ctypes.addressof(p_lmt),
                ctypes.addressof(p_lmd0), ctypes.addressof(p_lmd1),
                ctypes.addressof(p_mctx), ctypes.addressof(p_pos), ctypes.addressof(p_tok),
                ctypes.addressof(p_pfw), ctypes.addressof(p_ns),
                ctypes.addressof(p_u0), ctypes.addressof(p_u1), ctypes.addressof(p_mode),
            )

        cfg = CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = g, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = BLOCK_THREADS, 1, 1
        cfg.sharedMemBytes = self.smem_bytes
        cfg.hStream = None
        if self.cluster_size == 4:
            attrs = (CUlaunchAttribute * 2)()
            attrs[0].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
            attrs[0].value.clusterDim.x = 2
            attrs[0].value.clusterDim.y = 1
            attrs[0].value.clusterDim.z = 1
            attrs[1].id = CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION
            attrs[1].value.clusterDim.x = 4
            attrs[1].value.clusterDim.y = 1
            attrs[1].value.clusterDim.z = 1
            cfg.attrs = attrs
            cfg.numAttrs = 2
        else:
            attr = CUlaunchAttribute()
            attr.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
            attr.value.clusterDim.x = self.cluster_size
            attr.value.clusterDim.y = 1
            attr.value.clusterDim.z = 1
            cfg.attrs = ctypes.pointer(attr)
            cfg.numAttrs = 1

        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        self._cu.check(self._cu.cuLaunchKernelEx(ctypes.byref(cfg), self._fn, params, None), "cuLaunchKernelEx")
        e1.record()
        t0 = time.monotonic()
        while not e1.query():
            if time.monotonic() - t0 > timeout_s:
                print(f"[WATCHDOG] kernel still running after {timeout_s:.1f}s; dumping counters...", flush=True)
                self.dump_hang_diagnostics()
                raise TimeoutError(f"Kernel hung > {timeout_s}s")
            time.sleep(0.002)
        torch.cuda.synchronize()
        total_us = float(e0.elapsed_time(e1) * 1000.0)
        toks = self.out_toks_t[:n_steps].cpu().tolist()
        return toks, self.logits_t.detach().cpu().clone(), total_us

    def read_profile_trace(self) -> dict[str, Any]:
        """Read step-1 `SR_GLOBALTIMERLO` timestamps (ns), L01 MHA times, and final W13 counters."""
        out: dict[str, Any] = {}
        n_phases = 4 * self.n_layers + 1
        for side, buf in ((0, self.rw0_buf), (1, self.rw1_buf)):
            raw = _dma_dump_range(self._cu, buf.ptr + 0x900, 0x700)
            t_flag = raw[0 : n_phases * 2 : 2].astype(np.int64)
            t_copy = raw[1 : n_phases * 2 : 2].astype(np.int64)
            t_h0_s = int(raw[(0xf40 - 0x900) >> 2])
            t_h0_poll = int(raw[(0xf44 - 0x900) >> 2])
            t_h0_e = int(raw[(0xf48 - 0x900) >> 2])
            t_h0_loop = int(raw[(0xf4c - 0x900) >> 2])
            t_hlast_s = int(raw[(0xf50 - 0x900) >> 2])
            t_hlast_poll = int(raw[(0xf54 - 0x900) >> 2])
            t_hlast_e = int(raw[(0xf58 - 0x900) >> 2])
            t_hlast_loop = int(raw[(0xf5c - 0x900) >> 2])
            t_end = int(raw[(0xf80 - 0x900) >> 2])
            unit_t = int(raw[(0xf90 - 0x900) >> 2])
            cons_u = int(raw[(0xf94 - 0x900) >> 2])
            t_o_task49 = int(raw[(0xf74 - 0x900) >> 2])
            t_o_loc_max = int(raw[(0xf84 - 0x900) >> 2])
            l24_u_tick = int(raw[(0xf78 - 0x900) >> 2])
            l24_cons = int(raw[(0xf7c - 0x900) >> 2])
            actual_cl = int(raw[(0xf38 - 0x900) >> 2])
            diag_w12_w8 = raw[(0xf08 - 0x900) >> 2 : (0xf38 - 0x900) >> 2].astype(np.uint32).copy()
            diag_w15 = raw[(0xf60 - 0x900) >> 2 : (0xf74 - 0x900) >> 2].astype(np.uint32).copy()
            step_ts = raw[(0xfa0 - 0x900) >> 2 : (0xfe8 - 0x900) >> 2].astype(np.uint32).copy()
            s2_diag = raw[(0xfe8 - 0x900) >> 2 : (0x1000 - 0x900) >> 2].astype(np.uint32).copy()
            w12_step1 = s2_diag
            out[side] = {
                "t_flag": t_flag,
                "t_copy": t_copy,
                "t_h0_s": t_h0_s,
                "t_h0_poll": t_h0_poll,
                "t_h0_e": t_h0_e,
                "t_h0_loop": t_h0_loop,
                "t_hlast_s": t_hlast_s,
                "t_hlast_poll": t_hlast_poll,
                "t_hlast_e": t_hlast_e,
                "t_hlast_loop": t_hlast_loop,
                "t_o_task49": t_o_task49,
                "t_o_loc_max": t_o_loc_max,
                "l24_u_tick": l24_u_tick,
                "l24_cons": l24_cons,
                "actual_cl": actual_cl,
                "t_end": t_end,
                "unit_tickets": unit_t,
                "consumed_units": cons_u,
                "diag_w12_w8": diag_w12_w8,
                "diag_w15": diag_w15,
                "step_ts": step_ts,
                "s2_diag": s2_diag,
                "w12_step1": w12_step1,
            }
        return out

    def close(self) -> None:
        if getattr(self, "max_persisting_l2", 0) > 0:
            try:
                self.set_apw(False)
            except Exception:
                pass
        if getattr(self, "_mod", None) and self._mod.value:
            self._cu.cuModuleUnload(self._mod)
            self._mod = ctypes.c_void_p()
        for name in ("w0_buf", "w1_buf", "em0_buf", "em1_buf", "aux_buf", "aux_offs_buf",
                     "rw0_buf", "rw1_buf", "sm_side_buf"):
            b = getattr(self, name, None)
            if b is not None:
                b.free()


def compute_exact_mirror_apw(
    half_l: int,
    lm_tiles16: int,
    s0: int,
    s1: int,
    p_tier: int,
    stage_bytes: int,
    include_lm: bool,
    schedule: str = "orig",
) -> tuple[int, int]:
    """Simulate exact static my_rank stage assignment to return 4 KiB-aligned `(d0_skip, d1_end)`."""
    if schedule not in ("orig", "ovl", "attn48", "ovl_fc48", "attn48_fc48"):
        raise ValueError(f"Unknown APW schedule {schedule!r}")

    def _stages_for_die(s_die: int) -> list[list[int]]:
        out: list[list[int]] = []
        for r in range(s_die):
            st: list[int] = []
            for l in range(half_l):
                base = l * 576
                if schedule == "orig":
                    t = r
                    while t < 144:
                        st.append(base + t)
                        t += s_die
                elif schedule in ("ovl", "ovl_fc48"):
                    if r < 12:
                        st.append(base + r)
                    else:
                        t = r
                        while t < 144:
                            st.append(base + t)
                            t += s_die - 12
                else:
                    t0 = (r - 48) if r >= 48 else (r + s_die - 48)
                    if t0 < 12:
                        st.append(base + t0)
                    else:
                        t = t0
                        while t < 144:
                            st.append(base + t)
                            t += s_die - 12
                if r < 48:
                    st.append(base + 144 + r)
                fc_t = ((r - 48) if r >= 48 else (r + s_die - 48)) if schedule.endswith("_fc48") else r
                while fc_t < 192:
                    st.append(base + 192 + fc_t)
                    fc_t += s_die
                if r < 48:
                    db = base + 384 + 4 * r
                    st.extend([db, db + 1, db + 2, db + 3])
            if include_lm:
                lbase = half_l * 576
                t = r
                while t < lm_tiles16:
                    st.append(lbase + t)
                    t += s_die
            out.append(st)
        return out

    d0_lists = _stages_for_die(s0)
    d1_lists = _stages_for_die(s1)
    d0_min_unpinned = min(st[p_tier] for st in d0_lists if len(st) > p_tier)
    d1_max_unpinned = max(st[-1 - p_tier] for st in d1_lists if len(st) > p_tier)
    total_stages = half_l * 576 + (lm_tiles16 if include_lm else 0)
    d0_skip = (d0_min_unpinned * stage_bytes) & ~4095
    d1_end = (((d1_max_unpinned + 1) * stage_bytes) + 4095) & ~4095
    d1_end = min(d1_end, ((total_stages * stage_bytes) + 255) & ~255)
    return int(d0_skip), int(d1_end)


class GPT2124MRunner:
    """Persistent dual-die 2-stage PP B200 runner for `gpt2_124m_bf16.cubin` / `gpt2_124m_f8c12.cubin`."""

    def __init__(
        self,
        packed: dict[str, Any],
        engine: str = "bf16",
        cubin_path: Path | None = None,
        max_ctx: int = 1024,
        allow_unplaced: bool = False,
        use_apw: bool | None = None,
        apw_hit_ratio: float = 1.0,
        cluster_size: int | None = None,
    ) -> None:
        if engine not in ("bf16", "f8c12", "lm_f8"):
            raise ValueError(f"Unknown engine {engine!r}")
        self.engine = engine
        self.meta = dict(packed["meta"])
        self.n_layers = int(self.meta["n_layers"])
        assert self.n_layers % 2 == 0
        self.half_l = self.n_layers // 2
        self.hidden = int(self.meta["hidden"])
        self.n_head = int(self.meta["n_head"])
        self.head_dim = int(self.meta["head_dim"])
        self.vocab_raw = int(self.meta["vocab_raw"])
        self.vocab_pad = int(self.meta["vocab_pad"])
        self.lm_tiles16 = int(self.meta["lm_tiles16_per_die"])
        self.max_ctx = int(max_ctx)
        self.use_apw = (engine != "f8c12") if use_apw is None else bool(use_apw)
        self.apw_hit_ratio = float(apw_hit_ratio)

        cu = _get_driver()
        self._cu = cu
        self.sm_side_bytes, self.placed, self.topo = detect_b200_topology(allow_unplaced=allow_unplaced)
        self.smem_bytes = S124M_SMEM_BYTES_BY_ENGINE[engine]
        self.cluster_size = int(cluster_size) if cluster_size is not None else 2
        if self.cluster_size > 1 and int(self.topo.get("num_sms", 0)) % self.cluster_size != 0:
            self.cluster_size = 1
        self.apw_schedule = "attn48"
        dom0 = 0 if self.placed else None
        dom1 = 1 if self.placed else None
        if self.placed and int(self.topo.get("side0_sms", 0)) < int(self.topo.get("side1_sms", 0)):
            dom0, dom1 = 1, 0
            self.sm_side_bytes = bytes((b ^ 0x80) if b != 0xFF else 0xFF for b in self.sm_side_bytes)
            self.topo = dict(self.topo)
            self.topo["side0_sms"], self.topo["side1_sms"] = self.topo["side1_sms"], self.topo["side0_sms"]
            self.topo["swapped_dies"] = True

        # For f8c12, map ALL weights (layers + LM = 88.37 MiB/die) inside one DualDieContigBuffer
        # so the 4-tier mirror-pin APW covers BOTH layers and LM. For bf16, split layers vs streaming LM.
        lb0 = int(self.meta["layer_bytes_per_die"][0])
        lb1 = int(self.meta["layer_bytes_per_die"][1])
        assert lb0 == lb1 and lb0 % 256 == 0
        self.layer_bytes = lb0
        w0_raw = np.ascontiguousarray(packed["w0"])
        w1_raw = np.ascontiguousarray(packed["w1"])
        self.total_w_bytes = int(w0_raw.size)
        if engine == "f8c12":
            assert w0_raw.size == w1_raw.size
            self.layers_buf = DualDieContigBuffer(int(w0_raw.size), dom0, dom1)
            self.layers_buf.copy_die(0, w0_raw)
            self.layers_buf.copy_die(1, w1_raw)
            self.lm0_buf: DieBuffer | None = None
            self.lm1_buf: DieBuffer | None = None
            self.lm0_ptr = self.layers_buf.ptr0 + lb0
            self.lm1_ptr = self.layers_buf.ptr1 + lb1
        else:
            self.layers_buf = DualDieContigBuffer(lb0, dom0, dom1)
            self.layers_buf.copy_die(0, w0_raw[:lb0])
            self.layers_buf.copy_die(1, w1_raw[:lb1])
            lm0_raw = np.ascontiguousarray(w0_raw[lb0:])
            lm1_raw = np.ascontiguousarray(w1_raw[lb1:])
            self.lm0_buf = DieBuffer(max(256, int(lm0_raw.size)), dom0)
            self.lm1_buf = DieBuffer(max(256, int(lm1_raw.size)), dom1)
            self.lm0_buf.copy_from_numpy(lm0_raw)
            self.lm1_buf.copy_from_numpy(lm1_raw)
            self.lm0_ptr = self.lm0_buf.ptr
            self.lm1_ptr = self.lm1_buf.ptr

        self.em0_buf: DieBuffer | None = None
        self.em1_buf: DieBuffer | None = None
        if engine in ("f8c12", "lm_f8"):
            em0 = np.ascontiguousarray(packed["em0"])
            em1 = np.ascontiguousarray(packed["em1"])
            self.em0_buf = DieBuffer(em0.nbytes, dom0)
            self.em1_buf = DieBuffer(em1.nbytes, dom1)
            self.em0_buf.copy_from_numpy(em0)
            self.em1_buf.copy_from_numpy(em1)

        aux_np = np.ascontiguousarray(packed["aux"])
        self.aux_buf = DieBuffer(aux_np.nbytes, None)
        self.aux_buf.copy_from_numpy(aux_np)
        aux_offs_arr = np.array([int(self.meta["aux_offsets"][k]) for k in AUX_OFF_KEYS], dtype=np.uint32)
        self.aux_offs_buf = DieBuffer(aux_offs_arr.nbytes, None)
        self.aux_offs_buf.copy_from_numpy(aux_offs_arr)

        kv_bytes = self.half_l * self.n_head * 2 * self.max_ctx * self.head_dim * 2
        self.rw0_buf = DieBuffer(S124M_KV_OFFSET + kv_bytes, dom0)
        self.rw1_buf = DieBuffer(S124M_KV_OFFSET + kv_bytes, dom1)

        self.sm_side_buf = DieBuffer(256, None)
        self.sm_side_buf.copy_from_numpy(np.frombuffer(self.sm_side_bytes, dtype=np.uint8))

        self.logits_t = torch.empty((self.vocab_raw,), dtype=torch.float32, device="cuda")
        self.out_toks_t = torch.empty((2048,), dtype=torch.int32, device="cuda")

        # Configure persisting L2 limit once on the active context.
        self.max_persisting_l2 = 0
        self.max_apw_size = 0
        self.persisting_l2_set = 0
        max_p = ctypes.c_int(0)
        if cu.cuDeviceGetAttribute(ctypes.byref(max_p), CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, 0) == 0:
            self.max_persisting_l2 = int(max_p.value)
        max_w = ctypes.c_int(0)
        if max_w_ok := (cu.cuDeviceGetAttribute(ctypes.byref(max_w), CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE, 0) == 0):
            self.max_apw_size = int(max_w.value)
        else:
            self.max_apw_size = self.max_persisting_l2
        self.set_apw(self.use_apw, self.apw_hit_ratio)

        cpath = Path(cubin_path) if cubin_path is not None else (KERNELS_DIR / f"gpt2_124m_{engine}.cubin")
        cubin_bytes = cpath.read_bytes()
        self.cubin_sha256 = hashlib.sha256(cubin_bytes).hexdigest()
        self._mod = ctypes.c_void_p()
        self._fn = ctypes.c_void_p()
        cu.check(cu.cuModuleLoadData(ctypes.byref(self._mod), cubin_bytes), f"cuModuleLoadData({cpath.name})")
        kname = f"gpt2_124m_{engine}_mk".encode()
        cu.check(cu.cuModuleGetFunction(ctypes.byref(self._fn), self._mod, kname), f"cuModuleGetFunction({kname})")
        cu.check(
            cu.cuFuncSetAttribute(self._fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, self.smem_bytes),
            "cuFuncSetAttribute(smem)",
        )
        if self.cluster_size > 1:
            cu.check(
                cu.cuFuncSetAttribute(self._fn, CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1),
                "cuFuncSetAttribute(cluster)",
            )
        self.reset_workspace()

    def set_apw(self, use_apw: bool, hit_ratio: float = 1.0) -> None:
        """Configure persisting L2 carveout and APW hitRatio (0 disables persisting carveout)."""
        self.use_apw = bool(use_apw)
        self.apw_hit_ratio = float(hit_ratio)
        self.persisting_l2_set = 0
        if self.max_persisting_l2 <= 0:
            return
        lib = self._cu.lib
        if not hasattr(lib, "_gpt2_limit_bound"):
            lib.cuCtxSetLimit.argtypes = [ctypes.c_int, ctypes.c_size_t]
            lib.cuCtxSetLimit.restype = ctypes.c_int
            lib.cuCtxResetPersistingL2Cache.argtypes = []
            lib.cuCtxResetPersistingL2Cache.restype = ctypes.c_int
            lib._gpt2_limit_bound = True
        lib.cuCtxResetPersistingL2Cache()
        if self.use_apw:
            want = min(self.max_persisting_l2, self.layers_buf.total_mapped_bytes)
            if lib.cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, ctypes.c_size_t(want)) == 0:
                self.persisting_l2_set = want
        else:
            lib.cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, ctypes.c_size_t(0))

    def reset_workspace(self) -> None:
        """Zero persistent header + both 192 KiB ActSets on both dies."""
        for buf in (self.rw0_buf, self.rw1_buf):
            buf.zero_range_async(0, S124M_ACT_HEADER_BYTES)
            buf.zero_range_async(S124M_ACT_HEADER_BYTES, S124M_ACT_SET_STRIDE)
            buf.zero_range_async(S124M_ACT_HEADER_BYTES + S124M_ACT_SET_STRIDE, S124M_ACT_SET_STRIDE)
        torch.cuda.synchronize()

    def seed_step0(self, weights: dict[str, Any], token_id: int, pos: int) -> None:
        """Seed Die 0 ActSet[0] ONLY: ln_part[0] (48 pairs), h_buf[0] (768 F32), h_scaled[0] (768 BF16)."""
        h = (weights["wte"][token_id].float() + weights["wpe"][pos].float()).contiguous()
        h_np = np.ascontiguousarray(h.numpy(), dtype=np.float32)
        h_u32 = h_np.view(np.uint32).copy()
        h_u32[h_u32 == 0] = 0x80000000
        h_sc = (h * weights["layers"][0]["ln_1_w"].float()).to(torch.bfloat16).contiguous()
        h_sc_u16 = np.ascontiguousarray(h_sc.view(torch.uint16).numpy(), dtype=np.uint16).copy()
        h_sc_u16[h_sc_u16 == 0] = 0x8000
        h_16 = h_np.reshape(48, 16)
        lnp = np.empty((48, 2), dtype=np.float32)
        lnp[:, 0] = h_16.sum(axis=1)
        lnp[:, 1] = (h_16 * h_16).sum(axis=1)
        lnp_u32 = np.ascontiguousarray(lnp).view(np.uint32).copy()
        lnp_u32[lnp_u32 == 0] = 0x80000000
        base = self.rw0_buf.ptr + S124M_ACT_HEADER_BYTES
        self._cu.check(self._cu.cuMemcpyHtoD(base + 0x00100, lnp_u32.ctypes.data, lnp_u32.nbytes), "seed lnp[0]")
        self._cu.check(self._cu.cuMemcpyHtoD(base + 0x02000, h_u32.ctypes.data, h_u32.nbytes), "seed h_buf[0]")
        self._cu.check(self._cu.cuMemcpyHtoD(base + 0x0f000, h_sc_u16.ctypes.data, h_sc_u16.nbytes), "seed h_sc[0]")
        torch.cuda.synchronize()

    def load_prefix_kv(self, k_prefix: torch.Tensor, v_prefix: torch.Tensor) -> None:
        """Load `[n_layers, seq_len, 12, 64]` BF16 prefix K/V: Die 0 = L[0..half_l), Die 1 = L[half_l..n_layers)."""
        nl, seq_len, nh, hd = k_prefix.shape
        assert nl == self.n_layers and nh == self.n_head and hd == self.head_dim and seq_len <= self.max_ctx
        from runtime import CUDA_MEMCPY2D, CU_MEMORYTYPE_DEVICE, CU_MEMORYTYPE_HOST
        dst_pitch = self.max_ctx * hd * 2
        for side, l0, l1, buf in ((0, 0, self.half_l, self.rw0_buf), (1, self.half_l, self.n_layers, self.rw1_buf)):
            k_s = k_prefix[l0:l1].permute(0, 2, 1, 3).to(torch.bfloat16).contiguous()
            v_s = v_prefix[l0:l1].permute(0, 2, 1, 3).to(torch.bfloat16).contiguous()
            kv = torch.stack([k_s, v_s], dim=2).reshape(self.half_l * nh * 2, seq_len * hd)
            kv_np = np.ascontiguousarray(kv.view(torch.uint8).cpu().numpy())
            cp = CUDA_MEMCPY2D()
            cp.srcMemoryType = CU_MEMORYTYPE_HOST
            cp.srcHost = ctypes.c_void_p(kv_np.ctypes.data)
            cp.srcPitch = seq_len * hd * 2
            cp.dstMemoryType = CU_MEMORYTYPE_DEVICE
            cp.dstDevice = buf.ptr + S124M_KV_OFFSET
            cp.dstPitch = dst_pitch
            cp.WidthInBytes = seq_len * hd * 2
            cp.Height = self.half_l * nh * 2
            self._cu.check(self._cu.cuMemcpy2DAsync(ctypes.byref(cp), None), f"load_prefix_kv(124m d{side})")
        torch.cuda.synchronize()

    def dump_hang_diagnostics(self) -> None:
        hl = self.half_l
        for side, buf in ((0, self.rw0_buf), (1, self.rw1_buf)):
            hdr = _dma_dump_range(self._cu, buf.ptr, 0x880)
            print(
                f"[DIAG124 d{side}] all_done={int(hdr[0x100>>2])} td_arr={int(hdr[0x180>>2])} "
                f"td_arr2={int(hdr[0x1c0>>2])} argmax_arr={hdr[(0x780>>2):(0x788>>2)].tolist()} "
                f"both_dies={hdr[(0x800>>2):(0x808>>2)].tolist()} "
                f"step_zero={hdr[(0x200>>2):(0x220>>2)].tolist()}",
                flush=True,
            )
            for s in (0, 1):
                base = buf.ptr + S124M_ACT_HEADER_BYTES + s * S124M_ACT_SET_STRIDE
                ah = _dma_dump_range(self._cu, base, 0x80)
                lnp = _dma_dump_range(self._cu, base + 0x00100, (2 * hl + 1) * 0x200)
                qkv = _dma_dump_range(self._cu, base + 0x16000, hl * 0x1400)
                att = _dma_dump_range(self._cu, base + 0x1e000, hl * 0x800)
                mlp = _dma_dump_range(self._cu, base + 0x21000, hl * 0x1800)
                lnp_nz = [int(np.count_nonzero(lnp[i * 128 : i * 128 + 96])) for i in range(2 * hl + 1)]
                qkv_nz = [int(np.count_nonzero(qkv[l * 1280 : l * 1280 + 1152])) for l in range(hl)]
                att_nz = [int(np.count_nonzero(att[l * 512 : l * 512 + 384])) for l in range(hl)]
                mlp_nz = [int(np.count_nonzero(mlp[l * 1536 : l * 1536 + 1536])) for l in range(hl)]
                print(
                    f"[DIAG124 d{side} s{s}] argmax_done={int(ah[0])} "
                    f"lnp_nz={lnp_nz} qkv_nz={qkv_nz} att_nz={att_nz} mlp_nz={mlp_nz}",
                    flush=True,
                )

    def run(
        self,
        pos: int,
        token_id: int,
        n_steps: int,
        grid: int | None = None,
        mode: int = 0,
        timeout_s: float = 10.0,
    ) -> tuple[list[int], torch.Tensor, float]:
        num_sms = int(self.topo["num_sms"])
        g = int(grid or num_sms)

        p_w0 = ctypes.c_uint64(self.layers_buf.ptr0)
        p_w1 = ctypes.c_uint64(self.layers_buf.ptr1)
        p_lm0 = ctypes.c_uint64(self.lm0_ptr)
        p_lm1 = ctypes.c_uint64(self.lm1_ptr)
        p_aux = ctypes.c_uint64(self.aux_buf.ptr)
        p_aux_offs = ctypes.c_uint64(self.aux_offs_buf.ptr)
        p_rw0 = ctypes.c_uint64(self.rw0_buf.ptr)
        p_rw1 = ctypes.c_uint64(self.rw1_buf.ptr)
        p_sm = ctypes.c_uint64(self.sm_side_buf.ptr)
        p_logits = ctypes.c_uint64(self.logits_t.data_ptr())
        p_toks = ctypes.c_uint64(self.out_toks_t.data_ptr())
        p_hl = ctypes.c_uint32(self.half_l)
        p_lmt = ctypes.c_uint32(self.lm_tiles16)
        p_mctx = ctypes.c_uint32(self.max_ctx)
        p_pos = ctypes.c_uint32(int(pos))
        p_tok = ctypes.c_uint32(int(token_id))
        p_ns = ctypes.c_uint32(int(n_steps))
        p_mode = ctypes.c_uint32(int(mode))

        if self.engine == "bf16":
            params = (ctypes.c_void_p * 18)(
                ctypes.addressof(p_w0), ctypes.addressof(p_w1),
                ctypes.addressof(p_lm0), ctypes.addressof(p_lm1),
                ctypes.addressof(p_aux), ctypes.addressof(p_aux_offs),
                ctypes.addressof(p_rw0), ctypes.addressof(p_rw1),
                ctypes.addressof(p_sm), ctypes.addressof(p_logits), ctypes.addressof(p_toks),
                ctypes.addressof(p_hl), ctypes.addressof(p_lmt),
                ctypes.addressof(p_mctx), ctypes.addressof(p_pos), ctypes.addressof(p_tok),
                ctypes.addressof(p_ns), ctypes.addressof(p_mode),
            )
        elif self.engine == "lm_f8":
            assert self.em0_buf is not None and self.em1_buf is not None
            p_em0 = ctypes.c_uint64(self.em0_buf.ptr)
            p_em1 = ctypes.c_uint64(self.em1_buf.ptr)
            params = (ctypes.c_void_p * 20)(
                ctypes.addressof(p_w0), ctypes.addressof(p_w1),
                ctypes.addressof(p_lm0), ctypes.addressof(p_lm1),
                ctypes.addressof(p_aux), ctypes.addressof(p_aux_offs),
                ctypes.addressof(p_rw0), ctypes.addressof(p_rw1),
                ctypes.addressof(p_sm), ctypes.addressof(p_logits), ctypes.addressof(p_toks),
                ctypes.addressof(p_hl), ctypes.addressof(p_lmt),
                ctypes.addressof(p_mctx), ctypes.addressof(p_pos), ctypes.addressof(p_tok),
                ctypes.addressof(p_ns), ctypes.addressof(p_mode),
                ctypes.addressof(p_em0), ctypes.addressof(p_em1),
            )
        else:
            assert self.em0_buf is not None and self.em1_buf is not None
            p_em0 = ctypes.c_uint64(self.em0_buf.ptr)
            p_em1 = ctypes.c_uint64(self.em1_buf.ptr)
            params = (ctypes.c_void_p * 20)(
                ctypes.addressof(p_w0), ctypes.addressof(p_w1),
                ctypes.addressof(p_lm0), ctypes.addressof(p_lm1),
                ctypes.addressof(p_em0), ctypes.addressof(p_em1),
                ctypes.addressof(p_aux), ctypes.addressof(p_aux_offs),
                ctypes.addressof(p_rw0), ctypes.addressof(p_rw1),
                ctypes.addressof(p_sm), ctypes.addressof(p_logits), ctypes.addressof(p_toks),
                ctypes.addressof(p_hl), ctypes.addressof(p_lmt),
                ctypes.addressof(p_mctx), ctypes.addressof(p_pos), ctypes.addressof(p_tok),
                ctypes.addressof(p_ns), ctypes.addressof(p_mode),
            )

        cfg = _CUlaunchConfigFull()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = g, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = BLOCK_THREADS, 1, 1
        cfg.sharedMemBytes = self.smem_bytes
        cfg.hStream = None
        attrs_list: list[_CUlaunchAttributeFull] = []
        if self.use_apw and self.persisting_l2_set > 0:
            s0 = int(self.topo["side0_sms"])
            s1 = int(self.topo["side1_sms"])
            if self.layers_buf.total_mapped_bytes <= self.max_apw_size:
                apw_base = self.layers_buf.ptr0
                apw_bytes = self.layers_buf.total_mapped_bytes
            elif mode == 0 and self.engine == "f8c12":
                d0_skip, d1_end = compute_exact_mirror_apw(
                    self.half_l, self.lm_tiles16, s0, s1, 21, 18432, include_lm=True, schedule=self.apw_schedule
                )
                apw_base = self.layers_buf.ptr0 + d0_skip
                apw_bytes = min((self.layers_buf.ptr1 + d1_end) - apw_base, self.max_apw_size)
            elif mode == 0:
                d0_skip, d1_end = compute_exact_mirror_apw(
                    self.half_l, self.lm_tiles16, s0, s1, 16, 24576, include_lm=False, schedule=self.apw_schedule
                )
                apw_base = self.layers_buf.ptr0 + d0_skip
                apw_bytes = min((self.layers_buf.ptr1 + d1_end) - apw_base, self.max_apw_size)
            else:
                apw_base = self.layers_buf.ptr0
                apw_bytes = min(self.layers_buf.total_mapped_bytes, self.max_apw_size)
            apw_attr = _CUlaunchAttributeFull()
            apw_attr.id = CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW
            apw_attr.value.accessPolicyWindow.base_ptr = ctypes.c_void_p(apw_base)
            apw_attr.value.accessPolicyWindow.num_bytes = int(apw_bytes)
            apw_attr.value.accessPolicyWindow.hitRatio = float(self.apw_hit_ratio)
            apw_attr.value.accessPolicyWindow.hitProp = CU_ACCESS_PROPERTY_PERSISTING
            # For f8c12 (zero-DRAM entire model), keep em/aux/ActState/KV in normal L2 instead of streaming.
            apw_attr.value.accessPolicyWindow.missProp = (
                CU_ACCESS_PROPERTY_NORMAL if self.engine == "f8c12" else CU_ACCESS_PROPERTY_STREAMING
            )
            attrs_list.append(apw_attr)
        if self.cluster_size > 1:
            assert g % self.cluster_size == 0, f"grid={g} not divisible by cluster_size={self.cluster_size}"
            cl_attr = _CUlaunchAttributeFull()
            cl_attr.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
            cl_attr.value.clusterDim.x = self.cluster_size
            cl_attr.value.clusterDim.y = 1
            cl_attr.value.clusterDim.z = 1
            attrs_list.append(cl_attr)
        if attrs_list:
            arr = (_CUlaunchAttributeFull * len(attrs_list))(*attrs_list)
            cfg.attrs = arr
            cfg.numAttrs = len(attrs_list)
        else:
            arr = None
            cfg.attrs = None
            cfg.numAttrs = 0
        cfg_p = ctypes.cast(ctypes.byref(cfg), ctypes.POINTER(CUlaunchConfig))

        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        self._cu.check(self._cu.cuLaunchKernelEx(cfg_p, self._fn, params, None), "cuLaunchKernelEx(124m)")
        e1.record()
        t0 = time.monotonic()
        while not e1.query():
            if time.monotonic() - t0 > timeout_s:
                print(f"[WATCHDOG124] kernel still running after {timeout_s:.1f}s; dumping...", flush=True)
                self.dump_hang_diagnostics()
                raise TimeoutError(f"Kernel hung > {timeout_s}s")
            time.sleep(0.002)
        torch.cuda.synchronize()
        total_us = float(e0.elapsed_time(e1) * 1000.0)
        toks = self.out_toks_t[:n_steps].cpu().tolist()
        return toks, self.logits_t.detach().cpu().clone(), total_us

    def read_profile_trace(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        n_phases = 4 * self.half_l + 1
        for side, buf in ((0, self.rw0_buf), (1, self.rw1_buf)):
            raw = _dma_dump_range(self._cu, buf.ptr + 0x900, 0x700)
            out[side] = {
                "t_flag": raw[0 : n_phases * 2 : 2].astype(np.int64),
                "t_copy": raw[1 : n_phases * 2 : 2].astype(np.int64),
                "t_end": int(raw[(0xf80 - 0x900) >> 2]),
                "step_ts": raw[(0xfa0 - 0x900) >> 2 : (0xfe8 - 0x900) >> 2].astype(np.uint32).copy(),
            }
        return out

    def close(self) -> None:
        if getattr(self, "max_persisting_l2", 0) > 0:
            try:
                self.set_apw(False)
            except Exception:
                pass
        if getattr(self, "_mod", None) and self._mod.value:
            self._cu.cuModuleUnload(self._mod)
            self._mod = ctypes.c_void_p()
        for name in ("layers_buf", "lm0_buf", "lm1_buf", "em0_buf", "em1_buf",
                     "aux_buf", "aux_offs_buf", "rw0_buf", "rw1_buf", "sm_side_buf"):
            b = getattr(self, name, None)
            if b is not None:
                b.free()
