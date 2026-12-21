"""Self-contained CUDA Driver API runtime for the B200/B300 Dual-Die Llama-3.2-1B megakernels.

Zero custom build dependencies — uses `ctypes.CDLL("libcuda.so.1")` directly:
  - Loads pre-compiled native `sm_100a` (B200) or `sm_103a` (B300) `.cubin` automatically
  - Places die-0 (`w0`, `rw0`, `em0`) and die-1 (`w1`, `rw1`, `em1`) buffers on hardware locality domains
    0 and 1 via the CUDA 13.4+ locality API (`cuMemCreate` + `CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN`)
  - Probes per-SM die ownership (`sm_side[256]`) via PTX 9.5 `%locality_domain_id` (driver >= 13.5) with
    automatic fallback to a 32 MiB pure-PTX pointer-chase latency race (driver == 13.4)
  - Encodes 2D TMA descriptors (`cuTensorMapEncodeTiled`) and launches via `cuLaunchKernelEx`
    with `cluster=[2, 1, 1]`, `grid=num_sms`, `block=512`, `smem=223,232` B
"""

from __future__ import annotations

import ctypes
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch

from packer import ACT_BYTES, BF16_STAGE_BYTES, F8C12_STAGE_BYTES, N_LAYERS, build_llama3_rope_table

KERNELS_DIR = Path(__file__).resolve().parent / "kernels"
SUPPORTED_ARCHS = {(10, 0): "sm_100a", (10, 3): "sm_103a"}


def resolve_cubin_path(filename: str, cc_major: int, cc_minor: int) -> Path:
    """Resolve the pre-compiled native cubin path for B200 (`sm_100a`) or B300 (`sm_103a`)."""
    if (cc_major, cc_minor) == (10, 0):
        return KERNELS_DIR / filename
    if (cc_major, cc_minor) == (10, 3):
        return KERNELS_DIR / "sm_103a" / filename
    raise RuntimeError(
        f"Pre-compiled pure-SASS megakernels support Blackwell B200 (sm_100a) and B300 (sm_103a); "
        f"found compute capability sm_{cc_major}{cc_minor}."
    )

# CUDA Driver API constants (verified against CUDA 13.4 / 13.5 cuda.h)
CU_MEM_ALLOCATION_TYPE_PINNED = 1
CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0
CU_MEM_LOCATION_TYPE_DEVICE = 1
CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN = 6
CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
CU_MEMORYTYPE_HOST = 1
CU_MEMORYTYPE_DEVICE = 2

CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76
CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT = 149
CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_MULTIPROCESSOR_COUNT = 157

CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL = 22

CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED = 14
CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = 4

CU_TENSOR_MAP_DATA_TYPE_UINT8 = 0
CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 = 9
CU_TENSOR_MAP_INTERLEAVE_NONE = 0
CU_TENSOR_MAP_SWIZZLE_NONE = 0
CU_TENSOR_MAP_SWIZZLE_128B = 3
CU_TENSOR_MAP_L2_PROMOTION_L2_256B = 3
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE = 0

SMEM_BYTES = 223232
BLOCK_THREADS = 512
DEFAULT_PF_WIN = {"bf16": 1408, "f8c12": 1408}


class LocalityUnavailable(RuntimeError):
    """Raised when true dual-die HBM3e placement is unavailable on the current GPU/driver."""


# ---------------------------------------------------------------------------
# Exact CUDA 13.4+ C ABI structs
# ---------------------------------------------------------------------------

class _CUmemLocalized(ctypes.Structure):
    _fields_ = [("deviceId", ctypes.c_ubyte), ("localityDomainId", ctypes.c_ubyte)]


class _CUmemLocId(ctypes.Union):
    _fields_ = [("id", ctypes.c_int), ("localized", _CUmemLocalized)]


class CUmemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("u", _CUmemLocId)]


class _CUmemAllocFlags(ctypes.Structure):
    _fields_ = [
        ("compressionType", ctypes.c_ubyte),
        ("gpuDirectRDMACapable", ctypes.c_ubyte),
        ("usage", ctypes.c_ushort),
        ("reserved", ctypes.c_ubyte * 4),
    ]


class CUmemAllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", CUmemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", _CUmemAllocFlags),
    ]


class CUmemAccessDesc(ctypes.Structure):
    _fields_ = [("location", CUmemLocation), ("flags", ctypes.c_int)]


class _CUclusterDim(ctypes.Structure):
    _fields_ = [("x", ctypes.c_uint32), ("y", ctypes.c_uint32), ("z", ctypes.c_uint32)]


class _CUlaunchAttrVal(ctypes.Union):
    _fields_ = [("pad", ctypes.c_ubyte * 64), ("clusterDim", _CUclusterDim)]


class CUlaunchAttribute(ctypes.Structure):
    _fields_ = [("id", ctypes.c_int), ("pad", ctypes.c_ubyte * 4), ("value", _CUlaunchAttrVal)]


class CUlaunchConfig(ctypes.Structure):
    _fields_ = [
        ("gridDimX", ctypes.c_uint32), ("gridDimY", ctypes.c_uint32), ("gridDimZ", ctypes.c_uint32),
        ("blockDimX", ctypes.c_uint32), ("blockDimY", ctypes.c_uint32), ("blockDimZ", ctypes.c_uint32),
        ("sharedMemBytes", ctypes.c_uint32),
        ("hStream", ctypes.c_void_p),
        ("attrs", ctypes.POINTER(CUlaunchAttribute)),
        ("numAttrs", ctypes.c_uint32),
    ]


class CUDA_MEMCPY2D(ctypes.Structure):
    _fields_ = [
        ("srcXInBytes", ctypes.c_size_t), ("srcY", ctypes.c_size_t),
        ("srcMemoryType", ctypes.c_int), ("srcHost", ctypes.c_void_p),
        ("srcDevice", ctypes.c_uint64), ("srcArray", ctypes.c_void_p),
        ("srcPitch", ctypes.c_size_t),
        ("dstXInBytes", ctypes.c_size_t), ("dstY", ctypes.c_size_t),
        ("dstMemoryType", ctypes.c_int), ("dstHost", ctypes.c_void_p),
        ("dstDevice", ctypes.c_uint64), ("dstArray", ctypes.c_void_p),
        ("dstPitch", ctypes.c_size_t),
        ("WidthInBytes", ctypes.c_size_t), ("Height", ctypes.c_size_t),
    ]


# ---------------------------------------------------------------------------
# Pure-PTX sm_side probe kernels (zero NVRTC dependency)
# ---------------------------------------------------------------------------

_REG_PROBE_PTX = """.version 9.5
.target sm_{cc}
.address_size 64

.visible .entry sm_locality_regs(
    .param .u64 p_dom, .param .u64 p_supp, .param .u32 p_max, .param .u32 p_spin
) {{
    .reg .pred %p<4>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<12>;
    mov.u32 %r1, %tid.x;
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra DONE;
    mov.u32 %r2, %smid;
    ld.param.u32 %r3, [p_max];
    setp.ge.u32 %p2, %r2, %r3;
    @%p2 bra DONE;
    mov.u32 %r4, %locality_domain_id;
    mov.u32 %r5, %locality_domain_supplemental_sm;
    min.u32 %r4, %r4, 31;
    min.u32 %r5, %r5, 31;
    mov.b32 %r9, 1;
    shl.b32 %r6, %r9, %r4;
    shl.b32 %r7, %r9, %r5;
    ld.param.u64 %rd1, [p_dom];
    ld.param.u64 %rd2, [p_supp];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;
    mul.wide.u32 %rd3, %r2, 4;
    add.s64 %rd4, %rd1, %rd3;
    add.s64 %rd5, %rd2, %rd3;
    red.global.or.b32 [%rd4], %r6;
    red.global.or.b32 [%rd5], %r7;
    ld.param.u32 %r8, [p_spin];
    cvt.u64.u32 %rd6, %r8;
    mov.u64 %rd7, %clock64;
SPIN:
    mov.u64 %rd8, %clock64;
    sub.s64 %rd9, %rd8, %rd7;
    setp.lt.u64 %p3, %rd9, %rd6;
    @%p3 bra SPIN;
DONE:
    ret;
}}
"""

_RACE_PROBE_PTX = """.version 8.7
.target sm_100
.address_size 64

.visible .entry chain_init(
    .param .u64 p_buf, .param .u32 p_n_log2, .param .u32 p_a, .param .u32 p_c
) {{
    .reg .pred %p<3>;
    .reg .b32 %r<10>;
    .reg .b64 %rd<16>;
    ld.param.u64 %rd1, [p_buf];
    cvta.to.global.u64 %rd1, %rd1;
    ld.param.u32 %r1, [p_n_log2];
    ld.param.u32 %r2, [p_a];
    ld.param.u32 %r3, [p_c];
    mov.u64 %rd2, 1;
    shl.b64 %rd3, %rd2, %r1;
    sub.u64 %rd4, %rd3, 1;
    cvt.u64.u32 %rd5, %r2;
    cvt.u64.u32 %rd6, %r3;
    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mov.u32 %r7, %nctaid.x;
    mad.wide.u32 %rd7, %r4, %r5, 0;
    cvt.u64.u32 %rd8, %r6;
    add.u64 %rd7, %rd7, %rd8;
    mul.wide.u32 %rd9, %r7, %r5;
LOOP:
    setp.ge.u64 %p1, %rd7, %rd3;
    @%p1 bra DONE;
    mul.lo.u64 %rd10, %rd5, %rd7;
    add.u64 %rd10, %rd10, %rd6;
    and.b64 %rd10, %rd10, %rd4;
    shl.b64 %rd11, %rd7, 3;
    add.u64 %rd12, %rd1, %rd11;
    st.global.u64 [%rd12], %rd10;
    add.u64 %rd7, %rd7, %rd9;
    bra LOOP;
DONE:
    ret;
}}

.visible .entry smside_probe(
    .param .u64 p_s0, .param .u64 p_s1, .param .u64 p_lat, .param .u32 p_max, .param .u32 p_hops
) {{
    .reg .pred %p<6>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<16>;
    mov.u32 %r1, %tid.x;
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra DONE;
    mov.u32 %r2, %smid;
    ld.param.u32 %r3, [p_max];
    setp.ge.u32 %p2, %r2, %r3;
    @%p2 bra DONE;
    ld.param.u64 %rd1, [p_s0];
    ld.param.u64 %rd2, [p_s1];
    ld.param.u64 %rd3, [p_lat];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;
    cvta.to.global.u64 %rd3, %rd3;
    ld.param.u32 %r4, [p_hops];
    mov.u32 %r5, %ctaid.x;
    mul.lo.u32 %r6, %r5, 7919;
    and.b32 %r6, %r6, 0x3fffff;
    mov.u32 %r7, 0;
SIDE_LOOP:
    setp.eq.u32 %p3, %r7, 0;
    selp.u64 %rd4, %rd1, %rd2, %p3;
    cvt.u64.u32 %rd5, %r6;
    mov.u32 %r8, 0;
    mov.u64 %rd6, %clock64;
HOP_LOOP:
    setp.ge.u32 %p4, %r8, %r4;
    @%p4 bra HOP_DONE;
    shl.b64 %rd7, %rd5, 3;
    add.u64 %rd8, %rd4, %rd7;
    ld.global.cg.u64 %rd5, [%rd8];
    add.u32 %r8, %r8, 1;
    bra HOP_LOOP;
HOP_DONE:
    mov.u64 %rd9, %clock64;
    sub.u64 %rd10, %rd9, %rd6;
    shr.u64 %rd11, %rd5, 63;
    add.u64 %rd10, %rd10, %rd11;
    cvt.u32.u64 %r9, %rd10;
    mad.lo.u32 %r10, %r7, %r3, %r2;
    mul.wide.u32 %rd12, %r10, 4;
    add.u64 %rd13, %rd3, %rd12;
    atom.global.min.u32 %r11, [%rd13], %r9;
    add.u32 %r7, %r7, 1;
    setp.lt.u32 %p5, %r7, 2;
    @%p5 bra SIDE_LOOP;
DONE:
    ret;
}}
"""


# ---------------------------------------------------------------------------
# Minimal libcuda.so.1 bindings
# ---------------------------------------------------------------------------

class _CudaDriver:
    def __init__(self) -> None:
        lib = ctypes.CDLL("libcuda.so.1")
        self.lib = lib

        def bind(name: str, argtypes: list[Any]) -> Any:
            fn = getattr(lib, name)
            fn.argtypes = argtypes
            fn.restype = ctypes.c_int
            return fn

        self.cuGetErrorName = bind("cuGetErrorName", [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)])
        self.cuDriverGetVersion = bind("cuDriverGetVersion", [ctypes.POINTER(ctypes.c_int)])
        self.cuDeviceGetAttribute = bind("cuDeviceGetAttribute", [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int])
        self.cuPointerGetAttribute = bind("cuPointerGetAttribute", [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64])
        self.cuMemGetAllocationGranularity = bind(
            "cuMemGetAllocationGranularity",
            [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(CUmemAllocationProp), ctypes.c_int],
        )
        self.cuMemCreate = bind(
            "cuMemCreate",
            [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t, ctypes.POINTER(CUmemAllocationProp), ctypes.c_uint64],
        )
        self.cuMemRelease = bind("cuMemRelease", [ctypes.c_uint64])
        self.cuMemAddressReserve = bind(
            "cuMemAddressReserve",
            [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64],
        )
        self.cuMemAddressFree = bind("cuMemAddressFree", [ctypes.c_uint64, ctypes.c_size_t])
        self.cuMemMap = bind("cuMemMap", [ctypes.c_uint64, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64])
        self.cuMemUnmap = bind("cuMemUnmap", [ctypes.c_uint64, ctypes.c_size_t])
        self.cuMemSetAccess = bind("cuMemSetAccess", [ctypes.c_uint64, ctypes.c_size_t, ctypes.POINTER(CUmemAccessDesc), ctypes.c_size_t])
        self.cuMemAlloc = bind("cuMemAlloc_v2", [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t])
        self.cuMemFree = bind("cuMemFree_v2", [ctypes.c_uint64])
        self.cuMemcpyHtoD = bind("cuMemcpyHtoD_v2", [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t])
        self.cuMemcpy2DAsync = bind("cuMemcpy2DAsync_v2", [ctypes.POINTER(CUDA_MEMCPY2D), ctypes.c_void_p])
        self.cuStreamSynchronize = bind("cuStreamSynchronize", [ctypes.c_void_p])
        self.cuMemsetD8Async = bind("cuMemsetD8Async", [ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t, ctypes.c_void_p])
        self.cuModuleLoadData = bind("cuModuleLoadData", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p])
        self.cuModuleUnload = bind("cuModuleUnload", [ctypes.c_void_p])
        self.cuModuleGetFunction = bind("cuModuleGetFunction", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p])
        self.cuFuncSetAttribute = bind("cuFuncSetAttribute", [ctypes.c_void_p, ctypes.c_int, ctypes.c_int])
        self.cuLaunchKernel = bind(
            "cuLaunchKernel",
            [ctypes.c_void_p,
             ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
             ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
             ctypes.c_uint, ctypes.c_void_p,
             ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)],
        )
        self.cuLaunchKernelEx = bind(
            "cuLaunchKernelEx",
            [ctypes.POINTER(CUlaunchConfig), ctypes.c_void_p,
             ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)],
        )
        self.cuTensorMapEncodeTiled = bind(
            "cuTensorMapEncodeTiled",
            [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p,
             ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
             ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
             ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int],
        )

    def check(self, err: int, op: str) -> None:
        if err != 0:
            name = ctypes.c_char_p()
            self.cuGetErrorName(err, ctypes.byref(name))
            tag = name.value.decode() if name.value else str(err)
            raise RuntimeError(f"CUDA driver error in {op}: {tag} ({err})")

    def driver_version(self) -> int:
        v = ctypes.c_int(0)
        self.check(self.cuDriverGetVersion(ctypes.byref(v)), "cuDriverGetVersion")
        return int(v.value)

    def dev_attr(self, attr: int, dev: int = 0) -> int:
        v = ctypes.c_int(0)
        self.check(self.cuDeviceGetAttribute(ctypes.byref(v), attr, dev), f"cuDeviceGetAttribute({attr})")
        return int(v.value)


_DRIVER: _CudaDriver | None = None


def _get_driver() -> _CudaDriver:
    global _DRIVER
    if _DRIVER is None:
        torch.cuda.init()
        _ = torch.empty(1, device="cuda")  # retain active primary CUDA context
        _DRIVER = _CudaDriver()
    return _DRIVER


# ---------------------------------------------------------------------------
# Die-Local HBM3e Buffer & Aligned TMA Descriptor
# ---------------------------------------------------------------------------

class DieBuffer:
    """Device memory buffer optionally pinned to B200 locality domain 0 or 1."""

    def __init__(self, nbytes: int, domain: int | None, device: int = 0) -> None:
        cu = _get_driver()
        self._cu = cu
        self.req_bytes = int(nbytes)
        self.domain = domain
        self._handle: int | None = None
        self.ptr = 0
        self.alloc_bytes = 0

        if domain is not None:
            prop = CUmemAllocationProp()
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
            prop.location.u.localized.deviceId = int(device)
            prop.location.u.localized.localityDomainId = int(domain)

            gran = ctypes.c_size_t(0)
            cu.check(
                cu.cuMemGetAllocationGranularity(ctypes.byref(gran), ctypes.byref(prop), CU_MEM_ALLOC_GRANULARITY_MINIMUM),
                "cuMemGetAllocationGranularity",
            )
            g = int(gran.value)
            size = ((max(1, nbytes) + g - 1) // g) * g
            handle = ctypes.c_uint64(0)
            cu.check(cu.cuMemCreate(ctypes.byref(handle), size, ctypes.byref(prop), 0), f"cuMemCreate(domain={domain})")
            ptr = ctypes.c_uint64(0)
            try:
                cu.check(cu.cuMemAddressReserve(ctypes.byref(ptr), size, g, 0, 0), "cuMemAddressReserve")
                cu.check(cu.cuMemMap(ptr.value, size, 0, handle.value, 0), "cuMemMap")
                desc = CUmemAccessDesc()
                desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE
                desc.location.u.id = int(device)
                desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE
                cu.check(cu.cuMemSetAccess(ptr.value, size, ctypes.byref(desc), 1), "cuMemSetAccess")
            except BaseException:
                if ptr.value:
                    cu.cuMemUnmap(ptr.value, size)
                    cu.cuMemAddressFree(ptr.value, size)
                cu.cuMemRelease(handle.value)
                raise
            self._handle = int(handle.value)
            self.ptr = int(ptr.value)
            self.alloc_bytes = size
            # Verify driver placed it on the requested locality domain
            obs = ctypes.c_int(-2)
            err = cu.cuPointerGetAttribute(ctypes.byref(obs), CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL, self.ptr)
            if err == 0 and int(obs.value) != int(domain):
                self.free()
                raise RuntimeError(f"Expected locality domain {domain}, driver reported {obs.value}")
        else:
            ptr = ctypes.c_uint64(0)
            size = ((max(1, nbytes) + 255) // 256) * 256
            cu.check(cu.cuMemAlloc(ctypes.byref(ptr), size), "cuMemAlloc_v2")
            self.ptr = int(ptr.value)
            self.alloc_bytes = size

    def copy_from_numpy(self, arr: np.ndarray) -> None:
        arr = np.ascontiguousarray(arr)
        assert arr.nbytes <= self.alloc_bytes
        self._cu.check(self._cu.cuMemcpyHtoD(self.ptr, arr.ctypes.data, arr.nbytes), "cuMemcpyHtoD_v2")

    def zero_range_async(self, offset: int, nbytes: int, stream: int = 0) -> None:
        self._cu.check(self._cu.cuMemsetD8Async(self.ptr + offset, 0, nbytes, ctypes.c_void_p(stream)), "cuMemsetD8Async")

    def copy_2d_from_numpy_async(self, arr_2d: np.ndarray, dst_pitch: int, stream: int = 0) -> None:
        arr_2d = np.ascontiguousarray(arr_2d)
        assert arr_2d.ndim == 2
        height, width_bytes = arr_2d.shape[0], arr_2d.shape[1] * arr_2d.itemsize
        cp = CUDA_MEMCPY2D()
        cp.srcMemoryType = CU_MEMORYTYPE_HOST
        cp.srcHost = ctypes.c_void_p(arr_2d.ctypes.data)
        cp.srcPitch = width_bytes
        cp.dstMemoryType = CU_MEMORYTYPE_DEVICE
        cp.dstDevice = self.ptr
        cp.dstPitch = dst_pitch
        cp.WidthInBytes = width_bytes
        cp.Height = height
        self._cu.check(self._cu.cuMemcpy2DAsync(ctypes.byref(cp), ctypes.c_void_p(stream)), "cuMemcpy2DAsync_v2")
        # Sync so caller-owned pageable host buffers remain valid until the DMA finishes.
        self._cu.check(
            self._cu.cuStreamSynchronize(ctypes.c_void_p(stream)),
            "cuStreamSynchronize(copy_2d_from_numpy_async)",
        )

    def free(self) -> None:
        if self.ptr:
            if self._handle is not None:
                self._cu.cuMemUnmap(self.ptr, self.alloc_bytes)
                self._cu.cuMemAddressFree(self.ptr, self.alloc_bytes)
                self._cu.cuMemRelease(self._handle)
                self._handle = None
            else:
                self._cu.cuMemFree(self.ptr)
            self.ptr = 0

    def __del__(self) -> None:
        try:
            self.free()
        except Exception:
            pass


class AlignedTensorMap:
    """128-byte aligned `CUtensorMap` host storage."""

    def __init__(self) -> None:
        self._raw = ctypes.create_string_buffer(256)
        base = ctypes.addressof(self._raw)
        self.addr = (base + 127) & ~127


def encode_tma_2d(ptr: int, dtype: int, dim0: int, dim1: int, stride0: int,
                  box0: int, box1: int, swizzle: int) -> AlignedTensorMap:
    cu = _get_driver()
    tm = AlignedTensorMap()
    gdim = (ctypes.c_uint64 * 2)(int(dim0), int(dim1))
    gstr = (ctypes.c_uint64 * 1)(int(stride0))
    bdim = (ctypes.c_uint32 * 2)(int(box0), int(box1))
    estr = (ctypes.c_uint32 * 2)(1, 1)
    cu.check(
        cu.cuTensorMapEncodeTiled(
            ctypes.c_void_p(tm.addr), dtype, 2, ctypes.c_void_p(ptr),
            gdim, gstr, bdim, estr,
            CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        ),
        "cuTensorMapEncodeTiled",
    )
    return tm


# ---------------------------------------------------------------------------
# B200 SM -> Die-Side Probe (PTX 9.5 register route + PTX 8.7 chase fallback)
# ---------------------------------------------------------------------------

def _pack_side_bytes(sides: list[int], num_sms: int) -> bytes:
    rank = {0: 0, 1: 0}
    out = bytearray([0xFF] * 256)
    for smid in range(num_sms):
        s = sides[smid]
        out[smid] = (s << 7) | (rank[s] & 0x7F)
        rank[s] += 1
    return bytes(out)


def _probe_sm_side_registers(cu: _CudaDriver, num_sms: int, cc: int, guaranteed: int) -> tuple[bytes, dict]:
    ptx = _REG_PROBE_PTX.format(cc=cc).encode() + b"\0"
    mod = ctypes.c_void_p()
    cu.check(cu.cuModuleLoadData(ctypes.byref(mod), ptx), "cuModuleLoadData(reg_probe)")
    try:
        fn = ctypes.c_void_p()
        cu.check(cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"sm_locality_regs"), "cuModuleGetFunction")
        dom = torch.zeros(256, dtype=torch.int32, device="cuda")
        supp = torch.zeros(256, dtype=torch.int32, device="cuda")
        p_dom = ctypes.c_uint64(dom.data_ptr())
        p_supp = ctypes.c_uint64(supp.data_ptr())
        p_max = ctypes.c_uint32(256)
        p_spin = ctypes.c_uint32(200_000)
        params = (ctypes.c_void_p * 4)(
            ctypes.addressof(p_dom), ctypes.addressof(p_supp), ctypes.addressof(p_max), ctypes.addressof(p_spin)
        )
        cu.check(cu.cuLaunchKernel(fn, num_sms * 8, 1, 1, 32, 1, 1, 0, None, params, None), "cuLaunchKernel(reg_probe)")
        torch.cuda.synchronize()
        dm = dom.cpu().tolist()
        sm = supp.cpu().tolist()
    finally:
        cu.cuModuleUnload(mod)

    if any(dm[i] == 0 or bin(dm[i]).count("1") != 1 for i in range(num_sms)):
        raise RuntimeError("register probe missed or conflicted on an SM")
    sides = [dm[i].bit_length() - 1 for i in range(num_sms)]
    if sorted(set(sides)) != [0, 1]:
        raise RuntimeError(f"%locality_domain_id read {sorted(set(sides))}, expected [0, 1]")
    n0, n1 = sides.count(0), sides.count(1)
    if min(n0, n1) < guaranteed or n0 % 2 != 0 or n1 % 2 != 0:
        raise RuntimeError(f"implausible register SM split {n0}/{n1} (guaranteed={guaranteed})")
    return _pack_side_bytes(sides, num_sms), {
        "method": "register", "num_sms": num_sms, "side0_sms": n0, "side1_sms": n1,
    }


def _probe_sm_side_race(cu: _CudaDriver, num_sms: int, cc: int) -> tuple[bytes, dict]:
    chain_log2 = 22
    chain_bytes = (1 << chain_log2) * 8  # 32 MiB per die
    b0 = DieBuffer(chain_bytes, domain=0)
    b1 = DieBuffer(chain_bytes, domain=1)
    ptx = _RACE_PROBE_PTX.format(cc=cc).encode() + b"\0"
    mod = ctypes.c_void_p()
    cu.check(cu.cuModuleLoadData(ctypes.byref(mod), ptx), "cuModuleLoadData(race_probe)")
    try:
        fn_init = ctypes.c_void_p()
        fn_probe = ctypes.c_void_p()
        cu.check(cu.cuModuleGetFunction(ctypes.byref(fn_init), mod, b"chain_init"), "cuModuleGetFunction(chain_init)")
        cu.check(cu.cuModuleGetFunction(ctypes.byref(fn_probe), mod, b"smside_probe"), "cuModuleGetFunction(smside_probe)")
        for buf in (b0, b1):
            p_b = ctypes.c_uint64(buf.ptr)
            p_l = ctypes.c_uint32(chain_log2)
            p_a = ctypes.c_uint32(2654435761)
            p_c = ctypes.c_uint32(12345)
            prms = (ctypes.c_void_p * 4)(
                ctypes.addressof(p_b), ctypes.addressof(p_l), ctypes.addressof(p_a), ctypes.addressof(p_c)
            )
            cu.check(cu.cuLaunchKernel(fn_init, 4096, 1, 1, 256, 1, 1, 0, None, prms, None), "chain_init")
        lat = torch.full((2 * 256,), 0x7FFFFFFF, dtype=torch.int32, device="cuda")
        # Fill with 0xFFFFFFFF (unsigned max) via int32 view of -1
        lat.fill_(-1)
        p_s0 = ctypes.c_uint64(b0.ptr)
        p_s1 = ctypes.c_uint64(b1.ptr)
        p_lat = ctypes.c_uint64(lat.data_ptr())
        p_max = ctypes.c_uint32(256)
        p_hops = ctypes.c_uint32(1024)
        prms = (ctypes.c_void_p * 5)(
            ctypes.addressof(p_s0), ctypes.addressof(p_s1), ctypes.addressof(p_lat),
            ctypes.addressof(p_max), ctypes.addressof(p_hops),
        )
        cu.check(cu.cuLaunchKernel(fn_probe, num_sms * 8, 1, 1, 32, 1, 1, 0, None, prms, None), "smside_probe")
        torch.cuda.synchronize()
        raw = np.frombuffer(lat.cpu().numpy().tobytes(), dtype=np.uint32).tolist()
    finally:
        cu.cuModuleUnload(mod)
        b0.free()
        b1.free()

    l0, l1 = raw[:num_sms], raw[256:256 + num_sms]
    if any(x == 0xFFFFFFFF for x in l0 + l1):
        raise RuntimeError("race probe left an SM unsampled")
    sides = [0 if l0[i] < l1[i] else 1 for i in range(num_sms)]
    near = [min(a, b) for a, b in zip(l0, l1)]
    far = [max(a, b) for a, b in zip(l0, l1)]
    margin = (sum(far) / len(far)) / max(1.0, sum(near) / len(near)) - 1.0
    min_margin = min((f - n) / n for n, f in zip(near, far) if n > 0)
    n0, n1 = sides.count(0), sides.count(1)
    if margin < 0.15 or min_margin < 0.05 or n0 % 2 != 0 or n1 % 2 != 0:
        raise RuntimeError(f"weak/implausible race margin ({margin:.1%}, worst {min_margin:.1%}, split {n0}/{n1})")
    return _pack_side_bytes(sides, num_sms), {
        "method": "race", "num_sms": num_sms, "side0_sms": n0, "side1_sms": n1,
        "margin": round(margin, 4), "min_per_sm_margin": round(min_margin, 4),
    }


def detect_b200_topology(allow_unplaced: bool = False) -> tuple[bytes, bool, dict]:
    """Detect dual-die B200 locality support and measure `sm_side[256]`.

    Returns `(sm_side_bytes, placed, diag)`.
    """
    cu = _get_driver()
    api = cu.driver_version()
    cc_maj = cu.dev_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
    cc_min = cu.dev_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
    num_sms = cu.dev_attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
    cc = cc_maj * 10 + cc_min
    if (cc_maj, cc_min) not in SUPPORTED_ARCHS:
        raise RuntimeError(
            f"Pre-compiled pure-SASS megakernels support Blackwell B200 (sm_100a) and B300 (sm_103a); "
            f"found compute capability sm_{cc_maj}{cc_min}."
        )
    arch = SUPPORTED_ARCHS[(cc_maj, cc_min)]
    gpu_name = torch.cuda.get_device_name(0)

    domain_count = 0
    if api >= 13040:
        try:
            domain_count = cu.dev_attr(CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT)
        except RuntimeError:
            domain_count = 0

    if api >= 13040 and domain_count >= 2:
        if api >= 13050:
            try:
                guaranteed = cu.dev_attr(CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_MULTIPROCESSOR_COUNT)
                sm_bytes, diag = _probe_sm_side_registers(cu, num_sms, cc, guaranteed)
                diag.update(
                    driver_api=api, domain_count=domain_count, placed=True, cluster_size=2,
                    cc_major=cc_maj, cc_minor=cc_min, arch=arch, gpu_name=gpu_name,
                )
                return sm_bytes, True, diag
            except RuntimeError:
                pass
        sm_bytes, diag = _probe_sm_side_race(cu, num_sms, cc)
        diag.update(
            driver_api=api, domain_count=domain_count, placed=True, cluster_size=2,
            cc_major=cc_maj, cc_minor=cc_min, arch=arch, gpu_name=gpu_name,
        )
        return sm_bytes, True, diag

    if not allow_unplaced:
        raise LocalityUnavailable(
            f"Dual-die HBM3e placement requires CUDA Driver API >= 13040 (R595+) with 2 locality domains "
            f"(found driver API {api}, locality domains {domain_count}). Pass --allow-unplaced to run "
            f"functionally without die placement (cluster=[1,1,1], reduced cross-die bandwidth)."
        )

    # Functional-only unplaced fallback (cluster=[1,1,1] so cluster peers never cross synthetic sides)
    half = num_sms // 2
    sides = [0 if i < half else 1 for i in range(num_sms)]
    return _pack_side_bytes(sides, num_sms), False, {
        "method": "unplaced_synthetic", "driver_api": api, "domain_count": domain_count,
        "num_sms": num_sms, "side0_sms": half, "side1_sms": num_sms - half,
        "placed": False, "cluster_size": 1,
        "cc_major": cc_maj, "cc_minor": cc_min, "arch": arch, "gpu_name": gpu_name,
    }


# ---------------------------------------------------------------------------
# Megakernel Engine
# ---------------------------------------------------------------------------

class MegakernelEngine:
    """Persistent dual-die B200 decode engine wrapping `bf16.cubin` or `f8c12.cubin`."""

    def __init__(
        self,
        engine: str,
        packed: dict[str, Any],
        max_ctx: int = 16384,
        pf_window_units: int | None = None,
        allow_unplaced: bool = False,
    ) -> None:
        if engine not in ("bf16", "f8c12"):
            raise ValueError(f"Unknown engine {engine!r}")
        self.engine = engine
        self.max_ctx = int(max_ctx)
        if self.max_ctx <= 0:
            raise ValueError(f"max_ctx must be positive (got {self.max_ctx})")
        self.meta = dict(packed["meta"])
        self.n_layers = int(self.meta["n_layers"])
        self.lm_tiles16 = int(self.meta["lm_tiles16"])
        self.vocab = int(self.meta["vocab"])
        self.total_stages = int(self.meta["total_stages_per_die"])
        self._pf_window_override = None if pf_window_units is None else int(pf_window_units)
        self.pf_window_units = (
            self._pf_window_override if self._pf_window_override is not None else DEFAULT_PF_WIN[engine]
        )
        self.off_act = self.n_layers * self.max_ctx * 1024
        if self.off_act >= (1 << 32):
            raise ValueError(
                f"off_act ({self.off_act}) exceeds uint32 kernel argument limit; reduce max_ctx ({self.max_ctx})"
            )
        self.rw_bytes = self.off_act + ACT_BYTES

        cu = _get_driver()
        self._cu = cu

        # Probe B200/B300 topology & load native cubin
        sm_side_bytes, self.placed, self.topology = detect_b200_topology(allow_unplaced=allow_unplaced)
        self.num_sms = int(self.topology["num_sms"])
        self.cluster_size = int(self.topology["cluster_size"])
        self.arch = str(self.topology["arch"])
        cubin_path = resolve_cubin_path(f"{engine}.cubin", self.topology["cc_major"], self.topology["cc_minor"])
        cubin_bytes = cubin_path.read_bytes()
        self.cubin_sha256 = hashlib.sha256(cubin_bytes).hexdigest()

        self._mod = ctypes.c_void_p()
        cu.check(cu.cuModuleLoadData(ctypes.byref(self._mod), cubin_bytes), f"cuModuleLoadData({cubin_path.name})")
        self._fn = ctypes.c_void_p()
        cu.check(cu.cuModuleGetFunction(ctypes.byref(self._fn), self._mod, b"llama1b_b200_mk"), "cuModuleGetFunction")
        cu.check(cu.cuFuncSetAttribute(self._fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, SMEM_BYTES), "set_smem")
        cu.check(cu.cuFuncSetAttribute(self._fn, CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1), "set_cluster")

        # Allocate die-placed (or unplaced fallback) HBM3e buffers
        d0, d1 = (0, 1) if self.placed else (None, None)
        self.w0 = DieBuffer(packed["w0"].nbytes, domain=d0)
        self.w1 = DieBuffer(packed["w1"].nbytes, domain=d1)
        self.w0.copy_from_numpy(packed["w0"])
        self.w1.copy_from_numpy(packed["w1"])

        self.em0 = self.em1 = None
        if engine == "f8c12":
            self.em0 = DieBuffer(packed["em0"].nbytes, domain=d0)
            self.em1 = DieBuffer(packed["em1"].nbytes, domain=d1)
            self.em0.copy_from_numpy(packed["em0"])
            self.em1.copy_from_numpy(packed["em1"])

        self.rw0 = DieBuffer(self.rw_bytes, domain=d0)
        self.rw1 = DieBuffer(self.rw_bytes, domain=d1)
        self.rw0.zero_range_async(0, self.rw_bytes)
        self.rw1.zero_range_async(0, self.rw_bytes)

        # Shared device tensors (norm_w, rope, sm_side, logits_out, out_tokens)
        self.norm_w = torch.from_numpy(np.ascontiguousarray(packed["norm_w"])).to("cuda")
        self.rope = build_llama3_rope_table(self.max_ctx).to("cuda")
        self.sm_side = torch.from_numpy(np.frombuffer(sm_side_bytes, dtype=np.uint8).copy()).to("cuda")
        self.logits_out = torch.zeros(self.vocab, dtype=torch.float32, device="cuda")
        self.out_tokens = torch.zeros(256, dtype=torch.int32, device="cuda")

        # 2D TMA descriptors (weight prefetch + 128B-swizzled KV tiles)
        rows_per_stage = 128 if engine == "bf16" else 96
        self.mw0 = encode_tma_2d(
            self.w0.ptr, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
            8, self.total_stages * rows_per_stage, 256, 8, 128, CU_TENSOR_MAP_SWIZZLE_NONE,
        )
        self.mw1 = encode_tma_2d(
            self.w1.ptr, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
            8, self.total_stages * rows_per_stage, 256, 8, 128, CU_TENSOR_MAP_SWIZZLE_NONE,
        )
        self.mkv0 = encode_tma_2d(
            self.rw0.ptr, CU_TENSOR_MAP_DATA_TYPE_UINT8,
            128, self.n_layers * self.max_ctx * 8, 128, 128, 64, CU_TENSOR_MAP_SWIZZLE_128B,
        )
        self.mkv1 = encode_tma_2d(
            self.rw1.ptr, CU_TENSOR_MAP_DATA_TYPE_UINT8,
            128, self.n_layers * self.max_ctx * 8, 128, 128, 64, CU_TENSOR_MAP_SWIZZLE_128B,
        )
        torch.cuda.synchronize()

    def seed_prefix_kv(self, kv_die0: np.ndarray, kv_die1: np.ndarray,
                       reset_act_state: bool = True, stream: int | None = None) -> None:
        """Copy `[128, prefix_len * 128]` uint8 prefix KV slices into die-local `rw0`/`rw1`."""
        st = torch.cuda.current_stream().cuda_stream if stream is None else stream
        dst_pitch = self.max_ctx * 128
        self.rw0.copy_2d_from_numpy_async(kv_die0, dst_pitch=dst_pitch, stream=st)
        self.rw1.copy_2d_from_numpy_async(kv_die1, dst_pitch=dst_pitch, stream=st)
        if reset_act_state:
            self.rw0.zero_range_async(self.off_act, ACT_BYTES, stream=st)
            self.rw1.zero_range_async(self.off_act, ACT_BYTES, stream=st)

    def effective_pf_window(self, pos: int) -> int:
        if self._pf_window_override is not None:
            return self._pf_window_override
        if self.engine == "f8c12" and 6144 <= int(pos) < 16384:
            return 2048
        return self.pf_window_units

    def launch(self, token_id: int, pos: int, num_steps: int = 1, stream: int | None = None) -> None:
        """Launch `num_steps` (1..256) autoregressive decode steps in a single persistent kernel."""
        if not (1 <= num_steps <= 256):
            raise ValueError(f"num_steps must be in 1..256 (got {num_steps})")
        if pos < 0:
            raise ValueError(f"pos must be non-negative (got {pos})")
        if pos + num_steps > self.max_ctx:
            raise ValueError(f"pos + num_steps ({pos + num_steps}) exceeds max_ctx ({self.max_ctx})")
        if not (0 <= token_id < self.vocab):
            raise ValueError(f"token_id must be in 0..{self.vocab - 1} (got {token_id})")
        st = torch.cuda.current_stream().cuda_stream if stream is None else stream

        a_w0 = ctypes.c_uint64(self.w0.ptr)
        a_w1 = ctypes.c_uint64(self.w1.ptr)
        a_norm = ctypes.c_uint64(self.norm_w.data_ptr())
        a_rope = ctypes.c_uint64(self.rope.data_ptr())
        a_rw0 = ctypes.c_uint64(self.rw0.ptr)
        a_rw1 = ctypes.c_uint64(self.rw1.ptr)
        a_sm = ctypes.c_uint64(self.sm_side.data_ptr())
        a_log = ctypes.c_uint64(self.logits_out.data_ptr())
        a_tok = ctypes.c_uint64(self.out_tokens.data_ptr())
        a_nl = ctypes.c_uint32(self.n_layers)
        a_lm = ctypes.c_uint32(self.lm_tiles16)
        a_off = ctypes.c_uint32(self.off_act)
        a_ctx = ctypes.c_uint32(self.max_ctx)
        a_pos = ctypes.c_uint32(int(pos))
        a_tid = ctypes.c_uint32(int(token_id))
        a_pf = ctypes.c_uint32(self.effective_pf_window(pos))
        a_mode = ctypes.c_uint32(0)  # full 16 unique layers
        a_ns = ctypes.c_uint32(int(num_steps))

        ptrs: list[int] = [
            self.mw0.addr, self.mw1.addr, self.mkv0.addr, self.mkv1.addr,
            ctypes.addressof(a_w0), ctypes.addressof(a_w1), ctypes.addressof(a_norm), ctypes.addressof(a_rope),
            ctypes.addressof(a_rw0), ctypes.addressof(a_rw1), ctypes.addressof(a_sm),
            ctypes.addressof(a_log), ctypes.addressof(a_tok),
            ctypes.addressof(a_nl), ctypes.addressof(a_lm), ctypes.addressof(a_off),
            ctypes.addressof(a_ctx), ctypes.addressof(a_pos), ctypes.addressof(a_tid),
            ctypes.addressof(a_pf), ctypes.addressof(a_mode), ctypes.addressof(a_ns),
        ]
        if self.engine == "f8c12":
            a_em0 = ctypes.c_uint64(self.em0.ptr)
            a_em1 = ctypes.c_uint64(self.em1.ptr)
            ptrs.extend([ctypes.addressof(a_em0), ctypes.addressof(a_em1)])

        params = (ctypes.c_void_p * len(ptrs))(*ptrs)
        attr = CUlaunchAttribute()
        attr.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        attr.value.clusterDim.x = self.cluster_size
        attr.value.clusterDim.y = 1
        attr.value.clusterDim.z = 1

        cfg = CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = self.num_sms, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = BLOCK_THREADS, 1, 1
        cfg.sharedMemBytes = SMEM_BYTES
        cfg.hStream = ctypes.c_void_p(st)
        cfg.attrs = ctypes.pointer(attr)
        cfg.numAttrs = 1

        self._cu.check(self._cu.cuLaunchKernelEx(ctypes.byref(cfg), self._fn, params, None), "cuLaunchKernelEx")

    def decode(self, token_id: int, pos: int, num_steps: int = 1) -> tuple[list[int], torch.Tensor]:
        """Run `num_steps` steps synchronously and return `(out_tokens, final_fp32_logits_cpu)`."""
        self.launch(token_id=token_id, pos=pos, num_steps=num_steps)
        torch.cuda.synchronize()
        toks = self.out_tokens[:num_steps].cpu().tolist()
        return [int(t) for t in toks], self.logits_out.detach().cpu().clone()

    def close(self) -> None:
        for attr in ("w0", "w1", "em0", "em1", "rw0", "rw1"):
            buf = getattr(self, attr, None)
            if buf is not None:
                buf.free()
                setattr(self, attr, None)
        if getattr(self, "_mod", None):
            self._cu.cuModuleUnload(self._mod)
            self._mod = None
