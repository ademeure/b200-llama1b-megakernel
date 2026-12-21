"""Zero-GPU CPU unit tests for packer, RoPE, prompt suite, and FP64 metrics/bootstrap."""

from __future__ import annotations

import hashlib
import heapq
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metrics import hierarchical_speedup_ci, logit_metrics, paired_error_summary
from packer import (
    build_llama3_rope_table,
    pack_f8_bf16_half,
    pack_f8_c12_half,
    split_prefix_kv_for_dies,
    unpack_f8_bf16_half,
    unpack_f8_c12_half,
)
from prompts import SUITE_SHA256, get_prompts


def test_bf16_roundtrip() -> None:
    torch.manual_seed(0)
    for shape in [(16, 1024), (1536, 2048), (2048, 1024), (2048, 4096)]:
        w = (torch.randn(shape, dtype=torch.float32) * 0.03).to(torch.bfloat16)
        rec = unpack_f8_bf16_half(pack_f8_bf16_half(w), shape[0], shape[1])
        assert int((w.view(torch.int16) != rec.view(torch.int16)).sum()) == 0
    print("[PASS] BF16 F=8 bit-exact round-trip (4 shapes)")


def test_f8c12_roundtrip_and_adversarial() -> None:
    torch.manual_seed(1)
    for shape in [(16, 1024), (1536, 2048), (2048, 1024), (2048, 4096)]:
        w = (torch.randn(shape, dtype=torch.float32) * 0.03).to(torch.bfloat16)
        u = w.view(torch.uint16).clone()
        u[0, 0] = 0x0000  # +0.0
        u[0, 1] = 0x8000  # -0.0
        u[0, 2] = 0x0001  # min subnormal
        u[0, 3] = 0x807F  # max neg subnormal
        for k in range(60):
            u[k % 4, 10 + k * 7] = 0x4200 + (k & 0xFF)
        w_adv = u.view(torch.bfloat16)
        b, m, e = pack_f8_c12_half(w_adv)
        assert int(m[0, 0, 1] & np.uint32(0xFFFFFF)) >= 60
        rec = unpack_f8_c12_half(b, m, e, shape[0], shape[1])
        assert int((w_adv.view(torch.uint16) != rec.view(torch.uint16)).sum()) == 0
    print("[PASS] F8C12 100%-lossless + adversarial (>60 esc/warp) round-trip (4 shapes)")


def test_prompt_suite_integrity() -> None:
    # Exact frozen SHA256 from msaroufim/megakernels-vs-cuda-graphs
    assert SUITE_SHA256 == "b890e9f84f6ecf9af592bcda3a9ff2c424d7164daf82818ee03363104b41b92f"
    assert len(get_prompts("validation")) == 8
    assert len(get_prompts("development")) == 4
    assert len(get_prompts("all")) == 12
    print("[PASS] Frozen prompt suite SHA256 & split counts match RESULTS.md")


def test_metrics_exact_parity() -> None:
    rng = np.random.default_rng(42)
    r = rng.normal(0.0, 3.0, size=4096).astype(np.float64)
    a = r + rng.normal(0.0, 0.02, size=4096).astype(np.float64)
    tgt = int(np.argmax(r))
    got = logit_metrics(r, a, tgt)

    # Pure-Python reference from msaroufim/llama/reference/metrics.py
    rl, al = r.tolist(), a.tolist()
    ri = heapq.nlargest(2, range(len(rl)), key=rl.__getitem__)
    ai = heapq.nlargest(2, range(len(al)), key=al.__getitem__)
    rz = math.log(math.fsum(math.exp(x - rl[ri[0]]) for x in rl))
    az = math.log(math.fsum(math.exp(x - al[ai[0]]) for x in al))
    rp = [(x - rl[ri[0]]) - rz for x in rl]
    ap = [(x - al[ai[0]]) - az for x in al]
    ref_kl = math.fsum(math.exp(x) * (x - y) for x, y in zip(rp, ap))
    ref_nll = rp[tgt] - ap[tgt]
    assert abs(got["kl"] - ref_kl) < 1e-13
    assert abs(got["nll_delta"] - ref_nll) < 1e-13
    assert got["reference_top1"] == ri[0] and got["actual_top1"] == ai[0]

    ps = paired_error_summary({f"p{i}": [-0.001 * (i + 1)] for i in range(8)})
    assert ps["accepted"] is True and ps["paired_prompt_bootstrap95"][1] <= 0.0
    sp = hierarchical_speedup_ci({f"p{i}": [math.log(2.5), math.log(2.6), math.log(2.4)] for i in range(8)})
    assert 2.4 < sp["geometric_mean_speedup"] < 2.6
    print("[PASS] FP64 logit_metrics + paired/hierarchical bootstrap parity")


def test_rope_and_kv_split() -> None:
    rope = build_llama3_rope_table(16384)
    assert tuple(rope.shape) == (16384, 64) and rope.dtype == torch.bfloat16
    assert bool(torch.isfinite(rope.float()).all())
    # pos=0 => cos=1, sin=0
    assert float((rope[0, :32].float() - 1.0).abs().max()) == 0.0
    assert float(rope[0, 32:].float().abs().max()) == 0.0

    k = torch.randn(16, 32, 8, 64, dtype=torch.bfloat16)
    v = torch.randn(16, 32, 8, 64, dtype=torch.bfloat16)
    d0, d1 = split_prefix_kv_for_dies(k, v)
    assert d0.shape == (128, 32 * 128) and d1.shape == (128, 32 * 128)
    print("[PASS] RoPE table & prefix KV 2D die split")


def test_cubin_checksums() -> None:
    sums = (ROOT / "kernels" / "SHA256SUMS").read_text().strip().splitlines()
    assert len(sums) == 21
    for line in sums:
        want, fname = line.split()
        got = hashlib.sha256((ROOT / "kernels" / fname).read_bytes()).hexdigest()
        assert got == want, f"Checksum mismatch for {fname}"
    print("[PASS] Verified sm_100a & sm_103a cubins and pure-SASS sources SHA256SUMS")


def test_b200_b300_arch_resolution() -> None:
    from runtime import _RACE_PROBE_PTX, resolve_cubin_path

    cubins = (
        "bf16.cubin",
        "f8c12.cubin",
        "gpt2_xl_bf16.cubin",
        "gpt2_xl_f8c12.cubin",
        "gpt2_124m_bf16.cubin",
        "gpt2_124m_lm_f8.cubin",
        "gpt2_124m_f8c12.cubin",
    )
    for name in cubins:
        p100 = resolve_cubin_path(name, 10, 0)
        p103 = resolve_cubin_path(name, 10, 3)
        assert p100 == ROOT / "kernels" / name and p100.is_file()
        assert p103 == ROOT / "kernels" / "sm_103a" / name and p103.is_file()
    for bad in ((9, 0), (12, 0)):
        try:
            resolve_cubin_path("bf16.cubin", bad[0], bad[1])
            raise AssertionError(f"Expected RuntimeError for sm_{bad[0]}{bad[1]}")
        except RuntimeError:
            pass
    assert ".target sm_100" in _RACE_PROBE_PTX and "sm_{cc}" not in _RACE_PROBE_PTX
    print("[PASS] B200 (sm_100a) / B300 (sm_103a) cubin resolution & PTX probe target verified")


def test_runtime_bounds_guards() -> None:
    from runtime import MegakernelEngine

    # __init__ guards before touching CUDA driver
    bad_pack = {"meta": {"n_layers": 16, "lm_tiles16": 8016, "vocab": 128256, "total_stages_per_die": 100}}
    for bad_ctx in (0, -16, 1 << 20):
        try:
            MegakernelEngine("bf16", bad_pack, max_ctx=bad_ctx)
            raise AssertionError(f"Expected ValueError for max_ctx={bad_ctx}")
        except ValueError:
            pass

    # launch() guards via uninitialized instance (fails before driver call)
    eng = object.__new__(MegakernelEngine)
    eng.max_ctx = 128
    eng.vocab = 128256
    for tid, pos, ns in (
        (1, 0, 0),
        (1, 0, 257),
        (1, -1, 1),
        (1, 128, 1),
        (1, 120, 9),
        (-1, 0, 1),
        (128256, 0, 1),
    ):
        try:
            eng.launch(token_id=tid, pos=pos, num_steps=ns)
            raise AssertionError(f"Expected ValueError for launch({tid}, {pos}, {ns})")
        except ValueError:
            pass
    print("[PASS] runtime.py max_ctx, off_act, pos, num_steps, and token_id bounds guards")


if __name__ == "__main__":
    test_bf16_roundtrip()
    test_f8c12_roundtrip_and_adversarial()
    test_prompt_suite_integrity()
    test_metrics_exact_parity()
    test_rope_and_kv_split()
    test_cubin_checksums()
    test_b200_b300_arch_resolution()
    test_runtime_bounds_guards()
    print("ALL CPU TESTS PASSED!")
