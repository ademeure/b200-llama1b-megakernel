"""Optional adapters for Hazy Research's Llama-3.2-1B megakernels on 1x NVIDIA B200.

Supports both generations of HazyResearch/Megakernels on the exact same HF fixtures & 127-step
CUDA Graph protocol (`msaroufim/megakernels-vs-cuda-graphs`):
  - `hazy_v1`: Original publication megakernel (`HazyResearch/Megakernels@7309cec801` +
    `ThunderKittens@664c108d`), built with `GPU=B200` (`-DKITTENS_HOPPER -DKITTENS_BLACKWELL -arch=sm_100a`)
  - `hazy_v2`: Newer MegaKittens compiler/runtime (`HazyResearch/Megakernels@mk-v2-llama`,
    commit `ebf5bc0beb`, May 2026), running `examples/llama1b/compiled_decode.py` on B200 (`sm_100a`)

Both adapters also report exact `cuobjdump -sass` instruction counts from their compiled binaries.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

from cuda_graph_baseline import _interleave_rows, _load_vendored
from packer import HEAD_DIM, KV_HEADS, N_LAYERS, Q_HEADS, RMS_EPS

HAZY_REPO = "https://github.com/HazyResearch/Megakernels.git"
TK_REPO = "https://github.com/HazyResearch/ThunderKittens.git"
HAZY_V1_COMMIT = "7309cec801537b61fea3b50d7dfe454a6cde578e"
HAZY_V1_TK_COMMIT = "664c108d16f12707a73d3072ab525f26fb2b4f62"
HAZY_V2_BRANCH = "mk-v2-llama"
HAZY_V2_COMMIT = "ebf5bc0beb"


def count_cubin_sass_insns(binary_path: Path) -> int | None:
    """Count SASS instructions in a compiled `.so` or `.cubin` via `cuobjdump -sass`."""
    try:
        out = subprocess.check_output(["cuobjdump", "-sass", str(binary_path)], text=True, stderr=subprocess.DEVNULL)
        return len(re.findall(r"^\s*/\*[0-9a-f]+\*/", out, flags=re.M))
    except Exception:
        return None


def _ensure_hazy_v1_built(cache_dir: Path) -> tuple[Path, Path]:
    """Clone (if needed) and build Hazy v1 `mk_llama` for `GPU=B200` (`sm_100a`)."""
    root = (cache_dir / "hazy_v1").resolve()
    tk = root / "ThunderKittens"
    mk_dir = root / "demos" / "low-latency-llama"
    if not (root / ".git").exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(["git", "clone", HAZY_REPO, str(root)])
        subprocess.check_call(["git", "-C", str(root), "checkout", HAZY_V1_COMMIT])
    if not (tk / ".git").exists():
        subprocess.check_call(["git", "clone", TK_REPO, str(tk)])
        subprocess.check_call(["git", "-C", str(tk), "checkout", HAZY_V1_TK_COMMIT])

    sos = list(mk_dir.glob("mk_llama*.so"))
    if not sos:
        env = os.environ.copy()
        env["THUNDERKITTENS_ROOT"] = str(tk)
        env["MEGAKERNELS_ROOT"] = str(root)
        pyver = f"{sys.version_info.major}.{sys.version_info.minor}"
        print(f"[hazy_v1] building mk_llama (GPU=B200, sm_100a, python={pyver}) ...", file=sys.stderr, flush=True)
        subprocess.check_call(
            ["make", "-C", str(mk_dir), "GPU=B200", f"PYTHON_VERSION={pyver}"],
            env=env,
        )
        sos = list(mk_dir.glob("mk_llama*.so"))
    if not sos:
        raise RuntimeError(f"Failed to build Hazy v1 mk_llama in {mk_dir}")
    return root, sos[0]


def _ensure_hazy_v2_cloned(cache_dir: Path) -> Path:
    """Clone (if needed) Hazy v2 / MegaKittens (`mk-v2-llama`) with its ThunderKittens submodule."""
    root = (cache_dir / "hazy_v2").resolve()
    if not (root / ".git").exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(
            ["git", "clone", "--depth", "1", "--branch", HAZY_V2_BRANCH, "--recurse-submodules", HAZY_REPO, str(root)]
        )
    return root


class HazyV1Llama1B:
    """Original HazyResearch/Megakernels (`7309cec801`) built for B200 (`sm_100a`), matching matched_final.py."""

    def __init__(self, model_dir: Path, cache_dir: Path, max_ctx: int = 16384) -> None:
        cc = torch.cuda.get_device_capability(0)
        if cc != (10, 0):
            raise RuntimeError(
                f"Hazy v1 baseline adapter targets sm_100a (B200) only; found sm_{cc[0]}{cc[1]}."
            )
        self.max_ctx = int(max_ctx)
        root, so_path = _ensure_hazy_v1_built(cache_dir)
        self.so_path = so_path
        self.sass_insns = count_cubin_sass_insns(so_path)
        print(f"[hazy_v1] binary={so_path.name} sm_100a_sass_insns={self.sass_insns}", file=sys.stderr, flush=True)

        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from megakernels.demos.latency.mk import interpret_with_mk
        from megakernels.demos.latency.scheduler import LatencyScheduleBuilder
        from megakernels.llama import LlamaForCausalLM
        from megakernels.mk import get_mk_func
        from megakernels.model_types import ExtraModelConfig
        from megakernels.scheduler import assign_to_sms, tensorize_instructions

        _, glue = _load_vendored()
        self._glue = glue
        self._interpret = interpret_with_mk

        self.model = LlamaForCausalLM.from_pretrained(
            str(model_dir),
            device="cuda",
            dtype=torch.bfloat16,
            extra_config=ExtraModelConfig(interleave_rope=True, max_len_override=self.max_ctx),
        )
        schedule = LatencyScheduleBuilder.build(self.model)
        self.g = schedule.globs
        tensorize_instructions(self.g, assign_to_sms("rr", schedule=schedule))
        self.mk_func = get_mk_func(so_path.parent)
        self.embed = self.model.model.embed_tokens.embed_tokens.weight
        self._argmax_scratch = glue.prepare_argmax(self.g.logits)
        self._graphs: dict[tuple[int, int], tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor]] = {}

    @torch.inference_mode()
    def seed_prefix_kv(self, prefill_k: torch.Tensor, prefill_v: torch.Tensor) -> None:
        seq_len = int(prefill_k.shape[1])
        pk = (
            prefill_k.to("cuda", dtype=torch.bfloat16)
            .reshape(N_LAYERS, seq_len, KV_HEADS, 2, HEAD_DIM // 2)
            .transpose(-1, -2)
            .reshape(N_LAYERS, seq_len, KV_HEADS, HEAD_DIM)
            .contiguous()
        )
        pv = prefill_v.to("cuda", dtype=torch.bfloat16).contiguous()
        self.g.k_cache[:, 0, :seq_len].copy_(pk)
        self.g.v_cache[:, 0, :seq_len].copy_(pv)

    @torch.inference_mode()
    def decode_step_eager(self, token_id: int, pos: int) -> tuple[int, torch.Tensor]:
        tok = torch.tensor([int(token_id)], dtype=torch.long, device="cuda")
        torch.index_select(self.embed, 0, tok, out=self.g.hidden_states.reshape(1, -1))
        self.g.barriers.zero_()
        self.g.pos_id = int(pos)
        self._interpret(self.g, self.mk_func)
        lg = self.g.logits.detach().float().cpu().clone()
        return int(lg.argmax().item()), lg

    @torch.inference_mode()
    def capture_sequence(self, prefix_len: int = 32, num_steps: int = 127) -> None:
        key = (int(prefix_len), int(num_steps))
        if key in self._graphs:
            return
        tok_in = torch.zeros(1, dtype=torch.long, device="cuda")
        out_tokens = torch.zeros(num_steps, dtype=torch.long, device="cuda")

        def _run_seq() -> None:
            torch.index_select(self.embed, 0, tok_in, out=self.g.hidden_states.reshape(1, -1))
            for i in range(num_steps):
                self.g.barriers.zero_()
                self.g.pos_id = prefix_len + i
                self._interpret(self.g, self.mk_func)
                self._glue.argmax_embed_out(
                    self.g.logits, out_tokens[i], self._argmax_scratch,
                    self.embed, self.g.hidden_states, i < num_steps - 1,
                )

        _run_seq()
        torch.cuda.synchronize()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                _run_seq()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _run_seq()
        torch.cuda.synchronize()
        self._graphs[key] = (g, tok_in, out_tokens)

    @torch.inference_mode()
    def set_captured_input(self, first_token_id: int, prefix_len: int = 32, num_steps: int = 127) -> None:
        _, tok_in, _ = self._graphs[(int(prefix_len), int(num_steps))]
        tok_in.fill_(int(first_token_id))

    @torch.inference_mode()
    def launch_captured(self, prefix_len: int = 32, num_steps: int = 127) -> None:
        g, _, _ = self._graphs[(int(prefix_len), int(num_steps))]
        g.replay()

    @torch.inference_mode()
    def read_captured_outputs(self, prefix_len: int = 32, num_steps: int = 127) -> tuple[list[int], torch.Tensor]:
        _, _, out_tokens = self._graphs[(int(prefix_len), int(num_steps))]
        torch.cuda.synchronize()
        return [int(x) for x in out_tokens.cpu().tolist()], self.g.logits.detach().float().cpu().clone()

    def close(self) -> None:
        self._graphs.clear()
        del self.model, self.g, self.embed
        torch.cuda.empty_cache()


class HazyV2Llama1B:
    """Newer HazyResearch/Megakernels `mk-v2-llama` (MegaKittens, May 2026) on B200 (`sm_100a`)."""

    def __init__(self, weights: dict[str, Any], hf_config: dict[str, Any], cache_dir: Path,
                 max_ctx: int = 16384, cluster_size: int = 1) -> None:
        cc = torch.cuda.get_device_capability(0)
        if cc != (10, 0):
            raise RuntimeError(
                f"Hazy v2 (MegaKittens) baseline adapter targets sm_100a (B200) only; found sm_{cc[0]}{cc[1]}."
            )
        self.max_ctx = int(max_ctx)
        self.cluster_size = int(cluster_size)
        root = _ensure_hazy_v2_cloned(cache_dir)

        # Avoid MegaKittens's strict toolkit==driver minor version.json mismatch when running
        # CUDA 12.8 container headers against R620 (CUDA 13.5) host driver.
        cuda_shim = Path("/tmp/megakittens_cuda_home")
        if not (cuda_shim / "include").exists():
            cuda_shim.mkdir(parents=True, exist_ok=True)
            for base in ("/usr/local/cuda", "/usr/cuda"):
                if (Path(base) / "include" / "cuda_bf16.h").exists():
                    (cuda_shim / "include").symlink_to(Path(base) / "include")
                    break
        os.environ["CUDA_HOME"] = str(cuda_shim)

        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        import megakittens
        from megakittens.jit import nvrtc_jit
        from megakittens.jit.cuda_utils import initialize_cuda_context

        initialize_cuda_context()
        nvrtc_jit.CUBIN_CACHE_DIR = cache_dir / "megakittens_cubin"

        # Intercept compiled cubin to count exact sm_100a SASS instructions
        self.sass_insns: int | None = None
        orig_compile = nvrtc_jit.compile_source_to_cubin

        def _counting_compile(*a, **kw):
            cubin, names = orig_compile(*a, **kw)
            tmp_cubin = Path("/tmp/hazy_v2_sm100a.cubin")
            tmp_cubin.write_bytes(cubin)
            self.sass_insns = count_cubin_sass_insns(tmp_cubin)
            print(f"[hazy_v2] cubin={len(cubin)} B sm_100a_sass_insns={self.sass_insns}",
                  file=sys.stderr, flush=True)
            return cubin, names

        import megakittens.dispatcher as mk_disp
        mk_disp.compile_source_to_cubin = _counting_compile

        spec = importlib.util.spec_from_file_location(
            "hazy_v2_compiled_decode", root / "examples" / "llama1b" / "compiled_decode.py"
        )
        cd = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cd)

        from transformers import LlamaConfig
        cfg = LlamaConfig.from_dict(hf_config) if isinstance(hf_config, dict) else hf_config

        self.embed = weights["lm_head"].to("cuda", dtype=torch.bfloat16).contiguous()
        qkv_l, o_l, an_l, mn_l, u_l, g_l, d_l = [], [], [], [], [], [], []
        for lyr in weights["layers"]:
            wq_i = _interleave_rows(lyr["wq"].to("cuda", dtype=torch.bfloat16), Q_HEADS)
            wk_i = _interleave_rows(lyr["wk"].to("cuda", dtype=torch.bfloat16), KV_HEADS)
            wv = lyr["wv"].to("cuda", dtype=torch.bfloat16).contiguous()
            qkv_l.append(torch.cat([wq_i, wk_i, wv], dim=0))
            o_l.append(lyr["wo"].to("cuda", dtype=torch.bfloat16))
            an_l.append(lyr["norm_in"].to("cuda", dtype=torch.bfloat16))
            mn_l.append(lyr["norm_post"].to("cuda", dtype=torch.bfloat16))
            u_l.append(lyr["wup"].to("cuda", dtype=torch.bfloat16))
            g_l.append(lyr["wgate"].to("cuda", dtype=torch.bfloat16))
            d_l.append(lyr["wdown"].to("cuda", dtype=torch.bfloat16))

        self.hidden_states = torch.zeros(2048, dtype=torch.bfloat16, device="cuda")
        self.k_cache = torch.zeros((N_LAYERS, self.max_ctx, KV_HEADS, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
        self.v_cache = torch.zeros((N_LAYERS, self.max_ctx, KV_HEADS, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
        rope_cos, rope_sin = cd._make_rope_table(cfg, self.max_ctx, "cuda")
        self.pos_id = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.attn_scale = torch.tensor([0.125], dtype=torch.float32, device="cuda")
        self.rms_eps = torch.tensor([RMS_EPS], dtype=torch.float32, device="cuda")

        self.args = (
            self.hidden_states,
            torch.stack(qkv_l).contiguous(),
            torch.stack(o_l).contiguous(),
            torch.stack(an_l).contiguous(),
            torch.stack(mn_l).contiguous(),
            torch.stack(u_l).contiguous(),
            torch.stack(g_l).contiguous(),
            torch.stack(d_l).contiguous(),
            weights["norm_final"].to("cuda", dtype=torch.bfloat16).contiguous(),
            self.embed,
            self.k_cache,
            self.v_cache,
            rope_cos.contiguous(),
            rope_sin.contiguous(),
            self.pos_id,
            self.attn_scale,
            self.rms_eps,
        )
        self.compiled = megakittens.compile(
            cd.decode, cluster_size=self.cluster_size, use_jit_cache=True, verbose=False
        )
        # Trigger compilation once now so sass_insns is populated
        self.pos_id.fill_(0)
        self._last_logits = self.compiled(*self.args)
        torch.cuda.synchronize()

        _, glue = _load_vendored()
        self._glue = glue
        self._argmax_scratch = glue.prepare_argmax(self._last_logits)
        self._graphs: dict[tuple[int, int], tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    @torch.inference_mode()
    def seed_prefix_kv(self, prefill_k: torch.Tensor, prefill_v: torch.Tensor) -> None:
        seq_len = int(prefill_k.shape[1])
        pk = (
            prefill_k.to("cuda", dtype=torch.bfloat16)
            .reshape(N_LAYERS, seq_len, KV_HEADS, 2, HEAD_DIM // 2)
            .transpose(-1, -2)
            .reshape(N_LAYERS, seq_len, KV_HEADS, HEAD_DIM)
            .contiguous()
        )
        pv = prefill_v.to("cuda", dtype=torch.bfloat16).contiguous()
        self.k_cache[:, :seq_len].copy_(pk)
        self.v_cache[:, :seq_len].copy_(pv)

    @torch.inference_mode()
    def decode_step_eager(self, token_id: int, pos: int) -> tuple[int, torch.Tensor]:
        tok = torch.tensor([int(token_id)], dtype=torch.long, device="cuda")
        torch.index_select(self.embed, 0, tok, out=self.hidden_states.reshape(1, -1))
        self.pos_id.fill_(int(pos))
        lg = self.compiled(*self.args).detach().float().cpu().clone()
        return int(lg.argmax().item()), lg

    @torch.inference_mode()
    def capture_sequence(self, prefix_len: int = 32, num_steps: int = 127) -> None:
        key = (int(prefix_len), int(num_steps))
        if key in self._graphs:
            return
        tok_in = torch.zeros(1, dtype=torch.long, device="cuda")
        out_tokens = torch.zeros(num_steps, dtype=torch.long, device="cuda")
        last_lg_ref: list[torch.Tensor] = [self._last_logits]

        def _run_seq() -> None:
            self.pos_id.fill_(prefix_len)
            torch.index_select(self.embed, 0, tok_in, out=self.hidden_states.reshape(1, -1))
            lg = None
            for i in range(num_steps):
                lg = self.compiled(*self.args)
                self._glue.argmax_embed_out(
                    lg, out_tokens[i], self._argmax_scratch,
                    self.embed, self.hidden_states, i < num_steps - 1,
                )
            assert lg is not None
            last_lg_ref[0] = lg

        _run_seq()
        torch.cuda.synchronize()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                _run_seq()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _run_seq()
        torch.cuda.synchronize()
        self._graphs[key] = (g, tok_in, out_tokens, last_lg_ref[0])

    @torch.inference_mode()
    def set_captured_input(self, first_token_id: int, prefix_len: int = 32, num_steps: int = 127) -> None:
        _, tok_in, _, _ = self._graphs[(int(prefix_len), int(num_steps))]
        tok_in.fill_(int(first_token_id))

    @torch.inference_mode()
    def launch_captured(self, prefix_len: int = 32, num_steps: int = 127) -> None:
        g, _, _, _ = self._graphs[(int(prefix_len), int(num_steps))]
        g.replay()

    @torch.inference_mode()
    def read_captured_outputs(self, prefix_len: int = 32, num_steps: int = 127) -> tuple[list[int], torch.Tensor]:
        _, _, out_tokens, last_lg = self._graphs[(int(prefix_len), int(num_steps))]
        torch.cuda.synchronize()
        return [int(x) for x in out_tokens.cpu().tolist()], last_lg.detach().float().cpu().clone()

    def close(self) -> None:
        self._graphs.clear()
        del self.compiled, self.args, self.k_cache, self.v_cache, self.embed
        torch.cuda.empty_cache()
