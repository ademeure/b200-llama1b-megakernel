"""Thin adapter around the untouched `msaroufim/megakernels-vs-cuda-graphs` Graphs + PDL baseline.

Vendored verbatim in `baseline_msaroufim/` (`projection.cu`, `attention.py`, `candidate.py`,
`sequence_glue.py`, `sequence_glue_embed.py` from commit `2ff7b2f788b3fb5435328f7b7eab50d21a8de44d`):
  - Hand-tuned CUDA C++ `projection.cu` with Blackwell native `fma.rn.f32.bf16` (`-DUSE_NATIVE_BF16_FMA=1`),
    Programmatic Dependent Launch (PDL), fused RMSNorm + QKV + RoPE + KV-append, fused Up+Gate+SiLU,
    4-way Split-K Down, and FP32 output logits
  - PDL-overlapping Triton decode attention (`attention.py`)
  - Exact two-stage `argmax_embed_out` (`sequence_glue_embed.py`) captured into a 127-step CUDA Graph
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from packer import HEAD_DIM, HIDDEN, KV_HEADS, MLP_DIM, N_LAYERS, Q_HEADS, RMS_EPS

BASELINE_DIR = Path(__file__).resolve().parent / "baseline_msaroufim"


def _load_vendored():
    if str(BASELINE_DIR) not in sys.path:
        sys.path.insert(0, str(BASELINE_DIR))

    def _imp(mod_name: str, filename: str):
        if mod_name in sys.modules:
            return sys.modules[mod_name]
        spec = importlib.util.spec_from_file_location(mod_name, BASELINE_DIR / filename)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod

    cand = _imp("msaroufim_candidate", "candidate.py")
    _imp("sequence_glue", "sequence_glue.py")
    glue = _imp("sequence_glue_embed", "sequence_glue_embed.py")
    return cand, glue


def _interleave_rows(w: torch.Tensor, n_heads: int) -> torch.Tensor:
    """Permute `[n_heads * 64, K]` head-dim `[0..31, 32..63]` -> `[0, 32, 1, 33, ...]` for interleaved RoPE."""
    return (
        w.reshape(n_heads, 2, HEAD_DIM // 2, w.shape[1])
        .transpose(1, 2)
        .reshape(n_heads * HEAD_DIM, w.shape[1])
        .contiguous()
    )


class CudaGraphLlama1B:
    """Adapter running the exact `msaroufim/megakernels-vs-cuda-graphs` Graphs + PDL baseline."""

    def __init__(
        self,
        weights: dict[str, Any],
        hf_config: dict[str, Any],
        max_ctx: int = 16384,
        device: str = "cuda",
    ) -> None:
        self.device = torch.device(device)
        self.max_ctx = int(max_ctx)
        assert len(weights["layers"]) == N_LAYERS

        cand, glue = _load_vendored()
        self._cand = cand
        self._glue = glue

        embed = weights["lm_head"].to(self.device, dtype=torch.bfloat16).contiguous()
        self.embed = embed
        self.vocab = int(embed.shape[0])

        qkv_list, o_list, up_list, gate_list, down_list = [], [], [], [], []
        attn_ln_list, mlp_ln_list = [], []
        for lyr in weights["layers"]:
            wq_i = _interleave_rows(lyr["wq"].to(self.device, dtype=torch.bfloat16), Q_HEADS)
            wk_i = _interleave_rows(lyr["wk"].to(self.device, dtype=torch.bfloat16), KV_HEADS)
            wv = lyr["wv"].to(self.device, dtype=torch.bfloat16).contiguous()
            qkv_list.append(torch.cat([wq_i, wk_i, wv], dim=0).contiguous())
            o_list.append(lyr["wo"].to(self.device, dtype=torch.bfloat16).contiguous())
            up_list.append(lyr["wup"].to(self.device, dtype=torch.bfloat16).contiguous())
            gate_list.append(lyr["wgate"].to(self.device, dtype=torch.bfloat16).contiguous())
            down_list.append(lyr["wdown"].to(self.device, dtype=torch.bfloat16).contiguous())
            attn_ln_list.append(lyr["norm_in"].to(self.device, dtype=torch.bfloat16).contiguous())
            mlp_ln_list.append(lyr["norm_post"].to(self.device, dtype=torch.bfloat16).contiguous())

        g = SimpleNamespace(
            hidden_states=torch.empty((HIDDEN,), dtype=torch.bfloat16, device=self.device),
            post_ln_rope_q=torch.empty((HIDDEN,), dtype=torch.bfloat16, device=self.device),
            attn_out=torch.empty((HIDDEN,), dtype=torch.bfloat16, device=self.device),
            silu_out=torch.empty((MLP_DIM,), dtype=torch.bfloat16, device=self.device),
            logits=torch.empty((self.vocab,), dtype=torch.bfloat16, device=self.device),
            qkv_proj_weights=qkv_list,
            o_proj_weights=o_list,
            up_proj_weights=up_list,
            gate_proj_weights=gate_list,
            down_proj_weights=down_list,
            attn_ln_weights=attn_ln_list,
            mlp_ln_weights=mlp_ln_list,
            lm_head_norm_weights=weights["norm_final"].to(self.device, dtype=torch.bfloat16).contiguous(),
            lm_head_weights=embed,
            k_cache=torch.zeros((N_LAYERS, 1, self.max_ctx, KV_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=self.device),
            v_cache=torch.zeros((N_LAYERS, 1, self.max_ctx, KV_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=self.device),
            rms_norm_eps=RMS_EPS,
        )
        self.g = g

        cap = torch.cuda.get_device_capability(self.device)
        self.options = cand.CandidateOptions(
            pdl=(cap >= (9, 0)),
            attention="sdpa",
            native_bf16_fma=(cap >= (10, 0)),
        )
        self.prepared = cand.prepare(g, hf_config=hf_config, options=self.options)
        self._argmax_scratch = glue.prepare_argmax(g.logits)
        self._step_fns: dict[int, Any] = {}
        self._graphs: dict[tuple[int, int], tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _get_step(self, pos: int):
        fn = self._step_fns.get(pos)
        if fn is None:
            fn = self._cand.build(self.g, pos, self.prepared)
            self._step_fns[pos] = fn
        return fn

    @torch.inference_mode()
    def seed_prefix_kv(self, prefill_k: torch.Tensor, prefill_v: torch.Tensor) -> None:
        """Seed HF `[16, L, 8, 64]` BF16 prefix K/V (interleaving K head-dim to match RoPE)."""
        seq_len = int(prefill_k.shape[1])
        pk = (
            prefill_k.to(self.device, dtype=torch.bfloat16)
            .reshape(N_LAYERS, seq_len, KV_HEADS, 2, HEAD_DIM // 2)
            .transpose(-1, -2)
            .reshape(N_LAYERS, seq_len, KV_HEADS, HEAD_DIM)
            .contiguous()
        )
        pv = prefill_v.to(self.device, dtype=torch.bfloat16).contiguous()
        self.g.k_cache[:, 0, :seq_len].copy_(pk)
        self.g.v_cache[:, 0, :seq_len].copy_(pv)

    @torch.inference_mode()
    def decode_step_eager(self, token_id: int, pos: int) -> tuple[int, torch.Tensor]:
        """Run one decode step eagerly (for canonical teacher-forced evaluation)."""
        tok = torch.tensor([int(token_id)], dtype=torch.long, device=self.device)
        torch.index_select(self.embed, 0, tok, out=self.g.hidden_states.reshape(1, -1))
        self._get_step(int(pos))()
        logits = self._cand.output_logits(self.g, self.prepared)
        return int(logits.argmax().item()), logits.detach().cpu().clone()

    @torch.inference_mode()
    def capture_sequence(self, prefix_len: int = 32, num_steps: int = 127) -> None:
        """Capture `num_steps` dependent decode steps (with `argmax_embed_out`) into one CUDA Graph."""
        key = (int(prefix_len), int(num_steps))
        if key in self._graphs:
            return
        steps = [self._get_step(prefix_len + i) for i in range(num_steps)]
        tok_in = torch.zeros(1, dtype=torch.long, device=self.device)
        out_tokens = torch.zeros(num_steps, dtype=torch.long, device=self.device)
        out_logits = self._cand.output_logits(self.g, self.prepared)

        def _run_seq() -> None:
            torch.index_select(self.embed, 0, tok_in, out=self.g.hidden_states.reshape(1, -1))
            for i in range(num_steps):
                steps[i]()
                self._glue.argmax_embed_out(
                    out_logits, out_tokens[i], self._argmax_scratch,
                    self.embed, self.g.hidden_states, i < num_steps - 1,
                )

        # Warmup on default stream (compiles Triton attention & argmax) then private capture stream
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
        self._graphs[key] = (g, tok_in, out_tokens, out_logits)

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
        _, _, out_tokens, out_logits = self._graphs[(int(prefix_len), int(num_steps))]
        torch.cuda.synchronize()
        return [int(x) for x in out_tokens.cpu().tolist()], out_logits.detach().cpu().clone()

    def close(self) -> None:
        self._graphs.clear()
        self._step_fns.clear()
        del self.prepared, self.g, self.embed
        torch.cuda.empty_cache()
