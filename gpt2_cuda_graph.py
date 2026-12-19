"""Strong static-KV CUDA Graph BF16 baseline for GPT-2 (124M and XL 1.5B).

Follows the exact msaroufim/megakernels-vs-cuda-graphs decode contract:
  - Fixed static KV cache `[n_layers, n_head, max_ctx, head_dim]` BF16 (max_ctx=1024)
  - FP32 residual stream + exact 2-pass FP32 LayerNorm + exact `gelu_new` (tanh)
  - Captured once into a CUDA Graph; step index & input token updated in-place before replay
  - Returns logits `[vocab_raw]` (50,257) and greedy next token ID
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from gpt2_packer import GPT2Spec

SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


def gelu_new_f32(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * x * (1.0 + torch.tanh(SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)))


def gpt2_reference_step_f32(
    weights: dict[str, Any],
    token_id: int,
    pos: int,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Pure FP32 reference single decode step matching HuggingFace GPT2LMHeadModel exactly."""
    spec: GPT2Spec = weights["spec"]
    h = weights["wte"][token_id].float() + weights["wpe"][pos].float()
    scale = 1.0 / math.sqrt(spec.head_dim)
    for li, lyr in enumerate(weights["layers"]):
        x = F.layer_norm(h, (spec.hidden,), lyr["ln_1_w"].float(), lyr["ln_1_b"].float(), spec.ln_eps)
        qkv = F.linear(x, lyr["qkv_w"].float(), lyr["qkv_b"].float())
        q, k, v = qkv.split(spec.hidden, dim=0)
        q = q.view(spec.n_head, spec.head_dim)
        k_cache[li, :, pos, :] = k.view(spec.n_head, spec.head_dim)
        v_cache[li, :, pos, :] = v.view(spec.n_head, spec.head_dim)
        kk = k_cache[li, :, :pos + 1, :]
        vv = v_cache[li, :, :pos + 1, :]
        att = torch.einsum("hd,hsd->hs", q, kk) * scale
        p = torch.softmax(att, dim=-1)
        ctx = torch.einsum("hs,hsd->hd", p, vv).reshape(spec.hidden)
        h = h + F.linear(ctx, lyr["o_w"].float(), lyr["o_b"].float())

        x2 = F.layer_norm(h, (spec.hidden,), lyr["ln_2_w"].float(), lyr["ln_2_b"].float(), spec.ln_eps)
        u = F.linear(x2, lyr["fc_w"].float(), lyr["fc_b"].float())
        a = gelu_new_f32(u)
        h = h + F.linear(a, lyr["down_w"].float(), lyr["down_b"].float())

    xf = F.layer_norm(h, (spec.hidden,), weights["ln_f_w"].float(), weights["ln_f_b"].float(), spec.ln_eps)
    logits = F.linear(xf, weights["wte"][:spec.vocab_raw].float())
    return logits, int(logits.argmax().item())


class GPT2CudaGraphRunner:
    """Static-KV BF16 matmul + FP32 residual/LayerNorm/logits CUDA Graph decode runner."""

    def __init__(self, weights: dict[str, Any], device: str = "cuda"):
        self.spec: GPT2Spec = weights["spec"]
        self.device = torch.device(device)
        s = self.spec
        dev = self.device

        self.wte_bf16 = weights["wte"][:s.vocab_raw].to(dev, dtype=torch.bfloat16).contiguous()
        self.wpe_bf16 = weights["wpe"].to(dev, dtype=torch.bfloat16).contiguous()
        self.ln_f_w = weights["ln_f_w"].to(dev, dtype=torch.float32).contiguous()
        self.ln_f_b = weights["ln_f_b"].to(dev, dtype=torch.float32).contiguous()

        self.layers = []
        for lyr in weights["layers"]:
            self.layers.append({
                "ln_1_w": lyr["ln_1_w"].to(dev, dtype=torch.float32).contiguous(),
                "ln_1_b": lyr["ln_1_b"].to(dev, dtype=torch.float32).contiguous(),
                "qkv_w": lyr["qkv_w"].to(dev, dtype=torch.bfloat16).contiguous(),
                "qkv_b": lyr["qkv_b"].to(dev, dtype=torch.float32).contiguous(),
                "o_w": lyr["o_w"].to(dev, dtype=torch.bfloat16).contiguous(),
                "o_b": lyr["o_b"].to(dev, dtype=torch.float32).contiguous(),
                "ln_2_w": lyr["ln_2_w"].to(dev, dtype=torch.float32).contiguous(),
                "ln_2_b": lyr["ln_2_b"].to(dev, dtype=torch.float32).contiguous(),
                "fc_w": lyr["fc_w"].to(dev, dtype=torch.bfloat16).contiguous(),
                "fc_b": lyr["fc_b"].to(dev, dtype=torch.float32).contiguous(),
                "down_w": lyr["down_w"].to(dev, dtype=torch.bfloat16).contiguous(),
                "down_b": lyr["down_b"].to(dev, dtype=torch.float32).contiguous(),
            })

        self.k_cache = torch.zeros((s.n_layers, 1, s.n_head, s.max_ctx, s.head_dim), device=dev, dtype=torch.bfloat16)
        self.v_cache = torch.zeros_like(self.k_cache)
        self.pos_idx = torch.zeros((1,), device=dev, dtype=torch.int64)
        self.tok_in = torch.zeros((1,), device=dev, dtype=torch.int64)
        self.logits_out = torch.empty((s.vocab_raw,), device=dev, dtype=torch.float32)
        self.tok_out = torch.empty((1,), device=dev, dtype=torch.int64)
        self.pos_grid = torch.arange(s.max_ctx, device=dev, dtype=torch.int64)[None, None, :]
        self._graph: torch.cuda.CUDAGraph | None = None
        self._scale = 1.0 / math.sqrt(s.head_dim)

    def _forward_step(self) -> None:
        s = self.spec
        h = (self.wte_bf16.index_select(0, self.tok_in) + self.wpe_bf16.index_select(0, self.pos_idx)).float()
        mask = self.pos_grid <= self.pos_idx.view(1, 1, 1)
        idx = self.pos_idx.view(1, 1, 1, 1).expand(1, s.n_head, 1, s.head_dim)
        for li, lyr in enumerate(self.layers):
            x = F.layer_norm(h, (s.hidden,), lyr["ln_1_w"], lyr["ln_1_b"], s.ln_eps).to(torch.bfloat16)
            qkv = F.linear(x, lyr["qkv_w"]).float() + lyr["qkv_b"]
            q, k, v = qkv.split(s.hidden, dim=-1)
            q = q.view(1, s.n_head, 1, s.head_dim).to(torch.bfloat16)
            k = k.view(1, s.n_head, 1, s.head_dim).to(torch.bfloat16)
            v = v.view(1, s.n_head, 1, s.head_dim).to(torch.bfloat16)
            self.k_cache[li].scatter_(2, idx, k)
            self.v_cache[li].scatter_(2, idx, v)
            ctx = F.scaled_dot_product_attention(
                q, self.k_cache[li], self.v_cache[li], attn_mask=mask, scale=self._scale
            ).reshape(1, s.hidden)
            h = h + F.linear(ctx, lyr["o_w"]).float() + lyr["o_b"]

            x2 = F.layer_norm(h, (s.hidden,), lyr["ln_2_w"], lyr["ln_2_b"], s.ln_eps).to(torch.bfloat16)
            u = F.linear(x2, lyr["fc_w"]).float() + lyr["fc_b"]
            a = gelu_new_f32(u).to(torch.bfloat16)
            h = h + F.linear(a, lyr["down_w"]).float() + lyr["down_b"]

        xf = F.layer_norm(h, (s.hidden,), self.ln_f_w, self.ln_f_b, s.ln_eps).to(torch.bfloat16)
        logits = F.linear(xf, self.wte_bf16).float().squeeze(0)
        self.logits_out.copy_(logits)
        self.tok_out.copy_(logits.argmax(dim=-1, keepdim=True))
        self.tok_in.copy_(self.tok_out)
        self.pos_idx.add_(1)

    def load_prefix_kv(self, k_prefix: torch.Tensor, v_prefix: torch.Tensor) -> None:
        """Load `[n_layers, seq_len, n_head, head_dim]` BF16 prefix KV into static cache."""
        seq_len = int(k_prefix.shape[1])
        self.k_cache[:, 0, :, :seq_len, :].copy_(k_prefix.permute(0, 2, 1, 3).to(self.device, torch.bfloat16))
        self.v_cache[:, 0, :, :seq_len, :].copy_(v_prefix.permute(0, 2, 1, 3).to(self.device, torch.bfloat16))

    def capture(self) -> None:
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._forward_step()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._forward_step()

    def run_sequence(self, init_tok: int, start_pos: int, n_steps: int) -> tuple[list[int], torch.Tensor, float]:
        """Run `n_steps` dependent decode steps inside a single CUDA-Event window."""
        if self._graph is None:
            self.capture()
        self.tok_in.fill_(int(init_tok))
        self.pos_idx.fill_(int(start_pos))
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(n_steps):
            self._graph.replay()
        e1.record()
        torch.cuda.synchronize(self.device)
        total_us = float(e0.elapsed_time(e1) * 1000.0)
        return [], self.logits_out.detach().cpu().clone(), total_us

    def run_sequence_tokens(self, init_tok: int, start_pos: int, n_steps: int) -> tuple[list[int], torch.Tensor, float]:
        """Same as `run_sequence`, also recording every decoded token ID (slightly slower)."""
        if self._graph is None:
            self.capture()
        self.tok_in.fill_(int(init_tok))
        self.pos_idx.fill_(int(start_pos))
        toks_buf = torch.empty((n_steps,), device=self.device, dtype=torch.int64)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for s in range(n_steps):
            self._graph.replay()
            toks_buf[s].copy_(self.tok_out[0])
        e1.record()
        torch.cuda.synchronize(self.device)
        total_us = float(e0.elapsed_time(e1) * 1000.0)
        return toks_buf.cpu().tolist(), self.logits_out.detach().cpu().clone(), total_us
