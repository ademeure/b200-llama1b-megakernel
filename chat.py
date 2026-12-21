#!/usr/bin/env python3
"""Minimalist real-token interactive LLM chat & prompt completion CLI on 1x B200 / 1x B300.

Examples:
  # Fast hardware & cubin preflight check (auto-selects sm_100a B200 or sm_103a B300)
  python chat.py --check

  # One-command 3-prompt showcase + side-by-side race against native HF BF16
  python chat.py --engine f8c12 --demo

  # Interactive multi-turn chat (Llama-3.2-1B-Instruct, ~3,800 tok/s lossless F8C12)
  python chat.py --engine f8c12

  # Live token-by-token streaming (chunk=1) + exact greedy verification vs HF BF16
  python chat.py --engine f8c12 --prompt "The moon orbits Earth because" --stream --verify

  # GPT-2 124M (>10,000 tok/s) or GPT-2 XL 1.5B (~2,175 tok/s)
  python chat.py --model gpt2 --engine f8c12 --demo
  python chat.py --model gpt2-xl --engine f8c12
"""

from __future__ import annotations

import argparse
import ctypes
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from packer import DEFAULT_MODEL, extract_hf_cache_kv, load_or_pack_weights, resolve_model_dir, split_prefix_kv_for_dies
from runtime import MegakernelEngine, _get_driver, detect_b200_topology, resolve_cubin_path

MODEL_BF16_BYTES = 2.4715e9  # Full 16L Llama-3.2-1B BF16 weights + tied LM head

ALL_CUBIN_NAMES = (
    "bf16.cubin",
    "f8c12.cubin",
    "gpt2_xl_bf16.cubin",
    "gpt2_xl_f8c12.cubin",
    "gpt2_124m_bf16.cubin",
    "gpt2_124m_lm_f8.cubin",
    "gpt2_124m_f8c12.cubin",
)

LLAMA_DEMO_PROMPTS = (
    "Explain how clouds form when warm moist air rises and cools.",
    "Write a crisp 4-line haiku-style poem about a GPU running at 7 terabytes per second.",
    "Give 3 practical tips for debugging a race condition in CUDA.",
)

GPT2_DEMO_PROMPTS = (
    "The universe is made of",
    "In 1969, humanity achieved one of its greatest milestones when",
    "The fastest way to decode a transformer on a single GPU is",
)


def _ansi(code: str, text: str) -> str:
    if sys.stdout.isatty():
        return f"\033[{code}m{text}\033[0m"
    return text


def run_preflight_check(allow_unplaced: bool = False) -> int:
    """Verify GPU arch (B200 sm_100a / B300 sm_103a), dual-die locality API, and all 7 native cubins."""
    if not torch.cuda.is_available():
        print("[FAIL] No CUDA GPU detected. Run this on a 1x NVIDIA B200 or 1x NVIDIA B300 machine.", file=sys.stderr)
        return 1
    try:
        _, placed, topo = detect_b200_topology(allow_unplaced=allow_unplaced)
    except Exception as exc:
        print(f"[FAIL] Topology check failed: {exc}", file=sys.stderr)
        return 1

    cc_maj, cc_min = int(topo["cc_major"]), int(topo["cc_minor"])
    arch = str(topo["arch"])
    gpu_name = str(topo.get("gpu_name", "unknown"))
    api = int(topo.get("driver_api", 0))
    print(f"[check] GPU       : {gpu_name} ({arch}, {topo['num_sms']} SMs)")
    print(
        f"[check] Topology  : placed={placed} method={topo['method']} "
        f"die_sms={topo['side0_sms']}/{topo['side1_sms']} cluster={topo['cluster_size']} driver_api={api}"
    )

    cu = _get_driver()
    missing = 0
    for name in ALL_CUBIN_NAMES:
        cpath = resolve_cubin_path(name, cc_maj, cc_min)
        if not cpath.is_file():
            print(f"[FAIL] Missing cubin: {cpath}", file=sys.stderr)
            missing += 1
            continue
        mod = ctypes.c_void_p()
        data = cpath.read_bytes()
        try:
            cu.check(cu.cuModuleLoadData(ctypes.byref(mod), data), f"cuModuleLoadData({cpath.name})")
            cu.cuModuleUnload(mod)
            print(f"[check] Cubin OK  : {cpath.relative_to(Path(__file__).resolve().parent)} ({len(data):,} B)")
        except Exception as exc:
            print(f"[FAIL] Cubin load failed for {cpath}: {exc}", file=sys.stderr)
            missing += 1

    if missing:
        print(f"[FAIL] {missing} cubin(s) failed to load for {arch}.", file=sys.stderr)
        return 1
    print(f"\n{_ansi('1;32', 'ALL READY')} — {gpu_name} ({arch}) verified with all 7 pure-SASS cubins!")
    return 0


@torch.inference_mode()
def prefill_hf_bf16(hf_model, input_ids: list[int]) -> tuple[int, torch.Tensor, torch.Tensor]:
    """Run one HF BF16 prefill pass -> `(first_output_token, k[L, seq, n_kv, 64], v[L, seq, n_kv, 64])`."""
    ids = torch.tensor([input_ids], dtype=torch.long, device="cuda")
    out = hf_model(input_ids=ids, use_cache=True, return_dict=True)
    first_tok = int(out.logits[0, -1].float().argmax().item())
    k, v = extract_hf_cache_kv(out.past_key_values)
    return first_tok, k, v


def _resolve_pad_token_id(tokenizer, hf_model) -> int | None:
    for cand in (getattr(tokenizer, "eos_token_id", None), getattr(hf_model.config, "eos_token_id", None)):
        if isinstance(cand, (list, tuple)) and cand:
            return int(cand[0])
        if isinstance(cand, int):
            return cand
    return None


def _collect_eos_ids(tokenizer, hf_model, extra_tokens: tuple[str, ...] = ()) -> set[int]:
    eos_ids: set[int] = set()
    for cand in (getattr(tokenizer, "eos_token_id", None), getattr(hf_model.config, "eos_token_id", None)):
        if isinstance(cand, (list, tuple)):
            eos_ids.update(int(x) for x in cand if x is not None)
        elif isinstance(cand, int):
            eos_ids.add(cand)
    for tok_str in extra_tokens:
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)
    return eos_ids


def _load_hf_friendly(model_label: str, resolve_fn, model_arg: str):
    try:
        model_dir = resolve_fn(model_arg)
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        hf_model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), dtype=torch.bfloat16, attn_implementation="eager"
        ).to("cuda").eval()
        return model_dir, tokenizer, hf_model
    except Exception as exc:
        msg = str(exc)
        if any(k in msg.lower() for k in ("gated", "401", "403", "unauthorized", "hf_token", "access")):
            raise RuntimeError(
                f"Failed to download/load {model_label} ({model_arg}): authentication required.\n"
                f"Set HF_TOKEN=<your_token> or run `huggingface-cli login`, then retry."
            ) from exc
        raise


@torch.inference_mode()
def time_hf_bf16(hf_model, input_ids: list[int], max_new_tokens: int, stop_on_eos: bool = True,
                 pad_token_id: int | None = None) -> dict:
    """Measure native HuggingFace BF16 greedy generation on the already-loaded model."""
    if max_new_tokens <= 0:
        return {"ms": 0.0, "tokens": 0, "tok_s": 0.0}
    ids = torch.tensor([input_ids], dtype=torch.long, device="cuda")
    attn = torch.ones_like(ids)
    gen_kw: dict = {
        "attention_mask": attn, "max_new_tokens": max_new_tokens, "do_sample": False,
        "temperature": None, "top_p": None, "pad_token_id": pad_token_id,
    }
    if not stop_on_eos:
        gen_kw["min_new_tokens"] = max_new_tokens
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    ev0.record()
    out = hf_model.generate(ids, **gen_kw)
    ev1.record()
    torch.cuda.synchronize()
    ms = float(ev0.elapsed_time(ev1))
    n_gen = int(out.shape[1] - ids.shape[1])
    tok_s = (n_gen * 1000.0 / ms) if ms > 0 else 0.0
    return {"ms": ms, "tokens": n_gen, "tok_s": tok_s}


def _print_hf_compare(mk_res: dict, hf_res: dict) -> None:
    mk_ms = float(mk_res["decode_ms"])
    mk_tok_s = float(mk_res["tok_s"])
    mk_n = int(mk_res["decode_steps"])
    hf_ms = float(hf_res["ms"])
    hf_tok_s = float(hf_res["tok_s"])
    if mk_n <= 0:
        print(
            f"{_ansi('1;33', '[compare]')} Megakernel: 0 decode steps (prefill token only)  vs  "
            f"HF BF16: {hf_ms:,.1f} ms ({hf_tok_s:,.1f} tok/s, {hf_res['tokens']} tok)",
            file=sys.stderr,
        )
        return
    spd = (mk_tok_s / hf_tok_s) if hf_tok_s > 0 else 0.0
    print(
        f"{_ansi('1;33', '[compare]')} Megakernel decode: {mk_ms:.1f} ms ({mk_tok_s:,.0f} tok/s, {mk_n} steps)  vs  "
        f"HF BF16: {hf_ms:,.1f} ms ({hf_tok_s:,.1f} tok/s, {hf_res['tokens']} tok)  ->  "
        f"{_ansi('1;32', f'{spd:.1f}x faster')}",
        file=sys.stderr,
    )


def generate_tokens(
    mk: MegakernelEngine,
    hf_model,
    tokenizer,
    input_ids: list[int],
    max_new_tokens: int = 128,
    chunk: int = 128,
    stop_on_eos: bool = True,
    stream_print: bool = True,
) -> dict:
    """Prefill with HF BF16, then decode with the B200/B300 persistent SASS megakernel."""
    if not input_ids:
        raise ValueError("Prompt tokenized to 0 tokens; provide a non-empty prompt.")
    if len(input_ids) >= mk.max_ctx:
        raise ValueError(f"Prompt length ({len(input_ids)}) reaches or exceeds max_ctx ({mk.max_ctx}).")
    eos_ids = _collect_eos_ids(
        tokenizer, hf_model, ("<|eot_id|>", "<|eom_id|>", "<|end_of_text|>")
    ) if stop_on_eos else set()

    t_pre0 = time.perf_counter()
    first_tok, k_pre, v_pre = prefill_hf_bf16(hf_model, input_ids)
    kv0, kv1 = split_prefix_kv_for_dies(k_pre, v_pre)
    mk.seed_prefix_kv(kv0, kv1, reset_act_state=True)
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

    generated = [first_tok]
    printed_text = ""
    if stream_print:
        printed_text = tokenizer.decode(generated, skip_special_tokens=True)
        print(printed_text, end="", flush=True)

    cur_tok = first_tok
    cur_pos = len(input_ids)
    remaining = max(0, min(max_new_tokens - 1, mk.max_ctx - cur_pos))
    decode_ms_total = 0.0
    decode_steps = 0

    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)

    if not (stop_on_eos and first_tok in eos_ids):
        while remaining > 0:
            n = min(remaining, max(1, min(chunk, 256)))
            ev_start.record()
            mk.launch(token_id=cur_tok, pos=cur_pos, num_steps=n)
            ev_end.record()
            torch.cuda.synchronize()
            decode_ms_total += float(ev_start.elapsed_time(ev_end))
            decode_steps += n

            new_toks = [int(t) for t in mk.out_tokens[:n].cpu().tolist()]
            stopped = False
            for t in new_toks:
                if stop_on_eos and t in eos_ids:
                    stopped = True
                    break
                generated.append(t)

            if stream_print:
                full = tokenizer.decode(generated, skip_special_tokens=True)
                if not (full.endswith("\ufffd") and not stopped):
                    delta = full[len(printed_text):]
                    if delta:
                        print(delta, end="", flush=True)
                    printed_text = full

            cur_tok = new_toks[-1]
            cur_pos += n
            remaining -= n
            if stopped:
                break

    if stream_print:
        print()

    us_per_tok = (decode_ms_total * 1000.0 / decode_steps) if decode_steps > 0 else 0.0
    tok_s = (1e6 / us_per_tok) if us_per_tok > 0 else 0.0
    eff_tbs = (MODEL_BF16_BYTES / (us_per_tok * 1e-6) / 1e12) if us_per_tok > 0 else 0.0
    return {
        "tokens": generated,
        "text": tokenizer.decode(generated, skip_special_tokens=True),
        "prompt_tokens": len(input_ids),
        "decode_steps": decode_steps,
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms_total,
        "us_per_tok": us_per_tok,
        "tok_s": tok_s,
        "eff_tbs": eff_tbs,
    }


@torch.inference_mode()
def verify_vs_hf(hf_model, input_ids: list[int], mk_tokens: list[int],
                 stop_on_eos: bool = True, pad_token_id: int | None = None) -> tuple[int, int]:
    """Compare greedy HF BF16 decode against `mk_tokens`; return `(matched_prefix, total)`."""
    if not mk_tokens:
        return 0, 0
    ids = torch.tensor([input_ids], dtype=torch.long, device="cuda")
    gen_kw: dict = {
        "attention_mask": torch.ones_like(ids), "max_new_tokens": len(mk_tokens), "do_sample": False,
        "temperature": None, "top_p": None, "pad_token_id": pad_token_id,
    }
    if not stop_on_eos:
        gen_kw["min_new_tokens"] = len(mk_tokens)
    out = hf_model.generate(ids, **gen_kw)
    hf_toks = [int(x) for x in out[0, len(input_ids):].tolist()]
    n = min(len(hf_toks), len(mk_tokens))
    matched = 0
    for a, b in zip(mk_tokens[:n], hf_toks[:n]):
        if a != b:
            break
        matched += 1
    return matched, n


def _as_id_list(encoded) -> list[int]:
    if hasattr(encoded, "input_ids"):
        encoded = encoded["input_ids"]
    if encoded and isinstance(encoded[0], list):
        encoded = encoded[0]
    return [int(x) for x in encoded]


@torch.inference_mode()
def generate_tokens_gpt2(
    mk,
    weights: dict,
    hf_model,
    tokenizer,
    input_ids: list[int],
    bf16_raw_bytes: float,
    max_new_tokens: int = 128,
    chunk: int = 128,
    stop_on_eos: bool = True,
    stream_print: bool = True,
) -> dict:
    """Prefill GPT-2 with HF BF16, then decode with the B200/B300 persistent SASS megakernel."""
    if not input_ids:
        raise ValueError("Prompt tokenized to 0 tokens; provide a non-empty prompt.")
    if len(input_ids) >= mk.max_ctx:
        raise ValueError(f"Prompt length ({len(input_ids)}) reaches or exceeds max_ctx ({mk.max_ctx}).")
    eos_ids = _collect_eos_ids(tokenizer, hf_model) if stop_on_eos else set()

    t_pre0 = time.perf_counter()
    first_tok, k_pre, v_pre = prefill_hf_bf16(hf_model, input_ids)
    mk.reset_workspace()
    mk.load_prefix_kv(k_pre, v_pre)
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

    generated = [first_tok]
    printed_text = ""
    if stream_print:
        printed_text = tokenizer.decode(generated, skip_special_tokens=True)
        print(printed_text, end="", flush=True)

    cur_tok = first_tok
    cur_pos = len(input_ids)
    remaining = max(0, min(max_new_tokens - 1, mk.max_ctx - cur_pos))
    decode_us_total = 0.0
    decode_steps = 0

    if not (stop_on_eos and first_tok in eos_ids):
        while remaining > 0:
            n = min(remaining, max(1, min(chunk, 256)))
            mk.seed_step0(weights, cur_tok, cur_pos)
            new_toks, _, total_us = mk.run(pos=cur_pos, token_id=cur_tok, n_steps=n, timeout_s=30.0)
            decode_us_total += float(total_us)
            decode_steps += n

            stopped = False
            for t in new_toks:
                t_i = int(t)
                if stop_on_eos and t_i in eos_ids:
                    stopped = True
                    break
                generated.append(t_i)

            if stream_print:
                full = tokenizer.decode(generated, skip_special_tokens=True)
                if not (full.endswith("\ufffd") and not stopped):
                    delta = full[len(printed_text):]
                    if delta:
                        print(delta, end="", flush=True)
                    printed_text = full

            cur_tok = int(new_toks[-1])
            cur_pos += n
            remaining -= n
            if stopped:
                break

    if stream_print:
        print()

    us_per_tok = (decode_us_total / decode_steps) if decode_steps > 0 else 0.0
    tok_s = (1e6 / us_per_tok) if us_per_tok > 0 else 0.0
    eff_tbs = (bf16_raw_bytes / (us_per_tok * 1e-6) / 1e12) if us_per_tok > 0 else 0.0
    return {
        "tokens": generated,
        "text": tokenizer.decode(generated, skip_special_tokens=True),
        "prompt_tokens": len(input_ids),
        "decode_steps": decode_steps,
        "prefill_ms": prefill_ms,
        "decode_ms": decode_us_total / 1000.0,
        "us_per_tok": us_per_tok,
        "tok_s": tok_s,
        "eff_tbs": eff_tbs,
    }


def _print_banner(model_label: str, engine: str, arch: str, topo: dict, bpw: float | None, chunk: int) -> None:
    gpu_name = topo.get("gpu_name", "Blackwell")
    bpw_str = f" | {bpw:.2f} bpw" if bpw is not None else ""
    mode_str = "stream (chunk=1)" if chunk == 1 else f"burst (chunk={chunk})"
    line = (
        f"  {model_label} [{engine}{bpw_str}] on {gpu_name} ({arch}, "
        f"{topo.get('side0_sms')}/{topo.get('side1_sms')} SMs, {mode_str})"
    )
    print(f"\n{_ansi('1;36', line)}", file=sys.stderr)
    print(
        "  Commands: /stream | /burst | /tokens <N> | /compare <prompt> | /reset | /help | /quit",
        file=sys.stderr,
    )


def _warmup_llama(mk: MegakernelEngine, hf_model, tokenizer) -> None:
    ids = tokenizer.encode("Hello world", add_special_tokens=True)
    generate_tokens(mk, hf_model, tokenizer, ids, max_new_tokens=4, chunk=4, stop_on_eos=False, stream_print=False)


def _warmup_gpt2(mk, weights: dict, hf_model, tokenizer, bf16_raw_bytes: float) -> None:
    ids = tokenizer.encode("Hello world")
    generate_tokens_gpt2(
        mk, weights, hf_model, tokenizer, ids, bf16_raw_bytes,
        max_new_tokens=4, chunk=4, stop_on_eos=False, stream_print=False,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Minimalist B200/B300 SASS Megakernel Llama-3.2-1B / GPT-2 chat & demo")
    p.add_argument("--check", action="store_true", help="Verify B200/B300 GPU, locality API, and all 7 native cubins")
    p.add_argument("--demo", action="store_true", help="Run a curated 3-prompt showcase with live HF BF16 race")
    p.add_argument("--engine", choices=["bf16", "f8c12", "lm_f8"], default="f8c12",
                   help="bf16 (16.0 bpw), f8c12 (12.02-12.25 bpw lossless), or lm_f8 (124M selective LM F8C12)")
    p.add_argument("--model", default=DEFAULT_MODEL, help="HF model ID or local checkpoint dir (Llama-3.2-1B, gpt2, gpt2-xl)")
    p.add_argument("--cache-dir", default="cache", help="Packed weight cache directory")
    p.add_argument("--max-ctx", type=int, default=16384, help="KV cache capacity (default 16384; capped to 1024 for GPT-2)")
    p.add_argument("--prompt", default=None, help="Single prompt completion (omit for interactive chat)")
    p.add_argument("--chat-template", action="store_true", help="Wrap --prompt in Llama-3.2 chat template")
    p.add_argument("--system", default="You are a concise, helpful assistant.", help="System prompt for chat mode")
    p.add_argument("--max-tokens", type=int, default=128, help="Max new tokens to generate")
    p.add_argument("--chunk", type=int, default=128,
                   help="Decode steps per kernel launch (1=token streaming, 128=max throughput)")
    p.add_argument("--stream", action="store_true", help="Shorthand for --chunk 1 (live token-by-token streaming)")
    p.add_argument("--no-eos", action="store_true", help="Do not stop on EOS/EOT tokens")
    p.add_argument("--no-warmup", action="store_true", help="Skip silent warmup before interactive/demo mode")
    p.add_argument("--verify", action="store_true", help="Compare generated tokens against greedy HF BF16")
    p.add_argument("--compare-hf", action="store_true", help="Benchmark the prompt side-by-side against native HF BF16")
    p.add_argument("--allow-unplaced", action="store_true",
                   help="Allow functional fallback on drivers without CUDA 13.4 locality API")
    args = p.parse_args()

    if args.check:
        raise SystemExit(run_preflight_check(allow_unplaced=args.allow_unplaced))

    if not torch.cuda.is_available():
        print("[FAIL] No CUDA GPU detected. Run this on a 1x NVIDIA B200 or 1x NVIDIA B300 machine.", file=sys.stderr)
        raise SystemExit(1)
    try:
        detect_b200_topology(allow_unplaced=args.allow_unplaced)
    except Exception as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        raise SystemExit(1)

    chunk = 1 if args.stream else max(1, min(int(args.chunk), 256))
    max_tokens = max(1, int(args.max_tokens))

    from bench_gpt2 import resolve_gpt2_spec_name
    gpt2_spec_name = resolve_gpt2_spec_name(args.model)
    if gpt2_spec_name is not None:
        from gpt2_packer import (
            SPECS,
            load_hf_gpt2_weights,
            load_or_pack_gpt2,
            resolve_model_dir as resolve_gpt2_dir,
        )
        from gpt2_runtime import GPT2124MRunner, GPT2XLRunner

        spec = SPECS[gpt2_spec_name]
        if args.engine == "lm_f8" and gpt2_spec_name != "gpt2":
            raise ValueError("--engine lm_f8 is only supported for gpt2 (124M)")
        max_ctx = min(int(args.max_ctx), spec.max_ctx)
        if gpt2_spec_name == "gpt2-xl" and not (64 <= max_ctx <= 1024 and max_ctx % 64 == 0):
            raise ValueError(f"GPT-2 XL --max-ctx must be a multiple of 64 in 64..1024 (got {max_ctx})")
        if max_ctx < 1:
            raise ValueError(f"--max-ctx must be positive (got {max_ctx})")
        target_arg = args.model if Path(args.model).is_dir() else spec.hf_id
        print(f"[load] model={target_arg} spec={gpt2_spec_name} engine={args.engine}", file=sys.stderr)
        model_dir, tokenizer, hf_model = _load_hf_friendly(gpt2_spec_name, resolve_gpt2_dir, target_arg)
        pad_id = _resolve_pad_token_id(tokenizer, hf_model)
        weights = load_hf_gpt2_weights(model_dir, spec)
        packed = load_or_pack_gpt2(model_dir, gpt2_spec_name, args.engine, cache_dir=Path(args.cache_dir))
        bf16_raw_bytes = float(2 * int(packed["meta"]["total_weight_elems"]))
        runner_cls = GPT2124MRunner if gpt2_spec_name == "gpt2" else GPT2XLRunner
        mk = runner_cls(packed, engine=args.engine, max_ctx=max_ctx, allow_unplaced=args.allow_unplaced)
        print(
            f"[ready] {gpt2_spec_name}/{args.engine} arch={mk.arch} cubin={mk.cubin_sha256[:12]} "
            f"placed={mk.placed} cluster={getattr(mk, 'cluster_size', 1)} bpw={packed['meta']['bits_per_weight']} "
            f"die_sms={mk.topo['side0_sms']}/{mk.topo['side1_sms']}",
            file=sys.stderr,
        )
        try:
            if not args.no_warmup and (args.demo or args.prompt is None):
                _warmup_gpt2(mk, weights, hf_model, tokenizer, bf16_raw_bytes)

            if args.demo:
                _print_banner(gpt2_spec_name, args.engine, mk.arch, mk.topo, packed["meta"]["bits_per_weight"], chunk)
                for idx, dprompt in enumerate(GPT2_DEMO_PROMPTS):
                    print(f"\n{_ansi('1;34', f'[{idx + 1}/3] Prompt>')} {dprompt}", flush=True)
                    print(f"{_ansi('1;32', 'Completion>')} {dprompt}", end="", flush=True)
                    ids = tokenizer.encode(dprompt)
                    res = generate_tokens_gpt2(
                        mk, weights, hf_model, tokenizer, ids, bf16_raw_bytes,
                        max_new_tokens=max_tokens, chunk=chunk, stop_on_eos=not args.no_eos,
                    )
                    print(
                        f"  [{res['decode_steps']} steps | {res['us_per_tok']:.2f} us/tok | "
                        f"{res['tok_s']:,.1f} tok/s | {res['eff_tbs']:.3f} TB/s eq. raw | "
                        f"prefill {res['prefill_ms']:.1f} ms]",
                        file=sys.stderr,
                    )
                    if idx == 0:
                        hf_res = time_hf_bf16(
                            hf_model, ids, max_new_tokens=max_tokens, stop_on_eos=not args.no_eos, pad_token_id=pad_id
                        )
                        _print_hf_compare(res, hf_res)
                return

            if args.prompt is not None:
                ids = tokenizer.encode(args.prompt)
                if not ids:
                    print("[error] Prompt tokenized to 0 tokens; provide a non-empty prompt.", file=sys.stderr)
                    return
                res = generate_tokens_gpt2(
                    mk, weights, hf_model, tokenizer, ids, bf16_raw_bytes,
                    max_new_tokens=max_tokens, chunk=chunk, stop_on_eos=not args.no_eos,
                )
                print(
                    f"\n[stats] {res['decode_steps']} steps | {res['us_per_tok']:.2f} us/tok | "
                    f"{res['tok_s']:,.1f} tok/s | {res['eff_tbs']:.3f} TB/s eq. raw "
                    f"(prefill {res['prefill_ms']:.1f} ms)",
                    file=sys.stderr,
                )
                if args.compare_hf:
                    _print_hf_compare(
                        res,
                        time_hf_bf16(
                            hf_model, ids, max_new_tokens=max_tokens, stop_on_eos=not args.no_eos, pad_token_id=pad_id
                        ),
                    )
                if args.verify:
                    m, n = verify_vs_hf(
                        hf_model, ids, res["tokens"], stop_on_eos=not args.no_eos, pad_token_id=pad_id
                    )
                    print(f"[verify] exact greedy prefix match vs HF BF16: {m}/{n} tokens", file=sys.stderr)
                return

            _print_banner(gpt2_spec_name, args.engine, mk.arch, mk.topo, packed["meta"]["bits_per_weight"], chunk)
            while True:
                try:
                    user_msg = input("\nPrompt> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not user_msg:
                    continue
                if user_msg in ("/quit", "/exit"):
                    break
                if user_msg == "/reset":
                    print("[info] GPT-2 runs single-turn completion (no chat history to reset).", file=sys.stderr)
                    continue
                if user_msg == "/stream":
                    chunk = 1
                    print("[mode] streaming (chunk=1)", file=sys.stderr)
                    continue
                if user_msg == "/burst":
                    chunk = 128
                    print("[mode] max-speed burst (chunk=128)", file=sys.stderr)
                    continue
                if user_msg == "/tokens" or user_msg.startswith("/tokens "):
                    parts = user_msg.split()
                    if len(parts) != 2:
                        print("[error] usage: /tokens <N>", file=sys.stderr)
                        continue
                    try:
                        max_tokens = max(1, min(int(parts[1]), max_ctx - 1))
                        print(f"[max_tokens] {max_tokens}", file=sys.stderr)
                    except ValueError:
                        print("[error] usage: /tokens <N>", file=sys.stderr)
                    continue
                if user_msg == "/help":
                    print("  /stream, /burst, /tokens <N>, /compare <prompt>, /reset, /quit", file=sys.stderr)
                    continue
                do_cmp = args.compare_hf
                if user_msg == "/compare":
                    print("[error] usage: /compare <prompt>", file=sys.stderr)
                    continue
                if user_msg.startswith("/compare "):
                    do_cmp = True
                    user_msg = user_msg[len("/compare "):].strip()
                    if not user_msg:
                        print("[error] usage: /compare <prompt>", file=sys.stderr)
                        continue
                ids = tokenizer.encode(user_msg)
                if not ids:
                    print("[error] Prompt tokenized to 0 tokens.", file=sys.stderr)
                    continue
                if len(ids) >= mk.max_ctx:
                    print(f"[error] Prompt length ({len(ids)}) >= max_ctx ({mk.max_ctx}).", file=sys.stderr)
                    continue
                print("Completion> ", end="", flush=True)
                res = generate_tokens_gpt2(
                    mk, weights, hf_model, tokenizer, ids, bf16_raw_bytes,
                    max_new_tokens=max_tokens, chunk=chunk, stop_on_eos=not args.no_eos,
                )
                print(
                    f"  [{res['decode_steps']} tok | {res['us_per_tok']:.1f} us/tok | "
                    f"{res['tok_s']:,.0f} tok/s | {res['eff_tbs']:.3f} TB/s eq. raw | "
                    f"prefill {res['prefill_ms']:.1f} ms]",
                    file=sys.stderr,
                )
                if do_cmp:
                    _print_hf_compare(
                        res,
                        time_hf_bf16(
                            hf_model, ids, max_new_tokens=max_tokens, stop_on_eos=not args.no_eos, pad_token_id=pad_id
                        ),
                    )
        finally:
            mk.close()
        return

    if args.engine == "lm_f8":
        raise ValueError("--engine lm_f8 is only supported for gpt2 (124M)")

    if args.max_ctx <= 0:
        raise ValueError(f"--max-ctx must be positive (got {args.max_ctx})")
    print(f"[load] model={args.model} engine={args.engine}", file=sys.stderr)
    model_dir, tokenizer, hf_model = _load_hf_friendly("Llama-3.2-1B", resolve_model_dir, args.model)
    pad_id = _resolve_pad_token_id(tokenizer, hf_model)

    packed = load_or_pack_weights(model_dir, args.engine, cache_dir=Path(args.cache_dir))
    mk = MegakernelEngine(args.engine, packed, max_ctx=args.max_ctx, allow_unplaced=args.allow_unplaced)
    bpw = 16.0 if args.engine == "bf16" else float(packed["meta"].get("bits_per_weight", 12.02))
    print(
        f"[ready] {args.engine} arch={mk.arch} cubin={mk.cubin_sha256[:12]} placed={mk.placed} "
        f"cluster={mk.cluster_size} die_sms={mk.topology['side0_sms']}/{mk.topology['side1_sms']}",
        file=sys.stderr,
    )

    try:
        if not args.no_warmup and (args.demo or args.prompt is None):
            _warmup_llama(mk, hf_model, tokenizer)

        if args.demo:
            _print_banner("Llama-3.2-1B", args.engine, mk.arch, mk.topology, bpw, chunk)
            for idx, dprompt in enumerate(LLAMA_DEMO_PROMPTS):
                msgs = [{"role": "system", "content": args.system}, {"role": "user", "content": dprompt}]
                ids = _as_id_list(tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True))
                print(f"\n{_ansi('1;34', f'[{idx + 1}/3] You>')} {dprompt}", flush=True)
                print(f"{_ansi('1;32', 'Assistant>')} ", end="", flush=True)
                res = generate_tokens(
                    mk, hf_model, tokenizer, ids,
                    max_new_tokens=max_tokens, chunk=chunk, stop_on_eos=not args.no_eos,
                )
                print(
                    f"  [{res['decode_steps']} steps | {res['us_per_tok']:.2f} us/tok | "
                    f"{res['tok_s']:,.1f} tok/s | {res['eff_tbs']:.2f} TB/s eq. | "
                    f"prefill {res['prefill_ms']:.1f} ms]",
                    file=sys.stderr,
                )
                if idx == 0:
                    hf_res = time_hf_bf16(
                        hf_model, ids, max_new_tokens=max_tokens, stop_on_eos=not args.no_eos, pad_token_id=pad_id
                    )
                    _print_hf_compare(res, hf_res)
            return

        if args.prompt is not None:
            if args.chat_template:
                msgs = [{"role": "system", "content": args.system}, {"role": "user", "content": args.prompt}]
                ids = _as_id_list(tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True))
            else:
                ids = tokenizer.encode(args.prompt, add_special_tokens=True)
            if not ids:
                print("[error] Prompt tokenized to 0 tokens; provide a non-empty prompt.", file=sys.stderr)
                return
            res = generate_tokens(
                mk, hf_model, tokenizer, ids,
                max_new_tokens=max_tokens, chunk=chunk, stop_on_eos=not args.no_eos,
            )
            print(
                f"\n[stats] {res['decode_steps']} steps | {res['us_per_tok']:.2f} us/tok | "
                f"{res['tok_s']:,.1f} tok/s | {res['eff_tbs']:.2f} TB/s eq. "
                f"(prefill {res['prefill_ms']:.1f} ms)",
                file=sys.stderr,
            )
            if args.compare_hf:
                _print_hf_compare(
                    res,
                    time_hf_bf16(
                        hf_model, ids, max_new_tokens=max_tokens, stop_on_eos=not args.no_eos, pad_token_id=pad_id
                    ),
                )
            if args.verify:
                m, n = verify_vs_hf(
                    hf_model, ids, res["tokens"], stop_on_eos=not args.no_eos, pad_token_id=pad_id
                )
                print(f"[verify] exact greedy prefix match vs HF BF16: {m}/{n} tokens", file=sys.stderr)
            return

        # Interactive multi-turn REPL
        history = [{"role": "system", "content": args.system}]
        _print_banner("Llama-3.2-1B", args.engine, mk.arch, mk.topology, bpw, chunk)
        while True:
            try:
                user_msg = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_msg:
                continue
            if user_msg in ("/quit", "/exit"):
                break
            if user_msg == "/reset":
                history = [{"role": "system", "content": args.system}]
                print("[chat reset]", file=sys.stderr)
                continue
            if user_msg == "/stream":
                chunk = 1
                print("[mode] streaming (chunk=1)", file=sys.stderr)
                continue
            if user_msg == "/burst":
                chunk = 128
                print("[mode] max-speed burst (chunk=128)", file=sys.stderr)
                continue
            if user_msg == "/tokens" or user_msg.startswith("/tokens "):
                parts = user_msg.split()
                if len(parts) != 2:
                    print("[error] usage: /tokens <N>", file=sys.stderr)
                    continue
                try:
                    max_tokens = max(1, min(int(parts[1]), args.max_ctx - 1))
                    print(f"[max_tokens] {max_tokens}", file=sys.stderr)
                except ValueError:
                    print("[error] usage: /tokens <N>", file=sys.stderr)
                continue
            if user_msg == "/help":
                print("  /stream, /burst, /tokens <N>, /compare <prompt>, /reset, /quit", file=sys.stderr)
                continue
            do_cmp = args.compare_hf
            if user_msg == "/compare":
                print("[error] usage: /compare <prompt>", file=sys.stderr)
                continue
            if user_msg.startswith("/compare "):
                do_cmp = True
                user_msg = user_msg[len("/compare "):].strip()
                if not user_msg:
                    print("[error] usage: /compare <prompt>", file=sys.stderr)
                    continue
            history.append({"role": "user", "content": user_msg})
            ids = _as_id_list(tokenizer.apply_chat_template(history, add_generation_prompt=True, tokenize=True))
            if len(ids) >= mk.max_ctx:
                history.pop()
                print(
                    f"[error] Conversation ({len(ids)} tok) reached max_ctx ({mk.max_ctx}); run /reset.",
                    file=sys.stderr,
                )
                continue
            print("Assistant> ", end="", flush=True)
            res = generate_tokens(
                mk, hf_model, tokenizer, ids,
                max_new_tokens=max_tokens, chunk=chunk, stop_on_eos=not args.no_eos,
            )
            history.append({"role": "assistant", "content": res["text"].strip()})
            print(
                f"  [{res['decode_steps']} tok | {res['us_per_tok']:.1f} us/tok | "
                f"{res['tok_s']:,.0f} tok/s | {res['eff_tbs']:.2f} TB/s eq. | "
                f"prefill {res['prefill_ms']:.1f} ms]",
                file=sys.stderr,
            )
            if do_cmp:
                _print_hf_compare(
                    res,
                    time_hf_bf16(
                        hf_model, ids, max_new_tokens=max_tokens, stop_on_eos=not args.no_eos, pad_token_id=pad_id
                    ),
                )
    finally:
        mk.close()


if __name__ == "__main__":
    main()
