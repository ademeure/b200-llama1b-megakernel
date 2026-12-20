#!/usr/bin/env python3
"""Minimalist real-token interactive LLM chat & prompt completion CLI on 1x NVIDIA B200.

Examples:
  # Single prompt completion (100% lossless 12.02 bpw F8C12 megakernel, full-speed decode)
  python chat.py --engine f8c12 --prompt "Explain how clouds form when warm moist air rises."

  # Interactive multi-turn chat (Llama-3.2-Instruct chat template)
  python chat.py --engine bf16

  # Token-by-token streaming (num_steps=1 per launch) + verify greedy tokens vs HF BF16
  python chat.py --engine f8c12 --prompt "The moon orbits Earth because" --chunk 1 --verify
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from packer import DEFAULT_MODEL, extract_hf_cache_kv, load_or_pack_weights, resolve_model_dir, split_prefix_kv_for_dies
from runtime import MegakernelEngine

MODEL_BF16_BYTES = 2.4715e9  # Full 16L Llama-3.2-1B BF16 weights + tied LM head


@torch.inference_mode()
def prefill_hf_bf16(hf_model, input_ids: list[int]) -> tuple[int, torch.Tensor, torch.Tensor]:
    """Run one HF BF16 prefill pass -> `(first_output_token, k[16, L, 8, 64], v[16, L, 8, 64])`."""
    ids = torch.tensor([input_ids], dtype=torch.long, device="cuda")
    out = hf_model(input_ids=ids, use_cache=True, return_dict=True)
    first_tok = int(out.logits[0, -1].float().argmax().item())
    k, v = extract_hf_cache_kv(out.past_key_values)
    return first_tok, k, v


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
    """Prefill with HF BF16, then decode with the B200 persistent SASS megakernel."""
    eos_ids = set()
    if stop_on_eos:
        if tokenizer.eos_token_id is not None:
            eos_ids.add(int(tokenizer.eos_token_id))
        for tok_str in ("<|eot_id|>", "<|end_of_text|>"):
            tid = tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0:
                eos_ids.add(tid)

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
    remaining = max(0, max_new_tokens - 1)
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
def verify_vs_hf(hf_model, input_ids: list[int], mk_tokens: list[int]) -> tuple[int, int]:
    """Compare greedy HF BF16 decode against `mk_tokens`; return `(matched_prefix, total)`."""
    ids = torch.tensor([input_ids], dtype=torch.long, device="cuda")
    out = hf_model.generate(
        ids, attention_mask=torch.ones_like(ids), max_new_tokens=len(mk_tokens), do_sample=False,
        temperature=None, top_p=None, pad_token_id=hf_model.config.eos_token_id,
    )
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
    """Prefill GPT-2 with HF BF16, then decode with the B200 persistent SASS megakernel."""
    eos_ids = set()
    if stop_on_eos and tokenizer.eos_token_id is not None:
        eos_ids.add(int(tokenizer.eos_token_id))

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
    remaining = max(0, max_new_tokens - 1)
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


def main() -> None:
    p = argparse.ArgumentParser(description="Minimalist B200 SASS Megakernel Llama-3.2-1B / GPT-2 chat & completion")
    p.add_argument("--engine", choices=["bf16", "f8c12", "lm_f8"], default="f8c12",
                   help="bf16 (16.0 bpw), f8c12 (12.02 bpw lossless), or lm_f8 (124M selective LM F8C12)")
    p.add_argument("--model", default=DEFAULT_MODEL, help="HF model ID or local checkpoint dir (Llama-3.2-1B, gpt2, gpt2-xl)")
    p.add_argument("--cache-dir", default="cache", help="Packed weight cache directory")
    p.add_argument("--max-ctx", type=int, default=16384, help="KV cache capacity (default 16384; capped to 1024 for GPT-2)")
    p.add_argument("--prompt", default=None, help="Single prompt completion (omit for interactive chat)")
    p.add_argument("--chat-template", action="store_true", help="Wrap --prompt in Llama-3.2 chat template")
    p.add_argument("--system", default="You are a concise, helpful assistant.", help="System prompt for chat mode")
    p.add_argument("--max-tokens", type=int, default=128, help="Max new tokens to generate")
    p.add_argument("--chunk", type=int, default=128,
                   help="Decode steps per kernel launch (1=token streaming, 128=max throughput)")
    p.add_argument("--no-eos", action="store_true", help="Do not stop on EOS/EOT tokens")
    p.add_argument("--verify", action="store_true", help="Compare generated tokens against greedy HF BF16")
    p.add_argument("--allow-unplaced", action="store_true",
                   help="Allow functional fallback on B200 drivers without CUDA 13.4 locality API")
    args = p.parse_args()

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
        model_dir = resolve_gpt2_dir(args.model if Path(args.model).is_dir() else spec.hf_id)
        max_ctx = min(int(args.max_ctx), spec.max_ctx)
        print(f"[load] model={model_dir} spec={gpt2_spec_name} engine={args.engine}", file=sys.stderr)
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        hf_model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), torch_dtype=torch.bfloat16, attn_implementation="eager"
        ).to("cuda").eval()
        weights = load_hf_gpt2_weights(model_dir, spec)
        cache_dir = Path(args.cache_dir)
        packed = load_or_pack_gpt2(model_dir, gpt2_spec_name, args.engine, cache_dir=cache_dir)
        bf16_raw_bytes = float(2 * int(packed["meta"]["total_weight_elems"]))
        runner_cls = GPT2124MRunner if gpt2_spec_name == "gpt2" else GPT2XLRunner
        mk = runner_cls(packed, engine=args.engine, max_ctx=max_ctx, allow_unplaced=args.allow_unplaced)
        print(
            f"[ready] {gpt2_spec_name}/{args.engine} cubin={mk.cubin_sha256[:12]} placed={mk.placed} "
            f"cluster={getattr(mk, 'cluster_size', 1)} bpw={packed['meta']['bits_per_weight']} topo={mk.topo}",
            file=sys.stderr,
        )
        try:
            if args.prompt is not None:
                ids = tokenizer.encode(args.prompt)
                res = generate_tokens_gpt2(
                    mk, weights, hf_model, tokenizer, ids, bf16_raw_bytes,
                    max_new_tokens=args.max_tokens, chunk=args.chunk, stop_on_eos=not args.no_eos,
                )
                print(
                    f"\n[stats] {res['decode_steps']} steps | {res['us_per_tok']:.2f} us/tok | "
                    f"{res['tok_s']:.1f} tok/s | {res['eff_tbs']:.3f} TB/s eq. raw "
                    f"(prefill {res['prefill_ms']:.1f} ms)",
                    file=sys.stderr,
                )
                if args.verify:
                    m, n = verify_vs_hf(hf_model, ids, res["tokens"])
                    print(f"[verify] exact greedy prefix match vs HF BF16: {m}/{n} tokens", file=sys.stderr)
                return
            print(f"Interactive {gpt2_spec_name} B200 Megakernel completion (type /quit to exit).", file=sys.stderr)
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
                ids = tokenizer.encode(user_msg)
                print("Completion> ", end="", flush=True)
                res = generate_tokens_gpt2(
                    mk, weights, hf_model, tokenizer, ids, bf16_raw_bytes,
                    max_new_tokens=args.max_tokens, chunk=args.chunk, stop_on_eos=not args.no_eos,
                )
                print(
                    f"  [{res['decode_steps']} tok | {res['us_per_tok']:.1f} us/tok | "
                    f"{res['tok_s']:.0f} tok/s | {res['eff_tbs']:.3f} TB/s eq. raw]",
                    file=sys.stderr,
                )
        finally:
            mk.close()
        return

    if args.engine == "lm_f8":
        raise ValueError("--engine lm_f8 is only supported for gpt2 (124M)")

    model_dir = resolve_model_dir(args.model)
    print(f"[load] model={model_dir} engine={args.engine}", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    hf_model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), torch_dtype=torch.bfloat16, attn_implementation="eager"
    ).to("cuda").eval()

    packed = load_or_pack_weights(model_dir, args.engine, cache_dir=Path(args.cache_dir))
    mk = MegakernelEngine(args.engine, packed, max_ctx=args.max_ctx, allow_unplaced=args.allow_unplaced)
    print(
        f"[ready] {args.engine} cubin={mk.cubin_sha256[:12]} placed={mk.placed} "
        f"cluster={mk.cluster_size} topology={mk.topology}",
        file=sys.stderr,
    )

    try:
        if args.prompt is not None:
            if args.chat_template:
                msgs = [{"role": "system", "content": args.system}, {"role": "user", "content": args.prompt}]
                ids = _as_id_list(tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True))
            else:
                ids = tokenizer.encode(args.prompt, add_special_tokens=True)
            res = generate_tokens(
                mk, hf_model, tokenizer, ids,
                max_new_tokens=args.max_tokens, chunk=args.chunk, stop_on_eos=not args.no_eos,
            )
            print(
                f"\n[stats] {res['decode_steps']} steps | {res['us_per_tok']:.2f} us/tok | "
                f"{res['tok_s']:.1f} tok/s | {res['eff_tbs']:.2f} TB/s eff "
                f"(prefill {res['prefill_ms']:.1f} ms)",
                file=sys.stderr,
            )
            if args.verify:
                m, n = verify_vs_hf(hf_model, ids, res["tokens"])
                print(f"[verify] exact greedy prefix match vs HF BF16: {m}/{n} tokens", file=sys.stderr)
            return

        # Interactive multi-turn REPL
        history = [{"role": "system", "content": args.system}]
        print("Interactive Llama-3.2-1B B200 Megakernel chat (type /reset or /quit).", file=sys.stderr)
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
            history.append({"role": "user", "content": user_msg})
            ids = _as_id_list(tokenizer.apply_chat_template(history, add_generation_prompt=True, tokenize=True))
            print("Assistant> ", end="", flush=True)
            res = generate_tokens(
                mk, hf_model, tokenizer, ids,
                max_new_tokens=args.max_tokens, chunk=args.chunk, stop_on_eos=not args.no_eos,
            )
            history.append({"role": "assistant", "content": res["text"].strip()})
            print(
                f"  [{res['decode_steps']} tok | {res['us_per_tok']:.1f} us/tok | "
                f"{res['tok_s']:.0f} tok/s | {res['eff_tbs']:.2f} TB/s eff]",
                file=sys.stderr,
            )
    finally:
        mk.close()


if __name__ == "__main__":
    main()
