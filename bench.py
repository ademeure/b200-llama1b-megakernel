#!/usr/bin/env python3
"""RESULTS.md-comparable paired benchmark & FP64 numerical fidelity suite for Llama-3.2-1B on 1x B200.

Matches msaroufim/megakernels-vs-cuda-graphs (llama/docs/RESULTS.md):
  - Workload: Batch 1, 32 input tokens (no chat template), 128 outputs (first from HF fixture,
    127 dependent decode steps timed), KV capacity 16,384, eos_stopping=False.
  - Shared HF BF16 prefix KV, initial token, argmax selection, and tied embedding across all arms.
  - Prefill, packing, compilation, and prefix resets excluded; barriers, argmax, embedding, and
    position updates timed via CUDA events over all 127 dependent decode steps.
  - Balanced interleaved AB/BA (or ABC/CBA) ordering across arms with configurable warmups (default 5)
    and timed sequences (default 10) across fresh processes (default 3 for full study).
  - Numerical fidelity: HF FP32 eager reference (allow_tf32=False, allow_bf16_reduced_precision_reduction=False)
    calibrated against native HF BF16 eager:
      1) Canonical 127-step teacher-forced KL & Abs NLL error minus native HF BF16 error
      2) Actual timed final KL & Abs NLL error (replaying realized 127-token trajectories through
         sequential HF FP32 & HF BF16 eager) minus native HF BF16 error
    Acceptance requires the paired-prompt 95% bootstrap upper bound <= 0 for every criterion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from metrics import hierarchical_speedup_ci, logit_metrics, paired_error_summary
from packer import (
    DEFAULT_MODEL,
    extract_hf_cache_kv,
    load_hf_weights,
    load_or_pack_weights,
    model_fingerprint,
    resolve_model_dir,
    split_prefix_kv_for_dies,
)
from prompts import SUITE_SHA256, get_prompts, tokenize_prompt_32
from runtime import MegakernelEngine

PREFIX_LEN = 32
DECODE_STEPS = 127
MODEL_BF16_BYTES = 2.4715e9
F8C12_RAW_BYTES = 1.8576e9  # ~12.02 bpw bodies + metadata + escapes


def configure_strict_torch() -> None:
    """Match RESULTS.md reference precision settings (no TF32, no reduced BF16 reduction)."""
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cudnn.benchmark = False


def gpu_telemetry() -> dict[str, str]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=uuid,name,driver_version,clocks.sm,clocks.mem,power.draw,temperature.gpu",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
        parts = [x.strip() for x in out.splitlines()[0].split(",")]
        keys = ["uuid", "name", "driver", "sm_clock", "mem_clock", "power", "temp"]
        return dict(zip(keys, parts))
    except Exception:
        props = torch.cuda.get_device_properties(0)
        return {"name": props.name, "uuid": str(getattr(props, "uuid", "unknown"))}


@torch.inference_mode()
def hf_sequential_rollout(
    model,
    prompt_ids: list[int],
    num_steps: int = DECODE_STEPS,
    forced_tokens: list[int] | None = None,
    retain_all_logits: bool = True,
    retain_prefill_kv: bool = False,
) -> dict[str, Any]:
    """True sequential HF eager decode matching msaroufim/generate.py (no autocast, eager attn)."""
    device = next(model.parameters()).device
    plen = len(prompt_ids)
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.autocast("cuda", enabled=False):
        out = model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            position_ids=torch.arange(plen, device=device)[None, :],
            use_cache=True,
            return_dict=True,
        )
        prefill_logits = out.logits[0, -1].detach().float().cpu().clone()
        first = int(prefill_logits.argmax().item()) if forced_tokens is None else int(forced_tokens[0])
        tokens = [first]
        cache = out.past_key_values
        prefill_kv = None
        if retain_prefill_kv:
            k, v = extract_hf_cache_kv(cache)
            prefill_kv = (k.to(torch.bfloat16).cpu().clone(), v.to(torch.bfloat16).cpu().clone())

        logits_list = []
        last_logits = None
        for step in range(num_steps):
            pos = plen + step
            inp = torch.tensor([[tokens[-1]]], dtype=torch.long, device=device)
            out = model(
                input_ids=inp,
                attention_mask=torch.ones((1, pos + 1), dtype=torch.long, device=device),
                position_ids=torch.tensor([[pos]], dtype=torch.long, device=device),
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
            )
            cache = out.past_key_values
            lg = out.logits[0, -1].detach().float().cpu().clone()
            last_logits = lg
            if retain_all_logits:
                logits_list.append(lg)
            nxt = int(lg.argmax().item()) if forced_tokens is None else int(forced_tokens[step + 1])
            tokens.append(nxt)

    res: dict[str, Any] = {
        "tokens": torch.tensor(tokens, dtype=torch.long),
        "prefill_logits": prefill_logits,
        "final_logits": last_logits,
    }
    if retain_all_logits:
        res["logits"] = torch.stack(logits_list, dim=0)  # [num_steps, vocab] FP32
    if prefill_kv is not None:
        res["prefill_k"], res["prefill_v"] = prefill_kv
    return res


def ensure_fixtures(
    model_dir: Path,
    prompt_items: list[dict],
    fixture_root: Path,
    num_steps: int = DECODE_STEPS,
) -> dict[str, Path]:
    """Generate (or reuse cached) independent HF FP32 + HF BF16 fixtures for each prompt."""
    fp = model_fingerprint(model_dir)
    out_dir = fixture_root / f"{fp}_s{num_steps}"
    out_dir.mkdir(parents=True, exist_ok=True)

    missing = [p for p in prompt_items if not (out_dir / p["id"] / "fixture.pt").exists()]
    if missing:
        print(f"[fixtures] generating {len(missing)} HF FP32/BF16 fixtures in {out_dir} ...", file=sys.stderr, flush=True)
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        fp32_model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), dtype=torch.float32, attn_implementation="eager"
        ).to("cuda").eval()
        bf16_model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), dtype=torch.bfloat16, attn_implementation="eager"
        ).to("cuda").eval()
        fp32_model.requires_grad_(False)
        bf16_model.requires_grad_(False)

        for item in missing:
            t0 = time.perf_counter()
            pid = item["id"]
            prompt_ids = tokenize_prompt_32(tokenizer, item["text"])
            canon = hf_sequential_rollout(fp32_model, prompt_ids, num_steps=num_steps, retain_all_logits=True)
            canon_toks = canon["tokens"].tolist()
            forced = hf_sequential_rollout(
                bf16_model, prompt_ids, num_steps=num_steps, forced_tokens=canon_toks,
                retain_all_logits=True, retain_prefill_kv=True,
            )
            native = hf_sequential_rollout(bf16_model, prompt_ids, num_steps=num_steps, retain_all_logits=False)
            bf16_cal = [
                logit_metrics(canon["logits"][i].numpy(), forced["logits"][i].numpy(), canon_toks[i + 1])
                for i in range(num_steps)
            ]
            pdir = out_dir / pid
            pdir.mkdir(parents=True, exist_ok=True)
            payload = {
                "prompt_id": pid,
                "prompt_text": item["text"],
                "prompt_ids": torch.tensor(prompt_ids, dtype=torch.long),
                "tokens": canon["tokens"],
                "bf16_own_tokens": native["tokens"],
                "fp32_logits": canon["logits"],
                "bf16_logits": forced["logits"],
                "prefill_bf16_k": forced["prefill_k"],
                "prefill_bf16_v": forced["prefill_v"],
                "bf16_calibration": bf16_cal,
            }
            tmp = pdir / "fixture.pt.tmp"
            torch.save(payload, tmp)
            tmp.replace(pdir / "fixture.pt")
            exact = canon_toks == native["tokens"].tolist()
            print(
                f"  [fixture] {pid}: {time.perf_counter() - t0:.1f}s | "
                f"bf16_kl_mean={statistics.fmean(r['kl'] for r in bf16_cal):.6f} | "
                f"bf16_exact_fp32={exact}",
                file=sys.stderr,
                flush=True,
            )

        del fp32_model, bf16_model
        torch.cuda.empty_cache()

    return {p["id"]: (out_dir / p["id"] / "fixture.pt") for p in prompt_items}


# ---------------------------------------------------------------------------
# Unified Arm Interface
# ---------------------------------------------------------------------------

class _ArmRunner:
    def __init__(self, name: str, engine_obj: Any, num_steps: int) -> None:
        self.name = name
        self.obj = engine_obj
        self.num_steps = num_steps
        self._is_mk = name in ("bf16", "f8c12")
        self._kv_cache: tuple[Any, Any] | None = None

    def prepare_prefix(self, prefill_k: torch.Tensor, prefill_v: torch.Tensor) -> None:
        if not self._is_mk:
            self._kv_cache = (prefill_k, prefill_v)
            self.obj.capture_sequence(prefix_len=PREFIX_LEN, num_steps=self.num_steps)
        else:
            self._kv_cache = split_prefix_kv_for_dies(prefill_k, prefill_v)

    def reset_prefix(self) -> None:
        assert self._kv_cache is not None
        if not self._is_mk:
            self.obj.seed_prefix_kv(self._kv_cache[0], self._kv_cache[1])
        else:
            self.obj.seed_prefix_kv(self._kv_cache[0], self._kv_cache[1], reset_act_state=True)
        torch.cuda.synchronize()

    def canonical_step(self, token_id: int, pos: int) -> torch.Tensor:
        if not self._is_mk:
            _, lg = self.obj.decode_step_eager(token_id, pos)
            return lg
        _, lg = self.obj.decode(token_id, pos, num_steps=1)
        return lg

    def timed_sequence(self, first_token_id: int) -> tuple[float, list[int], torch.Tensor]:
        """Reset prefix (untimed), time `num_steps` dependent decode steps, return `(us_per_step, out_toks, final_logits)`."""
        self.reset_prefix()
        if not self._is_mk:
            self.obj.set_captured_input(first_token_id, prefix_len=PREFIX_LEN, num_steps=self.num_steps)
            torch.cuda.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        if not self._is_mk:
            self.obj.launch_captured(prefix_len=PREFIX_LEN, num_steps=self.num_steps)
        else:
            self.obj.launch(token_id=first_token_id, pos=PREFIX_LEN, num_steps=self.num_steps)
        ev1.record()
        torch.cuda.synchronize()
        us_per_step = float(ev0.elapsed_time(ev1)) * 1000.0 / self.num_steps
        if not self._is_mk:
            out_toks, final_lg = self.obj.read_captured_outputs(prefix_len=PREFIX_LEN, num_steps=self.num_steps)
        else:
            out_toks = [int(t) for t in self.obj.out_tokens[: self.num_steps].cpu().tolist()]
            final_lg = self.obj.logits_out.detach().cpu().clone()
        return us_per_step, out_toks, final_lg

    def close(self) -> None:
        self.obj.close()


def _balanced_orders(arms: list[str], samples: int, rng: random.Random) -> list[list[str]]:
    """Build `samples` balanced execution orders (AB/BA for 2 arms, forward/reverse pairs for N arms)."""
    assert samples >= 2 and samples % 2 == 0, "--samples must be positive and even"
    orders: list[list[str]] = []
    for _ in range(samples // 2):
        perm = list(arms)
        rng.shuffle(perm)
        orders.append(perm)
        orders.append(list(reversed(perm)))
    return orders


@torch.inference_mode()
def evaluate_realized_trajectories(
    model_dir: Path,
    unique_trajs: dict[tuple[str, tuple[int, ...]], list[int]],
    num_steps: int,
    cache_root: Path | None = None,
) -> dict[tuple[str, tuple[int, ...]], tuple[torch.Tensor, torch.Tensor]]:
    """Replay each distinct realized trajectory through sequential HF FP32 & HF BF16 eager."""
    if not unique_trajs:
        return {}
    refs: dict[tuple[str, tuple[int, ...]], tuple[torch.Tensor, torch.Tensor]] = {}
    missing: dict[tuple[str, tuple[int, ...]], list[int]] = {}
    cdir = (cache_root / f"realized_{model_fingerprint(model_dir)}_s{num_steps}") if cache_root else None
    if cdir is not None:
        cdir.mkdir(parents=True, exist_ok=True)
    for key, prompt_ids in unique_trajs.items():
        pid, hist = key
        tag = hashlib.sha256(f"{pid}:{list(hist)}".encode()).hexdigest()[:16]
        cpath = (cdir / f"{pid}_{tag}.pt") if cdir is not None else None
        if cpath is not None and cpath.exists():
            saved = torch.load(cpath, map_location="cpu", weights_only=True)
            refs[key] = (saved["fp32"], saved["bf16"])
        else:
            missing[key] = prompt_ids
    if not missing:
        print(f"[realized] loaded {len(refs)} cached HF FP32/BF16 trajectory replay(s)", file=sys.stderr, flush=True)
        return refs

    print(f"[realized] replaying {len(missing)} new trajectory(ies) ({len(refs)} cached) in HF FP32 + BF16 ...",
          file=sys.stderr, flush=True)
    fp32_m = AutoModelForCausalLM.from_pretrained(
        str(model_dir), dtype=torch.float32, attn_implementation="eager"
    ).to("cuda").eval()
    bf16_m = AutoModelForCausalLM.from_pretrained(
        str(model_dir), dtype=torch.bfloat16, attn_implementation="eager"
    ).to("cuda").eval()
    fp32_m.requires_grad_(False)
    bf16_m.requires_grad_(False)

    for (pid, hist), prompt_ids in missing.items():
        r32 = hf_sequential_rollout(
            fp32_m, prompt_ids, num_steps=num_steps, forced_tokens=list(hist), retain_all_logits=False
        )
        r16 = hf_sequential_rollout(
            bf16_m, prompt_ids, num_steps=num_steps, forced_tokens=list(hist), retain_all_logits=False
        )
        refs[(pid, hist)] = (r32["final_logits"], r16["final_logits"])
        if cdir is not None:
            tag = hashlib.sha256(f"{pid}:{list(hist)}".encode()).hexdigest()[:16]
            tmp = cdir / f"{pid}_{tag}.pt.tmp"
            torch.save({"fp32": r32["final_logits"], "bf16": r16["final_logits"]}, tmp)
            tmp.replace(cdir / f"{pid}_{tag}.pt")

    del fp32_m, bf16_m
    torch.cuda.empty_cache()
    return refs


def run_single_process(
    args: argparse.Namespace,
    model_dir: Path,
    prompt_items: list[dict],
    fixture_paths: dict[str, Path],
    replicate: int,
    receipt_path: Path,
) -> dict[str, Any]:
    """Run one fresh-process paired evaluation across all requested prompts and arms."""
    configure_strict_torch()
    arms_names = [a.strip() for a in args.arms.split(",") if a.strip()]
    cache_dir = Path(args.cache_dir)

    tel_before = gpu_telemetry()
    runners: dict[str, _ArmRunner] = {}
    arm_meta: dict[str, Any] = {}

    if "cuda_graph" in arms_names:
        from cuda_graph_baseline import CudaGraphLlama1B
        weights = load_hf_weights(model_dir)
        hf_cfg = json.loads((model_dir / "config.json").read_text())
        cg = CudaGraphLlama1B(weights, hf_config=hf_cfg, max_ctx=args.max_ctx)
        runners["cuda_graph"] = _ArmRunner("cuda_graph", cg, args.steps)
        arm_meta["cuda_graph"] = {
            "type": "msaroufim_graphs_pdl",
            "pdl": cg.options.pdl,
            "native_bf16_fma": cg.options.native_bf16_fma,
            "attention": cg.options.attention,
        }
        del weights

    if "hazy_v1" in arms_names:
        from hazy_baselines import HazyV1Llama1B
        hv1 = HazyV1Llama1B(model_dir, cache_dir=cache_dir, max_ctx=args.max_ctx)
        runners["hazy_v1"] = _ArmRunner("hazy_v1", hv1, args.steps)
        arm_meta["hazy_v1"] = {
            "type": "hazy_v1_7309cec8_b200",
            "sass_insns": hv1.sass_insns,
        }

    if "hazy_v2" in arms_names:
        from hazy_baselines import HazyV2Llama1B
        weights = load_hf_weights(model_dir)
        hf_cfg = json.loads((model_dir / "config.json").read_text())
        hv2 = HazyV2Llama1B(weights, hf_config=hf_cfg, cache_dir=cache_dir, max_ctx=args.max_ctx)
        runners["hazy_v2"] = _ArmRunner("hazy_v2", hv2, args.steps)
        arm_meta["hazy_v2"] = {
            "type": "hazy_v2_megakittens_mk_v2_llama",
            "sass_insns": hv2.sass_insns,
            "cluster_size": hv2.cluster_size,
        }
        del weights

    for eng in ("bf16", "f8c12"):
        if eng in arms_names:
            packed = load_or_pack_weights(model_dir, eng, cache_dir=cache_dir)
            mk = MegakernelEngine(eng, packed, max_ctx=args.max_ctx, allow_unplaced=args.allow_unplaced)
            runners[eng] = _ArmRunner(eng, mk, args.steps)
            arm_meta[eng] = {
                "cubin_sha256": mk.cubin_sha256,
                "placed": mk.placed,
                "cluster_size": mk.cluster_size,
                "topology": mk.topology,
                "pack_meta": mk.meta,
            }

    prompt_results: dict[str, Any] = {}
    unique_trajs: dict[tuple[str, tuple[int, ...]], list[int]] = {}
    saved_finals: dict[tuple[str, str], list[tuple[tuple[int, ...], torch.Tensor]]] = defaultdict(list)

    try:
        for p_idx, item in enumerate(prompt_items):
            pid = item["id"]
            fx = torch.load(fixture_paths[pid], map_location="cpu", weights_only=False)
            prompt_ids = fx["prompt_ids"].tolist()
            canon_toks = fx["tokens"].tolist()
            first_tok = int(canon_toks[0])
            fp32_logits = fx["fp32_logits"]
            bf16_cal = fx["bf16_calibration"]
            bf16_kl_mean = statistics.fmean(r["kl"] for r in bf16_cal)
            bf16_nll_mean = statistics.fmean(r["abs_nll_error"] for r in bf16_cal)

            for r in runners.values():
                r.prepare_prefix(fx["prefill_bf16_k"], fx["prefill_bf16_v"])

            # 1) Canonical 127-step teacher-forced numerical check (never overlaps timing!)
            canonical_by_arm: dict[str, dict[str, Any]] = {}
            for name in arms_names:
                runner = runners[name]
                runner.reset_prefix()
                rows = []
                for step in range(args.steps):
                    lg = runner.canonical_step(canon_toks[step], PREFIX_LEN + step)
                    rows.append(logit_metrics(fp32_logits[step].numpy(), lg.numpy(), canon_toks[step + 1]))
                arm_kl = statistics.fmean(r["kl"] for r in rows)
                arm_nll = statistics.fmean(r["abs_nll_error"] for r in rows)
                canonical_by_arm[name] = {
                    "finite_rows": sum(1 for r in rows if r["finite"]),
                    "top1_agreement": sum(1 for r in rows if r["top1_agreement"]),
                    "mean_kl": arm_kl,
                    "mean_abs_nll": arm_nll,
                    "kl_minus_bf16": arm_kl - bf16_kl_mean,
                    "abs_nll_minus_bf16": arm_nll - bf16_nll_mean,
                    "max_abs_max": max(r["max_abs"] for r in rows),
                }

            # 2) Warmups (untimed, prefix reset each sequence)
            for _ in range(args.warmup):
                for name in arms_names:
                    runners[name].timed_sequence(first_tok)

            # 3) Balanced interleaved timed sequences
            rng = random.Random(args.seed + 100 * p_idx + replicate)
            orders = _balanced_orders(arms_names, args.samples, rng)
            timing_us: dict[str, list[float]] = {name: [] for name in arms_names}

            for order in orders:
                for name in order:
                    us, out_toks, final_lg = runners[name].timed_sequence(first_tok)
                    assert bool(final_lg.isfinite().all()), f"{name} produced non-finite logits on {pid}"
                    assert int(final_lg.argmax().item()) == int(out_toks[-1]), (
                        f"{name} final argmax mismatch on {pid}: {int(final_lg.argmax())} vs {out_toks[-1]}"
                    )
                    timing_us[name].append(us)
                    traj = tuple([first_tok] + out_toks)
                    unique_trajs[(pid, traj)] = prompt_ids
                    saved_finals[(pid, name)].append((traj, final_lg))

            prompt_results[pid] = {
                "canonical": canonical_by_arm,
                "bf16_calibration_mean": {"kl": bf16_kl_mean, "abs_nll": bf16_nll_mean},
                "timing_us": timing_us,
                "mean_us": {k: statistics.fmean(v) for k, v in timing_us.items()},
                "realized": {},
            }
            summary_str = " | ".join(
                f"{k}={prompt_results[pid]['mean_us'][k]:.2f}us ({1e6 / prompt_results[pid]['mean_us'][k]:.0f} tok/s)"
                for k in arms_names
            )
            print(f"  [proc {replicate}] {pid}: {summary_str}", file=sys.stderr, flush=True)
    finally:
        for r in runners.values():
            r.close()
        torch.cuda.empty_cache()

    # 4) Independent realized-output replay check (HF FP32 + HF BF16 on exact realized trajectories)
    if not args.skip_realized:
        refs = evaluate_realized_trajectories(
            model_dir, unique_trajs, num_steps=args.steps, cache_root=Path(args.fixture_dir),
        )
        for item in prompt_items:
            pid = item["id"]
            for name in arms_names:
                kl_deltas, nll_deltas = [], []
                exact_canon = 0
                fx_tokens = tuple(torch.load(fixture_paths[pid], map_location="cpu", weights_only=False)["tokens"].tolist())
                for traj, final_lg in saved_finals[(pid, name)]:
                    if traj == fx_tokens:
                        exact_canon += 1
                    fp32_lg, bf16_lg = refs[(pid, traj)]
                    tgt = int(traj[-1])
                    m_arm = logit_metrics(fp32_lg.numpy(), final_lg.numpy(), tgt)
                    m_bf16 = logit_metrics(fp32_lg.numpy(), bf16_lg.numpy(), tgt)
                    kl_deltas.append(m_arm["kl"] - m_bf16["kl"])
                    nll_deltas.append(m_arm["abs_nll_error"] - m_bf16["abs_nll_error"])
                prompt_results[pid]["realized"][name] = {
                    "observations": len(kl_deltas),
                    "distinct_trajectories": len({t for t, _ in saved_finals[(pid, name)]}),
                    "exact_fp32_trajectory_matches": exact_canon,
                    "kl_minus_bf16": statistics.fmean(kl_deltas),
                    "abs_nll_minus_bf16": statistics.fmean(nll_deltas),
                }

    tel_after = gpu_telemetry()
    receipt = {
        "schema": "b200-llama1b-matched-v1",
        "process_uuid": str(uuid.uuid4()),
        "replicate": replicate,
        "suite_sha256": SUITE_SHA256,
        "model": str(model_dir),
        "arms": arms_names,
        "config": {
            "split": args.split,
            "steps": args.steps,
            "max_ctx": args.max_ctx,
            "warmup": args.warmup,
            "samples": args.samples,
            "seed": args.seed,
            "skip_realized": args.skip_realized,
        },
        "telemetry_before": tel_before,
        "telemetry_after": tel_after,
        "arm_meta": arm_meta,
        "prompts": prompt_results,
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


# ---------------------------------------------------------------------------
# Statistical Aggregation & RESULTS.md Markdown Formatter
# ---------------------------------------------------------------------------

def aggregate_receipts(receipts: list[dict[str, Any]]) -> dict[str, Any]:
    arms = receipts[0]["arms"]
    prompts = sorted(receipts[0]["prompts"].keys())

    # Arithmetic mean of process means per arm (matching RESULTS.md)
    arm_proc_means: dict[str, list[float]] = {a: [] for a in arms}
    for rec in receipts:
        for pid in prompts:
            for a in arms:
                arm_proc_means[a].append(rec["prompts"][pid]["mean_us"][a])

    latency_summary = {}
    for a in arms:
        mean_us = statistics.fmean(arm_proc_means[a])
        std_us = statistics.stdev(arm_proc_means[a]) if len(arm_proc_means[a]) > 1 else 0.0
        tok_s = 1e6 / mean_us
        eff_tbs = MODEL_BF16_BYTES / (mean_us * 1e-6) / 1e12
        meta_a = receipts[0]["arm_meta"].get(a, {})
        pack_raw = meta_a.get("pack_meta", {}).get("raw_weight_bytes")
        raw_bytes = float(pack_raw) if pack_raw is not None else (F8C12_RAW_BYTES if a == "f8c12" else MODEL_BF16_BYTES)
        raw_tbs = raw_bytes / (mean_us * 1e-6) / 1e12
        latency_summary[a] = {
            "mean_us_per_step": mean_us,
            "std_us": std_us,
            "cv_pct": 100.0 * std_us / mean_us if mean_us > 0 else 0.0,
            "tok_per_s": tok_s,
            "eff_hbm_tbs": eff_tbs,
            "raw_hbm_tbs": raw_tbs,
        }

    # Hierarchical prompt/process geometric-mean throughput ratios
    speedups: dict[str, Any] = {}
    pairs = []
    for base in ("cuda_graph", "hazy_v1", "hazy_v2"):
        if base in arms:
            for cand in [a for a in arms if a in ("bf16", "f8c12")]:
                pairs.append((cand, base))
    if "f8c12" in arms and "bf16" in arms:
        pairs.append(("f8c12", "bf16"))

    for cand, base in pairs:
        log_ratios: dict[str, list[float]] = defaultdict(list)
        for rec in receipts:
            for pid in prompts:
                c_us = rec["prompts"][pid]["mean_us"][cand]
                b_us = rec["prompts"][pid]["mean_us"][base]
                log_ratios[pid].append(math.log(b_us / c_us))
        speedups[f"{cand}_vs_{base}"] = hierarchical_speedup_ci(log_ratios)

    # Paired-prompt numerical fidelity summaries (canonical + actual timed final)
    fidelity: dict[str, dict[str, Any]] = {}
    for a in arms:
        canon_kl: dict[str, list[float]] = defaultdict(list)
        canon_nll: dict[str, list[float]] = defaultdict(list)
        real_kl: dict[str, list[float]] = defaultdict(list)
        real_nll: dict[str, list[float]] = defaultdict(list)
        for rec in receipts:
            for pid in prompts:
                c = rec["prompts"][pid]["canonical"][a]
                canon_kl[pid].append(c["kl_minus_bf16"])
                canon_nll[pid].append(c["abs_nll_minus_bf16"])
                if a in rec["prompts"][pid].get("realized", {}):
                    rl = rec["prompts"][pid]["realized"][a]
                    real_kl[pid].append(rl["kl_minus_bf16"])
                    real_nll[pid].append(rl["abs_nll_minus_bf16"])
        entry: dict[str, Any] = {
            "canonical_kl": paired_error_summary(canon_kl),
            "canonical_abs_nll": paired_error_summary(canon_nll),
        }
        if real_kl:
            entry["actual_final_kl"] = paired_error_summary(real_kl)
            entry["actual_final_abs_nll"] = paired_error_summary(real_nll)
        fidelity[a] = entry

    return {
        "n_processes": len(receipts),
        "n_prompts": len(prompts),
        "prompts": prompts,
        "arms": arms,
        "config": receipts[0]["config"],
        "gpu": receipts[0]["telemetry_before"],
        "arm_meta": receipts[0]["arm_meta"],
        "latency": latency_summary,
        "speedups": speedups,
        "fidelity": fidelity,
    }


def format_markdown_report(summary: dict[str, Any]) -> str:
    lines = []
    gpu = summary["gpu"]
    cfg = summary.get("config", {"steps": DECODE_STEPS, "max_ctx": 16384})
    arch = next(
        (m.get("topology", {}).get("arch") for m in summary.get("arm_meta", {}).values() if m.get("topology")),
        None,
    )
    gpu_tag = f"{gpu.get('name', 'Blackwell')} ({arch})" if arch else str(gpu.get("name", "Blackwell"))
    lines.append(
        f"## {gpu_tag} Llama-3.2-1B Paired Benchmark ({summary['n_prompts']} prompts x {summary['n_processes']} proc)"
    )
    lines.append(
        f"GPU: `{gpu.get('name', 'unknown')}` | Driver: `{gpu.get('driver', '?')}` | "
        f"Workload: Batch 1, 32 input tokens, {cfg['steps'] + 1} outputs ({cfg['steps']} timed steps), "
        f"KV capacity {cfg['max_ctx']:,}\n"
    )
    lines.append("| Arm | µs/step | tok/s | Eff HBM3e TB/s | Raw HBM3e TB/s | Placed / Cluster |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for a in summary["arms"]:
        lat = summary["latency"][a]
        meta = summary["arm_meta"].get(a, {})
        if a == "cuda_graph":
            place = f"msaroufim Graphs+PDL (native_bf16_fma={meta.get('native_bf16_fma')})"
        elif a == "hazy_v1":
            place = f"Hazy v1 B200 ({meta.get('sass_insns')} SASS insns)"
        elif a == "hazy_v2":
            place = f"Hazy v2 MegaKittens ({meta.get('sass_insns')} SASS insns, cluster={meta.get('cluster_size')})"
        else:
            place = f"placed={meta.get('placed')} cluster={meta.get('cluster_size')}"
        lines.append(
            f"| `{a}` | {lat['mean_us_per_step']:.2f} | {lat['tok_per_s']:.1f} | "
            f"{lat['eff_hbm_tbs']:.2f} | {lat['raw_hbm_tbs']:.2f} | {place} |"
        )

    if summary["speedups"]:
        lines.append("\n### Throughput Ratios (Hierarchical Prompt/Process Bootstrap 95% CI)\n")
        for k, sp in summary["speedups"].items():
            ci = sp["bootstrap95"]
            lines.append(
                f"- **{k}**: **{sp['geometric_mean_speedup']:.3f}x** "
                f"({sp['advantage_pct']:+.2f}%, 95% CI `[{ci[0]:.3f}x, {ci[1]:.3f}x]`)"
            )

    lines.append("\n### Numerical Fidelity (Error Minus Native HF BF16 Error; Lower is Better, PASS iff 95% Upper Bound <= 0)\n")
    hdr = "| Metric | " + " | ".join(f"`{a}`" for a in summary["arms"]) + " |"
    sep = "|---|" + "|".join("---:" for _ in summary["arms"]) + "|"
    lines.extend([hdr, sep])
    metric_rows = [
        ("Canonical KL", "canonical_kl"),
        ("Canonical Abs NLL", "canonical_abs_nll"),
        ("Actual Timed Final KL", "actual_final_kl"),
        ("Actual Timed Final Abs NLL", "actual_final_abs_nll"),
    ]
    for label, key in metric_rows:
        if any(key in summary["fidelity"][a] for a in summary["arms"]):
            cells = []
            for a in summary["arms"]:
                r = summary["fidelity"][a].get(key)
                if not r or "mean_delta" not in r:
                    cells.append("n/a")
                else:
                    tag = "PASS" if r["accepted"] else "FAIL"
                    cells.append(f"{r['mean_delta']:+.6f} ({tag})")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="RESULTS.md-comparable B200 Llama-3.2-1B / GPT-2 benchmark & fidelity suite")
    p.add_argument("--model", default=DEFAULT_MODEL, help="HF model ID or local path (Llama-3.2-1B, gpt2, gpt2-xl)")
    p.add_argument("--arms", default="auto", help="Comma-separated arms (default: auto per model)")
    p.add_argument("--split", choices=["validation", "development", "all"], default="validation")
    p.add_argument("--prompts", type=int, default=None, help="Limit number of prompts (default: all 8 in validation)")
    p.add_argument("--processes", type=int, default=1, help="Fresh paired processes per prompt (3 matches RESULTS.md)")
    p.add_argument("--warmup", type=int, default=5, help="Warmup sequences per arm (5 matches RESULTS.md)")
    p.add_argument("--samples", type=int, default=10, help="Timed sequences per arm, even >=2 (10 matches RESULTS.md)")
    p.add_argument("--steps", type=int, default=DECODE_STEPS, help="Dependent decode steps (127 matches RESULTS.md)")
    p.add_argument("--max-ctx", type=int, default=16384, help="KV cache capacity (16384 matches RESULTS.md)")
    p.add_argument("--seed", type=int, default=314159, help="RNG seed for balanced AB/BA ordering")
    p.add_argument("--cache-dir", default="cache", help="Packed weight cache directory")
    p.add_argument("--fixture-dir", default="fixtures", help="Cached HF FP32/BF16 fixture directory")
    p.add_argument("--out", default=None, help="Output directory for immutable receipts and summary.json")
    p.add_argument("--skip-realized", action="store_true", help="Skip HF FP32/BF16 realized-trajectory replay")
    p.add_argument("--allow-unplaced", action="store_true", help="Allow unplaced fallback on driver < 13.4")
    p.add_argument("--_worker-replicate", type=int, default=None, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.samples < 2 or args.samples % 2 != 0:
        raise ValueError(f"--samples must be even and >= 2 (got {args.samples})")
    if args.steps < 1:
        raise ValueError(f"--steps must be >= 1 (got {args.steps})")
    if args.processes < 1:
        raise ValueError(f"--processes must be >= 1 (got {args.processes})")
    if args.max_ctx <= PREFIX_LEN + args.steps - 1:
        raise ValueError(f"--max-ctx ({args.max_ctx}) too small for prefix {PREFIX_LEN} + {args.steps} steps")

    from bench_gpt2 import is_gpt2_model, run_gpt2_bench
    if is_gpt2_model(args.model):
        run_gpt2_bench(args)
        return
    if args.arms.strip().lower() == "auto":
        args.arms = "cuda_graph,bf16,f8c12"

    out_dir = Path(args.out) if args.out else Path("results") / f"run_{int(time.time())}"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = resolve_model_dir(args.model)
    prompt_items = get_prompts(args.split, limit=args.prompts)

    # Worker subprocess mode
    if args._worker_replicate is not None:
        fixture_paths = ensure_fixtures(model_dir, prompt_items, Path(args.fixture_dir), num_steps=args.steps)
        rec_path = out_dir / f"process_{args._worker_replicate}.json"
        run_single_process(args, model_dir, prompt_items, fixture_paths, args._worker_replicate, rec_path)
        return

    # Ensure fixtures and packed weights once before spawning fresh processes
    configure_strict_torch()
    fixture_paths = ensure_fixtures(model_dir, prompt_items, Path(args.fixture_dir), num_steps=args.steps)
    for eng in ("bf16", "f8c12"):
        if eng in [a.strip() for a in args.arms.split(",")]:
            load_or_pack_weights(model_dir, eng, cache_dir=Path(args.cache_dir))

    receipts = []
    if args.processes == 1:
        receipts.append(run_single_process(args, model_dir, prompt_items, fixture_paths, 0, out_dir / "process_0.json"))
    else:
        for rep in range(args.processes):
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--model", str(model_dir),
                "--arms", args.arms,
                "--split", args.split,
                "--warmup", str(args.warmup),
                "--samples", str(args.samples),
                "--steps", str(args.steps),
                "--max-ctx", str(args.max_ctx),
                "--seed", str(args.seed),
                "--cache-dir", str(args.cache_dir),
                "--fixture-dir", str(args.fixture_dir),
                "--out", str(out_dir),
                "--_worker-replicate", str(rep),
            ]
            if args.prompts is not None:
                cmd.extend(["--prompts", str(args.prompts)])
            if args.skip_realized:
                cmd.append("--skip-realized")
            if args.allow_unplaced:
                cmd.append("--allow-unplaced")
            print(f"[orchestrator] launching fresh process {rep + 1}/{args.processes} ...", file=sys.stderr, flush=True)
            subprocess.check_call(cmd)
            receipts.append(json.loads((out_dir / f"process_{rep}.json").read_text()))

    summary = aggregate_receipts(receipts)
    md = format_markdown_report(summary)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "RESULTS_TABLE.md").write_text(md)
    print("\n" + md)
    print(f"[saved] {out_dir / 'summary.json'}", file=sys.stderr)


if __name__ == "__main__":
    main()
