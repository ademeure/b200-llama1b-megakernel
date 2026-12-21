#!/usr/bin/env python3
"""RESULTS.md-comparable paired benchmark & FP64 numerical fidelity suite for GPT-2 (124M & XL 1.5B) on 1x B200.

Matches msaroufim/megakernels-vs-cuda-graphs (llama/docs/RESULTS.md):
  - Workload: Batch 1, 32 input tokens, 128 outputs (first from HF fixture, 127 dependent decode steps timed),
    KV capacity 1,024 (GPT-2 learned wpe max_ctx).
  - Shared HF BF16 prefix KV, initial token, argmax selection, and tied embedding across all arms.
  - Balanced interleaved ordering across arms, configurable warmups (default 5) and timed sequences (default 10)
    across fresh subprocesses (default 3 for full study).
  - Numerical fidelity: HF FP32 eager reference calibrated against native HF BF16 eager:
      1) Canonical 127-step teacher-forced KL & Abs NLL error minus native HF BF16 error
      2) Actual timed final KL & Abs NLL error minus native HF BF16 error
    Acceptance requires the paired-prompt 95% bootstrap upper bound <= 0 for every criterion.
"""

from __future__ import annotations

import argparse
import json
import math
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

from gpt2_cuda_graph import GPT2CudaGraphRunner
from gpt2_packer import (
    SPECS,
    get_spec,
    load_hf_gpt2_weights,
    load_or_pack_gpt2,
    resolve_model_dir as resolve_gpt2_dir,
)
from gpt2_runtime import GPT2124MRunner, GPT2XLRunner
from metrics import hierarchical_speedup_ci, logit_metrics, paired_error_summary
from prompts import SUITE_SHA256, get_prompts

PREFIX_LEN = 32
DECODE_STEPS = 127

_GPT2_ALIASES = {
    "gpt2": "gpt2",
    "openai-community/gpt2": "gpt2",
    "gpt2-xl": "gpt2-xl",
    "openai-community/gpt2-xl": "gpt2-xl",
}


def resolve_gpt2_spec_name(model_arg: str) -> str | None:
    """Return 'gpt2' or 'gpt2-xl' if `model_arg` identifies a GPT-2 model/checkpoint, else None."""
    key = model_arg.strip().lower().rstrip("/")
    if key in _GPT2_ALIASES:
        return _GPT2_ALIASES[key]
    p = Path(model_arg)
    cfg_path = p / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text())
            if cfg.get("model_type") == "gpt2":
                nl = int(cfg.get("n_layer", 0))
                if nl == 12:
                    return "gpt2"
                if nl == 48:
                    return "gpt2-xl"
        except Exception:
            pass
    return None


def is_gpt2_model(model_arg: str) -> bool:
    return resolve_gpt2_spec_name(model_arg) is not None


class _GPT2ArmRunner:
    """Uniform interface over `GPT2CudaGraphRunner`, `GPT2124MRunner`, and `GPT2XLRunner`."""

    def __init__(self, name: str, obj: Any, weights: dict[str, Any], n_steps: int) -> None:
        self.name = name
        self.obj = obj
        self.weights = weights
        self.n_steps = int(n_steps)
        self._kp: torch.Tensor | None = None
        self._vp: torch.Tensor | None = None
        self._cg_det_cache: tuple[int, list[int], torch.Tensor] | None = None

    def prepare_prefix(self, k_prefix: torch.Tensor, v_prefix: torch.Tensor) -> None:
        self._kp = k_prefix
        self._vp = v_prefix
        self._cg_det_cache = None

    def reset_prefix(self) -> None:
        assert self._kp is not None and self._vp is not None
        if self.name == "cuda_graph":
            self.obj.load_prefix_kv(self._kp, self._vp)
        else:
            self.obj.reset_workspace()
            self.obj.load_prefix_kv(self._kp, self._vp)

    def canonical_step(self, tok: int, pos: int) -> torch.Tensor:
        if self.name == "cuda_graph":
            if self.obj._graph is None:
                self.obj.capture()
            self.obj.tok_in.fill_(int(tok))
            self.obj.pos_idx.fill_(int(pos))
            self.obj._graph.replay()
            torch.cuda.synchronize()
            return self.obj.logits_out.detach().cpu().clone()
        self.obj.reset_workspace()
        self.obj.seed_step0(self.weights, int(tok), int(pos))
        _, lg, _ = self.obj.run(pos=int(pos), token_id=int(tok), n_steps=1, timeout_s=30.0)
        return lg

    def capture_cg_trajectory(self, first_tok: int) -> None:
        """Record exact deterministic CUDA Graph trajectory once per prompt outside timing."""
        if self.name != "cuda_graph":
            return
        self.reset_prefix()
        toks, det_lg, _ = self.obj.run_sequence_tokens(int(first_tok), PREFIX_LEN, self.n_steps)
        self._cg_det_cache = (int(first_tok), [int(t) for t in toks], det_lg)

    def timed_sequence(self, first_tok: int) -> tuple[float, list[int], torch.Tensor]:
        self.reset_prefix()
        if self.name == "cuda_graph":
            _, final_lg, total_us = self.obj.run_sequence(int(first_tok), PREFIX_LEN, self.n_steps)
            if (
                self._cg_det_cache is not None
                and self._cg_det_cache[0] == int(first_tok)
                and int(final_lg.argmax().item()) == int(self._cg_det_cache[1][-1])
            ):
                toks = self._cg_det_cache[1]
            else:
                self.reset_prefix()
                toks_raw, _, _ = self.obj.run_sequence_tokens(int(first_tok), PREFIX_LEN, self.n_steps)
                toks = [int(t) for t in toks_raw]
                self._cg_det_cache = (int(first_tok), toks, final_lg)
            return float(total_us) / float(self.n_steps), toks, final_lg
        self.obj.seed_step0(self.weights, int(first_tok), PREFIX_LEN)
        toks, final_lg, total_us = self.obj.run(
            pos=PREFIX_LEN, token_id=int(first_tok), n_steps=self.n_steps, timeout_s=30.0
        )
        return float(total_us) / float(self.n_steps), [int(t) for t in toks], final_lg

    def close(self) -> None:
        if self.name != "cuda_graph":
            self.obj.close()


def _parse_arms(spec_name: str, arms_arg: str | None) -> list[str]:
    if not arms_arg or arms_arg.strip().lower() == "auto":
        return ["cuda_graph", "bf16", "lm_f8", "f8c12"] if spec_name == "gpt2" else ["cuda_graph", "bf16", "f8c12"]
    arms = [a.strip() for a in arms_arg.split(",") if a.strip()]
    allowed = {"cuda_graph", "bf16", "f8c12", "lm_f8"}
    for a in arms:
        if a not in allowed:
            raise ValueError(f"Unknown GPT-2 arm {a!r}; expected subset of {sorted(allowed)}")
        if a == "lm_f8" and spec_name != "gpt2":
            raise ValueError("Arm 'lm_f8' is only supported for 'gpt2' (124M)")
    return arms


def run_single_process(
    args: argparse.Namespace,
    spec_name: str,
    model_dir: Path,
    prompt_items: list[dict],
    fixture_paths: dict[str, Path],
    replicate: int,
    receipt_path: Path,
) -> dict[str, Any]:
    from bench import (
        _balanced_orders,
        configure_strict_torch,
        evaluate_realized_trajectories,
        gpu_telemetry,
    )

    configure_strict_torch()
    spec = get_spec(spec_name)
    arms_names = _parse_arms(spec_name, args.arms)
    max_ctx = min(int(args.max_ctx), spec.max_ctx)
    cache_dir = Path(args.cache_dir)

    weights = load_hf_gpt2_weights(model_dir, spec)
    bf16_raw_bytes = 2 * (
        spec.n_layers * (4 * spec.hidden * spec.hidden + 2 * spec.mlp_dim * spec.hidden)
        + spec.vocab_pad * spec.hidden
    )

    tel_before = gpu_telemetry()
    runners: dict[str, _GPT2ArmRunner] = {}
    arm_meta: dict[str, Any] = {}

    if "cuda_graph" in arms_names:
        cg = GPT2CudaGraphRunner(weights)
        cg.capture()
        runners["cuda_graph"] = _GPT2ArmRunner("cuda_graph", cg, weights, args.steps)
        arm_meta["cuda_graph"] = {
            "type": "gpt2_cuda_graph_bf16",
            "raw_weight_bytes": bf16_raw_bytes,
            "bits_per_weight": 16.0,
        }

    runner_cls = GPT2124MRunner if spec_name == "gpt2" else GPT2XLRunner
    for eng in ("bf16", "lm_f8", "f8c12"):
        if eng not in arms_names:
            continue
        packed = load_or_pack_gpt2(model_dir, spec_name, eng, cache_dir=cache_dir)
        if eng == "bf16":
            assert int(packed["meta"]["raw_weight_bytes"]) == bf16_raw_bytes
        mk = runner_cls(packed, engine=eng, max_ctx=max_ctx, allow_unplaced=args.allow_unplaced)
        runners[eng] = _GPT2ArmRunner(eng, mk, weights, args.steps)
        arm_meta[eng] = {
            "cubin_sha256": mk.cubin_sha256,
            "placed": mk.placed,
            "cluster_size": int(getattr(mk, "cluster_size", mk.topo.get("cluster_size", 1))),
            "topology": mk.topo,
            "raw_weight_bytes": int(packed["meta"]["raw_weight_bytes"]),
            "bits_per_weight": float(packed["meta"]["bits_per_weight"]),
            "pack_meta": packed["meta"],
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

            # 1) Canonical 127-step teacher-forced numerical check (never overlaps timing)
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

            # 2) Warmups (untimed)
            for _ in range(args.warmup):
                for name in arms_names:
                    runners[name].timed_sequence(first_tok)

            if "cuda_graph" in runners:
                runners["cuda_graph"].capture_cg_trajectory(first_tok)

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

    # 4) Independent realized-output replay check (HF FP32 + HF BF16)
    if not args.skip_realized:
        refs = evaluate_realized_trajectories(
            model_dir, unique_trajs, num_steps=args.steps, cache_root=Path(args.fixture_dir),
        )
        for item in prompt_items:
            pid = item["id"]
            fx_tokens = tuple(torch.load(fixture_paths[pid], map_location="cpu", weights_only=False)["tokens"].tolist())
            for name in arms_names:
                kl_deltas, nll_deltas = [], []
                exact_canon = 0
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
        "schema": f"b200-{spec_name}-matched-v1",
        "process_uuid": str(uuid.uuid4()),
        "replicate": replicate,
        "suite_sha256": SUITE_SHA256,
        "model_spec": spec_name,
        "model": str(model_dir),
        "bf16_raw_bytes": bf16_raw_bytes,
        "arms": arms_names,
        "config": {
            "split": args.split,
            "steps": args.steps,
            "max_ctx": max_ctx,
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


def aggregate_receipts(receipts: list[dict[str, Any]]) -> dict[str, Any]:
    arms = receipts[0]["arms"]
    prompts = sorted(receipts[0]["prompts"].keys())
    spec_name = receipts[0]["model_spec"]
    bf16_raw_bytes = float(receipts[0]["bf16_raw_bytes"])
    arm_meta = receipts[0]["arm_meta"]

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
        eff_tbs = bf16_raw_bytes / (mean_us * 1e-6) / 1e12
        raw_bytes = float(arm_meta.get(a, {}).get("raw_weight_bytes", bf16_raw_bytes))
        raw_tbs = raw_bytes / (mean_us * 1e-6) / 1e12
        latency_summary[a] = {
            "mean_us_per_step": mean_us,
            "std_us": std_us,
            "cv_pct": 100.0 * std_us / mean_us if mean_us > 0 else 0.0,
            "tok_per_s": tok_s,
            "eq_raw_dram_tbs": eff_tbs,
            "packed_raw_tbs": raw_tbs,
        }

    speedups: dict[str, Any] = {}
    pairs = []
    if "cuda_graph" in arms:
        for cand in [a for a in arms if a in ("bf16", "lm_f8", "f8c12")]:
            pairs.append((cand, "cuda_graph"))
    if "bf16" in arms:
        for cand in [a for a in arms if a in ("lm_f8", "f8c12")]:
            pairs.append((cand, "bf16"))

    for cand, base in pairs:
        log_ratios: dict[str, list[float]] = defaultdict(list)
        for rec in receipts:
            for pid in prompts:
                c_us = rec["prompts"][pid]["mean_us"][cand]
                b_us = rec["prompts"][pid]["mean_us"][base]
                log_ratios[pid].append(math.log(b_us / c_us))
        speedups[f"{cand}_vs_{base}"] = hierarchical_speedup_ci(log_ratios)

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
        "model_spec": spec_name,
        "bf16_raw_bytes": int(bf16_raw_bytes),
        "n_processes": len(receipts),
        "n_prompts": len(prompts),
        "prompts": prompts,
        "arms": arms,
        "config": receipts[0]["config"],
        "gpu": receipts[0]["telemetry_before"],
        "arm_meta": arm_meta,
        "latency": latency_summary,
        "speedups": speedups,
        "fidelity": fidelity,
    }


def format_markdown_report(summary: dict[str, Any]) -> str:
    lines = []
    gpu = summary["gpu"]
    spec_name = summary["model_spec"]
    cfg = summary["config"]
    arch = next(
        (m.get("topology", {}).get("arch") for m in summary.get("arm_meta", {}).values() if m.get("topology")),
        None,
    )
    gpu_tag = f"{gpu.get('name', 'Blackwell')} ({arch})" if arch else str(gpu.get("name", "Blackwell"))
    lines.append(
        f"## {gpu_tag} {spec_name} Paired Benchmark ({summary['n_prompts']} prompts x {summary['n_processes']} proc)"
    )
    lines.append(
        f"GPU: `{gpu.get('name', 'unknown')}` | Driver: `{gpu.get('driver', '?')}` | "
        f"Workload: Batch 1, 32 input tokens, {cfg['steps'] + 1} outputs ({cfg['steps']} timed steps), "
        f"KV capacity {cfg['max_ctx']:,}, BF16 bytes `{summary['bf16_raw_bytes']:,}`\n"
    )
    lines.append("| Arm | µs/step | tok/s | Equiv. Raw TB/s | Packed Raw TB/s | Placed / Cluster |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for a in summary["arms"]:
        lat = summary["latency"][a]
        meta = summary["arm_meta"].get(a, {})
        if a == "cuda_graph":
            place = "BF16 CUDA Graph (SDPA)"
        else:
            topo = meta.get("topology", {})
            place = (
                f"placed={meta.get('placed')} cl={meta.get('cluster_size')} "
                f"({topo.get('side0_sms', '?')}/{topo.get('side1_sms', '?')})"
            )
        lines.append(
            f"| `{a}` | {lat['mean_us_per_step']:.2f} | {lat['tok_per_s']:.1f} | "
            f"{lat['eq_raw_dram_tbs']:.3f} | {lat['packed_raw_tbs']:.3f} | {place} |"
        )

    if summary["speedups"]:
        lines.append("\n### Throughput Ratios (Hierarchical Prompt/Process Bootstrap 95% CI)\n")
        for k, sp in summary["speedups"].items():
            ci = sp["bootstrap95"]
            lines.append(
                f"- **{k}**: **{sp['geometric_mean_speedup']:.3f}x** "
                f"({sp['advantage_pct']:+.2f}%, 95% CI `[{ci[0]:.3f}x, {ci[1]:.3f}x]`)"
            )

    lines.append(
        "\n### Numerical Fidelity (Error Minus Native HF BF16 Error; Lower is Better, PASS iff 95% Upper Bound <= 0)\n"
    )
    hdr = "| Metric | " + " | ".join(f"`{a}`" for a in summary["arms"]) + " |"
    sep = "|---|" + "|".join("---:" for _ in summary["arms"]) + "|"
    lines.extend([hdr, sep])
    for label, key in [
        ("Canonical KL", "canonical_kl"),
        ("Canonical Abs NLL", "canonical_abs_nll"),
        ("Actual Timed Final KL", "actual_final_kl"),
        ("Actual Timed Final Abs NLL", "actual_final_abs_nll"),
    ]:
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


def run_gpt2_bench(args: argparse.Namespace) -> None:
    from bench import configure_strict_torch, ensure_fixtures

    spec_name = resolve_gpt2_spec_name(args.model)
    if spec_name is None:
        raise ValueError(f"Not a GPT-2 model: {args.model!r}")
    spec = SPECS[spec_name]
    arms_names = _parse_arms(spec_name, args.arms)
    args.arms = ",".join(arms_names)
    max_ctx = min(int(args.max_ctx), spec.max_ctx)

    out_dir = Path(args.out) if args.out else Path("results") / f"{spec_name}_{int(time.time())}"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = resolve_gpt2_dir(args.model if Path(args.model).is_dir() else spec.hf_id)
    prompt_items = get_prompts(args.split, limit=args.prompts)

    if args._worker_replicate is not None:
        fixture_paths = ensure_fixtures(model_dir, prompt_items, Path(args.fixture_dir), num_steps=args.steps)
        rec_path = out_dir / f"process_{args._worker_replicate}.json"
        run_single_process(args, spec_name, model_dir, prompt_items, fixture_paths, args._worker_replicate, rec_path)
        return

    configure_strict_torch()
    fixture_paths = ensure_fixtures(model_dir, prompt_items, Path(args.fixture_dir), num_steps=args.steps)
    cache_dir = Path(args.cache_dir)
    needed_packs = {a for a in arms_names if a in ("bf16", "lm_f8", "f8c12")}
    for eng in sorted(needed_packs):
        load_or_pack_gpt2(model_dir, spec_name, eng, cache_dir=cache_dir)

    receipts = []
    if args.processes == 1:
        receipts.append(
            run_single_process(args, spec_name, model_dir, prompt_items, fixture_paths, 0, out_dir / "process_0.json")
        )
    else:
        bench_py = Path(__file__).resolve().parent / "bench.py"
        for rep in range(args.processes):
            cmd = [
                sys.executable, str(bench_py),
                "--model", args.model,
                "--arms", args.arms,
                "--split", args.split,
                "--warmup", str(args.warmup),
                "--samples", str(args.samples),
                "--steps", str(args.steps),
                "--max-ctx", str(max_ctx),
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
