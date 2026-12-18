"""FP64 numerical fidelity metrics and paired/hierarchical bootstrap CIs matching
msaroufim/megakernels-vs-cuda-graphs (llama/reference/metrics.py & summarize.py).

All logit metrics run in pure FP64 on CPU (independent of GPU kernels).
"""

from __future__ import annotations

import math
import random
import statistics
from typing import Mapping, Sequence

import numpy as np


def logit_metrics(reference: Sequence[float] | np.ndarray,
                  actual: Sequence[float] | np.ndarray,
                  target_id: int) -> dict:
    """FP64 logit fidelity of `actual` against FP32 HF `reference` for canonical `target_id`."""
    r = np.asarray(reference, dtype=np.float64).reshape(-1)
    a = np.asarray(actual, dtype=np.float64).reshape(-1)
    if r.shape != a.shape or r.size < 2 or not (0 <= int(target_id) < r.size):
        raise ValueError("Equal vocabulary dimensions and an in-range target_id are required")

    target_id = int(target_id)
    r_fin = bool(np.isfinite(r).all())
    a_fin = bool(np.isfinite(a).all())
    out: dict = {
        "reference_finite": r_fin,
        "actual_finite": a_fin,
        "finite": r_fin and a_fin,
        "target_id": target_id,
    }
    if not (r_fin and a_fin):
        return out

    # Top-2 indices matching heapq.nlargest tie-breaking via stable argpartition + sort
    r_top2 = np.argpartition(r, -2)[-2:]
    r_top2 = r_top2[np.argsort(-r[r_top2], kind="stable")]
    a_top2 = np.argpartition(a, -2)[-2:]
    a_top2 = a_top2[np.argsort(-a[a_top2], kind="stable")]
    r0, r1 = int(r_top2[0]), int(r_top2[1])
    a0, a1 = int(a_top2[0]), int(a_top2[1])

    rmax, amax = float(r[r0]), float(a[a0])
    r_shift = r - rmax
    a_shift = a - amax
    rz = math.log(math.fsum(np.exp(r_shift).tolist()))
    az = math.log(math.fsum(np.exp(a_shift).tolist()))
    rp = r_shift - rz
    ap = a_shift - az

    diff = r - a
    err_sq = float(np.dot(diff, diff))
    r_sq = float(np.dot(r, r))
    rc = r - float(r.mean())
    ac = a - float(a.mean())
    cdiff = rc - ac
    cerr_sq = float(np.dot(cdiff, cdiff))
    cr_sq = float(np.dot(rc, rc))

    p_ref = np.exp(rp)
    kl = float(np.sum(p_ref * (rp - ap)))
    nll_delta = float(rp[target_id] - ap[target_id])

    out.update({
        "relative_l2": math.sqrt(err_sq) / max(math.sqrt(r_sq), 1e-150),
        "centered_relative_l2": math.sqrt(cerr_sq) / max(math.sqrt(cr_sq), 1e-150),
        "max_abs": float(np.abs(diff).max()),
        "kl_reference_to_actual": kl,
        "kl": kl,
        "reference_nll": float(-rp[target_id]),
        "actual_nll": float(-ap[target_id]),
        "nll_delta": nll_delta,
        "abs_nll_error": abs(nll_delta),
        "reference_entropy": float(-np.sum(p_ref * rp)),
        "reference_top1": r0,
        "actual_top1": a0,
        "top1_agreement": r0 == a0,
        "reference_top2_margin": float(r[r0] - r[r1]),
        "actual_top2_margin": float(a[a0] - a[a1]),
        "reference_margin_for_actual_choice": float(rmax - r[a0]),
    })
    return out


def interval_95(values: Sequence[float]) -> list[float]:
    s = sorted(values)
    return [s[int(0.025 * (len(s) - 1))], s[int(0.975 * (len(s) - 1))]]


def bootstrap_prompt_mean(values: Sequence[float], seed: int = 2731, n: int = 10000) -> list[float]:
    """Paired-prompt 95% bootstrap CI matching msaroufim summarize.py (seed=2731, n=10000)."""
    vals = list(values)
    rng = random.Random(seed)
    return interval_95([statistics.mean(rng.choices(vals, k=len(vals))) for _ in range(n)])


def paired_error_summary(by_prompt: Mapping[str, Sequence[float]]) -> dict:
    """Summarize `arm_error - native_bf16_error` across prompts; passes iff upper 95% CI <= 0."""
    means = {k: statistics.mean(v) for k, v in sorted(by_prompt.items()) if v}
    if not means or not all(math.isfinite(x) for x in means.values()):
        return {"accepted": False, "reason": "Missing or nonfinite prompt deltas"}
    ci = bootstrap_prompt_mean(list(means.values()))
    return {
        "prompt_deltas": means,
        "mean_delta": statistics.mean(means.values()),
        "paired_prompt_bootstrap95": ci,
        "accepted": ci[1] <= 0.0,
    }


def hierarchical_speedup_ci(process_log_ratios: Mapping[str, Sequence[float]],
                            seed: int = 314159,
                            n: int = 10000) -> dict:
    """Hierarchical prompt/process geometric-mean throughput ratio & 95% CI
    matching msaroufim summarize.py (seed=314159, n=10000).

    `process_log_ratios[prompt_id]` contains `log(baseline_us / candidate_us)` per process.
    """
    valid = {p: list(v) for p, v in sorted(process_log_ratios.items()) if v}
    if not valid:
        return {"geometric_mean_speedup": None, "bootstrap95": None}
    prompts = sorted(valid)
    gm = math.exp(statistics.mean(statistics.mean(valid[p]) for p in prompts))
    rng = random.Random(seed)
    boot = [
        statistics.mean(
            statistics.mean(rng.choices(valid[p], k=len(valid[p])))
            for p in rng.choices(prompts, k=len(prompts))
        )
        for _ in range(n)
    ]
    ci = [math.exp(x) for x in interval_95(boot)]
    return {
        "geometric_mean_speedup": gm,
        "advantage_pct": (gm - 1.0) * 100.0,
        "bootstrap95": ci,
        "advantage_pct_ci95": [(ci[0] - 1.0) * 100.0, (ci[1] - 1.0) * 100.0],
    }
