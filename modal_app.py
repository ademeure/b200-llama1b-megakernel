"""One-command Modal 1x NVIDIA B200 / B300 runner for chat.py and bench.py.

Caches HuggingFace weights, packed die buffers, and FP32/BF16 fixtures in a persistent Modal Volume
so subsequent runs start in seconds.

Examples:
  # Verify GPU + native sm_100a (B200) or sm_103a (B300) cubins
  modal run modal_app.py --gpu B200 --mode check
  modal run modal_app.py --gpu B300 --mode check

  # One-command 3-prompt showcase + side-by-side HF BF16 race (~3,800 tok/s on B200)
  modal run modal_app.py --gpu B200 --mode demo --engine f8c12
  modal run modal_app.py --gpu B300 --mode demo --engine f8c12

  # Single prompt completion with verification & HF comparison
  modal run modal_app.py --mode chat --engine f8c12 --compare-hf --verify \
    --prompt "Explain why the Moon has phases."

  # Full RESULTS.md validation matrix (8 prompts x 3 fresh processes, 5 warmups, 10 timed sequences)
  modal run modal_app.py --mode bench --split validation --prompts 8 --processes 3 --warmup 5 --samples 10
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import modal

APP_NAME = "b200-llama1b-megakernel"
REPO_ROOT = Path(__file__).resolve().parent

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .pip_install(
        "torch",
        index_url="https://download.pytorch.org/whl/cu128",
    )
    .pip_install(
        "transformers>=4.56.0,<5.0.0",
        "safetensors>=0.4.5",
        "numpy>=1.26.0",
        "huggingface_hub>=0.25.0",
        "accelerate>=1.0.0",
        "ninja",
    )
    .apt_install("git")
    .pip_install(
        "pybind11",
        "einops",
        "pydra-config",
        "pydantic",
        "graphviz",
        "tabulate",
    )
    .add_local_dir(
        str(REPO_ROOT),
        remote_path="/app",
        ignore=[
            "cache", "fixtures", "results", "scratch", "ref", ".git",
            ".venv", "venv", ".pytest_cache", "__pycache__", "*.pyc",
        ],
    )
)

vol = modal.Volume.from_name("b200-llama1b-mk-cache", create_if_missing=True)
app = modal.App(APP_NAME, image=image)

_COMMON_ENV = {
    "HF_HOME": "/vol/hf_home",
    "TORCH_EXTENSIONS_DIR": "/vol/torch_ext",
    "TORCH_CUDA_ARCH_LIST": "10.0+PTX",
    "PYTHONUNBUFFERED": "1",
}


def _run_argv(argv: list[str]) -> int:
    proc = subprocess.Popen(
        [sys.executable, *argv],
        cwd="/app",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"Command failed (exit {rc}): {' '.join(argv)}")
    return rc


@app.function(gpu="B200", timeout=3600, volumes={"/vol": vol}, env=_COMMON_ENV)
def run_b200(argv: list[str]) -> int:
    return _run_argv(argv)


@app.function(gpu="B300", timeout=3600, volumes={"/vol": vol}, env=_COMMON_ENV)
def run_b300(argv: list[str]) -> int:
    return _run_argv(argv)


@app.local_entrypoint()
def main(
    mode: str = "chat",
    gpu: str = "B200",
    engine: str = "f8c12",
    model: str = "unsloth/Llama-3.2-1B-Instruct",
    prompt: str = "Explain how clouds form when warm moist air rises and cools.",
    max_tokens: int = 128,
    chunk: int = 128,
    stream: bool = False,
    compare_hf: bool = False,
    no_warmup: bool = False,
    verify: bool = False,
    arms: str = "auto",
    split: str = "validation",
    prompts: int = 2,
    processes: int = 1,
    warmup: int = 2,
    samples: int = 4,
    cache_dir: str = "",
    allow_unplaced: bool = False,
) -> None:
    gpu_u = gpu.strip().upper()
    if gpu_u not in ("B200", "B300"):
        raise ValueError(f"Unknown --gpu {gpu!r}; expected 'B200' or 'B300'")
    runner = run_b200 if gpu_u == "B200" else run_b300

    mlow = model.strip().lower().rstrip("/")
    is_gpt2 = mlow in ("gpt2", "openai-community/gpt2", "gpt2-xl", "openai-community/gpt2-xl")
    eff_cache = cache_dir or ("/vol/gpt2_packed" if is_gpt2 else "/vol/cache")
    tag = "gpt2-xl" if "gpt2-xl" in mlow else ("gpt2" if is_gpt2 else "latest")

    if mode == "check":
        argv = ["chat.py", "--check"]
        if allow_unplaced:
            argv.append("--allow-unplaced")
    elif mode == "demo":
        argv = [
            "chat.py",
            "--demo",
            "--engine", engine,
            "--model", model,
            "--cache-dir", eff_cache,
            "--max-tokens", str(max_tokens),
            "--chunk", "1" if stream else str(chunk),
        ]
        if no_warmup:
            argv.append("--no-warmup")
        if allow_unplaced:
            argv.append("--allow-unplaced")
    elif mode == "chat":
        argv = [
            "chat.py",
            "--engine", engine,
            "--model", model,
            "--cache-dir", eff_cache,
            "--prompt", prompt,
            "--max-tokens", str(max_tokens),
            "--chunk", "1" if stream else str(chunk),
        ]
        if verify:
            argv.append("--verify")
        if compare_hf:
            argv.append("--compare-hf")
        if no_warmup:
            argv.append("--no-warmup")
        if allow_unplaced:
            argv.append("--allow-unplaced")
    elif mode == "bench":
        argv = [
            "bench.py",
            "--model", model,
            "--arms", arms,
            "--split", split,
            "--prompts", str(prompts),
            "--processes", str(processes),
            "--warmup", str(warmup),
            "--samples", str(samples),
            "--cache-dir", eff_cache,
            "--fixture-dir", "/vol/fixtures",
            "--out", f"/vol/results/{tag}_{gpu_u.lower()}",
        ]
        if allow_unplaced:
            argv.append("--allow-unplaced")
    else:
        raise ValueError(f"Unknown --mode {mode!r}; expected 'chat', 'demo', 'check', or 'bench'")

    runner.remote(argv)
