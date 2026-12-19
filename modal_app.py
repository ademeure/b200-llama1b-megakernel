"""One-command Modal 1x NVIDIA B200 runner for chat.py and bench.py.

Caches HuggingFace weights, packed die buffers, and FP32/BF16 fixtures in a persistent Modal Volume
so subsequent runs start in seconds.

Examples:
  # Real decoded prompt completion (100% lossless 12.02 bpw F8C12 megakernel)
  modal run modal_app.py --mode chat --engine f8c12 --prompt "Explain why the Moon has phases."

  # Fast 2-prompt smoke benchmark comparing cuda_graph vs bf16 vs f8c12
  modal run modal_app.py --mode bench --prompts 2 --processes 1 --warmup 2 --samples 4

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
        "transformers>=4.48.3,<5.0.0",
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
        ignore=["cache", "fixtures", "results", "scratch", "ref", ".git", "__pycache__", "*.pyc"],
    )
)

vol = modal.Volume.from_name("b200-llama1b-mk-cache", create_if_missing=True)
app = modal.App(APP_NAME, image=image)


@app.function(
    gpu="B200",
    timeout=3600,
    volumes={"/vol": vol},
    env={
        "HF_HOME": "/vol/hf_home",
        "TORCH_EXTENSIONS_DIR": "/vol/torch_ext",
        "TORCH_CUDA_ARCH_LIST": "10.0",
        "PYTHONUNBUFFERED": "1",
    },
)
def run_remote(argv: list[str]) -> int:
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


@app.local_entrypoint()
def main(
    mode: str = "chat",
    engine: str = "f8c12",
    model: str = "unsloth/Llama-3.2-1B-Instruct",
    prompt: str = "Explain how clouds form when warm moist air rises and cools.",
    max_tokens: int = 128,
    chunk: int = 128,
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
    mlow = model.strip().lower().rstrip("/")
    is_gpt2 = mlow in ("gpt2", "openai-community/gpt2", "gpt2-xl", "openai-community/gpt2-xl")
    eff_cache = cache_dir or ("/vol/gpt2_packed" if is_gpt2 else "/vol/cache")
    tag = "gpt2-xl" if "gpt2-xl" in mlow else ("gpt2" if is_gpt2 else "latest")
    if mode == "chat":
        argv = [
            "chat.py",
            "--engine", engine,
            "--model", model,
            "--cache-dir", eff_cache,
            "--prompt", prompt,
            "--max-tokens", str(max_tokens),
            "--chunk", str(chunk),
        ]
        if verify:
            argv.append("--verify")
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
            "--out", f"/vol/results/{tag}",
        ]
        if allow_unplaced:
            argv.append("--allow-unplaced")
    else:
        raise ValueError(f"Unknown --mode {mode!r}; expected 'chat' or 'bench'")

    run_remote.remote(argv)
