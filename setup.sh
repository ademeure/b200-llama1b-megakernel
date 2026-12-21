#!/usr/bin/env bash
set -euo pipefail

# One-command setup for 1x NVIDIA B200 (sm_100a) or 1x NVIDIA B300 (sm_103a).
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

if [[ -n "${VIRTUAL_ENV:-}" ]]; then
  PY="${VIRTUAL_ENV}/bin/python"
  echo "[setup] Using active virtualenv: $VIRTUAL_ENV"
else
  if command -v uv >/dev/null 2>&1; then
    if [[ ! -d .venv ]]; then
      echo "[setup] Creating .venv with uv..."
      uv venv .venv --python 3.12 || uv venv .venv
    fi
  else
    if [[ ! -d .venv ]]; then
      echo "[setup] Creating .venv with python3 -m venv..."
      python3 -m venv .venv
    fi
  fi
  PY="${REPO_DIR}/.venv/bin/python"
fi

pip_install() {
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$PY" "$@"
  else
    "$PY" -m pip install -U "$@"
  fi
}

NEED_TORCH="$("$PY" - <<'EOF'
try:
    import torch
    v = (torch.version.cuda or "0.0").split(".")
    ok = (int(v[0]), int(v[1])) >= (12, 8)
    print("0" if ok else "1")
except Exception:
    print("1")
EOF
)"

if [[ "$NEED_TORCH" == "1" ]]; then
  echo "[setup] Installing PyTorch with CUDA 12.8+ wheels..."
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$PY" --reinstall-package torch --upgrade torch \
      --index-url https://download.pytorch.org/whl/cu128
  else
    "$PY" -m pip install --upgrade --force-reinstall torch \
      --index-url https://download.pytorch.org/whl/cu128
  fi
else
  echo "[setup] PyTorch with CUDA >= 12.8 already installed."
fi

echo "[setup] Installing Python dependencies from requirements.txt..."
pip_install -r requirements.txt

HAS_CUDA="$("$PY" -c 'import torch; print("1" if torch.cuda.is_available() else "0")' 2>/dev/null || echo "0")"
if [[ "$HAS_CUDA" == "1" ]]; then
  echo ""
  if ! "$PY" chat.py --check; then
    echo ""
    echo "[setup] WARNING: Preflight check reported an issue above."
    echo "[setup] If this GPU runs a driver older than CUDA 13.4 (R595+), pass --allow-unplaced to chat.py."
    echo "[setup] Setup installed Python dependencies cleanly."
  fi
else
  echo ""
  echo "[setup] Dependencies installed (no CUDA GPU visible on this machine)."
fi

ACTIVATE_HINT=""
if [[ -z "${VIRTUAL_ENV:-}" ]]; then
  ACTIVATE_HINT="source .venv/bin/activate && "
fi

cat <<EOF

Ready! Try the crazy-fast chat experience:
  ${ACTIVATE_HINT}python chat.py --engine f8c12 --demo                # 3-prompt showcase + live HF BF16 race
  ${ACTIVATE_HINT}python chat.py --engine f8c12                       # Interactive Llama-3.2-1B chat (~3,800 tok/s)
  ${ACTIVATE_HINT}python chat.py --engine f8c12 --stream              # Live token-by-token streaming
  ${ACTIVATE_HINT}python chat.py --model gpt2 --engine f8c12 --demo   # GPT-2 124M (>10,000 tok/s!)
  ${ACTIVATE_HINT}python chat.py --model gpt2-xl --engine f8c12       # GPT-2 XL 1.5B (~2,175 tok/s)
EOF
