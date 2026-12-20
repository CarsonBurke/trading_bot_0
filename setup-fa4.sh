#!/usr/bin/env bash
# Builds the NVIDIA CUDA toolchain venv (.venv-fa4): pinned Python, PyTorch and FlashAttention-4.
# Idempotent: an existing venv is reused when its interpreter and torch already match the pins.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
venv="${FA4_VENV:-$repo_root/.venv-fa4}"
python_version="$(tr -d '[:space:]' < "$repo_root/.python-version")"
torch_version="$(tr -d '[:space:]' < "$repo_root/.pytorch-version")"
cuda_tag="cu132"
fa4_version="4.0.0b21"

command -v uv >/dev/null || { echo "uv is required: https://docs.astral.sh/uv/" >&2; exit 1; }

# uv provides the pinned interpreter even when the system Python is newer than PyTorch supports.
if ! "$venv/bin/python" - "$python_version" "$torch_version+$cuda_tag" 2>/dev/null <<'PY'
import sys
import torch
want_py, want_torch = sys.argv[1], sys.argv[2]
assert "%d.%d" % sys.version_info[:2] == want_py
assert torch.__version__ == want_torch
PY
then
    uv venv --clear --seed --python "$python_version" "$venv"
fi
uv pip install --python "$venv/bin/python" \
    --index-url "https://download.pytorch.org/whl/$cuda_tag" \
    "torch==$torch_version+$cuda_tag"
uv pip install --python "$venv/bin/python" --prerelease allow "flash-attn-4[cu13]==$fa4_version"

"$venv/bin/python" - <<'PY'
import torch
from flash_attn.cute import flash_attn_func

assert torch.cuda.is_available()
major, minor = torch.cuda.get_device_capability()
print(f"FA4 ready: torch={torch.__version__} cuda={torch.version.cuda} sm={major}{minor}")
print(f"kernel={flash_attn_func.__module__}.{flash_attn_func.__name__}")
PY
FA4_VENV="$venv" "$repo_root/torch-env.sh" check
