#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Auto-select the matching GPU venv: explicit override > CUDA (.venv-fa4) on NVIDIA > ROCm (.venv-gpu) on AMD.
if [[ -n "${FA4_VENV:-}" ]]; then
    venv="$FA4_VENV"
elif [[ -n "${GPU_VENV:-}" ]]; then
    venv="$GPU_VENV"
elif command -v nvidia-smi >/dev/null 2>&1 && [[ -x "$repo_root/.venv-fa4/bin/python" ]]; then
    venv="$repo_root/.venv-fa4"
elif [[ -x "$repo_root/.venv-gpu/bin/python" ]]; then
    venv="$repo_root/.venv-gpu"
elif [[ -x "$repo_root/.venv-fa4/bin/python" ]]; then
    venv="$repo_root/.venv-fa4"
else
    venv="$repo_root/.venv-gpu"
fi

expected_torch="$(tr -d '[:space:]' < "$repo_root/.pytorch-version")"

fail() {
    echo "PyTorch toolchain error: $*" >&2
    echo "Run $repo_root/setup-fa4.sh (NVIDIA CUDA) or set up .venv-gpu (AMD ROCm), then invoke Cargo through $repo_root/torch-env.sh." >&2
    exit 1
}

[[ -x "$venv/bin/python" ]] || fail "missing environment at $venv"
venv="$(cd "$venv" && pwd)"
python="$venv/bin/python"

if ! toolchain="$($python - "$expected_torch" <<'PY'
import pathlib
import site
import sys

try:
    import torch
except Exception as error:
    raise SystemExit(f"could not import torch: {error}")

expected = sys.argv[1]
is_rocm = bool(torch.version.hip)
is_cuda = bool(torch.version.cuda) and not is_rocm

base_version = torch.__version__.split("+")[0]
if base_version != expected:
    raise SystemExit(f"expected PyTorch {expected} (any GPU build), found {torch.__version__}")
if is_cuda:
    if not torch.version.cuda.startswith("13."):
        raise SystemExit(f"expected a CUDA 13.x build, found {torch.version.cuda}")
    backend = "cuda"
elif is_rocm:
    backend = "rocm"
else:
    raise SystemExit(f"CPU-only PyTorch build is forbidden: {torch.__version__}")

torch_root = pathlib.Path(torch.__file__).resolve().parent
torch_lib = (torch_root / "lib").resolve()
for library in ("libtorch.so", "libtorch_cpu.so", "libc10.so"):
    if not (torch_lib / library).is_file():
        raise SystemExit(f"missing {torch_lib / library}")

sp = pathlib.Path(site.getsitepackages()[0]).resolve()
extra_libs = []
import sysconfig
py_libdir = sysconfig.get_config_var("LIBDIR")
if py_libdir and pathlib.Path(py_libdir).is_dir():
    extra_libs.append(str(pathlib.Path(py_libdir).resolve()))
if is_rocm:
    for sub in ("_rocm_sdk_core/lib", "_rocm_sdk_libraries/lib"):
        p = sp / sub
        if p.is_dir():
            extra_libs.append(str(p))

print(sp)
print(torch_lib)
print(int(torch._C._GLIBCXX_USE_CXX11_ABI))
print(backend)
print(torch.__version__)
print(":".join(extra_libs))
PY
)"; then
    fail "$toolchain"
fi

site_packages="$(sed -n '1p' <<<"$toolchain")"
torch_lib="$(sed -n '2p' <<<"$toolchain")"
cxx11_abi="$(sed -n '3p' <<<"$toolchain")"
gpu_backend="$(sed -n '4p' <<<"$toolchain")"
torch_ver="$(sed -n '5p' <<<"$toolchain")"
extra_libs="$(sed -n '6p' <<<"$toolchain")"
[[ -n "$site_packages" && -n "$torch_lib" && -n "$cxx11_abi" && -n "$gpu_backend" ]] \
    || fail "validator returned incomplete environment details"

unset LIBTORCH LIBTORCH_BYPASS_VERSION_CHECK LIBTORCH_INCLUDE LIBTORCH_LIB
unset LIBTORCH_CXX11_ABI LIBTORCH_STATIC PYTHONHOME
export VIRTUAL_ENV="$venv"
export PATH="$venv/bin:$PATH"
export PYO3_PYTHON="$python"
export PYTHONPATH="$site_packages${PYTHONPATH:+:$PYTHONPATH}"
export LIBTORCH_USE_PYTORCH=1
export TB0_GPU_BACKEND="$gpu_backend"

native_libs="$torch_lib${extra_libs:+:$extra_libs}"
export LD_LIBRARY_PATH="$native_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Make the supported wheel's native libs first in link & runtime search paths.
rust_l_flags="-Lnative=$torch_lib"
if [[ -n "$extra_libs" ]]; then
    IFS=':' read -r -a extra_arr <<<"$extra_libs"
    for dir in "${extra_arr[@]}"; do
        rust_l_flags="$rust_l_flags -Lnative=$dir"
    done
fi
export RUSTFLAGS="$rust_l_flags${RUSTFLAGS:+ $RUSTFLAGS}"

if [[ -z "${OPENSSL_INCLUDE_DIR:-}" && -d /usr/include/openssl-3 && -d /usr/lib/openssl-3 ]]; then
    export OPENSSL_INCLUDE_DIR=/usr/include/openssl-3
    export OPENSSL_LIB_DIR=/usr/lib/openssl-3
fi

if [[ "$gpu_backend" == "rocm" ]]; then
    # Target the discrete Radeon GPU (R9700 / gfx1201) and enable maximum ROCm performance knobs.
    export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
    export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL="${TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL:-1}"
    export TORCH_BLAS_PREFER_HIPBLASLT="${TORCH_BLAS_PREFER_HIPBLASLT:-1}"
    export GPU_MAX_HW_QUEUES="${GPU_MAX_HW_QUEUES:-8}"
    export PYTORCH_HIP_ALLOC_CONF="${PYTORCH_HIP_ALLOC_CONF:-expandable_segments:False}"
    export PYTORCH_TUNABLEOP_FILENAME="${PYTORCH_TUNABLEOP_FILENAME:-$repo_root/.cache/tunableop_results.csv}"
    export PYTORCH_TUNABLEOP_MAX_TUNING_DURATION_MS="${PYTORCH_TUNABLEOP_MAX_TUNING_DURATION_MS:-8}"
    export PYTORCH_TUNABLEOP_MAX_TUNING_ITERATIONS="${PYTORCH_TUNABLEOP_MAX_TUNING_ITERATIONS:-5}"
    if [[ -f "$repo_root/.cache/tunableop_results0.csv" ]]; then
        export PYTORCH_TUNABLEOP_ENABLED="${PYTORCH_TUNABLEOP_ENABLED:-1}"
        export PYTORCH_TUNABLEOP_TUNING="${PYTORCH_TUNABLEOP_TUNING:-0}"
    else
        export PYTORCH_TUNABLEOP_ENABLED="${PYTORCH_TUNABLEOP_ENABLED:-0}"
    fi
    mkdir -p "$repo_root/.cache"
else
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
fi

case "${1:-check}" in
    check)
        echo "PyTorch toolchain ready: backend=$gpu_backend torch=$torch_ver lib=$torch_lib cxx11_abi=$cxx11_abi"
        ;;
    ldd)
        [[ $# -eq 2 ]] || fail "usage: torch-env.sh ldd <binary>"
        [[ -x "$2" ]] || fail "binary is not executable: $2"
        if ! linkage="$(env -u LD_LIBRARY_PATH ldd "$2" 2>&1)"; then
            fail "could not inspect dynamic linkage for $2: $linkage"
        fi
        resolved_count="$(awk '
            /lib(torch|c10|shm)/ && /=>/ { count += 1 }
            END { print count + 0 }
        ' <<<"$linkage")"
        [[ "$resolved_count" -gt 0 ]] \
            || fail "binary has no dynamically linked libtorch libraries: $2"
        mixed="$(awk -v root="$torch_lib/" '
            /lib(torch|c10|shm)/ && /=>/ {
                resolved=$3
                if (index(resolved, root) != 1) print resolved
            }
        ' <<<"$linkage")"
        [[ -z "$mixed" ]] || fail "mixed libtorch linkage detected outside $torch_lib: $mixed"
        echo "libtorch linkage is confined to $torch_lib"
        ;;
    *)
        cd "$repo_root"
        exec "$@"
        ;;
esac
