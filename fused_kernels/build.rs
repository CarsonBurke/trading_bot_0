// Build glue for the fused GPU kernels (dual NVIDIA CUDA + AMD ROCm HIP).

use anyhow::{bail, Context, Result};
use std::{env, fs, path::PathBuf, process::Command};

/// NVIDIA CUDA targets: Hopper (sm_90), Blackwell DC (sm_100), Blackwell workstation (sm_120).
const CUDA_ARCHITECTURES: &[&str] = &["90", "100", "120"];
/// Default AMD ROCm target: Radeon AI PRO R9700 / RDNA 4 (gfx1201).
const DEFAULT_ROCM_ARCH: &str = "gfx1201";

const PYTHON_PROBE: &str = r"
import pathlib, torch
from torch.utils import cpp_extension
print('CXX11:', int(torch._C._GLIBCXX_USE_CXX11_ABI))
print('HIP:', torch.version.hip or '')
for path in cpp_extension.include_paths():
    print('INCLUDE:', path)
for path in cpp_extension.library_paths():
    print('LIB:', path)
sp = pathlib.Path(torch.__file__).resolve().parent.parent
core = sp / '_rocm_sdk_core'
libs_inc = sp / '_rocm_sdk_libraries' / 'include'
if core.is_dir():
    print('ROCM_CORE:', core)
if libs_inc.is_dir():
    print('INCLUDE:', libs_inc)
";

fn interpreter() -> PathBuf {
    println!("cargo:rerun-if-env-changed=PYO3_PYTHON");
    env::var_os("PYO3_PYTHON")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("python3"))
}

fn cuda_root() -> Result<PathBuf> {
    for key in ["CUDA_HOME", "CUDA_PATH"] {
        println!("cargo:rerun-if-env-changed={key}");
        if let Some(value) = env::var_os(key) {
            let root = PathBuf::from(value);
            if root.join("bin/nvcc").is_file() {
                return Ok(root);
            }
        }
    }
    for candidate in ["/opt/cuda", "/usr/local/cuda"] {
        let root = PathBuf::from(candidate);
        if root.join("bin/nvcc").is_file() {
            return Ok(root);
        }
    }
    bail!(
        "no nvcc found; CUDA fused kernels need a CUDA toolkit in CUDA_HOME, CUDA_PATH, \
         /opt/cuda or /usr/local/cuda"
    )
}

struct Torch {
    cxx11_abi: String,
    is_rocm: bool,
    includes: Vec<PathBuf>,
    lib_dir: PathBuf,
    rocm_core: Option<PathBuf>,
}

fn probe_torch() -> Result<Torch> {
    if env::var_os("LIBTORCH_USE_PYTORCH").is_none() {
        bail!("the repository requires its pinned Python PyTorch toolchain; run ./torch-env.sh cargo ...");
    }
    let python = interpreter();
    let output = Command::new(&python)
        .arg("-c")
        .arg(PYTHON_PROBE)
        .output()
        .with_context(|| format!("could not run {}", python.display()))?;
    if !output.status.success() {
        bail!(
            "{} could not describe its torch install: {}",
            python.display(),
            String::from_utf8_lossy(&output.stderr)
        );
    }
    let text = String::from_utf8(output.stdout)?;
    let mut cxx11_abi = None;
    let mut is_rocm = false;
    let mut includes = Vec::new();
    let mut lib_dir = None;
    let mut rocm_core = None;
    for line in text.lines() {
        match line.split_once(": ") {
            Some(("CXX11", value)) => cxx11_abi = Some(value.trim().to_owned()),
            Some(("HIP", value)) => is_rocm = !value.trim().is_empty(),
            Some(("INCLUDE", value)) => includes.push(PathBuf::from(value.trim())),
            Some(("LIB", value)) if lib_dir.is_none() => {
                lib_dir = Some(PathBuf::from(value.trim()))
            }
            Some(("ROCM_CORE", value)) => rocm_core = Some(PathBuf::from(value.trim())),
            _ => {}
        }
    }
    Ok(Torch {
        cxx11_abi: cxx11_abi.context("torch did not report its C++ ABI")?,
        is_rocm,
        includes,
        lib_dir: env::var_os("DEP_TCH_LIBTORCH_LIB")
            .map(PathBuf::from)
            .or(lib_dir)
            .context("torch did not report a library directory")?,
        rocm_core,
    })
}

fn archive_object(object: &PathBuf) -> Result<()> {
    let out_dir = PathBuf::from(env::var("OUT_DIR")?);
    let archive = out_dir.join("libfused_kernels_cuda.a");
    let _ = fs::remove_file(&archive);
    let status = cc::Build::new()
        .get_archiver()
        .arg("crs")
        .arg(&archive)
        .arg(object)
        .status()
        .context("could not run the archiver")?;
    if !status.success() {
        bail!("archiving the fused kernels failed: {status}");
    }
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=fused_kernels_cuda");
    Ok(())
}

fn compile_cuda_kernels(cuda: &PathBuf) -> Result<()> {
    let out_dir = PathBuf::from(env::var("OUT_DIR")?);
    let object = out_dir.join("fk_kernels.o");
    let mut nvcc = Command::new(cuda.join("bin/nvcc"));
    nvcc.arg("-std=c++17")
        .arg("-O3")
        .arg("-lineinfo")
        .arg("--compiler-options")
        .arg("-fPIC")
        .arg("-c")
        .arg("csrc/kernels.cu")
        .arg("-o")
        .arg(&object);
    for architecture in CUDA_ARCHITECTURES {
        nvcc.arg(format!(
            "-gencode=arch=compute_{architecture},code=sm_{architecture}"
        ));
    }
    let newest = CUDA_ARCHITECTURES.last().expect("at least one architecture");
    nvcc.arg(format!(
        "-gencode=arch=compute_{newest},code=compute_{newest}"
    ));
    let status = nvcc.status().context("could not run nvcc")?;
    if !status.success() {
        bail!("nvcc failed to compile csrc/kernels.cu: {status}");
    }
    archive_object(&object)
}

fn compile_hip_kernels(rocm_core: &PathBuf) -> Result<()> {
    println!("cargo:rerun-if-env-changed=ROCM_ARCH");
    let arch = env::var("ROCM_ARCH").unwrap_or_else(|_| DEFAULT_ROCM_ARCH.to_owned());
    let out_dir = PathBuf::from(env::var("OUT_DIR")?);
    let object = out_dir.join("fk_kernels.o");
    let clang = rocm_core.join("lib/llvm/bin/amdclang++");
    if !clang.is_file() {
        bail!("missing amdclang++ at {}", clang.display());
    }
    let mut cmd = Command::new(&clang);
    let bitcode_dir = rocm_core.join("lib/llvm/amdgcn/bitcode");
    cmd.arg("-x")
        .arg("hip")
        .arg("-std=c++17")
        .arg("-O3")
        .arg("-fPIC")
        .arg(format!("--offload-arch={arch}"))
        .arg(format!("--rocm-path={}", rocm_core.display()));
    if bitcode_dir.is_dir() {
        cmd.arg(format!("--rocm-device-lib-path={}", bitcode_dir.display()));
    }
    cmd.arg("-D__HIP_PLATFORM_AMD__")
        .arg(format!("-I{}", rocm_core.join("include").display()))
        .arg("-Icsrc")
        .arg("-c")
        .arg("csrc/kernels.cu")
        .arg("-o")
        .arg(&object);
    let status = cmd
        .status()
        .with_context(|| format!("could not run {}", clang.display()))?;
    if !status.success() {
        bail!("amdclang++ failed to compile HIP csrc/kernels.cu: {status}");
    }
    archive_object(&object)
}

fn main() -> Result<()> {
    println!("cargo:rerun-if-changed=csrc/kernels.cu");
    println!("cargo:rerun-if-changed=csrc/kernels.h");
    println!("cargo:rerun-if-changed=csrc/bridge.cpp");

    let torch = probe_torch()?;
    let mut bridge = cc::Build::new();
    bridge
        .cpp(true)
        .pic(true)
        .warnings(false)
        .includes(&torch.includes)
        .include("csrc")
        .flag("-std=c++20")
        .flag(format!("-D_GLIBCXX_USE_CXX11_ABI={}", torch.cxx11_abi))
        .flag("-DGLOG_USE_GLOG_EXPORT")
        .flag(format!("-Wl,-rpath={}", torch.lib_dir.display()))
        .file("csrc/bridge.cpp");

    if torch.is_rocm {
        let rocm_core = torch
            .rocm_core
            .as_ref()
            .context("ROCm PyTorch detected but _rocm_sdk_core directory was not found")?;
        compile_hip_kernels(rocm_core)?;
        bridge
            .include(rocm_core.join("include"))
            .define("USE_ROCM", None)
            .define("__HIP_PLATFORM_AMD__", None);
        bridge.compile("fused_kernels_bridge");

        println!("cargo:rustc-link-search=native={}", torch.lib_dir.display());
        println!(
            "cargo:rustc-link-arg=-Wl,-rpath={}",
            torch.lib_dir.display()
        );
        let rocm_lib = rocm_core.join("lib");
        println!("cargo:rustc-link-search=native={}", rocm_lib.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath={}", rocm_lib.display());
        println!("cargo:rustc-link-arg=-Wl,--no-as-needed");
        println!("cargo:rustc-link-arg=-ltorch");
        println!("cargo:rustc-link-arg=-lc10");
        let mut linked_hip = false;
        if let Ok(entries) = fs::read_dir(&rocm_lib) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if name == "libamdhip64.so" || name.starts_with("libamdhip64.so.") {
                    println!("cargo:rustc-link-lib=dylib:+verbatim={name}");
                    linked_hip = true;
                    break;
                }
            }
        }
        if !linked_hip {
            println!("cargo:rustc-link-lib=dylib=amdhip64");
        }
    } else {
        let cuda = cuda_root()?;
        compile_cuda_kernels(&cuda)?;
        bridge.include(cuda.join("include"));
        bridge.compile("fused_kernels_bridge");

        println!("cargo:rustc-link-search=native={}", torch.lib_dir.display());
        println!(
            "cargo:rustc-link-arg=-Wl,-rpath={}",
            torch.lib_dir.display()
        );
        println!("cargo:rustc-link-arg=-Wl,--no-as-needed");
        println!("cargo:rustc-link-arg=-ltorch");
        println!("cargo:rustc-link-arg=-lc10");
        let cudart = cuda.join("lib64");
        if cudart.join("libcudart.so").exists() {
            println!("cargo:rustc-link-search=native={}", cudart.display());
        }
        println!("cargo:rustc-link-lib=dylib=cudart");
    }
    Ok(())
}
