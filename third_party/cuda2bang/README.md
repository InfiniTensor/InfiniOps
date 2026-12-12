# CUDA2BANG translator

CUDA2BANG is a standalone, precompiled Polygeist tool for translating supported
CUDA source to Cambricon BANG C. It uses an embedded Clang frontend and
Polygeist/MLIR passes to lower CUDA through the NPU dialect and EmitC. The NPU
optimization pipeline and BANG C emitter are built into `cgeist`.

## Installation

The runtime targets little-endian AArch64 Linux. It requires the AArch64 glibc
loader at `/lib/ld-linux-aarch64.so.1`, glibc with `GLIBC_2.27`, libstdc++ with
`GLIBCXX_3.4.29` and `CXXABI_1.3.13`, and the remaining system libraries listed
in [manifest.json](manifest.json). The package was built with GCC 11.2.0 and
LLVM/MLIR 18.0.0git with Clang 18.0.0. The launcher requires Bash and GNU
coreutils.

From the InfiniOps repository root, verify and unpack the runtime with Python 3,
`sha256sum` and GNU tar with xz support:

```bash
cd third_party/cuda2bang
expected=$(python3 -c 'import json; print(json.load(open("manifest.json"))["archive"]["sha256"])')
printf '%s  %s\n' "$expected" cuda2bang-linux-aarch64.tar.xz | sha256sum --check - &&
    tar --keep-old-files -xJf cuda2bang-linux-aarch64.tar.xz
```

The archive installs `bin/cgeist`, `lib/`, `clang-resource/include/` and
`licenses/`. The wrapper uses this directory by default. To use a runtime
extracted elsewhere, set `CUDA2BANG_HOME` to its absolute directory.

Check the installation on Linux AArch64:

```bash
./scripts/cuda2bang_codegen.sh --compiler-help
./scripts/cuda2bang_codegen.sh --compiler-version
readelf -h bin/cgeist
ldd bin/cgeist
```

## Generate BANG C

Install a Clang-compatible CUDA Toolkit and point `CUDA_HOME` to it. The
launcher defaults to `/usr/local/cuda`. The CUDA include tree and the target's
C and C++ standard library development headers must be available. The launcher
selects the packaged Clang Resource Directory and disables linking CUDA device
libraries.

```bash
CUDA_HOME=/path/to/cuda ./scripts/cuda2bang_codegen.sh \
    /path/to/input.cu /path/to/output.mlu
```

The output directory must exist. A successful translation replaces the chosen
output path. Additional compiler options can follow the output argument, such
as `-I /path/to/headers` or `--sysroot=/path/to/aarch64-sysroot`.

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `CUDA2BANG_CUDA_ARCH` | `sm_70` | CUDA architecture passed to Clang |
| `POLYGEIST_VECTORIZE_SIZE` | `1` | Vector width. Use `1` or a positive multiple of `8` supported by the input. |
| `POLYGEIST_GPU_KERNEL_BLOCK_SIZE` | `128` | Block size expected by the translator. Set this to match the input kernel. |
