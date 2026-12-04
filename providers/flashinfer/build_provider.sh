#!/usr/bin/env bash
# Package a native adapter and one prebuilt FlashInfer module. The running
# worker does not import Python, torch, TVM Python bindings, or FlashInfer.
set -euo pipefail
: "${CUDA_HOME:?set CUDA_HOME to the toolkit used by the FlashInfer artifact}"
: "${INFINI_ROOT:?set INFINI_ROOT to the InfiniOps install prefix used by InfiniLM}"
artifact=${1:?pass the compiled FlashInfer SM80 batch_decode .so}
dest=${2:?pass a provider install directory}
src=$(cd "$(dirname "$0")" && pwd)
ffi=$(python -c 'from importlib.metadata import distribution,version; assert version("flashinfer-python")=="0.7.1" and version("apache-tvm-ffi")=="0.1.11", "unqualified FlashInfer / TVM-FFI ABI"; print(distribution("apache-tvm-ffi").locate_file("tvm_ffi"))')
mkdir -p "$dest" "$INFINI_ROOT/include"
install -m 644 "$src/flashinfer_decode_api.h" "$INFINI_ROOT/include/"
install -m 755 "$ffi/lib/libtvm_ffi.so" "$dest/"
install -m 755 "$artifact" "$dest/$(basename "$artifact")"
# Python normally provides the TVM symbols in its global namespace. Give
# the packaged artifact an explicit dependency instead; never patch the JIT cache.
module="$dest/$(basename "$artifact")"
if ! patchelf --print-needed "$module" | grep -Fxq libtvm_ffi.so; then
    patchelf --add-needed libtvm_ffi.so "$module"
fi
patchelf --set-rpath '$ORIGIN' "$module"
"${CXX:-c++}" -std=c++17 -shared -fPIC -O2 "$src/flashinfer_decode.cpp" \
    -I"$ffi/include" -I"$CUDA_HOME/include" -L"$dest" -Wl,-rpath,'$ORIGIN' \
    -ltvm_ffi -L"$CUDA_HOME/lib64" -lcudart -o "$dest/libinfini_flashinfer_decode.so"
