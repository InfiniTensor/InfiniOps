#!/usr/bin/env bash
# Isolated Linux CPU qualification. The checked-out RT and Ops trees stay read-only.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
rt=$(realpath "${1:?pass the pinned InfiniRT checkout}")
out=$(realpath -m "${2:?pass a new output directory outside the source tree}")
mkdir "$out"
export PYTHONDONTWRITEBYTECODE=1
unset LD_PRELOAD LD_LIBRARY_PATH CMAKE_PREFIX_PATH CUDA_HOME CUDA_PATH CXXFLAGS CPPFLAGS LDFLAGS
lock="$root/profiles/infini_lm/inputs/stack.lock.json"
mkdir "$out/source"
if [[ -d "$rt" ]]; then
  git -C "$rt" archive cd1d48258f0a6b8d9f66111d5d6cb1664205e78d | tar -xf - -C "$out/source"
else
  tar -xf "$rt" -C "$out/source"
fi
PYTHONPATH="$root/tools" python3 -c 'from rt_provenance import verify_source
import sys
verify_source(*sys.argv[1:])' "$out/source" "$lock"
# The pinned RT generator writes to its source directory during configuration.
cp -a "$out/source" "$out/rt-copy"
common=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_LIBDIR=lib
        -DCMAKE_DISABLE_FIND_PACKAGE_CUDAToolkit=TRUE)
cmake -S "$out/rt-copy" -B "$out/rt-build" "${common[@]}" -DWITH_CPU=ON \
  -DAUTO_DETECT_DEVICES=OFF -DWITH_NVIDIA=OFF -DINFINI_RT_BUILD_TESTING=OFF
cmake --build "$out/rt-build" -j 4
cmake --install "$out/rt-build" --prefix "$out/rt"
python3 "$root/tools/verify_sdk.py" --cmake "$(command -v cmake)" --ninja "$(command -v ninja)" \
  --compiler "$(command -v g++)" --rt-source "$out/source" --rt-source-manifest "$lock" \
  --rt-prefix "$out/rt" --work "$out/check" --report "$out/sdk.json"
python3 -B "$root/tests/check_installed_extensions.py" "$out/rt" "$out/extension-roundtrip"
ctest -j 2 --test-dir "$out/check/base" --output-on-failure --no-tests=error
cmake -S "$root" -B "$out/modern" "${common[@]}" -DCMAKE_PREFIX_PATH="$out/rt" \
  -DBUILD_TESTING=ON -DINFINIOPS_ENABLE_LEGACY=OFF -DINFINIOPS_PLATFORM_PACKAGES=cpu/native/fill \
  -DINFINIOPS_TEST_REQUIRE_RT=ON -DINFINIOPS_TEST_RT_SOURCE="$out/source" \
  -DINFINIOPS_TEST_RT_PREFIX="$out/rt"
cmake --build "$out/modern" -j 4
ctest -j 2 --test-dir "$out/modern" --output-on-failure --no-tests=error
cmake --install "$out/modern" --prefix "$out/sdk"
cmake -S "$root/examples/external_test_runner" -B "$out/runner" "${common[@]}" \
  "-DCMAKE_PREFIX_PATH=$out/sdk;$out/rt" -DINFINIOPS_TEST_SOURCE_PACKAGE="$out/sdk/share/InfiniOps"
cmake --build "$out/runner" -j 4
LD_LIBRARY_PATH="$out/sdk/lib:$out/rt/lib" ctest -j 2 --test-dir "$out/runner" --output-on-failure --no-tests=error
