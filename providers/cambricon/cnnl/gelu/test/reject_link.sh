#!/usr/bin/env bash
# Linux negative build tests. No device, library installation or execution.
# Use a fresh temporary project under the caller's TMPDIR.
set -euo pipefail
: "${NEUWARE_HOME:?set NEUWARE_HOME}"
: "${RT_ROOT:?set RT_ROOT to the installed Cambricon InfiniRT SDK}"
root=$(cd "$(dirname "$0")/../../../../.." && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/cnnl-gelu-link.XXXXXXXX")
echo "Negative build directory $work"
opts=(-S "$root" -DCMAKE_PREFIX_PATH="$RT_ROOT" -DCMAKE_BUILD_TYPE=Release
      -DBUILD_TESTING=OFF -DINFINIOPS_ENABLE_SUITES=OFF
      -DINFINIOPS_ENABLE_BUILTIN_CPU=OFF -DINFINIOPS_ENABLE_LEGACY=OFF
      -DINFINIOPS_PLATFORM_PACKAGES=cambricon/cnnl/gelu
      -DINFINIOPS_PUBLIC_CONTRACTS=activation/gelu)
# This fixture deliberately supplies the expected SONAME and symbol names.
# It is used only as a link input and is never loaded by a test process.
bad="$work/libcnnl.so"
"${CXX:-c++}" -shared -fPIC -Wl,-soname,libcnnl.so.2 -x c++ -o "$bad" - <<'CPP'
extern "C" void cnnlActivationForward() {}
extern "C" void cnnlCastDataType() {}
extern "C" void cnnlSetQueue() {}
CPP

reject() {
  local name=$1 reason=$2
  shift 2
  if "$@" >"$work/$name.log" 2>&1; then
    echo "Unexpected success: $name" >&2
    exit 1
  fi
  if ! grep -F -A6 "$reason" "$work/$name.log"; then
    cat "$work/$name.log" >&2
    exit 1
  fi
  echo "$name rejected as expected"
}

reject configure "CNNL GELU SHA256 mismatch" cmake "${opts[@]}" -B "$work/configure" \
  -D_infiniops_cnnl:FILEPATH="$bad"
# Resolve the correct SDK, but place the unqualified ELF first at final link.
cmake "${opts[@]}" -B "$work/link" \
  "-DCMAKE_SHARED_LINKER_FLAGS=-Wl,--no-as-needed,$bad,--as-needed"
reject link "Provider link selected" cmake --build "$work/link" -j2
test ! -e "$work/link/libinfiniops.so"
echo "PASS: no unchecked product ELF"
