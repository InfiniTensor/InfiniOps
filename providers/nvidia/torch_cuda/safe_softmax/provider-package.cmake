if(NOT InfiniRT_WITH_NVIDIA OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "ATen CUDA SafeSoftmax requires a Linux NVIDIA InfiniRT SDK")
endif()
find_package(CUDAToolkit 12.3 REQUIRED)
set(INFINIOPS_SAFE_SOFTMAX_TORCH_ROOT "" CACHE PATH "Pinned torch 2.11.0+cu130 wheel's torch directory")
set(_safe_torch "${INFINIOPS_SAFE_SOFTMAX_TORCH_ROOT}")
if(NOT IS_ABSOLUTE "${_safe_torch}")
  message(FATAL_ERROR "Set INFINIOPS_SAFE_SOFTMAX_TORCH_ROOT to the absolute torch directory")
endif()

# Match the installed wheel directly. TorchConfig also searches for a full
# cu130 compiler toolkit, which this host-only wrapper does not use.
function(_safe_softmax_check relative digest)
  set(path "${INFINIOPS_SAFE_SOFTMAX_TORCH_ROOT}/${relative}")
  if(NOT EXISTS "${path}" OR IS_DIRECTORY "${path}")
    message(FATAL_ERROR "Missing SafeSoftmax dependency: ${path}")
  endif()
  file(SHA256 "${path}" actual)
  if(NOT actual STREQUAL digest)
    message(FATAL_ERROR "SafeSoftmax torch 2.11.0+cu130 identity mismatch: ${path}")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
endfunction()
_safe_softmax_check(include/ATen/ops/_safe_softmax.h 7d7069ce2ee690dca7d287aaf7e43ae65b6471667f9e303e5994589259d67e14)
_safe_softmax_check(include/ATen/ops/_safe_softmax_ops.h 8ca60a66083b201110e09d013ba25a51ec87c2272ee5a525288efdb01f5df7f6)
_safe_softmax_check(include/c10/cuda/CUDAStream.h 07786e81f9437306b51a243abe049d475fea55736f0d8bff0aac2caa91589c57)
_safe_softmax_check(include/c10/cuda/CUDAGuard.h a68811b1e9e362ea946b4af1142bafe0f415b6f9c2ddf6cef1e30317e965ca94)
_safe_softmax_check(include/ATen/ops/from_blob.h d9a535ba58c0fbec40d44da55256353b04de9f799663cefc43ab308d79f1f2a1)
_safe_softmax_check(version.py 323d35171ef1184f1d7db3bbd1f3d3e227e0e826be8fd52200778346e17c873f)
_safe_softmax_check(lib/libtorch_cpu.so 2e1034d418c1c881c86f67fc357b8723efc3f22bdb266f06aace8e6ca9c170b3)
_safe_softmax_check(lib/libtorch_cuda.so fd13a41b54fe3d8af91075962d9fe155a16616ca09c7b79b7251869ff6230d32)
_safe_softmax_check(lib/libc10.so be5e17cd7752a6af003978706379384c3108f6b68916bb1949e610f6397bb640)
_safe_softmax_check(lib/libc10_cuda.so 962b69f3dec6cacf6e7d5f9d4c79becd34ca379d7abd2571b2eb4c1c153d168b)

infiniops_add_provider_package(NAME nvidia_torch_cuda_safe_softmax ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS reduction/safe_softmax
  SOURCES safe_softmax.cc LANGUAGES CXX CUDA_RUNTIME nvidia
  PRIVATE_HEADERS provider-package.cmake ../../../common/aten/tensor_view.h ../../cuda/common/checked_context.cuh
  INCLUDE_DIRS "${_safe_torch}/include" "${_safe_torch}/include/torch/csrc/api/include"
  LINK_LIBRARIES CUDA::cuda_driver CUDA::cudart
    "-Wl,--no-as-needed" "${_safe_torch}/lib/libtorch_cuda.so" "-Wl,--as-needed"
    "${_safe_torch}/lib/libtorch_cpu.so" "${_safe_torch}/lib/libc10_cuda.so" "${_safe_torch}/lib/libc10.so")
target_compile_features(infiniops_package_nvidia_torch_cuda_safe_softmax PRIVATE cxx_std_20)
