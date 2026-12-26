if(NOT InfiniRT_WITH_NVIDIA OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "ATen CUDA FlashAttention requires a Linux NVIDIA InfiniRT SDK")
endif()
find_package(CUDAToolkit 12.3 REQUIRED)
set(INFINIOPS_ATEN_FLASH_TORCH_ROOT "" CACHE PATH "Pinned torch 2.11.0+cu130 wheel's torch directory")
set(_flash_torch "${INFINIOPS_ATEN_FLASH_TORCH_ROOT}")
if(NOT IS_ABSOLUTE "${_flash_torch}")
  message(FATAL_ERROR "Set INFINIOPS_ATEN_FLASH_TORCH_ROOT to the absolute torch directory")
endif()

# Match the installed wheel directly. TorchConfig also searches for a full
# cu130 compiler toolkit, which this host-only wrapper does not use.
function(_flash_attention_check relative digest)
  set(path "${INFINIOPS_ATEN_FLASH_TORCH_ROOT}/${relative}")
  if(NOT EXISTS "${path}" OR IS_DIRECTORY "${path}")
    message(FATAL_ERROR "Missing FlashAttention dependency: ${path}")
  endif()
  file(SHA256 "${path}" actual)
  if(NOT actual STREQUAL digest)
    message(FATAL_ERROR "FlashAttention torch 2.11.0+cu130 identity mismatch: ${path}")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
endfunction()
_flash_attention_check(include/ATen/ops/_flash_attention_forward.h 84d67dd736b8c214fee78108da2738ff870627570e0aa33a2df5fbe134b6c55b)
_flash_attention_check(include/ATen/ops/_flash_attention_forward_ops.h e811b067df03370417d8544985d200b56c8ef859c4cfa54c740467cf6d26e22a)
_flash_attention_check(include/ATen/ops/_scaled_dot_product_flash_attention.h 727823070eb552fcb858cd21f0c655fbd7bb3f0cfb6785368ee96831987dc24f)
_flash_attention_check(include/ATen/ops/_scaled_dot_product_flash_attention_ops.h 14ba8c174219d3b03c913e9d29f6b3dc4f2f845b6a87f2226c58b920a059e500)
_flash_attention_check(include/c10/cuda/CUDAStream.h 07786e81f9437306b51a243abe049d475fea55736f0d8bff0aac2caa91589c57)
_flash_attention_check(include/c10/cuda/CUDAGuard.h a68811b1e9e362ea946b4af1142bafe0f415b6f9c2ddf6cef1e30317e965ca94)
_flash_attention_check(include/ATen/ops/from_blob.h d9a535ba58c0fbec40d44da55256353b04de9f799663cefc43ab308d79f1f2a1)
_flash_attention_check(version.py 323d35171ef1184f1d7db3bbd1f3d3e227e0e826be8fd52200778346e17c873f)
_flash_attention_check(lib/libtorch_cpu.so 2e1034d418c1c881c86f67fc357b8723efc3f22bdb266f06aace8e6ca9c170b3)
_flash_attention_check(lib/libtorch_cuda.so fd13a41b54fe3d8af91075962d9fe155a16616ca09c7b79b7251869ff6230d32)
_flash_attention_check(lib/libc10.so be5e17cd7752a6af003978706379384c3108f6b68916bb1949e610f6397bb640)
_flash_attention_check(lib/libc10_cuda.so 962b69f3dec6cacf6e7d5f9d4c79becd34ca379d7abd2571b2eb4c1c153d168b)

infiniops_add_provider_package(NAME nvidia_torch_cuda_flash_attention ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS attention/flash_attn_varlen_func
  SOURCES flash_attention.cc LANGUAGES CXX CUDA_RUNTIME nvidia
  PRIVATE_HEADERS provider-package.cmake ../../../common/aten/tensor_view.h ../../cuda/common/checked_context.cuh
  INCLUDE_DIRS "${_flash_torch}/include" "${_flash_torch}/include/torch/csrc/api/include"
  LINK_LIBRARIES CUDA::cuda_driver CUDA::cudart
    "-Wl,--no-as-needed" "${_flash_torch}/lib/libtorch_cuda.so" "-Wl,--as-needed"
    "${_flash_torch}/lib/libtorch_cpu.so" "${_flash_torch}/lib/libc10_cuda.so" "${_flash_torch}/lib/libc10.so")
target_compile_features(infiniops_package_nvidia_torch_cuda_flash_attention PRIVATE cxx_std_20)
