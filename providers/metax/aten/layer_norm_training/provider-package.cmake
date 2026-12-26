if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "MetaX ATen LayerNorm needs a MetaX InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../maca/VerifySDK.cmake")
infiniops_verify_maca_sdk("${InfiniRT_METAX_ROOT}")

# Explicitly target the native MetaX build, never a host framework's TorchConfig.
set(_mx_ln_torch "${INFINIOPS_METAX_ATEN_ROOT}")
function(_mx_ln_verify file sha)
  if(NOT IS_ABSOLUTE "${file}" OR NOT EXISTS "${file}")
    message(FATAL_ERROR "Missing native MetaX ATen dependency: ${file}")
  endif()
  file(SHA256 "${file}" actual)
  if(NOT actual STREQUAL sha)
    message(FATAL_ERROR "Unexpected MetaX ATen SHA256: ${file} (${actual})")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${file}")
endfunction()
_mx_ln_verify("${_mx_ln_torch}/include/ATen/ops/native_layer_norm_native.h" 535461043e027115bae8a7a93fd0d6126058249665fe39627727716ebfaf0151)
_mx_ln_verify("${_mx_ln_torch}/include/c10/cuda/CUDAStream.h" 1fc3591278d8d326d4cab40d2692aee6c184e17722c9ef758f62df2bc132eb93)
_mx_ln_verify("${_mx_ln_torch}/lib/libtorch_cuda.so" e8bb4033f10565dfaadfe7ea88f1f5d02e5b6dc8c6fd99474921cfc7e934407d)
_mx_ln_verify("${_mx_ln_torch}/lib/libtorch_cpu.so" a110e71e083df4c9b3e1583efe9ca430c6802929a9da2c21c205219c75a399aa)
_mx_ln_verify("${_mx_ln_torch}/lib/libc10_cuda.so" 3850c69f8b0c956430080cef2033b44340ea107bc6752a865866b0d9d95081f3)
_mx_ln_verify("${_mx_ln_torch}/lib/libc10.so" b5f6abbe40f46183f8aa74d521c0dc4072a917e572c3fb04196042b6a4ac3ae9)
infiniops_add_provider_package(NAME metax_aten_layer_norm_training ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/layer_norm_training
  SOURCES layer_norm_training.cc LANGUAGES CXX CUDA_RUNTIME maca
  PRIVATE_HEADERS compat/cuda.h compat/cuda_runtime_api.h ../../maca/common/context_guard.h
    ../../maca/common/primary_handle.h
  INCLUDE_DIRS "${CMAKE_CURRENT_LIST_DIR}/compat" "${_mx_ln_torch}/include"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_mx_ln_torch}/lib/libtorch_cuda.so"
    "${_mx_ln_torch}/lib/libtorch_cpu.so" "${_mx_ln_torch}/lib/libc10_cuda.so" "${_mx_ln_torch}/lib/libc10.so")
target_compile_definitions(infiniops_package_metax_aten_layer_norm_training PRIVATE USE_MACA=1)
