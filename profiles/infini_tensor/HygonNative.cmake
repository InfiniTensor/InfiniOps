set(INFINIOPS_HYGON_NATIVE_PINNED_OPS "" CACHE PATH
  "Fixed source snapshot for the DTK native provider inputs")
foreach(_operation ADD RMS CONVOLUTION GELU RELU SIGMOID UNARY_SILU SOFTMAX)
  if(NOT DEFINED INFINIOPS_HYGON_${_operation}_PINNED_OPS)
    set(INFINIOPS_HYGON_${_operation}_PINNED_OPS "${INFINIOPS_HYGON_NATIVE_PINNED_OPS}")
  endif()
endforeach()
list(APPEND _profile_platform_packages
  cpu/native/add_v2 cpu/native/cat cpu/native/mul cpu/native/relu cpu/native/rms_norm cpu/native/silu
  hygon/dtk/add_v2 hygon/dtk/convolution hygon/dtk/gelu hygon/dtk/relu
  hygon/dtk/rms_norm hygon/dtk/sigmoid hygon/dtk/silu hygon/dtk/softmax)
include("${PROJECT_SOURCE_DIR}/legacy/infini_tensor/NativeCpu.cmake")
include("${PROJECT_SOURCE_DIR}/legacy/infini_tensor/HygonNative.cmake")

function(infiniops_attach_infinitensor_profile target)
  infiniops_attach_infinitensor_native_cpu_bridge(${target})
  infiniops_attach_infinitensor_hygon_native_bridge(${target})
endfunction()
