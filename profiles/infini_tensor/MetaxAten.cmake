set(_profile_cuda_runtime maca)
include("${CMAKE_CURRENT_LIST_DIR}/CpuAten.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/MetaxNativeProviders.cmake")
if(NOT DEFINED INFINIOPS_METAX_ACTIVATIONS_PINNED_OPS)
  set(INFINIOPS_METAX_ACTIVATIONS_PINNED_OPS "${INFINIOPS_METAX_NATIVE_PINNED_OPS}")
endif()
if(NOT DEFINED INFINIOPS_METAX_SILU_UNARY_PINNED_OPS)
  set(INFINIOPS_METAX_SILU_UNARY_PINNED_OPS "${INFINIOPS_METAX_ACTIVATIONS_PINNED_OPS}")
endif()
if(NOT DEFINED INFINIOPS_METAX_SOFTMAX_PINNED_OPS)
  set(INFINIOPS_METAX_SOFTMAX_PINNED_OPS "${INFINIOPS_METAX_ACTIVATIONS_PINNED_OPS}")
endif()
if(NOT DEFINED INFINIOPS_METAX_CONVOLUTION_PINNED_OPS)
  set(INFINIOPS_METAX_CONVOLUTION_PINNED_OPS "${INFINIOPS_METAX_ACTIVATIONS_PINNED_OPS}")
endif()
list(APPEND _profile_platform_packages metax/maca/activations metax/maca/convolution
  metax/maca/silu metax/maca/softmax)
include("${PROJECT_SOURCE_DIR}/legacy/infini_tensor/MetaxAten.cmake")

function(infiniops_attach_infinitensor_profile target)
  include("${PROJECT_SOURCE_DIR}/providers/metax/maca/stock_aten/Build.cmake")
  infiniops_attach_metax_stock_aten(${target})
  # This vendor wheel supplies both CPU and CUDA dispatch. Use its validated
  # prefix for the CPU submissions as well as for the MACA submissions.
  include("${PROJECT_SOURCE_DIR}/providers/cpu/aten/Build.cmake")
  infiniops_attach_cpu_aten_submissions(${target}
    "${METAX_LINKED_TORCH_ROOT}/lib/libc10.so"
    "${METAX_LINKED_TORCH_ROOT}/lib/libtorch_cpu.so")
  infiniops_configure_metax_linked_torch(infiniops_cpu_aten)
  infiniops_attach_infinitensor_cpu_aten_bridge(${target})
  infiniops_attach_infinitensor_metax_native_bridge(${target})
  infiniops_attach_infinitensor_metax_aten_bridge(${target})
endfunction()
