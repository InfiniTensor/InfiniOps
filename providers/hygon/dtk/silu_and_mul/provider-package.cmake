if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon packed SiLU requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/silu_and_mul/PinnedInputs.cmake")
if(NOT DEFINED INFINIOPS_HYGON_SILU_PINNED_OPS)
  set(INFINIOPS_HYGON_SILU_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for the DTK SiLU kernel")
endif()
set(_hygon_silu_native "${PROJECT_BINARY_DIR}/generated/hygon-silu-fixed")
infiniops_stage_cuda_style_silu_inputs("${INFINIOPS_HYGON_SILU_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_hygon_silu_native}")
infiniops_add_provider_package(NAME hygon_dtk_silu_and_mul ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256
  REQUIRES_CONTRACTS activation/silu_and_mul
  SOURCES silu_and_mul.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_silu_native}" "${_hygon_dtk_include}"
  # Runtime.cmake verifies that InfiniRT's imported target belongs to this DTK SDK.
  LINK_LIBRARIES CUDA::cudart)
set_property(TARGET infiniops_package_hygon_dtk_silu_and_mul
  PROPERTY INFINIOPS_HYGON_PINNED_INCLUDE_DIR "${_hygon_silu_native}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_silu_and_mul)
target_compile_definitions(infiniops_package_hygon_dtk_silu_and_mul PRIVATE WITH_HYGON=1)
