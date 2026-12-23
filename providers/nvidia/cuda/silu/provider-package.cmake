if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA unary SiLU requires the NVIDIA InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_NVIDIA_UNARY_SILU_PINNED_OPS)
  set(INFINIOPS_NVIDIA_UNARY_SILU_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for NVIDIA unary SiLU")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../PinnedInputs.cmake")
set(_nvidia_unary_silu_native "${PROJECT_BINARY_DIR}/generated/nvidia-unary-silu-fixed")
infiniops_nvidia_stage_kernel_inputs("${INFINIOPS_NVIDIA_UNARY_SILU_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_nvidia_unary_silu_native}" "SiLU")

infiniops_add_provider_package(NAME nvidia_cuda_silu ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256
  REQUIRES_CONTRACTS activation/silu
  SOURCES silu.cu LANGUAGES CXX CUDA
  INCLUDE_DIRS "${_nvidia_unary_silu_native}" LINK_LIBRARIES CUDA::cudart)
set_property(TARGET infiniops_package_nvidia_cuda_silu PROPERTY
  INFINIOPS_NVIDIA_PINNED_INCLUDE_DIR "${_nvidia_unary_silu_native}")
